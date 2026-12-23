"""The voltage of one unevenly shaded string at a current, compiled.

The model is that of :mod:`breos.pv.mismatch`: substrings in series, each a
chain of parts or two such chains in parallel, held at minus its bypass
diode's forward voltage once the current passes what it can carry. That
module tables each substring; this one solves the diode equation at the
current asked for.

Currents are at module level, so each chain of a two-chain substring carries
half of the current it is given. Arrays have the axes substring, chain and part.
Importing this module needs Numba.
"""

import math

from numba import njit

# Above this shunt resistance, in ohm, the shunt carries no current worth counting.
_NO_SHUNT_OHM = 1e15


@njit(cache=True)
def wright_omega(y):
    """``w`` with ``w + log(w) = y``, to rounding: Fritsch, Shafer and Crowley's iteration."""
    if y < -37.0:
        return math.exp(y)
    if y < -2.0:
        w = math.exp(y)
    elif y <= 1.5:
        w = math.exp(0.6 * (y - 1.0))
    else:
        log_y = math.log(y)
        w = y - log_y + log_y / y
    for _ in range(3):
        residual = y - w - math.log(w)
        next_w = 1.0 + w
        q = 2.0 * next_w * (next_w + 2.0 / 3.0 * residual)
        w *= 1.0 + residual / next_w * (q - residual) / (q - 2.0 * residual)
    return w


@njit(cache=True)
def _junction(alpha, beta):
    """``u`` with ``u + alpha * exp(u) = beta``, and ``alpha * exp(u)``."""
    log_alpha = math.log(alpha)
    w = wright_omega(beta + log_alpha)
    return (math.log(w) - log_alpha if w >= 1.0 else beta - w), w


@njit(cache=True)
def module_voltage(current, photo, saturation, series, shunt, diode):
    """A module's voltage at ``current``, and its slope."""
    # In this order: on a cold cell the saturation current is below the photocurrent's last digit.
    carried = (photo - current) + saturation
    if shunt > _NO_SHUNT_OHM:
        return diode * math.log(carried / saturation) - current * series, -diode / carried - series
    u, w = _junction(saturation * shunt / diode, carried * shunt / diode)
    return diode * u - current * series, -series - shunt / (1.0 + w)


@njit(cache=True)
def module_short_circuit(photo, saturation, series, shunt, diode):
    """A module's short-circuit current, within 0 and its photocurrent."""
    if photo <= 0.0 or series <= 0.0:
        return max(photo, 0.0)
    scale = series / (diode * (1.0 + series / shunt))
    u, _ = _junction(saturation * scale, (photo + saturation) * scale)
    return min(max(diode / series * u, 0.0), photo)


@njit(cache=True)
def _chain(current, share, photo, shunt, saturation, series, diode):
    """A chain's voltage at ``current``, and its slope: its parts in series, each a ``share`` of a module."""
    voltage = slope = 0.0
    for p in range(share.size):
        if share[p] > 0.0:
            v, dv = module_voltage(current, photo[p], saturation, series, shunt[p], diode)
            voltage += share[p] * v
            slope += share[p] * dv
    return voltage, slope


@njit(cache=True)
def _pair(current, share, photo, shunt, limit, saturation, series, diode):
    """Two parallel chains' shared voltage at ``current``, within what they carry together, and its slope."""
    total = 2.0 * current
    # Solve for the weaker chain's current: next to the other one's it can be too small to come from a subtraction.
    a = 0 if limit[0] <= limit[1] else 1
    b = 1 - a
    low, high = min(total - limit[b], limit[a]), limit[a]
    # A chain at its limit passes no more, whatever the voltage: the other one sets it.
    va, dva = _chain(high, share[a], photo[a], shunt[a], saturation, series, diode)
    vb, dvb = _chain(min(total - high, limit[b]), share[b], photo[b], shunt[b], saturation, series, diode)
    if va >= vb:
        return vb, 2.0 * dvb
    va, dva = _chain(low, share[a], photo[a], shunt[a], saturation, series, diode)
    vb, dvb = _chain(min(total - low, limit[b]), share[b], photo[b], shunt[b], saturation, series, diode)
    if va <= vb:
        return va, 2.0 * dva
    weaker = 0.5 * (low + high)
    for step in range(100):
        va, dva = _chain(weaker, share[a], photo[a], shunt[a], saturation, series, diode)
        vb, dvb = _chain(min(total - weaker, limit[b]), share[b], photo[b], shunt[b], saturation, series, diode)
        gap = va - vb
        if abs(gap) < 1e-11 or high - low <= 1e-15 * max(abs(low), abs(high)):
            break
        if gap > 0.0:
            low = weaker
        else:
            high = weaker
        newton = weaker - gap / (dva + dvb)
        weaker = newton if low < newton < high and step % 8 < 7 else 0.5 * (low + high)
    # Where the two tangents meet: a gap that rounding leaves falls on the steeper chain.
    return (va * dvb + vb * dva) / (dva + dvb), 2.0 * dva * dvb / (dva + dvb)


@njit(cache=True)
def _string(current, weight, share, photo, shunt, limit, saturation, series, diode, bypass_v, cable):
    """The string's voltage at ``current`` after its cable, and its slope between bypass switches."""
    voltage, slope = -cable * current, -cable
    for u in range(weight.size):
        paired = limit[u, 1] >= 0.0
        carries = 0.5 * (limit[u, 0] + limit[u, 1]) if paired else limit[u, 0]
        if current > carries:
            voltage -= weight[u] * bypass_v
            continue
        if paired:
            v, dv = _pair(current, share[u], photo[u], shunt[u], limit[u], saturation, series, diode)
        else:
            v, dv = _chain(current, share[u, 0], photo[u, 0], shunt[u, 0], saturation, series, diode)
        voltage += weight[u] * v
        slope += weight[u] * dv
    return voltage, slope

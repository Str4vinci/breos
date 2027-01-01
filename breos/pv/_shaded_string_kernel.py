"""The compiled maximum power point of one unevenly shaded string.

The model is that of :mod:`breos.pv.mismatch`: substrings in series, each a
chain of parts or two such chains in parallel, held at minus its bypass
diode's forward voltage once the current passes what it can carry. That
module tables each substring and searches the tables; this one solves the
diode equation where the search needs it. The two do not agree bit for bit:
see the addition to design record 0009.

Between two neighbouring substring limits no bypass diode switches. Every
part's voltage is there a falling, concave function of the current, so the
string's is too, its power has one peak, and one search per interval finds
the global maximum.

Currents are at module level, so each chain of a two-chain substring carries
half of the current it is given. Arrays have the axes step, substring, chain and part.
Importing this module needs Numba.
"""

import math
from typing import Any

import numpy as np
from numba import njit
from numba.core.options import DefaultOptions

# Without reference counting, which every array passed to a function would pay for, and threads would share. A
# function that allocates fails to build with it. The option is internal: a Numba without it only loses the speed.
_OPTIONS: dict[str, Any] = {"cache": True, "nogil": True, "error_model": "numpy"}
if hasattr(DefaultOptions, "_nrt"):
    _OPTIONS["_nrt"] = False
# Above this shunt resistance, in ohm, the shunt carries no current worth counting.
_NO_SHUNT_OHM = 1e15
# Relative rounding error of a calculated short-circuit current: a current limit this close below one reaches it.
_LIMIT_ROUNDING = 1e-12


@njit(**_OPTIONS)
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


@njit(**_OPTIONS)
def _junction(alpha, beta):
    """``u`` with ``u + alpha * exp(u) = beta``, and ``alpha * exp(u)``."""
    log_alpha = math.log(alpha)
    w = wright_omega(beta + log_alpha)
    return (math.log(w) - log_alpha if w >= 1.0 else beta - w), w


@njit(**_OPTIONS)
def module_voltage(current, photo, saturation, series, shunt, diode):
    """A module's voltage at ``current``, and its slope."""
    # In this order: on a cold cell the saturation current is below the photocurrent's last digit.
    carried = (photo - current) + saturation
    if shunt > _NO_SHUNT_OHM:
        return diode * math.log(carried / saturation) - current * series, -diode / carried - series
    u, w = _junction(saturation * shunt / diode, carried * shunt / diode)
    return diode * u - current * series, -series - shunt / (1.0 + w)


@njit(**_OPTIONS)
def module_short_circuit(photo, saturation, series, shunt, diode):
    """A module's short-circuit current, within 0 and its photocurrent."""
    if photo <= 0.0 or series <= 0.0:
        return max(photo, 0.0)
    scale = series / (diode * (1.0 + series / shunt))
    u, _ = _junction(saturation * scale, (photo + saturation) * scale)
    return min(max(diode / series * u, 0.0), photo)


@njit(**_OPTIONS)
def _chain(current, share, photo, shunt, saturation, series, diode):
    """A chain's voltage at ``current``, and its slope: its parts in series, each a ``share`` of a module."""
    voltage = slope = 0.0
    for p in range(share.size):
        if share[p] > 0.0:
            v, dv = module_voltage(current, photo[p], saturation, series, shunt[p], diode)
            voltage += share[p] * v
            slope += share[p] * dv
    return voltage, slope


@njit(**_OPTIONS)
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


@njit(**_OPTIONS)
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


@njit(**_OPTIONS)
def _crossing(string, low, high, voltage):
    """The neighbouring currents within ``low`` and ``high`` between which the string passes ``voltage``."""
    for _ in range(60):
        middle = 0.5 * (low + high)
        if _string(middle, *string)[0] > voltage:
            low = middle
        else:
            high = middle
    return low, high


@njit(**_OPTIONS)
def _interval(string, limits, k, v_min, v_max, current_limit, known):
    """What interval ``k`` gives: the power at its upper limit, its highest power, the current there, and a bound.

    Neither power is above the bound, except at the upper limit. Each is 0
    where nothing is allowed; the second also where the bound is at most
    ``known``.
    """
    # The interval's ends, from the first current above the limit below, where that diode conducts.
    low = np.nextafter(limits[k - 1], math.inf) if k > 0 else 0.0
    high = min(limits[k], current_limit)
    reached = limits[k] <= current_limit * (1.0 + _LIMIT_ROUNDING)
    if low > high and not reached:
        return 0.0, 0.0, 0.0, 0.0
    v_high, dv_high = _string(high, *string)
    at_limit = 0.0
    if reached:
        # At a limit the voltage falls by the diode's switching, and can stop anywhere on the way. This also
        # holds where rounding leaves no interval: the limit below is then the current limit itself.
        voltage = min(v_high, v_max)
        if voltage >= v_min and (v_high <= v_max or _string(np.nextafter(limits[k], math.inf), *string)[0] <= v_max):
            at_limit = high * voltage
    if low > high:
        return at_limit, 0.0, 0.0, 0.0
    v_low, dv_low = _string(low, *string)
    # The voltage falls with current: no point here beats high * v_low.
    bound = high * v_low
    if v_low < v_min or v_high > v_max or bound <= known:
        return at_limit, 0.0, 0.0, bound
    if v_low > v_max:
        low = _crossing(string, low, high, v_max)[1]
        v_low, dv_low = v_max, _string(low, *string)[1]
    if v_high < v_min:
        high = _crossing(string, low, high, v_min)[0]
        v_high, dv_high = v_min, _string(high, *string)[1]
    best_power = best_current = 0.0
    for current, voltage in ((low, v_low), (high, v_high)):
        if current * voltage > best_power:
            best_power, best_current = current * voltage, current
    # The peak, where the slope of the power changes sign: the Illinois method, halving when it stalls.
    a, b, fa, fb = low, high, v_low + low * dv_low, v_high + high * dv_high
    if not (fa > 0.0 > fb):
        return at_limit, best_power, best_current, bound
    for step in range(100):
        if b - a <= 1e-10 * b:
            break
        middle = (a * fb - b * fa) / (fb - fa)
        if step % 8 == 7 or not a < middle < b:
            middle = 0.5 * (a + b)
        voltage, dv = _string(middle, *string)
        if v_min <= voltage <= v_max and middle * voltage > best_power:
            best_power, best_current = middle * voltage, middle
        f = voltage + middle * dv
        if f > 0.0:
            a, fa, fb = middle, f, 0.5 * fb
        elif f < 0.0:
            b, fb, fa = middle, f, 0.5 * fa
        else:
            break
    return at_limit, best_power, best_current, bound


@njit(**_OPTIONS)
def _best(string, limits, voltages, v_min, v_max, current_limit):
    """The highest power within the limits, and its current; ``string`` holds :func:`_string`'s other arguments.

    ``voltages`` bounds the voltage on each interval between the ``limits``.
    The interval that can give the most is solved first: what it gives rules
    out most of the others unseen.
    """
    first, most = 0, -math.inf
    for k in range(limits.size):
        bound = min(limits[k], current_limit) * min(voltages[k], v_max)
        if bound > most:
            first, most = k, bound
    solved = _interval(string, limits, first, v_min, v_max, current_limit, 0.0)
    # Far enough below what is known that rounding cannot matter.
    floor = max(solved[0], solved[1]) * (1.0 - 1e-9)
    best_power = best_current = 0.0
    for k in range(limits.size - 1, -1, -1):
        high = min(limits[k], current_limit)
        if high * (min(voltages[k], v_max) + 1e-9) < floor:
            continue
        if k == first:
            at_limit, power, current, bound = solved
        else:
            known = max(best_power, floor)
            at_limit, power, current, bound = _interval(string, limits, k, v_min, v_max, current_limit, known)
        if at_limit > best_power:
            best_power, best_current = at_limit, high
        if bound > best_power and power > best_power:
            best_power, best_current = power, current
    return best_power, best_current


@njit(**_OPTIONS)
def _voltage_bounds(string, carries, limits, own, bounds):
    """The string's open-circuit voltage; writes each unit's to ``own``, and a bound on each interval to ``bounds``."""
    weight, share, photo, shunt, limit, saturation, series, diode, bypass_v, cable = string
    open_circuit = -cable * 0.0
    for u in range(weight.size):
        if limit[u, 1] >= 0.0:
            own[u] = _pair(0.0, share[u], photo[u], shunt[u], limit[u], saturation, series, diode)[0]
        else:
            own[u] = _chain(0.0, share[u, 0], photo[u, 0], shunt[u, 0], saturation, series, diode)[0]
        open_circuit += weight[u] * own[u]
    # A unit gives at most its open-circuit voltage, and minus the diode's past what it carries.
    for k in range(limits.size):
        bounds[k] = 0.0
        for u in range(weight.size):
            bounds[k] += weight[u] * (own[u] if carries[u] >= limits[k] else -bypass_v)
    return open_circuit


@njit(**_OPTIONS)
def _alike(share, light, t, k, u):
    """Whether two units of a step have the same parts in the same light."""
    for h in range(share.shape[2]):
        for p in range(share.shape[3]):
            if light[t, k, h, p] != light[t, u, h, p] or share[t, k, h, p] != share[t, u, h, p]:
                return False
    return True


@njit(**_OPTIONS)
def _copy_unit(values, t, u, k):
    """``values[t, k] = values[t, u]``, element by element: Numba takes seconds to compile the assignment."""
    for h in range(values.shape[2]):
        for p in range(values.shape[3]):
            values[t, k, h, p] = values[t, u, h, p]


@njit(**_OPTIONS)
def _sort_into(ordered, values):
    """The numbers of ``values`` in ascending order. A string has few, and Numba takes seconds to compile ``np.sort``."""
    for k in range(values.size):
        value = values[k]
        j = k
        while j > 0 and ordered[j - 1] > value:
            ordered[j] = ordered[j - 1]
            j -= 1
        ordered[j] = value


@njit(cache=True, nogil=True)
def merge_units(share, light):
    """Each step's distinct units first, in ``share`` and ``light`` themselves; returns how often each occurs."""
    steps, units = share.shape[:2]
    weight = np.zeros((steps, units))
    for t in range(steps):
        kept = 0
        for u in range(units):
            for k in range(kept):
                if _alike(share, light, t, k, u):
                    weight[t, k] += 1.0
                    break
            else:
                if kept < u:
                    _copy_unit(share, t, u, kept)
                    _copy_unit(light, t, u, kept)
                weight[t, kept] = 1.0
                kept += 1
    return weight


@njit(cache=True, nogil=True)
def solve_steps(weight, share, photo, shunt, saturation, series, diode, bypass_v, cable, v_min, v_max, current_limit):
    """Each step's best power, its module-level current and the string's open-circuit voltage.

    ``share`` is each part's share of a module's cells, 0 for no part; a unit
    whose second chain has none is a single chain. ``cable`` is the ohms the
    module-level current sees.
    """
    steps, units = weight.shape
    power, current, open_circuit = np.zeros(steps), np.zeros(steps), np.zeros(steps)
    limit = np.empty((units, 2))
    carries, own, bounds, ordered = np.empty(units), np.empty(units), np.empty(units), np.empty(units)
    for t in range(steps):
        n = 0
        while n < units and weight[t, n] > 0.0:
            n += 1
        # A chain carries at most its weakest part's short-circuit current; -1 marks a missing chain.
        for u in range(n):
            for h in range(2):
                least = math.inf
                for p in range(share.shape[3]):
                    if share[t, u, h, p] > 0.0:
                        isc = module_short_circuit(
                            photo[t, u, h, p], saturation[t], series[t], shunt[t, u, h, p], diode[t]
                        )
                        least = min(least, isc)
                limit[u, h] = least if least < math.inf else -1.0
        for u in range(n):
            carries[u] = 0.5 * (limit[u, 0] + limit[u, 1]) if limit[u, 1] >= 0.0 else limit[u, 0]
        limits = ordered[:n]
        _sort_into(limits, carries[:n])
        string = (
            weight[t, :n],
            share[t, :n],
            photo[t, :n],
            shunt[t, :n],
            limit[:n],
            saturation[t],
            series[t],
            diode[t],
            bypass_v,
            cable[t],
        )
        open_circuit[t] = _voltage_bounds(string, carries, limits, own, bounds)
        if open_circuit[t] >= v_min:
            power[t], current[t] = _best(string, limits, bounds, v_min, v_max, current_limit[t])
    return power, current, open_circuit

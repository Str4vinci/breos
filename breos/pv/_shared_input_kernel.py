"""The compiled maximum power point of an MPPT input whose strings are in parallel, some of them unevenly shaded.

The model of each string is that of :mod:`breos.pv.mismatch`, and the solver
of one string alone is in :mod:`breos.pv._shaded_string_kernel`. Strings in
parallel share the voltage, so this search runs in voltage and adds up the
currents.

A string's current falls continuously with its voltage. At the current where
a substring's bypass diode takes over, the *switch*, the voltage falls from
``top`` to ``bottom`` and the current stays the same: here a *drop*. Between
two neighbouring switches is an *interval*, on which the current is a concave
function of the voltage. The tops and bottoms of all strings cut the
voltages of the input into cells. On a cell every string is on one interval
or one drop, so the summed current is concave there, the power has one peak,
and the tangent at any point bounds it. The search therefore skips every
cell whose bound is below a power already known, and stops in the others
once the bound shows that nothing is left to gain.

A string's place is ``2 k`` on interval ``k``, which ends at switch ``k``, and
``2 k + 1`` on the drop at switch ``k``. Currents are at module level: an
input's current is the sum of ``amps[s]`` times each string's. Unshaded
strings are strings of one unit. Importing this module needs Numba.
"""

import math
from typing import Any, NamedTuple

import numpy as np
from numba import njit
from numba.core.options import DefaultOptions

from breos.pv._shaded_string_kernel import _LIMIT_ROUNDING, _NO_SHUNT_OHM, module_short_circuit

# Without reference counting, which every array passed to a function would pay for, and threads would share; a
# function that allocates fails to build with it. And without the wrappers that let Python call these functions,
# which takes a quarter off the compile time. The options are internal: a Numba without them only loses the speed.
_OPTIONS: dict[str, Any] = {"cache": True, "nogil": True, "error_model": "numpy"}
for _name, _value in (("_nrt", False), ("no_cpython_wrapper", True), ("no_cfunc_wrapper", True)):
    if hasattr(DefaultOptions, _name):
        _OPTIONS[_name] = _value
# The two sides of a pair of chains agree to this voltage. The error left is of second order.
_PAIR_VOLTS = 1e-7
# A string's current is accepted this close to its voltage, after one more step. A chain that reaches its limit
# within a pair bends the curve, where that last step can miss: such strings take the smaller value.
_STRING_VOLTS = 1e-6
_PAIRED_STRING_VOLTS = 1e-10
# The search of a cell stops when at most this share of the power is left to gain.
_GAIN = 1e-12


class Strings(NamedTuple):
    """The strings of one input. Axes: string, step, unit, chain and part, as far as each array has them.

    ``weight`` is how many substrings a unit stands for, 0 past the last one;
    ``share`` is each part's share of a module's cells, 0 for no part.
    ``scale`` is one string's current per module-level current, 0 where it
    carries none, ``amps`` that times the number of such strings in parallel,
    and ``cable`` the ohms the module-level current sees. ``best_v`` and
    ``best_i`` are the voltage and module-level current of the string's own
    maximum power point, where the search starts; 0 where it has none.
    """

    weight: np.ndarray
    share: np.ndarray
    photo: np.ndarray
    shunt: np.ndarray
    saturation: np.ndarray
    series: np.ndarray
    diode: np.ndarray
    scale: np.ndarray
    amps: np.ndarray
    cable: np.ndarray
    best_v: np.ndarray
    best_i: np.ndarray


class _Step(NamedTuple):
    """One step's strings, prepared. The first axis is the string."""

    units: np.ndarray  # how many units each string has
    weight: np.ndarray
    parts: np.ndarray  # how many parts each chain has
    part: np.ndarray  # each part's share, photocurrent, shunt and log(saturation * shunt / diode)
    limit: np.ndarray  # the most each chain carries, -1 for no chain
    carries: np.ndarray  # the most each unit carries
    split: np.ndarray  # each pair's last current, its weaker chain's current there and that one's slope
    paired: np.ndarray  # whether a string has a pair of chains
    saturation: np.ndarray
    series: np.ndarray
    diode: np.ndarray
    cable: np.ndarray
    amps: np.ndarray
    switches: np.ndarray  # how many switches each string has
    switch: np.ndarray  # their currents, rising
    top: np.ndarray
    bottom: np.ndarray
    top_slope: np.ndarray  # the current's slope at top, on the interval above it
    bottom_slope: np.ndarray  # and at bottom, on the interval below it
    open_circuit: np.ndarray
    open_slope: np.ndarray
    best_v: np.ndarray  # the string's own maximum power point
    best_i: np.ndarray
    place: np.ndarray  # each string's interval or drop in the cell at hand
    last: np.ndarray  # each string's last voltage, current, slope and curvature on that place


@njit(**_OPTIONS)
def _junction(beta, log_alpha):
    """``u`` with ``u + exp(u + log_alpha) = beta``, and that exponential: the iteration of ``wright_omega``."""
    y = beta + log_alpha
    if y < -37.0:
        w = math.exp(y)
        return beta - w, w
    if y < -2.0:
        w = math.exp(y)
    elif y <= 1.5:
        w = math.exp(0.6 * (y - 1.0))
    else:
        log_y = math.log(y)
        w = y - log_y + log_y / y
    log_w = change = 0.0
    for _ in range(4):
        log_w = math.log(w)
        residual = y - w - log_w
        next_w = 1.0 + w
        q = 2.0 * next_w * (next_w + 2.0 / 3.0 * residual)
        change = residual / next_w * (q - residual) / (q - 2.0 * residual)
        w *= 1.0 + change
        # The order of convergence is four, so what is left is below rounding.
        if abs(change) < 1e-4:
            break
    if w < 1.0:
        return beta - w, w
    # The logarithm of the last w, from the one before.
    return log_w + change * (1.0 - change * (0.5 - change / 3.0)) - log_alpha, w


@njit(**_OPTIONS)
def _chain(step, s, u, h, current):
    """A chain's voltage at ``current``, its slope and its second derivative."""
    voltage = slope = curvature = shares = 0.0
    saturation, diode = step.saturation[s], step.diode[s]
    for p in range(step.parts[s, u, h]):
        share, photo = step.part[s, u, h, p, 0], step.part[s, u, h, p, 1]
        shunt, log_alpha = step.part[s, u, h, p, 2], step.part[s, u, h, p, 3]
        # In this order: on a cold cell the saturation current is below the photocurrent's last digit.
        carried = (photo - current) + saturation
        shares += share
        if shunt > _NO_SHUNT_OHM:
            ohm = diode / carried
            voltage += share * diode * math.log(carried / saturation)
            curvature -= share * ohm / carried
        else:
            junction, w = _junction(carried * shunt / diode, log_alpha)
            ohm = shunt / (1.0 + w)
            voltage += share * diode * junction
            curvature -= share * ohm * ohm * w / ((1.0 + w) * diode)
        slope -= share * ohm
    series = shares * step.series[s]
    return voltage - current * series, slope - series, curvature


@njit(**_OPTIONS)
def _halley(value, slope, curvature):
    """Halley's step to a root, or Newton's where the curvature is too strong for it."""
    square = slope * slope
    denominator = square - 0.5 * value * curvature
    return value * slope / denominator if denominator > 0.5 * square else value / slope


@njit(**_OPTIONS)
def _pair(step, s, u, current):
    """The voltage two parallel chains share at ``current``, half of what they carry together, and its derivatives."""
    total = 2.0 * current
    # Solve for the weaker chain's current: next to the other one's it can be too small to come from a subtraction.
    a = 0 if step.limit[s, u, 0] <= step.limit[s, u, 1] else 1
    b = 1 - a
    limit_a, limit_b = step.limit[s, u, a], step.limit[s, u, b]
    least = min(total - limit_b, limit_a)
    low, high = least, limit_a
    low_tried = high_tried = False
    weaker = step.split[s, u, 1] + step.split[s, u, 2] * (current - step.split[s, u, 0])
    weaker = min(max(weaker, low), high)
    va = da = ca = vb = db = cb = 0.0
    for trial in range(100):
        va, da, ca = _chain(step, s, u, a, weaker)
        vb, db, cb = _chain(step, s, u, b, min(total - weaker, limit_b))
        gap = va - vb
        # A chain at its limit passes no more, whatever the voltage: the other one sets it.
        if weaker >= limit_a and gap >= 0.0:
            return vb, 2.0 * db, 4.0 * cb
        if weaker <= least and gap <= 0.0:
            return va, 2.0 * da, 4.0 * ca
        if abs(gap) < _PAIR_VOLTS:
            break
        if gap > 0.0:
            low, low_tried = weaker, True
        else:
            high, high_tried = weaker, True
        ahead = weaker - _halley(gap, da + db, ca - cb)
        # Past an end not tried yet, or next to it, try that end: a chain can be at its limit.
        narrow = high - low <= 1e-15 * max(abs(low), abs(high))
        if (ahead >= high or narrow) and not high_tried:
            weaker = high
        elif (ahead <= low or narrow) and not low_tried:
            weaker = low
        elif narrow:
            break
        elif not low < ahead < high or trial % 4 == 3:
            weaker = 0.5 * (low + high)
        else:
            weaker = ahead
    # Where the two tangents meet: a gap that is left falls on the steeper chain.
    both = da + db
    step.split[s, u, 0], step.split[s, u, 1], step.split[s, u, 2] = current, weaker - gap / both, 2.0 * db / both
    slope = 2.0 * da * db / both
    return (va * db + vb * da) / both, slope, 0.5 * (ca / da**3 + cb / db**3) * slope**3


@njit(**_OPTIONS)
def _unit(step, s, u, current):
    """The voltage of a unit's substring at ``current``, within what it carries, and its two derivatives."""
    if step.limit[s, u, 1] >= 0.0:
        return _pair(step, s, u, current)
    return _chain(step, s, u, 0, current)


@njit(**_OPTIONS)
def _voltage(step, s, k, current, bypass_v):
    """The string's voltage at ``current`` on interval ``k``, after its cable, and its two derivatives."""
    voltage, slope, curvature = -step.cable[s] * current, -step.cable[s], 0.0
    below = step.switch[s, k - 1] if k > 0 else -math.inf
    for u in range(step.units[s]):
        weight = step.weight[s, u]
        if step.carries[s, u] <= below:
            voltage -= weight * bypass_v
            continue
        v, dv, ddv = _unit(step, s, u, current)
        voltage += weight * v
        slope += weight * dv
        curvature += weight * ddv
    return voltage, slope, curvature


@njit(**_OPTIONS)
def _sort(values, n):
    """Sort the first ``n`` values in place; there are few."""
    for i in range(1, n):
        value, j = values[i], i
        while j > 0 and values[j - 1] > value:
            values[j] = values[j - 1]
            j -= 1
        values[j] = value


@njit(**_OPTIONS)
def _prepare(strings, t, s, step, bypass_v):
    """Fill ``step`` with string ``s`` at step ``t``: its parts, limits and switches. False where one is not a number."""
    saturation, series, diode = strings.saturation[s, t], strings.series[s, t], strings.diode[s, t]
    step.saturation[s], step.series[s], step.diode[s] = saturation, series, diode
    step.cable[s], step.amps[s] = strings.cable[s, t], strings.amps[s, t]
    step.best_v[s], step.best_i[s] = strings.best_v[s, t], strings.best_i[s, t]
    step.units[s] = step.switches[s] = 0
    step.paired[s] = False
    if not step.amps[s] > 0.0:
        step.amps[s] = 0.0
        return True
    n = 0
    while n < strings.weight.shape[2] and strings.weight[s, t, n] > 0.0:
        step.weight[s, n] = strings.weight[s, t, n]
        # A chain carries at most its weakest part's short-circuit current.
        for h in range(2):
            kept, least = 0, math.inf
            for p in range(strings.share.shape[4]):
                share = strings.share[s, t, n, h, p]
                if share > 0.0:
                    photo, shunt = strings.photo[s, t, n, h, p], strings.shunt[s, t, n, h, p]
                    step.part[s, n, h, kept, 0], step.part[s, n, h, kept, 1] = share, photo
                    step.part[s, n, h, kept, 2] = shunt
                    step.part[s, n, h, kept, 3] = (
                        math.log(saturation * shunt / diode) if shunt <= _NO_SHUNT_OHM else 0.0
                    )
                    least = min(least, module_short_circuit(photo, saturation, series, shunt, diode))
                    kept += 1
            step.parts[s, n, h] = kept
            step.limit[s, n, h] = least if kept else -1.0
        first, second = step.limit[s, n, 0], step.limit[s, n, 1]
        if second >= 0.0:
            step.paired[s] = True
            both = first + second
            step.carries[s, n] = 0.5 * both
            # The first guess splits the current as the limits.
            step.split[s, n, 0] = step.split[s, n, 1] = 0.0
            step.split[s, n, 2] = 2.0 * min(first, second) / both if both > 0.0 else 1.0
        else:
            step.carries[s, n] = first
        step.switch[s, n] = step.carries[s, n]
        n += 1
    step.units[s] = n
    _sort(step.switch[s], n)
    kept = 0
    for k in range(n):
        if kept == 0 or step.switch[s, k] > step.switch[s, kept - 1]:
            step.switch[s, kept] = step.switch[s, k]
            kept += 1
    step.switches[s] = kept
    # Both sides of each switch, from one evaluation of the substrings that still carry its current.
    below = -math.inf
    for k in range(kept):
        current = step.switch[s, k]
        top = bottom = -step.cable[s] * current
        top_slope = bottom_slope = -step.cable[s]
        for u in range(n):
            weight, carries = step.weight[s, u], step.carries[s, u]
            if carries <= below:
                top -= weight * bypass_v
                bottom -= weight * bypass_v
                continue
            v, dv, _ = _unit(step, s, u, current)
            top += weight * v
            top_slope += weight * dv
            if carries > current:
                bottom += weight * v
                bottom_slope += weight * dv
            else:
                bottom -= weight * bypass_v
        step.top[s, k], step.bottom[s, k] = top, bottom
        step.top_slope[s, k] = 1.0 / top_slope
        step.bottom_slope[s, k] = 1.0 / bottom_slope if bottom_slope < 0.0 else -math.inf
        below = current
        if top != top or bottom != bottom:
            return False
    voltage, slope, _ = _voltage(step, s, 0, 0.0, bypass_v)
    step.open_circuit[s], step.open_slope[s] = voltage, 1.0 / slope
    return voltage == voltage


@njit(**_OPTIONS)
def _upper_end(step, s, k):
    """Interval ``k``'s end with the higher voltage: that voltage, the current and its slope there."""
    if k > 0:
        return step.bottom[s, k - 1], step.switch[s, k - 1], step.bottom_slope[s, k - 1]
    return step.open_circuit[s], 0.0, step.open_slope[s]


@njit(**_OPTIONS)
def _locate(step, voltage):
    """Set every string's place for ``voltage``, and a point on that place from which to guess its current."""
    for s in range(step.units.size):
        place = 2 * step.switches[s] - 1
        for k in range(step.switches[s]):
            if voltage >= step.top[s, k]:
                place = 2 * k
                break
            if voltage >= step.bottom[s, k]:
                place = 2 * k + 1
                break
        step.place[s] = place
        if place % 2 or place < 0:
            continue
        k = place // 2
        v1, i1, g1 = step.top[s, k], step.switch[s, k], step.top_slope[s, k]
        v2, i2, g2 = _upper_end(step, s, k)
        # The slope grows about exponentially with the voltage, and is -I / V at the string's own best point.
        rate = math.log(g2 / g1) / (v2 - v1) if -math.inf < g2 < g1 < 0.0 and v2 > v1 else 0.0
        v, i = step.best_v[s], step.best_i[s]
        if i > 0.0 and v1 < v < v2:
            slope = -i / v
        elif abs(voltage - v1) < abs(voltage - v2):
            v, i, slope = v1, i1, g1
        else:
            v, i, slope = v2, i2, g2 if g2 > -math.inf else 0.0
        step.last[s, 0], step.last[s, 1], step.last[s, 2], step.last[s, 3] = v, i, slope, rate * slope


@njit(**_OPTIONS)
def _guess(step, s, voltage):
    """The string's current at ``voltage``, from its last point on this place and an exponential slope."""
    ahead, slope = voltage - step.last[s, 0], step.last[s, 2]
    rate = step.last[s, 3] / slope if slope < 0.0 else 0.0
    growth = min(rate * ahead, 30.0)
    return step.last[s, 1] + slope * (ahead if abs(growth) < 1e-6 else math.expm1(growth) / rate)


@njit(**_OPTIONS)
def _current(step, s, voltage, bypass_v):
    """The string's current at ``voltage`` on its place, its slope and its second derivative; NaN if not found."""
    k = step.place[s] // 2
    if step.place[s] % 2:
        return step.switch[s, k], 0.0, 0.0
    low, high = step.switch[s, k - 1] if k > 0 else 0.0, step.switch[s, k]
    if k == 0 and voltage > step.open_circuit[s]:
        # Above its open-circuit voltage a string takes current, which has no lower bound.
        low, high = -math.inf, 0.0
    low_tried = high_tried = False
    close = _PAIRED_STRING_VOLTS if step.paired[s] else _STRING_VOLTS
    current = min(max(_guess(step, s, voltage), low), high)
    for trial in range(200):
        v, dv, ddv = _voltage(step, s, k, current, bypass_v)
        error = v - voltage
        ahead = current - _halley(error, dv, ddv)
        if abs(error) <= close:
            ahead = min(max(ahead, low), high)
            slope = 1.0 / (dv + ddv * (ahead - current))
            return ahead, slope, -ddv * slope**3
        if error > 0.0:
            low, low_tried = current, True
        else:
            high, high_tried = current, True
        # At an end, or where rounding leaves nothing between the two.
        if low > -math.inf and high - low <= 1e-15 * max(abs(low), abs(high)):
            return current, 1.0 / dv, -ddv / dv**3
        if ahead >= high and not high_tried:
            ahead = high
        elif ahead <= low and not low_tried and low > -math.inf:
            ahead = low
        elif low == -math.inf:
            if not ahead < high:
                ahead = 2.0 * high - 1.0
        elif not low < ahead < high or trial % 4 == 3:
            # From beyond a bend the steps can be small.
            ahead = 0.5 * (low + high)
        current = ahead
    return math.nan, math.nan, math.nan


@njit(**_OPTIONS)
def _total(step, voltage, bypass_v):
    """The input's current at ``voltage`` with every string on its place, and its two derivatives."""
    total = slope = curvature = 0.0
    for s in range(step.units.size):
        amps = step.amps[s]
        if amps > 0.0:
            i, di, ddi = _current(step, s, voltage, bypass_v)
            step.last[s, 0], step.last[s, 1], step.last[s, 2], step.last[s, 3] = voltage, i, di, ddi
            total += amps * i
            slope += amps * di
            curvature += amps * ddi
    return total, slope, curvature


@njit(**_OPTIONS)
def _knots(step, low, high, knots):
    """Write ``low``, ``high`` and the tops and bottoms between them to ``knots``, rising; returns how many."""
    knots[0], knots[1] = low, high
    n = 2
    for s in range(step.units.size):
        for k in range(step.switches[s]):
            for voltage in (step.top[s, k], step.bottom[s, k]):
                if low < voltage < high:
                    knots[n] = voltage
                    n += 1
    _sort(knots, n)
    return n


@njit(**_OPTIONS)
def _peak(current, slope, start, end):
    """Where ``v (current + slope (v - start))`` is highest within ``start`` and ``end``, for a slope of at most 0."""
    if slope >= 0.0:
        return end if current >= 0.0 else start
    return min(max(0.5 * (start - current / slope), start), end)


@njit(**_OPTIONS)
def _bounds(step, a, b):
    """What the power reaches within the cell ``a`` to ``b`` at most, where that bound peaks, and what it surely reaches.

    On an interval the two tangents at its ends lie above the current, and the
    chord between them below it. Every string must have its place.
    """
    i1 = d1 = i2 = d2 = low_i = low_d = 0.0
    chords = True
    for s in range(step.units.size):
        amps, k = step.amps[s], step.place[s] // 2
        if amps == 0.0:
            continue
        c1 = step.switch[s, k]
        if step.place[s] % 2:
            i1 += amps * c1
            i2 += amps * c1
            low_i += amps * c1
            continue
        v1, g1 = step.top[s, k], step.top_slope[s, k]
        v2, c2, g2 = _upper_end(step, s, k)
        i1 += amps * (c1 + g1 * (a - v1))
        d1 += amps * g1
        if g2 > -math.inf:
            i2 += amps * (c2 + g2 * (a - v2))
            d2 += amps * g2
        else:
            # Without any resistance the tangent there is vertical: only the other one is a bound.
            i2 += amps * (c1 + g1 * (a - v1))
            d2 += amps * g1
        if v2 > v1 and b <= v2:
            chord = (c2 - c1) / (v2 - v1)
            low_i += amps * (c1 + chord * (a - v1))
            low_d += amps * chord
        else:
            chords = False
    at = _peak(i1, d1, a, b)
    most = at * (i1 + d1 * (at - a))
    if most > at * (i2 + d2 * (at - a)):
        at = _peak(i2, d2, a, b)
        most = at * (i2 + d2 * (at - a))
        if most > at * (i1 + d1 * (at - a)):
            # Each bound peaks where the other one is lower, so the lower of the two peaks where they cross.
            at = min(max(a + (i2 - i1) / (d1 - d2), a), b)
            most = at * max(i1 + d1 * (at - a), i2 + d2 * (at - a))
    surely = 0.0
    if chords:
        v = _peak(low_i, low_d, a, b)
        surely = v * (low_i + low_d * (v - a))
    return most, at, surely


@njit(**_OPTIONS)
def _climb(step, a, b, start, best, at, bypass_v):
    """The better of ``best``, reached at ``at``, and the highest power within the cell ``a`` to ``b``."""
    low, high, voltage = a, b, start
    low_power = low_rise = high_power = high_rise = 0.0
    off = math.inf
    for trial in range(200):
        i, di, ddi = _total(step, voltage, bypass_v)
        power, rise = voltage * i, i + voltage * di
        # Also where the power is not a number, which the caller reports.
        if not power <= best:
            best, at = power, voltage
        # The power is concave: it stays below its tangents, so at most what they leave is still to gain.
        if rise > 0.0:
            low, low_power, low_rise = voltage, power, rise
            left = power + rise * (high - voltage)
        else:
            high, high_power, high_rise = voltage, power, rise
            left = power + rise * (low - voltage)
        crossing = 0.5 * (low + high)
        if low_rise > 0.0 > high_rise:
            crossing = low + (high_power - low_power + high_rise * (low - high)) / (low_rise - high_rise)
            left = min(left, low_power + low_rise * (crossing - low))
        if not left > best * (1.0 + _GAIN) or high - low <= 1e-14 * high:
            break
        before, off = off, math.inf
        if i > 0.0 and di < 0.0:
            # Newton's method on log(-V I' / I), which a diode's bend leaves nearly straight.
            off = math.log(-voltage * di / i)
            ahead = voltage - off / (1.0 / voltage + ddi / di - di / i)
        else:
            ahead = high if rise > 0.0 else low
        if ahead >= high and high == b and high_rise == 0.0:
            # The cell's own end has not been tried, and the peak can be there.
            ahead = b
        elif ahead <= low and low == a and low_rise == 0.0:
            ahead = a
        elif not low < ahead < high or abs(off) > 0.5 * abs(before):
            # A chain that reaches its limit bends the curve: there the tangents lead to the peak.
            ahead = crossing if low < crossing < high and trial % 8 != 7 else 0.5 * (low + high)
        voltage = ahead
    return best, at


@njit(**_OPTIONS)
def _highest(step, low, high, guess, bypass_v, scratch):
    """The highest power with the voltage within ``low`` and ``high``, and that voltage."""
    n = _knots(step, low, high, scratch[0])
    surely = 0.0
    for j in range(n - 1):
        a, b = scratch[0, j], scratch[0, j + 1]
        _locate(step, 0.5 * (a + b))
        scratch[1, j], scratch[2, j], least = _bounds(step, a, b)
        surely = max(surely, least)
        if a < guess < b:
            scratch[2, j] = guess
    best = at = 0.0
    while True:
        j = 0
        for other in range(1, n - 1):
            if scratch[1, other] > scratch[1, j]:
                j = other
        if not scratch[1, j] > max(best, surely * (1.0 - _GAIN)):
            return best, at
        a, b = scratch[0, j], scratch[0, j + 1]
        _locate(step, 0.5 * (a + b))
        best, at = _climb(step, a, b, scratch[2, j], best, at, bypass_v)
        scratch[1, j] = 0.0


@njit(**_OPTIONS)
def _string_limit(step, s, limit, bypass_v):
    """The lowest voltage at which the string's module-level current is within ``limit``."""
    k = 0
    while k < step.switches[s] and step.switch[s, k] <= limit * (1.0 + _LIMIT_ROUNDING):
        k += 1
    if k == step.switches[s]:
        return -math.inf
    if k > 0 and limit <= step.switch[s, k - 1]:
        return step.bottom[s, k - 1]
    return _voltage(step, s, k, limit, bypass_v)[0]


@njit(**_OPTIONS)
def _input_limit(step, low, high, limit, bypass_v, knots):
    """The lowest voltage within ``low`` and ``high`` at which the input's current is within ``limit``, else inf."""
    reached = limit * (1.0 + _LIMIT_ROUNDING)
    _locate(step, low)
    if _total(step, low, bypass_v)[0] <= reached:
        return low
    _locate(step, high)
    if _total(step, high, bypass_v)[0] > reached:
        return math.inf
    # The current falls with the voltage: first the cell where it meets the limit, then the voltage.
    first, last = 0, _knots(step, low, high, knots) - 1
    while last - first > 1:
        middle = (first + last) // 2
        _locate(step, knots[middle])
        if _total(step, knots[middle], bypass_v)[0] <= reached:
            last = middle
        else:
            first = middle
    a, b = knots[first], knots[last]
    _locate(step, 0.5 * (a + b))
    # From here every point is on this cell.
    current, slope, _ = _total(step, b, bypass_v)
    for trial in range(200):
        if current >= limit * (1.0 - 1e-14) or b - a <= 1e-15 * b:
            break
        # The current is concave: a Newton step from a voltage above the one wanted stays above it.
        voltage = b - (current - limit) / slope if slope < 0.0 else a
        if not a < voltage < b or trial % 4 == 3:
            voltage = 0.5 * (a + b)
        found, found_slope, _ = _total(step, voltage, bypass_v)
        if found != found:
            return math.nan
        if found <= limit:
            b, current, slope = voltage, found, found_slope
        else:
            a = voltage
    return b


@njit(**_OPTIONS)
def _solve(strings, t, step, bypass_v, v_min, v_max, current_limit, string_limit, threshold, scratch):
    """One step's row of :func:`solve_inputs`."""
    lowest, highest = math.inf, 0.0
    best = weighted = 0.0
    for s in range(step.units.size):
        if not _prepare(strings, t, s, step, bypass_v):
            return math.nan, 0.0, math.nan, 0.0, math.nan, False
        if step.amps[s] > 0.0:
            lowest, highest = min(lowest, step.open_circuit[s]), max(highest, step.open_circuit[s])
            power = step.amps[s] * step.best_i[s] * step.best_v[s]
            best, weighted = best + power, weighted + power * step.best_v[s]
    if not highest > 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, False
    starts = lowest >= threshold
    if lowest < threshold <= highest:
        _locate(step, threshold)
        starts = _total(step, threshold, bypass_v)[0] >= 0.0
    guess = weighted / best if best > 0.0 else 0.0
    free, free_v = _highest(step, 0.0, highest, guess, bypass_v, scratch)
    # Each limit is a lowest or a highest voltage.
    low, high = max(v_min, 0.0), min(v_max, highest)
    if low > high or current_limit < 0.0 or string_limit < 0.0:
        return free, free_v, 0.0, 0.0, highest, starts
    if string_limit < math.inf:
        for s in range(step.units.size):
            if step.amps[s] > 0.0:
                low = max(low, _string_limit(step, s, string_limit / strings.scale[s, t], bypass_v))
    # Where the best point is allowed, the lowest voltage does not matter.
    if low <= high and (free_v > high or free > current_limit * free_v):
        low = _input_limit(step, low, high, current_limit, bypass_v, scratch[0])
    if low <= free_v <= high:
        return free, free_v, free, free_v, highest, starts
    if low != low:
        return free, free_v, low, 0.0, highest, starts
    if low > high:
        return free, free_v, 0.0, 0.0, highest, starts
    power, voltage = _highest(step, low, high, guess, bypass_v, scratch)
    return free, free_v, power, voltage, highest, starts


@njit(cache=True, nogil=True, error_model="numpy")
def solve_inputs(strings, bypass_v, v_min, v_max, current_limit, string_limit, threshold):
    """Each step's highest power and its voltage without limits, and the same two within them.

    Also the highest of the strings' open-circuit voltages, and whether the input can start.
    ``current_limit`` is the input's and ``string_limit`` each string's. The input can start where its
    open-circuit voltage reaches ``threshold``: there its strings together
    still give current. Power and voltage are 0 where nothing can be gained,
    as with a net reverse current.
    """
    count, steps, units = strings.weight.shape
    parts = strings.share.shape[4]
    step = _Step(
        units=np.zeros(count, np.int64),
        weight=np.zeros((count, units)),
        parts=np.zeros((count, units, 2), np.int64),
        part=np.zeros((count, units, 2, parts, 4)),
        limit=np.zeros((count, units, 2)),
        carries=np.zeros((count, units)),
        split=np.zeros((count, units, 3)),
        paired=np.zeros(count, np.bool_),
        saturation=np.zeros(count),
        series=np.zeros(count),
        diode=np.zeros(count),
        cable=np.zeros(count),
        amps=np.zeros(count),
        switches=np.zeros(count, np.int64),
        switch=np.zeros((count, units)),
        top=np.zeros((count, units)),
        bottom=np.zeros((count, units)),
        top_slope=np.zeros((count, units)),
        bottom_slope=np.zeros((count, units)),
        open_circuit=np.zeros(count),
        open_slope=np.zeros(count),
        best_v=np.zeros(count),
        best_i=np.zeros(count),
        place=np.zeros(count, np.int64),
        last=np.zeros((count, 4)),
    )
    # The knots, and each cell's bound and first voltage.
    scratch = np.zeros((3, 2 * count * units + 2))
    free, free_v, power, voltage = np.zeros(steps), np.zeros(steps), np.zeros(steps), np.zeros(steps)
    highest, starts = np.zeros(steps), np.zeros(steps, np.bool_)
    for t in range(steps):
        free[t], free_v[t], power[t], voltage[t], highest[t], starts[t] = _solve(
            strings, t, step, bypass_v, v_min, v_max, current_limit, string_limit, threshold, scratch
        )
    return free, free_v, power, voltage, highest, starts

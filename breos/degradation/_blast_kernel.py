"""One simulated day of each BLAST model, compiled, for the numba backend.

The vendored models in :mod:`breos.degradation.blast.models` stay the
reference. Each ``_day_*`` function below repeats one of them for one day on
plain numbers: the same operations in the same order on float64, so the
results are the same bits. ``tests/test_blast_kernel.py`` holds every model to
that.

Elementary functions are where a second implementation usually loses its last
bit. numpy evaluates ``exp``, ``log``, ``tanh`` and array powers with its own
vectorised code, chosen for the CPU at import, and that code and the C library
differ in the last digit. The kernels therefore call the very loops numpy
would run, through the function pointers in the public ``PyUFuncObject``
struct (see :func:`loop_table`). A power of a numpy *scalar*, on the other
hand, is the C library's ``pow`` in numpy, and so it is here
(:func:`_power_of_scalar`).

A day is a function of its inputs and of the cell array alone. It reads the
state from ``old``, writes the next state to ``new`` and returns a status:

``DAY_DONE``
    ``new`` holds the state after the day.
``DAY_OUT_OF_RANGE``
    An input lies outside a limit in ``limits``; nothing else was computed.
``DAY_FOR_REFERENCE``
    An input is invalid or a value is not finite. The caller runs the vendored
    model for the day instead, which raises or warns as it always did.

Importing this module requires Numba.
"""

from __future__ import annotations

import ctypes
import math
from typing import Any, Callable

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

DAY_DONE = 0
DAY_OUT_OF_RANGE = 1
DAY_FOR_REFERENCE = 2

# The cell array: the newest value of each stressor, then rates, states and
# outputs, the last three in the order of the model's own dictionaries.
STRESSOR_FIELDS = (
    "delta_t_days",
    "t_days",
    "delta_efc",
    "efc",
    "TdegK",
    "soc",
    "Ua",
    "dod",
    "Crate",
    "soc_low",
    "soc_high",
    "Cdis",
    "Cchg",
)
(
    _DELTA_T_DAYS,
    T_DAYS,
    _DELTA_EFC,
    EFC,
    _TDEGK,
    _SOC,
    _UA,
    _DOD,
    _CRATE,
    _SOC_LOW,
    _SOC_HIGH,
    _CDIS,
    _CCHG,
) = range(13)
RATES = 13
STATES = RATES + 6
OUTPUTS = STATES + 5
# How often the day divided a state by a zero rate. numpy warns there.
ZERO_RATES = OUTPUTS + 10
CELL_SIZE = ZERO_RATES + 1

# Positions in the limits array
N_LIMITS = 8

# Rows of the loop table: (function pointer, data pointer) per function, then
# a one that LLVM cannot see (see _power_of_scalar).
_EXP, _LOG, _TANH, _POWER, _NDTR = range(5)
_ONE = 10


class _UFuncObject(ctypes.Structure):
    """The start of ``PyUFuncObject`` in numpy's ``ufuncobject.h``, after the object header."""

    _fields_ = [
        ("nin", ctypes.c_int),
        ("nout", ctypes.c_int),
        ("nargs", ctypes.c_int),
        ("identity", ctypes.c_int),
        ("functions", ctypes.POINTER(ctypes.c_void_p)),
        ("data", ctypes.POINTER(ctypes.c_void_p)),
        ("ntypes", ctypes.c_int),
    ]


def _loop_pointers(ufunc: np.ufunc) -> tuple[int, int]:
    """Function and data pointer of a ufunc's float64 loop."""
    if not isinstance(ufunc, np.ufunc):
        # Another object's memory must not be read as a ufunc's.
        raise RuntimeError(f"{ufunc!r} is no numpy.ufunc")
    # The object header is 16 bytes, or more in a free-threaded build.
    struct = _UFuncObject.from_address(id(ufunc) + object.__basicsize__)
    if (struct.nin, struct.nout, struct.nargs, struct.ntypes) != (ufunc.nin, ufunc.nout, ufunc.nargs, ufunc.ntypes):
        raise RuntimeError(f"unexpected memory layout of numpy.ufunc {ufunc.__name__!r}")
    index = ufunc.types.index("d" * ufunc.nin + "->" + "d" * ufunc.nout)
    return struct.functions[index] or 0, (struct.data[index] or 0) if struct.data else 0


def loop_table() -> np.ndarray:
    """The float64 loops of the functions the models use, as the kernels take them.

    The addresses change from one process to the next, so they are an
    argument of the kernels and never part of the compiled code on disk.
    """
    from scipy import special

    # SciPy 2.0 wraps the public function; this module has the ufunc itself in every version.
    ndtr = getattr(getattr(special, "_ufuncs", None), "ndtr", special.ndtr)
    table = np.empty(_ONE + 1, dtype=np.int64)
    for row, ufunc in ((_EXP, np.exp), (_LOG, np.log), (_TANH, np.tanh), (_POWER, np.power), (_NDTR, ndtr)):
        function, data = _loop_pointers(ufunc)
        table[2 * row : 2 * row + 2] = np.array([function, data], dtype=np.uint64).astype(np.int64)
    table[_ONE] = 1
    return table


@intrinsic
def _call_loop(typingctx: Any, function: Any, data: Any, x: Any, exponent: Any, out: Any) -> Any:
    """Run a ufunc loop over contiguous ``x`` into ``out``.

    ``exponent`` is the scalar second operand of a loop with two, or None.
    """
    signature = types.void(types.int64, types.int64, x, exponent, out)
    binary = not isinstance(exponent, types.NoneType)

    def codegen(context: Any, builder: Any, sig: Any, args: Any) -> Any:
        from numba.np.arrayobj import make_array

        pointer = cgutils.voidptr_t
        intp = context.get_value_type(types.intp)
        x_array = make_array(sig.args[2])(context, builder, args[2])
        out_array = make_array(sig.args[4])(context, builder, args[4])
        operands = [(x_array.data, 8)]
        if binary:
            exponent_slot = cgutils.alloca_once_value(builder, args[3])
            operands.append((exponent_slot, 0))
        operands.append((out_array.data, 8))
        pointers = cgutils.alloca_once(builder, pointer, size=len(operands))
        strides = cgutils.alloca_once(builder, intp, size=len(operands))
        for position, (address, stride) in enumerate(operands):
            index = ir.Constant(ir.IntType(32), position)
            builder.store(builder.bitcast(address, pointer), builder.gep(pointers, [index]))
            builder.store(ir.Constant(intp, stride), builder.gep(strides, [index]))
        count = cgutils.alloca_once_value(builder, builder.extract_value(x_array.shape, 0))
        loop_type = ir.FunctionType(
            ir.VoidType(), [pointer.as_pointer(), intp.as_pointer(), intp.as_pointer(), pointer]
        )
        loop = builder.inttoptr(args[0], loop_type.as_pointer())
        builder.call(loop, [pointers, count, strides, builder.inttoptr(args[1], pointer)])
        return context.get_dummy_value()

    return signature, codegen


_compiled = njit(cache=True, fastmath=False, error_model="numpy")


# ---------------------------------------------------------------------------
# numpy's functions
# ---------------------------------------------------------------------------


@_compiled
def _loop_of_array(row, x, loops):
    out = np.empty(x.shape[0])
    _call_loop(loops[2 * row], loops[2 * row + 1], x, None, out)
    return out


@_compiled
def _exp(x, loops):
    return _loop_of_array(_EXP, x, loops)


@_compiled
def _tanh(x, loops):
    return _loop_of_array(_TANH, x, loops)


@_compiled
def _power(x, exponent, loops):
    """``x ** exponent`` for an array. numpy squares and takes roots for the exponents 2 and 0.5; write those out."""
    out = np.empty(x.shape[0])
    _call_loop(loops[2 * _POWER], loops[2 * _POWER + 1], x, float(exponent), out)
    return out


@_compiled
def _exp_of_scalar(x, loops):
    one = np.empty(1)
    one[0] = x
    return _loop_of_array(_EXP, one, loops)[0]


@_compiled
def _log_of_scalar(x, loops):
    one = np.empty(1)
    one[0] = x
    return _loop_of_array(_LOG, one, loops)[0]


@_compiled
def _power_of_scalar(x, exponent, loops):
    """``x ** exponent`` for a scalar: always the C library's ``pow``.

    The compiler would turn a literal exponent 2 or 0.5 into a product or a
    root, which can differ from ``pow`` in the last bit. The factor of one
    comes from outside the compiled code, so it cannot.
    """
    return math.pow(x, exponent * loops[_ONE])


@_compiled
def _pairwise_block(a, start, n):
    """numpy's sum of at most 128 values, in eight running totals."""
    if n < 8:
        total = 0.0
        for i in range(start, start + n):
            total += a[i]
        return total
    r0, r1, r2, r3 = a[start], a[start + 1], a[start + 2], a[start + 3]
    r4, r5, r6, r7 = a[start + 4], a[start + 5], a[start + 6], a[start + 7]
    end = n - n % 8
    for i in range(start + 8, start + end, 8):
        r0 += a[i]
        r1 += a[i + 1]
        r2 += a[i + 2]
        r3 += a[i + 3]
        r4 += a[i + 4]
        r5 += a[i + 5]
        r6 += a[i + 6]
        r7 += a[i + 7]
    total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    for i in range(start + end, start + n):
        total += a[i]
    return total


@_compiled
def _pairwise(a, n):
    """numpy's pairwise sum of the first ``n`` values of ``a``.

    numpy halves a longer array until the parts hold at most 128 values. The
    halving is a loop with its own stack here: a compiled function that calls
    itself crashes when Numba loads it from its cache on disk.
    """
    if n <= 128:
        return _pairwise_block(a, 0, n)
    starts, counts, sums = np.empty(128, np.int64), np.empty(128, np.int64), np.empty(64)
    starts[0], counts[0] = 0, n
    waiting, done = 1, 0
    while waiting:
        waiting -= 1
        start, count = starts[waiting], counts[waiting]
        if count == 0:  # both halves are summed
            done -= 1
            sums[done - 1] += sums[done]
        elif count <= 128:
            sums[done] = _pairwise_block(a, start, count)
            done += 1
        else:
            half = count // 2
            half -= half % 8
            counts[waiting] = 0
            starts[waiting + 1], counts[waiting + 1] = start + half, count - half
            starts[waiting + 2], counts[waiting + 2] = start, half
            waiting += 3
    return sums[0]


@_compiled
def _mean(a):
    n = a.shape[0]
    return _pairwise(a, n) / n


@_compiled
def _trapezoid(y, x):
    n = y.shape[0] - 1
    area = np.empty(n)
    for i in range(n):
        area[i] = (x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0
    return _pairwise(area, n)


@_compiled
def _time_mean(y, t_secs):
    return _trapezoid(y, t_secs) / (t_secs[-1] - t_secs[0])


@_compiled
def _interpolate(x, curve):
    """``np.interp(x, curve[0], curve[1])`` for finite ``x``."""
    xp, fp = curve[0], curve[1]
    last = xp.shape[0] - 1
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        value = x[i]
        if value < xp[0]:
            out[i] = fp[0]
        elif value >= xp[last]:
            out[i] = fp[last]
        else:
            low, high = 0, last
            while high - low > 1:
                middle = (low + high) // 2
                if value >= xp[middle]:
                    low = middle
                else:
                    high = middle
            if xp[low] == value:
                out[i] = fp[low]
            else:
                out[i] = (fp[low + 1] - fp[low]) / (xp[low + 1] - xp[low]) * (value - xp[low]) + fp[low]
    return out


# ---------------------------------------------------------------------------
# BatteryDegradationModel: state updates and stressors
# ---------------------------------------------------------------------------


@_compiled
def _before_zero(y0, dy):
    """``dy``, cut where it would carry the state across zero; NaN if any of it overflows."""
    sign = (y0 + dy) * y0
    if not math.isfinite(sign):
        return np.nan
    return -y0 if sign < 0 else dy


@_compiled
def _power_state(y0, dx, k, p, new, loops):
    """The change of a power-law state, or NaN where numpy would warn of an overflow.

    An infinite step on the way can still end in a finite change. The NaN
    leaves such a day to the vendored model, warning included.
    """
    if dx == 0:
        return 0.0
    if y0 == 0:
        return k * _power_of_scalar(dx, p, loops) / dx * dx
    ratio = y0 / k
    if k == 0:
        new[ZERO_RATES] += 1.0
    elif not math.isfinite(ratio):
        return np.nan
    if ratio > 0:
        dydx = k * p * _power_of_scalar(ratio, (p - 1) / p, loops)
    else:
        dydx = k * _power_of_scalar(dx, p, loops) / dx
    return _before_zero(y0, dydx * dx)


@_compiled
def _power_b_state(y0, dx, k, p, loops):
    if dx == 0:
        return 0.0
    if y0 == 0:
        return _power_of_scalar(k * dx, p, loops) / dx * dx
    if y0 > 0:
        z = _power_of_scalar(y0, 1 / p, loops) / k
        dydx = p * _power_of_scalar(k * z, p, loops) / z
    else:
        dydx = _power_of_scalar(k * dx, p, loops) / dx
    return _before_zero(y0, dydx * dx)


@_compiled
def _sigmoid_state(y0, dx, y_inf, k, p, loops):
    if dx == 0:
        return 0.0
    if y0 == 0:
        growth = _exp_of_scalar(_power_of_scalar(k * dx, p, loops), loops)
        if not math.isfinite(growth):
            return np.nan  # numpy warns of the overflow; leave the day to the reference
        return 2 * y_inf * (1 / 2 - 1 / (1 + growth)) / dx * dx
    if y0 >= y_inf:
        return 0.0
    x_inv = (1 / k) * _power_of_scalar(_log_of_scalar(-(2 * y_inf / (y0 - y_inf)) - 1, loops), 1 / p, loops)
    z = _power_of_scalar(k * x_inv, p, loops)
    exp_z = _exp_of_scalar(z, loops)
    slope = x_inv * _power_of_scalar(exp_z + 1, 2.0, loops)
    dy = (2 * y_inf * p * exp_z * z) / slope * dx
    if not (math.isfinite(slope) and math.isfinite(dy)):
        return np.nan
    if dy > y_inf - y0:
        dy = y_inf - y0
    return dy


@_compiled
def _anode_potential(soc, new, loops):
    xa = 8.5 * 10**-3 + soc * (0.78 - 8.5 * 10**-3)
    ua = (
        0.6379
        + 0.5416 * _exp(-305.5309 * xa, loops)
        + 0.044 * _tanh(-1 * (xa - 0.1958) / 0.1088, loops)
        - 0.1978 * _tanh((xa - 1.0571) / 0.0854, loops)
        - 0.6875 * _tanh((xa + 0.0117) / 0.0529, loops)
        - 0.0175 * _tanh((xa - 0.5692) / 0.0875, loops)
    )
    new[_UA] = _mean(ua)
    return ua


@_compiled
def _mean_rate(rates, dt, sign):
    """Time-weighted mean of the C-rates of one sign, as the models with separate charge and discharge rates take it.

    ``np.trapezoid`` over the elapsed time of the steps of that sign alone.
    """
    chosen = np.empty(rates.shape[0])
    elapsed = np.empty(rates.shape[0])
    n = 0
    total = 0.0
    for i in range(rates.shape[0]):
        if rates[i] * sign > 0:
            total += dt[i]
            chosen[n] = rates[i]
            elapsed[n] = total
            n += 1
    if n > 1:
        return _trapezoid(chosen[:n], elapsed[:n]) / (elapsed[n - 1] - elapsed[0])
    if n == 1:
        return chosen[0]
    return 0.0


@_compiled
def _begin_day(step_seconds, start_soc, start_temperature_c, soc_day, temperature_day, limits, old, new, loops):
    """Check the day as :func:`breos.degradation.engine.build_endpoint_day` does and take its stressors.

    Returns the status and the endpoint grid: time in seconds, SOC and
    absolute temperature.
    """
    n = soc_day.shape[0]
    t_secs = np.empty(n + 1)
    soc = np.empty(n + 1)
    kelvin = np.empty(n + 1)
    status = DAY_DONE
    if not (n > 0 and temperature_day.shape[0] == n and step_seconds > 0 and math.isfinite(n * step_seconds)):
        return DAY_FOR_REFERENCE, t_secs, soc, kelvin
    valid = True
    t_low = t_high = start_temperature_c
    low = high = start_soc
    # Written element by element: assigning to a slice takes a second to compile.
    for i in range(n + 1):
        soc[i] = soc_day[i - 1] if i else start_soc
        kelvin[i] = temperature_day[i - 1] if i else start_temperature_c
        t_secs[i] = i * step_seconds
        valid = valid and math.isfinite(soc[i]) and math.isfinite(kelvin[i])
        low, high = min(low, soc[i]), max(high, soc[i])
        t_low, t_high = min(t_low, kelvin[i]), max(t_high, kelvin[i])
        kelvin[i] += 273.15
    if not valid or low < -1e-12 or high > 1 + 1e-12:
        return DAY_FOR_REFERENCE, t_secs, soc, kelvin

    # Stressors, as BatteryDegradationModel._extract_stressors
    health = old[OUTPUTS]
    delta_t_days = t_secs[n] / 86400 - t_secs[0] / 86400
    moved = np.empty(n + 1)
    moved[0] = 0.0
    rates = np.empty(n)
    abs_rates = np.empty(n)
    dt = np.empty(n)
    days = np.empty(n)
    fastest_charge = fastest_discharge = 0.0
    for i in range(n):
        step = soc[i + 1] - soc[i]
        moved[i + 1] = abs(step)
        dt[i] = t_secs[i + 1] - t_secs[i]
        rate = step / (dt[i] / 3600.0)
        fastest_charge, fastest_discharge = max(fastest_charge, rate), max(fastest_discharge, -rate)
        rates[i] = 0.0 if abs(rate) < 1e-2 else rate
        rate = abs(step / (t_secs[i + 1] / 3600 - t_secs[i] / 3600))
        abs_rates[i] = 0.0 if rate < 1e-2 else rate
        days[i] = t_secs[i + 1] / 86400
    depth = high - low
    if (
        t_low < limits[0]
        or t_high > limits[1]
        or low < limits[2]
        or high > limits[3]
        or (depth > 1e-12 and (depth < limits[4] or depth > limits[5]))
        or fastest_charge > limits[6]
        or fastest_discharge > limits[7]
    ):
        status = DAY_OUT_OF_RANGE

    delta_efc = _pairwise(moved, n + 1) / 2 * health
    for i in range(CELL_SIZE):
        new[i] = 0.0
    new[_DELTA_T_DAYS] = delta_t_days
    new[T_DAYS] = old[T_DAYS] + delta_t_days
    new[_DELTA_EFC] = delta_efc
    new[EFC] = old[EFC] + delta_efc
    new[_TDEGK] = _mean(kelvin)
    new[_SOC] = _mean(soc)
    new[_DOD] = depth
    new[_CRATE] = _trapezoid(abs_rates, days) / delta_t_days * health
    new[_SOC_LOW] = low
    new[_SOC_HIGH] = high
    new[_CDIS] = abs(_mean_rate(rates, dt, -1.0)) * health
    new[_CCHG] = _mean_rate(rates, dt, 1.0) * health
    return status, t_secs, soc, kelvin


@_compiled
def _end_day(old, new, changes, scalar):
    """Add the first state changes, each scaled by the model's degradation scalar."""
    for i in range(len(changes)):
        new[STATES + i] = old[STATES + i] + scalar * changes[i]


@_compiled
def _five_states(new):
    return new[STATES], new[STATES + 1], new[STATES + 2], new[STATES + 3], new[STATES + 4]


@_compiled
def _two_loss_outputs(new):
    """``q``, ``q_t`` and ``q_EFC`` of a model whose first two states are its two losses."""
    loss_t, loss_efc = new[STATES], new[STATES + 1]
    new[OUTPUTS] = 1 - loss_t - loss_efc
    new[OUTPUTS + 1] = 1 - loss_t
    new[OUTPUTS + 2] = 1 - loss_efc


@_compiled
def _status(new):
    for value in new:
        if not math.isfinite(value):
            return DAY_FOR_REFERENCE
    return DAY_DONE


# ---------------------------------------------------------------------------
# The models. Compare each with ``update_rates``, ``update_states`` and
# ``update_outputs`` of the vendored class.
# ---------------------------------------------------------------------------


@_compiled
def _day_lfp_gr_250ah(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    p1, p2, p3, pcal, p4, p5, p6, p7, p8, pcyc = p
    dod, crate = new[_DOD], new[_CRATE]
    ua = _anode_potential(soc, new, loops)
    kcal = abs(p1) * _exp(p2 / T, loops) * _exp(p3 * ua / T, loops)
    kcyc = (p4 + p5 * dod + p6 * crate) * (_exp(p7 / T, loops) + _exp(-p8 / T, loops))
    kcal, kcyc = _time_mean(kcal, t), _time_mean(kcyc, t)
    new[RATES], new[RATES + 1] = kcal, kcyc
    changes = (
        _power_state(old[STATES], new[_DELTA_T_DAYS], kcal, pcal, new, loops),
        _power_state(old[STATES + 1], new[_DELTA_EFC], kcyc, pcyc, new, loops),
    )
    _end_day(old, new, changes, scalar)
    _two_loss_outputs(new)
    return _status(new)


@_compiled
def _skew_normal(x_prime, skew, loops):
    pdf = _exp(-(x_prime * x_prime) / 2.0, loops) / np.sqrt(2 * np.pi)
    return 2 * pdf * _loop_of_array(_NDTR, skew * x_prime, loops)


@_compiled
def _day_lfp_gr_sonymurata(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    q2, q1_b0, q1_b1, q1_b2, q3_b0, q3_b1, q3_b2, q3_b3, q3_b4, q8, q9 = p[:11]
    q7_b0, q7_soc_skew, q7_soc_width, q7_dod_skew, q7_dod_width, q7_dod_growth, q6, q5_b0, q5_b1, q5_b2 = p[11:21]
    k_ref_r_cal, ea_r_cal, c_r_cal, d_r_cal, a_r_cyc, b_r_cyc, c_r_cyc, d_r_cyc = p[21:]
    dod, crate, delta_t_days, delta_efc = new[_DOD], new[_CRATE], new[_DELTA_T_DAYS], new[_DELTA_EFC]
    ua = _anode_potential(soc, new, loops)
    root = np.sqrt(ua)
    third, quarter = _power(ua, 1 / 3, loops), _power(ua, 1 / 4, loops)
    cube = _power(T, 3.0, loops)
    q1 = np.abs(q1_b0 * _exp(q1_b1 * (1 / (T * T)) * root, loops) * _exp(q1_b2 * (1 / T) * root, loops))
    q3 = np.abs(
        q3_b0
        * _exp(q3_b1 * (1 / _power(T, 4.0, loops)) * third, loops)
        * _exp(q3_b2 * cube * quarter, loops)
        * _exp(q3_b3 * (1 / cube) * third, loops)
        * _exp(q3_b4 * (T * T) * quarter, loops)
    )
    q5 = abs(
        q5_b0
        + q5_b1 * dod
        + q5_b2 * _exp_of_scalar(_power_of_scalar(dod, 2.0, loops) * _power_of_scalar(crate, 3.0, loops), loops)
    )
    dod_prime = np.empty(1)
    dod_prime[0] = (dod - 0.5) / q7_dod_width
    q7 = np.abs(
        q7_b0
        * _skew_normal((soc - 0.5) / q7_soc_width, q7_soc_skew, loops)
        * _skew_normal(dod_prime, q7_dod_skew, loops)[0]
        * (2 * (1 / 2 - 1 / (1 + _exp_of_scalar(q7_dod_growth * dod, loops))))
    )
    k_temp = k_ref_r_cal * _exp((-ea_r_cal / 8.3144) * (1 / T - 1 / 298.15), loops)
    k_soc = c_r_cal * _power(soc - 0.5, 3.0, loops) + d_r_cal
    k_crate = a_r_cyc * crate + b_r_cyc
    k_dod = c_r_cyc * _power_of_scalar(dod - 0.5, 3.0, loops) + d_r_cyc
    q1, q3, q7 = _time_mean(q1, t), _time_mean(q3, t), _time_mean(q7, t)
    r_kcal = _time_mean(k_temp, t) * _time_mean(k_soc, t)
    r_kcyc = k_crate * k_dod
    for i, rate in enumerate((q1, q3, q5, q7, r_kcal, r_kcyc)):
        new[RATES + i] = rate
    break_in = 0.0
    if delta_efc / delta_t_days > 3:
        break_in = _sigmoid_state(old[STATES + 2], delta_efc, q7, q8, q9, loops)
    changes = (
        _sigmoid_state(old[STATES], delta_t_days, q1, q2, q3, loops),
        _power_b_state(old[STATES + 1], delta_efc, q5, q6, loops),
        break_in,
    )
    _end_day(old, new, changes, scalar)
    new[STATES + 3] = old[STATES + 3] + scalar * r_kcal * delta_t_days * 86400
    new[STATES + 4] = old[STATES + 4] + scalar * r_kcyc * delta_efc / 100
    lli_t, lli_efc, break_in_efc, gain_t, gain_efc = _five_states(new)
    new[OUTPUTS] = 1 - lli_t - lli_efc - break_in_efc
    new[OUTPUTS + 1] = 1 - lli_t
    new[OUTPUTS + 2] = 1 - lli_efc
    new[OUTPUTS + 3] = 1 - break_in_efc
    new[OUTPUTS + 4] = 1 + gain_t + gain_efc
    new[OUTPUTS + 5] = 1 + gain_t
    new[OUTPUTS + 6] = 1 + gain_efc
    return _status(new)


@_compiled
def _day_lmo_gr_nissanleaf(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    qcal_a, qcal_b, qcal_c, qcal_p, qcyc_a, qcyc_p = p
    k_cal = _time_mean(qcal_a * _exp(qcal_b / T, loops) * _exp(qcal_c * soc / T, loops), t)
    new[RATES] = k_cal
    changes = (
        _power_state(old[STATES], new[_DELTA_T_DAYS], k_cal, qcal_p, new, loops),
        _power_state(old[STATES + 1], new[_DELTA_EFC], qcyc_a, qcyc_p, new, loops),
    )
    _end_day(old, new, changes, scalar)
    _two_loss_outputs(new)
    new[OUTPUTS + 3] = 0.7 * new[OUTPUTS]
    return _status(new)


@_compiled
def _day_schmalstieg_two_loss(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    """nca_gr_panasonic_3ah and nmc811_grsi_lgmj1_4ah: one set of equations, two sets of parameters."""
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    qcal_a, qcal_b, qcal_c, qcal_p, qcyc_a, qcyc_b, qcyc_c, qcyc_d, qcyc_e, qcyc_p = p
    dod, crate = new[_DOD], new[_CRATE]
    k_cal = qcal_a * _exp(qcal_b / T, loops) * _exp(qcal_c * soc / T, loops)
    k_cyc = (qcyc_a + qcyc_b * crate + qcyc_c * dod) * (_exp(qcyc_d / T, loops) + _exp(-qcyc_e / T, loops))
    k_cal, k_cyc = _time_mean(k_cal, t), _time_mean(k_cyc, t)
    new[RATES], new[RATES + 1] = k_cal, k_cyc
    changes = (
        _power_state(old[STATES], new[_DELTA_T_DAYS], k_cal, qcal_p, new, loops),
        _power_state(old[STATES + 1], new[_DELTA_EFC], k_cyc, qcyc_p, new, loops),
    )
    _end_day(old, new, changes, scalar)
    _two_loss_outputs(new)
    return _status(new)


@_compiled
def _day_nca_grsi_sonymurata(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    q2, q1_b0, q1_b1, q1_b2, p_cal_b0, p_cal_b1, p_cal_b2, p_cal_b3, q4 = p[:9]
    q3_b0, q3_b1, q3_b2, q3_b3, p_cyc_b0, p_cyc_b1, p_cyc_b2, p_cyc_b3, p_cyc_b4, p_cyc_b5 = p[9:]
    dod_root = _power_of_scalar(new[_DOD], 0.5, loops)
    low, high, cdis, cchg = new[_SOC_LOW], new[_SOC_HIGH], new[_CDIS], new[_CCHG]
    cchg_root, cdis_root = _power_of_scalar(cchg, 0.5, loops), _power_of_scalar(cdis, 0.5, loops)
    T_n = T / (273.15 + 45)
    ua_n = _anode_potential(soc, new, loops) / 0.123
    square, cube = T_n * T_n, _power(T_n, 3.0, loops)
    kcal = (
        q1_b0
        * _exp(q1_b1 * square * (1 / _power(ua_n, 1 / 3, loops)), loops)
        * _exp(q1_b2 * square * (1 / np.sqrt(ua_n)), loops)
    )
    pcal = (
        p_cal_b0
        * _exp(p_cal_b1 * cube, loops)
        * _exp(p_cal_b2 * cube * _power(soc, 3.0, loops), loops)
        * _exp(p_cal_b3 * square * (1 / _power(ua_n, 3.0, loops)), loops)
    )
    kcyc = (
        q3_b0
        + q3_b1 * cchg_root * (1 / cube) * soc
        + q3_b2 * _exp(cchg_root * (1 / cube) * soc, loops)
        + q3_b3 * _exp(cdis * (1 / cube) * np.sqrt(soc), loops)
    )
    pcyc = np.abs(
        p_cyc_b0
        + p_cyc_b1 * _exp(cdis * (1 / cube) * _power_of_scalar(high, 0.5, loops), loops)
        + p_cyc_b2 * _exp(dod_root * cchg_root * cube * _power_of_scalar(low, 2.0, loops), loops)
        + p_cyc_b3 * square * low
        + p_cyc_b4 * dod_root * cdis_root * (1 / T_n) * cchg_root
        + p_cyc_b5 * _exp(dod_root * _power_of_scalar(cchg, 3.0, loops) * T_n * cdis_root, loops)
    )
    kcal, pcal, kcyc, pcyc = _time_mean(kcal, t), _time_mean(pcal, t), _time_mean(kcyc, t), _time_mean(pcyc, t)
    if not math.isfinite(kcyc):
        return DAY_FOR_REFERENCE
    kcyc = max(kcyc, 0.15)
    if kcyc == 1.5:
        return DAY_FOR_REFERENCE  # the vendored model prints a line
    for i, rate in enumerate((kcal, pcal, kcyc, pcyc)):
        new[RATES + i] = rate
    changes = (
        _sigmoid_state(old[STATES], new[_DELTA_T_DAYS] / 5e3, kcal, q2, pcal, loops),
        _sigmoid_state(old[STATES + 1], new[_DELTA_EFC] / 1e5, kcyc, q4, pcyc, loops),
    )
    _end_day(old, new, changes, scalar)
    _two_loss_outputs(new)
    return _status(new)


@_compiled
def _day_nmc111_gr_kokam(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    q1_0, q1_1, q1_2, q2, q3_0, q3_1, q3_2, q4, q5_0, q5_1, p_lam, r1, r2, r3, r4, r5, r6 = p
    dod, delta_t_days, delta_efc = new[_DOD], new[_DELTA_T_DAYS], new[_DELTA_EFC]
    T_n = T / (273.15 + 35)
    ua_n = _anode_potential(soc, new, loops) / 0.123
    q1 = q1_0 * _exp(q1_1 * (1 / T_n), loops) * _exp(q1_2 * (ua_n / T_n), loops)
    depth_factor = _exp_of_scalar(q3_2 * _exp_of_scalar(_power_of_scalar(dod, 2.0, loops), loops), loops)
    q3 = q3_0 * _exp(q3_1 * (1 / T_n), loops) * depth_factor
    q5 = q5_0 + q5_1 * ((T - 273.15) - 55) * dod * (new[_SOC] / 0.6)
    q1, q3, q5 = _time_mean(q1, t), _time_mean(q3, t), _time_mean(q5, t)
    new[RATES], new[RATES + 1], new[RATES + 2] = q1, q3, q5
    changes = (
        _power_state(old[STATES], delta_t_days, q1, q2, new, loops),
        _power_state(old[STATES + 1], delta_efc, q3, q4, new, loops),
        _sigmoid_state(old[STATES + 2], delta_efc, 1.0, 1 / q5, p_lam, loops),
        _power_state(old[STATES + 3], delta_t_days, r1 * q1, r2, new, loops),
        _power_state(old[STATES + 4], delta_efc, r3 * q3, r4, new, loops),
    )
    _end_day(old, new, changes, scalar)
    lli_t, lli_efc, lam, gain_t, gain_efc = _five_states(new)
    q_lli = 1 - lli_t - lli_efc
    q_lam = 1.01 - lam
    r_lli = 1 + gain_t + gain_efc
    r_lam = r5 + r6 * (1 / q_lam)
    outputs = (
        min(q_lli, q_lam),
        q_lli,
        1 - lli_t,
        1 - lli_efc,
        q_lam,
        max(r_lli, r_lam),
        r_lli,
        1 + gain_t,
        1 + gain_efc,
        r_lam,
    )
    for i, value in enumerate(outputs):
        new[OUTPUTS + i] = value
    return _status(new)


@_compiled
def _day_nmc111_gr_sanyo(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    qcal_a, qcal_b, qcal_c, qcal_p, qcyc_a, qcyc_b, qcyc_c, qcyc_d, qcyc_p = p[:9]
    rcal_a, rcal_b, rcal_c, rcal_p, rcyc_a, rcyc_b, rcyc_c, rcyc_d, cap = p[9:]
    dod, delta_t_days = new[_DOD], new[_DELTA_T_DAYS]
    voltage = _interpolate(soc, curve)
    v_rms = math.sqrt(_mean(voltage * voltage))
    alpha_cap = _time_mean((qcal_a * voltage + qcal_b) * 1e6 * _exp(qcal_c / T, loops), t)
    alpha_res = _time_mean((rcal_a * voltage + rcal_b) * 1e5 * _exp(rcal_c / T, loops), t)
    beta_cap = qcyc_a * _power_of_scalar(v_rms - qcyc_b, 2.0, loops) + qcyc_c + qcyc_d * dod
    beta_res = rcyc_a * _power_of_scalar(v_rms - rcyc_b, 2.0, loops) + rcyc_c + rcyc_d * dod
    for i, rate in enumerate((alpha_cap, beta_cap, alpha_res, beta_res)):
        new[RATES + i] = rate
    ah_throughput = new[_DELTA_EFC] * 2 * cap
    changes = (
        _power_state(old[STATES], delta_t_days, alpha_cap, qcal_p, new, loops),
        _power_state(old[STATES + 1], ah_throughput, beta_cap, qcyc_p, new, loops),
        _power_state(old[STATES + 2], delta_t_days, alpha_res, rcal_p, new, loops),
    )
    _end_day(old, new, changes, scalar)
    new[STATES + 3] = old[STATES + 3] + scalar * beta_res * ah_throughput
    _two_loss_outputs(new)
    gain_t, gain_efc = new[STATES + 2], new[STATES + 3]
    new[OUTPUTS + 3] = 1 + gain_t + gain_efc
    new[OUTPUTS + 4] = 1 + gain_t
    new[OUTPUTS + 5] = 1 + gain_efc
    return _status(new)


@_compiled
def _arrhenius(kelvin, activation_energy, loops):
    return _exp_of_scalar(-(activation_energy / 8.3144) * ((1 / kelvin) - (1 / 298.15)), loops)


@_compiled
def _day_nmc622_gr_denso(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, _, _ = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    b1t_ea, b1t_0, b1t_1, b1t_2, b1t_3, b1t_4, b1t_5 = p[:7]
    b1n_ea_1, b1n_0, b1n_1, b1n_2, b1n_3, b1n_ea_2, b1n_4 = p[7:14]
    T, soc, dod, delta_efc = new[_TDEGK], new[_SOC], new[_DOD], new[_DELTA_EFC]
    c_rate = new[_CRATE] if new[_CCHG] == 0 else new[_CCHG]
    stress = _power_of_scalar(dod * c_rate, 0.5, loops)
    b1t = _arrhenius(T, b1t_ea, loops) * (
        b1t_0
        + b1t_1 * soc
        + b1t_2 * _power_of_scalar(soc, 2.0, loops)
        + b1t_3 * _power_of_scalar(soc, 3.0, loops)
        + b1t_4 * soc * T
        + b1t_5 * max(0.0, T - 328.15)
    )
    b1n = max(0.0, b1n_0 * _arrhenius(T, b1n_ea_1, loops) * stress * (1 + b1n_1 * soc) + b1n_2) + b1n_3 * _arrhenius(
        T, b1n_ea_2, loops
    ) * _power_of_scalar(dod, 6.0, loops)
    new[RATES], new[RATES + 1] = b1t, b1n
    dq_efc = scalar * _power_state(old[STATES + 1], delta_efc, b1t * b1n * b1n_4, 0.5, new, loops)
    if dq_efc > 1e-2:
        dq_efc = 5e-4 * delta_efc
    new[STATES] = old[STATES] + scalar * _power_state(old[STATES], new[_DELTA_T_DAYS], b1t, 0.5, new, loops)
    new[STATES + 1] = old[STATES + 1] + dq_efc
    new[STATES + 2], new[STATES + 3] = old[STATES + 2], old[STATES + 3]
    _two_loss_outputs(new)
    break_in = new[STATES + 2] + new[STATES + 3]
    new[OUTPUTS] = 1 - new[STATES] - new[STATES + 1] - break_in
    new[OUTPUTS + 3] = 1 - break_in
    return _status(new)


@_compiled
def _day_nmc811_grsi_lgm50(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    p_cal, q1_b0, q1_b1, q1_b2, q1_b3, q1_b4, p_cyc, q3_b0, q3_b1, q3_b2 = p
    # This model takes the magnitude after the health, so a negative capacity cannot turn the sign.
    new[_CDIS] = cdis = abs(new[_CDIS])
    T_n = T / (273.15 + 35)
    ua_n = _anode_potential(soc, new, loops) / 0.123
    cube = _power(T_n, 3.0, loops)
    k_cal = (
        q1_b0
        + q1_b1 * _exp(cube * (1 / _power(ua_n, 1 / 3, loops)), loops)
        + q1_b2 * cube * (1 / np.sqrt(ua_n))
        + q1_b3 * _exp((1 / (T_n * T_n)) * np.sqrt(soc), loops)
        + q1_b4 * _exp(_power(soc, 3.0, loops), loops)
    )
    k_cyc = (
        q3_b0
        * _exp_of_scalar(q3_b1 * _power_of_scalar(cdis, 3.0, loops), loops)
        * _exp(q3_b2 * cube * _power_of_scalar(cdis, 0.5, loops), loops)
    )
    k_cal, k_cyc = _time_mean(k_cal, t), _time_mean(k_cyc, t)
    new[RATES], new[RATES + 1] = k_cal, k_cyc
    changes = (
        _power_state(old[STATES], new[_DELTA_T_DAYS] / 1e4, k_cal, p_cal, new, loops),
        _power_state(old[STATES + 1], new[_DELTA_EFC] / 1e4, k_cyc, p_cyc, new, loops),
    )
    _end_day(old, new, changes, scalar)
    _two_loss_outputs(new)
    return _status(new)


@_compiled
def _day_nmc_gr_50ah_b1(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    p1, p2, pcal, p3, p4, pcyc = p
    dod, crate = new[_DOD], new[_CRATE]
    T_n = T / (273.15 + 35)
    ua_n = _anode_potential(soc, new, loops) / 0.123
    cube = _power(T_n, 3.0, loops)
    kcal = p1 * _exp(p2 * (1 / cube) * _power(ua_n, 1 / 3, loops), loops)
    cycling = _power_of_scalar(dod, 2.0, loops) * cube * _power_of_scalar(crate, 0.5, loops)
    kcyc = np.abs(p3 * _power(cycling, p4, loops))
    kcal, kcyc = _time_mean(kcal, t), _time_mean(kcyc, t)
    new[RATES], new[RATES + 1] = kcal, kcyc
    changes = (
        _power_state(old[STATES], new[_DELTA_T_DAYS] / 1e4, kcal, pcal, new, loops),
        _power_state(old[STATES + 1], new[_DELTA_EFC] / 1e5, kcyc, pcyc, new, loops),
    )
    _end_day(old, new, changes, scalar)
    _two_loss_outputs(new)
    return _status(new)


@_compiled
def _day_nmc_gr_50ah_b2(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    p1, p2, pcal, p3, p4, p5, p6, pcyc = p
    dod, crate = new[_DOD], new[_CRATE]
    crate_root = _power_of_scalar(crate, 0.5, loops)
    T_n = T / (273.15 + 35)
    ua_n = _anode_potential(soc, new, loops) / 0.123
    cube = _power(T_n, 3.0, loops)
    kcal = p1 * _exp(p2 * (1 / cube) * _power(ua_n, 1 / 3, loops), loops)
    kcyc = (
        p3
        * _power(dod * (1 / cube) * crate_root, p4, loops)
        * _exp(p5 * dod * (1 / (T_n * T_n)) * crate_root, loops)
        * _exp(p6 * _power_of_scalar(dod, 2.0, loops) * (1 / cube) * crate, loops)
    )
    kcal, kcyc = _time_mean(kcal, t), _time_mean(kcyc, t)
    new[RATES], new[RATES + 1] = kcal, kcyc
    changes = (
        _power_state(old[STATES], new[_DELTA_T_DAYS] / 1e4, kcal, pcal, new, loops),
        _power_state(old[STATES + 1], new[_DELTA_EFC] / 1e4, kcyc, pcyc, new, loops),
    )
    _end_day(old, new, changes, scalar)
    _two_loss_outputs(new)
    return _status(new)


@_compiled
def _day_nmc_gr_75ah_a(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    p1, p2, pcal, p3, p4, p5, p6, pcyc = p
    dod_root, crate = _power_of_scalar(new[_DOD], 0.5, loops), new[_CRATE]
    T_n = T / (273.15 + 35)
    ua_n = _anode_potential(soc, new, loops) / 0.123
    cube = _power(T_n, 3.0, loops)
    kcal = p1 * _exp(p2 * cube * (1 / _power(ua_n, 1 / 3, loops)), loops)
    kcyc = np.abs(
        p3
        + p4 * cube * dod_root
        + p5 * _exp((1 / np.sqrt(T_n)) * _power_of_scalar(crate, 2.0, loops), loops)
        + p6 * _exp(dod_root * (T_n * T_n) * _power_of_scalar(crate, 0.5, loops), loops)
    )
    kcal, kcyc = _time_mean(kcal, t), _time_mean(kcyc, t)
    new[RATES], new[RATES + 1] = kcal, kcyc
    changes = (
        _power_state(old[STATES], new[_DELTA_T_DAYS] / 1e3, kcal, pcal, new, loops),
        _power_state(old[STATES + 1], new[_DELTA_EFC] / 1e4, kcyc, pcyc, new, loops),
    )
    _end_day(old, new, changes, scalar)
    _two_loss_outputs(new)
    return _status(new)


@_compiled
def _day_nmc_lto(step_s, soc0, temp0, soc_day, temp_day, limits, p, scalar, curve, loops, old, new):
    status, t, soc, T = _begin_day(step_s, soc0, temp0, soc_day, temp_day, limits, old, new, loops)
    if status != DAY_DONE:
        return status
    alpha_0, alpha_1, alpha_2, alpha_p, beta_0, beta_1, beta_2, beta_p = p[:8]
    gamma_0, gamma_1, gamma_2, gamma_3, gamma_p = p[8:]
    dod, crate, delta_t_days = new[_DOD], new[_CRATE], new[_DELTA_T_DAYS]
    T_n = T / (273.15 + 45)
    alpha = alpha_0 * _exp(alpha_1 / T_n, loops) * _exp(alpha_2 * soc / T_n, loops)
    beta = beta_0 * _exp(beta_1 / T_n, loops) * _exp(beta_2 * soc / T_n, loops)
    gamma = (gamma_0 + gamma_1 * crate + gamma_2 * _power_of_scalar(dod, 3.0, loops)) * _exp(gamma_3 / T_n, loops)
    alpha, beta, gamma = _time_mean(alpha, t), _time_mean(beta, t), _time_mean(gamma, t)
    new[RATES], new[RATES + 1], new[RATES + 2] = alpha, beta, gamma
    changes = (
        _power_state(old[STATES], delta_t_days, beta, beta_p, new, loops),
        _power_state(old[STATES + 1], delta_t_days, alpha, alpha_p, new, loops),
        _power_state(old[STATES + 2], new[_DELTA_EFC], gamma, gamma_p, new, loops),
    )
    _end_day(old, new, changes, scalar)
    loss_t, gain_t, loss_efc = new[STATES], new[STATES + 1], new[STATES + 2]
    new[OUTPUTS] = 1 - loss_t + gain_t - loss_efc
    new[OUTPUTS + 1] = 1 - loss_t
    new[OUTPUTS + 2] = 1 + gain_t
    new[OUTPUTS + 3] = 1 - loss_efc
    return _status(new)


DAY_KERNELS: dict[str, Callable[..., int]] = {
    "lfp_gr_250ah_prismatic": _day_lfp_gr_250ah,
    "lfp_gr_sonymurata_3ah": _day_lfp_gr_sonymurata,
    "lmo_gr_nissanleaf_66ah_2nd": _day_lmo_gr_nissanleaf,
    "nca_gr_panasonic_3ah": _day_schmalstieg_two_loss,
    "nca_grsi_sonymurata_2p5ah": _day_nca_grsi_sonymurata,
    "nmc111_gr_kokam_75ah": _day_nmc111_gr_kokam,
    "nmc111_gr_sanyo_2ah": _day_nmc111_gr_sanyo,
    "nmc622_gr_denso_50ah": _day_nmc622_gr_denso,
    "nmc811_grsi_lgm50_5ah": _day_nmc811_grsi_lgm50,
    "nmc811_grsi_lgmj1_4ah": _day_schmalstieg_two_loss,
    "nmc_gr_50ah_b1": _day_nmc_gr_50ah_b1,
    "nmc_gr_50ah_b2": _day_nmc_gr_50ah_b2,
    "nmc_gr_75ah_a": _day_nmc_gr_75ah_a,
    "nmc_lto_10ah": _day_nmc_lto,
}

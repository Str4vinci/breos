"""One day of the native ageing model on arrays, for compiled passes over many days.

The Python path ages a pack through :class:`breos.degradation.protocol.NativeDegradationAdapter`
and :mod:`breos.degradation.native`, one day per call. A compiled pass that
stays compiled over many days needs the same equations without Python objects:
these functions are that. They are plain Python, and
:mod:`breos._numba_span_kernels` compiles them.

The fade equations are those of :mod:`breos.degradation.native` themselves.
What is repeated here is the bookkeeping around them, operation by operation,
and :func:`pairwise_mean`, which adds in the order of ``np.add.reduce``.
``tests/test_compiled_battery_span.py`` holds it to the Python path.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from breos.degradation._rainflow_kernel import _F_CURRENT_SOC, _I_HAS_CURRENT, _I_N_POINTS, rainflow_day
from breos.degradation.native import _calendar_fade, _one_cycle_fade

# The longest array :func:`pairwise_mean` adds as numpy does: numpy splits longer ones.
MAX_MEAN_STEPS = 128

# Positions in a pack's state array.
P_SOH = 0
P_FEC = 1
P_CALENDAR_SECONDS = 2
P_CUMULATIVE_CYCLE = 3
P_CUMULATIVE_CALENDAR = 4
P_FEC_ALL_PACKS = 5
P_START_SOC = 6
P_START_TEMPERATURE = 7
PACK_STATE_SIZE = 8

# Positions in a day's record row.
D_SOH_PERCENT = 0
D_CYCLE = 1
D_CALENDAR = 2
D_CUMULATIVE_CYCLE = 3
D_CUMULATIVE_CALENDAR = 4
D_FEC = 5
D_FEC_ALL_PACKS = 6
D_CALENDAR_SECONDS = 7
D_MEAN_SOC = 8
D_MEAN_TEMPERATURE = 9
D_RESISTANCE_GROWTH = 10
D_ROUND_TRIP = 11
D_SOH = 12
DAY_RECORD_SIZE = 13

# Positions in a battery's health array.
H_RESISTANCE = 0
H_EFF_CHARGE = 1
H_EFF_DISCHARGE = 2
H_LOWEST_SOH_PERCENT = 3
HEALTH_SIZE = 4


class FadeModel(NamedTuple):
    """One quantity's aging coefficients, in the order :mod:`breos.degradation.native` passes them."""

    # Naumann's A, B, C_DOC, D_DOC and Z, and the cube's exponent.
    cycle: tuple[float, float, float, float, float, float]
    # k0 (fraction), Ea, the time exponent and the SOC exponent.
    calendar: tuple[float, float, float, float]


class RainflowArrays(NamedTuple):
    """The arrays of one :class:`breos.degradation.protocol._CompiledRainflowCounter`."""

    points_f: np.ndarray
    points_i: np.ndarray
    fstate: np.ndarray
    istate: np.ndarray
    out_f: np.ndarray
    out_i: np.ndarray


class PackRules(NamedTuple):
    """When a pack's day close is an end-of-life event, which the Python path handles."""

    eol_fraction: float
    # A swap is possible in the span: replacement enabled, within its limit, pack in service.
    can_replace: bool
    allow_terminal_replacement: bool
    steps_after_span: int
    min_remaining_steps: float
    past_end_of_life: bool
    retired: bool


def pairwise_mean(values: np.ndarray) -> float:
    """``float(np.add.reduce(values)) / len(values)`` for 1 to 128 float64 values, bit for bit."""
    n = len(values)
    if n < 8:
        total = 0.0
        for i in range(n):
            total += values[i]
        return total / n
    r0, r1, r2, r3 = values[0], values[1], values[2], values[3]
    r4, r5, r6, r7 = values[4], values[5], values[6], values[7]
    whole = n - n % 8
    for i in range(8, whole, 8):
        r0 += values[i]
        r1 += values[i + 1]
        r2 += values[i + 2]
        r3 += values[i + 3]
        r4 += values[i + 4]
        r5 += values[i + 5]
        r6 += values[i + 6]
        r7 += values[i + 7]
    total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    for i in range(whole, n):
        total += values[i]
    # NumPy's sum starts from 0.0, so a day of -0.0 has the mean 0.0.
    return (0.0 + total) / n


def cycle_fade(
    cycles: np.ndarray, n_cycles: int, fec: float, min_doc_fraction: float, model: FadeModel
) -> tuple[float, float]:
    """:func:`breos.degradation.native._cycle_fade` on the rows of ``rainflow_day``."""
    fade = 0.0
    for k in range(n_cycles):
        step, fec = _one_cycle_fade(cycles[k, 0], cycles[k, 2], cycles[k, 3], fec, min_doc_fraction, model.cycle)
        fade += step
    return fade, fec


def copy_values(target: np.ndarray, source: np.ndarray) -> None:
    """``target[:] = source``, which Numba compiles only with its allocation runtime."""
    for k in range(len(source)):
        target[k] = source[k]


def save_rainflow(rainflow: RainflowArrays, saved: RainflowArrays) -> None:
    """Copy a counter's state to ``saved``, so a day can be undone."""
    n_points = rainflow.istate[_I_N_POINTS]
    copy_values(saved.fstate, rainflow.fstate)
    copy_values(saved.istate, rainflow.istate)
    for k in range(n_points):
        saved.points_f[k, 0] = rainflow.points_f[k, 0]
        saved.points_f[k, 1] = rainflow.points_f[k, 1]
        saved.points_i[k] = rainflow.points_i[k]


def age_pack_day(
    pack: np.ndarray,
    rainflow: RainflowArrays,
    soc: np.ndarray,
    temperature_c: np.ndarray,
    step_seconds: float,
    min_doc_fraction: float,
    model: FadeModel,
    record: np.ndarray,
) -> int:
    """Age one pack over a day, as ``NativeDegradationAdapter.step`` and its caller's totals do.

    Updates ``pack`` and ``rainflow`` in place, fills ``record``, and returns
    the number of cycles left in ``rainflow.out_f``; -1, with nothing changed,
    when the Python path must take the day: its arrays must grow, the starting
    SOC does not continue the count, which it refuses, or the calendar fade is
    not finite, where Python raises.
    """
    n = len(soc)
    if rainflow.istate[_I_N_POINTS] + n + 1 > len(rainflow.points_i):
        return -1
    if rainflow.istate[_I_HAS_CURRENT] != 0 and not (abs(pack[P_START_SOC] - rainflow.fstate[_F_CURRENT_SOC]) <= 1e-9):
        return -1
    mean_soc = pairwise_mean(soc)
    mean_temperature = pairwise_mean(temperature_c)
    # Through days and back, as the Python path passes the period's length.
    dt_seconds = (n * step_seconds) / 86400.0 * 86400.0
    calendar_loss, seconds = _calendar_fade(
        model.calendar, mean_temperature, pack[P_CALENDAR_SECONDS], dt_seconds, mean_soc
    )
    if not math.isfinite(calendar_loss):
        return -1
    n_cycles = rainflow_day(
        rainflow.points_f,
        rainflow.points_i,
        rainflow.fstate,
        rainflow.istate,
        soc,
        step_seconds,
        pack[P_START_SOC],
        rainflow.out_f,
        rainflow.out_i,
        min_doc_fraction,
    )
    cycle_loss, fec = cycle_fade(rainflow.out_f, n_cycles, pack[P_FEC], min_doc_fraction, model)
    soh = max(0.0, max(0.0, pack[P_SOH] - cycle_loss) - calendar_loss)
    pack[P_FEC_ALL_PACKS] += fec - pack[P_FEC]
    pack[P_SOH] = soh
    pack[P_FEC] = fec
    pack[P_CALENDAR_SECONDS] = seconds
    pack[P_CUMULATIVE_CYCLE] += cycle_loss
    pack[P_CUMULATIVE_CALENDAR] += calendar_loss
    pack[P_START_SOC] = soc[n - 1]
    pack[P_START_TEMPERATURE] = temperature_c[n - 1]
    record[D_SOH] = soh
    record[D_SOH_PERCENT] = soh * 100.0
    record[D_CYCLE] = cycle_loss
    record[D_CALENDAR] = calendar_loss
    record[D_CUMULATIVE_CYCLE] = pack[P_CUMULATIVE_CYCLE]
    record[D_CUMULATIVE_CALENDAR] = pack[P_CUMULATIVE_CALENDAR]
    record[D_FEC] = fec
    record[D_FEC_ALL_PACKS] = pack[P_FEC_ALL_PACKS]
    record[D_CALENDAR_SECONDS] = seconds
    record[D_MEAN_SOC] = mean_soc
    record[D_MEAN_TEMPERATURE] = mean_temperature
    return n_cycles


def needs_end_of_life_check(soh: float, rules: PackRules, hi: int, n_steps: int) -> bool:
    """Whether a day closing at step ``hi`` with health ``soh`` swaps, retires or records a crossing."""
    if soh <= rules.eol_fraction:
        if not rules.past_end_of_life:
            return True
        if rules.can_replace:
            skipped = rules.steps_after_span + n_steps - hi < rules.min_remaining_steps or (
                hi == n_steps and not rules.allow_terminal_replacement
            )
            if not skipped:
                return True
    return not rules.retired and soh <= 0.0


class ResistanceModel(NamedTuple):
    """Resistance growth and its feedback on the efficiencies; the other fields are not read when disabled."""

    enabled: bool
    # Python's sum() of floats is compensated from 3.12, and the Python path
    # subtracts such a sum.
    compensated_sum: bool
    fade: FadeModel
    base_charge_efficiency: float
    base_discharge_efficiency: float
    minimum_efficiency: float


def grow_resistance(
    growth: float,
    cycles: np.ndarray,
    n_cycles: int,
    fec: float,
    min_doc_fraction: float,
    model: ResistanceModel,
    mean_temperature: float,
    mean_soc: float,
    seconds_before: float,
    dt_seconds: float,
) -> float:
    """The resistance growth after a day, as ``breos.battery._apply_resistance_fade`` updates it.

    NaN when the FEC before the day rounds below zero, which only the Python
    path may decide on.
    """
    day_fec, lost = 0.0, 0.0
    for k in range(n_cycles):
        term = max(0.0, min(1.0, cycles[k, 0])) * cycles[k, 2]
        total = day_fec + term
        if abs(day_fec) >= abs(term):
            lost += (day_fec - total) + term
        else:
            lost += (term - total) + day_fec
        day_fec = total
    if model.compensated_sum and lost != 0.0 and math.isfinite(lost):
        day_fec += lost
    fec_before = fec - day_fec
    if fec_before < 0.0:
        return math.nan
    fade, _ = cycle_fade(cycles, n_cycles, fec_before, min_doc_fraction, model.fade)
    growth = growth + fade
    calendar, _ = _calendar_fade(model.fade.calendar, mean_temperature, seconds_before, dt_seconds, mean_soc)
    return growth + calendar


def resistance_efficiency(growth: float, base: float, floor: float) -> float:
    """One direction of :func:`breos.degradation.native.resistance_to_efficiency`."""
    if growth <= 0:
        return base
    scale = 1.0 + growth
    return min(base, max(floor, 1.0 - (1.0 - base) * scale))


def age_battery_day(
    pack: np.ndarray,
    rainflow: RainflowArrays,
    pack_before: np.ndarray,
    saved: RainflowArrays,
    soc: np.ndarray,
    t_cell: np.ndarray,
    step_seconds: float,
    min_doc_fraction: float,
    fade: FadeModel,
    resistance: ResistanceModel,
    rules: PackRules,
    growth: float,
    record: np.ndarray,
    hi: int,
    n_steps: int,
) -> tuple[float, bool]:
    """Age the stationary pack by the day that ends at ``hi``: its resistance growth, and whether Python must close it.

    ``pack_before`` and ``saved`` take the state before the day, which
    :func:`undo_battery_day` puts back.
    """
    copy_values(pack_before, pack)
    save_rainflow(rainflow, saved)
    n_cycles = age_pack_day(pack, rainflow, soc, t_cell, step_seconds, min_doc_fraction, fade, record)
    if n_cycles < 0:
        return growth, True
    if resistance.enabled:
        growth = grow_resistance(
            growth,
            rainflow.out_f,
            n_cycles,
            pack[P_FEC],
            min_doc_fraction,
            resistance,
            record[D_MEAN_TEMPERATURE],
            record[D_MEAN_SOC],
            pack_before[P_CALENDAR_SECONDS],
            (len(soc) * step_seconds) / 86400.0 * 86400.0,
        )
    return growth, not math.isfinite(growth) or needs_end_of_life_check(pack[P_SOH], rules, hi, n_steps)


def undo_battery_day(
    pack: np.ndarray, rainflow: RainflowArrays, pack_before: np.ndarray, saved: RainflowArrays
) -> None:
    """Put back the state :func:`age_battery_day` saved."""
    copy_values(pack, pack_before)
    save_rainflow(saved, rainflow)


def open_next_day(
    health: np.ndarray, pack: np.ndarray, growth: float, resistance: ResistanceModel, record: np.ndarray
) -> tuple[float, float, float]:
    """Keep an aged day; return the next day's state of health (fraction) and its two efficiencies."""
    soh_fraction = pack[P_SOH]
    health[H_LOWEST_SOH_PERCENT] = min(health[H_LOWEST_SOH_PERCENT], soh_fraction * 100.0)
    if resistance.enabled:
        health[H_RESISTANCE] = growth
        eff_charge = resistance_efficiency(growth, resistance.base_charge_efficiency, resistance.minimum_efficiency)
        eff_discharge = resistance_efficiency(
            growth, resistance.base_discharge_efficiency, resistance.minimum_efficiency
        )
        health[H_EFF_CHARGE] = eff_charge
        health[H_EFF_DISCHARGE] = eff_discharge
        record[D_RESISTANCE_GROWTH] = growth
        record[D_ROUND_TRIP] = eff_charge * eff_discharge
    return soh_fraction, health[H_EFF_CHARGE], health[H_EFF_DISCHARGE]

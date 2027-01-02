"""The daily planner's ordinary days in one compiled call: decide, dispatch and age, day after day.

The Python path plans a civil day in :class:`breos._daily_persistence.DailyPersistenceController`:
it builds a forecast, a :class:`breos._daily_targets.DailyTargetProblem` and a
grid of day runs, and reads one target off :func:`breos._daily_targets.solve_daily_targets`.
:func:`planner_span` repeats that solve on arrays, with two shortcuts that
cannot change the target:

* **Day runs that meet are one run.** Runs that hold the same stored energy
  before a step, bit for bit, and are given the same instructions take the
  same steps from there on. Most runs meet within hours, when the battery is
  empty or at its target, and each is dispatched once from then on.
* **Costs are bounded, not repeated.** numpy adds a day's cost in an order
  that depends on the machine's BLAS, so these costs can differ from the
  planner's in the last digits. Every stored energy is exact; only the
  comparison of two levels' costs reads a cost. The two errors have a bound,
  and a comparison closer than that is not made here: the day goes back to
  the Python planner.

A day goes back to Python as well when its calendar or its forecast is not
the plain case (the first and last days of a year, days near a clock change)
or when the pack reaches an end-of-life decision. Python then runs that day
from the state it would have had, and the compiled pass resumes after it.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, Sequence

import numpy as np

from breos._battery_span import SpanBattery, _compiled_native, _in_doubles, _saved_rainflow
from breos._daily_targets import _TIE_TOLERANCE, target_grid
from breos._dispatch import (
    R_BATTERY_ENERGY,
    R_GRID_ORIGIN_END,
    R_PV_ORIGIN_END,
    R_SOC_ABSOLUTE,
    R_T_CELL,
    AcCoupling,
    BatteryLimits,
    DayInstructions,
    DayState,
    InverterModel,
    SiteLimits,
    StepSeries,
    VehicleDay,
    _apply_capacity_window,
    _derated_cap,
    _dispatch_ac_step,
    _dispatch_day,
    _dispatch_dc_step,
    lfp_capacity_factor,
)
from breos._hourly_plan import PlanBattery, PlanWork, plan_battery, plan_steps, stage_starts
from breos.degradation._native_day_kernel import (
    H_RESISTANCE,
    PACK_STATE_SIZE,
    FadeModel,
    PackRules,
    RainflowArrays,
    ResistanceModel,
    age_battery_day,
    open_next_day,
    undo_battery_day,
)
from breos.degradation.protocol import MIN_CYCLE_DOC, NativeDegradationAdapter

if TYPE_CHECKING:
    import pandas as pd

    from breos._controller import _ControllerSession
    from breos.battery import BatteryConfig, _AgingState

# The unit roundoff of a float64, 2**-53.
_ROUNDOFF = 2.0**-53


class PlannerCalendar(NamedTuple):
    """The run's civil days and what the planner reads on each step."""

    # Each civil day's first step, and the run's length after the last.
    day_starts: np.ndarray
    # Whether a day's decision is the plain case this module solves.
    regular: np.ndarray
    charge: np.ndarray
    discharge: np.ndarray
    import_price: np.ndarray
    export_price: np.ndarray
    # The PV inverter's output, loss and clipping (Wh) on the scalar curve row
    # at the full rating, as the planner converts its forecast; empty for a
    # DC-coupled battery.
    chain_ac: np.ndarray
    chain_loss: np.ndarray
    chain_clip: np.ndarray


class PlannerSettings(NamedTuple):
    """The solve's settings: its horizon in days, target levels, wear cost and curve row."""

    horizon: int
    levels: np.ndarray
    n_states: int
    wear_per_kwh: float
    grid_charge_efficiency: float
    curve_row: float


class HourlyPlan(NamedTuple):
    """What a plan for each hour (:mod:`breos._hourly_plan`) reads, and room for one."""

    horizon: int
    # How probable each of the last days is, the oldest first.
    weights: np.ndarray
    # Whether each step of the run starts a stage.
    stage_start: np.ndarray
    wear_per_wh: float
    usable_window: float
    # Its energy and its two efficiencies are each day's own.
    battery: PlanBattery
    work: PlanWork
    pv_dc_w: np.ndarray  # D, W: the last days on the steps of the horizon
    load_w: np.ndarray  # D, W
    starts: np.ndarray  # W
    reserve: np.ndarray  # W
    target: np.ndarray  # W


class PlannerWork(NamedTuple):
    """Room for one decision. ``S`` states by ``L`` levels, ``C = S L`` runs, ``H`` days, ``W`` steps."""

    grid: np.ndarray  # S
    costs: np.ndarray  # H, S, L
    ends: np.ndarray  # H, S, L
    known: np.ndarray  # H, S: the table's row is filled
    needed: np.ndarray  # H, S
    table: np.ndarray  # H: the day whose table a day reads
    largest: np.ndarray  # H: the largest sum of absolute costs of a table's runs
    values: np.ndarray  # S
    next_values: np.ndarray  # S
    states: np.ndarray  # S
    run_cost: np.ndarray  # C
    run_end: np.ndarray  # C
    start: np.ndarray  # S
    owner: np.ndarray  # C
    energy: np.ndarray  # C
    level: np.ndarray  # C
    merged: np.ndarray  # C
    order: np.ndarray  # C
    step_cost: np.ndarray  # C
    flows: np.ndarray  # 3, L, W: the first day's import, export and discharge by level
    flow: np.ndarray  # 3, C


class DailyPlan(NamedTuple):
    """A target per day: its settings, and room for one decision."""

    settings: PlannerSettings
    work: PlannerWork


def interpolate(x: float, xs: np.ndarray, ys: np.ndarray) -> Any:
    """``np.interp(x, xs, ys)``, up to rounding; reads only the entries ``mark_neighbours`` marks."""
    last = len(xs) - 1
    if x >= xs[last]:
        return ys[last]
    if x < xs[0]:
        return ys[0]
    j = np.searchsorted(xs, x, side="right") - 1
    if x == xs[j]:
        return ys[j]
    return ys[j] + (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]) * (x - xs[j])


def mark_neighbours(xs: np.ndarray, x: float, used: np.ndarray) -> None:
    """Mark the entries of ``xs`` around ``x``, as :func:`breos._daily_targets._neighbours` does."""
    above = int(np.searchsorted(xs, x, side="right"))
    used[max(above - 1, 0)] = True
    if above < len(xs):
        used[above] = True


def run_candidates(
    n_states: int,
    n_levels: int,
    first: int,
    width: int,
    observed: int,
    soh_fraction: float,
    eff_charge: float,
    eff_discharge: float,
    calendar: PlannerCalendar,
    settings: PlannerSettings,
    series: StepSeries,
    instructions: DayInstructions,
    battery: BatteryLimits,
    inverter: InverterModel,
    coupling: Optional[AcCoupling],
    hours: float,
    work: PlannerWork,
    keep_flows: bool,
) -> float:
    """Run the steps ``[first, first + width)`` from every state of ``work.start`` at every level.

    The inputs are those observed from step ``observed`` on. Run ``l * n_states + s``
    starts from state ``s`` at level ``l`` and leaves its cost and its end
    energy in ``work.run_cost`` and ``work.run_end``. Each step is the step of
    :func:`breos._dispatch._dispatch_day`. Returns a bound on any run's sum of
    absolute costs.
    """
    (pv_dc_vals, load_vals, temp_vals, _curve_rows, _ac_derate) = series
    (
        _active,
        nominal_wh,
        max_soc,
        min_soc,
        standby_wh,
        cap_charge_wh,
        cap_discharge_wh,
        cap_stored_wh,
        _thermal,
    ) = battery
    (inv_eff, inv_cap_wh, ac_output_scale, curve_ac, curve_eff, cable_k, _night_wh, pow_two) = inverter
    if coupling is not None:
        (battery_inverter_wh, battery_inverter_eff) = coupling[:2]
    grid_eff, grid_import_cap_wh = instructions[4], instructions[5]
    flat_ac = flat_eff = None
    full_cap_wh = _derated_cap(inv_cap_wh, 1.0)
    owner, energy, level, merged = work.owner, work.energy, work.level, work.merged
    order, step_cost, flow, cost = work.order, work.step_cost, work.flow, work.run_cost
    n_candidates = n_states * n_levels
    wear_per_wh = settings.wear_per_kwh * hours / 1000.0
    money_per_wh = hours / 1000.0
    largest = 0.0
    n_runs = n_states
    for s in range(n_states):
        energy[s] = work.start[s]
    for c in range(n_candidates):
        cost[c] = 0.0
        owner[c] = c % n_states
    was_charge = False
    for k in range(width):
        step, source = first + k, observed + k
        charge = calendar.charge[step]
        if charge and not was_charge:
            # From here the target sets the runs of two levels apart.
            for c in range(n_candidates):
                step_cost[c] = energy[owner[c]]
            n_runs = 0
            for c in range(n_candidates):
                if c % n_states == 0 or step_cost[c] != step_cost[c - 1]:
                    energy[n_runs] = step_cost[c]
                    level[n_runs] = c // n_states
                    n_runs += 1
                owner[c] = n_runs - 1
        elif was_charge and not charge:
            # And here it no longer does: one run per stored energy.
            for r in range(n_runs):
                value = energy[r]
                j = r
                while j > 0 and step_cost[j - 1] > value:
                    step_cost[j] = step_cost[j - 1]
                    order[j] = order[j - 1]
                    j -= 1
                step_cost[j] = value
                order[j] = r
            kept = 0
            for j in range(n_runs):
                if j > 0 and step_cost[j] != step_cost[j - 1]:
                    kept += 1
                merged[order[j]] = kept
                energy[kept] = step_cost[j]
            n_runs = kept + 1
            for c in range(n_candidates):
                owner[c] = merged[owner[c]]
        was_charge = charge

        pv_wh = max(0.0, pv_dc_vals[source] * hours)
        load_wh = load_vals[source] * hours
        temperature = temp_vals[source]
        import_price, export_price = calendar.import_price[step], calendar.export_price[step]
        allowed = calendar.discharge[step]
        absolute = 0.0
        for r in range(n_runs):
            stored, _pv, _grid, emin, emax, _lost, _standby, _a, _b, _c, _d = _apply_capacity_window(
                nominal_wh, soh_fraction, max_soc, min_soc, standby_wh, energy[r], 0.0, 0.0, temperature
            )
            floor, target_energy = emin, math.nan
            if charge:
                target = settings.levels[level[r]]
                reserve = target if allowed else 0.0
                floor = emin + reserve * (emax - emin) if reserve > 0.0 else emin
                target_energy = emin + target * (emax - emin)
                if allowed:
                    floor = target_energy
            if coupling is not None:
                result = _dispatch_ac_step(
                    pv_wh,
                    calendar.chain_ac[source],
                    calendar.chain_loss[source],
                    calendar.chain_clip[source],
                    0.0,
                    load_wh,
                    stored,
                    emax,
                    eff_charge,
                    eff_discharge,
                    battery_inverter_wh,
                    battery_inverter_eff,
                    cap_charge_wh,
                    cap_discharge_wh,
                    cap_stored_wh,
                    pow_two,
                    allowed,
                    floor,
                    target_energy,
                    grid_import_cap_wh,
                    flat_ac,
                    flat_eff,
                    math.nan,
                    math.inf,
                    math.inf,
                )
                energy[r], exported, discharged, imported = result[0], result[5], result[7], result[13]
            else:
                outcome = _dispatch_dc_step(
                    pv_wh,
                    load_wh,
                    stored,
                    emax,
                    eff_charge,
                    eff_discharge,
                    inv_eff,
                    cap_charge_wh,
                    cap_discharge_wh,
                    full_cap_wh,
                    ac_output_scale,
                    cap_stored_wh,
                    pow_two,
                    allowed,
                    floor,
                    target_energy,
                    grid_eff,
                    grid_import_cap_wh,
                    curve_ac,
                    curve_eff,
                    settings.curve_row,
                    cable_k,
                    inv_cap_wh,
                    math.nan,
                    math.inf,
                )
                energy[r], exported, discharged, imported = outcome[0], outcome[5], outcome[7], outcome[13]
            imported, exported, discharged = imported / hours, exported / hours, discharged / hours
            paid, earned, worn = imported * import_price, exported * export_price, discharged * wear_per_wh
            step_cost[r] = (paid - earned) * money_per_wh + worn
            absolute = max(absolute, (abs(paid) + abs(earned)) * money_per_wh + abs(worn))
            if keep_flows:
                flow[0, r], flow[1, r], flow[2, r] = imported, exported, discharged
        largest += absolute
        for c in range(n_candidates):
            cost[c] += step_cost[owner[c]]
        if keep_flows:
            for c in range(n_candidates):
                r = owner[c]
                work.flows[0, c, k], work.flows[1, c, k], work.flows[2, c, k] = flow[0, r], flow[1, r], flow[2, r]

        kept = 0
        merged[0] = 0
        for r in range(1, n_runs):
            if energy[r] != energy[kept] or (charge and level[r] != level[kept]):
                kept += 1
                energy[kept] = energy[r]
                level[kept] = level[r]
            merged[r] = kept
        if kept + 1 < n_runs:
            n_runs = kept + 1
            for c in range(n_candidates):
                owner[c] = merged[owner[c]]
    for c in range(n_candidates):
        work.run_end[c] = energy[owner[c]]
    return largest


def same_first_day(work: PlannerWork, a: int, b: int, width: int) -> bool:
    """Whether levels ``a`` and ``b`` run the first day alike, bit for bit: their totals are then the same number."""
    if work.run_end[a] != work.run_end[b]:
        return False
    for kind in range(3):
        for k in range(width):
            if work.flows[kind, a, k] != work.flows[kind, b, k]:
                return False
    return True


def plan_target(
    day: int,
    energy_wh: float,
    soh_fraction: float,
    eff_charge: float,
    eff_discharge: float,
    calendar: PlannerCalendar,
    settings: PlannerSettings,
    series: StepSeries,
    instructions: DayInstructions,
    battery: BatteryLimits,
    inverter: InverterModel,
    coupling: Optional[AcCoupling],
    hours: float,
    work: PlannerWork,
) -> int:
    """The level :func:`breos._daily_targets.solve_daily_targets` picks for civil day ``day``; -1 when too close to say."""
    starts, temperatures = calendar.day_starts, series[2]
    horizon, n_levels, n_states = settings.horizon, len(settings.levels), settings.n_states
    nominal_wh, max_soc, min_soc = battery[1], battery[2], battery[3]
    first, observed = starts[day], starts[day - 1]
    width = first - observed

    # The grid and the refill price of solve_daily_targets. The forecast
    # repeats one day, so its temperatures are the observed day's.
    lowest = highest = lfp_capacity_factor(temperatures[observed])
    for i in range(observed + 1, first):
        factor = lfp_capacity_factor(temperatures[i])
        lowest, highest = min(lowest, factor), max(highest, factor)
    usable_wh = nominal_wh * soh_fraction
    bottom, top = min_soc * usable_wh * lowest, max_soc * usable_wh * highest
    grid = work.grid
    spacing = (top - bottom) / (n_states - 1)
    if not spacing > 0.0:
        return -1
    for s in range(n_states):
        grid[s] = s * spacing + bottom
    grid[n_states - 1] = top
    refill_price, cheapest = math.inf, math.inf
    for i in range(first, starts[day + horizon]):
        cheapest = min(cheapest, calendar.import_price[i])
        if calendar.charge[i]:
            refill_price = min(refill_price, calendar.import_price[i])
    if refill_price == math.inf:
        refill_price = cheapest
    refill_per_wh = refill_price / 1000.0 / (settings.grid_charge_efficiency * eff_charge)
    full_wh = nominal_wh * soh_fraction * max_soc * lfp_capacity_factor(temperatures[first - 1])
    terminal_wh = min(energy_wh, full_wh)

    # Later days first need the energies the first day can end at.
    for m in range(1, horizon):
        begin = starts[day + m]
        work.table[m] = m
        if m > 1:
            before, alike = starts[day + m - 1], True
            for k in range(width):
                if (
                    calendar.charge[begin + k] != calendar.charge[before + k]
                    or calendar.discharge[begin + k] != calendar.discharge[before + k]
                    or calendar.import_price[begin + k] != calendar.import_price[before + k]
                    or calendar.export_price[begin + k] != calendar.export_price[before + k]
                ):
                    alike = False
                    break
            if alike:
                work.table[m] = work.table[m - 1]
        work.largest[m] = 0.0
        for s in range(n_states):
            work.known[m, s] = False
            work.needed[m, s] = False

    work.start[0] = energy_wh
    largest = run_candidates(
        1,
        n_levels,
        first,
        width,
        observed,
        soh_fraction,
        eff_charge,
        eff_discharge,
        calendar,
        settings,
        series,
        instructions,
        battery,
        inverter,
        coupling,
        hours,
        work,
        True,
    )
    # The first day's results move aside: the later days reuse the room.
    first_cost, first_end = work.costs[0, 0], work.ends[0, 0]
    for c in range(n_levels):
        first_cost[c], first_end[c] = work.run_cost[c], work.run_end[c]
        if horizon > 1:
            mark_neighbours(grid, first_end[c], work.needed[1])
    for m in range(1, horizon):
        table = work.table[m]
        n_missing = 0
        for s in range(n_states):
            if work.needed[m, s] and not work.known[table, s]:
                work.states[n_missing] = s
                work.start[n_missing] = grid[s]
                n_missing += 1
        if n_missing:
            bound = run_candidates(
                n_missing,
                n_levels,
                starts[day + m],
                width,
                observed,
                soh_fraction,
                eff_charge,
                eff_discharge,
                calendar,
                settings,
                series,
                instructions,
                battery,
                inverter,
                coupling,
                hours,
                work,
                False,
            )
            work.largest[table] = max(work.largest[table], bound)
            for c in range(n_missing * n_levels):
                s, lev = work.states[c % n_missing], c // n_missing
                work.costs[table, s, lev] = work.run_cost[c]
                work.ends[table, s, lev] = work.run_end[c]
                work.known[table, s] = True
        largest += work.largest[table]
        if m + 1 < horizon:
            for s in range(n_states):
                if work.needed[m, s]:
                    for lev in range(n_levels):
                        mark_neighbours(grid, work.ends[table, s, lev], work.needed[m + 1])

    # The backward pass, then the first day's choice.
    values, next_values = work.values, work.next_values
    dearest = 0.0
    for s in range(n_states):
        next_values[s] = max(0.0, terminal_wh - grid[s]) * refill_per_wh
        dearest = max(dearest, abs(next_values[s]))
    for m in range(horizon - 1, 0, -1):
        table = work.table[m]
        for s in range(n_states):
            values[s] = math.nan
            if work.needed[m, s]:
                best = math.inf
                for lev in range(n_levels):
                    best = min(
                        best, work.costs[table, s, lev] + interpolate(work.ends[table, s, lev], grid, next_values)
                    )
                values[s] = best
        for s in range(n_states):
            next_values[s] = values[s]

    # A dot product or sum of n terms, in any order and with or without fused
    # operations, is within n u of the exact value times the sum of its
    # absolute terms, u being the roundoff. A total holds one such sum per
    # day, a few more operations, and one interpolation per day; both this
    # total and numpy's are off by at most that, and a comparison reads two
    # totals. The factor in front is that count doubled.
    doubt = 8.0 * _ROUNDOFF * ((width + 16) * largest + 16.0 * (horizon + 1) * (largest + dearest))
    if not doubt < math.inf:
        return -1
    best_level, best_total = 0, math.inf
    for lev in range(n_levels):
        total = first_cost[lev] + interpolate(first_end[lev], grid, next_values)
        if lev == 0:
            best_total = total
            continue
        margin = total - (best_total - _TIE_TOLERANCE)
        if abs(margin) <= doubt:
            work.run_end[lev], work.run_end[best_level] = first_end[lev], first_end[best_level]
            if same_first_day(work, lev, best_level, width):
                continue
            return -1
        if margin < 0.0:
            best_level, best_total = lev, total
    return best_level


def plan_day_by_hours(
    day: int,
    soh_fraction: float,
    eff_charge: float,
    eff_discharge: float,
    calendar: PlannerCalendar,
    plan: HourlyPlan,
    series: StepSeries,
    nominal_wh: float,
    hours: float,
) -> None:
    """Plan civil day ``day`` into ``plan.reserve`` and ``plan.target``, as ``DailyPersistenceController`` does.

    The day, its horizon and the last days all have the same slots, so each of
    the last days repeats over the horizon.
    """
    pv_dc_vals, load_vals = series[0], series[1]
    starts, days = calendar.day_starts, len(plan.weights)
    first = starts[day]
    width, count = starts[day + 1] - first, starts[day + plan.horizon] - first
    for k in range(days):
        observed = starts[day - days + k]
        for i in range(count):
            plan.pv_dc_w[k, i] = pv_dc_vals[observed + i % width]
            plan.load_w[k, i] = load_vals[observed + i % width]
    stages = 0
    for i in range(count):
        if plan.stage_start[first + i]:
            plan.starts[stages] = i
            stages += 1
    fixed = plan.battery
    plan_steps(
        plan.pv_dc_w,
        plan.load_w,
        plan.weights,
        calendar.import_price[first : first + count],
        calendar.export_price[first : first + count],
        plan.wear_per_wh,
        calendar.charge[first : first + count],
        calendar.discharge[first : first + count],
        plan.starts[:stages],
        hours,
        PlanBattery(
            nominal_wh * soh_fraction * plan.usable_window,
            fixed.ac_coupled,
            fixed.pv_inverter_efficiency,
            fixed.pv_inverter_w,
            fixed.ac_output_scale,
            fixed.battery_inverter_efficiency,
            fixed.battery_inverter_w,
            fixed.grid_charge_efficiency,
            eff_charge,
            eff_discharge,
            fixed.max_charge_w,
            fixed.max_discharge_w,
            fixed.max_stored_w,
            fixed.grid_import_w,
        ),
        plan.work,
        plan.reserve[:count],
        plan.target[:count],
    )


def planner_span(
    matrix: np.ndarray,
    lo: int,
    n_steps: int,
    steps_per_day: int,
    state: DayState,
    instructions: DayInstructions,
    series: StepSeries,
    battery: BatteryLimits,
    inverter: InverterModel,
    coupling: Optional[AcCoupling],
    site: SiteLimits,
    vehicle: Optional[VehicleDay],
    discharge_out: np.ndarray,
    reserve_out: np.ndarray,
    target_out: np.ndarray,
    calendar: PlannerCalendar,
    daily: Optional[DailyPlan],
    hourly: Optional[HourlyPlan],
    civil: int,
    finalize: bool,
    step_seconds: float,
    min_doc_fraction: float,
    health: np.ndarray,
    pack: np.ndarray,
    rainflow: RainflowArrays,
    fade: FadeModel,
    resistance: ResistanceModel,
    rules: PackRules,
    records: np.ndarray,
    pack_before: np.ndarray,
    saved: RainflowArrays,
) -> int:
    """Plan, dispatch and close the days from step ``lo``; return the first step not done.

    ``civil`` is the first civil day that starts at or after ``lo``. The
    instructions of each civil day decided here go to the three ``_out``
    arrays, which ``instructions`` views. ``daily`` plans a target per
    day and ``hourly`` orders for each hour; the other is None. The day left open is not dispatched: ``pack`` and ``health`` hold
    the state it starts from.
    """
    (battery_energy, pv_origin, grid_origin, soh_fraction, eff_charge, eff_discharge) = state
    starts = calendar.day_starts
    hours = site[0]
    while lo < n_steps:
        hi = min(lo + steps_per_day, n_steps)
        if finalize and hi == n_steps:
            return lo
        ahead = civil
        while starts[ahead] < hi:
            if not calendar.regular[ahead]:
                return lo
            ahead += 1
        energy, pv_part, grid_part = battery_energy, pv_origin, grid_origin
        begin, following = lo, civil
        while begin < hi:
            if starts[following] == begin:
                last = starts[following + 1]
                # Numba leaves out the plan whose arguments are None; it reads no further than such a test.
                if daily is not None:
                    chosen = plan_target(
                        following,
                        energy,
                        soh_fraction,
                        eff_charge,
                        eff_discharge,
                        calendar,
                        daily.settings,
                        series,
                        instructions,
                        battery,
                        inverter,
                        coupling,
                        hours,
                        daily.work,
                    )
                    if chosen < 0:
                        return lo
                    target = daily.settings.levels[chosen]
                    for i in range(begin, last):
                        charge, discharge = calendar.charge[i], calendar.discharge[i]
                        discharge_out[i] = discharge
                        target_out[i] = target if charge else math.nan
                        reserve_out[i] = target if charge and discharge else 0.0
                if hourly is not None:
                    plan_day_by_hours(
                        following,
                        soh_fraction,
                        eff_charge,
                        eff_discharge,
                        calendar,
                        hourly,
                        series,
                        battery[1],
                        hours,
                    )
                    for i in range(begin, last):
                        discharge_out[i] = calendar.discharge[i]
                        target_out[i] = hourly.target[i - begin]
                        reserve_out[i] = hourly.reserve[i - begin]
                following += 1
            end = min(hi, starts[following])
            _dispatch_day(
                matrix,
                begin,
                end,
                (energy, pv_part, grid_part, soh_fraction, eff_charge, eff_discharge),
                instructions,
                series,
                battery,
                inverter,
                coupling,
                site,
                vehicle,
            )
            energy = matrix[R_BATTERY_ENERGY, end - 1]
            pv_part = matrix[R_PV_ORIGIN_END, end - 1]
            grid_part = matrix[R_GRID_ORIGIN_END, end - 1]
            begin = end
        record = records[lo // steps_per_day]
        growth, python_closes = age_battery_day(
            pack,
            rainflow,
            pack_before,
            saved,
            matrix[R_SOC_ABSOLUTE, lo:hi],
            matrix[R_T_CELL, lo:hi],
            step_seconds,
            min_doc_fraction,
            fade,
            resistance,
            rules,
            health[H_RESISTANCE],
            record,
            hi,
            n_steps,
        )
        if python_closes:
            undo_battery_day(pack, rainflow, pack_before, saved)
            return lo
        battery_energy, pv_origin, grid_origin = energy, pv_part, grid_part
        soh_fraction, eff_charge, eff_discharge = open_next_day(health, pack, growth, resistance, record)
        civil = following
        lo = hi
    return lo


def _planner_work(horizon: int, n_states: int, n_levels: int, width: int) -> PlannerWork:
    runs = n_states * n_levels
    return PlannerWork(
        grid=np.empty(n_states),
        costs=np.empty((horizon, n_states, n_levels)),
        ends=np.empty((horizon, n_states, n_levels)),
        known=np.zeros((horizon, n_states), dtype=np.bool_),
        needed=np.zeros((horizon, n_states), dtype=np.bool_),
        table=np.zeros(horizon, dtype=np.int64),
        largest=np.zeros(horizon),
        values=np.empty(n_states),
        next_values=np.empty(n_states),
        states=np.empty(n_states, dtype=np.int64),
        run_cost=np.empty(runs),
        run_end=np.empty(runs),
        start=np.empty(n_states),
        owner=np.empty(runs, dtype=np.int64),
        energy=np.empty(runs),
        level=np.empty(runs, dtype=np.int64),
        merged=np.empty(runs, dtype=np.int64),
        order=np.empty(runs, dtype=np.int64),
        step_cost=np.empty(runs),
        flows=np.empty((3, n_levels, width)),
        flow=np.empty((3, runs)),
    )


class PlannerSpan:
    """Runs a planner run's plain days compiled, between the days the core's loop runs itself."""

    def __init__(
        self,
        *,
        run_kernel: Callable[..., int],
        session: "_ControllerSession",
        battery_config: "BatteryConfig",
        aging: "_AgingState",
        lifecycle: NativeDegradationAdapter,
        index: "pd.DatetimeIndex",
        steps_per_day: int,
        hours_per_step: float,
        pv_dc_w: np.ndarray,
        load_w: np.ndarray,
        temperature_c: np.ndarray,
        cap_wh: float,
        finalize: bool,
        keep_records: bool,
    ) -> None:
        plan = session.compiled_plan()
        assert plan is not None
        spec, layout, regular = plan
        self._run_kernel, self._session, self._index = run_kernel, session, index
        self._observed = (pv_dc_w, load_w, temperature_c)
        self._steps_per_day, self._finalize, self._keep_records = steps_per_day, bool(finalize), keep_records
        self._step_seconds = hours_per_step * 3600.0
        n_steps = len(index)
        self._battery = SpanBattery(
            battery_config,
            aging,
            lifecycle,
            n_steps=n_steps,
            steps_per_day=steps_per_day,
            step_seconds=self._step_seconds,
        )
        starts = np.asarray(session.day_starts, dtype=np.int64)
        self._starts = starts
        charge = ~np.isnan(layout.grid_target_fraction)
        daily = spec.target_interval != "hour"
        empty = np.empty(0)
        chain = (empty, empty, empty)
        if daily and battery_config.coupling == "ac":
            chain = self._pv_inverter(battery_config, pv_dc_w, hours_per_step, cap_wh)
        self._calendar = PlannerCalendar(
            day_starts=starts,
            regular=regular,
            charge=charge,
            discharge=np.array(layout.discharge_allowed),
            import_price=np.array(session.import_prices),
            export_price=np.array(session.export_prices),
            chain_ac=chain[0],
            chain_loss=chain[1],
            chain_clip=chain[2],
        )
        # A daily_persistence spec sets every planner setting.
        assert spec.target_levels is not None and spec.wear_cost_per_kwh is not None
        assert spec.forecast_horizon_days is not None
        levels, horizon, wear = int(spec.target_levels), int(spec.forecast_horizon_days), float(spec.wear_cost_per_kwh)
        width = int(np.diff(starts).max())
        self._plan: tuple[Optional[DailyPlan], Optional[HourlyPlan]]
        if daily:
            assert spec.soc_states is not None
            grid_efficiency = (
                battery_config.battery_inverter_efficiency
                if battery_config.coupling == "ac"
                else layout.grid_charge_efficiency
            )
            assert grid_efficiency is not None
            settings = PlannerSettings(
                horizon=horizon,
                levels=np.asarray(target_grid(levels), dtype=np.float64) + 0.0,
                n_states=int(spec.soc_states),
                wear_per_kwh=wear,
                grid_charge_efficiency=float(grid_efficiency),
                curve_row=float(battery_config.conversion.kernel_arguments(hours_per_step)[2]),
            )
            work = _planner_work(horizon, settings.n_states, len(settings.levels), width)
            self._plan = DailyPlan(settings, work), None
            return
        from breos._daily_persistence import PAST_DAYS

        days, day_weight = PAST_DAYS["persistence"]
        weights = day_weight ** np.arange(days)[::-1]
        steps = horizon * width
        # A stage of one step each at most.
        self._plan = (
            None,
            HourlyPlan(
                horizon=horizon,
                weights=weights / weights.sum(),
                stage_start=stage_starts(starts.tolist(), *session.local_clock, charge, layout.discharge_allowed),
                wear_per_wh=wear / 1000.0,
                usable_window=float(battery_config.max_soc - battery_config.min_soc),
                battery=plan_battery(
                    battery_config, 1.0, 1.0, 1.0, layout.grid_charge_efficiency, layout.grid_import_limit_w
                ),
                work=PlanWork.empty(days, steps, levels),
                pv_dc_w=np.empty((days, steps)),
                load_w=np.empty((days, steps)),
                starts=np.empty(steps, dtype=np.int64),
                reserve=np.empty(steps),
                target=np.empty(steps),
            ),
        )

    @staticmethod
    def _pv_inverter(
        battery_config: "BatteryConfig", pv_dc_w: np.ndarray, hours_per_step: float, cap_wh: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The PV inverter's output, loss and clipping of the whole run, as a planner converts its forecast."""
        from breos.battery import _pv_inverter_conversion

        conversion = battery_config.conversion
        planned = battery_config
        if conversion.night_consumption_w > 0.0:
            planned = replace(battery_config, inverter_conversion=replace(conversion, night_consumption_w=0.0))
        return _pv_inverter_conversion(
            np.maximum(0.0, pv_dc_w * hours_per_step),
            battery_config=planned,
            hours_per_step=hours_per_step,
            cap_wh=cap_wh,
            execution_backend="numba",
        )[:3]

    @staticmethod
    def supports(
        session: "_ControllerSession",
        battery_config: "BatteryConfig",
        aging: "_AgingState",
        lifecycle: object,
        step_seconds: float,
    ) -> bool:
        """Whether this run's planner and its battery are ones the compiled pass repeats."""
        adapter = _compiled_native(lifecycle)
        return (
            adapter is not None
            and _in_doubles(*SpanBattery._state(aging))
            and adapter._rainflow._step_seconds in (None, step_seconds)
            and math.isinf(battery_config.site_import_limit_w)
            and math.isinf(battery_config.site_export_limit_w)
            and session.compiled_plan() is not None
        )

    def ready(self, lo: int) -> bool:
        """Whether the compiled pass would run the day that starts at step ``lo``."""
        hi = lo + self._steps_per_day
        if hi > len(self._index) or (self._finalize and hi == len(self._index)) or not self._session.decided:
            return False
        first, last = np.searchsorted(self._starts, (lo, hi)).tolist()
        return bool(self._calendar.regular[first:last].all())

    def advance(self, lo: int, packed: Sequence[Any], tracking: list[dict[str, Any]]) -> int:
        """Run the days from step ``lo`` on ``packed``, ``_day_arguments`` for that day; return the first step not done."""
        civil = int(np.searchsorted(self._starts, lo))
        arguments = self._battery.load()
        end = self._run_kernel(
            packed[0],
            lo,
            len(self._index),
            self._steps_per_day,
            *packed[3:],
            *self._session.instructions.writable(),
            self._calendar,
            *self._plan,
            civil,
            self._finalize,
            self._step_seconds,
            MIN_CYCLE_DOC,
            *arguments,
            np.empty(PACK_STATE_SIZE),
            _saved_rainflow(arguments[2]),
        )
        if end > lo:
            self._battery.store()
            if self._keep_records:
                tracking.extend(self._battery.day_records(self._index, lo, end))
            self._session.resume_at(lo, end, *self._observed)
        return end

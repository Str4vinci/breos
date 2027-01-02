"""The hourly plan of ``target_interval = "hour"`` (ADR 0002 A22): a reserve and a grid target for each hour.

The plan compares what the battery can do in each hour on several possible
days at once, each with its own PV and load. It knows how probable each day
is, not which one comes, so it orders what is cheapest on average.

It works on a simplified battery: constant efficiencies and power limits, no
standby loss, minimum power, export limit or cold capacity. It only chooses
the orders. The canonical dispatch step decides every flow and applies every
limit when the day runs.

:func:`plan_steps` and what it calls run compiled under the ``numba``
backend and as written under ``python``, with the same results.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Sequence

import numpy as np

from breos.battery import BatteryConfig
from breos.execution import validate_execution_backend

# An action must be cheaper by this much, in the tariff's currency, to replace one that asks for less energy.
_TIE = 1e-9


class PlanBattery(NamedTuple):
    """The battery and inverter as the plan sees them. A missing limit is infinite."""

    usable_wh: float
    ac_coupled: bool
    pv_inverter_efficiency: float
    pv_inverter_w: float
    ac_output_scale: float
    # The battery's own inverter; only an AC-coupled battery has one.
    battery_inverter_efficiency: float
    battery_inverter_w: float
    grid_charge_efficiency: float
    charge_efficiency: float
    discharge_efficiency: float
    max_charge_w: float
    max_discharge_w: float
    max_stored_w: float
    # The import that grid charging may not pass, load included.
    grid_import_w: float


def plan_battery(
    config: BatteryConfig,
    soh: float,
    charge_efficiency: float,
    discharge_efficiency: float,
    grid_efficiency: Any,
    grid_import_limit_w: float = math.inf,
) -> PlanBattery:
    """The plan's view of ``config`` at its present health; ``grid_efficiency`` is None for an AC-coupled battery."""

    def limit(watts: float | None) -> float:
        return math.inf if watts is None else float(watts)

    ac = config.coupling == "ac"
    own_efficiency = config.battery_inverter_efficiency if ac else 1.0
    assert own_efficiency is not None and (ac or grid_efficiency is not None)
    return PlanBattery(
        usable_wh=float(config.nominal_energy_wh * soh * (config.max_soc - config.min_soc)),
        ac_coupled=ac,
        pv_inverter_efficiency=float(config.inverter_efficiency),
        pv_inverter_w=limit(config.inverter_ac_capacity_w),
        ac_output_scale=float(config.ac_output_scale),
        battery_inverter_efficiency=float(own_efficiency),
        battery_inverter_w=limit(config.battery_inverter_ac_capacity_w),
        grid_charge_efficiency=float(own_efficiency if ac else grid_efficiency),
        charge_efficiency=float(charge_efficiency),
        discharge_efficiency=float(discharge_efficiency),
        max_charge_w=limit(config.max_charge_power_w),
        max_discharge_w=limit(config.max_discharge_power_w),
        max_stored_w=limit(config.stored_power_limit_w),
        grid_import_w=float(grid_import_limit_w),
    )


class StageOpening(NamedTuple):
    """What a stage does whatever the orders are, in Wh, from one stored energy and on one possible day."""

    # Stored energy from PV, before losses and as it reaches the cells.
    drawn: float
    stored: float
    export: float
    # Load that PV leaves, and what one stored Wh serves of it.
    missing: float
    served_share: float
    inverter_share: float
    # The most the battery may give and the grid may send towards it.
    most: float
    grid_room: float
    grid_cap: float
    # Whether the grid may charge: not in a stage that exports.
    grid_may_charge: bool


def stage_opening(energy: float, pv_dc: float, load: float, hours: float, battery: PlanBattery) -> StageOpening:
    """The part of a stage that comes before its orders; energies count from the bottom of the usable window.

    The order is the dispatch's: PV serves the load, its surplus charges the
    battery and the rest is exported.
    """
    charged = battery.charge_efficiency
    room = max(0.0, battery.usable_wh - energy)
    cap_stored = battery.max_stored_w * hours
    cap_in = min(battery.max_charge_w * hours, cap_stored / charged)
    cap_out = battery.max_discharge_w * hours
    rating = battery.pv_inverter_w * hours
    to_ac = battery.pv_inverter_efficiency * battery.ac_output_scale
    pv_ac = min(pv_dc * battery.pv_inverter_efficiency, rating) * battery.ac_output_scale
    drawn = 0.0  # DC into the battery from PV
    most = 0.0
    export = 0.0
    missing = max(0.0, load - pv_ac)
    if battery.ac_coupled:
        share = own = battery.battery_inverter_efficiency
        own_rating = battery.battery_inverter_w * hours
        surplus = max(0.0, pv_ac - load)
        drawn = min(surplus, own_rating, min(cap_in, room / charged) / own) * own
        export = surplus - drawn / own
        if missing > 0.0:
            most = min(min(missing, cap_out, own_rating) / own / battery.discharge_efficiency, cap_stored)
        grid_room = own_rating - drawn / own
    else:
        share = to_ac
        if pv_ac >= load:
            drawn = min(max(0.0, pv_dc - load / to_ac), cap_in, room / charged)
            left = min((pv_dc - drawn) * battery.pv_inverter_efficiency, rating) * battery.ac_output_scale
            export = max(0.0, left - load)
        else:
            clipped = pv_dc - rating / battery.pv_inverter_efficiency
            if clipped > 0.0:
                # PV fills the inverter: only what it cannot take reaches the battery, which cannot discharge.
                drawn = min(clipped, cap_in, room / charged)
            else:
                out = min(missing, cap_out, rating * battery.ac_output_scale - pv_ac)
                most = min(out / to_ac / battery.discharge_efficiency, cap_stored)
        grid_room = rating - min(load, pv_ac)
    return StageOpening(
        drawn,
        drawn * charged,
        export,
        missing,
        battery.discharge_efficiency,
        share,
        most,
        grid_room,
        (cap_in - drawn) / battery.grid_charge_efficiency,
        # The bound leaves out the rounding residue of a surplus that the battery took whole.
        export <= 1e-9 * (load + 1.0),
    )


def stage_flows(
    energy: float, opening: StageOpening, taken: float, target: float, hours: float, battery: PlanBattery
) -> tuple[float, float]:
    """The stored energy a stage ends with and its grid import, in Wh.

    The battery gives ``taken``, at most ``opening.most``. The grid then
    charges up to ``target`` (NaN for none), in a stage that neither exports
    nor discharges, within what PV left of the limits.
    """
    end = energy - taken + opening.stored
    imported = max(0.0, opening.missing - taken * opening.served_share * opening.inverter_share)
    if opening.grid_may_charge and taken <= 0.0 and end < target:
        to_dc, charged = battery.grid_charge_efficiency, battery.charge_efficiency
        grid = min((target - end) / charged / to_dc, opening.grid_cap, opening.grid_room)
        grid = min(grid, battery.grid_import_w * hours - imported)
        if grid > 0.0:
            end += grid * to_dc * charged
            imported += grid
    return end, imported


def cost_at(energy: float, costs: np.ndarray, step: float) -> Any:
    """The cost to go at ``energy``, between the two levels ``step`` apart on either side of it."""
    below = min(int(energy / step), len(costs) - 2)
    share = energy / step - below
    return costs[below] * (1.0 - share) + costs[below + 1] * share


class PlanWork(NamedTuple):
    """Room for one plan: ``D`` possible days, ``S`` stages, ``L`` battery levels."""

    pv_dc_wh: np.ndarray  # D, S
    load_wh: np.ndarray  # D, S
    import_per_wh: np.ndarray  # S
    export_per_wh: np.ndarray  # S
    to_go: np.ndarray  # L
    costs: np.ndarray  # L
    tried: np.ndarray  # L

    @staticmethod
    def empty(days: int, stages: int, levels: int) -> PlanWork:
        return PlanWork(
            np.empty((days, stages)),
            np.empty((days, stages)),
            np.empty(stages),
            np.empty(stages),
            np.empty(levels),
            np.empty(levels),
            np.empty(levels),
        )


def sum_steps(values: np.ndarray, first: int, end: int) -> Any:
    """The sum of steps ``[first, end)``, added in the order of ``np.add.reduceat`` for up to eight steps."""
    rest = 0.0
    for i in range(first + 1, end):
        rest += values[i]
    return values[first] + rest


def plan_steps(
    pv_dc_w: np.ndarray,
    load_w: np.ndarray,
    weights: np.ndarray,
    import_per_kwh: np.ndarray,
    export_per_kwh: np.ndarray,
    wear_per_wh: float,
    may_charge: np.ndarray,
    may_discharge: np.ndarray,
    starts: np.ndarray,
    hours_per_step: float,
    battery: PlanBattery,
    work: PlanWork,
    reserve: np.ndarray,
    target: np.ndarray,
) -> None:
    """Fill ``reserve`` and ``target`` of every step, as fractions of the usable energy; a NaN target buys nothing.

    ``pv_dc_w`` and ``load_w`` hold one possible day per row, ``weights`` its
    probability. ``starts`` has the first step of each stage. A stage has the
    mean price of its steps.

    Backwards over the stages, each level ``g`` tries every level ``a``: up
    to ``g`` the battery serves the load down to ``a``, above it the grid
    charges up to ``a``. The cheapest mean cost wins, and the lower ``a`` on a
    tie. Energy left after the last stage has no value.

    A stage has one reserve and one target for whatever the battery then
    holds: the highest that any level asks for.
    """
    count, stages, days = len(reserve), len(starts), len(weights)
    if min(battery.usable_wh, battery.charge_efficiency, battery.discharge_efficiency) <= 0.0:
        reserve[:] = 0.0
        target[:] = math.nan
        return
    for stage in range(stages):
        first = starts[stage]
        end_step = starts[stage + 1] if stage + 1 < stages else count
        length = end_step - first
        work.import_per_wh[stage] = sum_steps(import_per_kwh, first, end_step) / length / 1000.0
        work.export_per_wh[stage] = sum_steps(export_per_kwh, first, end_step) / length / 1000.0
        for day in range(days):
            work.pv_dc_wh[day, stage] = sum_steps(pv_dc_w[day], first, end_step) * hours_per_step
            work.load_wh[day, stage] = sum_steps(load_w[day], first, end_step) * hours_per_step

    to_go, costs, tried = work.to_go, work.costs, work.tried
    levels = len(to_go)
    step = battery.usable_wh / (levels - 1)
    to_go[:] = 0.0
    for stage in range(stages - 1, -1, -1):
        first = starts[stage]
        end_step = starts[stage + 1] if stage + 1 < stages else count
        hours = (end_step - first) * hours_per_step
        import_per_wh, export_per_wh = work.import_per_wh[stage], work.export_per_wh[stage]
        keep = 0
        buy = -1
        for g in range(levels):
            energy = g * step
            lowest = 0 if may_discharge[first] else g
            above = levels if may_charge[first] else g + 1
            for a in range(lowest, above):
                tried[a] = 0.0
            for day in range(days):
                opening = stage_opening(energy, work.pv_dc_wh[day, stage], work.load_wh[day, stage], hours, battery)
                before, cost = -1.0, 0.0
                for a in range(lowest, above):
                    taken = min(max(0.0, energy - a * step), opening.most)
                    # Two reserves that give the same energy have the same flows.
                    if a > g or taken != before:
                        end, imported = stage_flows(
                            energy, opening, taken, a * step if a > g else math.nan, hours, battery
                        )
                        cost = weights[day] * (
                            imported * import_per_wh
                            - opening.export * export_per_wh
                            + taken * wear_per_wh
                            + cost_at(end, to_go, step)
                        )
                        before = taken
                    tried[a] += cost
            best = math.inf
            choice = g
            for a in range(lowest, above):
                if tried[a] < best - _TIE:
                    best = tried[a]
                    choice = a
            costs[g] = best
            if choice > g:
                buy = max(buy, choice)
            else:
                keep = max(keep, choice)
        for g in range(levels):
            to_go[g] = costs[g]
        bought = buy / (levels - 1) if buy >= 0 else math.nan
        kept = max(keep, buy) / (levels - 1) if may_discharge[first] else 0.0
        for i in range(first, end_step):
            target[i] = bought
            reserve[i] = kept


def stage_starts(
    day_starts: Sequence[int], wall: np.ndarray, fold: np.ndarray, charge: np.ndarray, discharge: np.ndarray
) -> np.ndarray:
    """Whether each step of the days of ``day_starts`` starts a stage.

    ``wall`` and ``fold`` are its local clock in seconds and its DST fold. A
    stage is an hour of the local clock, cut where the permission to charge
    or discharge changes. A repeated hour of a clock change is an hour of its own.
    """
    first = np.zeros(len(wall), dtype=np.bool_)
    first[np.asarray(day_starts[:-1])] = True
    first[1:] |= np.logical_or.reduce([part[1:] != part[:-1] for part in (wall // 3600, fold, charge, discharge)])
    return first


def plan_hours(
    pv_dc_w: np.ndarray,
    load_w: np.ndarray,
    weights: np.ndarray,
    import_price_per_kwh: np.ndarray,
    export_price_per_kwh: np.ndarray,
    charge: np.ndarray,
    discharge: np.ndarray,
    starts: np.ndarray,
    *,
    hours_per_step: float,
    battery: PlanBattery,
    levels: int,
    wear_cost_per_kwh: float,
    execution_backend: str,
) -> tuple[np.ndarray, np.ndarray]:
    """The reserve and the grid target of every step, from :func:`plan_steps`.

    ``weights`` are in proportion to how probable each possible day is.
    ``starts`` has the first step of each stage.
    """
    validate_execution_backend(execution_backend)
    reserve, target = np.empty(len(charge)), np.empty(len(charge))
    arguments = (
        pv_dc_w,
        load_w,
        weights / weights.sum(),
        import_price_per_kwh,
        export_price_per_kwh,
        wear_cost_per_kwh / 1000.0,
        charge,
        discharge,
        starts,
        hours_per_step,
        battery,
        PlanWork.empty(len(weights), len(starts), levels),
        reserve,
        target,
    )
    if execution_backend == "python":
        plan_steps(*arguments)
    else:
        from breos._numba_dispatch import _run_hourly_plan_numba

        _run_hourly_plan_numba(*arguments)
    return reserve, target

"""The hourly plan of ``target_interval = "hour"`` (ADR 0002 A22): a reserve and a grid target for each hour.

The plan compares what the battery can do in each hour on several possible
days at once, each with its own PV and load. It knows how probable each day
is, not which one comes, so it orders what is cheapest on average.

It works on a simplified battery: constant efficiencies and power limits, no
standby loss, minimum power, export limit or cold capacity. It only chooses
the orders. The canonical dispatch step decides every flow and applies every
limit when the day runs.

:func:`plan_stages` and what it calls run compiled under the ``numba``
backend and as written under ``python``, with the same results.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Sequence

import numpy as np

from breos._controller import SlotKey
from breos.battery import BatteryConfig
from breos.execution import validate_execution_backend

# An action must be cheaper by this much, in the tariff's currency, to replace one that asks for less energy.
_TIE = 1e-9


class PlanBattery(NamedTuple):
    """The battery and inverter as the plan sees them. A missing limit is infinite."""

    usable_wh: float
    ac_coupled: bool
    # Whether PV may charge an AC-coupled battery (ADR 0004 C15).
    pv_charges: bool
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
        pv_charges=not config.pv_inverters_charge or any(config.pv_inverters_charge),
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


def stage_flows(
    energy: float, pv_dc: float, load: float, reserve: float, target: float, hours: float, battery: PlanBattery
) -> tuple[float, float, float, float]:
    """One stage in Wh: ``(end energy, grid import, export, stored energy taken from the battery)``.

    Energies count from the bottom of the usable window. The order is the
    dispatch's: PV serves the load, its surplus charges the battery and the
    rest is exported; the battery serves what is missing down to ``reserve``;
    the grid then charges up to ``target`` (NaN for none), in a stage that
    neither exports nor discharges, within what PV left of the limits.
    """
    charged = battery.charge_efficiency
    room = max(0.0, battery.usable_wh - energy)
    cap_stored = battery.max_stored_w * hours
    cap_in = min(battery.max_charge_w * hours, cap_stored / charged)
    cap_out = battery.max_discharge_w * hours
    available = max(0.0, energy - reserve)
    rating = battery.pv_inverter_w * hours
    to_ac = battery.pv_inverter_efficiency * battery.ac_output_scale
    pv_ac = min(pv_dc * battery.pv_inverter_efficiency, rating) * battery.ac_output_scale
    drawn = 0.0  # DC into the battery from PV
    taken = 0.0
    export = 0.0
    missing = max(0.0, load - pv_ac)
    if battery.ac_coupled:
        own = battery.battery_inverter_efficiency
        own_rating = battery.battery_inverter_w * hours
        surplus = max(0.0, pv_ac - load)
        if battery.pv_charges:
            drawn = min(surplus, own_rating, min(cap_in, room / charged) / own) * own
        export = surplus - drawn / own
        if missing > 0.0:
            out = min(missing, cap_out, own_rating)
            taken = min(available, out / own / battery.discharge_efficiency, cap_stored)
            missing -= taken * battery.discharge_efficiency * own
        grid_room = own_rating - drawn / own
    else:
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
                taken = min(available, out / to_ac / battery.discharge_efficiency, cap_stored)
                missing -= taken * battery.discharge_efficiency * to_ac
        grid_room = rating - min(load, pv_ac)
    end = energy - taken + drawn * charged
    imported = max(0.0, missing)
    # The first bound leaves out the rounding residue of a surplus that the battery took whole.
    if export <= 1e-9 * (load + 1.0) and taken <= 0.0 and end < target:
        to_dc = battery.grid_charge_efficiency
        grid = min((target - end) / charged / to_dc, (cap_in - drawn) / to_dc, grid_room)
        grid = min(grid, battery.grid_import_w * hours - imported)
        if grid > 0.0:
            end += grid * to_dc * charged
            imported += grid
    return end, imported, export, taken


def cost_at(energy: float, costs: np.ndarray, step: float) -> Any:
    """The cost to go at ``energy``, between the two levels ``step`` apart on either side of it."""
    below = min(int(energy / step), len(costs) - 2)
    share = energy / step - below
    return costs[below] * (1.0 - share) + costs[below + 1] * share


def plan_stages(
    pv_dc_wh: np.ndarray,
    load_wh: np.ndarray,
    weights: np.ndarray,
    import_per_wh: np.ndarray,
    export_per_wh: np.ndarray,
    wear_per_wh: float,
    hours: np.ndarray,
    may_charge: np.ndarray,
    may_discharge: np.ndarray,
    battery: PlanBattery,
    to_go: np.ndarray,
    costs: np.ndarray,
    reserve: np.ndarray,
    target: np.ndarray,
) -> None:
    """Fill ``reserve`` and ``target``, one fraction of the usable energy per stage; a NaN target buys nothing.

    ``pv_dc_wh`` and ``load_wh`` hold one possible day per row, ``weights``
    its probability. ``to_go`` and ``costs`` are work arrays with one entry
    per battery level. Backwards over the stages, each level ``g`` tries every
    level ``a``: up to ``g`` the battery serves the load down to ``a``, above
    it the grid charges up to ``a``. The cheapest mean cost wins, and the
    lower ``a`` on a tie. Energy left after the last stage has no value.

    A stage has one reserve and one target for whatever the battery then
    holds: the highest that any level asks for.
    """
    levels = len(to_go)
    step = battery.usable_wh / (levels - 1)
    to_go[:] = 0.0
    for stage in range(len(hours) - 1, -1, -1):
        keep = 0
        buy = -1
        for g in range(levels):
            best = math.inf
            choice = g
            for a in range(0 if may_discharge[stage] else g, levels if may_charge[stage] else g + 1):
                cost = 0.0
                for day in range(len(weights)):
                    end, imported, export, taken = stage_flows(
                        g * step,
                        pv_dc_wh[day, stage],
                        load_wh[day, stage],
                        a * step,
                        a * step if a > g else math.nan,
                        hours[stage],
                        battery,
                    )
                    cost += weights[day] * (
                        imported * import_per_wh[stage]
                        - export * export_per_wh[stage]
                        + taken * wear_per_wh
                        + cost_at(end, to_go, step)
                    )
                if cost < best - _TIE:
                    best = cost
                    choice = a
            costs[g] = best
            if choice > g:
                buy = max(buy, choice)
            else:
                keep = max(keep, choice)
        for g in range(levels):
            to_go[g] = costs[g]
        target[stage] = buy / (levels - 1) if buy >= 0 else math.nan
        reserve[stage] = max(keep, buy) / (levels - 1) if may_discharge[stage] else 0.0


def stage_starts(
    day_starts: Sequence[int], slot_keys: Sequence[SlotKey], charge: np.ndarray, discharge: np.ndarray
) -> np.ndarray:
    """The first step of each stage over the days of ``day_starts``.

    A stage is an hour of the local clock, cut where the permission to charge
    or discharge changes. A repeated hour of a clock change is an hour of its own.
    """
    count = day_starts[-1]
    hours = np.array([(wall // 3600, fold) for wall, fold in slot_keys[:count]]).reshape(-1, 2)
    first = np.zeros(count, dtype=bool)
    first[list(day_starts[:-1])] = True
    first[1:] |= (hours[1:] != hours[:-1]).any(axis=1)
    first[1:] |= (charge[1:count] != charge[: count - 1]) | (discharge[1:count] != discharge[: count - 1])
    return np.flatnonzero(first)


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
    """The reserve and the grid target of every step, as fractions of the usable energy; NaN targets buy nothing.

    ``pv_dc_w`` and ``load_w`` have one possible day per row, ``weights`` in
    proportion to how probable each is. ``starts`` is :func:`stage_starts`. A
    stage has the mean price of its steps.
    """
    validate_execution_backend(execution_backend)
    count = len(charge)
    if min(battery.usable_wh, battery.charge_efficiency, battery.discharge_efficiency) <= 0.0:
        return np.zeros(count), np.full(count, np.nan)
    lengths = np.diff(starts, append=count)
    reserve, target = np.empty(len(starts)), np.empty(len(starts))
    arguments = (
        np.add.reduceat(pv_dc_w, starts, axis=1) * hours_per_step,
        np.add.reduceat(load_w, starts, axis=1) * hours_per_step,
        weights / weights.sum(),
        np.add.reduceat(import_price_per_kwh, starts) / lengths / 1000.0,
        np.add.reduceat(export_price_per_kwh, starts) / lengths / 1000.0,
        wear_cost_per_kwh / 1000.0,
        lengths * hours_per_step,
        charge[starts],
        discharge[starts],
        battery,
        np.empty(levels),
        np.empty(levels),
        reserve,
        target,
    )
    if execution_backend == "python":
        plan_stages(*arguments)
    else:
        from breos._numba_dispatch import _run_hourly_plan_numba

        _run_hourly_plan_numba(*arguments)
    return np.repeat(reserve, lengths), np.repeat(target, lengths)

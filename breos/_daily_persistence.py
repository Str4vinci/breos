"""Experimental daily-persistence smart charging (ADR 0002 A12).

``[smart_charging] mode = "daily_persistence"`` keeps the fixed-target
instruction layout, a discharge gate on the discharge periods and a grid
target on the charge periods, but chooses the target once per configured-zone
civil day while the App runs. Each day it:

1. forecasts the planner's window by repeating the last complete observed
   civil day (PV DC, load and input temperature), slot by local wall-clock
   time and DST fold;
2. builds a fresh :class:`~breos._daily_targets.DailyTargetProblem` on that
   forecast, the known tariff, and the battery's live state: measured stored
   energy, state of health and resistance-adjusted efficiencies;
3. solves it and executes the first day's target only.

The optional ``wear_cost_per_kwh`` (ADR 0002 A17) adds a planning weight per
kWh of DC energy the battery discharges to each solve's cost. It moves only
the targets the planner picks; the run's money and ageing come from the
dispatch and the degradation model as before.

With ``overlap_policy = "hold_target"`` (ADR 0002 A18) a period may be both a
charge and a discharge period. On its steps the day's target is also the
discharge floor, in every candidate the planner evaluates and in the day it
executes: :func:`~breos._daily_targets.daily_target_instructions` places both.

Forecasts that use persistence wait for one complete observed local day.
Until then the day runs with no grid target: PV charging and the discharge gate
still apply, and a period that both charges and discharges has no floor
(reserve 0), as on a target-0 day. The planner prices energy that ends its
window below the day's starting energy (``preserve_start_energy``); that is
a planning penalty, not a dispatch instruction, and the live battery carries
its physical state from year to year as every App run does.

With ``decision_boundary = "charge_window_start"`` (ADR 0002 A19) the
controller decides at the start of each charge window instead, a window
being a run of consecutive charge steps, and holds that target until the
next window starts, across midnight and through a weekend-long window. The
decision sees the battery's state at the window start, and its forecast
repeats the local day before it: each wall-clock slot's most recent
observation, from the current day so far and the last complete local day.
Each planning stage is one window, from its start to the next window's
start, over the windows that start within ``forecast_horizon_days`` days.
Until a complete local day has been observed a window starts with no grid
target when the forecast uses persistence, and holds none until the next window.
A perfect forecast plans at the first decision because its inputs are already available.

With ``target_interval = "hour"`` (ADR 0002 A22) the plan of each midnight
holds one target per hour instead of one per day, and its first day is
executed. The planner is the same: its stages are hours. With every period in
both period lists and ``hold_target``, an hour's target covers all that the
battery can do: below it the grid charges, above it the battery serves the
load down to it.

The controller runs through the private civil-day seam in
:mod:`breos._controller`: it sees no current or future PV, load or
temperature, and the canonical dispatch step, run by the App's projection,
remains the only simulation of the battery.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any, Sequence, cast

import numpy as np
import pandas as pd

from breos._controller import (
    ControllerDayDecision,
    ControllerDayInput,
    KnownTariffHorizon,
    ObservedCivilDay,
    PendingObservedCivilDay,
    SlotKey,
)
from breos._daily_targets import (
    DailyTargetPlan,
    DailyTargetProblem,
    charge_window_day_starts,
    charge_window_starts,
    daily_target_instructions,
    solve_daily_targets,
    target_grid,
)
from breos._dispatch import lfp_capacity_factor
from breos._planner_forecast import PlannerForecast
from breos.battery import BatteryConfig
from breos.dispatch_instructions import DispatchInstructions
from breos.smart_charging import TERMINAL_CONVENTION, SmartChargingSpec, check_tariff_periods, period_layout
from breos.tariffs import HolidayCoverageError, ResolvedTariff, TariffSpec, classify_tariff_periods
from breos.utils import get_hours_per_step

# Version identifiers of the policy and of the planner it solves, recorded in
# provenance. A change to either's decisions bumps its version.
CONTROLLER_VERSION = "1"
# The period label of a step no schedule could classify; no charge period has it.
_UNCLASSIFIED_PERIOD = ""
PLANNER_VERSION = "1"
FORECAST_POLICY = "repeat_previous_complete_local_day"
WARM_START_POLICY = "no_grid_until_one_complete_local_day"
PLANNER_TERMINAL_POLICY = "preserve_start_energy"
# The same, deciding at charge-window starts (ADR 0002 A19). The civil-day
# policy keeps its own identifiers.
WINDOW_POLICY = {
    "controller_version": "2",
    "planner_version": "2",
    "forecast_policy": "repeat_local_day_before_decision",
    "warm_start_policy": "no_grid_until_a_window_after_one_complete_local_day",
}
# The forecast policy of each planner forecast other than persistence
# (ADR 0002 A20): a weather forecast for PV, or perfect information on PV,
# load and temperature.
FORECAST_POLICIES = {
    "weather": "weather_forecast_pv_by_published_lead_load_temperature_persistence",
    "perfect": "perfect_information_reference",
}
# The candidate targets' placeholder on the layout: any finite value marks a
# charge step; the planner replaces it with each day's target, and with it
# the held floor of a step that also discharges.
_CHARGE_STEP = 1.0


def persistence_forecast(
    observed: ObservedCivilDay, slot_keys: Sequence[SlotKey]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PV DC, load and input temperature for ``slot_keys``, repeated from ``observed``.

    Slots match by configured-zone wall-clock time and DST fold, never by
    position, so a 23- or 25-hour day on either side keeps every other slot
    on its own wall time and the tariff's periods stay aligned. A target slot
    in the repeated hour of a fall-back day (fold 1) that the observed day
    does not repeat reuses the observed sample at the same wall time. A
    target slot the observed day lacks entirely, such as the hour a
    spring-forward day skips, is interpolated linearly in wall time between
    the observed slots on either side (the nearest one when only one side
    has a slot).
    """
    position = {key: index for index, key in enumerate(observed.slot_keys)}
    # Each wall time's first occurrence, in wall-time order, for interpolation.
    first: dict[int, int] = {}
    for index, (wall, _fold) in enumerate(observed.slot_keys):
        first.setdefault(wall, index)
    walls = sorted(first.items())
    wall_times = [wall for wall, _ in walls]
    series = (
        np.asarray(observed.pv_dc_w, dtype=np.float64),
        np.asarray(observed.load_w, dtype=np.float64),
        np.asarray(observed.temperature_c, dtype=np.float64),
    )
    out = tuple(np.empty(len(slot_keys), dtype=np.float64) for _ in series)
    for target, (wall, fold) in enumerate(slot_keys):
        source = position.get((wall, fold))
        if source is None and fold:
            source = position.get((wall, 0))
        if source is not None:
            for values, result in zip(series, out, strict=True):
                result[target] = values[source]
            continue
        right = bisect.bisect_left(wall_times, wall)
        if right == 0 or right == len(walls):
            nearest = walls[min(right, len(walls) - 1)][1]
            for values, result in zip(series, out, strict=True):
                result[target] = values[nearest]
            continue
        (left_wall, left), (right_wall, right_index) = walls[right - 1], walls[right]
        weight = (wall - left_wall) / (right_wall - left_wall)
        for values, result in zip(series, out, strict=True):
            result[target] = values[left] + weight * (values[right_index] - values[left])
    pv, load, temperature = out
    return pv, load, temperature


@dataclass(frozen=True)
class DailyPersistenceController:
    """The ``daily_persistence`` policy as a private daily controller (ADR 0002 A11, A12).

    ``spec`` is a resolved ``daily_persistence`` spec: its periods, grid-charge
    efficiency and import limit fix the instruction layout, and its planner
    settings the solve. ``hours_per_step`` is the simulation's step and
    ``execution_backend`` the backend the planner's day transitions run on,
    the simulation's own. Under ``civil_day`` it keeps no policy state:
    every decision follows from the day's input. Under
    ``charge_window_start`` the policy state is the target in force (None for
    none), carried across midnights and the year seam (ADR 0002 A2) until the
    next window starts.
    """

    spec: SmartChargingSpec
    hours_per_step: float
    execution_backend: str
    # The planner's forecast in place of persistence (ADR 0002 A20); None is
    # persistence.
    forecast: PlannerForecast | None = None
    # None for a repeated calendar, whose final step precedes its first.
    preceding_period: str | None = None

    def __post_init__(self) -> None:
        if self.spec.mode != "daily_persistence":
            raise ValueError("a daily-persistence controller needs a spec with mode = 'daily_persistence'")
        wanted = self.spec.forecast not in (None, "persistence")
        if wanted != (self.forecast is not None):
            raise ValueError("the controller's forecast must match smart_charging.forecast")

    @classmethod
    def for_run(
        cls,
        spec: SmartChargingSpec,
        tariff: ResolvedTariff,
        *,
        freq: str,
        execution_backend: str,
        forecast: PlannerForecast | None = None,
        standalone_tariff: TariffSpec | None = None,
    ) -> DailyPersistenceController:
        """The controller for a run on ``tariff``'s calendar at resolution ``freq``."""
        check_tariff_periods(spec, tariff)
        hours = get_hours_per_step(freq)
        preceding = None
        if standalone_tariff is not None and spec.decision_boundary == "charge_window_start" and len(tariff.index):
            start = tariff.index[0]
            # The run index already passed the resolution check. Classify just
            # the lookback instant, which requires holiday coverage for its year.
            lookback = pd.DatetimeIndex([start - pd.Timedelta(hours=hours)])
            try:
                preceding = classify_tariff_periods(
                    lookback,
                    standalone_tariff.schedule,
                    timezone=tariff.timezone,
                    study_date=standalone_tariff.study_date or start.tz_convert(tariff.timezone).date(),
                    boundary_policy=standalone_tariff.boundary_policy,
                )[0]
            except HolidayCoverageError:
                # A holiday calendar can start on the run's first day, so the
                # step before it has no day type. Count it as outside every
                # charge period: a run that opens in one plans at its first
                # step, whatever the window's end.
                preceding = _UNCLASSIFIED_PERIOD
        return cls(spec, hours, execution_backend, forecast, preceding)

    def _forecast(
        self, day: ControllerDayInput, observed: ObservedCivilDay | None, slot_keys: Sequence[SlotKey]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The planner's PV, load and temperature for ``slot_keys`` from ``day``'s decision.

        Persistence, with the PV (or, under ``perfect``, every series) of the
        configured forecast in its place (ADR 0002 A20).
        """
        if self.forecast is not None and self.forecast.kind == "perfect":
            return self.forecast.series(day, len(slot_keys))
        assert observed is not None
        pv, load, temperature = persistence_forecast(observed, slot_keys)
        if self.forecast is None:
            return pv, load, temperature
        return self.forecast.series(day, len(slot_keys), pv, load, temperature)

    @property
    def _uses_perfect_forecast(self) -> bool:
        return self.forecast is not None and self.forecast.kind == "perfect"

    @property
    def windowed(self) -> bool:
        """Whether targets are decided at charge-window starts (ADR 0002 A19), not civil midnights."""
        return self.spec.decision_boundary == "charge_window_start"

    @property
    def hourly(self) -> bool:
        """Whether each hour has its own target (ADR 0002 A22)."""
        return self.spec.target_interval == "hour"

    @property
    def tariff_horizon_days(self) -> int:
        horizon = self.spec.forecast_horizon_days
        assert horizon is not None
        # A window decision needs the rest of its own day, the planning days,
        # and the last planned window's run to the next window start.
        return horizon + 2 if self.windowed else horizon

    def compiled_plan(self, tariff: ResolvedTariff) -> tuple[SmartChargingSpec, DispatchInstructions] | None:
        """The spec and the year's instruction layout for :mod:`breos._planner_span`, or None where it plans otherwise.

        It repeats :meth:`decide_day` for a target per civil day, on the persistence forecast.
        A subclass may decide otherwise, so it plans in Python.
        """
        if type(self) is not DailyPersistenceController:
            return None
        if (
            self.windowed
            or self.hourly
            or self.forecast is not None
            or len(target_grid(self._setting("target_levels"))) < 2
        ):
            return None
        layout = period_layout(self.spec, tariff.period_labels, _CHARGE_STEP)
        return None if layout.export_soc_floor is not None else (self.spec, layout)

    def decision_starts(self, tariff: ResolvedTariff) -> np.ndarray | None:
        """The charge-window starts of ``tariff``'s calendar, or None when deciding civil days.

        A standalone period follows its preceding tariff step. Replayed project
        years follow the calendar's last step (ADR 0002 A2).
        """
        if not self.windowed:
            return None
        charge = np.isin(np.asarray(tariff.period_labels, dtype=object), self.spec.charge_periods)
        previous_charge = (
            self.preceding_period in self.spec.charge_periods
            if self.preceding_period is not None
            else bool(len(charge) and charge[-1])
        )
        return charge_window_starts(charge, previous_charge=previous_charge)

    def decide_day(self, day: ControllerDayInput, policy_state: object | None) -> ControllerDayDecision:
        if self.windowed:
            return self._decide_window(day, policy_state)
        horizon = day.tariff
        count = day.decision_step_count
        layout = period_layout(self.spec, horizon.period_labels, _CHARGE_STEP)
        observed = day.last_complete_observed_day
        if observed is None and not self._uses_perfect_forecast:
            # Warm start: no complete day to repeat yet, so no grid target,
            # and no held floor on a period that both charges and discharges.
            today = daily_target_instructions(layout.take(slice(count)), (0, count), [np.nan])
            return ControllerDayDecision(today, policy_state)

        stages = horizon.civil_day_offsets
        if self.hourly:
            stages = hour_starts(stages, horizon.slot_keys)
        plan = self._solve(day, observed, layout, len(horizon.slot_keys), stages)
        # Only today's targets are executed; tomorrow is planned again.
        executed = [start for start in stages[:-1] if start < count]
        today = daily_target_instructions(layout.take(slice(count)), (*executed, count), plan.targets[: len(executed)])
        return ControllerDayDecision(today, policy_state)

    def _decide_window(self, day: ControllerDayInput, policy_state: object | None) -> ControllerDayDecision:
        """One target per charge window, decided at its start and held until the next starts.

        ``policy_state`` is the target in force, None for none. Every step of
        the decision span takes one target: a later window start in the span
        is decided again by the session, which overwrites the rest.
        """
        horizon = day.tariff
        count = day.decision_step_count
        layout = period_layout(self.spec, horizon.period_labels, _CHARGE_STEP)
        held = math.nan if policy_state is None else float(cast(float, policy_state))
        if not day.decision_start:
            today = daily_target_instructions(layout.take(slice(count)), (0, count), [held])
            return ControllerDayDecision(today, policy_state)
        perfect = self._uses_perfect_forecast
        observed = None if perfect else observed_day_before(day.last_complete_observed_day, day.observed_today)
        if observed is None and not perfect:
            target = math.nan
        else:
            end, day_starts = window_plan_span(horizon, layout, self.tariff_horizon_days - 2)
            target = float(self._solve(day, observed, layout, end, day_starts).targets[0])
        today = daily_target_instructions(layout.take(slice(count)), (0, count), [target])
        return ControllerDayDecision(today, None if math.isnan(target) else target)

    def _solve(
        self,
        day: ControllerDayInput,
        observed: ObservedCivilDay | None,
        layout: DispatchInstructions,
        end: int,
        day_starts: tuple[int, ...],
    ) -> DailyTargetPlan:
        """Plan the horizon's first ``end`` steps from the battery's state, ending as much charged as it starts."""
        horizon = day.tariff
        pv, load, temperature = self._forecast(day, observed, horizon.slot_keys[:end])
        battery = BatteryConfig(**cast("dict[str, Any]", dict(day.battery_config)))
        state = day.battery_state
        problem = DailyTargetProblem(
            pv_dc_w=pv,
            load_w=load,
            temperature_c=temperature,
            import_price_per_kwh=np.asarray(horizon.import_price_per_kwh[:end], dtype=np.float64),
            export_price_per_kwh=np.asarray(horizon.export_price_per_kwh[:end], dtype=np.float64),
            day_starts=day_starts,
            instructions=layout.take(slice(end)),
            battery_config=battery,
            hours_per_step=self.hours_per_step,
            soh_fraction=state.soh_fraction,
            eff_charge=state.charge_efficiency,
            eff_discharge=state.discharge_efficiency,
        )
        return solve_daily_targets(
            problem,
            initial_energy_wh=state.energy_wh,
            target_levels=self._setting("target_levels"),
            soc_states=self._setting("soc_states"),
            terminal_energy_wh=preserve_start_energy(battery, state.energy_wh, state.soh_fraction, temperature),
            free_terminal=False,
            execution_backend=self.execution_backend,
            wear_cost_per_kwh=self._wear_cost(),
        )

    def _setting(self, name: str) -> int:
        value = getattr(self.spec, name)
        assert isinstance(value, int)
        return value

    def _wear_cost(self) -> float:
        value = self.spec.wear_cost_per_kwh
        assert isinstance(value, float)
        return value


def observed_day_before(
    last_complete: ObservedCivilDay | None, today: PendingObservedCivilDay | None
) -> ObservedCivilDay | None:
    """The local day before a decision: each slot's most recent observation (ADR 0002 A19).

    The current day's observed slots replace the last complete day's slots
    at the same wall time and fold, and add any it lacks. When the last
    complete day is the day before, this is the 24 hours (23 or 25 across a
    DST change) that end at the decision. None until one complete day has
    been observed. A slot the last complete day lacks is appended after its
    slots, so the result is not in local-slot order: it is read by slot key
    only, as :func:`persistence_forecast` does.
    """
    if last_complete is None:
        return None
    if today is None or today.captured_slots == 0:
        return last_complete
    keys = list(last_complete.slot_keys)
    series = [list(last_complete.pv_dc_w), list(last_complete.load_w), list(last_complete.temperature_c)]
    index = {key: position for position, key in enumerate(keys)}
    for key, *values in zip(today.slot_keys, today.pv_dc_w, today.load_w, today.temperature_c, strict=True):
        if values[0] is None:
            continue
        position = index.get(key)
        if position is None:
            index[key] = len(keys)
            keys.append(key)
            for column, value in zip(series, values, strict=True):
                column.append(float(cast(float, value)))
        else:
            for column, value in zip(series, values, strict=True):
                column[position] = float(cast(float, value))
    return ObservedCivilDay(
        today.logical_day_ordinal,
        today.local_date,
        today.timezone,
        tuple(keys),
        tuple(series[0]),
        tuple(series[1]),
        tuple(series[2]),
    )


def window_plan_span(
    horizon: KnownTariffHorizon, layout: DispatchInstructions, planning_days: int
) -> tuple[int, tuple[int, ...]]:
    """How many horizon steps a window decision plans, and its windows' starts in them (ADR 0002 A19).

    The plan covers the windows that start before the decision's wall-clock
    time ``planning_days`` civil days later, the decision's own window
    first, each to the next window's start. The last one is cut where the
    known horizon ends.
    """
    keys, offsets = horizon.slot_keys, horizon.civil_day_offsets
    limit = len(keys)
    if len(offsets) > planning_days + 1:
        lo, hi = offsets[planning_days], offsets[planning_days + 1]
        wall = keys[0][0]
        limit = next((lo + i for i, key in enumerate(keys[lo:hi]) if key[0] >= wall), hi)
    starts = charge_window_day_starts(layout)
    end = next((start for start in starts[1:] if start >= limit), len(keys))
    return end, tuple(start for start in starts if start < end) + (end,)


def hour_starts(day_starts: Sequence[int], slot_keys: Sequence[SlotKey]) -> tuple[int, ...]:
    """The first step of each hour of the local clock in each day of ``day_starts``, followed by the step count.

    A repeated hour of a clock change is an hour of its own.
    """
    hours = [(wall // 3600, fold) for wall, fold in slot_keys[: day_starts[-1]]]
    firsts = {step for step in range(1, len(hours)) if hours[step] != hours[step - 1]}
    return tuple(sorted(firsts | set(day_starts)))


def preserve_start_energy(
    battery: BatteryConfig, energy_wh: float, soh_fraction: float, temperature_c: Sequence[float] | np.ndarray
) -> float:
    """The ``preserve_start_energy`` terminal target of one rolling solve, in Wh.

    The day's measured starting energy, capped at the most the battery can
    hold at the forecast's final temperature: the max-SOC energy of the
    pack at its current health.
    """
    final = float(temperature_c[-1])
    capacity = battery.nominal_energy_wh * soh_fraction * battery.max_soc * lfp_capacity_factor(final)
    return min(float(energy_wh), capacity)


def daily_persistence_provenance(
    spec: SmartChargingSpec,
    tariff: ResolvedTariff,
    executed: DispatchInstructions | None = None,
    initial_stored_energy: dict[str, float] | None = None,
    final_stored_energy: dict[str, float] | None = None,
    forecast: PlannerForecast | None = None,
) -> dict[str, Any]:
    """A JSON-safe record of a daily-persistence run for provenance.

    ``executed`` is every instruction the run dispatched, in project order
    across all its years; its hash identifies what the policy did without
    exposing its forecasts or per-day targets. Without it, the record is that of
    a study whose designs each plan for themselves. A run with a planner forecast
    other than persistence (ADR 0002 A20) also records it under ``planner_forecast``.
    """
    policy = {
        "controller_version": CONTROLLER_VERSION,
        "planner_version": PLANNER_VERSION,
        "forecast_policy": FORECAST_POLICY,
        "warm_start_policy": WARM_START_POLICY,
    }
    if spec.decision_boundary == "charge_window_start":
        policy.update(WINDOW_POLICY)
    record: dict[str, Any] = {
        "mode": spec.mode,
        "overlap_policy": spec.overlap_policy,
        "decision_boundary": spec.decision_boundary,
        "experimental": True,
        "controller_version": policy["controller_version"],
        "planner_version": policy["planner_version"],
        "charge_periods": list(spec.charge_periods),
        "discharge_periods": list(spec.discharge_periods),
        "grid_charge_efficiency": spec.grid_charge_efficiency,
        # None, not math.inf: strict JSON has no infinity.
        "grid_import_limit_w": spec.grid_import_limit_w,
        "forecast_horizon_days": spec.forecast_horizon_days,
        "target_levels": spec.target_levels,
        "soc_states": spec.soc_states,
        "wear_cost_per_kwh": spec.wear_cost_per_kwh,
        "forecast_policy": policy["forecast_policy"],
        "warm_start_policy": policy["warm_start_policy"],
        "planner_terminal_policy": PLANNER_TERMINAL_POLICY,
        "terminal_convention": TERMINAL_CONVENTION,
        "schedule_hash": tariff.schedule_hash,
    }
    if executed is not None:
        assert initial_stored_energy is not None and final_stored_energy is not None
        record["instruction_hash"] = executed.instruction_hash()
        record["initial_stored_energy"] = dict(initial_stored_energy)
        record["final_stored_energy"] = dict(final_stored_energy)
    if spec.target_interval == "hour":
        # Only these runs carry it, so the others' records are unchanged.
        record["target_interval"] = "hour"
        record["planner_version"] = "3"
    if forecast is not None:
        record["forecast_policy"] = FORECAST_POLICIES[forecast.kind]
        record["planner_forecast"] = forecast.record()
        if forecast.kind == "perfect":
            record["controller_version"] = "3"
            record["warm_start_policy"] = "plan_at_first_decision"
    return record

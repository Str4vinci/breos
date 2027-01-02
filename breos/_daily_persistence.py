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
holds a plan for each hour instead of one target per day, and its first day is
executed. Another planner makes it, :mod:`breos._hourly_plan`: it prepares for
the last ten local days at once instead of repeating one, and gives each hour a
reserve, which the battery keeps, and a grid target only where buying pays.

The controller runs through the private civil-day seam in
:mod:`breos._controller`: it sees no current or future PV, load or
temperature, and the canonical dispatch step, run by the App's projection,
remains the only simulation of the battery.
"""

from __future__ import annotations

import bisect
import functools
import math
from dataclasses import dataclass, replace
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
    full_terminal_energy_wh,
    solve_daily_targets,
    target_grid,
)
from breos._hourly_plan import plan_battery, plan_hours, stage_starts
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
# The hourly plan (ADR 0002 A22): how many past days it prepares for at once,
# and how much a day counts against the day after it.
PAST_DAYS = {"persistence": (10, 0.75), "weather": (28, 0.9)}
# PV under a weather forecast stays below the forecast or this many times the
# most of the past days in that hour, whichever is more.
FORECAST_HEADROOM = 1.05
HOURLY_POLICY = {
    "planner_version": "4",
    "forecast_policy": "recent_complete_local_days_as_scenarios",
    "planner_terminal_policy": "free",
}
HOURLY_WEATHER_POLICY = "weather_forecast_pv_with_errors_of_recent_days_load_of_recent_days"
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
    left, right, weight = _slot_sources(observed.slot_keys, tuple(slot_keys))
    pv, load, temperature = (
        _on_slots(np.asarray(series, dtype=np.float64), left, right, weight)
        for series in (observed.pv_dc_w, observed.load_w, observed.temperature_c)
    )
    return pv, load, temperature


def _on_slots(values: np.ndarray, left: np.ndarray, right: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return values[left] + weight * (values[right] - values[left])


@functools.lru_cache(maxsize=256)
def _slot_sources(
    observed: tuple[SlotKey, ...], wanted: tuple[SlotKey, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two observed slots each wanted slot lies between, and the weight of the second (:func:`persistence_forecast`)."""
    position = {key: index for index, key in enumerate(observed)}
    # Each wall time's first occurrence, in wall-time order, for interpolation.
    first: dict[int, int] = {}
    for index, (wall, _fold) in enumerate(observed):
        first.setdefault(wall, index)
    walls = sorted(first.items())
    wall_times = [wall for wall, _ in walls]
    left, right = (np.empty(len(wanted), dtype=np.int64) for _ in range(2))
    weight = np.zeros(len(wanted))
    for target, (wall, fold) in enumerate(wanted):
        source = position.get((wall, fold))
        if source is None and fold:
            source = position.get((wall, 0))
        if source is None:
            above = bisect.bisect_left(wall_times, wall)
            if 0 < above < len(walls):
                (left_wall, left[target]), (right_wall, right[target]) = walls[above - 1], walls[above]
                weight[target] = (wall - left_wall) / (right_wall - left_wall)
                continue
            source = walls[min(above, len(walls) - 1)][1]
        left[target] = right[target] = source
    return left, right, weight


@dataclass(frozen=True, slots=True, eq=False)
class PastDay:
    """A complete local day as the hourly plan remembers it, and the PV forecast it was planned on."""

    logical_day_ordinal: int
    slot_keys: tuple[SlotKey, ...]
    pv_dc_w: np.ndarray
    load_w: np.ndarray
    forecast_pv_dc_w: np.ndarray | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PastDays:
    """The policy state of the hourly plan: the last days, newest last, and today's PV forecast.

    ``forecast`` waits for its day to end: the error it made is known only then.
    """

    days: tuple[PastDay, ...] = ()
    forecast: tuple[int, tuple[SlotKey, ...], np.ndarray] | None = None

    def with_day(self, observed: ObservedCivilDay | None, kept: int) -> PastDays:
        """The state once ``observed`` is over, holding the last ``kept`` days."""
        if observed is None or (self.days and self.days[-1].logical_day_ordinal == observed.logical_day_ordinal):
            return self
        forecast = None
        if self.forecast is not None and self.forecast[0] == observed.logical_day_ordinal:
            _, keys, values = self.forecast
            forecast = _on_slots(values, *_slot_sources(keys, observed.slot_keys))
        day = PastDay(
            observed.logical_day_ordinal,
            observed.slot_keys,
            np.asarray(observed.pv_dc_w, dtype=np.float64),
            np.asarray(observed.load_w, dtype=np.float64),
            forecast,
        )
        return PastDays((*self.days, day)[-kept:], self.forecast)


@dataclass(frozen=True)
class DailyPersistenceController:
    """The ``daily_persistence`` policy as a private daily controller (ADR 0002 A11, A12).

    ``spec`` is a resolved ``daily_persistence`` spec: its periods, grid-charge
    efficiency and import limit fix the instruction layout, and its planner
    settings the solve. ``hours_per_step`` is the simulation's step and
    ``execution_backend`` the backend the planner's day transitions run on,
    the simulation's own. With a target per civil day it keeps no policy state:
    every decision follows from the day's input. With one per hour the policy
    state is the last days (:class:`PastDays`). Under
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

        It repeats :meth:`decide_day` for a target per civil day or per hour, on the persistence forecast.
        A subclass may decide otherwise, so it plans in Python.
        """
        if type(self) is not DailyPersistenceController:
            return None
        if self.windowed or self.forecast is not None or len(target_grid(self._setting("target_levels"))) < 2:
            return None
        layout = period_layout(self.spec, tariff.period_labels, _CHARGE_STEP)
        return None if layout.export_soc_floor is not None else (self.spec, layout)

    @property
    def days_remembered(self) -> int:
        """How many past days the policy state holds."""
        return PAST_DAYS["persistence" if self.forecast is None else "weather"][0] if self.hourly else 0

    def state_after(self, days: Sequence[ObservedCivilDay], policy_state: object | None) -> object | None:
        """The policy state once the day after ``days``, the last :attr:`days_remembered`, is decided on persistence."""
        if not self.hourly:
            return policy_state
        past = PastDays()
        for day in days:
            past = past.with_day(day, self.days_remembered)
        return past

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
        if self.hourly:
            return self._decide_hours(day, policy_state)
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
        plan = self._solve(day, observed, layout, len(horizon.slot_keys), stages)
        # Only today's targets are executed; tomorrow is planned again.
        executed = [start for start in stages[:-1] if start < count]
        today = daily_target_instructions(layout.take(slice(count)), (*executed, count), plan.targets[: len(executed)])
        return ControllerDayDecision(today, policy_state)

    def _decide_hours(self, day: ControllerDayInput, policy_state: object | None) -> ControllerDayDecision:
        """A reserve and a grid target for each hour, planned on the last days at once (ADR 0002 A22).

        ``policy_state`` is a :class:`PastDays`, None before the first decision.
        """
        horizon = day.tariff
        count = day.decision_step_count
        layout = period_layout(self.spec, horizon.period_labels, _CHARGE_STEP)
        _, day_weight = PAST_DAYS["persistence" if self.forecast is None else "weather"]
        past = PastDays() if policy_state is None else cast(PastDays, policy_state)
        past = past.with_day(day.last_complete_observed_day, self.days_remembered)
        reserve, target = np.zeros(count), np.full(count, np.nan)
        # Warm start: with no complete day to learn from, the battery serves the load and buys nothing.
        if past.days or self._uses_perfect_forecast:
            pv, load, weights, past = self._possible_days(day, past, day_weight)
            config = BatteryConfig(**cast("dict[str, Any]", dict(day.battery_config)))
            state = day.battery_state
            charge = ~np.isnan(layout.grid_target_fraction)
            wall, fold = np.array(horizon.slot_keys, dtype=np.int64).T
            stages = np.flatnonzero(
                stage_starts(horizon.civil_day_offsets, wall, fold, charge, layout.discharge_allowed)
            )
            planned = plan_hours(
                pv,
                load,
                weights,
                np.asarray(horizon.import_price_per_kwh, dtype=np.float64),
                np.asarray(horizon.export_price_per_kwh, dtype=np.float64),
                charge,
                layout.discharge_allowed,
                stages,
                hours_per_step=self.hours_per_step,
                battery=plan_battery(
                    config,
                    state.soh_fraction,
                    state.charge_efficiency,
                    state.discharge_efficiency,
                    layout.grid_charge_efficiency,
                    layout.grid_import_limit_w,
                ),
                levels=self._setting("target_levels"),
                wear_cost_per_kwh=self._wear_cost(),
                execution_backend=self.execution_backend,
            )
            # Only today is executed; tomorrow is planned again.
            reserve, target = (values[:count] for values in planned)
        today = replace(layout.take(slice(count)), reserve_fraction=reserve, grid_target_fraction=target)
        return ControllerDayDecision(today, past)

    def _possible_days(
        self, day: ControllerDayInput, past: PastDays, day_weight: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, PastDays]:
        """The PV and load of the days the plan prepares for, one per row, their weights, and the state to keep.

        Under persistence they are the past days themselves. Under a weather
        forecast each is the forecast plus the error it made on a past day,
        with that day's load; a past day that had no forecast is left out. A
        step without a published forecast repeats the day before, as for
        daily targets, and has no error.
        """
        keys = day.tariff.slot_keys
        if self._uses_perfect_forecast:
            assert self.forecast is not None
            pv, load, _ = self.forecast.series(day, len(keys))
            return pv[None], load[None], np.ones(1), past
        sources = [_slot_sources(known.slot_keys, keys) for known in past.days]
        pv = np.array([_on_slots(known.pv_dc_w, *slots) for known, slots in zip(past.days, sources, strict=True)])
        load = np.array([_on_slots(known.load_w, *slots) for known, slots in zip(past.days, sources, strict=True)])
        weights = day_weight ** np.arange(len(past.days))[::-1]
        if self.forecast is None:
            return pv, load, weights, past
        # NaN marks the steps that no published forecast covers, today and on the past days.
        unpublished = np.full(len(keys), np.nan)
        forecast, _, _ = self.forecast.series(day, len(keys), unpublished, load[-1], unpublished)
        today = slice(day.decision_step_count)
        past = replace(past, forecast=(day.logical_day_ordinal, keys[today], forecast[today]))
        told = [
            None if known.forecast_pv_dc_w is None else _on_slots(known.forecast_pv_dc_w, *slots)
            for known, slots in zip(past.days, sources, strict=True)
        ]
        published = ~np.isnan(forecast)
        with_forecast = [i for i, values in enumerate(told) if values is not None and not np.isnan(values).all()]
        if not with_forecast:
            return np.where(published, forecast, pv[-1])[None], load[-1:], np.ones(1), past
        most = np.maximum(FORECAST_HEADROOM * pv.max(axis=0), forecast)
        error = np.nan_to_num(pv[with_forecast] - np.array([told[index] for index in with_forecast]))
        expected = np.where(published, np.clip(forecast + error, 0.0, most), pv[-1])
        return expected, load[with_forecast], weights[with_forecast], past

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
            # Never more than the battery can hold at the forecast's last temperature.
            terminal_energy_wh=min(float(state.energy_wh), full_terminal_energy_wh(problem)),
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
    hourly = spec.target_interval == "hour"
    if hourly:
        # Only these runs carry the interval and the past days, so the others' records are unchanged.
        record.update(HOURLY_POLICY, target_interval="hour")
        # The plan's levels are its stored-energy grid.
        del record["soc_states"]
        if forecast is None or forecast.kind == "weather":
            record["past_days"], record["past_day_weight"] = PAST_DAYS["persistence" if forecast is None else "weather"]
    if forecast is not None:
        record["forecast_policy"] = FORECAST_POLICIES[forecast.kind]
        record["planner_forecast"] = forecast.record()
        if forecast.kind == "weather" and hourly:
            record["forecast_policy"] = HOURLY_WEATHER_POLICY
        if forecast.kind == "perfect":
            record["controller_version"] = "3"
            record["warm_start_policy"] = "plan_at_first_decision"
    return record

"""Smart-charging controllers: tariff periods to dispatch instructions (ADR 0002).

A controller decides when the battery may discharge and how full the grid
may charge it. It does not simulate the battery: the canonical dispatch step
applies its :class:`~breos.dispatch_instructions.DispatchInstructions` under
every physical limit.

``fixed_target`` is the supported first strategy. On a step whose tariff period
is a charge period the grid may charge the battery toward
``target_usable_fraction`` of that step's usable window (ADR 0002 A7). On a
step whose period is a discharge period the battery may discharge. A step in
neither set does neither; PV may charge the battery on every step.
With ``overlap_policy = "hold_target"`` a period in both sets keeps the grid
target as its discharge floor: above it discharge is allowed, below it grid
charging is allowed. The default ``reject`` requires disjoint periods.

``discharge_only`` lets the battery discharge on a step whose period is a
discharge period and hold its charge on every other step. The grid never
charges it, so it takes no grid-charging settings; PV may still charge the
battery on every step. Discharging in every period is greedy dispatch.

App runs ``fixed_target`` and ``discharge_only`` on their resolved
instructions, which the tariff calendar fixes before the run.

``daily_persistence`` is experimental and runs in App and the optimizer (ADR 0002 A12). It keeps
the fixed-target layout but chooses each day's target at runtime: a private
controller (``breos._daily_persistence``) re-plans every civil day from a
forecast that repeats the last complete observed day. It has no static
instructions, so :func:`resolve_instructions` refuses it. It also takes
``hold_target`` (ADR 0002 A18): on a period in both sets the floor is each
day's planned target. With ``decision_boundary = "charge_window_start"`` (ADR
0002 A19) it decides one target at the start of each charge window instead of
each civil day, held until the next window starts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from numbers import Integral
from typing import Any, Collection, Sequence

import numpy as np

from breos._daily_targets import DEFAULT_HORIZON_DAYS, DEFAULT_SOC_STATES, DEFAULT_TARGET_LEVELS
from breos.config_schema import number
from breos.constants import BATTERY_COUPLINGS
from breos.dispatch_instructions import DispatchInstructions
from breos.tariffs import ExportMargin, ResolvedTariff

SMART_CHARGING_MODES = ("disabled", "fixed_target", "daily_persistence", "discharge_only")
OVERLAP_POLICIES = ("reject", "hold_target")
# The modes with a grid-charge target that ``hold_target`` can hold (ADR 0002 A14, A18).
HOLD_TARGET_MODES = ("fixed_target", "daily_persistence")
# The modes that plan targets at runtime; they take the planner settings.
PLANNER_MODES = ("daily_persistence",)
# The modes that never charge from the grid; they take discharge periods only.
DISCHARGE_ONLY_MODES = ("discharge_only",)
# The planner settings, their defaults (the planner's own) and their minima.
PLANNER_SETTINGS: dict[str, tuple[int, int]] = {
    "forecast_horizon_days": (DEFAULT_HORIZON_DAYS, 1),
    "target_levels": (DEFAULT_TARGET_LEVELS, 1),
    "soc_states": (DEFAULT_SOC_STATES, 2),
}
# The planner's wear cost (ADR 0002 A17), a planner setting that is a price,
# not an integer: currency per kWh of DC energy the battery discharges.
WEAR_COST_KEY = "wear_cost_per_kwh"
# When the planner decides (ADR 0002 A19): at each configured-zone civil
# midnight, the default, or at the start of each charge window.
DECISION_BOUNDARY_KEY = "decision_boundary"
DECISION_BOUNDARIES = ("civil_day", "charge_window_start")
# How long the planner holds one target: a civil day (or charge window), the
# default, or an hour, 24 targets decided together at midnight (ADR 0002 A22).
TARGET_INTERVAL_KEY = "target_interval"
TARGET_INTERVALS = ("day", "hour")
# What the planner forecasts PV with (ADR 0002 A20): the day before the
# decision repeated (the default), day-ahead weather forecasts, one file per
# lead day, or the run's own future (perfect information, a reference).
FORECAST_KEY = "forecast"
FORECASTS = ("persistence", "weather", "perfect")
FORECAST_FILES_KEY = "forecast_weather_files"
# Hours between a forecast's nominal issue (its valid time less one day per
# lead day) and its first use, for ``forecast = "weather"``.
PUBLICATION_DELAY_KEY = "forecast_publication_delay_hours"
DEFAULT_PUBLICATION_DELAY_HOURS = 6.0
# Every planner setting: the integers, the wear cost, the decision boundary
# and the forecast.
PLANNER_KEYS = (
    *PLANNER_SETTINGS,
    WEAR_COST_KEY,
    DECISION_BOUNDARY_KEY,
    TARGET_INTERVAL_KEY,
    FORECAST_KEY,
    FORECAST_FILES_KEY,
    PUBLICATION_DELAY_KEY,
)
# Normal App runs carry stored energy, origin shares and degradation from one
# project year into the next (ADR 0002, boundary and terminal conventions).
TERMINAL_CONVENTION = "physical_carry"
# ADR 0004 C7: a value the AC-coupled step would ignore is never accepted.
AC_GRID_CHARGE_EFFICIENCY_REFUSAL = (
    "'smart_charging.grid_charge_efficiency' is for a DC-coupled battery; an AC-coupled battery converts grid "
    "charge in its own inverter, at battery_inverter_efficiency. Remove it"
)

# Settings each mode must give. grid_charge_efficiency has no default: a
# DC-coupled battery's inverter model has no AC-to-DC path to derive one from
# (ADR 0002 A6); an AC-coupled battery's own inverter replaces it (ADR 0004
# C7), so it is refused there instead. daily_persistence plans its target, so
# it sets none; discharge_only never charges from the grid, so it sets its
# discharge periods alone.
_COMMON_REQUIRED = ("charge_periods", "discharge_periods", "grid_charge_efficiency")
_MODE_REQUIRED = {
    "fixed_target": ("target_usable_fraction", *_COMMON_REQUIRED),
    "daily_persistence": _COMMON_REQUIRED,
    "discharge_only": ("discharge_periods",),
}
# Settings a mode refuses: the fixed target where the planner picks it, the
# planner settings where there is no planner, and every grid-charging
# setting where the grid never charges.
_GRID_CHARGE_KEYS = ("target_usable_fraction", "charge_periods", "grid_charge_efficiency", "grid_import_limit_w")
_EXPORT_KEYS = ("export_periods", "export_min_soc")
_MODE_REFUSED = {
    "fixed_target": PLANNER_KEYS,
    "daily_persistence": ("target_usable_fraction", *_EXPORT_KEYS),
    "discharge_only": (*_GRID_CHARGE_KEYS, *PLANNER_KEYS),
}


def check_mode_settings(mode: str, given: Collection[str], coupling: str = "dc", forecast: str | None = None) -> None:
    """Raise unless the settings named in ``given`` suit ``mode`` and the battery's ``coupling``.

    ``given`` names the settings a ``[smart_charging]`` table or a spec sets,
    besides ``mode``; ``overlap_policy`` counts only against ``"disabled"``. ``forecast`` is the planner's
    forecast, ``"persistence"`` when None. The App's table check and
    :class:`SmartChargingSpec` share these rules.
    """
    if mode == "disabled":
        extra = sorted(given)
        if extra:
            raise ValueError(
                "'smart_charging.mode' = 'disabled' takes no other keys; "
                f"remove {', '.join(f'smart_charging.{key}' for key in extra)}"
            )
        return
    refused = [key for key in _MODE_REFUSED[mode] if key in given]
    if refused:
        if mode in DISCHARGE_ONLY_MODES:
            reason = "it never charges from the grid and takes only discharge_periods"
        elif mode in PLANNER_MODES:
            reason = "the planner chooses each day's target"
        else:
            reason = f"they set the planner of mode = {' or '.join(repr(m) for m in PLANNER_MODES)}"
        raise ValueError(
            f"'smart_charging.mode' = '{mode}' does not take "
            f"{', '.join(f'smart_charging.{key}' for key in refused)}: {reason}"
        )
    required = _MODE_REQUIRED[mode]
    if coupling == "ac":
        if "grid_charge_efficiency" in given:
            raise ValueError(AC_GRID_CHARGE_EFFICIENCY_REFUSAL)
        required = tuple(key for key in required if key != "grid_charge_efficiency")
    missing = [key for key in required if key not in given]
    if missing:
        raise ValueError(
            f"'smart_charging' needs {', '.join(f'smart_charging.{key}' for key in missing)} for mode = '{mode}'"
        )
    if mode in PLANNER_MODES:
        forecast = "persistence" if forecast is None else forecast
        if forecast == "weather" and FORECAST_FILES_KEY not in given:
            raise ValueError(
                f"'smart_charging.{FORECAST_KEY}' = 'weather' needs smart_charging.{FORECAST_FILES_KEY}: the "
                "forecast weather files, the first for lead day 1"
            )
        paired = [key for key in (FORECAST_FILES_KEY, PUBLICATION_DELAY_KEY) if key in given]
        if forecast != "weather" and paired:
            raise ValueError(
                f"{', '.join(f'smart_charging.{key}' for key in paired)} needs "
                f"smart_charging.{FORECAST_KEY} = 'weather', not '{forecast}'"
            )


# The spec's settings that check_mode_settings judges by whether they are set.
_SPEC_SETTINGS = (*_GRID_CHARGE_KEYS, "discharge_periods", *PLANNER_KEYS, *_EXPORT_KEYS)


def check_export_periods(
    export_periods: Collection[str],
    export_min_soc: float | None,
    charge_periods: Collection[str],
    discharge_periods: Collection[str],
) -> None:
    """Check the requested battery export periods against the other controls."""
    if not export_periods and export_min_soc is not None:
        raise ValueError("'smart_charging.export_min_soc' needs 'smart_charging.export_periods'")
    both = sorted(set(export_periods) & set(charge_periods))
    if both:
        raise ValueError(
            "'smart_charging.export_periods' and 'smart_charging.charge_periods' must be disjoint; "
            f"both name {', '.join(both)}"
        )
    outside = sorted(set(export_periods) - set(discharge_periods))
    if outside:
        raise ValueError(
            "'smart_charging.export_periods' must lie within 'smart_charging.discharge_periods'; "
            f"missing from discharge_periods: {', '.join(outside)}"
        )


def check_period_overlap(charge_periods: Collection[str], discharge_periods: Collection[str], policy: str) -> None:
    """Refuse a period that both charges and discharges, unless ``policy`` holds the target there."""
    overlap = sorted(set(charge_periods) & set(discharge_periods))
    if overlap and policy == "reject":
        raise ValueError(
            f"'smart_charging.charge_periods' and 'smart_charging.discharge_periods' share {', '.join(overlap)}; "
            "every step either charges or discharges; "
            "set overlap_policy = 'hold_target' with mode = 'fixed_target' or 'daily_persistence' to allow overlap"
        )


@dataclass(frozen=True)
class SmartChargingSpec:
    """A configured ``[smart_charging]`` table before it meets a tariff.

    ``grid_import_limit_w`` is a site import limit that the load's own import
    counts against: grid charging never takes total import above it, but
    load import is never cut, so a load above the limit still imports in
    full. None is no limit. With ``mode = "disabled"`` the other fields keep their defaults.

    ``fixed_target`` needs ``target_usable_fraction``, one number or twelve,
    January to December. ``daily_persistence``
    refuses it, since the planner picks each day's target, and takes the
    planner settings instead: three integers, ``wear_cost_per_kwh``, a
    planning weight in currency per kWh of battery DC discharge (0 when
    unset), and ``decision_boundary``, when each target is decided
    (``"civil_day"`` when unset). ``discharge_only`` takes
    ``discharge_periods`` alone: it never charges from the grid, so every
    grid-charging setting stays unset. A planner setting left None is filled
    with the planner's default, so a resolved spec always holds the values
    the run used. The App checks the table
    (``breos.app_config.SMART_CHARGING_TABLE``); this value only keeps a
    direct construction coherent.
    """

    mode: str
    target_usable_fraction: float | tuple[float, ...] | None = None
    charge_periods: tuple[str, ...] = ()
    discharge_periods: tuple[str, ...] = ()
    grid_charge_efficiency: float | None = None
    grid_import_limit_w: float | None = None
    forecast_horizon_days: int | None = None
    target_levels: int | None = None
    soc_states: int | None = None
    overlap_policy: str = "reject"
    wear_cost_per_kwh: float | None = None
    decision_boundary: str | None = None
    # The battery's topology (ADR 0004 C7): an AC-coupled battery converts
    # grid charge in its own inverter, so it takes no grid_charge_efficiency.
    battery_coupling: str = "dc"
    forecast: str | None = None
    forecast_weather_files: tuple[str, ...] = ()
    forecast_publication_delay_hours: float | None = None
    export_periods: tuple[str, ...] = ()
    export_min_soc: float | None = None
    export_margins: tuple[ExportMargin, ...] | None = field(default=None, kw_only=True)
    target_interval: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.mode not in SMART_CHARGING_MODES:
            raise ValueError(f"'smart_charging.mode' must be one of: {', '.join(SMART_CHARGING_MODES)}")
        if self.battery_coupling not in BATTERY_COUPLINGS:
            raise ValueError(f"'battery_coupling' must be one of: {', '.join(BATTERY_COUPLINGS)}")
        check_overlap_policy(self.mode, self.overlap_policy)
        object.__setattr__(self, "charge_periods", tuple(self.charge_periods))
        object.__setattr__(self, "discharge_periods", tuple(self.discharge_periods))
        object.__setattr__(self, FORECAST_FILES_KEY, tuple(self.forecast_weather_files))
        object.__setattr__(self, "export_periods", tuple(self.export_periods))
        if isinstance(self.target_usable_fraction, (list, tuple)):
            object.__setattr__(self, "target_usable_fraction", check_monthly_targets(self.target_usable_fraction))
        given = [name for name in _SPEC_SETTINGS if getattr(self, name) not in (None, ())]
        check_mode_settings(self.mode, given, self.battery_coupling, self.forecast)
        if self.mode in PLANNER_MODES:
            for name, (default, minimum) in PLANNER_SETTINGS.items():
                if name == "soc_states" and self.target_interval == "hour":
                    continue
                value = default if getattr(self, name) is None else getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                    raise ValueError(f"'smart_charging.{name}' must be an integer of at least {minimum}")
                object.__setattr__(self, name, int(value))
            check_hourly_settings(self.target_interval, self.target_levels, self.soc_states, self.forecast_horizon_days)
            wear = 0.0 if self.wear_cost_per_kwh is None else self.wear_cost_per_kwh
            object.__setattr__(self, WEAR_COST_KEY, number(minimum=0.0)(wear, f"smart_charging.{WEAR_COST_KEY}"))
            boundary = "civil_day" if self.decision_boundary is None else self.decision_boundary
            if boundary not in DECISION_BOUNDARIES:
                raise ValueError(
                    f"'smart_charging.{DECISION_BOUNDARY_KEY}' must be one of: {', '.join(DECISION_BOUNDARIES)}"
                )
            object.__setattr__(self, DECISION_BOUNDARY_KEY, boundary)
            interval = "day" if self.target_interval is None else self.target_interval
            check_target_interval(interval, boundary)
            object.__setattr__(self, TARGET_INTERVAL_KEY, interval)
            self._check_forecast()
        check_period_overlap(self.charge_periods, self.discharge_periods, self.overlap_policy)
        check_export_periods(self.export_periods, self.export_min_soc, self.charge_periods, self.discharge_periods)
        if self.export_periods and self.export_min_soc is None:
            raise ValueError("'smart_charging.export_periods' needs 'smart_charging.export_min_soc'")

    def _check_forecast(self) -> None:
        """Fill and check the forecast settings of a planner spec (ADR 0002 A20); check_mode_settings pairs them."""
        forecast = "persistence" if self.forecast is None else self.forecast
        if forecast not in FORECASTS:
            raise ValueError(f"'smart_charging.{FORECAST_KEY}' must be one of: {', '.join(FORECASTS)}")
        object.__setattr__(self, FORECAST_KEY, forecast)
        if forecast == "weather":
            delay = self.forecast_publication_delay_hours
            delay = DEFAULT_PUBLICATION_DELAY_HOURS if delay is None else delay
            if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay < 0:
                raise ValueError(f"'smart_charging.{PUBLICATION_DELAY_KEY}' must be a number of at least 0")
            object.__setattr__(self, PUBLICATION_DELAY_KEY, float(delay))


def check_monthly_targets(targets: Sequence[float]) -> tuple[float, ...]:
    """The twelve monthly targets as a tuple; ValueError for another number of them."""
    if len(targets) != 12:
        raise ValueError(
            "'smart_charging.target_usable_fraction' takes one number, or a list of twelve, January to December; "
            f"got {len(targets)}"
        )
    return tuple(targets)


def check_target_interval(interval: str | None, decision_boundary: str | None) -> None:
    """Raise ValueError for an unknown interval, or hourly targets decided anywhere but at midnight."""
    if interval not in (None, *TARGET_INTERVALS):
        raise ValueError(f"'smart_charging.{TARGET_INTERVAL_KEY}' must be one of: {', '.join(TARGET_INTERVALS)}")
    if interval == "hour" and decision_boundary == "charge_window_start":
        raise ValueError(
            f"'smart_charging.{TARGET_INTERVAL_KEY}' = 'hour' plans each civil day; remove "
            f"smart_charging.{DECISION_BOUNDARY_KEY} = 'charge_window_start'"
        )


def check_hourly_settings(interval: Any, target_levels: Any, soc_states: Any, horizon_days: Any) -> None:
    """Raise ValueError for a planner setting that the hourly plan does not take (ADR 0002 A22); None is unset."""
    if interval != "hour":
        return
    hourly = f"with smart_charging.{TARGET_INTERVAL_KEY} = 'hour'"
    if soc_states is not None:
        raise ValueError(
            f"'smart_charging.soc_states' has no effect {hourly}, whose target_levels are its stored-energy grid; "
            "remove it"
        )
    if target_levels is not None and target_levels < 2:
        raise ValueError(f"'smart_charging.target_levels' must be at least 2 {hourly}")
    if horizon_days is not None and horizon_days not in (1, 2):
        raise ValueError(f"'smart_charging.forecast_horizon_days' must be 1 or 2 {hourly}")


def check_overlap_policy(mode: str, policy: str) -> None:
    """Validate the overlap policy for a table or a directly constructed spec."""
    if policy not in OVERLAP_POLICIES:
        raise ValueError(f"'smart_charging.overlap_policy' must be one of: {', '.join(OVERLAP_POLICIES)}")
    if policy == "hold_target" and mode not in HOLD_TARGET_MODES:
        raise ValueError(
            "'smart_charging.overlap_policy' = 'hold_target' requires mode = 'fixed_target' or "
            "'daily_persistence': this mode has no grid-charge target to hold"
        )


def resolve_instructions(spec: SmartChargingSpec, tariff: ResolvedTariff | None) -> DispatchInstructions | None:
    """The dispatch instructions ``spec`` gives on ``tariff``'s index; None when disabled.

    Raises:
        ValueError: If fixed-target mode has no tariff, or names a period the
            tariff's schedule does not have.
    """
    if spec.mode == "disabled":
        return None
    if spec.mode in PLANNER_MODES:
        raise ValueError(
            f"smart_charging mode = '{spec.mode}' decides its instructions day by day while it runs; "
            "it has no static instructions"
        )
    if tariff is None:
        raise ValueError(f"smart_charging mode = '{spec.mode}' needs a resolved tariff")
    check_tariff_periods(spec, tariff)
    if spec.mode in DISCHARGE_ONLY_MODES:
        return discharge_layout(spec, tariff.period_labels)
    assert spec.target_usable_fraction is not None
    target: float | np.ndarray
    if isinstance(spec.target_usable_fraction, tuple):
        # The month of each step in the tariff's civil time.
        months = tariff.index.tz_convert(tariff.timezone).month
        target = np.asarray(spec.target_usable_fraction, dtype=float)[np.asarray(months) - 1]
    else:
        target = spec.target_usable_fraction
    return period_layout(spec, tariff.period_labels, target)


def check_tariff_periods(spec: SmartChargingSpec, tariff: ResolvedTariff) -> None:
    """Raise ValueError if ``spec`` names a period that ``tariff``'s schedule does not have.

    Also when ``spec`` decides at charge-window starts and every period is a
    charge period: a window would then never end.
    """
    periods = set(tariff.schedule.periods)
    for name in ("charge_periods", "discharge_periods", "export_periods"):
        unknown = sorted(set(getattr(spec, name)) - periods)
        if unknown:
            raise ValueError(
                f"'smart_charging.{name}' has period(s) {', '.join(unknown)} that schedule "
                f"{tariff.schedule.identifier!r} does not have. Its periods: {', '.join(sorted(periods))}."
            )
    check_charge_windows(spec.decision_boundary, spec.charge_periods, tariff.schedule.periods)


def check_charge_windows(decision_boundary: str | None, charge_periods: Any, periods: Any) -> None:
    """Raise ValueError if charge windows are the decision boundary and every period charges."""
    if decision_boundary == "charge_window_start" and set(periods) <= set(charge_periods):
        raise ValueError(
            f"'smart_charging.{DECISION_BOUNDARY_KEY}' = 'charge_window_start' needs a tariff period outside "
            "charge_periods: with every period a charge period, a charge window never ends"
        )


def _export_floors(spec: SmartChargingSpec, labels: np.ndarray) -> np.ndarray | None:
    if not spec.export_periods:
        return None
    assert spec.export_min_soc is not None
    return np.where(np.isin(labels, spec.export_periods), spec.export_min_soc, np.nan)


def period_layout(
    spec: SmartChargingSpec, period_labels: Any, target_usable_fraction: float | np.ndarray
) -> DispatchInstructions:
    """The fixed-target instruction layout on ``period_labels``, charge steps targeting ``target_usable_fraction``.

    The target is one number, or one for each step.

    A discharge period may discharge; a charge period may grid-charge; the
    reserve is zero except on overlapping steps under ``hold_target``, where
    it equals the target. ``daily_persistence`` plans on this layout, and
    :func:`breos._daily_targets.daily_target_instructions` moves the target
    and that reserve together to each day's target (ADR 0002 A18).
    """
    # None for an AC-coupled battery, whose own inverter converts grid charge.
    assert spec.grid_charge_efficiency is not None or spec.battery_coupling == "ac"
    labels = np.asarray(period_labels, dtype=object)
    charge = np.isin(labels, spec.charge_periods)
    discharge = np.isin(labels, spec.discharge_periods)
    return DispatchInstructions(
        discharge_allowed=discharge,
        reserve_fraction=np.where(charge & discharge, target_usable_fraction, 0.0),
        grid_target_fraction=np.where(charge, target_usable_fraction, np.nan),
        grid_charge_efficiency=spec.grid_charge_efficiency,
        grid_import_limit_w=math.inf if spec.grid_import_limit_w is None else spec.grid_import_limit_w,
        export_soc_floor=_export_floors(spec, labels),
    )


def discharge_layout(spec: SmartChargingSpec, period_labels: Any) -> DispatchInstructions:
    """The ``discharge_only`` instructions on ``period_labels``: discharge in the discharge periods, never grid-charge.

    The reserve is zero and no step has a grid target, so the grid-charge
    efficiency and import limit take their no-op values and never act.
    Discharging in every period gives exactly :meth:`DispatchInstructions.noop`.
    """
    labels = np.asarray(period_labels, dtype=object)
    return DispatchInstructions(
        discharge_allowed=np.isin(labels, spec.discharge_periods),
        reserve_fraction=np.zeros(len(labels)),
        grid_target_fraction=np.full(len(labels), np.nan),
        grid_charge_efficiency=1.0,
        grid_import_limit_w=math.inf,
        export_soc_floor=_export_floors(spec, labels),
    )


def stored_energy_by_origin(energy_wh: float, pv_origin_wh: float, grid_origin_wh: float) -> dict[str, float]:
    """Split stored energy into its PV, grid and unattributed origins (ADR 0002 A8)."""
    return {
        "total_wh": float(energy_wh),
        "pv_origin_wh": float(pv_origin_wh),
        "grid_origin_wh": float(grid_origin_wh),
        "unattributed_wh": float(energy_wh - pv_origin_wh - grid_origin_wh),
    }


def smart_charging_provenance(
    spec: SmartChargingSpec, instructions: DispatchInstructions, tariff: ResolvedTariff
) -> dict[str, Any]:
    """A JSON-safe record of a smart-charging run for provenance.

    It pairs the configured parameters with the hash of the instructions they
    gave and the hash of the schedule they were resolved on.
    """
    if len(instructions) != len(tariff.period_labels):
        raise ValueError(
            f"The instructions have {len(instructions)} steps but the tariff has {len(tariff.period_labels)}"
        )
    return {
        "mode": spec.mode,
        "overlap_policy": spec.overlap_policy,
        "target_usable_fraction": (
            list(spec.target_usable_fraction)
            if isinstance(spec.target_usable_fraction, tuple)
            else spec.target_usable_fraction
        ),
        "charge_periods": list(spec.charge_periods),
        "discharge_periods": list(spec.discharge_periods),
        "grid_charge_efficiency": spec.grid_charge_efficiency,
        # None, not math.inf: strict JSON has no infinity.
        "grid_import_limit_w": spec.grid_import_limit_w,
        "instruction_hash": instructions.instruction_hash(),
        "schedule_hash": tariff.schedule_hash,
        "terminal_convention": TERMINAL_CONVENTION,
        **(
            {
                "export_periods": list(spec.export_periods),
                "export_min_soc": spec.export_min_soc,
                "export_margin_table": None
                if spec.export_margins is None
                else [asdict(row) for row in spec.export_margins],
            }
            if spec.export_periods
            else {}
        ),
    }

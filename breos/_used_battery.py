"""The ageing state of a battery that starts below full health.

The health alone does not say how old a pack is or how much it was cycled,
and every ageing model needs both. So a new pack is aged with one repeated
day, by the same code that ages it in a project, until it reaches the
requested health. The project continues from that state.
"""

import functools
import math
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from breos.battery import (
    BatteryConfig,
    _age_one_period,
    _AgingState,
    _build_degradation_lifecycle,
    _build_final_degradation_state,
)
from breos.degradation.history import BatteryHistory
from breos.degradation.native import check_resistance_fade_model
from breos.degradation.protocol import DegradationLifecycle
from breos.degradation.validation import WARNING_CLASSES

MAX_YEARS = 40
# The project starts its own cycle count, at its own state of charge and temperature.
_PROJECT_KEYS = ("native_rainflow_state", "day_start_soc_absolute", "day_start_temperature_c")


@dataclass(frozen=True)
class UsedPack:
    """A used pack's ageing state on the day it enters the project, and the past it implies."""

    requested_soh: float
    soh: float
    history: BatteryHistory
    days: int
    degradation_state: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        """The past as the result reports it."""
        return {
            "requested_soh_pct": round(self.requested_soh * 100.0, 4),
            **asdict(self.history),
            "years": round(self.days / 365.0, 2),
            "full_cycles": round(self.degradation_state["fec_cum"], 1),
        }


def refuse_expired_pack(pack: UsedPack | None, lifetime_years: int | str | None, setting: str, limit: str) -> None:
    """Refuse a used pack that enters the project at or past its age limit; ``setting`` and ``limit`` name the keys."""
    if pack is None or lifetime_years is None or isinstance(lifetime_years, str):
        return
    age = pack.degradation_state["pack_age_years"]
    if age >= lifetime_years:
        raise ValueError(
            f"the used battery of '{setting}' ({pack.requested_soh:g}) is {age:.1f} years old on the day it enters "
            f"the project, which '{limit}' ({lifetime_years}) does not allow; describe a harder past, start at a "
            "higher health or raise the limit"
        )


def warn_about_past(pack: UsedPack) -> None:
    """Emit the BLAST warnings of the pack's past, once per project."""
    for record in _blast_warnings(pack.degradation_state):
        warnings.warn(record["message"], WARNING_CLASSES[record["category"]], stacklevel=2)


def _blast_warnings(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    return state.get("blast_engine", {}).get("warnings", [])


@functools.lru_cache(maxsize=64)
def used_pack(
    soh: float,
    history: BatteryHistory,
    *,
    calendar_model: str,
    cycle_model: str = "naumann",
    enable_resistance_fade: bool = False,
    degradation_engine: str = "native",
    blast_model: str | None = None,
) -> UsedPack:
    """Age a new pack with ``history`` to the last day it is still at or above ``soh``.

    Each distinct pack is computed once and shared, so a caller must not change it.
    """
    if degradation_engine == "native":
        check_resistance_fade_model(calendar_model, enable_resistance_fade)
    # Capacity does not enter the ageing models, which see the state of charge.
    battery = BatteryConfig(
        nominal_energy_wh=1000.0,
        calendar_model=calendar_model,
        cycle_model=cycle_model,
        enable_resistance_fade=enable_resistance_fade,
    )

    def live(days: int, stop_at: float = -math.inf) -> tuple[int, _AgingState, DegradationLifecycle]:
        """A new pack after ``days``, or after the first day that ends at or below ``stop_at``.

        The cycle count stays open from day to day, as in a project, and
        closes on the last of the ``days``.
        """
        lifecycle, _, _ = _build_degradation_lifecycle(
            degradation_engine,
            battery,
            battery_soh_decimal=1.0,
            has_battery=True,
            blast_model=blast_model,
            initial_degradation_state=None,
            initial_fec=0.0,
            initial_calendar_seconds=0.0,
            default_day_start_soc=history.max_soc,
            default_day_start_t_cell=history.temperature,
        )
        aging = _AgingState.fresh(battery, day_start_soc=history.max_soc, day_start_t_cell=history.temperature)
        for day in range(days):
            _age_one_period(aging, lifecycle, battery, history.day(day, finalize_cycles=day == days - 1))
            if aging.soh_fraction <= stop_at:
                return day + 1, aging, lifecycle
        return days, aging, lifecycle

    with warnings.catch_warnings():
        # Reported once for the whole past, by warn_about_past.
        for warning_class in WARNING_CLASSES.values():
            warnings.simplefilter("ignore", warning_class)
        days, aging, lifecycle = live(MAX_YEARS * 365, stop_at=soh)
        if aging.soh_fraction > soh:
            raise ValueError(
                f"a battery health of {soh:g} is not reached within {MAX_YEARS} years of the battery's past "
                f"({asdict(history)}): the {blast_model or calendar_model} ageing model stays at "
                f"{aging.soh_fraction:.3f}. Describe a harder past in [battery_history], or start at a higher health"
            )
        # Closing the count adds the open half cycles, which can cost another day.
        _, aging, lifecycle = live(days)
        while aging.soh_fraction < soh:
            days -= 1
            _, aging, lifecycle = live(days)

    state = _build_final_degradation_state(lifecycle, aging, pack_age_years=days / 365)
    for key in _PROJECT_KEYS:
        state.pop(key, None)
    for record in _blast_warnings(state):
        # Its own code, so the project still records the same condition for its own days.
        record["code"] = f"battery_history.{record['code']}"
        record["message"] = f"In the battery's past: {record['message']}"
    return UsedPack(requested_soh=soh, soh=aging.soh_fraction, history=history, days=days, degradation_state=state)

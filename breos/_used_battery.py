"""The ageing state of a battery that starts below full health.

The health alone does not say how old a pack is or how much it was cycled,
and every ageing model needs both. So a new pack is aged with one repeated
day, by the same code that ages it in a project, until it reaches the
requested health. The project continues from that state.
"""

import functools
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from breos.battery import (
    BatteryConfig,
    _age_one_period,
    _AgingState,
    _build_degradation_lifecycle,
    _build_final_degradation_state,
)
from breos.degradation.history import STEPS_PER_DAY, BatteryHistory
from breos.degradation.protocol import DegradationDay
from breos.degradation.validation import BlastAgingHorizonWarning, BlastExperimentalRangeWarning

MAX_YEARS = 40
_WARNING_CLASSES = {"experimental_range": BlastExperimentalRangeWarning, "aging_horizon": BlastAgingHorizonWarning}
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


def used_pack(
    soh: float,
    history: BatteryHistory,
    *,
    calendar_model: str,
    enable_resistance_fade: bool = False,
    degradation_engine: str = "native",
    blast_model: str | None = None,
) -> UsedPack:
    """Age a new pack with ``history`` to the last day it is still at or above ``soh``.

    Each distinct pack is computed once and shared, so a caller must not change it.
    """
    pack = _aged_pack(soh, history, calendar_model, enable_resistance_fade, degradation_engine, blast_model)
    for record in _blast_warnings(pack.degradation_state):
        warnings.warn(record["message"], _WARNING_CLASSES[record["category"]], stacklevel=2)
    return pack


def _blast_warnings(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    return state.get("blast_engine", {}).get("warnings", [])


@functools.lru_cache(maxsize=64)
def _aged_pack(
    soh: float,
    history: BatteryHistory,
    calendar_model: str,
    enable_resistance_fade: bool,
    degradation_engine: str,
    blast_model: str | None,
) -> UsedPack:
    # Capacity does not enter the ageing models, which see the state of charge.
    battery = BatteryConfig(
        nominal_energy_wh=1000.0, calendar_model=calendar_model, enable_resistance_fade=enable_resistance_fade
    )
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
    temperature = np.full(STEPS_PER_DAY, float(history.temperature))
    step_seconds = 86400.0 / STEPS_PER_DAY
    state, reached = _build_final_degradation_state(lifecycle, aging), aging.soh_fraction
    with warnings.catch_warnings():
        # Reported once for the whole past, by used_pack.
        for warning_class in _WARNING_CLASSES.values():
            warnings.simplefilter("ignore", warning_class)
        for day in range(MAX_YEARS * 365):
            _age_one_period(
                aging,
                lifecycle,
                battery,
                DegradationDay(
                    soc=history.day_soc(day),
                    time_ticks=(day * STEPS_PER_DAY + np.arange(1, STEPS_PER_DAY + 1)) * int(step_seconds),
                    ticks_per_second=1.0,
                    temperature_c=temperature,
                    step_seconds=step_seconds,
                    start_soc=history.max_soc,
                    start_temperature_c=history.temperature,
                    # A day starts and ends at max_soc, so it leaves no open cycle.
                    finalize_cycles=True,
                ),
            )
            if aging.soh_fraction < soh:
                break
            state, reached = _build_final_degradation_state(lifecycle, aging), aging.soh_fraction
        else:
            raise ValueError(
                f"a battery health of {soh:g} is not reached within {MAX_YEARS} years of the battery's past "
                f"({asdict(history)}): the {blast_model or calendar_model} ageing model stays at {reached:.3f}. "
                "Describe a harder past in [battery_history], or start at a higher health"
            )
    for key in _PROJECT_KEYS:
        state.pop(key, None)
    for record in _blast_warnings(state):
        # Its own code, so the project still records the same condition for its own days.
        record["code"] = f"battery_history.{record['code']}"
        record["message"] = f"In the battery's past: {record['message']}"
    return UsedPack(requested_soh=soh, soh=reached, history=history, days=day, degradation_state=state)

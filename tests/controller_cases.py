"""Scenarios and runners for the civil-day controller seam (ADR 0002 A11).

Shared by the smart-charging and replacement tests that drive a day
controller through ``_simulate_core`` or ``project_years``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from breos._controller import ControllerDayDecision, ControllerDayInput
from breos._dispatch import _ROW_COLUMNS
from breos.battery import BatteryConfig, _simulate_core
from breos.dispatch_instructions import DispatchInstructions
from breos.projection import ProjectionYear, project_years
from breos.smart_charging import SmartChargingSpec, resolve_instructions
from breos.tariffs import ResolvedTariff, TariffPrices, TariffSchedule, resolve_tariff
from tests.project_year_runs import record_project_years

BACKENDS = ["python", "numba"]
FREQS = ["h", "15min"]
SPEC = SmartChargingSpec(
    mode="fixed_target",
    target_usable_fraction=0.8,
    charge_periods=("off_peak",),
    discharge_periods=("peak", "mid"),
    grid_charge_efficiency=0.95,
    grid_import_limit_w=6000.0,
)


@dataclass(frozen=True)
class FixedTargetDayController:
    """Static instructions as a daily controller (ADR 0002 A11), to test the controller seam.

    ``instructions`` are :func:`resolve_instructions`' output on the replayed
    tariff calendar. Each day's decision is their slice at the day's calendar
    positions, so a run through this controller must dispatch exactly what
    the static path dispatches, which is how the App runs them. It reads the
    known tariff calendar only, and keeps no policy state.
    """

    instructions: DispatchInstructions
    tariff_horizon_days: int = 1

    def decide_day(self, day: ControllerDayInput, policy_state: object | None) -> ControllerDayDecision:
        positions = np.asarray(day.tariff.calendar_positions[: day.decision_step_count], dtype=np.intp)
        return ControllerDayDecision(self.instructions.take(positions), policy_state)


def run_app_through_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send the App's static instructions through :class:`FixedTargetDayController` from here on."""
    import breos.runners.app as app_runner

    project = app_runner.run_projection

    def through_controller(*args, instructions, day_controller, **kwargs):
        assert day_controller is None and instructions is not None
        return project(*args, instructions=None, day_controller=FixedTargetDayController(instructions), **kwargs)

    monkeypatch.setattr(app_runner, "run_projection", through_controller)


def _require(backend: str) -> None:
    if backend == "numba":
        pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")


def _steps_per_day(freq: str) -> int:
    return 24 if freq == "h" else 96


@dataclass(frozen=True)
class _Scenario:
    freq: str
    pv: pd.Series
    load: pd.DataFrame
    temperature: pd.Series
    tariff: ResolvedTariff
    instructions: DispatchInstructions

    @property
    def n_steps(self) -> int:
        return len(self.pv)


def _scenario(start: str, periods: int, freq: str, zone: str, *, index_tz=None, seed: int = 7) -> _Scenario:
    index = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    if index_tz is not None:
        index = index.tz_convert(index_tz)
    rng = np.random.default_rng(seed)
    utc = index.tz_convert("UTC")
    hour = utc.hour.to_numpy() + utc.minute.to_numpy() / 60.0
    season = 0.6 + 0.4 * np.sin(utc.dayofyear.to_numpy() / 366.0 * np.pi)
    pv = np.maximum(0.0, 4200.0 * np.sin((hour - 6.0) / 12.0 * np.pi)) * season * rng.uniform(0.3, 1.0, periods)
    load = 450.0 + 250.0 * np.cos((hour - 19.0) / 24.0 * 2.0 * np.pi) + rng.uniform(0.0, 300.0, periods)
    temperature = 12.0 + 8.0 * np.sin(utc.dayofyear.to_numpy() / 366.0 * 2.0 * np.pi) + rng.uniform(-3.0, 3.0, periods)
    local_hour = index.tz_convert(zone).hour
    labels = np.where(local_hour < 7, "off_peak", np.where((local_hour >= 17) & (local_hour < 22), "peak", "mid"))
    schedule = TariffSchedule(
        identifier="controller-test", version="1", timezone=zone, cycle="daily", periods=("off_peak", "mid", "peak")
    )
    prices = TariffPrices(
        currency="EUR", import_prices={"off_peak": 0.1, "mid": 0.2, "peak": 0.3}, export_prices={"all": 0.05}
    )
    tariff = resolve_tariff(index, list(labels), schedule, prices, timezone=zone)
    instructions = resolve_instructions(SPEC, tariff)
    assert instructions is not None
    return _Scenario(
        freq=freq,
        pv=pd.Series(pv, index=index),
        load=pd.DataFrame({"load": load}, index=index),
        temperature=pd.Series(temperature, index=index),
        tariff=tariff,
        instructions=instructions,
    )


def _battery(**overrides) -> BatteryConfig:
    values = {
        "nominal_energy_wh": 5000.0,
        "max_charge_power_w": 2500.0,
        "max_discharge_power_w": 2500.0,
        "inverter_ac_capacity_w": 4000.0,
        "enable_resistance_fade": True,
        **overrides,
    }
    return BatteryConfig(**values)


class _Recording:
    """Wraps a controller, keeping every day input and decision it saw."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.tariff_horizon_days = inner.tariff_horizon_days
        self.days: list[ControllerDayInput] = []
        self.decisions: list[ControllerDayDecision] = []

    def decide_day(self, day, policy_state):
        decision = self.inner.decide_day(day, policy_state)
        self.days.append(day)
        self.decisions.append(decision)
        return decision


def _core(scenario: _Scenario, backend: str, *, controller=None, battery=None, replay_seam=False, **kwargs):
    return _simulate_core(
        pv_dc=scenario.pv,
        houseload=scenario.load,
        temperature_series=scenario.temperature,
        battery_config=battery or _battery(),
        freq=scenario.freq,
        execution_backend=backend,
        dispatch_instructions=None if controller is not None else scenario.instructions,
        day_controller=controller,
        controller_tariff=scenario.tariff if controller is not None else None,
        replay_seam=replay_seam,
        **kwargs,
    )


def _assert_same_run(static, adapted) -> None:
    for row, name in enumerate(_ROW_COLUMNS):
        assert np.array_equal(static.buffers.matrix[row], adapted.buffers.matrix[row]), name
    assert np.array_equal(static.buffers.replaced, adapted.buffers.replaced)
    assert np.array_equal(static.buffers.replaced_capacity, adapted.buffers.replaced_capacity)
    pd.testing.assert_frame_equal(
        pd.DataFrame(static.degradation_tracking), pd.DataFrame(adapted.degradation_tracking), check_exact=True
    )
    assert static.aging == adapted.aging


def _project(scenario: _Scenario, backend: str, years: int, *, controller=None, replay_seam=True):
    """Run ``years`` replayed years, returning the run and every year's frame and controller carry."""
    with pytest.MonkeyPatch.context() as patch:
        runs = record_project_years(patch)
        run = project_years(
            years,
            lambda _year: ProjectionYear(
                1.0, pv_dc=scenario.pv, houseload=scenario.load, temperature_series=scenario.temperature
            ),
            battery_config=lambda soh: _battery(initial_soh=soh),
            freq=scenario.freq,
            has_battery=True,
            execution_backend=backend,
            tariff=scenario.tariff,
            instructions=None if controller is not None else scenario.instructions,
            day_controller=controller,
            replay_seam=replay_seam,
        )
    assert len(runs) == years
    return run, [(year.results_df, year.controller_carry) for year in runs]

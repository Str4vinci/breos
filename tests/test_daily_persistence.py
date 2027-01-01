"""Experimental daily-persistence smart charging (ADR 0002 A12).

The controller re-plans every configured-zone civil day through the private
seam of ADR 0002 A11. These tests cover what the mode adds on top of that
seam: its configuration, its causal forecast, the rolling solve it executes,
its refusal outside App, and its provenance. The seam scenarios come from
``tests/controller_cases.py``.
"""

from __future__ import annotations

import dataclasses
from copy import deepcopy
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import breos._daily_persistence as persistence_module
from breos import App
from breos._controller import ObservedCivilDay, _slot_arrays
from breos._daily_persistence import (
    DailyPersistenceController,
    persistence_forecast,
    preserve_start_energy,
)
from breos._dispatch import _ROW_COLUMNS, lfp_capacity_factor
from breos.app_config import resolve_app_config
from breos.montecarlo import MonteCarloSettings, run_montecarlo
from breos.optimization_config import resolve_optimization_config
from breos.smart_charging import SmartChargingSpec
from breos.utils import get_hours_per_step
from tests.controller_cases import (
    FREQS,
    _battery,
    _core,
    _project,
    _Recording,
    _require,
    _scenario,
    _steps_per_day,
)
from tests.offline_app import TOU, offline, simulate_offline

# A coarse planner grid keeps the rolling solves cheap; the policy is the same.
SPEC = SmartChargingSpec(
    mode="daily_persistence",
    charge_periods=("off_peak",),
    discharge_periods=("peak", "mid"),
    grid_charge_efficiency=0.95,
    grid_import_limit_w=6000.0,
    target_levels=5,
    soc_states=7,
)
DAILY = {
    "mode": "daily_persistence",
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
    "grid_charge_efficiency": 0.95,
}
FIXED = {**DAILY, "mode": "fixed_target", "target_usable_fraction": 0.5}
BASE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 4000,
    "start_date": "2025-01-01",
    "battery_kwh": 5.0,
    "projection_years": 2,
    "execution_backend": "python",
    "tariff": TOU,
}
# The App tests' coarse grid.
COARSE = {"target_levels": 3, "soc_states": 3}
# Winter days on which the planner buys off-peak energy.
JANUARY = {"start": "2025-01-10", "end": "2025-01-14"}
# A [period] window runs once, so its runs set no projection_years.
WINDOW = {key: value for key, value in BASE.items() if key != "projection_years"}


def _controller(freq: str, backend: str, spec: SmartChargingSpec = SPEC) -> DailyPersistenceController:
    return DailyPersistenceController(spec, get_hours_per_step(freq), backend)


def _without(table, *keys):
    return {key: value for key, value in table.items() if key not in keys}


def _planner_calls(monkeypatch):
    """Record every rolling solve: the problem, its keyword arguments, and the plan."""
    calls: list[tuple[object, dict, object]] = []
    solve = persistence_module.solve_daily_targets

    def recording(problem, **kwargs):
        plan = solve(problem, **kwargs)
        calls.append((problem, kwargs, plan))
        return plan

    monkeypatch.setattr(persistence_module, "solve_daily_targets", recording)
    return calls


# -- configuration ------------------------------------------------------------


@pytest.mark.parametrize(
    ("table", "extra", "error", "message"),
    [
        (
            {**DAILY, "target_usable_fraction": 0.5},
            {},
            ValueError,
            r"'smart_charging\.mode' = 'daily_persistence' does not take smart_charging\.target_usable_fraction: "
            r"the planner chooses each day's target",
        ),
        (
            {**FIXED, "forecast_horizon_days": 2},
            {},
            ValueError,
            r"'smart_charging\.mode' = 'fixed_target' does not take smart_charging\.forecast_horizon_days",
        ),
        (
            {**FIXED, "wear_cost_per_kwh": 0.05},
            {},
            ValueError,
            r"'smart_charging\.mode' = 'fixed_target' does not take smart_charging\.wear_cost_per_kwh",
        ),
    ],
)
def test_the_daily_mode_is_checked_before_any_input_is_prepared(table, extra, error, message):
    def no_inputs(*_args, **_kwargs):
        raise AssertionError("the configuration was not checked before inputs were prepared")

    with (
        mock.patch("breos.app.fetch_tmy_weather_data", no_inputs),
        mock.patch("breos.app.load_weather", no_inputs),
        pytest.raises(error, match=message),
    ):
        App({**BASE, **extra, "smart_charging": table})


# -- causality and warm start ---------------------------------------------------


@pytest.mark.parametrize("truth", ["pv", "load", "temperature"])
def test_a_day_changes_only_decisions_made_after_it_completes(truth):
    # Berlin summer on a UTC index: civil days start at 22:00 UTC.
    scenario = _scenario("2024-06-01T00:00Z", 6 * 24, "h", "Europe/Berlin")
    starts = scenario.tariff.day_starts
    day = slice(starts[3], starts[4])
    pv, load, temperature = scenario.pv.copy(), scenario.load.copy(), scenario.temperature.copy()
    if truth == "pv":
        pv.iloc[day] = 0.0
    elif truth == "load":
        load.iloc[day] = load.iloc[day] + 1500.0
    else:
        temperature.iloc[day] = temperature.iloc[day] - 35.0
    changed = dataclasses.replace(scenario, pv=pv, load=load, temperature=temperature)

    seen, seen_changed = _Recording(_controller("h", "python")), _Recording(_controller("h", "python"))
    _core(scenario, "python", controller=seen)
    _core(changed, "python", controller=seen_changed)

    # The same completed history, whatever day 3 turns out to be: days 0-3
    # are decided alike, day 3 included.
    assert seen.days[:4] == seen_changed.days[:4]
    assert seen.decisions[:4] == seen_changed.decisions[:4]
    # Day 4 is decided on day 3's completed observations.
    assert seen.days[4].last_complete_observed_day.logical_day_ordinal == 3
    observed, observed_changed = (
        seen.days[4].last_complete_observed_day,
        seen_changed.days[4].last_complete_observed_day,
    )
    assert observed != observed_changed
    assert observed_changed == ObservedCivilDay(
        3,
        observed.local_date,
        observed.timezone,
        observed.slot_keys,
        tuple(pv.iloc[day]),
        tuple(load["load"].iloc[day]),
        tuple(temperature.iloc[day]),
    )


# -- the rolling solve ----------------------------------------------------------


@pytest.mark.parametrize("freq", FREQS)
def test_python_and_numba_plan_and_dispatch_alike(freq):
    _require("numba")
    steps_per_day = _steps_per_day(freq)
    # Berlin across its spring change, a UTC span whose first close replaces
    # the pack, and New York across its fall change; each starts drained.
    for zone, start, soh in (
        ("Europe/Berlin", "2024-03-28T10:00Z", 100.0),
        ("UTC", "2024-06-01T00:00Z", 70.01),
        ("America/New_York", "2024-11-01T15:00Z", 100.0),
    ):
        scenario = _scenario(start, 5 * steps_per_day + 7 * steps_per_day // 24, freq, zone)
        runs = {}
        for backend in ("python", "numba"):
            recording = _Recording(_controller(freq, backend))
            battery = _battery(initial_soh=soh)
            run = _core(scenario, backend, controller=recording, battery=battery, initial_energy_wh=600.0)
            runs[backend] = (run, recording)
        (python, python_days), (numba, numba_days) = runs["python"], runs["numba"]
        for row, name in enumerate(_ROW_COLUMNS):
            assert np.array_equal(python.buffers.matrix[row], numba.buffers.matrix[row]), (zone, name)
        assert python_days.decisions == numba_days.decisions
        assert python.controller_instructions == numba.controller_instructions
        assert python.aging == numba.aging
        assert python.buffers.columns["Grid_AC_To_Battery"].sum() > 0, zone


def _small_grid(freq: str, backend: str) -> DailyPersistenceController:
    return _controller(freq, backend, dataclasses.replace(SPEC, target_levels=3, soc_states=3))


@pytest.mark.parametrize("freq", FREQS)
def test_the_year_seam_plans_alike_on_both_backends(freq):
    _require("numba")
    steps_per_day = _steps_per_day(freq)
    # Berlin, the seam that splits a day: the final 40 days of the year,
    # replayed twice, keep the case small.
    scenario = _scenario("2023-11-22T00:00Z", 40 * steps_per_day, freq, "Europe/Berlin")
    # A winter load large enough that the planner buys off-peak energy.
    scenario = dataclasses.replace(scenario, load=scenario.load + 1500.0)
    runs = {}
    for backend in ("python", "numba"):
        recording = _Recording(_small_grid(freq, backend))
        run, years = _project(scenario, backend, 2, controller=recording)
        runs[backend] = (run, years, recording)
    (python, python_years, python_days), (numba, numba_years, numba_days) = runs["python"], runs["numba"]
    for (python_frame, _), (numba_frame, _) in zip(python_years, numba_years, strict=True):
        for column in python_frame.columns.drop("Datetime"):
            assert np.array_equal(python_frame[column].to_numpy(), numba_frame[column].to_numpy()), column
    pd.testing.assert_frame_equal(python.yearly_df, numba.yearly_df, check_exact=True)
    assert python_days.decisions == numba_days.decisions
    assert python.controller_instructions == numba.controller_instructions
    assert python.controller_instructions.instruction_hash() == numba.controller_instructions.instruction_hash()
    assert np.nansum(python.controller_instructions.grid_target_fraction) > 0


# -- forecast mapping -----------------------------------------------------------


def _slot_keys(start: str, end: str, freq: str, zone: str):
    """The configured-zone wall slots of UTC steps from ``start`` to ``end``."""
    index = pd.date_range(start, end, freq=freq, inclusive="left", tz="UTC")
    wall, fold = _slot_arrays(index.as_unit("ns").asi8, zone)
    return tuple(zip(wall.tolist(), fold.tolist(), strict=True))


def _observed(slot_keys) -> ObservedCivilDay:
    """A day whose PV is its slot position, load ten times it, and temperature its wall hour."""
    n = len(slot_keys)
    return ObservedCivilDay(
        0,
        "2024-01-01",
        "Europe/Berlin",
        tuple(slot_keys),
        tuple(float(position) for position in range(n)),
        tuple(10.0 * position for position in range(n)),
        tuple(wall / 3600.0 for wall, _fold in slot_keys),
    )


# Berlin local days as UTC spans: 30 March 2024 (24 h), 31 March (23 h,
# spring forward at 02:00), 27 October (25 h, fall back at 03:00).
NORMAL = ("2024-03-29T23:00Z", "2024-03-30T23:00Z")
SPRING = ("2024-03-30T23:00Z", "2024-03-31T22:00Z")
FALL = ("2024-10-26T22:00Z", "2024-10-27T23:00Z")


@pytest.mark.parametrize("freq", FREQS)
def test_a_forecast_maps_slots_by_wall_time_and_fold(freq):
    zone = "Europe/Berlin"
    steps_per_hour = _steps_per_day(freq) // 24
    normal, spring, fall = (_slot_keys(*span, freq, zone) for span in (NORMAL, SPRING, FALL))
    assert (len(normal), len(spring), len(fall)) == tuple(hours * steps_per_hour for hours in (24, 23, 25))

    # Same shape: the observed day comes back as it was.
    observed = _observed(normal)
    for values, expected in zip(
        persistence_forecast(observed, normal), (observed.pv_dc_w, observed.load_w, observed.temperature_c)
    ):
        assert values.tolist() == list(expected)

    # A 24-hour day onto a 25-hour target: the repeated 02:00 hour (fold 1)
    # reuses the observed 02:00 samples; every other slot keeps its wall time.
    pv, load, temperature = persistence_forecast(observed, fall)
    by_wall = {wall: position for position, (wall, _fold) in enumerate(normal)}
    assert pv.tolist() == [float(by_wall[wall]) for wall, _fold in fall]
    assert load.tolist() == [10.0 * by_wall[wall] for wall, _fold in fall]
    assert temperature.tolist() == [wall / 3600.0 for wall, _fold in fall]
    repeated = [position for position, (_wall, fold) in enumerate(fall) if fold]
    assert (
        len(repeated) == steps_per_hour and pv[repeated].tolist() == pv[[p - steps_per_hour for p in repeated]].tolist()
    )

    # A 23-hour day onto a 24-hour target: only the skipped 02:00 hour is
    # interpolated, in wall time, between 01:xx's last slot and 03:00.
    observed = _observed(spring)
    pv, _load, temperature = persistence_forecast(observed, normal)
    spring_by_wall = {wall: position for position, (wall, _fold) in enumerate(spring)}
    step = 3600 // steps_per_hour
    for position, (wall, _fold) in enumerate(normal):
        if wall in spring_by_wall:
            assert pv[position] == spring_by_wall[wall]
            continue
        assert 7200 <= wall < 10800
        left, right = 7200 - step, 10800
        weight = (wall - left) / (right - left)
        expected = spring_by_wall[left] + weight * (spring_by_wall[right] - spring_by_wall[left])
        assert pv[position] == pytest.approx(expected, rel=1e-15)
        assert temperature[position] == pytest.approx(wall / 3600.0, rel=1e-15)

    # A 25-hour day onto a 24-hour target: the first 02:00 hour is kept, its
    # repeat is not used.
    observed = _observed(fall)
    pv, _load, _temperature = persistence_forecast(observed, normal)
    first = {}
    for position, (wall, _fold) in enumerate(fall):
        first.setdefault(wall, position)
    assert pv.tolist() == [float(first[wall]) for wall, _fold in normal]
    # And onto another 25-hour day, both folds match their own samples.
    assert persistence_forecast(observed, fall)[0].tolist() == [float(p) for p in range(len(fall))]


# -- App only -------------------------------------------------------------------


def test_monte_carlo_and_the_optimizer_refuse_the_daily_mode(tmp_path, write_multiyear_weather):
    """They would run without a plan."""
    weather = write_multiyear_weather(tmp_path / "multi.csv")
    settings = MonteCarloSettings(weather_file=str(weather), n_runs=1, years_per_run=1, seed=3)
    message = r"'daily_persistence' is experimental and runs in breos\.App only"
    with pytest.raises(ValueError, match=message):
        run_montecarlo({**BASE, "smart_charging": DAILY}, settings)
    with pytest.raises(ValueError, match=message):
        resolve_optimization_config(
            {
                "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "Europe/Lisbon"},
                "tariff": {**TOU, "import_prices": {"peak": 0.5, "off_peak": 0.1}},
                "smart_charging": deepcopy(DAILY),
            }
        )


def test_revalue_simulates_again_when_the_planner_prices_change():
    app = simulate_offline({**WINDOW, "period": JANUARY, "smart_charging": {**DAILY, **COARSE}})
    fetch, weather = offline()
    with fetch, weather:
        priced = app.revalue({"tariff": {"import_prices": {"peak": 0.45, "off_peak": 0.06}}})
        exported = app.revalue({"tariff": {"export_prices": {"all": 0.2}}})
        fixed = app.revalue({"tariff": {"fixed_charge_per_day": 0.5}})

    assert priced["provenance"]["revaluation"]["method"] == "resimulated"
    assert exported["provenance"]["revaluation"]["method"] == "resimulated"
    # A fixed charge alone reaches no planner input, so it is re-priced.
    assert fixed["provenance"]["revaluation"]["method"] == "repriced"
    assert fixed["provenance"]["smart_charging"] == app.result()["provenance"]["smart_charging"]
    # Cheaper nights and dearer peaks move the policy's own decisions.
    before = app.result()["provenance"]["smart_charging"]["instruction_hash"]
    assert priced["provenance"]["smart_charging"]["instruction_hash"] != before
    fresh = simulate_offline(
        {
            **WINDOW,
            "period": JANUARY,
            "smart_charging": {**DAILY, **COARSE},
            "tariff": {**TOU, "import_prices": {"peak": 0.45, "off_peak": 0.06}},
        }
    )
    assert priced["provenance"]["smart_charging"] == fresh.result()["provenance"]["smart_charging"]


def test_one_target_level_and_two_battery_levels_are_accepted():
    given = {**DAILY, "forecast_horizon_days": 1, "target_levels": 1, "soc_states": 2}
    spec = resolve_app_config({**BASE, "smart_charging": given}).smart_charging
    assert (spec.forecast_horizon_days, spec.target_levels, spec.soc_states) == (1, 1, 2)


def test_a_high_wear_cost_stops_grid_charging():
    config = {**WINDOW, "period": JANUARY, "smart_charging": {**DAILY, **COARSE}}
    default = simulate_offline(config)._artifacts.first_year_results_df
    worn = simulate_offline({**config, "smart_charging": {**DAILY, **COARSE, "wear_cost_per_kwh": 0.5}})
    worn = worn._artifacts.first_year_results_df
    # Above the peak and off-peak spread, no grid energy is worth its
    # cycling: the planner keeps target 0, which only tops standby losses
    # back up to the minimum SOC.
    assert default["Grid_AC_To_Battery"].sum() > 10000.0
    assert worn["Grid_AC_To_Battery"].sum() < 1e-3 * default["Grid_AC_To_Battery"].sum()
    assert worn["Battery_Discharge_DC"].sum() < default["Battery_Discharge_DC"].sum()


# -- held targets (ADR 0002 A18) -------------------------------------------------

# Always dispatch with off-peak charging: discharge in every period, the planned target held off-peak.
ALWAYS = {**DAILY, "discharge_periods": ["off_peak", "peak"], "overlap_policy": "hold_target"}


@pytest.mark.filterwarnings("ignore:.*slow on the Python backend")
def test_always_dispatch_holds_each_days_planned_target_at_15_minutes():
    app = simulate_offline({**WINDOW, "resolution": "15min", "period": JANUARY, "smart_charging": {**ALWAYS, **COARSE}})
    assert app.result()["provenance"]["smart_charging"]["overlap_policy"] == "hold_target"
    artifacts = app._artifacts
    executed = artifacts.projection.controller_instructions
    off_peak = np.asarray(artifacts.resolved_tariff.period_labels) == "off_peak"
    target = executed.grid_target_fraction
    planned = ~np.isnan(target)

    assert executed.discharge_allowed.all()
    # The one warm-start day has no target; after it, every off-peak step
    # holds one and no other step does.
    assert np.isnan(target[:96]).all()
    np.testing.assert_array_equal(planned[96:], off_peak[96:])
    # Off-peak, the floor is the day's planned target; with no target (the
    # warm-start day, and every peak step) there is no floor.
    np.testing.assert_array_equal(executed.reserve_fraction[planned], target[planned])
    np.testing.assert_array_equal(executed.reserve_fraction[~planned], 0.0)
    assert (target[planned] > 0.0).any()

    frame = artifacts.first_year_results_df
    grid = frame["Grid_AC_To_Battery"].to_numpy()
    discharge = frame["Battery_Discharge_DC"].to_numpy()
    assert grid.sum() > 0.0 and discharge[off_peak].sum() > 0.0
    assert not ((grid > 0.0) & (discharge > 0.0)).any()


# -- provenance -----------------------------------------------------------------


def test_the_terminal_target_is_the_start_energy_capped_at_the_final_forecast_capacity():
    battery = _battery()
    cold, hot = -10.0, 25.0
    full = battery.nominal_energy_wh * 0.9 * battery.max_soc
    assert preserve_start_energy(battery, 1000.0, 0.9, [5.0, hot]) == 1000.0
    assert preserve_start_energy(battery, 10_000.0, 0.9, [hot, cold]) == full * lfp_capacity_factor(cold)
    assert preserve_start_energy(battery, 10_000.0, 0.9, np.array([cold, hot])) == full * lfp_capacity_factor(hot)

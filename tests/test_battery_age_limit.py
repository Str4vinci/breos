"""The battery's age limit: ``battery_lifetime_years``, ``[battery] lifetime_years`` and ``BatteryConfig.lifetime_years``.

A pack that reaches the limit is at its end of life as one at its health
threshold is, and every rule after that is shared. The age is the pack's own:
it is not the ageing model's clock, and a used pack brings its past.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from breos._used_battery import used_pack
from breos.app_config import resolve_app_config
from breos.battery import BatteryConfig, simulate_energy_balance
from breos.degradation.history import BatteryHistory
from breos.montecarlo import MonteCarloSettings, run_montecarlo
from breos.optimization_config import resolve_optimization_config
from tests.backend_parity import needs_numba
from tests.test_app_replacement_control import _design_inputs, _optimizer_app, _optimizer_design, serve_app_inputs
from tests.test_compiled_battery_span import _assert_identical, _inputs, _run
from tests.test_replacement_settings import APP, OPTIMIZER
from tests.test_terminal_replacement import EVERY_PERIOD_EOL, _app, _mc_config

GOOD_HEALTH = 0.5


def _limited(years: int, **overrides) -> dict:
    return {"battery_eol_percentage": GOOD_HEALTH, "battery_lifetime_years": years, **overrides}


@pytest.mark.parametrize("start_date", ["2025-01-01", "2024-01-01"])
def test_a_healthy_battery_is_replaced_exactly_at_its_age_limit(start_date):
    result = _app(**_limited(2), projection_years=5, start_date=start_date).result()
    events = result["battery_end_of_life_events"]
    assert [event["time_years"] for event in events] == [2.0, 4.0]
    assert {(event["action"], event["reason"], event["trigger"]) for event in events} == {
        ("replaced", "end_of_life", "age")
    }
    assert all(event["soh_pct"] > 80 for event in events)
    assert result["battery_first_end_of_life_trigger"] == "age"


def test_never_is_the_default_and_changes_no_number():
    assert resolve_app_config(APP).cfg["battery_lifetime_years"] == "never"
    unset = _app(battery_eol_percentage=GOOD_HEALTH).result()
    late = _app(**_limited(50)).result()
    for result in (unset, late):
        result.pop("provenance")
        assert result["battery_end_of_life_events"] == []
        assert result["battery_first_end_of_life_trigger"] is None
    assert late == unset


def test_the_capacity_limit_comes_first_when_it_is_reached_first():
    run = _run(
        BatteryConfig(nominal_energy_wh=5000, eol_percentage=EVERY_PERIOD_EOL, lifetime_years=1), 365, "h", "python"
    )
    events = run[4].attrs["end_of_life_events"]
    assert len(events) == 365 and {event["trigger"] for event in events} == {"capacity"}


def test_both_limits_in_one_period_are_one_crossing():
    config = BatteryConfig(
        nominal_energy_wh=5000, eol_percentage=GOOD_HEALTH, lifetime_years=1, enable_replacement=False
    )
    health = _run(config, 365, "h", "python")[4]["SOH"]
    between = float(health.iloc[-1] + health.iloc[-2]) / 200
    run = _run(replace(config, eol_percentage=between), 365, "h", "python")
    assert [(event["step"], event["trigger"]) for event in run[4].attrs["end_of_life_events"]] == [(8759, "both")]


@pytest.mark.parametrize("calendar_model", ["naumann_lam_field_calibrated_v3", "lfp_lab_xu"])
@pytest.mark.parametrize(
    "config", [{}, {"enable_replacement": False}, {"skipped_replacement_action": "retire", "enable_replacement": False}]
)
def test_compiled_days_stop_at_the_age_limit(calendar_model, config):
    pytest.importorskip("numba")
    battery = BatteryConfig(nominal_energy_wh=5000, calendar_model=calendar_model, lifetime_years=1, **config)
    start = _run(battery, 200, "h", "python", finalize_degradation=False)
    options = {
        "initial_degradation_state": start[-1],
        "initial_energy_wh": float(start[0]["Battery_Energy"].iloc[-1]),
    }
    compiled, reference = (_run(battery, 260, "h", backend, **options) for backend in ("numba", "python"))
    _assert_identical(compiled, reference)
    # 200 days of age, so the limit falls at the end of day 165, whatever the ageing model's clock says.
    (event,) = compiled[4].attrs["end_of_life_events"]
    assert (event["step"], event["trigger"]) == (165 * 24 - 1, "age")
    age_days = 260 - 165 if battery.enable_replacement else 460
    assert compiled[-1]["pack_age_years"] == pytest.approx(age_days / 365)


def test_a_kept_battery_past_its_age_limit_is_reported_once():
    result = _app(**_limited(1), battery_enable_replacement=False, projection_years=3).result()
    (event,) = result["battery_end_of_life_events"]
    assert (event["action"], event["reason"], event["trigger"]) == ("kept", "replacement_disabled", "age")
    assert event["time_years"] == 1.0


def test_the_last_years_of_a_project_buy_no_battery():
    kept = _app(**_limited(3), projection_years=5, battery_replacement_min_remaining_years=3).result()
    retired = _app(
        **_limited(3),
        projection_years=5,
        battery_replacement_min_remaining_years=3,
        battery_skipped_replacement_action="retire",
    ).result()
    for result, action in ((kept, "kept"), (retired, "retired")):
        (event,) = result["battery_end_of_life_events"]
        assert (event["action"], event["reason"]) == (action, "min_remaining_years")
    assert retired["npv_savings"] != kept["npv_savings"]


def test_a_used_battery_brings_the_years_of_its_past():
    model = BatteryConfig.calendar_model
    pack = used_pack(0.9, BatteryHistory(), calendar_model=model)
    age = pack.degradation_state["pack_age_years"]
    assert age == pack.days / 365 and 1 < age < 5
    limit = int(age) + 2
    result = _app(
        **_limited(limit),
        projection_years=6,
        battery_initial_soh=0.9,
        battery_replacement_soh=0.9,
        battery_replacement_cost=900.0,
    ).result()
    times = [event["time_years"] for event in result["battery_end_of_life_events"]]
    assert times[0] == pytest.approx(limit - age, abs=1 / 365)
    assert times[1] - times[0] == pytest.approx(limit - age, abs=1 / 365)


@pytest.mark.parametrize("key", ["battery_initial_soh", "battery_replacement_soh"])
def test_a_used_battery_past_the_limit_is_refused(key):
    with pytest.raises(ValueError, match=f"'{key}'.*years old.*battery_lifetime_years"):
        _app(**_limited(1), **{key: 0.9}, battery_replacement_cost=900.0)


def test_a_carried_state_without_an_age_is_refused_with_a_limit():
    config = BatteryConfig(nominal_energy_wh=5000)
    state = _run(config, 3, "h", "python")[-1]
    del state["pack_age_years"]
    # Without a limit it continues, and its age stays unknown.
    assert "pack_age_years" not in _run(config, 3, "h", "python", initial_degradation_state=state)[-1]
    limited = replace(config, lifetime_years=10)
    with pytest.raises(ValueError, match="needs the installed battery's age"):
        _run(limited, 3, "h", "python", initial_degradation_state=state)
    with pytest.raises(ValueError, match="needs the installed battery's age"):
        _run(limited, 3, "h", "python", initial_calendar_seconds=1e7)
    with pytest.raises(ValueError, match="pack_age_years in replacement_state"):
        replace(limited, replacement_state=state)


@pytest.mark.parametrize("value", [0, -1, 2.5, True, "always"])
def test_only_whole_years_or_never_are_taken(value):
    with pytest.raises((TypeError, ValueError), match="battery_lifetime_years"):
        resolve_app_config({**APP, "battery_lifetime_years": value})
    with pytest.raises(ValueError, match="lifetime_years"):
        BatteryConfig(nominal_energy_wh=5000, lifetime_years=value)


def test_the_economic_decision_refuses_an_age_limit():
    with pytest.raises(ValueError, match="battery_lifetime_years.*economic"):
        _app(**_limited(5), battery_replacement_decision="economic")
    config = {**OPTIMIZER, "battery": {"lifetime_years": 5, "replacement_decision": "economic"}}
    with pytest.raises(ValueError, match="battery.lifetime_years.*economic"):
        resolve_optimization_config(config)


def test_app_and_the_optimizer_apply_the_same_age_limit(monkeypatch):
    weather, load = _design_inputs()
    serve_app_inputs(monkeypatch, weather, load)
    battery = {"lifetime_years": 1, "eol_percentage": GOOD_HEALTH, "replacement_min_remaining_years": 1.0}
    result, design = _optimizer_app(load, 3, **battery).result(), _optimizer_design(3, **battery)
    assert design.yearly["Replacements"].tolist() == [1, 1, 0]
    assert result["npv_savings"] == round(design.metrics["Projected_NPV"], 2)
    assert result["battery_first_end_of_life_trigger"] == "age"
    assert design.metrics["Projected_First_End_Of_Life_Trigger"] == "age"
    assert design.provenance["battery_replacement_treatment"]["lifetime_years"] == 1


def test_monte_carlo_reports_the_trigger(tmp_path, write_multiyear_weather):
    weather = tmp_path / "weather.csv"
    write_multiyear_weather(weather, years=(2020, 2021))
    config = _mc_config(**_limited(1), battery_replacement_min_remaining_years=1, projection_years=3)
    runs = run_montecarlo(config, MonteCarloSettings(weather_file=str(weather), n_runs=2, seed=1)).runs
    assert runs["total_replacements"].tolist() == [2, 2]
    assert set(runs["first_end_of_life_trigger"]) == {"age"}


def test_years_of_any_length_add_up_to_the_age():
    # Two halves of a year, neither of which is a project year.
    config = BatteryConfig(nominal_energy_wh=5000)
    pv, load, temperature = _inputs(365, "h")
    state = None
    for part in (slice(0, 4380), slice(4380, 8760)):
        *_, state = simulate_energy_balance(
            pv[part],
            load[part],
            config,
            freq="h",
            temperature_series=temperature[part],
            return_degradation_state=True,
            initial_degradation_state=state,
        )
    assert isinstance(load, pd.DataFrame) and state["pack_age_years"] == 1.0


def _aged(years: float) -> dict:
    """The state of a pack that is ``years`` old, whatever it did."""
    state = _run(BatteryConfig(nominal_energy_wh=5000), 3, "h", "python", finalize_degradation=False)[-1]
    return {**state, "pack_age_years": years}


def _first_crossing(config, state, steps):
    pv, load, temperature = _inputs(367, "h")
    run = simulate_energy_balance(
        pv[:steps],
        load[:steps],
        config,
        freq="h",
        temperature_series=temperature[:steps],
        return_degradation_state=True,
        initial_degradation_state=state,
    )
    events = run[4].attrs["end_of_life_events"]
    return (events[0]["step"] + 1 if events else None), run[-1]


def test_a_used_pack_is_never_replaced_before_its_limit():
    # In a leap year, 1/365 of a year is a little more than a day: the first close at or past the limit is the second.
    config = BatteryConfig(nominal_energy_wh=5000, eol_percentage=GOOD_HEALTH, lifetime_years=1)
    assert _first_crossing(config, _aged(364 / 365), 8784)[0] == 48
    assert _first_crossing(config, _aged(364 / 365), 8760)[0] == 24


@pytest.mark.parametrize("steps", [8759, 8760, 8761, 8784])
def test_a_year_of_local_time_is_one_year(steps):
    config = BatteryConfig(nominal_energy_wh=5000, eol_percentage=GOOD_HEALTH, lifetime_years=2)
    first, state = _first_crossing(config, None, steps)
    assert first is None and state["pack_age_years"] == 1.0
    assert _first_crossing(config, state, steps)[0] == steps


def test_a_limit_just_ahead_is_still_reported():
    config = BatteryConfig(
        nominal_energy_wh=5000, eol_percentage=GOOD_HEALTH, lifetime_years=1, enable_replacement=False
    )
    assert _first_crossing(config, _aged(1 - 0.4 / 8760), 72)[0] == 24
    assert _first_crossing(config, _aged(1.0), 72)[0] is None


@needs_numba
@pytest.mark.parametrize("rule", [{}, {"enable_replacement": False, "skipped_replacement_action": "retire"}])
def test_the_compiled_vehicle_and_planner_days_stop_at_the_age_limit(rule):
    from tests import test_planner_span, test_vehicle_span

    battery = {"lifetime_years": 1, **rule}
    state = _aged(1 - 10 / 365)
    scenario = test_planner_span._busy("2024-06-01T00:00Z", 24, "h", "UTC")
    runs = {
        backend: (
            test_vehicle_span._run(battery, {}, freq="h", backend=backend, initial_degradation_state=state),
            test_planner_span._run(scenario, backend, battery=battery, initial_degradation_state=state),
        )
        for backend in ("python", "numba")
    }
    for python, compiled in zip(*runs.values(), strict=True):
        (event,) = compiled.aging.end_of_life_events
        assert (event.step, event.trigger) == (239, "age")
        assert repr(compiled.aging) == repr(python.aging)
        pd.testing.assert_frame_equal(
            compiled.buffers.to_frame(compiled.rng), python.buffers.to_frame(python.rng), check_exact=True
        )

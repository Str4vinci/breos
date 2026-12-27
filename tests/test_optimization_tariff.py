"""Tariff prices reach fixed-design evaluation and optimizer scoring."""

import pickle
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from breos import optimization
from breos.app_config import resolve_app_config
from breos.load_profiles import load_profile
from breos.result_schema import RESULT_SCHEMA_VERSION
from breos.utils import package_version
from tests.conftest import declare_instant_at_labels
from tests.offline_app import MONTH_REFERENCE, serve_app_inputs

TARIFF = {
    "schedule": "pt_mainland_2026_daily_bi",
    "currency": "EUR",
    "import_prices": {"peak": 0.50, "off_peak": 0.10},
    "export_prices": {"all": 0.03},
    "fixed_charge_per_day": 0.40,
}
FIXED_TARGET = {
    "mode": "fixed_target",
    "target_usable_fraction": 0.5,
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
    "grid_charge_efficiency": 0.95,
}
PLANNER = {**{k: v for k, v in FIXED_TARGET.items() if k != "target_usable_fraction"}, "mode": "daily_persistence"}
BATTERY_EXPORT = {"mode": "discharge_only", "discharge_periods": ["peak"], "export_periods": ["peak"]}
EXPORT_METRICS = {
    "Projected_PV_Export_Year1_kWh": "PV_Export_kWh",
    "Projected_Battery_Export_Year1_kWh": "Battery_Export_kWh",
    "Projected_Battery_Export_Revenue_Year1": "Battery_Export_Revenue",
}
SITE_METRICS = {
    "Projected_Site_Load_Unserved_Year1_kWh": "Site_Load_Unserved_kWh",
    "Projected_Site_PV_DC_Curtailed_Year1_kWh": "Site_PV_DC_Curtailed_kWh",
}
CUSTOM_TARIFF = {
    "custom_schedule": {
        "identifier": "optimizer_custom_weekly",
        "version": "1",
        "timezone": "Europe/Lisbon",
        "cycle": "weekly",
        "periods": ["peak", "off_peak"],
        "rules": [
            {
                "days": "weekday",
                "season": "all",
                "intervals": {
                    "off_peak": [["00:00", "08:00"], ["22:00", "24:00"]],
                    "peak": [["08:00", "22:00"]],
                },
            },
            {"days": "saturday", "season": "all", "intervals": {"off_peak": [["00:00", "24:00"]]}},
            {"days": "sunday", "season": "all", "intervals": {"off_peak": [["00:00", "24:00"]]}},
        ],
    },
    "currency": "EUR",
    "import_prices": {"peak": 0.50, "off_peak": 0.10},
    "export_prices": {"all": 0.03},
    "fixed_charge_per_day": 0.40,
}


@pytest.fixture
def tariff_case(monkeypatch):
    index = pd.date_range("2026-01-05", periods=48, freq="h", tz="Europe/Lisbon")
    weather = declare_instant_at_labels(pd.DataFrame({"temp_air": 20.0}, index=index))
    load = pd.DataFrame({"Load": 1000.0}, index=index)
    pv = pd.Series(np.where((index.hour >= 10) & (index.hour < 16), 1800.0, 0.0), index=index)
    monkeypatch.setattr(optimization, "calculate_pv_production_dc", lambda **kwargs: pv.copy())
    config = {
        "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "Europe/Lisbon", "altitude": 100},
        "simulation": {"resolution": "h", "years_projection": 2},
        "battery": {"temperature": 20.0},
        "mode": {"fixed_azimuth": 180.0},
        "constraints": {"budget": 100000, "max_area_m2": 100, "max_tilt_deg": 60},
        "tariff": deepcopy(TARIFF),
    }
    return weather, load, config


def evaluate(case, battery_kwh=0.0):
    weather, load, config = case
    return optimization.evaluate_projected_design(
        weather, load, config, n_modules=4, battery_kwh=battery_kwh, tilt=30.0, azimuth=180.0
    )


def test_optimizer_provenance_records_the_schema_version_and_currency(tariff_case):
    weather, load, config = tariff_case
    flat = deepcopy(config)
    del flat["tariff"]

    for case in (tariff_case, (weather, load, flat)):
        provenance = evaluate(case).provenance
        assert provenance["result_schema_version"] == RESULT_SCHEMA_VERSION
        assert provenance["breos_version"] == package_version()
        assert provenance["currency"] == "EUR"
    assert "tariff" not in evaluate((weather, load, flat)).provenance


def test_tariff_changes_optimizer_money_without_changing_energy(tariff_case):
    weather, load, config = tariff_case
    first = evaluate(tariff_case)
    expensive = deepcopy(config)
    expensive["tariff"]["import_prices"] = {"all": 2.0}
    second = evaluate((weather, load, expensive))

    assert second.metrics["Projected_NPV"] > first.metrics["Projected_NPV"]
    pd.testing.assert_frame_equal(
        first.yearly[["Import_kWh", "Export_kWh", "PV_Production_kWh"]],
        second.yearly[["Import_kWh", "Export_kWh", "PV_Production_kWh"]],
    )


@pytest.mark.parametrize("entrypoint", ["fixed", "problem"])
def test_optimizer_rejects_invalid_tariff_before_pv(tariff_case, monkeypatch, entrypoint):
    weather, load, config = tariff_case
    config["tariff"]["import_prices"]["peak"] = -1
    monkeypatch.setattr(
        optimization, "calculate_pv_production_dc", lambda **kwargs: pytest.fail("PV ran before tariff validation")
    )
    with pytest.raises(ValueError, match="tariff.*peak"):
        if entrypoint == "fixed":
            evaluate(tariff_case)
        else:
            pytest.importorskip("pymoo")
            optimization.SolarDesignProblem(weather, load, config)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"costs": {"electricity_cost": 0.2}}, "price them twice"),
        ({"tariff": {**TARIFF, "schedule": "pt_mainland_2027_daily_bi"}}, "15min"),
        ({"smart_charging": {**FIXED_TARGET, "charge_periods": ["night"]}}, r"smart_charging\.charge_periods.*night"),
    ],
)
def test_optimizer_checks_conflicts_and_unsupported_dispatch(tariff_case, monkeypatch, extra, message):
    weather, load, config = tariff_case
    config.update(extra)
    monkeypatch.setattr(
        optimization, "calculate_pv_production_dc", lambda **kwargs: pytest.fail("PV ran before config validation")
    )
    with pytest.raises(ValueError, match=message):
        evaluate((weather, load, config), battery_kwh=5.0)


@pytest.mark.parametrize(
    ("tariff", "controls", "export", "message"),
    [
        (TARIFF, BATTERY_EXPORT, None, r"export_periods.*needs.*\[export\].prices"),
        (TARIFF, BATTERY_EXPORT, {"prices": {"off_peak": 0.2}}, "does not price"),
        (MONTH_REFERENCE, BATTERY_EXPORT, {"prices": {"q1": {"peak": 0.2}}}, r"does not price in season\(s\)"),
        (None, None, {"prices": {"all": 0.2}}, r"'\[export\]' needs a \[tariff\]"),
        (None, BATTERY_EXPORT, {"prices": {"peak": 0.2}}, r"smart_charging.mode.*needs a \[tariff\]"),
        (TARIFF, None, {"prices": {"peak": 0.2}}, "no store names export_periods"),
        (None, None, {"site_power_factor": 0.9}, "needs a site import or export limit"),
        (None, None, {}, "needs prices or a site connection limit"),
        (TARIFF, {**BATTERY_EXPORT, "export_min_soc": 0.15}, {"prices": {"peak": 0.2}}, "must be between"),
        (TARIFF, {**BATTERY_EXPORT, "export_min_soc": 0.80}, {"prices": {"peak": 0.2}}, "must be between"),
        (TARIFF, {**BATTERY_EXPORT, "export_periods": ["off_peak"]}, {"prices": {"all": 0.2}}, "must lie within"),
        (TARIFF, {"mode": "disabled", "export_periods": ["peak"]}, {"prices": {"peak": 0.2}}, "takes no other keys"),
        (
            TARIFF,
            {"mode": "discharge_only", "discharge_periods": ["peak"], "export_min_soc": 0.35},
            None,
            "needs 'smart_charging.export_periods'",
        ),
    ],
)
def test_optimizer_reuses_apps_export_validation(tariff_case, monkeypatch, tariff, controls, export, message):
    _, _, config = tariff_case
    config.update(tariff=tariff, smart_charging=controls, export=export)
    config["battery"].update(min_soc=0.25, max_soc=0.75)
    if tariff is MONTH_REFERENCE:
        # The reference tariff only defines import prices.
        config["tariff"] = tariff = {**tariff, "export_prices": {"all": 0.03}}
    with pytest.raises(ValueError, match=message) as app_error:
        resolve_app_config(
            {
                "location": {key: config["location"][key] for key in ("latitude", "longitude", "timezone")},
                "start_date": "2026-01-01",
                "annual_consumption_kwh": 4000,
                "n_modules": 4,
                "battery_kwh": 5.0,
                "battery_min_soc": 0.25,
                "battery_max_soc": 0.75,
                "tariff": tariff,
                "smart_charging": controls,
                "export": export,
            }
        )
    monkeypatch.setattr(
        optimization, "calculate_pv_production_dc", lambda **kwargs: pytest.fail("PV ran before export validation")
    )
    with pytest.raises(ValueError, match=message) as optimizer_error:
        evaluate(tariff_case, battery_kwh=5.0)
    assert str(optimizer_error.value) == str(app_error.value)


@pytest.mark.parametrize("export_min_soc", [None, 0.35])
def test_optimizer_export_floor_uses_the_designs_soc_window(tariff_case, export_min_soc):
    pytest.importorskip("pymoo")
    weather, load, config = tariff_case
    config["battery"].update(min_soc=0.25, max_soc=0.75)
    config["export"] = {"prices": {"peak": 0.30}}
    config["smart_charging"] = dict(BATTERY_EXPORT)
    if export_min_soc is not None:
        config["smart_charging"]["export_min_soc"] = export_min_soc

    problem = optimization.SolarDesignProblem(weather, load, config)
    floors = problem.pricing.instructions.export_soc_floor
    peak = np.asarray(problem.pricing.tariff.period_labels) == "peak"
    expected = 0.25 if export_min_soc is None else export_min_soc
    assert peak.any() and (~peak).any()
    np.testing.assert_array_equal(floors[peak], expected)
    assert np.isnan(floors[~peak]).all()
    assert problem.pricing.provenance()["smart_charging"]["export_min_soc"] == expected


@pytest.mark.parametrize("coupling", ["ac", "dc"])
def test_optimizer_warns_about_export_margin_using_the_designs_efficiencies(tariff_case, coupling):
    _, _, config = tariff_case
    config["smart_charging"] = {**FIXED_TARGET, "export_periods": ["peak"]}
    config["battery"].update(charge_efficiency=0.8, discharge_efficiency=0.75)
    config["export"] = {"prices": {"peak": 0.15}}
    if coupling == "ac":
        config["battery"].update(coupling="ac", inverter_kw_per_kwh=0.5, inverter_efficiency=0.9)
        config["costs"] = {"battery_inverter_cost_per_kw": 120.0}
        del config["smart_charging"]["grid_charge_efficiency"]
        efficiency = 0.8 * 0.75 * 0.9**2
    else:
        config["inverter_efficiency"] = 0.96
        efficiency = 0.8 * 0.75 * FIXED_TARGET["grid_charge_efficiency"] * 0.96
    with pytest.warns(UserWarning, match=r"No pair of smart_charging.export_periods.*positive margin") as warnings:
        fixed = evaluate(tariff_case, battery_kwh=5.0)
    assert f"nominal round-trip efficiency is {efficiency:.6g}" in str(warnings[0].message)
    margin = fixed.provenance["smart_charging"]["export_margin_table"][0]
    assert margin["margin"] == pytest.approx(0.15 * efficiency - TARIFF["import_prices"]["off_peak"], abs=1e-14)
    assert set(EXPORT_METRICS) <= fixed.metrics.keys()
    assert set(SITE_METRICS).isdisjoint(fixed.metrics)
    assert "site_connection" not in fixed.provenance


@pytest.mark.parametrize("overlap", [False, True])
def test_optimizer_prices_fixed_target_charging(tariff_case, overlap):
    weather, load, config = tariff_case
    greedy = evaluate(tariff_case, battery_kwh=5.0)
    config["smart_charging"] = {
        **FIXED_TARGET,
        **({"overlap_policy": "hold_target", "discharge_periods": ["peak", "off_peak"]} if overlap else {}),
    }
    charged = evaluate((weather, load, config), battery_kwh=5.0)

    assert charged.yearly["Grid_AC_To_Battery_kWh"].sum() > 0.0
    assert (greedy.yearly["Grid_AC_To_Battery_kWh"] == 0.0).all()
    assert charged.yearly["Grid_Charge_Cost"].sum() > 0.0
    assert charged.metrics["Projected_NPV"] != greedy.metrics["Projected_NPV"]
    record = charged.provenance["smart_charging"]
    assert record["mode"] == "fixed_target"
    assert record["overlap_policy"] == ("hold_target" if overlap else "reject")
    assert record["schedule_hash"] == charged.provenance["tariff"]["schedule_hash"]
    assert "smart_charging" not in greedy.provenance


def test_optimizer_fixed_target_needs_a_battery(tariff_case):
    weather, load, config = tariff_case
    config["smart_charging"] = FIXED_TARGET
    with pytest.raises(ValueError, match=r"'smart_charging\.mode' = 'fixed_target' needs a battery"):
        evaluate((weather, load, config), battery_kwh=0.0)


def test_optimizer_search_without_a_battery_names_its_constraint(tariff_case):
    weather, load, config = tariff_case
    config["smart_charging"] = FIXED_TARGET
    config["constraints"] = {**config["constraints"], "max_battery_kwh": 0}
    with pytest.raises(ValueError, match=r"needs a battery; set constraints\.max_battery_kwh > 0"):
        optimization.SolarDesignProblem(weather, load, config)


def test_optimizer_accepts_disabled_smart_charging_unchanged(tariff_case):
    weather, load, config = tariff_case
    plain = evaluate(tariff_case, battery_kwh=5.0)
    config = {**config, "smart_charging": {"mode": "disabled"}}
    disabled = evaluate((weather, load, config), battery_kwh=5.0)

    pd.testing.assert_series_equal(pd.Series(disabled.metrics), pd.Series(plain.metrics))
    pd.testing.assert_frame_equal(disabled.yearly, plain.yearly)


def test_optimizer_money_matches_the_step_ledger(tariff_case, monkeypatch):
    from breos import projection
    from breos.battery import simulate_energy_balance

    frames = []
    summarize = projection.simulate_energy_balance_summary

    def record(*, aligned, weights, **kwargs):
        # The optimizer runs summaries; rerun the year with per-step frames to price it step by step.
        index = aligned.index
        frames.append(
            simulate_energy_balance(
                pv_dc=pd.Series(aligned.pv_dc_w, index=index),
                houseload=pd.DataFrame({"Load": aligned.load_w}, index=index),
                temperature_series=pd.Series(aligned.temperature_c, index=index),
                **kwargs,
            )[0]
        )
        return summarize(aligned=aligned, weights=weights, **kwargs)

    monkeypatch.setattr(projection, "simulate_energy_balance_summary", record)
    result = evaluate(tariff_case)
    assert len(frames) == len(result.yearly) == 2
    for i, frame in enumerate(frames):
        local = pd.DatetimeIndex(frame["Datetime"]).tz_convert("Europe/Lisbon")
        prices = np.where((local.hour >= 8) & (local.hour < 22), 0.50, 0.10)
        row = result.yearly.iloc[i]
        assert row["Import_Cost"] == pytest.approx((frame["Import_From_Grid"] * prices).sum() / 1000)
        assert row["Export_Revenue"] == pytest.approx(frame["PV_AC_Export"].sum() / 1000 * 0.03)
        assert row["Baseline_Import_Cost"] == pytest.approx(16.0)
        assert row["Fixed_Charge"] == pytest.approx(0.80)
    assert result.provenance["tariff"]["calendar_policy"] == "replay_start_year"


@pytest.mark.parametrize(
    ("case", "battery_kwh"),
    [("named", 0.0), ("custom", 0.0), ("fixed-target", 5.0), ("fixed-target-overlap", 5.0)],
)
def test_the_pickled_search_problem_scores_a_design_like_the_fixed_evaluation(tariff_case, case, battery_kwh):
    pytest.importorskip("pymoo")
    weather, load, config = tariff_case
    if case == "custom":
        config["tariff"] = deepcopy(CUSTOM_TARIFF)
    elif case.startswith("fixed-target"):
        overlap = {"overlap_policy": "hold_target", "discharge_periods": ["peak", "off_peak"]}
        config["smart_charging"] = {**FIXED_TARGET, **(overlap if case.endswith("overlap") else {})}
    fixed = evaluate(tariff_case, battery_kwh=battery_kwh)

    problem = optimization.SolarDesignProblem(weather, load, config)
    if case == "custom":
        assert problem.config["tariff"]["custom_schedule"] == CUSTOM_TARIFF["custom_schedule"]
        assert problem.tariff.schedule.identifier == "optimizer_custom_weekly"
    # The problem a worker process receives.
    restored = pickle.loads(pickle.dumps(problem))
    out = {}
    restored._evaluate(np.array([4, battery_kwh, 30.0]), out)

    assert out["Projected_NPV"] == fixed.metrics["Projected_NPV"]
    assert out["F"][1] == -fixed.metrics["Projected_NPV"]
    assert restored.pricing.instructions == problem.pricing.instructions
    assert restored.tariff.schedule_hash == problem.tariff.schedule_hash == fixed.provenance["tariff"]["schedule_hash"]
    with pytest.raises(TypeError):
        restored.tariff.prices.import_prices["peak"] = 100
    if case.startswith("fixed-target"):
        result = optimization.optimize_system_multi_objective(weather, load, config, pop_size=4, n_gen=1, seed=42)
        assert result.details["provenance"]["smart_charging"] == fixed.provenance["smart_charging"]


def test_search_result_records_tariff_provenance(tariff_case):
    pytest.importorskip("pymoo")
    weather, load, config = tariff_case
    result = optimization.optimize_system_multi_objective(weather, load, config, pop_size=4, n_gen=1, seed=42)
    restored = pickle.loads(pickle.dumps(result))
    assert restored.details["provenance"]["tariff"]["import_prices"] == TARIFF["import_prices"]
    assert restored.details["provenance"]["tariff"]["calendar_year"] == 2026


def test_invalid_tariff_fails_before_starting_workers(tariff_case, monkeypatch):
    pytest.importorskip("pymoo")
    weather, load, config = tariff_case
    config["tariff"]["currency"] = "XYZ"
    monkeypatch.setattr("multiprocessing.Pool", lambda *args, **kwargs: pytest.fail("Started worker pool"))
    with pytest.raises(ValueError, match="tariff.currency"):
        optimization.optimize_system_multi_objective(weather, load, config, n_procs=2)


def test_optimizer_workers_start_with_one_native_thread(tariff_case, monkeypatch):
    pytest.importorskip("pymoo")
    weather, load, config = tariff_case
    started = {}

    class PoolStarted(Exception):
        pass

    def recording_pool(processes, **kwargs):
        started.update(processes=processes, **kwargs)
        raise PoolStarted

    monkeypatch.setattr("multiprocessing.Pool", recording_pool)
    with pytest.raises(PoolStarted):
        optimization.optimize_system_multi_objective(weather, load, config, n_procs=2)

    assert started["processes"] == 2
    assert started["initializer"] is optimization._initialize_search_worker
    (problem,) = started["initargs"]

    # The initializer caps the native threads, then installs the problem the
    # worker keeps for every task, its PV DC cache included (#527).
    limited = []
    monkeypatch.setattr(optimization, "limit_worker_threads", lambda: limited.append(True))
    monkeypatch.setattr(optimization, "_WORKER_PROBLEM", None)
    started["initializer"](*started["initargs"])
    assert limited == [True] and optimization._WORKER_PROBLEM is problem


def test_optimizer_worker_reuses_cached_pv_dc_across_designs(tariff_case, monkeypatch):
    pytest.importorskip("pymoo")
    problem = optimization.SolarDesignProblem(*tariff_case)
    get = optimization._ArrayDcCache.get
    hits = []

    def count_hits(cache, key, compute):
        series = cache.entries.get(key)
        result = get(cache, key, compute)
        hits.append(series is not None and result is series)
        return result

    monkeypatch.setattr(optimization._ArrayDcCache, "get", count_hits)
    monkeypatch.setattr(optimization, "limit_worker_threads", lambda: None)
    monkeypatch.setattr(optimization, "_WORKER_PROBLEM", None)
    optimization._initialize_search_worker(problem)

    first = optimization._score_in_worker((np.array([4, 0.0, 30.0]), (), {}))
    second = optimization._score_in_worker((np.array([4, 5.0, 30.0]), (), {}))

    assert first["Projected_Initial_Cost"] != second["Projected_Initial_Cost"]
    assert hits == [False, True]


def _evaluate_with_app(
    monkeypatch,
    open_meteo_weather,
    freq,
    backend,
    smart_charging,
    coupling,
    *,
    export=None,
    economic=False,
    battery_kwh=5.0,
    n_modules=8,
    use_tariff=True,
    battery_eol=0.99,
):
    import breos.app as app_module
    from breos import App
    from breos.economics import COST_CONFIG_KEY_TO_PARAM

    if backend == "numba":
        pytest.importorskip("numba")
    index = pd.date_range("2026-01-01", "2027-01-01", inclusive="left", freq=freq, tz="Europe/Lisbon")
    weather = open_meteo_weather(index)
    demand = np.where(index.hour < 8, 200.0, 650.0) if export is not None else 500.0
    load = pd.DataFrame({"Load": demand}, index=index)
    tariff = deepcopy(TARIFF) if use_tariff else None
    if freq == "15min":
        tariff.update(
            schedule="pt_mainland_2026_weekly_tri", import_prices={"off_peak": 0.10, "mid_peak": 0.25, "peak": 0.50}
        )
    ac = coupling == "ac"
    if ac and smart_charging and "grid_charge_efficiency" in smart_charging:
        # The battery inverter converts grid charge (ADR 0004 C7).
        smart_charging = {key: value for key, value in smart_charging.items() if key != "grid_charge_efficiency"}
    app_config = {
        "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "Europe/Lisbon"},
        "n_modules": n_modules,
        "annual_consumption_kwh": 4380,
        "battery_kwh": battery_kwh,
        "tilt": 30.0,
        "azimuth": 180.0,
        "start_date": "2026-01-01",
        "resolution": freq,
        "projection_years": 3,
        "battery_eol_percentage": battery_eol,
        "battery_replacement_min_remaining_years": 1.0,
        "battery_temperature": 20.0,
        "enable_resistance_fade": True,
        "execution_backend": backend,
        "tariff": tariff,
        **({"smart_charging": smart_charging} if smart_charging else {}),
        **({"export": export} if export is not None else {}),
        **({"battery_replacement_decision": "economic"} if economic else {}),
        **(
            {
                "battery_coupling": "ac",
                "battery_inverter_kw_per_kwh": 0.5,
                "battery_inverter_efficiency": 0.95,
                "costs": {"battery_inverter_cost_per_kw": 120.0},
            }
            if ac
            else {}
        ),
    }
    serve_app_inputs(monkeypatch, weather, load)
    artifacts = []
    run_app = app_module.run_app_simulation

    def record_app(*args):
        result = run_app(*args)
        artifacts.append(result)
        return result

    monkeypatch.setattr(app_module, "run_app_simulation", record_app)
    app = App(app_config)
    cfg, params = app._resolved.cfg, app._resolved.cost_params
    costs = {
        key: getattr(params, field)
        for key, field in COST_CONFIG_KEY_TO_PARAM.items()
        if (tariff is None or key not in ("electricity_cost", "electricity_sold_cost", "daily_power_cost"))
        and getattr(params, field) is not None
        # Refused with a DC-coupled battery, also at its default.
        and (key != "battery_inverter_cost_fixed" or cfg["battery_coupling"] == "ac")
    }
    costs["dc_ac_ratio"] = cfg["inverter_loading_ratio"]
    config = {
        "location": cfg["location"],
        "simulation": {"resolution": freq, "years_projection": 3},
        "pv": {"module": cfg["pv_module"], "degradation_rate": cfg["pv_degradation_rate"]},
        "battery": {
            "temperature": 20.0,
            "eol_percentage": battery_eol,
            "replacement_min_remaining_years": 1.0,
            "enable_resistance_fade": True,
            **({"replacement_decision": "economic"} if economic else {}),
            **({"coupling": "ac", "inverter_kw_per_kwh": 0.5, "inverter_efficiency": 0.95} if ac else {}),
        },
        "costs": costs,
        "financials": {
            "discount_rate": cfg["discount_rate"],
            "inflation_rate": cfg["inflation_rate"],
            "sell_price_inflation": cfg["sell_price_inflation"],
        },
        "inverter_efficiency": cfg["inverter_efficiency"],
        "tariff": tariff,
        **({"smart_charging": smart_charging} if smart_charging else {}),
        **({"export": export} if export is not None else {}),
    }
    fixed = optimization.evaluate_projected_design(
        weather,
        load,
        config,
        n_modules=n_modules,
        battery_kwh=battery_kwh,
        tilt=30.0,
        azimuth=180.0,
        execution_backend=backend,
    )
    app.simulate()
    return fixed, app.result(), artifacts[0]


@pytest.mark.parametrize(
    "smart_charging",
    [
        None,
        {**FIXED_TARGET, "target_usable_fraction": 1.0},
        {"mode": "discharge_only", "discharge_periods": ["peak"]},
    ],
    ids=["greedy", "fixed-target", "discharge-only"],
)
@pytest.mark.parametrize(("freq", "backend"), [("h", "python"), ("15min", "numba")])
@pytest.mark.parametrize("coupling", ["dc", "ac"])
def test_three_year_tariff_design_reproduces_through_app(
    monkeypatch, open_meteo_weather, freq, backend, smart_charging, coupling
):
    fixed, result, artifacts = _evaluate_with_app(
        monkeypatch, open_meteo_weather, freq, backend, smart_charging, coupling
    )
    ac = coupling == "ac"
    pd.testing.assert_frame_equal(
        artifacts.yearly_df[fixed.yearly.columns], fixed.yearly, check_exact=False, rtol=1e-12, atol=1e-10
    )
    assert fixed.metrics["Projected_Total_Replacements"] > 0
    assert result["npv_savings"] == pytest.approx(fixed.metrics["Projected_NPV"], abs=0.0051, rel=0)
    assert result["total_investment"] == pytest.approx(fixed.metrics["Projected_Initial_Cost"], abs=0.0051, rel=0)
    if ac:
        assert fixed.metrics["Battery_Inverter_AC_Rating_kW"] == 2.5
        assert fixed.metrics["Projected_Battery_Inverter_Cost"] == pytest.approx(300.0, rel=1e-15)
        assert fixed.yearly["PV_AC_To_Battery_kWh"].min() > 0.0
    else:
        assert "Battery_Inverter_AC_Rating_kW" not in fixed.metrics
    assert result["provenance"]["tariff"] == fixed.provenance["tariff"]
    if smart_charging:
        assert result["provenance"]["smart_charging"] == fixed.provenance["smart_charging"]
    if smart_charging and smart_charging["mode"] == "fixed_target":
        assert fixed.yearly["Grid_AC_To_Battery_kWh"].min() > 0.0, "the design must grid-charge"
    elif smart_charging:
        assert (fixed.yearly["Grid_AC_To_Battery_kWh"] == 0.0).all()
    for app_row, (_, opt_row) in zip(result["financial"][1:], fixed.financial.iterrows(), strict=True):
        for app_key, column in (
            ("cost_import", "Cost_Import"),
            ("revenue_export", "Revenue_Export"),
            ("cost_fixed_charge", "Cost_Daily"),
            ("cost_replacement", "Cost_Replacement"),
        ):
            assert app_row[app_key] == pytest.approx(opt_row[column], abs=0.0051, rel=0)


def _assert_financial_and_grid_independence_parity(fixed, artifacts):
    yearly = artifacts.yearly_df
    lifetime_gi = 100.0 * (
        1.0 - (yearly["Import_kWh"] + yearly["Site_Load_Unserved_kWh"]).sum() / yearly["Load_kWh"].sum()
    )
    assert fixed.metrics["Projected_NPV"] == pytest.approx(
        artifacts.cost_projection["Savings_Cumulative_NPV"].iloc[-1], abs=1e-9, rel=1e-12
    )
    assert fixed.metrics["Projected_Grid_Independence_%"] == pytest.approx(lifetime_gi, abs=1e-12, rel=0)
    assert fixed.metrics["Projected_Grid_Independence_Year1_%"] == pytest.approx(
        yearly["Grid_Independence_%"].iloc[0], abs=1e-12, rel=0
    )


@pytest.mark.parametrize(
    ("coupling", "backend", "controls", "economic"),
    [
        ("dc", "python", {**FIXED_TARGET, "export_periods": ["peak"]}, False),
        ("ac", "numba", {**BATTERY_EXPORT, "discharge_periods": ["off_peak"], "export_periods": ["off_peak"]}, True),
    ],
)
def test_three_year_storage_export_with_binding_site_limits_matches_app(
    monkeypatch, open_meteo_weather, coupling, backend, controls, economic
):
    export = {
        "prices": {"all": 0.6},
        "site_import_limit_kva": 0.5,
        "site_export_limit_kva": 0.8,
        "site_power_factor": 0.8,
    }
    # A lower end-of-life threshold means fewer crossings, so the economic
    # decision runs fewer projections and stays fast.
    fixed, result, artifacts = _evaluate_with_app(
        monkeypatch,
        open_meteo_weather,
        "h",
        backend,
        controls,
        coupling,
        export=export,
        economic=economic,
        battery_eol=0.95 if economic else 0.99,
    )
    columns = [*EXPORT_METRICS.values(), *SITE_METRICS.values(), "Export_Revenue", "Grid_Independence_%"]
    pd.testing.assert_frame_equal(fixed.yearly[columns], artifacts.yearly_df[columns], rtol=1e-12, atol=1e-10)
    for metric, column in {**EXPORT_METRICS, **SITE_METRICS}.items():
        assert fixed.yearly[column].gt(0.0).all(), column
        assert fixed.metrics[metric] == fixed.yearly[column].iloc[0]
    np.testing.assert_allclose(
        fixed.yearly["Export_Revenue"],
        fixed.yearly["PV_Export_kWh"] * TARIFF["export_prices"]["all"] + fixed.yearly["Battery_Export_Revenue"],
        rtol=1e-12,
    )
    if economic:
        assert fixed.metrics["Projected_Replacement_Decision_Projections"] > 1
    _assert_financial_and_grid_independence_parity(fixed, artifacts)
    for key in ("smart_charging", "tariff", "site_connection"):
        assert fixed.provenance[key] == result["provenance"][key]


def test_flat_price_pv_only_design_with_zero_export_limit_matches_app(monkeypatch, open_meteo_weather):
    fixed, result, artifacts = _evaluate_with_app(
        monkeypatch,
        open_meteo_weather,
        "h",
        "python",
        None,
        "dc",
        export={"site_import_limit_kva": 0.4, "site_export_limit_kva": 0.0},
        battery_kwh=0.0,
        use_tariff=False,
    )
    columns = ["Export_kWh", *SITE_METRICS.values(), "Grid_Independence_%"]
    pd.testing.assert_frame_equal(fixed.yearly[columns], artifacts.yearly_df[columns], rtol=1e-12, atol=1e-10)
    assert (fixed.yearly["Export_kWh"] == 0.0).all()
    for metric in EXPORT_METRICS:
        assert fixed.metrics[metric] == 0.0
    for metric, column in SITE_METRICS.items():
        assert fixed.yearly[column].gt(0.0).all(), column
        assert fixed.metrics[metric] == fixed.yearly[column].iloc[0]
    _assert_financial_and_grid_independence_parity(fixed, artifacts)
    assert fixed.provenance["site_connection"] == result["provenance"]["site_connection"]
    assert "tariff" not in fixed.provenance


def test_parallel_export_search_keeps_float_columns_for_pv_only_candidates(tariff_case, monkeypatch):
    import multiprocessing

    pytest.importorskip("pymoo")
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs the fork start method")
    weather, load, config = tariff_case
    load["Load"] = np.where(load.index.hour < 16, 200.0, 1600.0)
    config["smart_charging"] = {**FIXED_TARGET, "export_periods": ["peak"]}
    config["export"] = {"prices": {"peak": 0.30}, "site_import_limit_kva": 1.1, "site_export_limit_kva": 0.6}
    config["constraints"].update(max_battery_kwh=2, max_modules=6)
    run = {"pop_size": 6, "n_gen": 2, "seed": 2, "execution_backend": "python"}
    serial = optimization.optimize_system_multi_objective(weather, load, config, **run)
    # Fork, so the workers keep tariff_case's patched PV production (Python
    # 3.14 defaults to forkserver), and round-trip the worker inputs through pickle.
    pool = multiprocessing.get_context("fork").Pool

    def pickled_pool(processes, *, initargs, **options):
        return pool(processes, initargs=pickle.loads(pickle.dumps(initargs)), **options)

    monkeypatch.setattr(multiprocessing, "Pool", pickled_pool)
    parallel = optimization.optimize_system_multi_objective(weather, load, config, n_procs=2, **run)

    for table in ("evaluated", "pareto"):
        pd.testing.assert_frame_equal(parallel.details[table], serial.details[table], check_exact=True)
        assert parallel.details[table][[*EXPORT_METRICS, *SITE_METRICS]].dtypes.eq(np.dtype("float64")).all()
    scored = parallel.details["evaluated"]
    pv_only = scored.loc[scored["Battery_kWh"] == 0.0]
    assert not pv_only.empty
    assert pv_only["Projected_Battery_Export_Year1_kWh"].eq(0.0).all()
    assert pv_only["Projected_Battery_Export_Revenue_Year1"].eq(0.0).all()
    assert pv_only["Projected_PV_Export_Year1_kWh"].gt(0.0).any()
    assert scored["Projected_Battery_Export_Revenue_Year1"].gt(0.0).any()
    assert parallel.details["provenance"]["tariff"]["storage_export_prices"] == {"peak": 0.30}


def test_search_records_its_resolved_bounds_and_scores_emissions(tariff_case):
    pytest.importorskip("pymoo")
    weather, load, config = tariff_case
    config = {
        **config,
        "optimization": {"pop_size": 4, "seed": 42},
        "emissions": {"average_grid_carbon_intensity_gco2_kwh": 150.0},
    }
    result = optimization.optimize_system_multi_objective(weather, load, config, n_gen=1)
    provenance = result.details["provenance"]
    assert provenance["run_settings"] == {"pop_size": 4, "n_gen": 1, "n_offsprings": None, "seed": 42}
    assert provenance["constraints"]["min_tilt_deg"] == 10.0
    assert provenance["constraints"]["max_modules"] == 60
    # [emissions] reaches the search, not only the fixed-design evaluator.
    assert result.details["pareto"]["Projected_CO2_Avoided_Total_kg"].gt(0).all()


AC_STUDY = {
    "battery": {"temperature": 20.0, "coupling": "ac", "inverter_kw_per_kwh": 0.5, "inverter_efficiency": 0.95},
    "costs": {"battery_inverter_cost_per_kw": 120.0},
}


def test_an_ac_search_exports_each_candidates_battery_inverter_and_its_settings(tariff_case):
    pytest.importorskip("pymoo")
    weather, load, config = tariff_case
    config = {**config, **AC_STUDY, "optimization": {"pop_size": 4, "seed": 42}}
    result = optimization.optimize_system_multi_objective(weather, load, config, n_gen=1)
    pareto = result.details["pareto"]
    battery = pareto["Battery_kWh"].to_numpy()
    rating = pareto["Battery_Inverter_AC_Rating_kW"].to_numpy()
    # The rating follows each candidate's nominal capacity; no battery, no inverter.
    np.testing.assert_allclose(rating, np.where(battery * 1000.0 > 1.0, 0.5 * battery, 0.0), rtol=1e-12)
    np.testing.assert_allclose(pareto["Projected_Battery_Inverter_Cost"], 120.0 * rating, rtol=1e-12)
    treatment = result.details["provenance"]["battery_replacement_treatment"]
    assert treatment["coupling"] == "ac"
    assert treatment["battery_inverter"] == {
        "inverter_ac_rating_kw": None,
        "inverter_kw_per_kwh": 0.5,
        "rating_basis": "per kWh of each candidate's nominal capacity",
        "inverter_efficiency": 0.95,
        "inverter_lifetime_years": None,
        "cost_per_kw": 120.0,
        "rating_column": "Battery_Inverter_AC_Rating_kW",
    }


def test_a_fixed_ac_design_records_its_settings_and_prices_no_inverter_below_one_wh(tariff_case):
    weather, load, config = tariff_case
    config = {**config, **AC_STUDY}
    design = optimization.evaluate_projected_design(
        weather, load, config, n_modules=4, battery_kwh=4.0, tilt=30.0, azimuth=180.0
    )
    assert design.metrics["Battery_Inverter_AC_Rating_kW"] == 2.0
    assert design.provenance["battery_replacement_treatment"]["battery_inverter"]["inverter_efficiency"] == 0.95
    for tiny in (0.0005, 0.001):
        small = optimization.evaluate_projected_design(
            weather, load, config, n_modules=4, battery_kwh=tiny, tilt=30.0, azimuth=180.0
        )
        assert small.metrics["Battery_Inverter_AC_Rating_kW"] == 0.0
        assert small.metrics["Projected_Battery_Inverter_Cost"] == 0.0
    dc = evaluate(tariff_case, battery_kwh=4.0)
    assert "battery_inverter" not in dc.provenance["battery_replacement_treatment"]


@pytest.mark.parametrize(
    ("battery", "expected"),
    [
        (
            {},
            {"degradation_engine": "native", "calendar_model": "naumann_lam_field_calibrated_v2", "blast_model": None},
        ),
        (
            {"calendar_model": "naumann_lam_field_calibrated_v1"},
            {"degradation_engine": "native", "calendar_model": "naumann_lam_field_calibrated_v1", "blast_model": None},
        ),
    ],
)
def test_a_projected_design_records_its_battery_ageing_model(tariff_case, battery, expected):
    weather, load, config = tariff_case
    config = {**config, "battery": {**(config.get("battery") or {}), **battery}}
    design = optimization.evaluate_projected_design(
        weather, load, config, n_modules=4, battery_kwh=4.0, tilt=30.0, azimuth=180.0
    )
    assert design.provenance["battery_degradation_model"] == expected


@pytest.mark.parametrize(
    ("battery", "expected"),
    [
        ({}, {"power_limit_c_rate": 0.5, "max_charge_power_w": None, "max_discharge_power_w": None}),
        (
            {"power_limit_c_rate": "inf"},
            {"power_limit_c_rate": "inf", "max_charge_power_w": None, "max_discharge_power_w": None},
        ),
        (
            {"max_discharge_power_w": 2000.0},
            {"power_limit_c_rate": None, "max_charge_power_w": None, "max_discharge_power_w": 2000.0},
        ),
    ],
)
def test_a_projected_design_records_its_battery_power_limit(tariff_case, battery, expected):
    weather, load, config = tariff_case
    config = {**config, "battery": {**(config.get("battery") or {}), **battery}}
    design = optimization.evaluate_projected_design(
        weather, load, config, n_modules=4, battery_kwh=4.0, tilt=30.0, azimuth=180.0
    )
    assert design.provenance["battery_power_limit"] == expected


@pytest.mark.parametrize(
    ("freq", "backend", "coupling", "economic"),
    [("h", "numba", "dc", True), ("h", "numba", "ac", False), ("15min", "numba", "dc", False)],
)
def test_the_daily_planner_reproduces_through_app(monkeypatch, open_meteo_weather, freq, backend, coupling, economic):
    # Fewer crossings, so the economic decision runs fewer projections.
    end_of_life = 0.95 if economic else 0.99
    fixed, result, artifacts = _evaluate_with_app(
        monkeypatch,
        open_meteo_weather,
        freq,
        backend,
        PLANNER,
        coupling,
        n_modules=2,
        economic=economic,
        battery_eol=end_of_life,
    )
    pd.testing.assert_frame_equal(
        artifacts.yearly_df[fixed.yearly.columns], fixed.yearly, check_exact=False, rtol=1e-12, atol=1e-10
    )
    assert fixed.yearly["Grid_AC_To_Battery_kWh"].min() > 0.0, "the design must grid-charge"
    assert result["npv_savings"] == pytest.approx(fixed.metrics["Projected_NPV"], abs=0.0051, rel=0)
    # What one run did; a study records only what its designs share.
    own = {"instruction_hash", "initial_stored_energy", "final_stored_energy"}
    record = result["provenance"]["smart_charging"]
    assert {key: value for key, value in record.items() if key not in own} == fixed.provenance["smart_charging"]


@pytest.mark.parametrize(
    ("change", "arguments", "message"),
    [
        ({"smart_charging": {**PLANNER, "forecast": "perfect"}}, {}, "only smart_charging.forecast = 'persistence'"),
        ({"battery": {"degradation_engine": "blast", "blast_model": "nmc111_gr_sanyo_2ah"}}, {}, "with battery.degr"),
        ({}, {"weather_by_year": 2}, "weather_by_year is not supported"),
    ],
)
def test_the_daily_planner_refuses_what_it_cannot_run(synthetic_weather, change, arguments, message):
    config, load = _planner_study(change)
    years = {name: [synthetic_weather] * count for name, count in arguments.items()}
    with pytest.raises(ValueError, match=message):
        optimization.evaluate_projected_design(
            synthetic_weather, load, config, n_modules=8, battery_kwh=5.0, tilt=30.0, azimuth=180.0, **years
        )


def _planner_study(change=None):
    config = {
        "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "Europe/Lisbon"},
        "constraints": {"budget": 100000.0, "max_area_m2": 100.0, "max_battery_kwh": 5.0},
        "simulation": {"resolution": "h", "years_projection": 2},
        "tariff": deepcopy(TARIFF),
        "smart_charging": PLANNER,
        **(change or {}),
    }
    return config, load_profile("demandlib_h0", 3500, start_date="2023-01-01", timezone="Europe/Lisbon")


@pytest.mark.parametrize("n_procs", [1, 2])
def test_a_list_plans_each_design_for_itself(synthetic_weather, tmp_path, n_procs):
    config, load = _planner_study()
    designs = pd.DataFrame(
        {
            "Modules": [8, 4, 8, 8],
            "Battery_kWh": [5.0, 2.5, 0.0, 0.001],
            "Tilt": 30.0,
            "Azimuth": 180.0,
            "Layout": "single",
        }
    )
    scored = optimization.evaluate_design_list(synthetic_weather, load, config, designs, n_procs=n_procs)
    table = scored.details["evaluated"].sort_values("Battery_kWh")["Projected_NPV"].tolist()
    alone = []
    # Dispatch treats a battery of 1 Wh as absent.
    for n, kwh in ((8, 0.0), (8, 0.001), (4, 2.5), (8, 5.0)):
        own = config if kwh else {**config, "smart_charging": None}
        design = optimization.evaluate_projected_design(
            synthetic_weather, load, own, n_modules=n, battery_kwh=kwh, tilt=30.0, azimuth=180.0
        )
        alone.append(design.metrics["Projected_NPV"])
    assert table == alone
    with pytest.raises(ValueError, match="restart_file cannot save a study with smart_charging"):
        optimization.evaluate_design_list(
            synthetic_weather, load, config, designs, restart_file=tmp_path / "list.db", n_procs=n_procs
        )

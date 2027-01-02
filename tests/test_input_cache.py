"""Reusing prepared inputs across sweep runs (#181).

``INPUT_INDEPENDENT_KEYS`` lists the config keys the input stage never reads.
Each is pinned here by changing it and comparing the prepared weather, PV,
load and battery temperature, so a key cannot join the list, or stay on it,
unless it truly leaves the inputs unchanged.
"""

import csv
import pickle

import pandas as pd
import pytest

from breos import App, _sun_cache, cli
from breos.app_config import APP_CONFIG_FIELDS
from breos.app_inputs import (
    INPUT_INDEPENDENT_KEYS,
    _input_cache_key,
    load_weather_for_simulation,
    prepare_simulation_inputs,
    prepare_simulation_inputs_cached,
    reuse_prepared_inputs,
)
from breos.economics import default_amount_cost_keys
from breos.weather import WEATHER_METADATA_KEY, read_weather_csv
from tests.offline_app import FIXED_TARGET, offline_weather
from tests.test_vehicle_config import VEHICLE
from tools.generate_app_golden import _fake_fetch

BASE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 4000,
    "start_date": "2025-01-01",
    "projection_years": 3,
    "battery_replacement_cost": 1800.0,
    "cost_preset": "residential_pt",
    "emissions_country": "PT",
    "battery_kwh": 5,
    "resolution": "h",
}
TOU = {
    "schedule": "pt_mainland_2026_daily_bi",
    "currency": "EUR",
    "import_prices": {"peak": 0.28, "off_peak": 0.11},
    "export_prices": {"all": 0.05},
}

# One change per input-independent key, with the companions some need. The
# companions are input-independent keys too.
CHANGES = {
    "vehicle": {"vehicle": VEHICLE},
    "export": {
        "tariff": TOU,
        "vehicle": {
            **VEHICLE,
            "mode": "v2g",
            "charge_periods": ["off_peak"],
            "export_periods": ["peak"],
            "v2g_cost": 0,
        },
        "export": {"prices": {"peak": 0.2}},
    },
    "battery_kwh": {"battery_kwh": 10},
    "battery_min_soc": {"battery_min_soc": 0.2},
    "battery_max_soc": {"battery_max_soc": 0.8},
    "battery_max_charge_power_w": {"battery_max_charge_power_w": 2000.0},
    "battery_max_discharge_power_w": {"battery_max_discharge_power_w": 2000.0},
    "battery_power_limit_c_rate": {"battery_power_limit_c_rate": 0.5},
    "battery_eol_percentage": {"battery_eol_percentage": 0.8},
    "battery_lifetime_years": {"battery_lifetime_years": 1},
    "battery_enable_replacement": {"battery_enable_replacement": False},
    "battery_allow_terminal_replacement": {"battery_allow_terminal_replacement": False},
    "battery_replacement_min_remaining_years": {"battery_replacement_min_remaining_years": 2.0},
    "battery_skipped_replacement_action": {"battery_skipped_replacement_action": "retire"},
    "battery_replacement_decision": {"battery_replacement_decision": "economic"},
    "battery_replacement_delay_to": {"battery_replacement_decision": "economic", "battery_replacement_delay_to": 0.3},
    "battery_initial_soh": {"battery_initial_soh": 0.8},
    "battery_replacement_soh": {"battery_replacement_soh": 0.8},
    "battery_history": {"battery_initial_soh": 0.8, "battery_history": {"temperature": 30.0}},
    "battery_rte": {"battery_rte": 0.9},
    "enable_resistance_fade": {"enable_resistance_fade": True},
    "inverter_efficiency": {"inverter_efficiency": 0.97},
    "inverter_loading_ratio": {"inverter_loading_ratio": 1.1},
    "inverter_ac_rating_kw": {"inverter_ac_rating_kw": 3.0},
    "inverter_lifetime_years": {"inverter_lifetime_years": 1},
    "calendar_model": {"calendar_model": "naumann"},
    "cycle_model": {"cycle_model": "naumann_linear"},
    "degradation_engine": {"degradation_engine": "blast", "blast_model": "nmc_gr_50ah_b1"},
    "blast_model": {"degradation_engine": "blast", "blast_model": "lfp_gr_250ah_prismatic"},
    "projection_years": {"projection_years": 5},
    "cost_preset": {"cost_preset": "residential_es"},
    "costs": {"costs": {"storage_cost_per_kwh": 300.0}},
    "currency": {
        "currency": "USD",
        "cost_preset": None,
        "costs": dict.fromkeys(default_amount_cost_keys(tariff=False, battery=True), 1.0),
    },
    "inflation_rate": {"inflation_rate": 0.03},
    "sell_price_inflation": {"sell_price_inflation": 0.01},
    "import_price_escalation": {"import_price_escalation": 0.04},
    "om_escalation": {"om_escalation": 0.04},
    "support": {"support": [{"share": 0.3}]},
    "loan": {"loan": {"share": 0.5, "rate": 0.04, "years": 2}},
    "export_tax": {"export_tax": {"rate": 0.2}},
    "replacement_cost_learning": {"replacement_cost_learning": 0.03},
    "discount_rate": {"discount_rate": 0.05},
    "tariff": {"tariff": TOU},
    "tariff_change": {"tariff": TOU, "tariff_change": [{"from_year": 2, "tariff": TOU}]},
    "tariff_option": {"tariff_option": [{"name": "a", **TOU}]},
    "reference_tariff": {
        "reference_tariff": {
            "currency": "EUR",
            "import_prices": {"all": 0.30},
            "fixed_charge_per_day": 0.40,
            "annual_network_credit": {
                "amount_per_year": 100.0,
                "network_fixed_per_year": 40.0,
                "network_import_prices": {"all": 0.09},
            },
        }
    },
    "smart_charging": {"tariff": TOU, "smart_charging": FIXED_TARGET},
    "emissions_country": {"emissions_country": "ES"},
    "export_emissions_factor_gco2_kwh": {"export_emissions_factor_gco2_kwh": 100.0},
}


def _prepared(config):
    # Each run computes the sun afresh: the pickles below compare bytes, and
    # pandas fills private caches on the objects a computation touches.
    _sun_cache.clear()
    with offline_weather():
        app = App(config)
        return prepare_simulation_inputs(app._resolved.cfg, app._resolved, app._runtime_dependencies())


@pytest.fixture(scope="module")
def base_inputs():
    return pickle.dumps(_prepared(BASE))


def test_every_input_independent_key_is_a_registry_key_with_a_pinning_change():
    assert INPUT_INDEPENDENT_KEYS <= set(APP_CONFIG_FIELDS)
    assert set(CHANGES) == INPUT_INDEPENDENT_KEYS


@pytest.mark.parametrize("key", sorted(CHANGES))
def test_an_input_independent_key_leaves_the_prepared_inputs_unchanged(key, base_inputs):
    changed = {**BASE, **CHANGES[key]}
    assert _input_cache_key(App(changed)._resolved.cfg) == _input_cache_key(App(BASE)._resolved.cfg)
    # Pickled, the frames compare values, index, dtypes and attrs at once.
    assert pickle.dumps(_prepared(changed)) == base_inputs


SWEEP_CONFIG = """
location = "porto"
annual_consumption_kwh = 4000
start_date = "2025-01-01"
projection_years = 2
cost_preset = "residential_pt"
emissions_country = "PT"
battery_kwh = 5.0

[smart_charging]
mode = "fixed_target"
target_usable_fraction = 0.5
charge_periods = ["off_peak"]
discharge_periods = ["peak"]
grid_charge_efficiency = 0.95

[tariff]
schedule = "pt_mainland_2026_daily_bi"
currency = "EUR"
import_prices = { peak = 0.2310, off_peak = 0.1210 }
export_prices = { all = 0.0500 }
fixed_charge_per_day = 0.30

# n_modules varies fastest, so the grid order alternates PV designs.
[sweep]
battery_kwh = [5.0, 10.0]
"tariff.import_prices.off_peak" = [0.10, 0.14]
"smart_charging.target_usable_fraction" = [0.5, 0.9]
n_modules = [8, 10]
"""


def test_a_sweep_writes_the_same_csv_bytes_with_and_without_the_cache(monkeypatch, tmp_path):
    import contextlib

    monkeypatch.setattr("breos.app.fetch_tmy_weather_data", _fake_fetch)
    monkeypatch.setattr("breos.app.load_weather", lambda **_kwargs: None)
    calls = []

    def counting(*args):
        calls.append(args[0]["n_modules"])
        return prepare_simulation_inputs(*args)

    monkeypatch.setattr("breos.app_inputs.prepare_simulation_inputs", counting)
    config_path = tmp_path / "sweep.toml"
    config_path.write_text(SWEEP_CONFIG, encoding="utf-8")

    cached = tmp_path / "cached.csv"
    assert cli.main(["sweep", "--config", str(config_path), "--output", str(cached)]) == 0
    # The runs are grouped by PV design, so each is prepared once.
    assert calls == [8, 10]

    calls.clear()
    monkeypatch.setattr(cli, "reuse_prepared_inputs", contextlib.nullcontext)
    fresh = tmp_path / "fresh.csv"
    assert cli.main(["sweep", "--config", str(config_path), "--output", str(fresh)]) == 0
    assert len(calls) == 16

    assert cached.read_bytes() == fresh.read_bytes()
    rows = list(csv.DictReader(fresh.open(encoding="utf-8")))
    assert len(rows) == 16
    # The CSV keeps the grid order, not the run order.
    assert [row["run"] for row in rows] == [str(n) for n in range(1, 17)]
    assert [row["param_n_modules"] for row in rows[:4]] == ["8", "10", "8", "10"]
    # The runs differ, so the equality is not between identical rows.
    assert len({row["grid_import_cost_year1_prices"] for row in rows}) > 8


# In order: each change to BASE, and whether its run must load weather again. A run that must
# differs from the one before in a single setting of the weather.
WEATHER_RUNS = [
    ({}, True),
    ({"n_modules": 10}, False),
    ({"tilt": 20, "azimuth": 90}, False),
    ({"pv_loss_overrides": {"soiling": 4.0}}, False),
    ({"annual_consumption_kwh": 5000}, False),
    ({"location": "lisbon"}, True),
    ({}, True),
    ({"solar_position": "interval-start"}, True),
    ({}, True),
    ({"resolution": "15min"}, True),
    ({"resolution": "15min", "irradiance_resampling": "quadrature"}, True),
    ({}, True),
    ({"start_date": "2026-01-01"}, True),
    ({}, True),
    ({"horizon_profile": [[90.0, 20.0], [180.0, 5.0], [270.0, 15.0]]}, True),
    ({}, True),
    ({"period": {"start": "2025-03-01", "end": "2025-04-01"}, "projection_years": 1}, True),
    ({"period": {"start": "2025-03-01", "end": "2025-05-01"}, "projection_years": 1}, True),
]


def test_runs_that_differ_in_the_pv_system_share_their_weather(monkeypatch):
    loads = []

    def counting(*args, **kwargs):
        loads.append(args)
        return load_weather_for_simulation(*args, **kwargs)

    monkeypatch.setattr("breos.app_inputs.load_weather_for_simulation", counting)
    runs = []
    with reuse_prepared_inputs(), offline_weather():
        for changes, loaded in WEATHER_RUNS:
            app = App({**BASE, **changes})
            before = len(loads)
            inputs = prepare_simulation_inputs_cached(app._resolved.cfg, app._resolved, app._runtime_dependencies())
            assert (len(loads) > before) is loaded, changes
            runs.append(inputs)
            # Nothing a run does to its weather reaches the next.
            inputs = prepare_simulation_inputs(app._resolved.cfg, app._resolved, app._runtime_dependencies())
            inputs.weather.iloc[:] = 0.0
            inputs.weather.attrs.clear()
    for inputs, (changes, _) in zip(runs, WEATHER_RUNS, strict=True):
        fresh = _prepared({**BASE, **changes})
        for name in ("weather", "load_data"):
            pd.testing.assert_frame_equal(getattr(inputs, name), getattr(fresh, name), check_exact=True)
        pd.testing.assert_series_equal(inputs.dc_system_base, fresh.dc_system_base, check_exact=True)
        assert inputs.weather.attrs == fresh.weather.attrs
    assert runs[0].dc_system_base.sum() != runs[1].dc_system_base.sum()


def test_a_weather_file_that_changes_is_read_again(tmp_path, synthetic_weather):
    path = tmp_path / "weather.csv"
    totals = []
    with reuse_prepared_inputs():
        for n_modules, scale in ((8, 1.0), (10, 1.0), (12, 0.5)):
            synthetic_weather.assign(ghi=synthetic_weather["ghi"] * scale).to_csv(path)
            app = App({**BASE, "weather_file": str(path), "n_modules": n_modules})
            inputs = prepare_simulation_inputs_cached(app._resolved.cfg, app._resolved, app._runtime_dependencies())
            totals.append(inputs.weather["ghi"].sum())
    assert totals[0] == totals[1] == pytest.approx(2 * totals[2])


def test_a_participant_and_an_asset_share_weather_but_another_loader_does_not():
    from dataclasses import replace

    def prepare(deps, n_modules):
        app = App({**BASE, "n_modules": n_modules})
        return prepare_simulation_inputs_cached(app._resolved.cfg, app._resolved, deps).weather

    fetched = []

    def fetch(scale):
        def fake(**kwargs):
            fetched.append(scale)
            frame, metadata = _fake_fetch(**kwargs)
            return frame * scale, metadata

        return fake

    with reuse_prepared_inputs(), offline_weather():
        deps = replace(App(BASE)._runtime_dependencies(), fetch_tmy_weather_data=fetch(1.0))
        household = prepare(deps, 8)
        # As run_community gives its assets.
        asset = prepare(replace(deps, load_profile=lambda **kwargs: deps.load_profile(**kwargs)), 10)
        other = prepare(replace(deps, fetch_tmy_weather_data=fetch(0.5)), 12)
    assert fetched == [1.0, 0.5]
    pd.testing.assert_frame_equal(household, asset, check_exact=True)
    assert other["ghi"].sum() == pytest.approx(household["ghi"].sum() / 2)


def test_weather_is_fetched_again_for_another_download_folder_and_needs_no_home(monkeypatch, tmp_path):
    from pathlib import Path

    fetched = []

    def fetch(**kwargs):
        fetched.append(1)
        return _fake_fetch(**kwargs)

    def no_home():
        raise RuntimeError("Could not determine home directory.")

    def prepare():
        app = App(BASE)
        return prepare_simulation_inputs(app._resolved.cfg, app._resolved, app._runtime_dependencies())

    monkeypatch.setattr("breos.app.fetch_tmy_weather_data", fetch)
    monkeypatch.setattr("breos.app.load_weather", lambda **_kwargs: None)
    with reuse_prepared_inputs():
        for folder, count in ((tmp_path / "a", 1), (tmp_path / "a", 1), (tmp_path / "b", 2), ("off", 3)):
            monkeypatch.setenv("BREOS_CACHE_DIR", str(folder))
            prepare()
            assert len(fetched) == count
        monkeypatch.delenv("BREOS_CACHE_DIR")
        for name in ("XDG_CACHE_HOME", "LOCALAPPDATA"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(Path, "home", no_home)
        prepare()


def test_every_design_gives_the_warnings_of_its_weather(tmp_path, synthetic_weather, monkeypatch):
    path = tmp_path / "far.csv"
    synthetic_weather.to_csv(path)

    def read(name):
        weather = read_weather_csv(name)
        weather.attrs[WEATHER_METADATA_KEY] = {"latitude": 0.0, "longitude": 0.0}
        return weather

    monkeypatch.setattr("breos.app_inputs.read_weather_csv", read)
    with reuse_prepared_inputs():
        for n_modules in (8, 10, 12):
            app = App({**BASE, "weather_file": str(path), "n_modules": n_modules})
            with pytest.warns(UserWarning, match="km from the configured"):
                prepare_simulation_inputs_cached(app._resolved.cfg, app._resolved, app._runtime_dependencies())


def test_a_renamed_link_to_the_same_weather_is_read_again(tmp_path, synthetic_weather, monkeypatch):
    (tmp_path / "weather").mkdir()
    target = tmp_path / "data.csv"
    synthetic_weather.to_csv(target)
    monkeypatch.chdir(tmp_path)
    names = ["porto_tmy_2025_first.csv", "porto_tmy_2025_second.csv"]
    found = []
    with reuse_prepared_inputs():
        for n_modules, name in zip((8, 10), names, strict=True):
            for other in (tmp_path / "weather").iterdir():
                other.unlink()
            try:
                (tmp_path / "weather" / name).symlink_to(target)
            except OSError:
                pytest.skip("this system makes no links")
            app = App({**BASE, "n_modules": n_modules})
            inputs = prepare_simulation_inputs_cached(app._resolved.cfg, app._resolved, app._runtime_dependencies())
            found.append(repr(inputs.weather.attrs))
    assert all(name in record for name, record in zip(names, found, strict=True))

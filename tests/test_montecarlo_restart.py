"""A Monte Carlo study continued or extended from its restart file gives the result of a new study."""

import json
import sqlite3
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from breos import cli, montecarlo, projection
from breos._restart_file import RestartFile
from breos.montecarlo import MonteCarloSettings, run_montecarlo
from breos.pv_modules import MODULES
from breos.weather import WEATHER_METADATA_KEY

BASE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 3500,
    "battery_kwh": 5.0,
    "cost_preset": "residential_pt",
}
# Swaps, some of them skipped by the minimum remaining life.
NATIVE = {**BASE, "battery_eol_percentage": 0.98, "battery_replacement_min_remaining_years": 2.0}
# Charges from the grid, sells from storage and has a site limit.
TARIFF = {
    **BASE,
    "battery_replacement_min_remaining_years": 1.0,
    "tariff": {
        "schedule": "pt_mainland_2026_daily_bi",
        "currency": "EUR",
        "import_prices": {"peak": 0.28, "off_peak": 0.11},
        "export_prices": {"all": 0.05},
    },
    "smart_charging": {
        "mode": "fixed_target",
        "target_usable_fraction": 0.5,
        "charge_periods": ["off_peak"],
        "discharge_periods": ["peak"],
        "export_periods": ["peak"],
        "grid_charge_efficiency": 0.95,
    },
    "export": {"prices": {"all": 0.15}, "site_export_limit_kva": 1.0},
}
# Starts used and is replaced by a used battery within the shorter study.
USED = {
    **BASE,
    "calendar_model": "naumann_lam_field_calibrated_v2",
    "battery_replacement_min_remaining_years": 1.0,
    "battery_initial_soh": 0.71,
    "battery_replacement_soh": 0.8,
    "battery_replacement_cost": 900.0,
    "battery_history": {"cycles_per_day": 0.5},
}
PV_ONLY = {**BASE, "battery_kwh": 0.0, "battery_replacement_min_remaining_years": 1.0}
VEHICLE = {
    "mode": "v1g",
    "battery_kwh": 40,
    "departure_soc": 0.8,
    "charger_ac_rating_kw": 7.4,
    "charger_efficiency": 0.94,
    "battery_cost_per_kwh": 120,
    "schedule": {
        "weekday": {"arrive": "18:30", "depart": "07:45", "trip_kwh": 9},
        "weekend": {"arrive": "14:00", "depart": "10:00", "trip_kwh": 12},
    },
}


@pytest.fixture
def study(tmp_path, write_multiyear_weather):
    """Run a study of 3 runs over ``years``; ``file`` and ``old`` name its restart file and the shorter study's."""
    weather = tmp_path / "weather_file.csv"
    write_multiyear_weather(weather, years=(2020, 2021, 2022))

    def run(config, years, file=None, old=None, **settings):
        settings = {"n_runs": 3, "seed": 5, "target_year": 2026, "collect_yearly": True, **settings}
        return run_montecarlo(
            config,
            MonteCarloSettings(weather_file=str(weather), years_per_run=years, **settings),
            restart_file=file and tmp_path / file,
            extend_from=old and tmp_path / old,
        )

    return run


def _records(path):
    """Each run in the file, packed: every bit of its yearly values, states and draws."""
    with sqlite3.connect(path) as connection:
        return dict(connection.execute("SELECT name, content FROM records"))


def _assert_same(result, new):
    pd.testing.assert_frame_equal(result.runs, new.runs, check_exact=True)
    pd.testing.assert_frame_equal(result.yearly, new.yearly, check_exact=True)
    np.testing.assert_equal(result.summary, new.summary)
    assert result.yield_exceedance == new.yield_exceedance


@pytest.mark.parametrize(
    ("config", "n_procs", "restart_years", "settings"),
    [
        (NATIVE, 1, (2, 4), {"model_uncertainty_pct": 5.0}),
        (TARIFF, 2, (3, 5), {"load_distribution": "uniform"}),
        (NATIVE, 2, (2, 4), {"load_level_uncertainty": 0.1, "import_price_growth_uncertainty": 0.01}),
        (PV_ONLY, 1, (3, 5), {}),
        (USED, 1, (3, 5), {}),
    ],
    ids=["native", "tariff-two-workers", "lasting-draws", "no-battery", "used"],
)
def test_a_study_continued_and_extended_from_its_file_is_a_new_one(
    study, tmp_path, monkeypatch, config, n_procs, restart_years, settings
):
    monkeypatch.setattr(montecarlo, "_BATCH_RUNS_PER_WORKER", 1)
    write = RestartFile.write

    def interrupted(file, packed):
        if file.names():
            raise KeyboardInterrupt
        write(file, packed)

    def stop(*args):
        with monkeypatch.context() as patch:
            patch.setattr(RestartFile, "write", interrupted)
            with pytest.raises(KeyboardInterrupt):
                study(*args, n_procs=n_procs, **settings)

    starts, project_years = [], projection.project_years

    def recorded(*args, restart_from=None, **kwargs):
        starts.append(restart_from and restart_from[1])
        return project_years(*args, restart_from=restart_from, **kwargs)

    monkeypatch.setattr(projection, "project_years", recorded)
    new_3, new_5 = study(config, 3, "new3.db", **settings), study(config, 5, "new5.db", **settings)
    _assert_same(study(config, 5, **settings), new_5)
    assert "restart" not in study(config, 1, **settings).provenance
    if config is USED:
        record = new_3.provenance
        assert (record["battery_initial_soh_pct"], record["battery_replacement"]["soh_pct"]) == (71.0, 80.01)
        assert record["battery_history"]["years"] > record["battery_replacement"]["years"] > 0.0
    else:
        assert not {"battery_initial_soh_pct", "battery_history", "battery_replacement"} & set(new_3.provenance)

    # One batch is saved: a run for each worker.
    (tmp_path / "3.db").touch()  # As a study that stopped while it made the file.
    stop(config, 3, "3.db")
    assert len(_records(tmp_path / "3.db")) == n_procs
    # From the interrupted study: its missing runs are simulated in full.
    starts.clear()
    early = study(config, 5, "early.db", "3.db", **settings)
    _assert_same(early, new_5)
    assert starts == [restart_years[0]] * n_procs + [None] * (3 - n_procs)
    assert early.provenance["restart"] == {"from_restart_file": 0, "from_earlier_study": n_procs}
    continued = study(config, 3, "3.db", n_procs=n_procs, **settings)
    _assert_same(continued, new_3)
    assert continued.provenance["restart"] == {"from_restart_file": n_procs, "from_earlier_study": 0}

    stop(config, 5, "5.db", "3.db")
    starts.clear()
    _assert_same(study(config, 5, "5.db", "3.db", **settings), new_5)
    assert starts == [restart_years[1]] * n_procs + [restart_years[0]] * (3 - n_procs)
    # The saved states and draws too, so either file can be extended again.
    assert _records(tmp_path / "3.db") == _records(tmp_path / "new3.db")
    for name in ("5.db", "early.db"):
        assert _records(tmp_path / name) == _records(tmp_path / "new5.db")


@pytest.mark.parametrize(
    ("config", "rule"),
    [
        (NATIVE, {"battery_eol_percentage": 0.97, "battery_replacement_min_remaining_years": 0.0}),
        (TARIFF, {"battery_eol_percentage": 0.98}),
        (TARIFF, {"battery_lifetime_years": 1}),
        ({**TARIFF, "battery_lifetime_years": 1}, {"battery_lifetime_years": "never"}),
    ],
    ids=["looser", "tariff-stricter", "an-age-limit", "no-age-limit"],
)
def test_a_saved_study_takes_another_end_of_life_rule(study, tmp_path, config, rule):
    old = study(config, 3, "old.db")
    for years in (3, 4):
        new = study({**config, **rule}, years, f"new{years}.db")
        changed = study({**config, **rule}, years, f"rule{years}.db", "old.db", n_procs=2)
        _assert_same(changed, new)
        assert _records(tmp_path / f"rule{years}.db") == _records(tmp_path / f"new{years}.db")
        assert changed.provenance["restart"]["from_earlier_study"] == 3
        assert not new.runs["total_replacements"].equals(old.runs["total_replacements"])


def test_a_study_without_a_seed_keeps_what_its_runs_drew(study):
    settings = {
        "seed": None,
        "model_uncertainty_pct": 5.0,
        "load_level_uncertainty": 0.1,
        "import_price_growth_uncertainty": 0.01,
    }
    short = study(NATIVE, 2, "2.db", **settings)
    _assert_same(study(NATIVE, 2, "2.db", **settings), short)
    # Twice from the same file: the new years are drawn from the saved state.
    long = study(NATIVE, 4, "4.db", "2.db", **settings)
    _assert_same(study(NATIVE, 4, "again.db", "2.db", **settings), long)
    for drawn in ("pv_model_factor", "load_level", "import_price_growth"):
        assert long.runs[drawn].equals(short.runs[drawn]) and long.runs[drawn].nunique() == len(long.runs)
    drawn = ["run", "Year", "Weather_Year", "Load_Scale"]
    kept = long.yearly.loc[long.yearly["Year"] <= 2, drawn].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, short.yearly[drawn], check_exact=True)
    assert long.yearly["Load_Scale"].nunique() == len(long.yearly)


def test_another_study_or_input_is_refused(study, tmp_path, monkeypatch):
    files = {name: tmp_path / f"{name}.csv" for name in ("weather_file", "load_profile", "battery_temperature")}
    hours = pd.date_range("2026-01-01", periods=8760, freq="h", tz="UTC")
    temperatures = pd.DataFrame({"temperature": 20.0 + hours.hour / 10}, index=hours)
    temperatures.to_csv(files["battery_temperature"], index_label="date")
    load = pd.DataFrame({"kWh": 0.3 + 0.1 * (hours.hour > 17)}, index=hours.tz_localize(None))
    load.to_csv(files["load_profile"], index_label="date")
    name, module = next(iter(MODULES.items()))
    config = {
        **BASE,
        "battery_temperature": str(files["battery_temperature"]),
        "load_profile": "custom",
        "load_profile_file": str(files["load_profile"]),
        "load_profile_unit": "kWh",
        "pv_module": name,
    }
    first = study(config, 1, "1.db")
    saved = _records(tmp_path / "1.db")

    def refused(message, config=config, years=1, file="1.db", old=None, **settings):
        with pytest.raises(ValueError, match=message):
            study(config, years, file, old, **settings)

    refused("montecarlo.seed was 5 and is now 6", seed=6)
    refused("montecarlo.n_runs was 3 and is now 4", n_runs=4)
    refused("montecarlo.years_per_run was 1 and is now 2", years=2)
    refused("battery_kwh was 5.0 and is now 6.0", {**config, "battery_kwh": 6.0})
    refused("has a horizon of 1 year", file="new.db", old="1.db")
    # The same number, but single precision rounds each draw in another way.
    refused("montecarlo.load_uncertainty was 0.1 and is now .float32 1.e-01", load_uncertainty=np.float32(0.1))
    refused("montecarlo.seed was 5 and is now 6", years=2, file="new.db", old="1.db", seed=6)
    refused("extend_from also needs restart_file", years=2, file=None, old="1.db")
    refused("extend_from also needs restart_file", years=2, old="1.db")
    refused("a restart file cannot save", {**config, "battery_replacement_decision": "economic"}, file="new.db")
    refused("a restart file cannot save", {**BASE, "vehicle": VEHICLE}, file="new.db")

    # The weather's metadata say when the sun is where.
    sidecar = tmp_path / "weather_file.csv.metadata.json"
    assert sidecar.exists()
    text = sidecar.read_text()
    sidecar.write_text(text.rstrip() + "\n\n")
    refused("the input 'weather_file' has other content")
    sidecar.write_text(text)
    for changed, path in files.items():
        text = path.read_text()
        path.write_text(text.rstrip("\n") + "1\n")
        refused(f"the input '{changed}' has other content")
        path.write_text(text)
    # A file that changes after BREOS read it is not saved under its new digest.
    build = montecarlo.build_battery_temperature_series
    with monkeypatch.context() as patch:

        def then_the_file_changes(*args, **kwargs):
            series = build(*args, **kwargs)
            files["battery_temperature"].write_text(temperature_text + "\n")
            return series

        temperature_text = files["battery_temperature"].read_text()
        patch.setattr(montecarlo, "build_battery_temperature_series", then_the_file_changes)
        refused("changed while BREOS read it", file="new.db")
        # Nor kept in a year cache, which reads the file once for each weather year.
        files["battery_temperature"].write_text(temperature_text)
        settings = MonteCarloSettings(weather_file=str(files["weather_file"]), n_runs=3, target_year=2026)
        with pytest.raises(ValueError, match="changed while BREOS read it; build the year cache again"):
            montecarlo.build_year_cache(config, settings)
        files["battery_temperature"].write_text(temperature_text)
    # Another module registered under the same name.
    with monkeypatch.context() as patch:
        patch.setitem(MODULES, name, replace(module, Mpp=module.Mpp * 1.01))
        refused("pv_module_values.0.Mpp was")

    assert _records(tmp_path / "1.db") == saved and not (tmp_path / "new.db").exists()
    # What changes no number may change.
    again = study(config, 1, "1.db", n_procs=2, collect_yearly=False)
    assert again.yearly is None and again.provenance["restart"]["from_restart_file"] == 3
    pd.testing.assert_frame_equal(again.runs, first.runs, check_exact=True)


def test_the_command_continues_and_extends_a_study(study, tmp_path, capsys):
    config, files = tmp_path / "study.toml", {name: str(tmp_path / name) for name in ("1.db", "2.db", "out.csv")}
    config.write_text(
        'location = "porto"\nn_modules = 8\nannual_consumption_kwh = 3500\ncost_preset = "residential_pt"\n'
        f'[montecarlo]\nweather_file = "{tmp_path / "weather_file.csv"}"\nn_runs = 3\nseed = 5\n'
    )

    def command(years, *options):
        arguments = ["--config", str(config), "--years", str(years), "--output", files["out.csv"], *options]
        code = cli.main(["montecarlo", *arguments])
        output = capsys.readouterr()
        return output.err if code else output.out

    command(2)
    new = (tmp_path / "out.csv").read_bytes()
    assert f"Runs: 3, of which 0 continued from {files['1.db']}\n" in command(1, "--restart-file", files["1.db"])
    longer = ("--restart-file", files["2.db"], "--extend-from", files["1.db"])
    started = f"Runs: 3, of which 0 continued from {files['2.db']} and 3 extended from {files['1.db']}\n"
    assert started in command(2, *longer)
    assert (tmp_path / "out.csv").read_bytes() == new
    assert json.loads(command(2, *longer, "--json"))["restart"] == {"from_restart_file": 3, "from_earlier_study": 0}
    assert "conflicts with an input" in command(3, "--restart-file", files["2.db"], "--extend-from", files["2.db"])
    assert "conflicts with an input" in command(2, "--restart-file", files["out.csv"])
    assert "--extend-from also needs --restart-file" in command(2, "--extend-from", files["1.db"])


def test_what_a_library_computed_from_the_weather_is_no_other_input(study, monkeypatch):
    config = {**PV_ONLY, "resolution": "15min"}
    first = study(config, 1, "1.db", n_runs=1)
    resample = montecarlo.resample_hourly_weather

    def another_version(*args, **kwargs):
        weather = resample(*args, **kwargs)
        weather.attrs[WEATHER_METADATA_KEY]["irradiance_closure"] = "another last digit"
        return weather

    monkeypatch.setattr(montecarlo, "resample_hourly_weather", another_version)
    again = study(config, 1, "1.db", n_runs=1)
    assert again.provenance["runtime_weather"]["metadata"]["irradiance_closure"] == "another last digit"
    assert again.provenance["restart"]["from_restart_file"] == 1
    pd.testing.assert_frame_equal(again.runs, first.runs, check_exact=True)

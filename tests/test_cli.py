"""Tests for the BREOS command line interface."""

import csv
import json
import logging
import os
import re
import subprocess
import sys
import tomllib
import weakref
from pathlib import Path

import pytest

from breos import cli
from breos._run_summary import _price_source
from breos._version import package_version
from breos.app import _revalued_config
from breos.app_config import APP_CONFIG_FIELDS
from breos.result_schema import RESULT_SCHEMA_VERSION

EXAMPLE_CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs" / "examples").glob("*.toml"))
# The summary line a shipped example must print, where one is pinned.
EXAMPLE_SUMMARY_LINES = {"recommended-pv.toml": "PV: 8 modules, 4.400 kWp"}


class FakeApp:
    seen_config = None
    simulated = False

    def __init__(self, config):
        self.config = config
        FakeApp.seen_config = config

    def simulate(self):
        FakeApp.simulated = True

    def result(self):
        return {
            "grid_independence_pct": 42.0,
            "config": self.config,
        }


def test_run_from_flags_outputs_json(monkeypatch, capsys):
    monkeypatch.setattr(cli, "App", FakeApp)

    exit_code = cli.main(
        [
            "run",
            "--location",
            "porto",
            "--n-modules",
            "10",
            "--annual-consumption-kwh",
            "4000",
        ]
    )

    assert exit_code == 0
    assert FakeApp.simulated is True

    output = json.loads(capsys.readouterr().out)
    assert output["grid_independence_pct"] == 42.0


def test_run_warns_and_ignores_unused_runner_sections(tmp_path, capsys):
    config_path = tmp_path / "runner-sections.toml"
    config_path.write_text(
        'location = "porto"\n'
        "n_modules = 10\n"
        "annual_consumption_kwh = 4000\n"
        "battery_kwh = 5.0\n"
        'degradation_engine = "blast"\n'
        'blast_model = "lfp_gr_250ah_prismatic"\n'
        "\n[montecarlo]\n"
        'weather_file = "unused.csv"\n'
        "n_runs = 1\n"
        "\n[sweep]\n"
        "battery_kwh = [5.0]\n",
        encoding="utf-8",
    )

    with pytest.warns(UserWarning, match=r"breos run does not use \[montecarlo\], \[sweep\]"):
        assert cli.main(["run", "--config", str(config_path), "--dry-run"]) == 0
    assert '"degradation_engine": "blast"' in capsys.readouterr().out


class _BackendChosen(Exception):
    pass


def _record_montecarlo_backend(monkeypatch):
    """Stop run_montecarlo where it resolves the backend, and record it."""
    import breos.montecarlo as montecarlo

    observed = {}

    def fake_backend_provenance(execution_backend, *, pv_only=False, requested=None):
        observed["execution_backend"] = execution_backend
        observed["requested"] = requested
        raise _BackendChosen

    monkeypatch.setattr(montecarlo, "backend_provenance", fake_backend_provenance)
    return observed


def _montecarlo_config(tmp_path, *, top_level=None, section=None):
    weather_file = tmp_path / "weather.csv"
    weather_file.write_text("weather", encoding="utf-8")
    lines = ['location = "porto"', "n_modules = 10", "annual_consumption_kwh = 4000"]
    if top_level is not None:
        lines.append(f'execution_backend = "{top_level}"')
    lines += ["", "[montecarlo]", f'weather_file = "{weather_file}"']
    if section is not None:
        lines.append(f'execution_backend = "{section}"')
    config_path = tmp_path / "montecarlo.toml"
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config_path


@pytest.mark.parametrize(
    ("top_level", "section", "flag", "requested"),
    [
        (None, None, None, "auto"),
        ("numba", None, None, "numba"),
        ("numba", "python", None, "python"),
        ("python", None, "numba", "numba"),
        ("numba", "numba", "python", "python"),
        ("python", "auto", None, "auto"),
        ("python", None, "auto", "auto"),
    ],
)
def test_montecarlo_backend_precedence_matches_python_api(tmp_path, monkeypatch, top_level, section, flag, requested):
    # Flag, then [montecarlo], then the top-level key, then "auto"; the
    # Python API must pick the same backend for the same config.
    import tomllib

    from breos.execution import resolve_execution_backend
    from breos.montecarlo import MonteCarloSettings, run_montecarlo

    expected = resolve_execution_backend(requested)

    config_path = _montecarlo_config(tmp_path, top_level=top_level, section=section)
    observed = _record_montecarlo_backend(monkeypatch)
    argv = ["montecarlo", "--config", str(config_path), "--output", str(tmp_path / "runs.csv")]
    if flag is not None:
        argv += ["--execution-backend", flag]
    with pytest.raises(_BackendChosen):
        cli._montecarlo(cli.build_parser().parse_args(argv))
    assert observed.pop("execution_backend") == expected
    assert observed.pop("requested") == requested

    if flag is None:
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        settings = MonteCarloSettings(**config.pop("montecarlo"))
        with pytest.raises(_BackendChosen):
            run_montecarlo(config, settings)
        assert observed["execution_backend"] == expected
        assert observed["requested"] == requested


def test_montecarlo_reports_unknown_setting_before_weather_lookup(tmp_path, capsys):
    config_path = tmp_path / "montecarlo.toml"
    config_path.write_text('location = "porto"\n\n[montecarlo]\nweather_fille = "missing.csv"\n', encoding="utf-8")

    assert cli.main(["montecarlo", "--config", str(config_path)]) == 1
    assert "Unknown key 'montecarlo.weather_fille'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("n_runs = 2.7", "'montecarlo.n_runs' must be an integer"),
        ('collect_yearly = "no"', "'montecarlo.collect_yearly' must be true or false"),
        ('max_load_scale = "2"', "'montecarlo.max_load_scale' must be a finite number"),
        ("n_procs = 0", "'montecarlo.n_procs' must be >= 1"),
        ('load_distribution = "lognormal"', "'montecarlo.load_distribution' must be one of: normal, uniform"),
    ],
)
def test_montecarlo_refuses_a_bad_setting_instead_of_coercing_it(tmp_path, capsys, setting, message):
    # The CLI once read n_runs = 2.7 as 2 runs and collect_yearly = "no" as on.
    config_path = _montecarlo_config(tmp_path)
    config_path.write_text(config_path.read_text(encoding="utf-8") + setting + "\n", encoding="utf-8")

    assert cli.main(["montecarlo", "--config", str(config_path)]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("collision", ["default", "config", "yearly", "provenance", "outputs"])
def test_montecarlo_refuses_collisions_before_writing(tmp_path, monkeypatch, capsys, collision):
    monkeypatch.chdir(tmp_path)
    config = _montecarlo_config(tmp_path)
    weather = tmp_path / "monte_carlo_results.csv"
    weather.write_text("weather")
    alias = tmp_path / "alias.csv"
    alias.hardlink_to(weather)
    original = config.read_bytes()
    options = {
        "default": [],
        "config": ["--output", str(config)],
        "yearly": ["--output", "runs.csv", "--collect-yearly", "--yearly-output", str(alias)],
        "provenance": ["--output", "runs.csv", "--provenance-output", str(config)],
        "outputs": ["--output", "runs.csv", "--provenance-output", "./runs.csv"],
    }
    assert cli.main(["montecarlo", "--config", str(config), "--weather-file", str(weather), *options[collision]]) == 1
    assert "conflicts with" in capsys.readouterr().err
    assert config.read_bytes() == original
    assert weather.read_text() == "weather"
    assert not (tmp_path / "runs.csv").exists()


def test_montecarlo_plots_without_the_extra_fail_before_the_run(tmp_path, monkeypatch, capsys):
    import sys

    from breos import montecarlo

    monkeypatch.chdir(tmp_path)
    config = _montecarlo_config(tmp_path)
    weather = tmp_path / "weather.csv"
    weather.write_text("weather")
    monkeypatch.setitem(sys.modules, "breos.plotting", None)

    def never(*_args, **_kwargs):
        raise AssertionError("the study ran")

    monkeypatch.setattr(montecarlo, "run_montecarlo", never)
    assert cli.main(["montecarlo", "--config", str(config), "--weather-file", str(weather), "--plots"]) == 1
    assert "breos.plotting" in capsys.readouterr().err


def test_montecarlo_flags_beat_the_checked_table(tmp_path, monkeypatch):
    from breos import montecarlo

    config_path = _montecarlo_config(tmp_path)
    table = "n_runs = 3\nmin_load_scale = 1\nmax_load_scale = 2\ncollect_yearly = true\nseed = 5\n"
    config_path.write_text(config_path.read_text(encoding="utf-8") + table, encoding="utf-8")
    seen = {}

    def stop(config, settings, **_files):
        seen["settings"] = settings
        raise _BackendChosen

    monkeypatch.setattr(montecarlo, "run_montecarlo", stop)
    argv = ["montecarlo", "--config", str(config_path), "--runs", "7", "--output", str(tmp_path / "runs.csv")]
    with pytest.raises(_BackendChosen):
        cli._montecarlo(cli.build_parser().parse_args(argv))

    settings = seen["settings"]
    assert (settings.n_runs, settings.seed, settings.collect_yearly) == (7, 5, True)
    assert settings.min_load_scale == 1.0 and isinstance(settings.min_load_scale, float)
    assert settings.max_load_scale == 2.0 and isinstance(settings.max_load_scale, float)


@pytest.mark.parametrize("flag", ["--ac-coupled", "--dc-coupled"])
def test_removed_run_flags_are_refused(capsys, flag):
    # Battery coupling is chosen through --battery-coupling now.
    with pytest.raises(SystemExit):
        cli.main(["run", flag])
    assert f"unrecognized arguments: {flag}" in capsys.readouterr().err


def test_run_from_toml_config_with_cli_override(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "App", FakeApp)
    config_path = tmp_path / "experiment.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 8
annual_consumption_kwh = 3500
battery_kwh = 0
cost_preset = "residential_pt"
""".strip(),
        encoding="utf-8",
    )
    output_path = tmp_path / "result.json"

    exit_code = cli.main(
        [
            "run",
            "--config",
            str(config_path),
            "--battery-kwh",
            "5.0",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert FakeApp.seen_config["n_modules"] == 8
    assert FakeApp.seen_config["battery_kwh"] == 5.0
    assert json.loads(output_path.read_text(encoding="utf-8"))["grid_independence_pct"] == 42.0


def test_invalid_json_config_reports_filename(tmp_path, capsys):
    config_path = tmp_path / "broken_config.json"
    config_path.write_text('{"location": "porto",', encoding="utf-8")

    exit_code = cli.main(["run", "--config", str(config_path)])

    assert exit_code == 1
    stderr = capsys.readouterr().err
    assert "Invalid JSON in" in stderr
    assert "broken_config.json" in stderr


def test_list_locations_outputs_packaged_keys(capsys):
    exit_code = cli.main(["list", "locations"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "porto: Porto, Portugal" in output
    assert "Europe/Lisbon" in output


def test_list_modules_json_outputs_catalog(capsys):
    exit_code = cli.main(["list", "modules", "--json"])

    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert any(row["key"] == "Generic_400W" and row["power_w"] == 400 for row in output)
    bifacial = next(row for row in output if row["key"] == "Generic_600W_Bifacial")
    assert bifacial["bifaciality"] == 0.7


def test_list_modules_text_identifies_bifaciality(capsys):
    exit_code = cli.main(["list", "modules"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Generic_600W_Bifacial: 600 W" in output
    assert "bifaciality 70.0%" in output


def test_temperature_model_flags_expose_sapm_and_reject_unsourced_noct_metadata(capsys):
    sapm_exit = cli.main(
        [
            "run",
            "--location",
            "porto",
            "--n-modules",
            "10",
            "--annual-consumption-kwh",
            "4000",
            "--temperature-model",
            "sapm-close-mount-glass-glass",
            "--dry-run",
        ]
    )
    assert sapm_exit == 0

    noct_exit = cli.main(
        [
            "run",
            "--location",
            "porto",
            "--n-modules",
            "10",
            "--annual-consumption-kwh",
            "4000",
            "--temperature-model",
            "noct-sam",
            "--dry-run",
        ]
    )
    assert noct_exit == 1
    assert "NOCT metadata" in capsys.readouterr().err


def test_list_battery_models_exposes_scientific_metadata(capsys):
    exit_code = cli.main(["list", "battery-models", "--json"])

    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert len(output) == 14
    lfp = next(row for row in output if row["key"] == "lfp_gr_250ah_prismatic")
    assert lfp["chemistry"] == "LFP/graphite"
    assert lfp["cell_format"] == "prismatic"
    assert lfp["experimental_range"]["cycling_temperature_c"] == [10, 45]
    assert lfp["release_phase"] == "core"


def test_validate_config_summarizes_without_simulation(tmp_path, capsys):
    config_path = tmp_path / "quickstart.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000
battery_kwh = 5.0
cost_preset = "residential_pt"
emissions_country = "PT"
""".strip(),
        encoding="utf-8",
    )

    exit_code = cli.main(["validate-config", str(config_path)])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Config OK" in output
    assert "Location: porto (Europe/Lisbon)" in output
    assert "PV: 10 modules" in output
    assert "Inverter AC rating" in output


def test_example_configs_are_discovered():
    # A moved or renamed directory would otherwise turn the parametrised test
    # below into zero silent cases.
    assert len(EXAMPLE_CONFIGS) >= 10


@pytest.mark.parametrize("config_path", EXAMPLE_CONFIGS, ids=lambda path: path.name)
def test_shipped_example_configs_validate(config_path, capsys, caplog, recwarn):
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    if "community" in config:
        # Community examples belong to the Python facade, not App's CLI.
        # Their offline simulation/closure is covered in test_community.py.
        from breos import Community

        Community(config)
        assert capsys.readouterr().err == ""
        assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
        assert [str(warning.message) for warning in recwarn] == []
        return
    exit_code = cli.main(["validate-config", str(config_path)])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Config OK" in captured.out
    assert EXAMPLE_SUMMARY_LINES.get(config_path.name, "Config OK") in captured.out
    # An example resolves cleanly: no stderr output, logged warning or Python warning.
    assert captured.err == ""
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
    assert [str(warning.message) for warning in recwarn] == []


def test_validate_config_rejects_malformed_sweep(tmp_path, capsys):
    config_path = tmp_path / "invalid-sweep.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000

[sweep]
battery_kwh = []
""".strip()
    )

    exit_code = cli.main(["validate-config", str(config_path)])

    assert exit_code == 1
    assert "sweep.battery_kwh must be a non-empty array" in capsys.readouterr().err


def test_run_dry_run_outputs_resolved_config_without_simulating(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "App", FakeApp)
    FakeApp.simulated = False
    config_path = tmp_path / "quickstart.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000
battery_kwh = 5.0
pv_module = "Generic_600W_Bifacial"
bifacial_model = "infinite_sheds"
pvrow_height = 1.5
pvrow_pitch = 6.0
""".strip(),
        encoding="utf-8",
    )
    output_path = tmp_path / "resolved.json"

    exit_code = cli.main(
        ["run", "--config", str(config_path), "--iam-model", "physical", "--dry-run", "--output", str(output_path)]
    )

    assert exit_code == 0
    assert FakeApp.simulated is False
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["valid"] is True
    assert output["location"]["key"] == "porto"
    assert output["pv"]["n_modules"] == 10
    assert output["pv"]["iam_model"] == "physical"
    assert output["pv"]["bifacial_model"] == "infinite_sheds"
    assert output["pv"]["gcr"] == 0.35
    assert output["pv"]["pvrow_height"] == 1.5
    assert output["pv"]["pvrow_pitch"] == 6.0
    assert output["pv"]["losses"]["components_pct"]["shading"] == 3.0
    assert 14.0 < output["pv"]["losses"]["combined_pct"] < 15.0
    assert output["battery"]["degradation_engine"] == "native"
    assert output["battery"]["blast_model"] is None


def _fake_sweep_app(monkeypatch, result=lambda config: {}):
    """Replace App in the CLI with a fake that records each config, simulated or re-priced, and returns ``result(config)``."""
    seen_configs = []

    class SweepFakeApp:
        def __init__(self, config):
            self.config = config
            seen_configs.append(config)

        def simulate(self):
            return None

        def result(self):
            return result(self.config)

        def revalue(self, changes):
            config = _revalued_config(self.config, changes)
            seen_configs.append(config)
            return result(config)

    monkeypatch.setattr(cli, "App", SweepFakeApp)
    return seen_configs


def test_sweep_expands_grid_and_writes_combined_csv(monkeypatch, tmp_path, capsys):
    seen_configs = _fake_sweep_app(
        monkeypatch,
        lambda config: {
            "grid_independence_pct": 40.0 + config["n_modules"],
            "npv_savings": 1000.0 + config["battery_kwh"],
            "yearly": [{"year": 1}],
        },
    )
    config_path = tmp_path / "sweep.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 8
annual_consumption_kwh = 3500
battery_kwh = 0
cost_preset = "residential_pt"

[sweep]
n_modules = [8, 10]
battery_kwh = [0.0, 5.0]
""".strip(),
        encoding="utf-8",
    )
    output_path = tmp_path / "sweep.csv"

    exit_code = cli.main(["sweep", "--config", str(config_path), "--output", str(output_path), "--json"])

    assert exit_code == 0
    assert len(seen_configs) == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["runs"] == 4
    rows = list(csv.DictReader(output_path.open(encoding="utf-8")))
    assert len(rows) == 4
    assert rows[0]["param_n_modules"] == "8"
    assert rows[-1]["param_battery_kwh"] == "5.0"
    assert "yearly" not in rows[0]
    assert rows[0]["grid_independence_pct"] == "48.0"


@pytest.mark.usefixtures("_patch_weather")
def test_sweep_csv_carries_the_year1_money_components(tmp_path, capsys):
    config_path = tmp_path / "money-sweep.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 8
annual_consumption_kwh = 3500
projection_years = 1

[sweep]
battery_kwh = [0.0, 5.0]
""".strip(),
        encoding="utf-8",
    )
    output_path = tmp_path / "money-sweep.csv"

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(output_path)]) == 0

    rows = list(csv.DictReader(output_path.open(encoding="utf-8")))
    assert len(rows) == 2
    for row in rows:
        assert row["result_schema_version"] == RESULT_SCHEMA_VERSION
        for key in (
            "grid_import_cost_year1_prices",
            "grid_export_revenue_year1_prices",
            "fixed_charge_year1_prices",
            "no_system_import_cost_year1_prices",
        ):
            assert float(row[key]) >= 0.0
        assert float(row["no_system_import_cost_year1_prices"]) > float(row["grid_import_cost_year1_prices"])


_SWEEP_BASE = """
location = "porto"
n_modules = 8
annual_consumption_kwh = 3500
projection_years = 3
cost_preset = "residential_pt"
"""
_STORAGE_EXPORT = """
[tariff]
schedule = "pt_mainland_2026_daily_bi"
currency = "EUR"
import_prices = { peak = 0.28, off_peak = 0.11 }
export_prices = { all = 0.05 }

[smart_charging]
mode = "fixed_target"
target_usable_fraction = 0.5
charge_periods = ["off_peak"]
discharge_periods = ["peak"]
export_periods = ["peak"]
grid_charge_efficiency = 0.95

[export]
prices = { all = 0.05 }
"""


@pytest.mark.usefixtures("_patch_weather")
@pytest.mark.parametrize(
    ("extra", "grid", "simulated"),
    [
        pytest.param(
            "",
            'discount_rate = [0.03, 0.07]\nbattery_kwh = [5.0, 10.0]\n"costs.storage_cost_per_kwh" = [300.0, 500.0]',
            [5.0, 10.0],
            id="one simulation per battery size",
        ),
        # The replacement cost is also in the prepared-input key; its price
        # group still runs together, so it is simulated once per size.
        pytest.param(
            "",
            "battery_replacement_cost = [300.0, 600.0]\nbattery_kwh = [5.0, 10.0]",
            [5.0, 10.0],
            id="price key in the input key",
        ),
        # Equal as numbers, but the residual value keeps the sign of zero.
        pytest.param(
            'battery_kwh = 5.0\n\n[terminal_value]\nbasis = "battery_health_fraction"\n',
            '"costs.storage_cost_per_kwh" = [0.0, -0.0]',
            [5.0],
            id="signed zero",
        ),
        # A battery too small to dispatch has no smart-charging instructions.
        pytest.param(
            "battery_kwh = 0.001\n" + _STORAGE_EXPORT,
            "discount_rate = [0.03, 0.07]",
            [0.001],
            id="storage export without a dispatchable battery",
        ),
        pytest.param(
            "battery_kwh = 5.0\n\n[loan]\nshare = 0.5\nyears = 3\n",
            '"loan.rate" = [0.02, 0.05]\nsupport = [[], [{ amount = 500.0 }]]',
            [5.0],
            id="support and loan",
        ),
        pytest.param("battery_kwh = 5.0", "support = [[], [{ amount = 500.0 }]]", [5.0], id="support in one run only"),
    ],
)
def test_sweep_reprices_money_keys_and_writes_the_csv_of_one_simulation_per_run(
    monkeypatch, tmp_path, extra, grid, simulated
):
    simulations = []

    class CountingApp(cli.App):
        def simulate(self):
            simulations.append(self._config["battery_kwh"])
            return super().simulate()

    monkeypatch.setattr(cli, "App", CountingApp)
    config_path = tmp_path / "price-sweep.toml"
    # Top-level keys go before the first table.
    head, _, tables = extra.partition("\n\n")
    config_path.write_text(f"{_SWEEP_BASE}{head}\n\n{tables}\n[sweep]\n{grid}\n", encoding="utf-8")

    grouped = tmp_path / "grouped.csv"
    assert cli.main(["sweep", "--config", str(config_path), "--output", str(grouped)]) == 0
    assert simulations == simulated

    runs = len(list(csv.DictReader(grouped.open(encoding="utf-8"))))
    simulations.clear()
    monkeypatch.setattr(cli, "_SWEEP_PRICE_KEYS", frozenset())
    each = tmp_path / "each.csv"
    assert cli.main(["sweep", "--config", str(config_path), "--output", str(each)]) == 0
    assert len(simulations) == runs
    assert grouped.read_bytes() == each.read_bytes()


@pytest.mark.usefixtures("_patch_weather")
def test_sweep_run_that_cannot_be_repriced_prepares_inputs_in_its_own_place(monkeypatch, tmp_path):
    from breos import app_inputs

    prepared = []
    prepare = app_inputs.prepare_simulation_inputs

    def counting_prepare(cfg, resolved, deps):
        prepared.append(cfg["battery_kwh"])
        return prepare(cfg, resolved, deps)

    monkeypatch.setattr(app_inputs, "prepare_simulation_inputs", counting_prepare)
    config_path = tmp_path / "fallback-sweep.toml"
    # An empty table does not remove the basis the first table set, so revalue()
    # cannot reach the second terminal_value, and those runs simulate.
    config_path.write_text(
        f'{_SWEEP_BASE}\n[sweep]\nterminal_value = [{{ basis = "battery_health_fraction" }}, {{}}]\n'
        "battery_kwh = [5.0, 10.0]\n",
        encoding="utf-8",
    )

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(tmp_path / "grouped.csv")]) == 0
    grouped = list(prepared)
    prepared.clear()
    monkeypatch.setattr(cli, "_SWEEP_PRICE_KEYS", frozenset())
    assert cli.main(["sweep", "--config", str(config_path), "--output", str(tmp_path / "each.csv")]) == 0
    assert grouped == prepared == [5.0, 5.0]
    assert (tmp_path / "grouped.csv").read_bytes() == (tmp_path / "each.csv").read_bytes()


def test_sweep_holds_one_finished_app_at_a_time(monkeypatch, tmp_path):
    finished = weakref.WeakSet()

    class SweepFakeApp:
        def __init__(self, config):
            self.config = config

        def simulate(self):
            assert not finished, "the previous group's App is still held"
            finished.add(self)

        def result(self):
            return {}

        def revalue(self, changes):
            return {}

    monkeypatch.setattr(cli, "App", SweepFakeApp)
    config_path = tmp_path / "held-sweep.toml"
    config_path.write_text(
        'location = "porto"\nn_modules = 8\nannual_consumption_kwh = 3500\n\n'
        "[sweep]\nbattery_kwh = [5.0, 10.0]\ndiscount_rate = [0.03, 0.07]\n"
    )

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(tmp_path / "out.csv")]) == 0


def test_sweep_simulates_each_run_of_an_economic_replacement_decision(monkeypatch, tmp_path):
    simulated = []

    class SweepFakeApp:
        def __init__(self, config):
            self.config = config

        def simulate(self):
            simulated.append(self.config["discount_rate"])

        def result(self):
            return {}

        def revalue(self, changes):
            raise AssertionError("an economic replacement decision must not be re-priced")

    monkeypatch.setattr(cli, "App", SweepFakeApp)
    config_path = tmp_path / "economic-sweep.toml"
    config_path.write_text(
        'location = "porto"\nn_modules = 8\nannual_consumption_kwh = 3500\nbattery_kwh = 5.0\n'
        'battery_replacement_decision = "economic"\n\n[sweep]\ndiscount_rate = [0.03, 0.07]\n'
    )

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(tmp_path / "out.csv")]) == 0
    # The prices decide its replacements, so each run simulates.
    assert simulated == [0.03, 0.07]


def test_sweep_applies_dotted_cost_keys_without_mutating_base_config(monkeypatch, tmp_path, capsys):
    seen_configs = _fake_sweep_app(
        monkeypatch, lambda config: {"npv_savings": config["costs"]["electricity_cost"] * 1000}
    )
    config_path = tmp_path / "cost-sweep.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 8
annual_consumption_kwh = 3500
cost_preset = "residential_pt"

[costs]
storage_cost_per_kwh = 420.0

[sweep]
"costs.electricity_cost" = [0.20, 0.30]
""".strip(),
        encoding="utf-8",
    )
    output_path = tmp_path / "cost-sweep.csv"

    exit_code = cli.main(["sweep", "--config", str(config_path), "--output", str(output_path), "--json"])

    assert exit_code == 0
    assert [config["costs"] for config in seen_configs] == [
        {"storage_cost_per_kwh": 420.0, "electricity_cost": 0.20},
        {"storage_cost_per_kwh": 420.0, "electricity_cost": 0.30},
    ]
    rows = list(csv.DictReader(output_path.open(encoding="utf-8")))
    assert [row["param_costs.electricity_cost"] for row in rows] == ["0.2", "0.3"]
    assert [row["npv_savings"] for row in rows] == ["200.0", "300.0"]


def test_sweep_accepts_unquoted_toml_dotted_cost_key(monkeypatch, tmp_path, capsys):
    seen_configs = _fake_sweep_app(monkeypatch)
    config_path = tmp_path / "nested-cost-sweep.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 8
annual_consumption_kwh = 3500

[sweep]
costs.electricity_cost = [0.20, 0.30]
""".strip(),
        encoding="utf-8",
    )

    exit_code = cli.main(["sweep", "--config", str(config_path), "--output", str(tmp_path / "out.csv")])

    assert exit_code == 0
    assert [config["costs"]["electricity_cost"] for config in seen_configs] == [0.20, 0.30]
    assert "Sweep: 2 runs" in capsys.readouterr().out


SMART_CHARGING_SWEEP_BASE = """
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000
battery_kwh = 5.0

[tariff]
schedule = "pt_mainland_2026_daily_bi"
currency = "EUR"
import_prices = { peak = 0.2310, off_peak = 0.1210 }
export_prices = { all = 0.0500 }

[smart_charging]
mode = "fixed_target"
target_usable_fraction = 0.50
charge_periods = ["off_peak"]
discharge_periods = ["peak"]
grid_charge_efficiency = 0.95
"""


def test_sweep_applies_dotted_tariff_and_smart_charging_keys(monkeypatch, tmp_path):
    seen_configs = _fake_sweep_app(monkeypatch)
    config_path = tmp_path / "tariff-sweep.toml"
    config_path.write_text(
        SMART_CHARGING_SWEEP_BASE
        + """
[sweep]
"tariff.import_prices.off_peak" = [0.10, 0.12]
"smart_charging.target_usable_fraction" = [0.5, 0.8]
""",
        encoding="utf-8",
    )
    output_path = tmp_path / "tariff-sweep.csv"

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(output_path)]) == 0

    assert [(c["tariff"]["import_prices"], c["smart_charging"]["target_usable_fraction"]) for c in seen_configs] == [
        ({"peak": 0.2310, "off_peak": 0.10}, 0.5),
        ({"peak": 0.2310, "off_peak": 0.10}, 0.8),
        ({"peak": 0.2310, "off_peak": 0.12}, 0.5),
        ({"peak": 0.2310, "off_peak": 0.12}, 0.8),
    ]
    rows = list(csv.DictReader(output_path.open(encoding="utf-8")))
    assert [row["param_tariff.import_prices.off_peak"] for row in rows] == ["0.1", "0.1", "0.12", "0.12"]


SEASONAL_SWEEP_BASE = """
location = "porto"
n_modules = 8
annual_consumption_kwh = 4000
battery_kwh = 5.0

[tariff]
currency = "EUR"
export_prices = { all = 0.05 }

[tariff.import_prices]
winter = { low = 0.20, standard = 0.30, high = 0.45 }
summer = { standard = 0.28 }

[tariff.custom_schedule]
identifier = "illustrative_two_season"
version = "1"
timezone = "Europe/Lisbon"
cycle = "custom"
periods = ["low", "standard", "high"]
seasons = { winter = [1, 2, 3, 10, 11, 12], summer = [4, 5, 6, 7, 8, 9] }

[[tariff.custom_schedule.rules]]
days = "all"
season = "winter"
intervals = { low = [["00:00", "06:00"]], standard = [["06:00", "17:00"], ["21:00", "24:00"]], high = [["17:00", "21:00"]] }

[[tariff.custom_schedule.rules]]
days = "all"
season = "summer"
intervals = { standard = [["00:00", "24:00"]] }
"""


def test_sweep_addresses_a_season_price_two_levels_down(monkeypatch, tmp_path):
    config_path = tmp_path / "seasonal-sweep.toml"
    config_path.write_text(
        SEASONAL_SWEEP_BASE + '\n[sweep]\n"tariff.import_prices.winter.high" = [0.40, 0.50]\n', encoding="utf-8"
    )
    assert cli.main(["validate-config", str(config_path)]) == 0

    seen_configs = _fake_sweep_app(monkeypatch)
    output_path = tmp_path / "seasonal-sweep.csv"
    assert cli.main(["sweep", "--config", str(config_path), "--output", str(output_path)]) == 0
    assert [c["tariff"]["import_prices"] for c in seen_configs] == [
        {"winter": {"low": 0.20, "standard": 0.30, "high": 0.40}, "summer": {"standard": 0.28}},
        {"winter": {"low": 0.20, "standard": 0.30, "high": 0.50}, "summer": {"standard": 0.28}},
    ]
    rows = list(csv.DictReader(output_path.open(encoding="utf-8")))
    assert [row["param_tariff.import_prices.winter.high"] for row in rows] == ["0.4", "0.5"]


def test_sweep_resolves_a_season_price_that_the_season_never_uses(tmp_path, capsys):
    config_path = tmp_path / "seasonal-sweep.toml"
    config_path.write_text(
        SEASONAL_SWEEP_BASE + '\n[sweep]\n"tariff.import_prices.summer.high" = [0.40]\n', encoding="utf-8"
    )
    assert cli.main(["validate-config", str(config_path)]) == 1
    assert "'tariff.import_prices.summer' prices high, which season 'summer' never uses" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("key", "message"),
    [
        (
            "tariff.shedule",
            r"Unknown sweep key 'tariff\.shedule'\. Available: tariff\.annual_network_credit, tariff\.boundary_policy",
        ),
        ("smart_charging.target", r"Available: smart_charging\.charge_periods"),
        ("tariff.schedule.peak", r"'tariff\.schedule' is not a table of named entries"),
        (
            "tariff.import_prices.winter.peak.low",
            r"'tariff\.import_prices' takes at most 2 more levels, as in 'tariff\.import_prices\.winter' or "
            r"'tariff\.import_prices\.winter\.peak'",
        ),
        ("tariff.export_prices.all.x.y", r"as in 'tariff\.export_prices\.all'"),
        (
            "costs",
            r"Unknown sweep key 'costs'\. Available: costs\.battery_inverter_cost_fixed, costs\.battery_inverter_cost_per_kw",
        ),
        ("battery_indoor_model.setpoint", r"Available: battery_indoor_model\.ceiling_c"),
        ("costs.electricty_cost", r"Unknown sweep key 'costs\.electricty_cost'.*costs\.electricity_cost"),
        ("batery_kwh", r"Unknown sweep key 'batery_kwh' \(did you mean 'battery_kwh'\?\)\.$"),
        ("zzz_qqq", r"Unknown sweep key 'zzz_qqq'\. Every key is listed at https://"),
        (
            "location.foo",
            r"Unknown sweep key 'location\.foo'.*Dotted keys are supported only under 'ac_cable', "
            r"'battery_history', 'battery_indoor_model', 'costs', 'dual_axis_layout', 'electrical_environment', 'export', "
            r"'loan', 'period', "
            r"'reference_tariff', "
            r"'smart_charging', 'tariff'",
        ),
    ],
)
def test_sweep_rejects_dotted_keys_the_registry_does_not_have(tmp_path, capsys, key, message):
    config_path = tmp_path / "bad-key-sweep.toml"
    config_path.write_text(SMART_CHARGING_SWEEP_BASE + f'\n[sweep]\n"{key}" = [1.0]\n', encoding="utf-8")

    assert cli.main(["validate-config", str(config_path)]) == 1
    assert re.search(message, capsys.readouterr().err)


@pytest.mark.parametrize(
    "output",
    ["sweep.toml", "weather.csv", "weather.csv.metadata.json", "load.csv", "house.csv", "car.csv", "trips.csv"],
)
def test_sweep_never_writes_over_a_file_it_reads(monkeypatch, tmp_path, capsys, output):
    seen_configs = _fake_sweep_app(monkeypatch, lambda config: {"npv_savings": 1.0})
    monkeypatch.chdir(tmp_path)
    for name in ("weather.csv", "load.csv", "house.csv", "car.csv", "trips.csv"):
        (tmp_path / name).write_text("user data", encoding="utf-8")
    (tmp_path / "sweep.toml").write_text(
        """
location = "porto"
start_date = "2026-01-01"
n_modules = 8
annual_consumption_kwh = 3500
load_profile = "custom"
load_profile_file = "load.csv"
load_profile_unit = "kWh"
battery_kwh = 5.0
battery_temperature = "house.csv"

[vehicle]
mode = "v1g"
battery_kwh = 40
departure_soc = 0.8
charger_ac_rating_kw = 7.4
charger_efficiency = 0.94
battery_cost_per_kwh = 120
battery_temperature = "car.csv"
schedule = { file = "trips.csv" }

[sweep]
weather_file = ["weather.csv"]
""".strip(),
        encoding="utf-8",
    )
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    assert cli.main(["sweep", "--config", "sweep.toml", "--output", output]) == 1
    assert "conflicts with an input" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before and not seen_configs


def test_a_sweep_knows_the_weather_and_load_files_that_the_config_does_not_name(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    saved = tmp_path / "weather" / "porto_tmy_2005_2023_pvgis-sarah3.csv"
    saved.parent.mkdir()
    for path in (saved, saved.with_name("lisbon_tmy_2014_nsrdb.csv"), tmp_path / "lead1.csv"):
        path.write_text("user data", encoding="utf-8")
    config = {
        "location": "porto",
        "n_modules": 8,
        "annual_consumption_kwh": 3500,
        "battery_kwh": 5.0,
        "start_date": "2026-01-01",
        "tariff": {
            "schedule": "pt_mainland_2026_daily_bi",
            "currency": "EUR",
            "import_prices": {"peak": 0.3, "off_peak": 0.1},
            "export_prices": {"all": 0.05},
        },
        "smart_charging": {
            "mode": "daily_persistence",
            "charge_periods": ["off_peak"],
            "discharge_periods": ["peak"],
            "grid_charge_efficiency": 0.95,
            "forecast": "weather",
            "forecast_horizon_days": 1,
            "forecast_weather_files": ["lead1.csv"],
        },
    }
    files = {path.name for path in cli._run_input_files(cli.resolve_app_config(config))}
    assert {saved.name, f"{saved.name}.metadata.json", "lead1.csv", "h0SLP_demandlib_1000kwh_hourly.csv"} <= files
    assert "lisbon_tmy_2014_nsrdb.csv" not in files


INPUT_FILES_CONFIG = """
location = "porto"
start_date = "2026-01-01"
n_modules = 8
annual_consumption_kwh = 3500
load_profile = "custom"
load_profile_file = "load.csv"
load_profile_unit = "kWh"
battery_kwh = 5.0
battery_temperature = "house.csv"

[vehicle]
mode = "v1g"
battery_kwh = 40
departure_soc = 0.8
charger_ac_rating_kw = 7.4
charger_efficiency = 0.94
battery_cost_per_kwh = 120
battery_temperature = "car.csv"
schedule = { file = "trips.csv" }
"""


@pytest.mark.parametrize("command", ["run", "run --dry-run", "montecarlo"])
@pytest.mark.parametrize("output", ["config.toml", "weather.csv", "load.csv", "house.csv", "car.csv", "trips.csv"])
def test_run_and_montecarlo_refuse_an_input_file_as_output_before_simulating(
    monkeypatch, tmp_path, capsys, command, output
):
    from breos import montecarlo

    def never(*_args, **_kwargs):
        raise AssertionError("a simulation ran")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.App, "simulate", never)
    monkeypatch.setattr(montecarlo, "run_montecarlo", never)
    for name in ("weather.csv", "load.csv", "house.csv", "car.csv", "trips.csv"):
        (tmp_path / name).write_text("user data", encoding="utf-8")
    weather = '\n[montecarlo]\nweather_file = "weather.csv"\n' if command == "montecarlo" else ""
    top = "" if command == "montecarlo" else 'weather_file = "weather.csv"\n'
    (tmp_path / "config.toml").write_text(top + INPUT_FILES_CONFIG + weather, encoding="utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    assert cli.main([*command.split(), "--config", "config.toml", "--output", output]) == 1
    assert "conflicts with an input" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_sweep_resolves_every_grid_point_before_the_first_run(monkeypatch, tmp_path, capsys):
    simulated = []
    monkeypatch.setattr(cli.App, "simulate", lambda self: simulated.append(self))
    config_path = tmp_path / "bad-point-sweep.toml"
    # The second value names a period the schedule does not have.
    config_path.write_text(
        SMART_CHARGING_SWEEP_BASE + '\n[sweep]\n"smart_charging.charge_periods" = [["off_peak"], ["night"]]\n',
        encoding="utf-8",
    )

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(tmp_path / "out.csv")]) == 1
    assert "'smart_charging.charge_periods' has period(s) night" in capsys.readouterr().err
    assert simulated == []
    assert not (tmp_path / "out.csv").exists()

    # validate-config checks every grid point too, not only the base config.
    assert cli.main(["validate-config", str(config_path)]) == 1
    assert "'smart_charging.charge_periods' has period(s) night" in capsys.readouterr().err


def test_sweep_builds_each_app_only_when_it_runs(monkeypatch, tmp_path):
    events = []

    class SweepFakeApp:
        def __init__(self, config):
            events.append(("build", config["n_modules"]))
            self.n_modules = config["n_modules"]

        def simulate(self):
            events.append(("run", self.n_modules))

        def result(self):
            return {}

    monkeypatch.setattr(cli, "App", SweepFakeApp)
    config_path = tmp_path / "order-sweep.toml"
    config_path.write_text('location = "porto"\nannual_consumption_kwh = 3500\n\n[sweep]\nn_modules = [8, 10]\n')

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(tmp_path / "out.csv")]) == 0
    # A finished run's App, and its result, is not held until the sweep ends.
    assert events == [("build", 8), ("run", 8), ("build", 10), ("run", 10)]


def test_validate_config_accepts_a_sweep_that_supplies_a_required_key(tmp_path, capsys):
    # The sweep never runs the base, so the base may leave out a key every
    # grid point supplies.
    config_path = tmp_path / "grid-modules.toml"
    config_path.write_text(
        """
location = "porto"
annual_consumption_kwh = 4000

[sweep]
n_modules = [8, 10]
""".strip()
    )

    assert cli.main(["validate-config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "Sweep: 2 points, each valid; the lines below describe the first" in out
    assert "PV: 8 modules" in out

    assert cli.main(["validate-config", "--json", str(config_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sweep"] == {"points": 2, "summary_of": "the first point"}
    assert payload["pv"]["n_modules"] == 8


def test_sweep_json_keeps_an_unbounded_c_rate_as_text(monkeypatch, tmp_path, capsys):
    seen_configs = _fake_sweep_app(monkeypatch)
    config_path = tmp_path / "c-rate-sweep.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 8
annual_consumption_kwh = 3500
battery_kwh = 5

[sweep]
battery_power_limit_c_rate = [0.5, inf]
""".strip(),
        encoding="utf-8",
    )
    output_path = tmp_path / "c-rate-sweep.csv"

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(output_path), "--json"]) == 0

    assert [config["battery_power_limit_c_rate"] for config in seen_configs] == [0.5, float("inf")]
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert [row["param_battery_power_limit_c_rate"] for row in rows] == [0.5, "inf"]


def test_sweep_writes_toml_dates_as_iso_text(monkeypatch, tmp_path, capsys):
    seen_configs = _fake_sweep_app(monkeypatch)
    config_path = tmp_path / "dates.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 8
annual_consumption_kwh = 3500
battery_kwh = 0

[sweep]
start_date = [2025-01-01, 2026-01-01]

[[sweep.tariff]]
schedule = "pt_mainland_2026_daily_bi"
study_date = 2026-07-01
currency = "EUR"
import_prices = { all = 0.1950 }
export_prices = { all = 0.0500 }
""".strip(),
        encoding="utf-8",
    )
    output_path = tmp_path / "dates.csv"

    assert cli.main(["sweep", "--config", str(config_path), "--output", str(output_path), "--json"]) == 0

    # The runs keep the TOML dates; only the reports turn them into text.
    assert seen_configs[0]["tariff"]["study_date"].isoformat() == "2026-07-01"
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert [row["param_start_date"] for row in rows] == ["2025-01-01", "2026-01-01"]
    assert rows[0]["param_tariff"]["study_date"] == "2026-07-01"
    with output_path.open(encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert json.loads(written[1]["param_tariff"])["study_date"] == "2026-07-01"
    assert written[1]["param_start_date"] == "2026-01-01"


def test_a_sweep_row_that_cannot_be_written_leaves_no_csv(tmp_path):
    output = tmp_path / "sweep.csv"
    with pytest.raises(TypeError, match="not JSON serializable"):
        cli._write_sweep_csv([{"run": 1}, {"run": 2, "param_x": {"value": object()}}], output)
    assert not output.exists()


def test_a_flag_is_its_key_with_hyphens_unless_the_field_spells_its_own():
    for key, field in APP_CONFIG_FIELDS.items():
        flag = "--" + key.replace("_", "-")
        own = {"model_perez": ("--perez-model",), "transposition_model": (flag, "--sky-model")}
        assert field.cli_flags == (own.get(key, (flag,)) if field.cli_help else ())


def test_one_command_prints_a_repeated_breos_warning_once():
    from breos import cli

    shown: set[str] = set()

    def text(message, filename=cli.__file__):
        return cli._format_breos_warning(lambda *args: "default", shown, message, UserWarning, filename, 1)

    assert [text("first"), text("first"), text("second")] == ["breos: warning: first\n", "", "breos: warning: second\n"]
    assert [text("first", "/elsewhere.py") for _ in range(2)] == ["default", "default"]


def test_version_is_answered_without_loading_the_simulator():
    code = (
        "import sys; sys.argv = ['breos', '--version']; from breos.__main__ import main; main(); "
        "assert 'pandas' not in sys.modules"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out == f"breos {package_version()}\n"


def test_an_output_that_cannot_be_written_stops_the_run_first(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "App", FakeApp)
    monkeypatch.setattr(FakeApp, "simulated", False)
    flags = ["run", "--location", "porto", "--n-modules", "10", "--annual-consumption-kwh", "4000", "--output"]
    for output, reason in ((tmp_path, "is a folder"), (tmp_path / "missing" / "r.json", "not an existing folder")):
        assert cli.main([*flags, str(output)]) == 1
        assert reason in capsys.readouterr().err
    assert FakeApp.simulated is False


def test_a_study_output_may_name_new_folders_but_not_a_file_as_one(tmp_path):
    cli._check_writable([tmp_path / "new" / "deeper" / "runs.csv"])
    kept = tmp_path / "kept.csv"
    kept.write_text("user data", encoding="utf-8")
    cli._check_writable([kept])
    assert kept.read_text(encoding="utf-8") == "user data"
    with pytest.raises(ValueError, match="not an existing folder"):
        cli._check_writable([kept / "runs.csv"])


@pytest.mark.parametrize(
    ("requested", "available", "hint"),
    [("auto", False, True), (None, False, True), ("auto", True, False), ("python", False, False)],
)
def test_a_long_study_names_the_numba_extra(monkeypatch, capsys, requested, available, hint):
    monkeypatch.setattr("breos._numba_dispatch.numba_available", lambda: available)
    cli._suggest_numba(requested)
    assert ("breos[fast]" in capsys.readouterr().err) is hint


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX permissions and links")
def test_a_link_to_a_missing_file_is_checked_where_the_file_goes(tmp_path):
    for name, mode in (("open", 0o755), ("closed", 0o555)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "link.csv").symlink_to(tmp_path / ("closed" if name == "open" else "open") / "runs.csv")
    (tmp_path / "closed").chmod(0o555)
    try:
        if os.access(tmp_path / "closed", os.W_OK):
            pytest.skip("this user may write everywhere")
        cli._check_writable([tmp_path / "closed" / "link.csv"])
        with pytest.raises(ValueError, match="no permission"):
            cli._check_writable([tmp_path / "open" / "link.csv"])
    finally:
        (tmp_path / "closed").chmod(0o755)


def test_a_device_is_a_valid_output_whatever_its_permissions(monkeypatch):
    monkeypatch.setattr(os, "access", lambda *args: False)
    cli._check_writable([Path(os.devnull)], make_parents=False)


@pytest.mark.skipif(os.name == "nt", reason="needs links")
def test_a_link_into_a_missing_folder_is_refused(tmp_path):
    link = tmp_path / "runs.csv"
    link.symlink_to(tmp_path / "missing" / "runs.csv")
    with pytest.raises(ValueError, match="not an existing folder"):
        cli._check_writable([link])


def test_a_restart_file_needs_an_existing_folder(monkeypatch, tmp_path, capsys):
    simulated = _fake_sweep_app(monkeypatch, lambda config: {"npv_savings": 1.0})
    config = tmp_path / "sweep.toml"
    config.write_text(
        'location = "porto"\nn_modules = 8\nannual_consumption_kwh = 3500\n\n[sweep]\nbattery_kwh = [2.0, 4.0]\n',
        encoding="utf-8",
    )
    restart = tmp_path / "missing" / "study.sqlite"
    flags = ["--output", str(tmp_path / "runs.csv"), "--restart-file", str(restart)]
    assert cli.main(["sweep", "--config", str(config), *flags]) == 1
    assert "not an existing folder" in capsys.readouterr().err
    assert not simulated


@pytest.mark.parametrize("backends", [["auto", "python"], ["python", "auto"]])
def test_a_sweep_suggests_numba_for_any_auto_run(monkeypatch, tmp_path, capsys, backends):
    _fake_sweep_app(monkeypatch, lambda config: {"npv_savings": 1.0})
    monkeypatch.setattr("breos._numba_dispatch.numba_available", lambda: False)
    config = tmp_path / "sweep.toml"
    config.write_text(
        'location = "porto"\nn_modules = 8\nannual_consumption_kwh = 3500\n\n[sweep]\n'
        f"execution_backend = {json.dumps(backends)}\n",
        encoding="utf-8",
    )
    assert cli.main(["sweep", "--config", str(config), "--output", str(tmp_path / "runs.csv")]) == 0
    assert "breos[fast]" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("config", "currency", "text"),
    [
        ({}, "EUR", "BREOS defaults (no cost preset)"),
        ({"cost_preset": "residential_pt"}, "EUR", "cost preset residential_pt"),
        (
            {
                "cost_preset": "residential_pt",
                "costs": {"electricity_cost": 0.3},
                "reference_tariff": {"import_prices": {"all": 0.2}},
                "vehicle": {"battery_cost_per_kwh": 120},
                "export": {"site_export_limit_kva": 5},
            },
            "EUR",
            "cost preset residential_pt and your own [costs], [reference_tariff], [vehicle]",
        ),
        (
            {"export": {"prices": {"all": 0.1}}, "battery_replacement_cost": 900.0},
            "EUR",
            "BREOS defaults (no cost preset) and your own [export], battery_replacement_cost",
        ),
        ({"costs": {"electricity_cost": 0.3}}, "USD", "your own config"),
    ],
)
def test_the_summary_says_where_the_prices_come_from(config, currency, text):
    assert _price_source(config, currency) == text

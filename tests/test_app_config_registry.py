"""Characterization tests for declarative App configuration metadata."""

import re
from datetime import date

import pytest

from breos import cli
from breos.app_config import ALLOWED_CONFIG_KEYS, DEFAULTS, resolve_app_config
from breos.pv.model_options import resolve_pv_model_options

EXPECTED_DEFAULTS = {
    "battery_kwh": 0.0,
    "pv_arrays": None,
    "pv_module": None,
    "load_profile": "demandlib_h0",
    "rlp_directory": None,
    "tilt": None,
    "azimuth": None,
    "tracking": "fixed",
    "axis_tilt": 0.0,
    "axis_azimuth": None,
    "max_angle": 60.0,
    "backtrack": True,
    "gcr": 0.35,
    "cross_axis_tilt": 0.0,
    "dual_axis_max_tilt": 90.0,
    "transposition_model": "perez",
    "albedo": None,
    "surface_type": None,
    "model_perez": "allsitescomposite1990",
    "solar_position": "auto",
    "irradiance_resampling": "auto",
    "irradiance_decomposition": None,
    "iam_model": "ashrae",
    "diffuse_iam": "marion",
    "temperature_model": "faiman",
    "bifacial_model": "none",
    "pvrow_height": None,
    "pvrow_pitch": None,
    "resolution": "h",
    "projection_years": 20,
    "cost_preset": None,
    "currency": None,
    "inflation_rate": 0.02,
    "sell_price_inflation": 0.0,
    "discount_rate": 0.03,
    "emissions_country": None,
    "export_emissions_factor_gco2_kwh": None,
    "pv_degradation_rate": 0.005,
    "calendar_model": "naumann_lam_field_calibrated_v2",
    "degradation_engine": "native",
    "blast_model": None,
    "battery_min_soc": 0.10,
    "battery_max_soc": 0.90,
    "battery_eol_percentage": 0.70,
    "battery_enable_replacement": True,
    "battery_allow_terminal_replacement": True,
    "battery_replacement_min_remaining_years": 0.0,
    "battery_skipped_replacement_action": "keep",
    "battery_replacement_decision": "threshold",
    "battery_rte": None,
    "battery_max_charge_power_w": None,
    "battery_max_discharge_power_w": None,
    "battery_power_limit_c_rate": None,
    "battery_coupling": "dc",
    "battery_inverter_ac_rating_kw": None,
    "battery_inverter_kw_per_kwh": None,
    "battery_inverter_efficiency": None,
    "battery_replacement_cost": None,
    "enable_resistance_fade": False,
    "inverter_efficiency": 0.96,
    "inverter_loading_ratio": 1.25,
    "pv_loss_overrides": None,
    "start_date": "2023-01-01",
    "horizon_profile": None,
    "battery_temperature": "weather",
    "battery_indoor_model": None,
    "execution_backend": "auto",
    "weather_file": None,
    "weather_source": None,
    "load_profile_file": None,
    "load_profile_column": None,
    "load_profile_unit": None,
    "tariff": None,
    "reference_tariff": None,
    "terminal_value": None,
    "smart_charging": None,
    "import_price_escalation": None,
    "om_escalation": None,
    "replacement_cost_learning": 0.0,
    "inverter_ac_rating_kw": None,
    "inverters": None,
    "pv_strings": None,
    "electrical_environment": None,
    "ac_cable": None,
    "electrical_fidelity": "aggregate",
}

# Every App flag of ``breos run``, in the order ``--help`` lists them: the
# flag, a sample argument (none for a switch), and the config entry the flag
# must produce, after the key's normalisation. The spellings are the
# user-facing contract, so they are written out rather than read back from
# the registry.
RUN_FLAGS: list[tuple[str, list[str], str, object]] = [
    ("--location", ["PORTO"], "location", "porto"),
    ("--irradiance-resampling", ["clear_sky"], "irradiance_resampling", "clear_sky"),
    ("--irradiance-decomposition", ["erbs_driesse"], "irradiance_decomposition", "erbs_driesse"),
    ("--weather-file", ["tmy.csv"], "weather_file", "tmy.csv"),
    ("--weather-source", ["pvgis"], "weather_source", "pvgis"),
    ("--execution-backend", ["numba"], "execution_backend", "numba"),
    ("--n-modules", ["12"], "n_modules", 12),
    ("--pv-module", ["Suntech_STP550S_STC"], "pv_module", "Suntech_STP550S_STC"),
    ("--tilt", ["30"], "tilt", 30.0),
    ("--azimuth", ["170"], "azimuth", 170.0),
    ("--transposition-model", ["perez"], "transposition_model", "perez"),
    ("--sky-model", ["haydavies"], "transposition_model", "haydavies"),
    ("--albedo", ["0.2"], "albedo", 0.2),
    ("--surface-type", ["grass"], "surface_type", "grass"),
    ("--perez-model", ["allsitescomposite1988"], "model_perez", "allsitescomposite1988"),
    ("--solar-position", ["mid-interval"], "solar_position", "mid-interval"),
    ("--iam-model", ["physical"], "iam_model", "physical"),
    ("--diffuse-iam", ["marion"], "diffuse_iam", "marion"),
    ("--temperature-model", ["pvsyst-freestanding"], "temperature_model", "pvsyst-freestanding"),
    ("--bifacial-model", ["infinite_sheds"], "bifacial_model", "infinite_sheds"),
    ("--pvrow-height", ["1.5"], "pvrow_height", 1.5),
    ("--pvrow-pitch", ["5"], "pvrow_pitch", 5.0),
    ("--gcr", ["0.4"], "gcr", 0.4),
    ("--pv-degradation-rate", ["0.005"], "pv_degradation_rate", 0.005),
    ("--inverter-efficiency", ["0.97"], "inverter_efficiency", 0.97),
    ("--inverter-loading-ratio", ["1.2"], "inverter_loading_ratio", 1.2),
    ("--inverter-ac-rating-kw", ["4.6"], "inverter_ac_rating_kw", 4.6),
    ("--annual-consumption-kwh", ["3500"], "annual_consumption_kwh", 3500.0),
    ("--load-profile", ["bdew_h0"], "load_profile", "bdew_h0"),
    ("--rlp-directory", ["rlp"], "rlp_directory", "rlp"),
    ("--load-profile-file", ["load.csv"], "load_profile_file", "load.csv"),
    ("--load-profile-column", ["Load"], "load_profile_column", "Load"),
    ("--load-profile-unit", ["kWh"], "load_profile_unit", "kWh"),
    ("--resolution", ["15min"], "resolution", "15min"),
    ("--start-date", ["2024-01-01"], "start_date", "2024-01-01"),
    ("--battery-kwh", ["5"], "battery_kwh", 5.0),
    ("--battery-max-charge-power-w", ["2500"], "battery_max_charge_power_w", 2500.0),
    ("--battery-max-discharge-power-w", ["2600"], "battery_max_discharge_power_w", 2600.0),
    ("--battery-power-limit-c-rate", ["0.5"], "battery_power_limit_c_rate", 0.5),
    ("--battery-coupling", ["ac"], "battery_coupling", "ac"),
    ("--battery-inverter-ac-rating-kw", ["3"], "battery_inverter_ac_rating_kw", 3.0),
    ("--battery-inverter-kw-per-kwh", ["0.5"], "battery_inverter_kw_per_kwh", 0.5),
    ("--battery-inverter-efficiency", ["0.96"], "battery_inverter_efficiency", 0.96),
    ("--calendar-model", ["Naumann-Lam"], "calendar_model", "naumann_lam"),
    ("--degradation-engine", ["blast"], "degradation_engine", "blast"),
    ("--blast-model", ["lfp_gr_250ah_prismatic"], "blast_model", "lfp_gr_250ah_prismatic"),
    ("--battery-replacement-cost", ["4000"], "battery_replacement_cost", 4000.0),
    ("--cost-preset", ["residential-pt"], "cost_preset", "residential_pt"),
    ("--currency", ["usd"], "currency", "USD"),
    ("--projection-years", ["25"], "projection_years", 25),
    ("--inflation-rate", ["0.02"], "inflation_rate", 0.02),
    ("--import-price-escalation", ["0.03"], "import_price_escalation", 0.03),
    ("--om-escalation", ["0.01"], "om_escalation", 0.01),
    ("--replacement-cost-learning", ["0.02"], "replacement_cost_learning", 0.02),
    ("--sell-price-inflation", ["0.015"], "sell_price_inflation", 0.015),
    ("--discount-rate", ["0.04"], "discount_rate", 0.04),
    ("--emissions-country", ["pt"], "emissions_country", "PT"),
    ("--export-emissions-factor-gco2-kwh", ["200"], "export_emissions_factor_gco2_kwh", 200.0),
]

# The ``breos run`` options that are not App config keys.
RUN_COMMAND_OPTIONS = ("-h", "--help", "--config", "--output", "--indent", "--dry-run", "--json")


def _run_config(*argv: str) -> dict[str, object]:
    """The config overrides ``breos run`` builds from ``argv``."""
    return cli._build_config(cli.build_parser().parse_args(["run", *argv]))


def test_registry_preserves_defaults_and_allowed_top_level_keys():
    assert DEFAULTS == EXPECTED_DEFAULTS
    assert ALLOWED_CONFIG_KEYS == frozenset(
        set(EXPECTED_DEFAULTS)
        | {
            "location",
            "annual_consumption_kwh",
            "n_modules",
            "costs",
            "period",
            "montecarlo",
            "sweep",
            "vehicle",
            "export",
        }
    )


@pytest.mark.parametrize(("flag", "argument", "key", "expected"), RUN_FLAGS, ids=[row[0] for row in RUN_FLAGS])
def test_each_run_flag_sets_its_config_key(flag, argument, key, expected):
    assert _run_config(flag, *argument) == {key: expected}


def test_run_help_lists_exactly_the_tabled_flags_in_order(capsys, monkeypatch):
    # Python 3.14's argparse colours help when the environment asks for it,
    # and PYTHON_COLORS outranks NO_COLOR there.
    monkeypatch.setenv("PYTHON_COLORS", "0")
    monkeypatch.setenv("NO_COLOR", "1")
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "--help"])
    help_text = capsys.readouterr().out
    listed = re.findall(r"(?:^  |, )(--?[a-z][a-z0-9-]*)", help_text, flags=re.MULTILINE)

    assert [flag for flag in listed if flag not in RUN_COMMAND_OPTIONS] == [row[0] for row in RUN_FLAGS]


def test_run_without_flags_sets_no_config_key():
    assert _run_config() == {}


@pytest.mark.parametrize(("flag", "value"), [("--resolution", "30min"), ("--degradation-engine", "Blast")])
def test_choice_flags_reject_a_value_outside_their_choices(flag, value, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _run_config(flag, value)

    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_value_and_nested_key_normalization_is_shared_by_api_and_toml(tmp_path):
    api_config = {
        "location": "PORTO",
        "n_modules": 10,
        "annual_consumption_kwh": 4000,
        "cost_preset": "residential-pt",
        "emissions_country": "pt",
        "load_profile": "BDEW_H0",
        "start_date": date(2023, 1, 1),
        "costs": {"electricity-cost": 0.31},
    }

    api_cfg = resolve_app_config(api_config).cfg

    assert api_cfg["location"] == "porto"
    assert api_cfg["cost_preset"] == "residential_pt"
    assert api_cfg["emissions_country"] == "PT"
    assert api_cfg["load_profile"] == "bdew_h0"
    assert api_cfg["start_date"] == "2023-01-01"
    assert api_cfg["costs"] == {"electricity_cost": 0.31}

    config_path = tmp_path / "normalization.toml"
    config_path.write_text(
        'location = "PORTO"\n'
        "n_modules = 10\n"
        "annual_consumption_kwh = 4000\n"
        'cost_preset = "residential-pt"\n'
        'emissions_country = "pt"\n'
        'load_profile = "BDEW_H0"\n'
        "start_date = 2023-01-01\n"
        "\n[costs]\n"
        "electricity-cost = 0.31\n",
        encoding="utf-8",
    )

    toml_cfg = resolve_app_config(cli._load_config(config_path)).cfg

    assert toml_cfg["location"] == api_cfg["location"]
    assert toml_cfg["cost_preset"] == api_cfg["cost_preset"]
    assert toml_cfg["emissions_country"] == api_cfg["emissions_country"]
    assert toml_cfg["load_profile"] == api_cfg["load_profile"]
    assert toml_cfg["start_date"] == api_cfg["start_date"]
    assert toml_cfg["costs"] == api_cfg["costs"]


def test_key_normalization_rejects_ambiguous_spellings():
    with pytest.raises(ValueError, match="Duplicate config key 'electricity_cost'"):
        resolve_app_config(
            {
                "location": "porto",
                "n_modules": 10,
                "annual_consumption_kwh": 4000,
                "costs": {"electricity-cost": 0.31, "electricity_cost": 0.32},
            }
        )


def test_diffuse_iam_none_reads_as_beam_only():
    cfg = resolve_app_config(
        {"location": "porto", "n_modules": 10, "annual_consumption_kwh": 4000, "diffuse_iam": None}
    ).cfg
    assert resolve_pv_model_options(diffuse_iam=cfg["diffuse_iam"]).diffuse_iam == "none"


@pytest.mark.parametrize("flag", ["--location", "--cost-preset", "--emissions-country"])
def test_an_empty_cli_value_is_refused(tmp_path, flag):
    # An empty flag used to keep the config file's value without a word.
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        'location = "berlin"\ncost_preset = "residential_de"\nemissions_country = "DE"\n',
        encoding="utf-8",
    )
    args = cli.build_parser().parse_args(["run", "--config", str(config_path), flag, ""])

    with pytest.raises(ValueError, match=f"'{flag}' is empty"):
        cli._build_config(args)


def test_n_modules_must_match_the_arrays():
    arrays = [{"modules": 6, "tilt": 30, "azimuth": 90}, {"modules": 4, "tilt": 30, "azimuth": 270}]
    base = {"location": "porto", "annual_consumption_kwh": 4000, "pv_arrays": arrays}
    assert resolve_app_config({**base, "n_modules": 10}).cfg["n_modules"] == 10
    with pytest.raises(ValueError, match="'n_modules' is 20, but 'pv_arrays' has 10 modules"):
        resolve_app_config({**base, "n_modules": 20})


def test_an_export_emissions_factor_needs_a_country():
    base = {"location": "porto", "n_modules": 10, "annual_consumption_kwh": 4000}
    with pytest.raises(ValueError, match="'export_emissions_factor_gco2_kwh' needs 'emissions_country'"):
        resolve_app_config({**base, "export_emissions_factor_gco2_kwh": 300})
    resolve_app_config({**base, "emissions_country": "PT", "export_emissions_factor_gco2_kwh": 300})

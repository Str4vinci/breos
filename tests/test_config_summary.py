"""The resolved-config summary is built from the config registry (#181)."""

import json

import pytest

from breos import cli
from breos.app_config import APP_CONFIG_FIELDS

BASE = {"location": "porto", "n_modules": 10, "annual_consumption_kwh": 4000}
# Runner sections are not App settings. A vehicle is refused by resolution
# until its simulation rollout gate opens, and adds no summary key meanwhile.
NOT_SUMMARISED = {"export", "montecarlo", "sweep", "vehicle"}


def test_every_app_key_has_one_place_in_the_summary():
    places = {name: field.summary for name, field in APP_CONFIG_FIELDS.items() if field.summary is not None}
    assert set(APP_CONFIG_FIELDS) - set(places) == NOT_SUMMARISED
    assert len(set(places.values())) == len(places)
    for place in places.values():
        section, _, key = place.partition(".")
        assert section in cli._SUMMARY_SECTIONS and key and "." not in key


# Keys left out of the summary while unset, so a summary without them is
# unchanged; they appear at their place once set.
OMITTED_WHEN_UNSET = {"period"}


def test_summary_reports_each_key_at_its_place():
    summary = cli._resolved_config_summary(BASE)
    for name, field in APP_CONFIG_FIELDS.items():
        if field.summary is not None:
            section, key = field.summary.split(".")
            assert (key in summary[section]) is (name not in OMITTED_WHEN_UNSET), name


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("enable_resistance_fade", True),
        ("battery_temperature", 25.0),
        ("calendar_model", "naumann_lam_field_calibrated_v2"),
        ("horizon_profile", [[0.0, 5.0], [180.0, 10.0]]),
        ("execution_backend", "python"),
        ("costs", {"electricity_cost": 0.25}),
        ("period", {"start": "2023-06-01", "end": "2023-06-08"}),
    ],
)
def test_keys_the_hand_built_summary_left_out_are_reported(name, value):
    summary = cli._resolved_config_summary({**BASE, name: value})
    section, key = APP_CONFIG_FIELDS[name].summary.split(".")
    assert summary[section][key] == value


def test_summary_reports_what_the_resolver_derives():
    config = {
        "location": {"latitude": 52.5, "longitude": 13.4, "timezone": "Europe/Berlin"},
        "annual_consumption_kwh": 3500,
        "tracking": "single_axis",
        "battery_kwh": 5.0,
        "pv_arrays": [{"modules": 4, "azimuth": 90}, {"modules": 3, "azimuth": 270}],
    }
    summary = cli._resolved_config_summary(config)
    resolved = cli.resolve_app_config(config)
    assert summary["location"] == {
        "key": None,
        "latitude": 52.5,
        "longitude": 13.4,
        "timezone": "Europe/Berlin",
    }
    assert summary["pv"]["n_modules"] == 7
    assert summary["pv"]["tilt"] == resolved.tilt
    assert summary["pv"]["azimuth"] == resolved.azimuth
    assert summary["pv"]["axis_azimuth"] == resolved.axis_azimuth == 180.0
    assert [array["azimuth"] for array in summary["pv"]["arrays"]] == [90.0, 270.0]
    assert summary["pv"]["module"] == resolved.pv_module_key
    assert summary["inverter"]["ac_rating_kw"] == resolved.inverter_ac_capacity_w / 1000
    assert summary["battery"]["round_trip_efficiency"] == 0.95


def test_summary_writes_a_toml_date_as_text(tmp_path, capsys):
    config_path = tmp_path / "tariff.toml"
    config_path.write_text(
        """
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000
resolution = "15min"

[tariff]
schedule = "pt_mainland_2027_daily_tri"
currency = "EUR"
import_prices = { all = 0.20 }
export_prices = { all = 0.05 }
study_date = 2027-07-01
""".strip(),
        encoding="utf-8",
    )

    assert cli.main(["validate-config", str(config_path), "--json"]) == 0
    tariff = json.loads(capsys.readouterr().out)["economics"]["tariff"]
    assert tariff["study_date"] == "2027-07-01"
    assert tariff["schedule"] == "pt_mainland_2027_daily_tri"


BATTERY = {**BASE, "battery_kwh": 5.0}
AC_BATTERY = {
    **BATTERY,
    "battery_coupling": "ac",
    "battery_inverter_ac_rating_kw": 3.0,
    "battery_inverter_efficiency": 0.96,
    "costs": {"battery_inverter_cost_per_kw": 0.0},
}


@pytest.mark.parametrize(
    ("config", "rate"),
    [
        (BATTERY, 0.5),
        ({**BATTERY, "battery_max_charge_power_w": 3000.0}, None),
        ({**BATTERY, "battery_max_discharge_power_w": 3000.0}, None),
        (AC_BATTERY, None),
        ({**BATTERY, "battery_power_limit_c_rate": 0.8}, 0.8),
        (BASE, None),
    ],
)
def test_the_resolved_config_records_the_c_rate_the_battery_runs_with(config, rate):
    resolved = cli.resolve_app_config(dict(config))
    assert resolved.cfg["battery_power_limit_c_rate"] == rate
    assert cli._resolved_config_summary(dict(config))["battery"]["power_limit_c_rate"] == rate


@pytest.mark.parametrize("value", ["inf", "INF", float("inf")])
def test_an_infinite_c_rate_removes_the_limit_and_is_written_as_text(value):
    config = {**BATTERY, "battery_power_limit_c_rate": value}
    assert cli.resolve_app_config(dict(config)).cfg["battery_power_limit_c_rate"] == float("inf")
    assert cli._resolved_config_summary(dict(config))["battery"]["power_limit_c_rate"] == "inf"
    with_limit = {**config, "battery_max_charge_power_w": 3000.0}
    assert cli.resolve_app_config(with_limit).cfg["battery_power_limit_c_rate"] == float("inf")


def test_a_finite_c_rate_with_an_absolute_limit_is_refused():
    with pytest.raises(ValueError, match="battery_power_limit_c_rate"):
        cli.resolve_app_config({**BATTERY, "battery_power_limit_c_rate": 0.5, "battery_max_charge_power_w": 3000.0})


def test_validate_config_reads_an_infinite_c_rate_from_toml(tmp_path, capsys):
    config_path = tmp_path / "unlimited.toml"
    config_path.write_text(
        'location = "porto"\nn_modules = 10\nannual_consumption_kwh = 4000\n'
        "battery_kwh = 5\nbattery_power_limit_c_rate = inf\n",
        encoding="utf-8",
    )
    assert cli.main(["validate-config", str(config_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["battery"]["power_limit_c_rate"] == "inf"


def test_a_result_with_an_unbounded_c_rate_replays_unbounded():
    from tests.offline_app import simulate_offline

    app = simulate_offline({**BATTERY, "battery_power_limit_c_rate": "inf"})
    recorded = app.result()["provenance"]["resolved_config"]
    assert recorded["battery_power_limit_c_rate"] == "inf"
    json.dumps(app.result(), allow_nan=False)
    replayed = cli.resolve_app_config({**BATTERY, "battery_power_limit_c_rate": recorded["battery_power_limit_c_rate"]})
    assert replayed.cfg["battery_power_limit_c_rate"] == float("inf")


def test_a_numpy_c_rate_is_recorded_as_a_float():
    import numpy as np

    resolved = cli.resolve_app_config({**BATTERY, "battery_power_limit_c_rate": np.float32(0.75)})
    assert type(resolved.cfg["battery_power_limit_c_rate"]) is float

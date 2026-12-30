"""App runs a string-topology check when it is given specified equipment."""

import json
import math
import re
import tomllib

import pytest

from breos import App
from breos.app_config import resolve_app_config
from tests.offline_app import simulate_offline

# Fronius Symo GEN24 6.0, technical data, retrieved 2026-10-11:
# https://www.fronius.com/en-gb/uk/solar-energy/installers-partners/technical-data/all-products/inverters/fronius-symo-gen24/fronius-symo-gen24-6-0
FRONIUS_GEN24_6 = {
    "nominal_power_w": 6000,
    "inverter_efficiency": 0.982,
    "max_dc_voltage_v": 1000,
    "max_dc_power_w": 9000,
    "min_mppt_voltage_v": 80,
    "max_mppt_voltage_v": 800,
    "startup_voltage_v": 80,
    "isc_comparison_factor": 1.0,
    "mppts": [
        {"max_input_current_a": 25, "max_short_circuit_current_a": 40, "max_strings": 2},
        {"max_input_current_a": 12.5, "max_short_circuit_current_a": 20, "max_strings": 1},
    ],
}

# Huawei SUN2000-4KTL-L1, European datasheet, PDF page 2:
# https://solar.huawei.com/admin/asset/v1/pro/view/fc2bdc8911d8462dbc1a88dae66314cc.pdf
HUAWEI_4KTL = {
    "nominal_power_w": 4000,
    "inverter_efficiency": 0.984,
    "max_dc_voltage_v": 600,
    "recommended_dc_power_w": 6000,
    "min_mppt_voltage_v": 90,
    "max_mppt_voltage_v": 560,
    "startup_voltage_v": 100,
    "isc_comparison_factor": 1.0,
    "mppts": [{"max_input_current_a": 12.5, "max_short_circuit_current_a": 18, "max_strings": 1}] * 2,
}

# The Isc comparison basis was not transcribed; 1 states a direct comparison for these tests.
PORTO = {"min_design_temp_c": -5, "max_ambient_temp_c": 40}


@pytest.fixture
def east_west(trina):
    """Seven Trina modules east and seven west, one face per input of the Fronius inverter."""
    return {
        "location": "porto",
        "annual_consumption_kwh": 4000,
        "pv_arrays": [
            {"modules": 7, "module": trina, "tilt": 20, "azimuth": 90},
            {"modules": 7, "module": trina, "tilt": 20, "azimuth": 270},
        ],
        "inverters": [FRONIUS_GEN24_6],
        "pv_strings": [
            {"inverter": 0, "mppt": 0, "array": 0, "modules": 7},
            {"inverter": 0, "mppt": 1, "array": 1, "modules": 7},
        ],
        "electrical_environment": PORTO,
    }


def test_specified_inverters_size_the_ac_side(east_west):
    resolved = resolve_app_config(east_west)
    assert resolved.inverter_ac_capacity_w == 6000
    assert resolved.cfg["inverter_loading_ratio"] is None
    assert resolved.cfg["inverter_efficiency"] == 0.982
    assert resolved.cost_params.dc_ac_ratio == pytest.approx(14 * 450 / 6000)
    assert resolved.electrical is not None
    assert resolved.electrical.check.status == "pass"
    assert resolved.electrical.inverters[0].mppts[1].max_input_current_a == 12.5


def test_several_inverters_add_up_and_weight_their_efficiency(trina):
    resolved = resolve_app_config(
        {
            "location": "porto",
            "annual_consumption_kwh": 4000,
            "pv_arrays": [{"modules": 7, "module": trina}, {"modules": 10, "module": trina}],
            "inverters": [FRONIUS_GEN24_6, HUAWEI_4KTL],
            "pv_strings": [
                {"inverter": 0, "mppt": 0, "array": 0, "modules": 7},
                {"inverter": 1, "mppt": 0, "array": 1, "modules": 10},
            ],
            "electrical_environment": PORTO,
        }
    )
    assert resolved.inverter_ac_capacity_w == 10000
    assert resolved.cfg["inverter_efficiency"] == pytest.approx((6000 * 0.982 + 4000 * 0.984) / 10000)
    # 3150 W of modules on the 6 kW inverter is a DC/AC ratio of 0.53, below 0.8.
    (finding,) = resolved.electrical.check.findings
    assert (finding.code, finding.inverter, finding.severity) == ("dc_ac_ratio_outside_range", 0, "warning")
    assert finding.value == pytest.approx(3150 / 6000)


def test_without_pv_arrays_the_single_array_is_array_0(trina):
    resolved = resolve_app_config(
        {
            "location": "porto",
            "annual_consumption_kwh": 4000,
            "n_modules": 10,
            "pv_module": trina,
            "inverters": [HUAWEI_4KTL],
            "pv_strings": [{"inverter": 0, "mppt": 0, "array": 0, "modules": 10}],
            "electrical_environment": PORTO,
        }
    )
    assert resolved.electrical.check.status == "pass"


def test_the_check_runs_without_changing_aggregate_energy(east_west, _patch_weather):
    specified = App(east_west)
    specified.simulate()
    nameplate = {
        key: value
        for key, value in east_west.items()
        if key not in ("inverters", "pv_strings", "electrical_environment")
    }
    aggregate = App({**nameplate, "inverter_ac_rating_kw": 6.0, "inverter_efficiency": 0.982})
    aggregate.simulate()

    result, reference = specified.result(), aggregate.result()
    assert result["electrical"] == {
        "fidelity": "aggregate",
        "status": "pass",
        "findings": [],
        "solver": {"recovered_steps": 0, "by_stage": {}},
    }
    for key in ("usable_ac_system_production_kwh", "curtailment_dc_kwh", "total_investment", "npv_savings"):
        assert result[key] == reference[key]
    assert reference["electrical"] == {
        "fidelity": "aggregate",
        "status": "not_evaluated",
        "findings": [],
        "solver": {"recovered_steps": 0, "by_stage": {}},
    }


def test_a_failing_topology_still_simulates_as_a_diagnostic(east_west, _patch_weather):
    east_west["pv_strings"] = [{"inverter": 0, "mppt": 1, "array": 0, "modules": 7, "parallel": 2}]
    east_west["pv_arrays"] = [{"modules": 14, "module": east_west["pv_arrays"][0]["module"]}]
    app = App(east_west)
    app.simulate()
    block = app.result()["electrical"]
    assert block["status"] == "fail"
    assert {f["code"] for f in block["findings"]} == {
        "too_many_strings",
        "isc_above_mppt_limit",
        "imp_above_mppt_limit",
    }
    finding = next(f for f in block["findings"] if f["code"] == "too_many_strings")
    assert finding == {
        "code": "too_many_strings",
        "severity": "error",
        "message": "MPPT 1 of inverter 0 has 2 strings, above its limit of 1.",
        "value": 2,
        "limit": 1,
        "inverter": 0,
        "mppt": 1,
        "string": None,
        "array": None,
        "field": None,
        "unit": "count",
        "limit_field": "max_strings",
    }


def test_toml_can_state_an_unbounded_limit(east_west):
    loaded = tomllib.loads("max_dc_voltage_v = inf\nmin_mppt_voltage_v = 0\n")
    east_west["inverters"] = [{**FRONIUS_GEN24_6, **loaded}]
    resolved = resolve_app_config(east_west)
    assert resolved.electrical.inverters[0].max_dc_voltage_v == math.inf
    assert resolved.electrical.check.status == "pass"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pv_strings": None}, "go together; set 'pv_strings'"),
        ({"electrical_environment": None}, "set 'electrical_environment'"),
        ({"inverter_loading_ratio": 1.2}, "remove 'inverter_loading_ratio'"),
        ({"inverter_ac_rating_kw": 5.0}, "remove 'inverter_ac_rating_kw'"),
        ({"inverter_efficiency": 0.97}, "remove 'inverter_efficiency'"),
        ({"inverters": []}, "at least one inverter"),
        ({"inverters": [{**FRONIUS_GEN24_6, "colour": "red"}]}, "inverters[0].colour"),
        ({"inverters": [{"mppts": []}]}, "inverters[0].nominal_power_w"),
        ({"inverters": [{**FRONIUS_GEN24_6, "mppts": [{"max_strings": 0}]}]}, "inverters[0].mppts[0]"),
        ({"inverters": [{**FRONIUS_GEN24_6, "max_dc_voltage_v": -1}]}, "'inverters[0]': max_dc_voltage_v"),
        ({"inverters": [FRONIUS_GEN24_6, {"nominal_power_w": 4000}]}, "an inverter_efficiency, or none"),
        ({"pv_strings": [{"inverter": 0, "mppt": 0, "array": 0}]}, "pv_strings[0].modules"),
        ({"pv_strings": [{"inverter": 0, "mppt": 0, "array": 0, "modules": 0}]}, "'pv_strings[0]': modules"),
        ({"electrical_environment": {**PORTO, "mounting": "roof"}}, "'electrical_environment': mounting"),
    ],
)
def test_malformed_equipment_and_topology_are_refused(east_west, change, message):
    with pytest.raises((TypeError, ValueError), match=re.escape(message)):
        resolve_app_config({**east_west, **change})


def test_json_states_an_unbounded_limit_as_text_and_results_stay_strict_json(east_west, _patch_weather):
    import json

    east_west["inverters"] = [{**FRONIUS_GEN24_6, "max_dc_voltage_v": "inf"}]
    resolved = resolve_app_config(east_west)
    assert resolved.electrical.inverters[0].max_dc_voltage_v == math.inf
    app = App(east_west)
    app.simulate()
    result = app.result()
    json.dumps(result, allow_nan=False)
    assert result["provenance"]["resolved_config"]["inverters"][0]["max_dc_voltage_v"] == "inf"


def test_an_array_may_set_its_own_mounting_for_the_check(east_west):
    east_west["pv_arrays"][1]["mounting"] = "flush"
    east_west["pv_arrays"][1]["hot_cell_temp_c"] = 75
    resolved = resolve_app_config(east_west)
    assert resolved.pv_arrays[1]["mounting"] == "flush"
    assert resolved.electrical.check.status == "pass"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mounting": "roof"}, "'pv_arrays[0]': mounting"),
        ({"temperature_model": "sapm"}, "'pv_arrays[0].temperature_model' must be one of"),
    ],
)
def test_malformed_array_thermal_settings_are_refused(east_west, change, message):
    east_west["pv_arrays"][0].update(change)
    with pytest.raises(ValueError, match=re.escape(message)):
        resolve_app_config(east_west)


def test_array_mounting_needs_a_string_topology(east_west):
    plain = {k: v for k, v in east_west.items() if k not in ("inverters", "pv_strings", "electrical_environment")}
    plain["pv_arrays"][0]["mounting"] = "flush"
    with pytest.raises(ValueError, match="applies to the string check"):
        resolve_app_config(plain)


CABLE = {"cable_length_m": 15, "cable_cross_section_mm2": 4}


def _simulated(cfg):
    app = App(cfg)
    app.simulate()
    return app.result()


def _stage(result, key):
    return next((s for s in result["pv_loss_waterfall"]["stages"] if s["key"] == key), None)


def test_string_cables_replace_the_flat_wiring_loss(east_west, _patch_weather):
    flat = _simulated(east_west)
    east_west["pv_strings"] = [{**string, **CABLE} for string in east_west["pv_strings"]]
    resolved = resolve_app_config(east_west)
    assert resolved.cfg["pv_loss_overrides"] == {"wiring": 0.0}
    cabled = _simulated(east_west)

    ohm = 1.7241e-8 * (1 + 0.00393 * 30) * 30 / 4e-6
    assert cabled["electrical"]["dc_wiring"] == {
        "conductor_temp_c": 50.0,
        "conductor_temp_stated": False,
        "strings": [
            {
                "string": i,
                "resistance_ohm": pytest.approx(ohm, abs=1e-6),
                "stc_loss_pct": pytest.approx(100 * 10.09**2 * ohm / 3150, abs=1e-4),
            }
            for i in range(2)
        ],
    }
    assert cabled["pv_loss_waterfall"]["pvwatts"]["components_pct"]["wiring"] == 0
    cable_stage = _stage(cabled, "dc_wiring")
    assert cable_stage["label"] == "DC cables"
    assert cable_stage["delta_kwh"] < 0
    assert _stage(flat, "dc_wiring") is None
    # 15 m of 4 mm² costs far less than the flat 2 %.
    assert cabled["pv_dc_generation_kwh"] > flat["pv_dc_generation_kwh"]


def test_string_level_energy_solves_the_cables_into_the_iv_curve(east_west, _patch_weather):
    east_west["pv_strings"] = [{**string, **CABLE} for string in east_west["pv_strings"]]
    aggregate = _simulated(east_west)
    string = _simulated({**east_west, "electrical_fidelity": "string"})
    # The aggregate model charges I²R at the maximum power current; the IV
    # solve finds a slightly better point.
    assert _stage(string, "dc_wiring")["delta_kwh"] == pytest.approx(
        _stage(aggregate, "dc_wiring")["delta_kwh"], rel=0.02
    )
    assert _stage(string, "mppt_limits")["delta_kwh"] == 0


def test_a_stated_wiring_loss_and_conductor_temperature_stay(east_west):
    east_west["pv_strings"] = [{**string, **CABLE} for string in east_west["pv_strings"]]
    east_west["pv_loss_overrides"] = {"wiring": 0.5}
    east_west["electrical_environment"] = {**PORTO, "conductor_temp_c": 30}
    resolved = resolve_app_config(east_west)
    assert resolved.cfg["pv_loss_overrides"] == {"wiring": 0.5}
    assert resolved.electrical.dc_wiring["conductor_temp_stated"] is True


def test_cables_on_some_strings_only_are_refused(east_west):
    east_west["pv_strings"][0].update(CABLE)
    with pytest.raises(ValueError, match="or none"):
        resolve_app_config(east_west)


@pytest.mark.parametrize("efficiency", [0.982, None])
def test_the_resolved_config_of_a_run_with_inverters_replays(east_west, efficiency):
    east_west["inverters"] = [{**FRONIUS_GEN24_6, "inverter_efficiency": efficiency}]
    first = simulate_offline({**east_west, "projection_years": 1}).result()
    stored = json.loads(json.dumps(first["provenance"]["resolved_config"]))
    again = simulate_offline(stored).result()
    replayed = again["provenance"]["resolved_config"]
    # The replay names the place by its coordinates, so its preset key is unset.
    assert {**replayed, "location": None} == {**first["provenance"]["resolved_config"], "location": None}
    assert again["npv_savings"] == first["npv_savings"]

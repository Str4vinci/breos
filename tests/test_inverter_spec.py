"""A product's nameplate is shared by its catalog and aggregate simulation."""

from dataclasses import asdict

import pytest

from breos.app_config import resolve_app_config
from breos.equipment import InverterSpec, MpptSpec


def test_the_spec_sets_the_ac_rating_used_by_simulation_and_economics():
    spec = InverterSpec(nominal_power_w=4000, inverter_efficiency=0.975)
    resolved = resolve_app_config(
        {"location": "porto", "n_modules": 12, "annual_consumption_kwh": 4000, **spec.as_app_config()}
    )
    assert resolved.inverter_ac_capacity_w == 4000
    assert resolved.cfg["inverter_loading_ratio"] is None
    assert resolved.cfg["inverter_efficiency"] == 0.975
    assert resolved.cost_params.dc_ac_ratio == 12 * resolved.avg_module_power_w / 4000


def test_unknown_datasheet_values_stay_unknown_and_do_not_override_engine_defaults():
    spec = InverterSpec(nominal_power_w=4000)
    assert spec.as_app_config() == {"inverter_ac_rating_kw": 4.0, "inverter_loading_ratio": None}


def test_catalog_mappings_become_mppt_specs():
    spec = InverterSpec(
        nominal_power_w=3000,
        mppts=[{"max_input_current_a": 12.5, "max_short_circuit_current_a": 18, "max_strings": 1}] * 2,
    )
    assert spec.mppts == (MpptSpec(12.5, 18, 1),) * 2
    assert InverterSpec(**asdict(spec)) == spec
    with pytest.raises(ValueError, match="max_strings"):
        InverterSpec(nominal_power_w=3000, mppts=[{"max_strings": 0}])
    with pytest.raises(TypeError):
        InverterSpec(nominal_power_w=3000, mppts=[{"strings": 1}])


@pytest.mark.parametrize(
    "field,value",
    [
        (field, value)
        for field in ("nominal_power_w", "isc_comparison_factor")
        for value in (True, 0, -1, float("nan"), float("inf"), "600")
    ]
    + [
        (field, value)
        for field in ("max_dc_voltage_v", "max_dc_power_w", "max_mppt_voltage_v")
        for value in (True, 0, -1, float("nan"), "600")
    ]
    + [
        (field, value)
        for field in ("min_mppt_voltage_v", "startup_voltage_v")
        for value in (True, -1, float("nan"), float("inf"), "600")
    ]
    + [
        ("inverter_efficiency", 1.01),
        ("inverter_efficiency", 0),
        ("inverter_efficiency", True),
        ("isc_comparison_factor", 0.9),
        ("is_hybrid", 1),
        ("mppts", ()),
        ("mppts", [3]),
        ("mppts", MpptSpec()),
    ],
)
def test_invalid_datasheet_values_are_refused(field, value):
    with pytest.raises(ValueError, match=field):
        InverterSpec(**{"nominal_power_w": 4000, field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        (field, value)
        for field in ("max_input_current_a", "max_short_circuit_current_a")
        for value in (True, 0, -1, float("nan"), "16")
    ]
    + [("max_strings", 0), ("max_strings", 1.5), ("max_strings", False)],
)
def test_invalid_input_limits_are_refused(field, value):
    with pytest.raises(ValueError, match=field):
        MpptSpec(**{field: value})


@pytest.mark.parametrize(
    "limits",
    [
        {"min_mppt_voltage_v": 500, "max_mppt_voltage_v": 400},
        {"max_dc_voltage_v": 400, "max_mppt_voltage_v": 500},
        {"max_dc_voltage_v": 400, "min_mppt_voltage_v": 500},
        {"max_dc_voltage_v": 400, "startup_voltage_v": 500},
    ],
)
def test_inconsistent_limits_are_refused(limits):
    with pytest.raises(ValueError):
        InverterSpec(nominal_power_w=4000, **limits)


def test_an_input_operating_current_above_its_short_circuit_rating_is_refused():
    with pytest.raises(ValueError, match="max_input_current_a"):
        MpptSpec(max_input_current_a=16, max_short_circuit_current_a=12)


def test_startup_can_be_below_the_mppt_window_and_specs_round_trip():
    spec = InverterSpec(
        nominal_power_w=4000,
        startup_voltage_v=80,
        min_mppt_voltage_v=240,
        max_mppt_voltage_v=600,
        max_dc_voltage_v=1000,
        mppts=(MpptSpec(max_input_current_a=13, max_short_circuit_current_a=20, max_strings=1),),
        isc_comparison_factor=1.25,
    )
    assert InverterSpec(**asdict(spec)) == spec


def test_the_cable_and_lifetime_reach_app():
    cable = {"length_m": 25, "cross_section_mm2": 4, "phases": 1, "voltage_v": 230}
    spec = InverterSpec(nominal_power_w=4000, ac_cable=cable, lifetime_years=10)
    resolved = resolve_app_config(
        {"location": "porto", "n_modules": 12, "annual_consumption_kwh": 4000, **spec.as_app_config()}
    )
    assert resolved.cfg["ac_cable"] == cable
    assert resolved.ac_cable is not None
    assert resolved.cfg["inverter_lifetime_years"] == 10


@pytest.mark.parametrize(
    "given",
    [
        {"efficiency_curve": {"output_fraction": [0.1, 1.0], "efficiency": [[0.9, 0.96]]}},
        {"temperature_derating": {"ambient_temp_c": [40, 60], "max_output_fraction": [1.0, 0.8]}},
        {"night_consumption_w": 5},
        {"charges_battery": False},
    ],
)
def test_a_value_app_takes_only_in_its_inverters_table_is_not_dropped(given):
    with pytest.raises(ValueError, match=f"{next(iter(given))}.*'inverters' table"):
        InverterSpec(nominal_power_w=4000, **given).as_app_config()


def test_no_night_consumption_is_not_refused():
    assert InverterSpec(nominal_power_w=4000, night_consumption_w=0).as_app_config()["inverter_ac_rating_kw"] == 4.0

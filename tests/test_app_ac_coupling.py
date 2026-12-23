"""AC-coupled batteries through the App (ADR 0004 C2, C8, C9, C14)."""

import pytest

from breos import App
from breos.app_config import build_costs_dict, resolve_app_config
from breos.economics import default_amount_cost_keys, replacement_event_cost
from tests.offline_app import offline_weather

BASE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 4000,
    "start_date": "2025-01-01",
    "projection_years": 2,
    "cost_preset": "residential_pt",
    "emissions_country": "PT",
    "execution_backend": "python",
}
AC = {
    "battery_coupling": "ac",
    "battery_inverter_kw_per_kwh": 0.6,
    "battery_inverter_efficiency": 0.95,
    "costs": {"battery_inverter_cost_per_kw": 120.0},
}


def _resolve(**overrides):
    return resolve_app_config({**BASE, **overrides})


def _result(config):
    with offline_weather():
        app = App({**BASE, **config})
        app.simulate()
        return app.result()


# --- configuration -------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {"battery_inverter_ac_rating_kw": 3.0},
        {"battery_inverter_kw_per_kwh": 0.5},
        {"battery_inverter_efficiency": 0.96},
        {"costs": {"battery_inverter_cost_per_kw": 120.0}},
        # Refused for being there, before the value is checked.
        {"battery_inverter_efficiency": "bad"},
        {"battery_inverter_ac_rating_kw": "3"},
    ],
)
def test_dc_refuses_every_battery_inverter_setting(extra):
    with pytest.raises(ValueError, match="set battery_coupling = 'ac' or remove them"):
        _resolve(battery_kwh=5, **extra)


def test_the_rating_resolves_against_the_nominal_capacity():
    assert _resolve(battery_kwh=5, **AC).battery_inverter_ac_capacity_w == pytest.approx(3000.0, rel=1e-15)
    absolute = {**AC, "battery_inverter_kw_per_kwh": None, "battery_inverter_ac_rating_kw": 2.5}
    assert _resolve(battery_kwh=5, **absolute).battery_inverter_ac_capacity_w == 2500.0


@pytest.mark.parametrize(
    ("drop", "message"),
    [
        ("battery_inverter_kw_per_kwh", "needs its inverter's rating"),
        ("battery_inverter_efficiency", "needs 'battery_inverter_efficiency'"),
        ("costs", r"needs '\[costs\] battery_inverter_cost_per_kw'"),
    ],
)
def test_an_ac_coupled_battery_needs_its_rating_efficiency_and_price(drop, message):
    config = {key: value for key, value in AC.items() if key != drop}
    with pytest.raises(ValueError, match=message):
        _resolve(battery_kwh=5, **config)


def test_the_two_rating_keys_are_exclusive():
    with pytest.raises(ValueError, match="battery_inverter_ac_rating_kw"):
        _resolve(battery_kwh=5, **AC, battery_inverter_ac_rating_kw=3.0)


@pytest.mark.parametrize(
    "extra",
    [
        {"battery_inverter_kw_per_kwh": 0.0},
        {"battery_inverter_kw_per_kwh": float("nan")},
        {"battery_inverter_efficiency": 0.0},
        {"battery_inverter_efficiency": 1.01},
        {"battery_inverter_efficiency": True},
        {"battery_coupling": "hybrid"},
    ],
)
def test_ac_settings_out_of_range_are_refused(extra):
    with pytest.raises((TypeError, ValueError)):
        _resolve(battery_kwh=5, **{**AC, **extra})


def test_an_ac_pv_only_config_needs_nothing_and_prices_no_battery_inverter():
    # A capacity sweep from 0 keeps one config (C2).
    for config in ({"battery_coupling": "ac"}, AC):
        resolved = _resolve(battery_kwh=0, **config)
        assert resolved.battery_inverter_ac_capacity_w is None
        assert build_costs_dict(resolved.cfg, resolved)["battery_inverter_cost"] == 0.0


# --- costs -----------------------------------------------------------------------


def test_ac_prices_a_simple_pv_inverter_and_the_battery_inverter():
    dc = _resolve(battery_kwh=5)
    ac = _resolve(battery_kwh=5, **AC)
    dc_costs, ac_costs = build_costs_dict(dc.cfg, dc), build_costs_dict(ac.cfg, ac)
    params = ac.cost_params
    assert ac_costs["inverter_cost"] == params.inverter_cost_per_kw_nobatt * ac.inverter_ac_capacity_w / 1000
    assert ac_costs["battery_inverter_cost"] == pytest.approx(120.0 * 3.0, rel=1e-15)
    assert ac_costs["battery_cost"] == dc_costs["battery_cost"]
    assert ac_costs["replacement_cost_each"] == dc_costs["replacement_cost_each"] + ac_costs["battery_inverter_cost"]


@pytest.mark.parametrize("coupling, inverter", [({}, 0.0), (AC, 360.0)], ids=["dc", "ac"])
def test_battery_replacement_cost_prices_one_replacement(coupling, inverter):
    resolved = _resolve(battery_kwh=5, **coupling)
    pack = replacement_event_cost(5, resolved.cost_params.battery_cost_per_kwh)
    assert build_costs_dict(resolved.cfg, resolved)["replacement_cost_each"] == pack + inverter
    for price in (4321.0, 0.0):
        priced = _resolve(battery_kwh=5, battery_replacement_cost=price, **coupling)
        assert build_costs_dict(priced.cfg, priced)["replacement_cost_each"] == price


@pytest.mark.parametrize("value", [-1.0, float("inf"), True, "calculate"])
def test_battery_replacement_cost_must_be_a_finite_non_negative_number(value):
    with pytest.raises((TypeError, ValueError), match="battery_replacement_cost"):
        _resolve(battery_kwh=5, battery_replacement_cost=value)


# --- results -----------------------------------------------------------------


# --- currency and revaluation ------------------------------------------------


def _usd(keys):
    return {key: 1.0 for key in keys}


def test_a_non_eur_ac_run_refuses_a_eur_default_pv_inverter_price():
    needed = default_amount_cost_keys(tariff=False, battery=True, coupling="ac")
    base = {**BASE, "cost_preset": None, "currency": "USD", "battery_kwh": 5, **AC}
    costs = {**_usd(needed), "battery_inverter_cost_per_kw": 120.0}
    resolve_app_config({**base, "costs": costs})
    missing = {key: value for key, value in costs.items() if key != "inverter_cost_per_kw_simple"}
    with pytest.raises(ValueError, match="inverter_cost_per_kw_simple would come from the built-in EUR defaults"):
        resolve_app_config({**base, "costs": missing})


def test_revalue_changes_the_replacement_price_and_refuses_it_across_currencies():
    with offline_weather():
        app = App({**BASE, "battery_kwh": 5, "battery_eol_percentage": 0.97, "battery_replacement_cost": 4321.0})
        app.simulate()
        result = app.result()
        assert result["battery_replacements"] > 0
        revalued = app.revalue({"battery_replacement_cost": 1000.0})
        assert revalued["battery_replacements"] == result["battery_replacements"]
        assert revalued["battery_replacement_cost_npv"] == pytest.approx(
            result["battery_replacement_cost_npv"] * 1000.0 / 4321.0, abs=0.02
        )
        usd = {
            "currency": "USD",
            "cost_preset": None,
            "costs": _usd(default_amount_cost_keys(tariff=False, battery=True)),
        }
        with pytest.raises(ValueError, match="battery_replacement_cost is an amount in EUR"):
            app.revalue(usd)
        restated = app.revalue({**usd, "battery_replacement_cost": 5000.0})
        assert restated["battery_replacements"] == result["battery_replacements"]


def test_the_ac_cable_carries_the_pv_inverter_output_alone():
    # Beside an AC-coupled battery the PV inverter and its cable convert as
    # in a PV-only run (ADR 0004 C3), so the cable loss is the PV-only one.
    cable = {"ac_cable": {"length_m": 30, "cross_section_mm2": 2.5, "phases": 1, "voltage_v": 230}}
    pv_only = _result({"battery_kwh": 0, **cable})["pv_loss_waterfall"]["inverter"]["ac_cable"]
    ac = _result({"battery_kwh": 5, **AC, **cable})["pv_loss_waterfall"]
    assert ac["energy_balance"]["ac_delivery"]["pv_to_battery_kwh"] > 0.0
    assert ac["inverter"]["ac_cable"]["loss_kwh"] == pv_only["loss_kwh"] > 0.0

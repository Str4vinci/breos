"""Configuration rules for stationary storage export."""

import numpy as np
import pytest

from breos.app_config import resolve_app_config
from tests.offline_app import revalue_offline, simulate_offline
from tests.test_vehicle_v2g_config import EXPORT, SITE, V2G

DISCHARGE = {"mode": "discharge_only", "discharge_periods": ["peak"], "export_periods": ["peak"]}
TARGET = {
    **DISCHARGE,
    "mode": "fixed_target",
    "charge_periods": ["off_peak"],
    "target_usable_fraction": 0.8,
    "grid_charge_efficiency": 0.95,
}


def config(smart=DISCHARGE, **overrides):
    return {**SITE, "battery_kwh": 5, "smart_charging": smart, "export": EXPORT, **overrides}


@pytest.mark.parametrize("smart", [DISCHARGE, TARGET])
def test_stationary_export_resolves_the_floor_and_prices(smart):
    resolved = resolve_app_config(config(smart, battery_min_soc=0.15))
    assert resolved.smart_charging.export_periods == ("peak",)
    assert resolved.smart_charging.export_min_soc == 0.15
    assert resolved.export.price("peak") == 0.22
    raised = resolve_app_config(config({**smart, "export_min_soc": 0.3}, battery_min_soc=0.15))
    assert raised.smart_charging.export_min_soc == 0.3


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        (config({**DISCHARGE, "export_min_soc": 0.05}, battery_min_soc=0.1), "must be between"),
        (config({**DISCHARGE, "export_periods": ["off_peak"]}), "must lie within"),
        (config({**TARGET, "export_periods": ["off_peak"]}), "must be disjoint"),
        (config(export=None), r"smart_charging.export_periods.*needs.*\[export\].prices"),
        (
            config({"mode": "discharge_only", "discharge_periods": ["peak"], "export_min_soc": 0.4}),
            "needs.*export_periods",
        ),
        (
            config(
                vehicle={**V2G, "charge_periods": ["peak"], "export_periods": ["off_peak"]},
                export={"prices": {"all": 0.22}},
            ),
            "both smart_charging.export_periods and vehicle.charge_periods: peak",
        ),
    ],
)
def test_stationary_export_refuses_incoherent_controls(settings, error):
    with pytest.raises(ValueError, match=error):
        resolve_app_config(settings)


@pytest.mark.parametrize("coupling", ["ac", "dc"])
def test_only_the_hybrid_cable_carries_battery_exports(coupling):
    cable = {"length_m": 25, "cross_section_mm2": 4, "phases": 1, "voltage_v": 230}
    cfg = config(dict(TARGET), projection_years=1, resolution="15min", ac_cable=cable, battery_coupling=coupling)
    if coupling == "ac":
        cfg["smart_charging"].pop("grid_charge_efficiency")
        cfg.update(
            battery_inverter_ac_rating_kw=2.5,
            battery_inverter_efficiency=0.94,
            costs={"battery_inverter_cost_per_kw": 120},
        )
    app = simulate_offline(cfg)
    frame = app.timeseries()
    assert frame.Battery_AC_Export.sum() > 0
    net = frame.PV_AC_To_Load + frame.PV_AC_Export
    net += frame.Battery_AC_To_Load + frame.Battery_AC_Export if coupling == "dc" else frame.PV_AC_To_Battery
    k = app._resolved.ac_cable.loss_coefficient_per_w
    gross = 2 * net / (1 + np.sqrt(1 - 4 * k * net))
    assert app.result()["pv_loss_waterfall"]["inverter"]["ac_cable"]["loss_kwh"] == round((gross - net).sum() / 4000, 2)


def test_app_reports_the_stationary_margin_at_the_revalued_export_price():
    app = simulate_offline(config(TARGET, battery_rte=0.9, inverter_efficiency=0.96, projection_years=1))
    table = app.result()["provenance"]["smart_charging"]["export_margin_table"]
    assert table == [
        {
            "season": None,
            "export_period": "peak",
            "charge_period": "off_peak",
            "export_price": 0.22,
            "import_price": 0.10,
            "margin": pytest.approx(0.22 * 0.95 * 0.9 * 0.96 - 0.10),
        }
    ]
    with pytest.warns(UserWarning, match="No pair of smart_charging.export_periods.*positive margin"):
        revalued = revalue_offline(app, {"export": {"prices": {"peak": 0.08}}})
    margin = revalued["provenance"]["smart_charging"]["export_margin_table"][0]
    assert margin["export_price"] == 0.08
    assert margin["margin"] == pytest.approx(0.08 * 0.95 * 0.9 * 0.96 - 0.10)


def test_the_margin_uses_the_efficiency_of_the_inverters_table():
    inverter = {"nominal_power_w": 4000, "inverter_efficiency": 0.8, "mppts": [{}]}
    strings = {
        "inverters": [inverter],
        "pv_strings": [{"inverter": 0, "mppt": 0, "array": 0, "modules": 8}],
        "electrical_environment": {"min_design_temp_c": -5, "max_ambient_temp_c": 40},
    }
    resolved = resolve_app_config(config(TARGET, battery_rte=0.9, n_modules=8, **strings))
    assert resolved.smart_charging.export_margins[0].margin == pytest.approx(0.22 * 0.95 * 0.9 * 0.8 - 0.10)

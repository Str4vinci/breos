"""Configuration rules for stationary storage export."""

import pytest

from breos import App
from breos.app_config import resolve_app_config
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
        (config({**DISCHARGE, "export_min_soc": 0.95}, battery_max_soc=0.9), "must be between"),
        (config({**DISCHARGE, "export_periods": ["off_peak"]}), "must lie within"),
        (config({**TARGET, "export_periods": ["off_peak"]}), "must be disjoint"),
        (config({"mode": "disabled", "export_periods": ["peak"]}), "disabled.*takes no other keys"),
        (config({**TARGET, "mode": "daily_persistence"}), "daily_persistence.*does not take"),
        (config(export=None), r"smart_charging.export_periods.*needs.*\[export\].prices"),
        (config(export={"prices": {"off_peak": 0.2}}), r"smart_charging.export_periods.*does not price"),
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


def test_configured_battery_export_is_refused_at_simulation_until_dispatch_exists():
    app = App(config())
    with pytest.raises(ValueError, match="stationary battery export dispatch"):
        app.simulate()

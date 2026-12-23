"""The battery and inverter App, Monte Carlo and the optimizer build are built once (#179)."""

import math

from breos.app_config import resolve_app_config
from breos.projection import build_battery_config

BASE = {
    "location": "porto",
    "n_modules": 7,
    "annual_consumption_kwh": 3500,
    "battery_kwh": 6.5,
    "cost_preset": "residential_pt",
    "inverter_loading_ratio": 1.4,
    "battery_rte": 0.9,
    "battery_min_soc": 0.15,
    "battery_max_soc": 0.95,
    "battery_power_limit_c_rate": 0.5,
    "enable_resistance_fade": True,
}


def test_battery_config_comes_from_the_config():
    resolved = resolve_app_config(BASE)

    battery = build_battery_config(resolved.cfg, resolved, initial_soh=93.5)

    assert battery.nominal_energy_wh == 6500
    assert battery.initial_soh == 93.5
    assert battery.charge_efficiency == battery.discharge_efficiency == math.sqrt(0.9)
    assert (battery.min_soc, battery.max_soc) == (0.15, 0.95)
    assert battery.inverter_ac_capacity_w == resolved.inverter_ac_capacity_w
    assert battery.enable_replacement and battery.enable_resistance_fade

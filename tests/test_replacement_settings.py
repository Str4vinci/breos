"""Each replacement setting of an App or optimizer config reaches the battery that is simulated."""

import pytest

from breos.app_config import resolve_app_config
from breos.optimization import _build_battery_config_from_spec
from breos.optimization_config import resolve_optimization_config
from breos.projection import build_battery_config

APP = {"location": "porto", "n_modules": 8, "annual_consumption_kwh": 4000, "battery_kwh": 5}
OPTIMIZER = {"location": {"latitude": 41.15, "longitude": -8.61}}


@pytest.mark.parametrize("field", ["enable_replacement", "allow_terminal_replacement"])
def test_the_text_false_does_not_switch_replacement_on(field):
    with pytest.raises(TypeError, match="must be true or false"):
        resolve_app_config({**APP, f"battery_{field}": "false"})


def test_a_fraction_of_a_year_reaches_the_battery():
    resolved = resolve_app_config({**APP, "battery_replacement_min_remaining_years": 1.5})
    assert build_battery_config(resolved.cfg, resolved, initial_soh=100.0).replacement_min_remaining_years == 1.5
    table = {"replacement_min_remaining_years": 1.5}
    battery = resolve_optimization_config({**OPTIMIZER, "battery": table})["battery"]
    spec = _build_battery_config_from_spec(battery, nominal_energy_wh=5000.0)
    assert spec.replacement_min_remaining_years == 1.5

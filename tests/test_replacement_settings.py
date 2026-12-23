"""Each replacement setting of an App or optimizer config reaches the battery that is simulated."""

import pytest

from breos.app_config import resolve_app_config
from breos.optimization import _build_battery_config_from_spec
from breos.optimization_config import resolve_optimization_config
from breos.projection import build_battery_config

APP = {"location": "porto", "n_modules": 8, "annual_consumption_kwh": 4000, "battery_kwh": 5}
OPTIMIZER = {"location": {"latitude": 41.15, "longitude": -8.61}}
SHARED = [
    ("allow_terminal_replacement", False),
    ("replacement_min_remaining_years", 1.5),
    ("skipped_replacement_action", "retire"),
]


@pytest.mark.parametrize(("field", "value"), [*SHARED, ("enable_replacement", False)])
def test_the_app_key_reaches_the_battery(field, value):
    resolved = resolve_app_config({**APP, f"battery_{field}": value})
    assert getattr(build_battery_config(resolved.cfg, resolved, initial_soh=100.0), field) == value


@pytest.mark.parametrize("field", ["enable_replacement", "allow_terminal_replacement"])
def test_the_text_false_does_not_switch_replacement_on(field):
    with pytest.raises(TypeError, match="must be true or false"):
        resolve_app_config({**APP, f"battery_{field}": "false"})


@pytest.mark.parametrize(("field", "value"), SHARED)
def test_the_optimizer_key_reaches_the_battery(field, value):
    battery = resolve_optimization_config({**OPTIMIZER, "battery": {field: value}})["battery"]
    assert getattr(_build_battery_config_from_spec(battery, nominal_energy_wh=5000.0), field) == value

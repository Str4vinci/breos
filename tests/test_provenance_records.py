"""Provenance describes what the model did, and the recorded config replays (#215)."""

import sys
from pathlib import Path

import pytest

from breos import App
from breos.app_config import default_module_key
from breos.cli import _resolved_config_summary

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "parity"))

from app_parity import flatten  # noqa: E402

_SINGLE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 4000,
    "battery_kwh": 5,
    "resolution": "15min",
    "projection_years": 2,
}
_ARRAYS = {
    "location": "porto",
    "annual_consumption_kwh": 4000,
    "battery_kwh": 5,
    "projection_years": 2,
    "pv_arrays": [{"modules": 4, "tilt": 30, "azimuth": 90}, {"modules": 4, "tilt": 30, "azimuth": 270}],
}


def _run(config):
    app = App(config)
    app.simulate()
    return app.result()


@pytest.mark.usefixtures("_patch_weather")
@pytest.mark.parametrize("config", [_SINGLE, _ARRAYS], ids=["single", "pv_arrays"])
def test_recorded_config_names_a_module_app_accepts_and_replays(config):
    result = _run(config)
    recorded = result["provenance"]["resolved_config"]

    # The default module used to be recorded by its display name,
    # "Suntech_STP550S-C72/Vmh", which App rejects.
    assert recorded["pv_module"] == default_module_key()
    assert _resolved_config_summary(config)["pv"]["module"] == default_module_key()

    replayed = flatten(_run(recorded))
    original = flatten(result)
    # A replayed location is a coordinate dict, so it carries no preset name.
    ignored = ("provenance.execution", "provenance.resolved_config.location.preset")
    differing = [key for key in original if not key.startswith(ignored) and original[key] != replayed.get(key)]
    assert not differing, differing[:10]

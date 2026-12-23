"""The per-step instruction contract of the dispatch step (ADR 0002, #178)."""

import numpy as np
import pytest

from breos.dispatch_instructions import DispatchInstructions


def _instructions(**overrides):
    fields = {
        "discharge_allowed": [True, False, False],
        "reserve_fraction": [0.0, 0.0, 0.2],
        "grid_target_fraction": [np.nan, 0.5, np.nan],
        "grid_charge_efficiency": 0.95,
        "grid_import_limit_w": 4000.0,
    }
    return DispatchInstructions(**{**fields, **overrides})


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"reserve_fraction": [0.0, 1.5, 0.0]}, ValueError, "'reserve_fraction' must be between 0 and 1"),
        ({"reserve_fraction": [-0.1, 0.0, 0.0]}, ValueError, "'reserve_fraction' must be between 0 and 1"),
        ({"grid_target_fraction": [np.nan, 1.1, np.nan]}, ValueError, "'grid_target_fraction' must be between"),
        (
            {"grid_target_fraction": [0.5, 0.5, np.nan]},
            ValueError,
            r"Step 0 both allows discharge.*reserve_fraction must be >= grid_target_fraction",
        ),
        ({"grid_charge_efficiency": 0.0}, ValueError, "'grid_charge_efficiency' must be between 0"),
        ({"grid_charge_efficiency": 1.01}, ValueError, "'grid_charge_efficiency' must be between 0"),
        ({"grid_import_limit_w": -5.0}, ValueError, "'grid_import_limit_w' must be greater than 0"),
    ],
)
def test_instructions_reject_invalid_steps(overrides, error, message):
    with pytest.raises(error, match=message):
        _instructions(**overrides)

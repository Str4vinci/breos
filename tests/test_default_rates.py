"""One default discount and inflation rate for every entry point (ADR 0003 E6)."""

import inspect

from breos.app_config import DEFAULTS, resolve_app_config
from breos.economics import (
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_INFLATION_RATE,
    CostParams,
    calculate_lcoe_from_projection,
    cost_analysis_projection,
    cost_params_from_config,
)


def test_every_entry_point_defaults_to_the_one_set():
    assert (DEFAULT_DISCOUNT_RATE, DEFAULT_INFLATION_RATE) == (0.03, 0.02)
    params = CostParams()
    assert (params.discount_rate, params.inflation_rate) == (0.03, 0.02)
    from_config = cost_params_from_config({}, {})
    assert (from_config.discount_rate, from_config.inflation_rate) == (0.03, 0.02)
    assert (DEFAULTS["discount_rate"], DEFAULTS["inflation_rate"]) == (0.03, 0.02)
    projection = inspect.signature(cost_analysis_projection).parameters
    assert (projection["discount_rate"].default, projection["inflation_rate"].default) == (0.03, 0.02)
    assert inspect.signature(calculate_lcoe_from_projection).parameters["discount_rate"].default == 0.03


def test_an_explicit_zero_is_used_as_given():
    params = cost_params_from_config({}, {"discount_rate": 0.0, "inflation_rate": 0.0})
    assert (params.discount_rate, params.inflation_rate) == (0.0, 0.0)
    resolved = resolve_app_config(
        {
            "location": "porto",
            "n_modules": 4,
            "annual_consumption_kwh": 3000,
            "discount_rate": 0.0,
            "inflation_rate": 0.0,
        }
    )
    assert (resolved.cfg["discount_rate"], resolved.cfg["inflation_rate"]) == (0.0, 0.0)
    assert (resolved.cost_params.discount_rate, resolved.cost_params.inflation_rate) == (0.0, 0.0)

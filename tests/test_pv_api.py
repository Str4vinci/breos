"""PV production API gaps: empty multi-array systems and AC loss overrides (#220)."""

import numpy as np
import pandas as pd
import pytest
from pvlib.location import Location

from breos.solar import (
    calculate_multi_array_production,
    calculate_pv_production_ac,
    calculate_pv_production_dc,
    dc_to_ac,
)

_LOCATION = Location(41.15, -8.61, tz="UTC")


@pytest.mark.parametrize("freq", ["h", "15min"])
def test_empty_multi_array_system_is_zero_on_the_same_grid(synthetic_weather, synthetic_weather_15min, freq):
    weather = synthetic_weather if freq == "h" else synthetic_weather_15min
    empty = calculate_multi_array_production(weather, _LOCATION, [{"modules": 0}], freq=freq)
    one = calculate_multi_array_production(weather, _LOCATION, [{"modules": 2}], freq=freq)

    assert empty.index.equals(one.index)
    assert (empty == 0.0).all()


def test_a_resolution_mismatch_is_refused_with_and_without_modules(synthetic_weather):
    # An empty system once kept the weather's hourly index at freq="15min".
    for modules in (0, 2):
        with pytest.raises(ValueError, match="must step evenly"):
            calculate_multi_array_production(synthetic_weather, _LOCATION, [{"modules": modules}], freq="15min")


def test_ac_production_keeps_its_positional_parameters(synthetic_weather, pv_params):
    # loss_overrides is appended, so a positional transposition model still
    # binds to transposition_model.
    args = (synthetic_weather, _LOCATION, 35, 180, 4, pv_params, "h", 0.0, None, None, 1.25, 0.96)
    positional = calculate_pv_production_ac(*args, "isotropic")
    keyword = calculate_pv_production_ac(*args, transposition_model="isotropic")

    pd.testing.assert_series_equal(positional, keyword)


def test_zero_module_array_contributes_nothing(synthetic_weather):
    arrays = [{"modules": 2, "tilt": 30, "azimuth": 180}]
    with_empty = calculate_multi_array_production(synthetic_weather, _LOCATION, [*arrays, {"modules": 0}])
    alone = calculate_multi_array_production(synthetic_weather, _LOCATION, arrays)

    pd.testing.assert_series_equal(with_empty, alone)


def test_negative_module_count_raises(synthetic_weather):
    with pytest.raises(ValueError, match="Array 2: modules must be zero or positive, got -1"):
        calculate_multi_array_production(synthetic_weather, _LOCATION, [{"modules": 2}, {"modules": -1}])


def test_ac_production_forwards_loss_overrides(synthetic_weather, pv_params):
    kwargs = dict(weather_data=synthetic_weather, location=_LOCATION, tilt=35, surface_azimuth=180, n_modules=4)
    overrides = {"soiling": 0.0, "shading": 0.0}

    ac = calculate_pv_production_ac(**kwargs, pv_params=pv_params, loss_overrides=overrides)
    dc = calculate_pv_production_dc(**kwargs, pv_params=pv_params, loss_overrides=overrides)
    default_ac = calculate_pv_production_ac(**kwargs, pv_params=pv_params)

    np.testing.assert_array_equal(ac.to_numpy(), dc_to_ac(dc, 4 * pv_params.Mpp, 1.25, 0.96).to_numpy())
    assert ac.sum() > default_ac.sum()


@pytest.mark.parametrize(
    ("top_level", "array_choice", "alone"),
    [
        ({"albedo": 0.2}, {"surface_type": "snow"}, {"surface_type": "snow"}),
        ({"surface_type": "grass"}, {"albedo": 0.65}, {"albedo": 0.65}),
    ],
)
@pytest.mark.parametrize("tracking", [{}, {"tracking": "single_axis"}])
def test_an_arrays_ground_choice_replaces_the_inherited_one(
    synthetic_weather, top_level, array_choice, alone, tracking
):
    # albedo and surface_type are alternatives: an array that sets one must not
    # also inherit the other from the top level, which raised at simulation.
    arrays = [{"modules": 2, "tilt": 30, "azimuth": 180, **tracking, **array_choice}]
    inherited = calculate_multi_array_production(synthetic_weather, _LOCATION, arrays, **top_level)
    own = calculate_multi_array_production(
        synthetic_weather, _LOCATION, [{"modules": 2, "tilt": 30, "azimuth": 180, **tracking}], **alone
    )
    pd.testing.assert_series_equal(inherited, own)

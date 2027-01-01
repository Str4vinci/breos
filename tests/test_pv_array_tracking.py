"""pv_arrays inherit and validate tracker settings like the top level (#167)."""

import numpy as np
import pandas as pd
import pytest

from breos.app import App
from breos.pv.tracker_shading import DualAxisLayout
from breos.solar import _PVArray, calculate_array_breakdowns

BASE = {"location": "porto", "annual_consumption_kwh": 3000, "projection_years": 1}
SINGLE_AXIS = {"tracking": "single_axis", "max_angle": 20.0}


def _dc_kwh(config: dict) -> float:
    app = App({**BASE, **config})
    app.simulate()
    return app.result()["pv_dc_generation_kwh"]


def test_arrays_inherit_top_level_tracking(_patch_weather):
    top_level = _dc_kwh({**SINGLE_AXIS, "n_modules": 10})
    one_array = _dc_kwh({**SINGLE_AXIS, "pv_arrays": [{"modules": 10}]})
    fixed = _dc_kwh({"n_modules": 10})

    # On develop the array ran fixed-tilt, matching `fixed`.
    assert one_array == pytest.approx(top_level, rel=1e-12)
    assert one_array != pytest.approx(fixed, rel=1e-3)


def test_arrays_inherit_top_level_tracker_geometry(_patch_weather):
    narrow = _dc_kwh({**SINGLE_AXIS, "pv_arrays": [{"modules": 10, "tracking": "single_axis"}]})
    default_angle = _dc_kwh({"pv_arrays": [{"modules": 10, "tracking": "single_axis"}]})

    # On develop the array ignored the top-level 20 degree limit and used 60.
    assert narrow == pytest.approx(_dc_kwh({**SINGLE_AXIS, "n_modules": 10}), rel=1e-12)
    assert narrow != pytest.approx(default_angle, rel=1e-3)


def test_resolved_array_reports_its_tracking_mode(_patch_weather):
    app = App({**BASE, **SINGLE_AXIS, "pv_arrays": [{"modules": 6}, {"modules": 4, "tracking": "fixed"}]})
    app.simulate()
    tracker, fixed = app.result()["pv_arrays"]

    assert tracker["tracking"] == "single_axis"
    assert tracker["max_angle"] == 20.0
    assert tracker["backtrack"] is True
    assert fixed["tracking"] == "fixed"
    assert "max_angle" not in fixed


@pytest.mark.parametrize(
    "settings,error,match",
    [
        ({"max_angle": "60"}, TypeError, "'max_angle' must be a finite number"),
        ({"max_angle": -500}, ValueError, "'max_angle' must be between 0 and 90"),
        ({"axis_tilt": 400}, ValueError, "'axis_tilt' must be between 0 and 90"),
        ({"axis_azimuth": 400}, ValueError, "'axis_azimuth' must be between 0 and 360"),
        ({"cross_axis_tilt": 95}, ValueError, "'cross_axis_tilt' must be between -90 and 90"),
        ({"dual_axis_max_tilt": 120}, ValueError, "'dual_axis_max_tilt' must be between 0 and 90"),
        ({"backtrack": "no"}, TypeError, "'backtrack' must be true or false"),
    ],
)
def test_top_level_tracker_settings_are_validated(settings, error, match):
    with pytest.raises(error, match=match):
        App({**BASE, "n_modules": 10, "tracking": "single_axis", **settings})


@pytest.mark.parametrize(
    "array,error,match",
    [
        (
            {"tracking": "singleaxis"},
            ValueError,
            r"'pv_arrays\[0\]\.tracking' must be one of: fixed, single_axis, dual_axis",
        ),
        ({"backtrack": "no"}, TypeError, r"'pv_arrays\[0\]\.backtrack' must be true or false"),
        ({"max_angle": -500}, ValueError, r"'pv_arrays\[0\]\.max_angle' must be between"),
        ({"tlt": 10}, ValueError, r"Unknown key 'pv_arrays\[0\]\.tlt'"),
    ],
)
def test_array_entries_are_validated_before_the_weather_fetch(array, error, match):
    with pytest.raises(error, match=match):
        App({**BASE, "pv_arrays": [{"modules": 5, **array}]})


def _rows(gcr=0.5, **settings):
    return _PVArray(1, None, {"gcr": gcr}, tracking="single_axis", backtrack=False, **settings)


def _sun(*zenith_azimuth):
    zenith, azimuth = zip(*zenith_azimuth)
    return pd.DataFrame({"apparent_zenith": zenith, "azimuth": azimuth}, dtype=float)


def test_rows_that_do_not_backtrack_shade_each_other():
    sun = _sun((80, 270), (80, 90), (30, 270), (80, 180), (95, 270))
    # Flat ground, axis north-south, rows at their 60 degree limit: the next row
    # covers 1 - cos(80) / (gcr * cos(80 - 60)) of a row.
    low = 1 - np.cos(np.radians(80)) / (0.5 * np.cos(np.radians(20)))
    np.testing.assert_allclose(_rows().orientation(sun)[2], [low, low, 0, 0, 0], atol=1e-12)
    assert _rows(gcr=0.1).orientation(sun)[2].max() == 0
    # Ground that falls to the west (the right of an axis to the south) puts the
    # western row lower: less shade in the evening, more in the morning.
    west, east = _rows(cross_axis_tilt=5.0).orientation(sun)[2][:2]
    assert west < low < east
    # The sun 2 degrees up in the east is below the plane of that field: the next row covers
    # what its height leaves, not all of the row behind it, and rows far apart cover nothing.
    behind = _sun((88, 90))
    share = 1 - np.sin(np.radians(3)) / np.cos(np.radians(5)) / (0.5 * np.cos(np.radians(28)))
    np.testing.assert_allclose(_rows(cross_axis_tilt=5.0).orientation(behind)[2], [share], atol=1e-12)
    assert _rows(gcr=0.05, cross_axis_tilt=5.0).orientation(behind)[2] == 0


def test_only_single_axis_rows_without_backtracking_shade():
    sun = _sun((80, 270))
    assert _PVArray(1, None, {"gcr": 0.5}, tracking="single_axis").orientation(sun)[2] is None
    assert _PVArray(1, None, {"gcr": 0.5}, tracking="dual_axis").orientation(sun)[2] is None
    assert _PVArray(1, None, {"gcr": 0.5}).orientation(sun)[2] is None


def test_row_shade_is_a_near_shading_loss_and_multiplies_with_a_table(synthetic_weather, porto_location):
    half = {"azimuth_deg": [0, 180], "elevation_deg": [0, 90], "beam_shaded_fraction": [[0.5, 0.5], [0.5, 0.5]]}

    def run(**settings):
        array = {"modules": 1, "tracking": "single_axis", "backtrack": False, **settings}
        return calculate_array_breakdowns(synthetic_weather, porto_location, [array])[0]

    open_rows, dense, table, both = run(gcr=0.01), run(gcr=0.6), run(gcr=0.01, shading=half), run(gcr=0.6, shading=half)
    # The flat shading loss of 3 % stands for the surroundings, so rows leave it.
    assert dense.pvwatts_components_pct["shading"] == open_rows.pvwatts_components_pct["shading"] == 3
    assert open_rows.poa_shaded_dc.sum() == pytest.approx(open_rows.poa_global_dc.sum(), rel=2e-3)
    assert dense.poa_shaded_dc.sum() < 0.98 * dense.poa_global_dc.sum()
    assert both.poa_shaded_dc.sum() < min(dense.poa_shaded_dc.sum(), table.poa_shaded_dc.sum())


def test_the_waterfall_reports_the_row_shade_of_the_arrays_that_have_it(_patch_weather):
    def waterfall(**config):
        app = App({**BASE, **config})
        app.simulate()
        return app.result()["pv_loss_waterfall"]

    rows = {"tracking": "single_axis", "backtrack": False}
    alone = waterfall(n_modules=6, **rows)["near_shading"]
    assert alone["loss_kwh"] > 0 and alone["flat_shading_pct"] == 3
    assert [(a["array"], a["form"], a["tracker_row_gcr"]) for a in alone["arrays"]] == [(0, "tracker_rows", 0.35)]
    # A fixed array beside the tracker adds no near-shading loss.
    mixed = waterfall(pv_arrays=[{"modules": 4}, {"modules": 6, **rows}])
    assert mixed["near_shading"]["loss_kwh"] == pytest.approx(alone["loss_kwh"], abs=0.02)
    assert [a["array"] for a in mixed["near_shading"]["arrays"]] == [1]
    assert waterfall(n_modules=6, tracking="single_axis")["near_shading"] is None


def test_dual_axis_trackers_shade_each_other():
    zenith, azimuth = np.array([80.0, 80.0, 60.0, 95.0]), np.array([270.0, 180.0, 270.0, 270.0])
    pair = DualAxisLayout(width_m=8, height_m=5, trackers_east_west=2, spacing_east_west_m=12)
    # Facing the sun in the west, the western tracker covers 1 - 12 sin(10) / 5 of
    # the eastern one, and nothing covers the western one.
    low = 1 - 12 * np.sin(np.radians(10)) / 5
    np.testing.assert_allclose(pair.shaded_fraction(zenith, azimuth, zenith, azimuth), [low / 2, 0, 0, 0], atol=1e-12)
    # In a line of three, the nearer shadow covers more than the farther one.
    line = DualAxisLayout(width_m=8, height_m=5, trackers_east_west=3, spacing_east_west_m=12)
    np.testing.assert_allclose(line.shaded_fraction(zenith, azimuth, zenith, azimuth)[0], low * 2 / 3, atol=1e-12)


def test_the_shadows_of_several_dual_axis_trackers_count_once():
    # The sun in the south-west: the northern-eastern tracker of four gets the
    # shadow of the diagonal one, and one from the side on its left and its right.
    grid = DualAxisLayout(4, 4, 2, 2, 5, 5)
    move, sin10 = 5 * np.sin(np.radians(45)) / 4, np.sin(np.radians(10))
    beside, diagonal = (1 - move) * (1 - move * sin10), 1 - 2 * move * sin10
    # The side shadows and the diagonal one all start at the bottom edge.
    most = 2 * (1 - move) * (1 - move * sin10) + (2 * move - 1) * diagonal
    sun = np.array([80.0]), np.array([225.0])
    np.testing.assert_allclose(grid.shaded_fraction(*sun, *sun), (most + 2 * beside) / 4, atol=1e-12)


@pytest.mark.parametrize(
    "layout,match",
    [
        ({"width_m": 8}, "'dual_axis_layout' needs"),
        ({"width_m": 8, "height_m": 5, "trackers_east_west": 2}, "spacing_east_west_m is needed"),
        ({"width_m": 8, "height_m": 5, "trackers_north_south": 11, "spacing_north_south_m": 9}, "from 1 to 10"),
        ({"width_m": 8, "height_m": 5, "trackers_east_west": 2, "spacing_east_west_m": 6}, "longer edge"),
        ({"width_m": 8, "height_m": 5, "spacing_m": 9}, "spacing_m"),
    ],
)
def test_dual_axis_layouts_are_validated(layout, match):
    with pytest.raises(ValueError, match=match):
        App({**BASE, "n_modules": 10, "tracking": "dual_axis", "dual_axis_layout": layout})


def test_a_dual_axis_layout_reaches_app_and_its_arrays(_patch_weather):
    def result(**config):
        app = App({**BASE, "tracking": "dual_axis", **config})
        app.simulate()
        return app.result()

    layout = {"width_m": 8, "height_m": 5, "trackers_east_west": 2, "spacing_east_west_m": 9}
    alone, pair = result(n_modules=10), result(n_modules=10, dual_axis_layout=layout)
    array = result(pv_arrays=[{"modules": 10, "dual_axis_layout": layout}])
    assert alone["pv_loss_waterfall"]["near_shading"] is None
    assert pair["pv_dc_generation_kwh"] < alone["pv_dc_generation_kwh"]
    assert array["pv_dc_generation_kwh"] == pytest.approx(pair["pv_dc_generation_kwh"], rel=1e-12)
    for shaded in (pair, array):
        (entry,) = shaded["pv_loss_waterfall"]["near_shading"]["arrays"]
        assert (entry["form"], entry["dual_axis_layout"]) == ("dual_axis_layout", layout)


@pytest.mark.parametrize(
    "change",
    [
        {"trackers_east_west": 0},
        {"width_m": float("nan")},
        {"spacing_east_west_m": float("inf")},
        {"trackers_north_south": True},
        {"height_m": True},
        {"spacing_east_west_m": np.True_},
    ],
)
def test_a_layout_built_in_python_is_checked_too(change):
    with pytest.raises(ValueError, match=next(iter(change))):
        DualAxisLayout(**{"width_m": 4, "height_m": 4, "trackers_east_west": 2, "spacing_east_west_m": 5, **change})

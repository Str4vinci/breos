"""Panels evaluated on a prepared site give each panel's power on its own: its bytes, or to rounding when compiled."""

import copy
import dataclasses
import inspect
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pvlib.location import Location

import breos
from breos._numba_dispatch import numba_available
from breos.pv.model_options import PV_MODEL_DEFAULTS
from breos.pv.shading import ShadingTable
from breos.pv_modules import MODULES, get_module
from breos.solar import calculate_array_breakdowns

PORTO = Location(41.15, -8.61, tz="UTC", altitude=100)
MODULE = "Suntech_STP550S_STC"
BIFACIAL = {"bifacial_model": "infinite_sheds", "gcr": 0.4, "pvrow_height": 1.0, "pvrow_pitch": 5.0}
CLEAR = {"azimuth_deg": [0], "elevation_deg": [0], "beam_shaded_fraction": [[0.0]]}


def _table(seed):
    rng = np.random.default_rng(seed)
    return {
        "azimuth_deg": list(range(0, 360, 30)),
        "elevation_deg": [0, 15, 30, 60],
        "beam_shaded_fraction": rng.random((4, 12)).round(3).tolist(),
        "sky_view_factor": 0.7 + 0.05 * seed,
    }


PANELS = [_table(1), CLEAR, _table(2), ShadingTable.from_mapping(_table(3))]


def _alone(weather, shading, freq="h", tilt=30, azimuth=170, module=MODULE, **options):
    array = {"modules": 1, "tilt": tilt, "azimuth": azimuth, "module": module, "shading": shading}
    return calculate_array_breakdowns(weather, PORTO, [array], freq=freq, **options)[0].dc_after_losses.to_numpy()


@pytest.fixture
def roof(synthetic_weather):
    return breos.prepare_site(synthetic_weather, PORTO).orientation(tilt=30, azimuth=170, module=MODULE)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"diffuse_iam": "none"},
        *({"transposition_model": name} for name in ("isotropic", "haydavies", "perez-driesse", "reindl")),
        {"model_perez": "france1988", "iam_model": "physical", "albedo": 0.6},
        {"iam_model": "martin_ruiz", "surface_type": "snow"},
        *({"temperature_model": name} for name in ("sapm-close-mount-glass-glass", "pvsyst-insulated")),
        {"temperature_model": "noct-sam", "module": "With_NOCT"},
        {"module": "Generic_600W_Bifacial", **BIFACIAL},
        {"module": "Generic_600W_Bifacial", "transposition_model": "haydavies", "albedo": 0.6, **BIFACIAL},
        {"loss_overrides": {"shading": 1.5, "soiling": 4.0}},
        {"loss_overrides": {"wiring": 0.0}},
    ],
)
def test_each_row_is_the_panel_alone(synthetic_weather, monkeypatch, options):
    monkeypatch.setitem(MODULES, "With_NOCT", dataclasses.replace(get_module(MODULE), NOCT=45.0))
    roof = breos.prepare_site(synthetic_weather, PORTO).orientation(
        **{"tilt": 30, "azimuth": 170, "module": MODULE, **options}
    )
    power = roof.evaluate(PANELS, execution_backend="python")
    assert power.shape == (len(PANELS), len(synthetic_weather))
    assert power.max() > 100.0
    for row, shading in zip(power, PANELS, strict=True):
        assert row.tobytes() == _alone(synthetic_weather, shading, **options).tobytes()
    if numba_available():
        np.testing.assert_allclose(roof.evaluate(PANELS, execution_backend="numba"), power, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("solar_position", ["interval-start", "mid-interval"])
def test_each_row_is_the_panel_alone_at_15_minutes(synthetic_weather_15min, solar_position):
    site = breos.prepare_site(synthetic_weather_15min, PORTO, resolution="15min", solar_position=solar_position)
    for tilt, azimuth in ((0, 180), (90, 90.5)):
        power = site.orientation(tilt=tilt, azimuth=azimuth, module=get_module(MODULE)).evaluate(
            PANELS[:2], execution_backend="python"
        )
        for row, shading in zip(power, PANELS, strict=False):
            alone = _alone(synthetic_weather_15min, shading, "15min", tilt, azimuth, solar_position=solar_position)
            assert row.tobytes() == alone.tobytes()


def test_the_result_does_not_depend_on_order_threads_or_pickling(synthetic_weather, roof):
    expected = [row.tobytes() for row in roof.evaluate(PANELS)]
    other = breos.prepare_site(synthetic_weather, PORTO).orientation(tilt=10, azimuth=90)
    order = [3, 0, 0, 2, 1, 3]

    def one(i):
        other.evaluate([PANELS[i]])
        return roof.evaluate([PANELS[i]])[0].tobytes()

    assert [one(i) for i in order] == [expected[i] for i in order]
    for threads in (4, 8):
        with ThreadPoolExecutor(threads) as pool:
            assert list(pool.map(one, order * 3)) == [expected[i] for i in order] * 3
    for copied in (pickle.loads(pickle.dumps(roof)), copy.deepcopy(roof)):
        assert [row.tobytes() for row in copied.evaluate(PANELS)] == expected


def test_a_prepared_object_does_not_change(synthetic_weather):
    weather, module = synthetic_weather.copy(), copy.copy(get_module(MODULE))
    weather.attrs["note"] = lambda: "does not pickle"
    expected = _alone(synthetic_weather, PANELS[0]).tobytes()
    site = breos.prepare_site(weather, PORTO)
    weather.iloc[:, :] = 0.0
    roof = pickle.loads(pickle.dumps(site)).orientation(tilt=30, azimuth=170, module=module)
    module.T_Pmax_pct *= 2
    power = roof.evaluate(PANELS[:1], execution_backend="python")
    assert power.tobytes() == expected
    power[:] = 0.0
    assert roof.evaluate(PANELS[:1], execution_backend="python").tobytes() == expected

    for prepared in (site, roof):
        with pytest.raises(AttributeError):
            prepared.tilt = 10
    for kept in (roof, pickle.loads(pickle.dumps(roof))):
        oriented = kept._oriented
        for array in (
            oriented.poa_global,
            oriented.front_effective_irradiance,
            *oriented.shading_parts,
            oriented.iam.beam,
        ):
            with pytest.raises(ValueError, match="read-only"):
                array[0] = 1.0


SHARED = {
    "azimuth_deg": np.arange(0, 361, 45),
    "elevation_deg": [0, 20, 60],
    "beam_shaded_fraction": np.random.default_rng(5).random((3, 3, 9)),
    "sky_view_factor": [0.6, 1, 0.8],
}
SHARED["beam_shaded_fraction"][..., -1] = SHARED["beam_shaded_fraction"][..., 0]


def test_tables_on_shared_axes_give_what_a_list_of_them_gives(roof):
    def one(i, view):
        axes = {key: list(SHARED[key]) for key in ("azimuth_deg", "elevation_deg")}
        return {**axes, "beam_shaded_fraction": SHARED["beam_shaded_fraction"][i].tolist(), "sky_view_factor": view}

    listed = [one(i, view) for i, view in enumerate(SHARED["sky_view_factor"])]
    assert roof.evaluate(SHARED).tobytes() == roof.evaluate(listed).tobytes()
    same_view = roof.evaluate({**SHARED, "sky_view_factor": 0.9})
    assert same_view.tobytes() == roof.evaluate([one(i, 0.9) for i in range(3)]).tobytes()


def _changed(index, value):
    fractions = SHARED["beam_shaded_fraction"].copy()
    fractions[index] = value
    return {"beam_shaded_fraction": fractions}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (_changed((1, 0, 3), 1.1), "values must be numbers from 0 to 1"),
        (_changed((1, 0, 3), np.nan), "values must be numbers from 0 to 1"),
        (_changed((2, 1, 8), 0.0), "first and last columns must match"),
        ({"elevation_deg": [0, 20]}, "one row per elevation_deg"),
        ({"azimuth_deg": [0, 90]}, "one value per azimuth_deg"),
        ({"elevation_deg": [0, 60, 20]}, "'elevation_deg' must increase"),
        ({"sky_view_factor": [0.5, 0.5]}, "one number, or one for each panel"),
        ({"sky_view_factor": 1.5}, "must be a number from 0 to 1"),
        ({"beam_shaded_fraction": np.zeros((3, 3, 9), dtype=bool)}, "must hold numbers"),
        ({"sky_view": 1}, "unknown shading key"),
    ],
)
def test_tables_on_shared_axes_are_checked(roof, changes, message):
    with pytest.raises(ValueError, match=message):
        roof.evaluate({**SHARED, **changes})


def test_a_panel_the_compiled_solver_refuses_goes_to_the_checked_one(roof, monkeypatch):
    pytest.importorskip("numba")
    from breos.pv import _panel_kernel as kernel

    # A step without a finite answer is reported, not returned.
    power = np.empty(1)
    lit = [np.array([value]) for value in (10.0, 1e-10, 300.0, 1.5)]
    assert kernel.module_power(lit[0], lit[1], 0.3, lit[2], lit[3], power)
    for i in (0, 1, 3):
        bad = [np.array([np.nan]) if j == i else value for j, value in enumerate(lit)]
        assert not kernel.module_power(bad[0], bad[1], 0.3, bad[2], bad[3], power)

    expected = roof.evaluate(PANELS, execution_backend="python")
    monkeypatch.setattr(kernel, "module_power", lambda *args: False)
    assert roof.evaluate(PANELS, execution_backend="numba").tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    "tracker",
    [
        {"tracking": "single_axis"},
        {"tracking": "single_axis", "backtrack": False, "gcr": 0.5, "axis_tilt": 5.0, "axis_azimuth": 160.0},
        {"tracking": "single_axis", "backtrack": False, "max_angle": 45.0, "cross_axis_tilt": 4.0},
        {"tracking": "dual_axis", "dual_axis_max_tilt": 60.0},
        {
            "tracking": "dual_axis",
            "dual_axis_layout": {
                "width_m": 8,
                "height_m": 5,
                "trackers_east_west": 2,
                "spacing_east_west_m": 9,
            },
        },
        {"tracking": "single_axis", "module": "Generic_600W_Bifacial", **BIFACIAL},
    ],
)
def test_each_row_is_the_panel_on_its_tracker_alone(synthetic_weather, tracker):
    settings = {"module": MODULE, **tracker}
    site = breos.prepare_site(synthetic_weather, PORTO)
    orientation = pickle.loads(pickle.dumps(site.orientation(**settings)))
    power = orientation.evaluate(PANELS, execution_backend="python")
    for row, shading in zip(power, PANELS, strict=True):
        array = {"modules": 1, "shading": shading, **settings}
        alone = calculate_array_breakdowns(synthetic_weather, PORTO, [array])[0].dc_after_losses.to_numpy()
        assert row.tobytes() == alone.tobytes()
    if numba_available():
        compiled = orientation.evaluate(PANELS, execution_backend="numba")
        np.testing.assert_allclose(compiled, power, rtol=1e-12, atol=1e-9)


def test_no_panels_give_no_rows(synthetic_weather, roof):
    assert roof.evaluate([]).shape == (0, len(synthetic_weather))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"tracking": "single_axis"}, "tilt and azimuth cannot be set with tracking='single_axis'"),
        ({"tilt": None, "azimuth": None, "tracking": "tracker"}, "unknown tracking mode 'tracker'"),
        ({"tilt": None}, "tilt must be one finite number"),
        ({"tilt": np.array([10.0, 20.0])}, "tilt must be one finite number"),
        ({"azimuth": float("nan")}, "azimuth must be one finite number"),
        ({"transposition_model": "peres"}, "Unknown transposition model 'peres'"),
        ({"loss_overrides": {"dust": 1.0}}, "Unknown loss component"),
        ({"bifacial_model": "infinite_sheds"}, "requires PV module bifaciality"),
    ],
)
def test_an_orientation_refuses_what_it_does_not_model(synthetic_weather, changes, message):
    with pytest.raises(ValueError, match=message):
        breos.prepare_site(synthetic_weather, PORTO).orientation(**{"tilt": 30, "azimuth": 170, **changes})


@pytest.mark.parametrize(
    ("shading", "error", "message"),
    [
        (CLEAR, TypeError, "one shading table for each panel"),
        (None, TypeError, "one shading table for each panel"),
        ([CLEAR, {**CLEAR, "sky_view": 1}], ValueError, r"shading\[1\]: unknown shading key"),
        ([CLEAR, None], TypeError, r"shading\[1\] is None; give a panel without shade a table of zeros"),
        ([CLEAR, 0.2], TypeError, r"shading\[1\]: 'shading' must be a table"),
        ([{"azimuth_deg": [0], "elevation_deg": [0], "modules": [{}]}], ValueError, r"shading\[0\] is module_shading"),
    ],
)
def test_evaluate_names_the_panel_whose_shading_it_refuses(roof, shading, error, message):
    with pytest.raises(error, match=message):
        roof.evaluate(shading)


def test_a_site_needs_a_location_and_weather_at_its_resolution(synthetic_weather):
    with pytest.raises(TypeError, match="pvlib Location"):
        breos.prepare_site(synthetic_weather, "porto")
    with pytest.raises(ValueError, match="step evenly"):
        breos.prepare_site(synthetic_weather, PORTO, resolution="15min")


def test_the_model_options_have_the_shared_names_and_defaults():
    parameters = {
        **inspect.signature(breos.prepare_site).parameters,
        **inspect.signature(breos.prepared_site.PreparedSite.orientation).parameters,
    }
    assert {key: parameters[key].default for key in PV_MODEL_DEFAULTS} == dict(PV_MODEL_DEFAULTS)


@pytest.mark.parametrize(
    "setting",
    [{"backtrack": "false"}, {"backtrack": None}, {"gcr": 0.0}, {"gcr": float("nan")}, {"max_angle": -10.0}]
    + [{"tracking": "dual_axis", "dual_axis_max_tilt": 120.0}],
)
def test_the_settings_of_a_tracker_have_the_limits_of_the_app(synthetic_weather, setting):
    site = breos.prepare_site(synthetic_weather, PORTO)
    with pytest.raises((TypeError, ValueError), match=list(setting)[-1]):
        site.orientation(**{"tracking": "single_axis", "backtrack": False, **setting})

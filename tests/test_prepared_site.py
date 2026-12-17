"""Panels evaluated on a prepared site give the bytes of each panel on its own."""

import copy
import dataclasses
import inspect
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pvlib.location import Location

import breos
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
    power = roof.evaluate(PANELS)
    assert power.shape == (len(PANELS), len(synthetic_weather))
    assert power.max() > 100.0
    for row, shading in zip(power, PANELS, strict=True):
        assert row.tobytes() == _alone(synthetic_weather, shading, **options).tobytes()


@pytest.mark.parametrize("solar_position", ["interval-start", "mid-interval"])
def test_each_row_is_the_panel_alone_at_15_minutes(synthetic_weather_15min, solar_position):
    site = breos.prepare_site(synthetic_weather_15min, PORTO, resolution="15min", solar_position=solar_position)
    for tilt, azimuth in ((0, 180), (90, 90.5)):
        power = site.orientation(tilt=tilt, azimuth=azimuth, module=get_module(MODULE)).evaluate(PANELS[:2])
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
    power = roof.evaluate(PANELS[:1])
    assert power.tobytes() == expected
    power[:] = 0.0
    assert roof.evaluate(PANELS[:1]).tobytes() == expected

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


def test_no_panels_give_no_rows(synthetic_weather, roof):
    assert roof.evaluate([]).shape == (0, len(synthetic_weather))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"tracking": "single_axis"}, "prepared orientation is fixed"),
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

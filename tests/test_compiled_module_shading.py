"""The compiled solver of a shaded string alone on its input, against the tabled solver and a scan."""

import copy

import numpy as np
import pytest

pytest.importorskip("numba")

from breos.pv import _shaded_string_kernel as kernel  # noqa: E402
from breos.pv import _shared_input_kernel as shared_kernel  # noqa: E402
from breos.pv.mismatch import ShadedStringCurve  # noqa: E402
from tests import solver_cases  # noqa: E402
from tests.test_module_shading import CHIMNEY, _module_shaded_config  # noqa: E402


def _pair(monkeypatch, seed, diodes, parallel, backends=(False, True)):
    curves = []
    for compiled in backends:
        with monkeypatch.context() as patch:
            patch.setattr(
                solver_cases,
                "ShadedStringCurve",
                lambda *args, compiled=compiled, **kw: ShadedStringCurve(*args, **kw, compiled=compiled),
            )
            curves.append(solver_cases.represented(seed, diodes, parallel, None))
    assert curves[0]._compiled is None and curves[1]._compiled is not None
    return curves


@pytest.mark.parametrize(("diodes", "parallel"), [(3, 1), (3, 2), (6, 1)])
def test_it_finds_at_least_the_tabled_power_within_the_limits(monkeypatch, diodes, parallel):
    tabled, compiled = _pair(monkeypatch, 7, diodes, parallel)
    np.testing.assert_allclose(compiled.v_oc, tabled.v_oc, atol=0.05)
    # The 0.2 ohm cable takes up to 3 to 9 W.
    assert (compiled.mpp_bare - compiled.mpp).max() > 3.0
    for name in ("mpp", "mpp_bare"):
        gain = getattr(compiled, name) - getattr(tabled, name)
        assert -1e-3 <= gain.min() and gain.max() < 1.0
    every = np.ones(len(tabled.mpp), dtype=bool)
    top, amps = tabled.v_oc.max(), tabled.i_mp.max()
    limits = [
        (0.6 * top, 0.7 * top, np.inf),
        (0.0, 0.3 * top, 0.8 * amps),
        (0.0, np.inf, 0.4 * amps),
        (0.8 * top, top, 0.5 * amps),
    ]
    for v_min, v_max, limit in limits:
        reference, _ = tabled.constrained_mpp(every, v_min, v_max, limit)
        power, voltage = compiled.constrained_mpp(every, v_min, v_max, limit)
        assert np.all(power >= reference - 1e-3)
        # Not above the curve: the tabled string passes the same current at that voltage.
        np.testing.assert_allclose(power, voltage * tabled.current(voltage, every), atol=2.5)
        assert np.any((power > 0) & (power < compiled.mpp - 1.0))
        on = power > 0
        assert np.all((voltage[on] >= v_min - 1e-9) & (voltage[on] <= v_max + 1e-9))
        assert np.all(power[on] / voltage[on] <= limit * (1 + 1e-12))


def test_at_one_voltage_it_gives_the_tabled_curve_s_current(monkeypatch):
    # Between 113.6 and 113.9 V some of these steps pass a bypass diode's switch.
    tabled, compiled = _pair(monkeypatch, 2, 3, 1)
    every = np.ones(len(tabled.mpp), dtype=bool)
    for volts in (*np.linspace(20.0, 180.0, 9), *np.linspace(113.6, 113.9, 4)):
        current = tabled.current(np.full(len(every), volts), every)
        power, _ = compiled.constrained_mpp(every, volts, volts, np.inf)
        np.testing.assert_allclose(power, volts * current, atol=3.0)
    one, first = np.ones(1), np.zeros(1, dtype=int)
    for call in (
        lambda: compiled.current(np.full(len(every), 100.0), every),
        lambda: compiled.terminal_voltage(one, first),
        lambda: compiled.table_bounds(one, one, first),
        lambda: compiled.table_bracket(np.full(len(every), 100.0), every),
    ):
        with pytest.raises(ValueError, match="no table"):
            call()


def test_a_non_finite_diode_parameter_is_refused(monkeypatch):
    from breos.solar import IrradianceParts

    known = IrradianceParts.diode_parameters

    def broken(self, *args):
        photo, saturation, series, shunt, diode = known(self, *args)
        return photo, saturation * np.nan, series, shunt, diode

    monkeypatch.setattr(IrradianceParts, "diode_parameters", broken)
    monkeypatch.setattr(ShadedStringCurve, "_uniform_curve", lambda self: None)
    with pytest.raises(ValueError, match="non-finite diode parameters at module_shading"):
        _pair(monkeypatch, 7, 3, 1, backends=(True,))


def test_a_non_finite_parameter_is_reported_at_its_own_step(monkeypatch):
    from breos.solar import IrradianceParts

    known = IrradianceParts.diode_parameters
    seen = {}

    def broken(self, light, rows):
        photo, saturation, series, shunt, diode = known(self, light, rows)
        shunt = np.array(np.broadcast_to(shunt, photo.shape))
        seen["step"] = rows[-1]
        shunt[..., -1] = np.nan
        return photo, saturation, series, shunt, diode

    monkeypatch.setattr(IrradianceParts, "diode_parameters", broken)
    monkeypatch.setattr(ShadedStringCurve, "_uniform_curve", lambda self: None)
    with pytest.raises(ValueError, match="non-finite diode parameters at module_shading") as error:
        _pair(monkeypatch, 7, 3, 1, backends=(True,))
    assert f"step {seen['step']}:" in str(error.value).replace(",", ":")


def test_steps_with_the_same_shade_on_every_module_solve_one_substring(monkeypatch):
    _, compiled = _pair(monkeypatch, 7, 3, 1)
    steps = compiled._compiled
    # Four modules of three substrings each, however many are alike.
    np.testing.assert_array_equal(steps.weight.sum(axis=1), 12.0)
    assert (steps.weight[1] > 1.0).any()


def test_only_units_alike_in_light_and_cells_are_merged():
    light, share = np.zeros((1, 4, 2, 2)), np.zeros((1, 4, 2, 2))
    light[0, :, 0, 0], share[0, :, 0, 0] = [900.0, 900.0, 300.0, 900.0], [0.3, 0.2, 0.3, 0.3]
    np.testing.assert_array_equal(kernel.merge_units(share, light), [[2.0, 1.0, 1.0, 0.0]])
    np.testing.assert_array_equal(light[0, :3, 0, 0], [900.0, 900.0, 300.0])
    np.testing.assert_array_equal(share[0, :3, 0, 0], [0.3, 0.2, 0.3])
    # Alike in the first parallel cell string only.
    light, share = np.full((1, 2, 2, 2), 900.0), np.full((1, 2, 2, 2), 0.3)
    light[0, 1, 1, 1] = 300.0
    np.testing.assert_array_equal(kernel.merge_units(share, light), [[1.0, 1.0]])


def test_a_breakdown_voltage_and_other_layouts_keep_the_tabled_solver(monkeypatch):
    monkeypatch.setattr(solver_cases, "ShadedStringCurve", lambda *a, **k: ShadedStringCurve(*a, **k, compiled=True))
    assert solver_cases.represented(7, 3, 2, -3.0, cases=4)._compiled is None
    assert solver_cases.represented(7, 2, 3, None, cases=4)._compiled is None


def _dc_kwh(config, backend):
    from breos import App

    app = App({**copy.deepcopy(config), "execution_backend": backend})
    app.simulate()
    return app.result()["pv_loss_waterfall"]["energy_balance"]["pv_dc"]["generation_kwh"], app


def test_app_uses_it_with_numba_for_strings_alone_on_their_input(_patch_weather, monkeypatch):
    config = _module_shaded_config("Suntech_STP550S_STC", CHIMNEY)
    calls = []
    solve = kernel.solve_steps
    monkeypatch.setattr(kernel, "solve_steps", lambda *args: calls.append(1) or solve(*args))
    python, _ = _dc_kwh(config, "python")
    assert not calls
    numba, _ = _dc_kwh(config, "numba")
    assert calls
    assert numba == pytest.approx(python, rel=2e-5)
    # Both strings on one input share its voltage, which has a solver of its own.
    calls.clear()
    shared_calls = []
    solve_inputs = shared_kernel.solve_inputs
    monkeypatch.setattr(shared_kernel, "solve_inputs", lambda *args: shared_calls.append(1) or solve_inputs(*args))
    shared = copy.deepcopy(config)
    shared["inverters"][0]["mppts"] = [{"max_input_current_a": 32, "max_short_circuit_current_a": 40, "max_strings": 2}]
    for string in shared["pv_strings"]:
        string["mppt"] = 0
    python, _ = _dc_kwh(shared, "python")
    assert not shared_calls
    numba, _ = _dc_kwh(shared, "numba")
    assert shared_calls and not calls
    assert numba == pytest.approx(python, rel=2e-5)


def test_a_monte_carlo_study_prepares_pv_with_its_own_backend(tmp_path, write_multiyear_weather, monkeypatch):
    from breos.montecarlo import MonteCarloSettings, build_year_cache

    calls = []
    solve = kernel.solve_steps
    monkeypatch.setattr(kernel, "solve_steps", lambda *args: calls.append(1) or solve(*args))
    config = {**_module_shaded_config("Suntech_STP550S_STC", CHIMNEY), "execution_backend": "python"}
    weather = write_multiyear_weather(tmp_path / "weather.csv", years=[2019])
    for backend, compiled in ((None, False), ("numba", True)):
        calls.clear()
        build_year_cache(config, MonteCarloSettings(weather_file=str(weather), execution_backend=backend))
        assert bool(calls) == compiled


def test_two_halves_shaded_evenly_but_differently():
    from breos.pv.shading import ModuleShading
    from breos.pv_modules import get_module
    from tests.cell_reference import half, parts

    module = get_module("Generic_400W")
    assert module.cell_strings_in_parallel == 2
    clear = {"halves": [half(0.0), half(0.0)]}
    split = {"halves": [half(0.1), half(0.7)]}
    entries = [{"substrings": [split, clear, clear]}, *[{"substrings": [clear] * module.bypass_diodes}] * 3]
    shading = ModuleShading.from_mapping({"azimuth_deg": [0], "elevation_deg": [0], "modules": entries})
    light = parts(module)
    tabled, compiled = (
        ShadedStringCurve(shading, light, np.ones(len(light.beam)), 4, compiled=choice) for choice in (False, True)
    )
    # The lone split substring, and the eleven clear ones as one.
    assert sorted(compiled._compiled.weight[0]) == [1.0, 11.0]
    np.testing.assert_allclose(compiled.mpp, tabled.mpp, rtol=2e-4)


def test_a_substring_without_halves_keeps_its_fractions_beside_one_with_halves():
    from breos.pv.shading import ModuleShading
    from breos.pv_modules import get_module
    from tests.cell_reference import half, parts

    module = get_module("Generic_400W")
    grid = {"azimuth_deg": [0], "elevation_deg": [0]}
    limited = {"beam_shaded_fraction": [[0.2]], "limiting_shaded_fraction": [[0.9]]}
    clear = {"beam_shaded_fraction": [[0.0]]}
    halved = {"halves": [half(0.1), half(0.7)]}
    shading = ModuleShading.from_mapping({**grid, "modules": [{"substrings": [limited, halved, clear]}] * 2})
    light = parts(module)
    curve = ShadedStringCurve(shading, light, np.ones(len(light.beam)), 2, compiled=True)
    _, mean, limiting = curve._halves
    np.testing.assert_allclose(mean[0, :, :, 0], [[0.2, 0.2], [0.1, 0.7], [0.0, 0.0]])
    np.testing.assert_allclose(limiting[0, 0, :, 0], 0.9)


def test_a_year_cache_built_for_the_other_backend_is_not_reused(tmp_path, write_multiyear_weather, monkeypatch):
    from breos.montecarlo import MonteCarloSettings, build_year_cache, run_montecarlo

    calls = []
    solve = kernel.solve_steps
    monkeypatch.setattr(kernel, "solve_steps", lambda *args: calls.append(1) or solve(*args))
    config = _module_shaded_config("Suntech_STP550S_STC", CHIMNEY)
    weather = str(write_multiyear_weather(tmp_path / "weather.csv", years=[2019]))
    settings = {
        backend: MonteCarloSettings(
            weather_file=weather, n_runs=1, years_per_run=1, seed=3, collect_yearly=True, execution_backend=backend
        )
        for backend in ("python", "numba")
    }
    for built, used in (("python", "numba"), ("numba", "python")):
        fresh = run_montecarlo(config, settings[used]).yearly
        cache = build_year_cache(config, settings[built])
        before = cache.pv_key
        calls.clear()
        assert run_montecarlo(config, settings[used], year_cache=cache).yearly.equals(fresh)
        assert cache.pv_key != before
        assert bool(calls) == (used == "numba")


def test_app_inputs_prepared_for_one_backend_are_not_reused_for_the_other(_patch_weather):
    from breos.app_inputs import reuse_prepared_inputs

    config = _module_shaded_config("Suntech_STP550S_STC", CHIMNEY)
    with reuse_prepared_inputs():
        for backend, solves in (("python", 0), ("numba", 1), ("python", 0)):
            seen = []
            with pytest.MonkeyPatch.context() as patch:
                solve = kernel.solve_steps
                patch.setattr(kernel, "solve_steps", lambda *args, seen=seen: seen.append(1) or solve(*args))
                _dc_kwh(config, backend)
            assert bool(seen) == bool(solves)

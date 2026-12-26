"""The compiled diode equation of a shaded string, against pvlib and SciPy."""

import numpy as np
import pvlib
import pytest
from scipy.special import wrightomega

pytest.importorskip("numba")

from breos.pv import _shaded_string_kernel as kernel  # noqa: E402


def _module(light, cell_c):
    params = pvlib.pvsystem.calcparams_cec(np.float64(light), cell_c, 0.004, 1.8, 13.0, 1e-10, 300.0, 0.25, 5.0)
    return tuple(float(p) for p in params)


def test_the_wright_omega_function_agrees_with_scipy():
    values = np.concatenate([np.linspace(-600.0, 50.0, 2001), np.geomspace(50.0, 1e14, 200)])
    np.testing.assert_allclose([kernel.wright_omega(y) for y in values], wrightomega(values), rtol=1e-14)


@pytest.mark.parametrize("light", [1e-6, 1.0, 200.0, 1100.0])
@pytest.mark.parametrize("cell_c", [-10.0, 65.0])
def test_the_diode_equation_agrees_with_pvlib(light, cell_c):
    params = _module(light, cell_c)
    short_circuit = kernel.module_short_circuit(*params)
    assert short_circuit == pytest.approx(min(pvlib.pvsystem.i_from_v(0.0, *params), params[0]), rel=1e-12)
    for share in (-1.2, 0.0, 0.5, 0.95, 1.0):
        current = share * short_circuit
        voltage, slope = kernel.module_voltage(current, *params)
        assert voltage == pytest.approx(pvlib.pvsystem.v_from_i(current, *params), abs=1e-9)
        step = 1e-5 * short_circuit
        around = [pvlib.pvsystem.v_from_i(current + d, *params) for d in (-step, step)]
        assert slope == pytest.approx((around[1] - around[0]) / (2 * step), rel=1e-3)


@pytest.mark.parametrize("light", [(1000.0, 1000.0), (1000.0, 200.0), (50.0, 900.0), (0.0, 700.0)])
def test_two_parallel_chains_share_one_voltage(light):
    modules = [_module(g, 40.0) for g in light]
    _, saturation, series, _, diode = modules[0]
    share = np.array([[0.25, 0.0], [0.25, 0.0]])
    photo = np.array([[m[0], 0.0] for m in modules])
    shunt = np.array([[m[3], np.inf] for m in modules])
    limit = np.array([kernel.module_short_circuit(*m) for m in modules])
    for part in (0.0, 0.3, 0.9, 0.999):
        current = part * limit.mean()
        voltage, slope = kernel._pair(current, share, photo, shunt, limit, saturation, series, diode)
        # A quarter of a module at a quarter of its voltage; a chain passes its short-circuit current at most.
        carried = [min(pvlib.pvsystem.i_from_v(voltage / 0.25, *m), isc) for m, isc in zip(modules, limit, strict=True)]
        assert np.mean(carried) == pytest.approx(current, abs=1e-8)
        other = kernel._pair(current, share, photo[::-1], shunt[::-1], limit[::-1], saturation, series, diode)
        assert (voltage, slope) == pytest.approx(other, rel=1e-9, abs=1e-9)
        step = 1e-6 * limit.mean()
        around = [
            kernel._pair(current + d, share, photo, shunt, limit, saturation, series, diode)[0] for d in (-step, step)
        ]
        assert slope == pytest.approx((around[1] - around[0]) / (2 * step), rel=2e-2)


def test_a_chain_at_its_limit_leaves_the_voltage_to_the_other():
    # The first chain has one darker cell in 24: at that cell's limit the others still give voltage.
    lit, dark = _module(900.0, 40.0), _module(300.0, 40.0)
    _, saturation, series, _, diode = lit
    share = np.array([[23 / 96, 1 / 96], [24 / 96, 0.0]])
    photo = np.array([[lit[0], dark[0]], [lit[0], 0.0]])
    shunt = np.array([[lit[3], dark[3]], [lit[3], np.inf]])
    limit = np.array([kernel.module_short_circuit(*dark), kernel.module_short_circuit(*lit)])
    for part, weaker_at_limit in ((0.5, False), (0.95, True)):
        current = part * limit.mean()
        voltage, slope = kernel._pair(current, share, photo, shunt, limit, saturation, series, diode)
        alone, alone_slope = kernel._chain(
            2 * current - limit[0], share[1], photo[1], shunt[1], saturation, series, diode
        )
        assert (voltage == pytest.approx(alone, abs=1e-12)) == weaker_at_limit
        if weaker_at_limit:
            assert slope == pytest.approx(2 * alone_slope)
        swapped = kernel._pair(current, share[::-1], photo[::-1], shunt[::-1], limit[::-1], saturation, series, diode)
        assert (voltage, slope) == pytest.approx(swapped, rel=1e-9)


def test_the_stronger_chain_at_its_limit_leaves_the_voltage_to_the_weaker():
    # The stronger chain's darker cell carries more than the weaker chain, and its other cells still give voltage.
    lit, dark, weak = _module(1000.0, 40.0), _module(500.0, 40.0), _module(400.0, 40.0)
    _, saturation, series, _, diode = lit
    share = np.array([[24 / 96, 0.0], [23 / 96, 1 / 96]])
    photo = np.array([[weak[0], 0.0], [lit[0], dark[0]]])
    shunt = np.array([[weak[3], np.inf], [lit[3], dark[3]]])
    limit = np.array([kernel.module_short_circuit(*weak), kernel.module_short_circuit(*dark)])
    assert limit[0] < limit[1]
    first = 0.97 * limit[0]
    voltage, slope = kernel._pair(0.5 * (first + limit[1]), share, photo, shunt, limit, saturation, series, diode)
    alone, alone_slope = kernel._chain(first, share[0], photo[0], shunt[0], saturation, series, diode)
    assert kernel._chain(limit[1], share[1], photo[1], shunt[1], saturation, series, diode)[0] > alone
    assert voltage == pytest.approx(alone, rel=1e-9)
    assert slope == pytest.approx(2 * alone_slope, rel=1e-6)


@pytest.mark.parametrize("saturation", [1e-10, 5e-16, 1e-18])
@pytest.mark.parametrize("series", [0.0, 0.1])
def test_without_shunt_leakage_the_voltage_is_exact_to_the_short_circuit_current(saturation, series):
    photo, diode = 10.0, 1.8
    short_circuit = kernel.module_short_circuit(photo, saturation, series, np.inf, diode)
    assert short_circuit == pytest.approx(photo, rel=1e-9)
    voltage, slope = kernel.module_voltage(photo, photo, saturation, series, np.inf, diode)
    assert voltage == pytest.approx(-series * photo, abs=1e-12)
    assert slope == pytest.approx(-diode / saturation - series)
    voltage, slope = kernel.module_voltage(4.0, photo, saturation, series, np.inf, diode)
    assert voltage == pytest.approx(diode * np.log1p(6.0 / saturation) - 4.0 * series, rel=1e-12)
    assert slope == pytest.approx(-diode / 6.0 - series, rel=1e-9)


def test_numbers_are_sorted_as_numpy_does():
    values = np.random.default_rng(2).integers(0, 9, (200, 12)) / 7.0
    for size in range(1, 13):
        for row in values[:, :size]:
            ordered = np.empty(size)
            kernel._sort_into(ordered, row.copy())
            assert ordered.tolist() == np.sort(row).tolist()

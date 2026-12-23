"""The compiled search of a shaded string where a limit falls on, or next to, a bypass diode's switch."""

import numpy as np
import pytest

pytest.importorskip("numba")

from breos.pv import _shaded_string_kernel as kernel  # noqa: E402

SATURATION, DIODE, BYPASS = 1e-10, 1.8, 0.5


def _solve(photo, v_min, v_max, limit, *, saturation=SATURATION, series=0.3, weight=None):
    """The best power and current of substrings of a third of a module, each of one chain or two."""
    photo = np.asarray(photo, dtype=float)
    chains = photo.shape[1]
    light, share = np.zeros((1, len(photo), 2, 2)), np.zeros((1, len(photo), 2, 2))
    light[0, :, :chains, 0], share[0, :, :chains, 0] = photo, 1 / 3
    with np.errstate(divide="ignore"):
        shunt = 3000.0 / light
    one = np.ones(1)
    weights = one[None] * (np.ones(len(photo)) if weight is None else np.asarray(weight, dtype=float))
    power, current, _ = kernel.solve_steps(
        weights, share, light, shunt, saturation * one, series * one, DIODE * one, BYPASS, 0.0 * one, v_min, v_max,
        limit * one,
    )  # fmt: skip
    return power[0], current[0]


WEAK = [[5.0], [10.0]]  # one weak substring and eleven clear ones
COUNT = [1, 11]


# At 5 A the weak substring's diode switches: the string falls from 162.395 to 161.895 V.
@pytest.mark.parametrize("above", [0.0, 1e-15, 4e-8, 1e-6])
def test_a_current_limit_at_or_just_above_a_switch_keeps_its_operating_point(above):
    for v_max, power_w in ((162.0, 810.0), (162.395, 811.975)):
        power, current = _solve(WEAK, 100.0, v_max, 5.0 * (1 + above), series=0.0, weight=COUNT)
        assert current == pytest.approx(5.0, rel=2e-6)
        assert power == pytest.approx(power_w, abs=1e-3)


def test_two_switches_close_together_keep_the_interval_between_them():
    photo, count = [[5.0], [5.0 * (1 + 1e-8)], [10.0]], [1, 1, 11]
    for volts in np.linspace(100.0, 180.0, 401):
        power, current = _solve(photo, volts, volts, np.inf, series=0.0, weight=count)
        assert power == pytest.approx(volts * current)
        assert current > 4.0


@pytest.mark.parametrize("photo", [WEAK, [[10.0, 5.0], [10.0, 10.0]]])
def test_equal_voltage_bounds_give_the_power_at_that_voltage(photo):
    for volts in np.linspace(5.0, 170.0, 34):
        exact, _ = _solve(photo, volts, volts, np.inf, weight=COUNT)
        nearly, _ = _solve(photo, volts, volts + 1e-9, np.inf, weight=COUNT)
        assert exact > 0.0
        assert exact == pytest.approx(nearly, rel=1e-8)


@pytest.mark.parametrize("saturation", [1e-10, 1e-17])
@pytest.mark.parametrize("weak", [4.3, 5.0, 5.0078125])
def test_a_current_limit_equal_to_a_switch_but_for_rounding_reaches_it(saturation, weak):
    # With series resistance the switch's current is calculated, so it can be a last digit above the limit.
    switch = kernel.module_short_circuit(weak, saturation, 0.5, 3000.0 / weak, DIODE)
    clear, _ = kernel.module_voltage(switch, 10.0, saturation, 0.5, 300.0, DIODE)
    volts = 11 / 3 * clear - 0.25
    for limit in (switch * (1 - 1e-15), np.nextafter(switch, 0.0), switch, np.nextafter(switch, np.inf)):
        power, current = _solve([[weak], [10.0]], 100.0, volts, limit, saturation=saturation, series=0.5, weight=COUNT)
        assert current <= limit
        assert power == pytest.approx(switch * volts, rel=1e-9)
    lower = _solve([[weak], [10.0]], 100.0, volts, switch * (1 - 1e-6), saturation=saturation, series=0.5, weight=COUNT)
    assert lower == (0.0, 0.0)


@pytest.mark.parametrize("limit", [np.nextafter(5.0, 0.0), 5.0])
def test_switches_a_last_digit_apart_at_the_current_limit_are_all_reached(limit):
    # Three weak substrings, whose diodes switch at 5 A and the next two numbers: the string falls by 0.5 V at each.
    after = np.nextafter(5.0, np.inf)
    photo = [[5.0], [after], [np.nextafter(after, np.inf)], [10.0]]
    clear, _ = kernel.module_voltage(5.0, 10.0, SATURATION, 0.0, 300.0, DIODE)
    for below in (0.1, 0.4, 0.6, 0.9, 1.1, 1.4):
        volts = 9 / 3 * clear - below
        for v_min in (100.0, volts):
            power, current = _solve(photo, v_min, volts, limit, series=0.0, weight=[1, 1, 1, 9])
            assert current <= limit
            assert power == pytest.approx(5.0 * volts, rel=1e-9)


@pytest.mark.parametrize("volts", [161.9, 162.1, 162.39])
def test_a_voltage_on_the_way_through_a_switch_is_reached_at_the_switch(volts):
    power, current = _solve(WEAK, volts, volts, np.inf, series=0.0, weight=COUNT)
    assert current == 5.0
    assert power == pytest.approx(5.0 * volts, rel=1e-12)
    # A current limit just below the switch leaves only higher voltages.
    assert _solve(WEAK, volts, volts, 4.99, series=0.0, weight=COUNT) == (0.0, 0.0)


@pytest.mark.parametrize("above", [1e-8, 1e-4])
def test_the_currents_just_above_a_switch_are_searched(above):
    # The highest voltage allowed is just below the switch's lower end, so the best point is just above 5 A.
    clear, _ = kernel.module_voltage(5.0 * (1 + above / 2), 10.0, SATURATION, 0.0, 300.0, DIODE)
    volts = 11 / 3 * clear - BYPASS
    power, current = _solve(WEAK, 100.0, volts, 5.0 * (1 + above), series=0.0, weight=COUNT)
    assert 5.0 < current <= 5.0 * (1 + above)
    assert power == pytest.approx(5.0 * volts, rel=above)


@pytest.mark.parametrize("saturation", [1e-10, 1e-14, 1e-18])
@pytest.mark.parametrize("weak", [0.0, 1e-3, 4.0])
def test_exchanging_a_module_s_two_halves_changes_nothing(saturation, weak):
    for limit in (np.inf, 5.0, 5.0 + 1e-9, 5.0 + 0.5 * weak, 0.4):
        for v_min in (0.0, 100.0):
            lit_first = _solve([[10.0, weak], [10.0, 10.0]], v_min, 1e3, limit, saturation=saturation, weight=COUNT)
            weak_first = _solve([[weak, 10.0], [10.0, 10.0]], v_min, 1e3, limit, saturation=saturation, weight=COUNT)
            assert lit_first[0] > 0.0
            assert lit_first == pytest.approx(weak_first, rel=1e-9)
    # Cold, with a voltage window and a current limit that both bind near the lit half's short-circuit current.
    for volts in (150.0, 200.0):
        window = (100.0, volts, 5.0 + 0.5 * weak - 1e-9)
        lit_first = _solve([[10.0, weak], [10.0, 10.0]], *window, saturation=saturation, weight=COUNT)
        weak_first = _solve([[weak, 10.0], [10.0, 10.0]], *window, saturation=saturation, weight=COUNT)
        assert lit_first == pytest.approx(weak_first, rel=1e-9)

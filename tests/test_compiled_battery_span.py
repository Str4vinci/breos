"""The compiled run of whole battery days gives the day loop's results, bit for bit."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from breos import _battery_span
from breos._used_battery import used_pack
from breos.battery import BatteryConfig, simulate_energy_balance, simulate_energy_balance_summary
from breos.degradation import native
from breos.degradation._native_day_kernel import pairwise_mean
from breos.degradation.history import BatteryHistory

pytest.importorskip("numba")


def _inputs(days, freq):
    steps = {"h": 24, "15min": 96}[freq]
    index = pd.date_range("2025-01-01", periods=days * steps, freq=freq)
    rng = np.random.default_rng(days)
    hour = np.arange(len(index)) % steps / steps * 24
    sun = np.maximum(0.0, np.sin((hour - 6) / 12 * np.pi)) * np.repeat(rng.random(days), steps)
    pv = pd.Series(5000 * sun, index=index)
    load = pd.DataFrame({"load": rng.gamma(2, 300, len(index))}, index=index)
    return pv, load, pd.Series(15 + 10 * np.sin(np.arange(len(index)) / steps / 58), index=index)


def _run(config, days, freq, backend, **options):
    pv, load, temperature = _inputs(days, freq)
    return simulate_energy_balance(
        pv,
        load,
        config,
        freq=freq,
        temperature_series=temperature,
        execution_backend=backend,
        return_degradation_state=True,
        **options,
    )


def _assert_identical(left, right):
    for a, b in zip(left, right, strict=True):
        if isinstance(a, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        else:
            assert repr(a) == repr(b)


CASES = {
    "plain": {},
    "resistance fade": {"enable_resistance_fade": True},
    "replacements": {"eol_percentage": 0.99, "enable_resistance_fade": True},
    "kept past end of life": {"eol_percentage": 0.99, "enable_replacement": False},
    "retired": {"eol_percentage": 0.985, "enable_replacement": False, "skipped_replacement_action": "retire"},
    "too late to replace": {"eol_percentage": 0.98, "replacement_min_remaining_years": 0.6},
    "another calendar model": {"calendar_model": "naumann", "eol_percentage": 0.98},
    "two replacements at most": {"eol_percentage": 0.992, "replacement_limit": 2},
}


@pytest.mark.parametrize("freq, days", [("h", 260), ("15min", 70)])
@pytest.mark.parametrize("case", CASES)
def test_compiled_days_match_the_reference(case, freq, days):
    config = BatteryConfig(nominal_energy_wh=5000, **CASES[case])
    compiled = _run(config, days, freq, "numba")
    _assert_identical(compiled, _run(config, days, freq, "python"))


def test_a_span_continues_from_a_compiled_one():
    config = BatteryConfig(nominal_energy_wh=5000, enable_resistance_fade=True)
    results = {}
    for backend in ("numba", "python"):
        first = _run(config, 90, "h", backend, finalize_degradation=False)
        energy = float(first[0]["Battery_Energy"].iloc[-1])
        results[backend] = _run(config, 90, "h", backend, initial_degradation_state=first[-1], initial_energy_wh=energy)
    _assert_identical(results["numba"], results["python"])


def test_the_days_do_run_compiled(monkeypatch):
    # Without this, a silent return to the day loop would leave every other test here green.
    done = []
    advance = _battery_span.BatterySpan.advance

    def recording(self, first, packed, tracking):
        reached = advance(self, first, packed, tracking)
        done.append((first, reached))
        return reached

    monkeypatch.setattr(_battery_span.BatterySpan, "advance", recording)
    _run(BatteryConfig(nominal_energy_wh=5000), 100, "h", "numba")
    # All but the last day, which closes the open cycles in Python.
    assert done == [(0, 99 * 24)]


def test_the_compiled_mean_adds_in_numpys_order():
    rng = np.random.default_rng(1)
    for size in (5, 8, 24, 31, 96, 128):
        for _ in range(300):
            values = rng.random(size) * 30
            assert pairwise_mean(values) == float(np.mean(values))


def test_steps_per_hour_is_exact_for_the_supported_steps():
    # The dispatch multiplies by it instead of dividing by the step length.
    for hours in (1.0, 0.25):
        assert math.frexp(1.0 / hours)[0] == 0.5


def test_resistance_growth_starts_from_the_cycles_before_the_day(monkeypatch):
    # With the model's exponent of 1 the starting point hardly shows, so another exponent is used here.
    a, b, c_doc, d_doc, _, cube = native._RESISTANCE_CYCLE_COEFFICIENTS
    for module in (native, _battery_span):
        monkeypatch.setattr(module, "_RESISTANCE_CYCLE_COEFFICIENTS", (a, b, c_doc, d_doc, 0.5, cube))
    config = BatteryConfig(nominal_energy_wh=5000, enable_resistance_fade=True)
    _assert_identical(_run(config, 60, "h", "numba"), _run(config, 60, "h", "python"))


def test_a_span_that_ends_inside_a_day_matches_the_reference():
    config = BatteryConfig(nominal_energy_wh=5000, enable_resistance_fade=True)
    pv, load, temperature = _inputs(30, "h")
    options = {"temperature_series": temperature[:-7], "return_degradation_state": True, "finalize_degradation": False}
    compiled, reference = (
        simulate_energy_balance(pv[:-7], load[:-7], config, freq="h", execution_backend=backend, **options)
        for backend in ("numba", "python")
    )
    _assert_identical(compiled, reference)


@pytest.mark.parametrize("fade", [False, True])
@pytest.mark.parametrize("freq, days", [("h", 260), ("15min", 70)])
def test_used_batteries_match_the_reference(freq, days, fade):
    # The project starts with a used battery, and each new one brings its own age, use and resistance.
    config = BatteryConfig(nominal_energy_wh=5000, eol_percentage=0.899, enable_resistance_fade=fade)
    past = used_pack(
        0.9, BatteryHistory(), calendar_model=config.calendar_model, enable_resistance_fade=fade
    ).degradation_state
    config = replace(config, replacement_state=past)
    options = {"initial_degradation_state": past}
    compiled = _run(config, days, freq, "numba", **options)
    assert compiled[3] > 0
    _assert_identical(compiled, _run(config, days, freq, "python", **options))


def test_a_summary_run_matches_the_reference():
    config = BatteryConfig(nominal_energy_wh=5000, eol_percentage=0.985)
    pv, load, temperature = _inputs(200, "h")
    compiled, reference = (
        simulate_energy_balance_summary(
            pv, load, config, freq="h", temperature_series=temperature, execution_backend=backend
        )
        for backend in ("numba", "python")
    )
    # The lowest health is reached before a replacement, inside the compiled days.
    assert compiled.lowest_soh_percent < compiled.final_soh_percent
    assert repr(compiled) == repr(reference)


def test_a_start_in_single_precision_is_summed_like_the_reference():
    config = BatteryConfig(nominal_energy_wh=5000, enable_resistance_fade=True)
    start = {
        "initial_resistance_growth": np.float32(0.1),
        "initial_fec": np.float32(30.1),
        "initial_calendar_seconds": np.float32(1e7),
    }
    _assert_identical(_run(config, 20, "h", "numba", **start), _run(config, 20, "h", "python", **start))


def test_a_calendar_age_below_zero_raises_like_the_reference():
    config = BatteryConfig(nominal_energy_wh=5000, calendar_model="naumann")
    messages = []
    for backend in ("numba", "python"):
        with pytest.raises(ValueError) as error:
            _run(config, 3, "h", backend, initial_calendar_seconds=-100000.0)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("n", [3, 24, 96])
def test_the_mean_of_a_day_of_negative_zeros(n):
    values = np.full(n, -0.0)
    assert repr(float(pairwise_mean(values))) == repr(float(np.add.reduce(values)) / n)


def test_fade_functions_keep_the_input_precision_and_skip_shallow_cycles():
    cycle = {"doc": np.float32(0.09), "count": 0.5, "mean_c_rate": 0.25}
    growth, _ = native.update_battery_resistance_cyclewise(0.0, [cycle], 0.0)
    assert growth == np.float32(1.22450565e-08) and growth.dtype == np.float32
    assert native.update_battery_resistance_cyclewise(0.0, [{"doc": 0.005, "count": 0.5}], 0.0) == (0.0, 0.0)

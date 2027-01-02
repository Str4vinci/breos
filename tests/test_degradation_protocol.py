"""The native rainflow scans (numpy, interpreted kernel, compiled kernel) match a per-sample loop."""

import numpy as np
import pytest

from breos.degradation._rainflow_kernel import SWING_TOLERANCE_PERCENT
from breos.degradation.native import _update_battery_soh_from_cycles
from breos.degradation.protocol import (
    DegradationDay,
    _CompiledRainflowCounter,
    _NativeRainflowCounter,
)


def _is_flat(step):
    return abs(step) * 100.0 <= SWING_TOLERANCE_PERCENT


class _PerSampleRainflowCounter(_NativeRainflowCounter):
    """The counter's scan as a plain per-sample loop, the reference for its numpy scan."""

    def step(self, day):
        if day.soc.size == 0:
            return self.finish() if day.finalize_cycles else []
        if self._step_seconds is None:
            self._step_seconds = float(day.step_seconds)
        counter = self._counter
        closed = []
        if counter.current is None:
            anchor = (float(day.start_soc), 0)
            counter.points.append(anchor)
            counter.previous = anchor
            counter.current = (float(day.soc[0]), 1)
            first_delta = counter.current[0] - anchor[0]
            counter.last_delta = 0.0 if _is_flat(first_delta) else first_delta
            counter.moved = counter.last_delta != 0.0
            counter.next_index = 2
            samples = day.soc[1:]
        else:
            samples = day.soc
        for soc in samples:
            next_point = (float(soc), counter.next_index)
            counter.next_index += 1
            next_delta = next_point[0] - counter.current[0]
            if next_point[0] == counter.current[0] or _is_flat(next_delta):
                counter.current = next_point
                continue
            if counter.last_delta is not None and counter.last_delta * next_delta < 0:
                closed.extend(counter._push((counter.current,)))
            counter.previous = counter.current
            counter.current = next_point
            counter.last_delta = next_delta
            counter.moved = True
        cycles = self._format(closed)
        if day.finalize_cycles:
            cycles.extend(self.finish())
        return cycles


def _edge_trace(rng, kind, n):
    if kind == "walk":
        return np.clip(0.5 + np.cumsum(rng.normal(0, 0.05, n)), 0.05, 0.95)
    if kind == "plateau":
        return np.round(np.clip(0.5 + np.cumsum(rng.normal(0, 0.05, n)), 0.1, 0.9), 2)
    if kind == "ties":
        return rng.choice([0.2, 0.5, 0.8, 0.5000000000000001], n)
    if kind == "rounding":
        # Long plateaus with noise on either side of the tolerance of 1e-9.
        levels = np.repeat(rng.choice([0.2, 0.5, 0.8], n // 6 + 1), 6)[:n]
        return levels + rng.choice([0.0, 1e-16, -1e-16, 4e-10, -4e-10, 3e-9], n)
    if kind == "flat":
        return np.full(n, 0.6)
    if kind == "tiny":
        # Steps near 1e-200 whose products underflow to zero.
        return rng.choice([-2, -1, 0, 1, 2], n) * 1e-200
    if kind == "nonfinite":
        return rng.choice([0.2, 0.5, np.inf, -np.inf, np.nan, 1e308, -1e308], n)
    if kind == "damped":
        # Each swing smaller than the last: nothing closes and the residue keeps
        # every reversal, past the compiled counter's first array capacity.
        k = np.arange(n)
        return 0.5 + np.where(k % 2 == 0, 1.0, -1.0) * 0.45 * 0.999**k
    t = np.arange(n)
    return np.clip(0.5 + 0.45 * np.sin(2 * np.pi * t / 96 + rng.uniform(0, 6)) + rng.normal(0, 0.01, n), 0.1, 0.95)


def _numpy_counter(state=None):
    return _NativeRainflowCounter(state)


def _interpreted_kernel_counter(state=None):
    # The kernel's own source run by Python: pins its logic without Numba.
    # Interpreted, it computes on numpy scalars, which honour np.errstate;
    # compiled code ignores it, as the Python-float loop does.
    from breos.degradation._rainflow_kernel import rainflow_day

    def kernel(*args):
        with np.errstate(all="ignore"):
            return rainflow_day(*args)

    return _CompiledRainflowCounter(state, kernel=kernel)


def _compiled_kernel_counter(state=None):
    pytest.importorskip("numba")
    from breos._numba_dispatch import require_numba_rainflow_day

    return _CompiledRainflowCounter(state, kernel=require_numba_rainflow_day())


@pytest.mark.parametrize(
    "make_counter",
    [_numpy_counter, _interpreted_kernel_counter, _compiled_kernel_counter],
    ids=["numpy", "kernel-python", "kernel-numba"],
)
@pytest.mark.parametrize("raise_on_error", [False, True])
@pytest.mark.parametrize(
    "kind", ["walk", "plateau", "ties", "rounding", "flat", "tiny", "nonfinite", "damped", "battery"]
)
def test_native_rainflow_scan_matches_the_per_sample_loop_on_edge_cases(kind, raise_on_error, make_counter):
    # Plateaus, exact ties, steps that underflow when multiplied, flat days and
    # one to 96 samples a day, with restores mid-stream: every cycle and every
    # snapshot must equal the per-sample loop's, by repr, so a numpy scalar
    # leaking into the carried state fails too. The loop's Python floats never
    # raise, so the scan must not either under numpy's strictest error settings.
    rng = np.random.default_rng(20261103)
    for _ in range(80):
        steps_per_day = int(rng.choice([1, 2, 24, 96]))
        days = int(rng.integers(1, 8))
        trace = _edge_trace(rng, kind, steps_per_day * days)
        start = float(trace[0]) if rng.random() < 0.5 else float(np.round(rng.uniform(0.1, 0.9), 2))
        reference, counter = _PerSampleRainflowCounter(), make_counter()
        for d in range(days):
            soc = trace[d * steps_per_day : (d + 1) * steps_per_day]
            day = DegradationDay(
                soc=soc,
                temperature_c=np.zeros(len(soc)),
                step_seconds=86400 / steps_per_day,
                start_soc=start,
                start_temperature_c=20.0,
                finalize_cycles=d == days - 1 and rng.random() < 0.7,
            )
            carried = reference._counter.current
            if carried is not None and not np.isclose(start, carried[0], rtol=0.0, atol=1e-9):
                # A carry the next day does not start from (NaN never does) is refused.
                with pytest.raises(ValueError, match="carry SOC"):
                    counter.step(day)
                break
            with np.errstate(all="raise" if raise_on_error else "ignore"):
                emitted = counter.step(day)
            assert repr(emitted) == repr(reference.step(day))
            assert repr(counter.snapshot()) == repr(reference.snapshot())
            if rng.random() < 0.2:
                counter = make_counter(counter.snapshot())
                reference = _PerSampleRainflowCounter(reference.snapshot())
            start = float(soc[-1]) if reference._counter.current is not None else start


@pytest.mark.parametrize(
    "make_counter",
    [_numpy_counter, _interpreted_kernel_counter, _compiled_kernel_counter],
    ids=["numpy", "kernel-python", "kernel-numba"],
)
@pytest.mark.parametrize("rounding", [-1e-16, 1e-16], ids=["down", "up"])
@pytest.mark.parametrize("where", ["start", "middle"])
def test_rounding_on_a_plateau_makes_no_turning_point(where, rounding, make_counter):
    """An idle battery's last digit does not change the length, and so the C-rate, of the next swing."""

    def cycles(nudge):
        # Idle, then down to 50 %, up to 80 %, idle, and down again.
        soc = np.array([0.8] * 9 + [0.65, 0.5, 0.65, 0.8, 0.8, 0.8, 0.8, 0.65, 0.5])
        soc[slice(0, 9) if where == "start" else slice(14, 16)] += nudge
        return make_counter().step(
            DegradationDay(
                soc=soc,
                temperature_c=np.zeros(len(soc)),
                step_seconds=3600.0,
                start_soc=0.8,
                start_temperature_c=20.0,
                finalize_cycles=True,
            )
        )

    nudged = cycles(rounding)

    assert 0.8 + rounding != 0.8
    assert [(c["start_idx"], c["end_idx"], c["count"]) for c in nudged] == [(0, 11, 0.5), (11, 16, 0.5), (16, 18, 0.5)]
    assert [c["mean_c_rate"] for c in nudged] == pytest.approx([0.3 / 11, 0.3 / 5, 0.3 / 2], rel=1e-12)


@pytest.mark.parametrize(
    "make_counter",
    [_numpy_counter, _interpreted_kernel_counter, _compiled_kernel_counter],
    ids=["numpy", "kernel-python", "kernel-numba"],
)
@pytest.mark.parametrize("low", [0.79, 0.7900000000000001])
def test_rounding_does_not_decide_whether_a_cycle_of_one_percent_counts(low, make_counter):
    day = DegradationDay(
        soc=np.array([0.79, low, 0.8]),
        temperature_c=np.zeros(3),
        step_seconds=3600.0,
        start_soc=0.8,
        start_temperature_c=20.0,
        finalize_cycles=True,
    )

    cycles = make_counter().step(day)

    assert [(c["start_idx"], c["end_idx"], c["count"]) for c in cycles] == [(0, 2, 0.5), (2, 3, 0.5)]
    assert _update_battery_soh_from_cycles(1.0, cycles)[1] > 0.0


@pytest.mark.parametrize(
    "make_counter",
    [_numpy_counter, _interpreted_kernel_counter, _compiled_kernel_counter],
    ids=["numpy", "kernel-python", "kernel-numba"],
)
def test_a_saved_step_that_was_only_rounding_makes_no_turning_point(make_counter):
    def day(soc, start):
        return DegradationDay(
            soc=np.array(soc),
            temperature_c=np.zeros(len(soc)),
            step_seconds=3600.0,
            start_soc=start,
            start_temperature_c=20.0,
            finalize_cycles=len(soc) == 2,
        )

    counter = make_counter()
    counter.step(day([0.8000000000000002] * 3, 0.8))
    # As BREOS 0.10 saved it: the last digit was a move upwards.
    state = {**counter.snapshot(), "last_delta": 0.8000000000000002 - 0.8, "has_nonflat_pair": True}

    cycles = make_counter(state).step(day([0.65, 0.5], 0.8000000000000002))

    assert [(c["start_idx"], c["end_idx"]) for c in cycles] == [(0, 5)]


@pytest.mark.parametrize(
    "make_counter",
    [_numpy_counter, _interpreted_kernel_counter, _compiled_kernel_counter],
    ids=["numpy", "kernel-python", "kernel-numba"],
)
@pytest.mark.parametrize("steps_per_day", [24, 96])
def test_cycles_counted_day_by_day_are_those_of_the_whole_series(steps_per_day, make_counter):
    """Forty days counted one by one, with a restore halfway, match the ``rainflow`` package on the whole series."""
    rainflow = pytest.importorskip("rainflow")
    hours = 24 / steps_per_day
    # A daily swing with dispatch noise that turns around midnight, where one count hands over to the next.
    steps = np.arange(40 * steps_per_day + 1)
    noise = np.random.default_rng(20261222).normal(0, 0.03, steps.size)
    soc = np.clip(0.5 + 0.45 * np.cos(2 * np.pi * steps / steps_per_day) + noise, 0.1, 0.9)

    def package(series):
        rows = [
            (depth / 100, mean / 100, count, depth / 100 / ((end - start) * hours), start, end)
            for depth, mean, count, start, end in rainflow.extract_cycles(series * 100)
            if depth / 100 >= 0.01
        ]
        return pytest.approx(np.array(rows), rel=1e-12)

    counter, counted = make_counter(), []
    for day in range(40):
        first = day * steps_per_day
        samples = soc[first + 1 : first + steps_per_day + 1]
        counted += counter.step(
            DegradationDay(
                soc=samples,
                temperature_c=np.full(steps_per_day, 20.0),
                step_seconds=hours * 3600,
                start_soc=float(soc[first]),
                start_temperature_c=20.0,
                finalize_cycles=day == 39,
            )
        )
        if day == 19:
            # The total so far: the closed cycles and the open half cycles.
            open_now = make_counter(counter.snapshot()).finish()
            assert np.array([list(cycle.values()) for cycle in counted + open_now]) == package(
                soc[: first + steps_per_day + 1]
            )
            counter = make_counter(counter.snapshot())
    assert len(counted) > 80
    assert np.array([list(cycle.values()) for cycle in counted]) == package(soc)


@pytest.mark.parametrize(
    "make_counter",
    [_numpy_counter, _interpreted_kernel_counter, _compiled_kernel_counter],
    ids=["numpy", "kernel-python", "kernel-numba"],
)
def test_a_repeated_swing_closes_on_the_same_day_whatever_its_last_digit(make_counter):
    """A full battery at 0.9 or 0.9000000000000001 ages on the same day (#583)."""

    def closed_by_day(peaks):
        counter, start, days = make_counter(), 0.5, []
        for peak in peaks:
            soc = np.array([0.7, peak, 0.7, 0.5])
            day = DegradationDay(
                soc=soc,
                temperature_c=np.full(4, 20.0),
                step_seconds=21600.0,
                start_soc=start,
                start_temperature_c=20.0,
                finalize_cycles=False,
            )
            days.append([(round(c["doc"], 12), c["count"]) for c in counter.step(day)])
            start = 0.5
        return days

    equal = closed_by_day([0.9] * 5)
    assert equal == [[]] + [[(0.4, 0.5)] * 2] * 4
    above = np.nextafter(0.9, 1.0)
    assert closed_by_day([above, 0.9, 0.9, above, 0.9]) == equal
    # A swing smaller by more than rounding does not close the one before it:
    # each closes as one full cycle inside the first day's swing.
    shrinking = closed_by_day([0.9, 0.9 - 1e-6, 0.9 - 2e-6, 0.9 - 3e-6, 0.9 - 4e-6])
    assert [[count for _, count in day] for day in shrinking] == [[], [0.5], [1.0], [1.0], [1.0]]

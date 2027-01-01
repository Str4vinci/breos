"""The compiled BLAST day against the vendored models, bit for bit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from breos._numba_dispatch import numba_jit_enabled
from breos.degradation.engine import BLAST_MODEL_CLASSES, BlastEngine, BlastNumericalError

pytestmark = pytest.mark.skipif(not numba_jit_enabled(), reason="needs Numba with compilation on")

GROUPS = ("states", "outputs", "stressors", "rates")


def _state(engine: BlastEngine) -> dict[str, dict[str, bytes]]:
    return {
        group: {
            name: np.asarray(values[-1:], dtype=float).tobytes()
            for name, values in getattr(engine.model, group).items()
        }
        for group in GROUPS
    }


def _profiles(steps: int, days: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cycling, resting and barely moving days, in and out of the models' test ranges."""
    rng = np.random.default_rng(seed)
    x = np.arange(steps) / steps
    level, profiles = 0.5, []
    for day in range(days):
        kind = rng.integers(4)
        if kind == 0:
            soc = np.full(steps, level)
        elif kind == 1:
            soc = np.clip(level - np.arange(steps) * 1e-3 / steps, 0.0, 1.0)
        else:
            swing = rng.uniform(0.0, 0.5) * np.sin(2 * np.pi * (x * rng.integers(1, 3) + rng.random()))
            soc = np.clip(0.5 + swing, 0.1, 0.9)
        temperature = np.full(steps, 20.0) if day % 4 == 0 else 18 + 14 * np.sin(day / 9) + rng.normal(0, 2, steps)
        profiles.append((soc, temperature))
        level = float(soc[-1])
    return profiles


def _run(engine: BlastEngine, profiles, steps: int):
    level, temperature_c = 0.5, 20.0
    log, trajectory = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for soc, temperature in profiles:
            health = engine.step_day(86400.0 / steps, soc, temperature, level, temperature_c)
            trajectory.append((np.float64(health).tobytes(), np.float64(engine.efc()).tobytes()))
            level, temperature_c = float(soc[-1]), float(temperature[-1])
    log = [(str(item.message), item.category, item.filename) for item in caught]
    return trajectory, log


@pytest.mark.parametrize("steps", [24, 96, 288])
@pytest.mark.parametrize("model_key", BLAST_MODEL_CLASSES)
def test_compiled_day_has_the_vendored_models_bits(model_key, steps, monkeypatch):
    profiles = _profiles(steps, 60, seed=steps)
    reference, compiled = BlastEngine(model_key), BlastEngine(model_key)
    compiled.compile_days()
    expected = _run(reference, profiles, steps)
    with monkeypatch.context() as patch:
        # No day may fall back to the vendored model unnoticed.
        patch.setattr(compiled, "step_normalized", lambda *_: pytest.fail("the vendored model ran the day"))
        actual = _run(compiled, profiles, steps)

    assert actual == expected
    assert _state(compiled) == _state(reference)
    assert compiled.warning_records() == reference.warning_records()


@pytest.mark.parametrize("model_key", BLAST_MODEL_CLASSES)
def test_absurd_days_give_the_same_numbers_warnings_and_errors(model_key):
    """Minute noise at hundreds of C: overflows, negative capacities and refused days."""
    rng = np.random.default_rng(8)
    reference, compiled = BlastEngine(model_key), BlastEngine(model_key)
    compiled.compile_days()
    for _ in range(40):
        soc, temperature = rng.random(1440) * rng.random(), rng.uniform(0, 40, 1440)
        outcomes = []
        for engine in (reference, compiled):
            try:
                outcomes.append(_run(engine, [(soc, temperature)], 1440))
            except BlastNumericalError as error:
                outcomes.append(str(error))
        assert outcomes[0] == outcomes[1]
        assert _state(compiled) == _state(reference)
        if isinstance(outcomes[0], str):
            break


@pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")
def test_a_run_can_change_between_the_two_at_any_day():
    profiles = _profiles(24, 40, seed=3)
    reference = BlastEngine("nmc111_gr_kokam_75ah")
    compiled = BlastEngine("nmc111_gr_kokam_75ah")
    compiled.compile_days()
    _run(reference, profiles[:10], 24)
    _run(compiled, profiles[:10], 24)
    for engine in (reference, compiled):
        engine.model.states["qLoss_LLI_t"][-1] += 0.01
    _run(reference, profiles[10:20], 24)
    _run(compiled, profiles[10:20], 24)
    compiled = BlastEngine.from_snapshot(compiled.blast_model_key, compiled.state_snapshot())
    assert compiled._compiled is None
    _run(reference, profiles[20:30], 24)
    _run(compiled, profiles[20:30], 24)
    compiled.compile_days()
    assert _run(compiled, profiles[30:], 24) == _run(reference, profiles[30:], 24)
    assert _state(compiled) == _state(reference)

    reference.reset()
    compiled.reset()
    assert compiled.soh() == 1.0
    assert _run(compiled, profiles, 24)[0] == _run(reference, profiles, 24)[0]


@pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")
@pytest.mark.parametrize("model_key", BLAST_MODEL_CLASSES)
def test_a_saved_state_with_its_fields_in_another_order_continues_the_same(model_key):
    # A JSON file with sorted keys; the compiled day finds the fields by position.
    profiles = _profiles(24, 30, seed=5)
    reference = BlastEngine(model_key)
    _run(reference, profiles[:20], 24)
    saved = json.loads(json.dumps(reference.state_snapshot(), sort_keys=True))
    compiled = BlastEngine.from_snapshot(model_key, saved)
    compiled.compile_days()
    assert _run(compiled, profiles[20:], 24)[0] == _run(reference, profiles[20:], 24)[0]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("soc", "temperature_c", "step_seconds", "error"),
    [
        ([0.5, np.nan], [20.0, 20.0], 43200.0, ValueError),
        ([0.5, 1.1], [20.0, 20.0], 43200.0, ValueError),
        ([0.5, 0.6], [20.0, np.inf], 43200.0, ValueError),
        ([0.5, 0.6], [20.0], 0.0, ValueError),
        ([], [], 3600.0, ValueError),
        # A cycle rate far outside the fit overflows an exponential.
        ([0.0, 1.0], [20.0, 20.0], 1.0, BlastNumericalError),
    ],
)
def test_a_day_the_model_refuses_raises_as_before_and_changes_nothing(soc, temperature_c, step_seconds, error):
    engines = [BlastEngine("nmc_gr_75ah_a"), BlastEngine("nmc_gr_75ah_a")]
    engines[1].compile_days()
    messages = []
    for engine in engines:
        engine.step_day(3600.0, np.linspace(0.2, 0.8, 24), np.full(24, 20.0), 0.5, 20.0)
        before = _state(engine)
        with pytest.raises(error) as raised:
            engine.step_day(step_seconds, np.array(soc), np.array(temperature_c), 0.5, 20.0)
        messages.append(str(raised.value))
        if error is ValueError:
            assert _state(engine) == before
    assert messages[0] == messages[1]
    assert _state(engines[0]) == _state(engines[1])


def test_kernel_functions_have_numpys_bits():
    """The kernels call numpy's own loops; its sums and lookups are repeated."""
    from scipy.special import ndtr

    from breos.degradation import _blast_kernel as kernel

    loops = kernel.loop_table()
    rng = np.random.default_rng(0)
    for size in (1, 3, 8, 25, 97, 129, 300, 1441):
        x = rng.uniform(0.05, 1.5, size)
        assert kernel._exp(x, loops).tobytes() == np.exp(x).tobytes()
        assert kernel._tanh(x, loops).tobytes() == np.tanh(x).tobytes()
        assert kernel._loop_of_array(kernel._NDTR, x, loops).tobytes() == ndtr(x).tobytes()
        for exponent in (3, 4, 1 / 3, 0.25, 0.458):
            assert kernel._power(x, exponent, loops).tobytes() == (x**exponent).tobytes()
        assert kernel._mean(x) == np.mean(x)
        assert kernel._interpolate(x, np.array([[0.1, 0.5, 1.0], [3.0, 3.6, 4.1]])).tobytes() == (
            np.interp(x, [0.1, 0.5, 1.0], [3.0, 3.6, 4.1]).tobytes()
        )
        assert kernel._log_of_scalar(x[0], loops) == np.log(x[0])


def test_a_scalar_power_stays_the_c_librarys_with_a_literal_exponent():
    """numpy raises a scalar with ``pow``; the compiler would write a product or a root for 2 and 0.5.

    Those differ from ``pow`` about once in a thousand values.
    """
    from numba import njit

    from breos.degradation import _blast_kernel as kernel

    @njit
    def powers(values, loops):
        out = np.empty((values.shape[0], 2))
        for i in range(values.shape[0]):
            out[i, 0] = kernel._power_of_scalar(values[i], 2.0, loops)
            out[i, 1] = kernel._power_of_scalar(values[i], 0.5, loops)
        return out

    values = np.random.default_rng(0).uniform(0.05, 1.5, 20000)
    expected = np.array([(value**2, value**0.5) for value in values])
    assert powers(values, kernel.loop_table()).tobytes() == expected.tobytes()


@pytest.mark.slow
def test_kernels_run_from_the_cache_on_disk(tmp_path):
    """A second process loads them from the cache, where the loop addresses of the first are stale."""
    code = (
        "import numpy as np\n"
        "from breos.degradation.engine import BlastEngine\n"
        "engine = BlastEngine('nmc_gr_50ah_b1'); engine.compile_days()\n"
        "print(repr(engine.step_day(300.0, np.linspace(0.1, 0.9, 288), np.full(288, 20.0), 0.1, 20.0)))\n"
    )
    environment = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path), "PYTHONWARNINGS": "ignore"}
    outputs = [
        subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True, check=True).stdout
        for _ in range(2)
    ]
    assert outputs[0] == outputs[1]


def test_what_is_no_ufunc_is_never_read_as_one():
    from breos.degradation import _blast_kernel as kernel

    with pytest.raises(RuntimeError, match="is no numpy.ufunc"):
        kernel._loop_pointers(len)


def test_a_scipy_without_the_plain_ufunc_leaves_the_days_to_the_vendored_model(monkeypatch):
    from scipy import special

    monkeypatch.delattr(special, "_ufuncs")
    monkeypatch.setattr(special, "ndtr", lambda x: x)
    engine = BlastEngine("lfp_gr_250ah_prismatic")
    engine.compile_days()
    assert engine._compiled is None

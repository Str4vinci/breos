"""The compiled shading solvers' threads: how many, and that the results do not depend on it."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from breos import execution
from breos.execution import MAX_SOLVER_THREADS, solve_in_threads, solver_threads


def test_as_many_threads_as_cpus_up_to_the_limit(monkeypatch):
    for cpus, threads in ((1, 1), (3, 3), (64, MAX_SOLVER_THREADS)):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid, cpus=cpus: set(range(cpus)), raising=False)
        assert solver_threads() == threads
    # A system that does not tell which CPUs a process may use.
    monkeypatch.delattr(os, "sched_getaffinity")
    for cpus, threads in ((2, 2), (None, 1)):
        monkeypatch.setattr(os, "cpu_count", lambda cpus=cpus: cpus)
        assert solver_threads() == threads


@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
def test_a_worker_process_uses_one_thread(method):
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context(method)) as pool:
        assert pool.submit(solver_threads).result() == 1


def test_every_step_is_solved_once_and_in_order(monkeypatch):
    monkeypatch.setattr(execution, "solver_threads", lambda: 4)
    seen = []

    def solve(part):
        steps = np.arange(103)[part]
        seen.append(steps)
        return steps, steps * 2.0

    steps, doubled = solve_in_threads(solve, 103, 10)
    assert len(seen) > 4
    np.testing.assert_array_equal(steps, np.arange(103))
    np.testing.assert_array_equal(doubled, 2.0 * np.arange(103))
    # A small job, and one without steps, stays in this thread, in one piece.
    for few in (19, 0):
        seen.clear()
        solve_in_threads(lambda part: seen.append(part) or (np.zeros(0),), few, 10)
        assert seen == [slice(0, few)]


def test_an_error_in_a_thread_reaches_the_caller(monkeypatch):
    monkeypatch.setattr(execution, "solver_threads", lambda: 2)
    with pytest.raises(ZeroDivisionError):
        solve_in_threads(lambda part: 1 // 0, 100, 10)


def test_each_step_keeps_its_own_limit_and_cable(monkeypatch):
    pytest.importorskip("numba")
    from breos.pv.mismatch import ShadedStringCurve
    from tests import solver_cases

    monkeypatch.setattr(solver_cases, "ShadedStringCurve", lambda *a, **k: ShadedStringCurve(*a, **k, compiled=True))
    curve = solver_cases.represented(5, 3, 2, None, cases=150, cable_ohm=2.0)
    steps, scale = curve._compiled, curve.scale[curve.mismatched]
    limit = np.linspace(1.0, 12.0, scale.size)
    solved = []
    for threads in (1, 3):
        monkeypatch.setattr(execution, "solver_threads", lambda threads=threads: threads)
        solved.append(curve._solve_compiled(curve.mismatched, steps, scale, 2.0, 20.0, 150.0, limit))
    for one, several in zip(*solved, strict=True):
        assert one.tobytes() == several.tobytes()


@pytest.mark.parametrize("shared", [False, True], ids=["alone", "in parallel"])
def test_the_result_does_not_depend_on_the_number_of_threads(_patch_weather, monkeypatch, shared):
    pytest.importorskip("numba")
    from breos import App, app_inputs
    from tests.test_module_shading import CHIMNEY, _module_shaded_config

    config = {**_module_shaded_config("Suntech_STP550S_STC", CHIMNEY), "execution_backend": "numba"}
    if shared:
        config["inverters"][0]["mppts"] = [
            {"max_input_current_a": 20, "max_short_circuit_current_a": 40, "max_strings": 2}
        ]
        config["pv_strings"][1]["mppt"] = 0
    seen, pools = [], []
    model, executor = app_inputs.string_limited_dc, execution.ThreadPoolExecutor
    monkeypatch.setattr(app_inputs, "string_limited_dc", lambda *a, **k: seen.append(model(*a, **k)) or seen[-1])
    monkeypatch.setattr(execution, "ThreadPoolExecutor", lambda n, **k: pools.append(n) or executor(n, **k))
    used = []
    for threads in (1, 2, 5):
        monkeypatch.setattr(execution, "solver_threads", lambda threads=threads: threads)
        pools.clear()
        App(config).simulate()
        used.append(max(pools, default=1))
    assert used == [1, 2, 5]
    for other in seen[1:]:
        for name in ("dc", "limit_loss", "wiring_loss"):
            assert getattr(other, name).to_numpy().tobytes() == getattr(seen[0], name).to_numpy().tobytes()

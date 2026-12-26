"""One place to validate the execution backend and record what ran.

App and Monte Carlo both choose a dispatch backend, and both have to say which
one they used. Two copies of that logic would drift -- a validation message
here, a provenance key there, a missing toolchain record in whichever path was
added second -- and a bit-identity claim is only checkable against a stated
toolchain. So the name check, the fail-before-start dependency check, the
toolchain record and the JIT cache observation live here, and both callers go
through them.

The default is ``"auto"`` at every entry point that takes a config or a study:
the compiled backend when Numba can be imported, the Python one otherwise. The
low-level ``simulate_energy_balance`` takes a resolved name and defaults to
``"python"``. The Python path stays the numerical
reference, and the two are bit-identical by test, so the choice changes run
time and the recorded toolchain, not a result. The one exception is a string
with module shading, which Numba solves with other algorithms
(:mod:`breos.pv._shaded_string_kernel`, and
:mod:`breos.pv._shared_input_kernel` for strings in parallel). ``"auto"`` is resolved once,
when a run's config is resolved, so the dispatch only ever sees ``"python"``
or ``"numba"``, and provenance records both what was asked for and what ran.
"""

from __future__ import annotations

import multiprocessing
import os
import platform
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import ThreadpoolController, threadpool_limits

#: The names a config, a CLI flag or an entry point accepts.
EXECUTION_BACKENDS: tuple[str, ...] = ("auto", "python", "numba")

#: The backends that run. ``"auto"`` resolves to one of these before a run starts.
RESOLVED_EXECUTION_BACKENDS: tuple[str, ...] = ("python", "numba")

#: Numba when it can be imported, Python otherwise. Results do not depend on it, except with
#: module shading and, to rounding, in the panels of a prepared site.
DEFAULT_EXECUTION_BACKEND = "auto"

#: Recorded when the cache outcome could not be classified. Never an error:
#: provenance bookkeeping must not be able to fail a completed run.
UNKNOWN_JIT_CACHE_STATE = "unknown"

#: Recorded as ``dispatch_path`` when a run took the vectorized PV-only
#: balance instead of a per-timestep dispatch loop. The backend name alone
#: would not say so: that path is shared, so ``execution_backend = "numba"``
#: and "the compiled kernel ran" are no longer the same claim.
PV_ONLY_DISPATCH_PATH = "pv_only_vectorized"

#: A battery below this cannot move a meaningful amount of energy in a
#: timestep, so dispatch treats it as absent rather than accumulating
#: rounding noise into a ledger.
MIN_DISPATCHABLE_ENERGY_WH = 1.0


def is_pv_only_dispatch(nominal_energy_wh: float, max_soc: float, min_soc: float) -> bool:
    """Return True when dispatch degenerates to the vectorized PV-only path.

    The dispatch loop decides this from the battery config it was handed,
    while App and Monte Carlo decide it from their own config dicts before
    either config exists. Spelling it separately in each place is how a run
    ends up on the vectorized path while its provenance still claims a
    compiled kernel, so all three ask here.

    A battery is dispatchable only if it holds a usable amount of energy
    *and* has room to move between its SOC limits; either alone leaves
    nothing to dispatch.
    """
    return not (nominal_energy_wh > MIN_DISPATCHABLE_ENERGY_WH and (max_soc - min_soc) > 0.0)


def config_has_battery(cfg: Mapping[str, Any]) -> bool:
    """Return True when a resolved App config dispatches a battery.

    Asks :func:`is_pv_only_dispatch` of the config's ``battery_kwh`` and SOC
    window, before any battery config exists. App, Monte Carlo and the replay
    oracle ask here, so they cannot disagree about which runs are PV-only.
    """
    return not is_pv_only_dispatch(cfg["battery_kwh"] * 1000, cfg["battery_max_soc"], cfg["battery_min_soc"])


def validate_execution_backend(execution_backend: Any) -> str:
    """Return a backend that runs, ``"python"`` or ``"numba"``, or say what was given.

    The dispatch asks this of the name it was handed. ``"auto"`` is not one:
    an entry point resolves it first, with :func:`resolve_execution_backend`.
    """
    if execution_backend not in RESOLVED_EXECUTION_BACKENDS:
        raise ValueError(
            f"execution_backend must be one of {RESOLVED_EXECUTION_BACKENDS} here, got {execution_backend!r}; "
            "resolve 'auto' with resolve_execution_backend first"
        )
    return str(execution_backend)


def validate_requested_backend(execution_backend: Any) -> str:
    """Return a name a caller may ask for, or say what was asked for and what exists."""
    if execution_backend not in EXECUTION_BACKENDS:
        raise ValueError(f"execution_backend must be one of {EXECUTION_BACKENDS}, got {execution_backend!r}")
    return str(execution_backend)


def resolve_execution_backend(execution_backend: Any) -> str:
    """Return the backend that runs for a requested name.

    ``"auto"`` is ``"numba"`` when Numba can be imported and compiles
    (``NUMBA_DISABLE_JIT`` is not set) and ``"python"`` otherwise, without a
    warning: the two give the same numbers, except with module shading and, to
    rounding, in the panels of a prepared site. The other names are
    returned as they are, so ``"numba"`` without Numba still fails in
    :func:`require_backend` with the install hint. Called once per run or
    study, where its config is resolved, never per step or per day.
    """
    requested = validate_requested_backend(execution_backend)
    if requested != "auto":
        return requested
    from breos._numba_dispatch import numba_available, numba_jit_enabled

    return "numba" if numba_available() and numba_jit_enabled() else "python"


def require_backend(execution_backend: str) -> str:
    """Resolve the requested backend and fail before any timestep runs if it cannot be used.

    Called once per study or per App run, so a missing optional dependency
    stops the job at the start rather than part-way through a long one.
    Returns the backend that runs.
    """
    backend = resolve_execution_backend(execution_backend)
    if backend == "numba":
        from breos._numba_dispatch import require_numba_dispatch_day

        require_numba_dispatch_day()
    return backend


def limit_worker_threads() -> None:
    """Cap the native BLAS and OpenMP pools of a worker process at one thread.

    A pool initialiser for Monte Carlo and optimizer workers. Each worker
    already has a core of its own, and at 15-minute resolution the tariff
    sums' ``np.dot`` is long enough for OpenBLAS to thread, so every worker
    would start one thread per logical core and oversubscribe the CPU. The
    limit lasts for the worker's lifetime; the parent keeps its own pools.
    """
    threadpool_limits(limits=1)


#: The most threads :func:`solve_in_threads` starts. Beyond this the rest of a run takes longer than the solve.
MAX_SOLVER_THREADS = 8


def solver_threads() -> int:
    """How many threads a compiled solver may use: the CPUs this process may run on, at most :data:`MAX_SOLVER_THREADS`.

    One in a worker process of a study, a search or a caller's own pool, which has a CPU for each worker.
    """
    if multiprocessing.parent_process() is not None:
        return 1
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        # macOS and Windows do not tell.
        cpus = os.cpu_count() or 1
    return min(cpus, MAX_SOLVER_THREADS)


def solve_in_threads(
    solve: Callable[[slice], tuple[np.ndarray, ...]], steps: int, steps_per_thread: int
) -> tuple[np.ndarray, ...]:
    """The arrays that ``solve`` gives for all the steps, from threads that each take a few of them at a time.

    ``solve`` takes a slice of the steps and must release the GIL. It solves
    each step on its own, so the result does not depend on the number of
    threads. With fewer than ``steps_per_thread`` steps for a second thread,
    all of them are solved in this one.
    """
    threads = min(solver_threads(), steps // steps_per_thread)
    if threads <= 1:
        return solve(slice(0, steps))
    # Several turns for each thread: some steps, as those near sunset, take longer than others.
    edges = np.linspace(0, steps, 4 * threads + 1).astype(int)
    with ThreadPoolExecutor(threads, thread_name_prefix="breos-solver") as pool:
        parts = list(pool.map(solve, (slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True))))
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


_BLAS_CONTROLLER: ThreadpoolController | None = None


@contextmanager
def single_thread_blas() -> Iterator[None]:
    """Run the enclosed BLAS calls on one thread, then restore the caller's pools.

    Above about 10 000 elements OpenBLAS splits ``np.dot`` across threads and
    adds the partial sums, so the last bit of a 15-minute tariff sum depends
    on the thread count. One thread gives the same float in the parent and in
    a worker, on any core count, and is faster at this size besides.

    The controller is built once: building it scans the loaded libraries,
    which costs far more than the sum.
    """
    global _BLAS_CONTROLLER
    if _BLAS_CONTROLLER is None:
        _BLAS_CONTROLLER = ThreadpoolController()
    with _BLAS_CONTROLLER.limit(limits=1, user_api="blas"):
        yield


def backend_provenance(
    execution_backend: str, *, pv_only: bool = False, requested: str | None = None
) -> dict[str, Any]:
    """Check the backend is usable and record the toolchain it ran on.

    A bit-identity claim cannot be checked after the fact without a stated
    toolchain, so the versions are recorded for every run rather than only for
    benchmarks.

    A ``numba`` record always carries a ``jit_cache`` field, ``"unknown"``
    until the caller replaces it with its aggregated observations
    (:func:`aggregate_jit_cache_states`). A caller that cannot observe its
    workers -- a driver that fans work out to subprocesses, for instance --
    leaves it. A field that admits it could not tell is provenance; a missing
    field is a gap that reads as an oversight later, which is worse on a run
    that took hours.

    ``pv_only`` records that the run took the shared vectorized PV-only
    balance, which no backend name implies on its own. Callers decide it with
    :func:`is_pv_only_dispatch` so the record and the dispatch cannot disagree.

    ``execution_backend`` is the backend that ran. ``requested`` is the name
    the run asked for, which the config defaults to ``"auto"``; it is
    recorded as ``requested_execution_backend``. None records the backend
    that ran as the request.
    """
    validate_execution_backend(execution_backend)
    provenance: dict[str, Any] = {
        "execution_backend": execution_backend,
        "requested_execution_backend": validate_requested_backend(
            execution_backend if requested is None else requested
        ),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    if execution_backend == "numba":
        from breos._numba_dispatch import numba_versions, require_numba_dispatch_day

        require_numba_dispatch_day()
        provenance.update(numba_versions())
        provenance["jit_cache"] = UNKNOWN_JIT_CACHE_STATE
    if pv_only:
        provenance["dispatch_path"] = PV_ONLY_DISPATCH_PATH
    return provenance


def reset_jit_cache_observation(execution_backend: str) -> None:
    """Open a fresh JIT cache observation window, if the backend has one.

    A no-op for the Python backend, so callers do not have to branch. Each
    observation boundary belongs to one unit of work whose compile cost is
    being attributed -- one Monte Carlo trajectory in a worker, or one App run.
    """
    if execution_backend == "numba":
        from breos._numba_dispatch import reset_jit_cache_observation as _reset

        _reset()


def observed_jit_cache_state(execution_backend: str) -> str | None:
    """Return the cache outcome observed since the last reset, or None."""
    if execution_backend != "numba":
        return None
    from breos._numba_dispatch import jit_cache_state as _observed

    return _observed()


def aggregate_jit_cache_states(states: list[str]) -> str:
    """Summarise several observations into one claim about a run.

    ``cold`` beats ``warm`` because one compile means the run paid for a
    compile. ``unknown`` beats both: if any observation could not be
    classified, the run-level claim cannot be trusted either. An empty list is
    ``unknown`` too -- nothing observed is not evidence of a warm cache.

    This never raises. Provenance bookkeeping must not be able to fail a run
    that produced valid results.
    """
    if not states or any(state not in {"warm", "cold"} for state in states):
        return UNKNOWN_JIT_CACHE_STATE
    return "cold" if "cold" in states else "warm"

"""Hands the strings of an MPPT input to the compiled solver of strings in parallel, and checks what it returns.

Each string is a :class:`KernelString`, over the whole run. A shaded string is
the kernel's units on the steps where its modules see different light; on the
others, and for unshaded strings, it is one unit of whole modules, with its
cable already in their series resistance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from breos.execution import solve_in_threads
from breos.pv import _solver

if TYPE_CHECKING:
    from breos.pv.mismatch import _CompiledSteps


class KernelString(NamedTuple):
    """One string of an input, or ``parallel`` identical ones.

    ``scale`` is one string's current over one module's, at each step.
    ``even`` holds the steps where every module sees the same light and their
    five single-diode parameters, in one or more parts; ``shaded_steps`` are
    the others and ``shaded`` their units, whose current sees ``cable_ohm``.
    ``best_v`` and ``best_i`` are the string's own maximum power point, its
    current at module level.
    """

    parallel: int
    modules: int
    scale: np.ndarray
    even: Sequence[tuple[np.ndarray, Sequence[np.ndarray]]]
    shaded_steps: np.ndarray
    shaded: _CompiledSteps | None
    cable_ohm: float
    best_v: np.ndarray
    best_i: np.ndarray


class SharedPower(NamedTuple):
    """At each step asked for: the input's highest power and its voltage without limits, and the same within them.

    ``open_circuit`` is the highest of its strings' open-circuit voltages, and
    ``starts`` whether the input's own reaches the threshold.
    """

    free: np.ndarray
    free_v: np.ndarray
    power: np.ndarray
    voltage: np.ndarray
    open_circuit: np.ndarray
    starts: np.ndarray


def _positions(steps: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the sorted ``steps`` hold one of the sorted ``rows``, and which one."""
    at = np.searchsorted(rows, steps)
    found = np.flatnonzero(at < rows.size)
    found = found[rows[at[found]] == steps[found]]
    return found, at[found]


def _pack(strings: Sequence[KernelString], steps: np.ndarray) -> Any:
    """The kernel's arrays for the strings at ``steps``."""
    from breos.pv._shared_input_kernel import Strings

    units, parts = 1, 1
    for string in strings:
        if string.shaded is not None:
            units, parts = max(units, string.shaded.weight.shape[1]), max(parts, string.shaded.share.shape[3])
    one = (len(strings), steps.size)
    split = (*one, units, 2, parts)
    packed = Strings(
        weight=np.zeros((*one, units)),
        share=np.zeros(split),
        photo=np.zeros(split),
        shunt=np.zeros(split),
        saturation=np.zeros(one),
        series=np.zeros(one),
        diode=np.zeros(one),
        scale=np.stack([string.scale[steps] for string in strings]),
        amps=np.stack([string.parallel * string.scale[steps] for string in strings]),
        cable=np.zeros(one),
        best_v=np.stack([string.best_v[steps] for string in strings]),
        best_i=np.stack([string.best_i[steps] for string in strings]),
    )
    for s, string in enumerate(strings):
        for rows, params in string.even:
            at, of = _positions(steps, rows)
            photo, saturation, series, shunt, diode = (np.asarray(p, dtype=float)[of] for p in params)
            packed.weight[s, at, 0], packed.share[s, at, 0, 0, 0] = string.modules, 1.0
            packed.photo[s, at, 0, 0, 0], packed.shunt[s, at, 0, 0, 0] = photo, shunt
            packed.saturation[s, at], packed.series[s, at], packed.diode[s, at] = saturation, series, diode
        if string.shaded is not None:
            at, of = _positions(steps, string.shaded_steps)
            kept = string.shaded.weight.shape[1]
            packed.weight[s, at, :kept] = string.shaded.weight[of]
            for name in ("share", "photo", "shunt"):
                getattr(packed, name)[s, at, :kept] = getattr(string.shaded, name)[of]
            for name in ("saturation", "series", "diode"):
                getattr(packed, name)[s, at] = getattr(string.shaded, name)[of]
            packed.cable[s, at] = string.scale[steps[at]] * string.cable_ohm
    # A string without a unit at a step, as one without light in a dark array, carries nothing there.
    packed.amps[packed.weight[:, :, 0] == 0.0] = 0.0
    return packed


def solve_shared(
    strings: Sequence[KernelString],
    steps: np.ndarray,
    bypass_v: float,
    v_min: float = 0.0,
    v_max: float = np.inf,
    current_limit: float = np.inf,
    string_limit: float = np.inf,
    threshold: float = 0.0,
    location: dict[str, Any] | None = None,
) -> SharedPower:
    """The highest power of strings in parallel at ``steps``, sorted, without limits and within them.

    ``current_limit`` is the input's, ``string_limit`` each string's and
    ``threshold`` the open-circuit voltage at which the input can start.
    """
    from breos.pv._shared_input_kernel import solve_inputs

    limits = (float(v_min), float(v_max), float(current_limit), float(string_limit), float(threshold))

    def solve(part: slice) -> tuple[np.ndarray, ...]:
        return solve_inputs(_pack(strings, steps[part]), float(bypass_v), *limits)

    solved = SharedPower(*solve_in_threads(solve, steps.size, 250))
    failed = np.flatnonzero(~np.isfinite(solved.free + solved.power))
    if failed.size:
        location = {**_solver.solver_location(), **(location or {})}
        label = _solver._step_label(failed[0], (steps.size,), steps, location)
        equipment = "".join(f", {key}={value}" for key, value in location.items() if key != "steps")
        raise ValueError(
            f"The compiled module shading solver found no finite power on {failed.size} of {steps.size} steps, "
            f"the first at step {label}{equipment}; use execution_backend='python'"
        )
    return solved

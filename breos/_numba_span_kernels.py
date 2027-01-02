"""Compile the passes over many days of a run.

Like :mod:`breos._numba_dispatch_kernels`, this holds no logic and needs Numba.

Numba keys its disk cache on the file that defines the compiled function, but
these functions call code of several files, and an edit to one of those would
leave the cached machine code stale. So each kernel is defined inside a
function whose argument is a digest of every source file it compiles: the
digest is a closure value, closure values are part of Numba's key, and any
edit recompiles.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from numba import njit
from numba.extending import register_jitable

from breos import (
    _battery_span,
    _daily_targets,
    _dispatch,
    _hourly_plan,
    _planner_span,
    _row_totals,
    _vehicle_span,
    constants,
)

# Registers the helpers of breos._dispatch and the rainflow scan as jitable.
from breos import _numba_dispatch_kernels as _registered
from breos.degradation import _native_day_kernel, _rainflow_kernel, native

for _helper in (
    _rainflow_kernel.rainflow_day,
    native._one_cycle_fade,
    native._calendar_fade,
    _native_day_kernel.pairwise_mean,
    _native_day_kernel.cycle_fade,
    _native_day_kernel.copy_values,
    _native_day_kernel.save_rainflow,
    _native_day_kernel.age_pack_day,
    _native_day_kernel.needs_end_of_life_check,
    _native_day_kernel.grow_resistance,
    native.resistance_to_efficiency,
    _native_day_kernel.age_battery_day,
    _native_day_kernel.undo_battery_day,
    _native_day_kernel.open_next_day,
    _row_totals.add_day,
    _row_totals.finish_totals,
    _battery_span.coupling_day,
    _battery_span.battery_span,
    _vehicle_span.vehicle_span,
    _planner_span.interpolate,
    _planner_span.mark_neighbours,
    _planner_span.run_candidates,
    _planner_span.same_first_day,
    _planner_span.plan_target,
    _hourly_plan.plan_steps,
    _planner_span.plan_day_by_hours,
    _planner_span.planner_span,
):
    register_jitable(**_registered._OPTIONS)(_helper)


def _digest(*modules: Any) -> str:
    """One digest of the modules' source files."""
    digest = hashlib.sha256()
    for module in modules:
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def _compile_battery_span(sources: str) -> Any:
    @njit(cache=True, nogil=True, **_registered._OPTIONS)
    def battery_span_kernel(*arguments):
        sources  # noqa: B018 - read so that it is a closure value, and part of the cache key
        return _battery_span.battery_span(*arguments)

    return battery_span_kernel


battery_span_kernel = _compile_battery_span(
    _digest(_registered, _dispatch, constants, _rainflow_kernel, native, _native_day_kernel, _row_totals, _battery_span)
)


def _compile_vehicle_span(sources: str) -> Any:
    @njit(cache=True, nogil=True, **_registered._OPTIONS)
    def vehicle_span_kernel(*arguments):
        sources  # noqa: B018 - as above
        return _vehicle_span.vehicle_span(*arguments)

    return vehicle_span_kernel


vehicle_span_kernel = _compile_vehicle_span(
    _digest(_registered, _dispatch, constants, _rainflow_kernel, native, _native_day_kernel, _vehicle_span)
)


def _compile_planner_span(sources: str) -> Any:
    @njit(cache=True, nogil=True, **_registered._OPTIONS)
    def planner_span_kernel(*arguments):
        sources  # noqa: B018 - as above
        return _planner_span.planner_span(*arguments)

    return planner_span_kernel


planner_span_kernel = _compile_planner_span(
    _digest(
        _registered,
        _dispatch,
        _daily_targets,
        _hourly_plan,
        constants,
        _rainflow_kernel,
        native,
        _native_day_kernel,
        _planner_span,
    )
)

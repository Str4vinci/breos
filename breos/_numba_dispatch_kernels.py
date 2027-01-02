"""Compile the shared dispatch functions with Numba.

Nothing here is dispatch logic. :func:`breos._dispatch._dispatch_day` and the
scalar helpers it calls are the functions the Python backend runs; this module
registers the helpers as jitable and compiles the day loop from the same
function object, so the two backends execute one source.

The day loop lives at module scope in :mod:`breos._dispatch` rather than in a
factory for one reason: Numba's on-disk cache. Its index key for a function
defined inside another function includes the closure cell contents, which are
not stable across processes, so such a function misses the cache in every new
process and appends a fresh ``.nbc`` entry each time.

The cache is keyed on the day loop's own source file, so every compiled
helper, the inverter cores included, lives in :mod:`breos._dispatch`. Numba
freezes module globals at compile time, and constants imported from
:mod:`breos.constants` are not part of that key: after editing one, clear
``breos/__pycache__/_dispatch.*.nb[ic]`` (or the ``NUMBA_CACHE_DIR``), or the
compiled backend keeps the old value and the parity tests will say so.

Importing this module requires Numba. :mod:`breos._numba_dispatch` must stay
importable without it -- that is where the availability check and the friendly
error live -- so this module is imported lazily from there, never at its top.

One compiled function is not shared with the Python backend:
:func:`breos.degradation._rainflow_kernel.rainflow_day`, the native rainflow
count's daily scan on arrays. The Python backend keeps the numpy scan of
``breos._rainflow.RainflowCounter``; the two repeat the same float64 arithmetic in the
same order, and ``tests/test_degradation_protocol.py`` holds both, and the
interpreted kernel, to a per-sample reference by repr.

``fastmath=False`` is deliberate: enabling it would let LLVM reassociate and
contract the arithmetic and would break bit identity with the Python backend.
"""

from __future__ import annotations

from typing import Any

from numba import njit
from numba.core.options import DefaultOptions
from numba.extending import register_jitable

from breos import _dispatch, _hourly_plan
from breos.degradation import _rainflow_kernel

# These functions use the arrays they are given and allocate none, so they are built without Numba's
# reference counting, which took a quarter of a compiled year. A function that allocates fails to build.
# The option is an internal one: a Numba without it only loses the speed.
_OPTIONS: dict[str, Any] = {"fastmath": False}
if hasattr(DefaultOptions, "_nrt"):
    _OPTIONS["_nrt"] = False

# Inlined into their callers. The DC step is called in the day loop and by the daily planner, and takes
# 25 arguments, most of them on the stack. The inverter conversions stay calls: inlined, they double the compile time of a
# planner run and make no step faster.
_INLINED = (_dispatch._square, _dispatch._dispatch_dc_step)

for _inlined in _INLINED:
    register_jitable(forceinline=True, **_OPTIONS)(_inlined)

for _helper in (
    _dispatch._curve_efficiency,
    _dispatch._product_residual,
    _dispatch._curve_ac,
    _dispatch._curve_dc,
    _dispatch._cable_gross,
    _dispatch._dc_ac,
    _dispatch._dc_for_ac,
    _dispatch._charge,
    _dispatch._grid_charge,
    _dispatch._combined_conversion,
    _dispatch._derated_cap,
    _dispatch.lfp_capacity_factor,
    _dispatch.compute_cell_temperature,
    _dispatch._apply_capacity_window,
    _dispatch._shared_inverter_export_dc,
    _dispatch._battery_inverter_charge,
    _dispatch._battery_inverter_charge_input,
    _dispatch._dispatch_ac_step,
    _dispatch._site_cut_shares,
    _dispatch._cut_site_pv,
    _dispatch._apply_site_limits,
    _dispatch._dispatch_vehicle_step,
    _dispatch._vehicle_drive,
    _dispatch._dispatch_vehicle_away_step,
    _dispatch._dispatch_day,
    _dispatch._shared_dispatch_day,
):
    register_jitable(**_OPTIONS)(_helper)

_dispatch_day_kernel = njit(cache=True, nogil=True, **_OPTIONS)(_dispatch._dispatch_day)
# This one allocates its work arrays.
_dispatch_day_candidates_kernel = njit(cache=True, fastmath=False, nogil=True)(_dispatch._dispatch_day_candidates)
for _plan_helper in (
    _hourly_plan.stage_opening,
    _hourly_plan.stage_flows,
    _hourly_plan.cost_at,
    _hourly_plan.sum_steps,
):
    register_jitable(**_OPTIONS)(_plan_helper)

_hourly_plan_kernel = njit(cache=True, nogil=True, **_OPTIONS)(_hourly_plan.plan_steps)
_dc_ac_steps_kernel = njit(cache=True, nogil=True, **_OPTIONS)(_dispatch._dc_ac_steps)

for _rainflow_helper in (_rainflow_kernel._emit_cycle, _rainflow_kernel._push_reversal):
    register_jitable(**_OPTIONS)(_rainflow_helper)

_rainflow_day_kernel = njit(cache=True, nogil=True, **_OPTIONS)(_rainflow_kernel.rainflow_day)

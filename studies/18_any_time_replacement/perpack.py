"""Per-pack end-of-life thresholds, patched into the projected optimizer's projection loop.

BREOS replaces a pack when its health crosses one eol_percentage. Health only falls between
swaps, so "replace pack k when its health reaches e_k" covers every replacement time to the
resolution of the e_k grid, which is what deciding at any time (not only at the threshold
crossing) can reach. thresholds = (e_1, e_2, ...): e_k is pack k's threshold, None keeps
pack k to the end (it is retired at zero health). Packs past the tuple keep the last entry.

The battery_config(soh) callback the loop calls once per year sees a new pack as a rise in
the carried health; that is how the patch knows which pack it builds.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace

import breos.optimization as O

_ORIG = O.project_years
_STATE: dict = {"thresholds": None}


def _patched(years, year_inputs, *, battery_config, **kw):
    thresholds = _STATE["thresholds"]
    if thresholds is None:
        return _ORIG(years, year_inputs, battery_config=battery_config, **kw)
    seen = {"pack": 0, "soh": None}

    def cfg(soh_pct: float):
        if seen["soh"] is not None and soh_pct > seen["soh"] + 1e-9:
            seen["pack"] += 1
        seen["soh"] = soh_pct
        c = battery_config(soh_pct)
        e = thresholds[min(seen["pack"], len(thresholds) - 1)]
        if e is None:
            return replace(c, enable_replacement=False)
        return replace(c, eol_percentage=float(e))

    return _ORIG(years, year_inputs, battery_config=cfg, **kw)


O.project_years = _patched


@contextlib.contextmanager
def per_pack(thresholds):
    _STATE["thresholds"] = None if thresholds is None else tuple(thresholds)
    try:
        yield
    finally:
        _STATE["thresholds"] = None

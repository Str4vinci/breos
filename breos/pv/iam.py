"""Focused incidence-angle modifier kernels used by :mod:`breos.solar`.

The beam IAM uses the selected pvlib model (``ashrae`` by default, preserving
BREOS's historical behaviour); diffuse components are only weighted when the
caller opts in via ``diffuse_iam="marion"``. Inputs are assumed already
validated by :mod:`breos.pv.model_options`.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pvlib

# BREOS IAM model name -> pvlib beam-IAM callable. Bound explicitly, and at
# import, so that a pvlib rename fails when the package loads rather than
# midway through a simulation. ``breos.pv.model_options.resolve_pv_model_options``
# owns validating the name, so the keys here must track ``IAM_MODELS``.
_IAM_MODELS = {
    "ashrae": pvlib.iam.ashrae,
    "physical": pvlib.iam.physical,
    "martin_ruiz": pvlib.iam.martin_ruiz,
}

# Tilt resolution of the cached Marion multiplier grid. The integrated sky and
# ground multipliers vary smoothly and slowly over tilt, so 0.5 degrees is far
# finer than the ~0.5-1% effect the diffuse IAM itself corrects for.
_MARION_DIFFUSE_GRID_STEP_DEG = 0.5

# (lo, hi, step) -> (tilt grid, {"sky"/"ground": multipliers}). Keyed by the
# rounded-out tilt span so repeated years or Monte Carlo runs over the same
# tracker geometry reuse one grid. Unbounded, but each entry is a few thousand
# floats and the number of distinct spans in a session is tiny.
_marion_diffuse_grid_cache: dict[tuple[str, float, float, float], tuple[np.ndarray, dict[str, np.ndarray]]] = {}


def _marion_sky_ground(surface_tilt, iam_model: str) -> dict[str, Any]:
    """pvlib's ``marion_diffuse`` sky and ground multipliers, without its horizon.

    ``marion_diffuse`` integrates each region on its own, and BREOS never reads
    the horizon, so this makes the same two ``marion_integrate`` calls and
    returns the same floats for about a fifth less work.
    """
    iam_function = functools.partial(_IAM_MODELS[iam_model])
    return {region: pvlib.iam.marion_integrate(iam_function, surface_tilt, region) for region in ("sky", "ground")}


@functools.lru_cache(maxsize=1024)
def _marion_sky_ground_at(surface_tilt: float, iam_model: str) -> tuple[float, float]:
    """:func:`_marion_sky_ground` at one float64 tilt, cached for fixed tilts and tracker grid points alike."""
    multipliers = _marion_sky_ground(surface_tilt, iam_model)
    return float(multipliers["sky"]), float(multipliers["ground"])


def _marion_diffuse(surface_tilt, iam_model: str) -> dict[str, Any]:
    """Return Marion diffuse IAM for *iam_model*, interpolating large tilt arrays.

    pvlib's exact Marion integration is fast for fixed tilt but expensive for
    tracker arrays with thousands of distinct angles. The integrated
    sky/ground multipliers are smooth over tilt, so a cached 0.5 degree grid
    keeps tracker runs tractable without changing the scalar fixed-tilt path.
    """
    # pvlib integrates numerically on every call, so a fixed tilt given as a
    # Python int or float (or np.float64) is cached: pvlib computes those in
    # float64 and returns floats. Other scalar types (float32, longdouble,
    # bool) and 0-d arrays change pvlib's precision or return type, so they
    # stay on the uncached path below.
    if type(surface_tilt) in (int, float, np.float64):
        sky, ground = _marion_sky_ground_at(float(surface_tilt), iam_model)
        return {"sky": sky, "ground": ground}
    tilt_array = np.asarray(surface_tilt, dtype=float)
    # Small inputs (scalar fixed tilt, or a handful of angles) go straight to
    # pvlib so the common case stays bit-for-bit exact.
    if tilt_array.ndim == 0 or tilt_array.size <= 16:
        return _marion_sky_ground(surface_tilt, iam_model)

    finite = tilt_array[np.isfinite(tilt_array)]
    if finite.size == 0:
        zeros = np.zeros_like(tilt_array, dtype=float)
        return {"sky": zeros, "ground": zeros}

    step = _MARION_DIFFUSE_GRID_STEP_DEG
    lo = math.floor(float(finite.min()) / step) * step
    hi = math.ceil(float(finite.max()) / step) * step
    key = (iam_model, lo, hi, step)

    if key not in _marion_diffuse_grid_cache:
        grid = np.arange(lo, hi + step / 2.0, step)
        points = np.array([_marion_sky_ground_at(float(tilt), iam_model) for tilt in grid])
        _marion_diffuse_grid_cache[key] = (grid, {"sky": points[:, 0].copy(), "ground": points[:, 1].copy()})

    grid, values = _marion_diffuse_grid_cache[key]
    # NaN tilts (below-horizon tracker steps) are pinned to the grid floor;
    # their POA components are zeroed by the caller, so the value is unused.
    interp_tilt = np.nan_to_num(tilt_array, nan=lo)
    return {region: np.interp(interp_tilt, grid, region_values) for region, region_values in values.items()}


@dataclass(frozen=True)
class FrontIAM:
    """The incidence-angle multipliers of one orientation, the same for every panel that faces that way.

    ``sky`` and ``ground`` are None when the modifier reaches the beam only.
    """

    beam: np.ndarray
    sky: np.ndarray | None = None
    ground: np.ndarray | None = None

    def effective_irradiance(self, direct, sky, ground, diffuse=None) -> np.ndarray:
        """Front effective irradiance in W/m2 from plane-of-array parts without NaN.

        ``diffuse`` is the diffuse total, read only when the modifier reaches
        the beam alone; None is ``sky + ground``.
        """
        if self.sky is None or self.ground is None:
            return direct * self.beam + (sky + ground if diffuse is None else diffuse)
        return direct * self.beam + sky * self.sky + ground * self.ground


def front_iam(aoi, surface_tilt, diffuse_iam: str, iam_model: str = "ashrae") -> FrontIAM:
    """The beam IAM at ``aoi`` and, with ``diffuse_iam="marion"``, the matching diffuse multipliers.

    Both names must already be resolved; an unrecognised ``iam_model`` raises
    ``KeyError`` here rather than being validated, because
    :func:`breos.pv.model_options.resolve_pv_model_options` owns that check.
    """
    beam = np.nan_to_num(np.asarray(_IAM_MODELS[iam_model](aoi), dtype=float), nan=0.0)
    if diffuse_iam != "marion":
        return FrontIAM(beam)
    # Marion (2017) view-factor-integrated IAM on the diffuse components,
    # using the same beam model as above. Transposition
    # folds any horizon-brightening term into poa_sky_diffuse, so the sky
    # multiplier covers it too.
    multipliers = _marion_diffuse(surface_tilt, iam_model)
    return FrontIAM(
        beam,
        sky=np.nan_to_num(np.asarray(multipliers["sky"], dtype=float), nan=0.0),
        ground=np.nan_to_num(np.asarray(multipliers["ground"], dtype=float), nan=0.0),
    )

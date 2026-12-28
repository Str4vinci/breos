"""Represented shaded-string curves shared by the solver tests."""

from dataclasses import replace

import numpy as np
import pvlib

from breos.pv.mismatch import ShadedStringCurve
from breos.pv.shading import ModuleShading
from breos.pv_modules import get_module
from breos.solar import IrradianceParts

SEED = 80621
CASES = 16
LAYOUTS = [(3, 1, None), (3, 2, -3.0), (2, 2, -5.5), (6, 1, -15.0)]


def represented(seed, diodes, parallel, breakdown, cases=CASES, step=None, cable_ohm=0.2, light=1.0):
    rng = np.random.default_rng(seed)
    module = replace(
        get_module("Generic_400W"),
        bypass_diodes=diodes,
        cell_strings_in_parallel=parallel,
        breakdown_voltage_v=breakdown,
    )
    azimuth = np.arange(cases) * 360 / cases
    one = np.ones(cases)
    parts = IrradianceParts(
        beam=rng.uniform(300, 1100, cases) * light,
        circumsolar=one * 0,
        sky=rng.choice([0.0, 5.0, 80.0], cases) * light,
        other=one * 0,
        temp_cell=rng.uniform(-10, 65, cases),
        sun_azimuth=azimuth,
        sun_elevation=one * 50,
        pv_params=module,
    )
    positions = module.N_Cells / parallel / diodes

    chain_index = 0

    def chain():
        nonlocal chain_index
        limiting = rng.uniform(0.1, 1.0, cases)
        mean = limiting * rng.uniform(1 / positions, 1.0, cases)
        # Structured steps include weakly separated knees and one dark cell.
        mean[0], limiting[0] = 1 / positions, 1.0
        # Three current levels with about equal current times active area:
        # high-current bypass peaks compete with low-current full-string peaks.
        group = (chain_index // parallel) / (4 * diodes)
        mean[1] = limiting[1] = 0.0 if group < 0.25 else (0.5 if group < 0.5 else 0.75)
        chain_index += 1
        return {"beam_shaded_fraction": [mean.tolist()], "limiting_shaded_fraction": [limiting.tolist()]}

    modules = []
    for _ in range(4):
        substrings = []
        for _ in range(diodes):
            substrings.append({"halves": [chain() for _ in range(parallel)]} if parallel > 1 else chain())
        modules.append({"substrings": substrings})
    scale = rng.uniform(0.85, 1.0, cases)
    if step is not None:
        azimuth = azimuth[step : step + 1]
        scale = scale[step : step + 1]
        parts = replace(
            parts,
            **{
                key: getattr(parts, key)[step : step + 1]
                for key in ("beam", "circumsolar", "sky", "other", "temp_cell", "sun_azimuth", "sun_elevation")
            },
        )
        for entry in modules:
            for substring in entry["substrings"]:
                for half in substring.get("halves", [substring]):
                    for key in ("beam_shaded_fraction", "limiting_shaded_fraction"):
                        half[key] = [[half[key][0][step]]]
    shading = ModuleShading.from_mapping(
        {"azimuth_deg": azimuth.tolist(), "elevation_deg": [50], "modules": modules}
    ).for_module(diodes, parallel)
    return ShadedStringCurve(shading, parts, scale, len(modules), cable_ohm=cable_ohm)


def fail_the_first_lit_solve(monkeypatch, on_retry=lambda: None):
    """Fail the first lit row of the first Newton maximum-power solve, so one step is recovered.

    Returns the list that holds that row once it has happened; ``on_retry`` runs at each Brent solve.
    """
    original = pvlib.pvsystem.max_power_point
    failed = []

    def forced(*args, method="newton", **kwargs):
        result = original(*args, method=method, **kwargs)
        if method == "newton" and not failed:
            failed.append(np.flatnonzero(np.asarray(args[0]) > 0.1)[0])
            result["p_mp"][failed[0]] = np.nan
        elif method == "brentq":
            on_retry()
        return result

    monkeypatch.setattr(pvlib.pvsystem, "max_power_point", forced)
    return failed

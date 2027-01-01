"""Check that BREOS works with its core dependencies only, no extras installed.

CI runs this after ``uv sync --locked`` (no extras): every module imports except
those that name their extra, and an App run completes at both resolutions
with each degradation engine. A runtime import of an optional package
(matplotlib, numba, pymoo, rainflow, timezonefinder, requests-cache,
openmeteo-requests, openpyxl) on a core path fails here.

Usage: python tools/check_core_install.py
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import sys
from pathlib import Path

OPTIONAL = (
    "matplotlib",
    "numba",
    "pymoo",
    "rainflow",
    "timezonefinder",
    "requests_cache",
    "openmeteo_requests",
    "openpyxl",
    "pyarrow",
)
# Modules that exist for one extra and say so when it is missing.
EXTRA_ONLY = {
    "breos._numba_dispatch_kernels": "numba",
    "breos._numba_span_kernels": "numba",
    "breos.degradation._blast_kernel": "llvmlite",  # comes with the numba extra
    "breos.pv._panel_kernel": "numba",
    "breos.pv._shaded_string_kernel": "numba",
    "breos.pv._shared_input_kernel": "numba",
    "breos.plotting": "matplotlib",
}
WEATHER = (
    Path(__file__).resolve().parents[1] / "validation" / "data" / "weather" / "porto_tmy_2005_2023_pvgis-sarah3.csv.gz"
)


def main() -> int:
    installed = [name for name in OPTIONAL if importlib.util.find_spec(name) is not None]
    if installed:
        print(f"not a core-only environment: {', '.join(installed)} installed", file=sys.stderr)
        return 1

    import breos

    failures = []
    for module in pkgutil.walk_packages(breos.__path__, "breos."):
        try:
            importlib.import_module(module.name)
        except ImportError as error:
            extra = EXTRA_ONLY.get(module.name)
            if extra is None or extra not in str(error):
                failures.append(f"{module.name}: {error}")
    for failure in failures:
        print(f"import failed without extras: {failure}", file=sys.stderr)

    from breos import App

    base = {
        "location": "porto",
        "n_modules": 8,
        "annual_consumption_kwh": 3500,
        "start_date": "2023-01-01",
        "battery_kwh": 5.0,
        "weather_file": str(WEATHER),
        "solar_position": "mid-interval",
        "projection_years": 2,
    }
    for resolution in ("h", "15min"):
        for engine in (
            {"degradation_engine": "native"},
            {"degradation_engine": "blast", "blast_model": "lfp_gr_250ah_prismatic"},
        ):
            app = App({**base, "resolution": resolution, **engine})
            app.simulate()
            result = app.result()
            print(f"{resolution:5s} {engine['degradation_engine']:6s} npv_savings {result['npv_savings']}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

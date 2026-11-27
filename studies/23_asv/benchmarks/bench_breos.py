"""Study 23: asv benchmarks for BREOS's public entry points, run over release history.

Only the public, long-stable API is used (App with a location preset and a local weather
file, run_montecarlo), so the same file runs on every commit since v0.7.0 (the first with
weather_file). Weather: the PVGIS TMY and SARAH3 2005-2023 series of Porto from the
long-run studies (_shared/data). A benchmark the commit can't run raises NotImplementedError
in setup and is skipped.
"""

import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "_shared" / "data"
TMY = str(DATA / "porto_tmy_pvgis.csv")
SERIES = str(DATA / "porto_pvgis_sarah3_2005_2023.csv")
BASE = {
    "location": "porto",
    "weather_file": TMY,
    "n_modules": 10,
    "annual_consumption_kwh": 4000,
    "battery_kwh": 5.0,
    "cost_preset": "residential_pt",
    "resolution": "h",
    "start_date": "2023-01-01",
}


def _app(**over):
    from breos import App

    warnings.simplefilter("ignore")
    try:
        app = App({**BASE, **over})
    except (ValueError, KeyError, TypeError) as e:
        raise NotImplementedError(str(e))
    app.simulate()
    return app


class AppRuns:
    """One App run; warm (setup runs a first simulation so numba is compiled)."""

    timeout = 600
    params = [("pv_only_1y", "battery_1y", "battery_20y", "battery_1y_15min")]
    param_names = ["case"]
    CASES = {
        "pv_only_1y": {"battery_kwh": 0.0, "projection_years": 1},
        "battery_1y": {"projection_years": 1},
        "battery_20y": {"projection_years": 20},
        "battery_1y_15min": {"projection_years": 1, "resolution": "15min"},
    }

    def setup(self, case):
        _app(**self.CASES[case])

    def time_app(self, case):
        _app(**self.CASES[case])

    def peakmem_app(self, case):
        _app(**self.CASES[case])


class MonteCarlo:
    timeout = 900
    number = 1
    repeat = 3

    def setup(self):
        from breos.montecarlo import MonteCarloSettings

        warnings.simplefilter("ignore")
        self.settings = MonteCarloSettings(weather_file=SERIES, n_runs=10, years_per_run=10, seed=1, n_procs=1)
        self.config = {k: v for k, v in BASE.items() if k != "weather_file"} | {"projection_years": 10}
        self.time_mc_10x10y()

    def time_mc_10x10y(self):
        from breos.montecarlo import run_montecarlo

        run_montecarlo(self.config, self.settings)


def track_cold_first_run_s():
    """A fresh process with an empty numba cache: import + one 1-year App run (what a CLI user pays first)."""
    code = (
        "import time, warnings; warnings.simplefilter('ignore'); t=time.perf_counter(); "
        "import sys; sys.path.insert(0, %r); from bench_breos import _app; _app(projection_years=1); "
        "print(time.perf_counter()-t)" % str(Path(__file__).resolve().parent)
    )
    with tempfile.TemporaryDirectory() as cache:
        env = {**os.environ, "NUMBA_CACHE_DIR": cache}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    if out.returncode:
        raise NotImplementedError(out.stderr[-500:])
    return float(out.stdout.strip().splitlines()[-1])


track_cold_first_run_s.unit = "s"
track_cold_first_run_s.timeout = 700

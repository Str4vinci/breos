"""Study 20: what do the economic decision's 2n extra projections cost in wall time?

App runs (Porto TMY, 10 modules, 4,000 kWh, residential_pt) under the threshold rule and the
economic decision, over horizons and end-of-life thresholds chosen to give 0 to ~10 swaps, for
the native v1 model and BLAST LMO, hourly and 15-min. Each pair is timed `--repeat` times in
one warm process (numba compiled first), serially, so the times are comparable.

Prefix reuse: every branch (k swaps, then keep/retire) is identical to the threshold run up
to the threshold run's crossing k+1. The years before that crossing's year could be copied
from the threshold run instead of re-simulated; `reusable_year_fraction` is the share of the
branches' simulated years that are such a shared prefix (whole years only).

Usage: uv run python run_runtime.py [--repeat 3] -> data/runtime.pkl
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _shared import sizing as S  # noqa: E402

OUT = HERE / "data"
HORIZONS = (5, 10, 20, 30, 40)
EOLS = (0.5, 0.7, 0.8, 0.9, 0.95)
ENGINES = {"v1": {}, "blast_lmo": {"degradation_engine": "blast", "blast_model": "lmo_gr_nissanleaf_66ah_2nd"}}
RES = ("h", "15min")


def config(years, eol, engine, res, decision):
    lat, lon, tz = S.SITES["porto"]
    return {"location": {"latitude": lat, "longitude": lon, "timezone": tz, "name": "porto"},
            "weather_file": str(S.DATA / "porto_tmy_pvgis.csv"), "n_modules": 10, "annual_consumption_kwh": 4000,
            "battery_kwh": 5.0, "cost_preset": "residential_pt", "projection_years": years, "resolution": res,
            "battery_eol_percentage": eol, "battery_replacement_decision": decision, **ENGINES[engine]}


def run(cfg):
    from breos import App

    t = time.perf_counter()
    app = App(cfg)
    app.simulate()
    r = app.result()
    return time.perf_counter() - t, r


def reusable(years: int, events: list[dict], swaps: int) -> float:
    """Share of the 2n branches' simulated years that repeat the threshold run's prefix."""
    if swaps == 0:
        return 0.0
    crossings = [e for e in events if e.get("action") == "replaced"]
    shared = 0
    for k in range(swaps):
        # "year" is the 1-based project year of the crossing; the years before it are shared.
        shared += 2 * (int(crossings[k]["year"]) - 1) if k < len(crossings) else 0
    return shared / (2 * swaps * years)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    path = OUT / "runtime.pkl"
    warnings.simplefilter("ignore")
    run(config(2, 0.7, "v1", "h", "threshold"))  # compile
    run(config(2, 0.7, "blast_lmo", "h", "threshold"))
    rows = []
    for res, engine, years, eol in itertools.product(RES, ENGINES, HORIZONS, EOLS):
        if res == "15min" and years > 20:
            continue
        for rep in range(a.repeat):
            ts, thr = run(config(years, eol, engine, res, "threshold"))
            te, eco = run(config(years, eol, engine, res, "economic"))
            rec = eco["battery_replacement_decision"]
            rows.append({"res": res, "engine": engine, "years": years, "eol": eol, "rep": rep,
                         "threshold_s": ts, "economic_s": te, "swaps": thr["battery_replacements"],
                         "projections": 1 + rec["extra_projections"], "eco_swaps": eco["battery_replacements"],
                         "gain": rec["chosen"]["npv"] - rec["threshold_npv"],
                         "reusable_year_fraction": reusable(years, thr["battery_end_of_life_events"], thr["battery_replacements"]),
                         "first_event": repr((thr["battery_end_of_life_events"] or [None])[0])})
            print(f"{time.strftime('%H:%M:%S')} {res} {engine} {years}y eol{eol} swaps={rows[-1]['swaps']} "
                  f"thr {ts:.1f}s eco {te:.1f}s", flush=True)
        pd.DataFrame(rows).to_pickle(path)


if __name__ == "__main__":
    main()

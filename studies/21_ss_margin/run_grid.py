"""Study 21: how much self-sufficiency margin on a TMY makes a target hold in actual years?

Study 11 found that a design meeting a grid-independence target on the TMY misses it in 30-50 %
of actual years, by about 1 point. This adds two household loads (2,500 and 7,000 kWh/yr) to
study 11's 4,000 kWh default grid (symlinked as *_load4000.pkl): every design on the
modules x battery grid, for 7 sites, the TMY and every SARAH3 year 2005-2023 repeated over
20 years, under the default threshold rule. analyze.py finds the margin.

Usage: uv run python run_grid.py [--workers N]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _shared import sizing as S  # noqa: E402

OUT = HERE / "data" / "grid"
LOADS = (2500.0, 7000.0)
WEATHERS = ["tmy", *S.YEARS]


def study(site, wkey, kwh):
    from breos.execution import require_backend
    from breos.optimization import _DesignStudy, resolve_optimization_config

    return _DesignStudy.resolve(S.weather(site, wkey), S.load(site, kwh),
                                resolve_optimization_config(S.site_config(site), battery_kwh=15.0), battery_kwh=15.0,
                                execution_backend=require_backend("numba"))


def job(args) -> str:
    site, wkey, kwh = args
    path = OUT / f"{site}_{wkey}_load{kwh:.0f}.pkl"
    if path.exists():
        return f"skip {path.name}"
    warnings.simplefilter("ignore")
    t = time.time()
    st = study(site, wkey, kwh)
    rows = []
    for m in S.MODULES:
        for b in S.BATTERY_KWH:
            r = S.score(st, m, b)
            rows.append({"site": site, "weather": str(wkey), "variant": f"load{kwh:.0f}", "modules": m,
                         "battery_kwh": b, **r})
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_pickle(tmp)
    tmp.rename(path)
    return f"done {path.name} {time.time() - t:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, w, k) for k in LOADS for s in S.SITES for w in WEATHERS]
    print(f"{len(jobs)} jobs", flush=True)
    with mp.Pool(a.workers, maxtasksperchild=4) as pool:
        for i, msg in enumerate(pool.imap_unordered(job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {time.strftime('%H:%M:%S')} {msg}", flush=True)


if __name__ == "__main__":
    main()

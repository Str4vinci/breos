"""Study 18: is deciding only at the end-of-life crossings enough?

PR #522's economic rule decides replace/keep/retire only when health crosses eol_percentage
(0.70). A swap later on (a kept pack replaced at 0.55, say) or earlier is never considered.
This brute-forces per-pack thresholds (perpack.py), which reach any replacement time to a
0.05-health resolution, over study 13's 126 cases (7 sites x 3 degradation models x 3 cost
cases x 5/10 kWh, 10 modules, TMY, 20 years):

  (None,)              never replace
  (e1, None)           one swap when pack 1 reaches e1, then keep
  (e1, e2, None)       two swaps, then keep
  (e1,), (e1, e2), (e1, e2, e3)   the last threshold repeats for every later pack

with e in 0.85, 0.80, ..., 0.35. The best of these is compared with the economic decision at
0.70 (study 17b) and study 13's best threshold-family rule.

Output: data/anytime/<site>_<model>.pkl. Usage: uv run python run_anytime.py [--workers N]
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from _shared import sizing as S  # noqa: E402

OUT = HERE / "data" / "anytime"
MODULES = 10
BATTERIES = (5.0, 10.0)
MODELS = {
    "v1": {},
    "v2": {"battery": {"calendar_model": "naumann_lam_field_calibrated_v2"}},
    "blast_lmo": {"battery": {"degradation_engine": "blast", "blast_model": "lmo_gr_nissanleaf_66ah_2nd"}},
}
COSTS = {
    "base": {},
    "cheap_storage": {"costs": {"storage_cost_per_kwh": 300.0}},
    "learning_5pct": {"financials": {"replacement_cost_learning": 0.05}},
}
GRID = tuple(round(0.85 - 0.05 * i, 2) for i in range(11))


def schedules() -> list[tuple]:
    out: list[tuple] = [(None,)]
    out += [(e, None) for e in GRID]
    out += [(a, b, None) for a, b in itertools.product(GRID, GRID)]
    out += [(e,) for e in GRID]
    out += list(itertools.product(GRID, GRID))
    out += list(itertools.product(GRID, GRID, GRID))
    return out


SCHEDULES = schedules()


def label(s: tuple) -> str:
    return "-".join("keep" if e is None else f"{e:.2f}" for e in s) + ("" if s[-1] is None else "+")


def job(args):
    site, model, cost, chunk = args
    warnings.simplefilter("ignore")
    from perpack import per_pack

    over = S.merge(S.merge({}, MODELS[model]), COSTS[cost])
    st = S.design_study(site, S.site_config(site, over), S.tmy(site))
    rows = []
    for s in chunk:
        with per_pack(s):
            for b in BATTERIES:
                r = S.score(st, MODULES, b)
                rows.append({"site": site, "model": model, "cost": cost, "schedule": label(s), "battery_kwh": b,
                             "NPV": r["Projected_NPV"], "replacements": r["Projected_Total_Replacements"],
                             "final_soh": r["Projected_Final_SOH_%"], "gi": r["Projected_Grid_Independence_%"],
                             "first_eol_years": r["Projected_First_End_Of_Life_Years"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(SCHEDULES)} schedules per case", flush=True)
    for site in S.SITES:
        for model in MODELS:
            path = OUT / f"{site}_{model}.pkl"
            if path.exists():
                continue
            t = time.time()
            chunks = [SCHEDULES[i:i + a.chunk] for i in range(0, len(SCHEDULES), a.chunk)]
            jobs = [(site, model, c, ch) for c in COSTS for ch in chunks]
            with mp.Pool(a.workers, maxtasksperchild=10) as pool:
                rows = [r for part in pool.imap_unordered(job, jobs) for r in part]
            pd.DataFrame(rows).to_pickle(path)
            print(f"{time.strftime('%H:%M:%S')} {site} {model}: {len(rows)} scores in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()

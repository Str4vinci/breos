"""Study 18b: the any-time check where replacement pays.

In study 18's 126 cases the best schedule never replaces, so they cannot show a missed later or
earlier swap. 18b uses cost cases where the economic decision buys 1-3 swaps (probe 2026-11-28):
cheap storage, a 25-30 year horizon and replacement-price learning. Grid 0.85..0.45 (9 values,
910 schedules); v1 and v2 calendar models; 7 sites x 5/10 kWh; 10 modules, TMY.
Each case is also scored with the economic decision at 0.70 (column schedule = "economic").

Output: data/anytime_b/<site>_<model>.pkl. Usage: uv run python run_anytime_b.py [--workers N]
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
from run_anytime import BATTERIES, MODULES, label  # noqa: E402

OUT = HERE / "data" / "anytime_b"
MODELS = {"v1": {}, "v2": {"battery": {"calendar_model": "naumann_lam_field_calibrated_v2"}}}
LONG = {"simulation": {"years_projection": 30}, "financials": {"project_lifespan": 30}}
COSTS = {
    "cheap150_30y": S.merge({"costs": {"storage_cost_per_kwh": 150.0}}, LONG),
    "cheap100_learn10_30y": S.merge({"costs": {"storage_cost_per_kwh": 100.0}, "financials": {"replacement_cost_learning": 0.10}}, LONG),
    "cheap150_learn5_25y": {"costs": {"storage_cost_per_kwh": 150.0}, "simulation": {"years_projection": 25},
                            "financials": {"project_lifespan": 25, "replacement_cost_learning": 0.05}},
}
GRID = tuple(round(0.85 - 0.05 * i, 2) for i in range(9))


def schedules() -> list:
    out: list = [(None,)] + [(e, None) for e in GRID] + [(a, b, None) for a, b in itertools.product(GRID, GRID)]
    out += [(e,) for e in GRID] + list(itertools.product(GRID, GRID)) + list(itertools.product(GRID, GRID, GRID))
    return out + ["economic"]


SCHEDULES = schedules()


def job(args):
    site, model, cost, chunk = args
    warnings.simplefilter("ignore")
    from perpack import per_pack

    over = S.merge(S.merge({}, MODELS[model]), COSTS[cost])
    st = S.design_study(site, S.site_config(site, over), S.tmy(site))
    eco = None
    rows = []
    for s in chunk:
        if s == "economic":
            eco = eco or S.design_study(site, S.site_config(site, S.merge(S.merge({}, over), {"battery": {"replacement_decision": "economic"}})), S.tmy(site))
            study, ctx, lab = eco, per_pack(None), "economic"
        else:
            study, ctx, lab = st, per_pack(s), label(s)
        with ctx:
            for b in BATTERIES:
                r = S.score(study, MODULES, b)
                rows.append({"site": site, "model": model, "cost": cost, "schedule": lab, "battery_kwh": b,
                             "NPV": r["Projected_NPV"], "replacements": r["Projected_Total_Replacements"],
                             "final_soh": r["Projected_Final_SOH_%"], "gi": r["Projected_Grid_Independence_%"],
                             "first_eol_years": r["Projected_First_End_Of_Life_Years"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=30)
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

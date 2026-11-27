"""Study 17b: study 13's 126 cases with the economic decision, at each end-of-life threshold.

Study 13 brute-forced BREOS's threshold rule family (eol x min remaining years x skipped action,
plus never). Here every case is scored again with replacement_decision = "economic" at each
eol_percentage of that family (no minimum remaining years). Study 13's policy pickles are
symlinked into data/policy, so analyze_policy.py reads both.

Output: data/policy_economic/<site>_<model>.pkl.
Usage: uv run python run_policy.py [--workers N]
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

OUT = HERE / "data" / "policy_economic"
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
EOL = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
POLICIES = {f"econ_eol{e:.2f}": {"battery": {"eol_percentage": e, "replacement_decision": "economic"}} for e in EOL}


def job(args):
    site, model, cost, policy = args
    warnings.simplefilter("ignore")
    over = S.merge(S.merge(S.merge({}, MODELS[model]), COSTS[cost]), POLICIES[policy])
    st = S.design_study(site, S.site_config(site, over), S.tmy(site))
    rows = []
    for b in BATTERIES:
        t = time.perf_counter()
        r = S.score(st, MODULES, b)
        rows.append({"site": site, "model": model, "cost": cost, "policy": policy, "battery_kwh": b,
                     "score_s": time.perf_counter() - t, **r})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for site in S.SITES:
        for model in MODELS:
            path = OUT / f"{site}_{model}.pkl"
            if path.exists():
                continue
            t = time.time()
            jobs = [(site, model, c, p) for c in COSTS for p in POLICIES]
            with mp.Pool(a.workers, maxtasksperchild=50) as pool:
                rows = [r for chunk in pool.imap_unordered(job, jobs, chunksize=2) for r in chunk]
            pd.DataFrame(rows).to_pickle(path)
            print(f"{time.strftime('%H:%M:%S')} {site} {model}: {len(jobs)} jobs in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()

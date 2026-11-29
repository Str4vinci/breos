"""Study 18b probe: does the economic decision at a lower eol_percentage close the any-time gap?

Scores every 18b case with replacement_decision = "economic" at eol 0.50-0.70 and compares with
the any-time best. Output: data/econ_eol_b.pkl.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from _shared import sizing as S  # noqa: E402
from run_anytime_b import BATTERIES, COSTS, MODELS, MODULES  # noqa: E402

EOLS = (0.50, 0.55, 0.60, 0.65, 0.70)


def job(args):
    site, model, cost, eol = args
    warnings.simplefilter("ignore")
    over = S.merge(S.merge(S.merge({}, MODELS[model]), COSTS[cost]),
                   {"battery": {"replacement_decision": "economic", "eol_percentage": eol}})
    st = S.design_study(site, S.site_config(site, over), S.tmy(site))
    return [{"site": site, "model": model, "cost": cost, "battery_kwh": b, "eol": eol,
             "NPV": (r := S.score(st, MODULES, b))["Projected_NPV"], "replacements": r["Projected_Total_Replacements"]}
            for b in BATTERIES]


if __name__ == "__main__":
    jobs = [(s, m, c, e) for s in S.SITES for m in MODELS for c in COSTS for e in EOLS]
    with mp.Pool(10, maxtasksperchild=20) as pool:
        rows = [r for part in pool.imap_unordered(job, jobs) for r in part]
    pd.DataFrame(rows).to_pickle(HERE / "data" / "econ_eol_b.pkl")

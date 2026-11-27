"""Study 22: how should NSGA-II's population and generations grow with a third objective?

Study 14 found that with three objectives the shipped budget (pop 40, 20 offspring, 40
generations, early stop) returns a final front with HV ratio 0.984 (2 objectives: 0.996), and
that the exact 3D fronts hold 85-252 points against a population of 40. This replays the same
NSGA-II on study 14's exact lookup tables (5 spaces x 2 scenarios, copied into data/runs) over
a budget grid:

  pop in 40, 80, 120, 160, 240 (offspring pop/2) x generations in 40, 80, 160, 320, no early stop
  pop in the same values x 320 generations with the shipped early stop

for 2 objectives, +CO2 avoided and +initial cost, 20 seeds each. Scored as in study 14:
hypervolume ratio and IGD+ of the final population's front and of every evaluated design's
front against the exact front, plus unique designs evaluated (the real simulation cost).

Usage: uv run python run_scaling.py SPACE SCENARIO[,SCENARIO] [--seeds 1-20] [--workers N]
Output: data/runs/<space>/<scenario>/scaling.pkl
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import pandas as pd

import nsga_runs
import run_3obj as R
from common import RUNS
from nsga_runs import PROD_EARLY_STOP, parse_seeds

POPS = (40, 80, 120, 160, 240)
GENS = (40, 80, 160, 320)
SCALING = {f"p{p}_g{g}": (p, p // 2, g, False) for p in POPS for g in GENS}
SCALING |= {f"p{p}_g320_es": (p, p // 2, 320, PROD_EARLY_STOP) for p in POPS}
nsga_runs.BUDGETS.update(SCALING)  # run_3obj.run reads budgets from this dict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("space")
    ap.add_argument("scenarios")
    ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    for scenario in a.scenarios.split(","):
        path = RUNS / a.space / scenario / "scaling.pkl"
        if path.exists():
            print(f"skip {path}", flush=True)
            continue
        if not (RUNS / a.space / scenario / "exact.pkl").exists():
            print(f"no exact table for {a.space}/{scenario}; skipped", flush=True)
            continue
        t = time.time()
        # Largest budgets first, so the pool's tail is short runs.
        jobs = [(a.space, scenario, n, b, s) for b in sorted(SCALING, key=lambda k: -SCALING[k][0] * SCALING[k][2])
                for n in R.OBJECTIVE_SETS for s in parse_seeds(a.seeds)]
        with mp.Pool(a.workers, initializer=R._init, initargs=(a.space, scenario)) as pool:
            rows = list(pool.imap_unordered(R._job, jobs, chunksize=1))
        df = pd.DataFrame(rows)
        tmp = path.with_suffix(".tmp")
        df.to_pickle(tmp)
        tmp.rename(path)
        print(f"{time.strftime('%H:%M:%S')} {a.space}/{scenario}: {len(jobs)} runs in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()

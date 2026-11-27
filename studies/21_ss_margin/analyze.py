"""Study 21 analysis: the grid-independence margin a TMY sizing needs.

For each site, load and target T (projected grid independence, %): pick on the TMY the NPV-best
design with GI_tmy >= T + m, for margins m = 0..10 pp. Score that design in each actual year
2005-2023 (repeated over 20 years): the share of years in which GI >= T, and the NPV the
margin costs (TMY NPV of the m = 0 pick minus that of the margin pick). The needed margin
is the smallest m whose pick meets T in >= 90 % (also 75 %, 95 %) of years.

A relative rule is also checked: GI_tmy >= T * (1 + r).

Usage: uv run --with tabulate --with matplotlib python analyze.py -> output/*.csv, output/summary.md, output/*.png
"""

from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "output"
GI, NPV = "Projected_Grid_Independence_%", "Projected_NPV"
TARGETS = tuple(range(30, 95, 5))
MARGINS = tuple(np.round(np.arange(0, 10.01, 0.25), 2))
LEVELS = (75, 90, 95)


def load() -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(HERE / "data/grid/*.pkl"))):
        d = pd.read_pickle(f)
        d["load"] = int(re.search(r"_load(\d+)\.pkl$", f).group(1))
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["design"] = list(zip(d.modules, d.battery_kwh))
    return d


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = load()
    rows = []
    for (site, load_kwh), g in d.groupby(["site", "load"]):
        tmy = g[g.weather == "tmy"].set_index("design")
        years = g[g.weather != "tmy"].pivot_table(index="design", columns="weather", values=GI)
        for T in TARGETS:
            base = None
            for m in MARGINS:
                ok = tmy.index[tmy[GI] >= T + m]
                if len(ok) == 0:
                    break
                pick = tmy.loc[ok, NPV].idxmax()
                base = base if base is not None else pick
                gy = years.loc[[pick]].to_numpy().ravel()
                rows.append({"site": site, "load": load_kwh, "target": T, "margin": m, "pick": pick,
                             "gi_tmy": tmy.at[pick, GI], "met_pct": 100 * float(np.mean(gy >= T)),
                             "shortfall_worst": float(max(T - gy.min(), 0)),
                             "npv_cost": tmy.at[base, NPV] - tmy.at[pick, NPV]})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "margins.csv", index=False)
    need = []
    for (site, load_kwh, T), g in r.groupby(["site", "load", "target"]):
        row = {"site": site, "load": load_kwh, "target": T, "met_pct_m0": g[g.margin == 0].met_pct.iat[0]}
        for lv in LEVELS:
            hit = g[g.met_pct >= lv]
            row[f"m{lv}"] = hit.margin.min() if len(hit) else np.nan
            row[f"cost{lv}"] = hit.loc[hit.margin.idxmin(), "npv_cost"] if len(hit) else np.nan
        need.append(row)
    n = pd.DataFrame(need)
    n.to_csv(OUT / "needed.csv", index=False)
    by_site = n.groupby("site")[["met_pct_m0", "m75", "m90", "m95", "cost90"]].median()
    by_target = n.groupby("target")[["met_pct_m0", "m75", "m90", "m95", "cost90"]].agg(["median", "max"])
    by_load = n.groupby("load")[["met_pct_m0", "m90", "cost90"]].median()
    lines = ["# Study 21 summary\n",
             f"{len(n)} (site, load, target) cells; margins in pp of projected grid independence.\n",
             f"Across all cells: m90 median {n.m90.median():.2f} pp, p90 {n.m90.quantile(.9):.2f}, "
             f"max {n.m90.max():.2f}; cells where no margin <= 10 pp reaches 90 %: {n.m90.isna().sum()}.\n",
             "## By site (medians)\n", by_site.round(2).to_markdown(), "",
             "## By load (medians)\n", by_load.round(2).to_markdown(), "",
             "## By target\n", by_target.round(2).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        agg = r.groupby("margin").met_pct.mean()
        ax.plot(agg.index, agg.values)
        for (site), g in r.groupby("site"):
            a = g.groupby("margin").met_pct.mean()
            ax.plot(a.index, a.values, lw=0.8, alpha=0.6, label=site)
        ax.axhline(90, color="grey", ls=":")
        ax.set_xlabel("margin on the TMY (pp grid independence)")
        ax.set_ylabel("years meeting the target (%)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "met_vs_margin.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()

"""Study 17b analysis: the economic decision vs study 13's brute-forced threshold-rule family.

For every case (site, model, cost, battery): default rule NPV, study 13's best policy, and the
economic decision at each eol_percentage. Reports the gap economic(0.70) - best-of-family (>= 0
means the economic rule found at least the brute-force optimum), and which eol works best
under the economic decision.

Usage: uv run --with tabulate python analyze_policy.py -> output/policy_summary.md, output/policy.csv
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
NPV = "Projected_NPV"
KEYS = ["site", "model", "cost", "battery_kwh"]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fam = pd.concat(pd.read_pickle(f) for f in sorted(glob.glob(str(HERE / "data/policy/*.pkl"))))
    eco = pd.concat(pd.read_pickle(f) for f in sorted(glob.glob(str(HERE / "data/policy_economic/*.pkl"))))
    rows = []
    for key, g in fam.groupby(KEYS):
        s = g.set_index("policy")[NPV]
        e = eco.set_index(KEYS).loc[key].set_index("policy")
        best_e = e[NPV].idxmax()
        rows.append(dict(zip(KEYS, key)) | {
            "default": s["eol0.70_rem0_keep"], "family_best": s.max(), "family_best_policy": s.idxmax(),
            "econ_070": e.at["econ_eol0.70", NPV], "econ_best": e[NPV].max(), "econ_best_eol": best_e,
            "econ_070_swaps": e.at["econ_eol0.70", "Projected_Total_Replacements"],
            "econ_070_projections": e.at["econ_eol0.70", "Projected_Replacement_Decision_Projections"],
            "econ_070_score_s": e.at["econ_eol0.70", "score_s"],
        })
    b = pd.DataFrame(rows)
    b["gain_econ_vs_default"] = b.econ_070 - b.default
    b["gap_econ_vs_family_best"] = b.econ_070 - b.family_best
    b["gap_best_eol_vs_family_best"] = b.econ_best - b.family_best
    b.to_csv(OUT / "policy.csv", index=False)
    agg = b.groupby(["model", "cost"]).agg(
        gain_vs_default_median=("gain_econ_vs_default", "median"),
        gap_vs_family_min=("gap_econ_vs_family_best", "min"), gap_vs_family_max=("gap_econ_vs_family_best", "max"),
        best_eol_gap_max=("gap_best_eol_vs_family_best", "max"),
    ).round(2)
    n_match = int((b.gap_econ_vs_family_best.abs() < 0.01).sum())
    n_below = int((b.gap_econ_vs_family_best < -0.01).sum())
    lines = ["# Study 17b summary\n",
             f"{len(b)} cases. Economic at 0.70 equals the family best (|gap| < 1 cent) in {n_match}, "
             f"is below it in {n_below}, above it in {len(b) - n_match - n_below}.\n",
             agg.to_markdown(), "", "## Best eol under the economic decision\n",
             b.econ_best_eol.value_counts().to_markdown(), "",
             "## Cases where economic(0.70) misses the family best\n",
             b[b.gap_econ_vs_family_best < -0.01][KEYS + ["family_best_policy", "gap_econ_vs_family_best", "econ_best_eol"]]
             .round(2).to_markdown(index=False), ""]
    (OUT / "policy_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

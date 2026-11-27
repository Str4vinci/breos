"""Study 18 analysis: what does deciding only at the 0.70 crossings miss?

Per case (site, model, cost, battery): the best per-pack threshold schedule (any-time
replacement, 0.05-health grid), the economic decision at 0.70 (study 17b) and the default rule.
Gap = any-time best - economic(0.70) >= 0 is what a later/earlier swap would add.

Usage: uv run --with tabulate python analyze.py -> output/summary.md, output/anytime.csv
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
KEYS = ["site", "model", "cost", "battery_kwh"]
ECO = HERE.parent / "17_economic_at_scale" / "data" / "policy_economic"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = pd.concat(pd.read_pickle(f) for f in sorted(glob.glob(str(HERE / "data/anytime/*.pkl"))))
    eco = pd.concat(pd.read_pickle(f) for f in sorted(glob.glob(str(ECO / "*.pkl"))))
    eco = eco[eco.policy == "econ_eol0.70"].set_index(KEYS)
    rows = []
    for key, g in d.groupby(KEYS):
        g = g.set_index("schedule")
        best = g.NPV.idxmax()
        e = eco.loc[key]
        rows.append(dict(zip(KEYS, key)) | {
            "default": g.at["0.70+", "NPV"], "never": g.at["keep", "NPV"],
            "anytime_best": g.NPV.max(), "anytime_schedule": best, "anytime_swaps": g.at[best, "replacements"],
            "anytime_first_eol_y": g.at[best, "first_eol_years"],
            "econ_070": e["Projected_NPV"], "econ_swaps": e["Projected_Total_Replacements"],
            "best_one_swap": g[g.replacements == 1].NPV.max() if (g.replacements == 1).any() else float("nan"),
        })
    b = pd.DataFrame(rows)
    b["gap_anytime_vs_econ"] = b.anytime_best - b.econ_070
    b["gap_pct_of_default_gain"] = 100 * b.gap_anytime_vs_econ / (b.anytime_best - b.default).where(lambda x: x > 0)
    b.to_csv(OUT / "anytime.csv", index=False)
    agg = b.groupby(["model", "cost"]).agg(
        gap_median=("gap_anytime_vs_econ", "median"), gap_max=("gap_anytime_vs_econ", "max"),
        gap_share_of_gain_median=("gap_pct_of_default_gain", "median"),
        anytime_buys_swap_pct=("anytime_swaps", lambda x: 100 * (x > 0).mean()),
        econ_buys_swap_pct=("econ_swaps", lambda x: 100 * (x > 0).mean()),
    ).round(1)
    lines = ["# Study 18 summary\n",
             f"{len(b)} cases. Any-time best beats economic(0.70) by > 10 EUR in {(b.gap_anytime_vs_econ > 10).sum()}, "
             f"> 100 EUR in {(b.gap_anytime_vs_econ > 100).sum()}, > 1000 EUR in {(b.gap_anytime_vs_econ > 1000).sum()}. "
             f"Economic above the any-time grid in {(b.gap_anytime_vs_econ < -0.01).sum()} (grid resolution).\n",
             agg.to_markdown(), "", "## Largest gaps\n",
             b.nlargest(20, "gap_anytime_vs_econ")[KEYS + ["anytime_schedule", "anytime_swaps", "econ_swaps",
                                                        "gap_anytime_vs_econ", "econ_070", "default"]].round(0)
             .to_markdown(index=False), ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

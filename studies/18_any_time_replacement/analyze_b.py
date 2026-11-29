"""Study 18b analysis: any-time best vs the economic decision where replacement pays.

Usage: uv run --with tabulate python analyze_b.py -> output/summary_b.md, output/anytime_b.csv
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
KEYS = ["site", "model", "cost", "battery_kwh"]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = pd.concat(pd.read_pickle(f) for f in sorted(glob.glob(str(HERE / "data/anytime_b/*.pkl"))))
    rows = []
    for key, g in d.groupby(KEYS):
        g = g.set_index("schedule")
        grid = g.drop(index="economic")
        best = grid.NPV.idxmax()
        rows.append(dict(zip(KEYS, key)) | {
            "default": g.at["0.70+", "NPV"], "default_swaps": g.at["0.70+", "replacements"], "never": g.at["keep", "NPV"],
            "economic": g.at["economic", "NPV"], "economic_swaps": g.at["economic", "replacements"],
            "anytime_best": grid.NPV.max(), "anytime_schedule": best, "anytime_swaps": grid.at[best, "replacements"],
        })
    b = pd.DataFrame(rows)
    b["gap"] = b.anytime_best - b.economic
    b["econ_gain"] = b.economic - b.default
    b["gap_share"] = 100 * b.gap / (b.anytime_best - b.default).where(lambda x: x > 0.01)
    b.to_csv(OUT / "anytime_b.csv", index=False)
    agg = b.groupby(["model", "cost"]).agg(
        default_swaps=("default_swaps", "median"), econ_swaps=("economic_swaps", "median"),
        anytime_swaps=("anytime_swaps", "median"), econ_gain_median=("econ_gain", "median"),
        gap_median=("gap", "median"), gap_max=("gap", "max"), gap_share_median=("gap_share", "median"),
    ).round(1)
    lines = ["# Study 18b summary\n",
             f"{len(b)} cases. Any-time best above economic(0.70) by > 10 EUR in {(b.gap > 10).sum()}, "
             f"> 100 in {(b.gap > 100).sum()}, > 500 in {(b.gap > 500).sum()}; economic above the grid in {(b.gap < -0.01).sum()}. "
             f"Economic buys swaps in {(b.economic_swaps > 0).sum()}, any-time best in {(b.anytime_swaps > 0).sum()}.\n",
             agg.to_markdown(), "", "## Largest gaps\n",
             b.nlargest(15, "gap")[KEYS + ["default_swaps", "economic_swaps", "anytime_schedule", "anytime_swaps",
                                           "economic", "anytime_best", "gap"]].round(0).to_markdown(index=False), ""]
    (OUT / "summary_b.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

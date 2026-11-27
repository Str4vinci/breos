"""Study 20 analysis: economic / threshold wall time vs number of projections, and prefix reuse.

Usage: uv run --with tabulate python analyze.py -> output/summary.md, output/runtime.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = pd.read_pickle(HERE / "data/runtime.pkl")
    g = d.groupby(["res", "engine", "years", "eol"]).agg(
        swaps=("swaps", "first"), projections=("projections", "first"), threshold_s=("threshold_s", "median"),
        economic_s=("economic_s", "median"), reusable=("reusable_year_fraction", "first"), gain=("gain", "first"),
        eco_swaps=("eco_swaps", "first"),
    ).reset_index()
    g["ratio"] = g.economic_s / g.threshold_s
    g["per_projection"] = g.ratio / g.projections
    # With prefix reuse the branches would simulate (1 - reusable) of their years.
    g["ratio_with_reuse_est"] = 1 + (g.ratio - 1) * (1 - g.reusable)
    g.to_csv(OUT / "runtime.csv", index=False)
    lines = ["# Study 20 summary\n",
             f"ratio / projections (1.0 = each branch costs one threshold run): median {g.per_projection.median():.2f}\n",
             g.round(2).to_markdown(index=False), ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Study 22 analysis: front quality vs budget for 2 and 3 objectives.

Per objective set and budget: median/p10 HV ratio (final population and all evaluated),
median unique designs evaluated (the real simulation cost) and generations run. Then, per
objective set, the cheapest budget (by median unique evaluations) whose final-front median HV
ratio reaches 0.995 and whose p10 reaches 0.99.

Usage: uv run --with tabulate python analyze_scaling.py -> output/scaling_summary.md, output/scaling.csv
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def p10(x):
    return x.quantile(0.1)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = pd.concat(pd.read_pickle(f) for f in sorted(glob.glob(str(HERE / "data/runs/*/*/scaling.pkl"))))
    agg = d.groupby(["objectives", "budget"]).agg(
        hv_final_med=("hv_ratio_final", "median"), hv_final_p10=("hv_ratio_final", p10),
        hv_all_med=("hv_ratio_all_evaluated", "median"), hv_all_p10=("hv_ratio_all_evaluated", p10),
        front_final=("front_size_final", "median"), exact_front=("exact_front_size", "median"),
        unique=("unique_evaluated", "median"), gens=("generations", "median"),
    ).reset_index()
    agg.to_csv(OUT / "scaling.csv", index=False)
    lines = ["# Study 22 summary\n", f"{len(d)} replays over {d.groupby(['space', 'scenario']).ngroups} space/scenario tables.\n"]
    for obj, g in agg.groupby("objectives"):
        g = g.sort_values("unique")
        lines += [f"## {obj}\n", g.drop(columns="objectives").round(4).to_markdown(index=False), ""]
        for col, lab in (("hv_final", "final population"), ("hv_all", "all evaluated")):
            ok = g[(g[f"{col}_med"] >= 0.995) & (g[f"{col}_p10"] >= 0.99)]
            best = ok.iloc[0] if len(ok) else None
            lines.append(f"- cheapest budget reaching median 0.995 / p10 0.99 ({lab}): "
                         + (f"{best['budget']} ({best['unique']:.0f} unique sims)" if best is not None else "none") )
        lines.append("")
    (OUT / "scaling_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

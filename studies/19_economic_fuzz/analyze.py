"""Study 19 analysis: counts by status, every violation and error, and the gain distribution.

Usage: uv run --with tabulate python analyze.py -> output/summary.md, output/findings.csv
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    lines = ["# Study 19 summary\n"]
    bad = []
    for kind in ("app", "mc", "opt"):
        files = sorted(glob.glob(str(HERE / f"data/{kind}/*.pkl")))
        if not files:
            continue
        d = pd.concat(pd.read_pickle(f) for f in files)
        lines += [f"## {kind}: {len(d)} cases\n", d.status.value_counts().to_markdown(), ""]
        if "violations" in d:
            v = d[d.violations.fillna("") != ""]
            if len(v):
                codes = v.violations.str.split(";").explode().str.split(":").str[0].value_counts()
                lines += ["Violations by property:\n", codes.to_markdown(), ""]
        e = d[d.status == "error"]
        if len(e):
            lines += ["Errors:\n", e.error.str[:120].value_counts().to_markdown(), ""]
        r = d[d.status == "refused"]
        if len(r):
            lines += ["Refusals:\n", r.error.str[:100].value_counts().head(15).to_markdown(), ""]
        ok = d[d.status == "ok"]
        gcol = "gain" if "gain" in ok else "gain_max"
        if gcol in ok and len(ok):
            g = ok[gcol].astype(float)
            lines += [f"Gain (economic - threshold, EUR): > 0 in {(g > 0.005).sum()} of {len(g)}; "
                      f"median of positive {g[g > 0.005].median():.0f}, max {g.max():.0f}\n"]
        if "threshold_s" in ok and len(ok):
            ratio = ok.economic_s / ok.threshold_s
            lines += [f"Economic / threshold wall time: median {ratio.median():.2f}, p95 {ratio.quantile(.95):.2f}\n"]
        if "chosen" in ok and len(ok):
            lines += ["Chosen branch (swaps-then):\n", ok.chosen.value_counts().head(12).to_markdown(), ""]
        if "a7_checked" in d:
            lines += [f"A7 reproduction checked in {int(d.a7_checked.fillna(False).sum())} cases\n"]
        bad.append(d[d.status.isin(["error", "violation"])].assign(kind=kind))
    if bad:
        pd.concat(bad).to_csv(OUT / "findings.csv", index=False)
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

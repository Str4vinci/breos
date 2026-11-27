# Study 17: studies 11 and 13 with the economic replacement decision

Evidence for PR #522 (#403). 17b re-scores study 13's 126 cases with `replacement_decision =
"economic"` at seven end-of-life thresholds; 17a re-runs study 11's sizing grid (7 sites x TMY +
SARAH3 2005-2023 x 19 module counts x 16 battery sizes) with the economic decision (v1 and v2
calendar models). Study 11 and 13 data are symlinked from ../breos-long-studies-2.

    uv run python run_policy.py --workers 10   # 17b, ~16 min
    uv run python run_grid.py --workers 10     # 17a, ~4.5 h
    uv run --with tabulate python analyze_policy.py
    uv run --with tabulate --with matplotlib python analyze_grid.py   # study 11's analysis, all variants

# Study 18: is deciding only at the end-of-life crossings enough?

perpack.py patches per-pack end-of-life thresholds into the optimizer's projection loop; since
health only falls between swaps, thresholds reach any replacement time (0.05-health grid).

    uv run python run_anytime.py --workers 10     # 18: study 13's 126 cases, 1,596 schedules, ~8.5 h
    uv run python run_anytime_b.py --workers 10   # 18b: 84 cases where replacement pays, 911 schedules, ~1.5 h
    uv run python probe_eol_b.py                  # economic decision at eol 0.50-0.70 on the 18b cases
    uv run --with tabulate python analyze.py; uv run --with tabulate python analyze_b.py

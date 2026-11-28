# Study 22: NSGA-II population and generation scaling with a third objective

Replays BREOS's NSGA-II (operators, repair, termination from breos.optimization) on study 14's
exact lookup tables (5 design spaces x 2 tariff scenarios, copied into data/runs; common.py,
metrics.py, nsga_runs.py and run_3obj.py are study 14's). Budgets: pop 40-240 (offspring pop/2)
x 40-320 generations, plus 320 generations with the shipped early stop; 2 objectives, +CO2 avoided,
+initial cost; 50 seeds.

    uv run python run_scaling.py az180 flat,bi_greedy --seeds 1-50 --workers 10   # per space, ~30 min
    uv run --with tabulate python analyze_scaling.py   # output/scaling_summary.md, scaling.csv

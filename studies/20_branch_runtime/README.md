# Study 20: wall time of the economic decision's branches

App runs (Porto TMY, 10 modules, 5 kWh, 4,000 kWh, residential_pt), threshold vs economic, over
horizons 5-40 years, eol 0.5-0.95, native v1 and BLAST LMO, hourly and 15-min; 3 repeats, serial,
warm process, run alone on the machine.

    uv run python run_runtime.py --repeat 3      # ~2.4 h
    uv run --with tabulate python analyze.py     # output/summary.md, runtime.csv

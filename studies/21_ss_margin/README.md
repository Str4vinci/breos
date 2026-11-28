# Study 21: grid-independence margin on the TMY

Study 11's grid (4,000 kWh, symlinked) plus 2,500 and 7,000 kWh households: every design
(2-20 modules x 0-15 kWh), 7 sites, TMY and SARAH3 2005-2023, default threshold rule.

    uv run python run_grid.py --workers 10                      # ~1 h
    uv run --with tabulate --with matplotlib python analyze.py  # output/summary.md, margins.csv, needed.csv

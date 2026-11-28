# Study 19: property fuzz of the economic replacement decision

fuzz.py samples seeded random configurations and checks properties A1-A7 (App), M1-M2 (Monte
Carlo) and O1-O3 (projected optimizer); see its docstring. Weather: the PVGIS TMY / SARAH3 series
in _shared/data (offline).

    uv run python fuzz.py opt --count 2000 --workers 10   # ~45 min
    uv run python fuzz.py mc --count 300 --workers 10     # ~12 min
    uv run python fuzz.py app --count 3000 --workers 10   # ~6 h
    uv run --with tabulate python analyze.py              # output/summary.md, output/findings.csv

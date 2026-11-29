# Study 23: asv benchmarks over BREOS's history

asv 0.6.6 (`uv tool install asv --with virtualenv`), py3.12 virtualenv with dependencies pinned to
the lock (identical at v0.7.0 and v0.8.1) and BREOS installed --no-deps per commit, so only BREOS's
code changes. Benchmarks (benchmarks/bench_breos.py) use the stable public API: App runs (1-year
PV-only, 1-year and 20-year battery, 1-year 15-min), peak memory, a 10 x 10-year Monte Carlo, and a
cold first run in a fresh process with an empty numba cache.

    asv machine --yes --machine lepabe
    asv run HASHFILE:commits.txt --machine lepabe --skip-existing-successful --launch-method spawn
    asv continuous bd6c74b1 571dd0c1 --machine lepabe --factor 1.05 -a repeat=7
    asv publish   # output/html; asv preview to browse

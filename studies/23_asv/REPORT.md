# Study 23 report: performance history v0.7.0 .. PR #522

Run 2026-11-28/29 on this machine (12 cores, WSL2), idle, 31 commits (tags v0.7.0-v0.8.1 + every
third first-parent commit + #522 head), then #466's parent and an `asv continuous` A/B of #522.

| commit | App 1 y battery | App 20 y battery | App 1 y 15-min | MC 10 x 10 y | cold first run | peak mem 20 y |
|---|---|---|---|---|---|---|
| v0.7.1 (f0d09efd) | 0.32 s | 3.84 s | 1.15 s | 19.5 s | 1.1 s | ~235 MB |
| before #466 (2c47b2ac) | 0.30 s | 4.34 s | 1.12 s | 21.3 s | 1.2 s | 235 MB |
| #466 exact speedups (4482c889) | 0.12 s | 0.44 s | 0.24 s | 2.55 s | 6.2 s | 373 MB |
| v0.8.1 (6e6e5abc) | 0.12 s | 0.43 s | 0.27 s | 2.55 s | 6.5 s | ~373 MB |
| develop bd6c74b1 | 0.13 s | 0.44 s | 0.28 s | 2.62 s | 6.8 s | 373 MB |
| #522 571dd0c1 | 0.13 s | 0.44 s | 0.29 s | 2.62 s | 7.1 s | 372-377 MB |

- One step dominates the history: #466 (perf/0.8.0-exact-speedups). It made a 20-year App run
  9.9x faster and Monte Carlo 8.3x faster, and costs ~5 s more on a cold first run (numba compile)
  and ~140 MB more peak memory (235 -> 373 MB for a 20-year run).
- Between 0.8.0 and develop, small drift: 15-min App +15 % (0.24 -> 0.28 s), MC +3 %, cold start
  +0.5 s. Nothing above ~15 %.
- #522 vs its parent (asv continuous, 7 repeats, 5 % factor): no significant time change; Monte
  Carlo 2.62 s on both. The single-pass numbers (MC 2.77 s, cold 7.4 s) were noise. Cold start is
  one sample per commit and varies 6.2-6.8 s between neighbouring commits.
- Gaps: App benchmarks and the cold-start track are n/a on v0.7.0 and five early 0.7.1 commits
  (those commits refuse the benchmark config); Monte Carlo ran on all 31.

## Takeaways for BREOS

1. The asv setup here (pinned deps, --no-deps installs, public-API benchmarks) is ready to be moved
   into the repo (`benchmarks/` + `asv.conf.json`) and run per release; ~4 min per commit.
2. The cold first run (6-7 s, mostly numba compile) is now the largest single cost for a CLI user
   doing one run; caching (`cache=True`) or an AOT build would be the next performance target.
3. No regression from #522.

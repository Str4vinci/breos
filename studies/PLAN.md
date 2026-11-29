# Long-run studies 17-23 — plan and progress

Requested 2026-11-27 ("do them all"). Worktree ../breos-long-studies-3, branch docs/0.9.0-long-studies-3
from feat/0.9.0-economic-replacement 571dd0c1 (PR #522). Commit locally only. data/ and output/ are gitignored.
_shared/ is copied from studies 11-16 (weather data included, gitignored). Study 17 and 21 symlink study 11/13
pickles from ../breos-long-studies-2; study 22 copies study 14's exact lookup tables.

| # | Study | Runner | Status | Headline |
|---|---|---|---|---|
| 17 | Studies 11 and 13 with the economic decision | 17_economic_at_scale/{run_policy,run_grid}.py | done | economic(0.70) = brute-force best in 126/126 cases; >1 k€ sizing regrets 5.0 % → 0.8 % (rest: Stockholm grid edge, not replacement) |
| 18 | Any-time replacement vs crossing-only decision | 18_any_time_replacement/run_anytime{,_b}.py | done | 18: no gap (all bests keep); 18b (replacement pays): economic(0.70) within 134 € (median 42) of any-time best, never above; later swaps at 0.55-0.60 are what it misses; no fixed lower eol fixes it |
| 19 | Property fuzz of the economic decision (App, MC, optimizer) | 19_economic_fuzz/fuzz.py | done | 5,300 cases (App 3000, MC 300, opt 2000): 0 violations, 0 errors; economic 9.0 h vs threshold 1.6 h summed, worst 655 s at 78 swaps |
| 20 | Wall time of the 2n branches, prefix reuse potential | 20_branch_runtime/run_runtime.py | done | each branch ≈ one threshold run (median 0.96); defaults: +0.75 s native, +14 s BLAST; 68 swaps → 639 s; prefix reuse would save ~50 % |
| 21 | Grid-independence margin on the TMY | 21_ss_margin/run_grid.py | done | 0 pp margin meets target in 90 % of years in 24 % of cells; 2.5 pp → 93 % of cells, ~360 € NPV median; needed 1.0 pp median, 4.25 max |
| 22 | NSGA-II population/generation scaling with 3 objectives | 22_nsga_pop_scaling/run_scaling.py | done | final front capped by pop (pop 40: 0.985 at any generation count); pop 80-120 + early stop → 0.998-0.9997 at ~2× sims; all_evaluated at shipped budget 0.998 |
| 23 | asv benchmarks over v0.7.0..#522 (31 commits) | 23_asv/ | done | #466 = the step: App 20 y 9.9× faster, MC 8.3×, cold start +5 s, +140 MB; #522 vs parent: no change (MC 2.62 s both) |

Queue: studies/queue.sh as systemd user service breos-s17-23-queue (MemoryMax=16G), log studies/queue.log.
Order: 17b, 17a, 18, 19, 21, 22, then the timing studies 20 and 23 alone.
Check: `systemctl --user status breos-s17-23-queue`; `tail studies/queue.log`.

## Notes log

- 2026-11-27: smoke, Porto 10 modules, TMY: economic keeps the pack for 5/10/15 kWh (+2.9/+6.3/+9.8 k EUR vs threshold).
- Study 18's per-pack thresholds patch breos.optimization.project_years (perpack.py); (0.70,) reproduces the
  default bit for bit. Health only falls between swaps, so thresholds reach any replacement time at 0.05 health.
- Study 19: Monte Carlo refuses BLAST, so MC cases resample a native calendar model; the PT tariff schedule only
  applies at Porto/Lisbon (Lisbon civil time).
- Study 23: asv 0.6.6 (uv tool), py3.12 virtualenv with dependencies pinned to the lock (identical at v0.7.0 and
  v0.8.1), project installed --no-deps. v0.7.0 is the first tag with weather_file, so history starts there.
- 2026-11-28: study 18 is uninformative on its own (all 126 bests keep the first pack). 18b added: queue_b.sh as service
  breos-s18b waits for the main queue, so the timing studies stay alone.
- 2026-11-28: asv App benchmarks are n/a on 6 early 0.7.x commits (config refused; v0.7.0 itself); cold-start
  track failed there too. queue_c.sh (service breos-s23c) pins the step and A/Bs #522 after 18b.

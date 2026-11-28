# Study 20 report: what the economic decision's branches cost

Branch head 571dd0c1 (PR #522), run 2026-11-28 alone on the machine (12 cores, WSL2), medians of
3 repeats. 80 configurations; 0-68 threshold swaps (1-137 projections).

- Each branch costs about one threshold run: economic time / threshold time / projections has a
  median of 0.96 (0.5-0.8 for short native runs, where fixed App overhead is shared; ~1.0 for BLAST).
  The cost is linear in the number of swaps: (1 + 2n) full projections.
- At the defaults (20 years, hourly, eol 0.70) the overhead is small in absolute terms:
  native v1 1 swap, 0.42 s -> 1.17 s; BLAST LMO 3 swaps, 2.3 s -> 16.4 s.
- It becomes minutes only with many crossings: BLAST at eol 0.95 over 40 years (68 swaps,
  137 projections) took 639 s against 4.4 s; 15-min BLAST 20 years at 0.95, 171 s.
- Prefix reuse: on average ~50 % (42-67 %) of the branches' simulated years repeat the threshold
  run's prefix (every branch is identical to it up to its own crossing). Copying those years
  instead of re-simulating would roughly halve the overhead (e.g. 69x -> ~36x for the 34-swap case),
  not change its order: total work stays O(n x horizon).
- In every configuration here the decision kept the first pack (eco_swaps 0), so a branch order
  that tries "keep at crossing 1" first, plus a bound, could often stop early, but the result must
  still compare every branch to stay exact.

## Takeaways for #522

1. At default settings the economic decision adds well under a second (native) to ~15 s (BLAST)
   per App run; no change needed for the PR.
2. Worth a docs note: the run time grows with the number of crossings (high eol_percentage,
   long horizons, BLAST cells that age fast) at about one extra projection per branch.
3. Prefix reuse would save about half; it is a follow-up, not a blocker.

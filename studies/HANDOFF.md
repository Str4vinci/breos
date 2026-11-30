# BREOS long-run studies 17–23: results and next steps for tux

Run on lepabe, 27–29 November 2026, on PR #522's first commit `571dd0c1` (economic replacement,
#403). Tux pushed review fixes on top of it (`3bea8c46`). I checked that diff: it doesn't change any
result here. Decisions and tie order are unchanged, study 19's optimizer cases already scored on
`Projected_NPV` with no terminal value, and no case used `eol_percentage = 1`, which is now refused.

Source: this branch, `docs/0.9.0-long-studies-3`, pushed 2026-11-30 as the record for the #522 comment.

The raw data (`data/`, about 1.6 GB including asv's environments) stays on lepabe. Each study
folder has its README, REPORT and the analysed outputs (`output/*.csv`, `*.md`, `*.json`).

## Results and what to do for each study

| # | Study | Result | What to do |
|---|---|---|---|
| 17 | Studies 11 and 13 with `"economic"` | Matches the brute-forced best threshold rule to the cent in 126/126 cases. TMY-sized regrets over €1k in real years fall from 5.0 % to 0.8 %; the rest are a Stockholm grid-edge effect, not replacement. | Evidence for #522: post drafts/comment-on-522.md. |
| 18/18b | Crossing-only decision vs replacement at any time | Study 13's cases always keep the pack, so 18b adds 84 cases where replacing pays. There the economic rule ends at most €134 short (median €42, about 1.5 % of NPV) and never beats the best timing. It misses later swaps at 0.55–0.60 health, and no fixed lower threshold fixes that. | Follow-up issue: drafts/issue-defer-swap.md. Not a blocker for #522. |
| 19 | Property fuzz (App, MC, optimizer) | 5,300 random configurations: 0 property violations, 0 unexpected errors. | Evidence for #522. |
| 20 | Run time of the branches | Each branch costs about one normal run (median 0.96×). Defaults add +0.75 s (native) and +14 s (BLAST). It reaches minutes only with dozens of swaps (68 swaps → 639 s). Reusing the shared years would save about 50 %. | Docs note on #522 (drafts/docs-notes.md §1). Follow-up issue: drafts/issue-prefix-reuse.md. |
| 21 | Grid-independence margin on the TMY | A design sized to just meet the target on the TMY meets it in about 74 % of real years. A 2.5 pp margin makes it hold in 9 of 10 years in 93 % of cases, for a median of about €360 NPV. | Docs note (drafts/docs-notes.md §3), replaces the study 11 wording. |
| 22 | NSGA-II, 3 objectives, pop/generation scaling | The population caps the returned front (pop 40: 0.985 at any generation count). `all_evaluated` at the shipped budget gives 0.998. Pop 80–120 plus early stopping gives 0.998–0.9997 at about 2× the simulations. | If a third objective ships, default it to `all_evaluated` (same as study 14). |
| 23 | asv over v0.7.0 … #522 (31 commits) | The 0.8.0 speed-up is #466: App 9.9× faster, MC 8.3×, at about +5 s on the first run and +140 MB. A repeated #522-vs-parent comparison shows no slowdown (MC 2.62 s for both). | Nothing. Optional: keep `studies/23_asv` as the start of a benchmark suite. |

Gaps: on v0.7.0 and five early 0.7.1 commits, the App and first-run benchmarks have no results
because those versions reject the benchmark config (Monte Carlo ran on all 31). The first-run time
is one measurement per commit and varies by about 0.6 s between neighbours.

## Suggested order for tux

1. PR #522: add the two docs notes (drafts/docs-notes.md §1–§2) to the "Deciding replacement on
   economics" section, post drafts/comment-on-522.md, then merge when review is done.
   Optional cheap check: rerun study 19's fuzz on `3bea8c46` (about 11 h summed CPU, parallel).
2. File the two follow-ups (drafts/issue-defer-swap.md, drafts/issue-prefix-reuse.md) for 0.9.x or 0.10.
3. Docs note §3 (self-sufficiency margin) in the optimization guide, independent of #522.
4. Decide whether to push `docs/0.9.0-long-studies-3` as a record, like `docs/0.9.0-long-studies-2`.

## Contents

- `studies/HANDOFF.md`: this file.
- `studies/drafts/`: PR #522 comment, two follow-up issues, documentation notes. Nothing posted.
- `studies/PLAN.md`: progress table and run log.
- `studies/NN_*/`: README, REPORT and scripts for each study (outputs stay on lepabe; they are in the Downloads zip there).

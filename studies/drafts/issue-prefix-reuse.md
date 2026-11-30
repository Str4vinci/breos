# Economic replacement: reuse the years before each branch point

`projection.decide_replacements` runs every branch from year 1, but each branch matches the threshold
run up to its crossing. Study 20 measured each branch at about one full run (median 0.96×). Starting
each branch from the saved state at its crossing would cut the extra time by about half. That
matters for BLAST (+14 s at defaults) and for runs with dozens of replacements (68 swaps → 639 s).

Evidence: long-run study 20 (branch docs/0.9.0-long-studies-3).

# Economic replacement: consider deferring a swap past the crossing

The economic decision (#403, #522) compares replace, keep and retire only when health crosses
`battery_eol_percentage`. In study 18b's 84 cases where replacing pays, the best timing is often a
later swap at 0.55–0.60 health. The economic rule then finishes up to €134 (median €42, about 1.5 %
of NPV) below the best timing. Lowering the threshold doesn't help: no fixed value matches the best
timing in every case.

Proposal: at each crossing, add a "defer" alternative that keeps the pack and reconsiders at a lower
health, for example in 0.05 steps, down to a floor. This adds branches, so it should reuse the shared
years (see the prefix-reuse issue) or stay opt-in.

Evidence: long-run study 18/18b (branch docs/0.9.0-long-studies-3).

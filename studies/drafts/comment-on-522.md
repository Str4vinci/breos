Long-run evidence for this PR (studies 17–20, run on 571dd0c1; the later review fixes don't change these results).

- **Matches the best fixed rule.** In all 126 cases from study 13 (sites × battery sizes × prices), `"economic"` matched the best threshold rule found by brute force, to the cent. When sizing on a typical year and scoring on real years, regrets over €1k fell from 5.0 % of decisions to 0.8 %; the rest come from a grid edge at Stockholm, not from replacement.
- **Limit: decides only at crossings.** In 84 cases where replacing pays, it ends at most €134 short of the best replacement timing (median €42, about 1.5 % of NPV), and never above it. What it misses is a later swap at 0.55–0.60 health. No fixed lower threshold fixes this, so a follow-up would add a "defer" alternative at each crossing.
- **Fuzz.** 5,300 random configurations across App, Monte Carlo and the optimizer: the economic NPV is never below the threshold NPV, the recorded threshold NPV equals a plain threshold run, and there were no unexpected errors.
- **Run time.** Each branch costs about one normal run. At defaults that adds 0.75 s (native) or about 14 s (BLAST); it reaches minutes only with dozens of replacements. Reusing the years shared with the threshold run would save about half.
- **No regression.** asv over 31 commits: #522 against its parent shows no change (Monte Carlo 2.62 s for both).

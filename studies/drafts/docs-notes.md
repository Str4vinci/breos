# Draft documentation notes from studies 17–23

None is written into the repo yet. §1 and §2 belong in PR #522
(docs/getting-started/configuration.md, "Deciding replacement on economics").

## 1. Run time grows with the number of replacements

> Each alternative is a full projection, so an economic decision costs about one extra run per
> alternative: two per replacement the threshold rule would make. At the defaults this adds under a
> second with the native model and about 14 s with BLAST. It only reaches minutes for runs with
> dozens of replacements, such as a long horizon with a high end-of-life threshold.

Source: study 20.

## 2. The end-of-life threshold matters much less

> With `battery_replacement_decision = "economic"`, `battery_eol_percentage` only sets when a
> replacement is considered, not whether it happens. In our tests the economic decision matched the
> best fixed rule in every case and ended at most about 1.5 % of NPV short of the best replacement
> timing. It decides only at threshold crossings, so it can miss a replacement that pays off later,
> around 55–60 % health.

Source: studies 17, 18b.

## 3. Sizing to a self-sufficiency target (optimization guide)

> A design sized to just meet a grid-independence target on a typical meteorological year meets it
> in only about three real years out of four. If the target must hold in most years, size with a
> margin: 2.5 percentage points made it hold in 9 of 10 years in 93 % of our European test cases,
> for a median cost of about €360 NPV over 20 years.

Source: studies 11, 21. Replaces §1 of the studies 11–16 notes.

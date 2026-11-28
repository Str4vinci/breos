# Study 21 report: how much grid-independence margin a TMY sizing needs

Branch head 571dd0c1, run 2026-11-28. 7 sites x 3 loads (2,500 / 4,000 / 7,000 kWh) x targets
30-90 % projected grid independence (GI) = 273 cells, 246 with a feasible design on the grid.
Rule tested: on the TMY, pick the NPV-best design with GI_tmy >= target + m; score it in each of
the 19 actual years (repeated over 20 years).

| margin m (pp) | cells meeting the target in >= 90 % of years | mean share of years met | median NPV cost of the margin |
|---|---|---|---|
| 0 | 24 % | 71 % | 0 EUR |
| 1 | 54 % | 88 % | 142 EUR |
| 1.5 | 72 % | 93 % | 190 EUR |
| 2 | 84 % | 97 % | 297 EUR |
| 2.5 | 93 % | 98 % | 361 EUR |
| 3 | 96 % | 99 % | 438 EUR |
| 4 | 99.6 % | 99.9 % | 497 EUR |

- Without a margin the TMY pick meets its target in a median 74 % of years (42 % Porto, 47 %
  Berlin, 84 % Athens/Stockholm): the TMY is a median year, and a design that just reaches the
  target on it misses in roughly the worse half of years, by about 1 pp.
- The needed margin (90 % of years) is 1.0 pp median, 2.5 pp at p90, 4.25 pp at most. It grows
  with the target (0 pp below 45 %, 1.75 pp at 70-90 %) and with load (0.75 / 1.0 / 1.25 pp for
  2,500 / 4,000 / 7,000 kWh). Berlin needs the most (2.25 pp median), Stockholm the least.
- The margin is cheap: a 2.5 pp margin costs a median 361 EUR of NPV, but it rises with the
  target (median cost at 90 % reliability: 250 EUR at a 50 % target, 940 EUR at 90 %).
- 5 cells reach 90 % of years at no margin up to 10 pp (Berlin 70-90 %, Porto 7,000 kWh at 85 %,
  Stockholm 2,500 kWh at 80 %): the design grid tops out before the margin is reached.

## Takeaways for BREOS

1. A 2.5 pp margin on a TMY grid-independence target makes it hold in 9 of 10 actual years in 93 %
   of the cells tested, for a few hundred euros of NPV. That is a simple rule for the docs.
2. An optimizer option (`grid_independence_margin_pp`, or a target checked on a P90 year) would
   make it automatic; the year-by-year SARAH3 data needed for a P90 check is what study 11/21 used.

# Study 19 report: property fuzz of the economic decision

Branch head 571dd0c1 (PR #522), run 2026-11-28.

Sampled space: 7 sites, 2-20 modules, 1-20 kWh, 3-30 years, hourly and 15-min, eol 0.50-0.95,
native v1/v2 and six BLAST cells, replacement price 0-50 k EUR, discount 0-10 %, inflation 0-4 %,
min-remaining-years guards with keep/retire, terminal replacement off, terminal health credit,
Portuguese TOU tariff with and without smart charging (Porto/Lisbon), AC coupling, lower RTE.

| path | cases | ok | refused | violations | errors |
|---|---|---|---|---|---|
| App (A1-A7) | 3000 | 2551 | 449 | 0 | 0 |
| Monte Carlo (M1-M2) | 300 | 272 | 28 | 0 | 0 |
| Optimizer (O1-O3) | 2000 | 2000 | 0 | 0 | 0 |

All refusals are the sampler's: AC coupling without `battery_inverter_ac_rating_kw` (a documented
requirement). No property failed and nothing raised unexpectedly.

What was verified on every ok case: economic >= threshold on the objective actually used
(plain NPV in 1,873 App cases, NPV with terminal health credit in 678); the record's
threshold_npv equals an independent threshold run to the cent; chosen = best branch = the
result's NPV; 2n extra projections; never more swaps than the threshold rule; every decided
crossing picks its argmax; a second economic run is identical; and in 1,166 cases where the
decision keeps the first pack, the run with replacement disabled gives the same NPV exactly.
Monte Carlo draws identical weather years and load scales under both rules, and per-run NPV
never drops.

Observations:

- Of 1,264 App cases with at least one threshold swap, the decision kept the first pack in 1,166,
  kept all swaps in 97 and stopped part-way once (24 swaps, then keep). It never chose retire.
- The objective gain is positive in 46 % of App cases and 70 % of optimizer cases. The extreme
  gains (up to 2.3 M EUR) are the sampler's stress cases: eol 0.95 with a 50 k EUR replacement
  price and 27-37 threshold swaps.
- Cost: summed over the App cases, economic runs took 9.0 h against 1.6 h for threshold
  (median ratio 1.18, p95 24x). The slowest case, 15-min, 25 years, eol 0.95, 78 threshold swaps,
  took 655 s (157 projections). Study 20 measures this systematically.

## Takeaways for #522

1. No correctness issue found across App, Monte Carlo and the optimizer.
2. Run time grows with the number of crossings; with a high eol_percentage it can be minutes per
   run. A note in the docs, or the prefix reuse sized in study 20, would cover it.

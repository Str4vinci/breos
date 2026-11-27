# Study 17 report: the economic decision at scale

Branch head 571dd0c1 (PR #522), run 2026-11-27.

## 17b: study 13's cases

- In all 126 cases (7 sites x v1/v2/BLAST LMO x 3 cost cases x 5/10 kWh), the economic decision at
  eol 0.70 scores exactly the best NPV of study 13's brute-forced rule family (gap 0.00 EUR in every
  case, never below). Median gain over the default rule: 1.1-5.6 k EUR by model and cost case.
- Under the economic decision the threshold no longer matters here: every eol from 0.50 to 0.80
  gives the same NPV, because in these cases the best branch keeps the first pack.

## 17a: sizing on the TMY, scored in actual years (study 11's analysis)

Share of (site, target, year) decisions whose TMY pick loses > 1 k EUR against that year's own best:

| variant | > 1 k EUR regrets |
|---|---|
| default (threshold 0.70) | 5.0 % |
| v2 calendar model | 5.4 % |
| min_remaining_2y | 1.0 % |
| economic | 0.8 % |
| economic_v2 | 0.8 % |

- The replacement cliffs are gone: every remaining > 1 k EUR regret under the economic decision is
  Stockholm at the 70 % target, where the TMY pick sits at the grid's module limit (20 modules,
  11 kWh) and the actual years prefer 15-17 modules. That is a sizing/target effect, not replacement.
- NPV-only sizing is unchanged (max_npv picks have no battery; regret <= 13.5 EUR in every variant).
- For target-constrained sizing the picked design is worth far more: median TMY NPV of the 70 %
  target pick 1.7 k EUR (default) -> 4.4 k EUR (economic), 80 %: 0.36 -> 4.2 k, 90 %: -2.2 -> 2.8 k.
  The picks buy no replacement (median 0 vs 2).
- Target misses fall at low targets (50 %: 33 % -> 13 % of years; 60 %: 37 % -> 15 %) because the
  kept pack no longer resets to full capacity mid-horizon, which flattens year-to-year grid
  independence... but at 80-90 % targets misses stay at 45-50 %: weather alone (see study 21).

## Takeaways for #522

1. The economic rule finds the brute-force optimum of the existing rule family in every case tried,
   and it removes the replacement cliffs that made TMY sizing fragile (study 11's main finding).
2. With economic replacement, eol_percentage becomes a reporting threshold more than an economic
   input; docs could say so.
3. Grid-independence targets still need a weather margin; that is study 21.

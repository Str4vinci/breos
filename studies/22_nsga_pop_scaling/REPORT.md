# Study 22 report: how NSGA-II's budget should grow with a third objective

Run 2026-11-28, 37,500 replays (5 spaces x 2 scenarios x 25 budgets x 3 objective sets x 50 seeds).
HV ratio = hypervolume of the returned front / exact front (1.0 = exact). "unique" = distinct
designs evaluated, i.e. real simulations. Medians over spaces, scenarios and seeds.

| objectives | budget | final front HV (median / p10) | all-evaluated HV (median / p10) | unique sims |
|---|---|---|---|---|
| 2 | pop 40, 40 gen | 0.9955 / 0.989 | 0.9988 / 0.989 | 539 |
| 2 | pop 80, 40 gen | 0.9995 / 0.997 | 0.9997 / 0.997 | 902 |
| 3 (+CO2) | pop 40, 40 gen | 0.9847 / 0.977 | 0.9987 / 0.990 | 545 |
| 3 (+CO2) | pop 40, 320 gen | 0.9853 / 0.978 | 1.0000 / 0.9998 | 1,258 |
| 3 (+CO2) | pop 80, 40 gen | 0.9976 / 0.993 | 0.9998 / 0.998 | 914 |
| 3 (+CO2) | pop 120, 320 gen, early stop | 0.9997 / 0.999 | 0.9999 / 0.999 | 1,126 |
| 3 (+CO2) | pop 160, 40 gen | 1.0000 / 0.9998 | 1.0000 / 0.9999 | 1,469 |
| 3 (+capex) | pop 40, 40 gen | 0.9840 / 0.974 | 0.9983 / 0.995 | 574 |
| 3 (+capex) | pop 80, 320 gen, early stop | 0.9979 / 0.995 | 0.9998 / 0.998 | 927 |
| 3 (+capex) | pop 160, 40 gen | 0.9998 / 0.999 | 1.0000 / 0.9995 | 1,574 |

Exact fronts: 82 points (2 objectives, median), 136 (+CO2), 155 (+capex).

- The final population caps the returned front. With pop 40 the final front holds 40 points
  against 136-155 exact ones, and more generations do nothing for it: pop 40 at 320 generations
  scores the same as at 40 (0.985). Final-front quality is set by pop / exact front size.
- More generations do help the all-evaluated front: pop 40 reaches 0.9999-1.0000 at 320 gens.
- Early stop is safe at larger populations: pop 120 with the shipped early stop stops at 26-32
  generations and matches pop 120 at 40 generations, for slightly fewer sims.
- Per simulation spent, the best final-front budgets for 3 objectives are pop 80-120 with early
  stop (0.998-0.9997 at ~930-1,130 sims, ~2x the shipped cost). Pop >= the exact front size
  (160) gives 0.9998-1.0 at ~1,500 sims.
- The cheapest way to a good 3-objective answer is still `pareto_front = "all_evaluated"` at the
  shipped budget: 0.998-0.999 median at ~550-575 sims (p10 0.990-0.995).

## Takeaways for BREOS (if a third objective is added)

1. Keep the shipped budget and make `"all_evaluated"` the default front for 3 objectives, or
2. scale the population with the number of objectives (pop 40 -> 80-120 for 3) and keep early stop;
   raising generations alone does not help the returned population.
3. Even for 2 objectives, pop 80 lifts the final front from 0.9955 to 0.9995 (p10 0.989 -> 0.997)
   for ~1.7x the sims.

# Study 18 report: crossing-only decision vs replacing at any time

Branch head 571dd0c1 (PR #522), run 2026-11-27/29. PR #522 decides replace/keep/retire only when
health crosses eol_percentage. Here every per-pack threshold schedule (up to three packs, 0.05
health steps) is brute-forced, which covers replacing earlier or later than the crossing.

## 18: study 13's cases (126)

No gap in any case (all < 1 cent). But every best schedule keeps the first pack, as the economic
decision does, so these cases cannot show a missed later swap.

## 18b: cases where replacement pays (84)

Cheap storage (100-150 EUR/kWh), 25-30 year horizon, replacement-price learning 0-10 %/yr; v1/v2;
7 sites x 5/10 kWh. The default rule makes 2-3 swaps; the economic decision makes 0-3.

| economic decision at | gap to any-time best: median | max | cases > 10 EUR |
|---|---|---|---|
| eol 0.70 (PR default) | 42 EUR | 134 EUR | 52 / 84 |
| eol 0.60 | 2 EUR | 245 EUR | 39 / 84 |
| eol 0.55 | 4 EUR | 316 EUR | 37 / 84 |
| best of 0.50-0.70 | 0 EUR | 94 EUR | 23 / 84 |

- The economic decision at 0.70 is never above the any-time grid and never more than 134 EUR
  (~1.5 % of NPV) below it. Its own gain over the default rule in these cases is a median
  200-1,000 EUR, so it captures most of what is there.
- What it misses is timing: the better schedules swap later, at 0.55-0.60 health (e.g. one swap
  at 0.55 instead of at 0.70 over 30 years: +131-134 EUR, four southern sites, v1, 5 kWh).
  With 10 %/yr price learning the gap stays ~65-110 EUR even with the right number of swaps,
  because each later pack is worth buying at a different health.
- A lower fixed threshold is not a fix: it helps the median but hurts other cases (max gap grows to
  245-316 EUR), because it also delays swaps that should happen at 0.70. Picking the best eol per
  case removes about two thirds of the gap.

## Takeaways for #522

1. Crossing-only is a good approximation: within ~1.5 % of NPV of any-time replacement in every
   case tried, and exact wherever keeping the pack is best (most realistic cost cases).
2. The known limit ("no later replacement") is real but small. A follow-up could add a deferral
   branch per crossing (keep now, replace at a lower health, e.g. 0.55/0.60), which is what the
   any-time optimum mostly does; it would add 1-2 branches per crossing.

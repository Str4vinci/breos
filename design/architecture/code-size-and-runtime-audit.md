# BREOS code size and runtime audit

**14 December 2026 · `develop` at `1d366194` · Research note**

The goal is to reduce maintenance work and runtime while preserving every
feature. The audit found two end-to-end speedups above 10× with the execution
backend held fixed. Neither applies to every simulation. The size audit found
small direct deletions and larger opportunities to share code. A 50% reduction
remains an unproven stretch goal.

All experimental changes ran in memory. The checkout still has the original
implementation and tests. Line references below refer to the audited revision.

## Code size

Count physical lines in tracked Python files, including comments and blank
lines. This excludes CSV profiles, JSON fixtures, generated result data,
prose, lockfiles and build products. Keep vendored BLAST visible in the
total and leave its source intact.

| Area | Current lines | Illustrative target | Reduction |
|---|---:|---:|---:|
| First-party code under `breos/` | 51 117 | 36 000 | 30% |
| Tests | 56 531 | 28 000 | 50% |
| Tools | 9122 | 5000 | 45% |
| Python under `docs/` | 3137 | 2500 | 20% |
| Validation | 993 | 900 | 9% |
| Vendored `breos/degradation/blast/` | 3885 | 3885 | 0% |
| **Total** | **124 785** | **76 285** | **39%** |

These are planning targets. The audit has not identified 48 500 safe
deletions. Halving the total would require reaching roughly 62 400 lines.
For comparison, v0.7.1 had 89 137 Python lines and v0.8.1 had 123 066.
First-party implementation grew from 31 701 to 47 731 to 51 117.

To repeat the baseline from the repository root, run

```sh
git ls-files -z '*.py' | xargs -0 wc -l
git ls-files '*.py' | cloc --list-file=- --by-file --skip-uniqueness
```

In first-party implementation files, `cloc` counted 35 568 code lines,
10 029 comment or docstring lines and 5520 blanks. A separate scan counted
later occurrences of matching blocks of at least five consecutive code lines,
ignoring indentation, comments, docstrings and blank lines. It found 876
repeated lines in the implementation, 1679 in tests and 54 in tools.
These are gross matches. Some are useful explicit signatures, and a shared
helper costs lines too. Most of the proposed savings require redesign.

### Small candidates to verify first

| Location | Finding |
|---|---|
| [cec_fit.py](../../breos/cec_fit.py#L91) and [test_vehicle_v2g_dispatch.py](../../tests/test_vehicle_v2g_dispatch.py#L22) | No readers found for `_IRRAD_REF` and `CAPACITY`. |
| [test_solar.py](../../tests/test_solar.py#L724) | Four identical `_dc` methods at lines 724, 769, 814 and 891. The one at 769 is unused. Share the other three. |
| [test_terminal_replacement.py](../../tests/test_terminal_replacement.py#L82) | A local `_steps_per_day` shadows the identical helper already imported from [controller_cases.py](../../tests/controller_cases.py#L41). |
| [test_app_ac_coupling.py](../../tests/test_app_ac_coupling.py#L183) | `_without_coupling` rewrites only provenance. Its caller compares fields outside provenance and checks the coupling separately. |
| [test_blast_integration.py](../../tests/test_blast_integration.py#L92), [test_projection_loop_degradation_parity.py](../../tests/test_projection_loop_degradation_parity.py#L61) and [test_runners.py](../../tests/test_runners.py#L24) | Three identical 17-line `_pv_breakdown` helpers can share one fixture builder. |
| [generate_config_docs.py](../../tools/generate_config_docs.py#L352) and [generate_option_docs.py](../../tools/generate_option_docs.py#L144) | Share the page comparison, write and exit-code handling. Preserve both CLI entry points. |
| [_dispatch.py](../../breos/_dispatch.py#L988) and [app_inputs.py](../../breos/app_inputs.py#L841) | `_dispatch_dc_step` ignores its `emin` argument and `build_inverter_units` ignores `cfg`. Check compiled call sites and signature compatibility before changing either. The day loop still needs `emin`. |

### Larger opportunities

1. **Tests.** PRs #574 and #576 already trimmed tests and extended the
   [golden suite](../../tests/test_app_golden.py) to 13 scenarios. Map each
   proposed deletion to a surviving assertion that fails under the same
   regression. Share the repeated tariff and charging dictionaries and the
   App versus optimizer setup in the replacement tests. Use
   [test_replacement_settings.py](../../tests/test_replacement_settings.py)
   as a model for parameterized validation. Preserve independent identities,
   failure cases, DST and leap-year boundaries, solver regressions and parity.
   For example, the AC golden case uses a fixed inverter rating, while
   `test_app_ac_coupling.py` also exercises capacity-based sizing.
2. **Configuration.** The [App registry](../../breos/app_config.py#L322)
   describes 94 fields in 1048 lines. Of 57 explicit CLI flag declarations,
   55 follow the key's hyphenated spelling. Derive those for CLI-enabled
   fields and preserve the `--sky-model` alias and `--perez-model` spelling.
   Share checks where App and optimization accept the same values.
3. **Dispatch.** The day and candidate functions take 80 and 85 parameters.
   Explore grouping stable inputs separately from state that changes daily.
   Keep the shared Python and compiled arithmetic, operation order and public
   signatures. Benchmark packing costs before adopting a new representation.
4. **Results.** [yearly_to_dicts](../../breos/app_results.py#L384) and
   [build_result](../../breos/app_results.py#L584) repeat energy names and
   rounding. Extract the common mapping. Keep monthly aggregation, metering
   and optional fields explicit where their semantics differ.
5. **Tools and prose.** Share plot setup and benchmark scenarios. Keep
   independent numerical oracles independent. Trim historical narration
   already present in the changelog, such as the ledger version history in
   [_dispatch.py](../../breos/_dispatch.py#L370). Retain scientific assumptions,
   units, numerical rationale and user-facing documentation.

## Runtime

The following wall times are local measurements with one worker and one
BLAS thread, Python 3.12.13, NumPy 2.4.6 and pandas 3.0.5. Runs used offline
inputs and warmed caches unless noted. They are small experiments. The
prototypes were temporary and are not shipped benchmark modes.

### 1. PV-only systems with a grid connection limit

**About 13× for the tested Monte Carlo study, with Python forced throughout.**
The [PV-only path](../../breos/battery.py#L1596) applies the final meter
limits in a Python loop. A 20-year quarter-hourly trajectory makes 700 800
calls to [the scalar limiter](../../breos/_dispatch.py#L1866). A limit also
[disables the reduced summary buffer](../../breos/battery.py#L2493), so each
year allocates 107 rows even without a battery or vehicle.

| Implementation | Whole-study wall time | Speedup from median times |
|---|---:|---:|
| Current checkout | 6.30–6.32 s | 1× |
| Apply the same limits with NumPy masks | 0.98–1.08 s | 6.1× |
| Also use reduced PV-only summary buffers | 0.48–0.50 s | 12.9× |

The study used eight 20-year trajectories, two synthetic weather years
from [the test weather builder](../../tests/conftest.py), 15-minute steps,
Porto, 10 modules, 4500 kWh/year, zero export, a 3.45 kVA import limit,
seed 42 and ±5% uniform load uncertainty. All 8 run rows, 160 annual rows
and summary statistics matched exactly. In a single 20-year App run using
the checked-in Porto PVGIS weather, vectorizing the limits cut runtime from
0.89 to 0.15 s with those limits and from 0.75 to 0.14 s with a 1.5 kVA
export limit alone.
First-year frames, yearly tables and compared result fields matched. The
first-year energy conservation checks passed.

The prototype gave site-specific outputs writable arrays and kept total
and direct inverter losses separate to avoid subtracting the same loss
twice through an alias. Preserve the pre-curtailment AC value used for
night draw. Keep the vehicle path's deferred limits. Before shipping,
check nonzero night draw, multiple inverters and partial retirement spans.

### 2. Economic sweeps

[The CLI sweep](../../breos/cli.py#L597) reuses prepared inputs and still
simulates every point. For 50 discount rates from 1.0% through 10.8% in
0.2 percentage point increments, the current sweep took **14.88 s**.
One simulation plus 49 calls to [App.revalue](../../breos/app.py#L218)
took **0.98–1.19 s**, a **12.5–15.2×** speedup. The baseline and
prototype CSV files were byte-identical. The case used the synthetic Porto `native_h_battery`
scenario with 20 years, 15-minute steps and warm `auto` execution.

Start with discount-rate-only sweeps. Group the points so that only changes
that `revalue` accepts differ within a group, preserve grid order, and let
`revalue` decide when to simulate again. A key in `REVALUATION_KEYS` is not
enough: `revalue` also raises an error for a changed site connection setting
in `export`, for a `vehicle` change other than a price, and for a `currency`
change that leaves an amount in the old currency or a nonzero
`smart_charging.wear_cost_per_kwh`. The
prepared-input key alone is insufficient because it omits every key that does
not affect input preparation, such as battery size, `projection_years` and
`emissions_country`. Economic replacement and price-sensitive planning can change
physical decisions. Check tariff rounding before promising CSV identity.

### 3. Other measured leads

| Workload | Experiment | Result |
|---|---|---|
| [Optimizer PV stage](../../breos/optimization.py#L1161) | At fixed weather, module type, tilt and azimuth, cache [one module's power before losses](../../breos/solar.py#L738). Multiply by count and apply the original losses in order. | 40 counts took 1.175 → 0.043 s, about **27×** for DC generation. DC arrays matched byte for byte. Built in 0.9.1 (#638). |
| Full optimizer scoring | Same reuse with a 5 kWh battery, synthetic 15-minute weather, 30° tilt and 180° azimuth. | **2.3×** over 12 one-year designs and **1.17×** over six 20-year designs. Compared metrics agreed. The existing optimizer already caches identical design vectors. |
| [Two-day charging planner](../../breos/_daily_targets.py#L646) | Evaluate day one first. Compute day-two values only at grid points bracketing reachable end energies. Keep interpolation and tie handling. The experiment kept the full forward pass so that every field of each plan could be compared; see the smart-charging section below for the controller, which reads only day one. | One 15-minute year took 1.54 → 1.27 s at the default 21 states and 11 targets, and 11.59 → 3.92 s at 101 states and 21 targets. All 364 plans' targets, objectives, stage costs and ending energies matched in each case. |
| [Community runner](../../breos/community/runner.py#L409) and [pricing](../../breos/community/money.py#L116) | Reuse exact duplicate site runs with separate mutable outputs and resolve agreement prices once. Use [the community benchmark](../../tools/benchmark_community.py) with eight participants, one asset and five years, including pricing. | 2.33 → 1.81 s, **1.29×**. Compared accounts and first-year settlement and money frames matched. Settlement still ran nine times for five years because pricing rebuilds later frames. #582 has since removed the repeated settlement and price resolution. |

The community experiment used cloned participants. The benefit of reusing
site runs depends on how many sites have identical inputs. At the time
of this measurement, commit `92d1040b` held the pricing improvement on a
separate branch. The timing above measures both changes together.

### 4. Existing backend speedup and the general case

The [historical benchmark](numba-dispatch-backend.md#performance-scope)
reported 9.8× for Monte Carlo trajectories. This checkout already resolved
`auto` to Numba 0.66.0. Low-level balance calls default to Python. Check
`provenance["execution"]` for the actual backend, dispatch path and cache state.

| Offline workload | Python | Warm auto |
|---|---:|---:|
| One year, hourly, 5 kWh battery | 151 ms | 58 ms |
| One year, 15-minute, 5 kWh battery | 401 ms | 100 ms |
| 20 years, 15-minute, PV only without site limits | 155 ms | 132 ms |
| 20 years, 15-minute, 5 kWh battery | 6.55 s | 0.386 s |
| Two 20-year Monte Carlo trajectories, 15-minute, 10 kWh battery | 18.15 s | 0.89 s |

The Monte Carlo comparison used [the benchmark configuration](../../tools/benchmark_montecarlo.py)
and synthetic weather. A separate one-year cold-cache call took 8.30 s
including compilation. The PV-only balance uses the same vectorized path
on both backends. Small differences there can reflect timing noise.

In a separate warm 20-year battery App profile, approximately 146 of 410 ms
went to dispatch, 87 ms to input preparation, 63 ms to daily degradation
and 30 ms to column sums. Even removing dispatch time entirely would yield
only about 1.55× overall. A universal additional 10× gain remains unproven.

## Recommended order

Start with the PV-only limit loop and discount-rate sweeps in separate
changes. Both have measured end-to-end gains and clear comparison outputs.
Keep test consolidation separate from runtime changes so the existing suite
can catch regressions. For each change, compare the same inputs and backend,
record cold and warm timings separately, and check full results, conservation,
backend parity, public API behavior and validation baselines before merging.

---

## Additional runtime findings (independent profiling pass)

**14 December 2026 · `develop` at `1d366194`**

An independent profiling pass across App, Monte Carlo, optimization, community,
smart charging, BLAST degradation, vehicle-to-home, tracking, weather
resampling and string mismatch confirms the conclusion above for a plain
20-year greedy battery `App` run (0.568 s warm Numba on the checked-in Porto
PVGIS weather: ~119 ms input prep, ~159 ms dispatch, ~116 ms daily degradation
wrapper, ~80 ms buffer allocation/reductions, ~50 ms economics and assembly).
It also confirms the PV-only site-limit loop (1.081 s vs 0.129 s on a single
20-year 15-minute Porto App, **8.4×**; 0.70 s in 700 800 scalar Python calls to
[_apply_site_limits](../../breos/_dispatch.py#L1866)) and the optimizer PV DC
cache opportunity (0.887 s out of 2.508 s — 35% — in a 16-design 15-minute
3-year NSGA-II search, with 204 calls to `bishop88`).

In addition to the leads above, this pass found several large non-Numba
bottlenecks in community settlement/pricing, economic replacement branching,
smart-charging controllers, BLAST degradation and shaded-string mismatch.

### 1. Community settlement and pricing (quadratic `MultiIndex.xs` and double settlement)

**28.4× faster on pricing alone (42.46 → 1.49 s), crossing 10× end-to-end on larger or 20-year communities.**

> **Partly done by #582 (merged 14 December 2026, after this pass).** It
> settles each year once, splits each settlement and ledger column into a
> `(site, interval)` array once per year instead of one `.xs()` per site, and
> resolves the community prices once per study. Points 1–3 below describe the
> code before #582. A 20-year community of 100 sites went from 96–139 s to
> 52–56 s, bit-identical. Still open: keeping settlement and pricing in NumPy
> arrays end to end and building only the retained DataFrames. Measure the
> remaining gain again on top of #582 before building it.

At 8 participants × 5 years, settlement and pricing are still comparable to
site physics; at realistic community sizes (50+ participants, 10–20 years,
15-minute steps), pandas overhead dominates and scales quadratically with site
count $N$:

1. **Quadratic `MultiIndex.xs()` scans:** [price_settlement](../../breos/community/money.py#L145)
   and [price_community](../../breos/community/money.py#L412) call
   `frame.xs(key, level="site_id")` twice and `invoice.ledger.xs(key, level="site_id")`
   ([money.py](../../breos/community/money.py#L425)) once per site per year.
   Because the settlement MultiIndex is `(interval, site_type, site_id)`
   (interval-major, `site_id` innermost), each `.xs()` scans and gathers across
   all $35{,}040 \times (N + 1)$ rows via `_take_nd_ndarray`, making pricing
   $O(N^2 \cdot Y \cdot T)$ instead of $O(N \cdot Y \cdot T)$.
2. **Double settlement and throwaway dense DataFrames:**
   [run_community](../../breos/community/runner.py#L443) runs
   [settle_meter_balances](../../breos/community/settlement.py#L144) for every
   year, constructs the full $(35{,}040 \times (N+1), 31)$ MultiIndex
   DataFrame, sums it with pandas `groupby().sum()`, and discards years `2..Y`.
   [iter_settlements](../../breos/community/runner.py#L93) then runs
   `settle_meter_balances` a second time for every year `2..Y` (19 calls for 10
   years; 39 for 20 years), and `price_settlement` constructs a full
   $(35{,}040 \times N, 7)$ `ledger` DataFrame every year only to `.xs()`, sum
   and discard years `2..Y`.
3. **Repeated tariff resolution:** [_community_prices](../../breos/community/money.py#L116)
   re-resolves three `ReferenceTariffSpec` schedules (including calendar
   classification and SHA-256 hashing) every year even though every year
   replays the commissioning calendar.

| 50 participants × 10 years, 15-min, warm Numba (Porto TMY) | Wall time | Notes |
|---|---:|---|
| Current `run_community` | 25.70 s | ~10 s site physics (38 PV sites), ~15 s settlement DataFrames + `groupby` |
| Current `price_community` | 42.46 s | 1590 `.xs()` calls + 9 rebuilt settlements + 10 ledger DataFrames |
| **Current total** | **68.16 s** | |
| Prototype: 3D NumPy settlement + pricing (all 10 years, no `.xs()`, no throwaway frames) | **1.49 s** | **28.4×** faster than `price_community` alone; `Shared_Energy_Payment` matched bit-for-bit (`diff = 0.0`) |

Keeping settlement and pricing in `(sites, intervals)` NumPy arrays and only
materializing the retained year-1 DataFrames (plus optional later frames when
`run_community` gets `retain_settlement_frames=True` or `price_community` gets
`retain_year_frames=True`) reduces total 50-site × 10-year wall time from
~68 s to ~11.5 s (~6×), and exceeds **10×** end-to-end as $N$ or $Y$ grows —
independent of cloning identical participants.

### 2. Economic battery replacement branching

**9.6× slower than threshold replacement on a 20-year 15-minute run (5.43 s vs 0.57 s).**

With `battery_replacement_decision = "economic"` and `battery_eol_percentage = 0.90`
(Porto TMY, 5 kWh battery, 20 years, 15-minute steps, warm Numba), the
threshold run makes $S = 7$ swaps and [decide_replacements](../../breos/projection.py#L1670)
runs $2S = 14$ additional **full 20-year projections from Year 0** (300
simulated years in total):

1. **Full-horizon re-simulation from Year 0:** Every `(k, "keep")` and
   `(k, "retire")` branch is bit-identical to the threshold run up to the year
   of crossing $k + 1$. Snapshotting `CarryState` per project year during the
   threshold run lets every branch start at the crossing year instead of Year 0.
2. **Day-by-day dispatch and rainflow on retired packs:** Once a pack is
   retired, [_simulate_core](../../breos/battery.py#L2952) still stays inside
   the 365-day Python loop, calling `_dispatch_no_battery_vectorized` on
   96-step slices (`22 340` calls = 0.566 s in the profile) and still running
   [_apply_daily_degradation](../../breos/battery.py#L3029) + rainflow counting
   every day on a retired pack (109 500 daily degradation calls across the 300
   years).
3. **Duplicate PV-only years across retire branches:** Every full year after
   retirement in project year $y$ has the same energy and billing flows across
   all $S$ retire branches when there is no vehicle, so those flows only need
   to be computed once per project year. The aging state is not shared: a
   retired pack still accumulates calendar time, and under BLAST it can keep
   losing health at zero SOC, from a retirement date that differs per branch.

Combining prefix reuse, whole-year vectorized dispatch for retired years and
caching the flows of PV-only years eliminates most of the $2S$ extra
projections. Each branch must still advance its own degradation state. Stopping
the aging of a retired pack would change reported results, so it is a separate
decision.

### 3. Smart-charging controllers (`daily_persistence` and `fixed_target`)

| 20-year 15-min Porto `App` (warm Numba, 10 kWh battery) | Wall time | Ratio vs greedy |
|---|---:|---:|
| Greedy (no smart charging) | 0.568 s | 1.0× |
| `fixed_target` (`pt_mainland_2026_daily_bi`) | 1.812 s | 3.2× slower |
| `daily_persistence` (`pt_mainland_2026_daily_bi`, default 2-day horizon, 21 SOC × 11 targets) | 45.322 s | **79.8× slower** |

- **`fixed_target` overhead (3.2×):** [run_app_simulation](../../breos/runners/app.py#L821)
  and [_run_pv_site](../../breos/community/runner.py#L258) wrap already-static
  `fixed_target` and `discharge_only` instructions in `FixedTargetDayController` and run them
  through `_ControllerSession` day by day (7300 calls to `decide`, `_horizon`,
  `complete_segment`, `with_segment`, `DispatchInstructions.__post_init__`),
  adding ~1.24 s of pure controller-session overhead even though `_simulate_core`
  already accepts static `dispatch_instructions`.
- **`daily_persistence` non-Numba overhead (14.4 s of 45.3 s):** Across 7300
  days, pure Python rebuilding takes 14.4 s: [_ControllerSession](../../breos/_controller.py#L538)
  (`_slot_keys`, `_local_date`, `_horizon`, `complete_segment` converting arrays
  via `.tolist()` to tuples and back to `np.asarray`),
  [persistence_forecast](../../breos/_daily_persistence.py#L117) (1.78 s),
  29 220 calls to `DispatchInstructions.__post_init__` (1.69 s),
  `_DayEvaluator.__init__` (1.07 s) and `DailyTargetProblem.__post_init__`.
- **`daily_persistence` algorithmic DP waste (in addition to day-0-first pruning):**
  - On the Porto 15-minute run, evaluating day 0 first reduces required day-1
    `soc_grid` states from 21.00 to **9.33 / 21** (**2.25×** fewer backward
    candidates).
  - [decide_day](../../breos/_daily_persistence.py#L298) and the windowed
    path ([line 321](../../breos/_daily_persistence.py#L321)) execute only
    `plan.targets[0]` and discard the rest, so the controller never uses the
    forward pass for `day >= 1` in [solve_daily_targets](../../breos/_daily_targets.py#L659).
    Day one's choice depends only on `values[1]` from the backward pass, so a
    controller-only path may stop the forward pass after day one without
    changing the executed target. Keep the full forward pass in
    `solve_daily_targets` itself: its plan fields (objective, stage cost,
    ending energy, all targets) and their tests depend on it. The saving is
    small, one `run_many` of 11 candidates per later day against 21 × 11 in
    each backward day.
  - Only **5.35 / 11** day-0 targets produce distinct ending energies (when
    `target <= start_soc` in a charge-only window, multiple targets yield the
    same trajectory).
  - [run_many](../../breos/_daily_targets.py#L475) serializes all step arrays
    with `.tobytes()` on every call to query `self.memo`, which had a 0% hit
    rate in this run with `horizon_days = 2`. Longer horizons repeat the same
    forecast day and do use the memo, so keep it for them.
- *(Note on the compiled candidate kernel itself, separate from the non-Numba
  items: [_dispatch_day_candidates](../../breos/_dispatch.py#L2568) takes
  30.18 s across 21 897 calls — ~170 ns/step — because it calls full
  `_dispatch_day`, which writes 56 matrix rows and makes 41 `/ hours_per_step`
  divisions for them at each step, and clears the vehicle rows once per day, even though the planner reads only 4 outputs.)*

### 4. BLAST degradation engine

**5.67 s for a 20-year 15-minute run (10× slower than native 0.57 s).**

In a 20-year 15-minute `App` run (`blast_model = "lfp_gr_250ah_prismatic"`),
3.71 s went to `_apply_daily_degradation` (7300 daily calls):

- `116 886` calls to `np.append` (0.45 s) inside vendored
  [update_battery_state](../../breos/degradation/blast/degradation_model.py#L412)
  followed immediately by 7300 calls to
  [_retire_history](../../breos/degradation/engine.py#L136) (0.39 s) slicing
  every array back to length 1.
- 7300 calls to [check_experimental_range](../../breos/degradation/validation.py#L67)
  (0.48 s), recomputing `np.min`, `np.max`, `np.ptp` and `np.diff` on `t_secs`
  and `soc` on every day even after a warning code has already been recorded.
- 7300 calls to [normalize_step_inputs](../../breos/degradation/engine.py#L37)
  (0.30 s) re-validating `np.diff(t_secs) > 0` on uniformly constructed grids,
  plus 21 900 calls to `np.trapezoid` (0.29 s) and 58 431 calls to `np.diff`
  (0.25 s).

On the BREOS side, skipping already-recorded warning checks in
`BlastWarningCollector` and avoiding redundant `t_secs` monotonicity checks on
`build_endpoint_day` outputs would remove part of the wrapper overhead without
touching BLAST. The two functions take about 0.8 s together, which is the upper
limit. A warning code that has not fired must still be checked every day, so
the real saving is smaller. The `np.append` calls are inside the vendored source,
which this audit keeps intact (see "Code size"). Replacing them with scalar or
preallocated history updates would save up to about 0.84 s more (0.45 s of
`np.append` plus 0.39 s of `_retire_history`), but it edits vendored code, so
it is a maintainer decision and not part of the exact BREOS-side changes.

### 5. String partial-shading mismatch solver

**6.41–6.60 s at 15-minute resolution (1.25 s warm hourly) for a single 4-module string with one shaded module.**

Profiling the `string_shading_two_inverters_h` golden scenario at `15min`:

- [ShadedStringCurve._refine](../../breos/pv/mismatch.py#L528) ran 4 candidate
  peak brackets × 35 evaluations (2 initial, 30 golden-section and 3 final) =
  140 full `_voltage` passes, spending **2.40 s** in 570 calls to `pvlib.singlediode._lambertw_v_from_i`
  and **0.89 s** in 1071 calls to [_solver.py `invalid()`](../../breos/pv/_solver.py#L159).
- Even though only one bypass-diode substring is shaded (at most 2 physical
  MPP peaks), `candidate` flagged **4 active peaks on 98.5% of steps** (11 329
  of 11 499 mismatched steps) and ran all 30 golden-section steps on all 11 499
  steps without masking inactive/converged rows or using superlinear
  (Brent/parabolic) refinement.

### 6. Other isolated hotspots (cold prep and core dispatch micro-breakdown)

- **Single-axis tracking diffuse IAM:** Cold 1-year 15-minute single-axis
  tracking took **670 ms**, of which **528 ms (79%)** was 363 calls to
  `pvlib.iam.marion_integrate` building the 0.5° grid in
  [iam.py](../../breos/pv/iam.py#L62) (cached after the first run per process).
- **Quadrature weather resampling:** `resample_to_15min(..., irradiance_resampling="quadrature")`
  ([weather.py](../../breos/weather.py#L1438)) took **942 ms** (vs 15 ms for
  warm `clear_sky_energy_conserving`), with **850 ms (90%)** spent running
  pure-Python `pvlib.spa` on the lit part (zenith below 95°, roughly half) of
  the 525 600 one-minute timestamps.
- **Core battery dispatch micro-breakdown (warm Numba, 20 years × 35 040 steps):**
  Isolating the compiled loop shows **92.9 ms** (4.65 ms/yr, ~133 ns/step)
  inside `_dispatch_day` itself — dominated by 56 row writes per step, 41 of them with a scalar
  `/ hours_per_step` division (`fastmath=False`), at a 280 KB row stride — plus
  **17.5 ms** (2.4 µs/call × 7300 calls) of Python→Numba 80-argument unboxing
  and **53.5 ms** (2.67 ms/yr) allocating and summing all 107 columns of
  [_ResultBuffers](../../breos/battery.py#L1040).

### Summary of non-Numba ~10× candidates across both passes

| Workload | Primary bottleneck | Measured speedup potential |
|---|---|---|
| [Community settlement & pricing](../../breos/community/money.py#L131) | $O(N^2 \cdot Y \cdot T)$ `MultiIndex.xs()`, double settlement, throwaway DataFrames (the first two removed by #582) | **28.4×** on pricing (**6× to >10×** end-to-end at 50+ sites / 10–20 y), before #582 |
| [PV-only with site limits](../../breos/battery.py#L1596) | 700 800 scalar Python `_apply_site_limits` calls + full 107-row buffers | **5.4–5.9×** (single App, limits only), **8.4×** (single App, second pass), **12.9×** (Monte Carlo, with reduced buffers) |
| [CLI economic sweeps](../../breos/cli.py#L597) | Full `App.simulate()` per point instead of `App.revalue()` | **12.5–15.2×** (scales with price-grid size) |
| [Optimizer PV stage](../../breos/optimization.py#L1161) | DC cache keyed by `n_modules` instead of per-module output | **~27×** on PV generation (up to **2.3×** end-to-end) |
| [Economic battery replacement](../../breos/projection.py#L1670) | $2S$ full-horizon replays from Year 0 + daily loops on retired packs | **~5–10×** (currently 9.6× slower than threshold) |
| [`daily_persistence`](../../breos/_daily_targets.py#L646) & [`fixed_target`](../../breos/runners/app.py#L821) | Per-day Python controller/problem rebuilds, unpruned DP grid, unused forward day, static controller routing | **3.2×** on `fixed_target`; multi-fold on `daily_persistence` (currently 80× slower than greedy) |
| [BLAST degradation](../../breos/degradation/engine.py#L122) | Repeated range/input validation (BREOS side); `116k` `np.append` + `_retire_history` (vendored, maintainer decision) | Currently **10×** slower than native |
| [String partial-shading mismatch](../../breos/pv/mismatch.py#L528) | 4 peaks × 35 unmasked `_voltage` passes (`570` Lambert-W solves) | Major reduction on shaded 15-min runs (currently 6.4 s for 1 shaded module) |


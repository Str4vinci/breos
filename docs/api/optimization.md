# Optimization

[pymoo](https://pymoo.org/) powers multi-objective PV/battery sizing over
module count, battery capacity, tilt and azimuth, and optionally an East–West
layout, against projected grid
independence and NPV; ZEB is a diagnostic. The
[optimization guide](../getting-started/optimization.md) walks through a
search. For end-to-end App
runs over an explicit config grid, including one-dimensional tilt or battery
sweeps, use the `breos sweep` CLI command documented in
[Run a parameter sweep](../how-to/parameter-sweep.md).

Install `breos[optimization]` to use pymoo-backed multi-objective sizing, lists
of designs included.
`evaluate_projected_design` uses the core scientific stack.

ZEB and financial production use usable AC system energy from the dispatch
ledger, not raw PV DC, so inverter efficiency and clipping affect candidate
scores. System kWp, inverter rating, and CAPEX use the selected module's
`Mpp`; module area uses `pv.dimensions`, or
the module's power and efficiency.

## Projected objectives

`optimize_system_multi_objective` evaluates every candidate over
`simulation.years_projection` years, or `financials.project_lifespan` when that
key is absent. It optimizes two values: projected lifetime grid independence
and projected NPV. A design is selected for how it performs across the project
lifetime, which is the question a sizing study asks.
This is the only basis, so the config does not name it.
0.9.0 refuses `optimization.objective_basis`, whatever its value.

Projected mode repeats the configured TMY. Each year applies the configured PV
degradation factor and carries battery stored energy, PV-origin stored energy,
SoH, full-equivalent cycles, calendar time, cycle and calendar degradation,
resistance growth, and supported degradation-engine state into the next year.
Replacement remains enabled, resets the battery through the production battery
engine, and adds the actual event cost to that year's financial ledger.
`battery.allow_terminal_replacement = false` skips only a replacement in the
final degradation period of the last project year.
`battery.replacement_min_remaining_years` skips any replacement that leaves
the new pack less than that many project years before the end of the
projection (default 3), and `battery.skipped_replacement_action = "retire"` switches off a
battery whose swap either skips; see
[Battery replacement at the end of the horizon](../getting-started/configuration.md#battery-replacement-at-the-end-of-the-horizon).
`battery.replacement_decision = "economic"` decides each replacement on the
candidate's `Projected_NPV`, comparing replace, keep and retire with perfect
foresight, and adds `Projected_Threshold_Rule_NPV` and
`Projected_Replacement_Decision_Projections`; see
[Deciding replacement on economics](../getting-started/configuration.md#deciding-replacement-on-economics).

Lifetime grid independence is calculated from aggregate energy, not from the
mean annual percentage:

```text
GI_lifetime = 100 × (1 − total lifetime grid import / total lifetime load)
```

Projected NPV uses each simulated year's import, export, load, usable AC PV
production, and replacement cost. This is a repeated-TMY scenario, not a
forecast of distinct future weather years.

Optional `tariff`, `reference_tariff` and `smart_charging` tables use the
App's schema and validation; the
[optimization guide](../getting-started/optimization.md#price-a-design-with-a-time-of-use-tariff)
describes how a search uses them. The experimental `daily_persistence`
smart-charging mode plans each day of each design for itself. It raises
`ValueError` with BLAST ageing, `weather_by_year`, a restart file or a `forecast`
other than `"persistence"`.

ZEB remains a reported diagnostic in projected mode. Set
`constraints.enforce_zeb = true` to require a projected lifetime ZEB ratio of
at least one; this adds a feasibility constraint, not a third objective.

### Configuration keys

`breos.optimization_config.resolve_optimization_config` checks the nested
config once, before any candidate is scored, and fills in every default by
name. Every table takes a fixed set of keys, and an unknown key raises, so a
misspelt key cannot be ignored. The weather and load are not config keys: the
call takes them as DataFrames.

| Table | Keys (default) |
| --- | --- |
| `location` | `latitude`, `longitude` (required); `timezone` (`"UTC"`); `altitude` (looked up from the coordinates); `name` (`""`) |
| `pv` | `module` (the App's default module); `params` (an inline module: `Mpp`, `Vmp`, `Imp`, `Voc`, `Isc` required; temperature coefficients `T_Pmax_pct`, `T_Voc_pct` and `T_Isc_pct`, `N_Cells` and `celltype` optional); `dimensions` or `module_width_m` and `module_length_m` (without them, the area follows from the module's power and efficiency, or is 1.134 × 2.278 m if it has no efficiency); `degradation_rate` (0.005, or `financials.pv_degradation_rate`); `tracking` (`"fixed"`) and the App's tracker keys, see [Panels on trackers](#panels-on-trackers) |
| `battery` | the `BatteryConfig` keys `min_soc`, `max_soc`, `charge_efficiency`, `discharge_efficiency`, `standby_loss_wh`, `eol_percentage`, `max_charge_power_w`, `max_discharge_power_w`, `power_limit_c_rate`, `calendar_model`, `cycle_model`, `enable_resistance_fade` (the App's defaults); `temperature` (`"weather"`); `indoor_model` (the App's `battery_indoor_model` table); `degradation_engine` (`"native"`); `blast_model`; `replacement_cost` (storage cost per kWh times capacity, plus the battery inverter of an AC-coupled battery); `replacement_cost_per_kwh` (the storage cost per kWh; see below); `lifetime_years` (`"never"`; whole years set an [age limit](../getting-started/configuration.md#battery-age-limit)); `enable_replacement` (`true`); `allow_terminal_replacement` (`true`); `replacement_min_remaining_years` (3); `skipped_replacement_action` (`"keep"`); `replacement_decision` (`"threshold"`; `"economic"` decides each replacement on the candidate's projected NPV); `replacement_delay_to` (unset; a lower health down to which the economic decision may [delay a replacement](../getting-started/configuration.md#delaying-a-replacement)); `initial_soh` (1.0, a fraction; 0.8 starts every candidate with a [used battery](../getting-started/configuration.md#a-used-battery)); `replacement_soh` (1.0; 0.8 replaces a worn battery with a used one); `history` (the App's `battery_history` table); `coupling` (`"dc"`), and for `"ac"` the battery inverter's `inverter_ac_rating_kw` or `inverter_kw_per_kwh` and `inverter_efficiency` (no defaults), with `[costs] battery_inverter_cost_per_kw`; see [AC-coupled batteries](../getting-started/configuration.md#ac-coupled-batteries) |
| `costs` | the App's `costs` keys, plus `dc_ac_ratio` (1.25), the DC peak over the inverter AC rating |
| `financials` | `inflation_rate` (0.02), `sell_price_inflation` (0), `import_price_escalation`, `om_escalation`, `replacement_cost_learning`, `discount_rate` (0.03), `inverter_lifetime_years` (15, or `"never"`), `npv_objective` (`"projected"`; `"financed"` sizes by the NPV with support and loan, see [Size a system with support and a loan](../getting-started/optimization.md#size-a-system-with-support-and-a-loan)), `project_lifespan`, `pv_degradation_rate`, and the flat-price fallbacks `electricity_cost` and `electricity_sold_cost` |
| `constraints` | see below |
| `mode` | `fixed_azimuth` (none: azimuth is searched, 90–270° in the northern hemisphere, −90–90° in the southern); `layouts` (`["single"]`; add `"east_west"` to search East–West roofs too); `east_west_tilt_deg` (10), the fixed tilt of an East–West design |
| `optimization` | `method` (`"nsga2"`, or `"size_grid"`; see [Searching from a grid of sizes](#searching-from-a-grid-of-sizes)); `max_designs` (400, with `"size_grid"` only); `early_stop` (off; `true` or a table turns it on, and a table takes `enabled` (`true`), `metric` (`"objective_space"`, or `"front_hypervolume"`), `ftol` (0.0025, or 0.001 with `"front_hypervolume"`), `period` 10, `min_gen` min(20, `n_gen`), and with `"objective_space"` only `n_skip` 0 and `only_feasible` `true`; see [When the search stops](#when-the-search-stops)); `pareto_front` (`"final_population"`, or `"all_evaluated"`; see [Which designs the front holds](#which-designs-the-front-holds)); `polish` (`"off"`, `"battery"` or `"all"`; see [Polishing the front](#polishing-the-front)); `pop_size` (40), `n_gen` (100), `n_offsprings` (pymoo's), `seed` (1) |
| `simulation` | `resolution` (`"h"`, or `"15min"`); `irradiance_resampling` (`"auto"`); `years_projection` (20, or `financials.project_lifespan`) |
| `inverter` | `efficiency`, used when the top-level `inverter_efficiency` (0.96) is not set |
| `emissions` | the `EmissionsParams` fields; the search then reports `Projected_CO2_*` for every Pareto row |
| `tariff`, `reference_tariff`, `smart_charging`, `terminal_value` | the App's tables; `terminal_value` is accepted and ignored |
| `support`, `loan` | the App's [`[[support]]` and `[loan]`](../getting-started/configuration.md#support-and-loans) (none); `support` is a list of tables |
| `export_tax` | the App's [`[export_tax]`](../getting-started/configuration.md#tax-on-export-income) (none): each design's NPV is after this tax |
| top level | `currency` (the tariff's, else EUR), `pv_module`, `inverter_efficiency`, `dc_output_scale` (1), `ac_output_scale` (1), and the App's PV model keys (`transposition_model`, `albedo`, `iam_model`, ...) |

Where two keys set one thing, the first one set wins:
`simulation.years_projection` over `financials.project_lifespan`,
`pv.degradation_rate` over `financials.pv_degradation_rate`,
`inverter_efficiency` over `inverter.efficiency`, and `pv.module` over
`pv_module`. `optimize_system_multi_objective` takes `pop_size`, `n_gen`,
`n_offsprings` and `seed` as arguments too; an argument and its
`[optimization]` key that disagree raise. The optimizer never reads
`execution_backend` from the config: pass it to the function.

`dc_output_scale` and `ac_output_scale` are optimizer-only keys: the App and
the Monte Carlo runner do not take them.

`currency` selects the run's currency as the App's key does (see
[Currency](../getting-started/configuration.md#currency)). In a run whose
currency is not EUR, `[costs]` (or `[financials]` for the two flat prices)
sets every cost with a default that is not zero, and `constraints.budget` is
set; a search with `constraints.max_battery_kwh = 0` needs no battery costs.
An explicit `battery.replacement_cost` or `battery.replacement_cost_per_kwh` is
in the run's currency.

`battery.replacement_cost_per_kwh` prices each battery replacement by the
capacity of the design. It takes the place of the storage cost per kWh, so an
AC-coupled battery's inverter is added in the same way, unless
`battery.inverter_lifetime_years` gives that inverter its own replacements.
`financials.replacement_cost_learning` lowers the battery's part of the price
only. App takes one whole price, `battery_replacement_cost`, and lowers all of it,
so the two then give a different NPV for an AC-coupled battery. They agree when
the inverter has its own lifetime in both (`battery.inverter_lifetime_years`, in
App `battery_inverter_lifetime_years`), which also replaces it on its own schedule,
and `battery_replacement_cost_fixed` is 0. That fixed part is added to a price per
kWh, never to a whole price, and learning does not lower it.
`battery.replacement_cost` is one whole price for every design, so give only one
of the two. A used replacement (`battery.replacement_soh` below 1) needs one of
them, because the storage cost per kWh is that of the first battery:

```toml
[battery]
replacement_soh = 0.8
replacement_cost_per_kwh = 150.0
```

The search bounds:

| Key | Default | Meaning |
| --- | ---: | --- |
| `constraints.budget` | 10000 | Maximum initial system cost, in the run's currency. A run in another currency than EUR must set it. `budget_eur`, its name before 0.7.0, is an error |
| `constraints.max_own_money` | none | The most the owner pays on day one, after support and a loan, in the run's currency. `budget` still limits the whole cost, so set both |
| `constraints.max_area_m2` | 20 | Maximum PV-module frame area in m² |
| `constraints.max_battery_kwh` | 30 | Maximum battery size in kWh. The search steps in whole kWh, so a bound of 13.5 searches up to 13; 0 searches PV only, and a bound between 0 and 1 is refused |
| `constraints.max_modules` | 60 | Maximum PV-module decision-variable value |
| `constraints.min_tilt_deg` | 10 | Minimum tilt in degrees |
| `constraints.max_tilt_deg` | 90 | Maximum tilt, or `"adjust"` for the latitude-based bound |
| `constraints.tilt_margin_deg` | 15 | Margin over the latitude for `"adjust"`: 5° × round((\|latitude\| + margin) / 5), between 60 and 90 |
| `constraints.enforce_zeb` | `false` | Add the ZEB feasibility constraint |

Set the physical and financial limits explicitly for any study you intend to
report. The defaults preserve earlier direct-API behavior; they are not
site-specific recommendations. The search records the bounds it used,
defaults included, in `details["provenance"]["constraints"]`, and its run
settings in `details["provenance"]["run_settings"]`.

With more than one entry in `mode.layouts`, a layout gene is added after the
tilt and azimuth genes. An East–West design does not read those two genes,
and the repair sets them to their lowest grid value so that NSGA-II drops
East–West duplicates. An East–West design puts floor(n / 2) modules at
azimuth 90 and the rest at azimuth 270, at `east_west_tilt_deg`; its DC output
is the sum of the two arrays, computed as the App computes `[[pv_arrays]]`.
The Pareto table's `Layout` column names each design's layout; an East–West
row has the configured `Tilt` and a NaN `Azimuth`.
`details["provenance"]["mode"]` records the layouts and tilt used.
`evaluate_projected_design` takes `layout="east_west"` with a `tilt` and no
`azimuth`, and its metrics carry `Layout` too.

`details["evaluated"]` holds every design the search scored, one row per
distinct design vector in the order first scored. Its columns are the Pareto
table's, then `Constraint_Budget` (CAPEX minus `budget`), `Constraint_Area`
(module frame area minus `max_area_m2`) and, with `enforce_zeb`,
`Constraint_ZEB` (1 minus the projected ZEB ratio). `constraints.max_own_money` adds
`Constraint_Own_Money` before it (`Projected_Own_Money` minus the limit, or the CAPEX without support and loan). A value of zero or less
meets the limit. `Feasible` is true when every constraint is met, and
`Evaluations` is the number of times NSGA-II asked for the design. Like the
Pareto table, it records the run's currency in `attrs["currency"]`.
`details["evaluation_counts"]` holds `evaluations` (pymoo's evaluation count),
`simulations` (the projections run) and `distinct_designs`.

Each design vector is simulated once per search. pymoo removes duplicates
only within a population and its offspring, so a design that left the
population and comes back would otherwise be simulated again. A repeat takes
the scores of its first simulation instead. A projection depends on the
design alone, so the search, its front and every value are the same as
without the cache. The record of scored designs stays in the parent process,
and worker processes simulate only designs not yet scored.

### Panels on trackers

With `pv.tracking = "single_axis"` or `"dual_axis"`, every design of the study is
on that tracker. The search then chooses only the module count and the battery,
because the tracker sets the tilt and the azimuth:

```toml
gcr = 0.4                    # row width over row spacing, a top-level key

[pv]
tracking = "single_axis"
backtrack = true
```

`[pv]` takes the App's tracker keys: `axis_tilt`, `axis_azimuth`, `max_angle`,
`backtrack`, `cross_axis_tilt`, `dual_axis_max_tilt` and `dual_axis_layout`. The
trackers [shade each other](../getting-started/configuration.md#shading-between-trackers)
as in the App.

- The trackers and their spacing stay the same for every module count. Choose a
  `dual_axis_layout` that fits the counts you search.
- BREOS has no separate price for trackers. Include it in `[costs]`, for example
  in `installation_cost_per_kwp`. To compare trackers with fixed panels, run one
  study for each, with its own prices.
- `constraints.max_area_m2` limits the area of the modules, not of the land.
- The `[mode]` settings do not apply. `mode.fixed_azimuth`, and `mode.layouts`
  other than the default, raise an error. In the tables, `Layout`
  is `tracker`, and `Tilt` and `Azimuth` are NaN.
- `evaluate_projected_design` takes no `tilt`, `azimuth` or `layout`, and the
  table of `evaluate_design_list` needs only `Modules` and `Battery_kWh`.

### Searching from a grid of sizes

`optimization.method = "size_grid"` replaces NSGA-II with a search that has no
random seed:

1. It scores a coarse grid: up to 7 module counts by 10 battery sizes, inside
   the budget, the area limit and `max_own_money`. The tilt starts at
   0.76 × latitude + 3°, north or south, and the panels face the equator, or the
   `mode.fixed_azimuth`. Each layout of `mode.layouts` has its own grid.
2. It takes the front of everything scored and scores the designs one module or
   one kWh away, until none is left.
3. It does the same with 5° of tilt and azimuth added.

It stops when nothing is left to score, or at `optimization.max_designs` (400).
`details["size_grid"]` holds `grid_designs`, `rounds` and `stopped`, which is
`"converged"` or `"max_designs"`. A search with a larger `max_designs` starts
with the same designs, so a `restart_file` can continue it.

- The front is that of every design scored. `pop_size`, `n_gen`,
  `n_offsprings`, `seed`, `early_stop`, `polish` and another `pareto_front` raise
  an error.
- As in a [list of designs](#scoring-a-list-of-designs), the result has no
  `pymoo_result` and no `Evaluations` column. pymoo is still needed.
- With `enforce_zeb`, only a simulation shows whether a design meets the limit.
  When no design of the grid does, the search steps from the nearest ones.
- A step is one kWh, so a wide range of battery sizes can need a larger
  `max_designs`. `stopped` shows whether the search reached the limit.
- A converged search can still miss a better design that no single step reaches.

### Which designs the front holds

`optimization.pareto_front` picks the designs the Pareto table is taken from.

- `"final_population"`, the default, is the feasible non-dominated part of
  NSGA-II's last population.
- `"all_evaluated"` is the feasible non-dominated set of every design in
  `details["evaluated"]`, in the order first scored.

NSGA-II drops non-dominated designs from its population when the front has
more designs than the population, and `"all_evaluated"` keeps them. Its front
is never worse than the default one and can have more rows than `pop_size`.
The search, its simulations and its generation count are the same, so it costs
nothing. `details["pareto_front"]`, also in the provenance, records the choice.

A study compared both fronts with the exact one, found by scoring every design
of the example config's design space: 91 575 designs, 7 tariff and dispatch
scenarios and 100 seeds each, shortly before BREOS 0.8.1. Hypervolume is the area that a
front dominates. The shipped search, a population of 40 for 40 generations,
reached a median of 0.991 to 0.997 of the exact front's hypervolume with
`"final_population"` and 0.994 to 0.999 with `"all_evaluated"`.

### When the search stops

The search runs `n_gen` generations unless `optimization.early_stop` is on.
Early stopping never ends a search before `min_gen` generations.
`early_stop.metric` picks what it watches:

- `"objective_space"`, the default, is pymoo's tolerance on NSGA-II's
  population. The search stops once the population's front moved by less
  than `ftol` in each of the last `period` generations.
- `"front_hypervolume"` watches the front of every design scored, the one
  that `pareto_front = "all_evaluated"` returns. The search stops once that
  front's hypervolume grew by at most `ftol`, as a share, over the last
  `period` generations. Both fronts are measured in the current front's own
  scale, with its best and worst values at 0 and 1 and the reference point
  at 1.1. It watches this front whichever `pareto_front` is set.

On two problems whose exact fronts were enumerated, with the shipped settings
and 10 seeds each, `"front_hypervolume"` saved 11 % and 13 % of the simulations
against running all 40 generations. The worst front still had 0.999 of the
exact front's hypervolume. A larger `period` or a smaller `ftol` stops later.
With a large population the front can be complete before `min_gen`, which then
decides when the search ends.

`details["early_stop"]` records the settings used, `metric` included, or
`None` when early stopping is off.

### Polishing the front

`optimization.polish` adds a local search after NSGA-II. Each round scores
every unscored design one grid step from a design on the front of everything
scored so far, and it repeats until a round leaves that front unchanged.

- `"battery"` steps the battery by one kWh.
- `"all"` steps any gene: a module, a kWh, 5° of tilt or azimuth, or the other
  layout.
- `"off"`, the default, skips it.

Polish needs `pareto_front = "all_evaluated"`. A neighbour over the budget,
the area limit or `max_own_money` is skipped without a simulation, because its
cost, area and own money are known. The NSGA-II search, its seed and its generation count stay the same.
Polish runs on the search's worker processes, and its designs join
`details["evaluated"]` and `details["evaluation_counts"]`, but not
`details["pymoo_result"]`. `details["polish"]`, also in the provenance,
records `genes`, `rounds`, `simulations` and `screened`, the neighbours it
skipped.

In the enumeration study above, battery polish cost 1 to 30 % more evaluations
and was better than spending them on more generations, above all for the
worst seed. Full polish reached the exact front in several scenarios. It cost
2 to 5 % more where the front is short, and 50 to 120 % more when tilt and
azimuth are both searched.

Results expose `Projected_*` diagnostics. The ordinary `Grid_Independence_%`
and `NPV` columns equal `Projected_Grid_Independence_%` and
`Projected_NPV`. `ZEB_Ratio` mirrors `Projected_ZEB_Ratio` but is not an
objective. `Objective_Grid_Independence_%` and `Objective_NPV` identify the
metrics sent to NSGA-II explicitly.

`details["provenance"]`, and the `provenance` of `evaluate_projected_design`,
carry `result_schema_version` and `currency`, the currency of every money
column (see [Interpreting results](../getting-started/interpreting-results.md#currency-and-result-format)),
plus the tariff and smart-charging records when the config has them. Their
`battery_replacement_treatment` records the replacement method, the configured
`allow_terminal_replacement` and what the terminal period is, and the
configured `replacement_min_remaining_years` and `skipped_replacement_action`
with a `minimum_service` description;
`details["battery_replacement_treatment"]` holds the same record.
`battery_degradation_model` records the ageing model the study scores
batteries with: `degradation_engine`, and `calendar_model` (native) or
`blast_model` (BLAST), the other one `null`. With used batteries,
`battery_initial_soh_pct` is the health the first one starts with, and
`battery_history` and `battery_replacement` hold the past of the first battery
and of every replacement, as in App's `degradation` block.

Both also carry an `execution` record, built as App and Monte Carlo build
theirs: the backend that ran (`execution_backend`), the one asked for
(`requested_execution_backend`, `"auto"` by default) and the toolchain
versions. A projected design without a dispatchable battery records
`dispatch_path = "pv_only_vectorized"`. A search scores designs with and
without a battery, so its record has no `dispatch_path`: a design took the
PV-only balance when its `Battery_kWh` and the configured SOC window leave
nothing to dispatch (`breos.execution.is_pv_only_dispatch`). A search's
compiled-backend `jit_cache` is `"unknown"`, since worker processes score
designs out of its sight.

Use `evaluate_projected_design` when you need the detailed result for one
fixed design instead of a Pareto search. It returns the projected metrics, the
annual energy and degradation-state ledger, and the matching discounted
financial ledger. LCOE and configured lifetime avoided-emissions totals are
included in the metrics, while the financial table retains their annual source
columns. These tables are intended as stable source data for custom
analysis and plots; BREOS does not require a particular visualization layer.

### Saving a search

`optimize_system_multi_objective(..., restart_file="search.breos")` saves every
design the search scores, so that an interrupted search can continue. If the
file does not exist, the search creates it. If it exists, the search continues
from it.

A continued search runs again from its seed, or from its grid of sizes, and asks
for the same designs. For a saved design it simulates only the last project
years, and takes the years before them from the file.
`battery.replacement_min_remaining_years` sets how many run again, rounded up
and at least one: 3 by default. The front
and every value in `details["evaluated"]` are bit for bit those of an
uninterrupted search. `details["evaluation_counts"]["from_restart_file"]` is
the number of designs that started from the file; it exists only with
`restart_file`.

| What changed since the file was made | What happens |
|---|---|
| `n_procs`, `verbose` | The search continues. |
| The machine, or the version of Python, NumPy, pandas, SciPy, pvlib, Numba, llvmlite or pymoo | The search continues with a warning, because the last digits can differ. |
| `n_gen`, or `max_designs` with `"size_grid"` | The search continues, up to the new value. |
| `method` | `ValueError`. |
| A configuration value, another run setting such as `seed`, the module's values, or the execution backend that ran | `ValueError`, with the first difference. |
| The values of the weather, the load or a battery temperature file | `ValueError`, with the name of the input. |
| The BREOS version | `ValueError`, with both versions. |

The search stores the new designs of each generation, and of each polish round,
together. An interruption loses only the generation or round that was running.
The file is an SQLite database, of about 10 kB per design for 20 years.
It holds the search's settings, file paths included. Use a file in one search at
a time.

`n_gen` counts from the start: 200 after 40 adds 160 generations. With another
`n_gen`, larger or smaller, the result is bit for bit that of a new search with
that `n_gen`. The file can then hold designs that this search does not ask for,
from later generations or from the polish of another search. They stay in the
file, but they are not in the result, and
[an extension](#extending-the-horizon) leaves them out. The file records the new
value as soon as the search starts. Early stopping can end a
longer search before it reaches the new `n_gen`, as it can in a new search.
`max_designs` works in the same way.

A search with `battery.replacement_decision = "economic"` cannot be saved and
raises `ValueError`.

### Extending the horizon

`extend_search_horizon(tmy_data, houseload, config, saved_search=..., restart_file=...)`
scores every design of a saved search over a longer horizon.

| | `optimize_system_multi_objective` over 30 years | `extend_search_horizon` from 20 to 30 years |
|---|---|---|
| Designs | NSGA-II chooses them by their 30-year values. | The ones that the 20-year search chose by its 20-year values. |
| Values of one design | A 30-year projection | The same, bit for bit |
| Years simulated for each design | 30 | 11, or more as below |
| Front | As `optimization.pareto_front` says | The feasible non-dominated ones of these designs |
| Generations, early stopping and polish | As configured | None |

A design restarts in the last years of the old horizon, because they can
change: the last one closes the battery's open cycles, and a replacement in them
can depend on the end of the project. `battery.replacement_min_remaining_years`
sets how many run again, rounded up and at least one: 3 by default. All years are priced
again over the new horizon, inverter replacements included, and every
constraint is checked again. If no design meets the constraints, the call
raises `NoFeasibleDesignError`.

`simulation.years_projection` (or `financials.project_lifespan`) must be longer
than in the saved search, or the same if
[the battery's end-of-life rule](#changing-the-end-of-life-rule) changes. A
shorter one is refused. Every other setting and input must be the same, `n_gen`
included. `pop_size`, `n_gen`, `n_offsprings`, `seed` and, for a size grid,
`max_designs` can be left out, and the provenance takes them from the file.

`saved_search` is only read. `restart_file` is the extension's own file. The
same call made again continues an interrupted extension, and the file can be
the `saved_search` of a further extension. It cannot be the `restart_file` of a
search.

The file of an interrupted search holds the designs scored until then, and only
those are extended. BREOS cannot tell that such a search did not finish. To
extend all of its designs, first continue it to its end.

`details["extension"]`, also in the provenance, records `search_years` and
`search_end_of_life_rule` (the horizon and the rule of the search that chose the
designs), `from_years` (the horizon of `saved_search`), `to_years` and the number
of `designs`, with a `description`. The result has 0 `iterations`. It has no
`pymoo_result`, and no `Evaluations` column or `evaluations` count, because no
search ran. `details["evaluation_counts"]["from_restart_file"]` counts the
designs that were already in the extension's own file.

### Changing the end-of-life rule

`extend_search_horizon` also scores the designs of a saved search with another
end-of-life rule for the battery, over the same horizon or a longer one. These
settings make up the rule, and any of them can change:

| Optimizer config | Sweep and Monte Carlo config |
|---|---|
| `battery.eol_percentage` | `battery_eol_percentage` |
| `battery.lifetime_years` | `battery_lifetime_years` |
| `battery.enable_replacement` | `battery_enable_replacement` |
| `battery.allow_terminal_replacement` | `battery_allow_terminal_replacement` |
| `battery.replacement_min_remaining_years` | `battery_replacement_min_remaining_years` |
| `battery.skipped_replacement_action` | `battery_skipped_replacement_action` |

The rule has no effect until the battery's health reaches the threshold,
`eol_percentage`, or its age the limit, `lifetime_years`. A design therefore
restarts at the first year in which its battery reaches an old or a new limit, or as for a
[longer horizon](#extending-the-horizon) if that is earlier or if it has no
battery. An
early end of life leaves little to save: a battery that is replaced in year 3
runs again from year 3.

The values are bit for bit those of a new projection with the new rule. As with a
longer horizon, this is not a new search: the designs are the ones that the search
chose under its own rule, and a new search can find others.
`details["extension"]["description"]` names the settings that differ.

A saved [list of designs](#scoring-a-list-of-designs), `breos sweep` and a Monte
Carlo study take another rule in the same way, through `extend_from`
(`--extend-from`). Their result is that of a new study with the new rule.

### Scoring a list of designs

`evaluate_design_list(tmy_data, houseload, config, designs)` scores each row of
the DataFrame `designs`, without a search. One design gets the same values here,
in a search and in `evaluate_projected_design`, which also returns the yearly
tables of its one design. As in a search, a design without a
battery ignores `smart_charging`; `evaluate_projected_design` refuses it.

| Column of `designs` | Value |
|---|---|
| `Modules` | A whole number, 0 or more |
| `Battery_kWh` | 0 or more, 0 for no battery |
| `Tilt` | Degrees, of every array; NaN, `None` or no column on a tracker |
| `Azimuth` | Degrees; NaN or `None` for an East–West design; NaN, `None` or no column on a tracker |
| `Layout` | `"single"` or `"east_west"` in every row; without the column, every design is `"single"`. On a tracker, `"tracker"` or no column |

Other columns are ignored, so `details["evaluated"]` or `details["pareto"]` of
another result can be the list, for example to score the front of one tariff
under another. A design listed twice is scored once and has one row in
`details["evaluated"]`, where it was first listed.

The config is that of a search, and it is checked as one. `[optimization]`,
`[mode]` and the search bounds in `[constraints]` (`max_modules`,
`max_battery_kwh` and the tilt keys) do not limit the list. `budget`,
`max_own_money`, `max_area_m2` and `enforce_zeb` give the constraint columns and `Feasible`, with
the search's defaults. A design that breaks one keeps its values. If no design is feasible, `details["pareto"]` is empty and no error is
raised.

Like that of [an extension](#extending-the-horizon), the result has 0
`iterations`, no `pymoo_result` and no `Evaluations` column. It has no
`details["extension"]`.

`restart_file` saves the designs in batches of 8 for each process, under the
rules of [Saving a search](#saving-a-search). The settings that do not limit a
list can change, and so can the list itself: designs can be added, left out or put
in another order. New designs are simulated in full, and the saved ones restart
from the file. The result is that of a new call with the new list, so to keep the
earlier designs in it, pass them too. The file keeps every design it has saved.

`extend_from` names the file of a list over a shorter horizon, with
[another end-of-life rule](#changing-the-end-of-life-rule), or both. It is only
read, and `restart_file` must name a different file. A design in it simulates the
years that the change can affect; a design that is not in it, because it is new
or that list was interrupted, is simulated in full. The result is always that of a new list with the new
settings. `extend_search_horizon` does not accept the file of a list, and
`evaluate_design_list` does not accept the file of a search.

## Multi-objective sizing

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.optimization.optimize_system_multi_objective
   breos.optimization.extend_search_horizon
   breos.optimization.evaluate_design_list
   breos.optimization.evaluate_projected_design
   breos.optimization.pick_designs
   breos.optimization.battery_steps
   breos.optimization_config.resolve_optimization_config
```

## Result type

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.optimization.OptimizationResult
   breos.optimization.ProjectedDesignResult
   breos.optimization.NoFeasibleDesignError
```

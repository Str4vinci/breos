# Optimization

`breos.App` simulates one design that you specify. The optimizer searches for
designs instead: it varies module count, battery capacity, tilt, and azimuth,
and returns the trade-off front between energy independence and money.

This is a Python API. There is no `breos optimize` subcommand, so the
command-line workflow in the [how-to guides](../how-to/index.md) does not reach it.

## Install the extra

NSGA-II comes from pymoo, which the base install omits:

```bash
pip install "breos[optimization]"
```

Without it, {py:func}`~breos.optimization.optimize_system_multi_objective`
raises `ImportError` and names this command.

## The optimizer config is not the App config

This trips people up, so it is worth stating plainly. `App` takes a flat
dictionary of keys such as `n_modules` and `cost_preset`. The optimizer takes a
nested dictionary grouped into tables: `location` (required), `pv`,
`battery`, `costs`, `financials`, `constraints`, `mode`, `optimization`,
`simulation`, `inverter` and `emissions`, plus the App's `tariff`,
`reference_tariff`, `smart_charging`, `export`, `support`, `loan` and `terminal_value`. The two shapes are
not interchangeable. Every table takes a fixed set of keys, so a
flat `App` config passed to the optimizer, or a misspelt key, raises before
any design is scored; the [API reference](../api/optimization.md#configuration-keys)
lists the keys and their defaults. The `financials` section takes the App's rate keys:
`inflation_rate`, `sell_price_inflation`, `discount_rate` and the separate
escalators `import_price_escalation`, `om_escalation` and
`replacement_cost_learning`. It also takes `inverter_lifetime_years`
([Economic conventions](interpreting-results.md#economic-conventions)).

A ready-to-edit nested config ships as
[`configs/optimization/projected-optimization.toml`](https://github.com/Str4vinci/breos/blob/main/configs/optimization/projected-optimization.toml).
Load it with `tomllib` and pass the resulting dictionary through:

```python
import tomllib

with open("configs/optimization/projected-optimization.toml", "rb") as handle:
    config = tomllib.load(handle)
```

Module count and battery capacity are absent from that file on purpose. The
optimizer chooses them, bounded by `[constraints]`.

## Load the weather and the load profile

The optimizer takes one weather year and one load year as DataFrames, and
reuses them for every candidate and every projection year. They are not
config keys. BREOS ships no weather data, so point this at your own TMY or
historical CSV:

```python
import pandas as pd
from breos.load_profiles import load_profile

weather = pd.read_csv("weather/porto_tmy_2005_2023_pvgis-sarah3.csv", index_col=0)
weather.index = pd.to_datetime(weather.index, utc=True)

load = load_profile(
    "demandlib_h0",
    4000.0,
    start_date=f"{weather.index[0].year}-01-01",
    freq=config["simulation"]["resolution"],
    timezone=config["location"]["timezone"],
)
```

For 15-minute runs, hourly weather is prepared with the same resampling
helper as App and Monte Carlo. Set `simulation.irradiance_resampling` to
`"auto"` (default), `"clear_sky"`, `"clear_sky_energy_conserving"` or
`"quadrature"`; see
[the irradiance policy](configuration.md#hourly-weather-at-15-minute-resolution).
Weather already at 15 minutes is used directly. A frame read with
`pd.read_csv` carries none of the metadata sidecar, so `"auto"` treats it as
instantaneous and `"clear_sky_energy_conserving"` refuses it. To keep the
metadata, load the file and its `.metadata.json` sidecar with
{py:func}`breos.weather.load_weather`, for example
`load_weather("porto", data_type="tmy")` for
`weather/porto_tmy_2005_2023_pvgis-sarah3.csv`.

## Search the design space

```python
from breos.optimization import optimize_system_multi_objective

result = optimize_system_multi_objective(weather, load, config)

pareto = result.details["pareto"]
print(pareto[["Modules", "Battery_kWh", "Tilt", "Azimuth", "Layout"]])
```

`pareto` is a DataFrame with one row per non-dominated design, holding the
sizing columns above, the objective values, ZEB diagnostics, and the
`Projected_*` fields. `Layout` is `"single"` unless the search also tries
East–West roofs (see below) or sizes a tracker. A tracker has the layout
`"tracker"`, and its `Tilt` and `Azimuth` are `NaN`. There is no single best row. Pick the design
whose balance of independence and cost matches the project.

{py:func}`~breos.plotting.plot_pareto_front` draws the front, two objectives
at a time: `plot_pareto_front(result, "plots", color_by="Battery_kWh")`.

The call reads `pop_size`, `n_offsprings`, `n_gen` and `seed` from
`[optimization]`. You can pass them as arguments instead; an argument that
disagrees with its key raises. Set and record the seed because NSGA-II is
stochastic; `details["provenance"]["run_settings"]` records what the search
used, and `details["provenance"]["constraints"]` its bounds. Raise the population and
generation counts for a denser front and a longer runtime. Pass `n_procs` to
`optimize_system_multi_objective` to evaluate candidates in parallel
processes; each runs NumPy's BLAS library on one thread.

### Every evaluated design

The front is a small part of what the search scored. `details["evaluated"]`
holds every design it scored, one row per design in the order first scored:

```python
evaluated = result.details["evaluated"]
feasible = evaluated[evaluated["Feasible"]]
print(result.details["evaluation_counts"])
```

The table has the columns of the front, then one column per constraint:
`Constraint_Budget`, `Constraint_Area` and, with `enforce_zeb`,
`Constraint_ZEB`: CAPEX minus `budget`, module frame area minus
`max_area_m2`, and 1 minus the projected ZEB ratio. With `max_own_money` there is
also `Constraint_Own_Money`. Zero or less meets the
limit. `Feasible` is true when the design meets every limit,
and `Evaluations` counts how often the search asked for the design. Use the
table to build a front over every design the search tried, or to see how
much of the design space it covered.

The genes sit on a discrete grid, so NSGA-II often returns to a design it
has already scored. The search simulates each design once and reuses that
score afterwards. This changes only the run time: the same seed gives the
same search and the same front. `details["evaluation_counts"]` gives
`evaluations`, the designs the search asked for, `simulations`, the
simulations it ran, and `distinct_designs`. Within one search every
distinct design is simulated once, so the last two are equal. A size grid
asks for each design once, so it has neither the `Evaluations` column nor the
`evaluations` count.

### Pick a few designs

`pick_designs` names the design with the best NPV, and the one with the best
NPV at each level of grid independence you ask for:

```python
from breos import pick_designs

picks = pick_designs(result, grid_independence=[0.4, 0.6, 0.9])
print(picks[["Pick", "Modules", "Battery_kWh", "Grid_Independence_%", "NPV", "NPV_vs_Best"]])
```

| `Pick` | The feasible design with the highest NPV |
|---|---|
| `best_npv` | of all |
| `min_grid_independence_0.6` | of those with a grid independence of 60 % or more |

`NPV_vs_Best` is the NPV less that of `best_npv`: what the extra independence
costs over the project. In a search by the NPV
[with support and loan](#size-a-system-with-support-and-a-loan), the picks and
`NPV_vs_Best` use that NPV: print `Objective_NPV` instead of `NPV`. One design can win several rows, and a level that no
feasible design reaches has an empty row.

- The picks come from `details["evaluated"]`, so they are the best of the designs
  scored. A search does not score every possible design; a
  [list of designs](#score-a-list-of-designs) scores all those you give it.
- A negative NPV at `best_npv` means that every feasible design scored costs
  more than it saves, compared with no system.
- Grid independence is that of the whole project, not a minimum for each year. It
  can fall as the panels and the battery age.

`pick_designs` also takes a table. Filter it first to compare only some designs,
for example those with a battery. To use a table saved as CSV, read it with
`float_precision="round_trip"`, which keeps every digit. A CSV does not keep the
currency, so add it as a column:

```python
import pandas as pd

with_battery = pick_designs(evaluated[evaluated["Battery_kWh"] > 0])

evaluated.assign(currency=evaluated.attrs["currency"]).to_csv("evaluated.csv", index=False)
picks = pick_designs(pd.read_csv("evaluated.csv", float_precision="round_trip"))
```

### See if a larger battery pays for itself

A battery can look worth buying although its last part is not. `battery_steps`
puts the battery sizes of one roof side by side and shows what each step to the
next size adds. A search scores few sizes on each roof, so score a
[list](#score-a-list-of-designs) first, with sizes that are on sale:

```python
import pandas as pd
from breos import battery_steps, evaluate_design_list

config["costs"]["storage_cost_per_kwh"] = 250
sizes = pd.DataFrame({"Modules": 8, "Battery_kWh": [0, 2.5, 5, 7.5, 10], "Tilt": 35, "Azimuth": 180})
steps = battery_steps(evaluate_design_list(weather, load, config, sizes))
```

For a home in Porto that uses 4000 kWh a year, with the prices of
`configs/optimization/projected-optimization.toml` but a battery at 250 EUR/kWh,
in EUR:

| `Battery_kWh` | `Objective_NPV` | `Step_NPV` | `Step_Initial_Cost` | `Step_Grid_Independence_%` | `NPV_vs_No_Battery` |
|---:|---:|---:|---:|---:|---:|
| 0 | 2954 | | | | 0 |
| 2.5 | 2684 | -270 | 1166 | 13.5 | -270 |
| 5 | 2910 | 226 | 625 | 12.1 | -44 |
| 7.5 | 2790 | -120 | 625 | 9.1 | -164 |
| 10 | 2177 | -613 | 625 | 4.7 | -777 |

- A `Step_NPV` above zero means that the step earns more than it costs over the
  project. Here the step from 2.5 to 5 kWh does.
- **A step that pays does not mean that the battery pays.** The first step also
  carries the installation and the hybrid inverter, so 5 kWh is still 44 EUR
  below no battery. `NPV_vs_No_Battery` shows this. It is empty when the size 0
  is not in the list or breaks a limit of the search.
- The best size is the one with the highest NPV, which is not always the last step
  that pays.
- `Step_NPV` includes replacements during the project, and `Step_Initial_Cost` only
  the investment on day one, before support and loan. A small battery can wear out
  sooner and need one replacement more: see `Projected_Total_Replacements`.
- `Step_Grid_Independence_%` is in percentage points.
- The roof is that of the design with the highest NPV. To see another, give a row
  of the table: `battery_steps(result, design=picks.iloc[1])`.
- `Objective_NPV` is the NPV of the system, or the owner's with
  `financials.npv_objective = "financed"`, as in `pick_designs`.

### Continue an interrupted search

A long search can stop before it ends, for example when the computer restarts.
Pass `restart_file` to save every design the search scores:

```python
result = optimize_system_multi_objective(weather, load, config, restart_file="search.breos")
```

If the search is interrupted, make the same call again. It reads the saved
designs from the file, simulates only the last project years of each (3, the default of
`battery.replacement_min_remaining_years`), and simulates the missing
designs in full. The result is the same, to the last digit, as that of a search
that was never interrupted. An interruption loses at most the generation or
polish round that was running.

The settings, the weather, the load and the BREOS version must be the same.
Otherwise the call raises an error that names the first difference. `n_procs`
and `verbose` can change, and so can `n_gen`, as below. On another machine, or
with other library versions, the search continues with a warning, because the
last digits can differ. To start a new search, use another file name. See
[Saving a search](../api/optimization.md#saving-a-search).

### Add generations to a saved search

If the front still improves at the end of a saved search, make the same call
with a larger `n_gen`:

```python
config["optimization"]["n_gen"] = 200   # the saved search used 40

result = optimize_system_multi_objective(weather, load, config, restart_file="search.breos")
```

This continues the search over the same project years. `n_gen` counts from the
start, so 200 after 40 adds 160 generations. The result is the same, to the last
digit, as that of a new search with 200 generations, and the saved designs are
not simulated in full again. A smaller `n_gen` works in the same way: the result
is that of the shorter search, and the file keeps the other designs.

### Score a saved search's designs over a longer horizon

`extend_search_horizon` scores the designs of a saved search over more years,
without simulating the first years again:

```python
from breos.optimization import extend_search_horizon

config["simulation"]["years_projection"] = 30   # the saved search used 20

longer = extend_search_horizon(
    weather, load, config, saved_search="search.breos", restart_file="search_30y.breos"
)
```

`saved_search` is only read. The extension saves its designs in `restart_file`,
so the same call made again continues it after an interruption.

From 20 to 30 years, each design simulates 13 years instead of 30, with the default
`battery.replacement_min_remaining_years` of 3. The values of each design are
the same, to the last digit, as those of a new projection over 30 years.

This is not a new search. The designs are the ones that the 20-year search
chose, and the front holds the best of them over 30 years. A new search over
30 years can find other designs. To get one, call
`optimize_system_multi_objective` with the longer horizon. See
[Extending the horizon](../api/optimization.md#extending-the-horizon).

### Score a saved search's designs with another end-of-life rule

`extend_search_horizon` also scores the saved designs with another end-of-life
rule for the battery, over the same horizon or a longer one:

```python
config["battery"]["eol_percentage"] = 0.8   # the saved search used 0.7

changed = extend_search_horizon(
    weather, load, config, saved_search="search.breos", restart_file="search_eol80.breos"
)
```

These settings in `[battery]` make up the rule, and any of them can change:
`eol_percentage`, `enable_replacement`, `allow_terminal_replacement`,
`replacement_min_remaining_years` and `skipped_replacement_action`. Each design
restarts at the first year in which its battery reaches the old or the new
`eol_percentage`, or as for a longer horizon if that is earlier.

This is not a new search either: the designs are the ones that the search chose
under its own rule, and a new search with the new rule can find others. See
[Changing the end-of-life rule](../api/optimization.md#changing-the-end-of-life-rule).

### A front from every evaluated design

By default the front is the non-dominated part of NSGA-II's last population,
so it has at most `pop_size` rows. To take it from every design in
`details["evaluated"]` instead, set:

```toml
[optimization]
pareto_front = "all_evaluated"
```

The search and its cost are unchanged. The front is at least as good and often
has more designs; see
[Which designs the front holds](../api/optimization.md#which-designs-the-front-holds).

The shipped settings, a population of 40 for 40 generations, find a front
close to the exact one for a typical household. Some fronts are denser or
patchier: a wide range of battery sizes, a larger load against a tight budget,
or a `hold_target` grid-charging policy. For those, search with a population of
100 and let the search stop once the front of every evaluated design stops
growing. Set `n_gen` high, as a cap:

```toml
[optimization]
pareto_front = "all_evaluated"
pop_size = 100
n_offsprings = 50
n_gen = 200

[optimization.early_stop]
metric = "front_hypervolume"   # stop when the front's hypervolume grew
period = 10                    # by at most 0.1 % in 10 generations
```

This search runs about twice as many simulations as the shipped one; see
[When the search stops](../api/optimization.md#when-the-search-stops).
`[optimization] polish = "battery"` then also scores the battery sizes next to
the front until it stops improving; see
[Polishing the front](../api/optimization.md#polishing-the-front).

### A search without a random seed

A household has few sizes to choose from. A search that starts from a grid of
sizes and then takes small steps from the best designs needs no random seed.
In tests with households in Porto and Berlin, up to 80 % grid independence, it
needed fewer simulations than NSGA-II for similar designs:

```toml
[optimization]
method = "size_grid"
max_designs = 400   # the default
```

Remove `pop_size`, `n_offsprings`, `n_gen`, `seed` and `[optimization.early_stop]`,
which belong to NSGA-II. See
[Searching from a grid of sizes](../api/optimization.md#searching-from-a-grid-of-sizes).

### Search East–West layouts too

By default every candidate is one array whose tilt and azimuth are searched.
`[mode] layouts` adds an East–West roof to the search space:

```toml
[mode]
layouts = ["single", "east_west"]
east_west_tilt_deg = 10          # the default
```

An East–West design has no tilt or azimuth genes. It puts floor(n / 2) of its
`n` modules at azimuth 90 and the rest at azimuth 270, so the extra module of
an odd count faces west, both at `east_west_tilt_deg`. It gives the same
floats as an App run with the two `[[pv_arrays]]` of
`configs/examples/east-west-roof.toml`. The area limit, the budget and the
inverter rating count every module, as for one array. In the front, an
East–West row has `Layout = "east_west"`, the configured tilt, and no
`Azimuth` (NaN). `layouts = ["east_west"]` searches East–West roofs only,
and does not accept `mode.fixed_azimuth`.

If no candidate satisfies the constraints, the call raises `RuntimeError`.
Loosen `budget`, `max_area_m2`, `max_modules`, or `max_battery_kwh` in
`[constraints]` and run it again.

## Score a list of designs

To score designs of your own instead of searching, pass a DataFrame to
`evaluate_design_list`. Like a search, it needs `breos[optimization]`. For the
yearly tables of one design, use `evaluate_projected_design`, below. This example
scores a whole grid:

```python
from itertools import product

import pandas as pd

from breos.optimization import evaluate_design_list

grid = product(range(4, 13), [0, 5.12, 10.24], [20, 35], [180])
designs = pd.DataFrame(grid, columns=["Modules", "Battery_kWh", "Tilt", "Azimuth"])

config["simulation"]["years_projection"] = 20
result = evaluate_design_list(weather, load, config, designs, n_procs=4, restart_file="grid.breos")

evaluated = result.details["evaluated"]   # one row per distinct design, in the order first listed
pareto = result.details["pareto"]         # the exact front of this grid
```

Battery sizes, tilts and azimuths do not have to be on the search's grid. For
East–West roofs, add a `Layout` column with `"single"` or `"east_west"` in every
row, and set `Azimuth` to `None` in the East–West rows. `budget`, `max_own_money`, `max_area_m2` and `enforce_zeb` in
`[constraints]` decide which designs are `Feasible`; a design that is not
feasible still gets its values.

`restart_file` works as for a search: the same call made again continues an
interrupted list. To add designs later, add rows to `designs` and use the same
file:

```python
more = pd.DataFrame([(14, 10.24, 35, 180)], columns=designs.columns)
designs = pd.concat([designs, more], ignore_index=True)

result = evaluate_design_list(weather, load, config, designs, n_procs=4, restart_file="grid.breos")
```

Only the new design is simulated in full, and the front is that of the whole
list. To see the same list over a longer horizon, raise
`years_projection`, name a new file in `restart_file` and the first file, which
is only read, in `extend_from`:

```python
config["simulation"]["years_projection"] = 30   # the first list used 20

longer = evaluate_design_list(
    weather, load, config, designs, n_procs=4, restart_file="grid_30y.breos", extend_from="grid.breos"
)
```

The result is the same, to the last digit, as that of a new 30-year list. Each
saved design simulates 13 years instead of 30, with the default
`battery.replacement_min_remaining_years` of 3. `extend_from` also starts the
same list with
[another end-of-life rule](../api/optimization.md#changing-the-end-of-life-rule)
for the battery, over the same horizon or a longer one. See
[Scoring a list of designs](../api/optimization.md#scoring-a-list-of-designs).

## Score designs over their projected lifetime

The optimizer scores each candidate over the whole configured horizon. The
objectives are lifetime grid independence and lifetime NPV. BREOS computes
both values from the simulated annual ledgers rather than applying a
degradation factor after the simulation. ZEB is a diagnostic. To keep ZEB as a
feasibility constraint, set `enforce_zeb = true` under `[constraints]`.

In our tests, a design sized to just meet a grid-independence target in a
typical meteorological year met it in only about three real years out of four.
A margin of 2.5 percentage points above the target made it hold in 9 of 10
years in 93 % of our European test cases. The median cost of that margin was
about €360 in net present value over 20 years.

Projected scoring simulates `years_projection` years for every candidate. Start
with a small `pop_size` and `n_gen` in `[optimization]` while you check that
the config resolves, then scale up; passing different values as arguments
raises. To screen a wide design space at lower cost, shorten
`years_projection` for the screening run. The single-year `steady_state` basis
was removed in 0.7.0, and a config that still sets it raises an error.

The optional [`[terminal_value]`](configuration.md#estimated-battery-residual-value)
table is accepted but ignored. Evaluated designs report no estimated battery
residual value or NPV including it, and ranking uses the NPV excluding
residual value. Use App or Monte Carlo for this estimate.

## Price a design with a time-of-use tariff

Add the same `[tariff]` table accepted by App to the optimizer config:

```toml
# Illustrative prices, not a supplier offer.
[tariff]
schedule = "pt_mainland_2026_daily_bi"
currency = "EUR"
import_prices = { peak = 0.28, off_peak = 0.11 }
export_prices = { all = 0.027 }
fixed_charge_per_day = 0.30
```

Remove `electricity_cost`, `electricity_sold_cost`, and `daily_power_cost`
from `[costs]` when you add `[tariff]`. Supplying both raises an error.
The schedule must match `location.timezone`. Schedules with half-hour or
quarter-hour boundaries require `simulation.resolution = "15min"`.
See [Tariffs](../api/tariffs.md) for effective dates and Spanish holiday coverage.

Both `evaluate_projected_design` and `optimize_system_multi_objective` price
each timestep through the shared projection loop. Each project year replays
the input calendar, with PV and battery degradation carried between years.
Tariff prices affect the financial objective. The battery follows
self-consumption dispatch unless a `smart_charging` table sets fixed-target
charging or `discharge_only`, which the optimizer applies as App does. It is checked as App checks
it, with `battery_kwh` taken from the design, or from
`constraints.max_battery_kwh` for a search. The instructions are resolved once
per search; a candidate without a battery ignores them. Results record them
in `provenance["smart_charging"]`. See [Smart charging](configuration.md#smart-charging).

The experimental `daily_persistence` mode works too: each candidate with a
battery plans its own days, with the same result as `App`. A candidate takes
several times as long as with `fixed_target`; on the Python backend it takes much longer,
so install `breos[fast]`. The mode cannot be combined with BLAST ageing,
`weather_by_year`, a `forecast` other than `"persistence"`, or a restart file.
A planner is not always better than a fixed target, so compare both.

With `fixed_target` or `discharge_only`, set `export_periods` in
`[smart_charging]` and give each period a storage export price in
`[export].prices`. The battery serves the load
first and can export down to `export_min_soc`, which defaults to `battery.min_soc`.
Direct PV export keeps the tariff's export price.

Set `site_import_limit_kva` or `site_export_limit_kva` in `[export]` to apply
the same connection limits to every candidate, including PV-only designs.
Site limits work without a tariff. Grid independence counts unserved load
as not independent, like imported energy. When `[export]` is configured, the design metrics
report year-one PV exports, battery exports and battery export revenue. With
a site limit, they also report year-one unserved load and site PV curtailment.
Results then record the kVA ratings, the power factor and the resolved limits in
`provenance["site_connection"]`.

Fixed-design results record the schedule, prices, calendar and hashes in
`result.provenance["tariff"]`. Search results record the same fields in
`result.details["provenance"]["tariff"]`. Tariff-enabled searches also support
`n_procs`, and their results can be pickled.

A [`[reference_tariff]`](configuration.md#no-system-reference-tariff) table,
as in App, prices the household without the system for every candidate, so
`Projected_NPV` and the NPV objective are the saving against it. Without
`import_price_escalation` it escalates at the `financials` import escalation.
Results record it in `provenance["reference_tariff"]`.

## Size a system with support and a loan

A search, a list of designs and `evaluate_projected_design` take the same
[`[[support]]` and `[loan]`](configuration.md#support-and-loans) tables as App.
By default they only add columns. To size the system by the owner's NPV, set
`npv_objective`:

```toml
[financials]
npv_objective = "financed"   # default "projected", without support and loan

[[support]]
share = 0.30
cap = 1500.0

[loan]
share = 0.50
rate = 0.0432
years = 10

[constraints]
budget = 15000.0
max_own_money = 4000.0       # optional: what the owner can pay on day one
```

`Objective_NPV` is the NPV the search used, and `pick_designs` and
`plot_pareto_front` follow it. `NPV` and `Projected_NPV` always leave support and
loan out.

| Column | Meaning |
|---|---|
| `Projected_IRR` | Yearly return without support and loan. Always there |
| `Projected_Financed_NPV`, `Projected_Financed_Payback_Year`, `Projected_Financed_IRR` | NPV, payback and yearly return with them |
| `Projected_Own_Money` | What the owner pays on day one |
| `Projected_Support_Total`, `Projected_Loan_Payment_per_Year` | All support, and the loan's payment each year |
| `Projected_Lowest_Cash_Balance` | Lowest running total of the owner's money at day one or a year end |
| `Projected_Support_Limited`, `Projected_Loan_Limited` | Whether the support or the loan was reduced to fit the design |

- The yearly returns are fractions: 0.08 is 8 % a year.
- `budget` still limits the whole cost, before support and loan. It is 10 000 EUR if
  you do not set it.
- One amount cannot fit every size. Where the support is more than a design
  costs, it is reduced to that cost, each scheme in proportion. The loan is at most what is left to pay on
  day one. App gives an error in these cases.
- The same support goes to every design, also to one without a battery. If a scheme
  asks for a battery, compare only the designs that qualify: filter
  `details["evaluated"]` and pass it to `pick_designs`.
- `max_own_money` limits the money of day one only. Support paid later does not lower it.
- `battery.replacement_decision = "economic"` still decides on the NPV without
  support and loan.

## Evaluate one design in detail

Once you have chosen a design, {py:func}`~breos.optimization.evaluate_projected_design`
re-runs it and returns the annual tables behind the headline numbers:

```python
from breos.optimization import evaluate_projected_design

detail = evaluate_projected_design(
    weather,
    load,
    config,
    n_modules=9,
    battery_kwh=5.0,
    tilt=35.0,
    azimuth=180.0,
)

print(detail.metrics["Projected_Grid_Independence_%"])
print(detail.yearly.head())
print(detail.financial.head())
```

`metrics` holds the projected headline values, including year-one, final-year,
mean, and minimum variants of grid independence and ZEB ratio. `yearly` is the
per-year energy and degradation ledger, and `financial` is the matching
discounted cost ledger. Both are DataFrames, so they go straight into a plot or
a CSV.

For an East–West design, pass `layout="east_west"` and the tilt, without an
azimuth: `evaluate_projected_design(weather, load, config, n_modules=9,
battery_kwh=5.0, tilt=10.0, layout="east_west")`.

This function uses the same PV, battery, replacement, degradation, and
economics components as the optimizer, so its numbers agree with the front it
came from.

## Related pages

- [How-to guides](../how-to/index.md) for single-design runs through `App` and the CLI.
- {doc}`Multi-objective sizing with NSGA-II <../gallery/uncertainty/plot_14_nsga2_front>`, a stored front with its figures.
- [Interpreting results](interpreting-results.md) for the meaning of the
  headline metrics.
- [Optimization API](../api/optimization.md) for the full signatures.

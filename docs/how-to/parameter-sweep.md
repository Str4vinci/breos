# Run a parameter sweep

Use `breos sweep` when you want to run the same scenario over an explicit grid
of App config values. The top-level keys define the base scenario; every key
under `[sweep]` replaces the matching key for each run. Quote dotted keys to
vary one value inside a table: `[costs]`, `[battery_indoor_model]`,
`[tariff]`, `[reference_tariff]`, `[smart_charging]`, `[terminal_value]`,
`[loan]` or `[period]`, as in `"period.start"`. A tariff's price maps take one more level,
the period name, as in `"tariff.import_prices.off_peak"`, or two on a
schedule with month seasons, the season and the period, as in
`"tariff.import_prices.q1.high"`. Any other key inside a table, or a level
past those, is refused. The command runs
the Cartesian product and writes one CSV row per combination:

```toml
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000
battery_kwh = 0.0
load_profile = "demandlib_h0"
cost_preset = "residential_pt"
emissions_country = "PT"
projection_years = 20
resolution = "h"

[sweep]
n_modules = [8, 10, 12]
battery_kwh = [0.0, 5.0]
"costs.electricity_cost" = [0.20, 0.30]
```

```bash
breos sweep --config config.toml --output sweep_results.csv
```

The output includes the varied parameters (`param_*` columns, including for
example `param_costs.electricity_cost`), resolved system
sizing, the BREOS version, and top-level scalar result metrics such as grid
independence, NPV, payback, LCOE, battery replacement totals, and the
[year-1 money components](../getting-started/interpreting-results.md#year-1-money-keys). This is
explicit enumeration, not an optimizer; use the optimization API for searching
over objectives and constraints.

{py:func}`~breos.plotting.plot_sweep_heatmap` draws one column of a
two-parameter sweep CSV as a heatmap, and
{py:func}`~breos.plotting.plot_orientation_landscape` draws a `tilt` ×
`azimuth` sweep ([Plotting](../api/plotting.md#sweeps-and-the-optimizer-front)).
The CSV's `currency` column labels a money column such as `npv_savings`
with the run's currency.

Every combination is validated before the first run starts, so a bad one,
such as a charge period the tariff schedule does not have, stops the sweep
at once. `breos validate-config` checks every combination too.

Runs that differ only in settings the input stage never reads share one
preparation of weather, PV, load and battery temperature. Those settings are
the battery and inverter settings, degradation, the projection length, prices,
`[tariff]`, `[smart_charging]` and emissions. A tariff
or battery-size comparison therefore fetches PVGIS weather and runs the PV
model once per PV design, not once per run, and writes the same CSV as
preparing each run afresh. To do so it runs the grid grouped by PV design,
while the CSV keeps the grid order. A warning from the input stage appears
once, for the run that prepares those inputs.

Runs that differ only in `discount_rate`, `inflation_rate`,
`import_price_escalation`, `om_escalation`, `sell_price_inflation`,
`[costs]`, `battery_replacement_cost`, `replacement_cost_learning`,
`inverter_lifetime_years`, `battery_inverter_lifetime_years`,
`terminal_value`, `support`, `[loan]` or `[export_tax]` usually share one simulation. The first of them simulates,
and {py:meth}`breos.App.revalue` prices the others; it simulates again when
the new prices can change the dispatch. The CSV is the same as when each run
simulates. A run simulates on its own when `revalue` cannot reach its
config, for example a `[terminal_value]` table that leaves out a key the
first run set, and when it has `battery_replacement_decision = "economic"`,
because the prices decide its replacements.

## Use several processes

`--n-procs` runs a long sweep in several processes:

```bash
breos sweep --config config.toml --output sweep_results.csv --n-procs 4
```

The CSV is the same for every number of processes. Runs that share one
simulation stay in one process. The first simulation runs alone. Here, up to
four new processes then share the others. Each needs a moment to load BREOS and prepares
weather and PV for itself, so a short sweep is not faster with more processes.
Each process holds the inputs of one run in memory.

## Continue an interrupted sweep

A long sweep can stop before it ends, for example when the computer restarts.
`breos sweep` writes the CSV at the end, so an interrupted sweep leaves none.
Name a restart file to save each run as soon as it is simulated:

```bash
breos sweep --config config.toml --output sweep_results.csv --restart-file sweep.breos
```

If the sweep is interrupted, give the same command again. It simulates the
missing runs in full. Of each saved run it simulates only the first and the
last project years, and takes the other years from the file.
`battery_replacement_min_remaining_years` sets how many of the last years run
again, rounded up and at least one: 3 by default. The CSV is the same as that
of a sweep that was never interrupted. An interruption loses only the runs that
were being simulated: one in each process.

Runs that share one simulation also share one saved run, and all rows are
priced again. With `--json`, `from_restart_file` is the number of simulated runs
that were already in that file.

| What changed since the file was made | What happens |
|---|---|
| `--output`, `--json`, `--n-procs` | The sweep continues. |
| The machine, or the version of Python, NumPy, pandas, SciPy, pvlib, Numba, llvmlite or pymoo | The sweep continues with a warning, because the last digits can differ. |
| A value in the config file, the order of the keys in `[sweep]`, or the execution backend that ran (`"auto"` can choose another one) | The sweep stops before the first run and names the first difference. |
| The values of the weather, the load profile or a battery temperature file | The sweep stops at the first saved run that reads it. |
| The BREOS version | The sweep stops before the first run. |

On another machine or with other library versions, a sweep that downloads its
weather from PVGIS can also stop at a saved run if it has
`resolution = "15min"` or a `horizon_profile`, because BREOS computes part of
that weather. With a weather file it continues.

To start a new sweep, use another file name. The file is an SQLite database, of
about 20 kB for each simulated run of 30 years. It holds the config, file paths
included. Use a file in one sweep at a time.

A sweep cannot be saved if any of its runs has
`battery_replacement_decision = "economic"`, a `[vehicle]` table or
`smart_charging.mode = "daily_persistence"`. It stops before the first run. A
`[period]` sweep can be saved, but when it continues, each saved run is simulated
in full again, because it has only one year.

## Extend a sweep to a longer horizon

To see the same sweep over more years, raise `projection_years` in the config
file, name a new file in `--restart-file` and the first file in `--extend-from`:

```bash
breos sweep --config config.toml --output sweep_30y.csv --restart-file sweep_30y.breos --extend-from sweep.breos
```

The CSV is the same as that of a new sweep over the longer horizon. From 20 to
30 years, each run simulates 14 years instead of 30: the first year, the last
3 old years and the 10 new ones. The old ones can change, because the last one
closes the battery's open cycles and a replacement in them can depend on the end
of the project. `battery_replacement_min_remaining_years` sets how many they
are. All years are priced again.

The file of `--extend-from` is only read. A run that is not in it, because that
sweep was interrupted, is simulated in full. The new file of `--restart-file`
holds the new sweep: the same command given again continues an interrupted
extension, and the new file can be extended in turn. Every value in the config
file but `projection_years` and the battery's end-of-life rule, and every input,
must be the same as in the first sweep. A `[period]` sweep, or one that varies
`projection_years`, can be saved, but not extended.

## Change the battery's end-of-life rule in a sweep

The same options start a sweep with another end-of-life rule from the saved runs,
over the same `projection_years` or more. These settings of the config file make
up the rule, and any of them can change: `battery_eol_percentage`, `battery_lifetime_years`, `battery_enable_replacement`,
`battery_allow_terminal_replacement`, `battery_replacement_min_remaining_years`
and `battery_skipped_replacement_action`.
The file of `--extend-from` is only read, and `--restart-file` names a new one:

```bash
breos sweep --config config.toml --output sweep_rule.csv --restart-file sweep_rule.breos --extend-from sweep.breos
```

The CSV is the same as that of a new sweep with the new rule. Each saved run
simulates the first year, and every year from the first one in which its battery
reaches the old or the new `battery_eol_percentage`. If that is later
than its restart for a longer horizon, or if the battery reaches neither, the run
restarts as for a longer horizon.

The values in `[sweep]` must stay the same, even if one of these settings is
varied there. A sweep that varies `projection_years` cannot start from saved runs
over the same horizon either.

## Sweep one price inside a table

To vary one price instead of the whole tariff, keep one `[tariff]` in the base
scenario and sweep a dotted key:

```toml
[tariff]
schedule = "pt_mainland_2026_daily_bi"
currency = "EUR"
import_prices = { peak = 0.2310, off_peak = 0.1210 }
export_prices = { all = 0.0270 }

[sweep]
"tariff.import_prices.off_peak" = [0.1010, 0.1210, 0.1410]
```

Each run of a tariff price sweep simulates again. For price scenarios on a finished run,
{py:meth}`breos.App.revalue` re-prices the stored simulation instead, also on
another tariff schedule when the run has no smart charging; see
{doc}`../gallery/tariffs/plot_12_price_scenarios`. To compare whole offers,
see {doc}`../gallery/tariffs/plot_09_which_tariff`.

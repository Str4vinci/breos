# Monte Carlo

A single simulation answers "what happens in a typical year". Monte Carlo
answers "how wide is the range of outcomes", by running the projection many
times over resampled weather and demand.

Each run is a full multi-year projection. For every projection year, BREOS draws
a weather year at random from your historical file and scales demand by a random
multiplier. Aggregating the runs gives distributions for NPV, payback year, grid
independence, LCOE, and final state of health.

## You have to supply the weather

BREOS ships no weather data, and Monte Carlo needs a multi-year historical CSV
rather than a single TMY. The file needs a `date` column plus the irradiance
and temperature fields the PV model uses; a PVGIS TMY file is not accepted. A gzip-compressed
`.csv.gz` file works as well.
Fetch one from Open-Meteo with {py:func}`~breos.weather.fetch_weather_data`,
which needs the `weather` extra and saves
`weather/<location>_historical_<start>_<end>_openmeteo.csv` with its metadata
sidecar:

```bash
pip install "breos[weather]"
```

```python
from breos.weather import fetch_weather_data

fetch_weather_data(
    latitude=41.1579,
    longitude=-8.6291,
    start_date="2005-01-01",
    end_date="2024-12-31",
    location_name="porto",
)
```

Then point `[montecarlo].weather_file` at the saved file. Keep weather files
out of version control; check the provider's terms before sharing them.

To see how the TMY that `breos run` uses compares with those years, pass
both to {py:func}`~breos.plotting.plot_weather_monthly_comparison` or
{py:func}`~breos.plotting.plot_weather_annual_ghi_distribution`.

## Configure a study

The top-level keys are the ordinary scenario, identical to `breos run`. The
`[montecarlo]` section adds the study controls:

```toml
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000
battery_kwh = 5.0
cost_preset = "residential_pt"
emissions_country = "PT"
resolution = "h"
projection_years = 20

[montecarlo]
weather_file = "weather/porto_historical_2005_2024_openmeteo.csv"
n_runs = 100
years_per_run = 20
load_uncertainty = 0.10
load_distribution = "normal"
target_year = 2025
seed = 42
collect_yearly = false
n_procs = 1
model_uncertainty_pct = 4.0
```

`load_uncertainty` is the standard deviation of the annual demand multiplier,
which is normal around 1.0 by default. Set `load_distribution = "uniform"` to
draw from `1 - load_uncertainty` to `1 + load_uncertainty` instead.
`weather_start_year` and `weather_end_year` restrict which years are eligible
for sampling when your file covers more history than you want to use.
`model_uncertainty_pct` is the one-sigma uncertainty of the modelled yield;
see [P50 and P90 yield](#p50-and-p90-yield). The 4 % above is an example, not
a recommendation: take it from your data source and model validation.

`target_year` is the study's calendar year. Every sampled weather year is
restamped to it, and the demand profile and any tariff follow its calendar.
The bundled H0 profile therefore puts its weekday, Saturday and Sunday shapes
on that year's days, as an App run with `start_date` on 1 January of that year
does. Monte Carlo does not use `start_date` for the load or weather; the
provenance records the load's year as `load_profile.calendar_year`. Weather
years are read without 29 February, so for a leap `target_year` each one
gets a copy of its 28 February, as the App gives a TMY.

A runnable version ships as
[`configs/examples/montecarlo.toml`](https://github.com/Str4vinci/breos/blob/main/configs/examples/montecarlo.toml).

## Run it

```bash
breos montecarlo --config configs/examples/montecarlo.toml --runs 100 --plots
```

Common settings have command-line overrides. For example, `--runs`, `--seed`,
`--years`, `--n-procs`, and `--weather-file` work without editing the file.
Start with `--runs 10` to check that the config resolves, then raise it.

`--n-procs` runs trajectories in parallel processes. On Linux this usually
cuts wall-clock time; on macOS and Windows the start-up cost of each process
can outweigh it.
Each worker runs NumPy's BLAS library on one thread, so workers do not compete
for the same cores; the calling process keeps its own thread settings.

## What you get back

`monte_carlo_results.csv` holds one row per run. Alongside it, BREOS writes
`monte_carlo_results.provenance.json`, recording the resolved settings and
hashes of the inputs and outputs, which is what makes a published result
auditable later. Both names follow the `--output` path unless
`--provenance-output` sets another. The provenance and the
`--json` output carry `result_schema_version` and `currency`, the currency of
every money column (see
[Interpreting results](interpreting-results.md#currency-and-result-format)),
and each CSV has a `currency` column. For [used batteries](configuration.md#a-used-battery),
the provenance also records `battery_initial_soh_pct`, the health the first one
starts with, and their past as `battery_history` and `battery_replacement`. Each output must have its own path.
The CLI refuses to overwrite a study input, including through a file link.

`--collect-yearly` adds `monte_carlo_results_yearly.csv`, with one row per run
and projection year, carrying the energy, degradation, and discounted-cost
ledger. Use it for your own cost-envelope or fan-chart analysis; it is off by
default because it is much larger.

CSV opens in any program and is the default. For a large study, name the results
`--output runs.parquet` and install `breos[parquet]`: the yearly table is then
Parquet too, and the contents are the same. Parquet files keep the type of every
column, and pandas, Polars, DuckDB and R read them. For 10 000 runs of 20 years
(200 000 yearly rows with 84 columns) on one computer:

| | CSV | Parquet |
|---|---:|---:|
| File size | 232 MB | 89 MB |
| Write | 8.1 s | 0.5 s |
| Read all columns in pandas | 0.8 s | 0.08 s |
| Read three columns in pandas | 0.4 s | 0.005 s |

`--yearly-output` can have another ending than `--output`, so the runs can stay in
CSV for a spreadsheet. In the provenance, `runs_csv` and `yearly_csv` name the
files in either format.

`--plots` writes payback, NPV, grid-independence, final-SoH, and LCOE
distributions into a `plots/` directory next to the results CSV. `--json`
prints a machine-readable summary to stdout for scripting.

Each summary entry gives `count`, the number of runs its statistics cover, out
of `n_runs`. `payback_year` and `payback_year_interpolated` are the sustained
discounted payback within the simulated period, as a whole and as an
interpolated fractional year: the time from which cumulative discounted savings
stay zero or above to the horizon (see
[Interpreting results](interpreting-results.md)). A run that never pays back
within the horizon has no payback year, so the payback statistics cover only
the runs that paid back.
`payback_probability` gives the share of runs that did. Read the two together:
a payback median of 9.8 years means little if only 60% of runs pay back.
`negative_probability` in the summary of `npv_savings`, and of `financed_npv`, is the
share of runs that end with a loss.
The provenance file and the `--json` output are standard JSON, so a statistic
with no defined value is written as `null`, never as `NaN` or `Infinity`.

`solver` reports electrical solver recoveries in the prepared PV inputs. It
is available on the Python `MonteCarloResult` and its `provenance` dict, in
the provenance file and in
`--json` output. For example:

```json
{
  "by_weather_year": {
    "2021": {"recovered_steps": 1, "by_stage": {"module_mpp": 1}},
    "2022": {"recovered_steps": 0, "by_stage": {}}
  },
  "total": {"recovered_steps": 1, "by_stage": {"module_mpp": 1}}
}
```

The keys identify source weather years, even though their timestamps are
restamped to `target_year`. Python uses integer year keys; JSON uses strings.
Each year counts distinct recovered steps overall and within each solve
stage. `total` sums those records across all available weather years.
Trajectories and repeated draws of a year do not multiply the counts.
Records come from the parent process's prepared inputs and survive cache
reuse and parallel workers. A new PV design rebuilds the counts with its
inputs. With no recoveries, every year's count and the total are zero, with
empty `by_stage` objects. See [Electrical check](interpreting-results.md#electrical-check)
for what counts as a solver failure.

## P50 and P90 yield

A P90 annual yield is the yield exceeded with 90 % probability: the 10th
percentile of its distribution. Lenders read P50 and P90 as the expected and
the conservative yield. With two or more weather years, the result's
`yield_exceedance`, also in the provenance and the `--json` output, gives
`P50_kwh`, `P75_kwh`, `P90_kwh` and `P99_kwh` for one year and for the mean
over `years_per_run` years. When every year yields zero, relative variability
is undefined. The runs are still returned with `yield_exceedance` set to `null`.

The method is PVsyst's P50/P90 evaluation. Each weather year's yield is the
system's first-year AC output without a battery, so it measures the weather
and the PV system alone. The `basis` "undegraded" means before the projection
years' degradation: an array with `age_years` counts at its initial age. `P50_kwh` is their mean, and
`variability_pct` their standard deviation over it. Model uncertainty, from
the irradiance data, the transposition and PV models and the loss
assumptions, is not in the weather, so you state it as `model_uncertainty_pct`
(one sigma, in percent) or `--model-uncertainty`. Both are taken as normal and
independent. Over N years the weather averages out by √N and the model
uncertainty does not, since a biased model is biased every year:
σ = √(variability² / N + model²), and P_x = P50 × (1 − z_x σ), with z = 1.2816
for P90. Without `model_uncertainty_pct` the values cover weather variability
alone, and `model_uncertainty_pct` is `null`; a bankable estimate needs it.

With `model_uncertainty_pct`, each trajectory also draws one PV yield factor,
normal around 1 with that sigma, and keeps it for every year, so the
economics' quantiles carry the model uncertainty too. The factor is drawn from
its own stream, so the weather years and load scales each run samples do not
change. The runs CSV records it as `pv_model_factor`.

The summary's `p*` keys are quantiles: `p10` is the value 10 % of runs fall
below. The bankable P90 of a quantity that should be high, such as
`npv_savings`, is therefore its `p10`; of one that should be low, such as
`lcoe_per_kwh`, its `p90`.

## Uncertain electricity prices

By default every run pays the same future prices: those of the first year, raised
by the configured escalation. Over 20 years the price is one of the largest
unknowns, so each run can have a price path of its own:

```toml
[montecarlo]
import_price_uncertainty = 0.06
export_price_uncertainty = 0.10
price_correlation = 0.5
```

`import_price_uncertainty` and `export_price_uncertainty` are the standard
deviation of the change of the logarithm of the price from one year to the next:
0.06 means that the price typically ends a year about 6 % above or below its
expected growth. `price_correlation`, from -1 to 1, is the correlation of the two
changes in one year. It is needed with both uncertainties and has no default; leave it out with only one. The
values above are an example, not a recommendation. On the command line the
three are `--import-price-uncertainty`, `--export-price-uncertainty` and
`--price-correlation`.

You can take the value from the price history of a country. From the yearly means
of Eurostat's household prices with taxes (`nrg_pc_204`, 2500 to 5000 kWh a year,
2008 to 2025), the standard deviation of the yearly change is:

| Country | Standard deviation |
|---|---:|
| Portugal | 0.055 |
| Germany | 0.056 |
| Spain | 0.111 |

These are averages over many contracts. One contract, or a price that follows the
market, can change more.

- Changes stay: the price is a random walk, and a dear year is not followed by a
  return to the old price. Year 1 has the configured price.
- The expected price is the configured one in every year. The mean of your runs is
  close to it, and closer with more runs. The median is lower,
  because a price can double but not fall below zero. With 0.15 the median in year
  20 is 19 % below the mean. The median `npv_savings` can therefore be lower than
  in a study without uncertain prices.
- The import path also moves the fixed charge, the network credit and what the
  household without the system pays, with a `[reference_tariff]` too. All periods
  of a tariff move together. Costs of operation and replacement do not move.
- The paths have a random stream of their own, so the weather years and load scales
  do not change. Two studies with the same `seed` get the same price paths, so you
  can compare two systems run by run.
- The runs CSV has `final_import_price_factor` and `final_export_price_factor`, the
  factors on the expected prices of the last year. With `collect_yearly`, the yearly
  table has `Import_Price_Factor` and `Export_Price_Factor`.
- `battery_replacement_decision = "economic"` and `[vehicle]` do not support it.

## What stays the same for a whole run

`load_uncertainty` draws the household's use again in every project year, so years
of high and low use cancel out and the savings of 20 years look more certain than
they are. A household that uses more than you assumed often does so every year. Two
settings draw one value for each run and keep it. Both are off by default:

```toml
[montecarlo]
load_uncertainty = 0                    # no change from year to year
load_level_uncertainty = 0.10           # the household's use, kept for the whole run
import_price_growth_uncertainty = 0.01  # one point a year, kept for the whole run
```

- `load_level_uncertainty` is the standard deviation of one factor on the use,
  normal around 1. It multiplies the yearly draw of `load_uncertainty`, which keeps
  its default of 0.10 unless you set it, and `min_load_scale` and `max_load_scale`
  apply to the product. The runs CSV has the factor as `load_level`.
- `import_price_growth_uncertainty` is the standard deviation of a difference that
  is added to the yearly growth of the import price (`import_price_escalation`, or
  `inflation_rate`). At 0.01 and a growth of 2 %, two of three runs grow by 1 to 3 %
  a year. Half of the runs grow faster than configured and half slower. Like the
  price path above, it also moves the fixed charge, the network credit and the bill
  without the system. The runs CSV has the growth as `import_price_growth`.
- It cannot be combined with `import_price_uncertainty`: both describe how far the
  import price can move. After 25 years a random walk of 0.055, as in Portugal, has
  spread the price by about 27 %, and a growth uncertainty of 0.01 by about 24 %. After
  10 years it is 17 and 9 %. For Spain, 0.01 is too small.
- The values above are examples. BREOS has no measured spread for the use of one
  household over many years.
- On the command line they are `--load-level-uncertainty` and
  `--import-price-growth-uncertainty`. Each has a random stream of its own, so the
  weather years and the yearly draws of the other runs do not change.

## Prices that follow a projection

If you expect a price to follow a projection, for example an export price that falls
while more solar is built, give it as a path. A range is optional:

```toml
[[montecarlo.price_path]]
price = "export"            # or "import"; one path for each
years = [6, 11]             # project years
central = [0.60, 0.45]      # times today's price, before inflation
low = [0.35, 0.15]          # one run in ten is at or below it
high = [0.90, 0.80]         # one run in ten is at or above it
source = "where the projection comes from"
```

- Year 1 has the configured price. Between two years the multiples lie on a straight
  line, and after the last year they stay. Inflation is then added with
  `inflation_rate`. The path replaces the growth of that price, so leave
  `sell_price_inflation` (export) or `import_price_escalation` (import) out.
- Without `low` and `high` every run follows `central`.
- With them, each run draws one place in the range and keeps it for all years. Half of
  the runs are below `central`. An export price falls to 0 at most.
- Keeping the place is an assumption: a run with a low price early has a low price
  later. This gives a wider range of savings than a price that moves up and down.
- An import path also moves the fixed charge, the network credit and the bill without
  the system.
- Set `price_correlation` when both paths have a range, and only then. Above 0, a run
  with a high import price tends to have a high export price too.
- The numbers above are an example, not a forecast. BREOS ships no projection. The low
  and high scenarios of a report are usually not meant as one in ten: you decide that.
- A single `breos run` keeps the configured price, so its savings can differ from the
  middle of such a study.
- A path cannot be combined with an uncertainty for the same price, a `[vehicle]` or
  `battery_replacement_decision = "economic"`.
- The runs CSV has `final_import_price_factor` and `final_export_price_factor`, and the
  yearly table a factor for each year. They multiply the price with its configured
  growth: an export factor includes the inflation, an import factor does not.

## Uncertain investment and operation cost

Before you have a quote, the price of the system is uncertain too:

```toml
[montecarlo]
investment_uncertainty = 0.10   # about 10 %
om_uncertainty = 0.20
```

Each run draws one factor for the investment of day one and one for the yearly
operation cost, and keeps them. The settings are the standard deviations of their
logarithms. The mean of each factor is 1, and it is never negative. The
factors are in the runs CSV as `investment_factor` and `om_factor`. They reach the
savings, the payback, the yearly return and the LCOE. Replacements that are bought later
keep their price.

Leave `investment_uncertainty` out once you have a signed quote. It does not work with
`[[support]]` or `[loan]`, and neither setting works with a `[vehicle]`. On the command
line they are `--investment-uncertainty` and `--om-uncertainty`.

## Are there enough runs?

A study of 100 runs gives a rough P10. {py:func}`~breos.montecarlo_statistics.sampling_limits`
shows how rough:

```python
print(breos.sampling_limits(result))
```

It gives the mean, P10, P50, P90 and the share of runs with a loss
(`negative_probability`), each with a `low` and a `high`: in about 19 of 20 studies like
yours, the result of endless runs lies between them. `breos montecarlo --sampling-error` prints
the same table. If no run of 100 ends with a loss, the chance of one can still be up to
3.7 %. P10 and P90 need at least 36 runs for both limits.

Four times as many runs about halve the distance. 1000 to 2000 runs are enough for most
decisions. The limits cover the number of runs only. They say nothing about whether your
assumptions are right.

## Compare two systems

Two studies with the same `seed` draw the same weather years, use and prices for each run.
Compare them run by run, not by their P10 and P90: most of their spread is shared.

```python
settings = breos.MonteCarloSettings(weather_file="weather.csv", n_runs=1000, seed=42)
without = breos.run_montecarlo({**config, "battery_kwh": 0}, settings)
with_battery = breos.run_montecarlo({**config, "battery_kwh": 5}, settings)

compared = breos.compare_runs(without, with_battery)
print(compared.statistics)
```

`statistics` has the mean, P10, P50 and P90 of the difference, second study minus first,
and the share of runs in which the second is higher (`second_higher`) or `equal`, all with
their sampling limits. `difference` has the value of each run.

- The studies may differ in the PV system and its model settings, the battery, the inverters, smart charging,
  the equipment costs, support and a loan. If anything else differs, such as the use, the
  location, an interest rate or the prices, `compare_runs` refuses and names it. Two
  systems that both sell from their battery need the same `[export].prices`.
- To compare tariffs, give both studies the same
  [`[reference_tariff]`](configuration.md#no-system-reference-tariff), so that the home
  without the system pays the same in both.
- The default metric is `npv_savings`. Every run must have a value, so the payback works
  only if every run pays back.
- With `investment_uncertainty`, both systems turn out dearer or cheaper by the same
  percentage in a run.

## Show progress and stop a study

`breos montecarlo --progress` counts the finished runs on standard error. In Python,
`progress` is called after each run with the number of finished runs and of all runs.
An exception that it raises stops the study:

```python
class Stopped(Exception):
    pass

def progress(finished, runs):
    print(f"{finished} of {runs}")
    if stop_requested():
        raise Stopped

result = breos.run_montecarlo(config, settings, progress=progress)
```

A stopped study gives no result. With a `restart_file`, the same call continues it
later. The results are the same with and without `progress`, and it costs no
measurable time.

## Support and loans in a study

A study takes the [`[[support]]` and `[loan]`](configuration.md#support-and-loans)
tables of the configuration. The investment is the same in every run, and so are the
support and the loan; the savings differ. The runs CSV and the summary then have:

| Column | Meaning |
|---|---|
| `financed_npv` | Net present value with support and loan |
| `financed_payback_year` | Payback with them, with its own `payback_probability` |
| `financed_irr` | Yearly return on the owner's own money |
| `lowest_cash_balance` | Lowest running total of the owner's money at day one or a year end |

`irr`, the yearly return without them, is always there. Both returns are fractions:
0.08 is 8 % a year. A run in which no single
return fits has none, and without own money on day one there is no `financed_irr`, and `count` in the summary says how many runs have one: the
statistics cover those only. `provenance["financing"]` holds what is the same in every
run: `own_money`, `support_total`, `loan_payment_per_year` and `debt_at_end`, the
debt that is left at the end of the study and repaid then.

Support must be paid within the years of the study (`years_per_run`), which can differ
from `projection_years`.

## Fix the seed

Set `seed` and keep it with the results. Without it, each study draws fresh
randomness and the numbers move between runs, which makes a figure impossible to
reproduce. The seed is recorded in the provenance JSON.

Each run draws from its own stream, spawned from the seed with NumPy's
`SeedSequence`. Studies under different seeds, even adjacent ones such as 42
and 43, share no trajectory, so they can be compared or pooled as independent
samples. The results do not depend on `n_procs`.

## Continue an interrupted study

A long study can stop before it ends, for example when the computer restarts.
`breos montecarlo` writes its outputs at the end, so an interrupted study leaves
none. Name a restart file to save the runs during the study:

```bash
breos montecarlo --config study.toml --output mc_20y.csv --restart-file mc_20y.breos
```

If the study is interrupted, give the same command again. It simulates the
missing runs in full. Of each saved run it simulates only the last project years,
and takes the other years from the file. `battery_replacement_min_remaining_years`
sets how many run again, rounded up and at least one: 3 by default. With a `seed`, the runs, their yearly table and the summary are
the same as those of a study that was never interrupted. An interruption loses at most 8 runs
for each worker process.

| What changed since the file was made | What happens |
|---|---|
| `--n-procs`, `--collect-yearly`, `--plots`, `--json` and the output paths | The study continues. |
| The machine, or the version of Python, NumPy, pandas, SciPy, pvlib, Numba, llvmlite or pymoo | The study continues with a warning, because the last digits can differ. |
| Another setting, the execution backend that ran (`"auto"` can choose another one), the content of the weather, load or battery temperature file, or the BREOS version | The study stops before the first run and names the first difference. |

To start a new study, use another file name. The number of runs and the seed are
settings too, so a saved study does not take more runs. Without a `seed`, the
saved runs keep what they drew, and the missing ones draw afresh.

The file is an SQLite database, of about 20 kB for each run of 30 years. It holds
the settings, file paths included. Use a file in one study at a time. A study with
`battery_replacement_decision = "economic"` or a `[vehicle]` table cannot be
saved, and stops before the first run.

In Python, `restart_file` is an argument of
{py:func}`~breos.montecarlo.run_montecarlo`.

## Extend a study to a longer horizon

To see the same study over more years, raise `--years` (or `years_per_run`),
name a new file in `--restart-file` and the first file in `--extend-from`:

```bash
breos montecarlo --config study.toml --years 30 --output mc_30y.csv --restart-file mc_30y.breos --extend-from mc_20y.breos
```

Each run keeps the weather years and load scales of its first 20 years and draws
only the new ones. With a `seed`, the result is the same, to the last digit, as
that of a new study over the longer horizon. From 20 to 30 years, each run
simulates 13 years instead of 30: the last 3 old years and the 10 new ones. The
old ones can change, because the last one closes the battery's open cycles and a
replacement in them can depend on the end of the project.
`battery_replacement_min_remaining_years` sets how many they are. All years are priced again.

The file of `--extend-from` is only read. A run that is not in it, because that
study was interrupted, is simulated in full. The new file of `--restart-file`
holds the new study: the same command given again continues an interrupted
extension, and the new file can be extended in turn. The options in the first row
of the table above can change, and so can the battery's end-of-life rule, as
below. Every other setting and input must be the same as in the first study.

## Change the battery's end-of-life rule

The same options start a study with another end-of-life rule from the saved runs,
over the same number of years or more. These settings of the config file make up
the rule, and any of them can change: `battery_eol_percentage`, `battery_lifetime_years`, `battery_enable_replacement`,
`battery_allow_terminal_replacement`, `battery_replacement_min_remaining_years`
and `battery_skipped_replacement_action`.
The file of `--extend-from` is only read, and `--restart-file` names a new one:

```bash
breos montecarlo --config study.toml --output mc_rule.csv --restart-file mc_rule.breos --extend-from mc_20y.breos
```

Each run keeps its draws. It simulates again from the first year in which its
battery reaches the old or the new `battery_eol_percentage`. If that is
later than its restart for a longer horizon, or if the battery reaches neither,
the run restarts as for a longer horizon. With a `seed`, the
result is the same, to the last digit, as that of a new study with the new rule.

## Extend or change a study in Python

The two files are arguments of
{py:func}`~breos.montecarlo.run_montecarlo`, for a longer horizon and for another
end-of-life rule. With `settings` those of the 20-year study:

```python
from dataclasses import replace

longer = replace(settings, years_per_run=30)
result = run_montecarlo(config, longer, restart_file="mc_30y.breos", extend_from="mc_20y.breos")
```

With a restart file, `provenance["restart"]`, also in the provenance file and the
`--json` output, counts the runs that started from each file: `from_restart_file`
from `restart_file` and `from_earlier_study` from `extend_from`.

## The optional Numba backend

Monte Carlo repeats the daily dispatch loop millions of times, which is where
the time goes. The `fast` extra installs Numba for an optional dispatch kernel:

```bash
pip install "breos[fast]"
```

With the extra installed, the default `execution_backend = "auto"` uses the
kernel; without it, Monte Carlo uses the Python path. To choose by name:

```toml
[montecarlo]
execution_backend = "numba"
```

The kernel is the production BREOS dispatch and its energy ledger, compiled
from the same functions the Python path runs rather than from a copy. The daily
scan of the native rainflow count is also compiled; it repeats the Python
counter's arithmetic in the same order, and tests require the same cycles, bit
for bit. Degradation, resistance growth, and replacement stay in Python, so the
backend accelerates part of the model rather than all of it. It has no public
API of its own: select it with `execution_backend`, as a config key, with
`--execution-backend`, or with `MonteCarloSettings(execution_backend=...)`.

BREOS works fully without Numba. The Python path remains the numerical
reference that the backend is checked against, and the results do not depend
on which one ran, except for
[strings with module shading](../how-to/sky-model-and-horizon.md#numba-and-module-shading).
The same compiled
dispatch backend is also available to `breos.App` and multi-objective
optimization through their `execution_backend` option.

## Sweep designs over one weather file

Before its first trajectory, a study reads the weather file, resamples it, and
computes each weather year's PV production and battery temperature. That setup
does not depend on the number of runs, so with the Numba backend it is often
most of a small study's time. A sweep over designs repeats it for every design.

From Python, build the setup once with `build_year_cache` and pass it to each
study as `year_cache`:

```python
from breos.montecarlo import MonteCarloSettings, build_year_cache, run_montecarlo

config = {  # an App config, as in the TOML above
    "location": "porto",
    "n_modules": 10,
    "annual_consumption_kwh": 4000,
    "cost_preset": "residential_pt",
}
settings = MonteCarloSettings(
    weather_file="weather/porto_historical_2005_2024_openmeteo.csv", n_runs=100, seed=42
)
cache = build_year_cache(config, settings)
results = {
    kwh: run_montecarlo({**config, "battery_kwh": kwh}, settings, year_cache=cache)
    for kwh in (2.5, 5.0, 7.5, 10.0)
}
```

The results are the same, bit for bit, as studies run without the cache. The
cache has two layers:

- The weather layer is reused only for the same weather file (its absolute
  path, its contents and those of its `.metadata.json` sidecar), year window,
  `target_year`, resolution, location, `irradiance_resampling`, and
  solar-position method. A study with other weather inputs raises
  `ValueError`.
- The PV layer is reused when the config differs only in keys that do not
  reach PV production or battery temperature: battery sizing and dispatch,
  inverter, degradation, cost, tariff, emissions, and demand settings
  (`breos.montecarlo.YEAR_CACHE_INDEPENDENT_KEYS`). Any other change, such as
  `n_modules`, `tilt`, `battery_temperature`, `battery_indoor_model`, the
  execution backend, or new contents in a `battery_temperature` CSV, rebuilds the PV layer from the
  cached weather and replaces the old one. Run designs grouped by PV
  configuration to get the most reuse.

A study may replace the PV layer, so do not share one cache between threads
running studies at the same time.

## Limits

Monte Carlo rejects `[period]`, `degradation_engine = "blast"`,
`horizon_profile` and the experimental `daily_persistence` smart charging,
each with a `ValueError` before any trajectory runs. `[tariff]`,
`[reference_tariff]`, `[smart_charging]` with the other modes, and
`[terminal_value]` work as in App.

## Related pages

- [How-to guides](../how-to/index.md) for the single-run scenario keys, and the
  {doc}`Monte Carlo case example <../gallery/uncertainty/plot_13_montecarlo>`.
- [Interpreting results](interpreting-results.md) for what each metric means.
- [Optimization](optimization.md) for searching designs rather than sampling
  uncertainty.
- [Monte Carlo API](../api/montecarlo.md) for the Python signatures.

# Interpreting results

`App.result()` returns a plain Python dict, JSON-serializable, with no
pandas or numpy types. The same dict is written by the CLI's `--output`
flag. For the step-by-step flows of the first year, use
[`App.timeseries()`](../api/app.md).

## Reading the run summary

`breos run` prints a summary in the terminal. Each line comes from one key of
the result; the tables below define them.

| Summary line | Result key | Meaning |
|---|---|---|
| PV delivered (AC) | `usable_ac_system_production_kwh` | Year 1 PV output after the inverter that reached the house or the grid, directly or through the battery |
| House load | `consumption_kwh` | Year 1 household demand |
| Self-consumed PV | `self_consumption_kwh`, `self_consumption_pct` | PV used in the house, directly or through the battery; the percentage is of the usable AC production (`usable_ac_system_production_kwh`) |
| Grid import | `grid_import_kwh`, `grid_independence_pct` | Energy bought, including any grid energy that charges the battery; grid independence is `1 − grid import / demand at the home meter`, so grid charging lowers it. Without a vehicle the demand is the house load; with one it also counts the vehicle's charging at home, less what the vehicle returned to the house |
| Grid export | `grid_export_kwh` | Energy sold |
| Health at the end | `degradation.final_soh_pct`, `degradation.replacement_events` | Battery state of health after the last year, and the years a battery was replaced |
| Investment | `total_investment` | Total CAPEX |
| Net present value | `npv_savings` | Discounted savings against the same household without the system, over the horizon |
| Discounted payback | `payback_year` | First year from which the cumulative discounted savings stay at zero or above |
| Yearly return | `irr` | Yearly return of the investment, without support and loan |
| Own money on day one, NPV with support/loan, Return on own money | `own_money`, `financed_npv`, `financed_irr` | Only with [`[[support]]` or `[loan]`](#support-and-loans) |
| LCOE | `lcoe_per_kwh` | Lifetime cost of the system per kWh it produces |

Money is in the currency named in the economics line (`provenance.currency`).

## Top-level keys

| Key | Description |
|---|---|
| `result_schema_version` | Format number of the result's names (see [Currency and result format](#currency-and-result-format)) |
| `n_modules` | Number of PV modules used in the simulation |
| `pv_kwp` | System DC nameplate capacity (kWp) |
| `battery_kwh` | Battery capacity (kWh) |
| `usable_ac_system_production_kwh` | PV-origin AC delivered to load or export in year 1 |
| `pv_dc_generation_kwh` | PV DC generated before dispatch |
| `direct_pv_ac_load_kwh` | Direct PV AC delivered to load |
| `pv_origin_battery_ac_load_kwh` | PV-origin AC delivered from storage to load |
| `curtailment_dc_kwh` | PV DC that could not serve load, charge storage, or export |
| `consumption_kwh` | Year 1 house load, excluding vehicle charging and driving |
| `self_consumption_kwh` | Direct PV AC plus PV-origin stationary/vehicle AC delivered to the house |
| `grid_import_kwh` | Year 1 energy bought from the grid |
| `grid_export_kwh` | Year 1 energy sold to the grid |
| `grid_independence_pct` | Year 1 grid independence: `1 − grid import / demand at the home meter` (house load, plus vehicle charging at home, less vehicle energy returned to the house) |
| `self_consumption_pct` | Year 1 self-consumption ratio |
| `global_horizontal_kwh_m2` | Year 1 global horizontal irradiation (PVsyst's GlobHor) |
| `global_incident_kwh_m2` | Year 1 global irradiation in the plane of the arrays, before near shading and incidence-angle losses, weighted by array STC power (PVsyst's GlobInc) |
| `performance_ratio_pct` | Year 1 performance ratio: `usable_ac_system_production_kwh` over `global_incident_kwh_m2` / 1 kWh/m² × `pv_kwp` (IEC 61724-1) |
| `load_peak_kw`, `grid_import_peak_kw`, `grid_export_peak_kw` and others | Year 1 peak power; see [Peak power](#peak-power) |
| `total_investment` | Total CAPEX |
| `payback_year` | Sustained discounted payback within the simulated period, as a whole year: the year from which cumulative NPV savings are zero or above and stay so to the horizon (`None` if not reached) |
| `npv_savings` | Cumulative NPV savings over the projection horizon |
| `vehicle` | Present with `[vehicle]`: the three households, trips, pack wear and comparisons; see [Vehicle results](#vehicle-results) |
| `npv_savings_household_adjusted`, `household_adjusted_comparable` | With a vehicle: R2/R0 NPV including vehicle wear and away/unserved cost differences, and its comparison flag |
| `vehicle_benefit_npv`, `vehicle_benefit_comparable` | With a vehicle and R1: R2/R1 benefit and its comparison flag; null when R1 is omitted |
| `terminal_health_credit` | Optional nominal credit at the end of year T; null when disabled or on a partial period |
| `terminal_health_credit_npv` | Present value of that credit |
| `npv_savings_terminal_adjusted` | Unadjusted NPV plus credit present value, before rounding |
| `irr`, `minimum_grant`, `minimum_grant_share` | Yearly return, and the smallest grant that pays the system off; see [Support and loans](#support-and-loans) |
| `lcoe_per_kwh` | Levelized cost of electricity from system CAPEX, O&M, simulated replacements, and discounted PV production |
| `monthly` | Year 1 monthly energy balance rows |
| `financial` | Yearly financial projection rows (year 0 = investment) |
| `yearly` | Per-year breakdown of production, load, imports, exports |
| `pv_loss_waterfall` | Year 1 PV loss waterfall from the irradiance reference through the static PVWatts losses, with inverter and dispatch blocks beside it (see [PV loss waterfall](#pv-loss-waterfall)) |
| `electrical` | How energy was modelled and the result of the string topology check (see [Electrical check](#electrical-check)) |
| `degradation` | Battery degradation engine, model, initial and final state of health and replacement events. With `battery_initial_soh` below 1 also `battery_history`: the past of the [used battery](configuration.md#a-used-battery), with the `years` and `full_cycles` it implies. With `battery_replacement_soh` below 1 also `battery_replacement`: the health and past of the used replacement |
| `smart_charging` | Present with [smart charging](configuration.md#smart-charging): grid charging, delivery by origin and stored energy by origin |
| `tariff_by_year`, `reference_tariff_by_year` | Present with [`[[tariff_option]]`](configuration.md#take-the-cheapest-tariff-each-year): the cheapest offer of each project year for the home with the system and for the home without it. The second is `None` with a `[reference_tariff]` |
| `pv_arrays` | Present with `pv_arrays` (see [Multi-array systems](#multi-array-systems)) |
| `period` | Present on a [period run](#period-runs) |
| `provenance` | BREOS version, currency, normalized resolved config, ledger schema version, weather/location metadata, resolution, timezone, and start date; `input_repairs` holds the reports passed as `App(..., input_repairs=...)`, and is present only then (see [Repairing measured data](inputs.md#repairing-measured-data)) |

## Year-1 money keys

These keys give the first project year's money components at year-1 prices:
the prices of the first project year, before escalation and discounting. They
are in the run's currency and rounded to 0.01. Without a `[tariff]` they use
the flat `costs` prices; with one, each step's energy is priced at that
step's tariff price. Flat and tariff runs report the same five keys. With a
[`[reference_tariff]`](configuration.md#no-system-reference-tariff), the two
no-system keys use the reference's prices instead. With
[`[[tariff_option]]`](configuration.md#take-the-cheapest-tariff-each-year), each
home's keys use the offer that it takes in the first year.

| Key | Description |
|---|---|
| `grid_import_cost_year1_prices` | Cost of the year-1 grid import, `grid_import_kwh` less any `netted_at_meter_kwh` (see [Grid export results](#grid-export-results)) |
| `grid_export_revenue_year1_prices` | Revenue from the year-1 grid export, `grid_export_kwh` less any `netted_at_meter_kwh` |
| `fixed_charge_year1_prices` | The fixed charge for the simulated duration of year 1: the daily charge times the simulated hours / 24 |
| `grid_charge_cost_year1_prices` | Present only with smart charging (`smart_charging.mode = "fixed_target"`, `"daily_persistence"` or `"discharge_only"`): the part of `grid_import_cost_year1_prices` bought to charge the battery. Always 0 with `discharge_only`, which never charges from the grid |
| `no_system_import_cost_year1_prices` | Import cost without a system: house demand alone, or R0's actual house and vehicle purchases with `[vehicle]`. The fixed charge is separate |
| `no_system_fixed_charge_year1_prices` | The fixed charge of the household without a system for year 1: `fixed_charge_year1_prices`, or the reference tariff's fixed charge for the same days when a `[reference_tariff]` is set. With `[[tariff_option]]`, that of the offer this household takes |

With an [annual network credit](configuration.md#annual-network-credit),
each household that has one also reports its eligible network charges, the
cap basis, and its credit:

| Key | Description |
|---|---|
| `network_charge_year1_prices` | The system household's eligible network charges for year 1: its grid import at the network prices, plus the network fixed amount |
| `network_credit_year1_prices` | The system household's credit for year 1: the annual amount, capped at `network_charge_year1_prices` |
| `no_system_network_charge_year1_prices` | Eligible network charges without a system, on house demand or R0's actual purchases with `[vehicle]` |
| `no_system_network_credit_year1_prices` | The credit of the household without a system, capped at `no_system_network_charge_year1_prices` |

The eligible network charges are part of the import cost and the fixed
charge, not an addition to them. Each credit lowers its household's bill.

`grid_charge_cost_year1_prices` is already included in
`grid_import_cost_year1_prices`, so do not add the two. It is the same value
as `smart_charging.yearly[0].grid_charge_cost_year1_prices`.

Without a `[reference_tariff]` or `[[tariff_option]]`, the same fixed charge
applies with or without the system, so `no_system_fixed_charge_year1_prices` equals
`fixed_charge_year1_prices`. The projection's no-system annual cost is the
no-system import cost plus the no-system fixed charge, so the year-1
no-system bill is
`no_system_import_cost_year1_prices + no_system_fixed_charge_year1_prices`,
less `no_system_network_credit_year1_prices` when the household has a credit.

Year 1 is not escalated, so these values match the `cost_import`,
`revenue_export` and `cost_fixed_charge` of the year-1 `financial` row, and
the two no-system keys match its `no_system_cost_import` and
`no_system_cost_fixed_charge`; the later rows escalate. `breos sweep` copies every top-level scalar key into its
CSV, so the sweep CSV carries these columns too.

## Peak power

These keys describe the first project year (a `[period]` run: its window).
Import and export are net at the meter.

| Key | Description |
|---|---|
| `load_peak_kw` | Highest house load, without a vehicle's charging |
| `load_factor` | Mean house load divided by its peak |
| `grid_import_peak_kw`, `grid_import_peak_time` | Highest import and the start of the first step that reaches it; the time is `None` without import |
| `grid_import_load_factor` | Mean import divided by its peak, so the use made of the connection; `None` without import |
| `grid_export_peak_kw`, `grid_export_peak_time` | The same for the export |
| `grid_ramp_peak_kw` | Largest change of the exchange with the grid from one step to the next |
| `hours_at_import_limit` | With site limits: hours in which the import reaches its limit |
| `hours_export_curtailed` | With site limits: hours in which the export limit cuts PV |

Each value is the mean power of a simulation step. An hourly run averages short
peaks away, so its peaks are too low for the choice of a grid connection or a
fuse; a 15-minute run with measured load is closer. A standard load profile is
the average of many households and has no peaks of a single one.

{py:func}`breos.plotting.plot_load_duration` draws the load and the exchange
with the grid, each sorted from high to low:

```python
from breos.plotting import plot_load_duration

plot_load_duration(app.timeseries(), "plots")
```

## Site connection results

A run with site limits records the kVA and resolved W in
`provenance.site_connection`. `site_load_unserved_kwh` counts requested house
energy the system could not supply. It remains in the demand denominator and
lowers grid independence. `site_pv_dc_curtailed_kwh` is the part of DC
curtailment caused by the site's export limit. `site_baseline_grid_import_kwh`
is the house import the same connection could deliver without the system.

## Grid export results

`grid_import_kwh` and `grid_export_kwh` are gross flows. When the stationary
battery exports (`smart_charging.export_periods`) or the vehicle exports in
`"v2g"`, `grid_export_kwh` is the sum of `pv_export_kwh`, `battery_export_kwh`
and `vehicle_export_kwh`. The result reports these beside it, at the top
level and in the monthly and annual rows.

If import and export occur in the same step, the ledger column
`Netted_At_Meter` records their offset for billing. The bill uses only the
remaining direction. Each export source receives its proportional share of
the billed export. Avoided emissions use the same net import and export. A
result whose year 1 has such an offset reports it as
`netted_at_meter_kwh`, and annual rows report `netted_at_meter_kwh` when
present.

Each annual row of a battery-export run has a `battery_export` block with
`pv_origin_kwh`, `grid_origin_kwh` and `revenue_year1_prices`. It adds
`unattributed_kwh` when part of the export has no tracked origin, such as a
fresh battery's opening charge, so the origins sum to `battery_export_kwh`.

`breos run` shows the PV, battery and vehicle shares beside the grid export
line. In {py:func}`breos.plotting.plot_monthly_balance`,
{py:func}`breos.plotting.plot_monthly_comparison` and
{py:func}`breos.plotting.yearly_graphs`, the battery and vehicle export is a
series of its own, labelled with its sources, and the PV series is then
labelled "Grid Export, direct PV". These plots show the gross flows, before
meter netting.

## Vehicle results

With `[vehicle]`, `vehicle` contains separate results for R0, R1 and R2.
R0 has no PV or stationary storage and charges the vehicle uncontrolled.
R1 has the configured system and the reference vehicle mode. For V2G, R1 defaults to V2H.
R2 has the configured system and study vehicle mode. R1 is absent with
`reference_mode = "none"`. All households serve the same scheduled trips
but can leave different amounts unserved. See
[Vehicle-to-home](configuration.md#vehicle-to-home) for the configuration
and model assumptions.

| Path within `vehicle` | Contents |
|---|---|
| `mode`, `reference_mode`, `currency` | Study mode, reference mode and run currency |
| `households.R0`, `.R1`, `.R2` | Each household's mode, yearly rows, projection totals and pack valuation |
| `households.R2.yearly` | Home charging and discharge, driving served/unserved, away purchases, departure misses, health and swaps for each project year |
| `households.R2.totals` | Summed energy, missed-departure and replacement counts, replaced capacity, and avoided emissions when configured |
| `households.R2.final_soh_fraction`, `.retired` | Final pack health as a fraction and retirement state |
| `households.R2.replacement_history` | End-of-life events, actions, dates, booking times and individual replacement invoices |
| `households.R2.replacement_outlays_npv` | Discounted replacement invoices P₂ |
| `households.R2.terminal_pack_credit_npv` | Discounted remaining pack value H₂ |
| `households.R2.home_bill_npv`, `.export_revenue_npv` | Home purchases including fixed charges and credits; export income is separate |
| `households.R2.away_purchases_npv`, `.unserved_driving_cost_npv` | Away purchases and optional outside-charging penalty |
| `households.R2.operating_cost_npv` | Home bill minus exports, plus away purchases and unserved-driving penalty |
| `household_adjusted_npv` | R2/R0 comparison, with NPV, wear, cost differences and `comparable` |
| `vehicle_benefit` | R2/R1 comparison, with NPV, operating savings, charger premium, wear, `study_mode`, `reference_mode` and `comparable`; null without R1 |

For V2G, R2 also reports `export_kwh`, PV, home-grid, away and unattributed
origin shares, and `vehicle_export_revenue_year1_prices`. These origin shares
come from proportional mixing in the pack. They describe the simulation's
energy account. The timeseries grid-origin column includes the away share,
while the household result reports home-grid and away shares separately.
`households.R2.vehicle_export_revenue_npv` is the discounted value of vehicle
export alone. `grid_export_kwh` includes both PV and vehicle export, with
`pv_export_kwh` and `vehicle_export_kwh` beside it in the main result and
its monthly and annual rows.

Energy reductions are kWh and `onboard_energy_end_wh` is Wh. Health is a
fraction. Money uses
the run's currency. Detailed vehicle amounts retain full precision;
top-level headline NPVs follow the usual two-decimal convention. Partial
`[period]` runs report energy and year-1-price costs, without lifetime NPVs
or terminal pack credits.

Home AC energy is `pv_ac_charge_kwh`, `grid_ac_charge_kwh` and
`ac_to_load_kwh`. Origin fields distinguish PV and grid energy delivered to
the house. `drive_served_kwh` is gross withdrawal from the pack, not wheel
energy. `drive_unserved_kwh` is requested driving the pack could not supply.
`departure_shortfall_kwh` and `departures_short` report missed home targets.
An away charge can make a trip possible without curing its departure miss.
`away_purchased_kwh` is energy bought away, before away-charging losses.
Under a site import limit, each household's yearly records and totals also
give `site_load_unserved_kwh`: the house demand the limit left unserved,
which its bill does not pay for.

### The two vehicle comparisons

`npv_savings` remains the system NPV. Its no-system home bill includes R0's
actual vehicle charging, on the reference tariff when supplied. It counts
the installed charger premium in system CAPEX, including `v2g_cost` in V2G
mode. It excludes vehicle pack
invoices, credits, away purchases and unserved-driving penalties.

Household-adjusted NPV starts from that system NPV, subtracts R2 minus R0
away and unserved-driving costs, and subtracts their vehicle wear W₂₋₀.
It answers whether the configured household system helps against R0 after
vehicle costs are included.

Vehicle benefit compares R2 with R1 on the same PV/storage system. It takes R1
minus R2 operating costs, subtracts the installed charger premium once,
and subtracts W₂₋₁. It separates the vehicle control change from the benefit
of having PV or a stationary battery. For V2H against V1G it measures V2H;
for V1G against uncontrolled it measures smart charging. With V2G against
V2H it includes only the V2G equipment premium and reports discounted vehicle
export revenue and wear per kWh exported. `study_mode` and
`reference_mode` name that comparison. A negative benefit means the study
mode costs more under the stated inputs. The system's existing terminal-value
sensitivity remains separate.

Wear is replacement-aware:

```text
W₂₋₁ = P₂ − P₁ + H₁ − H₂
```

P is the sum of invoices, escalated and discounted at each actual swap
instant. H is a terminal pack-only credit. Its health fraction is
`clip((final health − eol_percentage) / (1 − eol_percentage), 0, 1)`;
the pack price is escalated and discounted from the project end. Each
credit is clipped before differences are formed. A threshold of 1 gives
zero credit. Installation charges in a swap invoice
do not enter H. Retired packs earn no credit. W can be negative. The
`replacement_outlays_difference_npv` beside `wear_npv` reports the outlays-only
difference P₂ − P₁. No extra throughput wear charge is added.

### Comparability and emissions

`comparable = false` means R2 leaves more gross driving unserved on any
absence than its comparator, by more than 1e-9 kWh, and
`outside_charging_price` is unset. Totals over the horizon cannot offset a
worse trip with a better one. Resolved continuous away intervals define the
absences, including continuations across project years; partial boundary
absences compare the driving inside the project. The comparison is still
reported, with a `reason` naming the first failing departure and project year,
but its savings include reduced transport service.
A stated outside price, including explicit zero, makes that difference
priced and the comparison comparable. It restores no driving energy.
Departure misses alone do not change this flag. Without R1, the vehicle benefit
and its top-level flag are null.

Away purchases enter household money and grid emissions but never
`grid_import_kwh` at home. Avoided emissions compare R2 with R0 including
both households' away purchases. PV-origin energy used for driving is
reported separately; it is not house self-consumption. PV-origin vehicle
AC delivered to the house does join house self-consumption. Home imports
include vehicle charging, so grid independence divides them by the demand
at the home meter: the house load, plus the vehicle's charging at home
(from PV and from the grid), less the vehicle's energy returned to the
house, which the house load already holds. Energy charged away from home
and returned to the house raises it; read it alongside the vehicle energy
and driving totals.

`provenance.vehicle` is null without a vehicle. With one it records the
configuration, resolved schedule hash, rounding policy and household modes.
`App.revalue` keeps all households for repricing. A tariff-period change that
alters stationary or vehicle dispatch triggers simulation again.

### Monte Carlo vehicle columns

Each trajectory shares its weather, house-load scale and persistent PV factor
across R0/R1/R2. Load scaling affects the house only. The `runs` table keeps
`npv_savings` and adds these columns:

| Column or family | Meaning |
|---|---|
| `npv_savings_household_adjusted`, `household_adjusted_comparable` | R2/R0 comparison and flag |
| `vehicle_benefit_npv`, `vehicle_benefit_comparable` | R2/R1 comparison and flag |
| `vehicle_wear_r2_r0_npv`, `vehicle_wear_r2_r1_npv` | Replacement-aware wear W |
| `vehicle_replacement_outlays_difference_r2_r0_npv`, `vehicle_replacement_outlays_difference_r2_r1_npv` | Outlays-only differences |
| `vehicle_household_adjusted_…` | Away and unserved cost differences |
| `vehicle_benefit_…` | Operating/home-bill/export/away/unserved savings and charger premium |
| `vehicle_benefit_vehicle_export_revenue_npv`, `vehicle_benefit_wear_npv_per_kwh_exported` | V2G only: vehicle export revenue NPV and R2 − R1 wear NPV per exported kWh, as App reports them. The ratio needs a V2H reference and is computed per trajectory; NaN where it is undefined (no export, or no comparison) |
| `vehicle_r0_…`, `vehicle_r1_…`, `vehicle_r2_…` | Household energy totals, misses, swaps, health, retirement, home imports/exports, P/H, operating costs and emissions |

For example, `vehicle_r2_departures_short`, `vehicle_r2_drive_unserved_kwh`,
`vehicle_r2_away_purchased_kwh` and `vehicle_r2_replacements` describe service
and purchases for the study vehicle over the whole trajectory. Finite new
columns get the usual summary statistics and quantiles. Boolean means are
fractions comparable or retired. Without R1 its family is absent and V2H
comparison values are NaN/null; all-missing columns have no summary.
Without a vehicle these new columns are absent.

## Battery-specific keys

Present only with a battery that can dispatch (`battery_kwh > 0`, and more
than 1 Wh):

| Key | Description |
|---|---|
| `battery_soh_end_pct` | State of health at the end of the projection horizon |
| `battery_replacements` | Total number of replacements over the projection |
| `inverter_replacements` | Inverters replaced over the projection, without those replaced with their battery or priced at 0; see [Inverter replacement](configuration.md#inverter-replacement) |
| `battery_replacement_cost_t0_prices` | Total replacement cost at t = 0 prices, neither inflated nor discounted |
| `battery_replacement_cost_npv` | The same replacements inflated to and discounted from each swap instant, as `npv_savings` counts them |
| `battery_end_of_life_events` | Every end-of-life crossing over the projection, in order; see [End-of-life events](#end-of-life-events) |
| `battery_first_end_of_life_years` | Time of the first crossing, in years from commissioning; None without one |
| `battery_first_end_of_life_action` | What was done at the first crossing: `"replaced"`, `"kept"` or `"retired"`; None without one |
| `battery_first_end_of_life_reason` | Why, as in `battery_end_of_life_events`; None without one |
| `battery_first_end_of_life_trigger` | The limit it reached: `"capacity"`, `"age"` or `"both"`; None without one |
| `battery_first_end_of_life_soh_pct` | State of health at the first crossing; None without one |
| `battery_degradation_history` | The battery's state at the end of each project year, with the year's use and stress; see [Degradation history](#degradation-history) |
| `battery_replacement_decision` | Only with `battery_replacement_decision = "economic"`: the objective, the threshold rule's replacements and NPV, every simulated branch (`replacements`, then `"keep"`, `"retire"` or None for the threshold run, and `npv`), the branch `chosen` and the `extra_projections` run. With `battery_replacement_delay_to`, also the `healths` tried and, for each branch, `replaced_at_health`. See [Deciding replacement on economics](configuration.md#deciding-replacement-on-economics) |

With `battery_allow_terminal_replacement = false`, a pack that reaches end of
life in the final degradation period of the horizon is not replaced. The
replacement count and costs then leave out that one swap, and
`battery_soh_end_pct` can end below the end-of-life threshold. With
`battery_replacement_min_remaining_years` above 0, every swap that would leave
the new pack less than that many project years is left out in the same way,
and the old pack ages below the threshold until the end of the project. See
[Battery replacement at the end of the horizon](configuration.md#battery-replacement-at-the-end-of-the-horizon).

### End-of-life events

A crossing is a degradation period that closes with the installed pack at or
below `battery_eol_percentage`, or at its `battery_lifetime_years`. Each entry of `battery_end_of_life_events`
records one:

| Field | Description |
|---|---|
| `year` | Project year of the crossing, from 1 |
| `time_years` | Years from commissioning to the end of the closing step: the instant a replacement is booked at, equal to the `financial` row's `replacement_time_years` |
| `date` | Calendar date of the closing step; every project year replays the simulated calendar, moved forward by its year |
| `action` | `"replaced"`: a new pack was installed. `"kept"`: no pack was bought and the old one stays in service below its threshold. `"retired"`: no pack was bought and the old one was switched off; the project finishes PV-only (`battery_skipped_replacement_action = "retire"`, or a kept pack whose state of health reached 0). `"deferred"`: the replacement waits for a lower health (`battery_replacement_delay_to`) and follows as its own event |
| `reason` | `"end_of_life"` for a replacement. For a skipped one, `"replacement_disabled"` (`battery_enable_replacement = false`), `"min_remaining_years"` (less than `battery_replacement_min_remaining_years` was left) or `"terminal_period"` (the final period with `battery_allow_terminal_replacement = false`). `"zero_health"` for a kept pack retired when its state of health reached 0. `"economic"` when `battery_replacement_decision = "economic"` found keeping or retiring the pack, or waiting, worth more than a new one |
| `soh_pct` | State of health at the crossing, the value compared with the threshold |
| `trigger` | The limit the pack reached: `"capacity"` (`battery_eol_percentage`), `"age"` (`battery_lifetime_years`) or `"both"` in the same period. `reason` stays `"end_of_life"` for every replacement |
| `decision` | Only with `battery_replacement_decision = "economic"`, on each crossing it decided: `chosen` (`"replace"`, `"keep"`, `"retire"` or, with `battery_replacement_delay_to`, `"defer"`), the crossing's number among the decided ones, and `npv`, the NPV of each alternative. Replacing is valued at its best continuation, with later crossings decided the same way |

A replaced pack's successor can cross again, so a long horizon can list
several replacements. A pack that is kept or retired crosses once: it stays below its
threshold, and no later period records it again. A kept pack whose state of
health reaches 0 has no capacity left: it is retired at the close of that
period, as with `battery_skipped_replacement_action = "retire"`, and the
retirement is a second entry, with `"action": "retired"` and `"reason":
"zero_health"`. A skipped replacement, or that retirement, is therefore
always the last entry. For example, with 20 project years and
`battery_replacement_min_remaining_years = 3.0`, a pack that reaches end of
life at 19.3 years shows as `{"year": 20, "time_years": 19.3, "action":
"kept", "reason": "min_remaining_years", ...}`: the replacement was skipped
and the old battery was retained. With
`battery_skipped_replacement_action = "retire"` the same entry has `"action":
"retired"`: the old battery was switched off at 19.3 years.

Monte Carlo reports the first crossing of each trajectory as
`first_end_of_life_years`, `first_end_of_life_action`,
`first_end_of_life_reason`, `first_end_of_life_trigger` and
`first_end_of_life_soh_pct`; the projected
optimizer reports it as `Projected_First_End_Of_Life_Years`,
`Projected_First_End_Of_Life_Action`, `Projected_First_End_Of_Life_Reason`,
`Projected_First_End_Of_Life_Trigger` and `Projected_First_End_Of_Life_SOH_%`. Without a crossing the times and
health are NaN and the text fields None.

### Degradation history

`battery_degradation_history` has one entry per project year. A
[`[period]`](configuration.md#simulate-part-of-a-year) run has one entry, labelled
year 1, that covers the window. The state of health, capacities,
`cumulative_fec` and loss split belong to the pack installed at the end of
the year, so they restart after a replacement. The year's own figures cover
every pack that served in it.

| Field | Description |
|---|---|
| `year` | Project year, from 1 |
| `in_service` | True while the pack is in service at the end of the year; false from the year it is retired in (`battery_skipped_replacement_action = "retire"`, or a kept pack at zero health) |
| `soh_pct` | State of health at the end of the year, as `yearly[].soh_pct`: rounded to 2 decimals, then, with BLAST, to 1. `battery_soh_end_pct` and an end-of-life event's `soh_pct` round once, so with BLAST they can differ from it by 0.1 |
| `capacity_kwh` | `battery_kwh` times the state of health |
| `usable_capacity_kwh` | `capacity_kwh` times the SOC window, `battery_max_soc - battery_min_soc` |
| `replacements` | Replacements in the year |
| `charge_throughput_kwh` | Energy stored in the cells in the year, after charging losses |
| `discharge_throughput_kwh` | Energy drawn from the cells in the year, before inverter losses |
| `fec` | Full equivalent cycles in the year, over every pack, as the degradation model counts them (below) |
| `cumulative_fec` | Full equivalent cycles of the installed pack since it was new, so with the past of a [used battery](configuration.md#a-used-battery) |
| `mean_soc_pct` | Mean state of charge over the steps the pack served in the year, as a share of the pack's aged capacity; the SOC the ageing model sees. None for a year the pack never served |
| `mean_cell_temperature_c` | Mean cell temperature over the steps the pack served in the year, the temperature the ageing model sees. None for a year the pack never served |
| `cycle_loss_pct` | State of health the installed pack has lost to cycling since it was new, in percentage points. Native engine only; None with BLAST |
| `calendar_loss_pct` | The same for calendar ageing. Native engine only; None with BLAST |
| `resistance_growth_pct` | Growth of the installed pack's internal resistance, in percent. Only with `enable_resistance_fade` (native engine); None otherwise |
| `round_trip_efficiency` | Cell round-trip efficiency at that resistance, as the dispatch applies it. Only with `enable_resistance_fade`; None otherwise |

A field is None when the degradation model does not supply it, never 0. The
BLAST models report a state of health but no split into cycle and calendar
loss, and only the native engine has a resistance model. For the native
engine `cycle_loss_pct + calendar_loss_pct` is the state of health lost
since the pack was new, to rounding. The year rows behind the history
also carry `Battery_Cell_Temperature_Mean_C` and `Battery_In_Service_Hours`,
both None without a battery. In a year that starts with the pack retired,
`Battery_In_Service_Hours` is 0 and `Battery_Cell_Temperature_Mean_C` is
None.

A retired pack is switched off but stays installed. Its entries keep the
state of health, capacities, `cumulative_fec` and loss split it had when it
was retired, with `in_service` false. It stores and delivers nothing, so the
throughput and `fec` are 0. The means cover the steps the pack served
through the step that retired it, so a later year has none. That step counts
with a state of charge of 0, since its stored energy leaves with the pack at
its end, and with its cell temperature as dispatched.

The cycle counts are the model's own. The native engine counts rainflow
cycles of the state of charge, which is a share of the aged capacity, so a
full cycle of a worn pack counts as one. BLAST scales each cycle by the
capacity left, so it counts cycles of the new pack's capacity, and the same
use gives fewer cycles as the pack ages.

## Support and loans

Two values are in every run with a project lifetime:

| Field | Description |
|---|---|
| `irr` | Yearly return of the investment, 0.08 for 8 %, without support and loan. It is the discount rate at which `npv_savings` would be zero. Negative when the savings do not add up to the investment. None when no single rate exists, for example when the system saves nothing |
| `minimum_grant`, `minimum_grant_share` | The smallest grant on day one that brings `npv_savings` to zero, and its share of `total_investment`, both rounded up. 0 when the system pays off without one. Above a share of 1, no grant is enough |

With [`[[support]]` or `[loan]`](configuration.md#support-and-loans), the owner's
own money is reported too. `npv_savings` and the other fields do not change.

| Field | Description |
|---|---|
| `financed_npv` | NPV with support and loan |
| `financed_payback_year` | First year from which the discounted balance stays at zero or above. 0 when the owner is never behind, None when it is not reached |
| `financed_irr` | Yearly return on the owner's own money. None when the owner pays nothing on day one, or when no single rate exists |
| `own_money` | What the owner pays on day one |
| `support_total` | All support, not discounted |
| `loan_payment_per_year` | Yearly payment of the loan, interest included |
| `lowest_cash_balance` | The lowest running total at day one or a year end, not discounted. It can be lower within a year |

A loan cheaper than the return of the system raises `financed_irr`, a dearer one
lowers it. A return can look too high when early gains come before a large late
cost, such as a battery replacement; compare the NPV then. These values leave
out the vehicle's adjusted costs and the battery's residual value.

## Estimated battery residual value

The optional [`[terminal_value]`](configuration.md#estimated-battery-residual-value)
estimate adds three fields beside the unchanged `npv_savings`, the NPV
excluding residual value. The configuration page gives the formula, its
assumption and what is valued.

`terminal_health_credit` is nominal year-T money, priced with the resolved
replacement-pack price at t = 0, inflated and reduced by replacement
learning to exactly t = T. `terminal_health_credit_npv` discounts it from T.
`npv_savings_terminal_adjusted`, the NPV including the estimated residual
value, adds that present value to the unrounded NPV excluding it; each money field is then rounded to two decimals, so the
reported scalars can differ by a cent from adding rounded values.
`financial`, paybacks and LCOE exclude the residual value.

Disabled App runs and partial `[period]` runs report all three fields as
null and carry no `provenance.terminal_value`. Enabled PV-only runs report
a zero residual value and equal NPVs with and without it. Enabled lifetime
runs record basis, formula version, unrounded final SOH fraction, physical
threshold, credited fraction, full replacement price at t = 0 and T,
inflation, learning, discount rate, horizon, booking time and replacement
policy in `provenance.terminal_value`.

Monte Carlo's `runs` frame has the three fields per trajectory; its
`summary` reports their existing mean, spread, percentile, range and count
statistics. Its `provenance.terminal_value.trajectories` records the inputs
for each numbered run. Disabled values are NaN with no statistics or
terminal-value provenance. Projected optimization ignores the table and
ranks on the NPV excluding residual value.

## Emissions keys

Present only when `emissions_country` is set:

| Key | Description |
|---|---|
| `co2_avoided_self_consumption_year1_kg` | Year 1 behind-the-meter benefit |
| `co2_avoided_export_year1_kg` | Year 1 exported-generation benefit |
| `co2_avoided_total_year1_kg` | Sum of the two year 1 pathways |
| `co2_avoided_self_consumption_lifetime_kg` | Lifetime behind-the-meter benefit |
| `co2_avoided_export_lifetime_kg` | Lifetime exported-generation benefit |
| `co2_avoided_total_lifetime_kg` | Sum of the two lifetime pathways |

Self-consumption uses the preset's avoided-grid factor. Grid purchases
for inverter night draw reduce avoided emissions, including at sites
without a connection limit. Export uses
`export_emissions_factor_gco2_kwh` when configured; otherwise it explicitly
falls back to the same avoided-grid factor. Curtailed energy, conversion and
storage losses, initial SOC, and PV energy remaining stored at the reporting
boundary receive no credit.

## Multi-array systems

When `pv_arrays` is set, the result also contains a `pv_arrays` list with
each array's resolved configuration: `modules`, `module`, `tilt`, `azimuth`,
and `tracking`, plus the resolved tracker geometry for a tracking array.

## Electrical check

`electrical` is in every result:

| Key | Meaning |
|---|---|
| `fidelity` | How energy was modelled. `"aggregate"`: the array's DC output feeds one AC rating, whatever the string topology. `"string"`: each MPPT input's voltage range, current and power limits, the inverter's power limit and its start-up voltage applied (see [String-level energy](configuration.md#string-level-energy)) |
| `status` | `"not_evaluated"` without a [string topology](configuration.md#string-topology-checks); otherwise `"fail"` on any error, `"incomplete"` on missing data, `"warning"` on any warning, else `"pass"` |
| `findings` | One record per finding, in a stable order |
| `solver` | Runtime single-diode recovery counts: `recovered_steps`, the number of distinct timesteps recovered anywhere in PV preparation; `by_stage`, those counts within each solve stage. A timestep recovered in several stages counts once overall. With no recoveries: `{"recovered_steps": 0, "by_stage": {}}` |
| `dc_wiring` | Present with [DC cables](configuration.md#dc-cables): `conductor_temp_c`, the temperature the cable resistances are taken at; `conductor_temp_stated`, false when the 50 °C default was assumed; and one record per string with its `string` position, loop `resistance_ohm` and `stc_loss_pct`, the share of its STC power its cable dissipates at the STC maximum power current |

Both electrical fidelities check single-diode operating points. A lit point
with finite inputs counts as a solver failure if its result is missing or
physically invalid. BREOS retries that point with Brent's bracketing method.
A successful retry is recorded as a recovery. Valid primary values are kept.

If the retry also fails, BREOS raises `ValueError`. Non-finite diode inputs
raise a separate `ValueError` without a retry. Both errors name the stage,
step, known equipment indices and diode parameters. Darkness, bypass
conduction and an inverter with no feasible operating point do not count
as solver failures.
Photocurrent below one billionth of the module's reference is treated as exactly dark.

Counts stay with the prepared PV inputs. Cached runs and revaluation retain
the same diagnostics. Projection years do not multiply the counts.

Stage names identify module, string and cable MPPs (`module_mpp`,
`string_mpp`, `cable_mpp`), short-circuit currents (`substring_isc`,
`string_isc`, `input_isc`),
part and half-chain voltages (`part_voltage`, `half_voltage`,
`half_reverse_voltage`), string and
input limit solves (`string_current_limit`, `string_voltage_limit`,
`input_current_limit`, `input_voltage_limit`), and string, group and parallel
IV evaluations (`string_voc`, `string_current`, `string_reverse_current`, `group_voc`, `group_current`,
`parallel_voc`, `parallel_current`, `input_voc`, `input_open_circuit`).

Each finding has `code`, `severity` and `message`; `value` and `limit` in
`unit`; `limit_field`, the datasheet value the limit came from; and the
location fields `inverter`, `mppt`, `string` and `array`. `string` is the
position of the `pv_strings` entry. `field` names the datasheet value a
`missing` finding needs. A field that does not apply is `null`. Severities:

| Severity | Meaning |
|---|---|
| `error` | A hard limit is broken (voltage, short-circuit current, string count, maximum generator power) or the wiring is inconsistent. The design is not buildable as declared |
| `warning` | An operating or yield limit is exceeded. The equipment is safe, but it loses energy or may not restart on the hottest days |
| `missing` | A datasheet value the check needs is unknown, so that check did not run |

The codes, their severities and units are fixed, and
{py:data}`breos.electrical.FINDING_CODES` holds the same table. A later release
may add codes.

| Code | Severity | Unit | `limit_field` | Located by |
|---|---|---|---|---|
| `no_inverters` | error | | | |
| `no_strings` | error | | | |
| `unknown_array` | error | | | inverter, mppt, string, array |
| `unknown_inverter` | error | | | inverter, mppt, string, array |
| `unknown_mppt` | error | | | inverter, mppt, string, array |
| `unconnected_modules` | error | count | | array |
| `array_overcommitted` | error | count | `modules` | array |
| `cold_voc_above_limit` | error | V | `max_dc_voltage_v` or `Max_System_Voltage`; one finding per ceiling exceeded | inverter, mppt, string, array |
| `hot_voc_below_startup` | warning | V | `startup_voltage_v` | inverter, mppt, string, array |
| `hot_vmp_below_mppt_min` | warning | V | `min_mppt_voltage_v` | inverter, mppt, string, array |
| `vmp_above_mppt_max` | warning | V | `max_mppt_voltage_v` | inverter, mppt, string, array |
| `parallel_strings_mismatch` | error | | | inverter, mppt |
| `too_many_strings` | error | count | `max_strings` | inverter, mppt |
| `isc_above_mppt_limit` | error | A | `max_short_circuit_current_a` | inverter, mppt |
| `imp_above_mppt_limit` | warning | A | `max_input_current_a` | inverter, mppt |
| `isc_above_string_limit` | error | A | `max_string_short_circuit_current_a` of the input | inverter, mppt, string, array |
| `imp_above_string_limit` | warning | A | `max_string_input_current_a` of the input | inverter, mppt, string, array |
| `mppt_dc_power_above_max` | error | W | `max_dc_power_w` of the input | inverter, mppt |
| `isc_above_inverter_limit` | error | A | `max_short_circuit_current_a` of the inverter | inverter |
| `dc_power_above_max` | error | W | `max_dc_power_w` | inverter |
| `dc_power_above_recommended` | warning | W | `recommended_dc_power_w` | inverter |
| `dc_ac_ratio_outside_range` | warning | ratio | | inverter |
| `missing_value` | missing | | | the owner of `field`: inverter, inverter and mppt, or array |

A design with `status = "fail"` is still simulated, so its numbers can explain
why it loses against a buildable one. They do not describe a system that can be
built.

## PV loss waterfall

`pv_loss_waterfall` reports the year 1 PV production chain in kWh. Its
ordered `stages` cover only the linear PV-model chain: horizontal reference,
transposition, front-side incidence-angle modifier, optional bifacial rear
gain, cell temperature, and static PVWatts losses, then `initial_age` when an
array with [`age_years`](../api/pv.md#an-array-already-in-service) loses
energy to it, then
`dc_wiring` with
[DC cables](configuration.md#dc-cables), and `parallel_mismatch` and
`mppt_limits` with [string-level energy](configuration.md#string-level-energy).
`parallel_mismatch` appears only when an input holds more than one string
curve: two or more module-shaded strings, strings from more than one array, or
strings of one array with different DC cables. Its loss is about 0 where those
curves happen to match.
`pv_loss_waterfall.parallel_mismatch` then lists each such input
with its strings and loss; otherwise it is `null`. Year 1 has no degradation
from the projection (see [Module aging](../api/pv.md#module-aging)), only the
`initial_age` stage when an array with `age_years` loses energy to it, so the
last stage equals `energy_balance.pv_dc.generation_kwh`. Dispatch
is a branching flow and is therefore reported under `energy_balance`, not
forced into a misleading linear stage.

The `bifacial` block identifies the resolved model and per-array module factor
and geometry. It reports rear gain in effective-DC-equivalent kWh and as a
percentage of front effective irradiance. The same block is retained under
`provenance.pv_model.bifacial` so serialized results carry the assumptions that
produced the gain. `provenance.pv_model.solar_position` records the
`solar_position` method asked for (`requested`), the method it resolved to on
the run's weather (`resolved`; `"auto"` resolves to `"weather"` or
`"interval-start"`) and the offset after each label at which the sun was
evaluated (`offset_minutes`); see
[Solar position](configuration.md#solar-position).

The `pvwatts` block contains fixed-loss percentages and attributed kWh. The
`inverter` block reports AC rating plus separate direct-PV and
battery-discharge conversion losses. With several inverters, each row
reports AC output, past its own cable, and conversion loss after any site
export limit. An inverter with `charges_battery = false` has
`"charges_battery": false` in its row, and under a site export limit the
battery's charge stays on the other inverters' rows. The row's
`site_curtailment_kwh` is DC withheld by a site limit, separate from physical
`clipping_kwh`. Add shared cable loss to the sum of the individual conversion
losses to recover the site total, subject to rounding. A hybrid inverter's
cable carries battery exports as well as discharge to the house.

With an [efficiency curve](configuration.md#inverter-efficiency-curve) it adds
`efficiency_curve`: the `row_position` the curve was read at, its `voltage_v`
and the `voltage_basis`. That is `"fixed"`, or `"operating"` when
string-level energy reads each step's operating voltage; then
`operating_voltage_v` is that voltage's mean, weighted by the DC, and
`row_position` and `voltage_v` are the row of the steps without PV. With a
stated `night_consumption_w` it adds `night_consumption`: its `power_w`, the
year's `energy_kwh` and the `hours` it drew. With an [AC cable](configuration.md#ac-cable) it adds `ac_cable`:
`conductor_resistance_ohm`, `conductor_temp_c`, `conductor_temp_stated`,
`loss_kwh` (part of `conversion_loss_kwh`) and `loss_pct_at_nameplate`. With
temperature derating it adds `temperature_derating`: the `ambient` source
(`"weather"` or `"stated"`), the year's `min_output_fraction` and its
`derated_hours`. `energy_balance.pv_dc` reconciles PV
routing; `energy_balance.ac_delivery` reconciles delivered/exported AC; and
`energy_balance.battery_stored_energy` reconciles beginning/end energy,
charge, discharge, standby, capacity-window, and replacement boundary flows.

With an AC-coupled battery (`battery_coupling = "ac"`) the `inverter` block
is the PV inverter's alone: its `conversion_loss_kwh` is the direct-PV loss
and `battery_discharge_conversion_loss_kwh` is 0. A `battery_inverter` block
reports the battery inverter: `ac_capacity_kw`, `efficiency_pct`,
`charge_conversion_loss_kwh` (PV and grid charge), `discharge_conversion_loss_kwh`
and their sum, `conversion_loss_kwh`. `energy_balance.ac_delivery` adds
`pv_to_battery_kwh`, the PV inverter's AC sent to the battery, which is not
part of `usable_system_production_kwh`; that energy reaches the load as
`pv_origin_battery_to_load_kwh`.

Use {py:func}`breos.plotting.plot_pv_loss_waterfall` to draw the block as an
energy-flow diagram: a band whose width is the remaining energy runs from the
horizontal irradiance reference to the PV DC output and on to the usable AC
energy, with each loss or gain as a strip on the same scale. The static
PVWatts losses get a row each. After the PV DC output come curtailment,
`inverter.direct_pv_conversion_loss_kwh`, PV supplied to idle inverters when
identifiable, and a remainder. With battery flow this is labelled "Battery
losses and stored energy" and drawn in grey: the data does not separate
PV-origin battery losses from PV energy still stored at the period end.
Without battery flow the remainder uses a general energy-balance label. A bar under
the diagram splits the usable AC energy into direct use, use through the
battery or vehicle, direct PV export, and PV-origin export through the battery
(`ac_delivery.pv_origin_battery_export_kwh`) or the vehicle
(`ac_delivery.pv_origin_vehicle_export_kwh`). Grid-origin storage export is not
PV energy and is not part of the diagram. With an AC-coupled battery the inverter row is the
PV inverter's whole conversion loss. With a vehicle, PV charging it is a use,
not a loss: the bar adds `pv_to_vehicle_kwh` less
`pv_origin_vehicle_to_load_kwh` and `pv_origin_vehicle_export_kwh`, the PV
energy the vehicle returned to the home or exported, and the last band is the usable AC energy and vehicle charging. If
returns exceed charging, the net energy carried into the period joins the
band as an incoming flow and the final band equals usable AC energy. Pass `yearly=result["yearly"]` to add the PV DC
output and usable AC energy over the project years, and `replacement_years`
to mark battery replacements on it. The diagram itself always shows year 1,
or the simulated window of a `[period]` run.

### PV stages per step

`timeseries_pv_stages = true` adds the waterfall's inputs and stages to
[`App.timeseries()`](../api/app.md), one column each, on the same steps as
`PV_DC`. It is off by default because it adds about 30 columns; `result()`
does not change.

| Columns | Unit | Meaning |
| --- | --- | --- |
| `GHI`, `DNI`, `DHI` | W/m² | The weather the PV model read, after restamping, resampling and any `irradiance_decomposition`. |
| `Air_Temperature`, `Wind_Speed` | °C, m/s | The same weather's air temperature and wind speed. |
| `POA_Beam`, `POA_Sky_Diffuse`, `POA_Ground_Diffuse`, `POA_Global` | W/m² | Plane-of-array irradiance before near shading; the three parts add up to `POA_Global`. |
| `POA_Global_Shaded` | W/m² | Plane-of-array irradiance after near shading. |
| `POA_Effective` | W/m² | After near shading, the incidence-angle modifier and the bifacial rear side. |
| `Cell_Temperature` | °C | The cell temperature the module model used. |
| `PV_DC_Stage_Horizontal` … `PV_DC_Stage_Static_Losses` | W | The DC power after each step of the waterfall. |
| `PV_DC_Loss_PVWatts_<Component>` | W | Each static PVWatts loss, for example `PV_DC_Loss_PVWatts_Soiling`. |
| `PV_DC_Loss_Initial_Age` | W | The loss from the arrays' initial age; only when an array with `age_years` loses energy to it. |
| `PV_DC_Loss_Shading_Mismatch`, `PV_DC_Loss_String_Wiring`, `PV_DC_Loss_Parallel_Mismatch`, `PV_DC_Loss_MPPT_Limit` | W | The electrical losses after the static ones. A loss the run does not model is zero. |

With several arrays, the irradiance and cell temperature columns are means
weighted by each array's STC power. The weather is the first array's; all
arrays share it.

The DC stages are, in order, `PV_DC_Stage_Horizontal`, `_POA`
(transposition), `_Shaded` (near shading), `_Effective` (incidence-angle
modifier), `_Rear` (bifacial rear gain), `_Module` (cell temperature and the
module's efficiency at low irradiance) and `_Static_Losses`. Each one is mean
power over the step, as `PV_DC` is. `PV_DC_Stage_Module` minus the PVWatts
losses is `PV_DC_Stage_Static_Losses`, and that minus the initial age loss
and the four electrical losses is `PV_DC`. Summed over the year, each stage is its waterfall stage's
energy. Without near shading, `PV_DC_Stage_Shaded` equals
`PV_DC_Stage_POA`. Near shading comes from a shading table, from tracker rows
that do not backtrack, or from a `dual_axis_layout`. Year 1 has no ageing from the projection, so the
only ageing column is `PV_DC_Loss_Initial_Age`.

## Economic conventions

The projection is in nominal terms: `inflation_rate`, the escalators and
`discount_rate` are nominal annual rates. `result()["provenance"]["economics"]`
records the rates a run used, each escalator after inheriting from
`inflation_rate`, and the implied real discount rate,
`(1 + discount_rate) / (1 + inflation_rate) − 1`. To run a real study, give
real rates and zero inflation; the arithmetic is the same, and BREOS records
the rates rather than the intent.

Timing:

- The initial investment is at year 0.
- Energy, the fixed charge and O&M are at year-1 prices, escalated
  `(1 + rate)^(n − 1)` in year `n` and booked at the end of the year, so
  discounted by `(1 + discount_rate)^n`. When an escalator equals the
  discount rate, one year of discounting still remains.
- A battery replacement is priced at today's (t = 0) storage cost, inflated
  to the instant of the swap and discounted from that instant, not from a
  year boundary. The simulation reports only when a pack was swapped and its
  capacity; the economics prices it, the same way for the App,
  Monte Carlo and the optimizer.
- The daily fixed charge is billed on the simulated duration: 365 days for a
  common year, 366 for a leap year.

## Monthly and yearly breakdowns

### `monthly`

A list of dicts, one per month of year 1 (12 rows; a period run has one per
civil month of its window). From the quickstart run:

```python
{
    "month": "Jan",
    "pv_dc_generation_kwh": 572.25,
    "direct_pv_ac_load_kwh": 157.52,
    "pv_origin_battery_ac_load_kwh": 99.62,
    "usable_ac_system_production_kwh": 538.94,
    "curtailment_dc_kwh": 0.0,
    "consumption_kwh": 407.38,
    "self_consumption_kwh": 257.15,
    "grid_import_kwh": 146.36,
    "grid_export_kwh": 281.8,
    "grid_independence_pct": 64.07,
    # and the month's irradiance keys, described below
}
```

Each row also carries the month's `global_horizontal_kwh_m2`,
`global_incident_kwh_m2` and `performance_ratio_pct`, defined as the year-1
keys of the same names. With the existing `pv_dc_generation_kwh` (PVsyst's
E_Array) and `usable_ac_system_production_kwh` they make PVsyst's monthly
balance table. The performance ratio counts PV that reaches the house through
a battery at its delivered AC, so a battery's round-trip losses lower it, and
it counts curtailed PV as lost. `performance_ratio_pct` is `None` in a month
without irradiance in the plane.

### `yearly`

A list of one dict per simulation year (length `projection_years`). Each
row contains the same energy fields as `monthly` aggregated to a year, plus
`soh_pct` when a battery is present. The irradiance keys are year 1's only.

### `financial`

A list of dicts with one row per year (year 0 is the investment row). From a
saved run of the quickstart system; your own values depend on the weather and
the prices:

```python
{"year": 0, "balance": -7602.13, "reference": 0.0}
{"year": 1, "balance": -6967.43, "reference": 0.0, "cost_with_system": 7965.7,
 "cost_without_system": 998.28, "no_system_cost_import": 861.2,
 "no_system_cost_fixed_charge": 167.02, "cost_import": 206.87,
 "revenue_export": 99.41, "cost_operation": 100.0, "cost_fixed_charge": 167.02,
 "cost_replacement": 0.0, "replacement_time_years": None,
 "cost_inverter_replacement": 0.0}
# ...
```

`balance` is the cumulative NPV savings, `cost_without_system` minus
`cost_with_system`. `cost_with_system` and `cost_without_system` are the
cumulative discounted costs with and without the system; `cost_with_system`
includes the investment. `replacement_time_years` is the project time, in
years, of a battery replacement in that year, or `None`. From year 1,
`no_system_cost_import` and
`no_system_cost_fixed_charge` give that year's no-system cost by component,
escalated and not discounted, beside the system's `cost_import`,
`revenue_export`, `cost_operation`, `cost_fixed_charge`,
`cost_replacement` (the battery) and `cost_inverter_replacement`, paid at the
end of that year. With a [tax on export income](configuration.md#tax-on-export-income)
they also have `export_tax`. With a
[no-system reference tariff](configuration.md#no-system-reference-tariff),
they are at the reference's prices and escalation. With an
[annual network credit](configuration.md#annual-network-credit), the rows of
a household with a credit also carry `network_charge` and `network_credit`,
or `no_system_network_charge` and `no_system_network_credit`, escalated and
not discounted; each credit is already in that household's cost.
`payback_year` is the sustained discounted
payback within the simulated period: the year from which `balance ≥ 0` holds
to the end of the horizon. The series starts at year 0, so a system that
recovers its investment during year 1 reports 1. If a battery replacement
turns `balance` negative again, payback is the later recovery, and a
`balance` that is negative in the last year means no payback.
`economics.find_payback_year_interpolated` gives the same crossing as a fractional
year, interpolated linearly between the annual points; it is an estimate
from year-end values, not an exact date.

## Period runs

A run with a [`[period]`](configuration.md#simulate-part-of-a-year) window
simulates that window once, with no projection years. Its result keeps the
full-year keys, with these differences:

- The energy keys (`usable_ac_system_production_kwh`, `grid_import_kwh`,
  `self_consumption_kwh` and the rest), the [year-1 money
  keys](#year-1-money-keys), the year-1 CO2 keys and the PV loss waterfall
  cover the window. The waterfall's `basis` is `"period"`. The fixed charge
  is billed on the window's civil days.
- `yearly` has one row, labelled with the window's `period_start` and
  `period_end` (exclusive). `monthly` groups the window by the location's
  civil months, so a window inside June has one `"Jun"` row. A full-year
  run groups by the weather's clock instead, so where that clock is not the
  civil one, a window's month can differ from the full-year run's by the
  hour at the month edge.
- The lifetime economics are `None`: `npv_savings`, `payback_year`,
  the three residual-value fields,
  `lcoe_per_kwh`, `financial`, `battery_replacement_cost_t0_prices`,
  `battery_replacement_cost_npv`, `inverter_replacements`,
  `inverter_replacement_cost_t0_prices` and the lifetime CO2 keys. A window has no
  project lifetime to escalate, discount or pay back over. `total_investment`
  is still reported.
- `battery_soh_end_pct` is the state of health at the end of the window,
  including the rainflow cycles still open at its end, which the last day
  of any run counts.
- A top-level `period` block, also recorded as `provenance.period`, describes
  the window:

```python
{
    "start": "2025-06-01",
    "end": "2025-06-08",
    "end_exclusive": True,
    "timezone": "Europe/Lisbon",
    "days": 7,
    "start_time": "2025-06-01T00:00:00+01:00",
    "end_time": "2025-06-08T00:00:00+01:00",
    "projection_years_used": 1,
    "simulated_hours": 168.0,
    "lifetime_economics": "skipped",
    "lifetime_economics_reason": "A period shorter than a year runs once, ...",
    "skipped_fields": [
        "payback_year",
        "npv_savings",
        "terminal_health_credit",
        "terminal_health_credit_npv",
        "npv_savings_terminal_adjusted",
        "lcoe_per_kwh",
        "irr",
        "minimum_grant",
        "minimum_grant_share",
        "financial",
    ],
}
```

`skipped_fields` lists the keys of this result that are `None` for that
reason; the example is a PV-only run without emissions.

## Currency and result format

Money keys carry no currency. Every money value in a result is in the run's
currency, which `provenance.currency` records: the `currency` key, else the
tariff's `currency` when the run has a `[tariff]` or `[[tariff_option]]` table, otherwise `EUR`, the
currency of the built-in cost defaults (see
[Currency](configuration.md#currency)). BREOS does not convert currencies.
The CSVs BREOS writes (sweep, Monte Carlo, cost projection) have a `currency`
column. Summary and plot labels read the recorded currency.

`result_schema_version` is the result's format number, independent of the
ledger schema. The format changes, to the next integer, only when a field is
renamed or removed, a change that breaks existing readers. Added fields do
not change it: the
[changelog](https://github.com/Str4vinci/breos/blob/develop/CHANGELOG.md)
of each release lists them, and `breos_version` in App, Monte Carlo and optimizer
provenance identifies the release that wrote a result. BREOS 0.7.0 to 0.10 write format `"1"`, the first
released format. BREOS 0.11.0 writes format `"2"`, which removes the fields
listed under "Removed" in its changelog and renames none. Results from versions
before 0.7.0 carry no format number;
the [migration table](#migrating-from-breos-062) maps their names.

## Provenance records

Besides the [top-level keys](#top-level-keys), results record the following,
by feature:

- **Economics.** `provenance.economics` holds the rates a projection used
  ([Economic conventions](#economic-conventions)) in App, Monte Carlo and
  optimizer provenance. The year rows of Monte Carlo trajectories and
  optimizer tables carry `Replaced_Capacity_kWh` and the year-1-price money
  columns. The cost projection and Monte Carlo trajectories carry the export
  CO2 columns, `CO2_Avoided_Export_kg` and `CO2_Avoided_Export_Cumulative_kg`.
- **Revaluation.** Results of
  [`App.revalue`](../api/app.md#revalue-a-finished-run) carry
  `provenance.revaluation`.
- **Optimizer.** The optimizer's provenance carries `constraints` and
  `run_settings`; the Pareto rows of a search with `[emissions]` carry the
  `Projected_CO2_*` columns.
- **Inverter.** `inverter_ac_rating_kw` is in the `resolved_config` of App
  and Monte Carlo results.
- **Period runs.** A run over part of a year carries the
  [`period` keys](#period-runs).
- **Load year.** Monte Carlo's `provenance.load_profile` records
  `calendar_year`, the `target_year` the load was built for.
- **Custom schedules.** App and Monte Carlo results that set an inline
  [custom schedule](../api/tariffs.md#custom-app-schedules) carry
  `tariff.custom_schedule` in `resolved_config`. A schedule with calendar-month
  [seasons](../api/tariffs.md#month-seasons) records `seasons` in
  `resolved_config.tariff.custom_schedule` and, as the month partition, in
  `provenance.tariff`. With month seasons, `import_prices` and
  `export_prices` in the resolved config and in `provenance.tariff` may map
  each season to its period prices instead of each period to a price.
- **Smart charging.** `provenance.smart_charging` records `overlap_policy`
  in App, Monte Carlo and optimizer results, including the default `reject`;
  `hold_target` permits overlapping periods in `fixed_target` and
  `daily_persistence` and keeps the grid target as the discharge floor. A
  [`discharge_only`](configuration.md#discharge-only) run records its
  discharge periods, an empty `charge_periods`, and `None` for
  `target_usable_fraction`, `grid_charge_efficiency` and
  `grid_import_limit_w`; the App's top-level `smart_charging` block reports
  it as it reports the other modes. An App run with the experimental
  [daily-persistence smart charging](configuration.md#daily-persistence-experimental)
  records `experimental`, `decision_boundary`, `controller_version`,
  `planner_version`, `forecast_horizon_days`, `target_levels`, `soc_states`,
  `wear_cost_per_kwh`, `forecast_policy`, `warm_start_policy`,
  `planner_terminal_policy`, and the `initial_stored_energy` and
  `final_stored_energy` by origin. Under
  `decision_boundary = "charge_window_start"` the planner version is `"2"`,
  and the controller version is `"2"` with persistence or weather. A
  perfect forecast records controller version `"3"` for either boundary. With
  `target_interval = "hour"` the planner version is `"4"`, `soc_states` is left
  out, and `past_days` and `past_day_weight` say which past days the plan uses.
- **Battery replacement at the end of the horizon.**
  `battery_allow_terminal_replacement` and
  `battery_replacement_min_remaining_years` are in the `resolved_config` of
  App and Monte Carlo results, and the provenance of a projected design and
  of an optimizer search carries `battery_replacement_treatment`, with its
  `allow_terminal_replacement` policy, a `terminal_period` description, its
  `replacement_min_remaining_years` and a `minimum_service` description. An
  enabled `[terminal_value]` records both in its `replacement_policy`.
  See
  [battery replacement at the end of the horizon](configuration.md#battery-replacement-at-the-end-of-the-horizon).
- **No-system costs.** Results carry `no_system_fixed_charge_year1_prices`
  (see [Year-1 money keys](#year-1-money-keys)), `no_system_cost_import` and
  `no_system_cost_fixed_charge` in the `financial` rows, the
  `Cost_No_Sys_Import` and `Cost_No_Sys_Fixed_Charge` cost-projection columns,
  the `Baseline_Fixed_Charge` year-row column of Monte Carlo and optimizer
  tables, and `reference_tariff` in the `resolved_config` of App and Monte
  Carlo results. Results with a
  [no-system reference tariff](configuration.md#no-system-reference-tariff)
  also carry `provenance.reference_tariff`.
- **Annual network credit (0.7.1).** A household with an
  [annual network credit](configuration.md#annual-network-credit) carries
  its year-1 keys (see [Year-1 money keys](#year-1-money-keys)), its
  `financial` row fields, the `Network_Charge` and `Network_Credit`, or
  `Baseline_Network_Charge` and `Baseline_Network_Credit`, year-row columns,
  and the `Cost_Network_Charge` and `Cost_Network_Credit`, or
  `Cost_No_Sys_Network_Charge` and `Cost_No_Sys_Network_Credit`,
  cost-projection columns. `provenance.tariff.annual_network_credit` and
  `provenance.reference_tariff.annual_network_credit` record the table.
  Without the table none of these are present.
- **Estimated battery residual value.** The three residual-value fields,
  `terminal_value` in the resolved config and the optional
  `provenance.terminal_value` are described [above](#estimated-battery-residual-value).
- **Irradiance resampling.** App `provenance.weather` and Monte Carlo
  `settings` and `runtime_weather.metadata` record `irradiance_resampling`
  (requested) and `irradiance_resampling_resolved`, with per-component
  fallback and zero-support counts, the count of quarter-hours whose DNI was
  capped (`irradiance_resampling_capped_counts`) and the observational
  `irradiance_closure` residuals, and under `"quadrature"` the
  `irradiance_quadrature` record. `irradiance_resampling` is in
  `resolved_config` and in the optimizer's `simulation` config, and
  optimizer provenance carries `simulation`, `weather` and, for a real
  weather sequence, `weather_by_year`. See
  [hourly weather at 15-minute resolution](configuration.md#hourly-weather-at-15-minute-resolution).

## Migrating from BREOS 0.6.2

BREOS 0.7.0 removes the old names below without compatibility aliases; a
removed config key raises an error that names its replacement. Results of
BREOS 0.6.2 carry no `result_schema_version`; 0.7.0 results carry format
`"1"` (see [Currency and result format](#currency-and-result-format)).

### Result fields

| 0.6.2 field | 0.7.0 field or action |
|---|---|
| `total_investment_eur`, `npv_savings_eur`, `lcoe_eur_kwh`, `battery_replacement_cost_eur` (App result and sweep CSV) | `total_investment`, `npv_savings`, `lcoe_per_kwh`, `battery_replacement_cost_t0_prices` |
| Monte Carlo `npv_savings_eur`, `lcoe_eur_kwh`, `total_replacement_cost_eur`, `payback_year_exact` (runs, summary and CSV) | `npv_savings`, `lcoe_per_kwh`, `total_replacement_cost_t0_prices`, `payback_year_interpolated` |
| Optimizer `NPV_Eur`, `Objective_NPV_Eur`, `Projected_NPV_Eur`, `Projected_Initial_Cost_Eur`, `Projected_Replacement_Cost_Eur`, `Projected_LCOE_Eur_kWh` | `NPV`, `Objective_NPV`, `Projected_NPV`, `Projected_Initial_Cost`, `Projected_Replacement_Cost_T0_Prices`, `Projected_LCOE_per_kWh` |
| Optimizer `Projected_Breakeven_Year`, `Projected_Breakeven_Year_Exact` | `Projected_Payback_Year`, `Projected_Payback_Year_Interpolated` |
| Optimizer `SteadyState_*` columns and `Objective_ZEB_Ratio` | Remove; the steady-state basis is gone and ZEB is not an objective |
| `evaluate_projected_design(...).yearly` `PV_DC_kWh`, `PV_DC_Curtailed_kWh` | `PV_DC_Generation_kWh`, `Curtailment_DC_kWh` |
| `breos list cost-presets --json` `*_eur_kwh` | `*_per_kwh`, with a `currency` field |
| `co2_avoided_year1_kg` | Remove; read the existing `co2_avoided_total_year1_kg` field |
| `co2_avoided_total_kg` | Remove; read the existing `co2_avoided_total_lifetime_kg` field |
| Top-level `pv_production_kwh` | Remove; read the existing `usable_ac_system_production_kwh` field, which reports a different quantity |
| `monthly[].pv_kwh`, `yearly[].pv_kwh` | Remove; read each row's existing `usable_ac_system_production_kwh`, which reports a different quantity |
| `Legacy_PV_Production_kWh` in Monte Carlo trajectory and yearly tables and optimizer year tables | Remove; read the existing `PV_Production_kWh`, which already means usable AC production |
| Monte Carlo `mean_pv_production_kwh` | Remove; read the existing `mean_usable_ac_system_production_kwh` |
| `monthly[].import_kwh`, `yearly[].import_kwh` | Corresponding `grid_import_kwh` row field; values are unchanged |
| `monthly[].export_kwh`, `yearly[].export_kwh` | Corresponding `grid_export_kwh` row field; values are unchanged |
| `pv_loss_waterfall.stages` entry `year_1_degradation` | Remove; year 1 has no PV degradation from the projection. An array with `age_years` (0.9.0) adds an `initial_age` stage |
| `preserve_irradiance_energy` in App `provenance.weather` and Monte Carlo `settings` and weather metadata | `irradiance_resampling` (requested) and `irradiance_resampling_resolved` |
| `provenance.resolved_config.dc_coupled` | Remove the read |
| `BatteryModelProfile.operating_defaults`, discovery JSON `operating_defaults`, and serialized `model_profile.operating_defaults` | Remove the read. Profiles did not define any defaults; this field was always empty. |

The removed legacy PV fields and `usable_ac_system_production_kwh` report
different quantities. The old value counted PV DC sent into storage before
storage losses, along with direct and exported AC. The existing usable-AC
field counts direct AC delivered to load, PV-origin battery AC delivered to
load, and exported AC. This is also the retained definition of annual
`PV_Production_kWh`. The timestep ledger still carries its `PV_Production`
field, and dispatch values do not change. The ledger schema in provenance is
now `"3.0"`.

`provenance.resolved_config` stores `calendar_model` and `load_profile` in
their canonical spelling, for example `"demandlib_h0"` for `"DemandLib_H0"`.
Other keys keep the spelling you configured.

### Configuration keys and CLI flags

| 0.6.2 key or flag | 0.7.0 replacement or action |
|---|---|
| App `dc_coupled`, `breos run --dc-coupled`, optimizer `battery.dc_coupled` | Remove. 0.7.0 always uses its DC-coupled/hybrid dispatch; from 0.8.0 `battery_coupling` selects the topology. |
| `load_profile = "1"` or `"default"` | `"demandlib_h0"` |
| `load_profile = "4"`, `"5"`, `"6"` | `"eredes_btn_a"`, `"eredes_btn_b"`, `"eredes_btn_c"` |
| `load_profile = "7"`, `"8"` | `"bdew_h0"`, `"ree_2.0td"` |
| `load_profile = "h0"` | `"demandlib_h0"` (bundled) or `"bdew_h0"` (the BDEW publication) |
| `load_profile = "crest"` | `"custom"` with `load_profile_file` for a CREST export; `"crest"` loaded the demandlib H0 profile |
| `load_profile = "bdew_h0"` without `rlp_directory` | `bdew_h0` now reads the BDEW publication file you supply; use `"demandlib_h0"` for the bundled profile |
| `[montecarlo] preserve_irradiance_energy`, `breos montecarlo --preserve-irradiance-energy` | Top-level `irradiance_resampling`, `--irradiance-resampling`; see [Hourly weather at 15-minute resolution](configuration.md#hourly-weather-at-15-minute-resolution) |
| Optimizer `constraints.budget_eur` | `constraints.budget` |
| Optimizer `optimization.objective_basis` | Remove; `"projected"` is the only basis, and 0.9.0 refuses the key |
| Optimizer `pv.params` `T_Pmax`, `T_Voc`, `T_Isc` | `T_Pmax_pct`, `T_Voc_pct`, `T_Isc_pct` |
| Optimizer `name`, `[load]`, `[pv_specs]`, `simulation.weather_file`, `optimization.algorithm`, `costs.panel_wp`, `battery.battery_type` | Remove; the weather and load are function arguments, see [Optimization](optimization.md) |
| Optimizer top-level `execution_backend` | Pass `execution_backend=` to the function |

`breos list load-profiles` lists the named keys; its `aliases` field is
removed. The [optimizer configuration keys](../api/optimization.md#configuration-keys)
lists every accepted optimizer key.

### Python API

The top-level `breos` namespace is now exactly `breos.__all__`; import
lower-level names from their modules. Removed functions include
`optimize_tilt`, `optimize_battery_size`,
`calculate_lcoe`, `calculate_financials`, `calculate_co2_savings`,
`align_load_to_pv`, the inverter presets, `resample_tmy_to_15min`, the
`preserve_irradiance_energy` argument of `resample_to_15min`, and many
plotting helpers. The `Removed` and `Changed` sections of the
[changelog](https://github.com/Str4vinci/breos/blob/develop/CHANGELOG.md)
list each one with its replacement.

# Configuration

The {py:class}`~breos.App` constructor accepts a single `config` dict. Only
three keys are strictly required:

- `location`
- `annual_consumption_kwh`
- `n_modules` — *or* `pv_arrays` for multi-array systems

Every other key has a sensible default.

Defaults are useful for examples. For real studies, provide project-specific
weather/data access, load profiles, PV system data, and cost assumptions; see
[Required Inputs](inputs.md).

## All keys

The [Configuration key reference](config-reference.md) lists every key, with
its default, CLI flag, allowed values and nested-table keys. It is generated
from the configuration registry that validates a config, so it cannot miss a
key. The sections below explain how the keys work together.

Unknown keys are rejected at load time, at the top level and inside every
table. A misspelled key such as `batery_kwh` raises an error listing the
offending key rather than being silently ignored (which would quietly fall
back to the default). The `[sweep]` and `[montecarlo]` runner sections are
allowed in an App config; App checks the `[montecarlo]` keys, and
`breos sweep` checks the `[sweep]` keys.

## Leap years

Real calendar-year load profiles follow `start_date`: leap years contain
8,784 hourly (35,136 quarter-hourly) intervals and preserve exact annual
energy. An 8,760-hour TMY restamped onto a leap year gets the same treatment:
29 February is a copy of 28 February for the weather, and 1 March onwards
keeps its own data. Other external load profiles likewise copy
28 February. The bundled demandlib H0 instead uses the nearest source day of
the leap day's weekday, Saturday or Sunday type, and a dated E-REDES file the
nearest of its working-day, Saturday or Sunday/holiday class. The result's weather
provenance records the copied weather day under `leap_day`.

## Hourly weather at 15-minute resolution

With `resolution = "15min"`, hourly weather is reconstructed at quarter-hour
representative times. The top-level `irradiance_resampling` key (CLI:
`--irradiance-resampling`) applies in App and Monte Carlo; projected
optimization reads the same values from `simulation.irradiance_resampling`:

- `"auto"` (default) uses `"clear_sky_energy_conserving"` for weather declaring
  `radiation_time_basis = "interval_mean"`, and `"clear_sky"` otherwise.
- `"clear_sky"` interpolates each component's clear-sky ratio with makima,
  retaining a 5 W/m² denominator regulariser and no upper ratio cap. Where a
  component's clear-sky value at either bracketing source point is at most
  5 W/m², that component is interpolated linearly instead, which guards dawn
  and dusk. Negative overshoot is clipped and zero clear-sky support stays
  zero.
- `"clear_sky_energy_conserving"` then scales each source hour's four quarters
  to reproduce that hour's mean, independently for GHI, DNI and DHI. It
  raises for instantaneous or undeclared input. Positive source hours with
  no reconstructed support receive a flat fill, recorded in provenance.
- `"quadrature"` samples DNI and DHI every minute and derives GHI in each
  sample as GHI = DNI·max(cos(apparent zenith), 0) + DHI. Each quarter-hour
  is the mean of the 15 one-minute samples centred on its representative
  time. Closure is exact in every sample, so a quarter-hour's GHI is its DHI
  plus the step mean of DNI·cos(zenith); it is not the step's mean DNI times
  the cosine of one zenith, whether taken at one time or averaged over the
  step, because DNI and the zenith both vary inside the step. An interval-mean source hour spreads DNI and DHI over its 60
  minutes in proportion to their clear-sky values, which conserves both
  hourly means; the shape inside the hour is the clear-sky shape, and steps
  may jump at hour boundaries. Instant samples interpolate each component's
  clear-sky ratio at every minute as `"clear_sky"` does, without
  conservation. GHI is derived, so its hourly mean is the input's only as
  far as the input itself closes; `irradiance_quadrature` records the
  difference. It needs coordinates and all three components, and refuses
  missing or non-finite irradiance instead of filling it. The minute
  solar positions make it slower: about 1.6 s a weather year against 0.2 s.
  Against measured 1-minute irradiance at five stations, its quarter-hours
  were slightly less accurate than `"clear_sky_energy_conserving"`'s (0.6 to
  1.6 points more RMSE on a tilted plane), better in clear hours and worse
  in broken cloud; annual energy differed by under 0.2 %. Choose it when
  GHI, DNI and DHI must agree in every step, not for accuracy.

PVGIS TMY is instantaneous with a provider offset, so `"auto"` resolves to
`"clear_sky"`. The offset places each hourly sample at the time it was taken, and
each quarter-hour is then read at its own middle. Open-Meteo interval means and EPW use hourly conservation.
Without coordinates, direct interpolation replaces clear-sky reconstruction;
the policy still controls hourly conservation. Already-quarter-hour weather
is unchanged.

Under every policy the resampled DNI is capped at the extraterrestrial normal
irradiance of its step (1321 to 1413 W/m² over the year), which no beam can
exceed. Near sunrise and sunset the clear-sky ratio divides two small numbers
and can give DNI far above that bound. `"quadrature"` caps each one-minute
sample before it derives GHI. The cap removes energy: a capped hour does not
keep its DNI mean, even under the conserving policies.

Apart from the per-sample closure of `"quadrature"`, no GHI/DNI/DHI closure is
enforced, and DHI is never clipped to GHI. Weather metadata and result provenance record requested and resolved policy,
interpolation method, the daylight quarter-hours filled by the dawn/dusk
fallback and the zero-support hour counts, per component, and the capped DNI
quarter-hours (`irradiance_resampling_capped_counts`). With coordinates and all three components, `irradiance_closure`
records before/after conservation diagnostics over daylight quarter-hours:
the GHI-weighted mean absolute residual in W/m² and the absolute residual
energy divided by GHI energy. Solar position uses apparent zenith at the
same representative times as reconstruction. Under `"quadrature"` there is
no separate conservation step, so `before` and `after` agree. Their residual
is not zero: it compares the step means with the zenith at the
representative time, while the step's beam is the mean of DNI·cos(zenith)
over its samples. `irradiance_quadrature` records the sampling, the
conserved and derived components, and `ghi_reconciliation`: the derived GHI
against the input GHI at the source steps (the hour's mean for interval
means, the quarter-hour centred on the sample for instant samples), as the
change in GHI energy and the absolute residual energy, both divided by input
GHI energy. Both are `null` when the input GHI energy is zero.

## Battery capacity and the SOC window

`battery_kwh` is the **nominal** pack capacity. The energy balance only
cycles the battery between `battery_min_soc` and `battery_max_soc`, so the
effective storage swing is:

```
usable swing = battery_kwh × (battery_max_soc − battery_min_soc)
```

With the defaults (0.10–0.90) that is 80% of nominal: `battery_kwh = 5.0`
gives a 4.0 kWh swing at full state of health.

Battery datasheets usually advertise *usable* capacity. To match a spec
sheet, either enter `usable / 0.8` as `battery_kwh` or widen the SOC window.
Keep in mind that calendar and cycle aging are evaluated on the absolute SOC,
so the window also shapes degradation results — the defaults reflect the
operating range the field-calibrated aging parameters were fit for, and
simulating a 0–1.00 window models a battery management system that no real
product ships.

## Battery temperature and location

Heat ages a battery: in the quickstart home, each degree more around the
battery costs about one point of capacity after 20 years. `battery_location`
says where it stands:

| `battery_location` | Temperature around the battery |
|---|---|
| `"indoors"` (default) | The outdoor temperature, buffered by the building: 30 % of it and 70 % of 22 °C, kept between 15 and 35 °C |
| `"outdoors_shade"` | The weather's air temperature, as it is |

- The four indoor numbers are assumptions without a measured source. Six
  measured battery rooms in Germany were warmer, at 22 °C on average over the year
  ([Figgener et al. 2024](https://doi.org/10.1038/s41560-024-01620-9)).
- BREOS has no setting for a garage or for a battery in the sun, because it has
  no measured temperatures for them. Direct sun makes a battery hotter than the
  air, and makers advise against it.
- Outdoors in a cold winter, real batteries charge more slowly or not at all
  near 0 °C. BREOS does not model that.
- The heat of the cells' own losses is added in both cases.

If you know the temperature around your battery, give it instead: a number, or
a CSV file of readings. BREOS still buffers it as an outdoor temperature unless
you switch the indoor model off:

```python
breos.App({
    # ...required project inputs...
    "battery_temperature": 25.0,
    "battery_indoor_model": {"enabled": False},
})
```

The mapping also accepts `setpoint_c`, `coupling_alpha`, `floor_c`, and
`ceiling_c`. Set `coupling_alpha` between 0 and 1, and do not set `floor_c`
above `ceiling_c`.

A CSV `battery_temperature` needs a timestamp column (`date`, `datetime`, or
`time`) and a temperature column (`temp`, `temperature`, `t_cell`, or `t_amb`)
that cover the simulated year, in one of the
[date formats of weather files](../how-to/offline-weather.md#date-formats).
Naive timestamps are read as UTC. Each step
takes the latest reading within the file's own sampling interval, so hourly
readings can drive a 15-minute run. A file that is missing or unreadable, that
comes from another calendar year, or that has gaps raises an error instead of
falling back to a default temperature.

## AC-coupled batteries

By default a battery is DC-coupled: PV and the battery share one hybrid
inverter. `battery_coupling = "ac"` gives the battery its own inverter on the
AC bus, beside the PV inverter, as in a retrofit:

```toml
battery_kwh = 10
battery_coupling = "ac"
battery_inverter_kw_per_kwh = 0.5   # or battery_inverter_ac_rating_kw = 5
battery_inverter_efficiency = 0.96  # from the product's datasheet; no default

[costs]
battery_inverter_cost_per_kw = 150  # no default; 0 if the battery price includes it
```

- The PV inverter converts exactly as in a system without a battery, and
  `inverter_ac_rating_kw`, `inverter_loading_ratio`, `inverter_efficiency`,
  `inverters` and `[ac_cable]` describe it alone. PV AC that the load does not use
  charges the battery through the battery inverter before it is exported.
- The battery inverter is sized by one of `battery_inverter_ac_rating_kw` and
  `battery_inverter_kw_per_kwh`. The per-kWh form resolves against the nominal
  capacity, so a capacity sweep keeps one ratio. No rating is derived from
  `battery_power_limit_c_rate`.
- `battery_inverter_efficiency` is the battery inverter's nominal efficiency.
  Both directions run the PVWatts part-load curve; the charging direction is
  an assumption.
- With `"dc"` every battery inverter key, and its price, is refused. A system
  without a battery accepts `"ac"` and needs none of them, so a capacity
  sweep from 0 keeps one config.
- `[smart_charging]` refuses `grid_charge_efficiency` with `"ac"`: the
  battery inverter converts grid charge. `fixed_target`, `discharge_only` and
  `daily_persistence` all run (the planner with one PV inverter); the planner
  converts its PV forecast through the PV inverter at full rating, without
  the night draw.
- A battery beside several inverters must be AC-coupled; see
  [Several inverters](#several-inverters).
- The prices follow the topology; see
  [Cost and emissions presets](#cost-and-emissions-presets).
  The battery's inverter is replaced with the battery, so each replacement
  pays for both, unless it has its own life (see
  [Inverter replacement](#inverter-replacement)). `battery_replacement_cost` sets the whole price of a
  replacement instead, in either topology.
- The results report the PV inverter in the loss waterfall's `inverter`
  block, and the battery inverter in a `battery_inverter` block with its
  rating, efficiency and conversion losses; `energy_balance.ac_delivery`
  gains `pv_to_battery_kwh`. Year rows have `PV_AC_To_Battery_kWh` and
  `PV_Charge_Conversion_Loss_kWh`.
- Not modelled: the battery inverter's standby consumption while the battery
  idles. A PV or hybrid inverter's stated
  `night_consumption_w` is modelled. The omission matters most for low loads
  and long idle periods.

The optimizer takes the same settings in its `[battery]` table: `coupling`,
`inverter_ac_rating_kw` or `inverter_kw_per_kwh`, `inverter_efficiency` and
`inverter_lifetime_years`, with `[costs] battery_inverter_cost_per_kw`. The coupling is fixed for a
study; with `inverter_kw_per_kwh` each candidate's rating follows its
capacity, and its CAPEX includes the battery inverter.

## Battery degradation calibration

`calendar_model = "naumann_lam_field_calibrated_v3"` is the default. It is fitted
to laboratory storage tests and to five home storage systems together. `"lfp_lab"`
is fitted to the laboratory tests alone; `"lfp_lab_low"` and `"lfp_lab_high"` are
the slowest and the fastest of its three cell types. The default with the ending
`_low` or `_high` is a battery that ages slowly or fast; see
[a slow and a fast battery](../api/degradation-models.md#a-slow-and-a-fast-battery).
`"naumann_lam_field_calibrated_v2"` was the default in 0.9 and 0.10;
`"naumann_lam_field_calibrated_v1"`, also without its version, was the default
before 0.9.

These models cover the loss of capacity only. A battery can also fail because of
its electronics or a bad cell, so "no replacement" is not a promise about its
life. Whether it needs one can also depend on the model. Run the study a second time
with `battery_eol_percentage = 0.80`, with `calendar_model = "lfp_lab"` or with
`degradation_engine = "blast"` and `blast_model = "lfp_gr_sonymurata_3ah"`, and
report both results. See
[checking a result with a second model](../api/degradation-models.md#checking-a-result-with-a-second-model).

`cycle_model` chooses the law for the wear of use: `"naumann"` (the default),
`"naumann_throughput"`, where shallow cycles cost as much per kWh as full ones, or
`"naumann_linear"`, which takes more after about 1400 full cycles. See
[cycle ageing](../api/degradation-models.md#cycle-ageing).

The native BREOS degradation path is calibrated for LFP cells only. Omit
`degradation_engine` for native behavior, or set `degradation_engine="blast"`
and a stable `blast_model` key. See the
[degradation model reference](../api/degradation-models.md) for discovery,
precedence, provenance, and engine selection.

## A used battery

`battery_initial_soh` starts the project with a used battery. `battery_kwh`
stays the capacity it had when it was new:

```toml
battery_kwh = 10.0
battery_initial_soh = 0.80   # 8 kWh left

[battery_history]            # optional; these are the defaults
temperature = 25.0           # °C
min_soc = 0.20
max_soc = 0.80
cycles_per_day = 1.0
```

The health alone does not say how a battery ages from here: two batteries at
80 % can be 4 or 11 years old, and ageing is fast at first and slower later.
BREOS therefore repeats one day on a new battery until it reaches the starting
health, and starts the project from that state. Without `[battery_history]`
this is the reference day above. The method is the same for the native and the
BLAST models.

`degradation.battery_history` in the result reports the day used and the
`years` and `full_cycles` it implies. Compare them with what the seller says,
and change the day if they are far apart. One cycle between 80 % and 20 % is
0.6 full cycles, so with the native model
`cycles_per_day = full cycles / (days × (max_soc − min_soc))`. For a battery
that was mostly stored, set `cycles_per_day = 0`; it then rests at `max_soc`.

The past matters. We compared five others with the reference day, with the native
model, starts at 75 to 90 % and four future uses. After 5 years, the batteries
cycled at 15 to 25 °C differed by up to 2 percentage points of health. One
stored hot and full had lost 2 to 5 points more. A hot past between 90 and
100 % can also differ by about 4 points, so describe such a past.

- The starting health must be above `battery_eol_percentage`. The project starts
  on the last day of the past on which the battery is still at or above it.
- A past that does not reach the starting health within 40 years is refused.
- The state of charge refers to the capacity left. The default 0.5 C power limit
  refers to the capacity when new.
- `full_cycles` of the past stay out of the yearly use. `cumulative_fec` in
  `battery_degradation_history` belongs to the battery and includes them.
- A worn battery is replaced by a new one, priced at `storage_cost_per_kwh`. If
  that is the price of the used one, set `battery_replacement_cost` too. To
  replace it with another used battery, see below.
- The native model has no sudden late loss of capacity, so it can be too
  optimistic for a battery below about 80 %.
- Most BLAST models were not tested over the reference day. Their warnings say
  "In the battery's past" when they come from it.
- The BLAST model `lmo_gr_nissanleaf_66ah_2nd` was fitted to used cells. Leave
  `battery_initial_soh` out, and give the capacity left today as `battery_kwh`.

### A used battery as the replacement

`battery_replacement_soh` sets the health of the battery that replaces a worn
one. The first battery can be new or used:

```toml
battery_kwh = 10.0
battery_replacement_soh = 0.80
battery_replacement_cost = 1800.0  # the price of the used battery
```

The replacement has the same `battery_kwh` when new and the same past as
`[battery_history]` describes, so it brings its own age, cycles and resistance.
It arrives charged to `battery_max_soc` of the capacity left, and that energy
counts as neither solar nor grid energy. `degradation.battery_replacement` in
the result reports its health and past.

- The health must be above `battery_eol_percentage`.
- `battery_replacement_cost` is required, because `storage_cost_per_kwh` is the
  price of the first battery.
- Every replacement in the project has this health and price.

## Battery age limit

The ageing models cover the loss of capacity only. They do not predict a
failed cell, a failed battery controller or a maker that ends its support, so
a battery that still holds 75 % of its capacity after 20 years is not a
promise that it still works. `battery_lifetime_years` sets the age at which
you expect to replace it anyway:

```toml
battery_lifetime_years = 15   # whole years; "never" is the default
```

- The battery is at its end of life at this age or at
  `battery_eol_percentage`, whichever comes first. Everything that follows is
  the same for both: the replacement and its price, the rules of the next
  section, and the end-of-life event. The event's `trigger` says which limit
  it was.
- The age counts from installation. A limit of 15 years falls exactly 15
  project years after it, and again 15 years after that.
- A used battery brings the years of its past (see
  [A used battery](#a-used-battery)). One that is already at the limit on the
  day it enters the project is refused.
- With the default `battery_replacement_min_remaining_years = 3`, a limit
  reached in the last three years of the project buys no battery, and the
  old one stays in service. Set `battery_skipped_replacement_action =
  "retire"` to switch it off instead.
- The limit is your assumption, not a result. For comparison, NREL's cost
  baseline assumes a life of 15 years for
  [utility-scale batteries](https://atb.nrel.gov/electricity/2024/utility-scale_battery_storage).
- It can decide the economics. In the [quickstart](quickstart.md) home, a limit
  of 15 years buys one more battery and lowers the net present value from 2744
  to 717 EUR.
- It cannot be combined with `battery_replacement_decision = "economic"`.
  That decision compares a new battery with keeping the old one, and the
  model sees nothing wrong with an old battery of good capacity.
- `[terminal_value]` credits the capacity left at the end of the project. It
  does not count the years left before the limit, so it can value a battery
  that is close to its limit too high.
- The battery of a `[vehicle]` has no age limit.

The optimizer takes the limit as `[battery] lifetime_years`, and a direct
{py:class}`~breos.battery.BatteryConfig` call as `lifetime_years`, with None
for no limit. There, a span of 365 or 366 days counts as one year and any
other span counts 365 days to a year.

## Battery replacement at the end of the horizon

BREOS replaces the battery when its state of health falls to
`battery_eol_percentage`, or when it reaches its
[age limit](#battery-age-limit) if you set one. The check runs when each degradation period closes.
A degradation period is a fixed window of one day of simulation steps (24
hourly or 96 fifteen-minute steps), counted from the start of the simulated
span; it is not a civil or tariff day. By default the check also runs when
the horizon's final period closes, but no battery is bought when less than three
years of the project are left: it would cost its full price for a short use. The old battery then stays in service below the threshold.

With `battery_replacement_min_remaining_years = 0` (see below), a pack that
reaches end of life in the final period is bought and priced but serves no
step inside the horizon. `battery_allow_terminal_replacement = false` skips
only that final replacement:

- The final period is the one that ends on the last simulated step of the
  last project year. When the span is whole days, it is the last whole day.
  When the span ends with a partial day, it is that partial period, and the
  whole day before it can still replace, because the new pack serves the
  remaining steps. A span shorter than a day, such as a short `[period]`,
  has one partial period, and that period is the final one.
- The final period is still dispatched, aged and recorded, and its remaining
  rainflow cycles are still counted. The result reports the old pack's state
  of health, cycles, resistance and stored energy. No replacement, replaced
  capacity or replacement cost is recorded for it.
- Every earlier period replaces as usual. This includes the close of each
  earlier project year, because the next year uses the new pack. A
  replacement earlier in the final year is still counted and priced.
- Smart-charging decisions do not change. The key controls only the
  replacement in the simulated battery.

Only a horizon whose final period reaches end of life gives a different
result. Monte Carlo applies the key to the final year of each trajectory. The
optimizer takes it as `[battery] allow_terminal_replacement`. The default is
`true`. The resolved value is in `provenance.resolved_config`, and the
optimizer records it in `battery_replacement_treatment`. A direct
{py:class}`~breos.battery.BatteryConfig` call treats its own span as the horizon, so a
caller that splits one horizon across several calls must keep
`allow_terminal_replacement=True` on every span except the last.

### Minimum service time of a replacement

`battery_allow_terminal_replacement` covers only the last day. A pack that
reaches end of life a year before the end would be bought at full price and
serve only that year.
`battery_replacement_min_remaining_years` sets the fewest project years a
replacement must have left to serve. The default is three years, because a new
household pack rarely earns its price in less:

```toml
projection_years = 20
battery_replacement_min_remaining_years = 3.0  # the default
```

- A replacement is skipped when less than this time is left from the swap
  to the end of the project. The time is counted as
  `Replacement_Time_Years` books a swap: each project year is one simulated
  year, and the swap happens at the end of the step that closes the
  degradation period where the pack reaches end of life. With 20 years and
  `1.0`, a pack that reaches end of life at 19.3 years is not replaced. A
  swap with exactly the minimum left, such as one at the close of year 19,
  still happens.
- The comparison is made in simulation steps: the steps left in the project
  against the minimum times the steps in one year. A minimum such as
  `0.25`, `0.5` or `1.0` is a whole number of steps, so its boundary is
  exact.
- A skipped pack stays installed. It keeps ageing below its end-of-life
  threshold until the end of the project, and the result reports its state
  of health, cycles, resistance and stored energy. No replacement, replaced
  capacity or replacement cost is recorded for it.
- `0` replaces at every end of life, as BREOS 0.10 and earlier did by default.
  Any positive value also skips the final period's replacement, so
  `battery_allow_terminal_replacement` matters only when this key is `0`.
- A `[period]` window is one project year, so the minimum is a fraction of
  the window. With the default, a window or a project of up to three years
  replaces no battery.

Monte Carlo applies the key to each trajectory, measured to the end of that
trajectory's years. The optimizer takes it as `[battery]
replacement_min_remaining_years` and records it in
`battery_replacement_treatment`. The resolved value is in
`provenance.resolved_config`. A direct
{py:class}`~breos.battery.BatteryConfig` call has the default `0`, and treats
its own span as the last project year; set `replacement_years_after_span` to the number of
project years that follow it.

Every end-of-life crossing is reported with what was done and why: a skipped
swap shows as `"kept"` (or `"retired"`, below) with the reason
`"min_remaining_years"` or `"terminal_period"`. See
[End-of-life events](interpreting-results.md#end-of-life-events).

### Retiring the battery instead of keeping it

A skipped replacement keeps the old battery in service by default: it goes on
charging and discharging below its threshold until the end of the project.
That is not always better than no battery. Under smart charging, for
example, grid charging whose conversion and round-trip losses exceed the
tariff saving loses money every day the battery runs.
`battery_skipped_replacement_action` chooses what happens instead:

```toml
projection_years = 20
battery_replacement_min_remaining_years = 3.0
battery_skipped_replacement_action = "retire"  # "keep" is the default
```

- `"keep"` (the default) is the behaviour described above, until the
  pack's state of health reaches 0: a pack with no capacity left is retired
  then, as `"retire"` retires one, with an end-of-life event of the reason
  `"zero_health"`.
- `"retire"` switches the battery off at the crossing, the instant the
  skipped replacement would have been booked at. The step that closes the
  degradation period was dispatched as usual. From the next step the battery
  neither charges nor discharges, from PV or from the grid, and the system
  runs exactly as a PV-only system with the same inverter: PV serves the
  load first, the rest is exported, and the grid covers what PV does not.
  Smart-charging instructions, the daily controller and its plans still run
  and are recorded, but they no longer move any energy.
- The energy stored at that instant leaves the system with the retired
  pack: it is reported in `Battery_Replacement_Energy_Removed` (and the year
  rows' `Replacement_Energy_Removed_kWh`) with its PV and grid origins, and
  nothing is added. The pack's open rainflow half cycles are counted, as for
  a replaced pack.
- The investment and every cash flow up to the crossing are unchanged. No
  replacement is bought or priced, and the fixed charge and O&M continue as
  before: BREOS has no separate battery O&M line to stop.
- The retired pack stays installed at zero charge and keeps its reported
  state of health. The aging model still runs on it, at zero charge and
  with no cycles; at zero charge both engines give little or no further
  fade. Like a kept pack, it is at or below
  its threshold, so an enabled `[terminal_value]` credits it nothing.
- The key acts only on a crossing whose replacement is skipped. With the
  defaults that is one in the last three project years. To retire at the first end of life and never replace, set
  `battery_enable_replacement = false` (below).

Monte Carlo applies the key to each trajectory and the optimizer takes it as
`[battery] skipped_replacement_action`; both record it as they record the
minimum service time, and an enabled `[terminal_value]` lists it in its
`replacement_policy`. A retired battery stays off in every later projection
year. A direct {py:class}`~breos.battery.BatteryConfig` call takes
`skipped_replacement_action`. A span continued from a retired span's
degradation state stays retired; `battery_retired=True` says so explicitly.

### Running without replacement

`battery_enable_replacement = false` never replaces the battery. One pack then
serves the whole projection, which is how to follow its state of health past
the end-of-life threshold:

```toml
projection_years = 20
battery_enable_replacement = false
battery_skipped_replacement_action = "keep"  # or "retire"
```

- The pack reaches end of life where it would with replacement on, at the
  first degradation period that closes at or below `battery_eol_percentage`.
  Only the swap is skipped, and the crossing is reported as an end-of-life
  event with the reason `"replacement_disabled"`.
- With `"keep"` (the default) the pack stays in service to the end of the
  project. Nothing is frozen or restored: the aging model keeps running, the
  state of health keeps falling below the threshold, and the SOC window
  shrinks with it. With `enable_resistance_fade` the efficiencies keep
  falling too. No replacement is bought or priced. If the state of health
  reaches 0, the pack is retired at that degradation period's close, as
  with `"retire"`, and the event's reason is `"zero_health"`.
- With `"retire"` the pack is switched off at that first crossing, as
  described above, and the project finishes PV-only.
- Every crossing is skipped already, so `battery_replacement_min_remaining_years`
  and `battery_allow_terminal_replacement` change nothing more. The event's
  reason stays `"replacement_disabled"` when they would also have skipped it.
- A kept pack ends at or below its threshold, so an enabled
  `[terminal_value]` credits it nothing. A pack that never reaches the
  threshold is credited as with replacement on.
- A state of health far below the usual end-of-life thresholds lies outside
  the ageing data the models were fitted to. Treat it as a model projection,
  not as a measured behaviour.

`battery_degradation_history` in the result lists the pack's state at the
end of every project year; see
[Degradation history](interpreting-results.md#degradation-history). The
gallery page {doc}`/gallery/battery/plot_07_ageing` follows one pack this
way under several degradation models. Monte
Carlo applies the key to each trajectory, and the optimizer takes it as
`[battery] enable_replacement` and records it in
`battery_replacement_treatment`. The resolved value is in
`provenance.resolved_config`, and an enabled `[terminal_value]` lists it in
its `replacement_policy`. A direct {py:class}`~breos.battery.BatteryConfig`
call takes `enable_replacement`.

### Deciding replacement on economics

The rules above decide a replacement by health and by the time left. They do
not ask whether the new battery pays for itself, and at current prices a
replacement often does not: a pack bought at 70 % health in year 10 or 11
usually costs more than the extra savings it brings. A threshold sweep over
`battery_eol_percentage` and `battery_replacement_min_remaining_years` only
finds the best of the values tried. `battery_replacement_decision =
"economic"` decides each replacement on the money:

```toml
projection_years = 20
battery_replacement_decision = "economic"  # "threshold" is the default
```

- At each end-of-life crossing BREOS compares three alternatives over the
  rest of the horizon: **replace** the pack (and decide later crossings the
  same way), **keep** the worn pack in service, or **retire** it and finish
  PV-only. It takes the one with the highest NPV savings, or the NPV
  including the estimated residual value when `[terminal_value]` is enabled.
  The projected optimizer decides on `Projected_NPV`, the NPV it ranks
  designs by, and ignores `[terminal_value]` there as it does everywhere.
- Each alternative is simulated with the same weather, load, dispatch, tariff
  and degradation model, and priced by the same economics. Keeping or retiring
  ends the pack's crossings, so a run whose threshold rule replaces `n` times
  needs `2n` simulations more. Each starts in the year of the replacement it
  decides, because the years before it are the same. A 20-year run at
  15-minute resolution with one replacement takes 0.50 s instead of 0.28 s,
  and a BLAST run with three takes 3.6 s instead of 1.1 s. The added time
  matters only with dozens of replacements, such as a long horizon with a
  high end-of-life threshold.
- The decision looks ahead with **perfect information**: it knows the
  future weather, load, prices and ageing of the simulated project. It is
  the best the replacement can be timed by these three choices, an upper
  bound on what a real owner deciding without hindsight would get, not a
  forecast of their behaviour.
- With `"economic"`, `battery_eol_percentage` sets when a replacement is
  considered, not whether it happens. It decides only at the crossings of
  that threshold: a kept pack is not reconsidered later, and a pack is never
  replaced before its threshold, nor later unless you
  [allow a delay](#delaying-a-replacement). In our tests the decision matched the
  best fixed rule in every case and fell at most about 1.5 % of NPV short of the
  best replacement timing. A kept pack ages below the threshold, often far below it,
  outside the ageing data the models were fitted to (see
  [Running without replacement](#running-without-replacement)).
- The other replacement keys still apply first. A crossing that
  `battery_replacement_min_remaining_years` or
  `battery_allow_terminal_replacement = false` skips is not decided and
  keeps its reason; with `battery_enable_replacement = false` there is
  nothing to decide.
- A crossing decided not to replace is an end-of-life event with the action
  `"kept"` or `"retired"` and the reason `"economic"`. Every decided
  crossing in `battery_end_of_life_events` has a `decision` with the
  alternative chosen and the NPV of each alternative (`replace` is valued
  at its best continuation). The result's `battery_replacement_decision`
  lists every simulated branch, its replacements and what it did next, its
  NPV, the branch chosen and the threshold rule's NPV.
- `App.revalue` simulates such a run again, since new prices can change the
  decision.

Monte Carlo decides each trajectory on its own sampled years. The
optimizer's projected scoring takes it as `[battery] replacement_decision`,
scores each candidate at its decided NPV, and adds
`Projected_Threshold_Rule_NPV` and `Projected_Replacement_Decision_Projections`
to its columns. It is not available with `[period]`, with `[vehicle]` or in
a community yet. A direct {py:class}`~breos.battery.BatteryConfig` call caps
its swaps with `replacement_limit` and `replacement_limit_action`, which is
how each branch is run.

### Delaying a replacement

A worn battery can be worth a few more years before its successor pays.
`battery_replacement_delay_to` lets the decision wait:

```toml
battery_eol_percentage = 0.80
battery_replacement_decision = "economic"
battery_replacement_delay_to = 0.55     # never wait below 55 % health
```

- At each crossing of `battery_eol_percentage`, BREOS also tries a replacement at
  every 0.05 of health below it, down to this value: here at 80, 75, 70, 65, 60 and
  55 %. The battery that follows is decided in the same way, and the sequence with the
  highest NPV wins.
- It seldom changes the result. In 28 cases of the [quickstart](quickstart.md) home,
  over 20 and 30 years, with battery prices of 150 and 500 EUR/kWh and with flat and
  two-rate tariffs, it gained 49 EUR and 3 EUR in two cases and nothing in the
  others, where keeping the worn battery was already best. Use it where a battery
  earns much: cheap replacements, high import prices, heavy use.
- It took at most about twice as long there, 1.9 s and not 1.0 s. The number of
  sequences multiplies with each replacement in the horizon, so fast ageing, a long
  horizon and a low limit can take far longer. BREOS stops with an error at 1000
  projections for one decision.
- A delayed replacement gives two entries in `battery_end_of_life_events`: the crossing,
  with the action `"deferred"` and the `decision`, and the replacement. `decision.npv`
  then has a value for `defer`, and `replace_at_health` names the health chosen. In
  `battery_replacement_decision`, `replaced_at_health` gives the healths of each
  sequence.
- Retiring a battery is still decided at the threshold only.
- The ageing models are less certain at low health; see
  [Running without replacement](#running-without-replacement).

The optimizer takes it as `[battery] replacement_delay_to`.

## Discovering available options

Use the CLI to list packaged option keys:

```bash
breos list locations
breos list modules
breos list cost-presets
breos list emissions
breos list battery-models
breos list load-profiles
```

Add `--json` to any `breos list` command for machine-readable output.

Before running a full simulation, validate and inspect a config:

```bash
breos validate-config quickstart.toml
breos run --config quickstart.toml --dry-run
```

These commands resolve packaged presets, modules, inverter sizing, battery
settings, load-profile choices, emissions settings, and the static PVWatts loss
stack without fetching weather or simulating. In JSON output, `pv.losses`
contains the resolved component percentages plus the combined PVWatts loss
percentage after applying any `pv_loss_overrides`.

## Recommended PV-model starting point

BREOS keeps most historical defaults stable so existing studies remain
reproducible. The solar-position default changed in 0.8.0, and the sky
transposition and diffuse IAM defaults changed in 0.9.0. For a new hourly
study using interval-averaged weather, the explicit profile in
`configs/examples/recommended-pv.toml` is a stronger starting point:

| Choice | Default | Recommended starting point |
|---|---|---|
| Sky transposition | `perez` (`isotropic` before 0.9.0) | `perez` |
| Solar position | `auto` (see [Solar position](#solar-position)) | `weather` when the input has content-bound timing metadata; otherwise choose a label-aware explicit method |
| Beam IAM | `ashrae` | `physical` |
| Diffuse IAM | `marion` (`none` before 0.9.0) | `marion` |
| Cell temperature | `faiman` open rack | A mount-appropriate PVsyst or SAPM preset |

These are explicit modeling assumptions, not universally correct replacements.
Match the timestamp convention and label direction to the weather source:
`mid-interval` only represents an interval centre when the label marks the
interval start. Match the temperature preset to the physical construction.
The example uses a close rooftop mount and a catalog module with sourced
efficiency; a free-standing array should select a free-standing/open-rack
thermal model instead.

## Solar position

`solar_position` (CLI: `--solar-position`) sets where within each timestep
the sun position is evaluated, for transposition, tracking and terrain
shading alike. Weather timestamps follow different conventions: PVGIS TMY
values are instantaneous samples taken a provider offset after the label
(about 10 minutes for PVGIS-SARAH3, 30 minutes for PVGIS-ERA5), Open-Meteo
radiation is the mean of the hour that ends at the label, and EPW radiation
is the mean of the hour that starts at it.

- `"auto"` (default) reads the time basis from the weather metadata, as
  `"weather"` does, when the metadata states a `radiation_time_basis`. When
  it does not, the sun is taken at the step labels, as with
  `"interval-start"`, and the run warns once.
- `"weather"` reads the time basis from the weather metadata: the provider
  offset of instantaneous samples (the middle of each step after resampling to
  15 minutes), or the midpoint of left- or right-labelled
  interval means. It raises when the metadata states no
  `radiation_time_basis`.
- `"interval-start"` takes the sun at the step label. It was the default
  before 0.8.0. In a 15-minute run on hourly PVGIS weather, its results differ from
  those of earlier versions.
- `"mid-interval"` takes the sun half a timestep after the label, the
  PVWatts/SAM convention for interval means labelled at the start of their
  interval.

The PVGIS fetch, the Open-Meteo and EPW readers, and every weather CSV BREOS
writes with its `.metadata.json` sidecar carry the metadata. A weather CSV
of your own, or an injected weather frame, usually does not: `"auto"` then
warns and uses the labels. To silence the warning, set `solar_position`
explicitly to the convention of your file, or write the file a sidecar that
states its `radiation_time_basis`. With interval means at 15-minute
resolution, `"auto"` evaluates the sun at the middle of each quarter-hour,
the representative time of the resampled values.

`provenance.pv_model.solar_position` records the method asked for
(`requested`), the method it resolved to on the run's weather (`resolved`)
and the offset after each label (`offset_minutes`). Monte Carlo records the
same in `runtime_weather` (`solar_position_requested`,
`solar_position_method`, `solar_position_offset_minutes`), and the optimizer
in the `solar_position` record of its provenance.

## Incidence-angle modifier (IAM)

`iam_model` controls the optical loss applied to direct irradiance. The
historical default, `"ashrae"`, remains the compatible choice. Set it to
`"physical"` for pvlib's physical glass/refraction model or `"martin_ruiz"`
for its empirical model. BREOS deliberately uses pvlib's published default
parameters for both alternatives; it does not fabricate module-specific
optical inputs.

`diffuse_iam` sets whether that optical loss also applies to the diffuse
components. `"marion"` (the default from 0.9.0) weighs the sky- and
ground-diffuse irradiance with the selected IAM integrated over their view
factors (Marion 2017). `"none"`, the default before 0.9.0, lets diffuse
irradiance pass without optical loss, which overestimates yield by about
0.5–1%.

For `diffuse_iam = "marion"`, fixed-tilt arrays use pvlib's exact Marion
diffuse integration with that same selected IAM model. Tracking arrays
evaluate the integrated IAM on a cached 0.5 degree tilt grid and interpolate
per timestep, avoiding thousands of repeated integrations while preserving a
smooth tracker response.

## Cell-temperature model choices

`"faiman"` remains the default, with its historical open-rack coefficients.
The three `"pvsyst-*"` presets model free-standing, semi-integrated, and
insulated mounting.

PVsyst's heat balance takes a module efficiency, which is a physical input
rather than a tuning constant: it sets the share of absorbed energy that leaves
the module as electricity instead of heat. BREOS supplies a module's sourced
`Module_Efficiency` when it has one, and a representative 20% for modern
crystalline silicon when it does not. Both are deliberate — pvlib's own 0.1
default is a legacy placeholder that would model a module as converting 10% and
shedding the other 90% as heat, which runs cell temperatures roughly 2.5 °C hot
at 800 W/m². Anywhere in the realistic 19–22% band shifts cell temperature by at
most about 0.5 °C, so the exact figure matters much less than not inheriting
0.1.

Two details worth knowing if you are comparing against PVsyst itself. The value
is defined at the operating point, and BREOS uses the datasheet STC efficiency
as a stand-in; PVsyst re-evaluates it each timestep, which is worth a further
0.4–0.6 °C at high irradiance. And efficiency only reaches the `pvsyst-*` and
`"noct-sam"` thermal models — it plays no part in the single-diode DC
calculation, which works from the full IV parameters.

The four `"sapm-*"` choices are named exactly for pvlib's Sandia construction
and mounting coefficient sets:

- `"sapm-open-rack-glass-glass"`
- `"sapm-close-mount-glass-glass"`
- `"sapm-open-rack-glass-polymer"`
- `"sapm-insulated-back-glass-polymer"`

`"noct-sam"` is deliberately stricter. It requires both a sourced `NOCT` in
°C and a sourced module-efficiency fraction. No bundled catalog module has a
verified NOCT value yet, so selecting it with a bundled module fails during
configuration validation instead of guessing a thermal input. It is available
to direct `breos.solar` callers who provide complete metadata in
`PVModuleParams`.

## Bifacial rear gain

Bifacial modeling is deliberately opt-in. A module's `bifaciality` metadata
never changes production by itself; set `bifacial_model = "infinite_sheds"`
and provide complete row geometry to activate rear irradiance:

```python
breos.App({
    "location": "porto",
    "n_modules": 10,
    "annual_consumption_kwh": 4000,
    "pv_module": "Generic_600W_Bifacial",
    "bifacial_model": "infinite_sheds",
    "albedo": 0.2,
    "gcr": 0.35,
    "pvrow_height": 1.5,
    "pvrow_pitch": 6.0,
})
```

`pvrow_height` is the row-center height and `pvrow_pitch` is the distance
between rows. Their absolute unit is arbitrary, but both values must use the
same unit. For `pv_arrays`, each array may override the model and geometry;
this permits mixed front-only and bifacial systems.

BREOS keeps its existing unshaded front-side transposition chain and uses
pvlib's infinite-sheds row geometry for the rear side only. This hybrid is a
good approximation in the low-GCR limit, but it is front-optimistic for dense
ground-mount rows because front-side row shading is modeled only for
[tracker rows that do not backtrack](#shading-between-trackers). The rear
estimate uses Hay-Davies when the front selects it and isotropic transposition
for every other front-side model. Rear irradiance is included in the thermal
balance as well as in DC power, so the cell-temperature model sees the
bifaciality-weighted rear gain and the resulting temperature rise offsets part
of it. No extra `pvfactors`/Shapely dependency is required.

The year-1 result reports the modeled contribution under
`pv_loss_waterfall.bifacial`, as an ordered `bifacial_rear_gain` waterfall
stage, and under `provenance.pv_model.bifacial`.

## Custom location

Pass an explicit coordinate dict instead of a preset key:

```python
breos.App({
    "location": {
        "latitude": 41.1579,
        "longitude": -8.6291,
        "timezone": "Europe/Lisbon",
    },
    "n_modules": 10,
    "annual_consumption_kwh": 4000,
})
```

## Multi-array PV systems

For roofs with panels facing different directions, use `pv_arrays`. Each
array is simulated independently and its DC output combined before the
energy balance — east-west or pitched-roof layouts are not collapsed into
one representative tilt/azimuth:

```python
breos.App({
    "location": "porto",
    "annual_consumption_kwh": 4000,
    "pv_arrays": [
        {"modules": 8, "module": "Erlangen_445W", "tilt": 10, "azimuth": 90},
        {"modules": 8, "module": "Erlangen_445W", "tilt": 10, "azimuth": 270},
    ],
})
```

When `pv_arrays` is set, `n_modules` is computed from the array totals and
any explicit `n_modules` key is ignored.

Each array may also set its own `transposition_model`, overriding the
top-level default for that array only.

Arrays inherit `tracking` and the tracker geometry (`axis_tilt`,
`axis_azimuth`, `max_angle`, `backtrack`, `cross_axis_tilt`,
`dual_axis_max_tilt`, and `dual_axis_layout`) from the top level, and an array may override any of
them. So a top-level `tracking = "single_axis"` makes every array a tracker
unless the array sets `tracking = "fixed"`. An array entry accepts only the
keys named in this section and the sky, ground, and bifacial keys; any other
key, such as a misspelled `tlt`, is rejected.

### Shading between trackers

**Single-axis trackers.** `gcr` is the row width divided by the row spacing. How
a tracker uses it depends on `backtrack`:

| `backtrack` | With the sun low | Result |
| --- | --- | --- |
| `true` (default) | The rows turn back towards flat, so that they do not shade each other. | The panels face the sun less directly. |
| `false` | The rows keep facing the sun. | Each row loses the share of the direct and circumsolar light that the next row blocks. |

**Dual-axis trackers.** Without more information, BREOS models one tracker with
nothing near it. If several trackers stand together, describe them in
`dual_axis_layout`. This example has two trackers, 12 m apart from east to west:

```toml
tracking = "dual_axis"
n_modules = 30

[dual_axis_layout]
width_m = 8.0
height_m = 5.0
trackers_east_west = 2
spacing_east_west_m = 12.0
```

The modules of the array are spread evenly over the trackers. Each tracker loses
the direct and circumsolar light that the others block, and the array gets the
mean. `gcr` has no effect on the shade between dual-axis trackers.

The loss appears in the `near_shading` stage of `pv_loss_waterfall`. If the
array also has its own shading, that shading reduces the light that the other
trackers let through.

The flat 3 % shading loss stands for the surroundings, so it stays beside the
shade between trackers. For an open site, set
`pv_loss_overrides = { shading = 0 }`. An array with a `shading` table has no
flat shading loss, unless `pv_loss_overrides` states one.

The model has these limits:

- Every single-axis row counts as one inside a field of long rows. The outer
  rows, which get less shade, are not treated apart.
- Dual-axis trackers stand on flat ground, in a grid along east-west and
  north-south.
- The shade is even over a module. The extra loss from bypass diodes is not
  modeled.
- The sky light that trackers hide from each other is not modeled.
- On a cross slope (`cross_axis_tilt`), some shade can remain with
  backtracking. It is not modeled.
- The ground of a sloping field does not hide the sun. Use a
  [terrain horizon](../how-to/sky-model-and-horizon.md#apply-a-custom-terrain-horizon)
  for that.

## String topology checks

With specified inverters and a string topology, BREOS checks whether the
design is electrically buildable: string voltages against the inverter and
module ratings at the site's design temperatures, and currents and string
counts against each MPPT input. Three keys go together:

```toml
[[pv_arrays]]
modules = 7
module = "MyModule_450W"
tilt = 20
azimuth = 90

[[pv_arrays]]
modules = 7
module = "MyModule_450W"
tilt = 20
azimuth = 270

[[inverters]]
nominal_power_w = 6000
inverter_efficiency = 0.982
max_dc_voltage_v = 1000
min_mppt_voltage_v = 80
max_mppt_voltage_v = 800
startup_voltage_v = 80

[[inverters.mppts]]
max_input_current_a = 25
max_short_circuit_current_a = 40
max_strings = 2

[[inverters.mppts]]
max_input_current_a = 12.5
max_short_circuit_current_a = 20
max_strings = 1

[[pv_strings]]
inverter = 0
mppt = 0
array = 0
modules = 7

[[pv_strings]]
inverter = 0
mppt = 1
array = 1
modules = 7

[electrical_environment]
min_design_temp_c = -5
max_ambient_temp_c = 40
mounting = "tilted_rack"
```

`inverter`, `mppt` and `array` are 0-based positions. Each `pv_strings`
entry is `parallel` identical strings (1 by default) of `modules` modules in
series, all from one array, on one input. Every module of every array must be
in exactly one string; to leave modules out, lower the array's `modules`.
Without `pv_arrays`, the single array is `array = 0`. Strings on one input
share its voltage, so they need the same module and the same length; they may
come from different arrays, such as an east and a west face.

A datasheet value you omit is unknown, and the check reports it rather than
assuming one. A limit the equipment does not have is `inf` for an upper limit
and 0 for a lower limit: TOML's `inf`, `math.inf` in Python, or the string
`"inf"` in JSON, which has no infinity. The result's provenance writes it as
`"inf"`, so results stay strict JSON.

`max_dc_power_w` is the maximum PV generator power the manufacturer permits,
and exceeding it is an error; `recommended_dc_power_w` is guidance, and
exceeding it is a warning. Neither is reported missing when omitted, as many
datasheets publish only one. `isc_comparison_factor` is the multiplier the
manufacturer applies to the array's STC short-circuit current, such as 1.25;
give 1 where the manufacturer compares Isc as it is. Omitted, it is reported
missing, and the hot-cell Isc alone is compared.

Some datasheets publish further limits, and the check applies them when set:
on an input, `max_string_input_current_a` and
`max_string_short_circuit_current_a` for each string connection, and
`max_dc_power_w` for the PV generator power it may carry; on the inverter,
`max_short_circuit_current_a` over all its inputs. `max_usable_dc_power_w`, on
an input or on the inverter, is the DC power it converts; only string-level
energy applies it. None of these is reported missing when omitted.

`min_design_temp_c` is the extreme annual minimum ambient on the basis your
jurisdiction or the manufacturer requires, not a heating-design percentile:
cold Voc is taken at it, before appreciable solar heating. The mounting rises
are screening values. Where a thermal study or local practice gives other cell
temperatures, state `hot_cell_temp_c` and `cold_operating_cell_temp_c`.

Arrays on one site may be mounted differently, such as a flush pitched roof and
a tilted rack on a flat roof. A `pv_arrays` entry may set its own `mounting`,
`hot_cell_temp_c` and `cold_operating_cell_temp_c` for the strings it feeds.
The most specific value wins: a temperature the array states, then the rise of
the array's `mounting`, then a temperature `electrical_environment` states,
then the rise of its `mounting`. So an array that sets `mounting` takes its
cell temperatures from that rise and not from the site's stated ones. These
keys need a string topology. The energy model's `temperature_model` may also
be set per array; it is separate from `mounting`, so set both when an array's
mounting differs.

The inverters replace `inverter_loading_ratio` and `inverter_ac_rating_kw`:
the AC rating is the sum of `nominal_power_w`. When every inverter sets
`inverter_efficiency`, their nameplate-weighted mean replaces the top-level
`inverter_efficiency`. A top-level value beside `inverters` is accepted only
when it equals the value they give, so that the `resolved_config` of a result can
be run again. Modules may set `T_Vmp_pct` and `Max_System_Voltage`
(see {py:class}`~breos.pv_modules.PVModuleParams`). The check derives an
unpublished Vmp coefficient from `T_Pmax_pct - T_Isc_pct`, and reports a
missing module voltage rating.

By default the check does not change simulated energy: energy is modelled for
the system as a whole, as `electrical.fidelity = "aggregate"` in the result
says, and a design that fails the check still simulates, as a diagnostic. See
[Electrical check](interpreting-results.md#electrical-check) for the result
and {py:func}`breos.electrical.check_topology` for the rules.

### String-level energy

`electrical_fidelity = "string"` makes energy depend on the wiring. Each MPPT
input runs its strings at their maximum power point when that point lies inside
the MPPT voltage range and under the input's and each string connection's
operating-current limit. Otherwise it moves along the strings' IV curve, from
the module's single-diode model, to the best point the limits allow. Strings
from different arrays on one input run at the best point of their summed IV
curve, which lies a little below the sum of their own maximum power points when
their irradiance or temperature differ; the same holds for module-shaded strings
on one input. That gap is the `parallel_mismatch` stage of the waterfall, and
`pv_loss_waterfall.parallel_mismatch` reports it per input: limits aside, it is
what giving each string its own input would save. An input then delivers at most its
`max_usable_dc_power_w`, and the inverter at most its own. The inverter starts
each day at the first step on which an input's open-circuit voltage reaches
`startup_voltage_v`, and runs while it produces. The DC the limits cost appears
as the `mppt_limits` stage of the
[PV loss waterfall](interpreting-results.md#pv-loss-waterfall), and where no
limit binds and no input holds strings on different curves the result equals
the aggregate run.

String-level energy needs, for each inverter that strings feed, the MPPT
voltage range, the start-up voltage (0 for none) and each used input's
`max_input_current_a`, and a wiring without structural errors (every
reference resolves, every module is strung once, and parallel strings match).
A battery beside several inverters must be AC-coupled; see
[Several inverters](#several-inverters).
It refuses to run otherwise rather than fall back to the aggregate model. Hard
limits such as an overvoltage do not stop it; they remain errors in the check.

When no point of the IV curve is both inside the range and under the current
limit, the input delivers nothing for that step. The static PVWatts losses,
including `mismatch` between modules, still apply: they scale each string's
current before the limits, except `availability`, which is time out of service
and applies after them. Later years reuse the
first year's limited production scaled by module degradation, so a limit that
binds in year 1 is assumed to bind as much later. Partial shading of single
modules and bypass diodes are modelled when strings carry `module_shading`
(see [Model shading module by module](../how-to/sky-model-and-horizon.md#model-shading-module-by-module)).
[How BREOS models PV modules](../modeling/pv-modules.md) explains the physics
and its limits.

### Several inverters

An inverter clips at its own nameplate and converts at its own part-load
point, so two inverters are not one inverter of their combined rating: an
east inverter that clips at noon cannot lend its surplus to a west one with
room to spare. With string-level energy, each inverter runs its own inputs,
its own `max_usable_dc_power_w` cap and its own start-up, and converts its
DC with its own nameplate, `inverter_efficiency` (the App's
`inverter_efficiency` when unset), `efficiency_curve` read at its own inputs'
voltage, and `temperature_derating`. Each draws its `night_consumption_w` on
the steps it receives no DC. Each can set its own `lifetime_years` (see
[Inverter replacement](#inverter-replacement)). Their AC outputs then add up into one energy
balance with the household's load, the grid and the tariff.

```toml
[[inverters]]
nominal_power_w = 3000
# ... the first inverter's limits and inputs

[inverters.ac_cable]
length_m = 15
cross_section_mm2 = 4
phases = 1
voltage_v = 230

[[inverters]]
nominal_power_w = 5000
# ... the second inverter's

[ac_cable]
length_m = 10
cross_section_mm2 = 10
phases = 3
voltage_v = 400
```

Each inverter may carry its own `ac_cable`, its run to the point where the
outputs join; `[ac_cable]` is then the run they share to the meter, and loses
on their summed output. With one inverter, its cable goes in either place,
not both. The `inverter` block of the PV loss waterfall lists each inverter's
year-1 DC input, clipping, conversion loss, cable loss, AC output and night
draw, and `parallel_mismatch` names each input by its inverter and MPPT. The
electrical check warns when an inverter's DC/AC ratio, its modules' STC power
over its nameplate, lies outside 0.8 to 1.6.

A battery beside several inverters must be AC-coupled
(`battery_coupling = "ac"`): it has its own inverter on the AC bus, which
every PV inverter's output can reach, and each PV inverter converts as in a
system without a battery. A DC-coupled battery sits behind one hybrid
inverter, so string-level energy with several inverters refuses it. The
daily-target planner (`smart_charging.mode = "daily_persistence"`) plans
through one PV inverter, so it is refused with several; `fixed_target` and
`discharge_only` work. Monte Carlo refuses several inverters. Aggregate energy
keeps treating several inverters as one of their combined nameplate, with
their nameplate-weighted efficiency, and refuses their curves, derating and
own cables.

### An inverter that does not charge the battery

A home that already has PV often keeps its old inverter when it adds a
hybrid inverter and a battery. The hybrid inverter measures the whole house
at the meter and discharges for it, but charges the battery only from its
own PV. Set `charges_battery = false` on the old inverter:

```toml
[[inverters]]
nominal_power_w = 3000
charges_battery = false   # the old inverter: serves the house, exports the rest
# ...

[[inverters]]
nominal_power_w = 5000     # the hybrid inverter
# ...
```

BREOS models the battery as AC-coupled (`battery_coupling = "ac"`), with
string-level energy so that each inverter has its own output. In each step
the old inverter's PV serves the house first. The battery then charges with
at most what is left of the hybrid inverter's PV, and the rest is exported.
The battery still serves the whole house. Grid charging stays blocked in a
step that exports any PV, as without the key.

Under a site export limit, the PV that charged the battery is never cut.
Each group of inverters gives up the same share of its AC that did not go
into the battery. Without battery charge, as with a full or retired battery,
that is the same share of every inverter's AC, as without the key.

A run is refused when:

- the battery is DC-coupled, or the inverters differ in the key without
  string-level energy;
- `smart_charging.mode = "daily_persistence"`;
- the battery is active and no inverter with strings has
  `charges_battery = true`, unless `smart_charging.mode = "fixed_target"`
  charges it from the grid toward a positive target.

A run without a battery is not refused, so a baseline or a sizing sweep at
0 kWh keeps the same inverters.

### DC cables

The flat PVWatts `wiring` loss (2 %) stands in for cable resistance. With
cable data, BREOS models the DC cables instead. Each `pv_strings` entry may
give `cable_length_m`, the one-way length of each of its strings' cables from
the array to the inverter input, and `cable_cross_section_mm2`. Give both on
every string or on none. `conductor` is `"copper"` by default, or
`"aluminium"`.

```toml
[[pv_strings]]
inverter = 0
mppt = 0
array = 0
modules = 7
cable_length_m = 15
cable_cross_section_mm2 = 4

[electrical_environment]
min_design_temp_c = -5
max_ambient_temp_c = 40
conductor_temp_c = 40
```

Each string's cable has two conductors, out and back, so its loop resistance
is ρ(T) × 2 × length / cross-section. The resistivity at 20 °C and its
temperature coefficient are the material's: annealed copper per IEC 60028,
aluminium per IEC 60889. `electrical_environment.conductor_temp_c` is the
conductors' operating temperature. When it is not stated, 50 °C is assumed,
the temperature PVsyst evaluates wire resistivity at by default, and the
result reports the assumption. A cable manufacturer's flexible, tinned
conductors measure somewhat above the material's resistance for the nominal
cross-section, so the model is the lower bound of a real cable's loss.

The cables then replace the default `wiring` loss, which becomes 0. A
`pv_loss_overrides.wiring` you state stays, for the AC wiring that is not
yet modelled. With aggregate energy, each string loses I²R at its array's
maximum power current, as PVsyst evaluates array wiring. With
[string-level energy](#string-level-energy), the cable is a series resistance
between the string and the input: the input sees the string's voltage less
the cable's drop, so the cable moves the operating point and can push it out
of the MPPT window, and the loss follows from the IV curve. The two agree to
within a few hundredths of the loss. The loss appears as the `dc_wiring` stage
of the [PV loss waterfall](interpreting-results.md#pv-loss-waterfall), and
`electrical.dc_wiring` reports each string's resistance and the share of its
STC power its cable dissipates.

### Inverter efficiency curve

By default the inverter converts DC to AC on the PVWatts part-load curve,
scaled to `inverter_efficiency`. An inverter in `inverters` may carry its
measured curve instead: efficiency against AC output, at one to three DC
voltages. This is the shape of the CEC test data and of a PVsyst OND file.

```toml
[inverters.efficiency_curve]
output_fraction = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
voltages_v = [250, 400, 550]
efficiency = [
    [0.950, 0.966, 0.971, 0.974, 0.973, 0.970],
    [0.955, 0.970, 0.975, 0.978, 0.977, 0.975],
    [0.948, 0.965, 0.971, 0.975, 0.975, 0.973],
]

[inverters.temperature_derating]
ambient_temp_c = [40, 50, 60]
max_output_fraction = [1.0, 0.85, 0.6]
```

The numbers above show the shape only; take yours from the manufacturer's
datasheet or test report. `output_fraction` is the AC output over the
nameplate, and each `efficiency` row belongs to the DC voltage in
`voltages_v` at the same position. Efficiency is linear in output between the
points. Below the first point the inverter loses that point's loss in watts,
its self-consumption, and above the last it keeps that point's efficiency.
Each segment is solved exactly in both directions, so dispatch sizes and
delivers against the same curve. Aggregate energy reads the curve at its
middle row, the nominal voltage of a three-row curve. String-level energy
reads it, between the rows, at each step's operating DC voltage: the voltage
each MPPT input runs at, after its window and current limits, weighted by
the power it delivers. A step without PV, when only the battery discharges,
reads the row of the strings' STC maximum power voltage, weighted by their
STC power. With a DC-coupled battery the curve applies to PV and battery
discharge alike, as they share the inverter; beside an AC-coupled battery it
is the PV inverter's alone, and the battery inverter keeps its PVWatts curve.
`inverter_efficiency` is then not used for the conversion.

`temperature_derating` caps the AC output in hot ambients: the allowed
output as a fraction of the nameplate at each ambient, linear between the
points and held beyond them. The ambient is the weather's air temperature,
for an inverter outdoors, or `electrical_environment.inverter_ambient_temp_c`
when you state it, for one indoors. The efficiency curve and the part-load
ratio stay on the nameplate, so below the cap the conversion is the same as
without derating. DC above what the cap needs is clipped;
a DC-coupled battery may still store it, an AC-coupled one cannot. With several inverters, both keys need
string-level energy, which applies each to its own inverter. The planned
charging targets of `daily_persistence` are chosen on one row, the row of
the strings' STC maximum power voltage with string-level energy, and the
full rating; dispatch then applies the per-step row and the derating.

`night_consumption_w` is what the inverter draws from the AC bus while it
converts nothing: a step with no PV DC and, with a DC-coupled battery, no
battery charge or discharge. Beside an AC-coupled battery the PV inverter
draws on every step without PV DC, whatever the battery does.
Take it from the datasheet; unset, it is not modelled. The results frame
reports the whole draw as `Inverter_Night_Consumption`. With several
inverters, PV AC surplus after the house load serves the draw before AC
battery charging or export. Only the uncovered part adds to
`Import_From_Grid` and the import cost; the battery never serves the draw.
The planned charging targets are chosen without it. Aggregate energy adds
the stated values up, and string-level energy has each inverter draw its
own on the steps it receives no DC. Single-inverter results are unchanged.

### AC cable

`[ac_cable]` models the cable from the inverter to the meter. Its loss is I²R
on the inverter's AC output, so it grows with the square of the output. With
a DC-coupled battery it applies to PV and battery discharge alike; beside an
AC-coupled battery it carries the PV inverter's output, including the AC it
sends the battery.

```toml
[ac_cable]
length_m = 20
cross_section_mm2 = 6
phases = 3
voltage_v = 400
```

`length_m` is one-way and `cross_section_mm2` each conductor's. With
`phases = 1`, `voltage_v` is line to neutral and two conductors carry the
current; with 3, it is line to line and three do. `conductor` is copper by
default, `power_factor` 1, and `conductor_temp_c` 50 °C when unstated, which
the result reports as assumed. A cable that would lose more than 50 % at the
rated AC power is refused. Grid charging through the same cable is not
charged. Without `[ac_cable]` the AC side has no cable loss beyond any
`wiring` loss you keep (see [DC cables](#dc-cables)). With several inverters
it is the run they share; see [Several inverters](#several-inverters).

## Sky-diffusion (transposition) model

To compute plane-of-array (POA) irradiance, BREOS transposes the horizontal
irradiance components (GHI/DHI/DNI) onto the tilted module surface using a
*sky-diffusion* (transposition) model. The default, `"perez"`, captures
circumsolar and horizon brightening, as PVWatts, SAM and PVsyst do.
`"isotropic"` treats diffuse sky radiance as uniform. It is simple and robust,
but it underestimates POA on clear days, and over a full year it gives a few
percent less POA than Perez at mid-latitude sites. Set `transposition_model`
to any of:

`isotropic`, `klucher`, `haydavies`, `reindl`, `king`, `perez` (default),
`perez-driesse`.

Before 0.9.0 the default was `isotropic`, with `diffuse_iam = "none"`. To
reproduce results from an earlier version, set both:

```python
breos.App({
    "location": "porto",
    "n_modules": 10,
    "annual_consumption_kwh": 4000,
    "transposition_model": "isotropic",
    "diffuse_iam": "none",
})
```

The extra inputs the anisotropic models need (extraterrestrial DNI and, for
the Perez variants, relative airmass) are derived internally from the time
index and solar position, so no additional weather columns are required. All
models are provided by
[`pvlib.irradiance.get_total_irradiance`](https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.irradiance.get_total_irradiance.html).

### Ground reflectance (albedo)

Every transposition model adds a ground-reflected diffuse component, which
depends on how reflective the ground around the array is. By default BREOS
uses pvlib's 0.25 albedo. If you know your site, set it explicitly — either a
numeric `albedo` (0-1) or a named `surface_type` that pvlib maps to an albedo
(`"snow"` ≈ 0.65, `"sea"`, `"grass"`, `"sand"`, `"urban"`, …). Set one or the
other, not both. A snowy or sandy foreground can add a few percent to annual
POA on tilted arrays.

```python
breos.App({
    "location": "berlin",
    "n_modules": 10,
    "annual_consumption_kwh": 4000,
    "transposition_model": "perez",
    "surface_type": "snow",     # or: "albedo": 0.65
})
```

### Perez coefficient set

The `perez` model uses an empirically fitted coefficient set. `model_perez`
selects it (default `"allsitescomposite1990"`); the other sets are
location/era-specific fits from the Perez papers and are only consulted when
`transposition_model = "perez"`.

## Cost and emissions presets

Built-in presets are packaged with BREOS; [Packaged options](options.md)
lists them, and `configs/examples/` has runnable configs that use them.
Pass the key, then use the optional `costs` table for project-specific values.
Explicit overrides win over the named preset; preset values win over
{py:class}`~breos.economics.CostParams` defaults:

```python
breos.App({
    "location": "porto",
    "n_modules": 10,
    "annual_consumption_kwh": 4000,
    "cost_preset": "residential_pt",
    "costs": {
        "electricity_cost": 0.22,
        "storage_cost_per_kwh": 425.0,
    },
    "emissions_country": "PT",
})
```

TOML uses a dedicated table:

```toml
cost_preset = "residential_pt"

[costs]
electricity_cost = 0.22
storage_cost_per_kwh = 425.0
```

The accepted keys follow the packaged cost-catalogue names; the
[key reference](config-reference.md#costs) lists them with their defaults.
Unknown keys and negative or non-finite values are rejected before simulation.

The inverter price depends on the battery's coupling:

| System | PV inverter | Battery inverter |
|---|---|---|
| PV only | `inverter_cost_per_kw_simple` | none |
| `battery_coupling = "dc"` with a battery | `inverter_cost_per_kw_hybrid` | none; the hybrid inverter serves both |
| `battery_coupling = "ac"`, battery or not | `inverter_cost_per_kw_simple` | `battery_inverter_cost_per_kw` × its AC rating, with a battery |

Each price is per kW of the inverter's AC rating. `battery_inverter_cost_per_kw`
has no default: an AC-coupled battery without it is refused before
simulation. Set it to 0 when another price, such as `storage_cost_per_kwh`,
already includes the inverter. A replacement prices the pack at
`storage_cost_per_kwh` and, for an AC-coupled battery, its inverter at the
year-0 price, since the two are replaced together. Set
`battery_replacement_cost` to give the whole price of one replacement
yourself, for example the pack alone when you expect to keep the inverter.
`replacement_cost_learning` lowers the pack's price, not the inverter's. The
terminal health credit always values the pack alone.

A battery's price has a fixed part too. `installation_cost_battery` is paid
once, at the start. A replacement does not repeat it; its own fixed part, such
as labour, is `battery_replacement_cost_fixed`, 0 by default:

| Price | Paid at the start | Paid at each replacement |
| --- | --- | --- |
| `storage_cost_per_kwh` × capacity | yes | yes, lowered by `replacement_cost_learning` |
| `installation_cost_battery` | yes | no |
| `battery_replacement_cost_fixed` | no | yes |

`battery_replacement_cost` replaces the whole last column.

Part of an inverter's price does not depend on its size. `inverter_cost_fixed`
adds an amount for each PV or hybrid inverter, and `battery_inverter_cost_fixed`
for an AC-coupled battery's own inverter. Both are 0 by default:

```toml
[costs]
inverter_cost_per_kw_simple = 48.37
inverter_cost_fixed = 250.0
inverter_replacement_labour = 180.0  # see Inverter replacement
```

A system has one inverter, or one for each entry of `[[inverters]]`. Each
microinverter is an entry, so give the price of one unit.

### Prices that depend on the size

A large battery costs less per kWh than a small one. Five prices per unit also take
a list of `[size, price]` pairs:

| Key | Size |
| --- | --- |
| `storage_cost_per_kwh` | nominal battery capacity, kWh |
| `installation_cost_per_kwp` | PV modules, kWp |
| `inverter_cost_per_kw_hybrid`, `inverter_cost_per_kw_simple` | AC rating of all PV or hybrid inverters, kW |
| `battery_inverter_cost_per_kw` | AC rating of the battery's own inverter, kW |

```toml
[costs]
storage_cost_per_kwh = [[50, 500], [200, 375], [1000, 300]]
```

- Between two sizes the price follows a power law, a straight line when both axes are
  logarithmic. 100 kWh costs 433 per kWh here. Below the first size and above the last
  one, the nearest price holds.
- Sizes must rise, and a larger size must not cost less in total than a smaller one.
- BREOS reads each price once, at the size of the system. A replacement pays the same
  price per kWh. In a sizing search each design pays the price of its own size.
- `provenance.economics.size_prices` in the result gives the size and the price used. The
  table of a search has a column `Projected_Unit_Price_<key>` for each list.
- In a [sweep](../how-to/parameter-sweep.md), put each list in a list of its own:
  `storage_cost_per_kwh = [400, [[50, 500], [200, 375]]]` runs one price and one list.

No preset has such a list: BREOS has no public source that is good enough for
prices between 50 and 500 kWh. [Enter a quote for a business](../how-to/business-quote.md)
shows how to use your own offers.

### Inverter replacement

The PV or hybrid inverter is bought again every `inverter_lifetime_years`,
15 by default, at its year-0 price with inflation:

```toml
inverter_lifetime_years = 12        # whole years
# inverter_lifetime_years = "never"  # leave inverter replacements out
```

- A swap happens at the end of the year and is discounted from then.
- There is no swap when less than one project year would be left: with the
  default life, a 15-year study pays for none and a 16- to 30-year study pays
  for one.
- BREOS gives no credit for the life an inverter has left at the end. A
  20-year study pays in full for an inverter that serves 5 of its 15 years.
- The price is the inverter price per kW times the AC rating, plus
  `inverter_cost_fixed`. Each of several `[[inverters]]` pays for its own
  rating and its own fixed price, and can set its own `lifetime_years`.
- `inverter_replacement_labour` adds the work of each replacement, 0 by
  default. Every inverter pays it, also when two are replaced in one year, and
  it rises with `inflation_rate`. The first installation does not pay it.
- An AC-coupled battery's inverter is replaced with the battery. Set
  `battery_inverter_lifetime_years`, whole years or `"never"`, to replace it
  on its own instead: a battery replacement then pays for the pack alone, and
  a battery that has been retired gets no new inverter. Only an inverter
  replaced on its own pays the labour.
- Vehicle chargers are not replaced.
- `replacement_cost_learning` is for batteries and does not lower it.

The result reports `inverter_replacements`, counting each inverter, and
`inverter_replacement_cost_t0_prices`, and each `financial` row has its
`cost_inverter_replacement`; both include the labour. An inverter with a price
and labour of 0 costs nothing to replace and is not counted. `App.revalue` can change the two top-level lifetimes
without a new simulation, except in a run with
`battery_replacement_decision = "economic"`, where new prices can change the
decisions. The optimizer takes `[financials] inverter_lifetime_years` and
`[battery] inverter_lifetime_years`.

For full control, build a {py:class}`~breos.economics.CostParams` and
{py:class}`~breos.emissions.EmissionsParams` yourself and call the lower-level
functions documented in the [Cost and emissions API](../api/cost-analysis.md).

### A PV price per installed kWp

Offers and surveys usually price a whole installed PV system. To enter such a
price, set the costs per module to 0 and use two keys. BREOS prices the
inverter apart, because it is replaced during the project, so leave it out of
the price per kWp. A system quoted at 5706 plus 1760 per kWp, of which 40 per
kWp is the inverter:

```toml
[costs]
installation_cost_pv = 5706         # once, if there are modules
installation_cost_per_kwp = 1720    # 1760 less the inverter
module_cost_per_w = 0
installation_cost_per_module = 0
other_cost_per_module = 0
```

## Currency

A run has one currency, an ISO 4217 code such as `EUR`, `USD` or `GBP`. Every
money input is read in it and every money output is reported in it. BREOS
does not convert between currencies and does not check whether prices are
realistic; it checks that every amount is labelled with the run's currency.

The run's currency is the top-level `currency` key, else the `[tariff]`
or `[[tariff_option]]` `currency`, else `EUR`. Each bundled cost preset is in the currency of its
country: `cost_preset = "residential_ch"` needs `currency = "CHF"`. The
{py:class}`~breos.economics.CostParams` defaults are in EUR, so a run in
another currency without a preset gives its own costs:

```toml
currency = "USD"

[costs]
electricity_cost = 0.18
electricity_sold_cost = 0.05
daily_power_cost = 0.40
module_cost_per_w = 0.30
inverter_cost_per_kw_hybrid = 150
inverter_cost_per_kw_simple = 80
storage_cost_per_kwh = 450
installation_cost_per_module = 300
installation_cost_battery = 600
other_cost_per_module = 40
maintenance_cost_per_panel = 12
```

- A cost preset in another currency than the run's is an error. BREOS never
  relabels a preset as another currency.
- In a run whose currency is not EUR, every cost the run prices with whose
  default is not zero must be set under `[costs]`. The error names the keys
  that are missing. A PV-only run does not need the battery costs, and a run
  with a `[tariff]` does not need the flat prices, which the tariff replaces.
  Defaults of zero, such as `land_cost`, are zero in any currency and need
  not be set.
- `[tariff]` and `[reference_tariff]` state their `currency`, which must be
  the run's. A smart-charging `wear_cost_per_kwh` is in the run's currency.
- Results record the currency in `provenance.currency`. The sweep CSV, the
  Monte Carlo CSVs and a written cost projection have a `currency` column,
  and plots label money with it.
- The optimizer takes the same top-level `currency` key. Its
  `constraints.budget` defaults to 10000 EUR, so a run in another currency
  sets it; see [Optimization](optimization.md).
- `App.revalue` can move a run to another currency, but only with every
  money input restated in it, because it changes a table only in the keys
  you give. Restate each non-zero key the run set under `[costs]`, a
  non-zero `battery_replacement_cost`, and each non-zero `import_prices`, `export_prices`, `fixed_charge_per_day` and
  `annual_network_credit` amount of a `[tariff]` or `[reference_tariff]` the
  run keeps, and a `support` list or `loan.amount` stated in money, or set it to None to remove it; a new `currency` label alone is
  refused. The cost preset must be removed or one in the new currency. A
  run with a non-zero smart-charging `wear_cost_per_kwh` cannot change
  currency this way; build a new App.

## Time-of-use tariffs

A `[tariff]` table prices energy by period instead of at one flat rate. It
names a bundled schedule, which fixes the periods in local civil time, and
you give the prices, which BREOS does not bundle:

```toml
[tariff]
schedule = "pt_mainland_2026_daily_bi"   # see the schedule list in the Tariffs API page
currency = "EUR"
import_prices = { peak = 0.28, off_peak = 0.11 }
export_prices = { all = 0.027 }
fixed_charge_per_day = 0.25              # optional, default 0
# study_date = 2027-07-01                # needed for a 2027 schedule on an earlier simulated year
```

- Every period of the schedule needs an import and an export price, or an
  `all` price for every period. A period the schedule does not have is an
  error; there is no fallback to another schedule. A custom schedule with
  month seasons is priced by season instead: each season's table prices the
  periods that season's rules use, or gives `all`, and pricing a period the
  season never uses is an error.
- Instead of `schedule`, you can define `[tariff.custom_schedule]` inline.
  Set `identifier`, `version`, `timezone`, `cycle`, `periods`, and one or
  more `[[tariff.custom_schedule.rules]]` tables. Do not set both schedule
  forms. The rules must cover every day type and season exactly once, and
  each rule's intervals must cover the whole local day without gaps or
  overlaps. See [Custom App schedules](../api/tariffs.md#custom-app-schedules)
  for a complete example.
- A custom schedule can name calendar-month `seasons`, such as quarters,
  instead of the standard/DST seasons. Its rules then select a season by
  name, and each price list may give a table of period prices for every
  season. See [Month seasons](../api/tariffs.md#month-seasons).
- `currency` is the ISO 4217 code of the prices. It sets the run's currency
  unless the top-level `currency` key does, which it must then equal. BREOS
  does not convert; see [Currency](#currency).
- Holidays of a custom schedule are optional and explicit. The
  `[tariff.custom_schedule.holidays]` table needs `day_type`, the day type
  holidays follow, and either `dates`, which maps each covered year to its
  dates, or `calendar = "pt_national"`, Portugal's mandatory national
  holidays computed for any year from 2004. With `dates`, provide the
  complete calendar you intend for each year the simulation can use. A run in
  a year absent from that map fails rather than guessing or reusing dates.
  The bundled `es_2_0td` carries Spanish national holidays for 2026 only.
- The schedule must be defined in the location's timezone, and the
  resolution fine enough for its boundaries. Of the bundled schedules, only
  `pt_mainland_2026_daily_bi` and `es_2_0td` run at hourly resolution; the
  others need `resolution = "15min"`. See the boundary-step column in
  [Bundled schedules](../api/tariffs.md#bundled-schedules).
- A tariff replaces the flat `costs.electricity_cost`,
  `costs.electricity_sold_cost` and `costs.daily_power_cost`, so setting
  those as well is an error. CAPEX, O&M and replacement costs still come from
  the cost preset or `[costs]`, in the same currency.
- Without [`[smart_charging]`](#smart-charging) the dispatch does not
  change: the battery still maximises self-consumption, and the tariff
  changes only what the energy costs. Each year row records its import
  cost, export revenue, no-system import cost and fixed charge at year-1
  prices; the projection escalates and discounts them as it does flat prices.
- Every project year replays the start-year calendar, so weekdays and
  holidays do not advance; provenance records this as
  `calendar_policy = "replay_start_year"`, with the schedule, prices and
  their hashes.

Monte Carlo prices every trajectory with the same tariff. Projected
optimization accepts the same tariff table in its nested config; see
[Optimization](optimization.md#price-a-design-with-a-time-of-use-tariff).
To compare several offers, see {doc}`Simple, bi-hourly and tri-hourly tariffs <../gallery/tariffs/plot_09_which_tariff>`.
To let the home change between them, see
[Take the cheapest tariff each year](#take-the-cheapest-tariff-each-year).

## Change the tariff in a later year

`[[tariff_change]]` moves the system to another tariff from a project year on.
For example, a home can leave a time-of-use tariff when its battery is old:

```toml
[[tariff_change]]          # one table for each change
from_year = 11             # the first year on the new tariff
smart_charging = { mode = "disabled" }

[tariff_change.tariff]
currency = "EUR"
import_prices = { all = 0.16 }
export_prices = { all = 0.05 }
fixed_charge_per_day = 0.30
```

- The table `tariff` takes the keys of `[tariff]`. Without a schedule it is one
  flat price, and so is the first `[tariff]` of such a run. The run needs one for
  the years before.
- State the prices at year-1 prices, as in `[tariff]`. BREOS raises them with
  the same yearly rates up to the year in which they are paid.
- The import and export prices, the fixed charge and the annual network credit
  all change.
- Smart charging names the periods of a tariff. When the battery used it until
  then, the change must say what happens next: another `smart_charging` table,
  or `mode = "disabled"` for self-consumption only.
- The household without the system does not change its tariff. It pays
  `[reference_tariff]`, or else `[tariff]`, in every year. Runs with different
  changes are therefore compared with the same household. When every household
  must leave the tariff, for example because it is withdrawn, the savings
  include the difference between the old and the new prices.
- The year is yours to choose. It does not follow the replacement or the
  retirement of the battery.
- {py:meth}`App.revalue <breos.App.revalue>` simulates the run again. The result
  lists the changes in `provenance.tariff_changes`.
- `daily_persistence`, export from storage, a vehicle, a `[period]` window,
  Monte Carlo, the optimizer, energy communities and `--restart-file` do not
  support it yet.

## Take the cheapest tariff each year

A home can move to another tariff when it pays less there. `[[tariff_option]]`
lists the offers, and BREOS bills each project year at the cheapest:

```toml
[[tariff_option]]          # one table for each offer
name = "simple"
currency = "EUR"
import_prices = { all = 0.195 }
export_prices = { all = 0.05 }
fixed_charge_per_day = 0.30

[[tariff_option]]
name = "bi-hourly"
until_year = 10            # no longer on offer from year 11
schedule = "pt_mainland_2026_daily_bi"
currency = "EUR"
import_prices = { peak = 0.231, off_peak = 0.121 }
export_prices = { all = 0.05 }
fixed_charge_per_day = 0.30
```

A complete file is `configs/examples/cheapest-tariff.toml`.

- An offer takes the keys of `[tariff]`, except `price_file`. Without a schedule
  it is one flat price.
- `from_year` and `until_year` are the first and the last project year in which
  the home can take the offer. Without them it can in every year. Each year needs
  at least one offer.
- State the prices at year-1 prices, as in `[tariff]`. BREOS compares the bills at
  the prices of their own year. The import and export prices can rise at different
  rates, so the cheapest offer can change with the years.
- The bill is the import and the fixed charge, less the export and the annual
  network credit. With equal bills the home keeps the offer of the year before, or
  takes the first in the list when that offer is not one of them.
- The home without the system also takes its cheapest offer. It can differ from
  that of the home with the system. A `[reference_tariff]` keeps the home without
  the system on one tariff instead. **List only offers that both homes can sign.**
  BREOS does not check who is eligible. An offer only for homes with PV needs a
  `[reference_tariff]` beside it.

The result has the offer of each year in `tariff_by_year` and
`reference_tariff_by_year`, and the bills of every offer in
`provenance.tariff_options`. These bills are for electricity in one year, at the
prices of that year. They leave out the investment, the maintenance and the
replacements.

These are the lowest bills possible, not a forecast. They belong to a home that
knows each year in advance and changes for free on its first day. A real home
decides from the readings of the last year, and a contract can have a minimum
term or an exit fee. A bill below zero is money received for export. It does not
mean that the system has paid itself back.

The battery runs on self-consumption, which does not look at prices.
`[smart_charging]`, `[tariff]`, `[[tariff_change]]`, export prices for storage, a
vehicle, a `[period]` window, `battery_replacement_decision = "economic"`, Monte
Carlo, the optimizer, energy communities and `--restart-file` do not support
`[[tariff_option]]` yet. `smart_charging.mode = "disabled"` is accepted. {py:meth}`App.revalue <breos.App.revalue>` simulates the
run again.

## Support and loans

BREOS assumes that the owner pays the whole system on day one and gets no
support. `[[support]]` adds a grant, a refund or a tax credit, and `[loan]` a
loan:

```toml
[[support]]            # one table for each scheme
share = 0.30           # of the investment; or amount = 2000.0
cap = 3000.0           # optional
paid_in_years = [2]    # 0 (the default) is day one; [1, 2, 3] pays equal parts

[loan]
share = 0.80           # of the investment; or amount = 6000.0
rate = 0.0432          # effective rate for one year
years = 10
```

- They change no existing result. `npv_savings`, `payback_year`, `lcoe_per_kwh`
  and `total_investment` stay without support and loan. The values with them
  stand beside, as `financed_npv` and the fields listed under
  [Support and loans](interpreting-results.md#support-and-loans).
- Support is paid on day one or at a year end, in equal parts. It is fixed on
  day one and does not grow with inflation. It covers the first purchase, not
  a later battery replacement.
- The loan has equal payments at each year end, the first one year after day
  one. The debt left when the project ends is repaid then, without a fee.
- A bank that asks for monthly payments quotes a yearly rate: use its effective
  rate, not the monthly rate times 12. Yearly payments cost a little more
  interest than monthly ones.
- The support can be at most the investment, and so can the support on day one
  and the loan together. A refund paid later can come on top of a loan for the
  whole invoice.
- {py:meth}`App.revalue <breos.App.revalue>` and `breos sweep` price other
  support or loans without a new simulation, for example `loan.rate`. A run with
  `battery_replacement_decision = "economic"` is simulated again. A new `support`
  list replaces the old one whole.
- Monte Carlo takes them too; see
  [Support and loans in a study](monte-carlo.md#support-and-loans-in-a-study).
- A sizing search takes them; see
  [Size a system with support and a loan](optimization.md#size-a-system-with-support-and-a-loan).
- Energy communities do not take them yet.

## Tax on export income

In some countries a household pays income tax on what it earns with its export.
BREOS counts the whole income unless you set the tax:

```toml
[export_tax]
rate = 0.30          # on one unit of taxable income
free_income = 400    # a year, in the currency of the run; 0 by default
```

Each year the tax is `rate` times the export income above `free_income`. It raises the
yearly cost of the system, so it is in the savings, the payback and the yearly return,
and the financial rows show it as `export_tax`. The LCOE does not change, since it
does not count the export income either.

- `rate` depends on your other income. Where only a part of the export income is
  taxable, multiply by that part: 22 % on 85 % of the income is `0.187`.
- `free_income` does not grow with inflation, while the export income does if
  `sell_price_inflation` is above 0.
- The tax covers all export income of the year: from PV and from the battery, without
  deducting any cost.
- [Economic replacement](#deciding-replacement-on-economics), the
  [cheapest tariff](#take-the-cheapest-tariff-each-year), the optimizer and Monte Carlo
  take it into account. Smart charging with a daily plan does not.
- A vehicle, energy communities and `[period]` do not take it.

No cost preset sets a tax. These are rules for households that we read in December
2026. They are not tax advice: check the rule that applies to you.

| Country | Without tax, a year | Above it |
|---|---|---|
| Denmark | [7000 DKK for each owner](https://skat.dk/borger/bolig-og-ejendomme/solceller-og-andre-vedvarende-energianlaeg/skat-af-solceller-og-andre-vedvarende-energianlaeg) | 60 % of the excess is taxable income |
| Ireland | [400 EUR for each person on the bill](https://revenue.ie/en/tax-professionals/tdm/income-tax-capital-gains-tax-corporation-tax/part-07/07-01-44.pdf); 600 EUR announced for 2027 | The excess is taxable income |
| Italy | [No limit found](https://www.gse.it/servizi-per-te/fotovoltaico/ritiro-dedicato/regolazione-economica-del-servizio) | All of it is taxable income |
| Norway | [15 000 NOK for each home](https://www.skatteetaten.no/en/person/taxes/get-the-taxes-right/property-and-belongings/houses-property-and-plots-of-land/sale-of-surplus-power-from-your-own-home-or-holiday-home/) | 22 % on 85 % of the excess |
| Portugal | [1000 EUR, up to 1 MW](https://info.portaldasfinancas.gov.pt/pt/informacao_fiscal/codigos_tributarios/cirs_rep/Pages/irs12.aspx) | The excess is taxable income |
| Sweden | [40 000 SEK for each home](https://www.skatteverket.se/privat/fastigheterochbostad/mikroproduktionavfornybarelprivatbostad.4.12815e4f14a62bc048f41a7.html), shared with its rent income | The excess is taxed as capital income |

Germany exempts systems of homes [up to 30 kWp](https://www.gesetze-im-internet.de/estg/__3.html),
and France [up to 3 kWp](https://www.service-public.gouv.fr/particuliers/vosdroits/F36490/1?idFicheParent=F31487).

## Hourly prices from a file

A contract with market prices has another price in each hour. `tariff.price_file`
reads them from a CSV file, in place of a schedule and period prices:

```toml
[tariff]
currency = "EUR"
price_file = "prices-2025.csv"
fixed_charge_per_day = 0.45

[smart_charging]                 # optional: charge in cheap hours
mode = "daily_persistence"
grid_charge_efficiency = 0.95    # with a DC-coupled battery
```

```text
date,import_price_per_kwh,export_price_per_kwh
2025-01-01T00:00:00+00:00,0.1834,0.0612
2025-01-01T01:00:00+00:00,0.1790,0.0587
```

- State what the household pays and receives per kWh, with taxes, network charges
  and the margin of the supplier. The market price alone gives a wrong bill.
- Each row is the start of an hour or of a quarter hour, with its UTC offset. The
  file needs every interval of the simulated year once, in order. Both hours of
  the autumn clock change are in it. `start_date` sets the simulated year, and
  BREOS does not use prices of another year.
- An hourly price serves the four steps of a 15-minute run. Quarter-hour prices
  need `resolution = "15min"`.
- Every project year repeats these prices, raised as all prices are. A year with
  unusual prices therefore shapes the whole project: compare files of several
  years.
- Without `[smart_charging]` the battery covers the load as always, and the prices
  change only the bill. With `mode = "daily_persistence"` BREOS plans each hour of
  the next day at local midnight: charge from the grid, hold, or serve the load.
  It knows the prices of that day, and prepares for the PV and the load of the last
  ten days at once; see [A plan for each hour](#a-plan-for-each-hour). The other
  modes follow named periods and do not work here.
- Prices can be negative. BREOS still exports PV at a negative price, and the
  household pays for it.
- A typical weather year has no link with the prices of a real year: cheap sunny or
  windy hours do not fall on the sunny days of the simulation. Prefer the weather
  of the same year, for example `weather_provider = "nasa-power"` with
  `weather_year = 2025`.
- `provenance.tariff.price_file` records the hash of the file. `App.revalue` takes
  another file, and simulates the run again when the battery follows the prices.
  It keeps the prices that the run read: after you edit the file, build a new App.
- Monte Carlo, the optimizer, energy communities, a vehicle and `--restart-file` do
  not support it yet.

## Estimated battery residual value

At the end of the project, BREOS can estimate the installed battery's
residual value by scaling its replacement cost by the fraction of capacity
health remaining above the replacement threshold. This assumes the value
declines linearly with that fraction. The discounted estimate is reported
beside the NPV excluding residual value; it does not estimate resale
proceeds. The table and the result fields keep their names,
`[terminal_value]` and `terminal_health_credit*`:

```toml
[terminal_value]
basis = "battery_health_fraction"
```

The default `basis = "none"`, also used when the table or key is omitted,
leaves the residual value out. No other keys are accepted. It inherits
`battery_eol_percentage` and the resolved full price of a new pack,
including cost overrides; there is no separate threshold or price.

With final SOH fraction `h` and replacement threshold `h*`, the fraction is
`clip((h - h*) / (1 - h*), 0, 1)`. SOH is measured after the last step's
aging, terminal cycle finalization and any replacement. A fresh pack is
valued at the full replacement price; at or below threshold it is valued at
zero. Inputs must be finite and `h* < 1`. For example, a pack at 90 % SOH
with an 80 % threshold is valued at half the replacement price. That is half
of the capacity-health margin, not necessarily half of the pack's remaining
service life or market value: degradation can be nonlinear, and capacity
health omits resistance-related limits.

With a [used replacement](#a-used-battery-as-the-replacement) of health `h_r`,
the price is `battery_replacement_cost` and the fraction is
`clip((h - h*) / (h_r - h*), 0, 1)`: a battery as healthy as the used one is
worth its price, and a healthier one no more than that. An AC-coupled battery
then needs `battery_inverter_lifetime_years`, so that the price is the battery
alone.

The nominal residual value at exactly project time `T` is the fraction times the
replacement price `C0 × (1 + inflation_rate)^T ×
(1 - replacement_cost_learning)^T`. The present value divides it by
`(1 + discount_rate)^T`. This is the existing replacement-outlay
convention with a t = 0 price and exponent T, rather than the T − 1
escalation used for annual energy prices. PV modules, the inverter and
stored energy are excluded.

Only the pack present at the end is valued. Every replacement outlay
remains, and replacement policy is unchanged. If
`battery_allow_terminal_replacement = false` or
`battery_replacement_min_remaining_years` skips a late swap, the old pack
remains and earns zero at or below threshold. Enabled PV-only and
zero-capacity runs explicitly report zero. A partial `[period]` run keeps
all lifetime credit fields null.

App reports the three residual-value fields beside the NPV excluding
residual value. `App.revalue` can enable, disable or reprice the estimate using retained
final health without simulating again for it. Monte Carlo computes it for
each trajectory before aggregation. Projected optimization accepts but
ignores this table, reports no adjusted values for evaluated designs and
continues ranking on the NPV excluding residual value. Cashflows, paybacks,
LCOE, emissions, dispatch and aging exclude it and stay unchanged. See
[Residual value in the results](interpreting-results.md#estimated-battery-residual-value).

## No-system reference tariff

The savings of a system are measured against the household without it. By
default that household pays the system's own prices: the `[tariff]`, or the
flat `costs` prices, and the same fixed charge. A `[reference_tariff]` prices
the household without the system on its own tariff instead, for example the
offer it has today while the system runs on a time-of-use offer:

```toml
[reference_tariff]
schedule = "pt_mainland_2026_daily_bi"   # or custom_schedule, or neither for one flat price
currency = "EUR"
import_prices = { peak = 0.2310, off_peak = 0.1210 }
fixed_charge_per_day = 0.30              # required; use 0 for no fixed charge
# import_price_escalation = 0.03         # optional, default the system's import escalation
```

- The no-system cost of each year is the whole household load at the
  reference import prices, plus the reference fixed charge, both escalated at
  `reference_tariff.import_price_escalation`. Without that key they escalate
  at the system's import escalation: `import_price_escalation` or, when that
  is unset, `inflation_rate`. An explicit `0` keeps the reference prices
  constant.
- The reference has no export prices: the household without a system exports
  nothing.
- `fixed_charge_per_day` is required. Set it to the fixed charge the household
  pays without the system, or explicitly to `0` when there is no fixed charge.
- Without `schedule` or `custom_schedule` the reference is one flat price,
  `import_prices = { all = <price> }`, and takes no `boundary_policy` or
  `study_date`. With a schedule, the prices follow the `[tariff]` rules:
  every period priced, or `all`, a schedule in the location's timezone, and a
  resolution fine enough for the schedule's boundaries. A custom schedule
  with calendar-month `seasons` also accepts prices per season and period,
  such as `import_prices = { q1 = { peak = 0.30, off_peak = 0.12 }, ... }`.
  Price every season and exactly the periods its rules use, or give `all`
  within that season. Bundled, DST-season and flat references take prices
  per period only. See [month seasons](../api/tariffs.md#month-seasons).
- The reference can be set with or without a `[tariff]`. Its `currency` must
  be the run's currency: `currency`, else the `[tariff]` currency, else EUR.
  BREOS does not convert.
- The reference never changes the dispatch, and the costs with the system do
  not change. Every project year replays the start-year calendar, as the
  system tariff does. A `[period]` run bills the reference fixed charge on the
  window's civil days.
- `App.revalue` re-prices a reference that is added, changed or removed. It
  does not simulate again for the reference, also under `daily_persistence`.
- Monte Carlo prices the sampled load of each trajectory at the reference, so
  the costs with and without the system stay paired. Projected optimization
  accepts the same table in its nested config, and its NPV objective is the
  saving against the reference.

Results gain `provenance.reference_tariff`, with the schedule, prices, fixed
charge, calendar policy and the escalation used, and the month partition
`seasons` when configured. The no-system cost
components are reported with or without a reference; see [Year-1 money
keys](interpreting-results.md#year-1-money-keys). BREOS does not choose the
cheapest offer the household could have had: to compare candidates, run each
one as the reference.

## Annual network credit

Some network tariffs reduce a household's network charges by an annual
amount that cannot exceed what the household paid for the network that
year. Stromnetz Berlin's §14a EnWG Modul 1 is one: 146.58 EUR a year, gross,
capped at the connection's network charges. A household with PV and storage
imports less, so the cap can bind and it receives less than the same
household without the system. An `annual_network_credit` table under
`[tariff]` gives the system household its credit:

```toml
[tariff.annual_network_credit]
amount_per_year = 146.58           # the annual reduction
network_fixed_per_year = 39.70     # network part of the fixed charge
network_import_prices = { low = 0.0311, standard = 0.0888, high = 0.1659 }
```

- The household's eligible network charges for a year are its grid import
  times the network price of each step, plus `network_fixed_per_year`. Its
  credit is `amount_per_year`, capped at those charges.
- The network values are the network parts of the tariff's own prices, with
  the same taxes. They set the cap and are never added to the bill: the
  import cost and the fixed charge do not change. A period's network price
  may not exceed its import price, and `network_fixed_per_year` may not
  exceed 365 days of `fixed_charge_per_day`.
- `network_import_prices` has the shape of `import_prices`: by period, or by
  month season and period, with `all` as the fallback. All three keys are
  required; an explicit 0 is valid.
- The household without the system gets its own credit, capped at its own
  network charges on the whole load. Without a `[reference_tariff]` it is the
  `[tariff]` table. With one, it is
  `[reference_tariff.annual_network_credit]`, and without that table the
  household has no credit. A reference without a schedule takes
  `network_import_prices = { all = <price> }`.
- Each credit escalates with its household's import prices and lowers that
  household's yearly cost before NPV and payback. LCOE leaves it out, as it
  leaves out the other tariff outcomes.
- A simulated year gets the annual amounts in full, also a leap year. A
  `[period]` window of `d` civil days gets `d / 365` of them, or `d / 366`
  in a leap year.
- The credit never changes the dispatch. `App.revalue` re-prices a credit
  that is added, changed or removed without simulating again, also under
  `daily_persistence`. Monte Carlo caps each trajectory at its own import
  and load, and the projected optimizer's NPV objective includes both
  credits.
- This is not a billing engine: metering, control-box and other connection
  charges are not modelled.

Results then carry each household's eligible network charges and credit;
see [Year-1 money keys](interpreting-results.md#year-1-money-keys).

## Site grid connection

Set independent site ratings in `[export]`. For example, 6 kVA import and
3.5 kVA export at a power factor of 0.9 allow 5.4 kW and 3.15 kW respectively.
A zero export rating prevents export. Omitted ratings leave that direction
unlimited. The section needs `prices` only when a configured store names
export periods.

```toml
[export]
site_import_limit_kva = 6
site_export_limit_kva = 3.5
site_power_factor = 0.9
```

PV claims export capacity before either store. The stationary battery has
first use of the remaining capacity, followed by the vehicle. The export
limit can curtail PV surplus after the house and store charging have used
what they can.

In an export period, BREOS uses the PV in this order:

1. Serve the house.
2. Charge what the vehicle must have before its departure.
3. Export PV up to the site limit.
4. Store the PV above the limit, first in the stationary battery and then in
   the vehicle, within their charging limits.
5. Curtail the rest.

A store exports only when PV leaves room under the limit and the store is not
charging. The stationary battery does not take the vehicle into account. If
both charge in one step, the battery takes the PV above the limit, the vehicle
takes PV below it, and less PV is exported than the limit allows.

BREOS allocates the withheld AC power and a proportional share
of that step's inverter losses to DC curtailment. The import limit caps
charging and the house's remaining grid draw. If the house needs more than
PV, storage and the grid can deliver, the ledger records
`Site_Load_Unserved`. The legacy `[smart_charging].grid_import_limit_w`
continues to constrain grid charging alongside the connection rating.

## Vehicle-to-home

A vehicle is a part-time AC-coupled store behind its own charger. PV serves
the house and the stationary battery first. The vehicle then charges from
the remaining PV surplus or the grid. In V2H mode it can serve the remaining
house load while plugged in. V2G mode adds export during configured tariff
periods. The vehicle never transfers energy to or from the stationary battery.
Idle PV inverters take their draw before
surplus reaches the vehicle; the grid supplies any uncovered draw.

Add `[vehicle]` to an App configuration. This minimal example uses
illustrative equipment and prices, in the run's currency:

```toml
[vehicle]
mode = "v2h"
battery_kwh = 40
departure_soc = 0.80
charger_ac_rating_kw = 7.4
charger_efficiency = 0.94
charger_cost = 2500          # example installed premium over the reference charger
battery_cost_per_kwh = 120   # example pack-only price per nominal kWh

[vehicle.schedule]
weekday = { arrive = "18:30", depart = "07:45", trip_kwh = 9 }
weekend = { arrive = "14:00", depart = "10:00", trip_kwh = 12 }
```

Capacity, departure target, charger rating and charger efficiency have no
defaults. The pack price is required for economics. `charger_cost` is
required in V2H and V2G modes and defaults to zero in the charging-only
modes. Use your own charger premium, efficiencies, away-charging price and
pack price. Explicit zero prices are valid. The complete [vehicle key reference](config-reference.md#vehicle)
lists defaults and accepted values. A runnable example is
`configs/examples/vehicle-to-home-portugal.toml`.

### Modes and departure target

| `mode` | Home behaviour |
|---|---|
| `"uncontrolled"` | Charges at available full power toward the departure target, PV first and then grid |
| `"v1g"` | Uses surplus PV up to `max_soc`; grid charging goes toward the departure target in allowed periods or when the deadline guard needs it |
| `"v2h"` | V1G charging plus discharge to remaining house load, subject to its floor and deadline guard |
| `"v2g"` | V2H dispatch plus vehicle export during the named export periods |

SOC is a fraction of current capacity: nominal kWh times vehicle health.
It is not a fraction of the usable window. `min_soc` defaults to 0.10,
`max_soc` to 1.0. `v2h_min_soc` defaults to `min_soc` and applies to discharge
to the house. Driving may use energy down to `min_soc`. The project starts
at `departure_soc`, with unattributed energy. Arrival SOC is calculated from
the trip and away charging, never supplied as an input.

The deadline guard knows the schedule and current vehicle state. It uses no
forecast of load, PV or prices. It starts charging when waiting another
plugged step would make the departure target unreachable at full power. It
also limits V2H discharge so that the target stays reachable. Reached
targets land exactly on the requested energy. An impossible target does not
stop the run: departure shortfall and later unserved driving are reported.

With a `[tariff]`, `charge_periods = ["off_peak"]` permits opportunistic grid
charging in those periods. The guard may charge outside them. Grid charging
stops at `departure_soc`; surplus PV may charge V1G/V2H to `max_soc`.
`discharge_periods = ["peak"]` limits V2H discharge. Omit it to allow discharge
at any time. With `charge_periods` set, V2H does not discharge below
`departure_soc` when no charge-period step remains before the next departure;
energy above the target may still be discharged. Charge and discharge periods
must be disjoint. Uncontrolled
mode refuses period controls. The vehicle uses one direction per step.

The shared site limit is `[smart_charging].grid_import_limit_w`. It counts
house demand and both stores' grid charging. Load is never cut; the vehicle
uses the import room left after the stationary step. The key also works
without a stationary battery. To set only the site limit, keep stationary
smart charging disabled:

```toml
[smart_charging]
mode = "disabled"
grid_import_limit_w = 6900
```

A binding limit can leave V1G/V2H
short where uncontrolled charging would succeed: the guard cannot know how
much room future house loads will leave. Always inspect departure and driving
shortfalls. `daily_persistence` is refused with a vehicle.

### Vehicle-to-grid

Use `mode = "v2g"` with a `[tariff]`, a list of `vehicle.export_periods`,
and an `[export]` table that prices those periods. `v2g_cost` is the installed
premium over equivalent V2H equipment. `v2g_min_soc` defaults to
`v2h_min_soc` and protects the pack during export. Export periods must lie
outside the charge periods and, if you specify discharge periods, inside
those periods.

The plugged-in vehicle serves remaining house load first. Its available charger
power can then export energy above the floor needed to reach the next departure
target. With charge periods configured, the floor accounts for the number of
available charge steps before departure. Without them, the vehicle exports only
above the departure target. A binding import limit or competing household demand
can leave less recharge energy than the floor calculation assumed. Check missed
departures and unserved driving alongside the export revenue.

The storage tariff prices exports of every origin. Direct PV export keeps
`tariff.export_prices`. The dispatcher follows the named periods even when a
buy-back cycle loses money. Review `provenance.vehicle.export.margin_table`,
which screens each charge and export pair before wear, and compare the
replacement-adjusted results with the default V2H reference.

See `configs/examples/vehicle-to-grid-portugal.toml` for a runnable example.
Its storage export price is a study assumption. Check which energy can be sold
and at which price before modelling a real installation.

### Schedule and driving

The weekday rule applies Monday–Friday; the weekend rule applies Saturday
and Sunday. The departure's local date selects the rule. Holidays are not
modelled. An arrival time at or before departure means arrival the next day.
`trip_kwh` is gross stored energy withdrawn for driving, including driving
losses. Away charging does not reduce this input.

The template withdraws half the trip energy in the first away step and half
in the last. Intermediate steps are parked. A one-step absence has both
legs and no parked charging time. This is a coarse commute template, not a
measured driving profile. A file can describe other legs and charging stops:

```toml
[vehicle.schedule]
file = "trips.csv"   # relative to the working directory; replaces both day rules
```

```text
start,end,kind,energy_kwh,away_charging
2025-01-06T07:45:00+00:00,2025-01-06T08:30:00+00:00,drive,4.5,
2025-01-06T08:30:00+00:00,2025-01-06T17:45:00+00:00,park,,true
2025-01-06T17:45:00+00:00,2025-01-06T18:30:00+00:00,drive,4.5,
```

| Field | Meaning |
|---|---|
| `start`, `end` | Ordered, non-overlapping segment timestamps; `end` must follow `start` |
| `kind` | `drive` or `park`; contiguous segments form an absence, and gaps mean home |
| `energy_kwh` | Gross energy of a drive, spread by its elapsed time in each step; blank for a park |
| `away_charging` | `true` or `false` for each park; blank for a drive |

The vehicle must be home for a whole step to plug in. Departures round down;
arrivals round up. At hourly resolution, 07:45 leaves at 07:00 and 18:30
plugs in at 19:00. Parked charging uses only the actual permitted parked
hours within a step. A step processes driving, then parked charging, then
the remaining driving. More alternations within one step collapse into
that order. This approximation matters most at coarse resolution.

Times use the configured location timezone. At a repeated DST hour, a
template takes the first departure and last arrival. A nonexistent template
time shifts forward to the transition. Naive file timestamps at ambiguous
or nonexistent times are refused: give an explicit offset. The resolved
calendar replays each project year, like tariffs. Multi-day and year-end
absences carry energy, origins, health and lifecycle state across the seam.

### Away charging and unmet driving

Away charging requires its own table. All four keys are required; these
values are examples, not supplied defaults:

```toml
[vehicle.away_charging]
target_soc = 0.70
power_kw = 3.7
efficiency = 0.90
price = 0.30       # run currency per kWh purchased away
```

Charging runs only in permitted parked windows. Template day rules permit
it by default; set `away_charging = false` on a day rule to disable it.
Stored energy is purchased energy times `efficiency`, limited by power,
parked hours and room to the target. A vehicle already above `target_soc`
keeps its energy. Away purchases stay separate from the home meter but
enter household costs and emissions. They cannot repair a departure target
that had to be met at home.

Driving never takes energy below `min_soc` and never borrows from later
charging. The remainder is unserved. Optional
`vehicle.outside_charging_price` charges a money penalty per unserved kWh
in every household. It restores no energy and changes no dispatch. Without
it, unserved driving is reported and can make a comparison non-comparable.

### Ageing and replacement policy

The vehicle has its own degradation lifecycle on real on-board SOC, at home
and away. `vehicle.degradation_engine` defaults to `"native"`, with
`vehicle.calendar_model = "naumann_lam_field_calibrated_v3"`. App also accepts
`degradation_engine = "blast"` with an enabled `vehicle.blast_model` key.
`vehicle.battery_temperature` accepts `"weather"` (the default),
a fixed °C value or the same timestamped CSV format as
[`battery_temperature`](#battery-capacity-and-the-soc-window). There is no indoor model.
Daily capacity fade can remove energy above the new SOC ceiling; the ledger
reports it as `Vehicle_Capacity_Window_Loss`.

| Key | Study policy |
|---|---|
| `eol_percentage` | Health threshold for pack replacement; default 0.70 |
| `enable_replacement` | Replace at the threshold; default true |
| `allow_terminal_replacement` | Allow replacement at the final day close; default true |
| `replacement_min_remaining_years` | Skip a swap with fewer project years left; default 0 |
| `skipped_replacement_action` | `"keep"` the old pack (default) or `"retire"` it |
| `battery_replacement_cost` | Optional invoice for one swap, including installation; otherwise nominal kWh times `battery_cost_per_kwh` |

A replacement installs a new pack at the outgoing pack's SOC, including
while away. Removed and added energy are explicit ledger transfers. A
retired vehicle performs no charging or discharge and all later driving is
unserved. A kept pack at zero health retires too. Each household follows
the same policy but reaches its own swap dates. This is a study policy,
not a prediction that owners replace packs at one universal health value.
The model replaces the pack, not the whole car.

### Households and model limits

| Household | System and vehicle |
|---|---|
| R0 | No PV or stationary storage; uncontrolled vehicle charging |
| R1 | Configured PV/storage system; vehicle in `reference_mode` |
| R2 | Configured system and study vehicle mode |

The default reference is V2H for V2G, V1G for V2H and uncontrolled for V1G. An
uncontrolled study defaults to no R1. Set `reference_mode = "none"` to omit
R1 explicitly. R0's charging is independent of the configured PV/storage.
System NPV uses R0's actual home bill. Household-adjusted NPV compares R2
with R0 and includes vehicle wear and differences in away and unserved-driving
costs. Vehicle benefit compares R2 with R1 on the same system. Charger premium
is counted once per comparison. See [Vehicle results](interpreting-results.md#vehicle-results)
for replacement-aware wear, credits and `comparable`.

App runs the households; Monte Carlo pairs them on each trajectory's sampled
weather, house demand and PV factor. House-load uncertainty never scales
driving. Python and Numba are supported. App permits several PV inverters
with a vehicle, with any stationary pack AC-coupled. Monte Carlo still
refuses several inverters. The optimizer refuses `[vehicle]`.

The following assumptions limit interpretation:

- Both charger directions use the PVWatts part-load curve at the stated
  nominal efficiency. Applying this discharge curve to charging is an
  assumption; no measured charger curve is used.
- There is no vehicle thermal-management, self-heating, temperature-capacity
  derating, standby or charger-replacement model. Ambient temperature is a
  proxy for cell temperature and can misstate ageing.
- Template legs and the within-step drive/park collapse approximate travel.
  Use a suitable timestep and measured trip segments when available.
- Native ageing is calibrated on LFP cells. A BLAST key names a cell model,
  not a validated vehicle pack. App permits configured BLAST models; Monte
  Carlo refuses them. Neither engine predicts a particular vehicle's life.
- Fixed-threshold replacement, no warranty recovery, and no vehicle downtime
  are study assumptions. Pack prices and charger premiums need sensitivity
  analysis; BREOS supplies none.

## Smart charging

A `[smart_charging]` table sets when the battery may discharge and when the
grid may charge it, by tariff period. Every mode except `disabled` needs a
`[tariff]` and `battery_kwh > 0`. Omitting the table, or setting
`mode = "disabled"`, is greedy self-consumption with unchanged results:

```toml
[smart_charging]
mode = "fixed_target"               # or "disabled", "discharge_only", or the experimental "daily_persistence"
target_usable_fraction = 0.50       # 0 is battery_min_soc, 1 is battery_max_soc
charge_periods = ["off_peak"]
discharge_periods = ["mid_peak", "peak"]
grid_charge_efficiency = 0.95       # required with a DC-coupled battery; refused with battery_coupling = "ac"
grid_import_limit_w = 5000          # optional: grid charging keeps total import below this
overlap_policy = "reject"           # default; "hold_target" permits overlap
```

- In a charge period the grid may charge the battery toward
  `target_usable_fraction` of the usable window. In a discharge period the
  battery may discharge to the load. In a period in neither list it does
  neither. PV may charge the battery in every period.
- `target_usable_fraction` is a fraction of the usable window between
  `battery_min_soc` and `battery_max_soc`, not of nominal capacity. The window
  shrinks with temperature and state of health, and the target moves with it.
- `target_usable_fraction` also takes a list of twelve numbers, January to
  December. In summer PV fills most batteries, so a winter target can buy
  energy that is not needed. The month is the local month of each step.

  ```toml
  target_usable_fraction = [0.9, 0.8, 0.5, 0.2, 0, 0, 0, 0, 0.1, 0.4, 0.8, 0.9]
  ```

- The default native degradation model may overstate the ageing from a medium
  target. Check a choice of target with a BLAST model too; see
  [comparing charging targets and SOC windows](../api/degradation-models.md#comparing-charging-targets-and-soc-windows).
- The period names must exist in the tariff's schedule, and the two lists
  must not share a period under the default `overlap_policy = "reject"`.
  With `overlap_policy = "hold_target"` (`fixed_target` and
  `daily_persistence`), the grid target is also the discharge floor on steps
  in both lists: above it the battery may discharge down to it; below it the
  grid may charge up to it. It never charges and discharges in the same
  step. Both bounds move together with temperature and health. PV may still
  charge above the target. Steps in only one list keep their usual behavior.
  The floor holds the energy up to the target, not all the stored energy:
  to keep the battery from discharging in a period at all, leave that period
  out of `discharge_periods`.
- `grid_charge_efficiency` is required with a DC-coupled battery and has no
  default, because the hybrid inverter model has no AC-to-DC path to derive
  one from. With `battery_coupling = "ac"` it is refused: the battery
  inverter converts grid charge at `battery_inverter_efficiency` on its
  part-load curve. Stored energy then also passes through the battery's own
  charge efficiency.
- `grid_import_limit_w` limits grid charging only: in each step it may import
  up to the limit minus what the load already imports. Load import is never
  cut, so a load above the limit still imports in full. Omit it for no site
  limit. Grid charging is also bounded by the battery's charge power and by
  an inverter's AC rating, which PV uses first: the hybrid inverter's with
  `"dc"`, the battery inverter's with `"ac"`.
- `mode = "disabled"` accepts no other key. Unknown keys are errors.
- Grid charging runs after PV in each step and never while PV is exported,
  so it never takes PV self-consumption. The grid-charge import is part of
  `grid_import_kwh`, and the tariff prices it like any import.

Results gain a `smart_charging` block: per year, the grid-charge AC energy,
its conversion loss, its cost at year-1 prices, and battery delivery to load
split into PV, grid and unattributed origin. It also gives the stored energy
by origin at the start and end of the project, since stored energy carries
from year to year (`terminal_convention = "physical_carry"`). Only PV-origin
battery delivery counts as self-consumption. Avoided emissions use net
exchange: grid energy shifted through the battery is imported, so it earns
nothing, and its round-trip loss counts against the system.
`provenance.smart_charging` records the parameters, the hash of the resolved
instructions, `overlap_policy` and the tariff's schedule hash.

To allow discharge in every period while retaining an off-peak target, use
`charge_periods = ["off_peak"]`, list every tariff period in
`discharge_periods`, and set `overlap_policy = "hold_target"`.
`disabled` and `discharge_only` refuse `hold_target` because they have no grid
target. `daily_persistence` accepts it; see
[Daily persistence](#daily-persistence-experimental).

Monte Carlo applies the same instructions to every trajectory, and projected
optimization to every candidate design with a battery; both record the same
provenance. See `configs/examples/smart-charging-portugal.toml`.

### Discharge only

`mode = "discharge_only"` restricts when the battery discharges, without
any grid charging:

```toml
[smart_charging]
mode = "discharge_only"
discharge_periods = ["peak"]        # required: the battery holds its charge in every other period
```

- In a discharge period the battery may discharge to the load. In every
  other period it holds its charge. PV may charge the battery in every
  period, and the grid never does.
- The mode takes `discharge_periods` and, optionally, the
  [battery export](#battery-export) keys. `charge_periods`,
  `target_usable_fraction`, `grid_charge_efficiency`, `grid_import_limit_w`
  and the planner settings are errors, since no grid charging takes place.
- A peak-only policy lists the peak period; a selected-period policy lists
  several. Discharge in every period is greedy self-consumption: use
  `mode = "disabled"`, or list every period, which gives the same results.
- It runs on the same dispatch instructions as `fixed_target`, in App, Monte
  Carlo and projected optimization, on both execution backends.
  `provenance.smart_charging` records the mode, the discharge periods and
  the instruction and schedule hashes, with the grid-charge settings unset.

### Battery export

With `mode = "fixed_target"` or `"discharge_only"`, the battery can also export
to the grid in the tariff periods that `export_periods` names:

```toml
[smart_charging]
mode = "discharge_only"
discharge_periods = ["peak"]
export_periods = ["peak"]           # within discharge_periods, disjoint from charge_periods
export_min_soc = 0.40               # optional; default battery_min_soc

[export]
prices = { peak = 0.20 }            # required: a price for each export period
```

- In an export period, the battery stores only the PV that cannot be exported,
  because the site export limit or a hybrid inverter's rating is reached. It
  first serves the load. In a step where PV does not charge it, it then exports down to `export_min_soc`, within its
  discharge power, the inverter's spare capacity and any site export limit.
- Storage export uses the `[export]` prices. PV exported directly keeps
  `tariff.export_prices`. See [`[export]`](config-reference.md#export).
- The result reports `battery_export_kwh` beside `pv_export_kwh`, and each
  annual row has a `battery_export` block with the export split by origin. See
  [Grid export results](interpreting-results.md#grid-export-results).

### Daily persistence (experimental)

`mode = "daily_persistence"` keeps the fixed-target layout but chooses the
grid-charge target once per day while the run goes, instead of fixing it in
the configuration. It is experimental and runs in `App` and in
[optimization](optimization.md), not in Monte Carlo:

```toml
[smart_charging]
mode = "daily_persistence"
charge_periods = ["off_peak"]
discharge_periods = ["peak"]
grid_charge_efficiency = 0.95       # as for fixed_target: required with "dc", refused with "ac"
grid_import_limit_w = 5000          # optional
# Optional planner settings, shown at their defaults:
forecast_horizon_days = 2           # days the planner looks ahead, today included
target_levels = 11                  # candidate targets 0, 0.1, ..., 1 of the usable window
soc_states = 21                     # stored-energy grid points of the planner
wear_cost_per_kwh = 0               # planning weight per kWh the battery discharges
decision_boundary = "civil_day"     # or "charge_window_start"
```

At each local midnight in the tariff's timezone the mode:

1. forecasts PV, load and temperature for the planning window by repeating
   the last complete local day that has been simulated. Slots match by local
   wall-clock time, so a 23- or 25-hour day keeps every tariff period in
   place: a repeated fall-back hour reuses the observed hour, and the hour a
   spring-forward day skipped is interpolated between its neighbours;
2. solves a small dynamic program over that forecast and the known tariff
   prices, from the battery's measured stored energy, state of health and
   efficiencies, choosing one target per day from `target_levels` candidates.
   The targets minimise cost. With `[export].site_import_limit_kva`, they
   first minimise the load that the connection cannot serve;
3. applies the first day's target to that day's charge periods, and plans
   the next day again from what actually happened.

The table takes the same `charge_periods`, `discharge_periods`,
`grid_charge_efficiency`, `grid_import_limit_w` and `overlap_policy` as
`fixed_target`, and refuses `target_usable_fraction`, since the planner
chooses it.
`forecast_horizon_days`, `target_levels` and `soc_states` are integers (not
booleans or `2.0`), `wear_cost_per_kwh` is a number of at least 0 (see
"Wear cost in the planner" below), and `decision_boundary` is `"civil_day"`
or `"charge_window_start"` (see "Deciding at the start of each charge
window" below); `fixed_target`,
`discharge_only` and `disabled` refuse every planner setting. `target_levels = 1` is valid and selects the sole target 0, except with
`target_interval = "hour"`.
With `forecast = "persistence"` or `"weather"`, the run sets no grid target
until one complete local day has been observed
(`warm_start_policy = "no_grid_until_one_complete_local_day"`); PV charging
and the discharge periods run as configured. A partial first or last day
does not count as observed, and the two ends of a `[period]` are never
joined into one day.

With `forecast = "perfect"`, the planner already has the PV, load and
temperature inputs and can plan from its first decision
(`warm_start_policy = "plan_at_first_decision"`).

The planner's terminal target is the day's starting energy, capped at the
max-SOC capacity at the final forecast temperature and current state of
health. Energy that ends the window below that target is priced at the
cheapest import price of a step that may grid-charge, through both charge
efficiencies (`planner_terminal_policy = "preserve_start_energy"`). When no
step permits grid charging, it uses the cheapest import price of any step.
The same policy applies at the project's final horizon.
This only keeps a rolling plan from treating an empty battery at the end of
its window as free. It is not an instruction: the simulated battery still
carries its stored energy, origins and degradation from year to year
(`terminal_convention = "physical_carry"`).

To discharge in every period while the planner still chooses an off-peak
target, list every tariff period in `discharge_periods` and set
`overlap_policy = "hold_target"`:

```toml
charge_periods = ["off_peak"]
discharge_periods = ["off_peak", "peak"]
overlap_policy = "hold_target"
```

On a step in both lists, the day's planned target is also the discharge
floor, as under `fixed_target`: above it the battery may discharge down to
it; below it the grid may charge up to it. The planner tries every candidate
target with its own floor, so the instructions it executes are the ones it
planned with. On a day with no grid target, which is every warm-start day,
such a step has no floor, and the battery may discharge to
`battery_min_soc` there.

The target changes from day to day. A shared period that crosses midnight
holds the previous day's target before midnight and the new day's after it,
so when the new target is lower the battery may discharge, in that same
period, grid energy it bought the evening before. The planner counts that
cost when it chooses the targets. Deciding at the start of each charge
window, below, avoids this split.

Keep these modelling assumptions in mind when reading the results:

- The forecast is naive persistence, not a weather or load forecast, unless
  `forecast = "weather"` gives it day-ahead weather (see "Planning on a
  weather forecast" below). Load and temperature stay persistence.
- The end-of-window price is a simple continuation value, not a learned one.
  It assumes missing energy can be bought back at the cheapest chargeable
  price within the window, and is biased when recharge prices beyond the
  window differ.
- State of health and efficiencies stay fixed inside each short solve; the
  simulation still ages the battery every day.
- The planner weighs no battery ageing unless `wear_cost_per_kwh` is set.

`provenance.smart_charging` of such a run records `experimental = true`, the
controller and planner versions, the effective planner settings, the
forecast, warm-start and terminal policies, the schedule hash, an
`instruction_hash` of the instructions the run executed in every project
year, and the stored energy by origin at the start and end of the project.
[`App.revalue`](../api/app.md#revalue-a-finished-run) simulates the run
again when the import or export prices change, since they move the plan; a
change to the fixed charge alone is re-priced. An
[optimization](optimization.md) plans each design for itself, and its record
leaves out the instruction hash and the stored energy, which differ between
designs. Monte Carlo refuses the mode, because it shares one set of static
instructions across trajectories.

The planner simulates each candidate target with the same dispatch step as
the run, several hundred times a day, so the mode is much slower than
`fixed_target`. Use `execution_backend = "numba"` (the `breos[fast]` extra); the Python
backend at 15 minutes gives a warning.

(a-plan-for-each-hour)=
#### A plan for each hour

`target_interval = "hour"` plans each hour of the day instead of one target for the
whole day. The planner still decides at local midnight. List every period in both
lists, so that each hour can charge, hold or discharge:

```toml
[smart_charging]
mode = "daily_persistence"
target_interval = "hour"
charge_periods = ["off_peak", "peak"]
discharge_periods = ["off_peak", "peak"]
overlap_policy = "hold_target"
grid_charge_efficiency = 0.95
```

Each hour gets a reserve and, where buying pays, a grid target. The battery serves
the load down to the reserve. The grid charges it up to the target. A reserve of 0
with no target is self-consumption.

This is another planner than the one for daily targets. It does not repeat
yesterday. It prepares for the last ten local days at once, the recent ones counting
more, and picks the orders that are cheapest on average:

- It can buy in the cheapest hours only, and keep energy for the dearest ones.
- It looks two days ahead, or one with [`tariff.price_file`](#hourly-prices-from-a-file).
  Set `forecast_horizon_days = 1` to plan today alone.
- Energy left at the end of the plan has no value to it.
- With `forecast = "weather"` it plans on the forecast plus the errors that the
  forecast made on the last 28 days, with the load of those days. An hour whose
  forecast is not published yet repeats yesterday's PV.
- `target_levels` (at least 2) is also its grid of stored energy, so it does not take
  `soc_states`.
- At 15-minute resolution the four steps of an hour share its orders, and their mean
  price decides. An hour in which a period begins is planned in two parts.
- It assumes constant efficiencies and power limits. The run itself uses the full
  battery and inverter models.
- It does not work with `decision_boundary = "charge_window_start"` or with
  `[export].site_import_limit_kva`.
- `provenance.smart_charging` records `target_interval`, `past_days`,
  `past_day_weight` and planner version `"4"`. Runs with one target per day keep
  their record.

#### Wear cost in the planner

Without a wear cost the planner charges from the grid whenever the price
spread pays for the conversion and battery losses, however little it saves.
`wear_cost_per_kwh` adds a price, in the tariff's currency, for each kWh of
DC energy the battery discharges (`Battery_Discharge_DC`) to the cost each
daily solve minimises. Grid energy is then bought only when the spread also
pays for the cycling it causes. The default is 0, which gives the same
results as a table without the key.

It is a planning weight, not a degradation model. It changes only which
targets the planner picks. It does not enter the import cost, the export
revenue or the NPV, and the battery still ages and is replaced as the
degradation model gives. The weight applies to all discharge, including
PV-charged energy, because a target the planner raises adds cycling
whatever the energy's origin. Charged energy that the battery still holds
at the end of the planning window carries no wear cost; the terminal value
prices it as energy only.

BREOS does not compute a value for you. One simple estimate is the price of
a replacement pack divided by the energy the battery can discharge before it
reaches end of life:

```text
wear_cost_per_kwh = replacement pack price / usable discharge throughput to end of life
                  = 2500 / 20 000 = 0.125 per kWh
```

Here the throughput is taken from a warranty, or from the expected cycles to
end of life times the average usable energy per cycle. This counts all of the
pack's ageing against cycling. Part of it is calendar ageing, which happens
whether the battery cycles or not, so a lower value can be argued. Compare
runs at several values rather than reading one as exact.
`provenance.smart_charging.wear_cost_per_kwh` records the value a run used.

#### Deciding at the start of each charge window

By default the planner decides at local midnight, so an off-peak window
that crosses midnight, such as Bi-hourly 22:00–08:00, is split between two
days' targets. With

```toml
decision_boundary = "charge_window_start"
```

the planner decides one target at the start of each charge window instead,
and the target holds until the next window starts:

- A charge window is a run of consecutive steps whose period is in
  `charge_periods`. Adjacent charge periods form one window, a day can have
  several windows, and a window can cross midnight or last a whole weekend:
  under the 2026 weekly cycle, off-peak from Saturday 22:00 to Monday 07:00
  is one window with one target.
- The decision sees the battery's state at the window start. Persistence
  uses today's observed hours and fills the other hours from the last
  complete day.
- Each planning stage is one window. The planner looks ahead over the
  windows that start within `forecast_horizon_days` days.
- Under `overlap_policy = "hold_target"` the floor is the window's one
  target for the whole window, across midnight.
- Persistence and weather forecasts set no grid target until a window
  starts after one complete local day has been observed. A perfect forecast
  plans at the first charge-window start in the run. If the run begins
  inside an ongoing window, it waits for the next window start.
- At least one tariff period must be outside `charge_periods`, or a window
  would never end.

`provenance.smart_charging.decision_boundary` records the boundary; under
`charge_window_start` the planner version is `"2"`. The controller version
is `"3"` for a perfect forecast and `"2"` for the other window forecasts. The
daily-target oracle takes the same choice as `--decision-boundary`, so a
perfect-information replay stays comparable with the controller. The oracle
plans one project year at a time, so it still splits the night that crosses
the year seam between two targets; the controller does not.

#### Planning on a weather forecast

Persistence assumes tomorrow's sun is today's. A real controller plans on a
weather forecast instead, and archived day-ahead forecasts exist for recent
years. With

```toml
forecast = "weather"
forecast_weather_files = [
  "weather/porto_forecast_lead1_2025_openmeteo-best_match.csv",
  "weather/porto_forecast_lead2_2025_openmeteo-best_match.csv",
  "weather/porto_forecast_lead3_2025_openmeteo-best_match.csv",
]
forecast_publication_delay_hours = 6   # the default
```

the planner forecasts PV from forecast weather, one file per lead day: the
first holds each hour's value forecast at least one day before it, the next
at least two days, and so on. Each file runs through the run's own PV model,
so the forecast PV differs from the true PV only by the forecast's error.
Load and temperature stay persistence. Run it on the actual weather of the
same year, named with `weather_file`.

Each planned step takes the youngest forecast that was published before
the decision. A forecast is published `forecast_publication_delay_hours`
after it is issued, and at 15-minute resolution a step's PV also depends on
the raw hours up to 4 hours either side of it, through the hourly-to-15-minute
resampling, so those hours must be published too. When a lead file contains only
GHI and uses DIRINT or DIRINDEX, its forecast also needs the next raw reading
for decomposition, including on hourly runs. A step beyond the last
lead file keeps persistence. Ages are counted in the weather's own time,
through the App's own restamping, so 29 February of a leap-year file
restamped onto a common year still counts.

`breos.fetch_forecast_archive` writes the lead files of one year from the
Open-Meteo Previous Runs archive (from early 2024), and
`breos.fetch_satellite_weather` the actual weather of the same year,
satellite irradiance with reanalysis temperature and wind:

```python
import breos

breos.fetch_forecast_archive(41.1579, -8.6291, 2025, leads=3, location_name="porto")
breos.fetch_satellite_weather(41.1579, -8.6291, 2025, location_name="porto")
```

`forecast = "perfect"` instead plans on the run's own future PV, load and
temperature. No controller can do that; use it as a reference beside the
daily-target oracle. `provenance.smart_charging.planner_forecast` records
the forecast, its files and digests, the delay, and how many planned steps
took each lead (lead 0 kept persistence).

## Load profiles

The public package default is `load_profile = "demandlib_h0"`, a
demandlib-derived H0 example bundled with BREOS. The other standard profiles,
`eredes_btn_a`, `eredes_btn_b`, `eredes_btn_c`, `bdew_h0` and `ree_2.0td`, are
supported when you provide the required CSV files yourself through
`rlp_directory`. `load_profile = "custom"` reads any CSV you name with
`load_profile_file`, `load_profile_column` and `load_profile_unit`. Keys are
case-insensitive. The numeric keys and the aliases `h0`, `default` and
`crest` were removed in 0.7.0;
[Migrating from BREOS 0.6.2](interpreting-results.md#migrating-from-breos-062)
maps them to the current keys.

```python
breos.App({
    "location": "porto",
    "n_modules": 10,
    "annual_consumption_kwh": 4000,
    "load_profile": "eredes_btn_c",
    "rlp_directory": "/path/to/licensed/rlp/files",
    "resolution": "15min",
})
```

Use external BDEW, E-REDES, REE, or custom profiles only under terms that
permit your intended use. See [Load Profile Data](../legal/load-profile-data.md)
for the expected filenames and the reason these CSVs are not bundled.

## Simulate part of a year

A `[period]` table simulates a window shorter than a year, for example one
week in June:

```toml
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000
battery_kwh = 5.0
start_date = "2025-01-01"

[period]
start = 2025-06-01
end = 2025-06-08
```

As a Python dict, give the dates as ISO strings or `datetime.date` values:
`"period": {"start": "2025-06-01", "end": "2025-06-08"}`.

- `start` and `end` are dates in the location's timezone, in the year of
  `start_date`. The window starts at local midnight of `start` and ends at
  local midnight of `end`, so `end` is exclusive: the example covers 1 to 7
  June. `end` may be 1 January of the next year. A window of the whole year
  raises; omit `[period]` for that.
- The load profile is built for the whole year and scaled to
  `annual_consumption_kwh` as usual, and the window gets its share of it.
  Weather, PV, load and battery temperature are then cut to the window.
- The weather must cover the whole window, in civil time. Weather that
  covers one UTC year, such as an Open-Meteo CSV, cannot serve a window that
  touches the civil year edge away from UTC, and weather stamped at half
  past the hour cannot place a window that starts at local midnight. Both
  raise `ValueError` before anything is simulated. PVGIS TMY weather covers
  both year edges.
- The window runs once, from the battery's initial state; nothing is
  repeated or carried over. `projection_years` is not used: setting it gives
  a warning, and the result records `projection_years_used = 1`.
- The fixed charge (`costs.daily_power_cost`, or a tariff's
  `fixed_charge_per_day`) is billed on the window's civil days.
- Energy results cover the window, and the lifetime economics are `None`;
  see [Period runs](interpreting-results.md#period-runs).

A PV-only window equals the same steps of a full-year run exactly. With a
battery the dispatch differs, because the window starts from the battery's
initial state of charge and health.

Monte Carlo and the optimizer reject `[period]`, because they rank designs on
lifetime economics. `breos sweep` accepts it and can vary `period.start` and
`period.end`. `App.revalue` re-prices the window; its lifetime economics stay
`None`.

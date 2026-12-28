# BREOS Roadmap

What the current release line delivers and what is planned next. Future items
are intentions, not commitments. See GitHub issues for active work, and
`design/` for the decision records and design notes behind individual items.

## 0.7.0

0.7.0 adds tariff-aware economics and opt-in battery control. Flat pricing and
greedy self-consumption stay the defaults.

- Time-of-use tariff valuation through a `[tariff]` table, with packaged
  Portuguese and Spanish schedules and custom schedules that can change prices
  and windows by calendar month.
- A separate `[reference_tariff]` for the household without the system.
- Opt-in `[smart_charging]`: fixed-target grid charging, discharge-only
  windows, and an experimental daily persistence planner.
- Separate escalators for import prices, export prices and O&M, a replacement
  cost learning rate, and one default discount and inflation rate everywhere.
- An optional estimated battery residual value reported beside the unadjusted
  NPV, and `App.revalue` for price scenarios on a finished run.
- Currency-neutral result names, with the result currency in provenance. EUR
  is the only supported currency so far.
- Descriptive load-profile keys: demandlib H0 (bundled), E-REDES BTN A/B/C,
  the BDEW H0 publication and REE 2.0TD (external files only), plus `custom`
  for any other CSV. The numeric keys are gone. The SynPRO family profile is
  dropped; LoadProfileGenerator, CREST and measured data are read through
  `custom`.
- One explicit `irradiance_resampling` policy for hourly-to-15-minute weather
  in App, Monte Carlo and optimization, without the old cap on diffuse
  irradiance.
- Sub-year simulation windows (`[period]`) and an absolute inverter AC rating.

See [CHANGELOG.md](CHANGELOG.md) for the complete list, and
[design/architecture/tariffs-and-smart-charging.md](design/architecture/tariffs-and-smart-charging.md)
for the tariff and smart-charging design.

## 0.7.1

0.7.1 adds the library features that tariff and battery studies need. Runs that
set none of the new keys give the same results as 0.7.0, except that a 15-minute
money total can move in its last digit on a multi-core machine and a battery
whose state of health reaches 0 is now retired.

- Currency selection: a top-level `currency` key takes any ISO 4217 code.
  BREOS does not convert, so a run in another currency than EUR sets its own
  costs.
- `weather_file` names the App's weather file directly.
- East–West layouts in the optimizer search space.
- An annual network credit capped at the household's own network charges.
- Daily-target planner options: `overlap_policy = "hold_target"`, an optional
  battery-wear cost, planning at the start of each charging window, and
  planning on a day-ahead weather forecast.
- Battery replacement control in App: replacements can be turned off or
  skipped near the end of the project, and a battery at end of life can be
  retired so the project finishes PV-only. Results list the battery's state
  at the end of each project year.
- `App.revalue` re-prices a greedy battery run on another tariff schedule
  without simulating again.
- Monte Carlo and optimizer workers no longer oversubscribe the CPU.

See [CHANGELOG.md](CHANGELOG.md) for the complete list.

## 0.8.0

0.8.0 adds vehicles, AC-coupled batteries and shared PV, and brings the
electrical side of the PV array into the model.

- Vehicle-to-home (V2H) beside the home battery, in App and paired Monte
  Carlo ([ADR 0005](design/adr/0005-vehicle-to-home.md)).
- AC-coupled batteries with their own inverter
  ([ADR 0004](design/adr/0004-ac-coupled-batteries.md)).
- Collective self-consumption: `breos.Community` settles several households
  that share generation
  ([ADR 0006](design/adr/0006-collective-self-consumption.md)).
- String-level electrical checks, shading and mismatch, and several inverters.
- `solar_position = "auto"` as the default, quadrature reconstruction of
  15-minute irradiance, and an optimizer cache that returns every design it
  scored.

0.8.1 is a bug-fix release.

## 0.9.0

0.9.0 exports stored energy to the grid, limits the grid connection, and
changes five defaults. The changelog's upgrade table gives the key that keeps
each earlier default.

- Export to the grid in tariff periods from the vehicle (V2G) and from the
  home battery, at one export price list
  ([ADR 0010](design/adr/0010-vehicle-to-grid.md)).
- Site import and export limits in kVA, shared by PV, the home battery and
  the vehicle.
- Inverter replacement after 15 years, and opt-in battery replacement decided
  on NPV.
- New defaults: Perez transposition, Marion diffuse incidence-angle loss, the
  v2 calendar ageing model and a 0.5 C battery power limit.
- GHI-only weather, the PV loss stages as a time series, and
  `breos.prepare_site` for many panels that share one orientation.
- Optimizer fronts from every design scored, with a stop on the front's
  hypervolume and a polish step.

0.9.1 is a bug-fix release.

## 0.10.0

0.10.0 adds trackers, used batteries and country prices.

- Trackers brought level with fixed arrays: comparisons with measured data,
  shading between trackers, and trackers in the optimizer and in
  `breos.prepare_site`.
- Used batteries, as the first battery or as a replacement.
- Household cost presets for 25 European countries with their sources. Most
  still have provisional prices.
- Long studies that continue after an interruption, and faster runs.
- Weather from NASA POWER for when PVGIS is down.

## Next releases

- **0.11** — prices per time step, and support schemes.
  - Dynamic tariffs, demand response signals, and export decided from prices
    by the planner, for the home battery and the vehicle.
  - Loans and grants in the project economics, the internal rate of return,
    and the minimum support that makes a system economically viable.
- **1.0** — the rest of the recommended model defaults, with a documented
  upgrade note.

Not yet scheduled: switching the system's tariff from a given project year
(#402), and BLAST degradation under Monte Carlo.

## Model accuracy and validation

- Bring the measured-data checks on the
  [external validation](docs/modeling/validation.md) page into the standing
  drift suite, so per-dataset deltas are tracked in CI alongside PVGIS and
  PVWatts.
- The rest of the documented "recommended" model profile (physical beam IAM,
  mount-appropriate thermal coefficients) to become the default at 1.0. Perez
  transposition and Marion diffuse IAM became the defaults in 0.9.0.
- More pvlib physics behind the self-contained PV stage: extended
  cell-temperature and IAM options, and optional DC-side loss models
  (soiling, snow). DC cable losses are modelled from the string topology.
- A larger catalogue of inverters and modules with the datasheet limits that the
  string checks need: voltage and current limits of each MPPT input, the module's
  maximum system voltage and its Vmp temperature coefficient. The checks and the
  energy model per MPPT input are in 0.8.0.

## Economics

- Better sources for the provisional prices of the cost presets, and presets
  for countries outside Europe.
- Economic sensitivity analysis on top of `App.revalue`: switching values and
  economic uncertainty in Monte Carlo.
- Price-aware dispatch strategies beyond the 0.7 fixed-target and daily
  persistence modes.
- A tariff switch from a given project year (#402).
- Export prices by energy origin: a separate price for stored PV, such as the
  German market premium under §19(3b)–(3c) EEG, once the Bundesnetzagentur's
  formulas for the eligible share are read.
- A credit for network charges and levies on grid energy that a store feeds
  back, where a jurisdiction relieves them, once its application to
  households is confirmed.
- An annual cost for exporting from storage, such as a second meter's fee,
  and an annual limit on exported energy, such as a vehicle warranty's.

## Battery

- Per-chemistry aging for NMC and NCA in the native model, alongside LFP.
- BLAST under Monte Carlo (not scheduled).

## Performance and portability

- Conservative automatic worker defaults for CPU and memory, in place of the
  explicit `n_procs` (default 1) of Monte Carlo and optimization, with care for
  fanless laptops.
- A startup diagnostic and a benchmark/smoke mode for long runs.

## Onboarding and tooling

- Multi-config parameter sweeps and parallel batch runs.
- Paired Monte Carlo comparisons across designs and tariffs on the same
  sampled weather and demand.
- An offline `breos demo` command using clearly labeled synthetic inputs.
- A named LoadProfileGenerator adapter, beside the `custom` CSV path.

## Assumptions to bound

These stay as they are, but each needs a stated boundary before results lean
on it.

- Replacement thresholds are study decisions. 70% stays the documented
  default. Since 0.7.1 App and Monte Carlo can turn replacement off
  (`battery_enable_replacement`), so the replacement-disabled sensitivity is
  reachable from the stable facade; results that depend on the threshold
  should report it.
- Battery temperature needs an unambiguous meaning. An explicit 40 C becomes
  27.4 C under the default indoor transformation, so ambient, enclosure and
  measured cell temperatures should not share one indistinguishable input
  contract.
- BLAST selection changes aging while dispatch still applies the LFP
  temperature-capacity function. Exposing an NMC or NCA aging model must not
  imply that the whole pack model became chemistry-specific.
- The bifacial path keeps an unshaded front for fixed rows and adds rear
  irradiance. Trackers shade each other evenly over a module, without the
  bypass-diode effect, and they hide no sky light from each other.
- Monte Carlo represents only the uncertainty actually sampled. Historical
  weather resampling and annual demand multipliers say nothing about
  uncertainty in tariffs, degradation models, load timing, or future climate.

## Feature backlog

Features suggested by a comparison with the
[PV-BESS-Analysis-Tool](https://github.com/ARa2of/PV-BESS-Analysis-Tool)
(December 2026). They have priorities but are not scheduled for a release.

| Feature | Priority |
|---|---|
| Xu degradation model as an additional, independent aging engine, beside the native model and BLAST | High |
| Optimization of seasonal overnight charging targets | High |
| Independent sizing of each replacement battery | High |
| Financial scenarios based on the warranty compared with scenarios based on degradation | Medium |

Replacement sizing would extend the lifetime optimization. Today a 10 kWh
battery is replaced with another 10 kWh battery. With falling storage
prices, the optimizer could size each successive battery as a separate
investment.

## Under consideration

Suggestions borrowed from the islanded-HRES literature, recorded so they are
not lost. None of these is decided. They belong in the sections above only
after a deliberate call to take them on, and the notes below are the arguments
for and against, not designs.

- **Excess-energy index.** `EEI = excess / PV production`, with excess as
  `PV_AC_Export` plus `PV_DC_Curtailed`. Both are already in the ledger, so
  the diagnostic is nearly free. As an optimization objective it is close to
  degenerate under flat feed-in pricing, where NPV already values exported
  energy, so it earns its place only alongside an export cap, which 0.9.0
  added.

- **Pareto-front quality diagnostics.** Hypervolume, spacing, and maximum
  spread over repeated seeds, to say whether an NSGA-II front converged and
  how much it varies run to run. Hypervolume needs only a documented reference
  point. IGD needs a reference front, which for this problem can only be the
  pooled non-dominated set across the runs being compared, making it a
  within-experiment number rather than a score. Open question: is the audience
  a reviewer, who wants the full statistics, or a user, who wants a
  converged-or-not flag for much less work?

- **Knee-point selector.** One recommended design off the front, by minimum
  normalized distance to the utopia point. The objectives are a percentage, a
  euro amount, and a ratio, so the normalization decides the answer and would
  have to be a stated convention. Open question: choosing a knee makes BREOS
  opinionated about trading grid independence against NPV, which is a product
  decision before it is a feature.

- **Autonomy days as a battery parameterization.** `E_b_max = P_load_avg *
  A_d / (DoD * eta)`, resolved to `battery_kwh` at config load. Not a better
  decision variable, since the search space is unchanged, but closer to how
  practitioners state a requirement or a bound.

- **Profile-complementarity metric.** Correlation-style diagnostics over two
  or more normalized load profiles, to say whether building-to-building
  transfer could pay before any transfer is modeled. Needs no simulation and
  no dispatch change. Collective self-consumption (#421) is implemented for
  0.8, and this metric would help say for which buildings it is worth running.

- **Islanded operation.** Since 0.9.0 a site limit can curtail export and
  leave load unserved, and results report both. Operation without a grid
  connection would add a loss-of-power-supply index and an economics path
  that does not assume a grid bill. Open question: "simulator for PV and
  storage for buildings" currently means grid-connected buildings throughout
  the code, and declining this is a legitimate answer.

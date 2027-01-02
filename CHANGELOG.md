# Changelog

All notable changes to BREOS are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- `battery_lifetime_years` sets an age limit for the battery: it is replaced at
  that age or at `battery_eol_percentage`, whichever comes first. The default is
  `"never"`. The optimizer takes it as `[battery] lifetime_years`. Each
  end-of-life event has a `trigger`: `"capacity"`, `"age"` or `"both"`.
- `battery_location = "outdoors_shade"` ages the battery at the weather's air
  temperature. The default, `"indoors"`, is as before. The optimizer takes it as
  `[battery] location`.
- `calendar_model` accepts `lfp_lab`, `lfp_lab_low` and `lfp_lab_high`: one
  calendar ageing law fitted to laboratory storage tests of three LFP cell types,
  with the middle, the slowest and the fastest rate.
- `calendar_model` accepts `naumann_lam_field_calibrated_v3_low` and
  `naumann_lam_field_calibrated_v3_high`: the default law with the rate of the
  slowest and of the fastest of the five homes it was fitted to.
- `battery_replacement_delay_to` lets `battery_replacement_decision = "economic"` also
  try a later replacement, at every 0.05 of health down to this value (#549). The
  optimizer takes it as `[battery] replacement_delay_to`. It is off by default.
- Five prices per unit under `[costs]`, such as `storage_cost_per_kwh`, also take a list
  of `[size, price]` pairs, so that a large system pays less per unit (#579). One
  number gives the same results as before.
- `calendar_model = "lfp_lab_xu"` fits the storage equation of Xu et al. (2018) to
  the same laboratory tests. It cannot be combined with `enable_resistance_fade`.
- `cycle_model` chooses the cycle ageing law of the native engine, for the home
  battery and the vehicle: `naumann` (the default, as before),
  `naumann_throughput`, without a credit for shallow cycles, and `naumann_linear`,
  a check for heavy use. The optimizer takes both settings under `[battery]`.
- `breos.pick_designs` names a few designs of a sizing search: the one with the
  best NPV, and the one with the best NPV at each level of grid independence you
  give, with the NPV each gives up. It simulates nothing.
- `breos.battery_steps` puts the scored battery sizes of one roof side by side, with
  the NPV and the grid independence that each step to the next size adds. It
  simulates nothing.
- `breos sweep --n-procs` runs a sweep in several processes, with the same CSV and
  with or without a restart file.
- `optimization.method = "size_grid"` sizes a system from a coarse grid of module
  counts and battery sizes, with steps to the neighbours of the best designs.
  It has no random seed and stops at `optimization.max_designs` (400). NSGA-II
  stays the default.
- `breos.financing.financed_projection` adds support and a loan to a cost
  projection: a grant now or later, a tax credit over several years, and a loan
  with yearly payments. It gives the NPV, the payback, the yearly return (IRR),
  the owner's money on day one and the lowest cash balance.
- `App` takes `[[support]]` and `[loan]`, and reports the owner's money with them
  beside the values without: `financed_npv`, `financed_payback_year`,
  `financed_irr`, `own_money`, `support_total`, `loan_payment_per_year` and
  `lowest_cash_balance`. `App.revalue` changes them without a new
  simulation, unless `battery_replacement_decision = "economic"`, and
  `breos sweep` shares one simulation between such runs where it can.
- Every `App` result has `irr`, the yearly return of the investment, and
  `minimum_grant`, the smallest grant that brings its NPV to zero, with its share
  of the investment.
- `[export_tax]` takes a yearly tax on the export income above a limit, in App, Monte
  Carlo and the optimizer. No cost preset sets one.
- `[[tariff_change]]` moves the system to another tariff, flat or time-of-use, and
  to other smart charging from a given project year. The household without the
  system keeps its tariff. `provenance.tariff_changes` records each change (#402).
- `[[tariff_option]]` lists the tariffs on offer, and `App` bills each project year
  at the cheapest, for the home with the system and for the one without.
  `tariff_by_year` and `reference_tariff_by_year` name them, and
  `provenance.tariff_options` has the bills of every offer. For self-consumption
  only.
- `cost_analysis_projection` records its discount rate in `attrs["discount_rate"]`.
- The optimizer takes the experimental `smart_charging.mode = "daily_persistence"`:
  each design with a battery plans its own days, as in `App`. Not with BLAST
  ageing, `weather_by_year`, a restart file or another `forecast`.
- `App` results give the peak power of the house load, of the import and of the
  export in the first year, with the time of the last two, the load factor and
  the largest step change. With site limits they also give the hours in which a
  limit binds. `breos.plotting.plot_load_duration` draws the load duration
  curves. `CommunityResult.peak_power` has the peaks of each site of a community
  and of all sites as one (#618).
- BLAST ageing runs compiled with SciPy 2.0 too. Before, it fell back to the slower
  Python code, with the same results.
- Load files with UTC offsets are placed on the local clock about eight times
  faster when no reading lies across two local steps (#639).
- `smart_charging.target_usable_fraction` also takes a list of twelve targets,
  January to December, for `mode = "fixed_target"`.
- `smart_charging.target_interval = "hour"` lets the experimental
  `daily_persistence` planner plan each hour of the day, so the battery can
  charge in the cheapest hours and hold energy for the dearest ones. The plan
  prepares for the last ten days at once instead of repeating yesterday, and a
  weather forecast also brings the errors it made on past days.
- `tariff.price_file` reads a price for each hour or quarter hour from a CSV file,
  for contracts with market prices. With `daily_persistence` the battery charges
  in the cheap hours of each day. `breos.App` only.
- Monte Carlo can give each run its own path of electricity prices.
  `import_price_uncertainty` and `export_price_uncertainty` (`[montecarlo]` or
  `--import-price-uncertainty`, `--export-price-uncertainty`) are the standard
  deviation of the yearly change of the logarithm of each price, and
  `price_correlation` ties the two. The mean price stays the configured one.
- Monte Carlo can keep a draw for a whole run. `load_level_uncertainty` is the
  standard deviation of the household's use, and `import_price_growth_uncertainty`
  that of the yearly growth of the import price. Both are off by default.
- Monte Carlo takes `[[montecarlo.price_path]]`, a projection of the import or the export
  price, with an optional low and high case. Each run keeps its place between them.
- `investment_uncertainty` and `om_uncertainty` give each Monte Carlo run its own
  investment and operation cost.
- `breos.sampling_limits` and `breos montecarlo --sampling-error` show how far the
  statistics of a study can be off because it has few runs. `breos.compare_runs` compares
  two systems run by run.
- `run_montecarlo(progress=...)` is called after each run, and can stop the study.
  `breos montecarlo --progress` shows the count.
- `breos montecarlo --output runs.parquet` writes the tables of a study as Parquet
  files, which are smaller and faster to write and read. It needs the new extra
  `breos[parquet]`. CSV stays the default (part of #573).
- The Monte Carlo summary of `npv_savings` has `negative_probability`, the share
  of runs that end with a loss.
- Monte Carlo takes `[[support]]` and `[loan]`. Each run has `irr` and, with them,
  `financed_npv`, `financed_payback_year`, `financed_irr` and
  `lowest_cash_balance`; the summary describes their spread.
- The optimizer, `evaluate_design_list` and `evaluate_projected_design` take
  `[[support]]` and `[loan]`, and report the owner's money beside the NPV
  without them. `financials.npv_objective = "financed"` sizes the system by
  the owner's NPV, and `constraints.max_own_money` limits what the owner pays on
  day one. Every design has `Projected_IRR`.

### Changed

- **Migration:** the default `calendar_model` is `naumann_lam_field_calibrated_v3`, for
  the home battery and the vehicle. It is fitted to laboratory storage tests and to the
  same five home systems as v2, with their corrected ages. The 0.10 default,
  `naumann_lam_field_calibrated_v2`, lost capacity too fast. In the Porto quickstart
  home the battery keeps 75 % of its capacity after 20 years without a replacement,
  instead of 65 %. At the end-of-life threshold of 70 % it is no longer replaced, and
  the savings are 3123 EUR instead of 951 EUR. This covers the loss of capacity
  only; with `battery_eol_percentage = 0.80` it is replaced after 14 years and
  the savings are 1106 EUR. To keep the 0.10 results, set
  `calendar_model = "naumann_lam_field_calibrated_v2"`, also under `[vehicle]` and the
  optimizer's `[battery]`. A saved battery state names its model, so continuing one
  needs that setting too.
- A setup that names no solar panel now gets a 460 W home panel of 1762 × 1134 mm,
  `Trina_TSM_460NEG9R28`, instead of the 550 W `Suntech_STP550S_STC`, a large
  commercial format. The same number of panels gives about 16 % less power: ten
  panels are 4.6 kWp, not 5.5. Set `pv_module = "Suntech_STP550S_STC"`
  (`[pv] module` in the optimizer) for the results of 0.10. The PV functions and
  `PreparedSite.orientation` have the same default, in place of `Generic_400W`.
- Without module dimensions, the optimizer takes the panel area from its power and
  efficiency. Before, every panel counted as 2.58 m². `Generic_600W_Bifacial` is now
  2.83 m². Panels without an efficiency still count as 2.58 m².
- BREOS no longer buys a replacement battery in the last three years of the
  project. The old battery stays in service below its end-of-life threshold.
  Before, a battery that wore out a few months before the end was replaced at
  full price.
  `App`, communities, Monte Carlo and the optimizer now use
  `battery_replacement_min_remaining_years = 3` (`[battery]
  replacement_min_remaining_years` in the optimizer); set `0` for the results of
  0.10. Only projects whose battery wears out in the last three years change, and
  a project of up to three years replaces no battery. A study that continues or
  extends a restart file simulates the last three saved years again, not one.
  `BatteryConfig`, `simulate_energy_balance` and the battery of a vehicle keep
  the default `0`.

- Monte Carlo studies with a battery are faster on the Numba backend, with the same
  results to the last digit. On a Linux laptop with ten workers, a study of 200 runs
  of 20 years in 15-minute steps takes 2.2 s instead of 4.5 s, and 500 hourly runs
  take 1.7 s instead of 2.6 s. With one worker they take about a quarter less time.
  The daily planner takes about a third less. The first run after an installation
  compiles about half a second longer.
- On the Numba backend, battery runs in 15-minute steps take about a fifth less time:
  20 years in 0.11 s instead of 0.14 s. Results stay the same.
- `breos sweep` loads the weather once for designs that differ only in the PV system.
  A sweep takes about a tenth less time. Weather that is not kept on disk is
  downloaded once per process, not once per design, and the `retrieval` record of each
  run is then that of the one download. `Community` sites share weather too.
- Pricing an energy community takes less than half the time and needs less memory:
  1.6 s instead of 3.7 s for 21 sites over 10 years, with the same accounts.
- `smart_charging.target_interval = "hour"` runs about three times as fast on the
  Numba backend, with the same results to the last digit: 20 hourly years take 1.1 s
  instead of 3.7 s. This holds for the persistence forecast, without battery export
  or site limits. The first run after an installation compiles about 5 s longer,
  as with one target per day.
- The result format, `result_schema_version`, is `"2"`: some result fields are gone
  (see Removed). No field has a new name or meaning.

### Removed

- `breos.export_results`. Write the frames with `DataFrame.to_csv`.
- `breos.plotting.plot_timeseries`. `plot_breakeven` now needs the discounted columns
  that `cost_analysis_projection` writes.
- Result fields that repeated another one or always held the same value:
  `external_rlp_file` and `external_rlp_file_sha256` in the Monte Carlo provenance
  (see `load_profile.file` and `load_profile.sha256`), `solar_position` of a
  community site (see `pv_model.solar_position`), `release_phase` and `notes` of the
  battery models, `objective_basis` in the optimizer details and
  `SimulationSummary.vehicle_degradation_tracking`.
- Names that nothing in BREOS used: `InverterConversionResult.total_dc_input_w` (add
  its three parts), `MonteCarloYearCache.weather_key`, `breos.utils.is_leap_year` (use
  `calendar.isleap`), `breos.weather.HAS_OPENMETEO`, the time ticks of
  `DegradationDay`, and `vehicle_allow_terminal_replacement` of `project_years` (set
  `allow_terminal_replacement` on the vehicle).
- `breos.tariffs.get_tariff_schedule` (use `get_schedule_definition(name).schedule`) and
  `breos.tariffs.resolve_flat_tariff` (use `ReferenceTariffSpec(prices).resolve(index,
  timezone)`).
- `age_degradation_percent` of `resolve_pvwatts_losses`, which no caller passed.
- `solar_position`, `model_options`, `pricing`, `tariff` and
  `battery_replacement_treatment` of `SolarDesignProblem`. Read them from its `study`.

### Fixed

- `breos.nasa_power` can be used after `import breos`, without its own import.
- `value_year_rows`, `discount_cashflows` and `calculate_lcoe_from_projection` compute
  in double precision when a column holds 32-bit floats. Rounding could report a
  payback for a system that falls a cent short of it. Only callers that pass such
  columns see other values: App, the optimizer and Monte Carlo do not use them.
- `breos run --output` refuses a path that is the config, weather, load, battery
  temperature or car trip file of the run. It used to write the result over that
  file.
- `breos montecarlo` checks its outputs against the load, battery temperature and
  car trip files before the study. It used to refuse them only after the last run,
  so the results were lost.
- `InverterSpec.as_app_config()` passes the AC cable and the lifetime to App. It
  refuses a spec with an efficiency curve, temperature derating, night consumption
  or `charges_battery=False`, which App takes only in its `inverters` table. It used
  to drop all of these without a message.
- The battery export margin in `provenance.smart_charging.export_margin_table`, and
  its warning, use the efficiency stated in `[[inverters]]`. They used the top-level
  `inverter_efficiency`, 0.96 by default. Energy and money results do not change.
- The `resolved_config` of a run with `[[inverters]]` can be run again. BREOS accepts
  `inverter_ac_rating_kw` and `inverter_efficiency` beside `[[inverters]]` when they
  equal the values the inverters give, and still refuses other values.
- The optimizer refuses a grid carbon intensity in `[emissions]` that is negative,
  not finite or not a number. A negative one gave avoided emissions with the wrong
  sign.
- Rounding on an idle battery no longer changes how fast the next charge or
  discharge looks to the native ageing model. The last digit of the state of
  charge could make a false turning point, so a half cycle could start at the end
  of the idle time and not at its beginning. A step of at most 1e-9 of SOC between
  two samples is now no move, the limit that already applies to two equal swings.
  For the same reason a cycle of 1 % depth, the smallest that ages the battery,
  now counts whatever its last digit. Of the 19 App reference cases only the one
  with a car changes: with a charger that feeds the home only, the car battery's
  final health goes from 94.382 % to 94.384 %, now the same on the oldest and the
  newest supported NumPy. BLAST results are unchanged.

## [0.10.0] - 2027-01-01

BREOS 0.10.0 sizes and prepares systems on trackers, models used batteries, has
cost presets for 25 European countries and lets long studies continue after an
interruption. Many runs are faster. Runs with the Portuguese, German or Spanish
cost preset give other financial results than in 0.9.1.

### Added

- `weather_provider = "nasa-power"` (`--weather-provider`) takes the weather from
  NASA POWER, for use when PVGIS is down. `weather_year` chooses a typical year
  built from the months of 2005 to 2023 by the method of ISO 15927-4 (the
  default), the real year with sunlight nearest to the average, or a named year.
  PVGIS stays the default. NASA POWER has no terrain shading and a coarser
  sunlight grid; at seven sites its typical year gave 0 to 18 % less sunlight on a
  tilted surface. `breos.fetch_nasa_power_weather` returns the same weather.
- When a PVGIS download fails, the error lists the ways to continue: try again
  later, set `weather_file` or use `weather_provider = "nasa-power"`.
- `dual_axis_layout` describes a group of dual-axis trackers: the size of one
  tracker, the number of trackers and their spacing. They then shade each other
  when the sun is low. Without it, a dual-axis tracker stands alone, as before.
- `breos.prepare_site` takes panels on single-axis and dual-axis trackers, with the
  tracker settings of an array.
- `[pv] tracking` puts every design of an optimizer study on single-axis or
  dual-axis trackers. The search then chooses the module count and the battery.
  `evaluate_projected_design` and `evaluate_design_list` take trackers too.
- `battery_initial_soh` starts a project with a used battery, for example 0.8
  for one with 80 % of its capacity left. The battery continues its ageing curve:
  BREOS repeats a reference day (25 °C, one cycle between 80 % and 20 %) until a
  new battery reaches that health. `[battery_history]` describes another past.
  The result reports the years and full cycles the past implies. This works with
  the native and the BLAST models.
- The optimizer starts every design with a used battery when `battery.initial_soh`
  is below 1, with its past in `[battery.history]`. `battery.replacement_soh`
  replaces a worn battery with a used one, and `battery.replacement_cost_per_kwh`
  prices each replacement by the capacity of the design. `calculate_costs` takes
  the same price as `replacement_cost_per_kwh`. With used batteries, the
  provenance of the optimizer and of Monte Carlo records their health and past.
- Cost presets for homes in Austria, Belgium (Flanders), France, Great Britain,
  the Netherlands and Switzerland: `residential_at`, `residential_be`,
  `residential_fr`, `residential_gb` (GBP), `residential_nl` and
  `residential_ch` (CHF). They use prices for 2027 where these are known and name
  the source and date of each price. The PV price of `residential_fr` and the PV
  and battery prices of `residential_be` are provisional, because their sources
  do not state the VAT.
- Provisional cost presets for homes in Denmark, Finland, Ireland, Italy,
  Luxembourg, Norway and Sweden. The PV or battery prices, or both, come from
  single sellers or comparison sites.
- Provisional cost presets for homes in Bulgaria, Croatia, Cyprus, Czechia,
  Estonia, Greece, Latvia, Poland and Slovakia. The PV and battery prices come
  from single sellers or comparison sites.
- `[costs] installation_cost_per_kwp` and `installation_cost_pv` price a PV
  system the way offers and surveys quote it: per installed kWp, plus a fixed
  part that a system without modules does not pay. Both are 0 by default.
- `breos list cost-presets` and the options page show which prices of a cost
  preset are provisional, so without a survey or public source behind them.
- `[costs] battery_replacement_cost_fixed` adds a price to each battery
  replacement that does not depend on its size, such as labour. It is 0 by
  default. Until now a replacement could only cost the price per kWh, or a whole
  price of your own. A whole price (`battery_replacement_cost`) replaces the
  calculated one, so include the labour in it.
- `[costs] inverter_cost_fixed` adds a price for each PV or hybrid inverter that
  does not depend on its size, and `battery_inverter_cost_fixed` the same for an
  AC-coupled battery's own inverter. `inverter_replacement_labour` adds the
  labour of each inverter replaced at the end of its own life, not of a battery
  inverter replaced with its battery. All three are 0 by default, in App, Monte
  Carlo, sweeps, communities and the optimizer.
- `battery_replacement_soh` replaces a worn battery with a used one, which brings
  its own age, use and resistance. It needs `battery_replacement_cost`, the price
  of that battery. The estimated residual value then uses that price and the
  health left compared with the health of the used battery.
- `optimize_system_multi_objective(restart_file=...)` saves every design the
  search scores, so that an interrupted search can continue. The same call made
  again simulates the missing designs, and only the last project year of the
  saved ones (more with `battery.replacement_min_remaining_years` above 1). Its
  result is bit for bit that of an uninterrupted search.
  `details["evaluation_counts"]["from_restart_file"]` counts the designs that
  started from the file. The same call with another `n_gen` also continues, and
  gives the result of a new search with that `n_gen`. A file from another BREOS
  version, or from a search with other settings or input data, is refused. A
  search with `battery.replacement_decision = "economic"` cannot be saved.
  Ctrl-C now also stops a search with `n_procs` above 1, which used to wait for
  its workers.
- `extend_search_horizon` scores the designs of a saved search again over a
  longer horizon, for example 30 years after 20. It simulates only the years
  that change, 11 of 30 in this example (more with
  `battery.replacement_min_remaining_years` above 1), and each design's values are bit for
  bit those of a new projection. It is not a new search: it adds no designs, and
  a new search over the longer horizon can find others. The extension writes its
  own file and only reads the saved one.
- `evaluate_design_list` scores a table of designs without a search, for example
  a whole design grid or a few product combinations. The values are those that a
  search gives the same designs. With `restart_file` an interrupted list can
  continue and a saved list can take more designs, and with `extend_from` it can
  start from the saved file of a list over fewer years.
- `breos sweep --restart-file FILE` saves every simulated run, so that an
  interrupted sweep can continue: give the same command again. With
  `--extend-from FILE`, the saved file of the same sweep over fewer
  `projection_years`, and a new `--restart-file`, a sweep simulates only the
  first year and the years that change, 12 of 30 after 20 (more with
  `battery_replacement_min_remaining_years` above 1). The CSV is the same as
  that of a new sweep. A sweep with economic battery replacement, a vehicle or
  `daily_persistence` smart charging cannot be saved.
- `breos montecarlo --restart-file FILE`, and `run_montecarlo(restart_file=...)`
  in Python, save the runs of a Monte Carlo study, so that an interrupted study
  can continue: give the same command again. With `--extend-from FILE`
  (`extend_from`), the saved file of the same study over fewer years, and a new
  `--restart-file`, each run simulates only the years that change, 11 of 30 after
  20 (more with `battery_replacement_min_remaining_years` above 1), and draws weather and load only for the new years. With a `seed`, the
  results are bit for bit those of a new study. A study with economic battery
  replacement or a vehicle cannot be saved.
- A saved study can start another one with a new end-of-life rule for the
  battery: `eol_percentage`, `enable_replacement`, `allow_terminal_replacement`,
  `replacement_min_remaining_years` and `skipped_replacement_action`. Change the
  config and use `extend_search_horizon`, `extend_from` or `--extend-from`, over
  the same horizon or a longer one. Each design or run simulates again from the
  first year in which its battery reaches the old or the new `eol_percentage`,
  or as for a longer horizon if that is earlier.
  Its values are bit for bit those of a new projection with the new rule. The
  designs of a search stay the ones that it chose under its own rule.
- Each cost preset says where its prices come from, and which have no recorded
  source: `breos list cost-presets --json` and the packaged options page.
- A community household that already has PV of unknown size can take part with
  its meter readings: `[participants.metered]` names a CSV file with a year of
  net 15-minute import and export. Its export enters the pool, and its savings
  are the gain from sharing alone.
- `breos convert-meter --source eredes FILE.xlsx house.csv` turns the
  quarter-hour workbook of an E-REDES supply that injects into that CSV file. It
  prints the period, the totals, and the estimated and filled readings, and does
  not copy the supply point or meter number. Reading Excel files needs the new
  extra: `pip install "breos[excel]"`.

### Changed

- Single-axis trackers with `backtrack = false` now shade each other when the
  sun is low, for the row spacing that `gcr` gives. Until now `gcr` had no
  effect on them. For 20 modules in Porto the yearly DC energy falls by 1.4 %
  at a `gcr` of 0.2, 4.7 % at the default 0.35 and 9.0 % at 0.5. Trackers that
  backtrack, which is the default, give the same results as before.
- Some configs that ran before are now refused. A rate of 1 or more is a
  percentage given as a fraction: write 0.05 for 5 %. This applies to
  `discount_rate`, `inflation_rate`, `import_price_escalation` (also in
  `[reference_tariff]`) and `om_escalation`, in App and the optimizer. The
  `[location]` table of App and of a community takes only `latitude`,
  `longitude` and `timezone`; it ignored other keys, so remove them. The
  optimizer checks a top-level `gcr` for fixed panels too, where it has no effect:
  remove it, or give a number above 0 and at most 1.
- App and Monte Carlo warn about a weather file whose metadata states coordinates more than
  50 km from the location, for example with latitude and longitude swapped, and
  about a time zone more than 3.5 hours from the solar time of the longitude.
  The run continues, and its results do not change.
- The electricity prices of the `residential_pt` cost preset are the regulated
  ones for 2027 at 6.9 kVA (ERSE). Import costs 0.2153 EUR/kWh (was 0.2582) and
  the fixed charge is 0.4576 EUR per day (was 0.30). Export pays 0.027 EUR/kWh
  (was 0.04), the middle of three offers of two suppliers for the surplus of a
  home, which is sold when solar power is cheap. The PV and battery prices stay
  and are provisional.
- The `residential_de` and `residential_es` cost presets have new prices, each
  with a source. In Germany, import costs 0.33 EUR/kWh (was 0.4042), export pays
  0.07 (was 0.079), the fixed charge is 0.4904 EUR per day (was 0.30), PV costs
  6900 EUR plus 722 EUR/kWp and a battery 1321 EUR plus 268 EUR/kWh (was 400 EUR
  plus 500 EUR/kWh). For a small plug-in system, set `installation_cost_pv` to 0,
  so that the 6900 EUR do not apply. In Spain, import costs 0.1949 (was 0.2841),
  export pays 0.03 (was 0.08), the fixed charge is 0.5056 EUR per day (was 0.30),
  PV costs 1487 EUR/kWp and a battery 780 EUR/kWh. Both PV prices include a simple
  inverter of 0.8 kW per kWp.
- The price of a hybrid inverter is now 102.48 EUR/kW by default and in the
  Portuguese and German presets, the value of its source; it was 102.58. A DC-coupled system with a battery costs
  0.10 EUR less for each kW of its inverter, at the start and at each inverter
  replacement.
- The optimizer's `battery.initial_soh` is a fraction, as in App: 0.8 instead of
  80. A value above 1 is refused. Below 1 the battery now starts with the age and
  use of its past, not only with less capacity, so results change, and the value must
  be above `battery.eol_percentage`.
- The optimizer refuses `battery.enable_resistance_fade = true` with the BLAST
  engine when it reads the config, as App does. The key takes only true or false.
- The BLAST state that `return_degradation_state=True` returns holds only the
  newest value of each model array, as the native state does. It held one value
  per simulated day, 1.6 to 3.5 MB as JSON after 19 years, and is now about
  1 kB. Results do not change, and states saved by earlier versions still load.
  Code that read the daily history from the state can use the `SOH` and
  `Cumulative_FEC` columns of the daily degradation table.
- Without Numba, runs with module-shaded strings in parallel on one input are
  about 10 % faster. The open-circuit voltage of an input is now solved only at the
  steps where it decides whether the inverter starts. Results do not change, but
  the solver's count of recovered steps can be lower.
- The yearly cost projection takes about a third of the time, 1.6 instead of
  4.9 ms for 25 years. The optimizer runs it once per design and Monte Carlo
  once per run. Results do not change.
- With Numba, runs with `pv_strings[i].module_shading` are much faster. A year
  of a test roof with 28 modules takes about 1 s instead of 25 s when its four
  strings share two MPPT inputs, and about 1.4 s instead of 12 s when each has
  its own. Two new solvers find the best operating point: one for a string
  alone on its input, one for strings in parallel. They use up to 8 of the CPUs
  that the process may use, and one in the worker processes of the optimizer
  and Monte Carlo. The number of CPUs does not change the results.
  Results change slightly. On the test roofs, a string alone on its input gives
  up to 0.31 W more in an hour, and an input with several strings up to 1.2 W
  more. The annual DC energy is up to 0.001 % higher, and 0.0024 % where tight
  current limits hold the input back. Runs without Numba, modules with a stated
  breakdown voltage and modules with more than two parallel cell strings keep
  the earlier solver and its results. With module shading, `execution_backend`
  can therefore change the results.
- Runs start faster. `import breos` takes 0.02 instead of 0.9 s, because pandas,
  pvlib and SciPy load only when they are needed, and `breos --help` takes 0.5
  instead of 0.8 s. Load, temperature and inverter data are prepared once per
  projection, not once per year. Results do not change.
- Configurations with large shading tables are copied and recorded faster.
  Results do not change.
- With Numba, `evaluate` of a prepared orientation takes about half the time:
  2.5 instead of 5.5 ms for a panel and an hourly year. The compiled solve agrees
  with the Python one within 1e-12 W; `execution_backend="python"` gives the same
  bits as before. Panels whose shading tables share their axes can come as one
  mapping with an array of all tables.
- With Numba, BLAST battery ageing runs in compiled code. Results do not change.
- The optimizer and Monte Carlo are faster. They compute the money and the
  headline figures of a design or run directly from its yearly totals, and build
  the yearly tables only when they are asked for. A Monte Carlo study with PV
  only converts each weather year once. Results do not change.
- With Numba and the native ageing model, battery runs without a car or a daily
  planner are faster: the ordinary days of a year are dispatched and aged in one
  compiled call, and the years of a projection reuse one results matrix. Results
  do not change.
- Runs with an electric car are faster in the same way. Results do not change.
- So are runs with the daily planner (`daily_persistence`), except on the days
  near a clock change and at the ends of the year. This needs the native ageing
  model, the default settings `forecast = "persistence"` and
  `decision_boundary = "civil_day"`, at least two `target_levels`, and no site
  import or export limit. Results do not change.
- With Numba, the first run after an installation can take longer than in 0.9.1,
  because more code is compiled: up to 4 times with module shading. It compiles
  only the parts that the run uses, such as an electric car. Results do not change.
- The summary of `breos run` names where the prices come from: the cost preset or
  the BREOS defaults, and the prices of your own.
- `breos run`, `breos sweep` and `breos montecarlo` check for a missing folder or
  permission at the output before they simulate.
- A sweep or Monte Carlo study without Numba suggests installing `breos[fast]`.
- `breos --version` answers without loading the simulator.
- The `breos` command starts through `breos.__main__`, and `python -m breos` now
  works too. An editable installation needs `uv sync` or `pip install -e .` once
  more.

### Fixed

- An AC cable that would lose more than 50 % of the inverter's rated power is
  refused, as are such cables of several inverters. BREOS ran it and could report a
  loss that was too low. It points to a wrong length, cross-section or voltage
  (#633).
- With a BLAST ageing model, a replacement battery took the cell temperature of
  the battery it replaced as its own first temperature. It now starts at the
  temperature around it.
- A module-shaded string alone on its MPPT input lost power, or delivered
  nothing, in hours when the maximum MPPT voltage fell inside the voltage drop
  at a bypass diode's switch. It now runs at that voltage, with and without
  Numba.
- Strings with module shading in parallel on one MPPT input could lose power, or
  deliver nothing, in hours when the input's or a string's maximum current
  limited them. The search no longer drops a voltage range because a tabled
  current reads slightly too high, and looks again where such a limit binds
  (#634).
- `breos sweep` refuses an `--output` that is one of its own inputs: the config,
  or a weather, forecast, load, battery temperature or car trip file that a run
  reads, also one from the `weather/` directory. It wrote the CSV over that
  file. `breos montecarlo` now refuses the car trip file too.
- Avoided emissions use net import and export where they offset each other at the
  meter within a step, as the bill does. The energy was charged at the grid
  factor and credited at the export factor, although it never crossed the meter.
  Totals change only where there is such an offset, for example when a vehicle
  charges while the battery exports, and a separate export factor. Yearly tables
  of a vehicle without its reference household can also change with one factor (#635).
- `breos run --output` refuses a path that is the config, weather, load, battery
  temperature or car trip file of the run. It used to write the result over that
  file.
- `breos montecarlo` checks its outputs against the load, battery temperature and
  car trip files before the study. It used to refuse them only after the last run,
  so the results were lost.
- The battery export margin in `provenance.smart_charging.export_margin_table`, and
  its warning, use the efficiency stated in `[[inverters]]`. They used the top-level
  `inverter_efficiency`, 0.96 by default. Energy and money results do not change.
- The `resolved_config` of a run with `[[inverters]]` can be run again. BREOS accepts
  `inverter_ac_rating_kw` and `inverter_efficiency` beside `[[inverters]]` when they
  equal the values the inverters give, and still refuses other values.
- The optimizer refuses a grid carbon intensity in `[emissions]` that is negative,
  not finite or not a number. A negative one gave avoided emissions with the wrong
  sign.
- In 15-minute runs on hourly PVGIS weather, PV came too early against the load and the
  tariff: by 22 minutes with PVGIS-ERA5 and about 3 minutes with PVGIS-SARAH3. Each
  quarter-hour is now read at its own middle. Yearly PV energy hardly changes. With a
  battery and a day and night tariff, the net present value of a Melbourne example falls
  by 1.7 %. Hourly runs do not change.
- The Portuguese tariff examples sell at 0.027 EUR/kWh, as the `residential_pt` preset
  does. They sold at 0.05.
- When PVGIS or NASA POWER is down, the error says so and names the other service. A
  failed NASA POWER download showed only the network error.
- `dual_axis_layout` on panels without `tracking = "dual_axis"` gives a warning. It had
  no effect, and BREOS did not say so.
- `Site_Baseline_Grid_Import` in `App.timeseries()` is the load when the site has no
  limit. It was 0. No result used it.

## [0.9.1] - 2026-12-22

BREOS 0.9.1 is a bug-fix release. It fixes wrong results and crashes found in
an audit of 0.9.0, mostly in how weather and load files are read and in how the
site connection limits work with batteries and vehicles. No configuration key
or CLI flag is added, renamed or removed. Some results change, and some input
files that 0.9.0 accepted are now refused with a message.

**Rerun these studies:**

- Any study with a weather or battery-temperature file whose dates are not in
  ISO 8601 form, unless you checked that days and months were read correctly.
- Any study with a dated load file that does not start on 1 January.
- Any study with an EPW file that has missing readings.
- Any study with `[export].site_export_limit_kva` and `export_periods`.
- Any `daily_persistence` study with `[export].site_import_limit_kva`.
- Any energy community that reports `Grid_Charge_Cost`.

The fixes for input files (#621 to #625) change results only for the files they
name. Files with ISO 8601 dates that start at 1 January 00:00 give the same
results as in 0.9.0, except a dated load file that does not hold each date of
its year once, which is now refused.

The fixes for the site export limit (#626 and #627) change results only at a
site whose export limit binds. A home battery or vehicle must also have
`export_periods`, or an AC-coupled battery must sit beside an inverter with
`charges_battery = false` under a zero export limit.

### Changed

- The optimizer models the PV once for each orientation and scales it by module
  count, instead of once for each array. Every result is the same bit for bit
  (#638).

### Fixed

- Weather and battery-temperature files with `dd.mm.yyyy`, `dd-mm-yyyy`,
  `dd/mm/yy` or `dd/mm/yyyy hh:mm AM` dates had day and month swapped on days 1
  to 12 of each month, without a message. BREOS now reads the whole column in
  one date format. A file that mixes formats, or whose dates fit both day/month
  and month/day, is refused. So is one whose dates go back in time, unless the
  year comes first (#621).
- A dated `custom`, `bdew_h0` or `ree_2.0td` load file is placed by its own
  dates. A July to June file was placed from 1 January, which put its summer in
  winter, or refused over a missing 29 February when its timestamps had UTC
  offsets. A dated file that misses a date or holds one twice is refused, such
  as 8760 hours from 1 January 2024 (#622).
- Load files read the same date formats as weather files. A format BREOS did
  not know was taken for a text label, so the file's gaps were not checked. UTC
  offsets after a date with dots or spaces, such as `2025.01.13 00:00+01:00`,
  were ignored, which moved the load by the offset. A first column that looks
  like dates but cannot be read is refused (#623).
- `read_epw_file` reads the EPW codes for missing irradiance, air temperature
  and wind speed as missing, so the PV model refuses them. They counted as real
  readings, such as 9999 W/m² (#624).
- A gap in a multi-year weather file with right-labelled intervals, as
  Open-Meteo writes, skips the year it falls in with a warning, as it does for
  other files. It stopped the Monte Carlo study (#625).
- In an export period, the home battery and the vehicle store the PV that
  `site_export_limit_kva` would otherwise curtail. They took none of it, so an
  empty battery could stand beside curtailed PV. PV still fills the export limit
  first, and a store that charges does not export (#626, ADR 0010 and 0011).
- A vehicle no longer starts its charger to export a rounding residue when PV
  and the home battery already fill the site export limit. Each such step cost
  the start-up loss, about 12 Wh per 15 minutes with a 7.4 kW charger (#626).
- PV that a zero site export limit curtails whole no longer blocks grid charging
  of an AC-coupled battery beside an inverter with `charges_battery = false`
  (#627).
- `daily_persistence` charges the battery for load that a site import limit
  cannot serve. It planned on cost alone, where unserved load looked free, so
  it charged less than it should. It now minimises unserved load first, then
  cost. Plans change only when `[export].site_import_limit_kva` leaves load
  unserved in the forecast (#628).
- `breos sweep` accepts unquoted TOML dates in a swept value, such as
  `study_date = 2026-07-01`. It failed after all runs had finished and left a
  CSV with only its header. The CSV and `--json` now hold the date as ISO text,
  and a value that cannot be written leaves no partial file (#629).
- The annual figure of `plot_breakeven` leaves the investment out of the first
  year's saving, which it drew as a large loss (#630).
- `Grid_Charge_Cost` of a community participant counts only the grid charge
  bought from the supplier, not the part that shared energy covers. It could
  exceed the supplier bill. Bills and benefits do not change (#631).
- The LCOE of a system that produces nothing is infinite in Monte Carlo and
  `calculate_lcoe_from_projection`, and `None` in App. A rounding residue in the
  battery's discharge could give an LCOE near 1e20 (#632).

## [0.9.0] - 2026-12-21

BREOS 0.9.0 lets the home battery and the vehicle export to the grid, limits
the site's grid connection in kVA, replaces inverters at the end of their
life, and changes five defaults, so most results change.

**Upgrading from 0.8.1.** Results of a config that worked in 0.8.1 change
because of these defaults. Each has a key that keeps the old behaviour:

| Default | 0.8.1 | 0.9.0 | To keep 0.8.1 in App and Monte Carlo | In the optimizer |
|---|---|---|---|---|
| Sky transposition | `isotropic` | `perez` | `transposition_model = "isotropic"` | the same key |
| Diffuse incidence-angle loss | `none` | `marion` | `diffuse_iam = "none"` | the same key |
| Battery calendar ageing | v1 field fit | v2 field fit | `calendar_model = "naumann_lam_field_calibrated_v1"` | the same key under `[battery]` |
| Power limit of a DC-coupled battery | none | 0.5 C | `battery_power_limit_c_rate = inf` | `power_limit_c_rate = inf` under `[battery]` |
| PV or hybrid inverter replacement | never | every 15 years | `inverter_lifetime_years = "never"` | the same key under `[financials]` |

A vehicle has its own `calendar_model` under `[vehicle]`. In an energy
community, set the PV and inverter keys on each site with PV, and the battery
keys on each participant with a battery. Replacing an
AC-coupled battery now also pays for its inverter; set
`battery_inverter_lifetime_years = "never"` (`inverter_lifetime_years` under
the optimizer's `[battery]`) to leave that out, as 0.8.1 did. These keys
restore the defaults only: the fixes below can still change a result, most of
them slightly. The result format stays `"1"`.

### Added

- Vehicle-to-grid (`vehicle.mode = "v2g"`) in App and Monte Carlo. The vehicle
  can export in named tariff periods, after serving the remaining house load
  and while respecting its departure reserve. `[export].prices` values its
  exports separately from direct PV. The results report export by source,
  the vehicle's energy origins, and the extra investment and wear in the
  comparison with V2H (#465, ADR 0010).
- Stationary battery export in `fixed_target` and `discharge_only` modes,
  after serving the remaining load and subject to its export SOC floor.
  `[export].prices` applies to both storage sources, while direct PV keeps
  its tariff price (#465).
- Independent site import and export limits in kVA under `[export]`. Optional
  `site_power_factor` converts the ratings to W. PV, the stationary battery
  and the vehicle share the export rating. Results report curtailed PV and
  unserved household demand under a binding rating (#520). The Monte Carlo
  summary reports both across runs (`mean_site_load_unserved_kwh`,
  `mean_site_pv_dc_curtailed_kwh`).
- Export reporting for battery and vehicle export (#563). Each annual
  `battery_export` block adds `unattributed_kwh` when part of the export has
  no tracked origin, so its origins sum to `battery_export_kwh`. The V2G
  waterfall's `ac_delivery` adds `pv_origin_vehicle_export_kwh` and
  `vehicle_export_all_origins_kwh`. `breos run` shows the PV, battery and
  vehicle shares of the grid export. The yearly and monthly energy plots
  draw battery and vehicle export as their own series, and their y-axis
  says the bars are gross flows before meter netting. V2G Monte Carlo runs
  report `vehicle_benefit_vehicle_export_revenue_npv` and
  `vehicle_benefit_wear_npv_per_kwh_exported` per trajectory, as App does,
  NaN where App gives none. The configuration guide documents battery
  export, and the results guide has a Grid export results section.
- Energy community participants with PV and a battery can export from
  their battery. By default, battery export is sold to the participant's
  supplier at the site's `[export].prices`. Set
  `[community].pool_battery_export = true` to pool it alongside PV export.
  Settlement schema `1.1` splits own export, pooled injection, attributed
  shared use and attributed surplus into direct PV, PV-charged battery,
  grid-charged battery and unattributed battery energy.
- Energy communities support site connection limits for participants and
  PV-only assets. Load-only households can set an import limit. Sharing
  settles on metered energy. Annual results report unserved load and
  curtailed PV, and the no-system bill uses the same import limit.
- Sizing optimization supports stationary battery export and site connection
  limits. It prices storage export separately from direct PV export, applies
  the limits to every candidate, and counts unserved load against grid
  independence in its objective. With `[export]` set, design results include
  first-year export metrics, and with a site limit, first-year unserved load
  and site PV curtailment.
- `[optimization] pareto_front = "all_evaluated"` takes the optimizer's
  Pareto table from every design the search scored, not only from NSGA-II's
  last population. The front is never worse, can have more rows than
  `pop_size`, and costs no extra simulation. The default,
  `"final_population"`, gives the same results as before.
- `[optimization.early_stop] metric = "front_hypervolume"` stops the
  optimizer once the front of every design scored has stopped growing: when
  its hypervolume grew by at most `ftol` (0.001) over the last `period`
  generations. The default, `"objective_space"`, stops as before.
- `[optimization] polish = "battery"` or `"all"` scores the designs next to the
  front after NSGA-II, one battery step or one step in any gene away, until
  the front stops changing. It needs `pareto_front = "all_evaluated"`.
  The default is `"off"`.
- `battery_replacement_decision = "economic"` (App, Monte Carlo, and
  `[battery] replacement_decision` in the projected optimizer) decides each
  end-of-life replacement on NPV: at every crossing of
  `battery_eol_percentage` it compares replacing the battery with keeping or
  retiring it over the rest of the horizon, with perfect foresight, and
  takes the best. Each decided crossing reports the NPV of every
  alternative, and the result gains `battery_replacement_decision`. A run
  that would replace `n` times simulates `2n` more projections, each from the
  year of the replacement it decides. The default
  `"threshold"` is unchanged, and results are bit-identical (#403, ADR 0003
  E14).
- `breos.prepare_site` evaluates many panels that share one orientation, for
  example to rank the module positions of a roof. It computes the sun angles,
  sky model and reflection losses once, and then each panel's near shading.
  `site.orientation(...)` takes the App's model options, and
  `orientation.evaluate(shading)` returns each panel's DC power after losses
  at every step, bit-identical to `calculate_array_breakdowns` for that panel
  alone. 100 shaded panels over an hourly year take 0.28 s instead of 1.26 s.
  Trackers and `module_shading` are not supported.
- `timeseries_pv_stages = true` adds the PV model's inputs and loss stages
  to `App.timeseries()`, one column per quantity on the steps of `PV_DC`:
  the weather it read (`GHI`, `DNI`, `DHI`, `Air_Temperature`,
  `Wind_Speed`), plane-of-array irradiance (`POA_Beam`, `POA_Sky_Diffuse`,
  `POA_Ground_Diffuse`, `POA_Global`, `POA_Global_Shaded`,
  `POA_Effective`), `Cell_Temperature`, the DC power after each loss step
  (`PV_DC_Stage_Horizontal` to `PV_DC_Stage_Static_Losses`), each static
  PVWatts loss (`PV_DC_Loss_PVWatts_<Component>`) and the electrical losses
  (`PV_DC_Loss_Shading_Mismatch`, `PV_DC_Loss_String_Wiring`,
  `PV_DC_Loss_Parallel_Mismatch`, `PV_DC_Loss_MPPT_Limit`). The stages add
  up to `PV_DC` at every step, and over the year each is its loss waterfall
  stage. Off by default; `result()` is unchanged either way.
- GHI-only weather can be run. `irradiance_decomposition` names a pvlib
  model (`erbs_driesse`, recommended, `erbs`, `dirint`, `disc`, `dirindex`,
  `boland`, `orgill_hollands` or `louche`) that estimates DNI and DHI from GHI
  when the weather has GHI alone; DHI is taken from closure so the split
  always adds up. DNI never exceeds the irradiance at the top of the
  atmosphere, and a negative GHI reading is set to zero. It only fills the gap: weather with DNI and DHI is used as
  supplied, and weather with only one of them is refused. It runs on the
  restamped weather at its own resolution, with the run's `solar_position`,
  before 15-minute resampling (any `irradiance_resampling`, including
  `"quadrature"`) and `horizon_profile`, and the irradiance checks see the
  full split. `breos run` and `breos montecarlo` take
  `--irradiance-decomposition`, the optimizer reads
  `[simulation].irradiance_decomposition`, and
  `provenance.weather.irradiance_decomposition` records the model.
  `breos.decompose_ghi` does the same for a DataFrame. Without the key,
  GHI-only weather now fails with an error that names it. Unset, every
  result value is unchanged; `provenance.resolved_config` records the key as
  `null`, like other unset keys.
- PVGIS weather is kept between runs, so a second run at the same place
  needs no network and skips the download (#577). Downloads stay for 90 days
  in the user's cache folder, `~/.cache/breos` on Linux. `breos cache path`
  and `breos cache clear` find and delete them, and the environment variable
  `BREOS_CACHE_DIR` moves the folder or, set to `off`, keeps nothing. The
  results record the source and the download date in
  `provenance.weather.retrieval`. A `weather_file` or a file in `weather/`
  still comes first.
- Four-period Portuguese schedules for commercial and industrial supplies:
  `pt_mainland_2026_daily_four`, `pt_mainland_2026_weekly_four`,
  `pt_mainland_2026_weekly_four_mt` and their 2027 counterparts. They keep
  super vazio as its own `super_off_peak` period, which the bi- and
  tri-hourly schedules merge into `off_peak`. The `_four_mt` schedules are
  for MAT, AT and MT on the weekly cycle and bill national holidays as
  Sundays. Source: Diretiva ERSE n.º 1/2026, Art. 45.º, and n.º 3/2026,
  Art. 2.º.
- A schedule's holidays may name a built-in calendar instead of listing
  dates: `calendar = "pt_national"` gives Portugal's mandatory national
  holidays for any year from 2004, in bundled and custom schedules.
- An array that is already in service: `pv_arrays[i].age_years` starts that
  array degraded by `pv_degradation_rate` compounded over its age, before the
  string limits, DC cables and inverters. A home that already has PV can
  model its old array beside a new one. The PV loss waterfall gains an
  `initial_age` stage, and `pv_degradation_rate` now invalidates cached
  inputs.
- An inverter that does not charge the battery: `inverters[i].charges_battery
  = false` keeps that inverter's PV out of an AC-coupled battery. Its PV
  serves the house first and is exported; the battery charges only from the
  other inverters' PV and still serves the whole house (ADR 0004 C15).
  Under a site export limit, the PV that charged the battery is never cut,
  and the per-inverter report splits the curtailment the same way.

### Changed

- PV runs now default to Perez sky transposition (`transposition_model =
  "perez"`, was `"isotropic"`) with Marion's diffuse incidence-angle loss
  (`diffuse_iam = "marion"`, was `"none"`). Perez is what PVWatts, SAM and
  PVsyst use, and the isotropic model underestimates tilted irradiance on
  clear days. On the same weather, the new defaults are within 0.45 % of
  PySAM PVWatts v8 annual AC at the seven validation sites; the old defaults
  differed by up to 3.9 % (see the validation page). Annual AC yield of the 4 kWp south-facing reference system in
  the validation suite changes by:

  | Site | Before (kWh) | After (kWh) | Change |
  |---|---:|---:|---:|
  | Porto | 6043 | 6243 | +3.3 % |
  | Berlin | 4045 | 4215 | +4.2 % |
  | Golden, Colorado | 6940 | 7162 | +3.2 % |
  | Nairobi | 6199 | 6092 | −1.7 % |
  | New Delhi | 6350 | 6486 | +2.1 % |
  | Melbourne | 5768 | 5974 | +3.6 % |
  | São Paulo | 5463 | 5483 | +0.4 % |

  Every result that depends on PV production moves with it: self-consumption,
  grid import and export, battery cycling, NPV and emissions. To reproduce a
  result from an earlier release, set `transposition_model = "isotropic"` and
  `diffuse_iam = "none"`. The validation suite states both keys in every
  configuration, so its stored baselines are unchanged.
- The default battery calendar model is now the v2 field fit,
  `naumann_lam_field_calibrated_v2`, for the home battery and the vehicle.
  The v1 fit's activation energy (11.9 kJ/mol) and state-of-charge exponent
  (0.10) made calendar ageing almost insensitive to temperature and to the
  state of charge the battery is held at. V2 fixes them at the values of the
  `naumann_lam` model (Lam's laboratory activation energy, 38.5 kJ/mol, and
  an assumed SOC exponent of 0.75) and fits the same field data almost as
  well. The exponent may overstate the ageing from holding a medium rather
  than a low state of charge, so do not choose a charging target with v2
  alone.
  Results of a run that does not set `calendar_model` change. In the residential cases checked, the
  battery lasts longer under v2, by less in a hot place or at a high state of
  charge: for one Porto household with a 10 kWh battery, first end of life
  moved from 10.2 to 14.4 years, and for an outdoor battery in Seville from
  10.4 to 13.6 years. A Porto battery held at 35 °C with a 50 % reserve ages
  faster under v2 (end of life after 4.5 instead of 8.0 years); at a low
  state of charge v2 still ages it more slowly.
  **Migration:** to keep earlier results, set
  `calendar_model = "naumann_lam_field_calibrated_v1"` at the top level, and
  also in `[vehicle]` for a run with a vehicle (it does not follow the
  top-level key), in `[battery]` for the optimizer, and in each battery
  participant's `[[participants]]` entry of a community site. The unversioned
  `"naumann_lam_field_calibrated"` still selects v1. A native degradation
  state now records its calendar model, and resuming it under a model with
  other parameters is refused. A home-battery state saved before 0.9.0 has
  no record, so resume it with the model it was saved with; a vehicle carry
  already recorded its model. The optimizer's provenance now records
  `battery_degradation_model`. The documentation now asks users to repeat a
  study with a laboratory or BLAST model, which often predict no replacement
  where the field fits predict one.
- A DC-coupled battery without a power limit is now limited to 0.5 C
  (`battery_power_limit_c_rate = 0.5`), the continuous rating of most home
  batteries. It was unlimited, so a small battery could absorb a whole PV
  surplus in one step and discharge up to the inverter rating, which made
  small batteries look better than they are in a capacity sweep. Battery
  results change, most for small batteries beside large PV arrays.
  `battery_max_charge_power_w` or `battery_max_discharge_power_w` replaces
  the default instead of conflicting with it; an AC-coupled battery keeps no
  default, as its battery inverter rating limits it. `inf` (`math.inf` in
  `BatteryConfig`) removes the limit and reproduces earlier runs; a saved
  config or result provenance with `battery_power_limit_c_rate = null` now
  runs at 0.5 C, so set `inf` to replay it unchanged. The resolved config and
  the optimizer's provenance record the limit each battery ran with;
  `BatteryConfig.power_limit_c_rate` keeps what was set, and
  `effective_power_limit_c_rate` gives the rate the battery runs with.
- A study longer than 15 years now pays for a new PV or hybrid inverter.
  `inverter_lifetime_years`, 15 by default, buys the inverter again at its
  year-0 price with inflation while at least one project year is left. NPV
  goes down, the levelised cost goes up and energy results stay the same: in
  `configs/examples/quickstart.toml`, on the stored Porto weather of the example
  gallery, the 20-year NPV falls from 5035 to 4646 EUR. Set `"never"` to leave inverter replacements out, as before. App,
  Monte Carlo, sweeps, energy communities and the optimizer
  (`[financials] inverter_lifetime_years`) all apply it, and so do direct
  calls to `cost_analysis_projection` and `value_year_rows` whose `costs` has
  an `inverter_cost`. Results gain `inverter_replacements`,
  `inverter_replacement_cost_t0_prices` and a `cost_inverter_replacement` in
  each `financial` row. Each of several `[[inverters]]` can set its own
  `lifetime_years`, and `battery_inverter_lifetime_years` replaces an
  AC-coupled battery's inverter on its own schedule.
- Replacing an AC-coupled battery now pays for its inverter too, at its
  year-0 price with inflation, unless `battery_inverter_lifetime_years` is
  set. Before, only the pack was paid for, so such a
  system looked cheaper than it is after the first replacement: in
  `configs/examples/ac-coupled-battery.toml`, the 20-year NPV falls by
  322 EUR. Set `battery_replacement_cost` (the optimizer's
  `[battery] replacement_cost`) to give the whole price yourself; nothing is
  added to it. `replacement_cost_learning` lowers the pack's price only, and
  the terminal health credit still values the pack alone. DC-coupled
  batteries are unchanged. `costs` gains `replacement_inverter_cost_each`.
- Inputs that ran while being ignored or cut are now refused (#525):
  - `n_modules` that differs from the module count of `pv_arrays`. The
    arrays set the count; drop `n_modules` or make it match.
  - `export_emissions_factor_gco2_kwh` without `emissions_country`, which
    left emissions off. Set the country or drop the factor.
  - An empty CLI value such as `--location ""`, which kept the config
    file's value. Leave the flag out instead.
  - `constraints.max_battery_kwh` above 0 and below 1. The search steps in
    whole kWh, so such a bound searched no battery. A bound of 1 or more is
    still searched up to its whole kWh (13.5 searches up to 13), as now
    documented.
- The ledger schema is now "3.2" (`ledger_schema_version`). It adds columns
  and renames or removes none: the vehicle's export to the grid with its
  origins, the vehicle's away origin, the stationary battery's export with
  its two origin shares, `Netted_At_Meter`, and the site-limit columns
  `Site_Load_Unserved`, `Site_PV_DC_Curtailed` and
  `Site_Baseline_Grid_Import` (#465, #520, ADR 0010).
- Faster runs. Times on one machine with the Numba backend, after a first
  run, except for the sweep, which includes process start-up:

  | Run | 0.8.1 | 0.9.0 | Speed-up |
  |---|---:|---:|---:|
  | `breos sweep`, 50 prices and discount rates, 20 years at 15 minutes | 13.6 s | 1.9 s | 7.2× |
  | `fixed_target`, 20 years at 15 minutes | 1.05 s | 0.30 s | 3.5× |
  | `daily_persistence`, 2 years at 15 minutes, 101 states and 21 targets | 18.9 s | 5.8 s | 3.3× |
  | `daily_persistence`, 2 years at 15 minutes, default grid | 2.6 s | 2.0 s | 1.3× |
  | Energy community, 30 sites, 20 years at 15 minutes | 26 s | 15 s | 1.7× |
  | PV only, 20 years at 15 minutes | 0.16 s | 0.11 s | 1.5× |
  | Battery, 20 years at 15 minutes | 0.35 s | 0.30 s | 1.2× |
  | Battery Monte Carlo, 40 runs of 20 hourly years | 4.8 s | 4.8 s | 1.0× |

  `breos sweep` simulates once for each group of runs that differ only in
  the discount rate, the escalators, `[costs]`, `battery_replacement_cost`,
  `replacement_cost_learning`, the inverter lifetimes or `terminal_value`, and
  prices the others with
  `App.revalue`. Runs with `battery_replacement_decision = "economic"`, and
  sweeps of the tariff, export, vehicle, currency or cost preset, still
  simulate every run. `fixed_target` and `discharge_only` runs pass their
  instructions to the dispatch core once instead of day by day. The
  `daily_persistence` planner prices tomorrow only from the battery energies
  today can end at. `Community.simulate()` settles years 2 onward once
  instead of twice; `run_community` gains `settle_later_years=False` for
  callers that let `price_community` settle them. Measured efficiency curves,
  AC cables and temperature derating no longer convert DC to AC in a Python
  loop, and optimizer workers (`n_procs` above 1) receive the study once.
  Setup is also faster for time-of-use tariffs, bundled and fixed-format load
  profiles, the Marion diffuse multipliers of fixed tilts and trackers, and
  BLAST runs. None of these changes a result (#527, #543).

### Removed

- The names deprecated in 0.8.0 are gone:
  - `breos.battery.update_battery_soh_cyclewise`. The simulation ages the
    battery through its own incremental rainflow counter.
  - `breos.battery.lfp_capacity_factor`. Import it from `breos._dispatch`.
  - `breos.battery.apply_indoor_temperature_model`. Import it from
    `breos.weather` or `breos`.
  - `breos.utils.format_years_months`, which nothing in BREOS used.
  - `breos.solar.calculate_pv_production_breakdown`. Call
    `calculate_array_breakdowns` with one array.
  - `OptimizationResult.optimal_value` and `objective_value`. Read the front
    in `details["pareto"]`.
- `fetch_weather_data` no longer takes `tilt` and `azimuth`. They only set
  the plane of Open-Meteo's `global_tilted_irradiance`, which BREOS never
  read, and that field is no longer requested or saved. Drop the two
  arguments from calls; saved files lose the unused column (#515).
- An optimizer config that sets `optimization.objective_basis` is now
  refused, whatever its value. `"projected"` is the only basis, so remove
  the key.
- `breos.export_summary` (`breos.io.export_summary`), with no deprecation
  period. Nothing in BREOS called it. Write a summary DataFrame with
  `DataFrame.to_csv`.
- `tools/add_location.py`. It needed geopy, which BREOS no longer installs,
  so it failed on import. Give App a `location` table with `latitude`,
  `longitude` and `timezone`. In a source checkout, a new preset can also be
  added as an entry in `breos/data/configs/locations.json`; an installed
  wheel reads its own packaged copy.

### Fixed

- Grid charging no longer skips a step at random when the battery takes the
  whole PV surplus. Converting the load to DC and back could leave about
  1e-12 Wh of export, and grid charging waits while PV is exported. Only runs
  that charge a DC-coupled battery from the grid change, and by little: in 27
  Porto time-of-use cases, first-year import by at most 0.11 kWh and the NPV
  by at most EUR 0.07.
- A battery that may empty to 0 % (`battery_min_soc = 0`) no longer stops a
  multi-year run with "initial_energy_wh must be between 0 and
  nominal_energy_wh". Rounding could leave it at about -1e-13 Wh at the end
  of a year, which the next year refused. Runs with a higher minimum are
  bit-identical. A battery with `max_soc = 1` that ends a run slightly
  above its nominal capacity through rounding can start the next one too, and
  so can a vehicle that ends slightly outside its SOC window.
- Rounding no longer decides when a repeated charge swing ages the battery
  under the native model. A battery that fills every day repeats the same
  swing, and its last digit decided whether two such swings were equal and so
  on which day they counted. Swings within 1e-9 of SOC now count as equal.
  Scaling PV by (1 + 1e-14) moved a year's import by up to 0.0077 kWh and
  now moves it by 5e-12 kWh. Results change once, slightly: in 20-year runs
  for Porto, total import by at most 0.04 kWh, final health by at most
  0.001 percentage points and NPV by EUR 0.01. BLAST results are unchanged
  (#583).
- Resistance fade (`enable_resistance_fade`, off by default) now grows each
  one-way loss in proportion to the resistance:
  `efficiency = 1 - (1 - base) × (1 + growth)`. It divided each efficiency by
  `sqrt(1 + growth)`, which overstated the loss several times over: at 18 %
  growth a 95 % round trip fell to 80.5 % instead of about 94.1 %. The extra
  loss also heated the cells, which sped up calendar ageing. Runs with
  resistance fade on now keep a higher efficiency, age more slowly and
  report a higher NPV. Each direction has a 1 % floor, capped at its own starting efficiency
  so resistance growth cannot improve a pack configured below 1 % (#524).
- When a step has grid import and export at the same time, billing prices
  the net exchange at the meter. `Netted_At_Meter` records the offset and
  the remaining billed exports keep their source proportions. Dispatch and
  energy reporting still show the gross flows (#465, ADR 0010).
- Grid purchases for inverter night draw now reduce avoided emissions. The two-inverter shading example reports
  526.25 kg of avoided CO₂ in year one, down from 528.67 kg.
- Fixed charges fall back to simulated duration for each row missing
  billed days. Cached PV conversion keeps its own copy of inverter inputs.
- Community settlement no longer lets float residue decide who shares.
  Where a battery took the whole PV surplus or served the whole load, a
  site ledger could keep 1e-14 to 1e-11 Wh of export or import. Residue
  export excluded the participant from the fixed-allocation split, and
  residue import gave a site with no demand a proportional weight. A flow
  at or below 1 µWh per interval now counts as none for these two
  decisions; metered and pooled energies are unchanged. In a two-household
  example this moved about 775 kWh a year of `Shared_Allocated` between
  them, and which intervals carried residue changed with the NumPy
  version.
- A direct `breos.solar` call with a near-shading table no longer also
  applies the default 3 % flat shading loss, which counted the shading
  twice. The App already set it to 0. A `"shading"` entry in
  `loss_overrides` still applies on top of the table (#526).
- An annual run now cuts its monthly table on the clock its weather covers
  the year on. It used the weather index's own clock, which can differ: local
  weather saved with two UTC offsets (across DST) is read as UTC but covers
  the local civil year, and a UTC year can be spelled in a local zone. Both
  gave 13 monthly rows, the last holding the first hours of the next year,
  with every month edge shifted by the UTC offset. Annual totals, the yearly
  table and the timeseries are unchanged. Rerun monthly results of annual
  runs on local-time weather in a zone with DST, or on weather given in a
  zone other than the one its year is cut on (#514, #180).
- Load profiles with UTC offsets now split each reading across local clock
  rows by its exact overlap. A 3600 W reading from 00:00:30 to 01:00:30 on
  the UTC clock now contributes 3570 W to the first hour and 30 W to the
  second hour (#542).
- A multi-year household load record keeps its own dates when a requested
  meter reading is missing. The simulation reports the gap. Previously it
  could silently substitute a different year for the entire window.
- A right-labelled weather year (Open-Meteo preceding-hour means) without
  29 February now runs: the App fills the day from 28 February, as it does
  for a TMY. It used to stop with "right-labeled interval weather requires a
  regular index". Any other gap in right-labelled weather is still refused,
  and the message now names the rows around it and how many steps are
  missing (#516).
- Open-Meteo requests now time out after 120 s without a response, as the
  PVGIS request does. A server that accepted the connection and never
  answered used to hang `fetch_weather_data`, `fetch_forecast_archive` and
  `fetch_satellite_weather` forever (#515).
- Smart charging with `forecast = "perfect"` plans from its first decision,
  including on the first simulated day. Grid charging and battery dispatch
  can change from that day onward (#527). A standalone period uses the tariff
  immediately before its start to identify an opening charge window.
- In the lower-level battery simulation, configuring an AC cable with an
  unrated inverter now accounts for its loss on PV output and battery
  discharge. A full battery could previously leave the entire load to the grid.
  The cable delivers the most power at a gross AC output of `1 / (2 k)`, where
  `k` is the cable's loss coefficient. PV beyond that output is now reported as
  curtailed, because more DC would only heat the cable.
- When two efficiency curve points round to the same AC power, the
  inverter now holds that output over the corresponding DC input range.
  Python could overstate AC output and Numba could stop battery dispatch
  with a division by zero. Rerun studies that used such a curve.
- Inverter curves whose distinct AC outputs require nearly identical DC inputs
  now produce the interpolated output on both Python and Numba.
- Three rare edge cases (#528). `read_epw_file` at 15 minutes passes the
  EPW header's elevation to the clear-sky resampler when the file's own
  coordinates are used; it used pvlib's elevation lookup. A Monte Carlo
  `year_cache` built for one timezone is refused for a custom location
  with the same coordinates in another. An unbounded inverter at a derate
  of 0 now has an AC cap of 0. This avoids a RuntimeWarning from `inf * 0`
  (NaN). It also blocks grid charging through a DC-coupled inverter as a
  bounded inverter already did. PV output was already 0.
- Perez transposition no longer emits a NumPy `RuntimeWarning: divide by zero`
  on steps with beam but no diffuse irradiance. pvlib's clearness index
  divides by DHI; the result on those steps was already correct.
- Projected designs reject fractional module counts and weather years
  on a different time zone from the first year. Grid independence is zero
  at zero demand, consistent with the annual figure.
- Monte Carlo refuses output paths that overwrite inputs or other outputs
  and records the input hashes from the run. A study with no PV yield
  returns its runs with no exceedance estimate.
- `plot_pv_loss_waterfall` no longer crashes on Matplotlib's SVG and PDF
  backends; it measured its labels with an Agg-only renderer call.
- Errors about E-REDES load profiles and multi-year weather files now say
  that `tools/convert_eredes_profiles.py` and `tools/fetch_weather.py` are in
  the BREOS source tree. pip does not install them.

### Documentation

- The optimization guide explains how a sizing margin helps meet a grid-independence target across weather years.

## [0.8.1] - 2026-11-25

BREOS 0.8.1 fixes wrong results and crashes found after 0.8.0, mostly in
weather and load-profile handling, vehicle runs and battery temperature. No
configuration key or CLI flag is added, renamed or removed. Some results
change and some inputs that 0.8.0 accepted are now refused; each entry that
changes results says which studies to rerun.

### Changed

- `breos run --help` groups the configuration flags by subject (location and
  simulation, PV array, inverter, household load, battery, economics,
  emissions), lists the output flags first, shortens the usage line and ends
  with example commands and a link to the configuration reference. Flags with
  long choice lists show the choices in their help text. No flag is added,
  removed or renamed (#464).

### Fixed

- Grid independence with a `[vehicle]` divided the home's grid import,
  which includes the vehicle's charging, by the house load alone, so it
  could go far below zero (−1641 % in one case). It now divides by the
  demand at the home meter: the house load, plus the vehicle's charging at
  home, less the vehicle's energy returned to the house. This changes
  `grid_independence_pct` (top level, yearly and monthly),
  `Grid_Independence_%` and the Monte Carlo grid independence of vehicle
  runs only. `breos run` shows it again for vehicle runs. With no demand
  at all, the `simulate_energy_balance` summary now reports 0 % like the
  other results, not 100 %. Rerun any vehicle study that reports grid
  independence (#503).
- An App run with both `[vehicle]` and `[ac_cable]` no longer stops after
  the simulation with "output array is read-only" while it reports the
  cable's loss (#506).
- A `[period]` window that starts on a day whose local midnight does not
  exist, such as Chile's spring-forward day, no longer stops the run with
  "nonexistent time due to daylight savings time". The monthly results,
  and the yearly, monthly and cell-temperature plots, now group on the
  wall clock (#507).
- A BLAST battery's health is now capped at 100 %. Some models can rise
  slightly above their initial capacity while the pack barely cycles
  (`nmc_lto_10ah` and `nmc622_gr_denso_50ah` did). A one-year run then
  reported health above 100 %, and a multi-year run stopped in its second
  year with "initial_soh must be between 0 and 100", which `breos run`
  reported like a configuration error. The vendored model's own states keep
  the gain (#502). Two limits remain. While a model's capacity is above
  nameplate, BLAST still counts cycles against that capacity, so it counts
  the same small fraction more cycles than the dispatch made. And
  `nmc622_gr_denso_50ah` can gain capacity when it is stored at a very low
  state of charge, where its calendar-ageing fit is extrapolated below the
  10 % its storage data start at. Rerun any one-year study with these two
  models that reported health above 100 %.
- Three configuration checks no longer let a bad value through:
  - A `pv_arrays` entry that sets a model option (`temperature_model`, `gcr`,
    `transposition_model`, `albedo`, `surface_type`, `model_perez`,
    `bifacial_model`, `pvrow_height`, `pvrow_pitch`) or a mounting key to null
    now inherits the top-level value, as a null tilt or azimuth now does,
    and is checked as inherited. 0.8.0 accepted some of these nulls and then
    failed inside `simulate()`, and refused others.
  - `battery_indoor_model` with only `ceiling_c` or only `floor_c` is now
    checked against the default of the other (15 °C floor, 35 °C ceiling).
    0.8.0 accepted `{ ceiling_c = 10 }` and then held every battery
    temperature at 15 °C. Rerun any study that set a ceiling below 15 °C or
    a floor above 35 °C without the other bound.
  - `smart_charging.mode = "DAILY_PERSISTENCE"`, in any case, is now refused
    beside several inverters, as the lower-case spelling already was.
- Weather that steps more than one hour apart (2-hourly, 3-hourly, daily)
  is now refused by name in App, Monte Carlo and the optimizer. At 15
  minutes the resampler read such rows as hourly; the run then stopped with a
  message that the weather did not cover the year, which named the trailing
  hours rather than the step. Hourly weather that misses a row is now refused
  at 15 minutes too, as it already was in an hourly run: 0.8.0 let the
  15-minute resampler fill the missing hour without a message. Rerun any
  15-minute study whose hourly weather file had a gap. The step is the most
  common interval between rows, read after sorting them, so neither a missing
  row nor a stray extra row changes it, and a repeated timestamp is named.
- `App.revalue()` now replaces a tariff's `custom_schedule` whole. 0.8.0
  merged the new schedule into the old one key by key, so a rule or holiday
  list the new schedule left out was kept and priced the run on the old
  calendar without a message. `App.revalue({"costs": None})` now removes the
  `[costs]` table, as the currency-change error tells users to do; 0.8.0
  raised `'costs' must be a table/dict`. Removed costs no longer count as an
  amount kept in the old currency. Rerun any revaluation that changed a
  `custom_schedule`.
- A load profile CSV whose timestamps carry UTC offsets that change at DST,
  such as a measured `Europe/Berlin` file, now keeps every row at its local
  hour. 0.8.0 placed these rows by position, so from the spring clock change
  to the autumn one each row sat one hour early: a 19:00 evening peak ran at
  18:00 for seven months, against PV and tariff windows. Rows are now placed
  at their clock time in the study's timezone, each reading spread over the
  local hours its interval overlaps, so a UTC file in a half-hour zone such
  as `Asia/Kolkata` keeps every reading. Both readings of the repeated autumn
  hour keep their mean, and the year's energy is unchanged. A file that does
  not cover one calendar year exactly once is refused instead of filled. In a
  15-minute profile, the first occurrence of the repeated autumn hour holds
  that hour's mean in each quarter. Files with naive timestamps, undated
  files and E-REDES files are unchanged. Rerun any study that loaded
  an offset-stamped `custom` or external profile.
- Annual App runs now refuse weather with rows outside the simulated year.
  0.8.0 refused weather that missed rows at either end of the year but
  accepted surplus rows: one extra day in a weather CSV gave 8784 hourly
  steps, a 13th monthly row, 4012.73 kWh of demand for a 4000 kWh profile and
  an extra day of fixed charges. The run now raises unless the weather
  matches the year, to within one step at each end, on the file's clock, on
  UTC or on the location's timezone. Duplicate timestamps are refused too.
  Rerun any 0.8.0 study whose weather file held rows before 1 January or
  after 31 December of its year; such files now need those rows removed
  first. A right-labelled file keeps its 00:00 row of the next 1 January,
  which holds the year's last hour (#480).
- Historical weather years must now contain every expected timestamp, in
  order, on the file's clock. 0.8.0 checked only the row count, so a
  duplicate timestamp could stand in for a missing reading. Such years are
  now left out with a warning, so a Monte Carlo study over a file with one
  may sample fewer years than before. `preload_weather_by_year` with a leap
  target year now copies 28 February into 29 February, as Monte Carlo
  already did, instead of leaving a 25-hour gap. Rerun a Monte Carlo study
  if 0.8.1 logs skipped years for its historical file that 0.8.0 did not,
  and any study that used `preload_weather_by_year` with a leap target
  (#486).
- Monte Carlo skips historical weather years with missing or non-finite PV
  weather readings. The warning reports the affected year, column and first
  bad timestamp as written in the CSV. The study runs with the remaining
  complete years. Only the column each irradiance component is read from is
  checked, so a blank spare column such as `shortwave_radiation` beside a
  complete `ghi` does not drop the year. A right-labelled file is still
  relabelled as a whole before it is split, so a missing row in one of its
  years stops the study instead of skipping that year.
- `App.revalue()` and a repeated `App.simulate()` now use the PV equipment
  the App resolved when it was built. In 0.8.0 they read the module catalogue
  again, so registering a different module under the same name with
  `add_module` changed the reported size and investment of a price-only
  revaluation (4.40 to 3.96 kWp in one case) while the energy came from the
  original run. A repeated simulation with `pv_arrays` also used the new
  module. Only Python API runs that changed the catalogue between building
  an App and revaluing or rerunning it are affected (#484).
- `App.result()["pv_arrays"]` is now a deep copy. In 0.8.0 its shading
  tables were shared with the App, so editing one changed the next
  `simulate()` on the same App while provenance still showed the original
  table. Only Python API code that edited a returned shading table and then
  simulated again is affected (#482).
- A `pv_arrays` entry with `tilt`, `azimuth` or `tracking` set to `None`
  now inherits the system value, as an omitted key does. In 0.8.0 `tilt` and
  `azimuth` raised `TypeError` and `tracking` failed during the simulation.
  TOML has no null, so only Python API configs could set one (#488).
- The optimizer entry points (`optimize_system_multi_objective`,
  `evaluate_projected_design` and `SolarDesignProblem`) now compare the weather
  and load timestamps before the PV model runs, and refuse a load with no value
  at some weather steps, for example hourly weather on whole UTC hours with a
  load on the local hours of `Asia/Kolkata`. They used to fail at the first
  scored design; the refusal now uses App's message for that case (#461).
- The provenance of `evaluate_projected_design` and
  `optimize_system_multi_objective` now has an `execution` record, as App and
  Monte Carlo results do: the backend that ran and the one asked for, so a
  saved optimizer result shows whether `"auto"` chose the compiled or the
  Python backend. A search records no PV-only `dispatch_path`, since it mixes
  designs with and without a battery (#463).
- The battery's default thermal resistance to ambient now scales with its
  nominal capacity: 0.05 K/W for a 5 kWh pack, and inversely with size. It
  was 0.05 K/W for every pack, so a pack's heating grew with its size: 60 kWh
  ran 4 K warmer than a home pack and took an extra replacement, and a 60 MWh
  pack ran at over 4000 °C and was replaced 511 times in 20 years. Results
  for a 5 kWh pack are unchanged. Other home sizes move slightly; for example,
  a 10 kWh pack in Porto ends 20 years at 71.3 % health instead of 71.1 %.
  Packs below 5 kWh now run slightly warmer than before while they charge
  and discharge (an idle pack stays at ambient either way): a 1 kWh pack gets
  0.25 K/W, and in Porto runs about 0.3 K warmer and ends 0.2 points lower.
  A `thermal_resistance_k_per_w` you set on `BatteryConfig` is used as it is.
  Rerun any study with a battery other than 5 kWh that did not set it
  (#492).

### Documentation

- The DKA Solar Centre orientation-pair validation now excludes each civil day
  with a missing global irradiance sample and positive diffuse irradiance, from
  both modelled and measured energy and for every transposition model, instead
  of filling the missing value with zero. Klucher now has a result (west-to-north
  ratio error `1.29%`); the other models move by at most `0.00134` percentage
  points. The validation page lists the five affected samples (#471).
- A new entry path for new users: the README, the docs landing page, the
  installation page and the quickstart are built around a first `breos run`
  and the summary it prints, and the interpreting-results page maps each
  summary line to its result key (#464).

## [0.8.0] - 2026-11-16

BREOS 0.8.0 adds vehicle charging and vehicle-to-home simulation, AC-coupled
batteries and collective self-consumption. It brings string-level electrical
checks and shading into the PV model, adds inverter and yield-analysis options,
and speeds up long studies. The default solar position now follows weather
timing metadata where available; review the result-affecting changes below when
comparing with an earlier release.

### Added

- Results report irradiance and the performance ratio: year-1 and `monthly`
  `global_horizontal_kwh_m2`, `global_incident_kwh_m2` (the plane-of-array
  irradiation weighted by array STC power) and `performance_ratio_pct`
  (usable AC production over the incident irradiation times the STC power,
  IEC 61724-1). With the existing DC and AC energies they give PVsyst's
  monthly table. New keys only: no existing result value changes.
- Vehicle-to-home (#420): `[vehicle]` adds uncontrolled, V1G and V2H modes,
  weekday/weekend schedules or trip files, away charging, pack ageing and
  replacement policy. App and paired Monte Carlo compare three households
  with replacement-aware wear, household-adjusted NPV and mode-neutral
  `vehicle_benefit` (R2/R1, with the compared modes). Unpriced comparability
  checks every absence, so horizon totals cannot hide a worse trip;
  the optimizer refuses vehicles. Charger and pack prices are user inputs.
  `[smart_charging].grid_import_limit_w` also works without a stationary
  battery. Ledger 3.1 gains vehicle states, flows, origins and boundary
  transfers; a configuration guide and offline Porto gallery case explain them.
- Electrical single-diode solves check lit operating points and retry failed
  points with a bracketing solver. A second failure raises `ValueError` with
  the stage, step, equipment and diode parameters. `electrical.solver` reports
  recovered steps and counts by stage, including aggregate module solves;
  Monte Carlo retains the counts by source weather year and in total in
  `solver`, including cached studies and the CLI JSON outputs. Non-finite
  diode inputs raise a separate `ValueError` without a retry. Darkness and
  inverter limits do not count as failures. Seeded convergence
  tests compare the string and parallel peak searches with dense searches of
  the same represented curves.
- `PVModuleParams.Max_Series_Fuse_A`, the datasheet's maximum series fuse
  rating in A, validated as positive and `None` when unpublished. Metadata
  for a client's reverse-current check; no model reads it.
- AC-coupled batteries ([#419](https://github.com/Str4vinci/breos/issues/419),
  ADR 0004). `battery_coupling = "ac"` gives the battery its own
  bidirectional inverter on the AC bus beside the PV inverter, sized by
  `battery_inverter_ac_rating_kw` or `battery_inverter_kw_per_kwh` and with a
  nominal `battery_inverter_efficiency` that has no default; both directions
  run the PVWatts part-load curve. The PV inverter converts exactly as in a
  system without a battery, and PV AC charges the battery through the battery
  inverter before it is exported. Grid charging passes the battery inverter,
  so `[smart_charging]` refuses `grid_charge_efficiency`; PV and grid AC
  entering it in one step convert at one operating point. The daily-target
  planner converts its forecast through the PV inverter at full rating. A
  battery beside several inverters must be AC-coupled; the planner is then
  refused. `"dc"` stays the default and refuses every battery inverter key,
  so DC-coupled results are unchanged bit for bit; `resolved_config` gains
  the five new keys.
- Costs follow the topology (ADR 0004 C9). With `"ac"` the PV inverter is
  priced at `inverter_cost_per_kw_simple`, battery or not, and the battery
  inverter at the new `[costs] battery_inverter_cost_per_kw` times its
  rating, which has no default: a missing price is refused before
  simulation, never priced as zero. `battery_replacement_cost` gives the
  price of one replacement in App and Monte Carlo, as the optimizer's
  `[battery] replacement_cost` does, for a pack sold with its inverter; it is
  revaluable. The estimated battery residual value stays the pack's, which
  amends ADR 0003 E10. `CostParams.battery_inverter_cost_per_kw` is its last
  field, and `calculate_costs` takes `battery_coupling` and
  `battery_inverter_ac_capacity_w` and reports `battery_inverter_cost`.
- The optimizer's `[battery]` table takes `coupling`, fixed for a study,
  `inverter_ac_rating_kw` or `inverter_kw_per_kwh`, and
  `inverter_efficiency`. Each candidate's battery inverter follows its
  capacity under `inverter_kw_per_kwh`, its CAPEX includes the battery
  inverter, and an AC study reports `Battery_Inverter_AC_Rating_kW` and
  `Projected_Battery_Inverter_Cost` and records the settings in its
  `battery_replacement_treatment`.
- String-level energy runs several inverters in a system without a battery
  (ADR 0007 D10). Each inverter applies its own input limits, usable DC power
  cap and start-up to its own inputs, and converts its share of the DC with
  its own nameplate, efficiency, efficiency curve, temperature derating and
  night draw; their AC outputs add up into one energy balance, so an inverter
  that clips cannot lend its surplus to another. Each inverter may carry its
  own `ac_cable`, and `[ac_cable]` is then the run they share, losing on the
  summed output; one inverter takes its cable in either place, not both. The
  waterfall's `inverter` block lists each inverter's year-1 DC input,
  clipping, conversion loss, cable loss, AC output and night draw, and
  `parallel_mismatch` names each input by its inverter and MPPT. A battery
  beside several inverters must be AC-coupled, and Monte Carlo refuses
  several inverters. The electrical check now warns when an inverter's DC/AC ratio
  lies outside 0.8 to 1.6. Runs with one inverter are unchanged, apart from
  that warning.
- `breos.equipment.InverterSpec` separates `max_dc_power_w`, the maximum PV
  generator power, from `recommended_dc_power_w`. Upper limits may be given as
  `"inf"` in a configuration, and an unbounded limit is written `"inf"` in the
  result's provenance, so results stay strict JSON.
- `breos.equipment.InverterSpec` stores a specified inverter's validated AC
  nameplate and optional datasheet limits. Each MPPT input is a
  `breos.equipment.MpptSpec` with its own current and string limits, so
  asymmetric inputs keep their published values, and
  `isc_comparison_factor` records the manufacturer's Isc comparison rule.
  `None` marks an unknown value, while `math.inf` for an upper limit or 0 for
  a lower limit marks a limit the inverter does not have.
  `InverterSpec.as_app_config()` supplies the rating and known efficiency to
  App, keeping catalog identity, prices and certification outside BREOS.
  DC/MPPT limits are metadata, not string-aware validation or simulation.
- `breos.electrical.check_topology` checks a declared string topology against
  module and inverter datasheet limits at the site's design temperatures: cold
  Voc against the inverter and module voltage ratings, hot-cell Vmp and Voc
  against the MPPT minimum and start-up voltage, Vmp against the MPPT maximum,
  design Isc and operating current per input, string counts, parallel-string
  matching, generator power, and that every module is strung exactly once.
  Where a datasheet publishes them, it also checks each string connection's
  current ratings, each input's generator power and the inverter's
  short-circuit rating over all inputs. Parallel strings on one input may come
  from different arrays when they share the module and the length.
  Findings are errors (hard limits and wiring), warnings (yield and operating
  limits) or missing datasheet values; a missing value is never replaced by a
  default. Each finding carries its `unit` and the `limit_field` it was checked
  against, and `breos.electrical.FINDING_CODES` publishes the codes. Callers may
  state cell temperatures and the bifacial rear irradiance instead of the
  screening defaults.
- App takes `inverters`, `pv_strings` and `electrical_environment` together.
  The inverters' nameplates replace `inverter_loading_ratio` and
  `inverter_ac_rating_kw`, and the result gains an `electrical` block with the
  energy model's `fidelity`, the check's `status` and its `findings`. Energy is
  still modelled for the system as a whole; a failing design still simulates.
  Every result carries the block, with `status = "not_evaluated"` and no
  findings when no topology is configured.
- `electrical_fidelity = "string"` makes energy depend on the wiring of one
  inverter: each MPPT input moves along its strings' single-diode IV curve to
  the best point its voltage range and its own and each string connection's
  operating-current limits allow, then delivers at most its usable DC power,
  and the inverter at most its own. Strings from different arrays on one input
  run at the best point of their summed IV curve. The inverter starts each day
  once an input's open-circuit voltage reaches the start-up voltage. The DC
  this costs is the new `mppt_limits` stage of the PV loss waterfall, and a
  design inside every limit gives the aggregate result. It refuses to run, rather
  than fall back, without one inverter, the limits it needs, or a sound wiring.
  `breos.solar.calculate_array_breakdowns` returns the per-array breakdowns
  these functions take, each with its module operating point, for fixed and
  tracking arrays alike.
- Each `pv_arrays` entry may set its own `temperature_model`, since a rack and
  a flush roof on one site run about 10 °C apart, and its own `mounting`,
  `hot_cell_temp_c` and `cold_operating_cell_temp_c` for the string check
  (`breos.electrical.ArrayMounting`). The most specific value wins: the
  array's stated temperature, then its mounting's rise, then the
  `electrical_environment` values. Without these keys every result is
  unchanged.
- DC cable losses from the string topology. A `pv_strings` entry may give
  `cable_length_m`, `cable_cross_section_mm2` and `conductor` (copper or
  aluminium), on every string or none, and `electrical_environment` may give
  `conductor_temp_c`; 50 °C is assumed and reported when it is unstated. The
  cables replace the flat `wiring` loss, whose default becomes 0. Aggregate
  energy charges I²R at each string's maximum power current; string-level
  energy solves the cable into the IV curve. The loss is the new `dc_wiring`
  waterfall stage, and `electrical.dc_wiring` reports each string's resistance
  and its STC loss. `breos.electrical.string_limited_dc` now also returns the
  cable loss, and `string_cable_loss` gives the aggregate one. Without cable
  data every result is unchanged.
- Inverters may carry a measured `efficiency_curve` (efficiency against AC
  output at one to three DC voltages, the CEC and OND shape) and a
  `temperature_derating` (allowed AC output against ambient), and `[ac_cable]`
  models the inverter-to-meter cable's I²R loss. The dispatch kernels, both
  backends, and the PV-only path apply them to PV and battery discharge alike.
  `electrical_environment.inverter_ambient_temp_c` states an indoor
  inverter's ambient; otherwise the weather's air temperature applies. The
  result's `inverter` block reports each when configured. Without them every
  result is unchanged.
- Monte Carlo reports P50, P75, P90 and P99 annual yield for one year and
  the study horizon (`MonteCarloResult.yield_exceedance`, also in the
  provenance and `--json`), from the weather years' variability and an
  optional stated `model_uncertainty_pct` (`--model-uncertainty`), as PVsyst's
  P50/P90 evaluation does. With it, each trajectory draws one persistent PV
  yield factor (`pv_model_factor`), so the economics' quantiles include the
  model uncertainty. The summary gains the `p10`, `p25`, `p75` and `p90`
  quantiles. `breos.exceedance` computes the values. Without
  `model_uncertainty_pct`, every trajectory is unchanged.
- Near shading from a layout tool (ADR 0008, level 1). Each `pv_arrays`
  entry may carry a `shading` table, the beam shaded fraction on a grid of
  sun azimuth and elevation (pvlib's convention), with an optional
  `sky_view_factor`; every array or none. BREOS reads it bilinearly at each
  step's sun position, across north when the azimuth axis closes the circle,
  and reduces the array's beam and sky diffuse before the incidence-angle
  modifier. With Hay-Davies or a Perez model the circumsolar diffuse is
  shaded with the beam. One table serves both resolutions and every weather
  year. The flat `shading` loss defaults to 0 when the tables are given; a
  stated one stays. The loss is the new `near_shading` waterfall stage, and
  `pv_loss_waterfall.near_shading` reports each array's table. Without
  tables every result is unchanged.
- Module-level shading (ADR 0008, level 2). With string-level energy, a
  `pv_strings` entry may carry `module_shading`: each module's shaded
  fraction table, whole or per bypass-diode substring, where a substring may
  also give the shaded fraction of its most-shaded cell. The substrings
  follow the module's `bypass_diodes`, a new `PVModuleParams` field, 3 by
  default (ADR 0009 M1). On a half-cut module, whose
  `cell_strings_in_parallel` (also new, 1 by default; 2 on every bundled
  module) puts two chains of half-cells on each diode, a substring may give
  `halves`, each chain's own fractions, for shade that falls on one chain
  only (ADR 0009 M2). A module whose `N_Cells` does not divide into whole
  chains on every diode is refused. A module may state its cell's
  `breakdown_voltage_v`, for cells that break down at a few volts, as some
  back-contact cells do: a shaded part then passes the current at its
  cells' breakdown voltage where that keeps its substring above the bypass
  diode's clamp (ADR 0009 M3). Each chain's shade is concentrated: as many
  cells as its mean allows at its most-shaded cell's fraction, one at the
  remainder and the rest clear (ADR 0009 M6). Only the steps on which a
  substring's halves differ are solved as two chains; on the others it is
  one substring, on its exact curve rather than the two chains' tabled one
  (string energy up to 0.01 % higher than before this was split).
  Substrings lit alike on a step, by equal shading values rather than one
  shared table, are solved once on it. Against a cell-level model of
  a 144 half-cell module, portrait and landscape row shade came
  within 0.05 % of module power, with or without breakdown, and soft shade
  within 0.15 % without it; with breakdown, soft shade around a dark cell
  is understated, by 15 % in the worst case tested. BREOS builds each
  string's curve from its substrings and bypass diodes
  (`electrical_environment.bypass_diode_voltage_v`, 0.5 V when unstated) and
  runs each input at the curve's global maximum within its limits
  (`breos.pv.mismatch`). A substring carries at most its most-shaded cell's
  short-circuit current before its bypass diode conducts; the module's
  forward-fit shunt resistance is not used as the cell's reverse
  characteristic, and reverse breakdown is modelled only where the module
  states it. The array's irradiance stage is its modules' mean, and the new
  `shading_mismatch` waterfall stage takes the electrical effect;
  `pv_loss_waterfall.shading_mismatch` reports each string's own.
  `breos.electrical.string_limited_dc` now also returns the mismatch.
- With string-level energy, what strings on different curves lose by sharing
  an input's voltage is its own `parallel_mismatch` waterfall stage ("Strings
  in parallel"), and `pv_loss_waterfall.parallel_mismatch` reports it per
  input with the input's strings, so a stringing can be compared with one that
  gives each string its own input. It is the gap between the strings' own
  maximum powers and their summed curve's global maximum before any limit;
  `mppt_limits` keeps what the limits cost beyond it, and the DC delivered is
  unchanged. It applies to module-shaded strings and to strings from different
  arrays, which until now counted it under `mppt_limits`.
  `breos.electrical.string_limited_dc` returns a `StringEnergy` with the DC,
  each loss and the shading and parallel mismatches.
- With string-level energy, an inverter efficiency curve is read at each
  step's operating DC voltage: the voltage each MPPT input runs at after its
  window and current limits, weighted by the power it delivers. Steps
  without PV keep the strings' STC voltage row. The run passes the row per
  step as `inverter_curve_row` to `simulate_energy_balance`,
  `simulate_energy_balance_summary` and `align_simulation_inputs`, beside
  `inverter_ac_derate`, and Monte Carlo builds it for each weather year.
  `pv_loss_waterfall.inverter.efficiency_curve` gains `voltage_basis` and,
  when it is `"operating"`, `operating_voltage_v`.
  `StringEnergy.voltage` and `PVProductionBreakdown.dc_voltage` report the
  voltage.
- `inverters[i].night_consumption_w`: what the inverter draws from the grid
  while it converts nothing, with no PV DC and no battery charge or
  discharge. It adds to `Import_From_Grid` and the import cost, the results
  frame gains `Inverter_Night_Consumption`, and
  `pv_loss_waterfall.inverter.night_consumption` reports it. Unset, it is not
  modelled. `breos.app_inputs.build_dc_system_base` is removed; read
  `build_pv_production_breakdown(...).dc_after_losses`.
- `PVModuleParams` gains optional `T_Vmp_pct` and `Max_System_Voltage`, used
  only by the string check, and `T_Vmp_pct_effective`, which derives the Vmp
  coefficient as `T_Pmax_pct - T_Isc_pct` when it is unpublished.
- The NSGA-II search returns every design it scored
  ([#416](https://github.com/Str4vinci/breos/issues/416)).
  `details["evaluated"]` has one row per distinct design, in the order first
  scored, with the Pareto table's columns, the constraint values
  `Constraint_Budget`, `Constraint_Area` and, with `enforce_zeb`,
  `Constraint_ZEB` (zero or less meets the limit), `Feasible`, and
  `Evaluations`, the number of times the search asked for the design, and
  records its currency in `attrs` as the front does.
  `details["evaluation_counts"]` gives the `evaluations`, `simulations` and
  `distinct_designs` of the search. Counting evaluations or building a front
  over every evaluated design no longer needs the private
  `_serial_elementwise_runner`.
- `irradiance_resampling = "quadrature"` reconstructs 15-minute irradiance
  from hourly weather by one-minute quadrature
  ([#417](https://github.com/Str4vinci/breos/issues/417)). DNI and DHI are
  sampled every minute, GHI is derived in each sample as
  DNI·max(cos(apparent zenith), 0) + DHI, and each quarter-hour is the mean
  of its 15 samples. Closure is exact in every sample; a quarter-hour's GHI
  is its DHI plus the step mean of DNI·cos(zenith). Interval-mean hours
  spread DNI and DHI in proportion to their clear-sky values and keep both
  hourly means; instant samples interpolate the clear-sky ratio at every
  minute, as `"clear_sky"` does. GHI is derived, so its energy follows the
  input's own closure: on 2023 Open-Meteo years at the seven bundled sites
  it is 0.3% to 0.4% above the input GHI. Missing or non-finite irradiance
  is refused. App, Monte Carlo and the optimizer
  (`simulation.irradiance_resampling`) accept it, and weather provenance
  gains `irradiance_quadrature`, with the derived GHI's difference from the
  input. Resampling a year takes about 1.6 s instead of 0.2 s, and the year
  cache of a 20-year Monte Carlo study about 29 s instead of 6 s, mostly for
  the one-minute solar positions. The default stays `"auto"`, so results
  are unchanged and the result format stays `"1"`.
- Collective self-consumption (#421): `breos.Community` shares PV between
  separately metered households at 15-minute steps, with fixed or
  proportional allocation, home batteries behind each meter, and PV-only
  assets. Participant and asset accounts report ownership, supplier bills,
  shared payments, surplus income, NPVs against the no-system baseline and
  benefit against each household alone. A settlement ledger, provenance,
  Porto example and community guide explain the balances and assumptions.
- `breos.cec_fit.fit_cec_params` records when it raised the short-circuit
  current to make the fit feasible (SAM's heuristic: 1 % per step, up to
  five steps). Its result is still the plain six-parameter tuple, now a
  `CecFitParams` whose `isc_adjustment` holds the datasheet and fitted Isc
  and the rise in percent, or None at the datasheet value; the Seraphim
  SEG E11B 310 datasheet fits at 8.86 A × 1.01³ = 9.128 A, +3.03 %. No
  fitted value changes, and no warning is raised.

### Changed

- `plot_pv_loss_waterfall` draws a vertical energy-flow diagram instead of
  the funnel and its text box. A band whose width is the remaining energy runs
  from the horizontal irradiance reference through each static PVWatts loss
  to the PV DC output, then through curtailment, the inverter's loss on
  direct PV and a remainder labelled "Battery losses and stored energy"
  when there is battery flow, to the usable AC energy, all on one kWh
  scale. A bar splits the usable AC energy into direct use, use through the
  battery and grid export; with a vehicle it adds vehicle charging, as a use
  rather than a loss. The new optional `yearly` and `replacement_years`
  arguments add a strip with both totals over the project years. `title` and
  `figsize` now default to None: the title names the year-1 or `[period]`
  basis, and the figure is sized to the diagram. Results are unchanged.
- The sun's position, about 80 % of a PV run's time, is computed once per
  site and time grid and kept for the next request, up to about 20 MB per
  process. A repeated PV run takes a fifth of the time, and the arrays of
  one multi-array call share it. An optimizer search over a 5-year study is
  6–8 % faster, since the dispatch dominates each design. Results are
  unchanged.
- App, the optimizer and `breos montecarlo` check scalar settings with the
  same checkers, so the same bad value gets the same message, such as
  `'discount_rate' must be > -1`. Some messages are worded differently from
  0.7; the exception types are unchanged, and every message names its key.
  A few values that 0.7 let through are now refused: a boolean `albedo`,
  and a top-level `bifacial_model`, `pvrow_height` or `pvrow_pitch` that
  every entry of `pv_arrays` overrides. The optimizer's integer settings,
  such as `pop_size`, now take NumPy integers.
- The plotting functions no longer print. `plot_breakeven` shows the
  break-even point only in its figure's annotation, as before, and no longer
  writes "Break-even point: …" to standard output. `weekly_graphs` for a
  week with no data and `plot_battery_soh_timeseries` without a
  `Battery_SOH` column raise a `UserWarning` instead of printing, and still
  return None. `degradation_plots` with an empty frame and
  `plot_breakeven_distribution` with no paid-back run return their empty
  result silently. `plot_montecarlo_simulation(verbose=True)` still prints
  where it saved the plots.
- `plot_monthly_comparison` labels its bars "PV Production" and "Load", as
  `yearly_graphs` and `plot_monthly_balance` do, instead of "PV Generation"
  and "Load Demand".
- `MonteCarloSettings` checks its values when it is made, instead of when
  `run_montecarlo` starts. `build_year_cache` used to skip these checks, so
  it took settings no study can run: `n_runs`, `years_per_run` or `n_procs`
  below 1, a negative or non-finite `load_uncertainty`,
  `model_uncertainty_pct` or `min_load_scale`, a non-finite
  `max_load_scale` or one below `min_load_scale`, an unknown
  `load_distribution` or `execution_backend`, and a `weather_start_year`
  after `weather_end_year`. Such settings now raise the same `ValueError`
  when made.
- The optimizer builds the battery temperature series once per search
  instead of once per candidate, with the same values. A battery
  temperature it cannot build, such as a missing file, is now reported when
  `SolarDesignProblem` is created, and by `evaluate_projected_design` before
  the PV model runs.
- The ledger schema is now "3.1" (`ledger_schema_version` in the results,
  the PV loss waterfall and `SimulationSummary`). It adds without changing a
  3.0 field: the `Inverter_Night_Consumption` column; the `near_shading`,
  `shading_mismatch`, `dc_wiring`, `parallel_mismatch` and `mppt_limits`
  waterfall stages, present only when their inputs are; the waterfall's
  `near_shading`, `shading_mismatch`, `parallel_mismatch` and `dc_wiring`
  blocks; the inverter block's AC cable, efficiency curve, temperature
  derating and night consumption entries; and, for AC coupling, the
  `PV_AC_To_Battery` and `PV_Charge_Conversion_Loss` columns (zero in a
  DC-coupled run), the waterfall's `battery_inverter` block and
  `energy_balance.ac_delivery.pv_to_battery_kwh`.
- **`solar_position` defaults to the new `"auto"`**
  ([#418](https://github.com/Str4vinci/breos/issues/418)), in App, Monte
  Carlo, the optimizer and the solar-chain functions; the default was
  `"interval-start"`. When the weather metadata states a
  `radiation_time_basis`, `"auto"` is `"weather"`, bit for bit: the sun is
  evaluated a PVGIS TMY's provider offset after each label (about 10 minutes
  for PVGIS-SARAH3, 30 minutes for PVGIS-ERA5), or at the middle of each
  interval for interval means such as Open-Meteo and EPW. The PVGIS fetch,
  the Open-Meteo and EPW readers and every weather CSV with a
  `.metadata.json` sidecar state it. When the metadata does not, as for most
  user CSVs and injected weather frames, `"auto"` takes the sun at the step
  labels, as `"interval-start"` did, and warns once per run (a
  `UserWarning`; a Monte Carlo study or an optimizer search warns once, not
  once per weather year or candidate, and a run warns on inputs reused by
  `reuse_prepared_inputs` or a year cache too). Inside
  `reuse_prepared_inputs`, a weather file or metadata sidecar that changes
  between runs is now read again. Malformed metadata raises, as under
  `"weather"`. Explicit `"weather"` still raises without the metadata, and
  explicit `"interval-start"` and `"mid-interval"` are unchanged. **Results
  change for weather that states its time basis.** To get the old results,
  set `solar_position = "interval-start"` (CLI: `--solar-position
  interval-start`). For 10 modules, 4000 kWh/yr and no battery at the seven
  bundled locations, annual DC energy changes by −0.16 to +0.21% on the
  PVGIS-SARAH3 TMYs (Porto, hourly: 8671.67 to 8662.34 kWh) and by +1.8% on
  Melbourne's PVGIS-ERA5 TMY. On Open-Meteo 2023 interval means it changes by
  −0.01 to +1.15% hourly, where the sun moves 30 minutes, and by −0.07 to
  +0.20% at 15 minutes. AC energy changes within
  0.05 percentage points of DC. The daily production centroid moves 3 to 5
  minutes earlier on the SARAH3 TMYs, about 14 minutes earlier on the ERA5
  TMY, 10 to 14 minutes earlier on hourly Open-Meteo and about 3 minutes
  earlier on 15-minute Open-Meteo. With a 5 kWh battery over 20 years
  (`residential_pt`), NPV changes by −21 to +10 € on the SARAH3 TMYs, +15 to
  +45 € on the ERA5 TMY, −54 to +52 € on hourly Open-Meteo and −12 to +2 € at
  15 minutes. `provenance.pv_model.solar_position` records the `requested`
  method, the method it `resolved` to and the `offset_minutes`; Monte Carlo
  adds `solar_position_requested` next to `solar_position_method`, now the
  resolved method, in `runtime_weather`, and optimizer provenance gains a
  `solar_position` record. The result format version is unchanged.
- The NSGA-II search simulates each design once
  ([#416](https://github.com/Str4vinci/breos/issues/416)). pymoo removes
  duplicates only within a population and its offspring, so a design that
  came back after leaving the population was simulated again. A repeat now
  takes the scores of its first simulation, kept in the parent process. The
  same seed gives the same search, front and values as before. On the
  shipped `projected-optimization.toml` at Porto (population 40, 30
  generations, 8 workers), 1200 evaluations took 661 simulations instead of
  1200 with the azimuth fixed at 180 (376 s to 236 s), and 1001 with the
  azimuth searched (386 s to 301 s).
- BREOS requires Python 3.11.5 or newer instead of 3.11. Every soupsieve
  release that fixes its open denial-of-service advisories needs 3.11.5, and
  soupsieve comes in through the `docs` extra. Python 3.11.0 to 3.11.4 date
  from 2022 to mid-2023. The lock now holds soupsieve 4.1 alone.
- CI runs less on PRs that cannot need it. Draft PRs run nothing until they
  are marked ready for review. A PR that changes only documentation runs the
  test suite, checks and docs build on Python 3.12 alone, and skips the other
  versions, `floors` and `no-numba`. The lint, format and type checks, the
  release artifact check and the docs build run once, on 3.12, instead of on
  all four versions.
- `execution_backend` defaults to the new value `"auto"` in App, the CLI,
  Monte Carlo, community runs and the optimizer entry points: the compiled
  dispatch when Numba is installed (the `breos[fast]` extra), the Python
  dispatch otherwise, and also when `NUMBA_DISABLE_JIT` is set. Results
  are identical, since the two backends are
  bit-identical by test. Without Numba nothing changes and nothing is
  warned. `"python"` and `"numba"` keep their meaning, and `"numba"` without
  the extra still fails before the run starts. The `execution` provenance
  block adds `requested_execution_backend`, the name asked for;
  `execution_backend` there records the backend that ran, and
  `resolved_config` keeps the request, so a stored config replays on a
  machine without Numba. The first run in a fresh environment pays a
  one-time compile of about 3 s; later processes load the kernels from the
  on-disk cache. A one-year hourly run is about 0.2 s slower with Numba
  than without; a 20-year 15-minute run is about 4.5 times faster.
- App builds the per-step results of its first project year only; later
  years are reduced from the simulation's arrays, as Monte Carlo years are.
  A 20-year App run is about 1.4 times faster (15-minute: 0.45 s to 0.32 s;
  hourly: 0.25 s to 0.17 s with Numba) and the 15-minute run uses about
  90 MiB less memory. `App.timeseries()` and `App.revalue` work as before,
  and results are bit-identical.
- `rainflow` is no longer a runtime dependency. BREOS counts battery cycles
  with one ASTM E1049-85 counter of its own, in `breos._rainflow`, which gives
  the same cycles, value for value, as `rainflow.extract_cycles` 3.2.0. The
  energy balance, `update_battery_soh_cyclewise` and the vendored BLAST-Lite
  models all use it; before, each had its own copy of the counting rules.
  Results are unchanged. `rainflow` stays in the `dev` extra as the tests'
  reference. Code that calls `rainflow.extract_cycles` itself, as an earlier
  entry suggested for counting cycles outside a simulation, must now install
  `rainflow` on its own.
- `breos run` prints a short summary in a terminal instead of the full JSON
  result: the system, the year 1 energy, the battery's health at the end and
  the lifetime economics, one value per line with its unit. When the output
  is piped or redirected, or with the new `--json` flag, it prints the JSON
  as before, byte for byte. With `--output` the file is unchanged and the
  terminal shows the summary and the file name. Warnings raised by BREOS
  print as one `breos: warning:` line, without the source path and code line.
- Config errors are shorter and say what to fix. A misspelt key names the
  nearest valid key (`'battery_capacty_kwh' (did you mean 'battery_kwh'?)`)
  instead of listing all 91 keys, and a `[battery]` table points to the flat
  `battery_kwh` key. A value out of range or of the wrong type is quoted
  (`'tilt' must be between 0 and 90; got 95`), and SOC limits given in
  percent say they are fractions. A community config given to `breos run` or
  `App` says to run it with `breos.Community`. A missing external load
  profile file says where to put it and links to the page on getting it.
  A misspelt sweep key names the nearest valid key too. A `[tariff]` table
  without a schedule says to set a flat price with `costs.electricity_cost`,
  `costs.electricity_sold_cost` and `costs.daily_power_cost`, and a
  `battery_indoor_model` that is not a table names its keys.
  Exception types are unchanged.

### Deprecated

These names still work in 0.8.0 and raise a `DeprecationWarning`. They will be
removed in 0.9.0.
- `breos.battery.update_battery_soh_cyclewise`. The simulation never calls
  it: it ages the battery through its own incremental rainflow counter.
- `breos.battery.lfp_capacity_factor`. Import it from `breos._dispatch`, where
  the dispatch step uses it, if you need it at all.
- `breos.battery.apply_indoor_temperature_model`. It moved to
  `breos.weather`, which builds the battery temperature series; import it
  from there or from `breos`.
- `breos.utils.format_years_months`, which nothing in BREOS uses.
- `breos.solar.calculate_pv_production_breakdown`. Call
  `calculate_array_breakdowns` with one array: it returns the same loss
  stages, also for a tracker, and takes near shading as the array's
  `shading`.
- `OptimizationResult.optimal_value` and `objective_value`, which are always
  NaN for a multi-objective search; read the front in `details["pareto"]`.
  They are no longer constructor arguments.
- `optimization.objective_basis`. `"projected"` is the only basis, so remove
  the key; 0.9.0 refuses it. The example optimizer config no longer sets it,
  and the resolved config drops it, so worker processes do not warn again.

### Removed

- `breos.economics.YEAR_ROW_MONEY_COLUMNS`, the `calendar_epoch_seconds` alias
  in the planner forecast module, the `prepare` keyword of
  `prepare_simulation_inputs_cached`, and the `_LEDGER_COLUMNS` re-export from
  `breos.battery`. Only the test suite used them.
- The undocumented `SolarDesignProblem` attributes that copied the resolved
  config: `budget_limit`, `area_limit`, `max_modules`, `max_battery_kwh`,
  `min_tilt_deg`, `max_tilt_deg`, `enforce_zeb`, `constraints`, `location`,
  `loc_obj`, `tmy_data`, `houseload`, `freq`, `model_options`, `opt_cfg`,
  `projected_years`, `projected_degradation_rate`, `pv_params`,
  `batt_temp_cfg`, `indoor_model`, `emissions_params`, `dc_ac_ratio`,
  `inverter_efficiency`, `ac_output_scale`, `dc_output_scale` and
  `execution_backend`. Read the settings from `problem.config`; the search
  bounds are also `problem.xl` and `problem.xu`.
- The undocumented `breos.solar.calculate_pv_production_tracking_breakdown`
  and `calculate_multi_array_production_breakdown`. Every PV production
  function now runs one internal PV model; `calculate_pv_production_dc_tracking`
  and `calculate_multi_array_production` give the same production, and
  `calculate_array_breakdowns` gives each array's loss stages.
- The undocumented `breos.pv.model_options` checkers `resolve_transposition_model`,
  `resolve_perez_model`, `resolve_iam_model`, `resolve_diffuse_iam_method`,
  `resolve_temperature_model` and `resolve_bifacial_model`.
  `resolve_pv_model_options` checks the same names with the same messages.

### Fixed

- Weather with gaps, non-finite GHI/DNI/DHI, or inconsistent GHI/DHI is now
  refused before PV calculation, resampling or terrain-horizon shading. Errors
  name the affected columns and first timestamp. Fill missing values and repair
  inconsistent readings explicitly, preserving a regular time grid; small
  measurement discrepancies remain accepted. Klucher also refuses zero GHI
  with positive DHI, which would otherwise divide by zero during transposition
  (#439).
- Hourly weather that passes the GHI/DHI check no longer fails it at
  15 minutes. The resampler reconstructs GHI and DHI separately, so its
  output could exceed the tolerance on a few steps (one step for the
  committed Berlin and São Paulo TMY files). PV extraction and
  terrain-horizon shading now skip the GHI/DHI check for weather that
  BREOS resampled, since the hourly source was checked before resampling.
  Non-finite values are still refused, and source data, including a
  15-minute file, is checked as before. Results do not change.
- String electrical limits return zero when the voltage window is above
  open circuit, including mixed batches of feasible and infeasible steps.
  Current limits are checked against short-circuit current before inversion.
  IV solves check a scaled diode residual as well as bounds, so finite but
  incorrect roots are recovered and reported. Reverse-current fallback
  brackets expand past endpoint roundoff. Represented convergence cases now
  demonstrate why refining several peaks is necessary. Module photocurrent
  below 1e-9 of its reference is treated as exactly dark. A dark string in
  parallel retains its static current losses and reverse-current loading;
  the lit input can still reach its start-up voltage. Shaded strings cache
  their reverse branch and dark diode parameters, avoiding repeated exact
  solves during the parallel peak search. Both caches are built on demand,
  so strings on their own MPPT input pay no construction cost for them.
  Half-chain reverse tables grow with the requested range; reverse-current
  inversion checks its bracket and residual instead of returning a clipped,
  unconverged value.
- `plot_breakeven` finds the year-0 investment as
  `find_payback_year_interpolated` does. A projection without
  `attrs["total_investment"]` that has NPV cumulative costs but only nominal
  annual costs was plotted with no investment, so its break-even point could
  differ from the one the library reports for the same projection.
- Weather files are read with one timestamp parser for App and Monte Carlo.
  App (`load_weather`, `read_weather_csv`, `weather_file`) now reads
  day-first `dd/mm/YYYY HH:MM` timestamps, with or without seconds, which
  raised before. It finds a `date` column that follows a row-number column,
  and drops the row numbers, instead of reading them as 1970 timestamps. A
  file without timestamps raises `ValueError` instead of loading with a
  1970 index. Both readers drop a leading row-number column. Monte Carlo
  still refuses local timestamps whose UTC offset changes at DST, since it
  splits the years on the file's clock, and now says so instead of passing
  on the pandas error. On pandas 2, reading such a file in App no longer
  emits pandas' mixed-time-zone `FutureWarning`.
- The optimizer's `[financials]` rates are held to the App's bounds when the
  configuration is read. `sell_price_inflation` must lie between -1 and 1
  (exclusive), as App requires; the optimizer accepted 1.5 before. The
  other rates were already refused before the search, and are now refused
  by `resolve_optimization_config` too.
- `breos montecarlo` checks each `[montecarlo]` setting's type and range
  instead of converting it: `n_runs = 2.7` ran 2 trajectories and
  `collect_yearly = "no"` turned yearly output on. App configs that carry a
  `[montecarlo]` table get the same checks, and an unknown key is reported as
  `Unknown key 'montecarlo.<key>'`.
- The PVWatts v8 band of the PV validation suite runs again
  ([#422](https://github.com/Str4vinci/breos/issues/422)). The API moved to
  `developer.nlr.gov`; the references for all seven sites were refetched on
  2026-10-22 (PVWatts 8.5.0, NSRDB at every site) and record the API version,
  the weather source and a check that the API echoed every request input
  back unchanged. The band now compares the performance ratio, annual AC per
  unit of plane-of-array irradiation and DC nameplate, within ±8 %, instead
  of annual AC within ±15 %: BREOS runs on PVGIS TMYs and PVWatts on NSRDB
  TMYs, whose irradiance differs by −14 % to +18 % at these sites, while the
  performance ratios agree within 4.2 %. No change to the PV model.
- Idle PV inverter draw now uses the shared AC bus surplus after the house
  load, before AC battery charging or export; only the uncovered draw is
  imported (ADR 0004 M9). Several-inverter runs change by the netted draw,
  typically a few Wh a year; single-inverter runs are unchanged.
- `breos.cec_fit.fit_cec_params` reproduces `pvlib.ivtools.sdm.fit_cec_sam`
  (#433). The open-circuit-voltage constraint is evaluated 5 °C above the
  reference, as in SAM's `6par_solve.h`, instead of 2 °C; temperatures are
  translated with SAM's `1/k = 11600 K/eV`, in the modeled `gamma_pmp` too,
  which now does its own translation instead of going through
  `calcparams_cec`. Together these removed the constant ~0.03 % offset in
  maximum power. The inner solve works in `ln I_o` and the shunt conductance,
  so the parameter scales are comparable and the branch followed in `Adjust`
  can pass the infinite shunt resistance near `Adjust = 0`; it accepts a
  solve only if the five reference residuals are within 1e-8 of Isc, and
  exponents are capped against overflow. The `Adjust` search reaches ±100
  instead of ±60, halves its step near a failed solve, down to 0.25, and
  moves in the direction given by the gamma mismatch at `Adjust = 0`. A fit
  must pass SAM's parameter ranges and I–V checks (power at Vmp within
  1.5 %, current at Voc below 1.5 % of Imp, no positive slope); the comment
  that attributed the old ranges to Dobos Table 5 is corrected. The ranges
  are stricter than before (`a_ref` 0.01–15 instead of 0.05–50, `I_o_ref`
  1e-16–1e-7 instead of 1e-20–1e-5, `R_s` 0.001–75 instead of 1e-4–100,
  `R_sh_ref` ≤ 100001 instead of 1e7), so a candidate accepted before can be
  rejected and trigger another fitting attempt. The search continues through
  samples outside the ranges and, if no sample matches the datasheet gamma,
  returns the closest one that passes the checks, with a warning, as
  before. The initial
  guesses count at most one cell per 0.6 V of Voc, because the CEC cell count
  of shingled modules includes parallel strips, and the empirical guess uses
  SAM's coefficients and clamps. On 1000 random CEC modules: no failures
  (previously 4), maximum power within 1e-5 % of `fit_cec_sam` wherever SAM
  keeps the datasheet Isc (previously 0.03 % typical and 2.4 % worst), and
  5.7 times faster. **Fitted parameters change for every module**, by about
  0.03 % in power for most of them.
- Tariffs no longer crash in timezones whose DST change skips or repeats
  local midnight, such as `Atlantic/Azores` and `America/Santiago`. Civil
  day boundaries follow each step's local date, without constructing a
  timezone-aware midnight. This also fixes App runs with a flat
  `[tariff]` or `[reference_tariff]`. Weather year boundaries, the PVGIS
  New Year offset lookup and battery plot date filters now handle missing
  or repeated midnights too. Results in unaffected timezones are unchanged.
- Weather and temperature timestamps (#438). A complete right-labelled
  hourly year, such as an Open-Meteo file, now covers the simulated year at
  every resolution; it was refused at hourly steps for a missing first hour.
  `load_weather` selects historical years by the start of each interval, so a
  year no longer gains the previous year's last hour and loses its own.
  `preload_weather_by_year` (Monte Carlo) reads local times across a DST
  change on the clock of the file's New Year offset, so every civil year stays
  complete, and battery-temperature CSVs read such times as instants instead
  of failing. Representative-year temperatures are restamped on their own
  clock, as the App restamps a TMY, and repeat across the year edge, so
  named-zone and UTC sources fit a civil calendar. `read_epw_file` puts a
  typical-year EPW whose months come from several years on one year, so it
  resamples to 15 minutes; `source_years` records the originals.
- Battery ageing and its records (#436). Calendar resistance growth now runs
  from each period's start; it started one period late, so `enable_resistance_fade`
  runs grew about 1.7 % less resistance over 10 years. A load that already holds
  every simulated instant is used as it is, instead of being shifted onto another
  year's readings. The degradation row of a battery replacement reports the new
  pack's round-trip efficiency. A BLAST run continued from its returned state
  carries the FEC and calendar counters, so each span reports its own FEC.
- Optimisation, Monte Carlo and the CLI (#441). Serial Monte Carlo studies no
  longer share a process-wide context, so two studies run from threads keep
  their own inputs. `evaluate_projected_design` checks the battery prices for
  the battery it installs, not the search bound, so a USD design no longer
  reports EUR battery defaults. Tilt bounds that hold no multiple of 5° are
  refused instead of returning a tilt outside them. An array that sets
  `albedo` or `surface_type` replaces the top-level other, which used to fail
  at simulation. `breos validate-config` checks a sweep's points without
  requiring the base, which the sweep never runs, and says how many points it
  checked.
- `evaluate_projected_design` checks only what the design reads (#441). A
  design without a battery is no longer asked for battery prices or for
  `constraints.budget` in a non-EUR run, whatever the search bounds say; a
  fixed design reads no `[constraints]`. An AC-coupled design with a battery
  is asked for its inverter keys even when `constraints.max_battery_kwh` is 0,
  where it used to fail with a `TypeError`. Tilt bounds without a multiple of
  5° are refused only for a search with a tilt gene, not for a fixed design or
  an East-West search. Results do not change.
- A search that finds no feasible design raises `NoFeasibleDesignError`, a
  `RuntimeError`, whose message names each constraint the scored designs
  break and how many break it, and whose `evaluated` attribute holds the
  table of scored designs. It used to give a bare message. Results do not
  change.
- Custom load profiles (#440). In a timezone whose clock moves by part of a
  step, such as `Australia/Lord_Howe` (30 minutes), the rows are pinned at the
  finer step and averaged back, so the winter load shape no longer flattens
  into a constant. A profile with no energy and a positive
  `annual_consumption_kwh` raises instead of returning 0 kWh. A numeric first
  column is a row label only when it counts the rows; otherwise it is a value
  column, so an undated file with two load columns asks for `load_profile_column`
  instead of reading the second one.
- Tariff classification (#437). Known holidays now apply in every year the
  index touches, including a year it covers for less than a day: the last UTC
  hours of a year east of UTC, or a short window, priced 1 January as an
  ordinary day. A step is in the `dst` season while the clock is on the larger
  of its year's two UTC offsets, so Europe/Dublin, which the timezone database
  gives a negative winter DST offset, now has a summer season.
- `calculate_costs` returns `land_cost` with the other CAPEX components, so
  `pv_cost`, `inverter_cost`, `battery_cost`, `battery_inverter_cost`,
  `installation_cost`, `other_costs` and `land_cost` sum to
  `total_initial_cost`. Before, `land_cost` was counted in the total but
  missing from the returned components. `total_initial_cost` and every
  other number are unchanged.
- A free battery replacement (`battery_replacement_cost = 0`) reports the
  instant of its swap. The financial rows' `replacement_time_years` was
  None in every year because the booking time was tied to a positive
  replacement cost; it is now set in every year with a swap. The money
  columns stay 0 for a free swap, and runs with a priced replacement are
  bit-identical.
- An hourly App or Monte Carlo run in a timezone with a fractional-hour UTC
  offset, such as `Asia/Kolkata` (UTC+5:30), on weather stamped on whole UTC
  hours now fails when the weather is loaded, with an error that names the
  timezone and its offset and suggests `resolution = "15min"`. Before, the
  weather and the load profile shared no instant, and the run failed late,
  saying the house load had no finite value. Hourly weather already stamped
  on the local hours is still accepted. Results do not change.
- Hourly weather resampled to 15 minutes no longer gives direct normal
  irradiance (DNI) above the extraterrestrial normal irradiance of its day
  (1321 to 1413 W/m²). Near sunrise and sunset the clear-sky ratio divides
  two small numbers, and the reconstructed DNI reached 2448 W/m² on the
  committed Porto TMY file and 7264 W/m² on the New Delhi one. Every
  `irradiance_resampling` policy now caps 15-minute DNI at that bound;
  `"quadrature"` caps each one-minute sample before it derives GHI. The
  removed energy is not redistributed, so a capped hour no longer keeps its
  DNI mean under `"clear_sky_energy_conserving"` or `"quadrature"`. Weather
  metadata and provenance record the number of capped quarter-hours in
  `irradiance_resampling_capped_counts`. 15-minute results change: on the
  Porto TMY file 13 quarter-hours are capped, annual 15-minute DNI falls
  from 2009.40 to 2008.59 kWh/m², and the DC yield of a 10-module system
  from 8674.75 to 8674.24 kWh (−0.006 %); on the New Delhi file it falls by
  0.68 %. Weather that needs no cap, and every hourly run, are
  bit-identical.
- The committed PVGIS TMY files for Berlin, Golden (Colorado), Melbourne,
  Nairobi, New Delhi and São Paulo now have a metadata sidecar, as Porto
  already had. Each records the irradiance time offset PVGIS reports for the
  site: 0.1838 h (Berlin), 0.0975 h (Nairobi) and 0.0577 h (São Paulo) for
  SARAH3, and 0.5 h for the three ERA5 files. With the default
  `solar_position = "auto"` these files no longer warn and fall back to the
  step labels; the sun is placed at the recorded instant. The DC yield of a
  10-module system changes by −0.04 % (Berlin), −0.2 % (Nairobi) and
  +0.1 % (São Paulo), and by +1.5 % to +3.0 % on the ERA5 files (Golden
  hourly 9937.05 to 10233.99 kWh). Runs with an explicit `solar_position`,
  Porto, and the validation suite, which pins its sun position, do not
  change. The example-gallery tool no longer hides this fallback warning.
- A V2H vehicle with `charge_periods` no longer discharges below its
  departure target when no charge-period step remains before the departure.
  This includes a partial run with no occurrence of its configured charging
  periods; an all-false period mask was mistaken for unrestricted charging.
  It used to serve the house in the peak hours before a departure and then
  buy the energy back from the grid at the peak price to meet the target.
  Energy above the target is still discharged, and V2H without
  `charge_periods` changes only where a discharge was too small for the
  charger to deliver any AC: such a discharge is no longer taken. V2H
  results change: on the bundled Portugal example, year-1 V2H to the house
  falls from 137.1 to 118.2 kWh, R2's year-1 import cost from 524.64 to
  522.47 EUR, and the vehicle benefit NPV rises from -2496.59 to
  -2490.64 EUR. Runs without a vehicle and V1G runs do not change
  (ADR 0005 A17).
- Module-shaded strings in parallel on one input are now solved on their
  exact curves. The input's best point was read off straight lines between
  the points of each string's tabled curve, which lie below the curve, so
  power read low and the shortfall was booked as parallel mismatch. Two
  identical shaded strings now deliver twice one string; before, they fell
  short on 279 of 297 test steps, by up to 0.34 %. Against a dense exact
  search, two differently shaded strings read up to 0.23 % low per step and
  0.06 % in energy; now within 3e-11. The input and string current limits
  hold on the exact currents; before, the operating point could exceed them
  slightly. Results for shaded strings in parallel change: in a year with
  two shaded 10-module strings on one input, DC generation rises by
  1.67 kWh (+0.025 %) and the parallel mismatch falls from 1.88 to
  0.21 kWh, the gap to the same strings on separate inputs. Single strings,
  unshaded strings and inputs with one string are unchanged.
- Inverter temperature derating now only caps the AC output. It replaced
  the inverter's rating by the derated rating everywhere, so the efficiency
  curve and the PVWatts part-load ratio were read against the lower rating
  and a derated inverter converted low power more efficiently than the same
  inverter without derating: at 50 % derating on a 4 kW inverter, 200 W of
  DC converted at 93.5 % instead of 88.9 % on a measured curve and at
  91.9 % instead of 85.9 % with PVWatts. The curve and the part-load ratio
  now stay on the nameplate, so below the derated limit AC output is the
  same as without derating, and the DC above what the limit needs is
  clipped. Results with temperature derating change: a 6.3 kWp Porto
  system on a 5 kW inverter held to 80 % all year delivers 4.26 kWh less
  AC in year 1 on a measured curve (−0.05 %) and 8.11 kWh less with
  PVWatts (−0.09 %), with 6 to 7 kWh more clipped; with a 5 kWh battery,
  15.68 kWh (−0.17 %) and 25.97 kWh (−0.29 %) less. In all four cases
  self-consumption falls by 3.6 to 15.6 kWh, to its value without
  derating. Runs without derating are unchanged.

### Documentation

- A new page, How BREOS models PV modules, explains string-level detail:
  cells, bypass diodes and reverse bias; which module technologies it
  represents (full-cell; half-cut; back-contact cells with a low
  breakdown voltage, with overstated shading losses; shingled and thin film
  not represented); strings, inverter inputs and the global-peak assumption;
  bifacial rear losses; and one microinverter as a string-level inverter.
  ADR 0008 records the same limits, ADR 0007 and
  0008 the one-microinverter mapping, and the configuration page no longer
  says that partial shading of single modules is not modelled.
- A new example, `configs/examples/balcony-microinverter.toml`, runs a
  two-module balcony system on one microinverter with an input for each,
  with string-level energy and the PVWatts mismatch loss set to 0.

### Acknowledgments

- Thanks to @tomdacu for reporting and fixing the CEC fit's departures from
  `fit_cec_sam` (#433, #434).

## [0.7.1] - 2026-11-13

0.7.1 adds the library features that tariff and battery studies need. Runs
that set none of the new keys give the same results as 0.7.0, with two
exceptions listed under Fixed: a 15-minute money total can move in its last
digit on a multi-core machine, and a battery kept in service until its state
of health reaches 0 is now retired. The main changes:

- Currency selection: a top-level `currency` key takes any ISO 4217 code.
  BREOS does not convert, so a run in another currency than EUR sets its own
  costs.
- `weather_file` names the App's weather file directly.
- East–West layouts in the optimizer search space.
- An annual network credit capped at the household's own network charges.
- Daily-target planner options: `overlap_policy = "hold_target"`, an optional
  battery-wear cost, planning at the start of each charging window, and
  planning on a day-ahead weather forecast.
- Battery replacement control in App and Monte Carlo: replacements can be
  turned off or skipped near the end of the project, and a battery at end of
  life can be retired so the project finishes PV-only. Results list the
  battery's state at the end of each project year.
- `App.revalue` re-prices a greedy battery run on another tariff schedule
  without simulating again.
- Monte Carlo and optimizer workers no longer oversubscribe the CPU.

### Added

- The experimental `daily_persistence` planner can plan on a day-ahead
  weather forecast ([#430](https://github.com/Str4vinci/breos/issues/430),
  ADR 0002 A20). `smart_charging.forecast = "weather"` reads
  `forecast_weather_files`, one forecast weather file per lead day, runs each
  through the run's PV model, and plans each step on the youngest forecast
  published before the decision (`forecast_publication_delay_hours`, default
  6, plus the 4 h the 15-minute resampling reaches); a step beyond the last
  lead keeps persistence, and load and temperature stay persistence.
  `forecast = "perfect"` plans on the run's own future as a
  perfect-information reference. `breos.fetch_forecast_archive` writes the
  lead files of one year from the Open-Meteo Previous Runs archive and
  `breos.fetch_satellite_weather` the actual weather (SARAH3 irradiance, ERA5
  temperature and wind). `provenance.smart_charging.planner_forecast` records
  the forecast. The default, `forecast = "persistence"`, gives the same
  results as before.
- `weather_file` names the App's weather file directly
  ([#394](https://github.com/Str4vinci/breos/issues/394)). The App reads that
  CSV (or `.csv.gz`), whatever its name and for any location, instead of
  scanning `weather/` or fetching from PVGIS; `breos run` takes
  `--weather-file`. A relative path is taken from the working directory, as
  for the other path keys. The file must exist when the App is built and hold
  at most one year of weather. `provenance.weather` records its absolute
  `path` and `sha256`, and `provenance.resolved_config.weather_file` the path
  as given. It cannot be combined with `weather_source`, and Monte Carlo,
  which samples `[montecarlo].weather_file`, refuses it.
  `breos.weather.read_weather_csv` reads one such file with its provenance.
  Without the key every result is unchanged.
- The optimizer can search East–West roofs (#384). `[mode] layouts =
  ["single", "east_west"]` adds a layout gene; an East–West design puts
  floor(n / 2) modules at azimuth 90 and the rest at 270, at
  `east_west_tilt_deg` (10° by default), and gives the same floats as the
  App's `[[pv_arrays]]` run of the same two arrays. Area, budget and
  inverter sizing count every module. The Pareto table and
  `evaluate_projected_design` metrics gain a `Layout` column, and
  `evaluate_projected_design` takes `layout="east_west"`. The default,
  `layouts = ["single"]`, gives the same results as before.
- An annual network credit capped at the household's own network charges
  (#375, ADR 0002 A15). `[tariff.annual_network_credit]` gives the system
  household an annual amount, capped at its grid import times the network
  part of each import price plus a network fixed amount, both given gross as
  parts of the tariff's own prices and never added to the bill. The household
  without the system gets its own credit on its whole load, from the same
  table or from `[reference_tariff.annual_network_credit]`. Each credit
  escalates with its household's import prices and is booked in that
  household's yearly cost before NPV and payback. App, Monte Carlo, the
  projected optimizer and `App.revalue` (without simulating again) apply it.
  New result fields, present only with the table:
  `network_charge_year1_prices`, `network_credit_year1_prices`,
  `no_system_network_charge_year1_prices`,
  `no_system_network_credit_year1_prices`, the `network_charge`,
  `network_credit`, `no_system_network_charge` and `no_system_network_credit`
  fields of each `financial` row, the matching year-row and cost-projection
  columns, and `annual_network_credit` in `provenance.tariff` and
  `provenance.reference_tariff`. Without the table every result is unchanged.
- A projection takes dispatch instructions per project year: one set for
  every year as before, one set per year, or a year planner that chooses
  each year's set from the state the year opens in (ADR 0002 A16). This is
  for validation tools, through `run_app_simulation(instructions=)`; App
  configuration is unchanged.
- `tools/oracles/daily_target_dp.py --planning yearly` replans the
  perfect-information daily targets at each project year's opening state
  of health, efficiency and stored energy, and records each year's inputs
  and plan. It is not a bound on lifetime NPV.
- `[smart_charging] wear_cost_per_kwh` (`daily_persistence` only) adds a
  battery-wear weight to the daily-target planner: a price per kWh of DC
  energy the battery discharges, added to the cost each daily solve
  minimises ([#381](https://github.com/Str4vinci/breos/issues/381), ADR 0002
  A17). The planner then grid-charges only when the price spread also pays
  for the cycling. It is a planning weight, not a degradation model: it does
  not enter the import cost, export revenue or NPV, and ageing still comes
  from the degradation model. The default 0 gives results bit-identical to
  0.7.0. `provenance.smart_charging` records the value, and the shared
  solver takes it as a `wear_cost_per_kwh` argument for its other callers.
- `[smart_charging] mode = "daily_persistence"` accepts
  `overlap_policy = "hold_target"`
  ([#398](https://github.com/Str4vinci/breos/issues/398), ADR 0002 A18), so
  the planner can run Always dispatch with off-peak charging: discharge in
  every period, grid-charge off-peak, and hold each day's planned target as
  the off-peak discharge floor. On a step in both period lists the reserve
  now follows each day's target in every candidate the shared daily-target
  solver evaluates and in the day it executes; on a day with no grid target,
  such as the warm-start day, there is no floor there (reserve 0). The
  daily-target oracle (`tools/oracles/daily_target_dp.py`, first-year and
  yearly planning) plans and replays `hold_target` configurations on the
  same rule; before, a day target above the configured one failed. Runs
  without `hold_target` are bit-identical, and the dispatch kernel is
  unchanged.
- `tools/oracles/daily_target_dp.py --wear-cost-per-kwh` gives the same
  wear weight to every solve of the perfect-information daily targets, in
  both planning modes, and `run_daily_target_oracle` takes it as
  `wear_cost_per_kwh`. The summary records the setting and each plan's
  `wear_cost` apart from its stage cost. The default 0 gives the same plans
  and costs as before.
- `battery_replacement_min_remaining_years` (App and Monte Carlo), the
  optimizer's `[battery] replacement_min_remaining_years` and
  `BatteryConfig.replacement_min_remaining_years` skip a battery
  replacement that would leave the new pack less than that many project
  years to serve ([#400](https://github.com/Str4vinci/breos/issues/400),
  ADR 0003 E11). The time left runs from the swap, as
  `Replacement_Time_Years` books it, to the end of the project, so each
  projection year counts the years after it
  (`BatteryConfig.replacement_years_after_span`). A skipped pack keeps
  ageing below its end-of-life threshold and is reported as it is. Any
  positive value also skips the final-period swap that
  `battery_allow_terminal_replacement = false` skips. The value is recorded
  in `provenance.resolved_config`, the optimizer's
  `battery_replacement_treatment` and the `[terminal_value]`
  `replacement_policy`. The default 0 gives results bit-identical to 0.7.0.
- Battery end-of-life events (ADR 0003 E11). App results list every
  crossing of the end-of-life threshold in `battery_end_of_life_events`,
  each with its project `year`, `time_years`, `date`, `action`
  (`"replaced"` or `"kept"`), `reason` and `soh_pct`, and repeat the first
  in `battery_first_end_of_life_years`, `_action`, `_reason` and
  `_soh_pct`. Monte Carlo runs report `first_end_of_life_*` and the
  projected optimizer `Projected_First_End_Of_Life_*`.
  `SimulationSummary.end_of_life_events` holds the span's
  `breos.battery.EndOfLifeEvent` records, and the detailed degradation
  frame's `attrs["end_of_life_events"]` the same as JSON-safe dicts.
  Existing fields are unchanged.
- `battery_skipped_replacement_action = "retire"` (App and Monte Carlo),
  the optimizer's `[battery] skipped_replacement_action` and
  `BatteryConfig.skipped_replacement_action` switch off a battery whose
  end-of-life replacement `battery_replacement_min_remaining_years` or
  `battery_allow_terminal_replacement` skips
  ([#404](https://github.com/Str4vinci/breos/issues/404), ADR 0003 E12).
  From the crossing the battery neither charges nor discharges, whatever
  the smart-charging instructions say, and the project finishes as a
  PV-only system; the stored energy leaves with the pack. Earlier cash flows
  and the investment are unchanged and no replacement is priced. The event
  is reported with action `"retired"`, and a retired battery stays off in
  later projection years and in a span continued from its degradation
  state (or `simulate_energy_balance(battery_retired=True)`).
  The default `"keep"` gives results bit-identical to 0.7.0.
- `battery_enable_replacement` (App and Monte Carlo), the App name of the
  optimizer's `[battery] enable_replacement` and
  `BatteryConfig.enable_replacement`
  ([#377](https://github.com/Str4vinci/breos/issues/377)). `false` never
  replaces the battery: one pack serves the whole projection and keeps
  ageing below its end-of-life threshold, or is retired at its first
  crossing with `battery_skipped_replacement_action = "retire"`. The
  crossing is an end-of-life event with the reason `"replacement_disabled"`.
  The value is recorded in `provenance.resolved_config`, the
  `[terminal_value]` `replacement_policy` (which recorded `true` before)
  and the optimizer's `battery_replacement_treatment`. The default `true`
  gives results bit-identical to 0.7.0.
- The example gallery gains an ageing page
  ([#378](https://github.com/Str4vinci/breos/issues/378)): one battery
  followed for 20 years with replacement off and the PV array held at its
  first-year output, under the native v1 and v2 field fits and three BLAST
  cell models, compared once under an identical imposed stress history and
  once in full simulations whose fade feeds back into the dispatch. It also
  counts the days each BLAST model's input leaves its tested range.
  `tools/regenerate_gallery_results.py ageing` stores it.
- App results with a battery list its state at the end of each project
  year in `battery_degradation_history`
  ([#377](https://github.com/Str4vinci/breos/issues/377)): whether the
  pack is in service, state of health, capacity and usable capacity,
  replacements, charge and discharge throughput, the year's and the
  installed pack's full equivalent cycles, mean state of charge and mean
  cell temperature over the steps the pack served, the native engine's
  cycle and calendar loss, and, with `enable_resistance_fade`, resistance
  growth and round-trip efficiency. A quantity the degradation model does
  not supply is None, not 0: BLAST has no cycle and calendar split, and a
  retired pack keeps its last state with `in_service` false and no means
  in the years after. The history's `soh_pct` is rounded as
  `yearly[].soh_pct` is. Year rows gain `Battery_In_Service_Hours` and
  `Battery_Cell_Temperature_Mean_C`, both None without a battery;
  `Battery_Cell_Temperature_Mean_C` is also None in a year that starts with
  the pack retired. `SimulationSummary.in_service_t_cell_sum` holds the cell
  temperature summed over the steps the pack served when the span retired
  it, and `breos.battery.retiring_step` the step whose end retires it.
  Existing fields are unchanged.
- `[smart_charging] decision_boundary = "charge_window_start"`, a
  `daily_persistence` planner setting
  ([#406](https://github.com/Str4vinci/breos/issues/406), ADR 0002 A19),
  decides one grid-charge target at the start of each charge window and
  holds it until the next window starts, instead of one per civil day at
  midnight. A window is a run of consecutive charge-period steps, so a
  22:00–08:00 off-peak window, or an off-peak weekend, has one target, and
  under `hold_target` one floor. The decision sees the battery at the window
  start and only earlier observations; its forecast repeats the local day
  before it, and each planning stage is one window. The daily-target solver
  (`DailyTargetProblem.from_tariff`) and the oracle (`--decision-boundary`)
  take the same boundary; the oracle plans one project year at a time, so it
  still cuts the window that crosses the year seam into a short last stage
  and a first stage of the next year. `provenance.smart_charging` records
  `decision_boundary` for every `daily_persistence` run; the new mode
  reports controller and planner version `"2"`. The default `"civil_day"`
  is bit-identical to before, and the dispatch kernel is unchanged.
- Currency selection for flat-price and time-of-use runs (#376, ADR 0003
  E13). A top-level `currency` key (CLI `--currency`, and the optimizer's
  top level) takes an ISO 4217 code; unset, the run takes the `[tariff]`
  currency, else EUR as before. `[tariff]` and `[reference_tariff]` accept
  any ISO 4217 code and must match the run. BREOS does not convert and never
  relabels EUR amounts: a cost preset in another currency is refused, and a
  run in another currency than EUR must set under `[costs]` every cost it
  prices with whose default is not zero (the error names them), and in the
  optimizer `constraints.budget`. `provenance.currency` records the result;
  the sweep CSV, the Monte Carlo runs and yearly CSVs and a written cost
  projection gain a `currency` column, which plots read for their labels;
  `breos validate-config` prints the resolved currency; each bundled cost
  preset records its `currency`, which `breos list cost-presets` reports;
  and `App.revalue` accepts `currency` when the change restates every
  non-zero amount the run set in `[costs]`, `[tariff]` and
  `[reference_tariff]`, and refuses it under a non-zero `wear_cost_per_kwh`.
  Scaling every money input by k scales every money output by k and leaves
  energy, ageing and payback years unchanged, and in the optimizer the NPV
  ranking of the evaluated designs and their budget feasibility, which the
  tests check. The NSGA-II search can still differ between currencies: pymoo
  adds the budget violation, in money, to the area and ZEB violations
  unscaled, so infeasible candidates can rank differently. Runs that set no
  `currency` are bit-identical, and the result format stays `"1"`.

### Changed

- A change to `[reference_tariff]` no longer invalidates the App input cache
  or the Monte Carlo year cache: it prices only the household load.
- Tariff period classification finds each step's day type and season once
  per civil day and its period with array lookups: a 15-minute year takes
  about 12 ms instead of about 95 ms. The last few classifications are kept,
  so a `[reference_tariff]` on the run's schedule and `App.revalue` at new
  prices do not classify again. The labels are the same as before (#392).
- `App.revalue` prices a run without smart charging on a tariff added, or on
  a different schedule, from the stored step flows instead of simulating
  again, and records `method = "repriced_by_step"` in
  `provenance.revaluation`. The result has the same floats as a new run. To
  allow this, such a run keeps each year's grid import and export step by
  step in memory: about 11 MB for 20 years at 15-minute resolution. Runs
  with smart charging still simulate again (#393).
- `breos.tariffs.result_currency` is replaced by `run_currency(configured,
  tariff_currency)`, which also reads the `currency` key, and
  `resolve_reference_tariff_spec` takes the run's currency instead of the
  system tariff (#376).

### Fixed

- Monte Carlo and optimizer workers no longer oversubscribe the CPU at
  15-minute resolution (#382). Each worker process limits its BLAS and
  OpenMP pools to one thread; the parent process keeps its own. On a
  20-thread machine, a 15-minute study of 8 runs × 20 years on 10 workers
  went from 6.0 s, slower than the 4.5 s serial run, to 1.0 s. The tariff
  sums also run on one BLAS thread for their duration, in the parent too,
  so a 15-minute result no longer depends on the core count and is the same
  for every `n_procs`. On a multi-core machine this can move a 15-minute
  money total in its last digit; hourly results do not change.
  `threadpoolctl` (3.5.0 or newer) becomes a dependency.
- `App.revalue` reads hyphens and underscores in key names as the same key,
  as `App` does. A change spelled with hyphens, such as
  `{"costs": {"module-cost-per-w": None}}`, used to leave the old
  `module_cost_per_w` in place without an error; it now changes or removes
  that key. Results with underscore spellings do not change.
- A battery kept below its end-of-life threshold whose state of health
  reaches 0 is retired at the close of that degradation period
  ([#413](https://github.com/Str4vinci/breos/issues/413), ADR 0003 E12).
  Before, it stayed in service at zero capacity: the history reported it in
  service, and a BLAST pack restored below 0 at the next project year moved
  energy it did not hold, with stored energy down to −360 Wh and per-step
  `Battery_SOH` down to −72 %. Now it follows the retire path: an
  end-of-life event with action `"retired"` and reason `"zero_health"`
  after the `"kept"` one, `in_service` false from that year, and PV-only
  flows after it. A BLAST state restored below 0 starts at 0. On the BLAST
  `lmo_gr_nissanleaf_66ah_2nd` cell at a fixed 60 °C with replacement off,
  8 years, `npv_savings` moves from −3190.67 to −3190.85 and a later year's
  grid import by up to 0.3 kWh; for `nmc111_gr_sanyo_2ah` it is unchanged
  to the cent. The year the pack reaches 0 reports its `mean_soc_pct` over
  the steps it served (32.65 % instead of 30.33 % for the second case).
  Runs whose pack never reaches zero health, every default run among them,
  are bit-identical.

### Security

- The lock file pins Pillow 13.0.0 instead of 12.3.0, which clears its open
  security advisories, and certifi 2026.10.23, which drops the compromised
  emSign intermediate certificates. Both are lock-only changes: Pillow comes
  in only through the plotting, optimization, docs and dev extras, BREOS does
  not import it, and the declared dependency ranges do not change.

## [0.7.0] - 2026-10-02

0.7.0 adds time-of-use tariffs and grid charging, makes the results
currency-neutral, and removes APIs that nothing used. The main changes:

- Time-of-use valuation through a `[tariff]` table: bundled schedules or a
  strict inline `[tariff.custom_schedule]`, with calendar-month seasons such
  as quarters, per-period prices and separate price escalators.
  `[reference_tariff]` prices the household without the system on its own
  tariff, and `App.revalue` prices a finished run again.
- Grid charging through `[smart_charging]`: `fixed_target`,
  `discharge_only`, and `overlap_policy = "hold_target"` for overlapping
  periods. Stored energy is tracked by origin, and avoided emissions use net
  exchange. `mode = "daily_persistence"` plans a target each day.
- `[period]` runs a window shorter than a year, `App.timeseries()` returns
  the first year step by step, `[terminal_value]` reports an estimated
  battery residual value beside the unadjusted NPV, `inverter_ac_rating_kw`
  sets the inverter rating, and cached weather may be `.csv.gz`.
- Hourly weather is resampled to 15 minutes under one `irradiance_resampling`
  policy, without the old cap on diffuse irradiance. This changes 15-minute
  results: on the Porto TMY, annual DHI rises by about 38% and a PV-only
  system's DC yield by about 8%.
- Named load-profile keys; demandlib H0 and dated E-REDES profiles follow
  the study year's day classes.
- Sweep, orientation and Pareto plots, and plot helpers return their figures.
- The documentation gains an example gallery of case reports built from
  stored results, with how-to guides; it replaces the recipes page.
- Result format `"1"`: money keys drop the currency, `import_kwh` and
  `export_kwh` become `grid_import_kwh` and `grid_export_kwh`, and breakeven
  columns become payback columns. `result_schema_version` changes only when
  a field is renamed or removed. The ledger schema goes from 1.1 to 3.0.

Several changes break existing scripts and configs, with no deprecation
period: renamed result and config keys have no aliases, and the numeric
load-profile keys, the steady-state optimizer scoring basis and many unused
functions, plots and tools are removed. Read **Changed** and **Removed**,
and "Migrating from BREOS 0.6.2" on the Interpreting results page, before
upgrading. Fixes that change results say so in their entries.

Known limits: `daily_persistence` is experimental, App only, and Monte Carlo
and optimization refuse it. The PVWatts v8 band of the PV validation suite
was not checked for 0.7.0: the committed reference snapshot has no trusted
PVWatts result, because every fetch failed, so its test skips at all seven
sites. The PVGIS band and the baseline regression run as before.

### Added
- Documentation gains an example gallery of case reports (first home, battery
  value, sites, east-west roofs, replacement timing, tariffs, dispatch, price
  scenarios, Monte Carlo, NSGA-II) built from stored results, plus how-to
  guides; they replace the recipes page. `tools/regenerate_gallery_results.py`
  reruns the cases, and the `docs` extra now includes matplotlib and sphinx-gallery.
- `App.timeseries()` returns a copy of the first simulated year step by step
  (or a `[period]` window's steps), with the energy-balance ledger columns.
- Cached TMY weather files in `weather/` may be gzip-compressed
  (`<location>_tmy_<years>_<source>.csv.gz`).
- Optional `[terminal_value] basis = "battery_health_fraction"` reports an
  estimated battery residual value: the final installed pack's capacity
  health above its physical replacement threshold, as a linear fraction
  ([#346](https://github.com/Str4vinci/breos/issues/346)). It values that
  fraction of the resolved full replacement-pack price at the end of the horizon, using
  replacement inflation, learning and discounting. Results gain
  `terminal_health_credit`, `terminal_health_credit_npv` and
  `npv_savings_terminal_adjusted`, plus valuation provenance. App and Monte
  Carlo calculate it per run; `App.revalue` recomputes it from retained
  final health. The default `basis = "none"` leaves the new scalars null.
  Enabled PV-only runs report zero; partial `[period]` runs keep them null.
  This is not resale value, and capacity health omits resistance-related
  limits. Every replacement outlay remains; unadjusted NPV, cashflows,
  paybacks, LCOE, emissions, dispatch and aging are unchanged. Projected
  optimization accepts but ignores the table and ranks on unadjusted NPV.
- `[smart_charging] overlap_policy = "hold_target"` permits overlapping
  `charge_periods` and `discharge_periods` in `fixed_target`
  ([#347](https://github.com/Str4vinci/breos/issues/347)). On overlapping
  steps the grid target is also the discharge floor, moving with temperature
  and health: above it the battery may discharge down to it; below it the
  grid may charge up to it. A step never charges and discharges together,
  and PV may charge above the target. App, Monte Carlo and projected
  optimization accept it on both backends. `disabled` and `discharge_only`
  refuse it because they have no grid target; `daily_persistence` refuses it
  because its planner replaces targets while keeping reserves fixed. The
  default `"reject"` still requires disjoint periods and preserves every
  existing dispatch value bit for bit. Results record
  `overlap_policy` in `provenance.smart_charging`; the ledger is unchanged.
- A `[reference_tariff]` table prices the household without the system on
  its own tariff, independent of the system's `[tariff]` or flat prices
  ([#339](https://github.com/Str4vinci/breos/issues/339)). It takes import
  prices on a bundled or custom schedule, including per-season prices on a
  calendar-month custom schedule, or one flat price
  (`import_prices = { all = <price> }`) without a schedule, a
  required `fixed_charge_per_day` (an explicit 0 is valid;
  [#345](https://github.com/Str4vinci/breos/issues/345)) and an optional
  `import_price_escalation`, which escalates the reference energy and fixed
  charge and defaults to the system's import escalation; an explicit 0 is
  kept. It has no export prices. The no-system cost of each year is then the
  whole household load at the reference prices plus the reference fixed
  charge. The reference must be in the result's currency and passes the
  system tariff's timezone and resolution checks. It never changes the
  dispatch or the costs with the system. App, Monte Carlo (each trajectory on
  its own sampled load) and projected optimization (its NPV objective) accept
  it. `App.revalue` re-prices a reference that is added, changed or removed
  without simulating again, also under `daily_persistence`. Sweeps accept
  dotted keys such as `reference_tariff.import_prices.all` or
  `reference_tariff.import_prices.q1.peak`. Results gain
  the no-system cost components with or without a reference
  (`no_system_fixed_charge_year1_prices`, the `financial` rows'
  `no_system_cost_import` and `no_system_cost_fixed_charge`, and the
  `Cost_No_Sys_Import` and `Cost_No_Sys_Fixed_Charge` projection columns),
  `reference_tariff` in `resolved_config`, and `provenance.reference_tariff`
  when one is configured. Without a reference every existing value is
  unchanged.
- `[tariff.custom_schedule]` takes calendar-month `seasons`, such as
  quarters, for tariffs whose windows or prices change by month rather than
  by DST ([#337](https://github.com/Str4vinci/breos/issues/337)).
  `seasons = { q1 = [1, 2, 3], ... }` must hold every month exactly once;
  each rule's `season` then selects a season name or `all`, and a schedule
  with month seasons refuses `standard` and `dst`. `import_prices` and
  `export_prices` are given per period, as before, or per season and
  period, where each season prices exactly the periods its rules use, or
  gives `all`. A step's season is the month of its civil date in the
  location's timezone; day types, holidays, effective dates and the
  replayed start-year calendar are unchanged. Month seasons work in App,
  Monte Carlo, projected optimization and `App.revalue`, which re-prices by
  season and period; `breos sweep` takes keys such as
  `tariff.import_prices.q1.high`. The partition joins the schedule hash
  only for a schedule with month seasons, so every bundled and existing
  custom schedule keeps its labels and hashes, and no result changes.
  `breos.tariffs.MonthSeasons` holds the partition. BREOS still bundles no
  German schedule; `configs/examples/quarterly-tariff-berlin.toml` shows a
  §14a Module 3-style quarterly tariff with illustrative windows and
  prices. Results record `seasons` in the resolved config and in
  `provenance.tariff`, where the price lists may now be given by season.
- `[smart_charging] mode = "discharge_only"` discharges the battery only in
  the listed `discharge_periods` and never charges it from the grid
  ([#338](https://github.com/Str4vinci/breos/issues/338)). It expresses a
  peak-only or selected-period discharge policy directly, where a
  `fixed_target` table with a zero target and unused grid-charging settings
  was needed before. The mode takes `discharge_periods` alone and refuses
  `charge_periods`, `target_usable_fraction`, `grid_charge_efficiency`,
  `grid_import_limit_w` and the planner settings. PV may still charge the
  battery in every period. It runs on the same dispatch instructions and
  civil-day controller as `fixed_target`, in App, Monte Carlo and projected
  optimization, on both execution backends; `App.revalue` re-prices it.
  Listing every period gives the greedy result bit for bit, and the
  default greedy dispatch is unchanged. ADR 0002 A8 is unchanged.
  Results record the mode in `provenance.smart_charging`, with an
  empty `charge_periods` and the grid-charge settings as None.
- `battery_allow_terminal_replacement` (App and Monte Carlo), the
  optimizer's `[battery] allow_terminal_replacement` and
  `BatteryConfig.allow_terminal_replacement` can skip buying a battery that
  would serve no step of the horizon
  ([#304](https://github.com/Str4vinci/breos/issues/304)). A pack that
  reaches end of life in the horizon's final degradation period was replaced
  and priced although it delivers no service. With `false`, only that
  replacement is skipped. The final period is the one that ends on the last
  simulated step: the last whole day, or a trailing partial day, or the whole
  span when it is shorter than a day. A whole day followed by a partial day
  is not final and keeps its replacement, because the new pack serves the
  remaining steps; this is how the "last whole day" of the original proposal
  reads with partial-period aging. The final period is still dispatched,
  aged, recorded and finalized, and the result reports the old pack's state.
  Earlier periods replace as usual, including the close of each earlier
  project year, whose pack the next year inherits, and Monte Carlo applies
  the key to the final year of each trajectory. Smart-charging decisions do
  not change. The default `true` changes no result; only an opted-out
  horizon whose final period reaches end of life changes its final battery
  state, replacement count and replacement costs. Results record
  the value in `provenance.resolved_config` and, for a projected design and
  an optimizer search, in `battery_replacement_treatment`.
- `tools/convert_eredes_profiles.py` converts the E-REDES consumption-profile
  publication (`Perfil_Consumo_Injecao_E-REDES_<year>.csv`) to the
  `EREDES_<year>_BTN_1000kwh_15min.csv` and
  `EREDES_<year>_BTN_1000kwh_hourly.csv` files that `eredes_btn_a`,
  `eredes_btn_b` and `eredes_btn_c` read
  ([#303](https://github.com/Str4vinci/breos/issues/303)). It reads the
  Latin-1 file with its four header rows, finds the BTN A/B/C columns by their
  labels and drops blank rows. It refuses a file whose dates do not cover one
  complete calendar year, whose weekday does not match its date, whose values
  are not finite and non-negative, or whose quarter-hours have a gap or a
  repeat. The publication stamps each quarter-hour at its end in Portuguese
  legal time; the converter writes interval starts on the civil clock, 96 per
  date. `24:00` is the next midnight, and each end moves back 15 minutes. The
  repeated fall-back hour keeps its standard-time occurrence, and the skipped
  spring-forward hour is interpolated. These two rules are BREOS's own, not an
  E-REDES method: the shape of the first, summer-time fall-back occurrence is
  discarded, and the interpolated hour stays in the load when day-class
  alignment moves its date into a study year where that hour exists. For the
  2026 publication they changed each BTN profile's annual energy by less than
  5 Wh in 1,000 kWh; the load is scaled to `annual_consumption_kwh` exactly.
  kWh become Wh, and each hourly value is the sum of its four quarter-hours,
  so both files have the same phase. The output year comes from the dates, not
  the filename. The converter makes no network access, and BREOS still bundles
  no E-REDES data.
- Experimental App smart charging with `mode = "daily_persistence"` chooses
  a grid-charge target each local day from the last complete day's PV DC,
  load and input temperature and the known tariff. It starts without grid
  charging until a complete local day has been observed, carries observations
  and physical battery state across project years, and prices forecast-terminal
  energy shortfalls instead of treating depletion as free. The planner horizon
  and target/state grids are configurable; Monte Carlo and optimization refuse
  the mode. `App.revalue` simulates again when import or export prices change.
  Results record the experimental policy, effective settings,
  executed instruction hash and initial/final stored energy by origin in
  `provenance.smart_charging`; results of existing modes are unchanged.
- `[tariff.custom_schedule]` lets App, Monte Carlo and projected optimization
  use a strict inline schedule definition. It accepts the same periods, rules,
  effective dates and explicit year-keyed holidays as the tariff schedule
  parser, and records the definition in `provenance.resolved_config` so the
  run can be reproduced.
- `breos.tariffs.ScheduleDefinition` holds a complete tariff schedule: its
  `TariffSchedule` metadata, `ScheduleRule` intervals per day type and
  season, and an optional `HolidayCalendar`. It is frozen and pickles.
  `parse_schedule_definition` builds one from the mapping form the bundled
  `tariffs.json` uses, and the catalogue now goes through it;
  `get_schedule_definition` returns a bundled one. `classify_tariff_periods`,
  `resolve_named_tariff`, `schedule_resolution_minutes` and `TariffSpec`
  take a bundled identifier or a definition. The resolution a schedule needs
  now follows from its interval boundaries and the changes of its zone's UTC
  offset in the simulated years (`schedule_resolution_minutes(schedule,
  years)`), and `tariffs.json` no longer declares it; every bundled schedule
  derives the value it declared. Classification checks that every step, not
  only the first, starts on the local step grid. Every bundled schedule
  gives the same period labels and schedule hashes as before, and no result
  changes. `[tariff.custom_schedule]` builds one from a config.
- `breos.montecarlo.build_year_cache(config, settings)` prepares a Monte
  Carlo study's per-year weather, PV production and battery temperature
  once, and `run_montecarlo(..., year_cache=cache)` reuses them across a
  sweep over designs ([#165](https://github.com/Str4vinci/breos/issues/165)).
  The weather layer is keyed on the weather file's absolute path, its
  SHA-256 and that of its metadata sidecar, the year window, `target_year`,
  resolution, coordinates, `irradiance_resampling` and the
  solar-position method; a study with other weather inputs raises
  `ValueError`. The PV layer is keyed on the resolved config without
  `YEAR_CACHE_INDEPENDENT_KEYS` (the App sweep's `INPUT_INDEPENDENT_KEYS`,
  the demand keys and `[montecarlo]`) and on the contents of a
  `battery_temperature` CSV, so a change to any other key, such as
  `n_modules` or `battery_temperature`, rebuilds it from the cached
  weather. Results match a study run without the cache bit for bit. On a
  15-minute, 10-year file with 8 runs of 20 years on the Numba backend, a
  battery-size design went from 3.5 s to 0.7 s and a module-count design
  from 3.7 s to 2.1 s.
- A `[period]` table simulates a window shorter than a year in `App`
  ([#242](https://github.com/Str4vinci/breos/issues/242)), for example
  `{"start": "2025-06-01", "end": "2025-06-08"}`. `start` and `end` are
  civil dates in the location's timezone, in the year of `start_date`; the
  window runs from local midnight of `start` to local midnight of `end`, so
  `end` is exclusive and may be 1 January of the next year. The full-year
  load is built and scaled to `annual_consumption_kwh` as before, then
  weather, PV, load and battery temperature are cut to the window, which
  runs once from the battery's initial state; `projection_years` is not
  used, and setting it alongside `[period]` gives a warning. The weather
  must cover the window; missing leading or trailing rows raise, so UTC-year
  weather cannot serve a window at a civil year edge away from UTC, and
  weather stamped at half past the hour cannot place a window. Energy
  results, the year-1-price money, the year-1 CO2 and the PV loss waterfall
  cover the window, and the fixed charge is billed on its civil days, so a
  window over a DST change bills whole days. The lifetime economics
  (`npv_savings`, `payback_year`, `lcoe_per_kwh`, `financial`, the
  replacement costs and the lifetime CO2) are `None`, and a new `period`
  block, also in `provenance.period`, records the window,
  `projection_years_used = 1` and why. `breos validate-config` lists the
  window only when it is set. The one `yearly` row carries `period_start` and `period_end`, and `monthly` groups the window by
  civil month. A PV-only window equals the same steps of a full-year run
  exactly. `App.revalue` re-prices a window; `breos sweep` can vary
  `period.start` and `period.end`; Monte Carlo and the optimizer reject
  `period`. Runs without `period` are unchanged.
- `inverter_ac_rating_kw` sets the inverter AC rating in kW, instead of
  `inverter_loading_ratio` ([#181](https://github.com/Str4vinci/breos/issues/181));
  setting both in one config raises. `--inverter-ac-rating-kw` sets it from
  the CLI, and a flag or a `breos sweep` value for one of the two replaces
  the other from the config file, as any flag replaces the file's value.
  `ResolvedAppConfig.inverter_ac_capacity_w` is resolved once, from either
  key, and the dispatch, CAPEX and the reports read it: `calculate_costs`
  gains `inverter_ac_capacity_w`, the rating to price, instead of re-deriving
  it from the ratio. With the rating set, `resolved_config` reports
  `inverter_loading_ratio` as unset. CAPEX now divides the
  rating in W by 1000 where it divided the kWp by the ratio, so
  `inverter_cost` can differ in the last bit: over 480 module, count, ratio
  and battery combinations it did in 86, `total_initial_cost` in 2 (by at
  most 1.3e-16 of its value), and no value changed at two decimals. The
  optimizer keeps `costs.dc_ac_ratio`, since each candidate's rating follows
  its module count.
- The optimization config is checked and defaulted once, by
  `breos.optimization_config.resolve_optimization_config`
  ([#181](https://github.com/Str4vinci/breos/issues/181),
  [#162](https://github.com/Str4vinci/breos/issues/162)).
  `optimize_system_multi_objective`, `SolarDesignProblem` and
  `evaluate_projected_design` resolve their config before any candidate is
  scored. Every table takes a fixed set of keys, and an unknown key raises
  instead of being ignored. The resolved config carries every default the
  search reads: `constraints.budget` 10,000, `max_area_m2` 20,
  `max_modules` 60, `max_battery_kwh` 30, the tilt floor, now the key
  `constraints.min_tilt_deg` (10°), the horizon, PV degradation, the
  location's timezone and the financial rates. The early-stop tuning keeps
  its documented defaults. The settings the App shares (the tariff,
  smart-charging, cost and indoor-model tables, the projection horizon, PV
  degradation, inverter efficiency and the default module) default as the
  App's do. The search records its resolved `constraints` and
  `run_settings` in `details["provenance"]`. `optimize_system_multi_objective`
  now reads `pop_size`, `n_gen`, `n_offsprings` and `seed` from
  `[optimization]` when they are not passed; an argument that disagrees with
  its key raises. `[emissions]` now reaches the search, so every Pareto row
  of a search with emissions carries `Projected_CO2_*`.

  Numbers change in one case: a config whose `[optimization]` sets
  `pop_size`, `n_gen`, `n_offsprings` or `seed`, run without passing them.
  Those keys used to be ignored, so the search ran at 40, 100, pymoo's
  default and seed 1; it now runs at the configured values. The example
  config, called as the optimization guide now shows, runs 40 generations
  with 20 offspring instead of 100 generations with pymoo's default. Any
  other config the optimizer still accepts gives the same numbers, bit for
  bit.
- `App.revalue(changes)` values a finished run at other prices
  ([#183](https://github.com/Str4vinci/breos/issues/183)). It accepts the
  economics keys only (`costs`, `cost_preset`, `tariff`, `discount_rate`,
  `inflation_rate` and the escalators; `breos.app.REVALUATION_KEYS`) and
  raises `ValueError` for any other key. A nested table changes only the
  keys it sets, `None` removes a key, and a tariff price list replaces the
  old one whole. When the prices cannot change the
  dispatch it re-prices the stored run: flat prices, a tariff removed, or new
  prices on the same schedule with unchanged smart-charging instructions.
  Otherwise it simulates again. `provenance.revaluation` records
  `method` (`"repriced"` or `"resimulated"`) and `changed_keys`. A flat
  revaluation gives the same floats as a new run; a re-priced tariff sums
  each year's energy by tariff period, which projections on a tariff now
  record (`ProjectionRun.period_energy`), and agrees with a new run to
  rounding. The App and its `result()` are unchanged.
- `cost_analysis_projection` is split into public stages:
  `price_year_rows` and the new `value_year_rows` (energy to component
  cashflows), `discount_cashflows` (cumulative and discounted cashflows,
  payback, NPV and LCOE), `add_co2_projection` and `write_cost_projection`.
  Cost projections, and Monte Carlo
  trajectories with them, gain `CO2_Avoided_Export_kg`,
  `CO2_Avoided_Export_Cumulative_kg` and
  `attrs["lifetime_co2_avoided_export_kg"]`.
- Grid charging and dispatch instructions in the battery step
  ([#178](https://github.com/Str4vinci/breos/issues/178), ADR 0002 A6–A8).
  `simulate_energy_balance` and `simulate_energy_balance_summary` accept
  `dispatch_instructions`, a `breos.dispatch_instructions.DispatchInstructions`
  of per-step arrays:
  - whether the battery may discharge;
  - the usable fraction it keeps before discharging;
  - a grid-charge target as a usable fraction, or NaN for none;
  - the grid-charge AC-to-DC efficiency and a site import limit.

  A fraction applies to each step's capacity window, so the energy it names
  moves with temperature and SOH. Grid charging runs after PV allocation in
  the same step. Its DC input passes through the cell charge efficiency and
  is booked as `Battery_Charge_Input`, so cell losses, self-heating and both
  aging engines see it. PV keeps priority on the charge-power, stored-power,
  inverter-rating and site-import limits the two share. A step that exports
  PV or discharges does not grid-charge. New results columns:
  `Grid_AC_To_Battery` (part of `Import_From_Grid`), `Grid_DC_To_Battery`,
  `Grid_Charge_Conversion_Loss` and `Grid_Origin_Battery_Charge_Stored`. Year
  rows gain `Grid_AC_To_Battery_kWh` and `Grid_Charge_Conversion_Loss_kWh`.
  Both backends run the same step and match bit for bit under instructions.
  Without instructions, results are unchanged on both backends. No App or
  CLI setting takes the instructions directly; `[smart_charging]` builds them. A year's dispatch is
  about 8–12% slower on the Python backend and about 3% slower on Numba.
- Added the external validation page to the documentation. It collects the
  measured-data checks against NIST Gaithersburg, the DKA Solar Centre, IEA PVPS
  Task 13, the UCY PHAETHON test-bed, and a Reunion Island microgrid, with the
  measurement boundary each dataset supports. It replaces
  `validation/external/README.md`.
- `resample_to_15min` accepts `altitude` for the clear-sky model. When it is
  omitted, pvlib still looks the elevation up from the coordinates, as before.
- The package ships a `py.typed` marker, so mypy, pyright and IDEs now use
  BREOS's own annotations when checking code that calls it, instead of
  treating the package as untyped. Downstream type checks may report new
  errors where calls did not match the annotated signatures.
- A baseline mypy configuration in `pyproject.toml`; `uv run mypy breos` passes
  with the `dev` extra, which now includes mypy and pandas-stubs
  ([#185](https://github.com/Str4vinci/breos/issues/185)). Six modules are
  still excluded from error reporting until their annotations are fixed.
- `breos.io.repair_series`, an explicit repair step for measured load and PV
  power series, run before a simulation
  ([#194](https://github.com/Str4vinci/breos/issues/194)). The simulation
  still rejects gaps, non-finite values, and negative load (#151); this is the
  opt-in way to clean such data with a record. Negative readings within a
  repair tolerance are clipped to zero: by default down to −10 W
  (`negative_clip_w=10.0`), in stretches lasting at most one hour of interval
  duration (`max_negative_run="1h"`). The tolerance is not evidence that the
  readings are noise. More negative or longer stretches raise, since for load
  they usually mean a net-meter reading; the caller investigates the data or
  raises the limits explicitly. Gaps (missing timestamps, NaN, ±inf) raise by
  default; `gap_fill="nearby_days"` fills each step with the mean of the same
  time of day on up to two nearest valid days, preferring the same day type
  for load, and raises if none is in reach. `window_days=7` bounds that donor
  search either side of each step, not the gap length: a gap of up to 14 days
  with valid data on both sides is filled, its middle from a single day.
  Duplicate timestamps and an irregular index raise. It returns the repaired
  series and an `InputRepairReport` listing every repaired run, its method,
  the values written, and the energy added, with a strict-JSON `to_dict()`.
  Pass the reports as `App(config, input_repairs=[report])` to record them
  under `provenance.input_repairs`. Runs without them are unchanged and have
  no such key. There is no config key or CLI option for repair yet.
- The `weather_source` App config key, also `--weather-source` on the CLI,
  picks one cached TMY file when `weather/` holds several for a location
  preset. It names the filename's source part, as in
  `porto_tmy_2005_2023_pvgis-sarah3.csv`. The default, `None`, uses the only
  matching file as before. App rejects a malformed value, or one set with a
  coordinate-dict location, at construction. A source with no matching file
  raises instead of fetching PVGIS weather. The file used is recorded under
  `provenance.weather`, as before.
- A test that pins the timezone of the App result index for each weather
  source ([#180](https://github.com/Str4vinci/breos/issues/180)). The index
  takes the weather's clock, not the configured timezone: a PVGIS fetch runs
  on the fixed offset of 1 January all year (`Etc/GMT-1` for Berlin,
  `Etc/GMT-11` for Melbourne); a cached weather CSV keeps a single fixed
  offset written in its stamps and is read as UTC otherwise; Monte Carlo
  weather is UTC. No behaviour changes.

- **Load-profile registry** ([#182](https://github.com/Str4vinci/breos/issues/182)).
  `breos.load_profiles.PROFILES` holds one `ProfileSpec` per profile family:
  its filename patterns per resolution, the accepted columns and their units,
  and whether it is bundled. `resolve_profile_key()` makes a key canonical,
  and `resolve_profile_file()` finds the CSV. App config validation,
  `load_profile` and the CLI all go through them. The canonical keys are
  `demandlib_h0` (bundled, the default), `eredes_btn_a`, `eredes_btn_b`,
  `eredes_btn_c`, `bdew_h0`, `ree_2.0td` and `custom`; keys are
  case-insensitive.
  - External files are found by pattern in `rlp_directory`, with the year as
    `*` (`EREDES_*_BTN_1000kwh_15min.csv`, `bdew_h0_*_15min.csv`,
    `REE_*_2.0TD_1000kwh_hourly.csv`, ...), so one key covers every vintage.
    The pattern must match exactly one file: when several match, the error
    lists them instead of picking one. The new `load_profile_file` key (CLI
    `--load-profile-file`) names the file explicitly; a relative path is
    taken inside `rlp_directory`.
  - `load_profile = "custom"` reads any CSV named by `load_profile_file`, with
    `load_profile_unit` (`W` or `kW` mean power, `Wh` or `kWh` energy per row)
    and, when the file has several value columns, `load_profile_column`. Its
    resolution comes from its row count. The column and unit keys are
    rejected for the other profiles, which fix their own.
  - `result()["provenance"]["load_profile"]` records the canonical key, the
    file read (packaged filename or absolute path), its SHA-256, its native
    resolution, and the column and unit read. Monte Carlo provenance has the
    same block. `breos validate-config` prints the file it resolved, or says
    it is not there yet.
- Year rows carry money at year-1 prices (ADR 0003 E7): `Import_Cost`,
  `Export_Revenue`, `Fixed_Charge` and `Baseline_Import_Cost` (the load bought
  without a system), added by `breos.economics.price_year_rows`, plus the
  simulated duration, `Simulated_Hours`. `cost_analysis_projection`
  escalates, times and discounts these columns, and keeps any a caller
  supplies, which is how TOU valuation fills them. The flat case
  multiplies in the same order as before, so every App golden number is the
  same float. The App result's `financial` rows gain each year's component
  cashflows, escalated and not discounted: `cost_import`, `revenue_export`,
  `cost_operation`, `cost_fixed_charge`, `cost_replacement` and
  `replacement_time_years`.
- `App.result()` reports the year-1 money components as top-level keys, at
  year-1 prices (before escalation and discounting):
  `grid_import_cost_year1_prices`, `grid_export_revenue_year1_prices`,
  `fixed_charge_year1_prices` and `no_system_import_cost_year1_prices` (the
  no-system household's import cost; its year-1 bill adds the same fixed
  charge). Flat and tariff runs report all four. With smart charging,
  `grid_charge_cost_year1_prices` is the part of the grid import cost bought
  to charge the battery; it is already included in
  `grid_import_cost_year1_prices`. The `breos sweep` CSV copies top-level
  scalars, so it now carries these columns
  ([#181](https://github.com/Str4vinci/breos/issues/181),
  [#183](https://github.com/Str4vinci/breos/issues/183)). No reported
  number changes.
- **Tariff domain**, `breos.tariffs` (ADR 0002). A `TariffSchedule` assigns
  instants to named periods in local civil time and records its regulatory
  source; `TariffPrices` holds per-kWh import and export prices per period and
  a daily fixed charge in one currency (EUR in 0.7.0); a `ResolvedTariff`
  aligns both to a simulation index, with period labels and codes, price
  arrays, the civil-day boundaries (`day_starts`: 23-, 24- and 25-hour days),
  and separate schedule and price hashes. Periods are classified in the
  timezone passed in, never the index's own (A1), and a schedule is not moved
  to another zone. Nine schedules are bundled, checked against their primary
  sources: the Portuguese mainland BTN daily and weekly bi- and tri-hourly
  cycles of 2026 (Diretiva ERSE n.º 1/2026) and of the 2027 reform (Diretiva
  ERSE n.º 3/2026, de 19 de agosto), and the Spanish 2.0TD access tariff (CNMC
  Circular 3/2020) with its 2026 national holidays. A schedule whose
  boundaries hourly input cannot represent is rejected at that resolution
  (A3). The `[tariff]` table below is built on it.
- **Time-of-use valuation** through a `[tariff]` App table (ADR 0002): a
  bundled `schedule`, a `currency` (EUR), per-period `import_prices` and
  `export_prices` (or an `all` price), an optional `fixed_charge_per_day`,
  `boundary_policy = "strict"` and, for a 2027 schedule on an earlier year, a
  `study_date`. It is checked when App is built: unknown schedules,
  currencies and periods, unpriced periods, a schedule from another timezone,
  a resolution too coarse for the schedule's boundaries, and flat
  `costs.electricity_cost`, `electricity_sold_cost` or `daily_power_cost`
  set as well all raise. The tariff is resolved once on the simulated
  calendar and every project year replays it (A2). The shared projection
  loop prices each year as step energy times step price, from per-step
  frames (App) or weighted summary sums (Monte Carlo, through the new
  `weights` argument of `simulate_energy_balance_summary`), into the year
  rows' `Import_Cost`, `Export_Revenue`, `Baseline_Import_Cost` and
  `Fixed_Charge`. Dispatch does not change. `result()["provenance"]["tariff"]`
  and the Monte Carlo provenance record the schedule and its source, the
  prices, both hashes, the timezone and `calendar_policy =
  "replay_start_year"`. Fixed-design evaluation and multi-objective
  optimization apply the table through the same projection loop, with App's
  checks before PV calculation or worker startup, and record its provenance;
  tariff prices pickle for worker processes. Flat-price runs are unchanged;
  their `resolved_config` gains `tariff: null`.
  New example: `configs/examples/time-of-use-portugal.toml`.
- **The `[smart_charging]` table: fixed-target grid charging** (ADR 0002,
  [#178](https://github.com/Str4vinci/breos/issues/178)). `mode = "fixed_target"` takes a
  `target_usable_fraction` of the usable SOC window, `charge_periods` and
  `discharge_periods` named from the tariff's schedule, a
  `grid_charge_efficiency` with no default (A6) and an optional
  `grid_import_limit_w`. It is checked when App is built: a missing
  `[tariff]` or battery, an unknown key or period, charge and discharge
  periods that overlap (A8) and out-of-range values all raise, naming the
  dotted key. The fixed-target controller, `breos.smart_charging`, turns the
  table and the resolved tariff into `DispatchInstructions`: in a charge
  period the grid may charge toward the target, in a discharge period the
  battery may discharge, and in neither it does neither. App, Monte Carlo and
  both optimizer entry points resolve the instructions once and apply them in
  every project year. `mode = "disabled"` runs with the same results as
  omitting the table. Results gain a `smart_charging` block: per year, the
  grid-charge energy, its conversion loss, its cost at year-1 prices, and
  battery delivery split by origin, plus the stored energy by origin at the
  start and end of the project. `provenance.smart_charging` (App, Monte Carlo,
  optimizer) records the parameters, the instruction hash, the schedule hash
  and the terminal convention, `physical_carry`. Tariff year rows gain
  `Grid_Charge_Cost`, the part of `Import_Cost` that charged the battery.
  Year rows gain `Grid_Origin_Battery_AC_Load_kWh`. Results'
  `resolved_config` gains `smart_charging: null`. New example:
  `configs/examples/smart-charging-portugal.toml`. On an example 5 kWh
  hourly system under the bi-hourly tariff (0.28/0.11 €/kWh, 25 years), a
  50% off-peak target raises NPV savings from 1,906 € to 2,346 € and imports
  from 1,431 to 1,823 kWh in year 1; 387 kWh of that is grid charge.
- **Separate escalators** (ADR 0003 E2): `import_price_escalation` (import
  energy and the fixed charge), `om_escalation` (O&M) and
  `replacement_cost_learning`, as App config keys and CLI flags, as
  `cost_analysis_projection` arguments and in the optimizer's `financials`
  table. The two escalators inherit `inflation_rate` when unset, which becomes
  general inflation, and learning defaults to 0, so a run that sets none of
  them prices exactly as before: the App golden baseline is bit-identical. A
  replacement at `t` years costs `C0 × (1 + inflation_rate)^t × (1 −
  learning)^t`. `result()["provenance"]["economics"]`, the Monte Carlo
  provenance and the optimizer's provenance record the rates used and the
  implied real discount rate (E1).
  The optimizer checks its `financials` rates before the search starts: a
  rate at or below −1, or a learning rate outside [0, 1), raises. `breos sweep` treats the
  three keys as input-independent, so sweeping them reuses the prepared
  inputs. The docs state the timing conventions (E3).
- **Plots of sweep and optimizer output**
  ([#186](https://github.com/Str4vinci/breos/issues/186)), in
  `breos.plotting`. They read the CSV
  `breos sweep` writes, or its DataFrame, and take a swept key as in the
  config (`n_modules`) or as its column (`param_n_modules`); both name the
  swept `param_` column, not the result column of the same name. A misspelt
  key or metric raises `ValueError` and lists the table's columns:
  - `plot_sweep_heatmap(sweep, metric, results_directory, x=None, y=None,
    diff=None, labels=None, ..., currency=None, filename=None)` draws one
    result column of a two-parameter sweep. With `diff=`, a second sweep over
    the same grid, it draws the difference, for example the same sizing grid
    at two locations; a difference of a percentage is labelled in percentage
    points. A difference, and a metric with a negative value such as a loss
    in `npv_savings`, use a diverging colour scale centred on zero, unless
    `vmin` or `vmax` is given. `labels` without `diff` raises `ValueError`.
  - `plot_orientation_landscape(sweep, metric, results_directory, tilt="tilt",
    azimuth="azimuth", maximize=True, ..., currency=None, ...)` maps a tilt ×
    azimuth sweep, marks the best orientation and draws the east-west profile
    at the best tilt. Azimuth ticks carry compass points, negative
    (southern-hemisphere) azimuths included. A sweep of tilt alone, such as
    an east-west roof, gets the tilt profile.
  - `plot_pareto_front(designs, results_directory, x="Grid_Independence_%",
    y="NPV", maximize=(True, True), color_by=None, currency=None, ...)` draws
    two objectives of the `OptimizationResult` of
    `optimize_system_multi_objective`, its `details["pareto"]` frame, or any
    table of designs, and marks the designs that no other one beats in both.

  A sweep CSV does not record its currency: `currency=` names it for the
  money labels. Without it, and without `attrs["currency"]` on a DataFrame,
  the labels name no currency ("NPV savings") rather than assume EUR.
- Two validation oracles for smart charging, under `tools/oracles/`. They
  are tools, not public API, and no result changes. Each replays its
  schedule through the production App run with `tools/oracles/replay.py`,
  prices it with the tariff, and compares it with App's own dispatch of the
  same configuration. Each has a command line
  (`python tools/oracles/<name>.py --config <file> --output <json> --csv <csv>`)
  that writes a JSON summary and a CSV, both tagged with a schema.
  - `tools/oracles/daily_target_dp.py` plans the first project year one
    grid-charge target per civil day, with perfect foresight, with the
    private daily-target dynamic program. It needs a fixed-target
    `[smart_charging]` table, whose layout it keeps. It reports the plan,
    the flows the plan expects at its fixed health against what production
    delivers, and the replayed cost next to the fixed-target run
    (schema `breos_daily_target_dp_oracle_v1`).
  - `tools/oracles/lp_bound.py` bounds the first project year's import cost
    less export revenue from below with a perfect-foresight linear program,
    solved with HiGHS through `scipy.optimize.linprog`. The program contains
    every flow the production dispatch can deliver under any instructions,
    as long as the battery's health stays at or above the program's floor
    health, no battery is replaced in the year, and grid charge passes
    through the program's converter: the `[smart_charging]` grid-charge
    efficiency and site limit, or no grid charge without that table. The
    bound holds for any such dispatch. It keeps the prices, the efficiencies, the power limits,
    the inverter rating and the temperature-dependent ceiling. It relaxes
    the rest: opening health for the ceiling and the efficiencies, a concave
    bound on the inverter's part-load curve, standby loss charged in part,
    the dispatch order, and a free end state. The module docstring lists
    each relaxation. `--floor-soh auto`, the default, solves once, replays
    App's dispatch and the program's own schedule, and solves again with
    the floor at the lowest health those replays reached. Each reported run
    is then checked: it counts as covered only if its ledger is a feasible
    point of the program that costs no more than the run did.
    `bound_is_strict` in the report, and a warning, say when a reported run
    is not covered, for example after a first-year replacement or a grid
    charge the program does not allow. The optimum at the opening health is reported
    only as `fixed_health_estimate`, which is not a bound. `--floor-soh`
    also takes `opening` or a fraction (schema `breos_lp_bound_v1`).
- `tools/benchmark_optimization.py` times the public
  `optimize_system_multi_objective` on the Python and Numba backends. It is
  a tool, not public API, and no result changes. The study is a
  three-year, fixed-target time-of-use search on the PT 2026 daily
  two-period tariff, hourly and at 15 minutes. Its weather is the local
  Porto TMY, read through `load_weather`, and its load is the bundled
  demandlib H0 profile. `--weather-file` takes one complete year of other
  weather. A weather metadata sidecar that does not match its file, or has
  another schema version, stops the run, since its timing fields reach the
  resampler and the PV model. Every case's inputs are checked before the
  first run. Before any timing, both backends must give the same Pareto
  designs, pymoo optimum, objectives, diagnostics and evaluation and
  generation counts at the same seed. A fixed 8-module, 5 kWh design must also give the same
  `evaluate_projected_design` tables and the same `App` step ledgers and
  degradation state on both, and that design must charge from the grid and
  replace its battery. Each measurement runs in a fresh process: a cold run
  per backend, with an empty `NUMBA_CACHE_DIR` for Numba, and at least
  three warm runs (`--warm-repeats`), each after an untimed warm-up at the
  study size. With one worker, a timed run whose counts differ from the
  parity run fails its case. `--smoke` allows fewer warm runs and marks the
  report. The report gives total time, the `SolarDesignProblem`
  construction time, the residual search and wrapper time, peak RSS (the
  child's own `VmHWM` on Linux, `ru_maxrss` elsewhere), and the speedup
  over the Python warm median. `--output` writes it as JSON (schema
  `breos_optimization_benchmark_v1`), also when a run fails part way.

### Changed
- `breos.plotting` writes numbers without comma thousands separators: four
  digits stay bare (5000) and longer numbers group by a space (12 345). This
  affects the break-even cost axis, the Monte Carlo percentile legend and the
  CO2 annotations. `weekly_graphs` starts the battery energy axis at zero.
- 15-minute runs on hourly weather no longer cut diffuse irradiance with a
  universal 1.5 clear-sky-ratio cap ([#354](https://github.com/Str4vinci/breos/issues/354)).
  **This changes 15-minute results from hourly weather.** On the saved PVGIS
  Porto TMY, annual DHI changes from 409.34 to 563.86 kWh/m² (hourly:
  561.11); a 10-module PV-only case changes from 8,020.72 to 8,684.95 kWh DC
  (hourly: 8,672.06). The 5 W/m² regulariser remains, with linear component
  interpolation at dawn/dusk where either source
  clear-sky component is at most 5 W/m². The shared `irradiance_resampling`
  policy defaults to `"auto"`: independent hourly component conservation
  for declared interval means, and `"clear_sky"` for instantaneous or
  undeclared input. Explicit `"clear_sky_energy_conserving"` requires
  interval-mean metadata. App, Monte Carlo and projected optimization
  share the policy (`simulation.irradiance_resampling` in the optimizer);
  a 15-minute optimization given hourly weather now resamples it as App
  does, where it used to raise on the hourly grid.
  No irradiance closure or DHI/GHI clipping is imposed. Results replace
  `preserve_irradiance_energy` in App weather provenance and in
  Monte Carlo `settings` and `runtime_weather.metadata` with
  `irradiance_resampling` and `irradiance_resampling_resolved`, and adds
  fallback/support counts and closure diagnostics to weather provenance and
  `simulation`, `weather` and `weather_by_year` records to optimizer
  provenance.
- `monthly[].import_kwh` and `yearly[].import_kwh` are renamed to
  `grid_import_kwh`, with paired `export_kwh` fields renamed to
  `grid_export_kwh`; values are unchanged. The optimizer's breakeven
  columns become payback columns; see the currency-neutral table below.
- **`plot_breakeven_comparison` reads App results**
  ([#186](https://github.com/Str4vinci/breos/issues/186)). It takes
  `App.result()` dicts, whose `financial` rows it reads, or cost projection
  frames: `plot_breakeven_comparison(projections, labels, results_directory,
  colors=None, currency=None, filename=...)`. To migrate, the first
  argument `cost_dfs` is now `projections`, `colors` moves after the
  directory and defaults to the colour cycle, and `results_dir` is now
  `results_directory`, as in the other plots. Each curve now starts at year 0
  with the investment, and the no-system baseline at 0, so the dotted payback
  line meets the curves where they cross; before, the curves began at year 1.
  Each payback line is labelled with its year. A baseline that every
  scenario shares is drawn once, in black, as "No system"; otherwise each
  group of scenarios that share one gets "No system (<labels>)". A
  projection read back from CSV records no currency: it takes the currency
  of the other projections, or `currency=`, or the axis shows no currency
  code. Labels or colours that do not match the projections, projections
  that record two currencies, a `currency=` that contradicts a recorded one,
  and a `[period]` result without `financial` rows raise `ValueError`. The
  payback line was already the shared `find_payback_year_interpolated` rule.
- **The TMY-versus-historical weather plots compute their own statistics**
  ([#186](https://github.com/Str4vinci/breos/issues/186)).
  `plot_weather_monthly_comparison(tmy, historical, results_directory,
  variable="ghi", tmy_label="TMY", filename=None)` and
  `plot_weather_annual_ghi_distribution(tmy, historical, results_directory,
  tmy_label="TMY", filename=...)` take a TMY weather frame and the historical
  weather a Monte Carlo study samples: its `weather_file` path, or the
  per-year frames of `preload_weather_by_year`. They read the same complete
  years as the study, and Open-Meteo column names. Before, they took monthly
  arrays and a statistics table that the caller had to build.
  `plot_weather_monthly_comparison` also draws `dni`, `dhi` and `temp_air`.
  To migrate `plot_weather_monthly_comparison`: `tmy_vals` and `stats` are
  replaced by `tmy` and `historical`; `ylabel` is gone, as the label comes
  from `variable`; `tmy_source` is now `tmy_label`, and the TMY legend entry
  is its text as given, not "TMY (<source>)"; `results_dir` is now
  `results_directory`; and `filename` is optional, defaulting to
  `weather_monthly_<variable>.png`. Its "Min year" and "Max year" legend
  entries are now "Monthly minimum" and "Monthly maximum": each month's
  lowest and highest value over the years, which can come from different
  years. To migrate `plot_weather_annual_ghi_distribution`:
  `annual_ghi_per_year`, `tmy_annual_ghi` and `hist_annual_ghi_mean` are
  replaced by `tmy` and `historical`, and `results_dir` is now
  `results_directory`. Missing weather values warn, and the monthly figures
  skip them; the annual distribution raises `ValueError` for a TMY or year
  without GHI for a whole month.
- `breos validate-config --json` and `breos run --dry-run` build their
  resolved-config summary from the config registry: each `AppConfigField`
  names its place (`summary = "section.key"`), so every App key is reported
  ([#181](https://github.com/Str4vinci/breos/issues/181)). Every field the
  summary reported before keeps its section, name and value; key order
  within a section now follows the registry. The summary gains the keys it
  left out: `pv.tracking`, `pv.axis_tilt`, `pv.axis_azimuth` (resolved from
  the latitude when unset), `pv.max_angle`, `pv.backtrack`,
  `pv.cross_axis_tilt`, `pv.dual_axis_max_tilt`, `pv.horizon_profile`,
  `pv.degradation_rate`, `load.load_profile_column`,
  `load.load_profile_unit`, `battery.calendar_model`,
  `battery.enable_resistance_fade`, `battery.temperature`,
  `battery.indoor_model`, `battery.smart_charging`, `economics.costs`,
  `economics.tariff`, and a new `simulation` section with `weather_source`
  and `execution_backend`. A TOML date in `[tariff]` is written as text.
- LCOE and lifetime CO2 are computed once per run, in the cost projection
  ([#183](https://github.com/Str4vinci/breos/issues/183)). App, Monte Carlo
  and the optimizer read `attrs["lcoe_per_kwh"]` instead of calling
  `calculate_lcoe_from_projection` again, which gave the same float. The App's
  CO2 fields read the projection's CO2 columns instead of looping
  `calculate_co2_savings` over the years. The projection counts
  self-consumption as production minus export, the loop used
  `Self_Consumption_kWh`, so the unrounded values differ by up to 4e-14 of
  their size. Over 69 configurations (flat, TOU and smart charging, three
  countries) no reported CO2 field changed at its two decimals.
- The economics prices battery replacements (ADR 0003 E4,
  [#183](https://github.com/Str4vinci/breos/issues/183)). The simulation
  reports each swap and its capacity; year rows carry `Replacements` and the
  new `Replaced_Capacity_kWh`. `price_year_rows` adds `Replacement_Cost` from
  `costs["replacement_cost_each"]`, which `calculate_costs` now returns and
  the new `breos.economics.replacement_event_cost` computes: the storage cost
  per kWh times the capacity, or the optimizer's `battery.replacement_cost`.
  App, Monte Carlo and the optimizer price replacements through this one
  function, so a replacement price, learning rate or revaluation no longer
  needs a re-simulation. Frames and year rows that already carry
  `Replacement_Cost`, as 0.6.2 rows do, keep the stored money. Every
  number App, Monte Carlo and the optimizer report is unchanged: the App
  golden baseline and the dispatch parity harness match bit for bit, and the
  t = 0 totals are still added year by year, so they do not depend on the
  Python version. Year tables keep `Replacement_Cost` right after
  `Replacements`; `Replaced_Capacity_kWh` follows it, so the columns after it
  move one place. The optimizer's year tables also gain the year-1-price
  money columns.

  Direct callers of the economics see one change: a hand-built `costs`
  dict without `replacement_cost_each` raises once the run has a
  replacement, instead of pricing it from the simulation. A `Replacements`
  count must be a whole number; a missing one counts as none.
- `breos sweep` prepares weather, PV, load and battery temperature once per
  distinct input configuration and reuses them across the runs that differ
  only in settings the input stage never reads, such as a tariff, a battery
  size or a price ([#181](https://github.com/Str4vinci/breos/issues/181)).
  `breos.app_inputs.INPUT_INDEPENDENT_KEYS` lists those settings, and a test
  changes each one and checks that the prepared inputs stay the same. Each run
  gets its own copy. A 24-run tariff and battery sweep on live PVGIS weather
  took 26 s instead of 59 s, with 2 weather fetches instead of 24, and wrote
  the same CSV bytes. The sweep runs its grid grouped by input
  configuration and writes the rows in grid order, and the cache holds one
  preparation at a time, so memory stays at one run's inputs. The cache lives
  only for one sweep; `App` itself still prepares its inputs afresh. No
  reported number changes.
- `breos sweep` takes its dotted keys from the config registry
  ([#181](https://github.com/Str4vinci/breos/issues/181)). It accepts any key
  of `[costs]`, `[battery_indoor_model]`, `[tariff]` and `[smart_charging]`,
  and a period of a tariff's price map (`"tariff.import_prices.off_peak"`).
  Before, only `costs.*` was accepted. Every combination is resolved before
  the first run, so an invalid one fails at once instead of after the runs
  before it, and `breos validate-config` checks every combination of a
  `[sweep]`. `breos run` merges its flags into the config file table by
  table, so a flag that sets one key of a table keeps the file's other keys
  (no flag sets a table key yet). No reported number changes.
- **Currency-neutral result names and a result format number** (ADR 0003 E8 and
  E9, [#183](https://github.com/Str4vinci/breos/issues/183)). Money keys drop
  the currency, and the fractional payback is "interpolated" rather than
  "exact", since it is a straight line between year-end points. There are no
  aliases: scripts that read the old names break once and move to the table
  below. Every reported number is unchanged. A removed output key is absent.
  `constraints.budget_eur` raises a `ValueError` that names `budget`, rather
  than falling back to the default budget.

  | Surface | Old | New |
  |---|---|---|
  | `App.result()`, `breos sweep` CSV | `total_investment_eur` | `total_investment` |
  | `App.result()`, `breos sweep` CSV | `npv_savings_eur` | `npv_savings` |
  | `App.result()`, `breos sweep` CSV | `lcoe_eur_kwh` | `lcoe_per_kwh` |
  | `App.result()`, `breos sweep` CSV | `battery_replacement_cost_eur` | `battery_replacement_cost_t0_prices` |
  | `cost_analysis_projection` `attrs` | `lcoe_eur_kwh` | `lcoe_per_kwh` |
  | Monte Carlo `runs` column, `summary` key | `npv_savings_eur` | `npv_savings` |
  | Monte Carlo `runs` column, `summary` key | `lcoe_eur_kwh` | `lcoe_per_kwh` |
  | Monte Carlo `runs` column | `total_replacement_cost_eur` | `total_replacement_cost_t0_prices` |
  | Monte Carlo `runs` column, `summary` key | `payback_year_exact` | `payback_year_interpolated` |
  | Optimization Pareto column | `NPV_Eur` | `NPV` |
  | Optimization Pareto column | `Objective_NPV_Eur` | `Objective_NPV` |
  | Optimization Pareto column, `objective_names` | `Projected_NPV_Eur` | `Projected_NPV` |
  | Optimization Pareto column | `Projected_Initial_Cost_Eur` | `Projected_Initial_Cost` |
  | Optimization Pareto column | `Projected_Replacement_Cost_Eur` | `Projected_Replacement_Cost_T0_Prices` |
  | Optimization Pareto column | `Projected_LCOE_Eur_kWh` | `Projected_LCOE_per_kWh` |
  | Optimization Pareto column | `Projected_Breakeven_Year` | `Projected_Payback_Year` |
  | Optimization Pareto column | `Projected_Breakeven_Year_Exact` | `Projected_Payback_Year_Interpolated` |
  | Optimization config, `constraints` | `budget_eur` | `budget` |
  | `breos list cost-presets --json` | `electricity_cost_eur_kwh` | `electricity_cost_per_kwh` |
  | `breos list cost-presets --json` | `export_price_eur_kwh` | `export_price_per_kwh` |
  | `breos list cost-presets --json` | `storage_cost_eur_kwh` | `storage_cost_per_kwh` |

  The ADR's table also lists `SteadyState_NPV_Eur` and
  `replacement_cost_eur_each`; both went earlier in this release with the
  steady-state objective basis. It lists two `plot_tariff_comparison` input
  columns and a `plot_pareto_front_analysis` one as well; both functions
  were removed in this release (see Removed). It also lists three
  `breos.io` summary labels, which went with `_economics_summary_metrics`
  (see Removed).
  The fractional payback function,
  `breos.economics.find_payback_year_interpolated`, is new in this release
  (see Fixed); 0.6.2 had no public one.
  `_t0_prices` marks a total at t = 0 prices, neither inflated nor
  discounted. `App.result()` gains
  `battery_replacement_cost_npv` beside it: the same replacements inflated to
  and discounted from each swap instant, as `npv_savings` counts them.

  The currency is recorded once per result: `provenance["currency"]` in
  `App.result()`, Monte Carlo and optimizer provenance (`details["provenance"]`
  and `evaluate_projected_design(...).provenance`, now present on flat prices
  too), and `attrs["currency"]` on cost projections, Monte Carlo `runs` and
  the Pareto frame. It is the tariff's `currency`, or `EUR`, the bundled
  catalogue's, without a tariff; `breos.tariffs.result_currency` resolves it.
  `cost_analysis_projection` takes `currency=` and stamps it. The summary
  labels above, plot axis and value labels, and `breos list cost-presets`
  (which gains a `currency` field) read it, so an EUR run writes the ISO code
  where plots used to write `€`. BREOS does not convert currencies.

  `App.result()`, Monte Carlo provenance and `--json` output, and optimizer
  provenance carry `result_schema_version`
  (`breos.result_schema.RESULT_SCHEMA_VERSION`), a format number independent
  of the ledger schema. 0.7.0 results carry format `"1"`, the first released
  format; results of earlier BREOS versions carry none. The format changes,
  to the next integer, only when a field is renamed or removed. Added fields
  leave it unchanged: the release's changelog lists them, and
  `breos_version` in App, Monte Carlo and optimizer provenance identifies the release
  that wrote a result.
- **Avoided emissions use net exchange** (ADR 0002 A10,
  [#178](https://github.com/Str4vinci/breos/issues/178)). The self-consumed
  credit is `(Load − Import − B_u) × CI`, where `B_u` is unattributed battery
  energy delivered to load. Grid energy shifted through the battery is
  imported, so it earns nothing, and its round-trip loss counts against the
  system. `calculate_co2_projection` gains `yearly_grid_shift_kwh`: grid-origin
  battery delivery minus grid-charge import, zero or negative. Without grid
  charging the shift is zero and every emissions result is unchanged, bit for
  bit. In the smart-charging example above, year-1 avoided CO2 falls from
  479.4 to 476.1 kg.
- **Ledger schema 3.0: stored energy has three origins**
  ([#178](https://github.com/Str4vinci/breos/issues/178), ADR 0002 A8 and A9).
  `ledger_schema_version` (`provenance` and `pv_loss_waterfall`) goes from
  0.6.2's `1.1` to `3.0` for four ledger changes: this split, the four
  duplicate per-step columns and the `year_1_degradation` waterfall stage
  that are removed, and replacement money moved out of the ledger (see
  Removed). Stored energy is split into PV, grid and an unattributed
  remainder. A fresh pack's initial energy and a replacement pack's energy
  are unattributed. Discharge, standby loss, capacity-window loss and
  replacement take from all three origins in proportion to their shares at
  the start of each operation.
  The results frame gains the grid-origin balances
  (`Battery_Grid_Origin_Energy_Beginning`/`_End`) and, for PV and grid, the
  per-origin columns `*_Origin_Battery_Discharge_DC`,
  `*_Origin_Battery_AC_To_Load`, `*_Origin_Standby_Loss`,
  `*_Origin_Capacity_Window_Loss` and `*_Origin_Replacement_Energy_Removed`,
  plus `PV_Origin_Battery_Charge_Stored`. Each origin now reconciles step by
  step from the frame alone. The unattributed share of a flow is its total
  minus the PV and grid shares. Grid charging fills the grid origin (see
  Added), and it can also hold energy carried in through the new
  `initial_grid_origin_energy_wh` argument of
  `simulate_energy_balance` and `simulate_energy_balance_summary`. The App,
  Monte Carlo and optimizer year loops carry it from year to year, the year
  rows report `Battery_Carried_Grid_Origin_Energy_Wh`, and
  `SimulationSummary` gains `opening_grid_origin_energy_wh` and
  `carried_grid_origin_energy_wh`. When a BLAST run restores its SOH from a
  carried state without a carried energy, the carried origins are now checked
  against the energy the run starts with, which could open the unattributed
  origin below zero before. The dispatch step raises if a step both
  charges and discharges the battery, since one origin share per step relies
  on that. No reported number changes on either backend. A year's dispatch
  is about 14% slower on the Python backend and about 3% slower on Numba.
- The per-step ledger is laid out in one place
  ([#178](https://github.com/Str4vinci/breos/issues/178)). Each buffer-matrix
  row has one name, its results-frame column, from the day loop through the
  buffers to the frame. The snake-case row aliases and the rename step
  between them are gone. The result buffers expose their columns as one
  read-only mapping, so a misspelt column raises instead of being created
  silently. `LEDGER_SCHEMA_VERSION` moves from `breos.runners.app` to sit
  beside the column tuples in `breos._dispatch`, and is still importable from
  `breos.battery`. `SimulationSummary.ledger_schema_version` and Monte Carlo
  `provenance.ledger_schema_version` now report it too, as App provenance
  already did. No reported number changes, and the results frame keeps its
  columns and their order.
- Cut CI runner time without dropping a check. Merges into `develop` no
  longer re-run the workflow, since branch protection already requires each PR
  to be tested up to date with `develop`. The macOS/Windows smoke suite runs
  nightly and at the release gates instead of on every PR commit. The
  full-suite jobs, including the coverage report, run under pytest-xdist
  (`-n auto`), now in the `dev` extra. A new push to a PR cancels that PR's
  run still in progress.
- **`PVModuleParams.gamma_pmp` now holds only what the user supplied.** It
  stays `None` when the power coefficient is left to default, instead of
  being overwritten with `T_Pmax_pct` on construction. Read the coefficient
  the models use from the new read-only `gamma_pmp_effective`, which is
  `gamma_pmp` when set and `T_Pmax_pct` otherwise. Code that reads
  `module.gamma_pmp` from a catalogue module, for example to pass it to
  `fit_cec_params`, needs to switch to `gamma_pmp_effective`. Setting
  `gamma_pmp` explicitly behaves as before. `alpha_sc` and `beta_voc` are now
  read-only properties; assign `alpha_sc_abs` or `beta_voc_abs` to override
  them.
- One frequency check, `breos.utils.normalise_frequency`, now serves the step
  helpers, the weather readers, `load_profile` and the CLI
  ([#175](https://github.com/Str4vinci/breos/issues/175)). It accepts `"h"`,
  `"1h"` and `"15min"`, returns `"h"` or `"15min"`, and raises `ValueError`
  naming those spellings for anything else. **The aliases `"H"`, `"1H"`,
  `"15T"` and `"15m"` are no longer accepted.** pandas 3 rejects the first
  three, and `"m"` is not a minute alias, so each one used to pass the step
  helpers and then fail later in `pd.date_range`. Use `"h"` or `"15min"`.
- E-REDES columns are read as what they are, Wh per interval, and converted
  to W, instead of being relabelled W
  ([#182](https://github.com/Str4vinci/breos/issues/182)). Every profile is
  scaled to `annual_consumption_kwh`, so results do not change.
- **`bdew_h0` now loads the BDEW H0 publication** (external file
  `bdew_h0_*_15min.csv`, formerly key `"7"`). It used to be an alias of the
  bundled demandlib profile. A config that set `load_profile = "bdew_h0"`
  without `rlp_directory` now raises; use `demandlib_h0` for the bundled
  profile, which is the same standard shape. **Results change** for a config
  that sets `bdew_h0` with an `rlp_directory` holding the BDEW file, which now
  simulates that file instead of the demandlib profile.
- The App golden baseline gains the `provenance.load_profile` block and the
  three new `resolved_config` keys, and `resolved_config.load_profile` reads
  `demandlib_h0` instead of `"1"`. No numbers change.
- `calendar_model` is stored as it is validated: trimmed, lower-case, with
  hyphens as underscores ([#186](https://github.com/Str4vinci/breos/issues/186)).
  For `"Naumann-Lam"`, `degradation.model_key` and
  `provenance.resolved_config.calendar_model` now read `"naumann_lam"`
  instead of the spelling given. A name with surrounding spaces, which
  validation accepted, no longer fails in the aging model with `ValueError`.
  The optimizer's `[battery] calendar_model` is checked and stored the same
  way when its config resolves: it accepted any value, so an unknown name
  failed only once a candidate was evaluated, and a name with surrounding
  spaces failed there too. No number changes.
- App and Monte Carlo build the battery a projection year runs through one
  function, `breos.projection.build_battery_config`, and the PV-only
  configuration through `build_pv_only_battery_config`, instead of two copies
  each ([#179](https://github.com/Str4vinci/breos/issues/179)). The inverter
  AC nameplate is sized by one rule, `breos.inverter.inverter_ac_capacity_w`
  (DC peak over the loading ratio; none when the ratio is not positive),
  resolved once as `ResolvedAppConfig.inverter_ac_capacity_w` and read by App,
  Monte Carlo, the PV loss waterfall, `breos validate-config` and both
  optimizer paths. Results are unchanged. The optimizer's two paths no longer
  raise `TypeError` when `dc_ac_ratio` is `None`; they run without AC
  clipping, as App does.
- App and Monte Carlo run one multi-year projection loop,
  `breos.projection.run_projection`
  ([#179](https://github.com/Str4vinci/breos/issues/179)). The battery state
  a year hands the next is one `CarryState` (stored energy, PV-origin energy,
  throughput, calendar time, degradation, SOH, resistance, and the engine's
  native degradation payload), and every year row has one schema, built by
  `build_year_row` from column sums that are the same floats whether the year
  ran with per-step frames (App) or as a summary (Monte Carlo). Both price the
  rows through `value_projection`. App's `SimulationArtifacts.yearly_df`
  gains the columns Monte Carlo rows already had (cumulative battery state,
  loss diagnostics, carried energy, replacement steps); `App.result()` is
  unchanged, and so are all numbers: the App golden baseline matches bit for
  bit.
- Projected optimization (`evaluate_projected_design` and the NSGA-II
  projected scoring) runs the same projection loop,
  `breos.projection.project_years`, with its own battery and initial SOH
  ([#179](https://github.com/Str4vinci/breos/issues/179)).
  `_projected_year_summary` is gone, so the optimizer's yearly table
  (`ProjectedDesignResult.yearly`) has the shared year-row schema:
  **`PV_DC_kWh` is now `PV_DC_Generation_kWh` and `PV_DC_Curtailed_kWh` is
  now `Curtailment_DC_kWh`**, a PV-only design reports `Battery_SOH_%` as
  empty rather than 100, and the table gains the App and Monte Carlo columns.
  App and Monte Carlo rows gain the optimizer's `Inverter_Loss_kWh`,
  `Battery_Charge_Throughput_kWh`, `Battery_Discharge_Throughput_kWh`, the two
  SOC means and `Battery_Annual_FEC`, and `SimulationSummary` gains
  `fec_all_packs`. Optimizer results move by at most one unit in the last
  place (2e-16 relative in LCOE and the ZEB ratio), because delivered PV is
  now summed per column rather than per step; App and Monte Carlo results
  are unchanged.
- Nested config tables are checked by one schema, `breos.config_schema.TableSpec`
  ([#181](https://github.com/Str4vinci/breos/issues/181)): the keys a table
  allows, a checker per key, the keys it requires, and a hook for rules that
  span keys. `costs`, `battery_indoor_model` and each `pv_arrays` entry use
  it, and so do the `[tariff]` and `[smart_charging]` tables. Every
  table reports an unknown key the same way, as `Unknown key
  'battery_indoor_model.setpoint'. Available: ...`; the indoor model and
  `pv_arrays` messages used to differ, and a non-boolean
  `battery_indoor_model.enabled` now says "must be true or false". Valid
  configs behave exactly as before.
- The daily fixed charge is billed on the simulated duration,
  `Simulated_Hours / 24` days, instead of 365 days (ADR 0003 E5). A common
  year is exactly 365 days, so its results do not change. **This changes
  leap-year runs**, now billed 366 days: for a Porto run starting in 2024
  (25 years, `residential_pt`, 0.30 €/day) the discounted cost with and without the
  system both rise by 6.49 €, and the NPV of savings is unchanged because the
  charge is paid either way. Year rows without `Simulated_Hours`, from direct
  callers, are billed as 365-day years, as before.
- **One default discount and inflation rate everywhere** (ADR 0003 E6): a
  discount rate of 0.03 and an inflation rate of 0.02, defined once as
  `breos.economics.DEFAULT_DISCOUNT_RATE` and `DEFAULT_INFLATION_RATE` and
  read by the App registry, `CostParams`, `cost_params_from_config`,
  optimization, `cost_analysis_projection` and
  `calculate_lcoe_from_projection`. **Callers that omit the discount rate get
  different results:** `CostParams`, `cost_params_from_config`, the optimizer
  and `calculate_lcoe_from_projection` used 0.0, and a direct
  `cost_analysis_projection` call used 0.02 (with inflation 0.03). On three projected-optimizer designs without a
  `financials.discount_rate`, NPV moves from 6430.77 to 3941.12 €, −1736.96 to
  −2690.35 € and −12091.27 to −11013.42 €, and LCOE rises by 0.017–0.021
  €/kWh; energy and battery results are unchanged. App results do not
  change, since App already used 0.03 and 0.02. An explicit 0.0 is used as
  given.
- The DST-day tariff test builds each civil day up to the next local
  midnight, so it passes on pandas 2.x too, where `pd.offsets.Day` is a fixed
  24 hours; the `floors` CI job failed on it. Test only.
- The greedy dispatch step is written once for both execution backends
  ([#177](https://github.com/Str4vinci/breos/issues/177)). The step, the day
  loop, the capacity window and the ledger layout live in `breos._dispatch`
  as plain scalar code; the Python backend calls it and the Numba backend
  compiles the same functions, instead of a hand-kept copy in
  `breos._numba_dispatch_kernels`. The inverter conversion has one scalar
  core behind `calculate_dc_ac_power` and `dc_power_for_ac_output`, and the
  unused no-battery branch of the day loop is gone (PV-only runs take the
  vectorised path). `lfp_capacity_factor` and `compute_cell_temperature`
  stay importable from `breos.battery`. Results are unchanged on both
  backends: the App golden baseline and Monte Carlo runs match develop bit
  for bit. A warm hourly battery year takes about 30% less time on the
  Python backend (80 to 56 ms on the parity harness) and about 15% less on
  Numba (13.0 to 11.1 ms), the latter because the aging step now reads
  timestamps from one precomputed tick array instead of slicing the
  `DatetimeIndex` every day.
- The energy loop keeps the only running totals of cycle and calendar
  degradation ([#186](https://github.com/Str4vinci/breos/issues/186)). The
  native and BLAST degradation adapters kept a second copy for the carried
  degradation state; they now report only each period's increment, and the
  state takes `cumulative_cycle_degradation` and
  `cumulative_calendar_degradation` from the energy loop, as it already took
  `resistance_growth`. The internal adapters lose their
  `initial_cumulative_*_degradation` arguments. The unused running totals of
  cycle and calendar resistance growth are gone
  ([#164](https://github.com/Str4vinci/breos/issues/164));
  `update_battery_resistance_cyclewise` and
  `update_battery_resistance_calendar` still return the increment. Results
  and carried states are unchanged bit for bit.
- `DEFAULTS` lists the App keys in config-registry order, and
  `AppConfigField.default_order` is gone
  ([#164](https://github.com/Str4vinci/breos/issues/164)). Nothing read the
  order: the input cache key sorts its keys, and configs are compared by
  value. The only visible effect is the key order of
  `provenance.resolved_config` in App and Monte Carlo results; every key and
  value is unchanged.
- `dc_to_ac`, and with it `calculate_pv_production_ac`, converts the whole
  series in one vectorised pass through the inverter curve the PV-only
  dispatch uses, instead of calling `calculate_dc_ac_power` once per timestep
  ([#186](https://github.com/Str4vinci/breos/issues/186)). A 15-minute year
  takes 0.2 ms instead of 46 ms. Missing DC still converts to 0 W, now also
  `None` in an object series, which raised `TypeError`, and an empty object
  series now returns a `float64` series. The scalar path squares the load
  ratio through libm `pow`, so on about 7 in a million random part-load inputs
  the two differ by 1 or 2 ULP (a relative change below 5e-16); on 525,600
  steps of synthetic Porto PV years, hourly and 15-minute, none differs. App,
  Monte Carlo and the optimizer do not call `dc_to_ac` and are unchanged bit
  for bit.
- Internal PV, weather and load cleanups from a code audit. The fixed-tilt
  and tracking breakdowns share one builder, and App passes the PV model
  options through `configured_pv_model_kwargs`, as the optimizer does. App
  and Monte Carlo decide whether to resample hourly weather to 15 minutes in
  one helper. Transposition and terrain shading compute the sun position in
  one function. `PVModuleParams` is defined in `breos.pv_modules`, so
  `breos.solar` imports the module catalog at load time instead of inside
  four functions; `breos.solar.PVModuleParams` and `breos.PVModuleParams`
  still work. The weather metadata key, the horizon-status defaults, the
  sidecar reading and the timestamp and air-temperature column names are
  each defined once. The unused `read_weather_csv`,
  `resolve_configured_pv_model_options` and `solar._get_column` are gone.
  Two edge cases change. App now takes the weather step from the first two
  rows when pandas cannot infer it, as Monte Carlo already did: hourly
  weather with fewer than 3 rows fails the full-year check instead of a
  frequency error, and hourly weather with a gap in its first ten rows is
  resampled to 15 minutes, which fills the gap, instead of failing the
  full-year check. When the first column of a weather CSV is not a
  timestamp, `load_weather` now takes the first column named `date`,
  `datetime` or `time` in any case, such as `Date` or `TIME`; it used to
  match only `date`, `time` and `Datetime`, in that order. Results are
  unchanged bit for bit.
- `breos.plotting` checks for matplotlib once, when it is imported, and the
  error says `pip install "breos[plots]"`. Each plot used to check on its
  own call, with a `uv add matplotlib` hint, and the three payback plots
  (`plot_breakeven_distribution`, `plot_breakeven_cdf`,
  `plot_breakeven_summary_bar`) did not check at all. `import breos` still
  loads no plotting code, and the top-level namespace carries no plotting
  names (see Removed). Without matplotlib, `import breos.plotting` raises
  `ModuleNotFoundError` with the hint. The plotting
  module also drops code no BREOS output reaches: a multi-year `Year` axis
  in the degradation plots, which no degradation frame carries, and a
  `Savings_Annual` column in `plot_breakeven`, which no cost projection has.
  Every figure the plotting tests write is byte-identical to before.
- `BatteryConfig.thermal_resistance_kw` is now `thermal_resistance_k_per_w`,
  and `breos.constants.DEFAULT_THERMAL_RESISTANCE_KW` is
  `DEFAULT_THERMAL_RESISTANCE_K_PER_W`, with no alias. The value is the
  pack-to-ambient thermal resistance in K/W; the old name read as kilowatts.
  `compute_cell_temperature` takes the same new keyword. No App, optimizer or
  CLI key sets it. The old keyword raises `TypeError`. Results are unchanged
  bit for bit.
- Every `breos.plotting` function returns its matplotlib `Figure`, or a dict
  of figures keyed by file name for those that draw several. The results
  directory is now optional: without it, nothing is saved and the figure is
  left open; with it, the figure is saved, closed and returned. A saved
  `plot_pv_loss_waterfall` is now closed too.

### Fixed
- `plot_breakeven_cdf` normalises by every run, so its plateau is the share
  that ever pays back; NaN entries, or `total_runs=`, count runs that never do.
- `plot_battery_soh_timeseries` draws the end-of-life line at
  `eol_percentage` (default 0.70, the battery default), not a fixed 80%.
- `weekly_graphs` has a legend and a title; the Monte Carlo NPV histogram
  draws its zero line only near the data (`zero_line=` overrides).
- `plot_pareto_front` labels optimizer columns in words with units, and its
  legend marker no longer takes one colour-map colour.
- `plot_co2_savings` uses whole-year ticks and keeps its labels inside the
  axes; `plot_pv_loss_waterfall` hides the bifacial stage of a monofacial system.
- A battery too small to dispatch (at most 1 Wh) no longer reports
  `battery_soh_end_pct`, `battery_replacements` or the replacement-cost fields
  ([#353](https://github.com/Str4vinci/breos/issues/353)). It already ran and
  was priced as PV-only; its result now has the same fields as one with
  `battery_kwh = 0`, instead of an uncomputed 100% health.
- `breos --version`, `provenance.breos_version` in App and Monte Carlo
  results, and the `breos_version` column of `breos sweep` read
  `"0.0.0+unknown"` outside an installed package, as `breos.__version__`
  does ([#186](https://github.com/Str4vinci/breos/issues/186)). The CLI and
  the sweep table reported `"0.1.0"` and the results `"unknown"`. All five
  read `breos.utils.package_version()`.
- Bundled demandlib H0 profiles now put weekday, Saturday and Sunday shapes
  on the corresponding day types in the study year, instead of assigning the
  dated 2023 rows by position ([#298](https://github.com/Str4vinci/breos/issues/298)).
  The nearest matching source day stays within four calendar days of the
  target date; leap days use their actual day type, and annual energy is still
  normalized to the configured consumption. **Results can change when the
  study year's weekdays differ from 2023.** With 4,000 kWh of H0 load and
  illustrative prices of 0.11/0.18/0.28 EUR per kWh on the bundled 2026
  Portuguese weekly tri-hourly schedule, the load-only annual import bill
  moves from 694.90 EUR to 685.59 EUR (−1.34%). The default 2023 path is
  unchanged. On up to six days a year the nearest source day falls in the
  neighbouring demandlib season: 21 and 22 March 2026 get winter shapes, and
  14 May 2025 gets a summer shape. A `demandlib_h0` file supplied through
  `rlp_directory` must now have a dated first row at 1 January 00:00; an
  undated file, which previously loaded by position, raises `ValueError`.
- Dated E-REDES BTN A/B/C profiles now put working-day, Saturday and
  Sunday/holiday shapes on those day classes in the study year, instead of
  placing their rows by position from 1 January
  ([#303](https://github.com/Str4vinci/breos/issues/303)). They use the H0
  rule of [#298](https://github.com/Str4vinci/breos/issues/298): each target
  day takes the nearest source day of its own class, trying the same month and
  day first, then the day before, then the day after, and wrapping at New
  Year; 29 February starts from 28 February. A Sunday or one of Portugal's
  nationwide statutory holidays takes the Sunday/holiday class, in both the
  source and the study year, even when the holiday is a Saturday. These are
  the 13 holidays of Labour Code Article 234, without Corpus Christi, 5
  October, 1 November and 1 December in 2013–2015, when they were suspended.
  Carnival, municipal holidays and bridge days are not holidays for this rule.
  The holiday calendar starts in 2004, the first full year of the 2003 Labour
  Code: a file stamped before 2004, or a study year before 2004, raises
  `ValueError`, also when the file is in its own year. Later years are assumed
  to keep the current list. The source year now comes from the file's
  timestamps, not its filename: an hourly file named 2025 but stamped 2023
  aligns by its 2023 calendar, and the hourly and 15-minute files from one
  publication share a phase. A file in its own year loads unchanged. A dated
  E-REDES file must start at 1 January 00:00; one that starts elsewhere, for
  example with interval-end stamps from 00:15, raises `ValueError` and names
  the converter. Its timestamps must be naive civil times: a timestamp with a
  UTC offset, fixed or changing at DST, raises `ValueError`, because read as a
  UTC instant a summer row would move one hour from its civil time. Other
  profiles still read offset timestamps as UTC instants. Undated E-REDES
  files, `bdew_h0`, `ree_2.0td` and `custom` keep their positional placement,
  and the demandlib H0 alignment is unchanged bit for bit. Monte Carlo aligns
  to its `target_year` the same way. No result or provenance field is added;
  `provenance.load_profile` still records the file and its SHA-256. **Results
  change for E-REDES runs whose study year differs from the file's dated
  year.** This was measured on two BTN C files, a 15-minute file dated 2025
  and an hourly file dated 2023, for a 2026 study at 3,500 kWh with 8 modules
  on the Porto TMY. The tariffs were the bundled 2026 weekly bi-hourly and
  tri-hourly schedules with illustrative prices. Across PV only, PV with a 5
  kWh battery, and fixed-target smart charging, the change is:
  - year-1 bill without a system: −0.49 to +1.29 EUR (−0.08% to +0.19%);
  - year-1 import bill with the system: −0.27 to +1.33 EUR (−0.16% to +0.76%);
  - grid import: −1.7 to +6.9 kWh;
  - 25-year NPV of savings: −15.08 to +10.71 EUR.
- Monte Carlo now builds the load profile for `target_year`, the calendar its
  weather years and tariff already use, instead of for the year of
  `start_date` shifted onto `target_year` by position
  ([#302](https://github.com/Str4vinci/breos/issues/302)). With the defaults
  (`start_date` 2023, `target_year` 2025), H0 put a 2023 Sunday shape on
  Wednesday 8 January 2025; it now follows the H0 day-type alignment above,
  so a Monte Carlo study and an App run of the same year use the same load.
  Profiles placed by position now also follow the target year's
  daylight-saving dates, which moves 169 hourly steps in Lisbon for 2025.
  Monte Carlo no longer uses `start_date` for the load or weather; its
  provenance records the load's year as `load_profile.calendar_year`.
  A leap `target_year`, which raised an error at hourly
  and 15-minute resolution, now runs: each weather year gets a 29 February
  copied from its 28 February on the file's own clock, including a UTC offset
  written in its timestamps, as the App gives a TMY. Before, 29 February was
  missing from the weather, and at 15 minutes the resampler would have
  interpolated across it as one night. **Monte Carlo results change
  when `start_date` falls in another year than `target_year`.** On the
  shipped `configs/examples/montecarlo.toml` (100 runs, seed 42) with the
  Porto 2005–2024 Open-Meteo history, mean NPV savings fall from
  4,446.79 EUR to 4,433.51 EUR (−13.28 EUR, −0.30%), mean annual grid import
  rises from 1,029.63 kWh to 1,033.00 kWh (+3.36 kWh, +0.33%), mean annual
  self-consumption falls from 2,965.30 kWh to 2,961.93 kWh (−0.11%), mean
  lifetime grid independence falls from 74.25% to 74.16%, and the mean
  interpolated payback moves from 13.109 to 13.122 years. A study whose
  `start_date` is in `target_year` is unchanged bit for bit.
- An App run in a leap year now gives a TMY stamped at a fixed UTC offset its
  29 February ([#313](https://github.com/Str4vinci/breos/issues/313)).
  `remap_tmy_year` shifted the TMY to the study year in UTC, so for a PVGIS
  TMY saved at `+01:00` (Berlin) or `+11:00` (Melbourne) the first hours of
  local 1 March landed on 29 February, and the leap-day fill, which reads the
  index's own clock, saw that day as present and skipped it. The weather was
  8,760 hours on an 8,784-hour year, and 29 February had no irradiance
  (`+01:00`) or only part of 1 March's (`+11:00`); at 15 minutes the resampler
  interpolated across the gap. A fixed-offset index is now shifted on its own
  clock, so 29 February is a copy of 28 February, 1 March keeps its own
  hours, and the weather metadata records the fill as `leap_day`, as for a
  UTC TMY. **Results change for leap study years with a fixed-offset TMY.**
  This includes PVGIS TMYs saved by BREOS's own downloader, which stamps them
  at the location's winter UTC offset (for example `+01:00` for Berlin or
  Madrid). A leap-year fixed-offset TMY moved to a common study year also
  changes: it now drops its own local 29 February, where it previously
  dropped the UTC day and shifted part of it into 1 March. UTC-stamped files
  (such as Porto or Lisbon TMYs), naive timestamps (read as UTC), timestamps
  with mixed daylight-saving offsets (read as UTC), and a fixed-offset TMY
  moved between two common years or between two leap years are unchanged
  bit for bit.
- `remap_tmy_year` now gives a TMY indexed in a named time zone, such as
  `Europe/Berlin` or `Australia/Sydney`, its 29 February in a leap study year
  ([#329](https://github.com/Str4vinci/breos/issues/329)). Such an index was
  still shifted in UTC, so local 1 March 00:00 landed on 29 February and the
  leap-day fill skipped the day: a 2021 `Europe/Berlin` hourly TMY moved to
  2028 had 8,760 rows, one of them dated 29 February, and no `leap_day` in
  its metadata. A named-zone index is now shifted on the fixed UTC offset the
  zone keeps in late February, so 29 February is a copy of 28 February,
  1 March keeps its own hours, and the metadata records `leap_day`. Each row
  still moves by whole years in absolute time, so irradiance stays with the
  sun. The zone reads the shifted instants with the study year's
  daylight-saving dates: the hour its spring change skips has no row, the
  hour its autumn change repeats has two, and, unless the zone changed its
  offset rules between the two years, the index is the App's simulation
  calendar for that year. A leap-year named-zone TMY moved to a
  common year now drops its own local 29 February, where it previously
  dropped the UTC day and shifted part of it into 1 March. A full-year
  named-zone TMY moved between two common years or between two leap years
  is unchanged bit for bit. A partial named-zone input whose UTC year
  differs from its local year, such as rows at local New Year, is now moved
  by its local year, where it was previously moved by its UTC year. The App's own weather loaders return UTC or fixed-offset indices,
  so only weather passed to `remap_tmy_year` or `load_weather_for_simulation`
  directly, or through injected runtime dependencies, changes; App results
  from the bundled loaders are unchanged.
- Corrected the Portuguese reform citation in ADR 0002 and the tariff plan:
  the electricity periods are set by Diretiva n.º 3/2026, de 19 de agosto; the
  directive with the same number dated 26 June sets gas prices. Docs only.
- App weather that does not cover the whole calendar year of `start_date`
  raises `ValueError` instead of simulating a shorter year
  ([#242](https://github.com/Str4vinci/breos/issues/242)). The simulation
  calendar ran from the first to the last weather row, so a cached TMY file
  starting on 8 January simulated about 51 weeks: consumption came out at
  3,908 kWh instead of the configured 4,000, and the economics still treated
  the run as a full year. A gap in the middle of the weather was already an
  error; missing leading or trailing rows now are too, and the message names
  the weather file or source and the missing span. The year may be complete on
  the weather's own clock, on UTC, or on the location's timezone, so PVGIS
  fixed-offset years, UTC-year CSV weather, and civil-year local weather all
  still run, as do leap years and 15-minute runs on resampled hourly weather.
  **Results change only for truncated weather, which now raises.** Monte Carlo
  already skips incomplete weather years, and the optimizer simulates the
  window its caller supplies.
- The optimizer now models the site at its real elevation, as App does.
  `evaluate_projected_design` and `SolarDesignProblem` built their pvlib
  location with `altitude=0` unless the config set one, while App leaves the
  altitude to pvlib's lookup (82 m for Porto). Elevation sets the air pressure
  in the refraction correction of the solar position, so the same design gave
  slightly different PV output in the two paths. An explicit
  `location.altitude` is still used as given. **Results change** slightly for
  optimizer runs without `location.altitude`: in the App parity case, year-1
  PV DC falls by 10 Wh of 2021 kWh and grid independence from 39.5956% to
  39.5947%, now equal to App.
- `fetch_weather_data`, `read_epw_file` and `load_profile` raise `ValueError`
  for a frequency other than hourly or 15-minute
  ([#175](https://github.com/Str4vinci/breos/issues/175)). They
  used to return hourly data for `freq="30min"`. The weather readers check the
  frequency before any request or file read.
- Config errors that surfaced only after the weather fetch are reported when
  the App is built, and CLI, TOML and Python config are normalised the same
  way ([#176](https://github.com/Str4vinci/breos/issues/176)). Load-profile
  aliases, PV loss component names and a missing battery temperature CSV fail
  during construction. Unknown `[montecarlo]` keys are rejected before the
  weather file is checked. Hyphenated keys in nested tables and native TOML
  `date` values are normalised, and conflicting spellings of one key in a
  table raise. `breos run`, `breos sweep` and `breos montecarlo` warn about a
  runner section they do not use.
- Monte Carlo selects its dispatch backend by one rule from the CLI and from
  Python: `--execution-backend`, then `[montecarlo].execution_backend` (or
  `MonteCarloSettings.execution_backend`), then the top-level
  `execution_backend`, then `"python"`. `MonteCarloSettings.execution_backend`
  now defaults to `None`, meaning inherit; `run_montecarlo` returns the
  resolved backend in `result.settings`. Before, the CLI honoured the
  top-level key but a Python `run_montecarlo` call ignored it.
- The 15-minute weather resamplers no longer depend on the timestamp resolution
  of the input index ([#150](https://github.com/Str4vinci/breos/issues/150)).
  Both divided the raw integers by `10**9`, which is only correct for
  nanosecond indexes. pandas 3, which the lockfile pins, parses CSV timestamps
  as microseconds, so the interpolation grid was jittered and some quarter-hours
  collapsed onto the same point. Second-resolution input failed with
  `ValueError`. **Results change for 15-minute runs under pandas 3** and now
  match pandas 2. On the bundled Porto PVGIS TMY, annual GHI falls by 0.05%,
  DNI by 0.04%, and DHI by 0.01%. Daytime GHI moves by 2.4 W/m² on average,
  and by up to 220 W/m² at individual steps. The same applies to a 15-minute
  load profile built from an external hourly file because its 15-minute file is
  missing. Hourly runs, nanosecond input, and profiles loaded from native
  15-minute files are unchanged.
- Hourly-to-15-minute resampling places hourly means at the middle of their
  hour ([#175](https://github.com/Str4vinci/breos/issues/175)).
  `resample_to_15min` evaluated only the clear-sky reference at the
  representative time; the clearness index, temperature and wind were
  interpolated at the labels, so interval-mean weather came out 22.5 minutes
  early. All columns are now interpolated at the representative times the
  weather metadata records. A load profile built from an hourly file was
  interpolated the same way and its hours kept their mean only in the annual
  total: the bundled H0 profile averaged to hours and resampled back ran about
  22.5 minutes early (RMSE 8.18 W against the native 15-minute profile, 3.08 W
  one step later) and missed each hour's mean by 5.95 W on average. It is now
  interpolated between hour midpoints and scaled per hour, so each hour keeps
  its mean exactly (RMSE 1.16 W, no lag). **Results change for 15-minute runs
  from interval-mean weather (EPW, Open-Meteo means, files whose metadata says
  `interval_mean`) and from external load profiles supplied only as hourly
  files.** PVGIS TMY weather (instant samples), weather without metadata, and
  native 15-minute load profiles are unchanged.
- The simulation boundary rejects invalid PV and load input instead of
  repairing it ([#151](https://github.com/Str4vinci/breos/issues/151)).
  `simulate_energy_balance`, `simulate_energy_balance_summary`, and
  `align_simulation_inputs` used to fill every PV or load step without a value
  with zero and accepted negative load. So a load covering half the window
  halved consumption, and a −100 W load made PV deliver negative energy to the
  load and export PV that did not exist. They now raise `ValueError` for PV or
  load that does not cover every step with a finite value, for load
  timestamps off the simulation interval, and for negative load. Fill gaps
  explicitly before simulating if that is the intent. A supplied temperature
  series gets the same check since
  [#153](https://github.com/Str4vinci/breos/issues/153).
- A civil-year load profile on a UTC-year weather calendar no longer gets
  zero-load steps at the year edge. This affects Monte Carlo and CSV weather
  outside UTC±0: 1 step for Berlin, 5 for New York, and 11 for Sydney at
  hourly resolution. Those steps now take the same instant of the repeating
  annual profile, one year earlier or later. **Results change slightly for
  those runs.** PVGIS runs use the location's fixed offset and are unchanged.
- A `start_date` other than 1 January is rejected instead of misplacing the
  load profile ([#152](https://github.com/Str4vinci/breos/issues/152)). App
  weather always starts on 1 January, but the load profile stamped its first
  row (1 January) onto the configured start. So `2025-07-01` put January's
  winter demand on July against January weather, and before #151 it also left
  half the year at zero load. `validate_config` and `load_profile` now raise
  `ValueError` and name the 1 January date to use. Arbitrary project start
  dates would need weather aligned to the requested window, which is a
  separate feature.
- Battery temperature input that cannot be used raises instead of becoming
  25 °C ([#153](https://github.com/Str4vinci/breos/issues/153)).
  `build_battery_temperature_series` used to substitute 25 °C, or 22.9 °C
  after the indoor model, for a missing or unreadable `battery_temperature`
  CSV, a CSV without recognised columns, and readings that did not line up
  with the simulation index. A CSV from another calendar year, or with naive
  timestamps on the UTC simulation index, matched no step, so the whole year
  ran at 25 °C. These now raise `FileNotFoundError` or `ValueError` and name
  the file, the missing columns, or the uncovered steps. Naive CSV timestamps
  are read as UTC, as naive weather timestamps are. Readings hold within their
  own sampling interval, so hourly readings still drive a 15-minute run, but a
  gap or a non-finite reading is an error. A bool, a non-finite number, or
  another unsupported `battery_temperature` value raises too, and so does a
  `temperature_series` passed to the simulation that leaves steps uncovered.
  Omitting the temperature still means 25 °C, as does weather without a
  temperature column; that case belongs to
  [#172](https://github.com/Str4vinci/breos/issues/172).
  `evaluate_projected_design` with `weather_by_year` now restamps the
  representative year's temperatures onto the sequence's calendar year, via
  the new `align_weather_year` keyword. **Results change for sequences in a
  different year from `tmy_data`**, which ran their battery at 22.9 °C with the
  indoor model on. App runs are unchanged: the default Porto run with a 5 kWh
  battery matches develop exactly at hourly and 15-minute resolution.
- The steady-state optimizer books battery replacements at the swap instant
  ([#173](https://github.com/Str4vinci/breos/issues/173)), as the App, Monte
  Carlo and projected paths have since the replacement-timing fix.
  `calculate_financials` rounded each estimated end of life up to a whole
  year, inflated the outlay to the start of that year and discounted it from
  the end. It now books each swap at its fractional time, the moment the
  repeated year-one SOH loss reaches EOL, and inflates and discounts from
  there. A swap at or after the end of the horizon is no longer booked. It
  also honours an explicit `battery.replacement_cost`, which it ignored in
  favour of the storage cost. A €4,000 swap at t = 9.375 with 2% inflation and
  5% discount now costs €3,048.15, as in the projection, instead of €2,934.73.
  **Results change for `objective_basis = "steady_state"` and for
  `SteadyState_NPV_Eur` in projected runs, for designs with a battery.** On the
  bundled Porto PVGIS TMY with the example config at 35° south, steady-state
  NPV moves from −€2,035.82 to −€2,238.85 for 8 modules and 5 kWh, and from
  −€21,697.74 to −€22,720.60 for 9 modules and 20 kWh. PV-only designs and
  projected objectives are unchanged. The steady-state basis and
  `calculate_financials` were removed later in this release (see Removed), so
  no 0.7.0 result carries these numbers.
- `power_limit_c_rate` limits the stored energy in both directions, as a cell
  current rating does ([#155](https://github.com/Str4vinci/breos/issues/155)).
  It used to set `max_charge_power_w` and `max_discharge_power_w` to the same
  wattage, but those apply at the DC charge input and at the AC discharge
  output. So 1 C on a 5 kWh pack stored at most 4,873 W (0.97 C) and drew up to
  5,553 W (1.11 C) from the cells, a 14% spread. Both directions now stop at
  5,000 W of stored-energy change. Charging accepts up to 5,130 W of DC, and
  discharge delivers up to about 4,500 W of AC, depending on the inverter's
  part-load efficiency. `BatteryConfig` no longer fills
  in the two absolute limits from the C-rate; the limit is
  `BatteryConfig.stored_power_limit_w`. To reproduce the old behaviour, set
  `max_charge_power_w` and `max_discharge_power_w` to the C-rate times the
  capacity. **Results change only where the limit binds.** For Porto with
  8,000 kWh/yr and 14 modules, grid import falls by 0.002% with 5 kWh at
  0.5 C and by 0.045% with 10 kWh at 0.25 C. It is unchanged with 3,500 kWh/yr,
  8 modules, and 5 kWh at 1 C or 0.5 C. Charging binds more often than
  discharge, so the gain in stored PV outweighs the lower discharge ceiling.
  The upcoming publication's C-rate never binds, so its results are unaffected.
- `pv_arrays` inherit the top-level tracker settings, and tracker keys and
  array entries are validated
  ([#167](https://github.com/Str4vinci/breos/issues/167)). An array inherited
  `module`, `tilt`, and `azimuth` from the top level but not `tracking`,
  `max_angle`, or the other tracker keys, so the PV model's own fallbacks
  applied: a top-level single-axis tracker ran fixed-tilt once `pv_arrays` was
  set, and a top-level `max_angle` did not reach a tracking array. Arrays now
  inherit every tracker key, and the result reports each array's resolved
  `tracking` and tracker geometry. Tracker keys are range-checked at the top
  level and per array, `backtrack` must be a bool (the string `"no"` is
  truthy, so it used to leave backtracking on), a misspelled array `tracking`
  fails before the weather fetch, and an unknown array key such as `tlt` is
  rejected instead of silently dropped. **Results change for arrays under a
  top-level tracker setting.** On the Porto PVGIS TMY with 10 modules,
  `tracking = "single_axis"` with `pv_arrays = [{modules = 10}]` gives
  9,700.6 kWh of DC instead of 8,672.0 (+11.9%), the same as without
  `pv_arrays`. A single-axis array under a top-level `max_angle = 20` gives
  8,983.4 kWh instead of 9,700.6 (−7.4%). Fixed-tilt arrays are unchanged.
- Open-Meteo interval-mean weather fetched for Monte Carlo keeps its last year
  ([#169](https://github.com/Str4vinci/breos/issues/169)). Those means are
  labelled at the end of their hour, and `fetch_weather_data` stopped at
  23:00 on `end_date`. Once BREOS moved each label to the start of its hour,
  the last year was one step short, and `preload_weather_by_year` dropped it
  without saying so: a 2022-2024 file gave Monte Carlo only 2022 and 2023.
  The fetch now runs through the midnight after `end_date` and starts at
  01:00 on `start_date`, so it covers exactly the requested hours.
  Instantaneous fetches are unchanged. `preload_weather_by_year` now warns
  about each year it skips, and its year-splitting helper takes the step size
  from the whole file. Files fetched before this fix still lose their last
  year, now with a warning; fetch them again to keep it. **Results change only for
  interval-mean files fetched from now on**, which give Monte Carlo one more
  weather year. Monte Carlo on existing files is unchanged: the per-year
  weather from both Porto 2005-2024 Open-Meteo files matches develop exactly.
- The optimizer resolves an unset battery setting to the App's default
  ([#156](https://github.com/Str4vinci/breos/issues/156)).
  `optimize_system_multi_objective` and `evaluate_projected_design` used their
  own fallbacks: a 20-80% SOC window instead of 10-90%, and 0.9795 each way
  (95.9% round trip) instead of 95%. So a battery section that omitted them
  gave a 5 kWh pack a 3 kWh window where the App gives it 4 kWh. Unset keys now
  take the `BatteryConfig` defaults, which the App's `battery_min_soc` and
  `battery_max_soc` defaults now reference. **Results change for optimizer
  configs that omit `min_soc`, `max_soc`, `charge_efficiency` or
  `discharge_efficiency`.** On the bundled Porto PVGIS TMY with the example
  projected config minus those four keys, 8 modules and 5 kWh at 35° south,
  projected grid independence rises from 67.35% to 73.08% and projected NPV
  from €733.87 to €1,426.86. Steady-state grid independence rises from 70.77%
  to 77.20%, but steady-state NPV falls from −€1,159.56 to −€2,037.31: the
  wider window raises the year-one SOH loss from 5.92 to 6.17 points, and the
  replacement estimate books four swaps instead of three. App runs and configs
  that set all four keys, such as the example config, are unchanged.
- Monthly result rows group on the local calendar of the result frame
  instead of UTC ([#166](https://github.com/Str4vinci/breos/issues/166)).
  They converted the `Datetime` column to UTC before grouping, so east of UTC
  the local year started with a stub of the previous December and every month
  boundary moved by the UTC offset. **The `monthly` result changes for App runs east of
  UTC.** A PVGIS run for Berlin or Melbourne returned 13 rows, the first a
  1-hour or 11-hour December stub. It now returns the 12 local months. With
  10 modules and a 5 kWh battery, Berlin monthly PV is unchanged because the
  moved hour is at night, and monthly consumption moves by up to 0.27 kWh.
  Melbourne monthly PV moves by up to 6.6 kWh and consumption by up to
  4.0 kWh. Yearly totals, NPV, payback and LCOE of App runs do not use this
  grouping and are unchanged, and Porto is unchanged. A `Datetime` column
  read back from a CSV of an IANA-zone run, which has two UTC offsets, groups
  on each row's own wall-clock time.
- The projected optimizer's budget constraint checks the CAPEX it reports
  ([#157](https://github.com/Str4vinci/breos/issues/157)). With
  `objective_basis = "projected"`, `budget_eur` was compared with the
  steady-state CAPEX, which prices modules at `costs.panel_wp` when that key is
  set, while `Projected_Initial_Cost_Eur` prices the selected module's `Mpp`.
  One 550 W module under a 400 W `panel_wp` passed a €480 budget at €465.48 and
  was reported at €490.03. The constraint now uses the projected CAPEX.
  **Pareto fronts change for projected runs that set `costs.panel_wp` below the
  module's `Mpp`**: designs over budget at the reported cost are now
  infeasible. Without `panel_wp` the two CAPEX figures are identical, so other
  runs are unchanged. On the bundled Porto TMY with the example projected
  config, 9 modules and 20 kWh give €14,794.97 on both paths. `costs.panel_wp`
  was removed later in this release and now raises (see Removed), so the two
  CAPEX figures can no longer differ.
- Terrain shading from `horizon_profile` honours `solar_position="weather"`
  ([#159](https://github.com/Str4vinci/breos/issues/159)). The shading step
  evaluated the sun at the timestamp itself, while transposition used the
  offset the weather metadata declares. So the terrain mask and the
  irradiance model could disagree about where the sun was, and beam that
  cleared the horizon at the interval midpoint was removed. Both now take the
  offset from one resolver, `solar_position_time_offset`, and shading with
  `"weather"` raises, as transposition does, when the metadata has no
  radiation time basis. **Results change for runs with a `horizon_profile`
  and `solar_position="weather"`.** For Porto with 10 modules and a
  six-point horizon of 4 to 12 degrees, annual AC production changes from
  8,260.44 to 8,253.78 kWh (−0.08%) on the PVGIS TMY, whose instants are
  offset by about 10 minutes, and from 7,983.21 to 8,003.96 kWh (+0.26%) on
  Open-Meteo 2023 interval means. On the Open-Meteo year the horizon loss
  falls from 96.9 to 76.2 kWh. Other `solar_position` methods and runs
  without a `horizon_profile` are unchanged.
- The optimizer's discrete repair keeps candidates inside the configured
  bounds ([#158](https://github.com/Str4vinci/breos/issues/158)). It rounded
  modules and battery kWh to integers and tilt and azimuth to 5° with no bound
  check, so 62.9° became 65° under a 63° `max_tilt_deg`, and 4.6 kWh became
  5 kWh under a 4.9 kWh `max_battery_kwh`. A value that rounds past a bound now
  takes the grid point just inside it. **Pareto fronts change for runs whose
  `max_modules`, `max_battery_kwh` or `max_tilt_deg` is off the grid.** On the
  bundled Porto PVGIS TMY with the example config on the steady-state basis,
  `max_tilt_deg = 24`, `max_battery_kwh = 4.9`, 20 candidates for 10
  generations and seed 1, develop evaluated 38 of 200 candidates at 5 kWh and
  1 at 25°, and returned 6 of 20 Pareto designs at 5 kWh. Now none leave the
  bounds. Bounds on the grid, including `max_tilt_deg = "adjust"`, are
  unchanged.
- The Monte Carlo summary says how many runs paid back
  ([#160](https://github.com/Str4vinci/breos/issues/160)). A run that never
  pays back within the horizon has no payback year, and the summary dropped it
  without saying so. Nine runs that never paid back and one that paid back in
  year five gave a payback summary of five years at every statistic. Each
  summary entry now gives `count`, the runs its statistics cover, and
  `n_runs`. `payback_year` and `payback_year_interpolated` also give
  `payback_probability`, and they are kept with only these counts when no run
  pays back; they used to be left out. The CLI table shows the run count per
  metric and prints the share that paid back. Reported statistics do not
  change. On the example `montecarlo.toml` config with Porto Open-Meteo
  weather, a 10-year horizon, seed 42 and 40 runs, the interpolated payback is still
  9.69-9.90 years from p5 to p95, and the summary now adds that 27 of the 40
  runs (67.5%) paid back. `run_montecarlo` also rejects load-scale bounds
  that would make demand negative: a negative or non-finite `min_load_scale`,
  a `max_load_scale` below `min_load_scale`, and a non-finite
  `load_uncertainty`. `max_load_scale=-1` used to run with negative demand.
- A leap-year `start_date` runs instead of failing after validation
  ([#170](https://github.com/Str4vinci/breos/issues/170)). The PVGIS fetch
  rejected leap sample years, because a TMY has 8,760 hours, so
  `App({"start_date": "2028-01-01", ...})` constructed and then failed in
  `simulate()`. `fetch_tmy_weather_data` now fetches a leap year on the
  preceding year's calendar and restamps it, and `remap_tmy_year` does the
  same for local TMY files. Both give the weather a 29 February copied from 28
  February, which is what the load profile already did, and record it in the
  weather metadata as `leap_day`. The new `fill_leap_day` does the copy.
  Non-leap years are unchanged. A 2028 Porto run with 8 modules and 5 kWh
  yields 19.4 kWh more PV than 2027, from the extra day.
- External load profiles of the wrong length raise instead of being repeated
  or cut ([#171](https://github.com/Str4vinci/breos/issues/171)).
  `load_profile` places rows on the calendar by position, and used to repeat a
  short file or truncate a long one without a message. The E-REDES 15-minute
  exports end with a blank `,,,` row, so a 2024 run saw 35,041 rows, skipped the
  leap-day insertion, and repeated the file: 29 February took 1 March's load,
  the rest of the year ran a day early, and 31 December took 1 January's load.
  Fully blank rows are now dropped, and a profile must then have exactly one
  common or leap year of rows at its resolution (8,760 or 8,784 hourly; 35,040
  or 35,136 at 15 minutes). A leap-year file on a common-year run drops its
  29 February instead of losing 31 December. Profiles are also checked when
  they load: values must be finite and non-negative, and a timestamp column,
  when present, must parse on every row and step evenly, so a local-clock file
  with a DST gap, or one malformed stamp, raises.
  E-REDES profiles 4, 5, and 6 select their own `BTN A/B/C - Wh` column by exact
  name; profile 6 used to fall back to the first `BTN` column, which is BTN A.
  **Results change for leap-year runs on the E-REDES 15-minute file.** On
  Porto 2024 with profile 6, 10 modules, and 4,000 kWh/yr, the load at each
  step moves by 2.6% on average (5.1% for BTN A). Grid import rises by 0.54 kWh
  (+0.02%) without a battery and falls by 0.45 kWh (−0.04%) with 5 kWh, and
  NPV moves by −€2.23 and +€0.71. Hourly E-REDES runs, common-year runs, and
  the bundled profiles are unchanged.

- PV weather input with gaps, at the wrong resolution, or without air
  temperature or wind speed raises instead of being repaired
  ([#172](https://github.com/Str4vinci/breos/issues/172)), the PV-side
  counterpart of #151 and #153. The PV model filled every simulation step from
  the nearest weather row, so weather with June removed gave June zero PV,
  a truncated file shortened the year, and 15-minute weather run at
  `freq="h"` was thinned to hourly, all without a message. Weather must now
  step evenly at `freq` from its first row to its last. A missing air
  temperature or wind speed column used to become 25 °C and 1 m/s, and a NaN
  air temperature a 25 °C cell; both now raise, and the message shows how to
  add a constant column explicitly. Battery temperature in `"weather"` mode
  raises the same way when the weather has no temperature column; a fixed
  `battery_temperature` is the explicit alternative. Weather files whose
  timestamps have no timezone are still read as UTC, but now log a warning,
  unless their metadata sidecar records the timezone, as files BREOS writes
  do. Results for complete, regular weather with both columns are unchanged.

- The optimizer's steady-state scoring uses the same horizon, PV degradation,
  and battery degradation engine as projected scoring
  ([#212](https://github.com/Str4vinci/breos/issues/212)). Steady-state NPV
  read `financials.project_lifespan` and `financials.pv_degradation_rate`,
  while projected scoring reads `simulation.years_projection` and
  `pv.degradation_rate` first, so the `SteadyState_*` diagnostics next to
  `Projected_*` could rest on another horizon. Both now resolve through one
  helper. The steady-state simulation also ignored `battery.degradation_engine`
  and `blast_model`, so it always ran native aging, and ran even with an
  invalid `blast_model`. It now uses the configured engine, and
  `SolarDesignProblem` validates both keys when it is built, on either basis.
  PV-only candidates run native aging on both bases: a projected BLAST
  optimization used to raise on every 0 kWh candidate. **Steady-state
  results change for configs whose key pairs disagree, including a
  `years_projection` set without `project_lifespan` (default 20), and for
  BLAST configs.** On synthetic test weather with 8 modules and 5 kWh, a
  config with 3 years / 10% for projected and 2 years / 2% under `financials`
  moves steady-state NPV from −€5,648.44 to −€5,172.08. With BLAST
  `nmc_gr_50ah_b1` over 20 years, steady-state grid independence moves from
  69.90% to 70.10% and NPV from −€1,547.61 to €1,374.77. Projected results
  are unchanged, apart from 0 kWh BLAST candidates, which now run. The example
  optimization config sets both pairs equal and uses native aging, so it is
  unaffected. The steady-state basis was removed later in this release (see
  Removed); of this fix, 0.7.0 keeps the shared horizon resolution and the
  0 kWh candidates of a projected BLAST optimization, which now run.

- EPW weather records its radiation time basis
  ([#213](https://github.com/Str4vinci/breos/issues/213)). EPW radiation is
  energy over the hour that ends at each record, and pvlib labels that hour at
  its start, but `read_epw_file` recorded neither fact. The 15-minute
  clear-sky resampling therefore evaluated each hour at its label rather than
  its midpoint, `solar_position = "weather"` raised on EPW input, and the
  metadata was attached after resampling, which lost the resampling
  provenance. `read_epw_file` now records `radiation_time_basis =
  "interval_mean"` and `timestamp_label_basis = "left"` before resampling.
  **Results change for 15-minute EPW weather.** On a synthetic clear-sky EPW,
  the mean error against the true 15-minute GHI falls from 27 to 1.6 W/m². On
  the Amsterdam IWEC file with 10 modules, annual 15-minute GHI rises by 0.64%
  and DC by 0.92% (4,425.96 to 4,466.35 kWh), with steps moving by up to
  71 W/m². Hourly EPW runs with the default solar position are unchanged.

- Aligned simulation inputs carry their own resolution, and `PV_Production`
  has one definition ([#214](https://github.com/Str4vinci/breos/issues/214)).
  `simulate_energy_balance_summary(aligned=...)` converted power to energy with
  its `freq` argument, default `"h"`, so an aligned 15-minute input reported
  96 kWh of load where it had 24 kWh. `AlignedSimulationInputs` now stores
  `freq`, runs on aligned inputs use it, and a `freq` that disagrees raises
  `ValueError`; `with_pv_only_chain` does the same. App and Monte Carlo passed
  `freq` explicitly and are unchanged. Without an inverter rating,
  `PV_Production` counted DC sent to the battery at the inverter efficiency;
  with one, at its DC value. All three copies (scalar, vectorised PV-only,
  and numba) now use `PV_DC − PV_DC_Curtailed − PV_Direct_Inverter_Loss`, which
  equals AC to load and export plus DC to the battery, and the kernel's
  `cap_wh_is_infinite` argument is gone. **`PV_Production`, `Total PV [kWh]`,
  and the returned total PV change for unrated runs with a battery.** On the
  48-hour golden fixture (3 kWh), total PV rises from 22.272 to 22.473 kWh
  (+0.90%). App, Monte Carlo, and `SolarDesignProblem` results are
  unchanged: the App always rates the inverter, and the optimizer scores
  from the AC ledger even with `dc_ac_ratio = 0`.

- `apply_terrain_horizon_profile` accepts `float32` and integer irradiance
  columns ([#210](https://github.com/Str4vinci/breos/issues/210)). Open-Meteo
  data arrives as `float32`, and pandas 3 raised `TypeError` when the shaded
  `float64` GHI was written back. A float column now keeps its dtype,
  including the nullable pandas `Float32` and `Float64`, and an integer
  column is widened to `float64` (nullable `Int64` to `Float64`). Missing
  nullable values count as zero irradiance, like `NaN`. Results for `float64`
  weather, which is what the App passes, are unchanged.

- Two plotting defects ([#219](https://github.com/Str4vinci/breos/issues/219)).
  `plot_validation_multi_system` called `plt.cm.get_cmap`, which matplotlib
  3.11 removed, and now uses the colormap registry. `plot_cell_temperature`
  drew months without data at 0 °C; they are now gaps.

- `load_results` and the plotting functions read result CSVs from a run in a
  DST zone, and `load_results` accepts a path-like
  ([#216](https://github.com/Str4vinci/breos/issues/216)). Such a CSV mixes UTC
  offsets, and pandas 3 refused to parse it as one column, so
  `load_results` and nine plotting call sites raised. They now parse it on
  the results' own wall clock through `utils.local_datetime_index`, and the
  energy plots take their step length from the rows' UTC instants. Because
  the wall-clock index repeats an hour in autumn, `load_results` also keeps
  those instants in a `Datetime_UTC` column for a file with mixed offsets,
  so its output can go straight to the plots. `plot_battery_soh_timeseries` reads `start_date` and `end_date` on the
  results' clock; with a timezone-aware index they used to raise. Results
  are unchanged.

- `apply_terrain_horizon_profile` finds irradiance under the same names as
  the resampler and the PV model
  ([#211](https://github.com/Str4vinci/breos/issues/211)), so BREOS's own
  Open-Meteo output (`shortwave_radiation`, `direct_normal_irradiance`,
  `diffuse_radiation`) no longer raises there. The three copies of the alias
  list are now one, `breos.utils.IRRADIANCE_COLUMN_ALIASES`, matched without
  regard to case. Results are unchanged.

- Provenance records what the model did
  ([#215](https://github.com/Str4vinci/breos/issues/215)). A 15-minute App
  run kept `input_resolution`, `output_resolution` and the resampling method
  out of `provenance.weather`, because App wrote the pre-resampling metadata
  back over the resampler's. With no `pv_module` set,
  `provenance.resolved_config.pv_module` and the CLI dry run recorded the
  module's display name, which App rejects; they now record its catalogue key,
  so the recorded config replays to the same result. Monte Carlo now records
  the solar-position method and offset the PV model applies: `"Mid-Interval"`
  used to be recorded with a 0-minute offset while 30 minutes were applied
  at hourly resolution. Simulated numbers are unchanged.

- An optimizer result run with early stopping pickles
  ([#217](https://github.com/Str4vinci/breos/issues/217)). The early-stopping
  termination was a local class, so `details["pymoo_result"]` could not be
  pickled.

- Two PV API gaps ([#220](https://github.com/Str4vinci/breos/issues/220)).
  When every array in `calculate_multi_array_production_breakdown` is empty,
  the zero result now uses the time grid a non-empty array uses; it kept the
  weather's own index, so hourly weather at `freq="15min"` gave hourly
  zeros. A negative module count raises instead of being skipped.
  `calculate_pv_production_ac` accepts and forwards `loss_overrides`, like
  every other production entry point. App results are unchanged.

- Payback has one rule across the library, the plots and the tools
  ([#218](https://github.com/Str4vinci/breos/issues/218)). The new
  `economics.find_payback_year_interpolated` interpolates where cumulative
  discounted savings first turn positive, the rule `find_payback_year`
  already used, scaled by the spacing between the two years; Monte Carlo
  and the optimizer each had a private copy of it, and `plot_breakeven`, `plot_breakeven_comparison`,
  `tools/compare_results.py` and `tools/batch_compare_locations.py` had
  three more rules. `create_cost_plots` uses `find_payback_year`. The Monte
  Carlo payback distribution and CDF plot `payback_year_interpolated` instead of
  the integer year, so a run that pays back at 4.2 years is binned at 4.2,
  not 5. `plot_breakeven_comparison` now marks a design that pays back in
  its first row. `format_years_months` in `breos.utils` replaces two copies
  of the "4y 2m" formatter. The interpolator Monte Carlo and the optimizer
  used counted zero savings as payback; it no longer does, which changes
  `payback_year_interpolated` only when cumulative savings land on exactly zero.
  Reported App, Monte Carlo and optimizer numbers are otherwise unchanged.

- Three small fixes from the 0.7 audit
  ([#175](https://github.com/Str4vinci/breos/issues/175)). The CLI reports a
  missing optional extra (such as Numba for `execution_backend = "numba"`) as
  an error line instead of a traceback. A carried resistance growth of 0.0,
  which a replaced pack starts from, is used as given: it was read as "not
  supplied" and replaced by `BatteryConfig.initial_resistance_growth`, so
  a direct API caller chaining years restarted the new pack at the old
  pack's resistance. App, Monte Carlo and the optimizer use a configured
  value of 0 and are unchanged. Monte Carlo summaries leave out infinite
  values as they do NaN, so an infinite LCOE no longer makes the mean
  infinite and the spread NaN; `count` shows how many runs remain.
- The CLI writes only standard JSON
  ([#175](https://github.com/Str4vinci/breos/issues/175)). Python's
  `json.dumps` writes NaN and infinity as `NaN` and `Infinity`, which are not
  JSON, so strict parsers (`jq`, JavaScript, most non-Python readers) rejected
  a `run` result with an infinite LCOE, a sweep summary, or a Monte Carlo
  summary and provenance file holding such a value. An undefined metric or
  summary statistic is now written as `null`, and every JSON output is
  written with `allow_nan=False`, so any other non-finite number fails with
  an error line instead of producing an invalid file. `breos.io` gains
  `nonfinite_to_none`, which does this conversion. The Monte Carlo
  `max_load_scale` must now be finite: `inf` passed the check and was
  written to the provenance file as `Infinity`. Leave it unset (`None`) for
  an unbounded load scale, as before. The sweep CSV still spells an
  undefined value `inf`, and numbers are otherwise unchanged.

- Four more findings from the 0.7 audit
  ([#175](https://github.com/Str4vinci/breos/issues/175)) are fixed.
  - Importing `breos.plotting`, and resetting it with
    `set_presentation_mode(False)`, no longer switches Matplotlib's
    process-wide backend to Agg.
  - A battery replacement is booked at the end of the interval flagged in
    `Battery_Replaced`, the last one the old pack ran, instead of at its
    start. The within-year replacement fraction is now `(step + 1) / n_steps`,
    in `(0, 1]`. **This changes** several reported financial values in the
    hourly App golden by €0.01.
  - `PVModuleParams` rejects non-finite or nonphysical datasheet values,
    requires `T_Pmax_pct < 0`, and checks that `Mpp` matches `Vmp * Imp`
    within 2%. The checks run on construction and on every field assignment,
    and a rejected assignment leaves the module unchanged. To move the STC
    point further than 2% in one go, use
    `dataclasses.replace(module, Mpp=..., Vmp=..., Imp=...)`. `alpha_sc`,
    `beta_voc`, and the new `gamma_pmp_effective` are read-only properties
    computed from the current fields, so they stay current after in-place
    edits, `dataclasses.replace`, a `dataclasses.asdict` round trip, copies
    and pickles. Before, `replace(module, T_Pmax_pct=...)` kept the old
    power coefficient. See Changed for what `gamma_pmp` now holds.
  - The PV-only Monte Carlo cache records the PV array and inverter settings
    it was built for, and a mismatched inverter raises at simulation time. It
    keeps read-only copies of the PV input and the conversion arrays, so the
    caller's arrays stay writable. Load-only scaling keeps the cache and PV
    scaling clears it. Storing the PV input adds a fourth array per weather
    and project year pair, so a study now skips the cache from three quarters
    of the size it did before.
- PV module age is counted at the start of each simulated year everywhere
  ([#175](https://github.com/Str4vinci/breos/issues/175)). Year 1 has no
  degradation and year `n` is degraded by `n - 1` full years, compounded.
  App, Monte Carlo, the optimizer and the economics projection already did
  this, but the `breos.solar` production functions added half a year to
  `current_year - start_year`. A direct call at `current_year == start_year`
  lost 0.25% at the default 0.5%/year, and a module `N` years old was
  degraded for `N + 0.5` years where App uses `N`. **Results change only for
  direct `breos.solar` calls that pass both `current_year` and `start_year`
  with a nonzero `degradation_rate`.** At 0.5%/year their DC output rises by
  0.25% at every age: age 10 is scaled by 0.9511 instead of 0.9487. A
  `current_year` before `start_year` now raises `ValueError` instead of
  adding production. App, Monte Carlo and optimizer results are unchanged.
  The convention is documented under Module aging on the PV API page.
- Payback is the sustained discounted payback within the simulated period
  ([#175](https://github.com/Str4vinci/breos/issues/175)): the earliest time
  cumulative discounted savings reach zero or above and stay nonnegative to the
  end of the horizon. `find_payback_year` and `find_payback_year_interpolated` now
  start the savings at year 0 with minus the investment, taken from
  `attrs["total_investment"]` or, for a projection read back from CSV, from the
  first row of the system cost; both accept an optional `initial_investment`.
  The fractional value interpolates between years 0 and 1 too, so a system
  that pays back after 0.21 years reports 0.21 instead of 1.0. A system whose
  savings turn positive and then negative again after a battery replacement
  pays back at the later recovery, or not at all if the savings end negative;
  it used to report the first crossing. Savings of exactly zero that hold to
  the horizon count as payback. The integer year follows the same rule, and
  the projection's `attrs["payback_year"]` comes from `find_payback_year`.
  **Results change** for App, Monte Carlo and optimizer runs whose savings dip
  below zero after first turning positive, or reach exactly zero; in addition,
  `payback_year_interpolated` and `Projected_Payback_Year_Interpolated`
  change for runs that pay back within the first year. Other runs, and the
  App golden baseline, are unchanged. The break-even plots mark a first-year payback
  from the year-0 investment and widen the axis to show it. Both functions
  raise `ValueError` when the years, the savings or the investment contain
  NaN or infinite values, instead of reporting NaN or a false crossing.
- Three small fixes from the 0.6.2 audit
  ([#161](https://github.com/Str4vinci/breos/issues/161)).
  `cost_analysis_projection` matches yearly rows to projection years by their
  `Year` labels instead of by position, so rows in a different order give the
  same projection; labels that are not exactly 1 through the projection length
  raise. App results report an undefined LCOE, such as a run with 100% PV
  losses, as `null` instead of `Infinity`, so they pass
  `json.dumps(..., allow_nan=False)`. `load_weather` no longer falls back to a
  historical file that does not cover the requested years, and raises the new
  `AmbiguousWeatherError`, a `ValueError`, when several files match instead of
  taking whichever the directory listed first. **An App run whose `weather/`
  directory holds two TMY files for its location preset now stops** with the
  candidates and asks for `weather_source`. With one file, App results are
  unchanged.
- A Monte Carlo `weather_file` without a `date` column, such as a PVGIS TMY,
  now stops with an error that names the missing column instead of a bare
  `KeyError: 'date'`.

### Removed
- `resample_to_15min(..., preserve_irradiance_energy=...)`,
  `MonteCarloSettings.preserve_irradiance_energy`, the `[montecarlo]` key
  and `--preserve-irradiance-energy`. Use the top-level App
  `irradiance_resampling` key / `--irradiance-resampling`, or the function's
  `irradiance_resampling` argument, with `"auto"`, `"clear_sky"` or
  `"clear_sky_energy_conserving"` (#354).
- The package root now exposes only the public non-module symbols listed in
  `breos.__all__`; import battery helpers, constants, repair events, catalogue
  values, and weather utilities from their owning modules (`breos.battery`,
  `breos.constants`, `breos.io`, `breos.pv_modules`, `breos.utils`, and
  `breos.weather`). Top-level plotting compatibility attributes are removed;
  import plotting functions from `breos.plotting`. `breos.App` and every
  declared `__all__` export remain available.
- Remove `BatteryModelProfile.operating_defaults`, the matching discovery
  JSON field, and serialized `model_profile.operating_defaults` metadata.
  Profiles never supplied operational defaults and the field was always
  empty.
- Remove the exact-alias CO2 fields `co2_avoided_year1_kg` and
  `co2_avoided_total_kg`; read existing `co2_avoided_total_year1_kg` and
  `co2_avoided_total_lifetime_kg` respectively.
- Remove top-level `pv_production_kwh`, monthly/yearly `pv_kwh`, shared annual
  `Legacy_PV_Production_kWh`, and Monte Carlo `mean_pv_production_kwh`.
  Readers can use the existing `usable_ac_system_production_kwh`, annual
  `PV_Production_kWh`, and `mean_usable_ac_system_production_kwh`. The App PV
  values have different definitions; dispatch and retained usable-AC values
  do not change. The timestep ledger's `PV_Production` remains.
- `breos.optimization.DEFAULT_PROJECT_LIFESPAN`, with no deprecation period.
  Nothing read it: the optimizer's horizon comes from
  `simulation.years_projection` or `financials.project_lifespan`, and
  defaults to the same 20 years.
- **`breos.optimize_tilt` and `breos.optimize_battery_size`**, with no
  deprecation period. Nothing called them, and `OptimizationResult` stays. For
  a one-dimensional sweep over tilt or battery size, run `breos sweep` over
  the App key, which prices and projects every point; for a joint search, use
  `optimize_system_multi_objective`.
- **The `results_dir` argument of `optimize_system_multi_objective` and
  `SolarDesignProblem`**, with no deprecation period. It was stored and never
  read. It was the fourth positional argument, so every argument after
  `config` is now keyword-only: a call that passed `results_dir`, `pop_size`
  or a later argument by position raises `TypeError` instead of silently
  binding the next value, and must name them, as in
  `optimize_system_multi_objective(weather, load, config, pop_size=40)`.
- **`breos.calculate_lcoe`**, with no deprecation period. Nothing in BREOS
  called it. The `lcoe_per_kwh` that App, Monte Carlo and the optimizer
  report comes from `calculate_lcoe_from_projection`, which stays. For a
  real-terms LCOE, run the projection with `inflation_rate = 0`, no
  `om_escalation` and a real `discount_rate`; the two functions agreed there
  for a run without a battery replacement, which `calculate_lcoe` left out.
- **`breos.calculate_co2_savings`**, with no deprecation period. Nothing in
  BREOS called it after the projection took over the lifetime CO2.
  `calculate_co2_projection` gives the same kg values per year; pass
  one-element arrays for a single year, pass the export
  (`total_pv_kwh - self_consumed_kwh`) rather than the self-consumption, and
  pass `grid_shift_kwh` as `yearly_grid_shift_kwh`. Read the
  `CO2_Avoided_*_kg` columns and divide by 1000 for tonnes; the intensity is
  in `CO2_Avoided_CI_gCO2_kWh`, and its kind in `CO2_Avoided_CI_Type`. The
  projection's `Grid_CI_gCO2_kWh` column, a copy of
  `CO2_Avoided_CI_gCO2_kWh`, is gone too. No result carried either
  intensity copy: the cost projection, App, Monte Carlo and optimizer
  outputs never did.
- **The first-year input shape of `cost_analysis_projection`**, with no
  deprecation period. Given a per-step results frame and no year rows, it
  estimated later years from year 1 at a fixed self-consumption ratio; App,
  Monte Carlo and the optimizer all pass simulated year rows. The year rows
  are now the first argument, `cost_analysis_projection(yearly_summary_df,
  costs, num_years, ...)`, and `results_df`, `degradation_rate` and `freq`
  are gone. Every argument after `discount_rate` is keyword-only. A call
  such as `cost_analysis_projection(None, costs, yearly_summary_df=rows)`
  becomes `cost_analysis_projection(rows, costs)`; a per-step frame or an
  empty table raises `ValueError`. With the path go
  `breos.economics.replacement_fraction_by_year` and
  `breos.economics.system_ac_production_power` with its
  `SYSTEM_AC_PRODUCTION_COLUMNS`; for usable AC production, sum
  `PV_AC_To_Load`, `PV_Origin_Battery_AC_To_Load` and `PV_AC_Export`.
- **The `production_column` argument of `calculate_lcoe_from_projection`**,
  with no deprecation period, and its inference of the investment from the
  first projection row. It reads `PV_Production_kWh`, and takes the
  investment from `total_investment` or the projection's
  `attrs["total_investment"]`, which `cost_analysis_projection` records;
  without either it raises `ValueError`. A projection read back from CSV has
  no attrs, so pass `total_investment`.
- **The optimizer config aliases `T_Pmax`, `T_Voc` and `T_Isc` in
  `pv.params`, and the `optimization.algorithm` key**, with no deprecation
  period. Name the coefficients `T_Pmax_pct`, `T_Voc_pct` and `T_Isc_pct`,
  as `PVModuleParams` does. `algorithm` accepted only `"nsga2"`, which is
  the only search; remove the key. Both now raise as unknown keys, and the
  example `configs/optimization/projected-optimization.toml` drops
  `algorithm`.
- **`breos.io.export_cost_analysis`, the `extra_metrics` argument of
  `export_summary`, and `breos.utils.get_steps_per_day` and
  `get_steps_per_year`**, with no deprecation period. Nothing called them.
  Write a cost projection with `write_cost_projection`, which writes
  `cost_projection[_<scenario>].csv`, or with `DataFrame.to_csv` for another
  name, or `to_csv(path, sep="\t", index=False)` for the old `txt` format. Add a summary
  field as a column of the summary DataFrame before calling
  `export_summary`, and use `round(24 / get_hours_per_step(freq))` for steps
  per day. The private
  `breos.io._economics_summary_metrics` is gone with them.
- **`breos.resample_tmy_to_15min` and the `freq` argument of
  `fetch_tmy_weather_data`** ([#164](https://github.com/Str4vinci/breos/issues/164)),
  with no deprecation period. `fetch_tmy_weather_data` now always returns the
  hourly PVGIS data; for 15-minute steps, pass them to `resample_to_15min`, as
  App and Monte Carlo already do. The TMY wrapper also kept only the
  irradiance, temperature, humidity and wind columns, capped relative
  humidity at 100% and tagged its output's weather provenance with
  `irradiance_resampling_method = "makima_clear_sky"`; `resample_to_15min`
  keeps every numeric column and records the method it used, such as
  `"makima"`. A call to `fetch_tmy_weather_data` that passed `timezone`,
  `save_to_file` or `use_horizon` by position must name it. Results are
  unchanged.
- **`breos.select_random_year_and_replace_datetime`**, with no deprecation
  period. Nothing called it. `preload_weather_by_year` reads the same complete
  years, keyed by year; draw a key from a seeded `numpy.random.Generator` to
  pick one.
- **`breos.align_load_to_pv`** ([#164](https://github.com/Str4vinci/breos/issues/164)),
  with no deprecation period. It re-stamped the load onto the PV index by
  position and ignored timezones. `simulate_energy_balance` aligns load and PV
  by UTC instant itself, so pass both series to it unaligned. The optimizer
  stopped calling it in 0.3.4.
- **The `num_years` argument of `load_profile`**, with no deprecation period.
  Every caller passed 1, and `load_profile` now always returns one calendar
  year. A call that passed `rlp_directory` or `timezone` by position must name
  them.
- **`breos.InverterConfig`, `breos.INVERTER_PRESETS` and
  `breos.get_inverter_preset`**, with no deprecation period. Nothing in BREOS
  built an `InverterConfig` or read one. With the class go its methods
  `size_from_pv` and `get_cost`; its fields `cost_per_kw_simple` and
  `cost_per_kw_hybrid`, a third copy of the cost presets' inverter prices;
  and the datasheet fields `max_dc_voltage_v`, `max_dc_power_w`,
  `min_mppt_voltage_v`, `max_mppt_voltage_v`, `startup_voltage_v`,
  `max_strings_per_mppt`, `max_input_current_per_mppt_a` and
  `max_short_circuit_current_per_mppt_a`, added in 0.5.0 as groundwork for
  string-aware validation, with their checks. App sizes the inverter from
  `inverter_loading_ratio` or `inverter_ac_rating_kw` and prices it with the
  `inverter_cost_per_kw_hybrid` and `inverter_cost_per_kw_simple` cost keys.
  `calculate_dc_ac_power`, `dc_power_for_ac_output` and
  `InverterConversionResult` stay.
- **The `verbose` argument of the PV production functions**, with no
  deprecation period: `calculate_pv_production_dc`,
  `calculate_pv_production_breakdown`, `calculate_pv_production_dc_tracking`,
  `calculate_pv_production_tracking_breakdown`, `calculate_pv_production_ac`,
  `calculate_multi_array_production` and
  `calculate_multi_array_production_breakdown`. Nothing passed `True`, which
  printed the annual total; sum the returned series instead. A call that
  passed a later argument by position must name it.
- **Unused arguments of three functions**, with no deprecation period:
  `non_negative_cols` of `resample_to_15min`, `temp_ref` of `fit_cec_params`,
  and `start_time`, `end_time` and `freq` of
  `build_battery_temperature_series`. `resample_to_15min` still clips the
  solar and wind columns at zero; a call that passed a later argument by
  position must name it, or `resample_to_15min(df, "makima", None, 41.1, -8.6)`
  now reads `41.1` as the longitude. `fit_cec_params` fits at 25 °C, the
  reference temperature at which `calcparams_cec` reads the parameters and
  the fit normalises gamma, so another value gave inconsistent parameters.
  `build_battery_temperature_series` now requires `temp_config` and `index`,
  which every caller passed. The `fit_cec_params` docstring no longer says
  that `celltype` is unused: it selects the empirical starting guess.
- Optimization config keys that nothing read now raise
  ([#181](https://github.com/Str4vinci/breos/issues/181)): `[load]`,
  `simulation.weather_file`, the
  top-level `name` and `execution_backend` (pass `execution_backend` to the
  function), and the undocumented `[pv_specs]` table, which duplicated
  `pv.params`. The example `configs/optimization/projected-optimization.toml`
  drops them. An inline module in `pv.params` must state `Mpp`, `Vmp`, `Imp`,
  `Voc` and `Isc`; they used to default to one 550 W module's values, and it
  can no longer be named by `pv.module` or `pv_module` too, which was ignored.
  Values the optimizer used to coerce or clamp now raise: a numeric string
  for `constraints.max_tilt_deg`, a whole-number key given as a fraction,
  `early_stop.period`, `min_gen` below 1 or `n_skip` below 0, a string
  `early_stop.ftol`, a negative cost, a non-boolean
  `battery.enable_replacement` or `constraints.enforce_zeb`, and a maximum
  tilt below `constraints.min_tilt_deg`. `evaluate_projected_design` now refuses
  `optimization.objective_basis = "steady_state"`, as the search does.
- Replacement money left the physics layer (ADR 0003 E4,
  [#183](https://github.com/Str4vinci/breos/issues/183)).
  `BatteryConfig.replacement_cost` is removed, and `BatteryConfig` no longer
  prices a pack at a built-in 500 per kWh. `simulate_energy_balance` returns
  a five-tuple, `(results_df, total_pv, summary_df, n_replacements,
  degradation_df)`, without the old fourth element `total_replacement_cost`;
  with `return_degradation_state=True` the state is the sixth. The per-step
  `Replacement_Cost` column is now `Battery_Replaced_Capacity_Wh`, the nominal
  capacity swapped in at that step, and the summary row's `Replacement_Cost`
  is `Replaced_Capacity_kWh`. `SimulationSummary`
  replaces `total_replacement_cost` with `replaced_capacity_wh`, and
  `cost_analysis_projection` drops its `total_replacement_cost` argument: it
  computes the total and always sets `attrs["total_replacement_cost"]`.
  The optimizer's private `_replacement_event_cost` is gone; use
  `breos.economics.replacement_event_cost`.
- Removed four per-step result columns that repeated another under a second
  name (ADR 0002 A9). Read `PV_AC_Export` for
  `Sell_To_Grid`, `PV_DC_Curtailed` for `PV_Curtailment`, `Standby_Loss` for
  `Battery_Standby_Loss`, and `PV_Origin_Battery_AC_To_Load` for
  `Battery_AC_To_Load_PV`. The year-row names, such as `Export_kWh` and
  `Battery_Standby_Loss_kWh`, are unchanged, and so is every value.
- Removed the optimizer's `costs.panel_wp` override. It priced the steady-state
  CAPEX at a nominal wattage instead of the selected module's rating, so the
  optimizer carried two CAPEX figures for one design: this is how the budget
  constraint passed designs over budget in
  [#157](https://github.com/Str4vinci/breos/issues/157). The App never accepted
  the key. CAPEX is now always priced at the selected module's `Mpp`, and a
  config that still sets `costs.panel_wp` raises `ValueError` rather than being
  silently ignored. Results are unchanged for configs without it, which
  includes every bundled config and the upcoming publication's.
- Removed the reproduction tooling for the upcoming publication:
  `validation/article1/`, `run-logs/`, `tools/revision/`,
  `tools/validation/recovery/`, the eight `tools/*article1*.py` drivers, and
  their tests. They are preserved in the
  [BREOS 0.6.2 archive](https://doi.org/10.5281/zenodo.22938914); reproduce the
  published numbers from that release. No engine behaviour changes.
- Removed the finished 0.4.x, 0.5.x, and 0.6.x delivery plans and the
  third-party wrapping proposal from `design/architecture/`. The wrapping
  idea stays open as [#11](https://github.com/Str4vinci/breos/issues/11).
- The "Year 1 PV degradation" stage (`year_1_degradation`) of the App
  `pv_loss_waterfall` ([#175](https://github.com/Str4vinci/breos/issues/175)).
  Year 1 has no degradation, so the stage was always 0 kWh.
  `pvwatts_static` is now the last stage and equals
  `energy_balance.pv_dc.generation_kwh`. Consumers that look the stage up by
  key, or index `stages[6]`, need updating. No other value changes.
- Stopped tracking the generated autosummary stubs under `docs/api/generated/`,
  which Sphinx rebuilds on every run.
- **Numeric load-profile keys and the aliases `h0`, `default` and `crest`**
  ([#182](https://github.com/Str4vinci/breos/issues/182)), with no
  deprecation period. `"1"` is `demandlib_h0`, `"4"`/`"5"`/`"6"` are
  `eredes_btn_a`/`_b`/`_c`, `"7"` is `bdew_h0` and `"8"` is `ree_2.0td`; the
  error names the replacement. `crest` loaded the demandlib H0 profile under
  the name of a different model; use `custom` for a CREST export. The 0.6.2
  reproduction bundle for the upcoming publication uses the numeric keys and
  stays valid on its own release.
- `breos.load_profiles.PROFILE_FILES`, `PROFILE_FILES_15MIN`,
  `PROFILE_FILE_NATIVE_FREQ`, `PROFILE_NAMES`, `PROFILE_ALIASES` and
  `EREDES_COLUMNS`. Read `PROFILES` instead. `breos list load-profiles` drops
  its `aliases` field and gains `files` and `requires_load_profile_file`.
- **The steady-state optimizer scoring basis and `calculate_financials`**
  ([#179](https://github.com/Str4vinci/breos/issues/179)), with no
  deprecation period. `optimization.objective_basis = "steady_state"` scored a
  candidate on one simulated year, with NPV from `calculate_financials` and
  battery replacements extrapolated from the year-one SOH loss. Candidates are
  now scored over the projected lifetime only, and a config that still sets
  `"steady_state"` raises `ValueError`; `"projected"` stays accepted. The
  default projected scoring also ran that year-one pass on every candidate for
  diagnostics, so the `SteadyState_Grid_Independence_%`,
  `SteadyState_NPV_Eur` and `SteadyState_ZEB_Ratio` values and Pareto columns
  are gone, along with the private helpers `_year_one_soh_loss_pct` and
  `_estimate_battery_replacement_treatment` and the constants
  `DEFAULT_PANEL_WP` and `DEFAULT_OBJECTIVE_BASIS`.
  `SolarDesignProblem.projected_objectives` is gone too;
  `objective_basis` remains and is always `"projected"`. Projected results are
  unchanged bit for bit, and each candidate evaluation skips one simulated
  year: 22% faster on a three-year horizon and 4% on twenty years.
- The packaged `breos/data/configs/financials.json`, which nothing loaded and
  which said discount 0.05 against the App's 0.03 (ADR 0003 E6,
  [#186](https://github.com/Str4vinci/breos/issues/186)).
- `breos.plotting.plot_tariff_comparison` and `plot_tariff_comparison_manual`
  ([#186](https://github.com/Str4vinci/breos/issues/186)), with no
  deprecation period. Nothing called them, and they expected hand-built
  `Tariff`/`Net Cost` tables that BREOS never produced. Compare tariffs with
  `breos sweep` over the `[tariff]` table and read its year-1 money columns,
  or loop over `App` runs. The "Compare tariffs" recipe shows both, and
  `configs/examples/tariff-comparison.toml` is the CLI version.
- Re-exports and test-only helpers in the battery and degradation modules
  ([#186](https://github.com/Str4vinci/breos/issues/186)), with no
  deprecation period. Import `EXECUTION_BACKENDS` from `breos.execution`,
  not `breos.battery`, and `BlastExperimentalRangeWarning` and
  `BlastAgingHorizonWarning` from `breos.degradation.validation`, not
  `breos.degradation.engine`. A pytest `filterwarnings` entry such as
  `ignore::breos.degradation.engine.BlastExperimentalRangeWarning` now stops
  the test with an `AttributeError`; name `breos.degradation.validation`
  instead. `breos.degradation.results.build_degradation_summary` is gone:
  `build_degradation_summary_from_state` returns the same dict and reads the
  BLAST warnings from the carried lifecycle state. These are gone without a
  replacement: `breos.degradation.protocol.DegradationProvenance`,
  `resolve_degradation_provenance` and `warning_records_from_snapshot`;
  `apply_battery_profile_defaults` (from `breos.degradation.profiles` and
  `breos.app_config`) and `merge_battery_config_layers`, which merged an
  always-empty model-profile layer;
  `breos.degradation.engine.P1_BLAST_MODEL_KEYS`;
  `BlastWarningCollector.from_snapshot`, which only called the constructor;
  and the `warnings()` and `provenance()` methods of `DegradationLifecycle`
  and its native and BLAST adapters. `DegradationLifecycle` is no longer
  `runtime_checkable`, so `isinstance(x, DegradationLifecycle)` raises
  `TypeError`. These re-exports are gone; import them from
  `breos.degradation.profiles`: `CORE_BLAST_MODEL_KEYS` from
  `breos.degradation.engine`, and `BLAST_STATE_SCHEMA_VERSION` and
  `get_battery_model_profile` from `breos.degradation.protocol`.
  Configuration still resolves as user values over the global defaults.
  Results are unchanged bit for bit.
- **Plotting functions that nothing called**
  ([#186](https://github.com/Str4vinci/breos/issues/186)), with no
  deprecation period, from `breos.plotting` and the top-level `breos`
  namespace: `plot_validation_soh_comparison`, `plot_validation_residuals`,
  `plot_validation_parity`, `plot_validation_multi_system`,
  `plot_validation_degradation_split`, `plot_calendar_aging_sensitivity`,
  `plot_breakeven_two`, `plot_tilt_optimization`, `create_cost_plots`,
  `plot_azitilt_landscape_3d` and `monthly_graphs`. Use
  `plot_monthly_comparison` for `monthly_graphs`: it draws the same monthly
  PV, load, import and export bars, while `monthly_graphs` could put the
  wrong legend label on a bar when a column was missing. Use
  `plot_breakeven_comparison` for `plot_breakeven_two`. `plot_timeseries`
  drops its `title` argument, which it never drew. Every remaining plot
  draws the same figure as before.
- **The run-year Monte Carlo plots**
  ([#186](https://github.com/Str4vinci/breos/issues/186)).
  `plot_montecarlo_cost_overlay`, `plot_montecarlo_soh_overlay` and
  `plot_montecarlo_soh_traces` read `run_number`/`year` tables that BREOS
  never writes. They are gone with the branch of `plot_montecarlo_simulation`
  that called them. `plot_montecarlo_simulation` now takes the
  one-row-per-run table as its first argument,
  `plot_montecarlo_simulation(result.runs, results_directory)`. The unused
  `all_data` positional and the `full_df` keyword are gone. It no longer
  looks for `monte_carlo_results.csv`, `combined_results.csv` or
  `monte_carlo_degradation_details.csv` in the directory, and any other
  table raises `ValueError`. `plot_montecarlo_npv_distribution` and
  `plot_montecarlo_grid_independence_distribution` read only `npv_savings`
  and `mean_grid_independence_pct`. `breos montecarlo --plots` writes the
  same seven figures as before.
- **Unmaintained tools** under `tools/`: `batch_compare_locations.py`,
  `recalculate_economics.py`, `compare_results.py`, `azitilt_optimizer.py`,
  `validate_cec_fit.py` and `parity/bundle_compare.py`, with their tests.
  They kept their own cost fallbacks, year loops and config formats apart
  from the App's, read files that no runner writes, or, for
  `validate_cec_fit.py`, needed `nrel-pysam`, which BREOS no longer
  installs. `parity/bundle_compare.py` compared Monte Carlo cases with
  reference bundles that are not in the repository. Compare designs and
  orientations with `breos sweep`. `fetch_historical_weather.py` is gone
  too: `python tools/fetch_weather.py historical --location <key> --start
  <year> --end <year>` fetches the same Open-Meteo years for one location
  preset; add a new site with `tools/add_location.py` first.
- **`configs/base/`**. Its `costs`, `emissions`, `locations` and
  `electricity` files were copies of the packaged presets that no run read,
  and its `financials.json` had lost its packaged counterpart. `breos list`
  and the Packaged options page show the presets. `tools/add_location.py`
  now adds to `breos/data/configs/locations.json` in the checkout, where the
  `location` key finds it when BREOS runs from that checkout; regenerate the
  options page with `tools/generate_option_docs.py` afterwards. For a
  one-off site, set `location` to a latitude/longitude/timezone table.
  `tools/fetch_weather.py` reads the packaged presets. The packaged
  `breos/data/configs/electricity.json`, which nothing loaded, is removed as
  well ([#186](https://github.com/Str4vinci/breos/issues/186)), and so is
  the unread `electricity_cost_excl_vat` field of the packaged cost presets.
- **The `validation` and `location-tools` extras.** `validation` installed
  nothing. `location-tools` only served `tools/add_location.py`, which is not
  in the wheel; install `geopy` and `timezonefinder` to run it.
- **`plot_grid_independence_heatmap` and `plot_location_comparison_delta`**
  ([#186](https://github.com/Str4vinci/breos/issues/186)), with no
  deprecation period. They took hand-built pivot tables, and only the removed
  `tools/batch_compare_locations.py` built them. Use `plot_sweep_heatmap` on
  a `breos sweep` result, with `diff=` for the difference between two sweeps.
- **`plot_azitilt_landscape_2d` and `plot_azitilt_ew_1d`**
  ([#186](https://github.com/Str4vinci/breos/issues/186)), with no
  deprecation period. Only the removed `tools/azitilt_optimizer.py` called
  them. Use `plot_orientation_landscape` on a tilt × azimuth sweep, or on a
  tilt sweep of an east-west roof.
- **`plot_pareto_front_analysis`**
  ([#186](https://github.com/Str4vinci/breos/issues/186)), with no
  deprecation period. It read `Tariff`, `Detailed_Strategy` and
  `Consumption_kWh` tables that BREOS never produced. Use
  `plot_pareto_front` on the optimizer result or on a sweep.
- **Unused energy-balance arguments**
  ([#186](https://github.com/Str4vinci/breos/issues/186)), with no
  deprecation period. `simulate_energy_balance` and
  `simulate_energy_balance_summary` drop `results_directory`, which they never
  read, and `debug`, which only printed; `update_battery_soh_cyclewise`,
  `update_battery_soh_calendar`, `update_battery_resistance_cyclewise` and
  `update_battery_resistance_calendar` drop `debug` too.
  `update_battery_soh_cyclewise` also drops `nominal_energy_Wh`, which it
  discarded on entry. Every argument after `temperature_series`, and after
  the SOC series of `update_battery_soh_cyclewise`, is now keyword-only, so
  an old positional call raises `TypeError` instead of passing a capacity as
  `fec_cum` or a directory as `initial_fec`.
- **The extrema cycle counter**
  ([#164](https://github.com/Str4vinci/breos/issues/164)), with no
  deprecation period: `update_battery_soh_cyclewise(use_rainflow=False)`,
  and `detect_half_cycles_from_soc_series` and `detect_cycles_rainflow` from
  `breos.battery` and the top-level namespace. Nothing passed `False`, and it
  counted a different quantity, not a second estimate: 1.2 FEC for an SOC
  excursion that rainflow counts as 0.6. The energy balance counts cycles
  with the incremental rainflow counter in `breos.degradation.protocol`, and
  `update_battery_soh_cyclewise` always uses rainflow. Cycle dicts passed to
  `update_battery_resistance_cyclewise` must carry `count`, as every rainflow
  cycle does; a missing one used to be read as a full cycle. BREOS has no
  public replacement for the two detectors. To count cycles outside a
  simulation, call `rainflow.extract_cycles` on the SOC series directly,
  which is what `detect_cycles_rainflow` wrapped. The wrapper also built the
  dicts that `update_battery_resistance_cyclewise` takes: from each
  `(range, mean, count, i_start, i_end)` tuple of an SOC series in percent,
  `doc` is `range / 100`, `count` is `count`, and `mean_c_rate` is `doc`
  divided by the hours from step `i_start` to step `i_end`. To age a pack
  from a whole SOC series, `update_battery_soh_cyclewise` still counts its
  cycles with rainflow.
- `breos.battery.k_c_rate_R` and `k_doc_R`, also in the top-level namespace
  ([#186](https://github.com/Str4vinci/breos/issues/186)). They were the
  resistance-growth factors of `update_battery_resistance_cyclewise`, which
  now computes them inline, as the capacity model does. The four
  `NAUMANN_LAM_FIELD_CALIBRATED_V1_*` constants repeated the
  `NAUMANN_LAM_FIELD_CALIBRATED_*` ones; the `"naumann_lam_field_calibrated_v1"`
  calendar model stays, with the same parameters.
- **Selectors with one legal value**
  ([#186](https://github.com/Str4vinci/breos/issues/186)), with no
  deprecation period. `BatteryConfig.battery_type` and
  `breos.battery.SUPPORTED_BATTERY_TYPES` accepted only `"lfp"`, the
  chemistry the native model always used; the lifecycle adapter drops its
  `battery_type` and `nominal_energy_wh` arguments with them. `App` no longer
  has a targeted error for `battery_type` and rejects it as an unknown key,
  and the config reference no longer lists it. `BatteryConfig.dc_coupled`
  and the `breos run --dc-coupled` flag could only say `True`: the flag was a
  `store_true` switch on a key that defaults to `True` and raises on `False`.
  The App key `dc_coupled` is removed too: supplying it raises an
  unknown-config-key error, and `provenance.resolved_config` no longer echoes
  it. Dispatch remains the supported DC-coupled (hybrid) model. The
  optimizer's `battery` table no longer accepts `battery_type` or
  `dc_coupled`.
- `list_battery_models(enabled_only=...)`, which filtered nothing because
  every registered model is enabled, and `SimulationSummary.has_battery`,
  which nothing read ([#186](https://github.com/Str4vinci/breos/issues/186)).
  Results are unchanged bit for bit for every removal above.
- Pass-through helpers in the App runner, configuration and execution
  modules, with no deprecation period. `breos.runners` no longer re-exports
  `run_app_simulation` and `SimulationArtifacts`; import them from
  `breos.runners.app`. `breos.app_config.load_json` only called
  `breos.resources.load_config_json`; call that instead.
  `breos.execution.backend_provenance` drops its `jit_cache_states`
  argument: a `numba` record's `jit_cache` is `"unknown"` until the caller
  sets it, for example to `aggregate_jit_cache_states(states)`. The App
  runner functions take the resolved configuration without the `cfg` dict it
  already holds: `run_app_simulation(resolved, deps)`,
  `revalue_app_simulation(resolved, artifacts, deps)` and
  `breos.app_results.build_result(resolved, artifacts)`. The orientation
  defaults are worked out once, by the new `resolve_orientation(cfg, lat)`:
  `resolve_pv_system(cfg, *, tilt, azimuth, axis_azimuth)` takes its result
  and returns six values instead of eight, without the tilt and azimuth;
  `resolve_tracking(cfg)` returns only the tracker mode; and
  `normalise_pv_arrays` takes the angles as keyword-only arguments.
  `load_consumption_profile` requires its `timezone` instead of falling back
  to UTC. Results are unchanged bit for bit.

### Documentation
- The Interpreting results page has a "Migrating from BREOS 0.6.2" section
  that maps each removed or renamed result field, including the removed CO2
  aliases, to its 0.7.0 field.
- The release checklist records that `v0.5.0`, `v0.5.1` and `v0.6.0` are
  lightweight tags, while every other release tag is annotated, and says to
  leave them in place rather than re-push them
  ([#185](https://github.com/Str4vinci/breos/issues/185)). The release flow
  now creates annotated tags.
- A "Compare tariffs" recipe: the same system under several offers, from
  `breos sweep` over whole `[tariff]` tables or from a loop over `App` runs,
  read through the year-1 bill, the project-long cost with the system, and
  `npv_savings`, which ranks where a system pays most rather than which offer
  is cheapest. New example `configs/examples/tariff-comparison.toml` compares
  a simple, a bi-hourly and a tri-hourly offer with and without a battery. The
  configs README lists the three tariff examples.
- A generated configuration key reference,
  `docs/getting-started/config-reference.md`, lists every top-level App key
  and every key of `[costs]`, `[battery_indoor_model]`, `[[pv_arrays]]`,
  `[tariff]` and `[smart_charging]`, with its default, CLI flag and allowed
  values ([#181](https://github.com/Str4vinci/breos/issues/181)). Each
  registry entry (`AppConfigField.doc`, `TableSpec.docs`) now carries its
  description, and `tools/generate_config_docs.py --check`, run by the test
  suite, fails when the page and the registry disagree. It replaces the
  hand-written key table in Configuration, which had drifted: it lacked
  `enable_resistance_fade`, the three `load_profile_*` keys for custom
  profiles and the `montecarlo` and `sweep` sections, and still gave
  `load_profile` the removed default `"1"`.
- Removed `rlp/README.md` from the repository and the source archive. It
  still listed the numeric load-profile keys that 0.7.0 removes; the
  load-profile data page documents external profiles and `rlp_directory`.
  The plotting API page says which functions write files and which return
  the figure, and names the `plots` extra.
- `configs/examples/pv-plus-battery.toml` no longer claims to show every key:
  it sets 26 top-level keys, about a third of those BREOS accepts. It and the
  configs README now point to the configuration key reference for the full
  list.

## [0.6.2] - 2026-09-24

### Added
- Added `tools/revision/task3_eol_sweep.py`, the Task 3 end-of-life sweep. It
  quantifies how much of storage economics follows from the battery replacement
  assumption, by running three degradation models at their accepted knee
  orientations against 80%, 70% and replacement-disabled settings. The sweep
  previously existed only inside a result directory and could not be re-run from
  a later release. The pinned commit, lattice location and output directory are
  now options; the models, the 210-design grid, the candidate replays and the
  verification against the accepted lattice are unchanged, and the config stays
  pinned by hash. `--candidates` runs the sweep against the
  `reference_candidates` of an optimization config instead of the pinned
  five-configuration set; omitting it reproduces the pinned run exactly, and
  the run records which set it used in `candidate_set_source`.
- Added `tools/validation/recovery/dkasc/dkasc_ladder_chain.py`, which reruns
  the DKASC loss ladder under Hay-Davies, Perez, and Perez with the Marion
  diffuse IAM, so the shift between the published validation configuration and
  the case-study chain splits into its transposition and IAM parts.
  `run_chain` in `dkasc_validate.py` now accepts `diffuse_iam`.

### Changed
- The forthcoming publication's reproduction configurations now use the accepted
  representative candidate set rather than the superseded manuscript set, and
  that set moves from five configurations to six, each answering a distinct
  selection criterion verified against the domain-corrected exhaustive
  enumeration:

  | | design | orientation | criterion |
  | --- | --- | --- | --- |
  | C1 | 6 PV, no battery | 30/200 | maximum NPV |
  | C2 | 8 PV, 7 kWh | 35/200 | largest battery paying back before replacement |
  | C3 | 9 PV, 9 kWh | 35/195 | knee, nearest the utopia point |
  | C4 | 9 PV, 13 kWh | 45/190 | maximum grid independence with positive NPV |
  | C5 | 9 PV, 20 kWh | 50/185 | maximum grid independence |
  | C6 | 4 PV, no battery | 35/180 | off-front low-investment benchmark |

  C1 and C3 are unchanged. C2 gains a criterion the previous set did not express
  and drops from nine modules to eight. C4 is new, so the previous C4 and C5
  become C5 and C6. Each candidate's expected values now come from the accepted
  lattice, so reference columns compare against the accepted front. Results and
  write-ups that refer to C4 or C5 by index predate the renumbering.
- Both publication configurations replace the absolute 4352 W battery power cap
  with a symmetric 1.0 C capacity-proportional limit. The absolute cap did not
  scale with pack size and so under-limited small packs; 1 C is the BYD
  Battery-Box Premium HVS family rating at every size. Results generated before
  this change reproduce the superseded candidate set and need rerunning.
- Renamed two external-validation packages after the institutions that
  produced their data: `sandia_task13/` is now `iea_pvps_task13/` (IEA PVPS
  Task 13, measured at SUPSI PVLab) and `pcoe/` is now `ucy_phaethon/` (the
  PHAETHON Centre of Excellence, University of Cyprus). Archived output
  packages and recorded input manifests keep their original names so they
  still match the hash-verified archive.
- `CITATION.cff` and the README now cite the software itself instead of the
  SSRN preprint (`10.2139/ssrn.7032064`). The preprint's methods and results
  predate this release.

### Fixed
- Battery replacement outlays are booked at the instant the pack is swapped
  rather than at a calendar-year boundary. The events were aggregated into a
  replacement year and inflated by `(1 + inflation) ** (year - 1)`, valuing the
  outlay at the start of that year, then discounted as a year-N flow, valuing it
  at the end: inflated to one end of the year and discounted from the other,
  with neither matching the swap. The simulation already records the swap step,
  so the App, Monte Carlo and optimization year summaries now report
  `Replacement_Year_Fraction` and both projection paths apply the resulting
  project time to the inflation and the discount exponent alike. LCOE discounts
  the same outlay from the same instant, and the projection reports the resolved
  time in a new `Replacement_Time_Years` column. A summary carrying no fraction
  falls back to mid-year. Present value of each replacement rises by a factor
  between `1 + inflation_rate` and `1 + discount_rate`, so NPV and LCOE move for
  any run that replaces a pack; a run that never replaces is bit-identical.
  Results generated before this change carry the superseded booking.
- The test suite passes on numpy 2 and on macOS. The BLAST parity fixture
  check compares floats at `atol=1e-12` instead of bitwise, since numpy 2
  moves one fixture value by one ULP. The libm `pow` guard in the Numba
  dispatch tests finds a platform-specific discriminating input at run time
  instead of pinning a glibc-only literal.

## [0.6.1] - 2026-09-03

### Added
- Added `battery_power_limit_c_rate` (`--battery-power-limit-c-rate`), a
  capacity-proportional alternative to the absolute
  `battery_max_charge_power_w` and `battery_max_discharge_power_w` limits.
  Combining the C-rate limit with either absolute limit raises an error. The
  existing absolute limits remain the default.
- Added optional year-by-year weather sequences to
  `evaluate_projected_design`. Repeated-TMY evaluation remains the default.
- Added opt-in AC-side and DC-side PV-output scale factors for measured-bias
  sensitivity studies. Both factors default to no scaling.
- Added annual battery charge throughput, discharge throughput, mean state of
  charge, and all-pack full-equivalent-cycle fields to projected result
  ledgers. The installed-pack cumulative FEC field remains unchanged.

### Changed
- Projected fixed-design evaluation now accepts zero PV modules. This lets an
  exhaustive sizing grid evaluate its battery-only boundary.
- Source distributions now use an explicit include list. Files that happen to
  be present in a maintainer's checkout are no longer published.

### Fixed
- Applied optional AC-output scaling consistently in scalar, vectorized, and
  Numba inverter paths, including inverse conversion and optimization runs.
- Rejected an AC-output scale above 1. Delivered AC cannot exceed the inverter
  nameplate or the DC input.
- Fixed projected-design evaluation with a weather sequence.
- Removed duplicate annual energy columns from projected physical and
  financial ledgers. The join now rejects inconsistent duplicate values.

## [0.6.0] - 2026-08-31

### Added
- Added a projected multi-objective optimizer that evaluates each candidate
  over a repeated-TMY project lifetime, carries battery degradation and
  physical state between years, records actual replacements, and optimizes
  lifetime grid independence and NPV. This is now the default objective basis;
  projected ZEB is a diagnostic or optional feasibility constraint, not a third
  objective.
- Added a version-controlled configuration for the forthcoming publication, a
  deterministic fixed-candidate reproduction command, per-candidate yearly and
  financial source tables, an opt-in licensed-profile regression, input
  preflight, a complete result-bundle verifier, and a manuscript-to-source-data
  audit. Generated provenance records the resolved PV module and geometry as
  well as software, source, config, input, and output hashes.
- Added `evaluate_projected_design` for detailed evaluation of a fixed design.
  It returns the projected metrics, annual energy and degradation-state
  ledger, discounted financial ledger, LCOE, and configured lifetime
  avoided-emissions totals without requiring an NSGA-II run.
- Added reproducible Monte Carlo controls for normal or bounded-uniform demand
  sampling, historical weather-year bounds, energy-conserving 15-minute
  interpolation, and independent trajectory workers. Opt-in yearly output
  exposes the energy, degradation, and discounted-cost paths behind summary
  distributions, and the CLI writes a provenance report with input and output
  hashes. Existing normal sampling and aggregate-only output remain defaults.
- Added public battery-temperature and indoor-temperature-model configuration
  fields. Deterministic App and Monte Carlo runs now use the same resolved
  temperature input while retaining the ambient-weather default.
- Added a Monte Carlo configuration and BREOS orchestration command for the
  forthcoming publication's C1-C5 study. It pins the manuscript's uniform
  0.95-1.05 load multiplier and records that the archived research
  implementation instead used a normal draw.
- Added `tools/run_article1.py` as the single entry point for input checks,
  deterministic analyses, Monte Carlo runs, and final bundle verification.
  It discovers ignored local inputs under `dev/article1-inputs/` by default.
- Added opt-in hourly-energy conservation to `resample_to_15min`. It preserves
  each source hour's GHI, DNI, and DHI energy after clear-sky interpolation;
  energy conservation remains opt-in for general runs.
- Added a summary-only simulation path that returns annual energy totals,
  grid independence, degradation state, replacements, carried battery and
  PV-origin energy, and temperature diagnostics without materialising a
  per-timestep results frame. Monte Carlo runs through it.
- Added an optional Numba dispatch backend for Monte Carlo, selected with
  `[montecarlo].execution_backend = "numba"` and installed with
  `pip install "breos[fast]"`. It compiles one day of dispatch at a time at
  fixed state of health and resistance; rainflow counting, degradation,
  resistance growth, and replacement stay in the Python reference path.
  Selecting it without Numba installed fails before any trajectory starts.
  `"python"` remains the default and the numerical reference. Provenance
  records the resolved backend, whether the JIT cache was warm or cold for
  the run, and the installed Numba and llvmlite versions.
- Added `breos --execution-backend` to the `montecarlo` command and to the
  reproduction tool for the forthcoming publication study, so a run can
  select the accelerator without editing the pinned manuscript configuration.
- Added Monte Carlo yearly diagnostics needed to compare execution paths field
  by field: separate direct-PV and battery inverter losses, charge and
  discharge input and losses, standby loss, capacity-window loss, replacement
  energy removed and added, carried battery and PV-origin energy, and the
  within-year timestep indices at which the pack was replaced.

### Changed
- `optimization.objective_basis` now defaults to `"projected"`. Multi-objective
  sizing scores each candidate over the full project lifetime, with PV
  degradation, propagated battery state, and actual replacement events, and
  optimizes two objectives: lifetime grid independence and lifetime NPV. The
  previous single-year basis remains available as
  `optimization.objective_basis = "steady_state"`, which keeps the annual
  three-objective search with ZEB ratio as a third objective. Runs that relied
  on the implicit annual default now cost `years_projection` simulated years
  per candidate and return a two-objective front.

- Open-Meteo historical weather downloads now accept an explicit radiation
  time basis. Preceding-hour means remain the default, and callers can request
  the provider's instantaneous fields. Saved metadata records the selected
  fields, label convention, and time basis.
- Weather metadata can now drive solar-position timing. The forthcoming
  publication applies the exact PVGIS SARAH3 irradiance offset and relabels
  Open-Meteo's right-labelled preceding-hour means before energy-conserving
  disaggregation.
- Skip daily degradation work when battery capacity is zero, and keep the
  native degradation loop on NumPy arrays instead of rebuilding pandas objects
  for every simulated day. Battery simulations retain the same degradation
  calculations. PV-only simulations no longer return degradation rows for a
  battery that does not exist.
- Removed the manuscript-specific measured, PVsyst, and Polysun comparison
  CSVs from the public reproduction workflow. The input preflight and bundle
  verifier now cover only inputs and results needed to run BREOS; third-party
  comparison output remains in the private study archive.
- `remap_datetime_index_years` now shifts tz-naive and fixed-offset indices
  without a Python-level pass over the index, about 43x faster on a 15-minute
  year. Indices under a zone that can have offset transitions keep the
  element-wise path, which remains the authority; the fast path is bit-exact
  where it applies.
- Updated the Suntech STP550S-C72/Vmh catalogue temperature coefficients to
  the matching monofacial datasheet values of -0.34 %/°C for maximum power and
  -0.26 %/°C for open-circuit voltage. The configurations for the forthcoming
  publication also record the 1.134 m by 2.278 m module frame explicitly.
- Corrected power-to-energy aggregation in monthly and annual plotting helpers
  by applying the inferred timestep duration independently of pandas' internal
  datetime resolution. Hourly plots retain their prior values; 15-minute
  energy plots are no longer four times too large.
- The bundled hourly demandlib H0 profile now labels its watt-valued column as
  watts. The loader still accepts the historical kilowatt header for external
  compatibility.
- The configurations for the forthcoming publication study now model the
  battery's thermal environment
  rather than pinning it: battery temperature follows the weather and the
  indoor model buffers it, matching a pack installed indoors.
  `validation/article1/no-thermal-model/` keeps the flat 25 °C pair so the
  pinned assumption can still be read on its own.
- Withdrew the announced 0.6.0 removal of the `breos[fast]` extra. The extra
  is retained and undeprecated because it now installs the dependency for the
  optional dispatch backend.

### Fixed
- Kept PV module geometry metadata for the forthcoming publication out of the
  strict BREOS runtime configuration, and validated every Monte Carlo case
  before starting any trajectories.
- Filled the final three 15-minute slots produced by Makima weather
  interpolation by holding the last source-hour state instead of returning
  NaNs that downstream simulation silently treated as zeros.
- Made clear-sky-index interpolation use the same low-light stabilizer during
  division and reconstruction, avoiding systematic low-light attenuation.
- Reject fractional-hour timezone row rolls when coercing PVGIS TMY data to a
  sample year, because pvlib's interface accepts only whole-hour rolls. This
  replaces silent 15-30 minute irradiance misalignment with an actionable
  error.
- Normalize Perez coefficient-set names consistently with the other PV model
  selectors.
- Reject the unimplemented `max_self_consumption` tilt objective and raise when
  every tilt evaluation fails instead of silently returning the first angle.
- Warn when the CEC fit returns a best-residual physical solution that does not
  meet the requested gamma tolerance.
- Fixed plotting legend ordering and multi-scenario break-even x-axis limits.
- Removed an unreachable global-degradation plot branch that checked column
  names no BREOS simulation produces. The supported per-battery degradation
  plot continues to use the production cumulative-degradation columns.

### Removed
- Removed the APIs deprecated for 0.6.0: the standalone
  `breos.numba_kernels` screening module, the documentation-derived Polysun
  comparison baseline, nine unverified plotting helpers, and 17 orphaned
  helpers across `battery`, `io`, `optimization`, `solar`, `utils`, and
  `weather`. The `breos[fast]` extra remains available for the compiled dispatch
  backend. The archived
  [v0.5.2 migration guide](https://github.com/Str4vinci/breos/blob/v0.5.2/docs/deprecations.md)
  lists replacements for the removed helpers.

## [0.5.2] - 2026-08-19

### Added
- Add a validated `[costs]` override table with explicit user override → named
  preset → `CostParams` default precedence, plus dotted `[sweep]` keys such as
  `costs.electricity_cost` for economic sensitivity runs. Unknown cost keys and
  invalid values now fail with actionable errors; existing flat configurations
  retain their previous resolved costs.
- Added explicit terrain-horizon provenance to weather inputs. PVGIS TMY
  fetching now accepts `use_horizon=False` for explicitly unshaded irradiance
  while preserving the historical provider-horizon default. Automatically
  saved weather CSVs gain digest-bound `.csv.metadata.json` sidecars; missing,
  legacy, malformed, or stale sidecars load conservatively with an `unknown`
  horizon status rather than inferring treatment from the filename.
- Added opt-in App `horizon_profile` shading from inline azimuth/elevation
  pairs. BREOS circularly interpolates the terrain line, removes direct beam
  while the sun is on or below it, and records the normalized profile and
  shaded-timestep count in weather provenance. Fresh PVGIS requests
  automatically disable its provider horizon; already-shaded or unknown-
  provenance weather is rejected to prevent silent double-counting.

### Removed
- Removed the repository-only `tools/analyze_results.py` scratch script and
  the superseded two-folder `tools/compare_two_results.py` helper. The supported
  `tools/compare_results.py` command handles two or more result folders and no
  longer depends on a nonexistent private plotting palette.

## [0.5.1] - 2026-08-11

### Changed
- Centralized App configuration metadata in one declarative registry that now
  derives defaults, allowed top-level keys, CLI options, and CLI override
  handling. Historical ordering, aliases, normalization, config-file
  precedence, validation messages, and simulation results are preserved.
- Clarified that the deprecated article lifetime baseline is an independent
  approximation reconstructed from public documentation. Its generated plot
  legends now say "documentation-derived baseline" instead of presenting the
  series as Polysun output; calculations and compatibility APIs are unchanged.
- Updated branch protection on `develop` and `main` so the existing Python
  3.14 CI matrix job is required alongside Python 3.11–3.13. Python 3.14 had
  run successfully since June, but the manually maintained required-check list
  had not been updated when that matrix entry was added.

### Deprecated
- Deprecated the unused `breos.numba_kernels` module and `breos[fast]` extra;
  the standalone approximate kernels are not used by `App` or the supported
  simulation path and are scheduled for removal in 0.6.0. Both removals were
  later withdrawn: the extra is undeprecated and the module is retained while
  staying deprecated. See Unreleased.
- Deprecated the article-scoped, documentation-derived Wöhler/Miner comparison
  subsystem, its three plots, and its comparison-only constants for removal in
  0.6.0. Despite legacy API names, this is an independent BREOS approximation,
  not Polysun or PerMod source code or a validated reproduction of Polysun.
- Deprecated six uncalled, undocumented optimization/leave-one-out plots and
  orphaned helpers across `battery`, `io`, `optimization`, `solar`, `utils`,
  and `weather` for removal in 0.6.0. Functions keep their signatures and
  behaviour throughout 0.5.x and emit `DeprecationWarning` only when called;
  see the [v0.5.2 deprecation guide](https://github.com/Str4vinci/breos/blob/v0.5.2/docs/deprecations.md)
  for the complete inventory and migration paths.

### Fixed
- Accept the optional `[sweep]` config section in `ALLOWED_CONFIG_KEYS`, so
  `breos validate-config configs/examples/sweep.toml` no longer rejects a
  shipped example that `breos sweep` runs successfully. The documented
  behaviour was already that `[sweep]` and `[montecarlo]` are recognised; only
  `[montecarlo]` actually was. `validate-config` now also rejects an empty or
  malformed sweep grid, and every `configs/examples/*.toml` is covered by a
  regression test.
- Made the public `resistance_to_efficiency()` helper match the live
  resistance-fade path: both one-way efficiencies receive the same
  `sqrt(1 + growth)` derating, preserving configured charge/discharge
  asymmetry and removing the helper's former artificial floor. Initial and
  daily simulation paths now call the helper; simulation results are
  unchanged because they already used this mapping.

## [0.5.0] - 2026-08-05

### Added
- Added an explicit recommended rooftop PV example and a reproducible
  seven-site equal-nameplate comparison of 3×400 W monofacial, 2×600 W
  bifacial front-only, and 2×600 W bifacial rear-gain configurations. The
  report separates module-parameter differences from modeled rear gain and
  states the geometry, inverter loading, and front-shading limitation.
- Added selectable `iam_model` optics to the App config, `--iam-model` CLI
  flag, and every public solar-chain function. `"ashrae"` remains the
  bit-for-bit historical default; `"physical"` and `"martin_ruiz"` expose
  pvlib's respective defaults. When `diffuse_iam="marion"` is enabled, the
  same selected IAM model is integrated for the sky and ground components.
- Added named SAPM temperature presets for the four pvlib/Sandia construction
  and mounting combinations, plus strict opt-in `temperature_model="noct-sam"`
  support. SAM NOCT refuses to run without sourced NOCT and module-efficiency
  metadata; the bundled module catalog has no sourced NOCT yet, so no catalog
  entry is activated by default or by implication.
- Added optional, validated `PVModuleParams.bifaciality` metadata and a sourced
  maximum-power bifaciality value for the generic 600 W bifacial catalog entry.
  The metadata alone does not activate rear-gain modeling or change production.
- Added opt-in `bifacial_model="infinite_sheds"` rear-gain modeling for fixed,
  tracking, and mixed multi-array systems. The App/CLI path requires explicit
  row height and pitch plus sourced module bifaciality. Rear irradiance feeds
  both DC power and the cell-temperature model, following pvlib's
  `poa_front + poa_back * bifaciality` convention, so rear gain is not credited
  with power but no heat. With the default `bifacial_model="none"` the rear
  term is zero and front-side irradiance, cell temperature, and DC production
  are bit-for-bit unchanged. That guarantee covers the rear-gain model only,
  not the `gcr` forwarding change noted below.
- Added bifacial configuration and rear-gain diagnostics to the PV loss
  waterfall and result provenance, a runnable ground-mount example, and paired
  front/rear regression benchmarks across the seven-site validation matrix.
- Added optional `InverterConfig` datasheet limits: absolute maximum DC voltage
  and power, the MPPT operating window and startup voltage, per-MPPT operating
  and short-circuit current limits, and maximum parallel strings per MPPT. Each
  is validated on its own and against the others when supplied — the MPPT
  window must not be inverted and must sit within the DC voltage ceiling. Only
  that physical ceiling constrains startup voltage; it is deliberately allowed
  outside the MPPT window, because real datasheets quote a startup well below
  the MPP range minimum. The fields default to `None`, are not read by any
  model yet, and change no result.

### Changed
- Bumped `provenance.ledger_schema_version` to `1.1`. The result schema gains
  the `bifacial_rear_gain` PV loss-waterfall stage and the `provenance.pv_model`
  block, and the `iam` stage is relabelled to name the front side explicitly.
  The additions are backward compatible; consumers that pin the value need to
  accept `1.1`.
- Multi-array systems now honour the top-level `gcr` when placing per-array
  tracking geometry. `calculate_multi_array_production_breakdown` takes a
  function-level `gcr` and the App/CLI path forwards the configured `gcr`;
  previously per-array tracking fell back to a hardcoded `0.35` and a
  non-default top-level `gcr` never reached it. Existing multi-array tracking
  configurations that set a non-default top-level `gcr` without a per-array
  `gcr` now backtrack with different row geometry and produce slightly
  different production. Set `gcr` explicitly on each entry in `pv_arrays` to
  keep the previous geometry. Single-array systems and per-array `gcr`
  overrides are unaffected.
- `App` and CLI configuration now reject a `gcr` outside `(0, 1]`, including
  non-finite and null values and every explicit `pv_arrays[i].gcr` override,
  instead of passing it to pvlib. pvlib does not reject a nonsensical ratio on
  the tracking path; it quietly derives a different backtracking rotation, so a
  mistyped `3.5` previously returned roughly half the annual energy with no
  error. Configurations that were already invalid for another reason keep
  reporting that error. Tracking configurations with an out-of-range `gcr` that
  used to run and produce wrong numbers now fail at `App()` construction. This
  guards the config path only; callers going directly to `breos.solar` tracking
  functions are still responsible for their own `gcr`.
- **PVsyst temperature presets now model a realistic module conversion
  efficiency, which changes results for existing `pvsyst-*` configurations.**
  pvlib's heat balance treats module efficiency as the share of absorbed energy
  that leaves as electricity rather than heat, and its 0.1 default is a legacy
  placeholder no crystalline-silicon module has approached in decades. BREOS now
  passes a module's sourced `Module_Efficiency` when it has one and a
  representative 0.20 otherwise, so every module is modelled consistently
  instead of splitting on which catalog entry happens to carry metadata.
  Expect cell temperatures roughly 2.5–3 °C lower and annual yield 1.0–1.3%
  higher for `pvsyst-*` runs; the refreshed validation baseline moves only its
  `perez_roof` variant, by that margin, across all seven sites. The `faiman`
  default is untouched and all default results remain bit-for-bit unchanged.
- Sourced the 21.2% module efficiency for the generic 600 W bifacial catalog
  entry from the same Trina Vertex TSM-DEG20C.20 datasheet that already supplies
  its bifaciality and power temperature coefficient, and refreshed that
  citation's dead URL. The 445 W Erlangen and generic 400 W entries name no
  datasheet that quotes an efficiency, so they intentionally stay unset and use
  the representative default rather than a back-derived figure.
- Refactored PV model-option resolution and the IAM and temperature kernels
  into focused internal modules while preserving the `breos.App` facade,
  public solar-function signatures, defaults, and numerical paths. Config
  validation is preserved except for the `gcr` tightening noted above.
- `InverterConfig` now validates its pre-existing fields on construction rather
  than trusting callers: `nominal_power_w` and both cost fields must be finite
  and non-negative, `dc_ac_ratio` finite and positive, `inverter_efficiency`
  within `(0, 1]`, `mppt_channels` a positive integer, and `is_hybrid` a bool.
  Code that built a physically impossible inverter — a negative rating, an
  efficiency above 1, zero MPPT channels — used to construct successfully and
  produce meaningless numbers downstream; it now raises `ValueError` at
  construction. Configurations that were already valid are unaffected.
- Reorganized Read the Docs around task-oriented guides, model assumptions,
  and API reference; moved internal design plans, ADRs, and maintainer
  procedures to repository-only documentation; and replaced stale current
  capability references to the 0.3.x series with version-neutral wording.
- Expanded PyPI package metadata (classifiers and keywords) so the project is
  discoverable through scientific-computing and platform facets rather than the
  generic `Topic :: Scientific/Engineering` bucket alone. Packaging metadata
  only; no code, dependency, or public-API change.
- Pointed usage questions and feature ideas at GitHub Discussions from the
  README, contributing guide, and issue-template chooser, keeping the
  maintainer email for research collaboration and private enquiries.
- Credited pvlib as the PV modeling foundation in the README opening, added its
  recommended citation to the README, `ATTRIBUTIONS.md`, and a `references`
  entry in `CITATION.cff`, and added a README acknowledgements section covering
  pvlib, BLAST-Lite, demandlib, pymoo, and the weather data sources.
- Removed residential-only framing from the README description and feature
  list. The packaged presets remain residential-scale, but the engine itself
  carries no building assumption.
- Moved core-package coverage instrumentation out of the per-pull-request test
  matrix and into a separate `coverage-report` job on the nightly, manual, and
  release triggers. All four Python versions now run the suite uninstrumented,
  which takes a pull request from roughly 45 minutes to a few minutes. Coverage
  is unchanged in scope — still branch-aware, still excluding vendored
  BLAST-Lite — and remains a report rather than a gate, as it was before: no
  threshold is configured. CI also no longer filters the `pull_request` trigger
  by base branch, so pull requests stacked on other feature branches are built.

### Fixed
- Corrected the `fast` extra documentation: the current Numba kernels are
  approximate screening utilities and do not accelerate `breos.App`, Monte
  Carlo, or multi-objective optimization production paths.

## [0.4.2] - 2026-07-27

### Changed
- Deferred optional plotting imports until a plotting compatibility attribute
  is first accessed, keeping core imports and non-plotting CLI commands quiet
  while preserving existing top-level names.
- Improved first-run onboarding with a no-file/no-network dry run,
  troubleshooting guidance, corrected discovery commands, and synchronized
  support and release documentation.
- Refreshed locked Python dependencies and GitHub Actions, resolved reported
  dependency security advisories, kept automated dependency maintenance
  security-focused, added core-package coverage that excludes vendored
  BLAST-Lite, and added lightweight macOS/Windows public-entrypoint smoke tests.
- Removed the unused `openpyxl` and `pyarrow` development/validation
  dependencies; the now-empty `validation` extra remains as a compatibility
  alias because the validation harness uses committed CSV and JSON artifacts.
- Added reproducible BLAST parity-fixture tooling with strict clean-checkout and
  upstream-pin guards plus a reviewed provenance manifest, while keeping the
  committed scientific fixture unchanged during ordinary tests.
- Added a narrow internal degradation lifecycle protocol with native and BLAST
  adapters, centralizing daily stepping, reset, snapshot, warning, tracking,
  and provenance behavior without changing dispatch or public result schemas.

## [0.4.1] - 2026-07-23

### Changed
- Extracted BLAST experimental-range and aging-horizon validation into a focused
  internal warning collector while preserving warning records, snapshot
  continuation, replacement-reset behavior, and the `breos.App` result schema.
- Centralized native and BLAST degradation-result construction in a focused
  schema-aware builder while preserving public fields, engine-specific SOH
  precision, and shared result/provenance data.
- Decomposed `breos.App` configuration validation into focused subsystem
  validators while preserving validation order, public errors, normalization,
  defaults, and resolution precedence.

## [0.4.0] - 2026-07-20

### Added
- Vendored BLAST-Lite degradation models as an opt-in `degradation_engine="blast"`
  path with the `BlastEngine` adapter, daily endpoint-grid integration,
  cross-year snapshot threading, replacement reset handling, and validation that keeps
  BLAST disabled for Monte Carlo and resistance-fade runs until those paths are
  explicitly supported.
- A declarative 14-model BLAST registry with stable keys, chemistry and cell
  metadata, experimental ranges, study citations, output capabilities,
  upstream provenance, Python discovery (`list_battery_models()`), CLI
  discovery (`breos list battery-models`), explicit CLI model selection, and
  versioned JSON-safe engine snapshots. BLAST result/provenance blocks identify
  the cell model, calibration basis, initial/final SOH, replacements, warnings,
  and state schema.
- All 14 BLAST models enabled with multi-condition parameter and trajectory
  parity against the pinned upstream source, deduplicated experimental-range
  warnings, and sourced aging-horizon warnings carried through snapshots.

### Changed
- The App energy balance and public `dc_to_ac()` helper now share the same
  PVWatts part-load inverter curve. Dispatch therefore accounts for loading-
  dependent conversion losses when serving load, exporting PV, and
  discharging the battery, while preserving the shared AC nameplate,
  charge-before-export behavior, and explicit 0.3.4 energy ledger. Lower-
  level `BatteryConfig` callers that omit an inverter nameplate retain the
  legacy unbounded flat-efficiency fallback because part load is undefined
  without a rated power.
- App configuration now resolves user values over sourced battery-profile
  defaults over global defaults. Native Naumann/Lam remains the default;
  `blast_model` requires explicit `degradation_engine="blast"`. The ambiguous
  App-level `battery_type` selector, which strict App validation already
  rejected as unknown in 0.3.4, now raises targeted migration guidance instead
  of being repurposed for chemistry/model selection. The lower-level
  `BatteryConfig(battery_type="LFP")` API remains supported.

### Fixed
- BLAST time-varying state updates are guarded against trajectory-inversion
  domain overshoot. When day-varying stressors shrink a state's rate
  coefficient or sigmoid asymptote between updates, the accumulated state can
  fall outside the domain of the trajectory inversion; the next update
  previously returned NaN that silently corrupted SoH (`nmc_lto_10ah` around
  day 3 and `nca_grsi_sonymurata_2p5ah` around year 9 of real multi-year
  profiles). A saturated sigmoid state (`y0 >= y_inf` after `y_inf` shrank) now
  holds its accumulated loss by returning a zero increment instead of snapping
  it back down to `y_inf`; the earlier clamp produced a negative increment that
  decreased an accumulated degradation state and manufactured artificial
  capacity recovery. Increments for the supported positive sigmoid-loss
  trajectories are therefore never negative. Constant and periodic profiles
  never hit the guards, so the golden and multi-condition parity fixtures are
  unchanged.
- `BlastEngine.step` now raises `BlastNumericalError` — reporting the model key,
  elapsed days, and offending field names — whenever any newest state or output
  value is non-finite, not only when capacity `q` is, matching the documented
  fail-loud contract instead of propagating a corrupt state.

### Notes
- The Panasonic NCA model (`nca_gr_panasonic_3ah`) emits a
  `BlastAgingHorizonWarning` once a projection extends past its sourced 300-day
  aging-data horizon, so multi-year projections with that cell warn that they
  extrapolate beyond the calibration window.

### Acknowledgments
- Thanks to Paul Gasper at NLR for suggesting the BLAST-Lite integration.

## [0.3.4] - 2026-07-14

### Added
- A versioned, explicit DC/AC timestep energy ledger now reports PV routing,
  direct and battery inverter losses, cell conversion losses, standby,
  capacity-window adjustments, storage boundary state, and PV-origin battery
  delivery. Optional battery charge (DC input) and discharge (AC delivered)
  power limits are available through `BatteryConfig`, `App`, Monte Carlo, and
  CLI configuration.
- `App.result()` separates behind-the-meter, export, and total CO2 benefits
  and includes JSON-serializable model/configuration provenance.
- `App.result()` now includes `pv_loss_waterfall`, a year-1 diagnostic that
  reports the PV chain from horizontal irradiance reference through
  transposition, IAM, cell temperature, static PVWatts losses, year-1
  degradation, inverter clipping/conversion, surplus curtailment, and battery
  dispatch losses. `breos run` JSON output includes the same block, and
  `breos.plotting.plot_pv_loss_waterfall` renders it as a PV loss diagram.
- `temperature_model` App config key, `--temperature-model` CLI flag, and
  `temperature_model=` parameter on every solar-chain function. The
  `"pvsyst-freestanding"`, `"pvsyst-semi-integrated"`, and
  `"pvsyst-insulated"` presets use pvlib's PVsyst cell-temperature model
  with its documented mounting coefficient sets. The default `"faiman"`
  (open-rack Faiman coefficients, bit-for-bit unchanged) runs cool for
  roof-mounted systems — BREOS's primary audience — and systematically
  overestimates their yield; rooftop studies should pick a roof preset.
  The validation suite runs a `perez_roof` (semi-integrated) config so the
  rooftop yield delta is documented per site.
- `diffuse_iam` App config key, `--diffuse-iam` CLI flag, and `diffuse_iam=`
  parameter on every solar-chain function. `"marion"` applies the
  incidence-angle modifier to the sky- and ground-diffuse POA components via
  pvlib's view-factor-integrated `iam.marion_diffuse` (Marion 2017), using
  the same ashrae model as the beam IAM. Beam-only IAM (diffuse passing at
  1.0) was a known ~0.5–1.5% systematic overestimate; across the validation
  suite `"marion"` lowers annual yield 1.1–2.0% and moves BREOS toward the
  PVGIS reference at all seven sites (e.g. Porto +9.4% → +7.8%). The default
  `"none"` reproduces prior behaviour bit-for-bit; the validation suite now
  runs a `perez_diffuse` config so the effect is tracked per site.
- `solar_position` App config key, `--solar-position` CLI flag, and
  `solar_position=` parameter on every solar-chain function
  (`calculate_pv_production_dc`/`_dc_tracking`/`_ac`/`_tmy`,
  `calculate_multi_array_production`). `"mid-interval"` evaluates the sun
  half a timestep after each label — the PVWatts/SAM convention for
  interval-averaged irradiance (an hourly value labelled 07:00 representing
  the 07:00–08:00 average pairs with the 07:30 sun) — and also drives
  tracker rotation angles. The default `"interval-start"` reproduces prior
  behaviour bit-for-bit. The validation suite now runs a third
  `perez_mid` config so the effect is measured per site.
- A standing validation suite under `validation/` (repo-side, not shipped):
  seven sites on four continents with committed PVGIS TMY weather inputs
  (trimmed to the five columns BREOS reads and gzipped, ~90 KB per site),
  independent PVGIS PVcalc reference results (PVWatts v8 fetcher included,
  references pending network access to `developer.nrel.gov`), a comparison
  report generator, and `tests/test_validation_drift.py`, which fails CI when
  BREOS output drifts >0.1% from its committed baseline or falls outside a
  ±10% gross-error band around the PVGIS reference.

### Changed
- `PV_Production` remains as `(PV_DC - curtailed DC) × inverter efficiency`
  for compatibility. New self-consumption, emissions, loss reporting, and
  optimizer objectives use explicit AC ledger flows. Consumers should migrate
  to `pv_ac_system_kwh`, direct/load/export fields, and the versioned ledger.
- Real calendar-year load profiles now include leap day (8,784 hourly or
  35,136 quarter-hourly intervals) while preserving exact annual energy.
- `diffuse_iam="marion"` now keeps fixed-tilt arrays on pvlib's exact Marion
  integration path but uses a cached 0.5° tilt grid for tracking arrays,
  avoiding thousands of repeated sky/ground diffuse IAM integrations per run.
- POA transposition now receives the refraction-corrected apparent zenith,
  matching pvlib's `ModelChain`. Previously one call mixed zenith
  definitions: the AOI/IAM step used `apparent_zenith` while
  `get_total_irradiance` got the true `zenith`. Annual yields move by well
  under 0.1% (refraction only matters near the horizon); the validation
  baseline was regenerated accordingly.

### Fixed
- Unsupported AC-coupled dispatch (`dc_coupled=False`) now fails early instead
  of silently executing the DC-coupled model.
- The DC-coupled dispatcher now shares inverter headroom between PV and battery
  discharge, routes above-headroom PV to storage before curtailment, records
  battery-discharge inverter loss, closes with non-zero delta SOC, and reports
  temperature/SOH capacity-window changes explicitly.
- Resistance calendar aging now uses daily mean cell temperature rather than
  the final timestep's temperature.
- Multiyear App and Monte Carlo runs now carry stored energy and PV-origin
  inventory across year boundaries instead of silently resetting to a full,
  unknown-origin battery each January.
- Optimizer candidates now use the App's top-level inverter efficiency and
  the simulated/aligned load when computing objectives.
- The NSGA-II optimizer (`optimize_system_multi_objective`) scored candidate
  designs with a different model than the App reports, in three ways, all
  fixed:
  - candidates were simulated **without AC clipping** (no
    `inverter_ac_capacity_w`), biasing the Pareto front toward high DC/AC
    ratios whose clipping losses were never seen. Candidates now get the
    CAPEX-matched nameplate (`pv_peak / costs.dc_ac_ratio`) — the inverter a
    design pays for is the one that clips it;
  - `calculate_financials` ignored maintenance, PV degradation, and the
    separate export-price inflation. It now mirrors the year-1-estimation
    formulas of `cost_analysis_projection` exactly (equivalence enforced by
    `tests/test_optimization_parity.py`); the fixed daily grid fee cancels
    out of the savings NPV and remains omitted by construction. NPV values
    and Pareto fronts change (lower, more realistic NPVs). Candidate battery
    replacements use a documented year-1-SOH projection; App multiyear
    propagation remains the higher-fidelity basis;
  - the load was positionally re-stamped onto the PV index via
    `align_load_to_pv`, ignoring timezones (a UTC-offset shift of the whole
    profile against PV). The raw load now reaches
  `simulate_energy_balance`, whose internal alignment is timezone- and
  DST-aware — the same code path the App uses. `align_load_to_pv` keeps
  its behaviour for external callers but now carries a docstring warning.

## [0.3.3] - 2026-07-02

### Removed
- The `Suntech_STP550S_NOMT` catalog module. Its datasheet points were NMOT
  ratings (800 W/m², Mpp = 415 W), but the CEC single-diode fit interprets
  `Vmp`/`Imp`/`Voc`/`Isc` as STC values, so the entry produced silently wrong
  model parameters. Configs referencing it now fail with the standard
  "Module '...' not found. Available: ..." error; use `Suntech_STP550S_STC`
  (the same physical module at STC) instead.

### Added
- `breos sweep`, a serial parameter-grid CLI command that expands a `[sweep]`
  section in a normal App config and writes one combined CSV with varied
  parameters, resolved system sizing, BREOS version, and scalar result metrics.
- `configs/examples/sweep.toml` as a runnable sweep example over module count
  and battery size.
- Release-smoke tests for the README quickstart, the Monte Carlo example path,
  and the pymoo-backed multi-objective optimization helper.
- `breos.solar.resolve_pvwatts_losses`, used by dry-run/config inspection to
  report resolved PVWatts loss components and their combined percentage.
- `sell_price_inflation` App config key and `--sell-price-inflation` CLI flag
  (default `0.0`). `CostParams` and `cost_analysis_projection` already
  supported an annual export-price inflation, but no config key existed and
  neither the App runner nor the Monte Carlo runner passed it, so the public
  paths always projected with `0.0`. The value is validated in
  `validate_config`, threaded through both projection call sites, and shown
  in `breos run --dry-run` / `validate-config --json`. The `0.0` default
  reproduces existing results bit-for-bit.

### Changed
- `breos run --dry-run` and `breos validate-config --json` now include the
  fully resolved static PVWatts loss stack instead of only echoing
  `pv_loss_overrides`.
- `BatteryConfig.battery_type` is now explicit about the native degradation
  model being LFP-only: `"LFP"` normalizes to `"lfp"`, while unsupported
  chemistries raise instead of silently reusing LFP cycle-aging parameters.
- `BatteryConfig.eol_percentage` now defaults to `0.70`, aligning with the
  App config default `battery_eol_percentage = 0.70` and the optimizer's
  battery-spec fallback (previously `0.80` and `0.8` respectively — three
  surfaces, two values). App and CLI results are unchanged (they always pass
  the config value explicitly), but direct `BatteryConfig` users who relied
  on the implicit `0.80` will now see batteries replaced later, at 70% SOH;
  pass `eol_percentage=0.8` to keep the old threshold. The same applies to
  optimization battery specs without an explicit `eol_percentage`.

### Documentation
- Updated the README and `CITATION.cff` to cite the SSRN preprint DOI
  (`10.2139/ssrn.7032064`).
- Added the BLAST degradation-engine design note and refreshed roadmap
  priorities around model accuracy, validation, energy-loss accounting, and
  future default-model profiles.

### Fixed
- `dc_to_ac` (and therefore `calculate_pv_production_ac`) clipped ~4% below
  the intended inverter AC nameplate: it passed the nameplate
  (`pv_peak_power_w / inverter_loading_ratio`) as pvlib's `pdc0`, which is a
  DC-input limit whose AC nameplate is `eta_inv_nom * pdc0`. The DC limit is
  now derived as `nameplate / eta_inv_nom`, so clipping happens at the same
  AC rating used by `InverterConfig.size_from_pv`, the App energy balance,
  `economics.calculate_costs`, and the CLI's reported `ac_rating_kw`. This
  raises `dc_to_ac` / `calculate_pv_production_ac` outputs slightly at every
  operating point (most visibly during clipping hours); App simulation
  results are unchanged because the App path converts DC through
  `simulate_energy_balance`, not `dc_to_ac`.
- `PVModuleParams` no longer discards a user-supplied `gamma_pmp`: the
  constructor argument existed but `__post_init__` unconditionally overwrote
  it with `T_Pmax_pct`. It now only defaults to `T_Pmax_pct` when not given,
  matching the `alpha_sc_abs` / `beta_voc_abs` override pattern. Catalog
  modules and configs that never set `gamma_pmp` are unaffected.

## [0.3.2] - 2026-06-26

> **Upgrading:** config validation is now strict — a config with an unknown
> top-level key (e.g. a typo like `batery_kwh`) that silently defaulted in
> 0.3.1 now raises listing the offending key(s). Fix or remove stray keys
> before upgrading. All other changes preserve prior behaviour by default.

### Removed
- The `nrel-pysam` runtime dependency. It was only ever reached transitively,
  through pvlib's `fit_cec_sam`, to fit the CEC single-diode parameters on the
  default PV path. `nrel-pysam` publishes no Python 3.14 wheel or sdist and was
  the sole blocker to running BREOS on 3.14.

### Added
- `breos.cec_fit.fit_cec_params`: a pure-`scipy`/`pvlib` implementation of the
  CEC 6-parameter coefficient calculator (Dobos 2012, DOI:10.1115/1.4005759),
  a drop-in for `pvlib.ivtools.sdm.fit_cec_sam`. Across every bundled module it
  reproduces the SAM fit to within 0.03% on maximum power over a
  temperature x irradiance grid and 0.004% on annual energy, so model results
  are unchanged. Validated against the `nrel-pysam` oracle by
  `tools/validate_cec_fit.py`.
- Python 3.14 support: the `3.14` classifier and CI matrix entry, now that the
  `nrel-pysam` blocker is gone.
- Config validation now rejects unknown top-level keys. A typo such as
  `batery_kwh` previously slipped through `merge_defaults` and silently
  defaulted (e.g. the battery to `0`), producing plausible-but-wrong results;
  it now raises listing the offending key(s). The optional `montecarlo`
  section is recognised so Monte Carlo configs still validate.
- Configurable sky-diffusion (transposition) model via a `transposition_model`
  config key and `--transposition-model` / `--sky-model` CLI flag, threaded
  through `calculate_pv_production_dc`, the tracking and multi-array variants,
  and the `App` config surface. Supports `isotropic` (default), `klucher`,
  `haydavies`, `reindl`, `king`, `perez`, and `perez-driesse` via pvlib's
  `get_total_irradiance`; the extra inputs the anisotropic models need
  (extraterrestrial DNI, relative airmass) are derived internally. The default
  `isotropic` reproduces prior results bit-for-bit. Per-array overrides are
  supported in `pv_arrays`.
- Configurable ground reflectance and Perez coefficients to drive those models
  with real site information: `albedo` (0-1) or a named `surface_type`
  (`"snow"`, `"sea"`, `"grass"`, ...) sets the ground-diffuse reflectance for
  every model (previously fixed at pvlib's 0.25), and `model_perez` selects
  the Perez coefficient set. All three are App config keys with matching
  `--albedo` / `--surface-type` / `--perez-model` CLI flags and per-array
  overrides; not setting them leaves the previous defaults unchanged.

### Changed
- The default PV path fits CEC parameters via `breos.cec_fit.fit_cec_params`
  instead of `pvlib.ivtools.sdm.fit_cec_sam`; `breos/solar.py` and the public
  API are otherwise unchanged.
- The two placeholder `Generic_400W` and `Generic_600W_Bifacial` catalog
  modules now carry realistic mono-PERC datasheet specifications (their
  previous made-up values fit cleanly under SAM only via an internal
  short-circuit-current heuristic); their nameplate power and keys are
  unchanged.
- `resolve_pv_system` no longer mutates the merged config in place to record
  the derived `n_modules`; the resolved count is materialised into a fresh
  dict by `resolve_app_config`, so the dict wrapped by the frozen
  `ResolvedAppConfig` is built once and the caller's input dict is left
  untouched.

## [0.3.1] - 2026-06-25

### Changed
- Pinned `requires-python` to `>=3.11,<3.14`. The transitive `nrel-pysam`
  dependency (reached through pvlib's CEC fit) publishes no Python 3.14 wheel
  or sdist, so installs on 3.14 could not resolve. This is a stopgap; 0.3.2
  removes the `nrel-pysam` dependency and lifts the cap.

## [0.3.0] - 2026-06-24

### Fixed
- **TMY timezone misalignment (results-changing):** `fetch_tmy_weather_data`
  relabeled PVGIS's UTC-ordered rows with local-time labels, shifting
  irradiance against the computed solar position by the location's UTC offset
  (~1 h for Berlin, ~10 h for Melbourne; UTC+0 locations were unaffected).
  Rows are now rolled to start at local midnight while each timestamp keeps
  its correct UTC instant.
- **Battery phantom export (results-changing):** when temperature derating or
  daily SOH decline shrank `Emax` below the stored energy, the negative
  charge room silently drained the battery into `Sell_To_Grid`. Stored energy
  is now clamped into the derated window, mirroring the Numba kernel.
- Load profiles are pinned to the location's wall clock instead of the UTC
  clock, so H0 morning/evening peaks land at the correct local hours across
  DST (previously ~1 h off in Iberia during summer).
- `optimize_tilt`/`optimize_tilt_brent` reported "kWh" without accounting for
  the timestep (4x off at 15-minute resolution; ranking was unaffected).
- `BatteryConfig.initial_resistance_growth` was never read by
  `simulate_energy_balance`; it now seeds the resistance state when the
  continuation argument is not supplied.
- `get_module_info` printed the efficiency fraction as a percent and crashed
  on modules without efficiency metadata.
- Removed three dead, shadowed plotting functions and an undefined
  `MONTH_LABELS` reference that crashed the TMY-vs-historical monthly plot.

### Added
- Inverter AC clipping in the `App` energy pipeline: PV output, export, and
  battery discharge now saturate at the AC rating implied by
  `inverter_loading_ratio` — the same rating used for inverter CAPEX. DC
  surplus above the rating still charges a DC-coupled battery
  (`BatteryConfig.inverter_ac_capacity_w`, `None` = legacy uncapped model).
- Configurable PVWatts system losses: `breos.solar.DEFAULT_PVWATTS_LOSSES`
  (~14.1% combined) with a `loss_overrides` hook on the production functions
  and a `pv_loss_overrides` App config key.
- Battery operating parameters as App config keys: `battery_min_soc`,
  `battery_max_soc`, `battery_eol_percentage`, and `battery_rte` (previously
  hardcoded to 0.10/0.90/0.70/sqrt(0.95)).
- `enable_resistance_fade` now feeds the resistance-derated round-trip
  efficiency back into the energy loop (previously tracking-only).
- Battery degradation calibration variants are explicit for the 0.3.0
  release: `naumann_lam_field_calibrated` remains the default v1 field
  calibration, `naumann_lam_field_calibrated_v1` is an equivalent explicit
  alias, and `naumann_lam_field_calibrated_v2` exposes the v2
  field-calibrated fit with Lam `Ea`/`n` fixed and `k0`/`b` fitted to field
  data.
- Parity tests for the optional Numba kernels: the duplicated LFP derate
  constants against `battery.lfp_capacity_factor`, and the energy-balance
  kernel against the reference path under shared-model conditions.
- CLI discovery and inspection commands: `breos list
  {locations,modules,cost-presets,emissions,load-profiles}` prints packaged
  option keys, `breos validate-config <config>` checks a config file and
  summarizes the resolved choices, and `breos run --dry-run` writes the
  resolved configuration as JSON without running a simulation. `list` and
  `validate-config` accept `--json` for machine-readable output.
- PyPI distribution: 0.3.0 is the first release installable with
  `pip install breos`. Tagged `v*` releases on `main` now publish to PyPI
  through GitHub Actions trusted publishing (OIDC), running the release
  artifact verifier before upload, with a manually triggered TestPyPI
  dry-run path.
- Projection-based LCOE support:
  `breos.economics.calculate_lcoe_from_projection` computes LCOE from the
  simulated multi-year cost projection, and the batch location comparison
  tool now writes `lcoe_eur_kwh` plus LCOE heatmaps.

### Changed
- Renamed remaining pre-release "PVBAT" branding to BREOS in the Polysun
  comparison plots: the `plot_degradation_methodology_comparison` first
  argument is now `breos_soh`, the scenario/location dicts passed to
  `plot_lifetime_prediction_comparison` and
  `plot_temperature_sensitivity_comparison` use the `breos_eol_year` key,
  legend labels read "BREOS (Naumann)", and the SOH comparison figure is
  saved as `polysun_breos_soh_comparison*.png`.
- Cost defaults are single-sourced from the `CostParams` dataclass:
  `cost_params_from_config` and the App preset fallbacks no longer carry
  their own diverging literals (packaged presets are unaffected).
- Config validation rejects out-of-range values at load time: negative
  `battery_kwh`, top-level `tilt`/`azimuth`, `inverter_efficiency`,
  `inverter_loading_ratio`, `projection_years`, `pv_degradation_rate`, and
  the new battery keys.
- PV-only App runs construct an explicit inverter model, so a configured
  `inverter_efficiency` now applies without a battery (previously ignored).
- `App.result()["lcoe_eur_kwh"]` now uses the simulated projection, including
  O&M and battery replacement costs, instead of the simpler CAPEX + fixed
  annual O&M helper.
- Library progress messages (weather file discovery, saved files, CSV
  conversions) go through `logging` under `breos.*` logger names instead of
  unconditional `print()`. Functions with a `verbose` flag still print.
- Slimmed the default runtime dependency set to the BREOS core simulation
  stack and moved heavier workflow packages behind extras: `plots`,
  `optimization`, `weather`, `fast`, `validation`, and `location-tools`.
  NREL-PySAM stays in the core set because the default PV model fits CEC
  single-diode parameters at runtime via pvlib's `fit_cec_sam`. (Removed in
  0.3.2.)
- The `dev` extra now installs optional feature dependencies so contributor
  test runs continue to cover optional paths.

### Documentation
- Install snippets in the README and docs point at PyPI (`pip install breos`)
  instead of git tag installs, and the quickstart gained a "10-minute first
  run" walkthrough with a pip-friendly inline config, the matching
  `configs/examples/quickstart.toml` source-checkout example, the new
  option-discovery commands, and a representative output excerpt with
  plausibility ranges.
- New recipes page with validated copy-paste configs: PV-only home, PV plus
  battery, custom latitude/longitude/timezone, east-west roof with
  `pv_arrays`, 15-minute resolution, external E-REDES/BDEW/REE load
  profiles, and offline runs with cached weather.
- New generated "Packaged options" reference page listing locations, PV
  modules, cost presets, emissions factors, and load profiles. It is built
  by `tools/generate_option_docs.py` from the packaged data and source
  constants, and a test fails CI when the page drifts.
- README documents the fixed PVWatts loss components, the inverter clipping
  convention, the `weather/` working-directory override, the Open-Meteo
  `.cache.sqlite` file, logging configuration, and the new config keys.
- README describes the Numba kernels honestly as approximate standalone
  screening engines that `breos.App` does not use; the module docstring
  carries the same warning.
- Clarified that the `bdew_h0` alias maps to the bundled demandlib
  BDEW-H0-shaped profile `"1"`, distinct from the external BDEW H0 2025
  dataset (profile `"7"`).
- Replaced stream-of-consciousness working notes in `economics`,
  `optimization`, and `plotting` with factual comments, and
  fixed mislabeled docstrings (`total_pv` is post-inverter AC; the Suntech
  NOMT catalog entry documents its NMOT-condition rating).

## [0.2.3] - 2026-06-08

### Changed
- Lowered the minimum supported Python from 3.13 to 3.11 — the real floor, set by
  pandas, timezonefinder, and stdlib `tomllib`. CI now runs a 3.11/3.12/3.13 matrix.
- Relaxed the pvlib constraint from `==0.14.0` to `>=0.14.0,<0.16` after verifying
  the full API surface and the test suite against pvlib 0.15.1.
- `breos.__version__` is now resolved from installed package metadata
  (`importlib.metadata`) instead of a hardcoded literal, so it can no longer drift
  from `pyproject.toml`.

### Added
- `CITATION.cff`, `CODE_OF_CONDUCT.md`, and `SECURITY.md` for open-source release
  readiness.

### Removed
- Duplicate top-level `rlp/*.csv` load-profile files (byte-identical to the
  packaged `breos/data/rlp/` copies that runtime actually uses). `rlp/README.md` is
  retained as external-RLP guidance.

### Documentation
- README badge and installation docs now state Python 3.11+.
- Trimmed `ATTRIBUTIONS.md` to reference only the packaged load-profile paths.

## [0.2.2] - 2026-06-07

### Documentation
- Expanded third-party notices with dependency credits, runtime data-source
  caveats, and scientific/model attribution guidance.

## [0.2.1] - 2026-06-03

### Documentation
- Updated installation guidance to use the stable GitHub tag until PyPI
  publishing is available.
- Added PyPI trusted publishing to the roadmap.
- Documented the full CI/release validation gates in the contributor guide.
- Standardized API documentation wording around domain areas.

## [0.2.0] - 2026-06-03

### Changed
- Narrowed the top-level `breos.__all__` release surface to the stable facade,
  key configuration/result objects, and core composition helpers. Lower-level
  module APIs remain importable from their modules.

## [0.1.0] - 2026-04-30

### Added
- Public API facade (`breos.App`) — single entry point for simulations: config dict in, plain dict out.
- Command line entry point (`breos run`) for running simulations from shell flags or TOML/JSON config files.
- Test suite — pytest coverage of the public API, battery, economics, emissions, and solar modules (all offline).
- GitHub Actions CI on every push/PR.
- `cost_params_from_config()` — config parser for `CostParams`.
- Marginal grid carbon intensity support in `EmissionsParams` for more accurate CO₂ avoidance accounting.

### Changed
- Renamed PV `slope` → `tilt` everywhere: function parameters, dataclass fields, docstrings, CLI/config keys, public API. Includes `optimize_slope()` → `optimize_tilt()` and the `tools/azitilt_optimizer.py` script.
- Calendar model name canonicalized to `naumann_lam_field_calibrated` (the legacy alias `naumann_lam_calibrated` has been removed).
- Constants renamed: `LAM_NAUMANN_FIELD_CALIBRATED_*` → `NAUMANN_LAM_FIELD_CALIBRATED_*`; alias indirections (`LAM_CAL_K0_FRAC` …) dropped.
- Configs modernized: per-unit cost keys (`maintenance_cost_per_panel`, `other_cost_per_module`); emissions schema renamed and country list expanded.
- Polysun degradation now tracks the actual `last_replacement_year` instead of approximating with `n_replacements × int(total_life)` — handles fractional lifetimes and cycle-driven replacements correctly.
- Numba degradation kernel now treats SOC reversals as half-cycles (rainflow-aligned) and applies LFP temperature derating per timestep, matching the Python reference path.

### Fixed
- NPV discount factor now uses `(1 + r) ** Year` (time-0 NPV) instead of `(1 + r) ** (Year - 1)`. Affects all `cost_analysis_projection` outputs.

### Removed
- Out-of-scope kernels (`combined_energy_balance_kernel`, `batch_combined_energy_balance_kernel`) and non-core energy-system code paths. BREOS focuses on PV + battery simulation.

# BREOS validation suite

A standing benchmark that pins BREOS's PV chain against independent
references at seven sites on six continents, and turns any unintended model
drift into a CI failure. This is repo-side tooling: it is in the source
archive, but nothing in here is installed with the package.

## Layout

| Path | What it is | Committed? |
|---|---|---|
| `locations.json` | The validation sites + shared 4 kWp reference-system spec | yes |
| `data/weather/*.csv.gz` | PVGIS TMY hourly weather per site — the input BREOS runs on | yes (gitignore exception) |
| `data/references/*.json` | External reference results + every request parameter | yes |
| `baselines/breos_baseline.json` | BREOS's own outputs, snapshotted — the drift-test anchor | yes |
| `results/` | Freshly generated outputs | no (gitignored) |
| `REPORT.md` | Generated comparison report snapshot | yes |

## Workflow

```bash
uv run python validation/fetch_references.py         # fetch weather + references (network)
uv run python validation/run_breos.py                # run BREOS on the checked-in weather
uv run python validation/compare.py                  # table + REPORT.md
uv run pytest tests/test_validation_drift.py         # what CI runs
```

`run_breos.py --write-baseline` regenerates the drift-test anchor. Do that
**only** for intentional model changes, and note it in the changelog — the
whole point of the baseline is that it does not move silently.

## Reference sources

- **PVGIS v5.3 PVcalc** (`re.jrc.ec.europa.eu/api/v5_3/PVcalc`) — the EU
  JRC's own PV model (Huld et al. 2010) on the full multi-year SARAH3/ERA5
  satellite record. No API key. Worldwide coverage; this is the reference
  that works for every site. The TMY weather BREOS runs on comes from the
  same database, so this is the closest thing to a same-weather comparison
  among the public calculators.
- **NREL PVWatts v8** (`developer.nlr.gov/api/pvwatts/v8.json`) — the
  NREL/SAM reference implementation. `NREL_API_KEY` env var (free at
  https://developer.nlr.gov/signup/), falls back to `DEMO_KEY`. The fetcher
  tries NSRDB, then station-based `intl` data. Each reference records the
  fetch date, the API and SSC versions, the weather source and station, and
  `mismatched_inputs`: request parameters the API did not echo back
  unchanged. A reference is trusted when every input matches and the dataset
  is NSRDB or an `intl` station within 200 km; the band test skips the rest.
- **PVGIS TMY** (via `breos.weather.fetch_tmy_weather_data`) — the checked-in
  hourly weather inputs, trimmed to the five columns BREOS reads
  (`ghi`/`dni`/`dhi`/`temp_air`/`wind_speed`), rounded to physical precision
  and gzipped (~90 KB per site). The committed file is the deterministic
  input the drift test recomputes from — never regenerate it casually; a new
  fetch means a new baseline. If the suite outgrows in-repo data (more sites,
  sub-hourly, measured series), move it to a release asset or data repo with
  pinned checksums.

Deviations against these references bundle **weather-source differences with
model differences** (TMY vs multi-year record vs NSRDB stations). That is why
CI checks annual AC within ±10% of PVGIS, and the performance ratio (PR)
within ±8% of trusted PVWatts references: PR = annual AC / (annual
front-side POA × DC nameplate). PVWatts reports its own POA; for BREOS the POA
is an independent pvlib Perez transposition of BREOS's weather, so the ratio
takes the weather out without hiding a BREOS transposition error.
The *tight* guarantee is the self-baseline regression (0.1%), which catches
any unintended change to transposition, IAM, thermal, DC, loss, or inverter
modeling the moment it lands.

`run_breos.py` records that POA (`annual_poa_kwh_m2`) and the nameplate
(`dc_nameplate_kw`) next to each model's energies.

The [external validation](../docs/modeling/validation.md) page covers separate
parts of the model against measured data from NIST Gaithersburg, the DKA Solar
Centre, IEA PVPS Task 13, the UCY PHAETHON test-bed, the NREL Mesa single-axis
tracker, and a Reunion Island microgrid. It reports the measurement boundary and
limitations for each dataset instead of combining them into one accuracy score.

## What the numbers mean

BREOS is run with `isotropic` transposition, `perez`, `perez_diffuse` (the
default transposition and diffuse IAM), and focused model-choice variants for timestamp convention, IAM, PVsyst and SAPM
roof-temperature presets, and bifacial rear gain. Comparing isotropic and Perez
against PVGIS quantifies the transposition effect. The bifacial rows compare the
same 600 W module front-only and with infinite-sheds rear gain on the same
checked-in weather (`albedo=0.2`, `gcr=0.35`, row-center height 1.5, pitch 6.0),
isolating the rear-side contribution from module sizing and weather.

The equal-nameplate section separately compares 3×400 W monofacial with 2×600 W
bifacial front-only and rear-gain cases. It holds weather and common model
choices fixed, but it is an energy-model comparison—not a claim of equal area,
string layout, or bankable dense-row shading accuracy.

Alignment choices, so the three models see the same system: BREOS's default
PVWatts loss stack (~14.1%) is passed to PVWatts as `losses` with
`inv_eff=96`; PVGIS gets the combined `1 − (1−losses)·η_inv` (~17.5%) since
its single loss figure includes the inverter. Free-standing mount everywhere
(BREOS Faiman default ↔ PVWatts `array_type=0` ↔ PVGIS `mountingplace=free`),
albedo 0.2, same tilt/azimuth per site.

## Extending

- **Add a site**: add it to `locations.json`, run the three commands above,
  commit weather + reference + baseline + report.
- **Measured-data checks**: see [external
  validation](../docs/modeling/validation.md) for the completed analyses.
- **Same-weather oracle**: a PySAM PVWatts v8 run on the checked-in TMY CSVs
  is reported in [external validation](../docs/modeling/validation.md). Its
  outputs are not yet stored as a reference block.

## Data licensing

PVGIS data © European Union, 2001–2024, reuse permitted with attribution
(CC BY 4.0). PVWatts results courtesy of the NREL developer API under its
[terms of service](https://developer.nlr.gov/terms/).

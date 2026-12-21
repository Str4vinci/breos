# Required Inputs

The quickstart runs with packaged defaults: a Porto location preset, a bundled
demandlib-derived H0 load profile, packaged cost/emissions presets, and the
default PV module catalogue entry.

For a real study, bring your own project inputs and keep a record of where
they came from.

## Weather and API access

BREOS can fetch TMY/weather data through supported weather providers, or load
local weather files through the lower-level weather helpers.

- PVGIS-based TMY fetches do not require a user API key.
- To use NSRDB data, download it with your own NREL credentials and load the
  saved weather file locally. BREOS does not call the NSRDB API.
- Open-Meteo access is subject to Open-Meteo terms; commercial use may require
  a paid subscription.
- For reproducible or offline studies, keep the exact weather file/source
  used for the run.

GHI, DNI and DHI must be finite numbers in every row, including nighttime.
BREOS refuses DHI exceeding GHI by more than max(50 W/m², 10% of GHI),
or exceeding 20 W/m² when GHI is at most 1 W/m². Equality passes, and smaller
measurement discrepancies are preserved. These checks also run before weather
resampling and terrain-horizon shading. Fill gaps and repair inconsistent
readings explicitly while preserving a regular time grid; do not drop rows.
Dark rows with all three components zero are valid.

Klucher transposition additionally requires that positive DHI has nonzero GHI,
because it divides DHI by GHI. Very small nonzero GHI can still amplify this
ratio; passing the consistency tolerances does not establish suitability for
Klucher. Choose the transposition model for your prepared measurements.

Weather with GHI alone, such as a pyranometer or inverter-logger series, is
refused unless `irradiance_decomposition` names a pvlib model that estimates
DNI and DHI from it; see
[Weather with GHI only](../how-to/offline-weather.md#weather-with-ghi-only).
The estimated split passes the checks above by construction.

## Load profiles

BREOS bundles only the demandlib-derived H0 example profile. It is suitable
for examples and baseline residential simulations, and is the default,
`load_profile = "demandlib_h0"`.

For E-REDES, REE or the BDEW publication, provide licensed local CSV files
and pass `rlp_directory`:

```toml
load_profile = "eredes_btn_c"
rlp_directory = "/path/to/licensed/rlp/files"
resolution = "15min"
```

For measured smart-meter data or any other CSV, use `load_profile = "custom"`
and name the file, its column and its unit:

```toml
load_profile = "custom"
load_profile_file = "meter.csv"     # inside rlp_directory if that is set
load_profile_column = "meter_kw"    # needed only if the file has several value columns
load_profile_unit = "kW"            # W or kW (mean power), Wh or kWh (energy per row)
```

A file whose first column holds dates is placed by those dates, so its year may
start in any month. See [Load Profile Data](../legal/load-profile-data.md) for expected filenames
and the redistribution policy.

## Repairing measured data

The simulation refuses PV and load input with a gap, a NaN or infinite value,
or negative load. It does not fill them with zero, because a missing reading
is not a real zero. Measured data often has such readings, so BREOS provides
an explicit repair step, {py:func}`breos.io.repair_series <breos.repair.repair_series>`, that you run
before the simulation. It changes only what you ask it to change, refuses
what it cannot repair safely, and returns a report of every change.

```python
import pandas as pd
from breos import App
from breos.io import repair_series

measured = pd.read_csv("meter.csv", index_col=0, parse_dates=True)["W"]
repaired, report = repair_series(measured, kind="load", gap_fill="nearby_days")
repaired.to_csv("external_rlp/meter.csv")

app = App(
    {
        "location": "porto",
        "n_modules": 10,
        "annual_consumption_kwh": 4000,
        "load_profile": "custom",
        "rlp_directory": "external_rlp",
        "load_profile_file": "meter.csv",
        "load_profile_unit": "W",
    },
    input_repairs=[report],
)
app.simulate()
app.result()["provenance"]["input_repairs"]  # the report, as JSON
```

`custom` reads the file's one value column, here in W; see
[Load Profile Data](../legal/load-profile-data.md). The App still
scales that profile to `annual_consumption_kwh`, so the energies in the report
are those of the measured series before scaling.

What it does:

- **Index.** The index must be regular at one step (`freq`, inferred when
  omitted). Timestamps missing from that grid count as gaps; duplicate
  timestamps, an unsorted index, or timestamps off the grid raise. A
  timezone-aware index is stepped in absolute time, so a local index with a
  23-hour and a 25-hour day is regular. Pass `index=` (for example the
  simulation year) to also treat missing steps at the start or end as gaps.
- **Negative readings within the repair tolerance** are clipped to zero. By
  default, readings down to −10 W (`negative_clip_w=10.0`) are within the
  tolerance, in stretches lasting at most one hour (`max_negative_run="1h"`).
  This is a tolerance, not evidence that the readings are noise. A stretch's
  duration is its number of steps times the step length: four negative
  quarter-hours last exactly one hour and are clipped, five are refused; at
  hourly resolution one negative hour is clipped and two are refused. More
  negative readings, or a longer stretch, raise: for load they usually mean
  the meter recorded net flow (load minus on-site PV), and gross demand
  cannot be recovered without the PV data. Investigate such data, or raise
  `negative_clip_w` or `max_negative_run` explicitly.
- **Gaps** (missing timestamps, NaN, and ±inf) raise by default
  (`gap_fill="raise"`). With `gap_fill="nearby_days"`, each missing step gets
  the mean of the same time of day on up to `neighbour_days=2` donor days: the
  nearest days, within `window_days=7` either side of that step, that have a
  valid reading there. Load prefers days of the same type (weekday or
  weekend) and uses the other type only when no same-type day is in the
  window. Load follows the index's own clock, so 08:00 is 08:00 on both sides
  of a DST change; PV (`kind="pv"`) follows UTC, which is closer to solar
  time, and ignores the day type. Only original readings are donors, never
  filled ones. A step with no valid day in the window raises. Linear
  interpolation and zero fill are not offered.

  `window_days` bounds the donor search, not the length of missing data. With
  valid readings on both sides, a time of day can be missing on up to 14
  consecutive days (`2 * window_days`) and still be filled; a 15-day gap
  raises. In the middle of a long gap each step has a single donor day up to
  7 days away, of the other day type when no same-type day is in reach, so
  check whether that fill is acceptable before relying on it. A gap at the
  start or end of the series has donors on one side only and can be at most
  7 days long.

The report ({py:class}`~breos.repair.InputRepairReport`) lists each repaired run:
its issue (`"gap"` or `"negative"`), first and last timestamp, number of
steps, how many timestamps were missing and how many values were non-finite,
the method, the minimum, mean, and maximum value written, and the energy
added in Wh (a gap counts as zero before the repair). It also carries the
options used and the series energy before and after. `report.to_dict()` is
strict JSON. `App` records the reports it is given, unchanged, under
`provenance.input_repairs`; it does not check them against the file it loads.
Runs without `input_repairs` have no such key.

Weather files are not repaired by this step: the PV path has its own rules for
weather gaps. There is no config key or CLI option for repair yet, so it is a
Python step.

## PV system data

At minimum, provide the module count and either a module key from the built-in
catalogue or enough module data to extend the catalogue/lower-level PV
parameters.

For real systems, record:

- Module manufacturer/model and datasheet electrical parameters.
- Module count, tilt, azimuth, and any multi-array roof layout.
- Tracking mode, if applicable.
- Inverter/coupling assumptions, including DC/AC ratio and efficiency.

## Battery and financial assumptions

Battery, cost, tariff, and emissions defaults are examples, not universal
truth. For publishable or customer-facing studies, provide:

- Battery capacity, chemistry, usable SOC window, efficiency, and degradation
  model assumptions.
- Installed PV/battery costs, replacement costs, maintenance costs, tariffs,
  export compensation, inflation, and discount rate.
- Grid-emissions factor or country preset appropriate for the study year.

## Minimum reproducibility checklist

For each simulation, save:

- BREOS version and config file.
- Weather source or local weather file.
- Load profile source/license and annual consumption.
- PV module/inverter/battery datasheets or assumptions.
- Cost, tariff, and emissions assumptions.

See [Resources](../resources.md) for links to commonly used PV, RLP, weather,
and solar-resource sources.

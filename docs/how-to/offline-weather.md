# Run offline with cached weather

## Run the same place again

BREOS keeps each PVGIS or NASA POWER download, so a second run of the same place needs no
network and skips the download. There is nothing to set up. The copy is
used for the same request only. Other coordinates download again. For PVGIS,
so does another UTC offset, a different terrain-horizon setting, a new pvlib
version, or another calendar year (a leap year shares the copy of the year
before it). For NASA POWER, so does another
`weather_year`.

```bash
breos cache path    # where the downloads are
breos cache clear   # delete them
```

| Platform | Folder |
|---|---|
| Linux | `$XDG_CACHE_HOME/breos`, or `~/.cache/breos` |
| macOS | `~/Library/Caches/breos` |
| Windows | `%LOCALAPPDATA%\breos\Cache` |

Set the environment variable `BREOS_CACHE_DIR` to use another folder, or to
`off` to keep nothing.

A copy is used for 90 days, because the providers update their data from time
to time. After that BREOS downloads again, and if the provider does not answer
it uses the old copy and warns. `provenance.weather.retrieval` in the results records whether
the weather came from `"cache"` or `"download"`, and when it was downloaded.

For a study, do not rely on this cache: results would change when PVGIS updates
its data. Keep the weather file with the study, as the next sections show. A
`weather_file` or a matching file in `weather/` comes before a PVGIS download.

Open-Meteo responses have their own cache, `.cache.sqlite` in the working
directory, for 30 days.

## When PVGIS is not available

If PVGIS does not answer, BREOS can take the weather from
[NASA POWER](https://power.larc.nasa.gov/), which covers the whole world and
needs no account:

```bash
breos run --config config.toml --weather-provider nasa-power
```

or `weather_provider = "nasa-power"` in the config. BREOS never changes the
provider by itself, because the results would differ. With this setting it does
not read the `weather/` folder.

`weather_year` chooses the year:

| `weather_year` | Weather |
|---|---|
| `"typical"` (default) | Twelve real months, each the most typical of 2005 to 2023 in sunlight, temperature, humidity and wind (ISO 15927-4). Temperature, wind and humidity are blended over the eight hours on each side of a join |
| `"nearest-average"` | The one real year of 2005 to 2023 with yearly sunlight nearest to the average |
| A year, such as `2019` | That year. NASA POWER has them from 2001 |

`provenance.weather.year_selection` in the results names the year, or the year
of each month. A 29 February is left out, and filled for a leap year as for
PVGIS.

Where local time is not a whole number of hours from UTC, as in India, set
`resolution = "15min"`. The weather hours do not start on local hours there,
so BREOS refuses an hourly run.

NASA POWER differs from PVGIS in two ways:

- **There is no terrain shading.** PVGIS includes the hills on the horizon. The
  results record `horizon.status = "not_applied"`. Set
  [`horizon_profile`](sky-model-and-horizon.md) to add your own horizon.
- **The sunlight grid is coarse**, about 100 km. It misses local differences,
  for example near a coast or mountains.

Yearly sunlight on a surface tilted 30° toward the equator, for the typical year
of each provider. The PVGIS years are the files in `validation/data/weather/`:

| Site | PVGIS (kWh/m²) | NASA POWER (kWh/m²) | Difference |
|---|---:|---:|---:|
| Porto | 1937 | 1827 | -5.7 % |
| Berlin | 1276 | 1162 | -9.0 % |
| Nairobi | 1804 | 1805 | 0.0 % |
| Golden, Colorado | 2278 | 2048 | -10.1 % |
| Melbourne | 1876 | 1847 | -1.5 % |
| São Paulo | 1770 | 1665 | -5.9 % |
| New Delhi | 2164 | 1780 | -17.8 % |

PVGIS typical years differ among themselves too. Two downloads for Porto in
December 2026, for points 1 km apart, gave 1833 and 1897 kWh/m².

## Keep a weather file with the project

When the config uses a location *preset key*, BREOS scans a `weather/`
directory in the current working directory before fetching from PVGIS, and
silently reuses a file named `<location>_tmy_<year0>_<year1>_<source>.csv`, or
the same name gzip-compressed as `.csv.gz`. Seed the cache once while online:

```python
from pathlib import Path
from breos.weather import fetch_tmy_weather_data

Path("weather").mkdir(exist_ok=True)
tmy, _ = fetch_tmy_weather_data(
    latitude=41.1579,
    longitude=-8.6291,
    timezone="Europe/Lisbon",
)
tmy.to_csv("weather/porto_tmy_2005_2023_pvgis-sarah3.csv")
```

This manual CSV export is compatible with existing offline runs, but it has no
provenance sidecar and is therefore loaded with an `unknown` horizon status.
Calling `fetch_tmy_weather_data(..., save_to_file=True)` writes both the CSV
and its digest-bound `.csv.metadata.json` sidecar. Keep the two files together
and rename both with the same CSV basename if you adapt the generated filename
to a location preset.

Subsequent runs from the same working directory work without network access
(the log line `Found local weather file` confirms the cache hit). Custom
coordinate-dict locations do not read this folder; delete or rename the file to force a
fresh fetch. The filename's year part only needs to match the pattern; it is
metadata, not a lookup key.

If the directory holds more than one TMY file for the location, for example a
PVGIS and an NSRDB export for Porto, BREOS does not pick one: the run stops and
lists the candidates. Set `weather_source` to the filename's source part to
choose one:

```python
App({"location": "porto", "n_modules": 10, "annual_consumption_kwh": 4000,
     "weather_source": "pvgis-sarah3"})
```

or `breos run --config config.toml --weather-source pvgis-sarah3` from the
command line. A `weather_source` with no matching file is an error rather than
a PVGIS fetch. The file that was used, with its SHA-256 digest and the parsed
filename (including the source), is recorded under `provenance.weather`.

The file is restamped onto the year of `start_date` and must then cover that
whole calendar year. A file missing its first or last rows raises `ValueError`
that names the file and the missing span, rather than simulating a shorter
year. With a [`[period]`](../getting-started/configuration.md#simulate-part-of-a-year), the file needs to cover
only the window.

The repository's `validation/data/weather/` directory holds PVGIS TMYs for a
few preset locations as `.csv.gz` files, with the Porto file's sidecar. The
[case examples](../gallery/index.rst) ran on them: copy one, with its sidecar
if it has one, into `weather/` to reproduce a case offline, or name it with
`weather_file`.

## Name the weather file

A study that keeps its weather elsewhere, or under another name, can name the
file directly with `weather_file`:

```python
App({"location": "porto", "n_modules": 10, "annual_consumption_kwh": 4000,
     "weather_file": "inputs/porto_tmy.csv"})
```

or `weather_file = "inputs/porto_tmy.csv"` in a config file, or
`breos run --config config.toml --weather-file inputs/porto_tmy.csv`. A
relative path is taken from the working directory, as for `rlp_directory`
and `battery_temperature`. Any filename works, a gzip-compressed `.csv.gz` is
read as it is, and the location may be a preset or a coordinate dict. The
App then neither scans `weather/` nor fetches weather, and a missing file
is an error when the App is built. A digest-matching `.csv.metadata.json`
sidecar next to the file is read as for the cache, and the year rules above
apply.

### Date formats

ISO 8601 dates (`2025-01-13 14:00`) are the safest choice, and the format
BREOS writes. BREOS also reads:

| Format | Examples |
|---|---|
| Day, month, year | `13/01/2025 14:00`, `13.01.2025 14:00`, `13-01-25 2:00 PM` |
| Month, day, year | `01/13/2025 14:00`, `1/13/2025 2:00 PM` |
| Year, month, day | `2025/01/13 14:00`, `20250113 1400` |
| Month by its English name | `13-Jan-2025 14:00`, `Jan 13, 2025 14:00` |

One format holds for the whole file. The first two hold the same numbers, so
BREOS reads the column in the order that gives real dates which never go back
in time. It refuses a file that mixes formats or that fits both orders, such as
one that covers only 1 to 12 January. It also refuses dates that go back in
time, unless the year comes first: those cannot be misread, and a typical year
can hold months from different years. Battery-temperature files and load files
follow the same rules.

### Years and labels

The file must hold one year of weather, such as a TMY: a file that spans more
than one year is refused, because the App would restamp all its years onto
one calendar. Monte Carlo samples years from its own
`[montecarlo].weather_file` and refuses the App key. `weather_file` and
`weather_source` are alternatives: setting both in one config is an error,
and a `--weather-file` flag replaces a config file's `weather_source`. The
file's absolute path and SHA-256 digest are recorded as
`provenance.weather.path` and `provenance.weather.sha256`, and the path as
given as `provenance.resolved_config.weather_file`.

## Weather with GHI only

BREOS's PV model needs all three irradiance components: GHI, DNI and DHI.
Many measured series have only GHI, for example a pyranometer, an inverter
logger or some weather APIs. Set `irradiance_decomposition` to estimate DNI
and DHI from GHI with one of pvlib's decomposition models:

```toml
weather_file = "inputs/site_ghi.csv"   # columns: time, ghi, temp_air, wind_speed
irradiance_decomposition = "erbs_driesse"
```

or `breos run --config config.toml --irradiance-decomposition erbs_driesse`.
The models are `erbs_driesse` (recommended), `erbs`, `dirint`, `disc`,
`dirindex`, `boland`, `orgill_hollands` and `louche`. BREOS keeps each
model's DNI and takes DHI from closure, `GHI = DNI·cos(zenith) + DHI`, so the
split always adds up and DHI never exceeds GHI. DNI is zero with the sun
below the horizon and never exceeds the irradiance at the top of the
atmosphere, so GHI recorded near or below the horizon counts as diffuse. A
negative GHI reading, a sensor offset, is set to zero. The sun is placed where the PV model places it, so set
`solar_position` to match the file's timestamps as you would for any
weather. `disc`, `dirint` and `dirindex` take the air pressure from the site
altitude.

The key only fills a gap. Weather that already has DNI and DHI is used as
supplied, whatever the key says, and weather with GHI and only one of the
other two is refused. Without the key, GHI-only weather stops the run with
an error that names the key. Decomposition runs on the restamped weather at
its own resolution, before 15-minute resampling (any
`irradiance_resampling`, including `"quadrature"`) and any
`horizon_profile`, so both see a complete split.
`provenance.weather.irradiance_decomposition` records the model, the GHI
column it read and the sun-position method. Monte Carlo reads the same key,
and the optimizer reads `[simulation].irradiance_decomposition`. For a frame
in Python, call `breos.decompose_ghi(weather, location, "erbs_driesse")`.

A modelled split is an estimate. On the repository's PVGIS-SARAH3 TMY for
Porto, Erbs-Driesse's split of the same GHI changes annual yield by well
under 1 %; other models and other climates can differ by a few percent.

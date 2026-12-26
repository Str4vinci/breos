# Weather

Sources, loaders, and resampling utilities for solar irradiance and
temperature time series.

Local weather loading and PVGIS TMY helpers use the core install.
Open-Meteo historical fetching requires `breos[weather]`.

## Horizon provenance

Weather returned by BREOS records a `horizon` object in
`DataFrame.attrs["breos_weather_metadata"]`. Its `status` is one of:

- `applied`: the provider already applied a terrain-horizon profile;
- `not_applied`: the provider explicitly returned unshaded irradiance;
- `unknown`: BREOS cannot establish whether terrain shading is present.

PVGIS TMY requests apply the provider's default horizon by default. Pass
`use_horizon=False` to request unshaded PVGIS irradiance. This switch is
useful when a separate shading model will be applied; it does not itself apply
a user-defined profile.

At the App level, configure an inline circular horizon as azimuth/elevation
pairs:

```toml
horizon_profile = [
  [0, 4],
  [90, 12],
  [180, 3],
  [270, 7],
]
```

Azimuth is clockwise from north and both values are degrees. BREOS linearly
interpolates across north, including between the last and first point. It
zeros DNI while the apparent sun elevation is on or below that line and
removes the corresponding direct-horizontal component from GHI. DHI is kept:
the profile models far-horizon beam obstruction, not diffuse sky-view loss.

When this key is active and no cached weather matches, the App automatically
requests fresh PVGIS data with `use_horizon=False`. It refuses weather marked
`applied` (double-counting) or `unknown` (unsafe to decide). A local CSV is
therefore eligible only when its valid metadata sidecar records
`horizon.status = "not_applied"`.

Monte Carlo weather files do not yet carry equivalent per-file horizon
provenance, so `horizon_profile` is rejected by that workflow rather than
being applied to weather whose prior treatment is unknown.

When a weather fetcher saves a CSV, BREOS also writes a versioned sidecar named
`<weather-file>.csv.metadata.json`. The sidecar includes the CSV's SHA-256
digest, so provenance is only restored when it still matches the weather data.
Missing, malformed, legacy, or stale sidecars are safe to load, but their
horizon status is `unknown`. BREOS never infers horizon treatment from a
filename such as `pvgis-sarah3`.

## Loading from local files

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.weather.load_weather
   breos.weather.read_weather_csv
   breos.weather.AmbiguousWeatherError
   breos.weather.parse_weather_filename
   breos.weather.read_epw_file
```

## Fetching from external APIs

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.weather.fetch_tmy_weather_data
   breos.nasa_power.fetch_nasa_power_weather
   breos.weather.fetch_weather_data
   breos.weather.fetch_forecast_archive
   breos.weather.fetch_satellite_weather
```

## Resampling

Convert hourly weather to 15-minute steps. With `latitude` and `longitude`,
the resampler interpolates each irradiance component's clear-sky ratio
rather than the raw irradiance, so sunrise and sunset stay physically
consistent; without them it interpolates the components directly. Every
column is interpolated at each row's representative time from the weather
metadata: hourly means at the middle of their hour, read back at the middle
of each quarter-hour, and instant samples at their label plus any recorded
provider offset. The `irradiance_resampling` policies, the fallbacks and the
recorded diagnostics are described under
[Hourly weather at 15-minute resolution](../getting-started/configuration.md#hourly-weather-at-15-minute-resolution).

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.weather.resample_to_15min
```

## GHI-only weather

Estimate DNI and DHI from GHI with a pvlib decomposition model when the
weather has GHI only. The App, Monte Carlo and the optimizer do this when
`irradiance_decomposition` is set; see
[Weather with GHI only](../how-to/offline-weather.md#weather-with-ghi-only).

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.pv.decomposition.decompose_ghi
```

## Helpers

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.weather.extract_ambient_temperature
   breos.weather.preload_weather_by_year
```

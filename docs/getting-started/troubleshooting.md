# Troubleshooting

Start with a configuration dry run. It needs no config file, weather download,
or simulation:

```bash
breos run --location porto --n-modules 10 \
  --annual-consumption-kwh 4000 --dry-run
```

If this succeeds, BREOS is installed and its packaged presets are readable.

## A config key or preset is rejected

BREOS rejects unknown top-level keys instead of silently applying a default.
Check packaged option names with:

```bash
breos list locations
breos list modules
breos list cost-presets
breos list emissions
breos list load-profiles
breos list battery-models
```

Use `breos validate-config config.toml` to see a concise resolved summary, or
`breos run --config config.toml --dry-run` for the complete JSON form. Config
files are flat TOML or JSON mappings plus the tables listed in the
[configuration key reference](config-reference.md), such as `[costs]`,
`[tariff]`, `[smart_charging]`, `[period]`, `[[pv_arrays]]`, `[sweep]` and
`[montecarlo]`. Keys inside a table are checked as strictly as top-level
keys.

## Weather download fails

The quickstart simulation loads a matching file from the current working
directory's `weather/` folder when available; otherwise it uses the PVGIS
weather it kept from an earlier run of the same place, or fetches it. Check
internet access and retry before changing model settings. If PVGIS is down, run
with `--weather-provider nasa-power`; if NASA POWER is down, run with
`--weather-provider pvgis`. The error message names the other service. See
[When PVGIS is not available](../how-to/offline-weather.md#when-pvgis-is-not-available).

For repeatable or offline work, seed the weather cache as shown in
[Run offline with cached weather](../how-to/offline-weather.md).
To use NSRDB data, download it separately with your own NREL credentials and
load the saved weather file locally. Custom coordinate-dict locations do not
read the `weather/` folder; name their file with `weather_file`.

## An optional command cannot import a dependency

The base package contains the simulation core. Install only the extras needed
by the workflow:

```bash
pip install "breos[plots]"          # Matplotlib plotting helpers
pip install "breos[optimization]"   # pymoo optimization
pip install "breos[weather]"        # Open-Meteo historical weather
pip install "breos[fast]"           # Numba dispatch accelerator
pip install "breos[excel]"          # Excel meter files
pip install "breos[parquet]"        # Parquet tables of a Monte Carlo study
```

The `fast` extra installs Numba for the optional compiled dispatch backend.
The default `execution_backend = "auto"` uses it as soon as it is installed,
and uses the Python backend otherwise, without a warning. Results are the same
either way: the Python backend is the numerical reference, and the compiled
one reproduces it bit for bit. The one exception is
[strings with module shading](../how-to/sky-model-and-horizon.md#numba-and-module-shading).
The `execution` block of a result's provenance
records the backend that ran (`execution_backend`) and the one asked for
(`requested_execution_backend`).

To choose a backend by name, set the App configuration key
`execution_backend = "python"` or `"numba"`, set
`[montecarlo].execution_backend`, or pass the backend argument of an
optimization entry point. `"numba"` without the extra stops the run before it
starts. The first run in a new environment compiles the kernels, which takes
some seconds; the compiled code is cached on disk for later runs.
The backend chooses the battery dispatch loop, the native rainflow scan, the
solver of strings with module shading, and the inverter conversion of each step
when an efficiency curve, an AC cable or temperature derating is set. A PV-only
study with none of these settings takes the same vectorized balance either way;
`numba` for one changes only the toolchain recorded in its provenance.

Core imports, help, option discovery, and configuration validation do not load
Matplotlib. If an actual plotting command reports that its configuration
directory is not writable, point Matplotlib at a writable cache location:

```bash
export MPLCONFIGDIR="/tmp/matplotlib-cache"
```

## A run takes longer than expected

The first run may spend time downloading weather. Hourly simulations are the
fastest normal path; 15-minute simulations process four times as many steps.
Long projection horizons, Monte Carlo runs, parameter sweeps, and optimizers
repeat the core simulation and can take substantially longer.

Validate with `--dry-run` first. For an initial real run, use hourly resolution,
a one-year projection, and no sweep or Monte Carlo section, then restore the
study settings after the basic workflow succeeds.

## Results look surprising

Inspect the dry-run output before interpreting the result. It shows the chosen
module, array geometry, inverter rating, battery SOC window, loss assumptions,
cost preset, and emissions preset. Packaged values make examples runnable; they
are not substitutes for project-specific weather, demand, equipment, tariff,
and emissions inputs.

Typical Meteorological Year weather is representative rather than a forecast
for a particular year. See [Required Inputs](inputs.md) and
[Interpreting results](interpreting-results.md) for the assumptions and output
definitions that most often explain unexpected values.

## Reporting a reproducible problem

Include the BREOS version (`breos --version`), Python version, operating system,
the smallest config that reproduces the problem, the complete error, and whether
the no-network dry run succeeds. Do not include private API keys or licensed
load-profile data in a public issue.

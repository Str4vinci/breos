# Simulate any site by coordinates

Any site works without a packaged preset — pass coordinates and an IANA
timezone instead of a location key:

```toml
location = { latitude = 48.2082, longitude = 16.3738, timezone = "Europe/Vienna" }
n_modules = 12
annual_consumption_kwh = 4500
battery_kwh = 5.0
cost_preset = "residential_at"
emissions_country = "AT"
```

Tilt and azimuth are auto-estimated from the latitude when not set. For a
country without a cost preset, set your own prices under `[costs]`;
`breos list cost-presets` shows the countries there are.

A `*` in that list marks a preset with provisional prices: they come from a
single seller or a comparison site, or their source leaves open what they
include. Check them against offers of your own before you rely on a result.

These countries have no preset, because one flat import and export price does
not describe a home there:

| Country | Why |
| --- | --- |
| Lithuania, Romania | Exported energy is credited against later imports (net metering), which BREOS does not model |
| Hungary | The first 2523 kWh of a year are cheaper |
| Slovenia | The export price depends on the season and the time of day; a [`[tariff]`](../getting-started/config-reference.md#tariff) can describe it |
| Malta | No public price for a PV system or a battery was found |

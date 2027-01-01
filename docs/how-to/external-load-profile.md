# Use an external load profile

Only the demandlib-derived H0 profile (`"demandlib_h0"`) ships
with BREOS. For the other standard profiles, download the source CSVs yourself
under terms that permit your use, put them in a local directory, and point
`rlp_directory` at it.
[Load Profile Data](../legal/load-profile-data.md) lists the exact expected
filenames per profile key:

```toml
rlp_directory = "external_rlp"
location = "porto"
n_modules = 10
annual_consumption_kwh = 4000
battery_kwh = 5.0
load_profile = "eredes_btn_c"
resolution = "15min"
cost_preset = "residential_pt"
emissions_country = "PT"
```

A runnable template also ships in the repository as
`configs/examples/external-rlp.toml`.

## Open datasets to start from

These are outside BREOS. Check the terms yourself before you use them; this table
is what their pages said on 1 January 2027.

| Dataset | What it holds | Licence of the data | May be passed on |
| --- | --- | --- | --- |
| [WPuQ](https://doi.org/10.5281/zenodo.5642902) | 38 houses in Lower Saxony, Germany, measured from 2018 to 2020, with the heat pump on its own meter | CC BY 4.0 | Yes, with credit |
| [End-Use Load Profiles](https://doi.org/10.25984/1876417) (ResStock and ComStock) | Simulated homes and commercial buildings in the United States, every 15 minutes | CC BY 4.0 | Yes, with credit |
| [dsgrid building profiles](https://data.openei.org/submissions/8446) | Simulated hourly sector totals in the United States, from 2010 to 2050 | CC BY 4.0 | Yes, with credit |
| [demand.ninja](https://www.renewables.ninja/about) | Simulated hourly heating and cooling demand anywhere | CC BY-NC 4.0; the [code](https://github.com/renewables-ninja/demand-ninja) is BSD-3-Clause | Not for commercial use |
| [EPRI Load Shape Library](https://loadshape.epri.com) | Typical days by end use in the United States | [EPRI terms of use](https://www.epri.com/help/privacy/terms-of-use) | No, without written permission |

The EPRI library gives typical days, not a year, so BREOS cannot read it as it is.
demand.ninja models heating and cooling only, from a power per degree that you choose.
Choose it as electric power, after the efficiency of the heat pump or air conditioner,
and add the rest of the load.

### A German home with a heat pump

Download `2019_data_60min.hdf5` (111 MB) from WPuQ, install `h5py`, and add the two
meters of one house:

```python
import h5py
import pandas as pd

with h5py.File("2019_data_60min.hdf5") as file:
    home = file["NO_PV/SFH19"]
    rows = {part: home[part]["table"][:] for part in ("HOUSEHOLD", "HEATPUMP")}

stamps = pd.to_datetime(rows["HOUSEHOLD"]["index"], unit="s", utc=True)
power = pd.DataFrame({part: table["P_TOT"] for part, table in rows.items()}, index=stamps)
power.sum(axis=1, skipna=False).rename("load_w").to_csv("heat-pump-home.csv", index_label="time")
print(power.sum() / 1000)  # 3426 kWh for the house, 2131 kWh for the heat pump
```

```toml
location = { latitude = 52.1, longitude = 9.4, timezone = "Europe/Berlin" }
n_modules = 20
annual_consumption_kwh = 5557       # the two meters together; BREOS scales the file to this
battery_kwh = 10.0
load_profile = "custom"
load_profile_file = "heat-pump-home.csv"
load_profile_unit = "W"
cost_preset = "residential_de"
emissions_country = "DE"
```

The heat pump ran in the weather of 2019. A simulation with a typical weather year
pairs cold days with other days' sun, which matters for a study of winter
self-consumption. For that, use [weather](offline-weather.md) of the same year and place.

Six of the 33 houses without PV have missing readings in 2019. BREOS refuses such a file; see
[Repairing measured data](../getting-started/inputs.md#repairing-measured-data).

### An office in the United States

From ComStock 2025 release 3, download the
[medium offices of New York State](https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2025/comstock_amy2018_release_3/timeseries_aggregates/by_state/upgrade%3D0/state%3DNY/up0-ny-mediumoffice.csv).
Its timestamps are the ends of the intervals in Eastern Standard Time, so the code
moves them to the start and writes the offset:

```python
import pandas as pd

column = "out.electricity.total.energy_consumption.kwh"
table = pd.read_csv("up0-ny-mediumoffice.csv", usecols=["timestamp", column], parse_dates=["timestamp"])
start = table["timestamp"] - pd.Timedelta(minutes=15)
load = table.set_index(start.dt.tz_localize("-05:00"))[column]
load.rename("load_kwh").to_csv("office.csv", index_label="time")
```

```toml
location = { latitude = 40.7, longitude = -74.0, timezone = "America/New_York" }
resolution = "15min"
annual_consumption_kwh = 150000     # your building's own use
load_profile = "custom"
load_profile_file = "office.csv"
load_profile_unit = "kWh"
```

The file is the sum of many simulated offices, so its peaks are lower and smoother
than those of one building. Do not use it to study peak charges.

### Use a profile in another time zone

BREOS places times with an offset at the clock of the study's time zone. A New York
office in a study of Porto would start work at 13:00. To keep its daily hours,
leave out the offset: in the office example, write `table.set_index(start)`.

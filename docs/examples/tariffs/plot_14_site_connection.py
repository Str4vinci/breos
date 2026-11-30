"""Site import and export ratings
==============================

Run the Porto vehicle-export example for one year at 15-minute resolution
with the home battery also allowed to export in peak periods. Apply two site
ratings and see how much power reaches the grid, how much PV is curtailed,
and whether the house has unmet demand.

.. code-block:: toml

   [smart_charging]
   mode = "discharge_only"
   discharge_periods = ["peak"]
   export_periods = ["peak"]

   [export]
   prices = { peak = 0.22 }
   site_import_limit_kva = 3.5
   site_export_limit_kva = 1.5
   site_power_factor = 0.9
"""

import matplotlib.pyplot as plt
from gallery_results import load_case, table

case = load_case("site_connection")
rows = case.csv("connections.csv").set_index("connection")
case.stamp()

fig, ax = plt.subplots(figsize=(7, 3.4), constrained_layout=True)
peaks = rows[["peak_import_kw", "peak_export_kw"]].rename(
    columns={"peak_import_kw": "Import", "peak_export_kw": "Export"}
)
peaks.T.plot.barh(ax=ax)
ax.set_xlabel("Peak 15-minute power (kW)")
ax.set_ylabel("")
ax.legend()

report = rows.drop(columns=["peak_import_kw", "peak_export_kw"]).rename(
    columns={
        "grid_export_kwh": "Total grid export (kWh)",
        "battery_export_kwh": "Battery export (kWh)",
        "vehicle_export_kwh": "Vehicle export (kWh)",
        "site_pv_dc_curtailed_kwh": "PV DC curtailed by site rating (kWh)",
        "site_load_unserved_kwh": "Unserved house demand (kWh)",
    }
)
table(report.reset_index())

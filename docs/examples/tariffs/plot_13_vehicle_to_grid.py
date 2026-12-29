"""Vehicle export on a bi-hourly tariff
=====================================

Compare V2G with V2H on the same Porto PV and battery system, vehicle,
and driving schedule. V2G can export remaining charger power in peak
periods, subject to the next departure target. The study uses committed
Porto PVGIS weather and illustrative equipment costs and electricity prices.

.. literalinclude:: /../configs/examples/vehicle-to-grid-portugal.toml
   :language: toml
   :caption: configs/examples/vehicle-to-grid-portugal.toml
"""

# sphinx_gallery_thumbnail_number = 1
import matplotlib.pyplot as plt
from gallery_results import load_case, money, say, table

case = load_case("vehicle_to_grid")
rows = case.csv("households.csv").set_index("mode")
comparison = case.json("comparison.json")
currency = case.manifest["currency"]
case.stamp()

# %%
# First-year electricity at the meter
# -----------------------------------

fig, ax = plt.subplots(figsize=(7, 3.4), constrained_layout=True)
energy = rows[["grid_import_kwh", "grid_export_kwh", "vehicle_export_kwh"]].rename(
    columns={
        "grid_import_kwh": "Grid import",
        "grid_export_kwh": "Total export",
        "vehicle_export_kwh": "Vehicle export",
    }
)
energy.T.plot.barh(ax=ax)
ax.set_xlabel("Year-one energy (kWh)")
ax.set_ylabel("")
ax.legend(title="Vehicle mode")

report = rows[["departures_short", "drive_unserved_kwh"]].rename(
    columns={"departures_short": "Short departures", "drive_unserved_kwh": "Unserved driving (kWh)"}
)
table(report.reset_index())

# %%
# Vehicle economics
# -----------------

if comparison["comparable"]:
    text = (
        "The discounted vehicle benefit over V2H is "
        f"{money(comparison['npv'], currency)} after the equipment premium and pack wear. "
        "This includes "
        f"{money(comparison['vehicle_export_revenue_npv'], currency)} of discounted vehicle export revenue."
    )
else:
    text = f"The vehicle comparison is unavailable because {comparison['reason']}."
say(text)

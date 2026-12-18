"""
Many panels on one roof: which positions to use
================================================

A roof often has room for more modules than the house needs, and shade makes
some positions worth less than others. All of them face the same way, so the
sun angles, the sky model and the reflection losses are the same for each, and
only the shade differs. :func:`breos.prepare_site` computes the shared part
once, and then evaluates each position's shade.

The roof is in Porto, faces south at 30° and has 5 rows of 12 module
positions. A chimney takes one position, and a taller building stands to the
west. This is the calculation. ``panel_shading`` gives each position's
shading table, which would normally come from a layout tool that holds the 3D
scene:

.. literalinclude:: /../tools/regenerate_gallery_results.py
   :language: python
   :pyobject: panel_positions
   :end-before: clear =
   :dedent: 4
   :lines: 4-
   :caption: tools/regenerate_gallery_results.py
"""

# %%
# The stored runs
# ---------------

# sphinx_gallery_thumbnail_number = 1
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gallery_results import load_case, number, say, table

case = load_case("panel_positions")
positions = case.csv("positions.csv")
rows, columns = case.manifest["rows"], case.manifest["columns"]
clear_kwh = case.manifest["clear_kwh"]
case.stamp()

# %%
# The yearly energy of each position
# ----------------------------------
# Each square is one module's DC energy over the year, after losses, with the
# eaves at the bottom. The building takes the afternoon sun from the left side
# of the roof. The chimney shades the modules beside it and above it.

grid = np.full((rows, columns), np.nan)
grid[positions["row"], positions["column"]] = positions["year_kwh"]
fig, ax = plt.subplots(figsize=(11, 4.8))
image = ax.imshow(grid, origin="lower", cmap="viridis", aspect=1.3)
for (row, column), kwh in np.ndenumerate(grid):
    if np.isfinite(kwh):
        dark = kwh < np.nanmean(grid)
        ax.text(column, row, f"{kwh:.0f}", ha="center", va="center", color="white" if dark else "black")
chimney_row, chimney_column = case.manifest["chimney"]
ax.text(chimney_column, chimney_row, "chimney", ha="center", va="center", fontsize=8)
ax.set_xticks(range(columns), [str(column + 1) for column in range(columns)])
ax.set_yticks(range(rows), [str(row + 1) for row in range(rows)])
ax.set_xlabel("Column, west to east")
ax.set_ylabel("Row, from the eaves up")
ax.grid(False)
fig.colorbar(image, label="DC energy after losses (kWh/year)")
fig.tight_layout()

# %%
# Three ways to place 24 modules
# ------------------------------

ranked = positions.sort_values("year_kwh", ascending=False)
layouts = {
    "The 24 best positions": ranked.head(24),
    "The two lowest rows": positions[positions["row"] < 2],
    "The 24 worst positions": ranked.tail(24),
}
table(
    pd.DataFrame(
        {
            "Layout": list(layouts),
            "DC energy (kWh/year)": [chosen["year_kwh"].sum() for chosen in layouts.values()],
            "Lost to shade (%)": [100 * (1 - chosen["year_kwh"].mean() / clear_kwh) for chosen in layouts.values()],
            "November to February (kWh)": [chosen["winter_kwh"].sum() for chosen in layouts.values()],
        }
    ),
    **{"DC energy (kWh/year)": ".0f", "Lost to shade (%)": ".1f", "November to February (kWh)": ".0f"},
)

# %%

# sphinx_gallery_start_ignore
best, low, _ = (chosen["year_kwh"].sum() for chosen in layouts.values())
first, last = ranked.iloc[0], ranked.iloc[-1]
say(
    f"The best position gives {number(first['year_kwh'])} kWh a year and the worst {number(last['year_kwh'])} kWh, "
    f"{100 * (1 - last['year_kwh'] / first['year_kwh']):.0f} % less. Choosing the 24 best positions instead of filling "
    f"the two lowest rows gives {number(best - low)} kWh more a year from the same modules.",
    "Each value is the energy of one module at its own maximum power point. It ranks positions. It is not the "
    "energy of a string, where a shaded module also limits its neighbours. For the chosen layout, run an App with "
    "the modules' shading in `pv_strings`, which models that loss.",
)
# sphinx_gallery_end_ignore

# %%
# :doc:`/how-to/sky-model-and-horizon` describes the shading table and shows how
# to give each module of a string its own shade.
#
# .. sphinx-gallery drops a final code block whose code is all hidden, output
#    included; this closing text block keeps the summary above.

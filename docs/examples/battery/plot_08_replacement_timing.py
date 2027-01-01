"""
Battery replacement timing near the end of the project
======================================================

BREOS replaces a battery pack when its usable capacity falls to the
end-of-life threshold (``battery_eol_percentage``, 70 % by default), and the
economics pay the new pack's full price at that moment. If the replacement lands
just before the project horizon, the household pays for a nearly new pack
and the project ends before it is used. NPV savings then drop by almost the
price of a pack, for a design that is no worse than its neighbours.

By default BREOS therefore skips a replacement in the last three years of the
project (``battery_replacement_min_remaining_years = 3``): the worn pack
stays in use. This page first switches that rule off and shows the drop
twice, by moving the horizon and by adding modules. It then shows how an
estimated battery residual value at the horizon smooths the drop, and what the
rule changes. The runs are the quickstart home
(:doc:`/gallery/getting_started/plot_01_first_home`) with the estimate
switched on and two more changes. The battery is replaced at 80 % of its
capacity, because at 70 % it stays in use for the whole project. The inverter
is not replaced, so that only the battery's timing moves the NPV:

.. literalinclude:: /../configs/examples/quickstart.toml
   :language: toml
   :caption: configs/examples/quickstart.toml

.. code-block:: toml

    battery_eol_percentage = 0.80
    inverter_lifetime_years = "never"
    battery_replacement_min_remaining_years = 0  # the default is 3

    [terminal_value]
    basis = "battery_health_fraction"

**Estimated battery residual value.** At the end of the project, BREOS
optionally estimates the installed battery's residual value by scaling its
replacement cost by the fraction of capacity health remaining above the
replacement threshold. This assumes value declines linearly with that
fraction. The discounted estimate is reported alongside the NPV excluding
residual value; it does not estimate resale proceeds. Payback and LCOE
exclude it. The result keeps ``npv_savings`` and adds
``terminal_health_credit`` (the estimate at the horizon),
``terminal_health_credit_npv`` (discounted) and
``npv_savings_terminal_adjusted`` (the NPV including it). See
`Estimated battery residual value <../../getting-started/configuration.html#estimated-battery-residual-value>`__
for the formula.
"""

# %%
# The stored runs
# ---------------

# sphinx_gallery_thumbnail_number = 1
import matplotlib.pyplot as plt
from gallery_results import load_case, money, say, table

case = load_case("replacement_timing")
all_horizons = case.csv("horizons.csv")
modules = case.csv("modules.csv")
horizons = all_horizons[all_horizons["min_remaining_years"] == 0].reset_index(drop=True)
currency = case.manifest["currency"]
case.stamp()

# %%
# Moving the horizon
# ------------------
# The same system, valued over 6 to 25 years. Every other input is the same,
# so the yearly energy and degradation are identical up to each horizon.

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(horizons["projection_years"], horizons["npv_savings"], "o-", color="#EE6677",
        label="NPV excluding residual value")  # fmt: skip
ax.plot(
    horizons["projection_years"],
    horizons["npv_savings_terminal_adjusted"],
    "s-",
    color="#228833",
    label="NPV including estimated residual value",
)
for years in horizons.loc[horizons["battery_replacements"].diff() > 0, "projection_years"]:
    ax.axvline(years, color="0.6", ls=":")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(horizons["projection_years"])
ax.set_xlabel("Project horizon (years)")
ax.set_ylabel(f"{currency}")
ax.set_title("NPV savings against the project horizon")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()

# %%

# sphinx_gallery_start_ignore
by_years = horizons.set_index("projection_years")
jumps = by_years.index[by_years["battery_replacements"].diff() > 0]
lines = []
for years in jumps:
    before, after = by_years.loc[years - 1], by_years.loc[years]
    lines.append(
        f"From {years - 1} to {years} years a replacement enters the project (at "
        f"{after['last_replacement_years']:.2f} years): NPV savings fall from {money(before['npv_savings'], currency)} "
        f"to {money(after['npv_savings'], currency)}, although the longer project earns one more year of savings. "
        f"The pack ends at {after['battery_soh_end_pct']:.1f} % health, and its estimated residual value, "
        f"{money(after['terminal_health_credit_npv'], currency)} discounted, keeps the NPV including it rising: "
        f"{money(before['npv_savings_terminal_adjusted'], currency)} to "
        f"{money(after['npv_savings_terminal_adjusted'], currency)}."
    )
say(*lines)
# sphinx_gallery_end_ignore

# %%
# Adding modules
# --------------
# A bigger array charges the battery harder, so it ages slightly faster and
# its replacement comes a little earlier. Near the horizon that can move the
# replacement from just after the end to just before it. This sweep uses a
# 14-year horizon, where that happens.

counts = modules[modules["min_remaining_years"] == 0].set_index("n_modules")
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(counts.index, counts["npv_savings"], "o-", color="#EE6677", label="NPV excluding residual value")
ax.plot(counts.index, counts["npv_savings_terminal_adjusted"], "s-", color="#228833",
        label="NPV including estimated residual value")  # fmt: skip
for count, row in counts.iterrows():
    ax.annotate(
        f"{row['battery_replacements']:.0f} replacement" + ("s" if row["battery_replacements"] != 1 else ""),
        (count, row["npv_savings"]),
        textcoords="offset points",
        xytext=(0, -16),
        ha="center",
        fontsize=8,
    )
ax.set_xlabel("PV modules")
ax.set_ylabel(currency)
ax.set_title(f"NPV savings against the array size, {modules['projection_years'].iloc[0]}-year horizon")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()

# %%

table(
    counts.reset_index()[["n_modules", "pv_kwp", "replacement_times_years", "battery_soh_end_pct", "npv_savings",
                          "terminal_health_credit_npv", "npv_savings_terminal_adjusted"]].rename(
        columns={
            "n_modules": "Modules",
            "pv_kwp": "kWp",
            "replacement_times_years": "Replacements at (years)",
            "battery_soh_end_pct": "Final health (%)",
            "npv_savings": "NPV excluding residual value",
            "terminal_health_credit_npv": "Estimated residual value (discounted)",
            "npv_savings_terminal_adjusted": "NPV including estimated residual value",
        }
    ),
    **{"NPV excluding residual value": ".0f", "Estimated residual value (discounted)": ".0f",
       "NPV including estimated residual value": ".0f", "kWp": "g"},
)  # fmt: skip

# %%

# sphinx_gallery_start_ignore
horizon = int(modules["projection_years"].iloc[0])
cliff = counts["battery_replacements"].diff().fillna(0).gt(0)
lines = []
if cliff.any():
    count = int(counts.index[cliff][0])
    before, after = counts.loc[count - 1], counts.loc[count]
    days = (horizon - after["last_replacement_years"]) * 365
    lines.append(
        f"Going from {count - 1} to {count} modules, the replacement lands at "
        f"{after['last_replacement_years']:.4f} years, about {days:.0f} days before the {horizon}-year horizon. "
        f"NPV savings fall from {money(before['npv_savings'], currency)} to {money(after['npv_savings'], currency)}, "
        f"a drop of {money(before['npv_savings'] - after['npv_savings'], currency)} for one more module. With the "
        f"estimated residual value, the new pack's {after['battery_soh_end_pct']:.1f} % health is worth "
        f"{money(after['terminal_health_credit_npv'], currency)}, and the NPV including it moves smoothly: "
        f"{money(before['npv_savings_terminal_adjusted'], currency)} to "
        f"{money(after['npv_savings_terminal_adjusted'], currency)}."
    )
# The gallery shows a cell's output only when its last statement is an expression.
say(*lines)
# sphinx_gallery_end_ignore

# %%
# Not buying the last pack
# ------------------------
# With the default ``battery_replacement_min_remaining_years = 3`` the worn
# pack stays in use, below its threshold, when less than three years are left.

default = all_horizons[all_horizons["min_remaining_years"] == 3]
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(horizons["projection_years"], horizons["npv_savings"], "o-", color="#EE6677", label="Every replacement bought")
ax.plot(default["projection_years"], default["npv_savings"], "s--", color="#4477AA",
        label="No replacement in the last three years (default)")  # fmt: skip
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(horizons["projection_years"])
ax.set_xlabel("Project horizon (years)")
ax.set_ylabel(f"{currency}")
ax.set_title("NPV savings excluding residual value, with and without the rule")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()

# %%

# sphinx_gallery_start_ignore
by_rule = all_horizons.pivot(index="projection_years", columns="min_remaining_years", values="npv_savings")
bought = all_horizons.pivot(index="projection_years", columns="min_remaining_years", values="battery_replacements")
skipped = by_rule.index[bought[0] > bought[3]]
sizes = modules.pivot(index="n_modules", columns="min_remaining_years", values="battery_replacements")
assert len(skipped) and (sizes[3] == 0).all() and (sizes[0] > 0).any()
first = int(skipped.max()) + 1
say(
    f"The rule skips the replacement for projects of {skipped.min()} to {skipped.max()} years, and for every design "
    f"in the module sweep above. It does not remove the drop: it moves it to {first} years, where "
    f"{first - horizons.set_index('projection_years').loc[first, 'last_replacement_years']:.1f} years are left after "
    f"the replacement and NPV savings fall from {money(by_rule.loc[first - 1, 3], currency)} to "
    f"{money(by_rule.loc[first, 3], currency)}."
)
# sphinx_gallery_end_ignore

# %%
# Which number to use
# -------------------
# The NPV excluding residual value is what the household pays and saves
# within the horizon, and it stays the headline. Read it with the replacement
# times next to it: a design that buys a pack late in the project looks worse
# than it is. The NPV including the estimated residual
# value is a sensitivity that says how much of that is timing. When designs
# are ranked by NPV, for example in a sweep, check both.

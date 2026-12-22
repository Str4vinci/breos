# ADR 0011. Site grid connection limits

Status: Implemented for 0.9.0. See #520 and [ADR 0010](0010-vehicle-to-grid.md).

## Connection rating

Add optional `site_import_limit_kva` and `site_export_limit_kva` to the
`[export]` table introduced by ADR 0010. Either limit can be set on its own,
including at a PV-only site on flat prices. Keep `[export].prices` required
whenever a vehicle or battery can export in tariff periods.

`site_power_factor` defaults to 1 and must be finite and in (0, 1]. Each
configured limit must be finite. Import capacity is positive. Export capacity
can be zero to disable export. Convert each limit once to average power at the
site meter as `kVA × 1000 × site_power_factor`. At 0.9 power factor a 6 kVA
connection allows 5,400 W, or 1.35 kWh per 15-minute step. An omitted limit
leaves that direction unrestricted. Record the supplied ratings and resolved W
in the run provenance.

The limits govern aggregate import and export in the dispatch ledger. The
bill continues to use the meter-net flows described in ADR 0010. The limits
are fixed across the project. Operator-controlled limits, phase imbalances,
reactive power and outage duration are outside this model.

## Dispatch

Serve the house first. PV and allowed storage discharge can still support the
load when its demand exceeds the connection rating. Apply the import rating to
the remaining grid demand, including inverter standby and store charging.
Household demand above what the site can supply is reported as
`Site_Load_Unserved`, while `Houseload` keeps the requested demand. Recalculate
the controller's and vehicle's available import headroom from that rating and
from draws already committed at each step. The existing
`[smart_charging].grid_import_limit_w` retains its additional restriction on
grid charging, including when a site limit is also present. Missing an EV
departure target remains visible through the existing departure shortfall.

In an export period, use the PV in this order (amended for 0.9.1, #626):

1. Serve the house.
2. Charge what the vehicle must have before its departure.
3. Export PV up to the site limit.
4. Store the PV that would be curtailed, within the charging limits: first in
   the stationary battery, then in the vehicle.
5. Export from a store only with export room left and when that store is not
   charging.
6. Curtail the rest.

The stationary step still runs before the vehicle step and does not read it
(ADR 0005 V4). When both stores charge in one step, the battery therefore
takes the PV above the limit first, and the vehicle's mandatory charge comes
from the PV below it, which lowers PV export and curtails nothing more. An
export room or excess within 1 µW of zero counts as zero: a rounding residue
would otherwise make the vehicle charger pay its start-up loss to export
nothing.

Direct PV surplus claims export capacity first. The stationary battery has
first use of the remaining headroom, followed by the plugged-in vehicle, in
the order specified by ADR 0010. Limit each store's discharge before updating
its energy, origins, losses and wear. Curtail PV only when its own surplus
exceeds the rating and no store can take it. Attribute the withheld AC and its proportional share of
that step's inverter losses to curtailed DC. This aggregate calculation applies
to the single- and multiple-inverter paths, except that a step in which PV
charged an AC-coupled battery behind an inverter with `charges_battery = false`
splits the cut between the two groups of inverters (ADR 0004 C15). Report the result in
`Site_PV_DC_Curtailed`, a subset of `PV_DC_Curtailed`. The PV energy balance
counts total DC curtailment once.

For example, 5 kW of PV surplus, 3 kW of battery export and 2 kW of vehicle
export at a 6 kW site cap yield 5 kW of PV export and 1 kW of battery export.
At a 4 kW cap, the site exports 4 kW of PV and curtails 1 kW of PV surplus.

## Results and comparison

Use the same physical limit for the study and its reference households. Keep
purchases and revenues based on delivered meter energy. Expose unserved
household demand and site PV curtailment in step, annual and App results. Keep
demand in the grid-independence denominator and account for unserved load in
the metric. A result with unserved load must make that quantity visible beside
the bill. Revaluation can change the prices applied to delivered energy. A
change to the physical rating requires simulation.

Verify the combined flow and energy balance at hourly and 15-minute
resolution with PV-only, both battery couplings and V2G. Include a binding
import limit with essential load and a missed departure, a zero export limit,
PV and both stores competing for export, and a tariff step with simultaneous
gross import and export. Verify Python and Numba parity and confirm that the
unlimited path retains the reference results.

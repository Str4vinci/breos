# Battery

Configuration, indoor temperature modelling, and the calendar and cycle
degradation primitives used by the energy balance.

The default calendar model, `naumann_lam_field_calibrated_v3`, is fitted to
laboratory storage tests and to five home storage systems together; with the ending
`_low` or `_high` it has the rate of the slowest or the fastest of those homes. `lfp_lab` is
fitted to the laboratory tests alone; `lfp_lab_low` and `lfp_lab_high` are the slowest
and the fastest of its three cell types, and `lfp_lab_xu` is another equation on
the same tests. `cycle_model` chooses the law for the wear of use; see
[cycle ageing](degradation-models.md#cycle-ageing). `naumann_lam_field_calibrated_v2` was the default in 0.9 and
0.10, and `naumann_lam_field_calibrated_v1`, also without its version, before 0.9.

## Configuration

BREOS models stationary batteries, DC-coupled behind a hybrid inverter or
AC-coupled with their own inverter (see
[Energy balance](energy-balance.md#physical-boundary-and-coupling)).
Without a power limit, a DC-coupled battery is limited to 0.5 C on its stored
energy; set the product's charge and discharge nameplate limits, or its
C-rate, once a product is chosen. Charge power is measured at the DC
charge-path input. Discharge power is measured as AC delivered to load.

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.battery.BatteryConfig
```

Each crossing of the end-of-life threshold or the age limit in a simulated
span, replaced or not, is reported as an {py:class}`~breos.battery.EndOfLifeEvent` (ADR 0003
E11).

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.battery.EndOfLifeEvent
```

## Temperature model

The indoor temperature model couples ambient air temperature to a damped
indoor series — relevant for calendar aging, which is strongly temperature
dependent.

Temperature- or SOH-driven reductions in the maximum energy window are
reported as `Capacity_Window_Loss`; they are not silently discarded or folded
into standby loss. Resistance calendar aging uses daily mean cell temperature
and daily mean absolute SOC.

Cell temperature is ambient plus the pack's heat loss in watts times its
thermal resistance to ambient in K/W. By default that resistance is 0.05 K/W
for a 5 kWh pack and scales inversely with nominal capacity, so packs of any
size heat by the same amount at the same charge and discharge power per
nominal kWh and the same charge and discharge efficiencies. Set `thermal_resistance_k_per_w` on
`BatteryConfig` to use a fixed value instead; App configs have no key for it.

`BatteryConfig` stores the resolved resistance, so resizing a config with
`dataclasses.replace` keeps the old pack's value. Pass
`thermal_resistance_k_per_w=None` with the new size to scale it again:

```python
from dataclasses import replace

big = replace(cfg, nominal_energy_wh=200_000, thermal_resistance_k_per_w=None)
```

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.weather.apply_indoor_temperature_model
   breos.battery.compute_cell_temperature
```

## Degradation primitives

Low-level update functions for the degradation model. The energy balance
ages the pack once per daily degradation window, not each timestep. With the
native engine, it takes one calendar step per window, with that window's mean cell
temperature and mean absolute SOC. When resistance fade is enabled, it also
calls the two resistance functions once per window. Its cycle step takes the
window's cycles from an incremental rainflow counter. Use these functions directly only when reproducing or
critiquing the degradation model.

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.battery.update_battery_soh_calendar
   breos.battery.update_battery_resistance_calendar
   breos.battery.update_battery_resistance_cyclewise
   breos.battery.resistance_to_efficiency
```

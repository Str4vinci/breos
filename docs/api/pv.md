# PV

DC and AC production, multi-array layouts, the built-in module catalogue,
and inverter sizing.

BREOS uses pvlib for solar position, irradiance transposition, cell
temperature, and PV performance model pieces. The functions below document the
BREOS wrapper surface; for PV modeling background and parameter references,
start with the [pvlib documentation](https://pvlib-python.readthedocs.io/en/stable/)
and the project [Resources](../resources.md) page.

The module-performance path uses the CEC six-parameter single-diode model.
BREOS fits its parameters locally from catalogue or datasheet values with
`breos.cec_fit`, then evaluates them with pvlib. It does not require PySAM and
does not automatically import SAM/CEC component tables; those remain useful
model documentation and comparison data. When a datasheet has no solution at
its short-circuit current, the fit raises it by 1 % per step, as SAM does, and
records the datasheet and fitted values in the result's `isc_adjustment`.

## Specified inverter data

`breos.equipment.InverterSpec` stores an inverter's AC nameplate and optional
datasheet limits with validation. Unpublished limits remain `None`. Product
identities, certification evidence and prices belong to the caller's catalog.

The DC voltage limits apply to every input. `mppts` lists the inputs in
datasheet order as `MpptSpec` entries, each with its own operating current,
short-circuit current and string limits, so inverters with asymmetric inputs
keep their published values. `isc_comparison_factor` records the multiplier the
manufacturer applies to array Isc before comparing it with an input's
short-circuit rating, such as 1.25. `None` means a value is unknown. An upper
limit of `math.inf` or a lower limit of 0 states that the inverter has none, so
unbounded and unpublished limits stay distinct. `mppts` also accepts mappings of
`MpptSpec` fields, so catalog JSON loads without conversion.

```python
from breos import App
from breos.equipment import InverterSpec, MpptSpec

inverter = InverterSpec(
    nominal_power_w=4000,
    inverter_efficiency=0.975,
    mppts=(
        MpptSpec(max_input_current_a=16, max_short_circuit_current_a=24, max_strings=2),
        MpptSpec(max_input_current_a=13, max_short_circuit_current_a=20, max_strings=1),
    ),
)
app = App({"location": "porto", "n_modules": 12,
           "annual_consumption_kwh": 4000, **inverter.as_app_config()})
```

The adapter supplies the AC rating in kW, clears the sizing ratio, and supplies
the efficiency, AC cable and lifetime only when known. It refuses a spec with an
efficiency curve, temperature derating, night consumption or
`charges_battery=False`, which App takes only in its `inverters` table. The
aggregate simulation consumes the supplied values;
the stored DC/MPPT limits do not enable topology validation or per-MPPT
simulation. Unknown efficiency leaves the engine's existing assumption in place.

```{eval-rst}
.. autoclass:: breos.equipment.InverterSpec
   :members:

.. autoclass:: breos.equipment.MpptSpec
   :members:

.. autoclass:: breos.equipment.EfficiencyCurve
   :members:

.. autoclass:: breos.equipment.TemperatureDerating
   :members:

.. autoclass:: breos.inverter.InverterConversion
   :members:

.. autoclass:: breos.inverter.AcCable
   :members:

.. autofunction:: breos.inverter.ac_derate
```

## String topology checks

{py:func}`breos.electrical.check_topology` checks declared strings against
module and inverter datasheet limits at the site's design temperatures and
returns structured findings. App runs it when the configuration sets
`inverters`, `pv_strings` and `electrical_environment`; see
[String topology checks](../getting-started/configuration.md#string-topology-checks).

```python
from breos.electrical import ElectricalEnvironment, PVString, check_topology
from breos.pv_modules import get_module

check = check_topology(
    arrays=[(get_module("MyModule_450W"), 10)],
    inverters=[inverter],
    strings=[PVString(inverter=0, mppt=0, array=0, modules=10)],
    environment=ElectricalEnvironment(min_design_temp_c=-5, max_ambient_temp_c=40),
)
check.status, [finding.code for finding in check.findings]
```

```{eval-rst}
.. autofunction:: breos.electrical.check_topology

.. autoclass:: breos.electrical.PVString
   :members:

.. autoclass:: breos.electrical.ElectricalEnvironment
   :members:

.. autoclass:: breos.electrical.ArrayMounting
   :members:

.. autoclass:: breos.electrical.TopologyCheck
   :members:

.. autoclass:: breos.electrical.ElectricalFinding
   :members:

.. autoclass:: breos.electrical.FindingKind
   :members:

.. autodata:: breos.electrical.FINDING_CODES
   :no-value:

.. autofunction:: breos.electrical.string_limited_dc

.. autofunction:: breos.electrical.string_model_problems

.. autofunction:: breos.electrical.string_cable_loss

.. autofunction:: breos.electrical.cable_summary

.. autodata:: breos.electrical.CONDUCTOR_RESISTIVITY_20C_OHM_M

.. autodata:: breos.electrical.CONDUCTOR_TEMPERATURE_COEFFICIENT_PER_K

.. autodata:: breos.electrical.DEFAULT_CONDUCTOR_TEMP_C

.. autodata:: breos.electrical.MOUNTING_TEMPERATURE_RISE_C

.. autodata:: breos.electrical.BIFACIAL_REAR_IRRADIANCE_RATIO
```

## Production functions

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.solar.calculate_pv_production_dc
   breos.solar.calculate_pv_production_dc_tracking
   breos.solar.calculate_pv_production_ac
   breos.solar.calculate_multi_array_production
   breos.solar.calculate_array_breakdowns
   breos.solar.dc_to_ac
```

## Many panels at one site

Panels that face the same way share the sun angles, the sky model and the
reflection losses, and differ only in their near shading. To evaluate many of
them, for example to rank the positions of a layout, prepare the site and the
orientation once:

```python
import breos
from pvlib.location import Location

site = breos.prepare_site(weather, Location(41.15, -8.61), resolution="h")
roof = site.orientation(tilt=30, azimuth=180, module="Suntech_STP550S_STC")
power_w = roof.evaluate(shading=[panel_1, panel_2])  # one row per panel, one column per step
```

`panel_1` and `panel_2` are shading tables, in the form of
[`pv_arrays[i].shading`](../how-to/sky-model-and-horizon.md#apply-near-shading-from-a-layout-tool).
Each row is the DC power of one module in W, after losses, and equals
`dc_after_losses` from {py:func}`breos.solar.calculate_array_breakdowns` for
that panel alone. With Numba installed the panels are solved in compiled code
and agree to rounding, within 1e-12 W; `execution_backend="python"` gives the
same bits.

Tables that share their axes can also come as one mapping, with arrays. The
values are then checked together, which saves time with fine tables:

```python
power_w = roof.evaluate(
    shading={
        "azimuth_deg": azimuth,
        "elevation_deg": elevation,
        "beam_shaded_fraction": fractions,  # array: panel, elevation, azimuth
        "sky_view_factor": sky_view,  # one value, or one for each panel
    }
)
```


- A panel is one new module at its own maximum power point. Power lost because
  the modules of a string share one current is not included.
- Every panel needs a table. A panel without shade takes a table of zeros. The
  tables replace the flat `shading` loss unless `loss_overrides` states that
  loss.
- For panels on a tracker, leave out `tilt` and `azimuth` and give `tracking`
  with the tracker's settings, for example
  `site.orientation(tracking="single_axis", gcr=0.4)`. The other trackers' shade
  is included as in an array; see
  [Shading between trackers](../getting-started/configuration.md#shading-between-trackers).
  A panel's table then holds only the shade of other objects.
- `module_shading` raises an error.
- Prepared objects cannot be changed and can be pickled. To use several cores,
  send the orientation to worker processes. Threads give the same values but
  are not faster.

The [panel positions example](../gallery/pv_design/plot_15_panel_positions.rst)
ranks the positions of a roof with a chimney.

```{eval-rst}
.. autofunction:: breos.prepare_site

.. autoclass:: breos.prepared_site.PreparedSite
   :members:

.. autoclass:: breos.prepared_site.PreparedOrientation
   :members:
```

## Module aging

PV module degradation is counted at the start of each simulated year and
compounds. Year 1 of operation, age 0, has no degradation. Year `n` is
degraded by `n - 1` full years, so its DC output after the static PVWatts
losses is scaled by `(1 - degradation_rate) ** (n - 1)`. With the default
`pv_degradation_rate = 0.005`, year 2 produces 99.5% of year 1 and year 20
produces 90.9%.

App, Monte Carlo, the optimizer and the economics projection all apply this
rule. The `breos.solar` production functions apply it through `current_year`
and `start_year`: the modules are `current_year - start_year` years old, and
`current_year == start_year` is the installation year. Without both
arguments there is no age loss. The year 1 PV loss waterfall therefore has
no degradation stage, unless an array starts aged.

### An array already in service

`pv_arrays[i].age_years` is the age of an array at the start of the
simulation, for example an older array beside a new one. It may be a
fraction, and it defaults to 0. Year `n` of that array is degraded by
`age_years + n - 1` years at the same `pv_degradation_rate` as the other
arrays.

The age acts on the array's DC after its static losses, before the string
limits, DC cables, the split between inverters and clipping. The first
year's string and inverter solution therefore sees the aged array. Before
the electrical losses, year `n` is scaled by
`(1 - degradation_rate) ** (age_years + n - 1)` exactly. After them it is
not: later years multiply the first year's DC after the electrical losses by
`(1 - degradation_rate) ** (n - 1)` and do not solve the strings again
(ADR 0007). AC conversion and clipping still run on each year's DC.

The yearly `PV_Degradation_Factor` stays this projection-year multiplier
and excludes the initial age. The year 1 loss waterfall shows the initial
age as its own `initial_age` stage. {py:func}`breos.prepare_site` evaluates
new modules and does not read `age_years`.

## Module catalogue

A built-in dictionary of PV module electrical parameters lives in
`breos.pv_modules.MODULES`. Use the accessor functions below rather than
indexing the dict directly. `get_module` raises a clear error on unknown keys,
and `list_modules` returns the available keys.

`add_module` registers hardware that BREOS does not ship. It writes to the
in-memory catalogue and persists nothing, so call it once per process before
you build an `App`. See
[Use your own PV module](../how-to/own-pv-module.md) for a worked example.

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.solar.PVModuleParams
   breos.solar.PVProductionBreakdown
   breos.pv_modules.get_module
   breos.pv_modules.list_modules
   breos.pv_modules.get_module_info
   breos.pv_modules.add_module
```

## Geometry

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.solar.estimate_optimal_tilt
   breos.solar.default_azimuth
```

## Inverter

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.inverter.calculate_dc_ac_power
   breos.inverter.dc_power_for_ac_output
   breos.inverter.InverterConversionResult
```

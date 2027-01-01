# Battery degradation models

Native Naumann/Lam degradation is the default. BLAST-Lite is an explicit
opt-in cell-model engine:

```toml
degradation_engine = "blast"
blast_model = "lfp_gr_250ah_prismatic"
```

The same selection is available from the CLI:

```bash
breos run --config config.toml \
  --degradation-engine blast \
  --blast-model lfp_gr_250ah_prismatic
```

Discover model identities and scientific scope from Python or the CLI:

```python
from breos import get_battery_model_profile, list_battery_models

models = list_battery_models()
lfp = get_battery_model_profile("lfp_gr_250ah_prismatic")
```

```bash
breos list battery-models
breos list battery-models --json
```

The registry reports stable keys, readable names, chemistry, cell form factor,
nominal cell capacity, experimental ranges, study citations, capacity and
resistance outputs, and upstream BLAST provenance. All
14 vendored models are discoverable and enabled end to end. Their parameters
and trajectories are checked against fixtures generated from the pinned,
unmodified BLAST-Lite source across storage, cycling, temperature, and C-rate
conditions.

## Checking a result with a second model

The default native model, `naumann_lam_field_calibrated_v2`, is fitted to five
LFP home storage systems observed for 3 to 8 years. On those years it loses
capacity faster than the field average, and laboratory and BLAST cell models
lose it more slowly. Whether a battery needs a replacement within a 20-year
horizon often depends on the model, and a replacement can change the net
present value by thousands of euros. Run the study again with one of these
models and report both results:

```toml
calendar_model = "lfp_lab"                 # native, fitted to laboratory storage tests
```

```toml
degradation_engine = "blast"
blast_model = "lfp_gr_sonymurata_3ah"      # or "lfp_gr_250ah_prismatic"
```

For one Porto household with a 10 kWh battery, the default reached end of life
after 14.4 years and needed one replacement; `naumann` and both LFP BLAST
models needed none. The
[degradation policy](https://github.com/Str4vinci/breos/blob/main/design/architecture/battery-degradation-policy.md)
gives the full comparison. No model in BREOS has a late-life knee or failures
other than capacity fade.

### The laboratory storage models

`lfp_lab` is one calendar law fitted to the storage tests of three LFP cell
types: two of [Lam et al. (2025)](https://doi.org/10.1016/j.joule.2024.11.013),
stored for up to 7.8 years at 24 °C and 4.3 years at 45 °C, and the cell of
[Naumann et al. (2018)](https://doi.org/10.1016/j.est.2018.01.019), stored for
up to 2.4 years at 0 to 40 °C. `lfp_lab` uses an average ageing
rate (the geometric mean of the two manufacturers), `lfp_lab_low` that of the slowest cell type and `lfp_lab_high` that of the
fastest. The three differ in that rate only. Run all three to see how much the
choice of cell matters; they are not a confidence interval.

No storage test in the fit is longer than 7.8 years, so it cannot confirm the
state of health in year 20. The result also depends on the capacity lost to the
tests' own check-up cycles, which was not measured: `lfp_lab` estimates it with
Naumann's cycle law. Without that estimate, the state of health after 20 years is
3.4 to 4.9 percentage points lower in eight example homes in Porto and Berlin.

| Test, with the wear of its check-ups | Measured loss | `lfp_lab` | Low to high |
| --- | ---: | ---: | ---: |
| 180 Ah cells stored at 35 °C for 2.2 years, time average | 4.6 % | 5.0 % | 4.6 to 5.9 % |
| The same cells at the end | 7.4 % | 8.6 % | 7.9 to 10.2 % |
| Cells of the same type stored at 50 °C for 2.3 years, time average | 9.1 % | 10.3 % | 9.4 to 12.3 % |
| Those cells at the end | 13.3 % | 18.0 % | 16.4 to 21.5 % |

These cells ([Yagci et al. 2025](https://doi.org/10.1016/j.est.2025.116774),
[data](https://doi.org/10.5281/zenodo.22010995)) were not used in the fit, and
their capacities were read only after the model was fixed. 50 °C is outside the
fitted range, and the model overstates the loss there. On the five home
storage systems of the field data, `lfp_lab` predicts about 2 percentage points
less loss than the capacity tests show, the default about 3 points more, and
`naumann` about as much. After 20 years the quickstart home, without
replacement, keeps:

| Calendar model | State of health |
| --- | ---: |
| `naumann_lam_field_calibrated_v2` (default) | 66.5 % |
| `naumann` | 77.9 % |
| `lfp_lab_high` | 76.8 % |
| `lfp_lab` | 79.4 % |
| `lfp_lab_low` | 80.5 % |
| `naumann_lam` | 82.2 % |

The older `naumann_lam` takes its rate from one figure of Lam et al. and assumes
its SOC response. It predicts less loss than the same laboratory cells show: by
0.2 to 3.5 percentage points, depending on the cell type, with the check-up
cycles counted, and by 2.3 to 6.5 without. Prefer `lfp_lab`.

`lfp_lab_xu` fits another equation to the same tests, that of
[Xu et al. (2018)](https://doi.org/10.1109/TSG.2016.2578950): a small part of the
capacity is lost fast and the rest at a constant rate. Their published numbers
are for an LMO cell and are not used. In 20 years of ordinary use it gives almost the
same state of health as `lfp_lab`; it needs `enable_resistance_fade` off. With this model,
`Battery_Cumulative_Calendar_Seconds` counts seconds at 25 °C and full charge, not
the age of the pack.

### Cycle ageing

`cycle_model` chooses how the native engine ages the battery with use. All three
laws use the factors of
[Naumann et al. (2020)](https://doi.org/10.1016/j.jpowsour.2019.227666) for the
current, and none has a temperature term.

| `cycle_model` | Loss with the number of full cycles | Shallow cycles |
| --- | --- | --- |
| `naumann` (default) | square root | age less per kWh: about 80 % of a full cycle at 40 to 80 % depth, 62 % at 20 % |
| `naumann_throughput` | square root | age as much per kWh as full ones |
| `naumann_linear` | square root and a part in proportion | as `naumann` |

`lfp_lab` with each law was compared with cycle tests of 62 cells in seven
data sets, at 10 to 40 °C, at most 1C and up to 3700 full cycles:

- A free exponent fitted to all of them comes out at 0.50, the square root.
  `naumann_linear` was fitted to two of the data sets only, without three cells
  tested in the cold. It takes less than `naumann` up to about 1400 full cycles and
  about 4 percentage points more after 5000: use it as a check for heavy use.
- `naumann` underestimates the shallow cycles of the newer 40 and 280 Ah
  cells (20 to 60 % depth, about 24 °C): it predicts 0.9 to 2.5 points less than the 4.5
  to 8.7 points measured. `naumann_throughput` predicts up to 1.6 points less. The
  average state of charge of these tests is not published, so part of the
  difference can be storage loss.
- Small 1.1 Ah cells lost 7 to 10 % after about 3000 cycles at 25 °C and 15 to
  16 % at 35 °C. Both laws predict 12 to 14 % and 14 to 15 %: the missing
  temperature term.
- 102 Ah cells of one manufacturer lost 18 to 19 % within 600 cycles at 39 °C, 6 to 12
  points more than any law here predicts.

The tests: [Sandia, A123 cells](https://doi.org/10.5281/zenodo.21149533),
[Lishen, CATL and EVE](https://doi.org/10.5281/zenodo.14576042),
[Morrow](https://doi.org/10.5281/zenodo.24261116),
[a 280 Ah cell](https://doi.org/10.5281/zenodo.20813753),
[102 Ah cells](https://doi.org/10.5281/zenodo.20132842) and
[180 Ah cells](https://doi.org/10.5281/zenodo.22010995).

### Comparing charging targets and SOC windows

Do not choose a charging target, a reserve or an SOC window with a native
model alone. The default calendar model, `naumann` and `naumann_lam` assume
that ageing grows with SOC^0.75. In the `lfp_lab` models it grows with about SOC^0.5
(`lfp_lab_xu`: SOC^0.72), above a share of about 5 % that remains in an empty battery.
Laboratory tests of one LFP cell type at 40 °C (Naumann et al. 2018) found it
almost flat at medium SOC, so these models may overstate the ageing from
holding more charge there. The v1 fit hardly responds to SOC.

In the bundled Portuguese smart-charging example with replacement off, an
overnight target of 50 % instead of no grid charging lowers the state of
health after 20 years from 64.4 % to 56.7 % with the default model. With the
LFP BLAST models it rises slightly, from 83.0 % to 83.8 % and from 83.3 % to
85.1 %. The models differ in more than their response to SOC, so this shows
that they disagree, not which one is right. Run such a comparison with
`degradation_engine = "blast"` and `blast_model = "lfp_gr_sonymurata_3ah"` or
`"lfp_gr_250ah_prismatic"` as well, and rely on the result only if the models
agree.

## Configuration precedence

Resolved settings use this order:

1. explicit user configuration;
2. global BREOS defaults.

Choosing a `blast_model` does not change any operating setting. No BLAST paper
bundled here defines generic pack operating limits, so BREOS does not invent
SOC, efficiency, power, or replacement defaults per model. The global settings
apply unless a user overrides them.

## Selecting the engine

Choose `degradation_engine="native"` (or omit it) for the LFP Naumann/Lam
model. Choose `degradation_engine="blast"` together with one stable
`blast_model` key for BLAST. Supplying `blast_model` while the native engine
is active raises instead of silently changing behavior. There is no
`battery_type` selector: `App` rejects it as an unknown key, and
`BatteryConfig` has no such field.

BLAST selection requires `battery_kwh > 0`; PV-only configurations should keep
the default native engine and omit `blast_model`.

## Result interpretation

BLAST results include a `degradation` block and matching provenance with the
engine, stable model key, complete model profile, initial/final SOH,
replacement events, cell-model versus pack-calibrated status, warning lists,
and serialized state-schema version. These are empirical **cell models**, not
pack-calibrated field models. Long-horizon BLAST SOH is rounded to one decimal
place to avoid implying unsupported precision.

Experimental-range warnings identify the observed and supported temperature,
SOC, DOD, or C-rate values. Warning codes are retained in the JSON-safe engine
snapshot, so a continued multi-year run does not repeat the same warning.
Numeric aging-data horizons are reported only when the vendored source states
one: the Panasonic NCA profile warns after its documented 300-day calendar
aging horizon. Models without a sourced numeric horizon leave that field
unknown rather than inventing a limit.

Monte Carlo rejects BLAST explicitly; it never falls back to native
degradation. BLAST resistance outputs are reported as capabilities but do not
alter dispatch efficiency or power limits.

## Model registry

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.list_battery_models
   breos.get_battery_model_profile
   breos.BatteryModelProfile
```

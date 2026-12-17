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
calendar_model = "naumann"                 # native, based on Naumann's laboratory calendar fit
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

### Comparing charging targets and SOC windows

Do not choose a charging target, a reserve or an SOC window with a native
model alone. The default calendar model, `naumann` and `naumann_lam` assume
that ageing grows with SOC^0.75. Laboratory tests of one LFP cell type at
40 °C (Naumann et al. 2018) found it almost flat at medium SOC, so these
models may overstate the ageing from holding more charge there. The v1 fit
hardly responds to SOC.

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

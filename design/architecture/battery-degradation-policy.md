# Battery degradation policy

This policy defines the scientific and public-API gates for battery-degradation
changes. Implementation details and the current model catalog live in
[BLAST Degradation Engine](blast-degradation-engine.md) and
[Battery degradation models](../../docs/api/degradation-models.md).

## Stable public behavior

`breos.App` is the primary stable entry point. Native Naumann/Lam degradation
remains its default; BLAST is an explicit opt-in through
`degradation_engine="blast"` and a named `blast_model`. Unsupported
combinations raise rather than silently falling back to native behavior.

There is no chemistry selector. The App-level `battery_type` key was rejected
by strict validation from 0.3.4, with a targeted error from 0.4.0; 0.7.0
removed that error and the lower-level `BatteryConfig.battery_type` field,
which only ever accepted `"lfp"`. `App` now rejects the key as unknown.

Changes to these selectors, documented result/provenance fields, or default
behavior require focused `App` tests and an explicit changelog migration note.

## Default-change evidence

From 0.11.0 the residential-LFP default is `naumann_lam_field_calibrated_v3`; its
evidence is under [Default from 0.11.0](#default-from-0110). This section records the
change before it: in 0.9 and 0.10 the default was `naumann_lam_field_calibrated_v2`.
`naumann_lam_field_calibrated_v1` and the unversioned
`naumann_lam_field_calibrated` select v1, the default before 0.9.0, so a
config that names a model gives the same results as before. The recorded
calibration evidence is:

| Native calibration | Full-fit RMSE | Leave-one-system-out result | Policy |
| --- | ---: | ---: | --- |
| v1 | 4.40 percentage points | mean RMSE 6.00 pp | Default before 0.9.0 |
| v2 | 4.65 percentage points | mean RMSE 5.49 pp; pooled RMSE 5.61 pp | Default in 0.9 and 0.10 |

The change does not meet the evidence bar below, and was made on these grounds:

- V1 fits all four calendar parameters to five field systems. The fit traded
  physics for in-sample error: an activation energy of 11.9 kJ/mol and a
  state-of-charge exponent of 0.10. Calendar ageing under v1 barely changes
  with temperature or with the state of charge the battery is held at, so v1
  misleads exactly the comparisons users run: climates, installation places,
  SOC windows and dispatch strategies that hold a high state of charge.
- V2 fixes those two parameters at the `naumann_lam` values: Lam's laboratory
  activation energy (38.5 kJ/mol) and an SOC exponent of 0.75, and fits only
  the rate and the time exponent. It fits the field systems almost as well
  and does better on the systems left out.

The SOC exponent is an assumption, not a published value. Naumann et al.
(2018, Table 7) fit a cubic, `2.8575 (s - 0.5)^3 + 0.60225`, which is almost
flat at medium SOC: from 37.5 % to 62.5 % it raises calendar ageing by 2 %,
where the power law raises it by 47 %. That fit is for one cell type at 40 °C.
V2 therefore corrects v1's weak SOC response but may overstate it at medium
SOC, and the two calendar models named after Naumann share the power law. The
state of health in year 20 of the bundled Portuguese smart-charging example
(5 kWh, no replacement) shows why the choice of model matters:

| Model | No grid charging | Overnight target 50 % | Overnight target 100 % |
| --- | ---: | ---: | ---: |
| Native v2 | 64.4 % | 56.7 % | 48.8 % |
| Native `naumann` | 76.7 % | 73.0 % | 68.6 % |
| Native `naumann_lam` | 81.2 % | 79.4 % | 76.4 % |
| BLAST `lfp_gr_sonymurata_3ah` | 83.0 % | 83.8 % | 82.3 % |
| BLAST `lfp_gr_250ah_prismatic` | 83.3 % | 85.1 % | 83.9 % |

All three native models age the battery more at the 50 % target; both BLAST
LFP models age it slightly less. The models differ in more than their SOC
response, so the table does not isolate it. Do not choose an SOC window or a
charging target with a native model alone.

The case below compares the models on one residential system: Porto, hourly
PVGIS TMY weather, 14 Suntech 550 W modules (7.7 kWp), a 10 kWh battery,
5500 kWh a year on the bundled H0 profile, the Portuguese daily two-period
tariff and a 20-year horizon. For reference, Figgener et al. (2024) report an
average capacity loss of about 2 percentage points a year for the LFP home
storage systems in the field data set, over 3 to 8 years, with about
2 percentage points a year between similar systems.

| Model | SOH year 8 | First end of life | Replacements | SOH year 20 | NPV of savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native v1 | 74.7 % | 10.2 years | 1 | 70.7 % | 2498 EUR |
| Native v2 | 79.5 % | 14.4 years | 1 | 83.4 % | 2707 EUR |
| Native `naumann` (laboratory) | 84.8 % | not reached | 0 | 76.0 % | 7060 EUR |
| Native `naumann_lam` (laboratory) | 89.4 % | not reached | 0 | 81.0 % | 7143 EUR |
| BLAST `lfp_gr_sonymurata_3ah` | 90.1 % | not reached | 0 | 83.5 % | 7163 EUR |
| BLAST `lfp_gr_250ah_prismatic` | 91.9 % | not reached | 0 | 84.4 % | 7187 EUR |

Both field fits lose capacity faster than the field average over the observed
years; the field capacity tests they were fitted to read low for LFP
(Figgener et al. 2024). The laboratory and cell models lose it at or below
that average, and none of them reaches end of life in 20 years. The study
outcome turns on whether a replacement falls inside the horizon, so the
documentation asks users to run a laboratory or BLAST model beside the
default. No model here has a late-life knee or failures other than capacity
fade, and the field data stop at 8 years.

## Laboratory storage models

`lfp_lab`, `lfp_lab_low` and `lfp_lab_high` were added in 0.11 as
options. The model form, the data and three pass conditions were fixed before the
fit:

1. On data left out of the fit, at least 0.2 points better than `naumann` with a
   refitted rate. Later ages left out: 1.1 against 3.3 points. One cell type left
   out: 1.3 against 2.3 points.
2. The state of health after 20 years in eight example homes, simulated in
   full, moves by at most 3 points when the 60 °C tests are added, the 0 and
   10 °C tests or the first six months are left out, or the cells are resampled.
   The largest shift was 1.8.
3. The 180 Ah cells of Yagci et al. (2025), stored at 35 °C and not used in the
   fit, lie between the low and the high model, or at most 1 point outside.
   Measured 4.55, low to high 4.57 to 5.88 points on time average.

Traps for a later fit:

- The capacity lost to the check-up cycles is not measured. Without counting it,
  the state of health after 20 years is 3.4 to 4.9 points lower.
- A time exponent fixed at 0.5 raises that state of health by 3 to 6 points
  and fits the later ages worse. No storage test here is longer than 7.8 years.
- Leaving out the faster of Lam's cell types raises it by 3 to 5 points. The low
  and high models are cell types, not a confidence interval.
- Lam's data have no stated licence. Only the fitted numbers are in this
  repository.

### Default from 0.11.0

`naumann_lam_field_calibrated_v3` (v3) fits one law to the laboratory storage tests
above and to the capacity tests of the five German home systems of v1 and v2
(Figgener et al. 2024), with equal weight. The homes set the rate. Corrected against
v2:

- The age of a battery counts from its installation, not from its first data.
- The last test of system 14 is read again (141.2 Ah).
- The last tests of systems 20 and 21 are lower limits. Both systems delivered more
  in normal use than in those tests. With the tests taken as measured the rate is
  higher, and the quickstart home keeps 72 % after 20 years instead of 75 %.

With one home left out of the fit, the mean RMSE on it is 4.9 points (pooled 5.5),
and 4.1 with the two tests taken as measured. Without system 15 the rate falls by more than
half, so five homes do not fix it well. v2 had 5.5 points, on uncorrected ages.

Mean error over each cell test, predicted minus measured loss in percentage
points, and for the stored cells the RMSE. v3 was not fitted to these cells. Their
results were known when it was chosen over `lfp_lab` and over the stricter reading.

| Test | v3 | `lfp_lab` | v2 |
| --- | ---: | ---: | ---: |
| 180 Ah cells, 1500 cycles in 2.2 years at 35 °C | +3.1 | +1.3 | +7.0 |
| 280 Ah cell, 700 cycles in 114 days at 33 °C, at the end | +0.4 | -0.1 | +1.6 |
| 100 Ah cells of another manufacturer, stored 309 days at 25 and 45 °C: RMSE | 0.7 | 1.2 | 2.4 |
| 180 Ah cells stored 2.2 years at 35 °C, at the end | +4.6 | +1.2 | +13.6 |

On home batteries tested in Canberra, in no fit, the mean error is 3.5 points for v3,
4.1 for `lfp_lab` and 5.2 for v2. 102 Ah cells of a further manufacturer lost 18 to
19 % within 600 cycles at 39 °C; every model predicts 6 to 12 points less.

RMSE in percentage points on the home systems, all tests taken as measured, so not
comparable with the first table. In brackets the mean error with the opposite sign
of the table above: positive means that the model loses too little.

| System | v3 | `lfp_lab` | v2 | `naumann` |
| --- | ---: | ---: | ---: | ---: |
| 14 | 1.4 (+1.4) | 2.8 (+2.8) | 2.1 (-2.0) | 0.4 (-0.3) |
| 15 | 3.7 (+2.8) | 5.5 (+5.1) | 5.0 (-2.8) | 2.8 (+1.9) |
| 17 | 4.1 (-0.2) | 4.0 (+1.1) | 5.9 (-3.4) | 4.4 (-1.7) |
| 20 | 3.6 (-2.0) | 3.3 (-0.3) | 6.4 (-6.0) | 4.1 (-2.2) |
| 21 | 6.9 (+0.5) | 7.5 (+2.1) | 7.1 (-3.3) | 7.2 (-0.2) |
| Mean | 3.9 (+0.5) | 4.6 (+2.2) | 5.3 (-3.5) | 3.8 (-0.5) |
| Pooled | 4.3 | 4.9 | 5.6 | 4.3 |

`naumann` is as close here, but it misses the later ages of the laboratory storage
tests by three times as much as the laboratory fit.

The change does not meet the evidence bar below: the homes are in the fit, and
the choice was made with the other tests known. It was made because v2 was fitted with
wrong ages and is further from every test here, and because `lfp_lab`, fitted to
cells alone, loses less than the homes.

Effect on three Porto homes over 20 years; the first two have a 5 kWh battery,
the third 10 kWh, the last two a two-period tariff:

| | v2 | v3 | v3, threshold 80 % | `lfp_lab` |
| --- | ---: | ---: | ---: | ---: |
| State of health, year 20, no replacement | 65.3, 65.3, 63.7 % | 74.9, 74.9, 74.4 % | as v3 | 78.8, 78.8, 78.6 % |
| First end of life | 15.9, 15.9, 14.8 years | not reached | 14.0, 14.0, 13.6 years | not reached |
| Replacements | 1, 1, 1 | 0, 0, 0 | 1, 1, 1 | 0, 0, 0 |
| NPV of savings | 951, 1096, -372 EUR | 3123, 3258, 3967 EUR | 1106, 1188, -288 EUR | 3209, 3317, 4036 EUR |

A battery pays back better under the new default because the replacement leaves the
horizon. That is a statement about capacity only, and the documentation says so.

`..._v3_low` and `..._v3_high` are v3 with 0.80 and 1.27 times its rate: the slowest and
the fastest home when the rate is fitted to one home alone. With the tests as measured
the five rates are 0.80, 0.81, 1.25, 1.27 and 1.27 times v3. The fit of v3 itself reads the last
tests of systems 20 and 21 as lower limits. Read that way, these two homes alone give 0.26 and
0.19 times v3, from their earlier tests; the other three keep 0.80 to 1.27. The range uses the
tests as measured, so a battery can also age more slowly than the slow model. Call it a model sensitivity range, never a
confidence interval. Do not widen it with a hotter room: the homes' rates already hold
unexplained differences in temperature.

The cycle law was compared on 62 cells of seven data sets, up to 3700 full cycles.
Errors are RMSE per cell, averaged by manufacturer. Refitting the law makes later ages and
left-out data sets worse, and a free exponent gives 0.50. On newer 40 and
280 Ah cells shallow cycles cost about as much per kWh as full ones.
`naumann_throughput`, without the depth factor, has an error of 1.06 points against 1.20
for `naumann`. In the Porto homes it costs 1.8 points of
health in year 20 and 30 to 43 EUR with `lfp_lab`. It stays an option: the charge window of the shallow
tests is not published, and it was not checked on the home systems. `naumann_linear` is
the fit to two of the data sets without three cells tested in the cold; with them the
linear part is smaller.

Traps for a later cycle test:

- Up to half of the throughput of a shallow test is full check cycles.
- The raw files of the 40 and 280 Ah cells overlap. Drop repeated records before
  counting cycles.

Limits: no storage test is longer than 7.8 years; Naumann's cycle law has no
temperature term; there is no sudden loss of capacity late in life. Some makers'
cells store 1.4 to 1.8 times as badly as `lfp_lab`.

Further default changes still need the full evidence. Do not change the
generic default based only on synthetic trajectories, in-sample fit, or
upstream BLAST parity. A default change requires frozen model choices,
pack-level field data excluded from fitting and model selection, per-system as
well as pooled error reporting, and a documented impact on residential studies.

The most interpretable native-versus-BLAST comparison uses BLAST's
`lfp_gr_sonymurata_3ah` model because both paths ultimately relate to the
Naumann Sony/Murata 3 Ah LFP data. The 250 Ah prismatic model is a useful
stationary-cell sensitivity, not equivalent default-selection evidence.
Upstream parity proves implementation fidelity; it does not prove real-world
predictive validity.

## Scientific interpretation

A `blast_model` key identifies a particular empirical cell model, not a generic
chemistry curve. Model identity, citations, experimental ranges, and output
capabilities come from the single public registry. Experimental ranges drive
warnings; they are not recommended pack settings. A model key does not supply
operating defaults: settings resolve as explicit user configuration over global
defaults.

BLAST outputs are cell-model projections, not pack-calibrated predictions.
Thermal gradients, cell variation, imbalance, interconnects, and BMS behavior
can all change pack-level capacity and power fade. Any future cell-to-pack layer
must use an explicit documented mapping and validation on packs outside its fit
set; an unexplained degradation multiplier is insufficient.

Multi-decade SOH remains model-dependent. Preserve the selected model key and
range/horizon warnings with the result. If a future API reports results across
several plausible models, call that a **model sensitivity range**, not a
statistical confidence interval unless a probabilistic model has been
calibrated.

## Resistance and screening paths

BLAST resistance outputs are diagnostic only. They must not alter dispatch,
efficiency, or charge/discharge power limits until each model's resistance
metric and test protocol have a defensible, validated mapping to pack behavior.
The executable isolation guard is
`tests/test_battery.py::TestSimulateEnergyBalance::test_blast_resistance_output_is_diagnostic_only`.

The Python path remains the accuracy and calibration reference. The optional
Numba backend compiles the same within-day dispatch loop and, since 0.10.0, the
daily ageing step, and is bit-identical to the reference on one toolchain (see
[Numba dispatch backend](numba-dispatch-backend.md)). The approximate
whole-project screening kernels that BREOS once had were removed in 0.6.0. A
faster path that does not reproduce the reference must not provide
calibration evidence or replace the reference path in published accuracy
comparisons.

## Provenance, legal records, and fixtures

Keep these records separate:

- `breos/degradation/blast/VENDORED.md` is the source/provenance authority for
  the pinned upstream commit, transformations, and file hashes.
- `ATTRIBUTIONS.md` plus the bundled `LICENSE` and `NOTICE` preserve legal and
  scientific credits.
- The BREOS adapter, dispatch integration, registry, and runners are original
  BREOS code outside the vendored-source table.
- Parity fixtures are derived scientific test data, not upstream source or
  license artifacts. They stay fixed in CI. Regeneration must use the pinned,
  unmodified BLAST-Lite source and be reviewed as a scientific data change.

The executable artifact and fixture gates are maintained in
[Public Release Checklist](../../maintainers/release-checklist.md); this policy does not duplicate that
release procedure.

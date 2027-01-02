# Numba dispatch backend

**Status:** Implemented. Added in 0.6.0 for Monte Carlo, App and projected
optimization. In 0.7.0 the compiled kernel became the Python day loop itself
and gained the smart-charging instruction arrays. On 2026-11-13 the default
became `auto`; see [Default backend](#default-backend).

BREOS keeps the Python battery simulation as its numerical reference. Repeated
Monte Carlo and optimization runs can select an optional Numba backend for the
within-day dispatch loop, which is the measured simulation bottleneck. The
backend is an execution choice, not a second battery model.

## Boundary

The Numba backend compiles `breos._dispatch._dispatch_day`, the function the
Python backend runs, and the scalar helpers it calls. It does not compile a
copy. Both backends pack their arguments through `_day_arguments`, so the
per-step dispatch instructions (ADR 0002) and the PV, grid and unattributed
origin accounting are one source for both. Python owns every state
transition between days and years:

- rainflow counting;
- calendar and cycle degradation;
- resistance growth;
- replacement decisions; and
- the stored energy and origin balances carried across days and years.

The Python backend was the original default (see [Default backend](#default-backend)). Selecting `numba`, through the App and
Monte Carlo `execution_backend` key or the optimizer's `execution_backend`
argument, validates the optional dependency before a simulation or
trajectory begins.
`breos[fast]` installs it. The `breos` import does not import Numba.
`breos/_numba_dispatch_kernels.py` is imported only when the compiled
backend is selected.

The removed `breos.numba_kernels` module (deleted in 0.6.0) compiled whole
projects, including degradation and replacement. It is not coming back:
it duplicated science that must stay in one place.

**Amended for 0.10.** With native ageing, the Numba backend runs ordinary days,
ageing included, in one compiled call (`breos/_battery_span.py`). Replacement,
retirement, end of life, the closing of the last rainflow cycles and failed
checks still go back to Python.

### Default backend

**Amended 2026-11-13.** The start of this section records the original
decision: `python` by default, the compiled path selected only by name. The default is
now `auto`, for App, the CLI, Monte Carlo, community runs and the optimizer
entry points. `auto` runs `numba` when Numba can be imported and `python`
otherwise. `python` and `numba` keep their meaning, and `numba` without the
extra still fails before a run starts.

The original reason, that the reference must not be replaced by ambient
configuration, no longer outweighs the cost: the two backends are
bit-identical by test on the same toolchain, so the choice changes run time
and the recorded toolchain, not a result. A user without Numba sees no
change and no warning. Since 0.10 there is one exception, the solver of
module-shaded strings: see the numerical contract below.

`auto` is resolved once, where a run's config is resolved
(`resolve_app_config`, `run_montecarlo` for an explicit setting, and the
optimizer entry points). Everything after that, the dispatch included, sees
`python` or `numba`; the dispatch refuses an unresolved `auto`. The
`execution` provenance block keeps `execution_backend` as the backend that ran
and adds `requested_execution_backend`, the name asked for. The recorded
`resolved_config` keeps the request, as it does for `solar_position`, so a
stored config replays on a machine with or without Numba; Monte Carlo
`settings` record the backend that ran, as before. The input caches key on the
backend that runs, because it also picks the solver of module-shaded strings
(design record 0009). The backend is never picked by run size.
The low-level `simulate_energy_balance` and `simulate_energy_balance_summary`
keep `python` as their default and accept only a backend that runs: they
write no provenance that could record a resolution.

## Numerical contract

The target is bit-identical output from the Python and Numba backends on the
same machine and toolchain. BREOS does not promise bit identity across Python,
NumPy, Numba, LLVM, operating-system, or platform-libm versions, so provenance
records the selected backend and the Numba and llvmlite versions.

The exception is the compiled solver of module-shaded strings, which is another
algorithm, not a compiled copy: see the addition to design record 0009.

The panels of a prepared orientation agree to rounding, within 1e-12 W. The
Python path solves a panel with SciPy's array Newton method, and the compiled
one step by step with its own Newton loop. It checks every step, and solves a
panel with a step that fails the check on the Python path.

The kernel is compiled with `fastmath=False` and without automatic
parallelization, so LLVM keeps the Python operation order. One non-obvious
safeguard is the PVWatts part-load polynomial: CPython evaluates `zeta ** 2`
through libm, while LLVM can fold a constant square to `zeta * zeta` and
change the result by one ULP. The kernel receives the exponent as a runtime
value to keep the reference libm operation. A focused test pins an input
where the two forms differ. On glibc, which states an error bound for its
`pow`, `_dispatch._square` calls it only for the squares close enough to a
rounding tie for the two to differ, about one in eleven; the call took a third of
a step. Other C libraries state no such bound, so there every square is a call.

Four traps, each measured on 0.10.0:

- An array argument costs seven to nine words on the stack in every call that
  is not inlined. An absent efficiency curve is therefore `None`, never an empty
  array.
- One worker hides the cost of memory. With ten, 15-minute years written to a
  full results matrix ran at a third of the speed of years kept in the caches. Summary years use a one-day matrix and `breos._row_totals`. Time such a
  change with a worker on every core.
- That matrix holds a step's values side by side, on whole cache lines.
  Unaligned, its totals take over twice the time.
- NumPy 2.0 adds a long row in blocks of 8192 values, newer versions in one tree.
  A check on a short row does not show it. `floors` runs the old order.

Parity coverage compares:

- detailed and summary-only simulation;
- Python and Numba timestep and annual ledgers;
- serial and pooled Monte Carlo bundles;
- App-assembled outputs across battery, PV-only, constrained-power, and
  15-minute scenarios;
- smart-charging instruction scenarios (`tools/parity/harness.py --instructions`);
- replacement timing and carried energy state; and
- temperatures across the LFP derating thresholds and indoor-model bounds.

Only backend-identifying provenance fields are excluded from numerical
comparison. The harness also verifies that the two runs actually selected
different backends.

## Summary-only simulation

Monte Carlo and projected optimization do not need a per-timestep data frame.
Their summary path returns annual energy totals, grid independence, degradation
state, replacements, carried energy, and temperature diagnostics directly. The
detailed path remains available for ordinary App results and parity checks.

The summary path also exposes separate loss and replacement ledgers so a parity
failure can be localized without weakening the public energy-balance contract.

## Compilation cache and provenance

The day loop and its helpers are defined at module scope in
`breos/_dispatch.py`. Numba's cache key for a function defined in a factory
closure includes the closure cell contents. These are not stable across
processes, so such a function would recompile and add a cache entry in every
new process. With module-level functions, later processes and pooled workers
reuse one on-disk artifact. Numba freezes module globals at compile time: after
editing a constant imported into `breos/_dispatch.py`, clear the cache or the
compiled backend keeps the old value. The parity tests detect this.

Provenance records an observed JIT cache state of `cold`, `warm`, or `unknown`.
Cache observation is diagnostic metadata and cannot abort an otherwise valid
study. Cross-process tests cover cold-to-warm reuse and guard the Numba-internal
counters used for this observation.

## Performance scope

A representative 20-year Monte Carlo benchmark measured about a 9.8x
trajectory speedup with both one and ten workers. This is an order-of-magnitude
measurement from one machine and configuration, not a performance guarantee.
Use `tools/benchmark_montecarlo.py` and `tools/benchmark_optimization.py` to
measure the workload and hardware that matter to a deployment.

Cold compilation is visible for a single App run but is amortized across a
large study and cached for later processes. The original design left the
degradation work in Python; since 0.10 native ageing is compiled with the
dispatch, see the amendment in [Boundary](#boundary).

Parallelism has one owner. Use the serial day kernel inside process-parallel
candidate or trajectory evaluation; do not add a parallel kernel on top and
oversubscribe the CPUs.

## Repository validation material

`tools/parity/` contains development-only comparison commands for the App and
instruction scenarios. The tests compare Monte Carlo studies on both backends and
the detailed simulation with the summary.
They do not add generated results, licensed inputs, or another runtime
implementation to the package.

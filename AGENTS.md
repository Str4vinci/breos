# BREOS

BREOS is an open source simulator for PV and storage systems for buildings. Built with a modular architecture, it invites users to "bring-your-own" data and simulate solar systems.

## Project map

Keep changes scoped and preserve the `breos.App` facade as the most stable public entrypoint.

- `breos/app.py` - public facade that wires weather, PV, load, battery, economics, and emissions.
- `breos/load_profiles.py` - bundled demandlib H0 profile support plus user-supplied external RLPs.
- `breos/battery.py`, `breos/solar.py`, `breos/weather.py` - core simulation models.
- `breos/tariffs.py`, `breos/smart_charging.py` - time-of-use tariffs, schedules and grid-charging policies.
- `breos/economics.py`, `breos/emissions.py`, `breos/optimization.py`, `breos/montecarlo.py` - analysis, sizing and uncertainty helpers.
- `breos/data/` - packaged presets and redistributable sample data used after installation.
- `configs/` - editable example and template configuration files for users.
- `tests/` - pytest coverage for public behavior and lower-level modules.
- `docs/` - Sphinx/MyST source; generated output lives in `docs/_build/` and is ignored.
- `design/` - architecture decision records and short notes on the current design.
- `maintainers/` - release checklist and maintainer notes.

## Common commands

```bash
uv sync --extra dev --extra docs
uv run pytest -q
uv run ruff check breos tests tools
uv run ruff format --check breos tests tools
uv run mypy breos
uv build
```

## Change guidance

- Prefer extending `breos.App` through backwards-compatible config keys.
- Avoid repo-relative runtime paths; packaged resources should be loaded through `breos.resources`.
- Keep generated files out of git unless they are intentional release assets.
- Add focused tests for public API behavior when touching defaults, packaged data, or serialization.
- Use sober titles and the ordinary terms of the sector in docs and the gallery ("battery replacements"). Prefer a table to prose that lists numbers.

## CI checks

- Only the `test (3.x)` jobs are required. Before a merge, check that every job passed, including `floors` and `no-numba`.
- `floors` runs pandas 2, where offsets and historical time zones (pytz) differ from pandas 3. Its sync rewrites `uv.lock`: run it in a spare worktree and never commit that lock.
- PRs into `develop` skip macOS, Windows, slow tests and coverage. For changes to the Numba kernels or dispatch arithmetic, run `gh workflow run tests.yml --ref <branch>` and wait for it before the merge.
- On a CPU with AVX-512, set `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL"` to match CI's last digits when you generate or check the App goldens.

## Pull requests

- Use a specific, descriptive branch name with a conventional change-type prefix such as `feat/`, `fix/`, `refactor/`, or `docs/`. Do not use generic branch names such as `agents` or `codex`.
- Start every PR description with a plain, human-readable paragraph that explains the purpose of the change.
- Before drafting a PR description, review relevant previously closed PRs and follow the repository's established tone and structure.
- Name every issue that the PR closes or partly covers.

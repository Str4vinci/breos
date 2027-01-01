# Contributing to BREOS

Thanks for your interest in contributing to BREOS! This guide will help you get set up.

## Development Setup

1. Clone the repository:

```bash
git clone https://github.com/Str4vinci/breos.git
cd breos
```

2. Install [uv](https://docs.astral.sh/uv/) (recommended) or use pip:

```bash
# With uv (recommended)
uv sync --extra dev --extra docs

# With pip
pip install -e ".[dev]"
```

3. Run the tests to make sure everything works:

```bash
uv run pytest tests/ -v
```

Add `-n auto` to spread the suite over your CPU cores (pytest-xdist, included
in the `dev` extra); CI runs it that way.

For a fast end-to-end smoke test without writing code:

```bash
uv run breos validate-config configs/examples/quickstart.toml
uv run breos run --config configs/examples/quickstart.toml --dry-run
```

For release-style validation, run the same gates used by CI:

```bash
uv run ruff check breos/ tests/ tools/
uv run ruff format --check breos/ tests/ tools/
uv run mypy breos
uv run pytest tests/ -v -n auto
uv run pytest tests/ -m python_backend -v -n auto
uv run pytest tests/ -m slow -v
uv run python tools/verify_release_artifacts.py
BREOS_DOCS_OFFLINE=1 uv run --extra docs sphinx-build -W -b html docs docs/_build/html
```

`BREOS_DOCS_OFFLINE=1` skips the intersphinx inventories, as CI does; drop it
to check the external type links too. The pytest suite includes the
generated-reference and golden-output checks (`tools/generate_config_docs.py
--check` and `tools/generate_app_golden.py --check`).

## Branching

- `main` — stable, release-ready code. Do not push directly.
- `develop` — integration branch for ongoing work.
- Feature branches — create off `develop` for your work, named with a
  change-type prefix such as `feat/`, `fix/`, `refactor/`, or `docs/`.

```bash
git checkout develop
git checkout -b feat/your-feature-name
```

## Making Changes

1. Create a feature branch off `develop`
2. Write your code
3. Add or update tests as needed
4. Make sure all tests pass: `uv run pytest tests/ -v`
5. Commit with a clear message describing what and why
6. Push and open a Pull Request against `develop`

## Documentation placement

Keep documentation close to its audience:

- `docs/` is published on Read the Docs. Put installation, guides, current
  model behavior, data resources, and public API documentation there.
- `ROADMAP.md` communicates public release intent and capabilities under
  consideration.
- `design/` keeps architecture decision records and short notes on the
  current design or on proposals, for contributors, without presenting them
  as released behavior. Delivery plans are removed once they ship; git
  history keeps them.
- `maintainers/` keeps operational procedures such as the release checklist.

When an issue moves from proposal to implementation, update the public guide
to describe the finished behavior rather than publishing the issue plan or PR
checklist verbatim.

## Tests

All tests are in `tests/` and use pytest. Tests run offline using synthetic weather fixtures — no API calls required.

Some entry points:

- `test_app.py` — public API facade
- `test_battery.py` — battery simulation and degradation
- `test_economics.py` — cost calculations and projections
- `test_emissions.py` — CO2 savings
- `test_solar.py` — PV production

To run a specific test file:

```bash
uv run pytest tests/test_app.py -v
```

A test that runs on both dispatch backends takes `BACKENDS` from
`tests/backend_parity.py`. The default run covers its Numba case and leaves out
its Python case, which the `no-numba` CI job runs. After a change to the
dispatch code, run the Python cases too:

```bash
uv run pytest tests/ -m python_backend -n auto
```

## Pull Request Guidelines

- PRs should target `develop`, not `main`
- Include a brief description of what changed and why
- Make sure CI passes. Every PR, and every push to `develop`, `main` or
  `release/**`, runs lint, format and type checks, tests on Python 3.11
  through 3.14, release artifact verification and the Sphinx docs build, plus
  the suite on the lowest supported dependency versions and without Numba.
  A merge into `develop` whose files already passed every job in its PR is not
  tested again.
  Draft PRs run nothing until you mark them ready for review, so open one as
  a draft while it is still in progress. A PR that changes only
  documentation runs the suite on Python 3.12 and the separate `quality-docs`
  job, which runs lint, formatting, type checks and the strict docs build.
  The lightweight macOS/Windows public-entrypoint checks run on pushes to and
  PRs into `main` or `release/**`; the slow tests and the core-package
  coverage report run on pushes to and PRs into `release/**`. PRs from a
  release branch also run all three, as does the workflow dispatch button, which
  runs coverage only when its box is ticked.
- Keep PRs focused — one feature or fix per PR

## Reporting Issues

Open an issue on [GitHub](https://github.com/Str4vinci/breos/issues) with:

- What you expected to happen
- What actually happened
- Steps to reproduce (if applicable)
- Python version and OS

## Questions

For usage questions, modeling assumptions, and anything where the answer is
likely useful to someone else, use
[GitHub Discussions](https://github.com/Str4vinci/breos/discussions) — the
Q&A category for questions, Ideas for feature proposals that are not yet a
concrete issue.

For research collaboration or anything that does not belong in public, reach
out at lrodrigues@fe.up.pt.

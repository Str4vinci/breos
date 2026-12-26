"""The package loads its parts on first use, and every way in still works."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import breos

PACKAGE = Path(breos.__file__).parent


def _python(code):
    env = {**os.environ, "PYTHONPATH": str(PACKAGE.parent)}
    done = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_type_checkers_and_the_run_time_see_the_same_exports():
    tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    block = next(node for node in tree.body if isinstance(node, ast.If))
    typed = {alias.name: node.module for node in block.body if isinstance(node, ast.ImportFrom) for alias in node.names}

    assert typed == breos._EXPORTS
    assert {*typed, "__version__"} == set(breos.__all__)


def test_import_breos_loads_no_heavy_library_and_leaves_the_collector_as_it_was():
    code = """
import gc, sys
import breos
heavy = {"numpy", "pandas", "scipy", "pvlib", "numba", "requests"}
assert not heavy & set(sys.modules), heavy & set(sys.modules)
assert gc.isenabled()
breos.App
assert gc.isenabled()
gc.disable()
breos.run_montecarlo
assert not gc.isenabled()
assert {"requests_cache", "openmeteo_requests", "numba", "matplotlib"}.isdisjoint(sys.modules)
"""
    _python(code)


def test_every_module_can_be_the_first_one_imported():
    """Before, ``import breos`` loaded every module in one fixed order, which could hide an import cycle."""
    modules = [f"breos.{path.stem}" for path in PACKAGE.glob("*.py") if path.stem not in ("__init__", "__main__")]
    modules += [f"breos.{path.parent.name}" for path in PACKAGE.glob("*/__init__.py")]
    skip = {"breos._numba_dispatch_kernels", "breos._numba_span_kernels", "breos.plotting"}  # need an optional extra
    code = f"""
import importlib, sys
import pandas, pvlib
for name in {sorted(set(modules) - skip)!r}:
    for loaded in [key for key in sys.modules if key == "breos" or key.startswith("breos.")]:
        del sys.modules[loaded]
    importlib.import_module(name)
"""
    _python(code)


def test_an_unknown_name_is_an_attribute_error():
    with pytest.raises(AttributeError, match="module 'breos' has no attribute 'nope'"):
        breos.nope  # noqa: B018
    assert set(breos.__all__) <= set(dir(breos))


def test_python_dash_m_breos_is_the_command():
    done = subprocess.run(
        [sys.executable, "-m", "breos", "--version"],
        env={**os.environ, "PYTHONPATH": str(PACKAGE.parent)},
        text=True,
        capture_output=True,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, f"breos {breos.__version__}\n")

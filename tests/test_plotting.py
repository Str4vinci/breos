"""Plotting needs its extra, and saved results load back for plotting."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from breos.io import load_results

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_plotting_without_matplotlib_names_the_plots_extra():
    code = """
import sys

sys.modules["matplotlib"] = None
import breos

try:
    import breos.plotting
except ImportError as exc:
    assert 'pip install "breos[plots]"' in str(exc), exc
else:
    raise AssertionError("breos.plotting loaded without matplotlib")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(path for path in (str(_REPO_ROOT), env.get("PYTHONPATH", "")) if path)
    completed = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, check=False)

    assert completed.returncode == 0, completed.stderr


def test_load_results_reads_dst_csvs_and_path_inputs(tmp_path):
    # A Berlin run writes two UTC offsets; pandas 3 refused to parse them as
    # one column (#216), and a Path input raised AttributeError.
    utc = pd.date_range("2025-03-29", "2025-04-01", freq="h", tz="UTC", inclusive="left")
    berlin = pd.DataFrame({"Datetime": utc.tz_convert("Europe/Berlin"), "Houseload": np.full(len(utc), 500.0)})
    path = tmp_path / "results.csv"
    berlin.to_csv(path, index=False)

    loaded = load_results(path)

    assert len(loaded) == len(berlin)
    np.testing.assert_array_equal(
        loaded.index.to_numpy(), pd.DatetimeIndex(berlin["Datetime"]).tz_localize(None).to_numpy()
    )
    assert load_results(str(path)).index.equals(loaded.index)
    assert loaded["Datetime_UTC"].is_monotonic_increasing
    assert loaded["Datetime_UTC"].diff().dropna().nunique() == 1

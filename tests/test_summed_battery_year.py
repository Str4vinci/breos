"""A summary year that keeps totals instead of rows gives the results of one that keeps the rows, bit for bit."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from breos import _battery_span, _dispatch, _row_totals
from breos.battery import BatteryConfig, simulate_energy_balance, simulate_energy_balance_summary
from breos.dispatch_instructions import DispatchInstructions

pytest.importorskip("numba")

STEPS = {"h": 24, "15min": 96}
CASES = {
    "dc": {},
    "resistance fade": {"enable_resistance_fade": True},
    "ac": {"coupling": "ac", "battery_inverter_ac_capacity_w": 2000.0, "battery_inverter_efficiency": 0.95},
    "site limits": {"site_export_limit_w": 800.0, "site_import_limit_w": 1500.0},
    "replaced": {"eol_percentage": 0.995},
    "kept past end of life": {"eol_percentage": 0.995, "enable_replacement": False},
    "retired": {"eol_percentage": 0.995, "enable_replacement": False, "skipped_replacement_action": "retire"},
}


def _inputs(freq, n_steps):
    index = pd.date_range("2025-01-01", periods=n_steps, freq=freq)
    rng = np.random.default_rng(n_steps)
    hour = np.arange(n_steps) % STEPS[freq] / STEPS[freq] * 24
    pv = pd.Series(np.maximum(0.0, np.sin((hour - 6) / 12 * np.pi)) * 5000 * rng.random(n_steps), index=index)
    return pv, pd.DataFrame({"load": rng.gamma(2, 300, n_steps)}, index=index)


def _weights(n_steps):
    price = np.random.default_rng(7).random(n_steps)
    columns = ("Houseload", "billed:Import_From_Grid", "billed:PV_AC_Export", "billed:Grid_AC_To_Battery")
    return {name: (name, price) for name in columns}


def _summary(config, freq, n_steps, **options):
    pv, load = _inputs(freq, n_steps)
    night = np.arange(n_steps) % STEPS[freq] < STEPS[freq] // 4
    instructions = DispatchInstructions(
        discharge_allowed=~night,
        reserve_fraction=np.zeros(n_steps),
        grid_target_fraction=np.where(night, 0.6, np.nan),
        grid_import_limit_w=np.inf,
        grid_charge_efficiency=None if config.coupling == "ac" else 0.95,
    )
    return simulate_energy_balance_summary(
        pv,
        load,
        config,
        freq=freq,
        execution_backend="numba",
        finalize_degradation=False,
        return_degradation_state=True,
        dispatch_instructions=instructions,
        weights=_weights(n_steps),
        **options,
    )


def _assert_same(left, right):
    for item in fields(left):
        assert repr(getattr(left, item.name)) == repr(getattr(right, item.name)), item.name


@pytest.fixture
def summarized(monkeypatch):
    """Whether each year asked for was summed without its rows."""
    done = []
    summarize = _battery_span.BatterySpan.summarize

    def recording(self, packed, columns):
        year = summarize(self, packed, columns)
        done.append(year is not None)
        return year

    monkeypatch.setattr(_battery_span.BatterySpan, "summarize", recording)
    return done


# The last length ends inside a day and inside a group of eight steps.
@pytest.mark.parametrize("freq, n_steps", [("h", 200 * 24), ("15min", 60 * 96), ("h", 90 * 24 + 13)])
@pytest.mark.parametrize("case", CASES)
def test_a_summed_year_matches_one_with_its_rows(case, freq, n_steps, summarized, monkeypatch):
    config = BatteryConfig(nominal_energy_wh=5000, **CASES[case])
    summed = _summary(config, freq, n_steps)
    # A crossing of the threshold needs the core, and the year then starts over with its rows.
    assert summarized == [case not in ("replaced", "kept past end of life", "retired")]
    monkeypatch.setattr(_battery_span.BatterySpan, "summarize", lambda *_: None)
    _assert_same(summed, _summary(config, freq, n_steps))


def test_totals_are_those_of_the_detailed_frame(summarized):
    config = BatteryConfig(nominal_energy_wh=5000)
    pv, load = _inputs("h", 8760)
    options = dict(freq="h", execution_backend="numba", finalize_degradation=False, return_degradation_state=True)
    summary = simulate_energy_balance_summary(pv, load, config, **options)
    frame = simulate_energy_balance(pv, load, config, **options)[0]
    assert summarized == [True]
    for name in _dispatch._ROW_COLUMNS:
        assert summary.column_sums[name] == float(np.add.reduce(frame[name].to_numpy(copy=True))), name


def test_the_year_that_closes_the_cycles_keeps_its_rows(summarized):
    pv, load = _inputs("h", 480)
    simulate_energy_balance_summary(
        pv, load, BatteryConfig(nominal_energy_wh=5000), freq="h", execution_backend="numba"
    )
    assert summarized == [False]


def test_a_numpy_that_adds_in_another_order_keeps_the_rows(summarized, monkeypatch):
    monkeypatch.setattr(_battery_span, "matches_numpy", lambda: False)
    _summary(BatteryConfig(nominal_energy_wh=5000), "h", 480)
    assert summarized == [False]


@pytest.mark.parametrize("day", [24, 96])
@pytest.mark.parametrize("n_steps", [8, 9, 24, 127, 128, 129, 1003, 8760, 8784, 35040, 35136])
def test_totals_add_in_numpys_order(n_steps, day):
    rng = np.random.default_rng(n_steps)
    values = rng.normal(size=(3, n_steps)) * 10.0 ** rng.uniform(-9, 9, (3, n_steps))
    values[2] = -0.0
    steps = _row_totals.aligned_rows(n_steps, 3)
    steps[:, :3] = values.T
    totals = _row_totals.row_totals(3, n_steps)
    for lo in range(0, n_steps, day):
        _row_totals.add_day(steps[lo : lo + day], lo, min(lo + day, n_steps), totals)
    _row_totals.finish_totals(totals)
    assert totals.pieces[0, :3].tolist() == [float(np.add.reduce(row)) for row in values]
    assert not np.signbit(totals.pieces[0, 2])


def test_the_installed_numpy_adds_in_that_order():
    # If this fails, summary years are right but slower, and the order in breos._row_totals needs an update.
    assert _row_totals.matches_numpy()


def test_the_square_is_libms():
    values = np.random.default_rng(11).random(300_000).tolist() + [0.0, 1.0, 5e-324, 1e-170, 1e150, -0.3]
    assert [_dispatch._square(x, 2.0) for x in values] == [x**2.0 for x in values]

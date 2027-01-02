"""A summary year that keeps totals instead of rows gives the results of one that keeps the rows, bit for bit."""

from __future__ import annotations

import weakref
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from breos import _battery_span, _dispatch, _row_totals, battery
from breos.battery import BatteryConfig, simulate_energy_balance, simulate_energy_balance_summary
from breos.dispatch_instructions import DispatchInstructions
from breos.inverter import InverterConversion, InverterUnits
from tests.offline_app import BASE, TOU, simulate_offline
from tests.test_vehicle_config import VEHICLE

pytest.importorskip("numba")

STEPS = {"h": 24, "15min": 96}
CASES = {
    "dc": {},
    "resistance fade": {"enable_resistance_fade": True},
    "throughput cycle ageing": {"cycle_model": "naumann_throughput"},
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
    monkeypatch.setattr(_battery_span, "numpys_block", lambda n_steps: None)
    _summary(BatteryConfig(nominal_energy_wh=5000), "h", 480)
    assert summarized == [False]


@pytest.mark.parametrize("buffer_size, n_steps", [(16, 48), (1072, 1079), (16384, 48)])
def test_a_changed_numpy_buffer_keeps_the_rows(buffer_size, n_steps, summarized, monkeypatch):
    index = pd.date_range("2025-01-01", periods=n_steps, freq="h")
    pv, load = pd.Series(0.0, index=index), pd.DataFrame({"load": np.full(n_steps, 333.3)}, index=index)

    def run():
        return simulate_energy_balance_summary(
            pv,
            load,
            BatteryConfig(nominal_energy_wh=5000),
            freq="h",
            execution_backend="numba",
            finalize_degradation=False,
            return_degradation_state=True,
        )

    before = np.setbufsize(buffer_size)
    try:
        summed = run()
        assert summarized == [False]
        monkeypatch.setattr(_battery_span.BatterySpan, "summarize", lambda *_: None)
        _assert_same(summed, run())
    finally:
        np.setbufsize(before)


@pytest.mark.parametrize("piece", [64, 256])
def test_a_numpy_with_other_pieces_is_noticed(piece, monkeypatch):
    # As if NumPy's own piece differed from the plan's.
    monkeypatch.setattr(_row_totals, "_PIECE", piece)
    _row_totals.totals_plan.cache_clear()
    try:
        assert _row_totals._numpy_adds_in_blocks.__wrapped__() is None
    finally:
        _row_totals.totals_plan.cache_clear()


def test_a_total_that_overflows_is_reported_by_numpy(summarized):
    index = pd.date_range("2025-01-01", periods=48, freq="h")
    pv, load = pd.Series(3e307, index=index), pd.DataFrame({"load": np.zeros(48)}, index=index)
    config = BatteryConfig(nominal_energy_wh=5000, inverter_ac_capacity_w=5000.0)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        simulate_energy_balance_summary(
            pv,
            load,
            config,
            freq="h",
            execution_backend="numba",
            finalize_degradation=False,
            return_degradation_state=True,
        )
    assert summarized == [False]


@pytest.mark.parametrize("eol", [0.5, 0.9945])
def test_a_second_year_continues_open_cycles(eol, summarized, monkeypatch):
    config = BatteryConfig(nominal_energy_wh=5000, eol_percentage=eol, enable_resistance_fade=True)

    def second():
        first = _summary(BatteryConfig(nominal_energy_wh=5000, enable_resistance_fade=True), "h", 2400)
        return _summary(
            config,
            "h",
            4800,
            initial_degradation_state=first.final_degradation_state,
            initial_energy_wh=first.carried_energy_wh,
            initial_pv_origin_energy_wh=first.carried_pv_origin_energy_wh,
            initial_grid_origin_energy_wh=first.carried_grid_origin_energy_wh,
        )

    summed = second()
    # The pack starts above its threshold, and in one case falls below it during the year.
    assert summarized == [True, eol == 0.5]
    assert (summed.n_replacements > 0) == (eol != 0.5)
    monkeypatch.setattr(_battery_span.BatterySpan, "summarize", lambda *_: None)
    _assert_same(summed, second())


def test_a_battery_that_reaches_its_age_limit(summarized, monkeypatch):
    config = BatteryConfig(nominal_energy_wh=5000, lifetime_years=1)

    def second():
        first = _summary(config, "h", 6000)
        return _summary(config, "h", 6000, initial_degradation_state=first.final_degradation_state)

    summed = second()
    assert summarized == [True, False]
    assert [event.trigger for event in summed.end_of_life_events] == ["age"]
    monkeypatch.setattr(_battery_span.BatterySpan, "summarize", lambda *_: None)
    _assert_same(summed, second())


@pytest.mark.parametrize("coupling", ["dc", "ac"])
def test_exported_battery_energy_is_billed_the_same(coupling, summarized, monkeypatch):
    n_steps = 2400
    pv, load = _inputs("h", n_steps)
    evening = np.arange(n_steps) % 24 == 20
    options = {} if coupling == "dc" else CASES["ac"]
    config = BatteryConfig(nominal_energy_wh=5000, **options)
    instructions = DispatchInstructions(
        discharge_allowed=np.ones(n_steps, dtype=bool),
        reserve_fraction=np.zeros(n_steps),
        grid_target_fraction=np.full(n_steps, np.nan),
        grid_import_limit_w=np.inf,
        grid_charge_efficiency=None if coupling == "ac" else 0.95,
        export_soc_floor=np.where(evening, 0.3, np.nan),
    )

    def run():
        return simulate_energy_balance_summary(
            pv,
            load,
            config,
            freq="h",
            execution_backend="numba",
            finalize_degradation=False,
            return_degradation_state=True,
            dispatch_instructions=instructions,
            weights={**_weights(n_steps), "out": ("billed:Battery_AC_Export", np.ones(n_steps))},
        )

    summed = run()
    assert summarized == [True]
    assert summed.weighted_sums["out"] > 0.0
    monkeypatch.setattr(_battery_span.BatterySpan, "summarize", lambda *_: None)
    _assert_same(summed, run())


def test_a_battery_that_only_some_inverters_charge(summarized, monkeypatch):
    n_steps = 2400
    pv, load = _inputs("h", n_steps)
    units = InverterUnits(
        ac_capacity_w=(3000.0, 2000.0),
        efficiency=(0.96, 0.95),
        conversions=(InverterConversion(), InverterConversion()),
        shares=pd.DataFrame({0: np.full(n_steps, 0.6), 1: np.full(n_steps, 0.4)}, index=pv.index),
        ac_derate=pd.DataFrame(1.0, index=pv.index, columns=[0, 1]),
        curve_rows=pd.DataFrame(0.0, index=pv.index, columns=[0, 1]),
    )
    config = BatteryConfig(nominal_energy_wh=5000, pv_inverters_charge=(True, False), **CASES["ac"])

    def run():
        return simulate_energy_balance_summary(
            pv,
            load,
            config,
            freq="h",
            execution_backend="numba",
            finalize_degradation=False,
            return_degradation_state=True,
            inverter_units=units,
        )

    summed = run()
    assert summarized == [True]
    assert summed.column_sums["PV_AC_To_Battery"] > 0.0
    monkeypatch.setattr(_battery_span.BatterySpan, "summarize", lambda *_: None)
    _assert_same(summed, run())


@pytest.mark.parametrize(
    "n_steps, column, sums", [(7, "Houseload", False), (48, "Battery_Energy_End", False), (48, "Battery_Energy", True)]
)
def test_short_years_and_columns_that_are_no_rows(n_steps, column, sums, summarized, monkeypatch):
    pv, load = _inputs("h", n_steps)

    def run():
        return simulate_energy_balance_summary(
            pv,
            load,
            BatteryConfig(nominal_energy_wh=5000),
            freq="h",
            execution_backend="numba",
            finalize_degradation=False,
            return_degradation_state=True,
            weights={"x": (column, np.ones(n_steps))},
        )

    summed = run()
    assert summarized == [sums]
    monkeypatch.setattr(_battery_span.BatterySpan, "summarize", lambda *_: None)
    _assert_same(summed, run())


def _blocked_sum(row, block):
    """A sum in blocks of ``block`` values, one after the other, each in one tree."""

    def tree(values):
        if len(values) <= 128:
            return float(np.add.reduce(values))
        half = len(values) // 2
        half -= half % 8
        return tree(values[:half]) + tree(values[half:])

    total = 0.0
    for start in range(0, len(row), block):
        total += tree(row[start : start + block])
    return total


@pytest.mark.parametrize("day", [24, 96])
@pytest.mark.parametrize("n_steps", [8, 9, 24, 127, 128, 129, 1003, 8192, 8760, 8784, 35040, 35136])
@pytest.mark.parametrize("order", ["one tree", "blocks", "installed"])
def test_totals_add_in_numpys_orders(order, n_steps, day):
    rng = np.random.default_rng(n_steps)
    values = rng.normal(size=(3, n_steps)) * 10.0 ** rng.uniform(-9, 9, (3, n_steps))
    values[1] = 0.0
    values[1, [0, -1]] = 1.0, 2.0**-53
    if n_steps > 8192:
        values[1, 8191] = 2.0**-53
    values[2] = -0.0
    steps = _row_totals.aligned_rows(n_steps, 3)
    steps[:, :3] = values.T
    block = {"one tree": n_steps, "blocks": 8192, "installed": _row_totals.numpys_block(n_steps)}[order]
    # If this fails, summary years are right but slower, and breos._row_totals needs the new order.
    assert block is not None
    totals = _row_totals.row_totals(3, n_steps, block)
    for lo in range(0, n_steps, day):
        _row_totals.add_day(steps[lo : lo + day], lo, min(lo + day, n_steps), totals)
    _row_totals.finish_totals(totals)
    expected = [float(np.add.reduce(row)) if order == "installed" else _blocked_sum(row, block) for row in values]
    assert totals.pieces[0, :3].tolist() == expected
    assert not np.signbit(totals.pieces[0, 2])


_SELLS = {"mode": "discharge_only", "discharge_periods": ["peak"], "export_periods": ["peak"]}
PROJECTIONS = {
    "greedy": {},
    "battery export": {"export": {"prices": {"all": 0.2}}, "smart_charging": _SELLS},
    "site limits": {
        "export": {"prices": {"all": 0.2}, "site_export_limit_kva": 1.0, "site_import_limit_kva": 2.0},
        "smart_charging": _SELLS,
    },
}


def _assert_same_projection(left, right):
    pd.testing.assert_frame_equal(left.yearly_df, right.yearly_df, check_exact=True)
    pd.testing.assert_frame_equal(left.period_energy, right.period_energy, check_exact=True)
    for one, other in zip(left.priced_flows, right.priced_flows, strict=True):
        assert one.keys() == other.keys()
        for name in one:
            np.testing.assert_array_equal(one[name], other[name], err_msg=name)


@pytest.mark.parametrize("case", PROJECTIONS)
def test_a_projections_later_years_are_summed(case, summarized, monkeypatch):
    config = {**BASE, "tariff": TOU, "projection_years": 4, "execution_backend": "numba", "pv_degradation_rate": 0.01}
    config.update(PROJECTIONS[case])
    summed = simulate_offline(config)._artifacts.projection
    # Year 1 keeps its frame, year 3 replaces a battery that sells nothing, and year 4 closes the last cycles.
    assert summarized == [True, case != "greedy", False]
    monkeypatch.setattr(_battery_span.BatterySpan, "summarize", lambda *_: None)
    _assert_same_projection(summed, simulate_offline(config)._artifacts.projection)


@pytest.mark.parametrize("retire", [False, True], ids=["replaced", "retired"])
def test_years_with_a_vehicle_write_over_the_last_ones_memory(retire, monkeypatch):
    config = {**BASE, "tariff": TOU, "projection_years": 5, "execution_backend": "numba", "vehicle": VEHICLE}
    if retire:
        config.update(battery_enable_replacement=False, battery_skipped_replacement_action="retire")
    reused = []
    take = battery._YearMemory.take

    def recording(self, n_steps, *, vehicle):
        assert vehicle
        # A weak reference, as a matrix that something refers to is not handed out.
        last = None if self.matrix is None else weakref.ref(self.matrix)
        matrix = take(self, n_steps, vehicle=vehicle)
        reused.append(last is not None and last() is matrix)
        return matrix

    monkeypatch.setattr(battery._YearMemory, "take", recording)
    shared = simulate_offline(config)._artifacts.projection
    assert any(reused)
    monkeypatch.setattr(battery._YearMemory, "take", lambda *args, **kwargs: None)
    _assert_same_projection(shared, simulate_offline(config)._artifacts.projection)


def test_memory_of_a_year_with_a_vehicle_does_not_go_to_one_without():
    memory = battery._YearMemory()
    memory.depth = 1
    memory.take(48, vehicle=True)[:] = 1.0
    assert memory.take(48, vehicle=True).all()
    assert not memory.take(48, vehicle=False).any()

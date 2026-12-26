"""The compiled pass over a vehicle run's days repeats the Python day loop bit for bit."""

import copy
import dataclasses
import pickle

import numpy as np
import pandas as pd
import pytest

from breos import _vehicle_span
from breos.battery import BatteryConfig, _build_final_degradation_state, _simulate_core
from breos.degradation._native_day_kernel import MAX_MEAN_STEPS, pairwise_mean
from breos.vehicle import VehicleConfig, resolve_vehicle_schedule
from tests.backend_parity import assert_frames_bit_equal, needs_numba

VEHICLE = dict(
    mode="v2h",
    battery_kwh=40.0,
    departure_soc=0.8,
    min_soc=0.1,
    v2h_min_soc=0.3,
    charger_ac_rating_kw=7.4,
    charger_efficiency=0.94,
    charge_efficiency=0.95,
    discharge_efficiency=0.95,
    battery_cost_per_kwh=120.0,
    charger_cost=2500.0,
    schedule={
        "weekday": {"depart": "07:45", "arrive": "18:30", "trip_kwh": 9},
        "weekend": {"depart": "10:00", "arrive": "14:00", "trip_kwh": 12},
    },
)
BATTERY = dict(nominal_energy_wh=5000.0, inverter_ac_capacity_w=4000.0, power_limit_c_rate=0.5)
AC = dict(coupling="ac", battery_inverter_ac_capacity_w=2500.0, battery_inverter_efficiency=0.95)
# The day-by-day fade is about 1e-4 of health, so these thresholds are crossed within the run.
CASES = {
    "battery and vehicle": ({}, {}),
    "vehicle only": (dict(nominal_energy_wh=0.0), {}),
    "both replaced": (dict(eol_percentage=0.998), dict(eol_percentage=0.9985)),
    "vehicle retired": ({}, dict(eol_percentage=0.998, enable_replacement=False, skipped_replacement_action="retire")),
    "vehicle kept past end of life": ({}, dict(eol_percentage=0.998, enable_replacement=False)),
    "battery retired": (
        dict(eol_percentage=0.998, enable_replacement=False, skipped_replacement_action="retire"),
        {},
    ),
    "ac battery and vehicle": (AC, {}),
    "ac battery retired": (
        dict(AC, eol_percentage=0.998, enable_replacement=False, skipped_replacement_action="retire"),
        {},
    ),
    "resistance fade": (dict(enable_resistance_fade=True), dict(calendar_model="naumann")),
}


def _run(battery, vehicle, *, freq, backend, days=50, finalize=True, **options):
    index = pd.date_range("2025-03-01", periods=days * (24 if freq == "h" else 96), freq=freq, tz="UTC")
    hour = index.hour + index.minute / 60.0
    cloud = np.random.default_rng(3).uniform(0.1, 1.0, days)[(index.dayofyear - index.dayofyear[0]).to_numpy()]
    pv = pd.Series(np.maximum(0.0, np.sin((hour - 6.0) / 12.0 * np.pi)) * 4500.0 * cloud, index=index)
    load = pd.DataFrame({"load": 300.0 + 1200.0 * (np.abs(hour - 19.5) < 3.0) * (1.0 + 0.1 * cloud)}, index=index)
    config = VehicleConfig(**{**VEHICLE, **vehicle})
    core = _simulate_core(
        pv_dc=pv,
        houseload=load,
        temperature_series=pd.Series(12.0 + 8.0 * np.sin(hour / 24.0 * 2.0 * np.pi) + 6.0 * cloud, index=index),
        battery_config=BatteryConfig(**{**BATTERY, **battery}),
        freq=freq,
        vehicle_config=config,
        vehicle_schedule=resolve_vehicle_schedule(config, index, timezone="Europe/Lisbon", reference_year=2025),
        execution_backend=backend,
        finalize_degradation=finalize,
        **options,
    )
    return core


@pytest.fixture
def day_closes(monkeypatch):
    """How many days the Python code closed."""
    from breos.vehicle.lifecycle import VehicleLifecycle

    closed = []
    close = VehicleLifecycle.close
    monkeypatch.setattr(
        VehicleLifecycle, "close", lambda self, *args, **kw: (closed.append(kw["lo"]), close(self, *args, **kw))[1]
    )
    return closed


@needs_numba
@pytest.mark.parametrize("freq", ["h", "15min"])
@pytest.mark.parametrize("case", CASES)
def test_compiled_days_match_the_python_loop(case, freq, day_closes):
    battery, vehicle = CASES[case]
    for finalize in (True, False):
        python = _run(battery, vehicle, freq=freq, backend="python", finalize=finalize)
        assert len(day_closes) == 50
        day_closes.clear()
        compiled = _run(battery, vehicle, freq=freq, backend="numba", finalize=finalize)
        events = len(python.aging.end_of_life_events) + len(python.vehicle_end_of_life_events)
        # Only an event's day, and the last one, come back to Python.
        assert len(day_closes) <= events + finalize
        day_closes.clear()

        assert_frames_bit_equal(python.buffers.to_frame(python.rng), compiled.buffers.to_frame(compiled.rng))
        assert repr(compiled.vehicle_carry) == repr(python.vehicle_carry)
        assert compiled.vehicle_end_of_life_events == python.vehicle_end_of_life_events
        assert len(compiled.vehicle_degradation_tracking) == 50
        assert repr(list(compiled.vehicle_degradation_tracking)) == repr(list(python.vehicle_degradation_tracking))
        assert repr(compiled.degradation_tracking) == repr(python.degradation_tracking)
        assert repr(dataclasses.asdict(compiled.aging)) == repr(dataclasses.asdict(python.aging))
        assert repr(_build_final_degradation_state(compiled.lifecycle, compiled.aging)) == repr(
            _build_final_degradation_state(python.lifecycle, python.aging)
        )
        assert compiled.degradation_periods == python.degradation_periods


def test_the_cases_cross_their_thresholds():
    for case, expected in (
        ("both replaced", "replaced"),
        ("vehicle retired", "retired"),
        ("battery retired", "retired"),
        ("ac battery retired", "retired"),
    ):
        core = _run(*CASES[case], freq="h", backend="python")
        events = [*core.aging.end_of_life_events, *core.vehicle_end_of_life_events]
        assert expected in {event.action for event in events}, case


def test_pairwise_mean_adds_in_numpys_order():
    values = np.random.default_rng(1).lognormal(sigma=6.0, size=(20, MAX_MEAN_STEPS))
    for n in range(1, MAX_MEAN_STEPS + 1):
        for row in values:
            assert pairwise_mean(row[:n]) == float(np.add.reduce(row[:n])) / n


def test_daily_records_build_only_when_read():
    built = []
    records = _vehicle_span.DailyRecords()
    records.later(lambda: built.append(1) or [{"day": 0}])
    records.append({"day": 1})
    assert not built
    assert records == [{"day": 0}, {"day": 1}]
    assert built == [1] and len(records) == 2


@pytest.mark.parametrize("copied", [copy.copy, copy.deepcopy, lambda records: pickle.loads(pickle.dumps(records))])
def test_a_copy_of_the_daily_records_is_the_plain_list(copied):
    records = _vehicle_span.DailyRecords()
    records.append({"day": 0})
    records.later(lambda: [{"day": 1}])
    result = copied(records)
    assert type(result) is list and result == [{"day": 0}, {"day": 1}]


@needs_numba
def test_a_carry_in_single_precision_is_summed_like_the_reference():
    runs = []
    for backend in ("python", "numba"):
        first = _run({}, {}, freq="h", backend=backend, days=10, finalize=False)
        carry = dataclasses.replace(first.vehicle_carry, fec_all_packs=np.float32(1.1))
        runs.append(_run({}, {}, freq="h", backend=backend, days=10, vehicle_carry=carry))
    assert repr(runs[0].vehicle_carry) == repr(runs[1].vehicle_carry)
    assert repr(list(runs[0].vehicle_degradation_tracking)) == repr(list(runs[1].vehicle_degradation_tracking))

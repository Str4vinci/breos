"""Unit tests for the BLAST degradation engine adapter."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from breos.degradation.blast.degradation_model import BatteryDegradationModel
from breos.degradation.engine import (
    BLAST_MODEL_CLASSES,
    BlastEngine,
)
from breos.degradation.validation import (
    BlastAgingHorizonWarning,
    BlastExperimentalRangeWarning,
    BlastWarningCollector,
)


def _daily_profile() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_secs = np.arange(25, dtype=float) * 3600.0
    soc = 0.55 + 0.05 * np.sin(np.linspace(0, 2 * np.pi, 25))
    temperature_c = np.full(25, 25.0)
    return t_secs, soc, temperature_c


def test_recorded_range_fields_are_skipped_without_changing_the_records():
    # The collector skips fields already recorded. A fresh collector computes
    # every field, so the first record each fresh one makes per code is what
    # the run must report, in the same order, after a restored record.
    # Supported: 0-50 degC, DoD 0.2-0.8, SOC 0.1-0.9, 1 C charge, 3 C discharge.
    key = "nmc811_grsi_lgmj1_4ah"
    restored = {"code": "experimental_range.c_rate_charge", "message": "restored", "category": "experimental_range"}
    t_secs = np.arange(97, dtype=float) * 900.0
    rng = np.random.default_rng(11)

    def day(charge=False, high=False, drop=False, temperature=25.0):
        soc = 0.5 + 0.05 * np.sin(np.linspace(0, 2 * np.pi, 97) + rng.uniform(0, 1))  # DoD about 0.1
        if charge:
            soc[48:] += 0.3  # 0.3 in one 15-minute step: 1.2 C
        if high:
            soc[20] = 0.95  # above 0.9
        if drop:
            soc[60:62] = (0.85, 0.05)  # 0.8 in one step: 3.2 C, and below 0.1
        return t_secs, soc, np.full(97, temperature)

    days = [
        day(),  # DoD below 0.2: the DoD warning
        day(),
        day(charge=True),  # against the restored charge record
        day(high=True),  # the SOC warning, after the DoD one
        day(),
        day(drop=True),  # the discharge warning
        day(temperature=-5.0),  # too cold: all five fields now recorded
        day(charge=True, high=True, drop=True, temperature=-5.0),
        day(drop=True),
    ]
    collector = BlastWarningCollector(key, [restored])
    expected = {restored["code"]: restored}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        for day in days:
            collector.check_experimental_range(*day)
            fresh = BlastWarningCollector(key)
            fresh.check_experimental_range(*day)
            for record in fresh.records():
                expected.setdefault(record["code"], record)
    assert collector.records() == list(expected.values())
    assert [record["code"] for record in collector.records()] == [
        "experimental_range.c_rate_charge",
        "experimental_range.dod",
        "experimental_range.soc",
        "experimental_range.c_rate_discharge",
        "experimental_range.temperature_c",
    ]
    assert collector.records()[0] == restored


def test_all_models_snapshot_restore_continuity():
    t_secs, soc, temperature_c = _daily_profile()

    for model_key in BLAST_MODEL_CLASSES:
        engine = BlastEngine(model_key)
        engine.step(t_secs, soc, temperature_c)

        restored = BlastEngine.from_snapshot(model_key, engine.state_snapshot())
        soh_restored = restored.step(t_secs, soc, temperature_c)
        soh_direct = engine.step(t_secs, soc, temperature_c)

        assert soh_restored == pytest.approx(soh_direct, abs=1e-12)
        assert restored.model.stressors["t_days"][-1] == pytest.approx(2.0)


def test_experimental_range_warnings_deduplicate_across_snapshot_continuation():
    profile = (np.array([0.0, 86400.0]), np.array([0.5, 0.5]), np.array([55.0, 55.0]))
    engine = BlastEngine("lfp_gr_250ah_prismatic")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        engine.step(*profile)
        restored = BlastEngine.from_snapshot("lfp_gr_250ah_prismatic", json.loads(json.dumps(engine.state_snapshot())))
        restored.step(*profile)

    records = restored.warning_records("experimental_range")
    assert len([record for record in records if record["field"] == "temperature_c"]) == 1
    assert {record["field"] for record in records} == {"temperature_c"}
    assert len([item for item in caught if item.category is BlastExperimentalRangeWarning]) == 1
    # Constant-SOC storage has no cycling DOD; restoring emits no duplicate temperature warning.


def test_nonzero_shallow_dod_emits_experimental_range_warning():
    engine = BlastEngine("lfp_gr_250ah_prismatic")

    with pytest.warns(BlastExperimentalRangeWarning, match="dod range"):
        engine.step(
            np.array([0.0, 3600.0]),
            np.array([0.5, 0.6]),
            np.array([25.0, 25.0]),
        )

    records = engine.warning_records("experimental_range")
    assert [record["field"] for record in records] == ["dod"]
    assert records[0]["observed"] == [pytest.approx(0.1), pytest.approx(0.1)]
    assert records[0]["supported"] == [0.8, 1.0]


def test_sourced_aging_horizon_warns_once_and_survives_snapshot():
    profile = (
        np.array([0.0, 43200.0, 86400.0]),
        np.array([0.1, 0.9, 0.1]),
        np.array([25.0, 25.0, 25.0]),
    )
    engine = BlastEngine("nca_gr_panasonic_3ah")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(301):
            engine.step(*profile)
        restored = BlastEngine.from_snapshot("nca_gr_panasonic_3ah", engine.state_snapshot())
        restored.step(*profile)

    records = restored.warning_records("aging_horizon")
    assert len(records) == 1
    assert records[0]["supported_days"] == 300.0
    assert len([item for item in caught if item.category is BlastAgingHorizonWarning]) == 1


def test_warning_records_have_stable_json_shape_and_order():
    engine = BlastEngine("nmc811_grsi_lgmj1_4ah")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        engine.step(
            np.array([0.0, 900.0, 1800.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([60.0, 60.0, 60.0]),
        )

    expected = [
        {
            "code": "experimental_range.temperature_c",
            "message": (
                "BLAST model 'nmc811_grsi_lgmj1_4ah' received temperature_c range "
                "[60, 60] outside experimental range [0, 50]."
            ),
            "category": "experimental_range",
            "field": "temperature_c",
            "observed": [60.0, 60.0],
            "supported": [0.0, 50.0],
        },
        {
            "code": "experimental_range.soc",
            "message": (
                "BLAST model 'nmc811_grsi_lgmj1_4ah' received soc range [0, 1] outside experimental range [0.1, 0.9]."
            ),
            "category": "experimental_range",
            "field": "soc",
            "observed": [0.0, 1.0],
            "supported": [0.1, 0.9],
        },
        {
            "code": "experimental_range.dod",
            "message": (
                "BLAST model 'nmc811_grsi_lgmj1_4ah' received dod range [1, 1] outside experimental range [0.2, 0.8]."
            ),
            "category": "experimental_range",
            "field": "dod",
            "observed": [1.0, 1.0],
            "supported": [0.2, 0.8],
        },
        {
            "code": "experimental_range.c_rate_charge",
            "message": (
                "BLAST model 'nmc811_grsi_lgmj1_4ah' received c_rate_charge 4 C above experimental maximum 1 C."
            ),
            "category": "experimental_range",
            "field": "c_rate_charge",
            "observed": 4.0,
            "supported": 1.0,
        },
        {
            "code": "experimental_range.c_rate_discharge",
            "message": (
                "BLAST model 'nmc811_grsi_lgmj1_4ah' received c_rate_discharge 4 C above experimental maximum 3 C."
            ),
            "category": "experimental_range",
            "field": "c_rate_discharge",
            "observed": 4.0,
            "supported": 3.0,
        },
    ]

    assert json.dumps(engine.warning_records(), separators=(",", ":")) == json.dumps(
        expected,
        separators=(",", ":"),
    )


def test_reset_preserves_run_level_warning_history():
    profile = (np.array([0.0, 86400.0]), np.array([0.5, 0.5]), np.array([55.0, 55.0]))
    engine = BlastEngine("lfp_gr_250ah_prismatic")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        engine.step(*profile)
        records_before_reset = engine.warning_records()
        engine.reset()
        engine.step(*profile)

    assert engine.warning_records() == records_before_reset
    assert len([item for item in caught if item.category is BlastExperimentalRangeWarning]) == 1


def test_all_models_stay_finite_when_daily_stressors_soften():
    """Deep-cycling days followed by light low-SOC days must not NaN.

    Regression: negative-exponent power states (nmc_lto_10ah) and shrinking
    sigmoid asymptotes (nca_grsi_sonymurata_2p5ah) overshoot their trajectory
    domain when day-to-day stressors soften abruptly, which real dispatch
    profiles produce routinely (e.g. the first calm winter day).
    """
    hours = np.arange(25, dtype=float)
    t_secs = hours * 3600.0
    temperature_c = np.full(25, 20.0)
    deep = np.interp(hours, [0, 10, 14, 17, 23, 24], [0.1, 0.1, 0.9, 0.9, 0.1, 0.1])
    light = np.interp(hours, [0, 10, 14, 17, 23, 24], [0.1, 0.1, 0.5, 0.5, 0.1, 0.1])

    for key in BLAST_MODEL_CLASSES:
        engine = BlastEngine(key)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
            warnings.simplefilter("ignore", BlastAgingHorizonWarning)
            for soc in (deep, deep, light, light):
                soh = engine.step(t_secs, soc, temperature_c)
        assert np.isfinite(soh), key
        for group_name in ("states", "outputs"):
            group = getattr(engine.model, group_name)
            for state_name, values in group.items():
                assert np.all(np.isfinite(values)), f"{key}.{group_name}.{state_name}"


# ---------------------------------------------------------------------------
# State-transformation domain guards (pure numerical unit tests)
# ---------------------------------------------------------------------------


def test_sigmoid_state_holds_when_asymptote_shrinks_below_state():
    """y0 > y_inf must return exactly zero, not the negative y_inf - y0.

    When day-varying stressors shrink the rate-dependent asymptote below the
    already-accumulated loss, the state is saturated. The pre-fix clamp turned
    the zeroed rate into the negative increment ``y_inf - y0``, decreasing an
    accumulated degradation state and manufacturing capacity recovery.
    """
    y0, y_inf = 0.05, 0.04
    dy = BatteryDegradationModel._update_sigmoid_state(y0=y0, dx=10.0, y_inf=y_inf, k=1e-3, p=1.0)

    assert dy == 0.0
    # The regression: the old guard would have returned y_inf - y0 = -0.01.
    assert dy != pytest.approx(y_inf - y0)
    assert dy >= 0.0


def test_sigmoid_state_overshoot_lands_at_but_not_beyond_asymptote():
    """A single large step is capped at the remaining gap y_inf - y0."""
    y0, y_inf = 0.01, 0.05
    dy = BatteryDegradationModel._update_sigmoid_state(y0=y0, dx=1e9, y_inf=y_inf, k=1e-3, p=1.0)

    assert dy == pytest.approx(y_inf - y0)
    assert y0 + dy == pytest.approx(y_inf)
    assert y0 + dy <= y_inf + 1e-12


def test_power_states_cannot_cross_trajectory_domain():
    """A rate-sign flip must land power/power-B states at zero, not beyond it.

    The single-signed trajectories y = k*x^p and y = (k*x)^p lose meaning once
    the accumulated state crosses zero, so a step that would overshoot is
    clamped to exactly -y0.
    """
    # Power state: k < 0 while the accumulated state is positive.
    dy_power = BatteryDegradationModel._update_power_state(y0=1.0, dx=1.0, k=-2.0, p=0.5)
    assert np.isfinite(dy_power)
    assert 1.0 + dy_power == pytest.approx(0.0)
    assert 1.0 + dy_power >= 0.0

    # Power-B state: negative exponent drives a positive state toward zero.
    dy_power_b = BatteryDegradationModel._update_power_B_state(y0=1.0, dx=1.0, k=2.0, p=-0.5)
    assert np.isfinite(dy_power_b)
    assert 1.0 + dy_power_b == pytest.approx(0.0)
    assert 1.0 + dy_power_b >= 0.0

    # dx == 0 is inert for both transforms.
    assert BatteryDegradationModel._update_power_state(y0=0.3, dx=0.0, k=1.0, p=0.5) == 0.0
    assert BatteryDegradationModel._update_power_B_state(y0=0.3, dx=0.0, k=1.0, p=0.5) == 0.0


@pytest.mark.parametrize("key", ["lfp_gr_250ah_prismatic", "nmc111_gr_sanyo_2ah"])
def test_engine_snapshot_holds_the_newest_values_the_model_would_hold(key):
    from breos.degradation.engine import BLAST_MODEL_CLASSES, BlastEngine, build_endpoint_day

    engine = BlastEngine(key)
    reference = BLAST_MODEL_CLASSES[key]()
    hours = np.arange(96) / 4.0
    start_soc, start_t = 0.5, 20.0
    for day in range(60):
        soc = np.clip(0.5 + 0.35 * np.sin(2 * np.pi * (hours - 6 + day) / 24), 0.05, 0.95)
        temp = 20 + 5 * np.sin(2 * np.pi * (hours + day) / 24)
        arrays = build_endpoint_day(900.0, soc, temp, start_soc, start_t)
        soh = engine.step_normalized(*arrays)
        reference.update_battery_state(*arrays)
        assert np.float64(soh).tobytes() == np.float64(reference.outputs["q"][-1]).tobytes()
        start_soc, start_t = float(soc[-1]), float(temp[-1])
        if day == 30:
            # A rebuilt engine continues from the newest values alone.
            engine = BlastEngine.from_snapshot(key, engine.state_snapshot())
    snapshot = engine.state_snapshot(serializable=False)
    for group in ("states", "outputs", "stressors", "rates"):
        expected = getattr(reference, group)
        assert set(snapshot[group]) == set(expected)
        for name, values in expected.items():
            assert snapshot[group][name].tobytes() == np.asarray(values[-1:], dtype=float).tobytes(), (group, name)

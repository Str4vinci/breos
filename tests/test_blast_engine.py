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
    BlastNumericalError,
    build_endpoint_day,
    normalize_step_inputs,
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


def test_build_endpoint_day_spans_full_day():
    soc_samples = np.linspace(0.5, 0.6, 24)
    t_secs, soc, temperature_c = build_endpoint_day(
        step_seconds=3600,
        soc_samples=soc_samples,
        temperature_c_samples=25.0,
        start_soc=0.5,
        start_temperature_c=25.0,
    )

    assert len(t_secs) == 25
    assert t_secs[0] == 0
    assert t_secs[-1] == 86400
    assert len(soc) == 25
    assert len(temperature_c) == 25


def test_build_endpoint_day_rejects_mismatched_samples():
    with pytest.raises(ValueError, match="same length"):
        build_endpoint_day(
            step_seconds=3600,
            soc_samples=[0.5, 0.6],
            temperature_c_samples=[25.0, 26.0, 27.0],
            start_soc=0.5,
            start_temperature_c=25.0,
        )


_TINY_LONG_DOUBLE = np.longdouble("1e-1000")  # positive, but a zero float64


@pytest.mark.parametrize(
    ("step_seconds", "start_soc", "start_temperature_c", "peak_soc", "error"),
    [
        (900.0, 0.5, 25.0, 0.6, None),
        (900.0, float("nan"), 25.0, 0.6, "soc must contain only finite values"),
        (900.0, 0.5, float("inf"), 0.6, "temperature_c must contain only finite values"),
        (900.0, 1.5, 25.0, 0.6, "soc must be normalized"),
        (900.0, 0.5, 25.0, 1.2, "soc must be normalized"),
        (1e308, 0.5, 25.0, 0.6, "t_secs must contain only finite values"),
        # Several bad inputs: the error the full check raises first.
        (1e308, float("nan"), 25.0, 0.6, "t_secs must contain only finite values"),
        (900.0, 1.5, float("inf"), 0.6, "temperature_c must contain only finite values"),
        (_TINY_LONG_DOUBLE, 0.5, 25.0, 0.6, "t_secs must be strictly increasing"),
    ],
)
def test_build_endpoint_day_matches_the_full_input_check(step_seconds, start_soc, start_temperature_c, peak_soc, error):
    # build_endpoint_day skips checks its own grid already passes; it must
    # return what the full check returns and raise what it raises.
    if step_seconds is _TINY_LONG_DOUBLE and not (step_seconds > 0 and float(step_seconds) == 0.0):
        pytest.skip("this platform's long double has no wider exponent range than float64")
    soc_post = np.linspace(0.4, peak_soc, 96)
    t_secs = np.arange(97, dtype=float) * float(step_seconds)
    full = (t_secs, np.concatenate(([start_soc], soc_post)), np.concatenate(([start_temperature_c], np.full(96, 20.0))))
    if error is None:
        for got, want in zip(
            build_endpoint_day(step_seconds, soc_post, 20.0, start_soc, start_temperature_c),
            normalize_step_inputs(*full),
            strict=True,
        ):
            np.testing.assert_array_equal(got, want)
        return
    for build in (
        lambda: build_endpoint_day(step_seconds, soc_post, 20.0, start_soc, start_temperature_c),
        lambda: normalize_step_inputs(*full),
    ):
        with pytest.raises(ValueError, match=error):
            build()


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


def test_snapshot_restore_preserves_mid_swing_boundary_efc():
    hours = np.arange(49, dtype=float)
    soc = 0.5 + 0.3 * np.sin((hours - 3.0) * 2 * np.pi / 24.0)
    temperature_c = np.full(hours.shape, 25.0)

    day_1 = build_endpoint_day(
        step_seconds=3600,
        soc_samples=soc[1:25],
        temperature_c_samples=temperature_c[1:25],
        start_soc=soc[0],
        start_temperature_c=temperature_c[0],
    )
    day_2 = build_endpoint_day(
        step_seconds=3600,
        soc_samples=soc[25:49],
        temperature_c_samples=temperature_c[25:49],
        start_soc=soc[24],
        start_temperature_c=temperature_c[24],
    )
    assert abs(soc[25] - soc[24]) > 0.01

    continuous = BlastEngine("lfp_gr_250ah_prismatic")
    continuous.step(*day_1)
    q_after_day_1 = continuous.soh()
    continuous_soh = continuous.step(*day_2)

    split = BlastEngine("lfp_gr_250ah_prismatic")
    split.step(*day_1)
    restored = BlastEngine.from_snapshot("lfp_gr_250ah_prismatic", split.state_snapshot())
    split_soh = restored.step(*day_2)

    expected_efc = (np.abs(np.diff(soc[:25])).sum() / 2.0) + (np.abs(np.diff(soc[24:49])).sum() / 2.0) * q_after_day_1

    assert split_soh == pytest.approx(continuous_soh, abs=1e-12)
    assert restored.model.stressors["efc"][-1] == pytest.approx(
        continuous.model.stressors["efc"][-1],
        abs=1e-12,
    )
    assert continuous.model.stressors["efc"][-1] == pytest.approx(expected_efc, abs=1e-12)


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


def test_sigmoid_state_zero_dx_returns_zero():
    dy = BatteryDegradationModel._update_sigmoid_state(y0=0.02, dx=0.0, y_inf=0.05, k=1e-3, p=1.0)
    assert dy == 0.0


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


def test_sigmoid_state_at_asymptote_returns_zero():
    dy = BatteryDegradationModel._update_sigmoid_state(y0=0.05, dx=10.0, y_inf=0.05, k=1e-3, p=1.0)
    assert dy == 0.0


def test_sigmoid_state_overshoot_lands_at_but_not_beyond_asymptote():
    """A single large step is capped at the remaining gap y_inf - y0."""
    y0, y_inf = 0.01, 0.05
    dy = BatteryDegradationModel._update_sigmoid_state(y0=y0, dx=1e9, y_inf=y_inf, k=1e-3, p=1.0)

    assert dy == pytest.approx(y_inf - y0)
    assert y0 + dy == pytest.approx(y_inf)
    assert y0 + dy <= y_inf + 1e-12


def test_sigmoid_state_increments_finite_and_nonnegative_for_valid_inputs():
    """Representative valid sigmoid-loss inputs yield finite, nonnegative steps."""
    rng = np.random.default_rng(20240720)
    for _ in range(20000):
        y_inf = rng.uniform(1e-3, 0.3)
        y0 = rng.uniform(0.0, y_inf)
        dx = rng.uniform(0.0, 1e4)
        k = rng.uniform(1e-4, 1e-2)
        p = rng.uniform(0.3, 2.0)
        dy = BatteryDegradationModel._update_sigmoid_state(y0, dx, y_inf, k, p)
        assert np.isfinite(dy)
        assert dy >= 0.0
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


def test_power_state_real_lto_reproducer_stays_finite():
    """The nmc_lto_10ah day-3 reproducer must keep every state/output finite.

    nmc_lto_10ah integrates three power states, one with a negative exponent
    (beta_p = -0.553). Deep-cycling days followed by softer light-cycling days
    shrink the rate coefficient between updates and previously drove the state
    across its single-signed domain, returning NaN around day 3.
    """
    hours = np.arange(25, dtype=float)
    t_secs = hours * 3600.0
    temperature_c = np.full(25, 40.0)  # inside the [30, 60] C experimental range
    deep = np.interp(hours, [0, 10, 14, 17, 23, 24], [0.1, 0.1, 0.9, 0.9, 0.1, 0.1])
    light = np.interp(hours, [0, 10, 14, 17, 23, 24], [0.1, 0.1, 0.5, 0.5, 0.1, 0.1])

    engine = BlastEngine("nmc_lto_10ah")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        for soc in (deep, deep, light, light, deep, light):
            soh = engine.step(t_secs, soc, temperature_c)
            assert np.isfinite(soh)

    for group_name in ("states", "outputs"):
        group = getattr(engine.model, group_name)
        for state_name, values in group.items():
            assert np.all(np.isfinite(values)), f"nmc_lto_10ah.{group_name}.{state_name}"


def test_step_raises_on_non_finite_capacity_output():
    engine = BlastEngine("lfp_gr_250ah_prismatic")
    t_secs, soc, temperature_c = _daily_profile()

    def corrupting_update(*_args):
        engine.model.outputs["q"] = np.append(engine.model.outputs["q"], np.nan)

    engine.model.update_battery_state = corrupting_update
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        with pytest.raises(BlastNumericalError, match=r"outputs\.q") as excinfo:
            engine.step(t_secs, soc, temperature_c)

    # The error names the model key and the elapsed-day horizon per its docstring.
    assert "lfp_gr_250ah_prismatic" in str(excinfo.value)
    assert "simulated days" in str(excinfo.value)


def test_step_raises_on_non_finite_internal_state():
    """A corrupted internal loss state is caught even while capacity q stays finite."""
    engine = BlastEngine("nca_grsi_sonymurata_2p5ah")
    t_secs, soc, temperature_c = _daily_profile()

    def corrupting_update(*_args):
        # Advance only an internal sigmoid-loss state; leave the derived q
        # outputs untouched so the failure is invisible to a q-only check.
        engine.model.states["qLoss_t"] = np.append(engine.model.states["qLoss_t"], np.nan)
        for name in engine.model.outputs:
            engine.model.outputs[name] = np.append(engine.model.outputs[name], engine.model.outputs[name][-1])
        engine.model.stressors["t_days"] = np.append(engine.model.stressors["t_days"], 1.0)

    engine.model.update_battery_state = corrupting_update
    assert np.isfinite(engine.soh())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        with pytest.raises(BlastNumericalError, match=r"states\.qLoss_t") as excinfo:
            engine.step(t_secs, soc, temperature_c)

    assert "nca_grsi_sonymurata_2p5ah" in str(excinfo.value)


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

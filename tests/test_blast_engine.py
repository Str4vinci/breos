"""Unit tests for the BLAST degradation engine adapter."""

from __future__ import annotations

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
)


def _daily_profile() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_secs = np.arange(25, dtype=float) * 3600.0
    soc = 0.55 + 0.05 * np.sin(np.linspace(0, 2 * np.pi, 25))
    temperature_c = np.full(25, 25.0)
    return t_secs, soc, temperature_c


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

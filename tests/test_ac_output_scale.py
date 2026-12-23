"""The post-inverter AC output scale and the per-year projected weather sequence.

Both exist for PV-bias scenarios. Two properties carry every result that
depends on them: the default reproduces prior behaviour exactly, and the
compiled backend reproduces the Python reference exactly when the scale is
active. The golden outputs pin the default; the 1.0 case of the
multiplicative tests below compares it with an omitted scale, and the
backend parity is asserted here.

The scale is applied *after* the part-load curve and every inverter limit, so
it corrects modelled AC delivery without moving the clipping threshold or the
part-load ratio. Those invariances are asserted too, because folding the factor
into ``inverter_efficiency`` instead would silently break them.

The factor is an in-dispatch derate rather than a post-processing multiplier:
it is applied inside the conversion the dispatcher calls, so the reachable AC
ceiling and the battery discharge decisions respond to it. The ceiling test
below asserts exactly that, and it is the reason the factor is not simply
applied to a finished result series.

Landing after the nameplate limit is also what bounds the factor to ``(0, 1]``.
Above 1 the inverter would deliver more than its nameplate and more AC than the
DC entering it, so the reported conversion loss would pin at zero and the AC
ledger would stop balancing. An under-predicting model is corrected on the DC
side with ``dc_output_scale``, which stays unbounded above because clipping and
the part-load ratio respond to it. Both invariants are asserted below.

While the derate is active the reported conversion loss covers the whole
DC-to-AC shortfall, not the converter's own loss alone. The invariant asserted
here is that it stays non-negative and equals the real difference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from breos.battery import BatteryConfig, simulate_energy_balance
from breos.economics import DEFAULT_DISCOUNT_RATE, DEFAULT_INFLATION_RATE
from breos.inverter import (
    _calculate_dc_ac_power_arrays,
    calculate_dc_ac_power,
    dc_power_for_ac_output,
)
from breos.solar import _apply_pvwatts_loss_series

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "parity"))

from harness import FREQ, build  # noqa: E402

from tests.backend_parity import assert_frames_bit_equal  # noqa: E402
from tests.conftest import _build_open_meteo_weather, declare_instant_at_labels

AC_RATING = 3520.0
EFFICIENCY = 0.96
# A measured-bias AC-side factor, a deeper trim, plus a no-op.
SCALES = (1.0, 1.0 / 1.0857, 0.5)
DC_GRID = (0.0, 1e-9, 50.0, 500.0, 1800.0, 3520.0, 3666.6666666666665, 9000.0)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("dc", DC_GRID)
def test_scaling_multiplies_ac_without_moving_clipping_or_creating_energy(scale, dc):
    reference = calculate_dc_ac_power(dc, AC_RATING, EFFICIENCY)
    scaled = calculate_dc_ac_power(dc, AC_RATING, EFFICIENCY, scale)
    assert scaled.ac_power_w == pytest.approx(reference.ac_power_w * scale, rel=0.0, abs=1e-12)
    # Clipping is a DC-side inverter behaviour and must be untouched.
    assert scaled.clipping_loss_dc_w == reference.clipping_loss_dc_w

    # The two invariants the (0, 1] bound exists to protect. Delivered AC
    # stays at or below the inverter rating, and at or below the DC entering
    # the converter, so the conversion loss the ledger reports is a real
    # non-negative quantity rather than a clamp hiding created energy.
    assert scaled.ac_power_w <= AC_RATING + 1e-12
    dc_into_inverter = dc - scaled.clipping_loss_dc_w
    assert scaled.ac_power_w <= dc_into_inverter + 1e-12
    assert scaled.conversion_loss_w >= 0.0
    assert scaled.conversion_loss_w == pytest.approx(dc_into_inverter - scaled.ac_power_w, rel=0.0, abs=1e-9)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("fraction", (0.0005, 0.05, 0.4, 0.85, 0.999))
def test_inverse_is_the_exact_inverse_at_the_same_scale(scale, fraction):
    """Dispatch sizes DC against the inverse and delivers against the forward.

    The contract holds up to the scaled nameplate. Targets are expressed as a
    fraction of it so the achievable range is tested at every scale rather
    than only at the unscaled one.
    """
    target = fraction * AC_RATING * scale
    dc = dc_power_for_ac_output(target, AC_RATING, EFFICIENCY, scale)
    assert calculate_dc_ac_power(dc, AC_RATING, EFFICIENCY, scale).ac_power_w == pytest.approx(
        target, rel=0.0, abs=1e-9
    )


@pytest.mark.parametrize("scale", SCALES)
def test_requests_above_the_scaled_nameplate_clamp_to_it(scale):
    """Scaling moves the deliverable AC ceiling, and the inverse must agree."""
    ceiling = AC_RATING * scale
    dc = dc_power_for_ac_output(ceiling * 1.5, AC_RATING, EFFICIENCY, scale)
    delivered = calculate_dc_ac_power(dc, AC_RATING, EFFICIENCY, scale).ac_power_w
    assert delivered == pytest.approx(ceiling, rel=0.0, abs=1e-9)
    # The DC request is the unscaled saturation input; the scale is an AC-side
    # correction and must not change how much DC the inverter can accept.
    assert dc == pytest.approx(AC_RATING / EFFICIENCY, rel=0.0, abs=1e-9)


@pytest.mark.parametrize("scale", SCALES)
def test_scaling_is_multiplicative_on_the_array_path(scale):
    dc = np.array(DC_GRID)
    ac_reference, _, clip_reference = _calculate_dc_ac_power_arrays(dc, AC_RATING, EFFICIENCY)
    ac_scaled, _, clip_scaled = _calculate_dc_ac_power_arrays(dc, AC_RATING, EFFICIENCY, scale)
    assert np.allclose(ac_scaled, ac_reference * scale, rtol=0.0, atol=1e-12)
    assert np.array_equal(clip_scaled, clip_reference)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        *((value, None) for value in (0.0, -1.0, float("nan"), float("inf"))),
        # Above 1 the factor would push the inverter past its own nameplate.
        *((value, "at most 1") for value in (1.0857, 1.5, 2.0, 1.0 + 1e-9)),
    ],
)
def test_battery_config_rejects_a_scale_outside_zero_to_one(value, match):
    with pytest.raises(ValueError, match=match):
        BatteryConfig(nominal_energy_wh=5000.0, ac_output_scale=value)


@pytest.mark.parametrize("dc", DC_GRID)
def test_helpers_clamp_a_scale_above_one_to_one(dc):
    """A direct helper call cannot produce an unphysical result either."""
    bounded = calculate_dc_ac_power(dc, AC_RATING, EFFICIENCY, 1.0).ac_power_w
    assert calculate_dc_ac_power(dc, AC_RATING, EFFICIENCY, 1.5).ac_power_w == bounded
    array_scaled, _, _ = _calculate_dc_ac_power_arrays(np.array([dc]), AC_RATING, EFFICIENCY, 1.5)
    assert array_scaled[0] == bounded
    assert dc_power_for_ac_output(1000.0, AC_RATING, EFFICIENCY, 1.5) == dc_power_for_ac_output(
        1000.0, AC_RATING, EFFICIENCY, 1.0
    )


def test_battery_config_defaults_to_one():
    assert BatteryConfig(nominal_energy_wh=5000.0).ac_output_scale == 1.0


def _simulate(scenario: str, backend: str, scale: float):
    pv, load, temp, cfg, sim_kwargs = build(scenario)
    config = dict(cfg)
    config["ac_output_scale"] = scale
    return simulate_energy_balance(
        pv_dc=pv,
        houseload=load,
        battery_config=BatteryConfig(**config),
        freq=FREQ,
        temperature_series=temp,
        return_degradation_state=True,
        execution_backend=backend,
        **sim_kwargs,
    )


class TestCompiledBackendParity:
    """The compiled kernel must mirror the reference with the scale active."""

    @pytest.mark.parametrize("scenario", ("one_day", "baseline", "saturating", "discharge_limited"))
    @pytest.mark.parametrize("scale", (1.0 / 1.0857, 0.5))
    def test_numba_matches_python_exactly(self, scenario, scale):
        pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")
        python_out = _simulate(scenario, "python", scale)
        numba_out = _simulate(scenario, "numba", scale)
        assert_frames_bit_equal(python_out[0], numba_out[0], f"{scenario} at scale {scale}: ")
        assert python_out[1] == numba_out[1]
        assert python_out[3] == numba_out[3]


def _scaled_battery_ceiling_run(backend: str):
    """Run one over-load hour against a scaled 1 kW shared inverter."""
    index = pd.date_range("2025-01-01", periods=1, freq="h", tz="UTC")
    pv = pd.Series([0.0], index=index)
    load = pd.DataFrame({"Load": [1200.0]}, index=index)
    temperature = pd.Series([25.0], index=index)
    config = BatteryConfig(
        nominal_energy_wh=2000.0,
        min_soc=0.0,
        max_soc=1.0,
        charge_efficiency=1.0,
        discharge_efficiency=1.0,
        standby_loss_wh=0.0,
        enable_replacement=False,
        inverter_efficiency=1.0,
        inverter_ac_capacity_w=1000.0,
        ac_output_scale=0.8,
    )
    return simulate_energy_balance(
        pv_dc=pv,
        houseload=load,
        battery_config=config,
        freq="h",
        temperature_series=temperature,
        initial_energy_wh=2000.0,
        execution_backend=backend,
    )


def test_scaled_inverter_ceiling_binds_and_is_backend_identical():
    """A 0.8 AC correction caps battery delivery below the 1.2 kW load.

    The 1 kW inverter scaled by 0.8 can reach 800 W, so the remaining 400 W
    is imported. The ceiling moves down with the factor and never above the
    nameplate, which is the behaviour the (0, 1] bound guarantees.
    """
    python_out = _scaled_battery_ceiling_run("python")

    assert python_out[0]["Battery_AC_To_Load"].iloc[0] == pytest.approx(800.0)
    assert python_out[0]["Import_From_Grid"].iloc[0] == pytest.approx(400.0)

    pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")
    numba_out = _scaled_battery_ceiling_run("numba")
    assert_frames_bit_equal(python_out[0], numba_out[0])
    assert python_out[1] == numba_out[1]


def _optimizer_config(years: int = 1, **extra) -> dict:
    """A minimal optimizer config for one Porto design."""
    return {
        "location": {"latitude": 41.15, "longitude": -8.63},
        "pv": {"module": "Suntech_STP550S_STC"},
        "simulation": {"resolution": "h", "years_projection": years},
        "financials": {"project_lifespan": years},
        "costs": {"dc_ac_ratio": 1.25},
        **extra,
    }


def _frames(periods: int, load_w: float = 500.0):
    """Hourly index, 20 degC weather and a flat load for the optimizer entry points."""
    idx = pd.date_range("2025-01-01", periods=periods, freq="h", tz="UTC")
    weather = declare_instant_at_labels(pd.DataFrame({"temp_air": np.full(periods, 20.0)}, index=idx))
    load = pd.DataFrame({"Load": np.full(periods, load_w)}, index=idx)
    return idx, weather, load


class TestProjectedWeatherSequence:
    """A per-year weather sequence, used by the historical-weather scenarios."""

    def test_repeating_one_year_reproduces_the_repeated_tmy_run(self):
        """A sequence of identical years must be bit-identical to the default."""
        from breos.optimization import _evaluate_projected_design_metrics

        index = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
        dc = pd.Series(np.linspace(0.0, 3000.0, 48), index=index)
        load = pd.DataFrame({"Load": np.full(48, 400.0)}, index=index)
        temperature = pd.Series(np.full(48, 20.0), index=index)
        from breos.pv_modules import get_module

        shared = dict(
            houseload=load,
            temperature_series=temperature,
            pv_params=get_module("Suntech_STP550S_STC"),
            batt_spec={"calendar_model": "naumann_lam", "enable_replacement": False},
            costs_cfg={},
            fin_cfg={
                "inflation_rate": DEFAULT_INFLATION_RATE,
                "sell_price_inflation": 0.0,
                "discount_rate": DEFAULT_DISCOUNT_RATE,
            },
            freq="h",
            years_projection=2,
            degradation_rate=0.005,
            n_modules=6,
            battery_kwh=0.0,
            inverter_efficiency=0.96,
            inverter_ac_capacity_w=2640.0,
        )
        repeated = _evaluate_projected_design_metrics(base_dc_power=dc, **shared)
        sequenced = _evaluate_projected_design_metrics(base_dc_power=[dc, dc], **shared)
        assert repeated == sequenced

    def test_wrong_sequence_length_raises(self):
        from breos.optimization import _evaluate_projected_design_metrics

        index = pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC")
        dc = pd.Series(np.zeros(24), index=index)
        from breos.pv_modules import get_module

        with pytest.raises(ValueError, match="expected 3"):
            _evaluate_projected_design_metrics(
                base_dc_power=[dc, dc],
                houseload=pd.DataFrame({"Load": np.zeros(24)}, index=index),
                temperature_series=pd.Series(np.full(24, 20.0), index=index),
                pv_params=get_module("Suntech_STP550S_STC"),
                batt_spec={},
                costs_cfg={},
                fin_cfg={},
                freq="h",
                years_projection=3,
                degradation_rate=0.0,
                n_modules=1,
                battery_kwh=0.0,
                inverter_efficiency=0.96,
                inverter_ac_capacity_w=440.0,
            )

    def test_public_evaluator_accepts_a_weather_sequence(self, monkeypatch):
        """evaluate_projected_design must align on the reference year's index.

        Regression test for a defect the sequence tests above could not reach:
        they call _evaluate_projected_design_metrics directly, so the public
        wrapper that builds the per-year list was never exercised. It read
        base_dc_power.index, which on a list is the builtin list.index method
        rather than a DatetimeIndex, and every weather_by_year call died in
        pd.DatetimeIndex(...).
        """
        from breos.optimization import evaluate_projected_design

        idx, weather, load = _frames(24)
        seen: list = []

        monkeypatch.setattr(
            "breos.optimization.calculate_pv_production_dc",
            lambda **_kwargs: pd.Series(np.linspace(0.0, 3000.0, 24), index=idx),
        )

        def _capture(**kwargs):
            seen.append(kwargs["temperature_series"].index)
            return {
                "Projected_Grid_Independence_%": 60.0,
                "Projected_NPV": 100.0,
                "sequence_length": (
                    1 if isinstance(kwargs["base_dc_power"], pd.Series) else len(kwargs["base_dc_power"])
                ),
                "_yearly_summary_df": pd.DataFrame({"Year": [1, 2]}),
                "_cost_projection_df": pd.DataFrame({"Year": [1, 2]}),
            }

        monkeypatch.setattr("breos.optimization._evaluate_projected_design_metrics", _capture)

        config = _optimizer_config(years=2)
        kwargs = dict(n_modules=9, battery_kwh=5.0, tilt=35.0, azimuth=200.0)

        result = evaluate_projected_design(weather, load, config, weather_by_year=[weather, weather], **kwargs)

        assert result.metrics["sequence_length"] == 2
        assert isinstance(seen[0], pd.DatetimeIndex)
        pd.testing.assert_index_equal(seen[0], idx)

        repeated = evaluate_projected_design(weather, load, config, **kwargs)
        assert repeated.metrics["sequence_length"] == 1
        pd.testing.assert_index_equal(seen[1], idx)


class TestUnlimitedInverterAndOptimizer:
    """The two paths the original patch left the scale out of."""

    @pytest.mark.parametrize("scale", [0.5, 0.9210647508519848, 1.0])
    def test_vectorized_infinite_rating_matches_the_scalar_reference(self, scale):
        """An unlimited inverter rating must scale like every other rating.

        The vectorized helper returned before applying the scale on the
        not isfinite branch, so the default inverter_ac_capacity_w=None path
        silently ignored the bias correction and disagreed with both the
        scalar reference and the compiled kernel.
        """
        from breos.inverter import _calculate_dc_ac_power_arrays, calculate_dc_ac_power

        dc = np.array([0.0, 500.0, 1000.0, 2000.0, 7500.0])
        ac, loss, clip = _calculate_dc_ac_power_arrays(dc, float("inf"), 0.96, scale)
        reference = np.array(
            [calculate_dc_ac_power(float(d), float("inf"), 0.96, ac_output_scale=scale).ac_power_w for d in dc]
        )
        assert np.array_equal(ac, reference)
        assert np.array_equal(ac, dc * 0.96 * scale)
        assert np.all(loss >= 0.0)
        assert np.array_equal(clip, np.zeros_like(dc))

    @staticmethod
    def _infinite_public_run(backend: str, *, with_battery: bool, scale: float):
        index = pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC")
        pv = pd.Series([500.0, 1000.0, 2000.0], index=index)
        load = pd.DataFrame({"Load": np.zeros(3)}, index=index)
        temperature = pd.Series(np.full(3, 25.0), index=index)
        config = BatteryConfig(
            nominal_energy_wh=2000.0 if with_battery else 0.0,
            min_soc=0.0,
            max_soc=0.8 if with_battery else 1.0,
            inverter_efficiency=0.96,
            inverter_ac_capacity_w=None,
            ac_output_scale=scale,
            enable_replacement=False,
            standby_loss_wh=0.0,
        )
        return simulate_energy_balance(
            pv_dc=pv,
            houseload=load,
            battery_config=config,
            freq="h",
            temperature_series=temperature,
            initial_energy_wh=1600.0 if with_battery else None,
            execution_backend=backend,
        )

    @pytest.mark.parametrize("scale", [0.5, 0.8, 1.0])
    def test_infinite_public_total_pv_and_export_follow_scaled_ac(self, scale):
        """The vectorized PV-only path reports the same AC as its export."""
        result = self._infinite_public_run("python", with_battery=False, scale=scale)
        expected = np.array([500.0, 1000.0, 2000.0]) * 0.96 * scale
        assert np.array_equal(result[0]["PV_Production"].to_numpy(), expected)
        assert np.array_equal(result[0]["PV_AC_Export"].to_numpy(), expected)
        assert result[1] == expected.sum()

    @pytest.mark.parametrize("scale", [0.5, 0.8])
    def test_infinite_public_scalar_and_numba_paths_match_scaled_ac(self, scale):
        """The scalar and Numba battery paths preserve the infinite-cap result."""
        pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")
        python_result = self._infinite_public_run("python", with_battery=True, scale=scale)
        numba_result = self._infinite_public_run("numba", with_battery=True, scale=scale)
        expected = np.array([500.0, 1000.0, 2000.0]) * 0.96 * scale
        assert np.array_equal(python_result[0]["PV_Production"].to_numpy(), expected)
        assert np.array_equal(python_result[0]["PV_AC_Export"].to_numpy(), expected)
        assert python_result[1] == expected.sum()
        assert_frames_bit_equal(python_result[0], numba_result[0])
        assert python_result[1] == numba_result[1]

    def test_optimizer_problem_scores_at_the_configured_ac_scale(self, monkeypatch):
        """SolarDesignProblem must not silently evaluate at scale 1.0."""
        from breos.optimization import SolarDesignProblem

        idx, weather, load = _frames(24)
        seen = []
        monkeypatch.setattr(
            "breos.optimization.calculate_pv_production_dc", lambda **_kwargs: pd.Series(0.0, index=idx)
        )

        def fake_projected(**kwargs):
            seen.append(kwargs["ac_output_scale"])
            return {
                "Projected_Grid_Independence_%": 100.0,
                "Projected_NPV": 0.0,
                "Projected_ZEB_Ratio": 1.0,
                "Projected_Initial_Cost": 0.0,
            }

        monkeypatch.setattr("breos.optimization._evaluate_projected_design_metrics", fake_projected)
        config = _optimizer_config(ac_output_scale=0.9210647508519848)
        SolarDesignProblem(weather, load, config)._evaluate(np.array([1.0, 1.0, 35.0, 180.0]), {})
        del config["ac_output_scale"]
        SolarDesignProblem(weather, load, config)._evaluate(np.array([1.0, 1.0, 35.0, 180.0]), {})
        assert seen == [0.9210647508519848, 1.0]

    @pytest.mark.parametrize("scale", [0.0, -1.0, 1.0857, 2.0, float("nan"), float("inf")])
    def test_optimizer_problem_rejects_an_out_of_range_ac_scale(self, scale):
        """The AC factor is rejected at the config boundary, not deep in dispatch."""
        from breos.optimization import SolarDesignProblem

        _idx, weather, load = _frames(2)
        with pytest.raises(ValueError, match="ac_output_scale must be finite"):
            SolarDesignProblem(weather, load, _optimizer_config(ac_output_scale=scale))

    def test_optimizer_problem_scales_dc_before_projected_scoring(self, monkeypatch):
        """NSGA candidate scoring sends corrected raw DC to the projection."""
        from breos.optimization import SolarDesignProblem

        idx, weather, load = _frames(3, load_w=100.0)
        raw = pd.Series([100.0, 200.0, 300.0], index=idx)
        seen = {}

        monkeypatch.setattr("breos.optimization.calculate_pv_production_dc", lambda **_kwargs: raw.copy())

        def fake_projected(**kwargs):
            seen["projected"] = kwargs["base_dc_power"].copy()
            return {
                "Projected_Grid_Independence_%": 100.0,
                "Projected_NPV": 0.0,
                "Projected_ZEB_Ratio": 1.0,
                "Projected_Initial_Cost": 0.0,
            }

        monkeypatch.setattr("breos.optimization._evaluate_projected_design_metrics", fake_projected)
        config = _optimizer_config(dc_output_scale=0.5)
        problem = SolarDesignProblem(weather, load, config)
        out = {}
        problem._evaluate(np.array([1.0, 1.0, 35.0, 180.0]), out)

        # The stub is one module before losses; the design has one module.
        expected = _apply_pvwatts_loss_series(raw)[1] * 0.5
        assert np.array_equal(seen["projected"].to_numpy(), expected.to_numpy())


class TestDcOutputScale:
    """The DC-side reading of the same yield correction."""

    def _run(self, monkeypatch, config):
        from breos.optimization import evaluate_projected_design

        idx, weather, load = _frames(24)
        raw = pd.Series(np.linspace(0.0, 4000.0, 24), index=idx)
        seen: dict = {}

        monkeypatch.setattr("breos.optimization.calculate_pv_production_dc", lambda **_k: raw.copy())

        def _capture(**kwargs):
            seen["dc"] = kwargs["base_dc_power"]
            return {
                "Projected_Grid_Independence_%": 0.0,
                "Projected_NPV": 0.0,
                "_yearly_summary_df": pd.DataFrame({"Year": [1]}),
                "_cost_projection_df": pd.DataFrame({"Year": [1]}),
            }

        monkeypatch.setattr("breos.optimization._evaluate_projected_design_metrics", _capture)
        evaluate_projected_design(weather, load, config, n_modules=9, battery_kwh=5.0, tilt=35.0, azimuth=200.0)
        return raw, seen["dc"]

    @pytest.mark.parametrize("scale", [0.5, 0.9210647508519848, 1.0857])
    def test_dc_series_is_scaled_before_dispatch(self, monkeypatch, scale):
        raw, used = self._run(monkeypatch, _optimizer_config(dc_output_scale=scale))
        # The stub is one module before losses; the design has nine.
        expected = _apply_pvwatts_loss_series(raw * 9)[1] * scale
        assert np.array_equal(used.to_numpy(), expected.to_numpy())

    @pytest.mark.parametrize("entry_point", ["evaluate_projected_design", "SolarDesignProblem"])
    @pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
    def test_dc_scale_must_be_positive_and_finite(self, monkeypatch, entry_point, scale):
        from breos.optimization import SolarDesignProblem

        config = _optimizer_config(dc_output_scale=scale)
        _idx, weather, load = _frames(2)
        with pytest.raises(ValueError, match="dc_output_scale must be finite and greater than 0"):
            if entry_point == "SolarDesignProblem":
                SolarDesignProblem(weather, load, config)
            else:
                self._run(monkeypatch, config)


class TestOptimizerResults:
    """What a design reports when a yield factor or a weather sequence is set, without a patched simulation."""

    LOAD_W = 500.0

    @staticmethod
    def _weather(year=2025, sun=1.0, temperature=20.0):
        weather = _build_open_meteo_weather(pd.date_range(f"{year}-01-01", periods=8760, freq="h", tz="UTC"))
        weather[["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation"]] *= sun
        weather["temperature_2m"] = temperature
        return weather

    def _alone(self, weather, config, battery_kwh=0.0, weather_by_year=None):
        from breos.optimization import evaluate_projected_design

        load = pd.DataFrame({"Load": self.LOAD_W}, index=weather.index)
        design = {"n_modules": 4, "battery_kwh": battery_kwh, "tilt": 35.0, "azimuth": 180.0}
        return evaluate_projected_design(weather, load, config, weather_by_year=weather_by_year, **design)

    @pytest.mark.parametrize(
        ("factor", "energy"),
        [
            ("ac_output_scale", "Projected_PV_Production_Year1_kWh"),
            ("dc_output_scale", "Projected_PV_DC_Year1_kWh"),
        ],
    )
    def test_a_yield_factor_of_half_halves_the_pv_energy_alone_and_in_the_search(self, factor, energy):
        pytest.importorskip("pymoo")
        from breos.optimization import SolarDesignProblem

        weather = self._weather()
        config = _optimizer_config(**{factor: 0.5})
        full, half = (self._alone(weather, each).metrics for each in (_optimizer_config(), config))
        assert full["Projected_PV_DC_Curtailed_Year1_kWh"] == 0.0
        assert half[energy] == pytest.approx(0.5 * full[energy], rel=1e-9)
        assert half["Projected_NPV"] < full["Projected_NPV"]

        # The search scores the same design, here with a battery, as the design alone.
        alone, scored = self._alone(weather, config, battery_kwh=5.0).metrics, {}
        load = pd.DataFrame({"Load": self.LOAD_W}, index=weather.index)
        SolarDesignProblem(weather, load, config)._evaluate(np.array([4.0, 5.0, 35.0, 180.0]), scored)
        projected = [name for name in alone if name.startswith("Projected_")]
        assert "Projected_NPV" in projected
        np.testing.assert_equal([scored[name] for name in projected], [alone[name] for name in projected])

    def test_each_project_year_produces_from_its_own_weather(self):
        bright, dim = self._weather(2018), self._weather(2019, sun=0.5)
        typical = self._weather()
        config = _optimizer_config(years=3)
        config["pv"]["degradation_rate"] = 0.01
        one_year = [
            self._alone(typical, _optimizer_config(), weather_by_year=[year]).yearly["PV_DC_Generation_kWh"].iloc[0]
            for year in (bright, dim)
        ]
        result = self._alone(typical, config, weather_by_year=[bright, dim, bright])
        assert one_year[1] < 0.6 * one_year[0]
        assert result.yearly["PV_DC_Generation_kWh"].tolist() == pytest.approx(
            [one_year[0], 0.99 * one_year[1], 0.99**2 * one_year[0]], rel=1e-9
        )

    def test_a_weather_sequence_ages_the_battery_at_the_typical_years_temperatures(self):
        """The sequence has other calendar years and its own, colder air."""

        def health(typical_temperature, **battery):
            config = _optimizer_config(years=2, battery={"indoor_model": {"enabled": False}, **battery})
            sequence = [self._weather(year, temperature=5.0) for year in (2018, 2019)]
            typical = self._weather(temperature=typical_temperature)
            metrics = self._alone(typical, config, battery_kwh=5.0, weather_by_year=sequence).metrics
            return metrics["Projected_Final_SOH_%"]

        assert health(35.0) == health(20.0, temperature=35.0)
        assert health(35.0) < health(20.0) - 0.5

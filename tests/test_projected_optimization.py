"""Projected optimization uses the canonical yearly simulation ledger."""

import numpy as np
import pandas as pd
import pytest

from breos.battery import SimulationSummary
from breos.economics import DEFAULT_DISCOUNT_RATE, DEFAULT_INFLATION_RATE
from breos.optimization import (
    _evaluate_projected_design_metrics,
    _summarize_projected_lifetime_metrics,
    evaluate_projected_design,
)
from breos.projection import _ROW_SUM_COLUMNS
from breos.pv_modules import get_module
from tests.conftest import _build_synthetic_weather

# The rates resolve_optimization_config fills in; the private evaluator reads
# them from the resolved financials rather than defaulting them again.
_RATES = {
    "inflation_rate": DEFAULT_INFLATION_RATE,
    "sell_price_inflation": 0.0,
    "discount_rate": DEFAULT_DISCOUNT_RATE,
}


def test_lifetime_grid_independence_uses_total_import_and_load():
    yearly = pd.DataFrame(
        {
            "Year": [1, 2],
            "Load_kWh": [100.0, 200.0],
            "Import_kWh": [20.0, 100.0],
            "PV_Production_kWh": [80.0, 120.0],
            "Grid_Independence_%": [80.0, 50.0],
        }
    )

    metrics = _summarize_projected_lifetime_metrics(yearly)

    assert metrics["Projected_Grid_Independence_%"] == pytest.approx(60.0)
    assert metrics["Projected_Grid_Independence_Mean_%"] == pytest.approx(65.0)
    assert metrics["Projected_ZEB_Ratio"] == pytest.approx(2.0 / 3.0)


def test_projected_evaluator_carries_physical_and_degradation_state(monkeypatch):
    idx = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC")
    base_dc = pd.Series([1000.0, 500.0], index=idx)
    load = pd.DataFrame({"Load": [500.0, 500.0]}, index=idx)
    temperature = pd.Series([20.0, 20.0], index=idx)
    calls = []

    def fake_summary(**kwargs):
        calls.append(kwargs)
        year = len(calls)
        results = pd.DataFrame(
            {
                # Every column the year row reads, zero unless set below.
                **{column: [0.0, 0.0] for column in _ROW_SUM_COLUMNS},
                "PV_AC_To_Load": [300.0, 300.0],
                "PV_Origin_Battery_AC_To_Load": [50.0, 50.0],
                "PV_AC_Export": [50.0, 50.0],
                "Houseload": [500.0, 500.0],
                "Import_From_Grid": [150.0 * year, 150.0 * year],
                "Battery_Energy_End": [100.0, 100.0 + year],
                "Battery_PV_Origin_Energy_End": [50.0, 50.0 + year],
                "Battery_Grid_Origin_Energy_End": [0.0, 0.0],
            },
            index=idx,
        )
        replacements = 1 if year == 2 else 0
        return SimulationSummary(
            n_steps=len(results),
            hours_per_step=1.0,
            column_sums={column: float(results[column].sum()) for column in results.columns},
            total_pv_wh=0.0,
            summary_row={},
            final_soh_percent=95.0 if year == 1 else 99.0,
            n_replacements=replacements,
            replaced_capacity_wh=2000.0 * replacements,
            opening_energy_wh=0.0,
            opening_pv_origin_energy_wh=0.0,
            opening_grid_origin_energy_wh=0.0,
            carried_energy_wh=float(results["Battery_Energy_End"].iloc[-1]),
            carried_pv_origin_energy_wh=float(results["Battery_PV_Origin_Energy_End"].iloc[-1]),
            carried_grid_origin_energy_wh=0.0,
            has_degradation_rows=True,
            fec_cum=10.0 * year,
            cumulative_calendar_seconds=1000.0 * year,
            cumulative_cycle_degradation=0.01 * year,
            cumulative_calendar_degradation=0.02 * year,
            resistance_growth=0.03 * year,
            replacement_steps=(1,) if replacements else (),
            fec_all_packs=4.0 * year,
            final_degradation_state={"year": year},
        )

    captured = {}

    def fake_projection(**kwargs):
        captured["yearly"] = kwargs["yearly_summary_df"].copy()
        captured["costs"] = dict(kwargs["costs"])
        projection = pd.DataFrame(
            {
                "Year": [1, 2],
                "Savings_Cumulative_NPV": [-100.0, 50.0],
                "Cost_No_Sys_Annual": [300.0, 300.0],
                "Cost_System_Annual": [100.0, 150.0],
                "Cost_Replacement": [0.0, 0.0],
                "Replacement_Time_Years": [float("nan")] * 2,
                "CO2_Avoided_Total_Cumulative_kg": [10.0, 21.0],
                "CO2_Avoided_SelfConsumed_Cumulative_kg": [8.0, 17.0],
            }
        )
        projection.attrs["total_investment"] = 300.0
        projection.attrs["payback_year"] = 2
        projection.attrs["lcoe_per_kwh"] = 0.123
        projection.attrs["total_replacement_cost"] = 1000.0
        projection.attrs["total_inverter_replacement_cost"] = 0.0
        return projection

    monkeypatch.setattr("breos.projection.simulate_energy_balance_summary", fake_summary)
    monkeypatch.setattr("breos.optimization.cost_analysis_projection", fake_projection)

    metrics = _evaluate_projected_design_metrics(
        base_dc_power=base_dc,
        houseload=load,
        temperature_series=temperature,
        pv_params=get_module("Suntech_STP550S_STC"),
        batt_spec={
            "min_soc": 0.1,
            "max_soc": 0.9,
            "enable_replacement": True,
            "enable_resistance_fade": True,
        },
        costs_cfg={"storage_cost_per_kwh": 500.0},
        fin_cfg={**_RATES, "project_lifespan": 2},
        freq="h",
        years_projection=2,
        degradation_rate=0.10,
        n_modules=2,
        battery_kwh=2.0,
        inverter_efficiency=0.96,
        inverter_ac_capacity_w=1000.0,
        return_tables=True,
    )

    assert np.array_equal(calls[0]["aligned"].pv_dc_w, base_dc.to_numpy())
    assert np.array_equal(calls[1]["aligned"].pv_dc_w, base_dc.to_numpy() * 0.9)
    assert np.array_equal(calls[1]["aligned"].temperature_c, temperature.to_numpy())
    assert calls[1]["initial_fec"] == pytest.approx(10.0)
    assert calls[1]["initial_calendar_seconds"] == pytest.approx(1000.0)
    assert calls[1]["initial_resistance_growth"] == pytest.approx(0.03)
    assert calls[1]["initial_cumulative_cycle_deg"] == pytest.approx(0.01)
    assert calls[1]["initial_cumulative_cal_deg"] == pytest.approx(0.02)
    assert calls[1]["initial_energy_wh"] == pytest.approx(101.0)
    assert calls[1]["initial_pv_origin_energy_wh"] == pytest.approx(51.0)
    assert captured["yearly"]["Import_kWh"].tolist() == pytest.approx([0.3, 0.6])
    # The physics reports the swap and its capacity; the economics prices it (ADR 0003 E4).
    assert captured["yearly"]["Replacements"].tolist() == [0, 1]
    assert captured["yearly"]["Replaced_Capacity_kWh"].tolist() == pytest.approx([0.0, 2.0])
    assert captured["costs"]["replacement_cost_each"] == pytest.approx(1000.0)
    assert metrics["Projected_NPV"] == pytest.approx(50.0)
    assert metrics["Projected_Total_Replacements"] == 1
    assert metrics["Projected_Replacement_Cost_T0_Prices"] == pytest.approx(1000.0)
    assert metrics["Projected_Final_SOH_%"] == pytest.approx(99.0)
    assert metrics["Projected_Payback_Year"] == pytest.approx(2.0)
    assert "Projected_Breakeven_Year" not in metrics
    assert "Projected_Breakeven_Year_Interpolated" not in metrics
    assert metrics["Projected_LCOE_per_kWh"] == pytest.approx(0.123)
    assert metrics["Projected_CO2_Avoided_Total_kg"] == pytest.approx(21.0)
    assert metrics["Projected_CO2_Avoided_SelfConsumed_kg"] == pytest.approx(17.0)
    assert metrics["_yearly_summary_df"]["Battery_Cumulative_FEC"].tolist() == pytest.approx([10.0, 20.0])
    assert metrics["_yearly_summary_df"]["Battery_Annual_FEC"].tolist() == pytest.approx([4.0, 8.0])
    assert metrics["_yearly_summary_df"]["Battery_Cumulative_Calendar_Degradation"].tolist() == pytest.approx(
        [0.02, 0.04]
    )


class TestZeroModuleDesign:
    """The battery-only corner of an exhaustive sizing lattice.

    The projected evaluator used to require at least one module, so the grid
    could not measure the no-PV slice and had to assume it dominated. It is a
    real coordinate, and this is the boundary the relaxed contract opens.
    """

    @staticmethod
    def _config():
        return {
            "location": {"latitude": 41.15, "longitude": -8.63},
            "pv": {"module": "Suntech_STP550S_STC"},
            "simulation": {"resolution": "h", "years_projection": 1},
            "financials": {"project_lifespan": 1},
            "costs": {"dc_ac_ratio": 1.25},
        }

    @staticmethod
    def _inputs(periods: int = 48):
        idx = pd.date_range("2025-01-01", periods=periods, freq="h", tz="UTC")
        weather = pd.DataFrame({"temp_air": np.full(periods, 20.0)}, index=idx)
        load = pd.DataFrame({"Load": np.full(periods, 500.0)}, index=idx)
        return idx, weather, load

    @pytest.mark.parametrize("modules", [-0.5, 1.5, True])
    def test_module_count_must_be_an_integer(self, modules):
        _, weather, load = self._inputs(periods=2)
        with pytest.raises(ValueError, match="n_modules must be an integer"):
            evaluate_projected_design(
                weather, load, self._config(), n_modules=modules, battery_kwh=0, tilt=35, azimuth=180
            )

    def test_zero_demand_has_zero_grid_independence(self, synthetic_weather):
        load = pd.Series(0.0, index=synthetic_weather.index)
        result = evaluate_projected_design(
            synthetic_weather, load, self._config(), n_modules=4, battery_kwh=0, tilt=35, azimuth=180
        )
        assert (
            result.metrics["Projected_Grid_Independence_%"]
            == result.metrics["Projected_Grid_Independence_Year1_%"]
            == 0
        )

    def test_weather_years_must_share_utc_offsets(self, synthetic_weather):
        cfg = self._config()
        cfg["simulation"]["years_projection"] = cfg["financials"]["project_lifespan"] = 2
        load = pd.Series(500.0, index=synthetic_weather.index)
        other = synthetic_weather.tz_localize(None).tz_localize("Etc/GMT-1")
        with pytest.raises(ValueError, match="weather_by_year frame 2 must use the time zone of frame 1"):
            evaluate_projected_design(
                synthetic_weather,
                load,
                cfg,
                n_modules=4,
                battery_kwh=0,
                tilt=35,
                azimuth=180,
                weather_by_year=[synthetic_weather, other],
            )

    def test_weather_years_in_one_daylight_saving_zone_are_accepted(self):
        # Lisbon moves its clocks on 30 March 2025 and 29 March 2026.
        first, second = (_build_synthetic_weather(year).tz_convert("Europe/Lisbon") for year in (2025, 2026))
        cfg = self._config()
        cfg["simulation"]["years_projection"] = cfg["financials"]["project_lifespan"] = 2
        load = pd.Series(500.0, index=first.index)
        result = evaluate_projected_design(
            first, load, cfg, n_modules=4, battery_kwh=0, tilt=35, azimuth=180, weather_by_year=[first, second]
        )
        assert len(result.yearly) == 2

    def test_a_negative_module_count_is_still_rejected(self):
        _idx, weather, load = self._inputs(periods=2)
        with pytest.raises(ValueError, match="n_modules must be non-negative"):
            evaluate_projected_design(
                weather,
                load,
                self._config(),
                n_modules=-1,
                battery_kwh=5.0,
                tilt=35.0,
                azimuth=180.0,
            )

    def test_zero_modules_evaluates_as_a_battery_only_design(self, monkeypatch):
        """No PV production, no inverter rating, and an undefined LCOE.

        Every kWh is imported, so the projection has no generation to spread
        its cost over and LCOE is infinite rather than a divide-by-zero.
        """
        idx, weather, load = self._inputs()
        seen = {}

        def _one_module(**kwargs):
            seen["n_modules"] = kwargs["n_modules"]
            return pd.Series(np.full(len(idx), 100.0), index=idx)

        monkeypatch.setattr("breos.optimization.calculate_pv_production_dc", _one_module)

        result = evaluate_projected_design(
            weather,
            load,
            self._config(),
            n_modules=0,
            battery_kwh=5.0,
            tilt=35.0,
            azimuth=180.0,
        )

        assert seen["n_modules"] == 1  # the model runs one module, times a count of 0
        assert result.metrics["Modules"] == 0
        assert result.metrics["Projected_PV_Production_Year1_kWh"] == pytest.approx(0.0)
        assert result.metrics["Projected_PV_DC_Year1_kWh"] == pytest.approx(0.0)
        assert np.isinf(result.metrics["Projected_LCOE_per_kWh"])
        # A design that generates nothing cannot displace any import.
        assert result.metrics["Projected_Grid_Independence_%"] == pytest.approx(0.0)
        assert result.yearly["Import_kWh"].iloc[0] == pytest.approx(result.yearly["Load_kWh"].iloc[0], rel=1e-9)
        # The cost projection comes back as the plot-source financial table.
        assert result.financial["Savings_Cumulative_NPV"].size == 1

    def test_zero_modules_gives_the_inverter_no_rating(self, monkeypatch):
        """The rating is sized from the array, so the no-PV corner has none."""
        idx, weather, load = self._inputs(periods=2)
        seen = {}

        monkeypatch.setattr(
            "breos.optimization.calculate_pv_production_dc",
            lambda **_kwargs: pd.Series(np.zeros(len(idx)), index=idx),
        )

        def _capture(**kwargs):
            seen["inverter_ac_capacity_w"] = kwargs["inverter_ac_capacity_w"]
            return {
                "Projected_Grid_Independence_%": 0.0,
                "Projected_NPV": 0.0,
                "_yearly_summary_df": pd.DataFrame({"Year": [1]}),
                "_cost_projection_df": pd.DataFrame({"Year": [1]}),
            }

        monkeypatch.setattr("breos.optimization._evaluate_projected_design_metrics", _capture)
        evaluate_projected_design(
            weather,
            load,
            self._config(),
            n_modules=0,
            battery_kwh=5.0,
            tilt=35.0,
            azimuth=180.0,
        )
        assert seen["inverter_ac_capacity_w"] == pytest.approx(0.0)


class TestLoadOnWeatherSteps:
    """#461: a load with no value at the weather's steps is refused before any PV model run."""

    TZ = "Asia/Kolkata"

    @staticmethod
    def _weather(freq="h", shift_minutes=0):
        periods = 8760 if freq == "h" else 4 * 8760
        index = pd.date_range("2025-01-01", periods=periods, freq=freq, tz="UTC") + pd.Timedelta(minutes=shift_minutes)
        sun = np.clip(np.sin((index.hour - 6) / 12 * np.pi), 0, 1) * 600.0
        weather = pd.DataFrame(
            {"ghi": sun, "dni": 0.7 * sun, "dhi": 0.3 * sun, "temp_air": 20.0, "wind_speed": 2.0}, index=index
        )
        weather.attrs["breos_weather_metadata"] = {"radiation_time_basis": "instant"}
        return weather

    @classmethod
    def _load(cls, freq="h"):
        periods = 8760 if freq == "h" else 4 * 8760
        return pd.DataFrame({"Load": 500.0}, index=pd.date_range("2025-01-01", periods=periods, freq=freq, tz=cls.TZ))

    @classmethod
    def _config(cls, resolution="h"):
        return {
            "location": {"latitude": 28.61, "longitude": 77.21, "timezone": cls.TZ, "altitude": 200},
            "simulation": {"resolution": resolution, "years_projection": 1},
            "mode": {"fixed_azimuth": 180.0},
            "constraints": {"max_modules": 8, "max_area_m2": 100, "max_tilt_deg": 40, "max_battery_kwh": 5},
        }

    @staticmethod
    def _entry_points():
        pytest.importorskip("pymoo")
        from breos.optimization import SolarDesignProblem, optimize_system_multi_objective

        return {
            "evaluate_projected_design": lambda w, load, cfg: evaluate_projected_design(
                w, load, cfg, n_modules=4, battery_kwh=0.0, tilt=25.0, azimuth=180.0
            ),
            "optimize_system_multi_objective": lambda w, load, cfg: optimize_system_multi_objective(
                w, load, cfg, pop_size=4, n_gen=1, seed=1
            ),
            "SolarDesignProblem": lambda w, load, cfg: SolarDesignProblem(w, load, cfg),
        }

    @staticmethod
    def _forbid_pv_model(monkeypatch):
        def _never(**_kwargs):
            raise AssertionError("the PV model ran before the load was checked")

        monkeypatch.setattr("breos.optimization.calculate_pv_production_dc", _never)

    @pytest.mark.parametrize(
        "entry", ["evaluate_projected_design", "optimize_system_multi_objective", "SolarDesignProblem"]
    )
    def test_hourly_utc_weather_and_local_hour_load_refused_with_apps_message(self, monkeypatch, entry):
        self._forbid_pv_model(monkeypatch)
        run = self._entry_points()[entry]
        with pytest.raises(ValueError, match=r"stamped on whole UTC hours, which cannot be aligned.*UTC\+5:30"):
            run(self._weather(), self._load(), self._config())

    def test_naive_utc_weather_gets_apps_message(self, monkeypatch):
        self._forbid_pv_model(monkeypatch)
        weather = self._weather()
        weather.index = weather.index.tz_localize(None)
        with pytest.raises(ValueError, match=r"stamped on whole UTC hours, which cannot be aligned.*UTC\+5:30"):
            evaluate_projected_design(
                weather, self._load(), self._config(), n_modules=4, battery_kwh=0.0, tilt=25.0, azimuth=180.0
            )

    def test_load_without_the_weathers_quarter_hours_refused(self, monkeypatch):
        self._forbid_pv_model(monkeypatch)
        with pytest.raises(ValueError, match=r"15:00, 45:00 \(minutes:seconds\) past each UTC hour"):
            evaluate_projected_design(
                self._weather("15min"),
                self._load("h"),
                self._config("15min"),
                n_modules=4,
                battery_kwh=0.0,
                tilt=25.0,
                azimuth=180.0,
            )

    @pytest.mark.parametrize(
        ("freq", "shift_minutes"), [("h", 30), ("15min", 0)], ids=["hourly-on-local-hours", "quarter-hourly"]
    )
    def test_aligned_fractional_offset_inputs_still_run(self, monkeypatch, freq, shift_minutes):
        weather = self._weather(freq, shift_minutes)
        monkeypatch.setattr(
            "breos.optimization.calculate_pv_production_dc",
            lambda **_kwargs: pd.Series(np.full(len(weather), 300.0), index=weather.index),
        )
        result = evaluate_projected_design(
            weather, self._load(freq), self._config(freq), n_modules=4, battery_kwh=0.0, tilt=25.0, azimuth=180.0
        )
        assert np.isfinite(result.metrics["Projected_NPV"])

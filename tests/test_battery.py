"""Tests for the battery module."""

import math

import numpy as np
import pandas as pd
import pytest

from breos._dispatch import lfp_capacity_factor
from breos._rainflow import extract_cycles
from breos.battery import (
    BatteryConfig,
    _resolve_degradation_engine,
    align_simulation_inputs,
    resistance_to_efficiency,
    simulate_energy_balance,
)
from breos.constants import (
    DEFAULT_STANDBY_LOSS_WH,
)
from breos.degradation._rainflow_kernel import SWING_TOLERANCE_PERCENT
from breos.degradation.native import (
    _RESISTANCE_CALENDAR_PARAMETERS,
    CALENDAR_PARAMETERS,
    _calendar_fade,
    _get_degradation_params,
    _one_cycle_fade,
    check_carried_calendar_model,
    check_carried_cycle_model,
    cycle_coefficients,
    update_battery_soh_calendar,
)
from breos.inverter import calculate_dc_ac_power
from breos.solar import dc_to_ac
from breos.weather import apply_indoor_temperature_model
from tests.backend_parity import BACKENDS
from tests.energy_conservation import assert_energy_conservation

BLAST_LFP = {"degradation_engine": "blast", "blast_model": "lfp_gr_250ah_prismatic"}


def _simulate(pv_w, load_w, battery_config, *, periods=None, freq="h", start="2025-01-01", temperature=25.0, **kwargs):
    """Run the detailed energy balance on a UTC index from scalar or per-step PV, load and temperature.

    ``temperature=None`` leaves the temperature series out.
    """
    idx = pd.date_range(start, periods=len(pv_w) if periods is None else periods, freq=freq, tz="UTC")
    return simulate_energy_balance(
        pv_dc=pd.Series(pv_w, index=idx, dtype=float),
        houseload=pd.DataFrame({"Load": load_w}, index=idx, dtype=float),
        battery_config=battery_config,
        freq=freq,
        temperature_series=None if temperature is None else pd.Series(temperature, index=idx, dtype=float),
        **kwargs,
    )


class TestBatteryConfig:
    def test_cell_temperature_and_ageing_do_not_depend_on_pack_size(self):
        """A pack 1000 times larger or 5 times smaller, with PV and load scaled alike, heats and ages the same (#492).

        A fixed 0.05 K/W put a 60 MWh pack thousands of kelvin above ambient
        and replaced it every few weeks, and ran a 1 kWh pack cooler than a 5 kWh one.
        """
        steps = 24 * 30
        hour = np.arange(steps) % 24
        pv_w = np.clip(np.sin((hour - 6) / 12 * np.pi), 0.0, None) * 4000.0
        load_w = np.full(steps, 700.0)
        runs = [
            _simulate(
                pv_w * k,
                load_w * k,
                # Standby loss is a fixed draw, not a share of the pack, so it is scaled here by hand.
                BatteryConfig(nominal_energy_wh=5000.0 * k, standby_loss_wh=DEFAULT_STANDBY_LOSS_WH * k),
                periods=steps,
            )
            for k in (1.0, 1000.0, 0.2)
        ]
        home, large, tiny = (run[0] for run in runs)

        # The cycle count breaks ties at flat SOC plateaus on rounding noise,
        # so a day's count may differ by a half cycle; the tolerances allow that
        # (the small pack's last SOH differs by about 0.005 points while its temperature matches).
        assert home["T_cell"].max() > 25.5
        for other in (large, tiny):
            np.testing.assert_allclose(other["T_cell"], home["T_cell"], atol=0.01)
            assert other["Battery_SOH"].iloc[-1] == pytest.approx(home["Battery_SOH"].iloc[-1], rel=1e-4)

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"nominal_energy_wh": 1000.0, "initial_soh": 101.0}, "initial_soh"),
            ({"nominal_energy_wh": 1000.0, "min_soc": 0.9, "max_soc": 0.9}, "SOC limits"),
            ({"nominal_energy_wh": 1000.0, "min_soc": -0.1}, "SOC limits"),
            ({"nominal_energy_wh": 1000.0, "discharge_efficiency": 1.1}, "discharge_efficiency"),
            ({"nominal_energy_wh": 1000.0, "standby_loss_wh": -1.0}, "standby_loss_wh"),
        ],
    )
    def test_physical_configuration_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            BatteryConfig(**kwargs)

    def test_unversioned_field_calibrated_name_is_v1(self):
        assert _get_degradation_params("naumann_lam_field_calibrated") == _get_degradation_params(
            "naumann_lam_field_calibrated_v1"
        )

    @pytest.mark.parametrize(
        ("model", "after_a_year"), [("lfp_lab_low", 2.487), ("lfp_lab", 2.734), ("lfp_lab_high", 3.298)]
    )
    def test_laboratory_models_give_the_fitted_loss_after_a_year_at_full_charge(self, model, after_a_year):
        k0, ea, b, n, floor, *_ = _get_degradation_params(model)

        def loss(soc, temperature=25.0):
            return 100 * update_battery_soh_calendar(1.0, k0, ea, n, b, temperature, 0.0, 365.25, soc, floor)[1]

        assert loss(1.0) == pytest.approx(after_a_year, abs=0.001)
        assert loss(0.0) == pytest.approx(0.0473 * loss(1.0))
        assert loss(0.5) == pytest.approx((0.0473 + 0.9527 * 0.5**0.504) * loss(1.0))
        # 40.66 kJ/mol: a cell at 35 °C ages 1.70 times as fast as one at 25 °C.
        assert loss(1.0, 35.0) / loss(1.0) == pytest.approx(1.703, abs=0.001)

    def test_a_laboratory_model_slows_down_with_age(self):
        k0, ea, b, n, floor, *_ = _get_degradation_params("lfp_lab")
        year = 365.25 * 86400
        first = update_battery_soh_calendar(1.0, k0, ea, n, b, 25.0, 0.0, 365.25, 1.0, floor)[1]
        later = update_battery_soh_calendar(1.0, k0, ea, n, b, 25.0, year, 19 * 365.25, 1.0, floor)[1]
        assert (first + later) / first == pytest.approx(20**0.7434)

    def test_the_older_models_have_no_soc_floor(self):
        for model, parameters in CALENDAR_PARAMETERS.items():
            if not model.startswith("lfp_lab") and "_v3" not in model:
                assert parameters[4] == 0.0

    def test_v3_lies_between_v2_and_the_laboratory_fit(self):
        def loss(model, years, soc=0.5):
            k0, ea, b, n, floor, *_ = _get_degradation_params(model)
            return 100 * update_battery_soh_calendar(1.0, k0, ea, n, b, 25.0, 0.0, years * 365.25, soc, floor)[1]

        v3 = "naumann_lam_field_calibrated_v3"
        assert loss(v3, 1.0, soc=1.0) == pytest.approx(4.137, abs=0.002)
        assert loss(v3, 20.0) == pytest.approx(23.9, abs=0.1)
        # The rates of the slowest and the fastest home; the law is the same.
        for model, factor in ((f"{v3}_low", 0.80), (f"{v3}_high", 1.27)):
            for years, soc in ((1.0, 1.0), (20.0, 0.2)):
                assert loss(model, years, soc) == pytest.approx(factor * loss(v3, years, soc))
        for years in (1.0, 10.0, 20.0):
            assert loss("lfp_lab", years) < loss(v3, years) < loss("naumann_lam_field_calibrated_v2", years)

    def test_xu_equation_adds_up_over_any_steps_and_starts_fast(self):
        parameters = _get_degradation_params("lfp_lab_xu")
        year = 365.25 * 86400
        whole, seconds = _calendar_fade(parameters, 25.0, 0.0, 10 * year, 1.0)
        assert seconds == pytest.approx(10 * year)
        fade, clock = 0.0, 0.0
        for _ in range(100):
            step, clock = _calendar_fade(parameters, 25.0, clock, year / 10, 1.0)
            fade += step
        assert fade == pytest.approx(whole)
        first, _ = _calendar_fade(parameters, 25.0, 0.0, year, 1.0)
        last, _ = _calendar_fade(parameters, 25.0, 9 * year, year, 1.0)
        assert first > 2 * last

    def test_xu_equation_does_not_depend_on_the_order_of_warm_and_cold_years(self):
        parameters = _get_degradation_params("lfp_lab_xu")
        year = 365.25 * 86400

        def loss(temperatures):
            fade, clock = 0.0, 0.0
            for temperature in temperatures:
                step, clock = _calendar_fade(parameters, temperature, clock, year, 0.5)
                fade += step
            return fade

        assert loss([10.0, 35.0]) == pytest.approx(loss([35.0, 10.0]))

    def test_the_cycle_models_differ_only_where_they_say(self):
        def loss(model, depth, start=0.0, count=1.0):
            return _one_cycle_fade(depth, count, 0.5, start, 0.0, cycle_coefficients(model))[0]

        # The same energy in full cycles: one law with and without the depth factor.
        assert loss("naumann_throughput", 1.0) == pytest.approx(loss("naumann", 1.0))
        assert loss("naumann_throughput", 0.2, count=5.0) == pytest.approx(loss("naumann", 1.0))
        assert loss("naumann", 0.2, count=5.0) < 0.7 * loss("naumann", 1.0)
        # Below the default law for about 1400 full cycles, and then above it.
        for cycles, above in ((1000.0, False), (3000.0, True)):
            assert (loss("naumann_linear", 1.0, count=cycles) > loss("naumann", 1.0, count=cycles)) is above

    def test_a_carried_state_keeps_its_cycle_model(self):
        with pytest.raises(ValueError, match="cycle model 'naumann' differs"):
            check_carried_cycle_model({"cycle_model": "naumann_linear"}, "naumann", "battery")
        # States written before the option existed used Naumann's law.
        check_carried_cycle_model({}, "naumann", "battery")

    def test_xu_equation_refuses_resistance_fade(self):
        config = BatteryConfig(nominal_energy_wh=5000.0, calendar_model="lfp_lab_xu", enable_resistance_fade=True)
        with pytest.raises(ValueError, match="enable_resistance_fade"):
            _resolve_degradation_engine("native", None, None, config)
        assert _RESISTANCE_CALENDAR_PARAMETERS[4] == 0.0

    def test_xu_equation_gives_the_fitted_loss_after_ten_years(self):
        fade, _ = _calendar_fade(_get_degradation_params("lfp_lab_xu"), 25.0, 0.0, 10 * 365.25 * 86400, 1.0)
        exposure = 3.8171e-10 * 10 * 365.25 * 86400
        expected = 1 - 0.04499 * np.exp(-30.97 * exposure) - (1 - 0.04499) * np.exp(-exposure)
        assert fade == pytest.approx(expected, rel=1e-9)

    def test_xu_equation_refuses_a_state_that_does_not_name_its_model(self):
        aged = {"cumulative_calendar_seconds": 3.0e7}
        with pytest.raises(ValueError, match="does not name its calendar model"):
            check_carried_calendar_model(aged, "lfp_lab_xu", "battery")
        check_carried_calendar_model(aged, "lfp_lab", "battery")


class TestResistanceToEfficiency:
    def test_each_loss_grows_with_resistance(self):
        # 44 % more resistance: 1 % and 19 % losses become 1.44 % and 27.36 %.
        eff_charge, eff_discharge = resistance_to_efficiency(0.44, 0.99, 0.81)

        assert eff_charge == pytest.approx(0.9856)
        assert eff_discharge == pytest.approx(0.7264)


class TestSimulateEnergyBalance:
    def test_soc_within_bounds(self, dc_production, sample_load, battery_config, temperature_series):
        """Stored energy stays inside the temperature-derated SOC window.

        Both limits scale with ``lfp_capacity_factor`` at the step's
        temperature, while ``Battery_SOC_Absolute`` divides by ``nominal * SOH``
        without that factor, so a correct run goes just below ``min_soc``.
        The ceiling holds at every step. The floor may not: when the pack
        warms, the floor rises above what is stored, and the dispatch does not
        create energy to meet it. Below the floor, SOC therefore cannot fall
        from one step to the next. Discharge and standby stop at the floor,
        and a falling SOH only raises the ratio.
        """
        results_df, *_ = simulate_energy_balance(
            pv_dc=dc_production * 6,
            houseload=sample_load,
            battery_config=battery_config,
            freq="h",
            temperature_series=temperature_series,
        )
        soc = results_df["Battery_SOC_Absolute"].to_numpy()
        capacity_factor = np.array([lfp_capacity_factor(t) for t in temperature_series.to_numpy()])
        previous_soc = np.concatenate(([np.inf], soc[:-1]))
        floor = np.minimum(battery_config.min_soc * capacity_factor, previous_soc)
        ceiling = battery_config.max_soc * capacity_factor

        assert len(soc) == len(capacity_factor)
        assert np.all(soc >= floor - 1e-12), f"{int((soc < floor - 1e-12).sum())} steps below the SOC floor"
        assert np.all(soc <= ceiling + 1e-12), f"{int((soc > ceiling + 1e-12).sum())} steps above the SOC ceiling"
        # The case reaches both limits, so neither assertion is vacuous.
        assert np.isclose(soc, battery_config.min_soc * capacity_factor, rtol=0, atol=1e-9).any()
        assert np.isclose(soc, ceiling, rtol=0, atol=1e-9).any()

    def test_load_year_remap_drops_feb_29_when_target_is_not_leap(self):
        pv_idx = pd.date_range("2025-02-28 00:00", periods=48, freq="h", tz="UTC")
        load_idx = pd.date_range("2024-02-28 00:00", periods=72, freq="h", tz="UTC")
        pv_dc = pd.Series(0.0, index=pv_idx)
        houseload = pd.DataFrame({"Load": 1000.0}, index=load_idx)

        results_df, _, summary_df, *_ = simulate_energy_balance(
            pv_dc=pv_dc,
            houseload=houseload,
            battery_config=None,
            freq="h",
        )

        assert len(results_df) == 48
        assert summary_df["Total Load [kWh]"].iloc[0] == pytest.approx(48.0)

    @pytest.mark.parametrize(
        ("pv_w", "load_w"),
        [([0.0, 50.0, 400.0, 900.0, 1400.0], 0.0), ([0.0, 2000.0, 3000.0, 1000.0], 500.0)],
    )
    def test_pv_only_dispatch_matches_public_dc_to_ac_curve(self, pv_w, load_w):
        idx = pd.date_range("2025-01-01", periods=len(pv_w), freq="h", tz="UTC")
        pv_dc = pd.Series(pv_w, index=idx)
        houseload = pd.DataFrame({"Load": load_w}, index=idx)
        config = BatteryConfig(nominal_energy_wh=0, inverter_ac_capacity_w=1000.0)

        results_df, total_pv, *_ = simulate_energy_balance(
            pv_dc=pv_dc,
            houseload=houseload,
            battery_config=config,
            freq="h",
        )
        expected = dc_to_ac(
            pv_dc,
            pv_peak_power_w=1250.0,
            inverter_loading_ratio=1.25,
            inverter_efficiency=config.inverter_efficiency,
        )

        np.testing.assert_allclose(results_df["PV_Production"], expected)
        # Export uses the headroom left after serving the load.
        np.testing.assert_allclose(results_df["PV_AC_Export"], np.maximum(expected - load_w, 0.0))
        # AC production saturates at the inverter rating.
        assert results_df["PV_Production"].max() == pytest.approx(1000.0)
        assert results_df["PV_AC_Export"].max() == pytest.approx(1000.0 - load_w)
        # total_pv sums the clipped AC production.
        assert total_pv == pytest.approx(expected.sum())

    @pytest.mark.parametrize("nominal_energy_wh", [0.0, 1000.0])
    def test_negative_pv_input_is_clamped_before_dispatch(self, nominal_energy_wh):
        config = BatteryConfig(
            nominal_energy_wh=nominal_energy_wh,
            inverter_ac_capacity_w=1000.0,
            standby_loss_wh=0.0,
            enable_replacement=False,
        )

        results, *_ = _simulate([-100.0], [500.0], config)

        assert results["PV_DC"].iloc[0] == 0.0
        assert results["PV_DC_To_Battery"].iloc[0] == 0.0
        assert results["PV_DC_To_Inverter"].iloc[0] == 0.0
        assert results["PV_AC_To_Load"].iloc[0] == 0.0
        assert results["Houseload"].iloc[0] == pytest.approx(
            results["Battery_AC_To_Load"].iloc[0] + results["Import_From_Grid"].iloc[0]
        )

    def test_battery_shares_inverter_cap_and_charges_from_clipped_dc(self):
        config = BatteryConfig(
            nominal_energy_wh=2000,
            inverter_ac_capacity_w=1000.0,
            standby_loss_wh=0.0,
            enable_replacement=False,
            power_limit_c_rate=math.inf,
        )

        results_df, *_ = _simulate([0.0, 3000.0], [2000.0, 0.0], config)

        # Hour 0: battery discharge AC is capped at the rating; the rest imports
        assert results_df["Import_From_Grid"].iloc[0] == pytest.approx(1000.0)
        # Hour 1: DC surplus above the AC cap still charges the DC-coupled
        # battery back to full, while export clips at the rating
        assert results_df["Battery_Energy"].iloc[1] == pytest.approx(1800.0)
        assert results_df["PV_AC_Export"].iloc[1] == pytest.approx(1000.0)

    def test_cold_derate_cannot_sell_energy_pv_never_produced(self):
        # A full battery whose temperature drops sees Emax shrink below its
        # stored energy (lfp cold derate). charge_room went negative and the
        # battery silently drained into PV_AC_Export: 100 Wh of PV exported
        # ~539 Wh in the first cold hour. Export must never exceed PV AC.
        config = BatteryConfig(nominal_energy_wh=10000)

        results_df, *_ = _simulate(100.0, 0.0, config, periods=6, temperature=[25.0, 25.0, 0.0, 0.0, 0.0, 0.0])

        pv_ac_max = 100.0 * config.inverter_efficiency
        assert results_df["PV_AC_Export"].max() <= pv_ac_max + 1e-9
        # Stored energy is clamped into the temperature-derated window
        emax_cold = 10000 * config.max_soc * lfp_capacity_factor(0.0)
        assert results_df["Battery_Energy"].iloc[-1] <= emax_cold + 1e-9

    def test_native_trailing_partial_period_counts_cycles_and_calendar_time(self):
        idx = pd.date_range("2025-01-01 00:00", periods=30, freq="h", tz="UTC")
        pv_values = np.zeros(len(idx))
        load_values = np.zeros(len(idx))
        load_values[:8] = 900.0
        pv_values[8:16] = 1200.0
        load_values[16:24] = 900.0
        pv_values[24:] = 1200.0
        config = BatteryConfig(
            nominal_energy_wh=5000,
            standby_loss_wh=0.0,
            enable_replacement=False,
            max_charge_power_w=2500.0,
            max_discharge_power_w=2500.0,
        )

        # A caller that asks for the state still gets the open cycles counted, by default.
        results, _, _, _, degradation, state = _simulate(pv_values, load_values, config, return_degradation_state=True)

        continuous_soc = np.concatenate(([config.max_soc], results["Battery_SOC_Absolute"].to_numpy()))
        cycles = extract_cycles(continuous_soc * 100.0, tolerance=SWING_TOLERANCE_PERCENT)
        expected_fec = sum(swing / 100.0 * count for swing, _, count, _, _ in cycles if swing >= 1.0)

        assert len(degradation) == 2
        assert degradation["Datetime"].iloc[-1] == idx[-1]
        assert degradation["Cumulative_FEC"].iloc[-1] == pytest.approx(expected_fec)
        assert degradation["Cumulative_FEC"].iloc[-1] > 0.0
        assert degradation["Cumulative_Calendar_Seconds"].iloc[-1] == pytest.approx(30 * 3600.0)
        assert state["native_rainflow_state"]["residue"] == []

    @pytest.mark.parametrize(
        "engine", [{}, BLAST_LFP, {**BLAST_LFP, "blast_model": "nmc_lto_10ah"}], ids=["native", "blast", "blast-gain"]
    )
    def test_a_run_split_at_midnight_stores_and_ages_like_one_run(self, engine):
        pv, load = [0.0] * 8 + [1200.0] * 8 + [0.0] * 8, [300.0] * 8 + [0.0] * 8 + [300.0] * 8
        config = BatteryConfig(nominal_energy_wh=5000, enable_replacement=False)
        whole, *_, whole_ageing = _simulate(pv * 2, load * 2, config, **engine)
        # Native ageing keeps its open cycles for the next run; BLAST closes each day.
        open_end = {} if engine else {"finalize_degradation": False}
        first, *_, first_ageing, state = _simulate(
            pv, load, config, return_degradation_state=True, **open_end, **engine
        )
        carried = {
            "initial_energy_wh": first["Battery_Energy_End"].iloc[-1],
            "initial_pv_origin_energy_wh": first["Battery_PV_Origin_Energy_End"].iloc[-1],
            "initial_degradation_state": state,
        }
        assert 1000.0 < carried["initial_energy_wh"] < 4000.0  # Midnight is in the middle of a discharge.
        second, *_, ageing = _simulate(pv, load, config, start="2025-01-02", **carried, **engine)
        for column in ("Battery_Energy_End", "Battery_PV_Origin_Energy_End", "Import_From_Grid", "PV_AC_Export"):
            np.testing.assert_allclose(second[column], whole[column].iloc[24:], rtol=0.0, atol=1e-9)
        for column in ("SOH", "Cumulative_FEC"):
            assert ageing[column].iloc[-1] == pytest.approx(whole_ageing[column].iloc[-1], abs=1e-12)
        # Each run reports its own cycles, and none twice.
        cycles = [frame["Cumulative_FEC_All_Packs"].iloc[-1] for frame in (first_ageing, ageing, whole_ageing)]
        assert cycles[0] + cycles[1] == pytest.approx(cycles[2], abs=1e-12)


class TestEnergyLedger:
    @staticmethod
    def _run(pv_w, load_w, freq="h", **config_kwargs):
        config_kwargs.setdefault("nominal_energy_wh", 4000.0)
        config_kwargs.setdefault("standby_loss_wh", 0.0)
        config_kwargs.setdefault("enable_replacement", False)
        config = BatteryConfig(**config_kwargs)
        results, total_pv, *_ = _simulate(pv_w, load_w, config, freq=freq)
        return results, total_pv, config

    @pytest.mark.parametrize("freq,repeats", [("h", 1), ("15min", 4)])
    def test_per_step_and_annual_conservation(self, freq, repeats):
        pv = np.repeat([0.0, 7000.0, 2000.0, 0.0, 9000.0, 0.0], repeats)
        load = np.repeat([5000.0, 500.0, 3500.0, 2500.0, 500.0, 4000.0], repeats)
        results, total_pv, config = self._run(
            pv,
            load,
            freq=freq,
            inverter_ac_capacity_w=3000.0,
            max_charge_power_w=1200.0,
            max_discharge_power_w=900.0,
        )
        assert_energy_conservation(results, config)
        hours = 0.25 if freq == "15min" else 1.0
        assert total_pv == pytest.approx(results["PV_Production"].sum() * hours)
        assert total_pv == pytest.approx(
            (results["PV_DC"] - results["PV_DC_Curtailed"] - results["PV_Direct_Inverter_Loss"]).sum() * hours
        )

    def test_shared_inverter_headroom_and_power_caps(self):
        results, _, config = self._run(
            [0.0, 8000.0, 1000.0],
            [10000.0, 0.0, 5000.0],
            inverter_ac_capacity_w=2000.0,
            max_charge_power_w=1000.0,
            max_discharge_power_w=700.0,
        )
        assert_energy_conservation(results, config)
        inverter_output = results["PV_AC_To_Load"] + results["PV_AC_Export"] + results["Battery_AC_To_Load"]
        assert inverter_output.max() <= 2000.0 + 1e-8
        assert results["PV_DC_To_Battery"].max() <= 1000.0 + 1e-8
        assert results["Battery_AC_To_Load"].max() <= 700.0 + 1e-8

        simultaneous = results["Battery_AC_To_Load"] > 0.0
        combined_dc = (
            results.loc[simultaneous, "PV_DC_To_Inverter"]
            + results.loc[simultaneous, "Battery_Discharge_DC"] * config.discharge_efficiency
        )
        expected_ac = combined_dc.map(
            lambda value: (
                calculate_dc_ac_power(
                    value,
                    config.inverter_ac_capacity_w,
                    config.inverter_efficiency,
                ).ac_power_w
            )
        )
        np.testing.assert_allclose(inverter_output.loc[simultaneous], expected_ac)

    def test_hourly_and_quarter_hour_energy_agree(self):
        pv_hourly = [0.0, 7000.0, 2000.0, 0.0, 9000.0, 0.0]
        load_hourly = [5000.0, 500.0, 3500.0, 2500.0, 500.0, 4000.0]
        kwargs = {
            "inverter_ac_capacity_w": 3000.0,
            "max_charge_power_w": 1200.0,
            "max_discharge_power_w": 900.0,
        }
        hourly, _, _ = self._run(pv_hourly, load_hourly, **kwargs)
        quarterly, _, _ = self._run(
            np.repeat(pv_hourly, 4),
            np.repeat(load_hourly, 4),
            freq="15min",
            **kwargs,
        )
        for column in ("Import_From_Grid", "PV_AC_Export", "PV_DC_Curtailed"):
            assert hourly[column].sum() == pytest.approx(quarterly[column].sum() * 0.25)
        assert hourly["Battery_Energy_End"].iloc[-1] == pytest.approx(quarterly["Battery_Energy_End"].iloc[-1])

    def test_zero_passed_state_is_not_raised_to_minimum_soc(self):
        config = BatteryConfig(nominal_energy_wh=1000.0, standby_loss_wh=0.0)
        results, *_ = _simulate(
            [0.0], [0.0], config, temperature=None, initial_energy_wh=0.0, initial_pv_origin_energy_wh=0.0
        )
        assert results["Battery_Energy_Beginning"].iloc[0] == 0.0
        assert results["Battery_Energy_End"].iloc[0] == 0.0

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(
        "coupling", [{}, {"coupling": "ac", "battery_inverter_efficiency": 0.96}], ids=["dc-coupled", "ac-coupled"]
    )
    def test_a_battery_emptied_to_zero_soc_can_start_the_next_run(self, coupling, backend):
        # Multiplying by the discharge efficiency and dividing back can draw an
        # ulp more than is stored. About 1 in 25 of these runs ended below 0 Wh.
        index = pd.date_range("2025-06-02", periods=24, freq="h", tz="UTC")
        temperature = pd.Series(25.0, index=index)
        pv = pd.Series(0.0, index=index)
        for efficiency in (0.9, 0.95, 0.97):
            config = BatteryConfig(
                nominal_energy_wh=2500.0,
                min_soc=0.0,
                standby_loss_wh=0.0,
                discharge_efficiency=efficiency,
                enable_replacement=False,
                **coupling,
            )
            for seed in range(20):
                load = pd.DataFrame({"Load": np.random.default_rng(seed).uniform(100, 900, 24)}, index=index)
                inputs = dict(pv_dc=pv, houseload=load, battery_config=config, freq="h", temperature_series=temperature)
                results = simulate_energy_balance(**inputs, execution_backend=backend)[0]
                end = float(results["Battery_Energy_End"].iloc[-1])
                assert (results["Battery_Energy_End"] >= 0.0).all()
                simulate_energy_balance(**inputs, execution_backend=backend, initial_energy_wh=end)

    def test_carried_energy_above_new_soh_window_becomes_capacity_loss(self):
        config = BatteryConfig(
            nominal_energy_wh=1000.0,
            initial_soh=50.0,
            standby_loss_wh=0.0,
            enable_replacement=False,
        )
        results, *_ = _simulate([0.0], [0.0], config, initial_energy_wh=700.0, initial_pv_origin_energy_wh=350.0)
        assert results["Battery_Energy_Beginning"].iloc[0] == pytest.approx(700.0)
        assert results["Capacity_Window_Loss"].iloc[0] == pytest.approx(250.0)
        assert results["Battery_Energy_End"].iloc[0] == pytest.approx(450.0)
        assert results["Battery_Energy_Delta"].iloc[0] == pytest.approx(-250.0)
        assert results["Battery_PV_Origin_Energy_End"].iloc[0] == pytest.approx(225.0)
        assert_energy_conservation(results, config)


class TestIndoorTemperatureModel:
    # T_indoor = clamp(alpha * T_outdoor + (1 - alpha) * setpoint, floor, ceiling); the
    # defaults are a 22 C setpoint, alpha 0.3 and a 15-35 C clamp.
    @pytest.mark.parametrize(
        ("outdoor", "kwargs", "expected"),
        [
            (10.0, {}, 18.4),
            (-20.0, {}, 15.0),
            (100.0, {}, 35.0),
            (10.0, {"setpoint_c": 20.0, "coupling_alpha": 0.5}, 15.0),
        ],
    )
    def test_blend_and_clamp_values(self, outdoor, kwargs, expected):
        index = pd.date_range("2025-01-01", periods=2, freq="h")
        indoor = apply_indoor_temperature_model(pd.Series(outdoor, index=index), **kwargs)

        assert indoor.index.equals(index)
        assert indoor.to_numpy() == pytest.approx([expected, expected], rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# Input validation at the simulation boundary
# ---------------------------------------------------------------------------


def _day_inputs(load_w=1000.0, pv_w=0.0):
    idx = pd.date_range("2025-06-01", periods=24, freq="h")
    return pd.Series(pv_w, index=idx), pd.DataFrame({"Load": load_w}, index=idx)


def test_load_that_covers_half_the_range_is_rejected_not_zero_filled():
    pv, load = _day_inputs()

    with pytest.raises(ValueError, match=r"houseload has no finite value for 12 of 24 simulation steps"):
        simulate_energy_balance(pv, load.iloc[:12], BatteryConfig(nominal_energy_wh=0), freq="h")


@pytest.mark.parametrize("start", ["2025-01-01 10:00", "2025-01-01 22:00", "2026-01-01 10:00"])
def test_multi_year_load_never_substitutes_another_year_for_a_missing_hour(start):
    index = pd.date_range("2024-01-01", "2025-01-01 23:00", freq="h", tz="UTC")
    load = pd.DataFrame({"Load": np.where(index.year == 2024, 100.0, 900.0)}, index=index)
    load = load.drop(pd.Timestamp("2025-01-01 11:00", tz="UTC"))
    window = pd.date_range(start, periods=3, freq="h", tz="UTC")
    missing = len(window.difference(load.index))

    with pytest.raises(ValueError, match=rf"houseload has no finite value for {missing} of 3"):
        align_simulation_inputs(pd.Series(0.0, index=window), load, freq="h")


def test_negative_load_is_rejected():
    """A negative load used to deliver negative PV to load and export PV that did not exist."""
    pv, load = _day_inputs(load_w=-100.0)

    with pytest.raises(ValueError, match=r"houseload is negative at 24 simulation steps"):
        simulate_energy_balance(pv, load, BatteryConfig(nominal_energy_wh=0), freq="h")


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_pv_and_load_are_rejected(bad):
    pv, load = _day_inputs()
    pv.iloc[5] = bad
    with pytest.raises(ValueError, match=r"pv_dc has no finite value for 1 of 24"):
        align_simulation_inputs(pv, load, freq="h")

    pv, load = _day_inputs()
    load.iloc[5, 0] = bad
    with pytest.raises(ValueError, match=r"houseload has no finite value for 1 of 24"):
        align_simulation_inputs(pv, load, freq="h")


def test_off_grid_timestamps_are_rejected_rather_than_dropped():
    pv, load = _day_inputs()
    shifted = load.copy()
    shifted.index = shifted.index + pd.Timedelta(minutes=30)

    with pytest.raises(ValueError, match=r"houseload has no finite value for 24 of 24"):
        simulate_energy_balance(pv, shifted, BatteryConfig(nominal_energy_wh=0), freq="h")


@pytest.mark.parametrize(
    ("timezone", "edge_steps"),
    [("Europe/Berlin", 1), ("America/New_York", 5), ("Australia/Sydney", 11)],
)
def test_civil_year_load_repeats_across_the_utc_year_edge(timezone, edge_steps):
    """A civil-year load profile on a UTC-year calendar used to leave zero-load steps.

    East of UTC the last UTC hours of the year are next year's first civil
    hours; west of UTC the first UTC hours are last year's final ones. Those
    steps take the same instant of the repeating annual profile.
    """
    civil = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", tz=timezone)
    load = pd.DataFrame({"Load": np.arange(len(civil), dtype=float) + 100.0}, index=civil)
    rng = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", tz="UTC")
    pv = pd.Series(0.0, index=rng)

    aligned = align_simulation_inputs(pv, load, freq="h")
    load_utc = load["Load"].tz_convert("UTC")
    outside = ~rng.isin(load_utc.index)

    assert int(outside.sum()) == edge_steps
    inside = aligned.load_w[~outside]
    np.testing.assert_array_equal(inside, load_utc.reindex(rng[~outside]).to_numpy())
    one_year = rng[outside] + pd.DateOffset(years=-1 if rng[outside][0] > load_utc.index[-1] else 1)
    np.testing.assert_array_equal(aligned.load_w[outside], load_utc.reindex(one_year).to_numpy())


def test_repeating_the_year_edge_does_not_fill_a_gap_inside_the_data():
    civil = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", tz="Europe/Berlin")
    load = pd.DataFrame({"Load": 500.0}, index=civil).drop(civil[3000:3010])
    rng = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", tz="UTC")

    with pytest.raises(ValueError, match=r"houseload has no finite value for 10 of 8760"):
        align_simulation_inputs(pd.Series(0.0, index=rng), load, freq="h")


class TestAgingClockAndContinuation:
    def test_the_replacement_row_reports_the_new_packs_efficiency(self):
        pv = ([0.0] * 8 + [2500.0] * 8 + [0.0] * 8) * 3
        load = ([400.0] * 8 + [0.0] * 8 + [400.0] * 8) * 3
        config = BatteryConfig(
            nominal_energy_wh=5000,
            standby_loss_wh=0.0,
            enable_replacement=True,
            enable_resistance_fade=True,
            initial_resistance_growth=0.4,
            initial_soh=70.02,
        )
        _, _, _, replacements, degradation = _simulate(pv, load, config)

        assert replacements == 1
        swap = degradation.iloc[0]
        assert swap["SOH"] == 100.0
        assert swap["Resistance_Growth"] == 0.0
        assert swap["Effective_RTE"] == pytest.approx(config.charge_efficiency * config.discharge_efficiency)

    def test_a_multi_year_load_keeps_its_own_readings_for_the_simulated_year(self):
        index = pd.date_range("2024-01-01", "2025-01-01 23:00", freq="h", tz="UTC")
        load = pd.DataFrame({"Load": np.where(index.year == 2024, 100.0, 900.0)}, index=index)
        pv = pd.Series(0.0, index=pd.date_range("2025-01-01 10:00", periods=2, freq="h", tz="UTC"))

        assert align_simulation_inputs(pv, load).load_w.tolist() == [900.0, 900.0]

    def test_an_annual_load_from_another_year_is_still_shifted_onto_the_simulated_year(self):
        index = pd.date_range("2024-01-01", periods=8784, freq="h", tz="UTC")
        load = pd.DataFrame({"Load": np.arange(8784, dtype=float)}, index=index)
        pv = pd.Series(0.0, index=pd.date_range("2025-03-01", periods=3, freq="h", tz="UTC"))

        expected = load["Load"].loc["2024-03-01 00:00":"2024-03-01 02:00"].tolist()
        assert align_simulation_inputs(pv, load).load_w.tolist() == expected

    def test_native_state_resumes_only_under_its_calendar_model(self):
        saved_with = BatteryConfig(nominal_energy_wh=5000, calendar_model="naumann_lam_field_calibrated")
        *_, state = _simulate(0.0, 0.0, saved_with, periods=24, return_degradation_state=True)
        with pytest.raises(ValueError, match="differs from the carried state"):
            _simulate(0.0, 0.0, BatteryConfig(nominal_energy_wh=5000), periods=24, initial_degradation_state=state)


def _resistance_run(**kwargs):
    hour = np.arange(48) % 24
    config = BatteryConfig(nominal_energy_wh=5000.0, enable_resistance_fade=True, initial_resistance_growth=0.3)
    return _simulate(np.where((hour >= 9) & (hour < 16), 3000.0, 0.0), 600.0, config, temperature=None, **kwargs)[0]


def test_a_carried_zero_resistance_growth_is_used():
    # A replaced pack carries 0.0 into the next year; it used to be read as
    # "not supplied" and replaced by the configured 0.3 (#175).
    fresh = _resistance_run(initial_resistance_growth=0.0)
    configured = _resistance_run()
    aged = _resistance_run(initial_resistance_growth=0.3)

    pd.testing.assert_frame_equal(configured, aged)
    assert fresh["Battery_Charge_Loss"].sum() < configured["Battery_Charge_Loss"].sum()

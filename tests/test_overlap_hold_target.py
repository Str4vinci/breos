"""Opt-in overlapping periods retain the grid target (ADR 0002 A14, #347)."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from breos.app import App
from breos.battery import BatteryConfig, _simulate_detailed_run
from breos.smart_charging import resolve_instructions
from tests.controller_cases import SPEC, _scenario, _steps_per_day
from tests.energy_conservation import assert_energy_conservation, assert_origin_reconciliation
from tests.test_smart_charging import BASE, FIXED, TOU

HOLD = {**FIXED, "overlap_policy": "hold_target", "discharge_periods": ["off_peak", "peak"]}


def test_overlap_requires_explicit_opt_in():
    for table in (
        {key: value for key, value in HOLD.items() if key != "overlap_policy"},
        {**HOLD, "overlap_policy": "reject"},
    ):
        with pytest.raises(ValueError, match="share off_peak.*hold_target"):
            App({**BASE, "tariff": TOU, "smart_charging": table})
    app = App({**BASE, "tariff": TOU, "smart_charging": HOLD})
    assert app._resolved.smart_charging.overlap_policy == "hold_target"
    with pytest.raises(ValueError, match="overlap_policy.*must be one of"):
        App({**BASE, "tariff": TOU, "smart_charging": {**HOLD, "overlap_policy": "net"}})


def _overlap_scenario(start, freq, days=5):
    scenario = _scenario(start, days * _steps_per_day(freq), freq, "Europe/Berlin")
    spec = dataclasses.replace(
        SPEC,
        overlap_policy="hold_target",
        discharge_periods=("off_peak", "peak", "mid"),
        charge_periods=("off_peak", "mid"),
        target_usable_fraction=0.55,
    )
    return dataclasses.replace(scenario, instructions=resolve_instructions(spec, scenario.tariff))


@pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")
@pytest.mark.parametrize("freq", ["h", "15min"])
@pytest.mark.parametrize("start", ["2024-03-28T10:00Z", "2024-10-25T13:00Z"])
@pytest.mark.parametrize("engine", ["native", "blast"])
def test_overlap_reconciles_with_aging_replacement_dst_and_backend_parity(freq, start, engine):
    pytest.importorskip("numba")
    scenario = _overlap_scenario(start, freq)
    battery = BatteryConfig(
        nominal_energy_wh=5000.0,
        max_charge_power_w=2500.0,
        max_discharge_power_w=2500.0,
        inverter_ac_capacity_w=4000.0,
        enable_resistance_fade=engine == "native",
        initial_soh=70.01 if engine == "native" else 100.0,
    )
    common = dict(
        pv_dc=scenario.pv,
        houseload=scenario.load,
        temperature_series=scenario.temperature,
        freq=freq,
        battery_config=battery,
        finalize_degradation=True,
        initial_energy_wh=1000.0,
        initial_pv_origin_energy_wh=300.0,
        initial_grid_origin_energy_wh=200.0,
        degradation_engine=engine,
        **({"blast_model": "nmc_gr_50ah_b1"} if engine == "blast" else {}),
    )
    reference = _simulate_detailed_run(
        **common, execution_backend="python", dispatch_instructions=scenario.instructions
    )
    frame = reference.results_df
    hours = 1.0 if freq == "h" else 0.25
    assert_energy_conservation(frame, battery)
    assert_origin_reconciliation(frame, hours)
    grid = frame["Grid_AC_To_Battery"]
    discharge = frame["Battery_Discharge_DC"]
    assert grid.sum() > 0.0 and discharge.sum() > 0.0 and frame["PV_AC_Export"].sum() > 0.0
    assert not ((frame["Battery_Charge_Input"] > 0.0) & (discharge > 0.0)).any()
    assert not ((grid > 0.0) & ((discharge > 0.0) | (frame["PV_AC_Export"] > 0.0))).any()
    overlap = scenario.instructions.discharge_allowed & np.isfinite(scenario.instructions.grid_target_fraction)
    discharged_on_overlap = overlap & (discharge > 0.0)
    assert discharged_on_overlap.any()
    assert (frame.loc[discharged_on_overlap, "Battery_SOC_Normalized"] >= 0.55 - 1e-14).all()
    assert (frame.loc[overlap, "Battery_SOC_Normalized"] > 0.55 + 0.01).any(), "PV must charge above the target"
    if engine == "native":
        assert reference.n_replacements == 1
    run = _simulate_detailed_run(**common, execution_backend="numba", dispatch_instructions=scenario.instructions)
    pd.testing.assert_frame_equal(frame, run.results_df, check_exact=True)
    pd.testing.assert_frame_equal(reference.degradation_df, run.degradation_df, check_exact=True)
    pd.testing.assert_frame_equal(reference.summary_df, run.summary_df, check_exact=True)


@pytest.mark.usefixtures("_patch_weather")
def test_app_executes_and_records_hold_target():
    app = App({**BASE, "tariff": TOU, "smart_charging": HOLD})
    app.simulate()
    result = app.result()
    assert result["provenance"]["smart_charging"]["overlap_policy"] == "hold_target"
    instructions = app._artifacts.instructions
    overlap = instructions.discharge_allowed & np.isfinite(instructions.grid_target_fraction)
    np.testing.assert_array_equal(instructions.reserve_fraction[overlap], instructions.grid_target_fraction[overlap])
    assert result["smart_charging"]["yearly"][0]["grid_charge_ac_kwh"] > 0.0


def test_monte_carlo_accepts_hold_target(tmp_path, write_multiyear_weather):
    from breos.montecarlo import MonteCarloSettings, run_montecarlo

    weather = write_multiyear_weather(tmp_path / "multi.csv")
    settings = MonteCarloSettings(weather_file=str(weather), n_runs=2, years_per_run=2, seed=347, collect_yearly=True)
    result = run_montecarlo({**BASE, "tariff": TOU, "smart_charging": HOLD}, settings)
    assert result.provenance["smart_charging"]["overlap_policy"] == "hold_target"
    assert (result.yearly["Grid_AC_To_Battery_kWh"] > 0.0).all()

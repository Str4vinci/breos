"""App, Monte Carlo and projected optimization age a battery identically.

Each of the three multi-year loops runs one simulation span per project year.
Native rainflow cycling has to continue across those spans: the loops feed
each year's degradation state into the next with ``finalize_degradation``
off, and close the remaining half cycles only at the end of the horizon. A
loop that finalized every year, or dropped the rainflow state, would charge a
different number of cycles for the same design and inputs.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import breos.optimization as optimization_module
from breos.app_config import resolve_app_config
from breos.app_inputs import PreparedSimulationInputs
from breos.battery import align_simulation_inputs
from breos.economics import DEFAULT_DISCOUNT_RATE, DEFAULT_INFLATION_RATE
from breos.montecarlo import MonteCarloSettings, _simulate_trajectory, _Study
from breos.runners import app as app_runner
from tests.conftest import declare_instant_at_labels, lossless_pv_breakdown

# The rates resolve_optimization_config fills in; the private evaluator reads
# them from the resolved financials rather than defaulting them again.
_RATES = {
    "inflation_rate": DEFAULT_INFLATION_RATE,
    "sell_price_inflation": 0.0,
    "discount_rate": DEFAULT_DISCOUNT_RATE,
}

PROJECTION_YEARS = 3


def _year_inputs():
    """One hourly year whose evening discharge runs past midnight."""
    idx = pd.date_range("2025-01-01 00:00", periods=8760, freq="h", tz="UTC")
    hour = idx.hour.to_numpy()
    pv = np.where((hour >= 9) & (hour < 16), 2600.0, 0.0)
    load = np.where((hour >= 19) | (hour < 3), 700.0, 250.0)
    return (
        pd.Series(pv, index=idx),
        pd.DataFrame({"Load": load}, index=idx),
        pd.Series(20.0, index=idx),
    )


@pytest.mark.parametrize("eol_percentage", [0.70, 0.99], ids=["no-replacement", "replacement"])
def test_app_montecarlo_and_projected_optimization_age_the_battery_identically(monkeypatch, eol_percentage):
    pv, load, temperature = _year_inputs()
    resolved = resolve_app_config(
        {
            "location": "porto",
            "n_modules": 8,
            "annual_consumption_kwh": 4000,
            "battery_kwh": 5.0,
            "cost_preset": "residential_pt",
            "resolution": "h",
            "projection_years": PROJECTION_YEARS,
            "pv_degradation_rate": 0.005,
            "battery_eol_percentage": eol_percentage,
            "battery_replacement_min_remaining_years": 0,
        }
    )
    cfg = resolved.cfg
    inputs = PreparedSimulationInputs(
        weather=declare_instant_at_labels(pd.DataFrame(index=pv.index)),
        dc_system_base=pv,
        load_data=load,
        temperature_series=temperature,
        pv_breakdown=lossless_pv_breakdown(pv),
    )
    monkeypatch.setattr("breos.app_inputs.prepare_simulation_inputs", lambda cfg, resolved, deps: inputs)
    app = app_runner.run_app_simulation(resolved, deps=SimpleNamespace()).yearly_df

    # One trajectory with a single weather year and no load uncertainty draws the App's inputs exactly.
    settings = MonteCarloSettings(
        weather_file="unused.csv", load_uncertainty=0.0, execution_backend="python", collect_yearly=True
    )
    aligned = align_simulation_inputs(pv, load, temperature, freq="h")
    study = _Study(cfg, resolved, np.array([2025]), PROJECTION_YEARS, settings, {2025: aligned})
    montecarlo, trajectory = _simulate_trajectory(study, np.random.default_rng(0))

    battery = ("min_soc", "max_soc", "eol_percentage", "max_charge_power_w", "max_discharge_power_w")
    design = optimization_module._evaluate_projected_design_metrics(
        base_dc_power=pv,
        houseload=load,
        temperature_series=temperature,
        pv_params=resolved.pv_params,
        batt_spec={key: cfg[f"battery_{key}"] for key in battery}
        | {
            "calendar_model": cfg["calendar_model"],
            "power_limit_c_rate": cfg["battery_power_limit_c_rate"],
            "enable_resistance_fade": cfg["enable_resistance_fade"],
        },
        costs_cfg={},
        fin_cfg=_RATES,
        freq="h",
        years_projection=PROJECTION_YEARS,
        degradation_rate=cfg["pv_degradation_rate"],
        n_modules=cfg["n_modules"],
        battery_kwh=cfg["battery_kwh"],
        inverter_efficiency=cfg["inverter_efficiency"],
        inverter_ac_capacity_w=resolved.inverter_ac_capacity_w,
        return_tables=True,
    )
    for yearly in (trajectory, design["_yearly_summary_df"]):
        for column in ("Battery_SOH_%", "Replacements"):
            np.testing.assert_allclose(yearly[column], app[column], rtol=1e-12)
    final, total = app["Battery_SOH_%"].iloc[-1], app["Replacements"].sum()
    assert (total > 0) == (eol_percentage == 0.99)
    assert montecarlo["final_soh_pct"] == pytest.approx(final, rel=1e-12)
    assert design["Projected_Final_SOH_%"] == pytest.approx(final, rel=1e-12)
    assert montecarlo["total_replacements"] == design["Projected_Total_Replacements"] == total

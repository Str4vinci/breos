"""Discharge-only smart charging: discharge in chosen tariff periods, never grid-charge (#338).

``mode = "discharge_only"`` takes ``discharge_periods`` alone. It runs on
the same dispatch instructions as ``fixed_target``, so these tests pin the
result in App, its record and backend parity.
"""

import numpy as np
import pandas as pd
import pytest

from breos.app import App
from breos.dispatch_instructions import DispatchInstructions
from breos.montecarlo import MonteCarloSettings, run_montecarlo
from breos.runners.app import run_app_simulation

LISBON = "Europe/Lisbon"
BASE = {"location": "porto", "n_modules": 8, "annual_consumption_kwh": 4000, "battery_kwh": 5.0, "projection_years": 2}
TOU = {
    "schedule": "pt_mainland_2026_daily_bi",
    "currency": "EUR",
    "import_prices": {"peak": 0.28, "off_peak": 0.11},
    "export_prices": {"all": 0.05},
    "fixed_charge_per_day": 0.25,
}
TRI = {
    "schedule": "pt_mainland_2026_daily_tri",
    "currency": "EUR",
    "import_prices": {"off_peak": 0.10, "mid_peak": 0.18, "peak": 0.30},
    "export_prices": {"all": 0.05},
}
PEAK_ONLY = {"mode": "discharge_only", "discharge_periods": ["peak"]}


def _config(smart_charging=PEAK_ONLY, **extra):
    config = {**BASE, "tariff": TOU, **extra}
    if smart_charging is not None:
        config["smart_charging"] = smart_charging
    return config


def _artifacts(config):
    app = App(config)
    return app, run_app_simulation(app._resolved, app._runtime_dependencies())


# --- App --------------------------------------------------------------------


@pytest.mark.usefixtures("_patch_weather")
@pytest.mark.parametrize(("resolution", "tariff"), [("h", TOU), ("15min", TRI)])
def test_app_discharges_only_in_the_listed_periods(resolution, tariff):
    config = _config(resolution=resolution, tariff=tariff, execution_backend="python")
    app, artifacts = _artifacts(config)
    frame = artifacts.first_year_results_df
    local = pd.DatetimeIndex(frame["Datetime"]).tz_convert(LISBON)
    labels = np.asarray(app._resolved.tariff.resolve(pd.DatetimeIndex(frame["Datetime"]), LISBON).period_labels)
    peak = labels == "peak"
    assert len(local) == len(labels)

    assert (frame["Grid_AC_To_Battery"] == 0.0).all()
    assert (frame["Grid_DC_To_Battery"] == 0.0).all()
    assert (frame["Battery_Discharge_DC"][~peak] == 0.0).all()
    assert frame["Battery_Discharge_DC"][peak].sum() > 0.0
    # PV still charges the battery, including outside the discharge periods
    # where they have daylight (the tri-hourly mid_peak).
    assert frame["PV_DC_To_Battery"].sum() > 0.0
    if tariff is TRI:
        assert frame["PV_DC_To_Battery"][~peak].sum() > 0.0
    # Stored energy never has a grid origin.
    assert (frame["Battery_Grid_Origin_Energy_End"] == 0.0).all()

    assert isinstance(artifacts.instructions, DispatchInstructions)
    assert artifacts.instructions.instruction_hash() == artifacts.smart_charging["instruction_hash"]

    app.simulate()
    result = app.result()
    record = result["provenance"]["smart_charging"]
    assert record["mode"] == "discharge_only"
    assert record["discharge_periods"] == ["peak"]
    assert record["charge_periods"] == [] and record["grid_charge_efficiency"] is None
    assert record["schedule_hash"] == result["provenance"]["tariff"]["schedule_hash"]
    assert result["provenance"]["resolved_config"]["smart_charging"] == PEAK_ONLY
    block = result["smart_charging"]
    assert block["mode"] == "discharge_only"
    assert all(row["grid_charge_ac_kwh"] == 0.0 for row in block["yearly"])
    assert all(row["battery_ac_to_load_kwh"]["grid_origin"] == 0.0 for row in block["yearly"])
    assert result["grid_charge_cost_year1_prices"] == 0.0


@pytest.mark.usefixtures("_patch_weather")
@pytest.mark.parametrize(("resolution", "tariff"), [("h", TOU), ("15min", TRI)])
def test_python_and_numba_give_the_same_discharge_only_ledger(resolution, tariff):
    pytest.importorskip("numba")
    runs = {}
    for backend in ("python", "numba"):
        _app, artifacts = _artifacts(_config(resolution=resolution, tariff=tariff, execution_backend=backend))
        runs[backend] = artifacts
    pd.testing.assert_frame_equal(
        runs["python"].first_year_results_df, runs["numba"].first_year_results_df, check_exact=True
    )
    columns = [column for column in runs["python"].yearly_df.columns if column != "JIT_Cache_State"]
    pd.testing.assert_frame_equal(runs["python"].yearly_df[columns], runs["numba"].yearly_df[columns], check_exact=True)


def test_monte_carlo_discharges_only_in_the_listed_periods(tmp_path, write_multiyear_weather):
    weather = write_multiyear_weather(tmp_path / "multi.csv")
    settings = MonteCarloSettings(weather_file=str(weather), n_runs=2, years_per_run=2, seed=3, collect_yearly=True)
    every_period = {**PEAK_ONLY, "discharge_periods": ["off_peak", "peak"]}
    free, peak, every = (
        run_montecarlo(_config(policy, tariff=TOU), settings) for policy in (None, PEAK_ONLY, every_period)
    )
    assert (peak.yearly["Import_kWh"] > free.yearly["Import_kWh"]).all()
    pd.testing.assert_frame_equal(every.runs, free.runs, check_exact=True)

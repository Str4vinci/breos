"""The peak power of the first year in an App result."""

import numpy as np
import pandas as pd
import pytest

from breos.app_results import peak_power_fields
from tests.offline_app import simulate_offline

BASE = {
    "location": "porto",
    "n_modules": 10,
    "battery_kwh": 5,
    "annual_consumption_kwh": 4000,
    "projection_years": 1,
    "cost_preset": "residential_pt",
}


def _steps(**columns):
    steps = {"Houseload": 500.0, "Import_From_Grid": 0.0, "PV_AC_Export": 0.0, "Site_PV_DC_Curtailed": 0.0, **columns}
    return pd.DataFrame({"Datetime": pd.date_range("2025-01-01", periods=4, freq="15min", tz="Europe/Lisbon"), **steps})


def test_peaks_are_net_at_the_meter():
    steps = _steps(
        Houseload=[1000.0, 2000.0, 500.0, 500.0],
        Import_From_Grid=[1000.0, 2000.0, 0.0, 300.0],
        PV_AC_Export=[0.0, 0.0, 1500.0, 0.0],
        # The battery exports while the house imports: the meter sees 500 W.
        Battery_AC_Export=[0.0, 1500.0, 0.0, 0.0],
        Site_PV_DC_Curtailed=[0.0, 0.0, 10.0, 0.0],
    )
    assert peak_power_fields(steps, "15min", "Europe/Paris", site_import_limit_w=1000.0, site_limited=True) == {
        "load_peak_kw": 2.0,
        "load_factor": 0.5,
        "grid_import_peak_kw": 1.0,
        "grid_import_peak_time": "2025-01-01T01:00:00+01:00",
        # 1000, 500, 0 and 300 W of import, over the 1000 W peak.
        "grid_import_load_factor": 0.45,
        "grid_export_peak_kw": 1.5,
        "grid_export_peak_time": "2025-01-01T01:30:00+01:00",
        "grid_ramp_peak_kw": 2.0,
        "hours_at_import_limit": 0.25,
        "hours_export_curtailed": 0.25,
    }


def test_rounding_residue_neither_moves_nor_makes_a_peak():
    fields = peak_power_fields(_steps(Import_From_Grid=[0.0, 1350.0, 1e-12, 1350.0 + 1e-11]), "15min", "Europe/Lisbon")
    assert fields["grid_import_peak_time"] == "2025-01-01T00:15:00+00:00"
    fields = peak_power_fields(_steps(PV_AC_Export=[0.0, 1e-12, 0.0, 0.0]), "15min", "Europe/Lisbon")
    assert (fields["grid_export_peak_kw"], fields["grid_export_peak_time"]) == (0.0, None)


def test_a_house_without_load_or_grid_flow_has_no_peak():
    fields = peak_power_fields(_steps(Houseload=0.0), "15min", "Europe/Lisbon")
    assert (fields["load_peak_kw"], fields["load_factor"]) == (0.0, None)
    assert (fields["grid_import_peak_kw"], fields["grid_import_peak_time"]) == (0.0, None)
    assert fields["grid_import_load_factor"] is None


def test_an_app_run_reports_its_peaks_and_the_hours_at_its_limits():
    app = simulate_offline({**BASE, "export": {"site_import_limit_kva": 0.9, "site_export_limit_kva": 2.0}})
    result, steps = app.result(), app.timeseries()
    assert result["load_peak_kw"] == pytest.approx(steps["Houseload"].max() / 1000, abs=5e-4)
    assert (result["grid_import_peak_kw"], result["grid_export_peak_kw"]) == (0.9, 2.0)
    assert result["hours_at_import_limit"] == np.isclose(steps["Import_From_Grid"], 900.0).sum() > 0
    assert result["hours_export_curtailed"] == (steps["Site_PV_DC_Curtailed"] > 0).sum() > 0
    assert "hours_at_import_limit" not in simulate_offline(BASE).result()

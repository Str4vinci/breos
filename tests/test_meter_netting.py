"""Meter netting keeps gross dispatch and prices each billed share."""

import numpy as np
import pandas as pd
import pytest

from breos.projection import price_tariff_year_rows_by_step
from breos.tariffs import ExportSpec
from tests.test_vehicle_v2g_config import _tri_steps


def test_tariff_nets_each_step_and_apportions_billed_export():
    tariff = _tri_steps()
    n = len(tariff.index)
    net_export_step = 0
    net_import_step = 1
    flow_names = (
        "Import_From_Grid",
        "PV_AC_Export",
        "Battery_AC_Export",
        "Vehicle_AC_Export",
        "Houseload",
        "Grid_AC_To_Battery",
        "Netted_At_Meter",
    )
    flows = {name: np.zeros(n) for name in flow_names}
    for name, value in {
        "Import_From_Grid": 100.0,
        "PV_AC_Export": 500.0,
        "Battery_AC_Export": 200.0,
        "Vehicle_AC_Export": 300.0,
        "Netted_At_Meter": 100.0,
    }.items():
        flows[name][net_export_step] = value
    for name, value in {"Import_From_Grid": 500.0, "PV_AC_Export": 300.0, "Netted_At_Meter": 300.0}.items():
        flows[name][net_import_step] = value
    years = pd.DataFrame({"Year": [1], "Simulated_Hours": [n]})
    result = price_tariff_year_rows_by_step(years, [flows], tariff, "h", export=ExportSpec({"all": 0.22})).iloc[0]
    assert result["Import_Cost"] == pytest.approx(0.2 * tariff.import_price_per_kwh[net_import_step])
    assert result["PV_Export_Revenue"] == pytest.approx(0.45 * tariff.export_price_per_kwh[net_export_step])
    assert result["Battery_Export_Revenue"] == pytest.approx(0.18 * 0.22)
    assert result["Vehicle_Export_Revenue"] == pytest.approx(0.27 * 0.22)
    assert result["Export_Revenue"] == pytest.approx(
        result["PV_Export_Revenue"] + result["Battery_Export_Revenue"] + result["Vehicle_Export_Revenue"]
    )
    assert flows["PV_AC_Export"].sum() == 800.0
    assert flows["Import_From_Grid"].sum() == 600.0

"""V2G revenue and investment through the App facade."""

import numpy as np
import pytest

from tests.offline_app import simulate_offline
from tests.test_vehicle_v2g_config import V2G, config


def test_vehicle_export_is_priced_separately_and_revalued_over_every_year():
    app = simulate_offline(config(projection_years=2, emissions_country="PT", export_emissions_factor_gco2_kwh=200.0))
    result = app.result()
    study = result["vehicle"]["households"]["R2"]
    for row in study["yearly"]:
        assert row["export_kwh"] > 0.0
        assert row["vehicle_export_revenue_year1_prices"] == pytest.approx(row["export_kwh"] * 0.22)
        assert row["grid_export_kwh"] > row["export_kwh"]
        assert row["export_kwh"] == pytest.approx(
            row["pv_origin_export_kwh"]
            + row["grid_origin_export_kwh"]
            + row["away_origin_export_kwh"]
            + row["unattributed_export_kwh"]
        )
    year = study["yearly"][0]
    frame = app.timeseries()
    assert year["export_kwh"] == pytest.approx(float(frame["Vehicle_AC_Export"].sum()) * 0.25 / 1000)
    assert result["grid_export_kwh"] == round(year["grid_export_kwh"], 2)
    assert result["vehicle_export_kwh"] == round(year["export_kwh"], 2)
    assert result["grid_export_revenue_year1_prices"] == round(year["export_revenue_year1_prices"], 2)
    assert result["yearly"][0]["vehicle_export_kwh"] == result["vehicle_export_kwh"]
    assert sum(month["vehicle_export_kwh"] for month in result["monthly"]) == pytest.approx(
        year["export_kwh"], abs=0.06
    )
    assert result["co2_avoided_export_year1_kg"] == round(
        year["grid_export_kwh"] * 0.2,
        2,
    )
    for key in ("R0", "R1"):
        assert "export_kwh" not in result["vehicle"]["households"][key]["totals"]

    revalued = app.revalue({"export": {"prices": {"peak": 0.33}}, "vehicle": {"v2g_cost": 100}})
    assert revalued["provenance"]["revaluation"]["method"] == "repriced"
    assert revalued["grid_export_kwh"] == result["grid_export_kwh"]
    assert revalued["total_investment"] == pytest.approx(result["total_investment"] - 300)
    revalued_study = revalued["vehicle"]["households"]["R2"]
    assert revalued_study["vehicle_export_revenue_npv"] == pytest.approx(study["vehicle_export_revenue_npv"] * 1.5)
    assert revalued["vehicle"]["vehicle_benefit"]["charger_premium"] == 100
    assert result["vehicle"]["vehicle_benefit"]["charger_premium"] == 400
    np.testing.assert_array_equal(app.timeseries()["Vehicle_AC_Export"], frame["Vehicle_AC_Export"])


def test_reference_without_bidirectional_charger_counts_both_vehicle_premiums():
    app = simulate_offline(config({**V2G, "reference_mode": "v1g"}, projection_years=1))
    assert app.result()["vehicle"]["vehicle_benefit"]["charger_premium"] == V2G["charger_cost"] + V2G["v2g_cost"]

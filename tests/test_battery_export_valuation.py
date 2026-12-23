"""The stationary export schedule and revenue through App and both couplings."""

import pytest

from breos import plotting
from tests.offline_app import simulate_offline
from tests.test_battery_export_config import TARGET, config
from tests.test_vehicle_v2g_config import V2G


@pytest.mark.parametrize("coupling", ["ac", "dc"])
def test_stationary_export_is_priced_and_revalued(coupling):
    controls = TARGET.copy()
    extra = {}
    if coupling == "ac":
        controls.pop("grid_charge_efficiency")
        extra = {
            "battery_inverter_ac_rating_kw": 2.5,
            "battery_inverter_efficiency": 0.94,
            "costs": {"battery_inverter_cost_per_kw": 120.0},
        }
    app = simulate_offline(config(controls, battery_coupling=coupling, projection_years=2, **extra))
    result = app.result()
    power = app.timeseries()["Battery_AC_Export"]
    year = app._artifacts.yearly_df.iloc[0]
    assert power.sum() > 0.0
    assert year["Battery_Export_kWh"] == pytest.approx(power.sum() * 0.25 / 1000)
    assert year["Battery_Export_Revenue"] == pytest.approx(year["Battery_Export_kWh"] * 0.22)
    assert result["grid_export_kwh"] == round(float(year["PV_Export_kWh"] + year["Battery_Export_kWh"]), 2)
    assert result["battery_export_kwh"] == round(float(year["Battery_Export_kWh"]), 2)
    assert result["battery_export_revenue_year1_prices"] == round(float(year["Battery_Export_Revenue"]), 2)
    revalued = app.revalue({"export": {"prices": {"peak": 0.33}}})
    assert revalued["provenance"]["revaluation"]["method"] == "repriced"
    assert revalued["battery_export_kwh"] == result["battery_export_kwh"]
    assert revalued["battery_export_revenue_year1_prices"] == round(float(year["Battery_Export_Revenue"]) * 1.5, 2)


@pytest.fixture(scope="module")
def two_stores():
    """A battery and a V2G vehicle that both export PV-origin energy. Tests only read it."""
    controls = {**TARGET, "charge_periods": ["mid_peak"]}
    return simulate_offline(config(controls, vehicle=V2G, projection_years=1))


def test_two_stores_report_total_export_and_value_each_source_once(two_stores):
    row = two_stores._artifacts.yearly_df.iloc[0]
    assert row["Battery_Export_kWh"] > 0.0
    assert row["Vehicle_Export_kWh"] > 0.0
    assert row["PV_Export_kWh"] > 0.0
    assert row["Export_kWh"] == pytest.approx(
        row["PV_Export_kWh"] + row["Vehicle_Export_kWh"] + row["Battery_Export_kWh"]
    )
    assert row["Export_Revenue"] == pytest.approx(
        row["PV_Export_Revenue"] + row["Vehicle_Export_Revenue"] + row["Battery_Export_Revenue"]
    )


def test_pv_exported_through_both_stores_reaches_the_waterfall(two_stores):
    """Every usable PV kWh lands in one end use (#563)."""
    waterfall = two_stores.result()["pv_loss_waterfall"]
    ac = waterfall["energy_balance"]["ac_delivery"]
    assert ac["pv_origin_battery_export_kwh"] > 0.0
    assert ac["pv_origin_vehicle_export_kwh"] > 0.0
    assert waterfall["energy_balance"]["pv_dc"]["residual_kwh"] == pytest.approx(0.0, abs=0.01)
    total = sum(value for *_, value in plotting._flow_end_uses(ac))
    expected = ac["usable_system_production_kwh"] + plotting._flow_vehicle_charging(ac)
    assert total == pytest.approx(expected, abs=0.05)
    # The last row is the total that the figure shows.
    assert plotting._flow_rows(waterfall, waterfall["stages"])[-1][2] == pytest.approx(total, abs=0.05)

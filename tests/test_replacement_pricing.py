"""The economics prices battery replacements; the physics only reports them (ADR 0003 E4, #183)."""

import numpy as np
import pandas as pd
import pytest

from breos import App
from breos.battery import (
    BatteryConfig,
    simulate_energy_balance,
)
from breos.economics import (
    price_year_rows,
    replacement_event_cost,
)
from tests.offline_app import offline_weather
from tools.generate_app_golden import SCENARIOS


@pytest.mark.parametrize("configured", [-1.0, float("nan"), True, "cheap"])
def test_a_bad_replacement_price_is_refused(configured):
    with pytest.raises(ValueError, match="battery.replacement_cost must be a non-negative number"):
        replacement_event_cost(6.5, 420.0, configured)


def test_replacement_counts_must_be_whole():
    costs = {
        "electricity_cost": 0.2,
        "electricity_sold_cost": 0.05,
        "daily_power_cost": 0.0,
        "replacement_cost_each": 9.0,
    }
    rows = pd.DataFrame({"Year": [1, 2], "Import_kWh": 0.0, "Export_kWh": 0.0, "Load_kWh": 0.0})
    # A missing count, as a CSV round trip leaves it, is no replacement.
    assert price_year_rows(rows.assign(Replacements=[np.nan, 1.0]), costs)["Replacement_Cost"].tolist() == [0.0, 9.0]
    with pytest.raises(ValueError, match="whole non-negative count"):
        price_year_rows(rows.assign(Replacements=[0.0, 1.7]), costs)


def test_replacements_without_a_price_are_refused():
    rows = pd.DataFrame({"Year": [1], "Replacements": [1], "Import_kWh": [0.0], "Export_kWh": [0.0], "Load_kWh": [0.0]})
    costs = {"electricity_cost": 0.2, "electricity_sold_cost": 0.05, "daily_power_cost": 0.0}
    with pytest.raises(ValueError, match="replacement_cost_each"):
        price_year_rows(rows, costs)
    # Without a replacement there is nothing to price.
    assert price_year_rows(rows.assign(Replacements=0), costs)["Replacement_Cost"].tolist() == [0.0]


def test_stored_replacement_money_is_kept():
    # Ledger schema < 3.0 stored the money per year; the rows keep it rather
    # than re-pricing, and need no replacement_cost_each.
    costs = {
        "total_initial_cost": 1000.0,
        "electricity_cost": 0.2,
        "electricity_sold_cost": 0.05,
        "daily_power_cost": 0.0,
        "annual_operation_cost": 0.0,
    }
    rows = pd.DataFrame(
        {"Year": [1], "Replacements": [1], "Replacement_Cost": [640.0], "Import_kWh": [0.0], "Export_kWh": [0.0]}
    )
    assert price_year_rows(rows.assign(Load_kWh=0.0), costs)["Replacement_Cost"].tolist() == [640.0]


def test_the_physics_reports_the_swapped_capacity():
    index = pd.date_range("2025-01-01", periods=24 * 20, freq="h", tz="UTC")
    pv = pd.Series(np.where((index.hour >= 10) & (index.hour < 15), 4000.0, 0.0), index=index)
    load = pd.DataFrame({"Load": np.where(index.hour >= 18, 2000.0, 200.0)}, index=index)
    config = BatteryConfig(nominal_energy_wh=4000.0, eol_percentage=0.9999, initial_soh=99.995)
    results, _total_pv, summary, n_replacements, _degradation = simulate_energy_balance(
        pv_dc=pv, houseload=load, battery_config=config, freq="h", temperature_series=pd.Series(35.0, index=index)
    )
    assert n_replacements > 0
    swapped = results["Battery_Replaced_Capacity_Wh"]
    assert swapped[results["Battery_Replaced"]].eq(4000.0).all()
    assert swapped[~results["Battery_Replaced"]].eq(0.0).all()
    assert summary["Replaced_Capacity_kWh"].iloc[0] == 4.0 * n_replacements


@pytest.fixture(scope="module")
def priced_runs():
    config = SCENARIOS["native_h_replacement"]
    runs = {}
    with offline_weather():
        for storage_cost in (500.0, 250.0):
            app = App({**config, "costs": {**config.get("costs", {}), "storage_cost_per_kwh": storage_cost}})
            app.simulate()
            runs[storage_cost] = app.result()
    return runs


def test_a_storage_price_moves_only_the_money(priced_runs):
    full, half = priced_runs[500.0], priced_runs[250.0]
    # The same simulation: a price does not reach the physics.
    assert full["yearly"] == half["yearly"]
    assert full["battery_replacements"] == half["battery_replacements"] > 0
    assert half["battery_replacement_cost_t0_prices"] == full["battery_replacement_cost_t0_prices"] / 2
    assert [row["cost_replacement"] for row in half["financial"][1:]] == pytest.approx(
        [row["cost_replacement"] / 2 for row in full["financial"][1:]], abs=0.01
    )

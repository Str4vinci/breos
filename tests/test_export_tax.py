"""``[export_tax]``: a yearly tax on the income from export (ADR 0003 E19)."""

import numpy as np
import pytest

from breos import App
from breos.app import _check_currency_change
from breos.app_config import resolve_app_config
from breos.economics import ExportTax
from breos.montecarlo import MonteCarloSettings, run_montecarlo
from tests.offline_app import BASE, TOU, revalue_offline, simulate_offline

TAX = {"rate": 0.25, "free_income": 20.0}


def _taxes(app):
    return app._artifacts.cost_projection["Cost_Export_Tax"].to_numpy()


def test_only_income_above_the_limit_is_taxed():
    income = np.array([-50.0, 0.0, 400.0, 500.0])
    np.testing.assert_allclose(ExportTax(0.2, 400.0).of(income), [0.0, 0.0, 0.0, 20.0])
    np.testing.assert_allclose(ExportTax(0.2).of(income), [0.0, 0.0, 80.0, 100.0])


@pytest.fixture(scope="module")
def plain():
    return simulate_offline(BASE)


def test_the_tax_is_a_cost_of_each_year(plain):
    rising = {"sell_price_inflation": 0.3}
    untaxed = simulate_offline({**BASE, **rising})
    income = untaxed._artifacts.cost_projection["Revenue_Export"].to_numpy()
    # The income passes the limit in the second year only because the price rises.
    limit = float(income[:2].mean())
    taxed = simulate_offline({**BASE, **rising, "export_tax": {"rate": 0.25, "free_income": limit}})
    expected = 0.25 * np.maximum(income - limit, 0.0)
    assert expected[0] == 0.0 < expected[1]
    np.testing.assert_allclose(_taxes(taxed), expected)
    before, after = untaxed._artifacts.cost_projection, taxed._artifacts.cost_projection
    np.testing.assert_allclose(after["Cost_System_Annual"] - before["Cost_System_Annual"], expected)
    discount = 1 + untaxed.result()["provenance"]["resolved_config"]["discount_rate"]
    assert before["Savings_Cumulative_NPV"].iloc[-1] - after["Savings_Cumulative_NPV"].iloc[-1] == pytest.approx(
        float(np.sum(expected / discount ** np.arange(1, 4)))
    )
    assert taxed.result()["lcoe_per_kwh"] == untaxed.result()["lcoe_per_kwh"]
    assert [year["export_tax"] for year in taxed.result()["financial"][1:]] == np.round(expected, 2).tolist()
    assert "export_tax" not in plain.result()["financial"][1]
    assert "export_tax" not in plain.result()["provenance"]["economics"]
    assert "export_tax" not in plain.result()["provenance"]["resolved_config"]


def test_revalue_gives_the_result_of_a_new_run(plain):
    taxed = simulate_offline({**BASE, "export_tax": TAX}).result()
    revalued = revalue_offline(plain, {"export_tax": TAX})
    assert revalued["provenance"]["revaluation"] == {"method": "repriced", "changed_keys": ["export_tax"]}
    assert taxed["npv_savings"] < plain.result()["npv_savings"]
    for key in ("npv_savings", "financial", "irr"):
        assert revalued[key] == taxed[key]
    assert taxed["provenance"]["economics"]["export_tax"] == TAX
    removed = revalue_offline(simulate_offline({**BASE, "export_tax": TAX}), {"export_tax": None})
    assert removed["npv_savings"] == plain.result()["npv_savings"]


def test_the_cheapest_tariff_is_the_cheapest_after_tax():
    # The offer that pays more for export also asks more for import.
    offers = [
        {"name": "low export", **TOU},
        {**TOU, "name": "high export", "export_prices": {"all": 0.15}, "fixed_charge_per_day": 0.0},
    ]
    config = {**BASE, "tariff_option": offers}
    alone = simulate_offline({**BASE, "tariff": {key: value for key, value in offers[1].items() if key != "name"}})
    income = float(alone._artifacts.cost_projection["Revenue_Export"].iloc[0])
    # The fixed charge makes the second offer cheaper by 5 EUR before tax.
    offers[1]["fixed_charge_per_day"] = TOU["fixed_charge_per_day"] + (income * 2 / 3 - 5.0) / 365
    assert simulate_offline(config).result()["tariff_by_year"][0] == "high export"
    taxed = simulate_offline({**config, "export_tax": {"rate": 0.3}}).result()
    assert taxed["tariff_by_year"][0] == "low export"


def test_monte_carlo_taxes_each_runs_own_income(tmp_path, write_multiyear_weather):
    weather = tmp_path / "weather.csv"
    write_multiyear_weather(weather)
    base = {"location": "porto", "n_modules": 12, "annual_consumption_kwh": 3000, "cost_preset": "residential_pt"}
    settings = {"weather_file": str(weather), "n_runs": 4, "years_per_run": 4, "seed": 2}
    settings["export_price_uncertainty"] = 0.3
    config = {**base, "export_tax": {"rate": 0.25, "free_income": 180.0}}
    fast = run_montecarlo(config, MonteCarloSettings(**settings))
    frames = run_montecarlo(config, MonteCarloSettings(**settings, collect_yearly=True))
    assert fast.runs.equals(frames.runs)
    income = frames.yearly["Revenue_Export"]
    assert 0 < (income > 180.0).sum() < len(income)
    np.testing.assert_allclose(frames.yearly["Cost_Export_Tax"], 0.25 * np.maximum(income - 180.0, 0.0))
    assert fast.provenance["economics"]["export_tax"] == config["export_tax"]


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ({"free_income": 400.0}, "rate"),
        ({"rate": 0.0}, "rate"),
        ({"rate": 20}, "rate"),
        ({"rate": 0.2, "free_income": -1.0}, "free_income"),
        ({"rate": 0.2, "free_income": float("inf")}, "free_income"),
        ({"rate": 0.2, "limit": 400}, "limit"),
    ],
)
def test_bad_values_are_refused(table, message):
    with pytest.raises(ValueError, match=message):
        App({**BASE, "export_tax": table})


def test_what_does_not_know_the_tax_refuses_it():
    with pytest.raises(ValueError, match=r"'export_tax' is not supported with \[period\]"):
        App({**BASE, "export_tax": TAX, "period": {"start": "2025-03-01", "end": "2025-04-01"}})
    old = resolve_app_config({**BASE, "cost_preset": "residential_pt", "export_tax": TAX})
    with pytest.raises(ValueError, match="export_tax.free_income"):
        _check_currency_change(
            old, "GBP", {"costs": None, "battery_replacement_cost": None, "export_tax": {"rate": 0.3}}
        )

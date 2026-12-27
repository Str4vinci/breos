"""``[[support]]`` and ``[loan]`` in App, its revaluation and sweeps."""

import pytest

from breos import App
from breos.app_config import resolve_app_config
from breos.app_results import FINANCED_FIELDS
from breos.financing import Loan, Support, financed_projection
from tests.offline_app import revalue_offline, simulate_offline
from tests.test_terminal_replacement import _mc_config

BASE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 4000,
    "battery_kwh": 5,
    "start_date": "2025-01-01",
    "projection_years": 12,
    "cost_preset": "residential_pt",
    "resolution": "h",
}
FINANCED = {
    "support": [{"share": 0.3, "cap": 1500.0, "paid_in_years": [2]}, {"amount": 200}],
    "loan": {"share": 0.5, "rate": 0.0432, "years": 10},
}


@pytest.fixture(scope="module")
def plain():
    return simulate_offline(BASE)


@pytest.fixture(scope="module")
def financed():
    return simulate_offline({**BASE, **FINANCED})


def _without_new_fields(result):
    result = {key: value for key, value in result.items() if key not in (*FINANCED_FIELDS, "provenance")}
    return result


def test_support_and_a_loan_change_no_other_value(plain, financed):
    old, new = plain.result(), financed.result()
    assert set(new) - set(old) == set(FINANCED_FIELDS)
    assert _without_new_fields(new) == _without_new_fields(old)


def test_the_result_holds_the_owners_money(financed):
    result = financed.result()
    owner = financed_projection(
        financed._artifacts.cost_projection,
        [Support(share=0.3, cap=1500.0, paid_in_years=(2,)), Support(amount=200.0)],
        Loan(share=0.5, rate=0.0432, years=10),
    )
    investment = result["total_investment"]
    assert result["own_money"] == pytest.approx(investment / 2 - 200.0, abs=0.01)
    assert result["support_total"] == pytest.approx(min(0.3 * investment, 1500.0) + 200.0, abs=0.01)
    assert result["financed_npv"] == round(owner.npv, 2) != result["npv_savings"]
    assert result["loan_payment_per_year"] == round(owner.loan_payment_per_year, 2)
    assert result["financed_payback_year"] == owner.payback_year
    assert result["financed_irr"] == pytest.approx(owner.irr, abs=1e-5)


def test_the_smallest_grant_brings_the_npv_to_zero(plain):
    result = plain.result()
    assert result["npv_savings"] < 0
    assert result["minimum_grant"] == pytest.approx(-result["npv_savings"], abs=0.011)
    assert result["minimum_grant_share"] == pytest.approx(
        result["minimum_grant"] / result["total_investment"], abs=1e-4
    )
    # At its own yearly return as the discount rate, the system is worth nothing.
    at_irr = revalue_offline(plain, {"discount_rate": result["irr"]})
    assert at_irr["npv_savings"] == pytest.approx(0.0, abs=1.0)
    granted = revalue_offline(plain, {"support": [{"amount": result["minimum_grant"]}]})
    assert 0.0 <= granted["financed_npv"] <= 0.01
    assert granted["financed_payback_year"] == BASE["projection_years"]


FREE = {
    "electricity_cost": 0.0,
    "electricity_sold_cost": 0.0,
    "maintenance_cost_per_panel": 0.0,
    "maintenance_cost": 0.0,
    "operation_cost": 0.0,
    "daily_power_cost": 0.0,
}


def test_a_system_that_saves_nothing_needs_a_grant_for_all_of_it(plain):
    nothing = revalue_offline(plain, {"costs": FREE, "battery_replacement_cost": 0.0})
    assert nothing["irr"] is None
    assert nothing["minimum_grant_share"] == 1.0
    granted = revalue_offline(
        plain,
        {"costs": FREE, "battery_replacement_cost": 0.0, "support": [{"amount": nothing["minimum_grant"]}]},
    )
    assert (granted["own_money"], granted["financed_npv"], granted["financed_irr"]) == (0.0, 0.0, None)
    # One cent of yearly cost, and no grant is enough.
    dear = revalue_offline(plain, {"costs": {**FREE, "operation_cost": 0.01}, "battery_replacement_cost": 0.0})
    assert dear["minimum_grant_share"] > 1.0
    with pytest.raises(ValueError, match="more than the investment"):
        revalue_offline(plain, {"support": [{"amount": dear["minimum_grant"] + 0.01}]})


def test_revalue_adds_changes_and_removes_them(plain, financed):
    added = revalue_offline(plain, FINANCED)
    assert added["provenance"]["revaluation"] == {"method": "repriced", "changed_keys": ["loan", "support"]}
    expected = financed.result()
    assert {key: added[key] for key in expected if key != "provenance"} == {
        key: value for key, value in expected.items() if key != "provenance"
    }
    cheaper = revalue_offline(financed, {"loan": {"rate": 0.0}})
    assert cheaper["loan_payment_per_year"] == pytest.approx(expected["total_investment"] / 20, abs=0.01)
    removed = revalue_offline(financed, {"support": None, "loan": None})
    assert not set(FINANCED_FIELDS) & set(removed)


def test_a_change_of_currency_restates_the_amounts(financed):
    from breos.app import _check_currency_change

    with pytest.raises(ValueError, match="support"):
        _check_currency_change(financed._resolved, "GBP", {"costs": None})
    _check_currency_change(financed._resolved, "GBP", {"costs": None, "support": None})
    fixed = resolve_app_config({**BASE, "loan": {"amount": 500, "rate": 0.05, "years": 3}})
    with pytest.raises(ValueError, match="loan.amount"):
        _check_currency_change(fixed, "GBP", {"costs": None, "loan": {"rate": 0.04}})


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        ({"support": {"share": 0.3}}, r"write \[\[support\]\]"),
        ({"support": [{"share": 0.3}, {"share": 0.3, "amount": 100}]}, "either share or amount"),
        ({"support": [{"share": 0.3, "year": 1}]}, r"support\[0\]"),
        ({"support": [{"share": 0.3, "paid_in_years": [13]}]}, "after the project of 12 years"),
        ({"support": [{"amount": 1e6}]}, "more than the investment"),
        ({"loan": {"share": 0.5, "years": 10}}, "rate"),
        ({"loan": {"share": 1.0, "rate": 0.05, "years": 10}, "support": [{"share": 0.3}]}, "together more than"),
    ],
)
def test_a_wrong_table_is_refused_before_the_simulation(tables, message):
    with pytest.raises((TypeError, ValueError), match=message):
        App({**BASE, **tables})


def test_a_period_has_no_lifetime_money():
    config = {key: value for key, value in BASE.items() if key != "projection_years"}
    result = simulate_offline({**config, **FINANCED, "period": {"start": "2025-06-01", "end": "2025-06-02"}}).result()
    assert all(result[key] is None for key in ("irr", "minimum_grant", "minimum_grant_share", *FINANCED_FIELDS))
    assert set(FINANCED_FIELDS) < set(result["period"]["skipped_fields"])
    with pytest.raises(ValueError, match="more than the investment"):
        App({**config, "period": {"start": "2025-06-01", "end": "2025-06-02"}, "support": [{"amount": 1e9}]})


def test_monte_carlo_refuses_them():
    from breos.montecarlo import MonteCarloSettings, build_year_cache, run_montecarlo

    for study in (run_montecarlo, build_year_cache):
        with pytest.raises(ValueError, match="'support' and 'loan' are not supported with Monte Carlo"):
            study(_mc_config(**FINANCED), MonteCarloSettings(weather_file="unused.csv"))

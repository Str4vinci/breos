"""Support, loans and the yearly return, from a cost projection."""

import numpy as np
import pandas as pd
import pytest

from breos.economics import cost_analysis_projection
from breos.financing import Loan, Support, financed_projection, internal_rate_of_return

INVESTMENT = 1000.0


def _projection(years=10, discount_rate=0.03, replaced_in=None):
    """A system of 1000 that saves 200 a year at constant prices, with a battery of 300 replaced within a year."""
    rows = pd.DataFrame(
        {
            "Year": range(1, years + 1),
            "PV_Production_kWh": 1000.0,
            "PV_Degradation_Factor": 1.0,
            "Load_kWh": 1000.0,
            "Import_kWh": 0.0,
            "Export_kWh": 0.0,
            "Replacements": [int(year == replaced_in) for year in range(1, years + 1)],
            "Replacement_Year_Fraction": [0.25 if year == replaced_in else np.nan for year in range(1, years + 1)],
        }
    )
    costs = {
        "electricity_cost": 0.2,
        "electricity_sold_cost": 0.0,
        "daily_power_cost": 0.0,
        "annual_operation_cost": 0.0,
        "replacement_cost_each": 300.0,
        "total_initial_cost": INVESTMENT,
    }
    return cost_analysis_projection(rows, costs, years, inflation_rate=0.0, discount_rate=discount_rate)


def test_without_support_or_loan_the_money_is_that_of_the_projection():
    projection = _projection(replaced_in=6)

    result = financed_projection(projection)

    assert result.npv == projection["Savings_Cumulative_NPV"].iloc[-1]
    assert result.payback_year == projection.attrs["payback_year"]
    assert result.yearly["Cash_After"].tolist() == [-1000.0, *[200.0] * 5, -100.0, *[200.0] * 4]
    assert (result.own_money, result.support_total, result.loan_payment_per_year) == (1000.0, 0.0, 0.0)
    assert result.lowest_cash_balance == -1000.0
    assert result.currency == "EUR"


@pytest.mark.parametrize("replaced_in", [None, 6])
def test_the_return_is_the_discount_rate_at_which_the_npv_is_zero(replaced_in):
    irr = financed_projection(_projection(replaced_in=replaced_in)).irr

    at_the_return = _projection(discount_rate=irr, replaced_in=replaced_in)
    assert at_the_return["Savings_Cumulative_NPV"].iloc[-1] == pytest.approx(0.0, abs=1e-8)
    if replaced_in is None:
        assert irr == pytest.approx(0.150984, abs=1e-6)  # A table of annuities: 1000 / 200 over 10 years.


def test_support_counts_from_the_year_in_which_it_is_paid():
    projection = _projection()
    base = financed_projection(projection)

    now = financed_projection(projection, Support(share=0.3))
    later = financed_projection(projection, [Support(share=0.5, cap=300.0, paid_in_years=[2])])
    spread = financed_projection(projection, Support(amount=300.0, paid_in_years=range(1, 11)))

    assert now.npv - base.npv == pytest.approx(300.0)
    assert later.npv - base.npv == pytest.approx(300.0 / 1.03**2)
    assert spread.npv - base.npv == pytest.approx(sum(30.0 / 1.03**year for year in range(1, 11)))
    assert [result.own_money for result in (now, later, spread)] == [700.0, 1000.0, 1000.0]
    assert [result.support_total for result in (now, later, spread)] == [300.0, 300.0, 300.0]
    assert now.irr > later.irr > spread.irr > base.irr


@pytest.mark.parametrize("years", [5, 10, 15])
@pytest.mark.parametrize("rate", [0.0, 0.03, 0.07])
def test_a_loan_is_worth_the_difference_between_its_rate_and_the_discount_rate(rate, years):
    projection = _projection(discount_rate=0.03)
    loan = Loan(share=0.8, rate=rate, years=years)

    result = financed_projection(projection, loan=loan)

    gain = result.npv - financed_projection(projection).npv
    assert gain == pytest.approx(0.0, abs=1e-9) if rate == 0.03 else gain * (0.03 - rate) > 0.0
    assert result.own_money == pytest.approx(200.0)
    # Every payment and what is left of the debt pay back the loan at its own rate.
    owed = 800.0
    for _ in range(min(years, 10)):
        owed = owed * (1 + rate) - result.loan_payment_per_year
    assert owed == pytest.approx(result.debt_at_end, abs=1e-9)
    assert (result.debt_at_end > 0.0) == (years > 10)
    assert result.yearly["Cash_After"].iloc[-1] == pytest.approx(
        200.0 - (result.loan_payment_per_year if years >= 10 else 0.0) - result.debt_at_end
    )


def test_a_system_paid_by_others_has_no_return():
    result = financed_projection(_projection(), Support(share=0.3), Loan(share=0.7, rate=0.0, years=10))

    assert (result.own_money, result.irr, result.payback_year) == (0.0, None, 0)


def test_the_return_is_missing_when_it_is_not_defined():
    assert internal_rate_of_return([0, 1], [-100.0, 90.0]) == pytest.approx(-0.1)
    assert internal_rate_of_return([0, 1], [-100.0, -5.0]) is None
    assert internal_rate_of_return([0, 1], [100.0, -110.0]) is None
    # 10 % and 20 % both give zero.
    assert internal_rate_of_return([0, 1, 2], [-100.0, 230.0, -132.0]) is None


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"support": Support(amount=100.0, paid_in_years=[11])}, "year 11, after the project of 10 years"),
        ({"support": Support(amount=1100.0)}, "together more than the investment"),
        ({"support": Support(share=0.5), "loan": Loan(share=0.6, rate=0.02, years=5)}, "together more than"),
    ],
)
def test_money_that_the_project_cannot_hold_raises(arguments, message):
    with pytest.raises(ValueError, match=message):
        financed_projection(_projection(), **arguments)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Support(), "either share or amount"),
        (lambda: Support(share=0.3, amount=100.0), "either share or amount"),
        (lambda: Support(share=30.0), "support.share"),
        (lambda: Support(amount=100.0, paid_in_years=[]), "paid_in_years"),
        (lambda: Support(amount=100.0, paid_in_years=[2, 2]), "paid_in_years"),
        (lambda: Loan(share=0.5, rate=-0.01, years=5), "loan.rate"),
        (lambda: Loan(share=0.5, rate=0.03, years=0), "loan.years"),
    ],
)
def test_wrong_values_raise(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_a_projection_from_a_csv_is_refused():
    projection = _projection()
    projection.attrs = {}
    with pytest.raises(ValueError, match="does not record"):
        financed_projection(projection)

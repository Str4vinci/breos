"""Support, loans and the yearly return of a system, from its cost projection.

:func:`breos.economics.cost_analysis_projection` assumes that the owner pays
everything on day one and gets no support. The functions here add a grant, a
refund or a tax credit and a loan to its yearly money. They simulate nothing
and change none of its values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from breos.economics import _booking_exponents, _discount_factor, _initial_investment, _sustained_payback_index

# The lowest and highest yearly return looked for: -99 % and 100 000 %.
_RETURN_LIMITS = (-0.99, 1000.0)


def _amount(name: str, share: float | None, amount: float | None) -> None:
    """Check that a support or a loan has a share of the investment or an amount, and not both."""
    if (share is None) == (amount is None):
        raise ValueError(f"{name} needs either share or amount")
    if share is not None and not (_is_number(share) and 0.0 < share <= 1.0):
        raise ValueError(f"{name}.share must be a fraction above 0 and at most 1; got {share!r}")
    if amount is not None and not (_is_number(amount) and amount > 0.0):
        raise ValueError(f"{name}.amount must be above 0; got {amount!r}")


def _is_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _is_whole(value: object, least: int) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and bool(value >= least)


@dataclass(frozen=True)
class Support:
    """A grant, a refund or a tax credit, fixed on day one.

    Attributes:
        share: Its size as a fraction of the total investment.
        amount: Its size in the currency of the study, instead of ``share``.
        cap: The most it can be, or None.
        paid_in_years: The project years at whose end it is paid, in equal
            parts. 0 is day one: money off the invoice.
    """

    share: float | None = None
    amount: float | None = None
    cap: float | None = None
    paid_in_years: Sequence[int] = (0,)

    def __post_init__(self) -> None:
        _amount("support", self.share, self.amount)
        if self.cap is not None and not (_is_number(self.cap) and self.cap > 0.0):
            raise ValueError(f"support.cap must be above 0; got {self.cap!r}")
        years = tuple(self.paid_in_years)
        if not years or len(set(years)) < len(years) or not all(_is_whole(year, 0) for year in years):
            raise ValueError(f"support.paid_in_years must be different whole years from 0; got {self.paid_in_years!r}")

    def total(self, investment: float) -> float:
        """What it pays in all for an ``investment``, not discounted."""
        size = float(self.amount) if self.share is None else self.share * investment  # type: ignore[arg-type]
        return size if self.cap is None else min(size, float(self.cap))


@dataclass(frozen=True)
class Loan:
    """A loan paid out on day one and paid back in equal parts at each year end.

    Attributes:
        rate: The nominal interest rate for one year, as a fraction.
        years: The number of payments.
        share: Its size as a fraction of the total investment.
        amount: Its size in the currency of the study, instead of ``share``.
    """

    rate: float
    years: int
    share: float | None = None
    amount: float | None = None

    def __post_init__(self) -> None:
        _amount("loan", self.share, self.amount)
        if not (_is_number(self.rate) and self.rate >= 0.0):
            raise ValueError(f"loan.rate must be a fraction of at least 0; got {self.rate!r}")
        if not _is_whole(self.years, 1):
            raise ValueError(f"loan.years must be a whole number of at least 1; got {self.years!r}")

    def principal(self, investment: float) -> float:
        """The money borrowed for an ``investment``."""
        return float(self.amount) if self.share is None else self.share * investment  # type: ignore[arg-type]

    def yearly_payment(self, principal: float) -> float:
        """The payment, interest included, at the end of each year of the loan."""
        if self.rate == 0.0:
            return principal / self.years
        # expm1 and log1p keep the digits of a rate near 0.
        return principal * self.rate / -math.expm1(-self.years * math.log1p(self.rate))

    def debt_after(self, principal: float, years: int) -> float:
        """What is still owed after ``years`` payments."""
        left = max(self.years - years, 0)
        if self.rate == 0.0:
            return principal * left / self.years
        return self.yearly_payment(principal) * -math.expm1(-left * math.log1p(self.rate)) / self.rate


@dataclass(frozen=True)
class FinancedProjection:
    """The owner's money with support and a loan. Money is nominal unless it says NPV.

    Attributes:
        yearly: One row per year from 0, day one: ``Cash_Before``, the
            system's own money; ``Support``; ``Loan``, positive when paid out;
            ``Cash_After``, the sum; ``Cash_After_Cumulative``; and
            ``Cash_After_Cumulative_NPV``.
        npv: Net present value with support and loan.
        payback_year: The first year from which the discounted money stays
            zero or above; 0 when the owner is never behind; None when never.
        irr: The yearly return on the owner's money, as a fraction; see
            :func:`internal_rate_of_return`. None when ``own_money`` is 0.
        own_money: What the owner pays on day one.
        support_total: The support paid in all.
        loan_payment_per_year: The yearly payment of the loan; 0 without one.
        debt_at_end: What is still owed when the project ends. The last row holds it as paid.
        lowest_cash_balance: The lowest ``Cash_After_Cumulative``.
        currency: The projection's currency, or None when it records none.
    """

    yearly: pd.DataFrame
    npv: float
    payback_year: int | None
    irr: float | None
    own_money: float
    support_total: float
    loan_payment_per_year: float
    debt_at_end: float
    lowest_cash_balance: float
    currency: str | None


def internal_rate_of_return(
    times: Sequence[float] | np.ndarray, cashflows: Sequence[float] | np.ndarray
) -> float | None:
    """The yearly rate at which dated cashflows have a net present value of zero, as a fraction.

    ``times`` are years from day one, in any order; money received is
    positive. None when the rate is not defined: the first money is not paid
    out, no rate gives zero, or more than one can. With a year of net cost
    after a year of net gain, such as a battery replacement, only a positive
    rate is given.
    """
    moments, position = np.unique(np.asarray(times, dtype=float), return_inverse=True)
    flows = np.bincount(position, weights=np.asarray(cashflows, dtype=float))
    if not (np.isfinite(moments).all() and np.isfinite(flows).all()):
        raise ValueError("The times and cashflows must be finite")
    moments, flows = moments[flows != 0.0], flows[flows != 0.0]
    if not len(flows) or flows[0] > 0.0:
        return None

    def value(rate: float) -> float:
        # Relative to the first flow, so a rate near -1 does not lose the others' sign.
        return float(np.sum(flows * np.exp(-(moments - moments[0]) * math.log1p(rate))))

    lowest, highest = _RETURN_LIMITS
    if _sign_changes(flows) != 1:
        # A later cost, such as a battery, can allow several rates. There is one positive rate
        # when the running total turns positive once and stays so (Norstrom's condition).
        total = np.cumsum(flows)
        if _sign_changes(total) != 1 or total[-1] <= 0.0:
            return None
        lowest = 0.0
    if not value(lowest) > 0.0 > value(highest):
        return None
    return float(brentq(value, lowest, highest, xtol=1e-12))


def _sign_changes(values: np.ndarray) -> int:
    signs = np.sign(values[values != 0.0])
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def financed_projection(
    projection: pd.DataFrame, support: Sequence[Support] | Support = (), loan: Loan | None = None
) -> FinancedProjection:
    """The owner's yearly money of ``projection`` with support and a loan.

    Each payment is made at a year end and discounted with the projection's
    rate, as BREOS discounts its other yearly money. Amounts are nominal: they
    do not grow with inflation. A battery replacement keeps its own time.

    Args:
        projection: The table of :func:`breos.economics.cost_analysis_projection`,
            such as ``financial`` in the result of
            :func:`breos.optimization.evaluate_projected_design`.
        support: The support, or a list when there are several.
        loan: The loan, or None.

    Raises:
        ValueError: If ``projection`` does not record its investment and
            discount rate, support is paid after the project ends, or support
            and loan together are more than the investment.
    """
    supports = [support] if isinstance(support, Support) else list(support)
    investment, discount_rate = _initial_investment(projection), projection.attrs.get("discount_rate")
    if investment is None or discount_rate is None:
        raise ValueError(
            "The projection does not record its investment and discount rate; "
            "use the table that cost_analysis_projection returned"
        )
    years = np.arange(len(projection) + 1)
    horizon = len(projection)

    support_paid = np.zeros(horizon + 1)
    for scheme in supports:
        late = [year for year in scheme.paid_in_years if year > horizon]
        if late:
            raise ValueError(f"support.paid_in_years has year {late[0]}, after the project of {horizon} years")
        support_paid[list(scheme.paid_in_years)] += scheme.total(investment) / len(scheme.paid_in_years)
    support_total = float(support_paid.sum())
    principal = 0.0 if loan is None else loan.principal(investment)
    # A sum of shares that make 1 can be one digit above it.
    if support_total + principal > investment * (1 + 1e-12):
        raise ValueError(
            f"Support ({support_total:.2f}) and loan ({principal:.2f}) are together more than "
            f"the investment ({investment:.2f})"
        )

    loan_money = np.zeros(horizon + 1)
    payment = debt = 0.0
    if loan is not None:
        payment, debt = loan.yearly_payment(principal), loan.debt_after(principal, horizon)
        loan_money[0] = principal
        loan_money[1 : loan.years + 1] -= payment
        loan_money[-1] -= debt

    before = np.concatenate(
        ([-investment], (projection["Cost_No_Sys_Annual"] - projection["Cost_System_Annual"]).to_numpy(dtype=float))
    )
    after = before + support_paid + loan_money
    if abs(after[0]) <= 1e-9 * investment:
        # Paid by others in full. What is left is rounding, which would give an endless return.
        after[0] = 0.0
    added_npv = np.cumsum((support_paid + loan_money) * _discount_factor(discount_rate, years.astype(float)))
    # The projection's own values, which take each replacement at its own time.
    npv = np.concatenate(([-investment], projection["Savings_Cumulative_NPV"].to_numpy(dtype=float))) + added_npv
    running = np.cumsum(after)

    replacement = projection["Cost_Replacement"].to_numpy(dtype=float)
    replaced_at = _booking_exponents(projection["Replacement_Time_Years"].to_numpy(dtype=float), years[1:])
    yearly = after.copy()
    yearly[1:] += replacement
    return FinancedProjection(
        yearly=pd.DataFrame(
            {
                "Year": years,
                "Cash_Before": before,
                "Support": support_paid,
                "Loan": loan_money,
                "Cash_After": after,
                "Cash_After_Cumulative": running,
                "Cash_After_Cumulative_NPV": npv,
            }
        ),
        npv=float(npv[-1]),
        payback_year=_sustained_payback_index(npv),
        irr=(
            internal_rate_of_return(np.concatenate((years, replaced_at)), np.concatenate((yearly, -replacement)))
            if after[0] < 0.0
            else None
        ),
        own_money=0.0 - float(after[0]),
        support_total=support_total,
        loan_payment_per_year=payment,
        debt_at_end=debt,
        lowest_cash_balance=float(running.min()),
        currency=projection.attrs.get("currency"),
    )

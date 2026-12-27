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

# Balances below this share of the investment are rounding.
_ROUNDING = 1e-9
_CENT = 0.01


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
        object.__setattr__(self, "paid_in_years", tuple(int(year) for year in years))

    def total(self, investment: float) -> float:
        """What it pays in all for an ``investment``, not discounted."""
        size = float(self.amount) if self.share is None else self.share * investment  # type: ignore[arg-type]
        return size if self.cap is None else min(size, float(self.cap))


@dataclass(frozen=True)
class Loan:
    """A loan paid out on day one and paid back in equal parts at each year end.

    Attributes:
        rate: The effective interest rate for one year, as a fraction, not adjusted for inflation.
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
        # A NumPy integer can overflow in the formulas below.
        object.__setattr__(self, "years", int(self.years))
        object.__setattr__(self, "rate", float(self.rate))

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
    """The owner's money with support and a loan.

    Money is not adjusted for inflation. Only the two values named NPV are discounted to day one.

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
        debt_at_end: The debt left after the last payment within the project.
            The last row holds it as repaid then, without a fee.
        lowest_cash_balance: The lowest ``Cash_After_Cumulative``, a balance
            at day one or a year end. It can be lower within a year.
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
    positive. With a later year of net cost, such as a battery replacement,
    several rates can give zero. The rate is then the only one that is not
    negative: every rate from 0 up to it gives a net gain, every higher rate
    a net loss. Without one, it is the only negative rate. None when there is
    no such single rate, or when the first money is received, not paid.
    """
    moments, position = np.unique(np.asarray(times, dtype=float), return_inverse=True)
    flows = np.bincount(position, weights=np.asarray(cashflows, dtype=float))
    if not (np.isfinite(moments).all() and np.isfinite(flows).all()):
        raise ValueError("The times and cashflows must be finite")
    moments, flows = moments[flows != 0.0], flows[flows != 0.0]
    if not len(flows) or flows[0] > 0.0:
        return None
    with np.errstate(over="ignore"):
        rates = np.expm1(_zero_npv_log_rates(moments, flows))
    # A rate of 0 can come out as rounding on either side of it.
    rates[np.abs(rates) < 1e-12] = 0.0
    not_negative = rates[rates >= 0.0]
    found = not_negative if len(not_negative) else rates
    return float(found[0]) if len(found) == 1 and -1.0 < found[0] < math.inf else None


def _zero_npv_log_rates(moments: np.ndarray, flows: np.ndarray) -> list[float]:
    """Every ``log(1 + rate)`` at which the NPV of the flows, in order of time, changes its sign.

    Discounted to a moment between two flows of opposite sign, the NPV has a
    derivative whose flows change sign once less. The zeros of that derivative
    split the rates into ranges with at most one zero of the NPV in each. A
    rate at which the NPV only touches zero is left out.
    """
    # The size of the flows does not matter, and each step below would multiply it.
    flows = flows / np.abs(flows).max()
    moments, flows = moments[flows != 0.0], flows[flows != 0.0]
    changes = np.flatnonzero(np.sign(flows[1:]) != np.sign(flows[:-1]))
    if not len(changes):
        return []
    distance = moments[changes[0]] / 2.0 + moments[changes[0] + 1] / 2.0 - moments
    turning = _zero_npv_log_rates(moments, flows * (distance / np.abs(distance).max()))

    def value(log_rate: float) -> float:
        # Relative to the largest factor, so nothing overflows. The sign is that of the NPV.
        exponents = -(moments - moments[0]) * log_rate
        terms = flows * np.exp(exponents - exponents.max())
        total = float(terms.sum())
        return total if abs(total) > 1e-13 * float(np.abs(terms).sum()) else 0.0

    def far(start: float, step: float, sign: float) -> float:
        # Far enough, the last flow decides the sign below and the first flow above. A float holds no rate past 2000.
        while value(start + step) * sign <= 0.0 and abs(step) < 2000.0:
            step *= 2.0
        return start + step

    lowest = far(min(turning, default=0.0), -1.0, flows[-1])
    highest = far(max(turning, default=0.0), 1.0, flows[0])
    edges = [edge for edge in (lowest, *turning, highest) if value(edge) != 0.0]
    return [
        float(brentq(value, low, high, xtol=1e-13))
        for low, high in zip(edges[:-1], edges[1:], strict=True)
        if value(low) * value(high) < 0.0
    ]


def fitted_financing(
    investment: float, support: Sequence[Support], loan: Loan | None
) -> tuple[list[Support], Loan | None, bool, bool]:
    """Support and a loan that fit ``investment``, and whether each had to be reduced for it.

    For a study of many sizes, where one amount cannot fit them all. Schemes
    that are together more than the investment shrink in proportion. The loan
    is at most what is left to pay on day one.
    """
    totals = [scheme.total(investment) for scheme in support]
    most = investment + _CENT - 1e-9
    support_limited = sum(totals) >= most
    if support_limited:
        share = investment / sum(totals)
        support = [
            Support(amount=total * share, paid_in_years=scheme.paid_in_years)
            for scheme, total in zip(support, totals, strict=True)
            if total * share > 0.0
        ]
    left = investment - sum(
        scheme.total(investment) / len(scheme.paid_in_years) for scheme in support if 0 in scheme.paid_in_years
    )
    loan_limited = loan is not None and loan.principal(investment) >= left + _CENT - 1e-9
    if loan is not None and loan_limited:
        loan = Loan(rate=loan.rate, years=loan.years, amount=left) if left > _ROUNDING * investment else None
    return list(support), loan, support_limited, loan_limited


def owner_payments(
    investment: float, horizon: int, support: Sequence[Support], loan: Loan | None
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The support and the loan's money at day one and each year end, the loan's yearly payment and the debt left.

    Raises:
        ValueError: As :func:`financed_projection`, for support or a loan that does not fit the investment.
    """

    support_paid = np.zeros(horizon + 1)
    for scheme in support:
        late = [year for year in scheme.paid_in_years if year > horizon]
        if late:
            raise ValueError(f"support.paid_in_years has year {late[0]}, after the project of {horizon} years")
        support_paid[list(scheme.paid_in_years)] += scheme.total(investment) / len(scheme.paid_in_years)
    support_total = float(support_paid.sum())
    principal = 0.0 if loan is None else loan.principal(investment)
    on_day_one = float(support_paid[0])
    # An amount in whole cents can be above the investment by less than one. It then pays the investment, no more.
    most = investment + _CENT - 1e-9
    if support_total >= most:
        raise ValueError(f"The support ({support_total:.2f}) is more than the investment ({investment:.2f})")
    if support_total > investment:
        support_paid *= investment / support_total
        on_day_one = float(support_paid[0])
    if on_day_one + principal >= most:
        raise ValueError(
            f"Support on day one ({on_day_one:.2f}) and loan ({principal:.2f}) are together more than "
            f"the investment ({investment:.2f})"
        )

    principal = min(principal, investment - on_day_one)
    loan_money = np.zeros(horizon + 1)
    payment = debt = 0.0
    if loan is not None:
        payment, debt = loan.yearly_payment(principal), loan.debt_after(principal, horizon)
        loan_money[0] = principal
        loan_money[1 : loan.years + 1] -= payment
        loan_money[-1] -= debt

    return support_paid, loan_money, payment, debt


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
            discount rate, support is paid after the project ends, the support
            is more than the investment, or the support on day one and the
            loan together are.
    """
    supports = [support] if isinstance(support, Support) else list(support)
    investment, discount_rate = _initial_investment(projection), projection.attrs.get("discount_rate")
    if investment is None or discount_rate is None:
        raise ValueError(
            "The projection does not record its investment and discount rate; "
            "use the table that cost_analysis_projection returned"
        )
    replacement_time = projection["Replacement_Time_Years"].to_numpy(dtype=float)
    return owner_money(
        investment,
        (projection["Cost_No_Sys_Annual"] - projection["Cost_System_Annual"]).to_numpy(dtype=float),
        projection["Savings_Cumulative_NPV"].to_numpy(dtype=float),
        projection["Cost_Replacement"].to_numpy(dtype=float),
        _booking_exponents(replacement_time, np.arange(1, len(projection) + 1)),
        discount_rate=discount_rate,
        support=supports,
        loan=loan,
        currency=projection.attrs.get("currency"),
    )


def own_money_on_day_one(investment: float, support_paid: np.ndarray, loan_money: np.ndarray) -> float:
    """What the owner pays on day one, from the payments of :func:`owner_payments`."""
    paid = 0.0 - float(-investment + support_paid[0] + loan_money[0])
    # Paid by others in full. What is left is rounding, which would give an endless return.
    return 0.0 if abs(paid) <= _ROUNDING * investment else paid


def fitted_own_money(investment: float, horizon: int, support: Sequence[Support], loan: Loan | None) -> float:
    """What the owner pays on day one with :func:`fitted_financing`, known without the yearly savings."""
    support, loan, _, _ = fitted_financing(investment, support, loan)
    support_paid, loan_money, _, _ = owner_payments(investment, horizon, support, loan)
    return own_money_on_day_one(investment, support_paid, loan_money)


def own_money_over(own_money: float, limit: float, investment: float) -> float:
    """By how much ``own_money`` is above ``limit``; 0 where the difference is rounding."""
    over = own_money - limit
    return 0.0 if abs(over) <= _ROUNDING * investment else over


def owner_money(
    investment: float,
    savings: np.ndarray,
    savings_npv: np.ndarray,
    replacement: np.ndarray,
    replaced_at: np.ndarray,
    *,
    discount_rate: float,
    support: Sequence[Support] = (),
    loan: Loan | None = None,
    currency: str | None = None,
) -> FinancedProjection:
    """:func:`financed_projection` on arrays with one value for each project year.

    ``savings`` is what the system saves in a year, replacements included, and
    ``savings_npv`` the projection's discounted running total. ``replacement``
    is what a year's battery replacement costs, and ``replaced_at`` its time in
    years.
    """
    horizon = len(savings)
    years = np.arange(horizon + 1)
    support_paid, loan_money, payment, debt = owner_payments(investment, horizon, support, loan)
    before = np.concatenate(([-investment], savings))
    after = before + support_paid + loan_money
    after[0] = 0.0 - own_money_on_day_one(investment, support_paid, loan_money)
    added_npv = np.cumsum((support_paid + loan_money) * _discount_factor(discount_rate, years.astype(float)))
    # The projection's own values, which take each replacement at its own time.
    npv = np.concatenate(([-investment], savings_npv)) + added_npv
    if support or loan is not None:
        # A balance that comes out as -1e-13 instead of 0 would delay the payback.
        npv[np.abs(npv) <= _ROUNDING * investment] = 0.0
    running = np.cumsum(after)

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
        support_total=float(support_paid.sum()),
        loan_payment_per_year=payment,
        debt_at_end=debt,
        lowest_cash_balance=float(running.min()),
        currency=currency,
    )

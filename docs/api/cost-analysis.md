# Cost analysis

Cost parameters, NPV / LCOE / payback projections, and CO2 emissions
projections. Emissions and economics share the same projection function
because both produce per-year cumulative discounted series from the same
energy balance.

## Cost parameters

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.economics.CostParams
   breos.economics.cost_params_from_config
```

## CAPEX and projection

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.economics.calculate_costs
   breos.economics.replacement_event_cost
   breos.economics.cost_analysis_projection
```

`cost_analysis_projection` runs in stages, each public, so a caller can
re-price stored year rows without repeating the rest:

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.economics.price_year_rows
   breos.economics.value_year_rows
   breos.economics.discount_cashflows
   breos.economics.add_co2_projection
   breos.economics.write_cost_projection
```

`price_year_rows` and `value_year_rows` turn each year's energy into component
cashflows, `discount_cashflows` accumulates and discounts them and sets the
payback, NPV and LCOE, `add_co2_projection` adds the avoided emissions, and
`write_cost_projection` writes `cost_projection.csv`. App, Monte Carlo and the
optimizer read LCOE and lifetime CO2 from the projection these stages build,
so each is computed once per run. To value a finished App run at other
prices, use `App.revalue` ([Revalue a finished run](app.md#revalue-a-finished-run), and the {doc}`price-scenario example <../gallery/tariffs/plot_12_price_scenarios>`).

## Metrics

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.economics.calculate_lcoe_from_projection
   breos.economics.find_payback_year
   breos.economics.find_payback_year_interpolated
```

The `lcoe_per_kwh` that the App, Monte Carlo and the optimizer report comes
from `calculate_lcoe_from_projection`, which reads O&M and replacement costs
from the projection, where they escalate with inflation.

`find_payback_year` and `find_payback_year_interpolated` give the sustained
discounted payback within the simulated period: the first time cumulative
discounted savings, starting at minus the investment in year 0, reach zero and
stay nonnegative to the horizon. The fractional value is interpolated linearly
between annual points.

## Support, loans and return

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.financing.financed_projection
   breos.financing.Support
   breos.financing.Loan
   breos.financing.FinancedProjection
   breos.financing.internal_rate_of_return
```

BREOS assumes that the owner pays the whole system on day one and gets no
support. `financed_projection` adds support and a loan to the yearly money of a
projection, without a new simulation:

```python
from breos.financing import Loan, Support, financed_projection

result = financed_projection(
    detail.financial,                                  # from evaluate_projected_design
    support=Support(share=0.30, cap=3000.0, paid_in_years=[2]),
    loan=Loan(share=0.50, rate=0.0432, years=10),
)
print(result.own_money, result.npv, result.payback_year, result.irr)
print(result.yearly)
```

- Support in year 0 is money off the invoice. A tax credit over ten years has
  `paid_in_years=range(1, 11)` and is paid in equal parts.
- Payments are made at year ends and do not grow with inflation. `rate` is the
  effective yearly rate, not a monthly rate times 12. Because the loan has one
  payment a year, its interest is a little higher than with monthly payments.
- A loan raises the NPV when its rate is below the discount rate of the study,
  and lowers it when its rate is above. The debt left when the project ends is
  repaid then, without a fee.
- The support can be at most the investment, and so can the support on day one
  and the loan together. A refund paid later can come on top of a loan for the
  whole invoice.
- `irr` is the yearly return on the owner's money, 0.08 for 8 %. At a lower
  discount rate the system gains money, at a higher one it loses money. A loan
  cheaper than the return of the system raises `irr`, a dearer one lowers it.
  Both add risk, since the payments stay when the savings fall.
- `irr` is `None` when the owner pays nothing on day one, or when no single rate
  exists. With a negative and a positive rate, it is the positive one. It can
  then look too high: when early gains come before a large late cost, such as a
  battery or the rest of a debt, compare the NPV instead.
- `lowest_cash_balance` is the most the owner is behind, on day one or at a year
  end. A battery bought within a year can take it lower.
- The projection itself does not change. Without support and a loan, a system
  with an NPV of -2000 needs a grant of 2000 on day one to break even. If that is
  more than the investment, no grant is enough.

## Emissions

```{eval-rst}
.. autosummary::
   :toctree: generated/

   breos.emissions.EmissionsParams
   breos.emissions.calculate_co2_projection
```

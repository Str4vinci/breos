"""discount_cashflows keeps what a caller added to the cashflows, after its own columns."""

import pandas as pd

from breos.economics import COST_PROJECTION_COLUMNS, discount_cashflows, price_year_rows, value_year_rows
from tests.test_cost_projection_stages import COSTS, RATES, _rows


def test_added_columns_and_attributes_are_kept():
    flows = value_year_rows(price_year_rows(_rows(), COSTS), COSTS, **RATES)
    plain = discount_cashflows(flows, total_investment=8000.0)
    flows.insert(1, "Note", ["a", "b", None])
    flows["Heat_kWh"] = [1, 2, 3]
    flows.attrs["study"] = "Porto"
    before = flows.copy()
    projection = discount_cashflows(flows, total_investment=8000.0)
    # The projection's own columns first, in their fixed order, then the added ones in theirs.
    own = [column for column in COST_PROJECTION_COLUMNS if column in projection.columns]
    assert list(projection.columns) == [*own, "Note", "Heat_kWh"]
    pd.testing.assert_frame_equal(projection[own], plain[own], check_exact=True)
    for column in ("Note", "Heat_kWh"):
        pd.testing.assert_series_equal(projection[column], flows[column])
    assert projection.attrs == {**plain.attrs, "study": "Porto"}
    pd.testing.assert_frame_equal(flows, before)

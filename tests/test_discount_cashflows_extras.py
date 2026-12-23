"""discount_cashflows keeps what a caller added to the cashflows, after its own columns."""

import pandas as pd
import pytest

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


def test_duplicate_and_named_columns_and_nested_attributes_are_kept():
    flows = value_year_rows(price_year_rows(_rows(), COSTS), COSTS, **RATES)
    notes = pd.DataFrame([["a", "x"], ["b", "y"], ["c", "z"]], columns=["Note", "Note"])
    attrs = {**flows.attrs, "runs": [1]}
    flows = pd.concat([flows, notes], axis=1)
    flows.attrs = attrs
    flows.columns.name = "fields"
    projection = discount_cashflows(flows, total_investment=8000.0)
    pd.testing.assert_frame_equal(projection["Note"], flows["Note"])
    assert projection.columns.name == "fields"
    projection.attrs["runs"].append(2)
    assert flows.attrs["runs"] == [1]


@pytest.mark.parametrize("convert", [pd.DataFrame.convert_dtypes, lambda rows: rows.astype(object)])
def test_nullable_and_object_columns_give_the_same_numbers(convert):
    rows = price_year_rows(_rows(), COSTS)
    plain = discount_cashflows(value_year_rows(rows, COSTS, **RATES), total_investment=8000.0)
    flows = value_year_rows(convert(rows), COSTS, **RATES)
    projection = discount_cashflows(convert(flows), total_investment=8000.0)
    pd.testing.assert_frame_equal(projection.astype(float), plain.astype(float), check_exact=True)
    assert projection.attrs == plain.attrs
    # A missing cost is refused with the reason, not with a type error.
    missing = convert(flows)
    missing["Cost_System_Annual"] = pd.Series([1.0, None, 3.0], dtype=missing["Cost_System_Annual"].dtype)
    with pytest.raises(ValueError, match="NaN or infinite"):
        discount_cashflows(missing, total_investment=8000.0)

"""discount_cashflows keeps what a caller added to the cashflows, after its own columns."""

import numpy as np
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


@pytest.mark.parametrize("dtype", ["float32", "Float32", "Float64"])
def test_the_float_type_of_a_column_does_not_change_the_money(dtype):
    rows = price_year_rows(_rows(), COSTS)
    # Numbers that both precisions hold, so only the arithmetic could differ.
    single = {column: np.float32 for column in [*rows.select_dtypes("float").columns, "Year"]}
    rows = rows.astype(single).astype(dict.fromkeys(single, float))
    flows = value_year_rows(rows, COSTS, **RATES)
    typed = value_year_rows(rows.astype(dict.fromkeys(single, dtype)), COSTS, **RATES)
    plain = discount_cashflows(flows, total_investment=8000.0)
    projection = discount_cashflows(typed, total_investment=8000.0)
    pd.testing.assert_frame_equal(projection.astype(float), plain.astype(float), check_exact=True)
    assert projection.attrs == plain.attrs


@pytest.mark.parametrize("dtype", ["float32", "Float32", "float64"])
def test_a_saving_one_cent_short_does_not_pay_back(dtype):
    # 1050000 a year later is worth 1000000 today; a discount factor in single precision made it more.
    flows = pd.DataFrame(
        {
            "Year": pd.Series([1.0], dtype=dtype),
            "Cost_No_Sys_Annual": [1_050_000.0],
            "Cost_System_Annual": [0.0],
            "Cost_Replacement": [0.0],
            "Replacement_Time_Years": [np.nan],
            "PV_Production_kWh": [1.0],
        }
    )
    projection = discount_cashflows(flows, total_investment=1_000_000.01, discount_rate=0.05)
    assert projection.attrs["payback_year"] is None

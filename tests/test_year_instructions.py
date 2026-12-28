"""Instructions per project year, and a planner asked as each year begins (ADR 0002 A16)."""

import numpy as np
import pandas as pd
import pytest

from breos.dispatch_instructions import DispatchInstructions
from tests.test_projection_loop import _resolved, _run


def _night_target(fraction):
    """Grid charging to ``fraction`` of the usable window from 03:00 to 06:00, discharge at every other hour."""
    hour = pd.date_range("2025-01-01 00:00", periods=8760, freq="h", tz="UTC").hour.to_numpy()
    charge = (hour >= 3) & (hour < 6)
    return DispatchInstructions(
        discharge_allowed=~charge,
        reserve_fraction=np.zeros(8760),
        grid_target_fraction=np.where(charge, fraction, np.nan),
        grid_charge_efficiency=0.95,
        grid_import_limit_w=5000.0,
    )


def test_per_year_instructions_change_only_the_years_they_reach():
    resolved = _resolved()
    low, high = _night_target(0.2), _night_target(0.9)

    base = _run(resolved, instructions=[low, low, low])
    second = _run(resolved, instructions=[low, high, low])

    rows, changed = base.yearly_df, second.yearly_df
    # Year one ran the same set from the same state.
    pd.testing.assert_series_equal(rows.iloc[0], changed.iloc[0], check_exact=True)
    pd.testing.assert_frame_equal(base.first_year_results_df, second.first_year_results_df, check_exact=True)
    # Year two charged to the higher target.
    assert changed["Grid_AC_To_Battery_kWh"].iloc[1] > rows["Grid_AC_To_Battery_kWh"].iloc[1]
    # Year three ran the first set again; only the state year two left differs.
    assert changed["Grid_AC_To_Battery_kWh"].iloc[2] == pytest.approx(rows["Grid_AC_To_Battery_kWh"].iloc[2], rel=0.05)
    assert [item.instruction_hash() for item in second.year_instructions] == [
        low.instruction_hash(),
        high.instruction_hash(),
        low.instruction_hash(),
    ]
    # A planner is asked as each year begins, and gives the same run.
    planned = _run(resolved, instructions=lambda start: high if start.year_idx == 1 else low)
    pd.testing.assert_frame_equal(planned.yearly_df, changed, check_exact=True)

"""Instructions per project year, and a planner asked as each year begins (ADR 0002 A16)."""

import numpy as np
import pandas as pd
import pytest

from breos.app_config import resolve_app_config
from breos.battery import align_simulation_inputs
from breos.dispatch_instructions import DispatchInstructions
from breos.projection import ProjectionYear, run_projection

YEARS = 3


def _inputs():
    """One hourly year with a sunny midday and an evening load the battery serves."""
    idx = pd.date_range("2025-01-01 00:00", periods=8760, freq="h", tz="UTC")
    hour = idx.hour.to_numpy()
    pv = pd.Series(np.where((hour >= 9) & (hour < 16), 2600.0, 0.0), index=idx)
    load = pd.DataFrame({"Load": np.where((hour >= 19) | (hour < 3), 700.0, 250.0)}, index=idx)
    return pv, load, pd.Series(20.0, index=idx)


def _resolved(**overrides):
    return resolve_app_config(
        {
            "location": "porto",
            "n_modules": 6,
            "annual_consumption_kwh": 4000,
            "battery_kwh": 5.0,
            "cost_preset": "residential_pt",
            "pv_degradation_rate": 0.005,
            **overrides,
        }
    )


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


def _run(resolved, instructions, *, summary=False, years=YEARS):
    pv, load, temperature = _inputs()
    aligned = align_simulation_inputs(pv, load, temperature, freq="h")
    rate = resolved.cfg["pv_degradation_rate"]

    def year_inputs(year_idx):
        factor = (1 - rate) ** year_idx
        if summary:
            return ProjectionYear(
                pv_degradation_factor=factor, aligned=aligned.scaled(pv_factor=factor, load_factor=1.0)
            )
        return ProjectionYear(
            pv_degradation_factor=factor, pv_dc=pv * factor, houseload=load, temperature_series=temperature
        )

    return run_projection(
        resolved.cfg,
        resolved,
        years,
        year_inputs,
        has_battery=True,
        execution_backend="python",
        instructions=instructions,
    )


def test_per_year_instructions_change_only_the_years_they_reach():
    resolved = _resolved()
    low, high = _night_target(0.2), _night_target(0.9)

    base = _run(resolved, [low, low, low])
    second = _run(resolved, [low, high, low])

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
    planned = _run(resolved, lambda start: high if start.year_idx == 1 else low)
    pd.testing.assert_frame_equal(planned.yearly_df, changed, check_exact=True)

"""One projection loop, carry state and year row for App and Monte Carlo (#179)."""

import numpy as np
import pandas as pd
import pytest

from breos.app_config import resolve_app_config
from breos.battery import align_simulation_inputs
from breos.projection import ProjectionYear, run_projection

YEARS = 3


def _inputs():
    """One hourly year whose evening discharge runs past midnight."""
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


def _run(resolved, *, summary=False, has_battery=True, instructions=None):
    pv, load, temperature = _inputs()
    # As Monte Carlo aligns them: a PV-only year has no battery temperature.
    aligned = align_simulation_inputs(pv, load, temperature if has_battery else None, freq="h")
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
        YEARS,
        year_inputs,
        has_battery=has_battery,
        execution_backend="python",
        instructions=instructions,
    )


FADE = {
    "battery_eol_percentage": 0.99,
    "battery_replacement_min_remaining_years": 1.0,
    "enable_resistance_fade": True,
}


@pytest.mark.parametrize(
    ("overrides", "has_battery"),
    [({}, True), (FADE, True), ({"battery_kwh": 0}, False)],
    ids=["battery", "replacement-and-fade", "pv-only"],
)
def test_frames_and_summaries_give_the_same_year_rows(overrides, has_battery):
    resolved = _resolved(**overrides)

    frames = _run(resolved, summary=False, has_battery=has_battery)
    summaries = _run(resolved, summary=True, has_battery=has_battery)

    pd.testing.assert_frame_equal(frames.yearly_df, summaries.yearly_df, check_exact=True)
    assert frames.carry == summaries.carry
    assert frames.total_replacements == summaries.total_replacements
    assert frames.first_year_results_df is not None and summaries.first_year_results_df is None
    if "battery_eol_percentage" in overrides:
        assert frames.total_replacements > 0
        assert frames.yearly_df["Battery_Resistance_Growth"].iloc[-1] > 0

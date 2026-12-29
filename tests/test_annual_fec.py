"""Exact annual full-equivalent cycles in the projected yearly ledger.

Cumulative FEC restarts at zero when a pack is replaced, so it cannot answer
how many cycles a projected year actually accumulated. The lifetime counter
and the yearly ledger's battery fields cover that.
"""

import numpy as np
import pandas as pd
import pytest

from breos._used_battery import used_pack
from breos.battery import BatteryConfig, align_simulation_inputs, simulate_energy_balance
from breos.degradation.history import BatteryHistory
from breos.economics import DEFAULT_DISCOUNT_RATE, DEFAULT_INFLATION_RATE
from breos.optimization import ProjectedDesignResult, _evaluate_projected_design_metrics
from breos.pv_modules import get_module

# The rates resolve_optimization_config fills in; the private evaluator reads
# them from the resolved financials rather than defaulting them again.
_RATES = {
    "inflation_rate": DEFAULT_INFLATION_RATE,
    "sell_price_inflation": 0.0,
    "discount_rate": DEFAULT_DISCOUNT_RATE,
}


def _cycling_day(pv_w: float = 3000.0, load_w: float = 900.0):
    return [0.0] * 8 + [pv_w] * 8 + [0.0] * 8, [load_w] * 8 + [0.0] * 8 + [load_w] * 8


def _cycling_span(days: int):
    idx = pd.date_range("2025-01-01 00:00", periods=days * 24, freq="h", tz="UTC")
    pv_day, load_day = _cycling_day()
    return (
        idx,
        pd.Series(pv_day * days, index=idx),
        pd.DataFrame({"Load": load_day * days}, index=idx),
        pd.Series(25.0, index=idx),
    )


def _run_span(days: int, config: BatteryConfig, backend: str = "python"):
    _idx, pv_dc, houseload, temperature = _cycling_span(days)
    *_, degradation_df, _state = simulate_energy_balance(
        pv_dc=pv_dc,
        houseload=houseload,
        battery_config=config,
        freq="h",
        temperature_series=temperature,
        return_degradation_state=True,
        execution_backend=backend,
    )
    return degradation_df


def _near_eol_config(**overrides) -> BatteryConfig:
    """A pack a hair above end of life, so day 1 retires it."""
    settings = dict(
        nominal_energy_wh=5000.0,
        standby_loss_wh=0.0,
        initial_soh=70.000001,
        eol_percentage=0.70,
        enable_replacement=True,
    )
    settings.update(overrides)
    return BatteryConfig(**settings)


def test_lifetime_fec_keeps_the_retired_pack_when_cumulative_fec_resets():
    degradation = _run_span(4, _near_eol_config())

    # Day 1 retires the pack: the installed-pack counter is back at zero and
    # SOH is back at 100, but the day's own cycles are already banked.
    assert degradation["Cumulative_FEC"].iloc[0] == pytest.approx(0.0)
    assert degradation["SOH"].iloc[0] == pytest.approx(100.0)
    retired_pack_fec = float(degradation["Cumulative_FEC_All_Packs"].iloc[0])
    assert retired_pack_fec > 0.0

    all_packs = degradation["Cumulative_FEC_All_Packs"].to_numpy(dtype=float)
    assert (np.diff(all_packs) >= 0.0).all()
    # Exactly the two packs' contributions, with nothing lost at the seam.
    assert all_packs[-1] == pytest.approx(retired_pack_fec + float(degradation["Cumulative_FEC"].iloc[-1]), abs=1e-12)
    assert all_packs[-1] > float(degradation["Cumulative_FEC"].iloc[-1])


def _projected_result(*, battery_kwh: float, batt_spec: dict, years: int = 2, days: int = 30, starting_pack=None):
    idx, base_dc, houseload, temperature = _cycling_span(days)
    metrics = _evaluate_projected_design_metrics(
        base_dc_power=base_dc,
        align_year=lambda dc, _battery: align_simulation_inputs(dc, houseload, temperature, freq="h"),
        pv_params=get_module("Suntech_STP550S_STC"),
        batt_spec=batt_spec,
        costs_cfg={"storage_cost_per_kwh": 500.0},
        fin_cfg={**_RATES, "project_lifespan": years},
        freq="h",
        years_projection=years,
        degradation_rate=0.005,
        n_modules=6,
        battery_kwh=battery_kwh,
        inverter_efficiency=0.96,
        inverter_ac_capacity_w=2640.0,
        return_tables=True,
        starting_pack=starting_pack,
    )
    return ProjectedDesignResult(
        metrics=metrics,
        yearly=metrics.pop("_yearly_summary_df"),
        financial=metrics.pop("_cost_projection_df"),
    )


def test_projected_annual_fec_spans_a_replacement_inside_one_year():
    # The pack starts a hair above end of life, so it retires on the first
    # simulated day and a fresh pack carries the rest of year 1. Cumulative
    # FEC only ever reports the pack currently installed, so the retired
    # pack's part-year cycles survive only if annual FEC is accumulated
    # separately.
    pack = used_pack(0.71, BatteryHistory(), calendar_model=BatteryConfig.calendar_model)
    result = _projected_result(
        battery_kwh=5.0,
        starting_pack=pack,
        batt_spec={
            "min_soc": 0.1,
            "max_soc": 0.9,
            "eol_percentage": pack.soh - 1e-8,
            "enable_replacement": True,
        },
    )
    yearly = result.yearly

    assert yearly["Replacements"].tolist() == [1, 0]
    year1 = yearly.iloc[0]
    # Both sides of the replacement are present: the annual figure exceeds
    # what the post-replacement pack alone accumulated, and the excess is the
    # retired pack's own part-year count.
    assert year1["Battery_Annual_FEC"] > year1["Battery_Cumulative_FEC"] > 0.0
    retired_pack_fec = year1["Battery_Annual_FEC"] - year1["Battery_Cumulative_FEC"]
    assert retired_pack_fec > 0.0

    # Year 2 has no replacement, so the annual figure is exactly the
    # difference of the cumulative series across the year boundary.
    year2 = yearly.iloc[1]
    assert year2["Battery_Annual_FEC"] == pytest.approx(
        year2["Battery_Cumulative_FEC"] - year1["Battery_Cumulative_FEC"], abs=1e-12
    )

"""End-to-end BLAST integration tests through the real dispatch and runner.

These exercise ``simulate_energy_balance`` and ``run_app_simulation`` with real
BLAST degradation (no mocked degradation model), covering sub-hourly resolution,
multi-replacement projections, and split/continuous threading equivalence.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import breos.projection as projection_module
from breos.app_config import resolve_app_config
from breos.app_inputs import PreparedSimulationInputs
from breos.battery import BatteryConfig, simulate_energy_balance
from breos.degradation.validation import BlastAgingHorizonWarning, BlastExperimentalRangeWarning
from breos.runners import app as app_runner
from breos.solar import PVProductionBreakdown
from tests.energy_conservation import assert_energy_conservation
from tests.project_year_runs import keep_every_frame, record_project_years

# ---------------------------------------------------------------------------
# Test 2: BLAST at 15-minute resolution
# ---------------------------------------------------------------------------


def test_blast_15min_resolution_two_days():
    """Two full 15-minute days: 96 post-step samples + a prepended anchor each."""
    steps = 192  # two full days at 15-minute resolution
    idx = pd.date_range("2025-06-01 00:00", periods=steps, freq="15min", tz="UTC")
    quarter_of_day = np.arange(steps) % 96
    pv_dc = pd.Series(np.where((quarter_of_day >= 32) & (quarter_of_day < 64), 4200.0, 0.0), index=idx)
    houseload = pd.DataFrame(
        {"Load": np.where((quarter_of_day < 32) | (quarter_of_day >= 64), 1400.0, 250.0)},
        index=idx,
    )
    temperature = pd.Series(28.0, index=idx)
    config = BatteryConfig(nominal_energy_wh=5000, standby_loss_wh=0.0, enable_replacement=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        results_df, _total_pv, summary_df, _n_rep, degradation_df, degradation_state = simulate_energy_balance(
            pv_dc=pv_dc,
            houseload=houseload,
            battery_config=config,
            freq="15min",
            temperature_series=temperature,
            degradation_engine="blast",
            blast_model="nmc811_grsi_lgm50_5ah",
            return_degradation_state=True,
        )

    # Exactly two daily degradation updates (one per 96-sample day).
    assert len(degradation_df) == 2

    snapshot = degradation_state["blast_engine"]
    stressors = snapshot["stressors"]
    # BLAST derives per-day elapsed time from the anchor-prepended endpoint grid,
    # so two days advance the model clock by exactly two days.
    assert stressors["t_days"][-1] == pytest.approx(2.0)
    # Each daily endpoint grid holds 96 post-step samples plus the prior anchor.
    assert stressors["delta_t_days"][-1] == pytest.approx(1.0)

    # FEC is consistent across the engine, the daily frame, and the carry state.
    engine_efc = stressors["efc"][-1]
    assert degradation_df["Cumulative_FEC"].iloc[-1] == pytest.approx(engine_efc)
    assert degradation_state["fec_cum"] == pytest.approx(engine_efc)
    assert engine_efc > 0.0

    # Finite SOH and finite newest internal states/outputs.
    final_soh = summary_df["Final SOH [%]"].iloc[0]
    assert np.isfinite(final_soh)
    assert 0.0 < final_soh <= 100.0
    for group_name in ("states", "outputs"):
        for values in snapshot[group_name].values():
            assert np.isfinite(values[-1])

    assert_energy_conservation(results_df, config)


# ---------------------------------------------------------------------------
# Test 3: multiple replacements through run_app_simulation
# ---------------------------------------------------------------------------


def _pv_breakdown(pv: pd.Series) -> PVProductionBreakdown:
    zeros = pd.Series(0.0, index=pv.index)
    return PVProductionBreakdown(
        horizontal_reference_dc=pv,
        poa_global_dc=pv,
        front_effective_irradiance_dc=pv,
        rear_gain_dc=zeros,
        effective_irradiance_dc=pv,
        module_dc=pv,
        dc_after_static_losses=pv,
        dc_after_losses=pv,
        pvwatts_component_losses={},
        pvwatts_components_pct={},
        pvwatts_combined_pct=0.0,
        age_degradation_pct=0.0,
        age_degradation_loss=zeros,
    )


def test_blast_multiple_replacements_through_runner(monkeypatch):
    """A 20-year projection with the real LG MJ1 model triggers several replacements."""
    idx = pd.date_range("2025-01-01 00:00", periods=8760, freq="h", tz="UTC")
    hour = idx.hour.to_numpy()
    # Deterministic aggressive daily cycling at a warm cell temperature: charge
    # hard midday, discharge deeply overnight, repeated every year.
    pv = pd.Series(np.where((hour >= 8) & (hour < 16), 5000.0, 0.0), index=idx)
    load = pd.DataFrame({"Load": np.where((hour < 8) | (hour >= 16), 1600.0, 200.0)}, index=idx)
    temperature = pd.Series(35.0, index=idx)
    inputs = PreparedSimulationInputs(
        weather=pd.DataFrame(index=idx),
        dc_system_base=pv,
        load_data=load,
        temperature_series=temperature,
        pv_breakdown=_pv_breakdown(pv),
    )

    costs = {
        "electricity_cost": 0.25,
        "electricity_sold_cost": 0.05,
        "daily_power_cost": 0.3,
        "annual_operation_cost": 50.0,
        "total_initial_cost": 12000.0,
        "replacement_cost_each": 5.0 * 500.0,
    }
    monkeypatch.setattr("breos.app_inputs.prepare_simulation_inputs", lambda cfg, resolved, deps: inputs)
    monkeypatch.setattr(projection_module, "build_costs_dict", lambda cfg, resolved: costs)

    inflation_rate = 0.03
    max_soc = 0.9
    battery_kwh = 5.0
    resolved = resolve_app_config(
        {
            "location": "porto",
            "n_modules": 10,
            "annual_consumption_kwh": 4000,
            "battery_kwh": battery_kwh,
            "projection_years": 20,
            "pv_degradation_rate": 0.005,
            "battery_eol_percentage": 0.8,
            "battery_max_soc": max_soc,
            "inflation_rate": inflation_rate,
            "sell_price_inflation": 0.0,
            "discount_rate": 0.04,
            "degradation_engine": "blast",
            "solar_position": "interval-start",
            "blast_model": "nmc811_grsi_lgmj1_4ah",
        }
    )
    cfg = resolved.cfg

    def run(*, every_frame: bool):
        # Wrap (do not mock) the real year runs to retain each year's run.
        with warnings.catch_warnings(), monkeypatch.context() as patch:
            warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
            warnings.simplefilter("ignore", BlastAgingHorizonWarning)
            if every_frame:
                keep_every_frame(patch)
            years = record_project_years(patch)
            return app_runner.run_app_simulation(resolved, deps=SimpleNamespace()), years

    artifacts, captured_years = run(every_frame=False)
    # Only the first year keeps its degradation-tracking rows; the daily SOH
    # checks below read every year's from a run that keeps them all, which
    # must otherwise be this run.
    framed_artifacts, framed_years = run(every_frame=True)
    pd.testing.assert_frame_equal(framed_artifacts.yearly_df, artifacts.yearly_df, check_exact=True)
    assert len(captured_years) == len(framed_years) == cfg["projection_years"]
    assert all(year_run.degradation_df is not None for year_run in framed_years)
    per_year_counts = [year_run.n_replacements for year_run in captured_years]
    # The economics prices each replacement at the pack's t = 0 price (ADR 0003 E4).
    per_year_costs = artifacts.yearly_df["Replacement_Cost"].tolist()
    assert per_year_costs == [count * battery_kwh * 500.0 for count in per_year_counts]

    # Multiple replacement events occur (stable minimum for this committed fixture;
    # the deterministic run currently produces 11).
    assert artifacts.total_replacements >= 5

    # Per-year counts and costs sum to the artifact totals.
    assert sum(per_year_counts) == artifacts.total_replacements
    assert sum(per_year_costs) == pytest.approx(artifacts.total_replacement_cost)

    # Replacement events match the degradation summary.
    expected_events = [
        {"year": year_idx + 1, "count": count} for year_idx, count in enumerate(per_year_counts) if count
    ]
    assert artifacts.degradation_summary["replacement_events"] == expected_events
    assert len(expected_events) >= 5

    # cost_projection replacement column carries the per-year cost inflated to
    # the instant the pack was swapped, not to a year boundary:
    # cost * (1 + inflation)^t, where t is the project time of the swap.
    cost_projection = artifacts.cost_projection
    booked_at = cost_projection["Replacement_Time_Years"].to_numpy()
    replacement_years = artifacts.yearly_df["Replacement_Cost"].to_numpy() > 0.0
    # Every replacement year has an instant, and it lies inside that year.
    np.testing.assert_array_equal(np.isfinite(booked_at), replacement_years)
    year_index = cost_projection["Year"].to_numpy() - 1
    assert np.all(booked_at[replacement_years] >= year_index[replacement_years])
    assert np.all(booked_at[replacement_years] < year_index[replacement_years] + 1)

    exponents = np.where(np.isfinite(booked_at), booked_at, year_index)
    expected_replacement_cost = artifacts.yearly_df["Replacement_Cost"].to_numpy() * (1 + inflation_rate) ** exponents
    np.testing.assert_allclose(cost_projection["Cost_Replacement"].to_numpy(), expected_replacement_cost, atol=1e-9)

    replacement_reset_energy = battery_kwh * 1000.0 * max_soc
    battery = projection_module.build_battery_config(cfg, resolved, initial_soh=100.0)
    replacement_years_seen = 0
    for year_run, framed_run in zip(captured_years, framed_years, strict=True):
        results_df = year_run.results_df
        pd.testing.assert_frame_equal(framed_run.results_df, results_df, check_exact=True)
        degradation_df = framed_run.degradation_df
        year_replacements = year_run.n_replacements
        assert framed_run.n_replacements == year_replacements

        # Ledger closes on every row of every year, including replacement rows.
        assert_energy_conservation(results_df, battery)

        if not year_replacements:
            continue
        replacement_years_seen += 1
        replacement_rows = results_df[results_df["Battery_Replaced"]]
        assert len(replacement_rows) == year_replacements

        # SOH sawtooth reset: replacement rows snap SOH and stored energy back to
        # a fresh full-health pack.
        np.testing.assert_allclose(replacement_rows["Battery_SOH"].to_numpy(), 100.0, atol=1e-6)
        np.testing.assert_allclose(replacement_rows["Battery_Energy"].to_numpy(), replacement_reset_energy, atol=1e-6)
        np.testing.assert_allclose(
            replacement_rows["Battery_Replacement_Energy_Added"].to_numpy(), replacement_reset_energy, atol=1e-6
        )

        # Engine EFC/state reset: the replacement day records a zeroed FEC and a
        # restored SOH, and the daily SOH series dips to EOL then jumps back up.
        reset_days = degradation_df[degradation_df["SOH"] >= 99.999]
        assert not reset_days.empty
        np.testing.assert_allclose(reset_days["Cumulative_FEC"].to_numpy(), 0.0, atol=1e-9)
        # SOH degrades to within ~1 point of the EOL threshold before resetting;
        # the crossing day is snapped straight to 100, so the recorded low sits
        # just above EOL.
        eol_pct = cfg["battery_eol_percentage"] * 100.0
        assert degradation_df["SOH"].min() <= eol_pct + 1.0
        assert np.diff(degradation_df["SOH"].to_numpy()).max() > 10.0

    assert replacement_years_seen >= 5


# ---------------------------------------------------------------------------
# Test 4: varying-profile split/thread equivalence
# ---------------------------------------------------------------------------


def _two_year_hourly_profile() -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    # Start at 10:00 so the year boundary (hour 8760) lands mid-morning while the
    # battery is actively charging — a genuine mid-swing split, not idle/saturated.
    idx = pd.date_range("2025-01-01 10:00", periods=2 * 8760, freq="h", tz="UTC")
    hour = idx.hour.to_numpy()
    day_of_year = idx.dayofyear.to_numpy()
    season = 0.5 + 0.5 * np.sin(2 * np.pi * (day_of_year - 80) / 365.0)
    pv = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, 1) * (2500 + 3000 * season)
    load = (
        350.0
        + 650.0 * np.exp(-(((hour - 20) % 24) ** 2) / 6.0)
        + 450.0 * np.exp(-(((hour - 7) % 24) ** 2) / 6.0)
        + 200.0
    )
    return (
        pd.Series(pv, index=idx),
        pd.DataFrame({"Load": load}, index=idx),
        pd.Series(20.0 + 8.0 * season, index=idx),
    )


@pytest.mark.parametrize(
    "blast_model",
    [
        "nca_grsi_sonymurata_2p5ah",  # sigmoid loss states
        "nmc_lto_10ah",  # capacity-gain and power loss states
    ],
)
def test_blast_split_matches_continuous_at_mid_swing_boundary(blast_model):
    pv, load, temperature = _two_year_hourly_profile()
    boundary = 8760
    config = BatteryConfig(nominal_energy_wh=8000, standby_loss_wh=0.0, enable_replacement=False)
    common = dict(
        battery_config=config,
        freq="h",
        degradation_engine="blast",
        blast_model=blast_model,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        continuous_results, *_, continuous_degradation, continuous_state = simulate_energy_balance(
            pv_dc=pv,
            houseload=load,
            temperature_series=temperature,
            return_degradation_state=True,
            **common,
        )

        year_one_results, *_, year_one_degradation, year_one_state = simulate_energy_balance(
            pv_dc=pv.iloc[:boundary],
            houseload=load.iloc[:boundary],
            temperature_series=temperature.iloc[:boundary],
            return_degradation_state=True,
            **common,
        )
        carried_energy = float(year_one_results["Battery_Energy_End"].iloc[-1])
        carried_pv_origin = float(year_one_results["Battery_PV_Origin_Energy_End"].iloc[-1])

        year_two_results, *_, year_two_degradation, year_two_state = simulate_energy_balance(
            pv_dc=pv.iloc[boundary:],
            houseload=load.iloc[boundary:],
            temperature_series=temperature.iloc[boundary:],
            initial_energy_wh=carried_energy,
            initial_pv_origin_energy_wh=carried_pv_origin,
            initial_degradation_state=year_one_state,
            return_degradation_state=True,
            **common,
        )

    # The split really occurs at a varying/mid-swing boundary, not a rail.
    soc = continuous_results["Battery_SOC_Absolute"].to_numpy()
    boundary_soc = soc[boundary]
    assert 0.15 < boundary_soc < 0.85, boundary_soc
    assert abs(soc[boundary] - soc[boundary - 1]) > 0.05
    assert abs(soc[boundary + 1] - soc[boundary]) > 0.05
    # The carried day-start anchor is the true mid-swing SoC, away from both rails.
    anchor = year_one_state["day_start_soc_absolute"]
    assert anchor == pytest.approx(soc[boundary - 1], abs=1e-12)
    assert abs(anchor - config.max_soc) > 0.05
    assert abs(anchor - config.min_soc) > 0.05

    # The first span's EFC does not depend on how long the run continues afterwards.
    year_one_efc = year_one_state["blast_engine"]["stressors"]["efc"][-1]
    assert year_one_efc > 0.0
    assert year_one_efc == pytest.approx(
        continuous_degradation["Cumulative_FEC"].iloc[len(year_one_degradation) - 1], abs=1e-12
    )

    # Final SOH matches to a tight tolerance.
    assert year_two_degradation["SOH"].iloc[-1] == pytest.approx(continuous_degradation["SOH"].iloc[-1], abs=1e-9)

    # Every current engine state / output / stressor matches (skip initial NaN
    # sentinels by comparing only the newest value of each array).
    for group_name in ("states", "outputs", "stressors"):
        continuous_group = continuous_state["blast_engine"][group_name]
        split_group = year_two_state["blast_engine"][group_name]
        assert continuous_group.keys() == split_group.keys()
        for field in continuous_group:
            continuous_value = continuous_group[field][-1]
            split_value = split_group[field][-1]
            if np.isnan(continuous_value) and np.isnan(split_value):
                continue
            assert split_value == pytest.approx(continuous_value, abs=1e-9, rel=1e-12), f"{group_name}.{field}"

    # FEC, stored energy, and PV-origin inventory all match.
    assert year_two_state["blast_engine"]["stressors"]["efc"][-1] == pytest.approx(
        continuous_state["blast_engine"]["stressors"]["efc"][-1], abs=1e-9
    )
    assert year_two_results["Battery_Energy_End"].iloc[-1] == pytest.approx(
        continuous_results["Battery_Energy_End"].iloc[-1], abs=1e-6
    )
    assert year_two_results["Battery_PV_Origin_Energy_End"].iloc[-1] == pytest.approx(
        continuous_results["Battery_PV_Origin_Energy_End"].iloc[-1], abs=1e-6
    )


def test_blast_continued_from_its_state_counts_on_from_the_carried_counters():
    # Continuing from the returned state alone, without repeating the scalar
    # counter arguments, must carry the calendar clock and the FEC total, so
    # each span reports its own FEC and the spans add up to the continuous run.
    index = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
    pv = pd.Series(([0.0] * 8 + [2500.0] * 8 + [0.0] * 8) * 2, index=index)
    load = pd.DataFrame({"Load": ([400.0] * 8 + [0.0] * 8 + [400.0] * 8) * 2}, index=index)
    temperature = pd.Series(25.0, index=index)
    common = dict(
        battery_config=BatteryConfig(nominal_energy_wh=5000, standby_loss_wh=0.0, enable_replacement=False),
        freq="h",
        degradation_engine="blast",
        blast_model="lfp_gr_250ah_prismatic",
        return_degradation_state=True,
    )

    def run(start, stop, **kwargs):
        return simulate_energy_balance(
            pv_dc=pv.iloc[start:stop],
            houseload=load.iloc[start:stop],
            temperature_series=temperature.iloc[start:stop],
            **common,
            **kwargs,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        *_, continuous = run(0, 48)
        first_results, *_, first_degradation, first = run(0, 24)
        *_, second_degradation, second = run(
            24,
            48,
            initial_degradation_state=first,
            initial_energy_wh=float(first_results["Battery_Energy_End"].iloc[-1]),
            initial_pv_origin_energy_wh=float(first_results["Battery_PV_Origin_Energy_End"].iloc[-1]),
        )

    assert second["cumulative_calendar_seconds"] == continuous["cumulative_calendar_seconds"] == 172800.0
    assert second["fec_cum"] == pytest.approx(continuous["fec_cum"], rel=1e-12)
    first_span = first_degradation["Cumulative_FEC_All_Packs"].iloc[-1]
    second_span = second_degradation["Cumulative_FEC_All_Packs"].iloc[-1]
    assert second_span == pytest.approx(continuous["fec_cum"] - first["fec_cum"], rel=1e-12)
    assert first_span + second_span == pytest.approx(continuous["fec_cum"], rel=1e-12)


# ---------------------------------------------------------------------------
# Test: a capacity-gain model whose health rises above nameplate
# ---------------------------------------------------------------------------


def test_blast_capacity_gain_above_nameplate_carries_into_the_next_year(monkeypatch):
    """nmc_lto_10ah gains capacity while it barely cycles; its health stays capped at 100 %.

    Its q passes 1.0 in the first year. Before the cap, the next projection year
    built its battery with initial_soh above 100 and BatteryConfig rejected it.
    """
    idx = pd.date_range("2025-01-01 00:00", periods=8760, freq="h", tz="UTC")
    hour = idx.hour.to_numpy()
    # A little midday PV the house uses almost entirely: the pack barely cycles.
    pv = pd.Series(np.where((hour >= 11) & (hour < 14), 600.0, 0.0), index=idx)
    load = pd.DataFrame({"Load": np.full(len(idx), 5000.0)}, index=idx)
    inputs = PreparedSimulationInputs(
        weather=pd.DataFrame(index=idx),
        dc_system_base=pv,
        load_data=load,
        temperature_series=pd.Series(22.0, index=idx),
        pv_breakdown=_pv_breakdown(pv),
    )
    monkeypatch.setattr("breos.app_inputs.prepare_simulation_inputs", lambda cfg, resolved, deps: inputs)
    resolved = resolve_app_config(
        {
            "location": "porto",
            "n_modules": 2,
            "annual_consumption_kwh": 43800,
            "battery_kwh": 1.5,
            "projection_years": 3,
            "degradation_engine": "blast",
            "solar_position": "interval-start",
            "blast_model": "nmc_lto_10ah",
        }
    )

    with warnings.catch_warnings(), monkeypatch.context() as patch:
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        keep_every_frame(patch)
        years = record_project_years(patch)
        artifacts = app_runner.run_app_simulation(resolved, deps=SimpleNamespace())

    first_year_soh = years[0].degradation_df["SOH"]
    assert first_year_soh.max() == 100.0  # capped, not 100.005
    assert len(years) == 3
    assert all(0.0 <= soh <= 100.0 for soh in artifacts.yearly_df["Battery_SOH_%"])


def test_blast_continued_above_nameplate_starts_at_nameplate():
    # A pack carried into the next span with its capacity above nameplate
    # starts that span at 100 % health. The model's own state keeps the gain.
    from breos.degradation.protocol import BlastDegradationAdapter

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        state = BlastDegradationAdapter("nmc_lto_10ah").snapshot(day_start_soc=0.5, day_start_temperature_c=25.0)
        state["blast_engine"]["outputs"]["q"][-1] = 1.002
        continued = BlastDegradationAdapter("nmc_lto_10ah", initial_state=state)

    assert continued.soh() == 1.0
    assert continued._engine.soh() == pytest.approx(1.002)

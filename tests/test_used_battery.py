"""A battery that starts below full health: its past, its first step and what the project counts."""

import numpy as np
import pandas as pd
import pytest

from breos._used_battery import used_pack
from breos.app_config import resolve_app_config
from breos.battery import (
    BatteryConfig,
    _age_one_period,
    _AgingState,
    _build_degradation_lifecycle,
    simulate_energy_balance,
)
from breos.degradation.history import BatteryHistory
from breos.projection import build_battery_config
from tests.offline_app import SCENARIOS, simulate_offline

REFERENCE_DAY = BatteryHistory()
MODEL = "naumann_lam_field_calibrated_v2"
HOME = {**SCENARIOS["native_h_battery"], "battery_kwh": 10.0, "projection_years": 2, "calendar_model": MODEL}


def _pack(soh, history=REFERENCE_DAY, **engine):
    return used_pack(soh, history, calendar_model=MODEL, **engine)


def _pack_from(state, history, resistance, engine):
    """The lifecycle and ageing state of a new pack, or of one that continues ``state``."""
    battery = BatteryConfig(nominal_energy_wh=1000.0, calendar_model=MODEL, enable_resistance_fade=resistance)
    aging = _AgingState.fresh(battery, day_start_soc=0.8, day_start_t_cell=25.0)
    if state is not None:
        aging.soh_fraction = state.get("soh_fraction", 1.0)
        aging.fec_cum = state["fec_cum"]
        aging.cumulative_cal_seconds = state["cumulative_calendar_seconds"]
        aging.resistance_growth = state["resistance_growth"]
    lifecycle, _, _ = _build_degradation_lifecycle(
        engine.get("degradation_engine", "native"),
        battery,
        battery_soh_decimal=aging.soh_fraction,
        has_battery=True,
        blast_model=engine.get("blast_model"),
        initial_degradation_state=state,
        initial_fec=aging.fec_cum,
        initial_calendar_seconds=aging.cumulative_cal_seconds,
        default_day_start_soc=0.8,
        default_day_start_t_cell=25.0,
    )

    def live(number, last=False):
        _age_one_period(aging, lifecycle, battery, history.day(number, finalize_cycles=last))

    return live, aging


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    ("soh", "history", "engine", "days"),
    [
        (0.8, REFERENCE_DAY, {}, 2116),
        # The rest days between the cycles are part of the cycles' length.
        (0.8, BatteryHistory(cycles_per_day=0.5), {}, 1812),
        (0.95, REFERENCE_DAY, {"degradation_engine": "blast", "blast_model": "nmc811_grsi_lgm50_5ah"}, None),
    ],
    ids=["native", "native-every-second-day", "blast"],
)
def test_a_used_pack_ages_on_like_one_that_lived_through_its_past(soh, history, engine, days):
    resistance = not engine
    pack = _pack(soh, history, enable_resistance_fade=resistance, **engine)
    assert days in (None, pack.days)
    # The project counts cycles from its own first state of charge and temperature.
    assert not {"native_rainflow_state", "day_start_soc_absolute"} & pack.degradation_state.keys()

    live, lived = _pack_from(None, history, resistance, engine)
    for number in range(pack.days):
        live(number, last=number == pack.days - 1)
    assert pack.soh == lived.soh_fraction >= soh
    resume, resumed = _pack_from(pack.degradation_state, history, resistance, engine)
    for number in range(pack.days, pack.days + 3):
        live(number)
        resume(number)
        assert (resumed.soh_fraction, resumed.fec_cum) == (lived.soh_fraction, lived.fec_cum)
        assert resumed.resistance_growth == lived.resistance_growth
    assert lived.soh_fraction < soh


@pytest.mark.parametrize("cycles", [0, 0.5, 1, 1.5, 2, 4])
def test_a_past_day_has_whole_cycles_from_max_soc_and_back(cycles):
    history = BatteryHistory(min_soc=0.3, max_soc=0.9, cycles_per_day=cycles)
    days = [history.day_soc(number) for number in range(4)]
    assert all(day[-1] == pytest.approx(0.9) for day in days)
    travelled = np.abs(np.diff(np.concatenate([[0.9], *days]))).sum()
    assert travelled == pytest.approx(4 * cycles * 2 * 0.6)
    if cycles >= 1:
        assert min(day.min() for day in days) == pytest.approx(0.3)


def test_an_app_run_starts_with_the_capacity_left_and_counts_only_its_own_use():
    new, used = (
        simulate_offline({**HOME, "battery_initial_soh": soh, "enable_resistance_fade": True}) for soh in (1.0, 0.8)
    )
    # 10 kWh at 80 % holds 8 kWh, and starts at the default 90 % state of charge.
    first = used._artifacts.first_year_results_df.iloc[0]
    assert first["Battery_Energy_Beginning"] == pytest.approx(7200.0, abs=1.0)

    result = used.result()["degradation"]
    assert result["initial_soh_pct"] == 80.01
    assert result["battery_history"] == {
        "requested_soh_pct": 80.0,
        "temperature": 25.0,
        "min_soc": 0.2,
        "max_soc": 0.8,
        "cycles_per_day": 1.0,
        "years": 5.8,
        "full_cycles": 1269.6,
    }
    assert "battery_history" not in new.result()["degradation"]

    # The pack's own counter holds its past; the year's use does not.
    year = used.result()["battery_degradation_history"][0]
    assert year["cumulative_fec"] == pytest.approx(1269.6 + year["fec"], abs=0.02)
    assert year["fec"] < 400.0
    # A pack of 5.8 years loses less than half of what a new one does, and starts with more resistance.
    losses = [
        app.result()["degradation"]["initial_soh_pct"] - app.result()["yearly"][0]["soh_pct"] for app in (new, used)
    ]
    assert 0.0 < losses[1] < losses[0] / 2
    assert year["resistance_growth_pct"] > new.result()["battery_degradation_history"][0]["resistance_growth_pct"]


def test_a_used_pack_is_replaced_by_a_new_one():
    stored = {"cycles_per_day": 0.0, "temperature": 35.0}
    result = simulate_offline({**HOME, "battery_initial_soh": 0.71, "battery_history": stored}).result()
    past = result["degradation"]["battery_history"]
    assert (past["full_cycles"], past["temperature"]) == (0.0, 35.0)
    (event,) = result["battery_end_of_life_events"]
    assert (event["year"], event["action"]) == (1, "replaced")
    assert result["yearly"][0]["soh_pct"] > 90.0
    # A new pack's first year, not the used pack's age, sets the health at the end.
    assert result["battery_degradation_history"][1]["cumulative_fec"] < 600.0


def _run(days, pack, *, eol=0.5, replacement=None, engine=None, resistance=False, temperature=20.0):
    """The results and the ageing state of ``days`` equal sunny days for a home that starts with ``pack``."""
    index = pd.date_range("2025-01-01", periods=24 * days, freq="h", tz="UTC")
    sun = np.tile(np.r_[np.zeros(8), np.full(8, 3000.0), np.zeros(8)], days)
    # The battery is warm from its discharge in the last hour of each day.
    load = np.tile(np.r_[np.full(16, 700.0), np.zeros(7), 2000.0], days)
    battery = BatteryConfig(
        nominal_energy_wh=5000.0,
        initial_soh=pack.soh * 100.0,
        eol_percentage=eol,
        calendar_model=MODEL,
        enable_resistance_fade=resistance,
        replacement_state=None if replacement is None else replacement.degradation_state,
    )
    return simulate_energy_balance(
        pd.Series(sun, index=index),
        pd.DataFrame({"Load": load}, index=index),
        battery,
        freq="h",
        temperature_series=pd.Series(temperature, index=index),
        initial_degradation_state=dict(pack.degradation_state),
        return_degradation_state=True,
        **(engine or {}),
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "engine",
    [{}, {"degradation_engine": "blast", "blast_model": "nmc811_grsi_lgm50_5ah"}],
    ids=["native", "blast"],
)
def test_a_used_replacement_runs_on_like_a_project_that_starts_with_it(engine):
    resistance = not engine
    worn, used = (_pack(soh, enable_resistance_fade=resistance, **engine) for soh in (0.9, 0.95))
    # The worn pack is at its threshold after the first day, and is replaced in that day's last hour.
    swapped = _run(20, worn, eol=worn.soh, replacement=used, engine=engine, resistance=resistance)[0]
    started = _run(19, used, engine=engine, resistance=resistance)[0]
    assert swapped["Battery_Replaced"].tolist() == [False] * 23 + [True] + [False] * (19 * 24)

    swap = swapped.iloc[23]
    assert swap["Battery_SOH"] == used.soh * 100.0
    # The old battery ran warm in that hour; the new one starts at the temperature around it.
    assert swap["T_cell"] > 20.5
    assert swap["Battery_Replacement_Energy_Added"] == pytest.approx(5000.0 * used.soh * 0.9)
    assert swap["Battery_PV_Origin_Energy_End"] == swap["Battery_Grid_Origin_Energy_End"] == 0.0
    for column in ("Battery_SOH", "Battery_Energy", "Import_From_Grid", "PV_DC_Curtailed"):
        np.testing.assert_allclose(swapped[column].to_numpy()[24:], started[column].to_numpy(), rtol=1e-12)


BLAST = {"degradation_engine": "blast", "blast_model": "nmc811_grsi_lgm50_5ah"}


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_new_battery_starts_at_the_temperature_of_the_hour_of_the_swap():
    worn, used = _pack(0.9, **BLAST), _pack(0.95, **BLAST)
    hourly = np.arange(10.0, 34.0)
    *_, state = _run(1, worn, eol=worn.soh, replacement=used, engine=BLAST, temperature=hourly)
    assert state["day_start_temperature_c"] == hourly[-1]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    ("past", "change", "engine", "message"),
    [
        ({}, {}, BLAST, "must hold a 'blast' degradation state"),
        (BLAST, {}, {}, "must hold a 'native' degradation state"),
        ({}, {"calendar_model": "naumann"}, {}, "replacement battery calendar model"),
        (BLAST, {}, {**BLAST, "blast_model": "nmc_lto_10ah"}, "does not match 'nmc_lto_10ah'"),
    ],
    ids=["native-in-blast", "blast-in-native", "calendar-model", "blast-model"],
)
def test_a_replacement_from_another_ageing_model_is_refused(past, change, engine, message):
    """Refused before the run, although this battery never reaches its threshold."""
    state = {**_pack(0.95, **past).degradation_state, **change}
    index = pd.date_range("2025-01-01", periods=24, freq="h", tz="UTC")
    with pytest.raises(ValueError, match=message):
        simulate_energy_balance(
            pd.Series(0.0, index=index),
            pd.DataFrame({"Load": 700.0}, index=index),
            BatteryConfig(nominal_energy_wh=5000.0, calendar_model=MODEL, replacement_state=state),
            freq="h",
            **engine,
        )


def test_a_replacement_keeps_its_efficiency_when_resistance_fade_is_off():
    worn, used = (_pack(soh, enable_resistance_fade=True) for soh in (0.9, 0.95))
    assert used.degradation_state["resistance_growth"] > 0.0
    swapped = _run(5, worn, eol=worn.soh, replacement=used)[0]
    started = _run(4, used)[0]
    np.testing.assert_allclose(swapped["Import_From_Grid"].to_numpy()[24:], started["Import_From_Grid"], rtol=1e-12)


def test_the_replacement_state_leaves_positional_calls_alone():
    battery = BatteryConfig(5000.0, 100.0, 0.7, 0.9, 0.1, 0.95, 0.95, 0.0, True, True, 0.0, 0, "keep", "naumann")
    assert (battery.calendar_model, battery.replacement_state) == ("naumann", None)


def test_a_built_battery_does_not_share_its_replacement_with_other_runs():
    resolved = resolve_app_config(USED_AGAIN)
    first, second = (build_battery_config(resolved.cfg, resolved, initial_soh=100.0) for _ in range(2))
    first.replacement_state["soh_fraction"] = 1.0
    assert second.replacement_state["soh_fraction"] == pytest.approx(0.8, abs=1e-3)


USED_AGAIN = {
    **HOME,
    "battery_initial_soh": 0.71,
    "battery_replacement_soh": 0.8,
    "battery_replacement_cost": 1800.0,
}


def test_a_used_replacement_is_priced_and_valued_as_a_used_one():
    app = simulate_offline({**USED_AGAIN, "terminal_value": {"basis": "battery_health_fraction"}})
    result = app.result()
    with pytest.raises(ValueError, match="needs 'battery_replacement_cost'"):
        app.revalue({"battery_replacement_cost": None})
    with pytest.raises(TypeError, match="'terminal_value' must be a table"):
        app.revalue({"terminal_value": "battery_health_fraction"})
    replacement = result["degradation"]["battery_replacement"]
    assert (replacement["soh_pct"], replacement["years"], replacement["full_cycles"]) == (80.01, 5.8, 1269.6)
    assert result["battery_replacement_cost_t0_prices"] == 1800.0

    # The project's own use leaves the past of both packs out.
    first, last = result["battery_degradation_history"]
    assert max(first["fec"], last["fec"]) < 400.0
    assert last["cumulative_fec"] > 1269.6 + last["fec"]

    value = result["provenance"]["terminal_value"]
    assert value["replacement_cost_each_t0_prices"] == 1800.0
    fraction = (value["final_soh_fraction"] - 0.7) / (0.8 - 0.7)
    assert 0.0 < fraction < 1.0
    assert value["health_fraction"] == pytest.approx(fraction)
    assert result["terminal_health_credit"] == pytest.approx(
        fraction * value["replacement_pack_price_year_t"], abs=0.01
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_used_blast_replacement_adds_the_warnings_of_its_past():
    config = {
        **SCENARIOS["blast_h_battery"],
        "projection_years": 2,
        "battery_eol_percentage": 0.955,
        "battery_replacement_soh": 0.96,
        "battery_replacement_cost": 900.0,
    }
    result = simulate_offline(config).result()["degradation"]
    assert result["replacement_events"]
    assert (result["initial_soh_pct"], result["battery_replacement"]["soh_pct"]) == (100.0, 96.0)
    codes = [warning["code"] for warning in result["experimental_range_warnings"]]
    assert codes.count("battery_history.experimental_range.dod") == 1


@pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastAgingHorizonWarning")
def test_a_blast_pack_reports_what_its_past_did_outside_the_tested_range():
    config = {**SCENARIOS["blast_h_battery"], "projection_years": 1, "battery_initial_soh": 0.9}
    with pytest.warns(match="In the battery's past: .*dod range"):
        result = simulate_offline(config).result()["degradation"]
    assert result["initial_soh_pct"] == 90.0
    assert result["final_soh_pct"] < 90.0
    codes = {warning["code"] for warning in result["experimental_range_warnings"]}
    assert "battery_history.experimental_range.dod" in codes


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"battery_initial_soh": 0.7}, r"'battery_initial_soh' \(0.7\) must be above 'battery_eol_percentage' \(0.7\)"),
        ({"battery_initial_soh": 80}, "battery_initial_soh"),
        (
            {"battery_replacement_soh": 0.7, "battery_replacement_cost": 1.0},
            "'battery_replacement_soh' .* must be above",
        ),
        ({"battery_replacement_soh": 0.8}, "needs 'battery_replacement_cost'"),
        (
            {
                "battery_replacement_soh": 0.8,
                "battery_replacement_cost": 1800.0,
                "battery_coupling": "ac",
                "battery_inverter_efficiency": 0.96,
                "terminal_value": {"basis": "battery_health_fraction"},
            },
            "needs 'battery_inverter_lifetime_years'",
        ),
        ({"battery_history": {"temperature": 30}}, "needs 'battery_initial_soh' or 'battery_replacement_soh' below 1"),
        ({"battery_initial_soh": 0.8, "battery_history": {"max_soc": 0.1}}, "must be below 'battery_history.max_soc'"),
        ({"battery_initial_soh": 0.8, "battery_history": {"cycles_per_day": 5}}, "cycles_per_day"),
        (
            {
                "battery_initial_soh": 0.8,
                "degradation_engine": "blast",
                "blast_model": "lmo_gr_nissanleaf_66ah_2nd",
            },
            "already starts as a used battery",
        ),
    ],
)
def test_a_start_that_makes_no_sense_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        resolve_app_config({**HOME, **changes})


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_health_that_the_past_never_reaches_is_refused():
    with pytest.raises(ValueError, match=r"not reached within 40 years .*\[battery_history\]"):
        _pack(0.8, degradation_engine="blast", blast_model="nmc_lto_10ah")


def test_a_health_reached_on_the_last_day_allowed_is_accepted():
    stored = BatteryHistory(temperature=5.0, max_soc=0.5, cycles_per_day=0.0)
    assert (_pack(0.7920511806129139, stored).days, _pack(0.7920511806129139, stored).soh) == (
        14600,
        0.7920511806129139,
    )


def test_a_numpy_start_does_not_change_a_later_run():
    numpy_value = resolve_app_config({**HOME, "battery_initial_soh": np.float32(0.875)}).cfg["battery_initial_soh"]
    assert type(numpy_value) is float

"""A battery that starts below full health: its past, its first step and what the project counts."""

import numpy as np
import pytest

from breos._used_battery import used_pack
from breos.app_config import resolve_app_config
from breos.battery import BatteryConfig, _age_one_period, _AgingState, _build_degradation_lifecycle
from breos.degradation.history import STEPS_PER_DAY, BatteryHistory
from breos.degradation.protocol import DegradationDay
from tests.offline_app import SCENARIOS, simulate_offline

REFERENCE_DAY = BatteryHistory()
MODEL = "naumann_lam_field_calibrated_v2"
HOME = {**SCENARIOS["native_h_battery"], "battery_kwh": 10.0, "projection_years": 2}


def _pack(soh, history=REFERENCE_DAY, **engine):
    return used_pack(soh, history, calendar_model=MODEL, **engine)


def _day(history, number):
    steps = np.arange(1, STEPS_PER_DAY + 1)
    return DegradationDay(
        soc=history.day_soc(number),
        time_ticks=(number * STEPS_PER_DAY + steps) * 900,
        ticks_per_second=1.0,
        temperature_c=np.full(STEPS_PER_DAY, history.temperature),
        step_seconds=900.0,
        start_soc=history.max_soc,
        start_temperature_c=history.temperature,
    )


def _pack_from(state, resistance, engine):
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
    return lambda number: _age_one_period(aging, lifecycle, battery, _day(REFERENCE_DAY, number)), aging


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    ("soh", "engine", "days"),
    [
        (0.8, {}, 2116),
        (0.95, {"degradation_engine": "blast", "blast_model": "nmc811_grsi_lgm50_5ah"}, None),
    ],
    ids=["native", "blast"],
)
def test_a_used_pack_ages_on_like_one_that_lived_through_its_past(soh, engine, days):
    resistance = not engine
    pack = _pack(soh, enable_resistance_fade=resistance, **engine)
    if days is not None:
        assert (pack.days, round(pack.soh, 5)) == (days, 0.80005)
    # The project counts cycles from its own first state of charge and temperature.
    assert not {"native_rainflow_state", "day_start_soc_absolute"} & pack.degradation_state.keys()
    live, lived = _pack_from(None, resistance, engine)
    for number in range(pack.days):
        live(number)
    assert pack.soh == lived.soh_fraction >= soh
    resume, resumed = _pack_from(pack.degradation_state, resistance, engine)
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
        ({"battery_history": {"temperature": 30}}, "needs 'battery_initial_soh' below 1"),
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

"""A projection restarted from a saved year is the full run, bit for bit."""

import json
import pickle
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from breos.battery import BatteryConfig, align_simulation_inputs
from breos.projection import ProjectionYear, horizon_restart_year, project_years, restart_year
from tests.backend_parity import BACKENDS
from tests.controller_cases import _scenario

OLD_YEARS, NEW_YEARS = 6, 9
SCENARIO = _scenario("2025-06-01", 96, "h", "Europe/Lisbon")
BLAST = {"degradation_engine": "blast", "blast_model": "nmc111_gr_sanyo_2ah"}
# Four-day years: these packs cross every second year or so, and EVERY_DAY at every close.
NATIVE_EOL, BLAST_EOL, EVERY_DAY = 0.9955, 0.975, 0.99999

pytestmark = pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")


def _project(years, *, battery, summary=False, backend="python", engine=None, **kwargs):
    pv, load, temperature = SCENARIO.pv, SCENARIO.load, SCENARIO.temperature
    aligned = align_simulation_inputs(pv, load, temperature, freq="h")

    def year_inputs(year_idx):
        factor = 0.99**year_idx
        if summary:
            return ProjectionYear(factor, aligned=aligned.scaled(pv_factor=factor))
        return ProjectionYear(factor, pv_dc=pv * factor, houseload=load, temperature_series=temperature)

    return project_years(
        years,
        year_inputs,
        battery_config=lambda soh: BatteryConfig(
            nominal_energy_wh=5000.0, initial_soh=soh, calendar_model="naumann_lam_field_calibrated_v2", **battery
        ),
        freq="h",
        has_battery=True,
        execution_backend=backend,
        tariff=SCENARIO.tariff,
        instructions=SCENARIO.instructions,
        record_period_energy=True,
        **(engine or {}),
        **kwargs,
    )


def _saved(run):
    """What the run saves and ends with, as text that keeps every bit of a float, NaN included."""
    ends = (asdict(run.restart_record), asdict(run.carry), run.total_replacements, len(run.year_instructions))
    return json.dumps(ends, default=lambda value: value.tolist())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("summary", [False, True], ids=["step-table", "summary"])
@pytest.mark.parametrize(
    ("engine", "battery", "restart_year"),
    [
        ({}, {"eol_percentage": NATIVE_EOL}, 6),
        ({}, {"eol_percentage": EVERY_DAY, "replacement_min_remaining_years": 2.0}, 5),
        (BLAST, {"eol_percentage": BLAST_EOL, "enable_resistance_fade": False}, 6),
        (BLAST, {"eol_percentage": EVERY_DAY, "allow_terminal_replacement": False}, 6),
        (BLAST, {"eol_percentage": EVERY_DAY, "replacement_min_remaining_years": 1.5}, 5),
    ],
    ids=["native", "native-whole-minimum", "blast", "blast-no-terminal", "blast-fractional-minimum"],
)
def test_a_longer_horizon_from_a_saved_year_is_the_full_run(engine, battery, restart_year, summary, backend):
    common = {"battery": battery, "engine": engine, "summary": summary, "backend": backend, "record_restart": True}
    short = _project(OLD_YEARS, **common)
    full = _project(NEW_YEARS, **common)
    assert horizon_restart_year(OLD_YEARS, battery.get("replacement_min_remaining_years", 0.0)) == restart_year
    # The saved record leaves the process that made it.
    record = pickle.loads(pickle.dumps(short.restart_record))
    restarted = _project(NEW_YEARS, **common, restart_from=(record, restart_year))

    pd.testing.assert_frame_equal(restarted.yearly_df, full.yearly_df, check_exact=True)
    pd.testing.assert_frame_equal(restarted.period_energy, full.period_energy, check_exact=True)
    assert _saved(restarted) == _saved(full)
    assert full.total_replacements > 0
    # The first simulated year is not reported as the project's first.
    assert restarted.first_year_results_df is None
    # One year later would be too late: the horizon already changed this year.
    # A BLAST year without a skipped swap has no open cycles to count, so it does not differ.
    if engine != BLAST or battery["eol_percentage"] == EVERY_DAY:
        row = restart_year - 1
        assert not short.yearly_df.iloc[row].equals(full.yearly_df.iloc[row])


KEPT = {"eol_percentage": NATIVE_EOL, "enable_replacement": False}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("engine", "old_rule", "new_rule", "years", "first_year"),
    [
        ({}, {"eol_percentage": 0.993}, {"eol_percentage": NATIVE_EOL}, OLD_YEARS, 2),
        ({}, {"eol_percentage": NATIVE_EOL}, {"eol_percentage": 0.993}, NEW_YEARS, 2),
        ({}, KEPT, {"eol_percentage": NATIVE_EOL}, NEW_YEARS, 2),
        ({}, KEPT, {**KEPT, "skipped_replacement_action": "retire"}, OLD_YEARS, 2),
        # The new minimum skips the swaps of years 4 and 6 only, but a rule is not compared event by event.
        (
            {},
            {"eol_percentage": NATIVE_EOL},
            {"eol_percentage": NATIVE_EOL, "replacement_min_remaining_years": 2.5},
            6,
            2,
        ),
        ({}, {"eol_percentage": 0.95}, {"eol_percentage": 0.96}, OLD_YEARS, OLD_YEARS),
        # Three days stand for a year here, and the pack's age counts days: never old enough, yet counted as if.
        ({}, {"eol_percentage": 0.95}, {"eol_percentage": 0.95, "lifetime_years": 2}, NEW_YEARS, 2),
        (BLAST, {"eol_percentage": 0.965}, {"eol_percentage": BLAST_EOL}, NEW_YEARS, 2),
        (BLAST, {"eol_percentage": BLAST_EOL}, {"eol_percentage": 0.965}, OLD_YEARS, 2),
    ],
    ids=[
        "stricter",
        "looser",
        "replaced",
        "retired",
        "minimum",
        "not-reached",
        "age",
        "blast-stricter",
        "blast-looser",
    ],
)
def test_another_end_of_life_rule_from_a_saved_year_is_the_full_run(
    engine, old_rule, new_rule, years, first_year, backend
):
    common = {"engine": engine, "summary": True, "backend": backend, "record_restart": True}
    old = _project(OLD_YEARS, battery=old_rule, **common)
    full = _project(years, battery=new_rule, **common)
    minimum = new_rule.get("replacement_min_remaining_years", 0.0)
    rule = {"min_remaining_years": minimum, "eol_percentage": new_rule["eol_percentage"]}
    rule["lifetime_years"] = new_rule.get("lifetime_years")
    assert restart_year(old.restart_record, **rule, new_end_of_life_rule=True) == first_year
    restarted = _project(years, battery=new_rule, **common, restart_from=(old.restart_record, first_year))
    assert _saved(restarted) == _saved(full)
    pd.testing.assert_frame_equal(restarted.yearly_df, full.yearly_df, check_exact=True)


def test_a_threshold_that_a_year_just_reaches_counts():
    old = _project(OLD_YEARS, battery={"eol_percentage": 0.95}, record_restart=True).restart_record
    # From the percentage, so rounding decides whether the check of year 3 reaches this threshold or just misses it.
    eol = {"eol_percentage": old.lowest_soh_pct[2] / 100.0}
    assert restart_year(old, min_remaining_years=0.0, **eol, new_end_of_life_rule=True) == 3
    # The battery holds a double, so a threshold with more digits must not miss a year that it reaches.
    lower = np.longdouble(eol["eol_percentage"]) - 0.49 * np.spacing(eol["eol_percentage"])
    assert float(lower) == eol["eol_percentage"]
    assert restart_year(old, min_remaining_years=0.0, eol_percentage=lower, new_end_of_life_rule=True) == 3
    full = _project(OLD_YEARS, battery=eol, record_restart=True)
    assert _saved(_project(OLD_YEARS, battery=eol, record_restart=True, restart_from=(old, 3))) == _saved(full)


def test_a_restart_in_year_one_keeps_its_first_year_table():
    common = {"battery": {"eol_percentage": NATIVE_EOL}, "record_restart": True}
    full = _project(2, **common)
    restarted = _project(2, **common, restart_from=(full.restart_record, 1))
    pd.testing.assert_frame_equal(restarted.first_year_results_df, full.first_year_results_df, check_exact=True)


# As a last year, the first pack would close its open cycles, and the second would not be replaced.
@pytest.mark.parametrize("eol", [NATIVE_EOL, EVERY_DAY])
def test_year_one_alone_is_the_first_of_all_the_years(eol):
    battery = {"eol_percentage": eol, "allow_terminal_replacement": False}
    full, alone = _project(3, battery=battery), _project(3, battery=battery, only_first_year=True)
    pd.testing.assert_frame_equal(alone.first_year_results_df, full.first_year_results_df, check_exact=True)
    assert len(alone.yearly_df) == 1 and alone.yearly_df.iloc[0].equals(full.yearly_df.iloc[0])


def test_the_lowest_health_is_read_before_a_swap():
    run = _project(4, battery={"eol_percentage": NATIVE_EOL}, record_restart=True)
    lowest = run.restart_record.lowest_soh_pct
    replaced = {event["year"]: event["soh_pct"] for event in run.end_of_life_events}
    assert replaced and len(replaced) < 4
    for year, soh_pct in enumerate(lowest, start=1):
        assert soh_pct == replaced.get(year, run.yearly_df["Battery_SOH_%"].iloc[year - 1])


def test_what_a_restart_cannot_hold_is_refused():
    battery = {"eol_percentage": NATIVE_EOL}
    record = _project(2, battery=battery, record_restart=True).restart_record
    with pytest.raises(ValueError, match="with economic replacement"):
        _project(2, battery=battery, record_restart=True, boundaries=[])
    with pytest.raises(ValueError, match="cannot restart in year 3: the record holds 2 years"):
        _project(4, battery=battery, restart_from=(record, 3))

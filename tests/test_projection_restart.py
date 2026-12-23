"""A projection restarted from a saved year is the full run, bit for bit."""

import json
import pickle
from dataclasses import asdict

import pandas as pd
import pytest

from breos.battery import BatteryConfig, align_simulation_inputs
from breos.projection import ProjectionYear, horizon_restart_year, project_years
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
        battery_config=lambda soh: BatteryConfig(nominal_energy_wh=5000.0, initial_soh=soh, **battery),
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

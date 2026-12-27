"""End-of-life events: when the battery crossed its threshold, what was done and why (ADR 0003 E11).

The final state of health does not say whether a pack was replaced late or
kept below its threshold. Every crossing is therefore recorded, with the
action (``"replaced"`` or ``"kept"``), the reason and the health at the
crossing, and reported by App, Monte Carlo and the projected optimizer. The
events add fields only: every existing value is unchanged.
"""

from __future__ import annotations

import pandas as pd
import pytest

from breos.battery import (
    EndOfLifeEvent,
)
from breos.economics import replacement_booking_time
from breos.montecarlo import MonteCarloSettings, run_montecarlo
from tests.test_replacement_min_remaining_years import YEAR_STEPS, _project
from tests.test_terminal_replacement import (
    EVERY_PERIOD_EOL,
    _app,
    _mc_config,
    _replaced_steps,
    _require_numba,
    _run,
)


def _events(run) -> tuple[EndOfLifeEvent, ...]:
    return tuple(EndOfLifeEvent.from_record(record) for record in run[4].attrs["end_of_life_events"])


# -- one span -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config,reason",
    [
        ({"replacement_min_remaining_years": 0.25}, "min_remaining_years"),
        ({"allow_terminal_replacement": False}, "terminal_period"),
        # A positive minimum also skips the final period; it is named first.
        ({"replacement_min_remaining_years": 0.25, "allow_terminal_replacement": False}, "min_remaining_years"),
    ],
)
def test_a_skipped_swap_is_a_kept_event_with_its_reason(config, reason):
    run = _run(96, eol_percentage=EVERY_PERIOD_EOL, **config)
    events = _events(run)

    assert _replaced_steps(run) == [23, 47, 71]
    assert [(event.step, event.action) for event in events] == [
        (23, "replaced"),
        (47, "replaced"),
        (71, "replaced"),
        (95, "kept"),
    ]
    assert events[-1].reason == reason
    assert events[-1].soh_pct == run[4]["SOH"].iloc[-1] <= 100.0 * EVERY_PERIOD_EOL


def test_a_kept_pack_crosses_once():
    # Replacement off: the pack crosses on the first close and stays below.
    run = _run(96, eol_percentage=EVERY_PERIOD_EOL, enable_replacement=False)
    assert [(event.step, event.action, event.reason) for event in _events(run)] == [
        (23, "kept", "replacement_disabled")
    ]
    # A one-year minimum on a one-year span skips every close; only the first records.
    guarded = _run(96, eol_percentage=EVERY_PERIOD_EOL, replacement_min_remaining_years=1.0)
    assert [(event.step, event.action, event.reason) for event in _events(guarded)] == [
        (23, "kept", "min_remaining_years")
    ]


def test_a_degradation_frame_with_a_crossing_writes_to_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    run = _run(96, eol_percentage=EVERY_PERIOD_EOL, replacement_min_remaining_years=0.6)
    run[4].to_parquet(tmp_path / "degradation.parquet")
    assert pd.read_parquet(tmp_path / "degradation.parquet").attrs == run[4].attrs


def test_python_and_numba_record_the_same_events():
    _require_numba()
    config = {"eol_percentage": EVERY_PERIOD_EOL, "replacement_min_remaining_years": 0.6}
    assert _events(_run(96, backend="numba", **config)) == _events(_run(96, **config))


# -- the projection ---------------------------------------------------------------------


def test_a_kept_pack_is_not_reported_again_by_the_next_years():
    run = _project(1.5, years=3)
    events = run.end_of_life_events

    assert run.yearly_df["Replacements"].tolist() == [3, 1, 0]
    assert [(event["year"], event["action"]) for event in events] == [
        (1, "replaced"),
        (1, "replaced"),
        (1, "replaced"),
        (2, "replaced"),
        (2, "kept"),
    ]
    assert events[-1]["reason"] == "min_remaining_years"
    assert events[-1]["time_years"] == 1.0 + 48 / YEAR_STEPS
    # A replaced crossing's time is the booked replacement time.
    assert events[3]["time_years"] == float(replacement_booking_time([2], [24 / YEAR_STEPS], [True])[0])


def test_frames_summaries_and_numba_report_the_same_events():
    frames = _project(1.5)
    assert _project(1.5, aligned=True).end_of_life_events == frames.end_of_life_events
    _require_numba()
    assert _project(1.5, backend="numba").end_of_life_events == frames.end_of_life_events


# -- App, Monte Carlo and the optimizer ------------------------------------------------


def test_app_lists_every_crossing_and_repeats_the_first():
    result = _app(battery_replacement_min_remaining_years=1).result()
    events = result["battery_end_of_life_events"]

    # Year 1 swaps at all 365 closes; year 2 keeps the pack from its first close.
    assert len(events) == 366
    assert {event["action"] for event in events[:365]} == {"replaced"}
    assert events[-1] | {"soh_pct": None} == {
        "year": 2,
        "time_years": round(1.0 + 24 / 8760, 4),
        "date": "2026-01-01",
        "action": "kept",
        "reason": "min_remaining_years",
        "soh_pct": None,
    }
    assert events[-1]["soh_pct"] < 100.0 * EVERY_PERIOD_EOL
    assert result["battery_first_end_of_life_years"] == events[0]["time_years"] == round(24 / 8760, 4)
    assert result["battery_first_end_of_life_action"] == "replaced"
    assert result["battery_first_end_of_life_reason"] == "end_of_life"
    assert result["battery_first_end_of_life_soh_pct"] == events[0]["soh_pct"]


def test_monte_carlo_reports_each_trajectorys_first_crossing(tmp_path, write_multiyear_weather):
    weather = write_multiyear_weather(tmp_path / "multi.csv")
    settings = MonteCarloSettings(weather_file=str(weather), n_runs=2, years_per_run=2, seed=7)

    config = _mc_config(battery_eol_percentage=EVERY_PERIOD_EOL, battery_replacement_min_remaining_years=0)
    crossing = run_montecarlo(config, settings).runs
    assert (crossing["first_end_of_life_years"] == 24 / 8760).all()
    assert (crossing["first_end_of_life_action"] == "replaced").all()
    assert (crossing["first_end_of_life_reason"] == "end_of_life").all()
    assert (crossing["first_end_of_life_soh_pct"] <= 100.0 * EVERY_PERIOD_EOL).all()

    none = run_montecarlo(_mc_config(), settings).runs
    assert none["first_end_of_life_years"].isna().all() and none["first_end_of_life_soh_pct"].isna().all()
    assert none["first_end_of_life_action"].isna().all()

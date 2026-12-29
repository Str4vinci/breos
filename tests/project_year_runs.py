"""Each per-step project year as the projection loop runs it, for tests that read a year's steps.

The loop runs every year through ``_simulate_core`` and reduces it from the
core's arrays with ``_build_simulation_summary``; only the first project year
also builds a per-step frame. :func:`record_project_years` spies on both names
in ``breos.projection`` and keeps one :class:`ProjectYearRun` per year, in
project order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pytest

import breos.projection as projection_module


@dataclass(frozen=True)
class ProjectYearRun:
    """One project year's keyword arguments and what its run produced."""

    kwargs: dict[str, Any]
    results_df: pd.DataFrame
    n_replacements: int
    end_of_life_records: list[dict[str, Any]]
    degradation_state: dict[str, Any]
    controller_carry: Any
    controller_instructions: Any
    # The year's degradation-tracking rows; None on a year reduced from the
    # core, which keeps none.
    degradation_df: pd.DataFrame | None


def _step_frame(core: Any) -> pd.DataFrame:
    """The core's step buffers as a results frame; a PV-only summary's buffers have no ``to_frame``."""
    if hasattr(core.buffers, "to_frame"):
        return core.buffers.to_frame(core.rng)
    return pd.DataFrame({"Datetime": core.rng, **core.buffers.columns})


def record_project_years(patch: pytest.MonkeyPatch) -> list[ProjectYearRun]:
    """Spy on the projection loop's per-step year paths; returns the list each year is appended to."""
    runs: list[ProjectYearRun] = []
    core_run = projection_module._simulate_core
    summarize = projection_module._build_simulation_summary
    pending: dict[int, dict[str, Any]] = {}

    def recording_core(**kwargs):
        core = core_run(**kwargs)
        pending[id(core)] = kwargs
        return core

    def recording_summary(core, **kwargs):
        summary = summarize(core, **kwargs)
        runs.append(
            ProjectYearRun(
                kwargs=pending.pop(id(core)),
                results_df=_step_frame(core),
                n_replacements=summary.n_replacements,
                end_of_life_records=[event.to_record() for event in summary.end_of_life_events],
                degradation_state=summary.final_degradation_state,
                controller_carry=core.controller_carry,
                controller_instructions=core.controller_instructions,
                degradation_df=pd.DataFrame(core.degradation_tracking) if core.degradation_tracking else None,
            )
        )
        return summary

    patch.setattr(projection_module, "_simulate_core", recording_core)
    patch.setattr(projection_module, "_build_simulation_summary", recording_summary)
    return runs


def keep_every_frame(patch: pytest.MonkeyPatch) -> None:
    """Make the projection loop build every year's per-step frames, as it did for all years before.

    Test-only: production keeps the first year's frame only. Use it for a
    check that needs a later year's degradation-tracking rows, which a year
    reduced from the core does not keep, and compare that run with the real
    one so the check still speaks for the production path.
    """
    run_frame_year = projection_module._run_frame_year

    def framed(*args, **kwargs):
        return run_frame_year(*args, **{**kwargs, "keep_frame": True})

    patch.setattr(projection_module, "_run_frame_year", framed)

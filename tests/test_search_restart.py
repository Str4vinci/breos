"""A search continued from its restart file is the uninterrupted one, and an extended one its designs scored anew."""

import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymoo")

from breos import optimization  # noqa: E402
from breos._restart_file import RestartFile  # noqa: E402
from breos.load_profiles import load_profile  # noqa: E402
from breos.optimization import extend_search_horizon, optimize_system_multi_objective  # noqa: E402
from tests.backend_parity import needs_numba  # noqa: E402

RUN = {"pop_size": 4, "n_gen": 3, "seed": 2}
CONFIG = {
    "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "UTC"},
    "constraints": {"budget": 100000.0, "max_area_m2": 100.0, "max_modules": 12, "max_battery_kwh": 4.0},
    "simulation": {"resolution": "h", "years_projection": 3},
    "optimization": {"pareto_front": "all_evaluated", "polish": "battery"},
}
# Years 2 and 3 run again for the first: a swap in year 2 would leave less than 1.5 years.
NATIVE = {"eol_percentage": 0.96, "replacement_min_remaining_years": 1.5}
USED = {
    "replacement_min_remaining_years": 1.0,
    "initial_soh": 0.71,
    "replacement_soh": 0.8,
    "replacement_cost_per_kwh": 150.0,
    "history": {"temperature": 30.0},
}
BLAST = {
    "degradation_engine": "blast",
    "blast_model": "nmc111_gr_sanyo_2ah",
    "eol_percentage": 0.88,
    "replacement_min_remaining_years": 1.0,
}

pytestmark = pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")


def _load():
    return load_profile("demandlib_h0", 3500, start_date="2023-01-01", timezone="UTC")


@pytest.fixture
def inputs(synthetic_weather):
    return synthetic_weather, _load()


def _search(inputs, path=None, *, n_procs=1, run=RUN, **tables):
    return optimize_system_multi_objective(*inputs, {**CONFIG, **tables}, n_procs=n_procs, restart_file=path, **run)


def _assert_same_search(continued, full, n_saved):
    for table in ("pareto", "evaluated"):
        pd.testing.assert_frame_equal(continued.details[table], full.details[table], check_exact=True)
    assert continued.details["evaluation_counts"] == {
        **full.details["evaluation_counts"],
        "from_restart_file": n_saved,
    }
    assert continued.iterations == full.iterations
    assert continued.details["provenance"] == full.details["provenance"]


@pytest.mark.parametrize(
    ("tables", "n_procs"),
    [
        ({"battery": NATIVE}, 2),
        # Without Numba one case is enough here: a restart does not depend on the backend.
        pytest.param({"battery": BLAST, "optimization": {}}, 1, marks=needs_numba),
        pytest.param({"battery": USED}, 1, marks=needs_numba),
    ],
    ids=["native-polished-workers", "blast-serial", "used"],
)
def test_an_interrupted_search_continues_as_the_uninterrupted_one(inputs, tmp_path, monkeypatch, tables, n_procs):
    path = tmp_path / "search.db"
    full = _search(inputs, **tables)
    evaluated = full.details["evaluated"]
    assert evaluated["Projected_Total_Replacements"].max() > 0
    # Polish reaches a design without a battery.
    assert evaluated["Battery_kWh"].min() == (1 if tables["battery"] is BLAST else 0)

    batches = []
    write = RestartFile.write

    def interrupted(file, packed, used):
        if len(batches) == 2:
            raise KeyboardInterrupt
        batches.append(len(packed))
        write(file, packed, used)

    path.touch()  # As a search that stopped while it made the file.
    with monkeypatch.context() as patch:
        patch.setattr(RestartFile, "write", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _search(inputs, path, **tables, n_procs=n_procs)
    assert 0 < sum(batches) < len(evaluated)

    _assert_same_search(_search(inputs, path, **tables, n_procs=n_procs), full, sum(batches))
    # Now every design is in the file, and one process continues what two workers saved.
    starts, project_years = set(), optimization.project_years

    def recorded(*args, restart_from, **kwargs):
        starts.add(restart_from[1])
        return project_years(*args, restart_from=restart_from, **kwargs)

    monkeypatch.setattr(optimization, "project_years", recorded)
    _assert_same_search(_search(inputs, path, **tables), full, len(evaluated))
    assert starts == {2 if tables["battery"] is NATIVE else 3}


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="sends Ctrl-C to a process group")
def test_ctrl_c_stops_a_search_with_workers(tmp_path):
    path = tmp_path / "search.db"
    code = (
        "import sys\n"
        "from tests.conftest import _build_synthetic_weather\n"
        "from tests.test_search_restart import RUN, _load, _search\n"
        "inputs = _build_synthetic_weather(2023), _load()\n"
        "_search(inputs, sys.argv[1], n_procs=2, run={**RUN, 'pop_size': 20, 'n_gen': 1000})\n"
    )
    search = subprocess.Popen(
        [sys.executable, "-c", code, str(path)],
        cwd=Path(__file__).parents[1],
        start_new_session=True,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 120
        while not (path.exists() and path.stat().st_size > 50_000):
            assert search.poll() is None and time.monotonic() < deadline, "the search saved no design"
            time.sleep(0.05)
        os.killpg(search.pid, signal.SIGINT)
        assert search.wait(timeout=60) != 0
    finally:
        if search.poll() is None:
            os.killpg(search.pid, signal.SIGKILL)
            search.wait()


def test_a_file_of_another_search_is_refused(inputs, tmp_path):
    path, readings = tmp_path / "search.db", tmp_path / "temperature.csv"
    weather, load = inputs
    temperature = pd.DataFrame({"date": weather.index, "temperature": 20.0})
    temperature.to_csv(readings, index=False)
    run = {"pop_size": 2, "n_gen": 1, "seed": 2}
    tables = {"battery": {"temperature": str(readings)}, "optimization": {}}
    _search(inputs, path, run=run, **tables)

    with pytest.raises(ValueError, match=r"optimization\.seed was 2 and is now 3"):
        _search(inputs, path, run={**run, "seed": 3}, **tables)
    with pytest.raises(ValueError, match=r"constraints\.budget was 100000\.0 and is now 9000\.0"):
        _search(inputs, path, run=run, **tables, constraints={**CONFIG["constraints"], "budget": 9000.0})
    with pytest.raises(ValueError, match="the input 'houseload' has other content"):
        _search((weather, load * 1.01), path, run=run, **tables)
    temperature.assign(temperature=21.0).to_csv(readings, index=False)
    with pytest.raises(ValueError, match=r"the input 'battery\.temperature' has other content"):
        _search(inputs, path, run=run, **tables)


def test_an_economic_search_is_refused_before_it_makes_a_file(inputs, tmp_path):
    with pytest.raises(ValueError, match="restart_file cannot save a study with battery.replacement_decision"):
        _search(inputs, tmp_path / "search.db", battery={"replacement_decision": "economic"})
    assert not list(tmp_path.iterdir())


POLISHED = {"pareto_front": "all_evaluated", "polish": "battery"}
STOPPED = {"early_stop": {"enabled": True, "metric": "front_hypervolume", "period": 1, "ftol": 0.5, "min_gen": 2}}


@needs_numba
@pytest.mark.parametrize("optimization_table", [POLISHED, STOPPED], ids=["polished", "stopped-early"])
def test_a_search_continued_with_another_number_of_generations_is_a_new_search(inputs, tmp_path, optimization_table):
    path = tmp_path / "search.db"
    tables = {"battery": NATIVE, "optimization": optimization_table}

    def search(n_gen, path=None):
        return _search(inputs, path, run={**RUN, "n_gen": n_gen}, **tables)

    n_saved = len(search(2, path).details["evaluated"])
    # More, fewer, and more again, because the file must also take each change.
    for n_gen in (3, 2, np.int64(5)):
        full, continued = search(n_gen), search(n_gen, path)
        evaluated = full.details["evaluated"]
        n_restarted = continued.details["evaluation_counts"]["from_restart_file"]
        assert 0 < n_restarted <= n_saved
        _assert_same_search(continued, full, n_restarted)
        n_saved += len(evaluated) - n_restarted
    assert (full.iterations < 5) == (optimization_table is STOPPED)
    # The file still holds designs that only the polish of another search scored. An extension leaves them out.
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT count(*) FROM records").fetchone()[0] == n_saved
    assert (n_saved > len(evaluated)) == (optimization_table is POLISHED)
    extended = _extend(inputs, path, tmp_path / "longer.db", 4, **tables)
    _assert_designs_scored_anew(extended, full.details["problem"].scored, 4, inputs, all_feasible=True, **tables)
    # The file keeps its value when the new one is refused.
    with pytest.raises(ValueError, match="'n_gen' must be a whole number"):
        search(5.5, path)


@needs_numba
def test_an_interrupted_search_continues_with_more_generations(inputs, tmp_path, monkeypatch):
    path = tmp_path / "search.db"
    write = RestartFile.write

    def interrupted(file, packed, used):
        if file.names():
            raise KeyboardInterrupt
        write(file, packed, used)

    with monkeypatch.context() as patch:
        patch.setattr(RestartFile, "write", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _search(inputs, path)
    longer = {**RUN, "n_gen": 4}
    _assert_same_search(_search(inputs, path, run=longer), _search(inputs, run=longer), RUN["pop_size"])


def _years(years):
    return {"simulation": {"resolution": "h", "years_projection": years}}


def _extend(inputs, old, new, years, *, n_procs=1, **tables):
    config = {**CONFIG, **tables, **_years(years)}
    return extend_search_horizon(*inputs, config, saved_search=old, restart_file=new, n_procs=n_procs)


def _assert_designs_scored_anew(extended, scored, years, inputs, all_feasible=False, **tables):
    """``extended`` holds the ``scored`` designs with the values, constraints and front of a new projection."""
    anew = optimization.SolarDesignProblem(*inputs, {**CONFIG, **tables, **_years(years)})
    anew.evaluate(np.array(list(scored)))
    evaluated = optimization._evaluated_designs(anew).drop(columns="Evaluations")
    pd.testing.assert_frame_equal(extended.details["evaluated"], evaluated, check_exact=True)
    front = optimization._scored_front(anew)
    pareto = optimization._design_table(anew, np.array(front), [anew.scored[x] for x in front])
    pd.testing.assert_frame_equal(extended.details["pareto"], pareto, check_exact=True)
    assert evaluated["Feasible"].any() and evaluated["Feasible"].all() == all_feasible


@needs_numba
@pytest.mark.parametrize(
    ("tables", "n_procs", "first_year"),
    [({"battery": NATIVE}, 2, 2), ({"battery": BLAST, "optimization": {}}, 1, 3)],
    ids=["native-polished-workers", "blast-serial"],
)
def test_an_extended_search_scores_its_designs_as_new_projections(
    inputs, tmp_path, monkeypatch, tables, n_procs, first_year
):
    old, new = tmp_path / "search.db", tmp_path / "longer.db"
    # The one constraint that a longer horizon changes.
    tables = {**tables, "constraints": {**CONFIG["constraints"], "enforce_zeb": True}}
    scored = _search(inputs, old, **tables).details["problem"].scored
    before = old.read_bytes()

    written, write = [], RestartFile.write

    def interrupted(file, packed, used):
        if written:
            raise KeyboardInterrupt
        written.extend(packed)
        write(file, packed, used)

    with monkeypatch.context() as patch:
        patch.setattr(RestartFile, "write", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _extend(inputs, old, new, 5, n_procs=n_procs, **tables)
    extended = _extend(inputs, old, new, 5, n_procs=n_procs, **tables)
    _assert_designs_scored_anew(extended, scored, 5, inputs, **tables)
    assert extended.details["evaluation_counts"]["from_restart_file"] == len(written)
    assert old.read_bytes() == before

    # Extended once more, from the file of the extension, by one process.
    starts, project_years = set(), optimization.project_years

    def recorded(*args, restart_from, **kwargs):
        starts.add(restart_from[1])
        return project_years(*args, restart_from=restart_from, **kwargs)

    monkeypatch.setattr(optimization, "project_years", recorded)
    again = _extend(inputs, new, tmp_path / "longest.db", 6, **tables)
    monkeypatch.undo()
    _assert_designs_scored_anew(again, scored, 6, inputs, **tables)
    assert starts == {first_year + 2}
    # The horizon of the search that chose the designs, not of the file it was extended from.
    assert [again.details["extension"][key] for key in ("search_years", "from_years", "to_years")] == [3, 5, 6]
    assert again.details["provenance"]["run_settings"] == {**RUN, "n_offsprings": None}


@needs_numba
@pytest.mark.parametrize("battery", [NATIVE, BLAST], ids=["native", "blast"])
def test_a_saved_search_takes_another_end_of_life_rule(inputs, tmp_path, monkeypatch, battery):
    old, new = tmp_path / "search.db", tmp_path / "rule.db"
    tables = {"optimization": {}, "battery": battery}
    scored = _search(inputs, old, **tables).details["problem"].scored
    starts, project_years = set(), optimization.project_years

    def recorded(*args, restart_from, **kwargs):
        starts.add(restart_from[1])
        return project_years(*args, restart_from=restart_from, **kwargs)

    # Stricter, over the same years, and then the horizon of that file.
    tables["battery"] = {**battery, "eol_percentage": battery["eol_percentage"] + 0.008}
    monkeypatch.setattr(optimization, "project_years", recorded)
    changed = _extend(inputs, old, new, 3, **tables)
    longer = _extend(inputs, new, tmp_path / "longer.db", 5, **tables)
    monkeypatch.undo()
    assert {1, 2} <= starts
    for result, years in ((changed, 3), (longer, 5)):
        _assert_designs_scored_anew(result, scored, years, inputs, all_feasible=True, **tables)
        extension = result.details["extension"]
        # The rule that chose the designs, not the one of the file.
        assert extension["search_end_of_life_rule"]["eol_percentage"] == battery["eol_percentage"]
        assert f"eol_percentage {tables['battery']['eol_percentage']} instead of" in extension["description"]
    assert changed.details["evaluated"]["Projected_Total_Replacements"].max() > 0


def test_an_extension_refuses_another_study_and_its_file_is_not_a_search(inputs, tmp_path):
    old, new = tmp_path / "search.db", tmp_path / "longer.db"
    run = {"pop_size": 2, "n_gen": 1, "seed": 2}
    tables = {"optimization": {}, **_years(1)}
    _search(inputs, old, run=run, **tables)

    def extend(years=2, path=new, **changed):
        return _extend(inputs, old, path, years, **{"optimization": {}, **changed})

    with pytest.raises(ValueError, match="has a horizon of 1 year.* and this end-of-life rule"):
        extend(years=1)
    with pytest.raises(ValueError, match="and this end-of-life rule"):
        extend(years=1, battery={"eol_percentage": 0.7})  # the default, written out
    with pytest.raises(ValueError, match=r"optimization\.seed was 2 and is now 3"):
        extend(optimization={"seed": 3})
    with pytest.raises(ValueError, match=r"constraints\.budget was 100000\.0 and is now 9000\.0"):
        extend(constraints={**CONFIG["constraints"], "budget": 9000.0})
    with pytest.raises(ValueError, match="must be a different file"):
        extend(path=old)
    assert not new.exists()
    assert extend().details["extension"]["designs"] == 2
    # The file of a search that was interrupted after its first design.
    first = tmp_path / "first.db"
    first.write_bytes(old.read_bytes())
    with closing(sqlite3.connect(first)) as connection, connection:
        connection.execute("DELETE FROM used WHERE rowid > 1")
    with pytest.raises(ValueError, match="does not match the designs in"):
        _extend(inputs, first, new, 2, optimization={})
    with pytest.raises(ValueError, match="is the file of an extension of a 1-year search, not of a search"):
        _search(inputs, new, run=run, **{**tables, **_years(2)})
    # The file of an extension of the same search under another rule, extended to the same settings.
    other = tmp_path / "other.db"
    _search(inputs, other, run=run, **{**tables, "battery": {"eol_percentage": 0.8}})
    with pytest.raises(ValueError, match="not of an extension of a 1-year search with another end-of-life rule"):
        _extend(inputs, other, new, 2, optimization={})


def test_an_extension_without_a_feasible_design_raises_with_its_designs(inputs, tmp_path):
    tables = {"optimization": {}, "constraints": {**CONFIG["constraints"], "budget": 1.0}}
    with pytest.raises(optimization.NoFeasibleDesignError):
        _search(inputs, tmp_path / "search.db", run={"pop_size": 2, "n_gen": 1, "seed": 2}, **{**tables, **_years(1)})
    message = "None of the 2 saved designs is feasible over 2 years.*constraints.budget by every design"
    with pytest.raises(optimization.NoFeasibleDesignError, match=message) as error:
        _extend(inputs, tmp_path / "search.db", tmp_path / "longer.db", 2, **tables)
    assert len(error.value.evaluated) == 2

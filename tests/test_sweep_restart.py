"""A sweep continued or extended from its restart file writes the CSV of a new sweep."""

import itertools
import json
import multiprocessing
import sqlite3
from dataclasses import replace

import pandas as pd
import pytest

from breos import cli, projection
from breos._restart_file import RestartFile
from breos._sweep_restart import SweepRecords
from breos.app import App
from breos.pv_modules import MODULES
from tests.backend_parity import needs_numba
from tests.conftest import _patch_tmy_weather

NATIVE = """battery_eol_percentage = 0.98
battery_replacement_min_remaining_years = 2.0

[[support]]
share = 0.2
paid_in_years = [1, 2]

[loan]
share = 0.5
rate = 0.04
years = 4
"""
NATIVE_GRID = """discount_rate = [0.03, 0.07]
"loan.rate" = [0.02, 0.05]
battery_kwh = [5.0, 0.0]
n_modules = [6, 9]
"""
BLAST = """battery_replacement_min_remaining_years = 1.0
degradation_engine = "blast"
blast_model = "nmc111_gr_sanyo_2ah"
"""
BLAST_GRID = """battery_kwh = [5.0, 8.0, 10.0]
"costs.storage_cost_per_kwh" = [300.0, 500.0]
"""
# Sells from storage and has a site limit: both are priced from step flows without a restart file.
EXPORT = """battery_kwh = 5.0
battery_replacement_min_remaining_years = 1.0
start_date = "2026-01-01"

[tariff]
schedule = "pt_mainland_2026_daily_bi"
currency = "EUR"
import_prices = { peak = 0.28, off_peak = 0.11 }
export_prices = { all = 0.05 }

[smart_charging]
mode = "fixed_target"
target_usable_fraction = 0.5
charge_periods = ["off_peak"]
discharge_periods = ["peak"]
export_periods = ["peak"]
grid_charge_efficiency = 0.95

[export]
prices = { all = 0.15 }
site_export_limit_kva = 1.0
"""
# Starts used and is replaced by a used battery within the shorter sweep.
USED = """battery_kwh = 5.0
battery_replacement_min_remaining_years = 1.0
battery_replacement_soh = 0.8
battery_replacement_cost = 900.0

[battery_history]
min_soc = 0.3
"""
USED_GRID = """battery_initial_soh = [0.71, 0.9]
"battery_history.temperature" = [15.0, 35.0]
discount_rate = [0.03, 0.07]
"""
EXPORT_GRID = """discount_rate = [0.03, 0.07]
"tariff.import_prices.peak" = [0.28, 0.4]
n_modules = [6, 9]
"""

VEHICLE = """start_date = "2026-01-01"

[vehicle]
mode = "v1g"
battery_kwh = 40
departure_soc = 0.8
charger_ac_rating_kw = 7.4
charger_efficiency = 0.94
battery_cost_per_kwh = 120
schedule = { weekday = { arrive = "18:30", depart = "07:45", trip_kwh = 9 }, weekend = { arrive = "14:00", depart = "10:00", trip_kwh = 12 } }
"""

pytestmark = [
    pytest.mark.usefixtures("_patch_weather"),
    pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning"),
]


@pytest.fixture
def sweep(tmp_path, capsys):
    """Run one sweep; return its CSV's bytes and its JSON summary, or its error."""

    def run(base, grid, years, file=None, old=None, output="out.csv", n_procs=1):
        config, output = tmp_path / "sweep.toml", tmp_path / output
        head, _, tables = base.partition("\n\n")
        config.write_text(
            'location = "porto"\nannual_consumption_kwh = 3500\ncost_preset = "residential_pt"\n'
            f"{'' if years is None else f'projection_years = {years}'}\n"
            f"{'' if 'n_modules' in grid else 'n_modules = 8'}\n{head}\n\n{tables}\n[sweep]\n{grid}",
            encoding="utf-8",
        )
        options = ["--restart-file", str(tmp_path / file)] if file else []
        options += ["--extend-from", str(tmp_path / old)] if old else []
        options += ["--n-procs", str(n_procs)] if n_procs != 1 else []
        if cli.main(["sweep", "--config", str(config), "--output", str(output), "--json", *options]):
            return capsys.readouterr().err
        return output.read_bytes(), json.loads(capsys.readouterr().out)

    return run


def _records(path):
    """Each simulated run in the file, packed: every bit of its yearly values and states, before any rounding."""
    with sqlite3.connect(path) as connection:
        return dict(connection.execute("SELECT name, content FROM records"))


def test_a_whole_number_in_the_end_of_life_rule_continues_the_same_sweep(sweep):
    grid = "n_modules = [6]\n"
    first = sweep("battery_kwh = 5.0\n", grid, 1, "one.db")
    assert sweep("battery_kwh = 5.0\nbattery_replacement_min_remaining_years = 3\n", grid, 1, "one.db")[0] == first[0]


@pytest.mark.parametrize(
    ("base", "grid", "simulated", "restart_year"),
    [
        (NATIVE, NATIVE_GRID, 4, 2),
        # Without Numba one case is enough: a restart does not depend on the backend.
        pytest.param(BLAST, BLAST_GRID, 3, 3, marks=needs_numba),
        pytest.param(EXPORT, EXPORT_GRID, 4, 3, marks=needs_numba),
        pytest.param(USED, USED_GRID, 4, 3, marks=needs_numba),
    ],
    ids=["native", "blast", "export", "used"],
)
def test_a_sweep_continued_and_extended_from_its_file_is_a_new_one(
    sweep, tmp_path, monkeypatch, capsys, base, grid, simulated, restart_year
):
    write = RestartFile.write

    def interrupted(file, packed):
        if file.names():
            raise KeyboardInterrupt
        write(file, packed)

    def stop(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(RestartFile, "write", interrupted)
            with pytest.raises(KeyboardInterrupt):
                sweep(*args, **kwargs)

    starts, project_years = [], projection.project_years

    def recorded(*args, restart_from=None, only_first_year=False, **kwargs):
        starts.append("year 1" if only_first_year else restart_from and restart_from[1])
        return project_years(*args, restart_from=restart_from, only_first_year=only_first_year, **kwargs)

    monkeypatch.setattr(projection, "project_years", recorded)
    new_3, new_5 = sweep(base, grid, 3), sweep(base, grid, 5)
    assert starts == [None] * 2 * simulated
    rows = len(new_3[1]["rows"])
    assert rows > simulated and new_3[0] != new_5[0]

    (tmp_path / "3.db").touch()  # As a sweep that stopped while it made the file.
    stop(base, grid, 3, "3.db")
    starts.clear()
    # From the interrupted sweep: only its first run has a shorter record.
    assert sweep(base, grid, 5, "early.db", "3.db")[0] == new_5[0]
    assert starts == ["year 1", restart_year] + [None] * (simulated - 1)
    continued = sweep(base, grid, 3, "3.db")
    assert continued == (new_3[0], {**new_3[1], "from_restart_file": 1})

    stop(base, grid, 5, "5.db", "3.db")
    starts.clear()
    csv_5, summary = sweep(base, grid, 5, "5.db", "3.db")
    assert csv_5 == new_5[0] and summary["from_restart_file"] == 1
    assert starts == ["year 1", restart_year + 2] + ["year 1", restart_year] * (simulated - 1)
    # Unrounded, against runs that never restarted.
    assert sweep(base, grid, 5, "new.db")[0] == new_5[0]
    assert _records(tmp_path / "5.db") == _records(tmp_path / "early.db") == _records(tmp_path / "new.db")
    assert len(_records(tmp_path / "5.db")) == simulated

    # What the command prints: the runs of the shorter sweep count too.
    files = [str(tmp_path / name) for name in ("sweep.toml", "text.csv", "text.db", "3.db")]
    options = zip(("--config", "--output", "--restart-file", "--extend-from"), files, strict=True)
    assert cli.main(["sweep", *itertools.chain(*options)]) == 0
    started = f"0 continued from {files[2]} and {simulated} extended from {files[3]}"
    assert f"Simulated runs: {simulated}, of which {started}" in capsys.readouterr().out


@pytest.mark.parametrize(("base", "grid"), [(NATIVE, NATIVE_GRID), (EXPORT, EXPORT_GRID)], ids=["native", "export"])
def test_a_saved_sweep_takes_another_end_of_life_rule(sweep, tmp_path, base, grid):
    old = sweep(base, grid, 3, "old.db")[0]
    changed = "battery_eol_percentage = 0.97\nbattery_skipped_replacement_action = 'retire'\n" + base.replace(
        "battery_eol_percentage = 0.98\n", ""
    )
    new = sweep(changed, grid, 3, "new.db")[0]
    assert sweep(changed, grid, 3, "rule.db", "old.db")[0] == new != old
    assert _records(tmp_path / "rule.db") == _records(tmp_path / "new.db")


def test_another_sweep_or_input_is_refused(sweep, tmp_path, monkeypatch, synthetic_weather):
    base = BLAST + "battery_kwh = 5.0\n"
    grid = "tilt = [20, 35]\nbattery_eol_percentage = [0.7, 0.8]\n"
    sweep(base, grid, None, "20.db")
    # The horizon that a config leaves out is saved as the default that ran.
    assert "has a horizon of 20 year(s) and this end-of-life rule" in sweep(base, grid, 20, "new.db", "20.db")
    # Neither a default written out nor a value that every run replaces is another rule.
    for same in ('battery_skipped_replacement_action = "keep"\n', "battery_eol_percentage = 0.9\n"):
        assert "and this end-of-life rule" in sweep(same + base, grid, 20, "new.db", "20.db")
    assert "projection_years was 20 and is now 3" in sweep(base, grid, 3, "20.db")
    assert "sweep.tilt was [20, 35] and is now [20, 30]" in sweep(base, grid.replace("35", "30"), 20, "20.db")
    # The same grid in another order gives the runs other numbers.
    swapped = "".join(reversed(grid.splitlines(keepends=True)))
    assert "order of the [sweep] keys was" in sweep(base, swapped, 20, "20.db")
    assert "output 20.db conflicts" in sweep(base, grid, 20, "20.db", output="20.db").replace(
        f"{tmp_path.as_posix()}/", ""
    )
    assert "output new.db conflicts" in sweep(base, grid, 30, "new.db", "new.db").replace(f"{tmp_path.as_posix()}/", "")
    assert "--extend-from also needs --restart-file" in sweep(base, grid, 30, None, "20.db")
    varied = "projection_years = [2, 3]\n"
    assert "cannot extend a sweep that varies projection_years" in sweep(base, varied, None, "new.db", "20.db")
    period = base + '\n[period]\nstart = "2023-01-01"\nend = "2023-02-01"\n'
    assert "cannot extend a [period] sweep" in sweep(period, grid, 30, "new.db", "20.db")

    warmer = synthetic_weather.assign(temp_air=synthetic_weather["temp_air"] + 1.0)
    _patch_tmy_weather(monkeypatch, warmer)
    saved = _records(tmp_path / "20.db")
    assert "cannot restart run 1 from its record: the input 'weather'" in sweep(base, grid, 20, "20.db")
    _patch_tmy_weather(monkeypatch, synthetic_weather)
    # Another module registered under the same name.
    name, module = next(iter(MODULES.items()))
    monkeypatch.setitem(MODULES, name, replace(module, Mpp=module.Mpp * 1.01))
    assert "cannot restart run 1 from its record: the input 'PV module'" in sweep(base, grid, 20, "20.db")
    assert _records(tmp_path / "20.db") == saved and not (tmp_path / "new.db").exists()


def test_a_changed_input_file_is_refused_by_name(sweep, tmp_path, monkeypatch, synthetic_weather):
    hours = synthetic_weather.index
    tables = {
        "weather": synthetic_weather,
        "load": pd.DataFrame({"kWh": 0.3 + 0.1 * (hours.hour > 17)}, index=hours.tz_localize(None)),
        "battery_temperature": pd.DataFrame({"temperature": 20.0 + hours.hour / 10}, index=hours),
    }
    for name, table in tables.items():
        table.to_csv(tmp_path / f"{name}.csv", index_label="date")
    base = (
        f'weather_file = "{tmp_path.as_posix()}/weather.csv"\nbattery_temperature = "{tmp_path.as_posix()}/battery_temperature.csv"\n'
        f'load_profile = "custom"\nload_profile_file = "{tmp_path.as_posix()}/load.csv"\nload_profile_unit = "kWh"\n'
    )
    grid = "battery_kwh = [5.0]\n"
    new = sweep(base, grid, 1, "1.db")
    assert sweep(base, grid, 1, "1.db")[1]["from_restart_file"] == 1
    for name, table in tables.items():
        changed = table.copy()
        changed.iloc[12, -1] += 1.0
        changed.to_csv(tmp_path / f"{name}.csv", index_label="date")
        assert f"cannot restart run 1 from its record: the input '{name}' has" in sweep(base, grid, 1, "1.db")
        table.to_csv(tmp_path / f"{name}.csv", index_label="date")
    assert sweep(base, grid, 1, "1.db")[0] == new[0]

    # Not saved under the digest of a file that the run did not read.
    simulate = App._simulate

    def with_a_new_file(app, **restart):
        with (tmp_path / "weather.csv").open("a") as file:
            file.write("\n")
        simulate(app, **restart)

    monkeypatch.setattr(App, "_simulate", with_a_new_file)
    assert "changed while run 1 read it" in sweep(base, grid, 1, "new.db")
    assert not _records(tmp_path / "new.db")


@pytest.mark.parametrize(
    ("base", "grid", "reason"),
    [
        (
            NATIVE,
            'battery_kwh = [5.0]\nbattery_replacement_decision = ["threshold", "economic"]\n',
            "'economic' (run 2)",
        ),
        (
            EXPORT.replace('mode = "fixed_target"\ntarget_usable_fraction = 0.5', 'mode = "daily_persistence"')
            .replace('export_periods = ["peak"]\n', "")
            .partition("\n[export]")[0],
            "n_modules = [6, 9]\n",
            "smart_charging.mode = 'daily_persistence' (run 1)",
        ),
        (VEHICLE, "n_modules = [6, 9]\n", "a [vehicle] table (run 1)"),
    ],
    ids=["economic", "planner", "vehicle"],
)
def test_a_run_that_a_record_cannot_hold_refuses_the_whole_sweep(sweep, tmp_path, base, grid, reason):
    assert reason in sweep(base, grid, 3, "new.db")
    assert not (tmp_path / "new.db").exists()


def test_workers_write_the_csv_and_the_records_of_one_process(sweep, tmp_path, monkeypatch, synthetic_weather):
    # A file, because a worker is a fresh process that no monkeypatch reaches.
    synthetic_weather.to_csv(tmp_path / "weather.csv", index_label="date")
    base = f'weather_file = "{tmp_path.as_posix()}/weather.csv"\nresolution = "15min"\n' + NATIVE
    started = []
    monkeypatch.setattr(cli, "_run_in_sweep_workers", _counted(cli._run_in_sweep_workers, started))
    one = sweep(base, NATIVE_GRID, 2, "one.db")
    assert not started

    assert sweep(base, NATIVE_GRID, 2, "two.db", n_procs=2) == one
    assert started == [2]
    assert _records(tmp_path / "two.db") == _records(tmp_path / "one.db")

    # Half a sweep, from one process, continued by two, and extended.
    with sqlite3.connect(tmp_path / "two.db") as connection:
        connection.execute("DELETE FROM records WHERE rowid > 1")
    csv, summary = sweep(base, NATIVE_GRID, 2, "two.db", n_procs=2)
    assert (csv, summary["from_restart_file"]) == (one[0], 1)
    assert _records(tmp_path / "two.db") == _records(tmp_path / "one.db")
    assert sweep(base, NATIVE_GRID, 3, "long.db", "two.db", n_procs=2)[0] == sweep(base, NATIVE_GRID, 3)[0]


def _counted(run, calls):
    def counted(tasks, n_procs, *arguments):
        calls.append(n_procs)
        run(tasks, n_procs, *arguments)

    return counted


def test_a_worker_reports_its_error_and_warnings_as_one_process_does(sweep, tmp_path, synthetic_weather, recwarn):
    synthetic_weather.to_csv(tmp_path / "weather.csv", index_label="date")
    (tmp_path / "empty.csv").write_text("date,ghi\n", encoding="utf-8")
    base = f'weather_file = "{tmp_path.as_posix()}/weather.csv"\nbattery_kwh = 0.0\n'
    reported = []
    for n_procs in (1, 2):
        recwarn.clear()
        assert sweep(base, "n_modules = [6, 7, 8]\n", 1, n_procs=n_procs)
        # A ResourceWarning is about an object of another test.
        reported.append({(str(w.message), w.category) for w in recwarn if w.category is not ResourceWarning})
    assert reported[0] == reported[1] and any("solar_position" in text for text, _ in reported[0])

    # The first run is good, so the error comes from a worker.
    files = ", ".join(f'"{tmp_path.as_posix()}/{name}.csv"' for name in ("weather", "empty", "empty"))
    grid = f"weather_file = [{files}]\nn_modules = [6, 7]\n"
    one, two = (sweep("battery_kwh = 0.0\n", grid, 1, n_procs=n_procs) for n_procs in (1, 2))
    assert one == two and one.startswith("breos: error: ")
    assert "--n-procs must be at least 1" in sweep(base, "n_modules = [6]\n", 1, n_procs=0)


def test_a_run_is_saved_before_its_prices_are_varied(sweep, tmp_path, monkeypatch):
    def interrupted(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.App, "revalue", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sweep(NATIVE, "discount_rate = [0.03, 0.07]\n", 2, "one.db")
    monkeypatch.undo()

    assert len(_records(tmp_path / "one.db")) == 1


def test_a_worker_that_dies_ends_the_sweep_and_keeps_what_is_saved(sweep, tmp_path, monkeypatch, synthetic_weather):
    synthetic_weather.to_csv(tmp_path / "weather.csv", index_label="date")
    store = SweepRecords.store

    def store_and_kill(records, run, record):
        store(records, run, record)
        for process in multiprocessing.active_children():
            process.kill()

    monkeypatch.setattr(SweepRecords, "store", store_and_kill)
    error = sweep(
        f'weather_file = "{tmp_path.as_posix()}/weather.csv"\nbattery_kwh = 0.0\n',
        "n_modules = [5, 6, 7, 8, 9]\n",
        1,
        "one.db",
        n_procs=2,
    )

    assert "stopped before its run was done" in error
    assert not multiprocessing.active_children()
    # The one of this process and at least one of a worker.
    assert len(_records(tmp_path / "one.db")) >= 2

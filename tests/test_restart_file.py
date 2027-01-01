"""The restart file gives back every record exactly, and refuses a study that is not the same."""

import json
import sqlite3
import struct
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from breos import _restart_file
from breos._restart_file import RestartFile, content_hash, pack_record, unpack_record
from breos.projection import CarryState, RestartRecord
from tests.test_projection_restart import BLAST, BLAST_EOL, NATIVE_EOL, _project

CONFIG = {"simulation": {"years_projection": 3}, "battery": {"eol_percentage": 0.7, "model": None}}
INDEX = pd.date_range("2025-03-30", periods=4, freq="h", tz="Europe/Lisbon")
INPUTS = {"load": pd.DataFrame({"houseload": [1.0, 2.0, np.nan, 4.0]}, index=INDEX)}

pytestmark = pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")


def _record(value=1.5):
    return RestartRecord((CarryState(energy_wh=value),), ({"Year": 1, "Import_kWh": value},), (99.0,), ())


def _exact(value):
    """``value`` as text, with every float as its 64 bits."""
    if isinstance(value, dict):
        return {key: _exact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_exact(item) for item in value]
    return struct.pack("<d", value).hex() if isinstance(value, float) else value


@pytest.mark.parametrize("engine, eol", [({}, NATIVE_EOL), (BLAST, BLAST_EOL)], ids=["native", "blast"])
def test_a_restart_from_the_file_is_the_full_run(tmp_path, engine, eol):
    common = {"battery": {"eol_percentage": eol}, "engine": engine, "record_restart": True}
    saved = _project(3, **common).restart_record
    with RestartFile.create(tmp_path / "study.db", CONFIG, INPUTS) as file:
        file.write([("design", pack_record(saved))])
    with RestartFile.open(tmp_path / "study.db", CONFIG, INPUTS) as file:
        read = file.read("design")
    assert _exact(asdict(read)) == _exact(asdict(saved))
    restarted, full = _project(5, **common, restart_from=(read, 3)), _project(5, **common)
    assert _exact(asdict(restarted.restart_record)) == _exact(asdict(full.restart_record))


def test_every_bit_of_a_number_survives():
    odd_nan = struct.unpack("<d", bytes.fromhex("010000000000f8ff"))[0]
    values = [odd_nan, float("nan"), -0.0, float("inf"), 5e-324, 0.1 + 0.2, 2**70, True, None, "0.0"]
    record = replace(_record(), rows=({"values": values},))
    assert _exact(asdict(unpack_record(pack_record(record)))) == _exact(asdict(record))
    with pytest.raises(TypeError, match="cannot hold a tuple"):
        pack_record(replace(_record(), rows=({"values": (1, 2)},)))


def test_a_study_stopped_while_it_makes_its_file_can_start_again(tmp_path, monkeypatch):
    path = tmp_path / "study.db"

    def stopped(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(sqlite3, "connect", stopped)
        RestartFile.create(path, CONFIG, INPUTS)
    assert path.exists() and not RestartFile.has_study(path)
    RestartFile.create(path, CONFIG, INPUTS).close()
    assert RestartFile.has_study(path)


def test_an_interrupted_study_keeps_its_whole_batches(tmp_path):
    path = tmp_path / "study.db"

    def interrupted():
        yield "b", pack_record(_record())
        raise KeyboardInterrupt

    with RestartFile.create(path, CONFIG, INPUTS) as file:
        file.write([("a", pack_record(_record()))])
        with pytest.raises(KeyboardInterrupt):
            file.write(interrupted())
    with RestartFile.open(path, CONFIG, INPUTS, writable=True) as file:
        assert file.names() == ["a"]
        file.write([("b", pack_record(_record(2.5)))])
        assert file.names() == ["a", "b"] and file.read("b") == _record(2.5)
    with RestartFile.open(path, CONFIG, INPUTS) as file, pytest.raises(sqlite3.OperationalError, match="readonly"):
        file.write([("c", pack_record(_record()))])
    with pytest.raises(FileExistsError):
        RestartFile.create(path, CONFIG, INPUTS)


def test_another_study_is_refused_by_its_first_difference(tmp_path, monkeypatch):
    path = tmp_path / "study.db"
    RestartFile.create(path, CONFIG, INPUTS).close()
    longer = {**CONFIG, "simulation": {"years_projection": 5}}
    changed = {"load": INPUTS["load"].replace(4.0, 4.000000000000001)}
    with RestartFile.open(path, longer, INPUTS, may_differ=["simulation.years_projection"]) as file:
        assert file.config["simulation.years_projection"] == 3
    with pytest.raises(ValueError, match=r"simulation\.years_projection was 3 and is now 5"):
        RestartFile.open(path, longer, INPUTS)
    with pytest.raises(ValueError, match="the input 'load' has other content"):
        RestartFile.open(path, CONFIG, changed)
    with monkeypatch.context() as patch:
        patch.setattr(_restart_file, "_environment", lambda: {"numpy": "1.0"})
        with pytest.warns(UserWarning, match=r"last digits can differ.*numpy"):
            RestartFile.open(path, CONFIG, INPUTS).close()
    monkeypatch.setattr(_restart_file, "package_version", lambda: "9.9.9")
    with pytest.raises(ValueError, match=r"written by BREOS .* and this is 9\.9\.9"):
        RestartFile.open(path, CONFIG, INPUTS)
    (tmp_path / "other").write_text(json.dumps("not a study"))
    with pytest.raises(ValueError, match="as a BREOS restart file"):
        RestartFile.open(tmp_path / "other", CONFIG, INPUTS)


def test_an_input_is_known_by_what_the_simulation_reads():
    load = INPUTS["load"].copy()
    moved, basis = load.copy(), load.copy()
    load.attrs = {"weather": {"path": "a.csv", "retrieval": {"origin": "download"}}, "load": {"file": "a.csv"}}
    moved.attrs = {"weather": {"path": "b.csv", "retrieval": {"origin": "cache"}}, "load": {"file": "b.csv"}}
    basis.attrs = {"weather": {"path": "a.csv", "radiation_time_basis": "hour_ending"}}
    # pandas 2 reads timestamps in ns, and pandas 3 in us.
    units = [load.set_axis(load.index.as_unit(unit)) for unit in ("ns", "us")]
    assert content_hash(load) == content_hash(units[0]) == content_hash(units[1]) == content_hash(moved)
    others = [basis, load.tz_convert("UTC"), load.rename(columns=str.upper), load["houseload"], load.to_numpy(), None]
    assert len({content_hash(item) for item in [load, *others, [load], [load, load]]}) == 9

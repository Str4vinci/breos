"""One file that holds a study's restart records, one per simulated run or design.

The file is SQLite, so a batch of records is stored whole or not at all, and an
interrupted study keeps every batch written before. A record holds plain data
and no pickle: opening a file never runs code from it. Workers call
:func:`pack_record`; only the parent process writes.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sqlite3
import struct
import warnings
import zlib
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import fields
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from breos.dispatch_instructions import DispatchInstructions
from breos.projection import END_OF_LIFE_RULE, CarryState, RestartRecord
from breos.utils import package_version

FORMAT = 2
_LIBRARIES = ("numpy", "pandas", "scipy", "pvlib", "numba", "llvmlite", "pymoo")
# Table metadata that says where a table came from, not what it holds.
_ORIGIN_KEYS = ("path", "file", "metadata_sidecar", "retrieval")


def _split(value: Any, numbers: list[float]) -> Any:
    """``value`` with each float moved to ``numbers``, in the order JSON writes them."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        numbers.append(value)
        return 0.0
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _split(item, numbers) for key, item in value.items()}
    if isinstance(value, list):
        return [_split(item, numbers) for item in value]
    raise TypeError(f"a restart record cannot hold a {type(value).__name__}")


def pack_record(record: RestartRecord) -> bytes:
    """``record`` as compressed bytes that keep every bit of a float, NaN included."""
    content = {field.name: getattr(record, field.name) for field in fields(record)}
    content["states"] = [{field.name: getattr(state, field.name) for field in fields(state)} for state in record.states]
    numbers: list[float] = []
    plain = {name: list(value) if isinstance(value, tuple) else value for name, value in content.items()}
    structure = json.dumps(_split(plain, numbers), separators=(",", ":")).encode()
    return zlib.compress(struct.pack("<I", len(structure)) + structure + np.array(numbers, dtype="<f8").tobytes())


def unpack_record(packed: bytes) -> RestartRecord:
    """The record that :func:`pack_record` packed."""
    data = zlib.decompress(packed)
    end = 4 + struct.unpack_from("<I", data)[0]
    numbers = iter(np.frombuffer(data, dtype="<f8", offset=end).tolist())
    # Every float in the text is a placeholder, read in the order it was written.
    content = json.loads(data[4:end], parse_float=lambda _placeholder: next(numbers))
    content["states"] = [CarryState(**state) for state in content["states"]]
    values: dict[str, Any] = {
        name: tuple(value) if isinstance(value, list) else value for name, value in content.items()
    }
    return RestartRecord(**values)


def _without_origin(value: Any) -> Any:
    """Table metadata without the file it was read from, and whether it was downloaded or cached."""
    if isinstance(value, Mapping):
        return {str(key): _without_origin(item) for key, item in value.items() if key not in _ORIGIN_KEYS}
    return [_without_origin(item) for item in value] if isinstance(value, (list, tuple)) else value


def _add_values(digest: Any, values: Any) -> None:
    kind = str(values.dtype)
    if isinstance(values.dtype, pd.DatetimeTZDtype) or values.dtype.kind == "M":
        data = pd.DatetimeIndex(values).to_numpy(dtype="M8[ns]").view("i8")
        # Without its unit, which is another one in pandas 2 than in pandas 3.
        kind = f"datetime {getattr(values.dtype, 'tz', None)}"
    else:
        data = np.asarray(values)
    digest.update(f"{kind}{data.shape}".encode())
    digest.update(json.dumps(data.tolist()).encode() if data.dtype == object else np.ascontiguousarray(data).tobytes())


def content_hash(value: Any) -> str:
    """A sha256 of an input's content: a table, an array, instructions, None or a sequence of them.

    A table's index, column names, types and metadata count, because the
    simulation reads them. Where the table came from does not.
    """
    digest = hashlib.sha256(type(value).__name__.encode())
    if isinstance(value, DispatchInstructions):
        digest.update(value.instruction_hash().encode())
    elif isinstance(value, (pd.Series, pd.DataFrame)):
        names = [str(name) for name in value.columns] if isinstance(value, pd.DataFrame) else [str(value.name)]
        digest.update(json.dumps([names, _without_origin(value.attrs)], sort_keys=True, default=str).encode())
        _add_values(digest, value.index)
        for position in range(len(names)):
            _add_values(digest, value.iloc[:, position] if isinstance(value, pd.DataFrame) else value)
    elif isinstance(value, np.ndarray):
        _add_values(digest, value)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            digest.update(content_hash(item).encode())
    elif value is not None:
        raise TypeError(f"cannot hash an input of type {type(value).__name__}")
    return digest.hexdigest()


def _setting(value: Any) -> Any:
    """A configuration value that JSON does not know."""
    if isinstance(value, np.floating):
        # Not a double, which is a Python float: arithmetic with it rounds in another way.
        # Its repr depends on NumPy's print options.
        return f"{value.dtype.name} {np.format_float_scientific(value)}"
    if isinstance(value, np.generic):
        return value.item()
    return str(value) if isinstance(value, (Path, date)) else content_hash(value)


def _settings(config: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Each setting of a nested configuration, by its dotted name."""
    for key, value in config.items():
        if isinstance(value, Mapping) and value:
            yield from _settings(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", json.loads(json.dumps(value, sort_keys=True, default=_setting))


def _library_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def _environment() -> dict[str, str]:
    """What can change a result's last digits. No host name, because the file may be shared."""
    simd = np.show_config(mode="dicts")["SIMD Extensions"]
    return {
        "system": f"{platform.system()} {platform.machine()}",
        "CPU features": " ".join(simd.get("found", [])),
        "Python": platform.python_version(),
        **{name: _library_version(name) for name in _LIBRARIES},
    }


def _header(config: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "breos": package_version(),
        "config": dict(sorted(_settings(config))),
        "inputs": {name: content_hash(value) for name, value in sorted(inputs.items())},
        "environment": _environment(),
    }


def _first_difference(saved: Mapping[str, Any], current: Mapping[str, Any], may_differ: Collection[str]) -> str | None:
    if saved["breos"] != current["breos"]:
        return f"it was written by BREOS {saved['breos']} and this is {current['breos']}"
    # The kind of study first: files of two kinds also differ in settings that would only confuse.
    for name in sorted(
        {*saved["config"], *current["config"]} - set(may_differ), key=lambda name: (name != "study", name)
    ):
        # As JSON text, so NaN equals NaN and 1 differs from true.
        old, new = (
            json.dumps(side["config"][name]) if name in side["config"] else "not set" for side in (saved, current)
        )
        if old != new:
            return f"{name} was {old} and is now {new}"
    for name in sorted({*saved["inputs"], *current["inputs"]}):
        if saved["inputs"].get(name) != current["inputs"].get(name):
            return f"the input {name!r} has other content"
    return None


class RestartFile:
    """A study's restart records on disk; use :meth:`create` or :meth:`open`, in a ``with`` block."""

    def __init__(self, connection: sqlite3.Connection, config: dict[str, Any]) -> None:
        self._connection = connection
        # The saved study's settings, by dotted name.
        self.config = config
        # From open_earlier: the study that starts from these records has another end-of-life rule.
        self.new_end_of_life_rule = False

    @staticmethod
    def has_study(path: str | Path) -> bool:
        """Whether ``path`` holds something to continue.

        An empty file does not: a study that stops while it makes its file leaves one.
        """
        return Path(path).exists() and Path(path).stat().st_size > 0

    @classmethod
    def create(cls, path: str | Path, config: Mapping[str, Any], inputs: Mapping[str, Any]) -> RestartFile:
        """A new file for the study of ``config`` and ``inputs``; a file with content is never replaced."""
        header = _header(config, inputs)
        with open(path, "ab") as file:
            if file.tell():
                raise FileExistsError(f"{path} already exists")
        connection = sqlite3.connect(path)
        with connection:
            connection.execute("BEGIN")
            connection.execute("CREATE TABLE header (content TEXT NOT NULL)")
            connection.execute("CREATE TABLE records (name TEXT PRIMARY KEY, content BLOB NOT NULL)")
            # The records that the study of the header's settings uses, in the order it asked for them.
            connection.execute("CREATE TABLE used (name TEXT PRIMARY KEY)")
            connection.execute("INSERT INTO header VALUES (?)", (json.dumps(header),))
        return cls(connection, header["config"])

    @classmethod
    def open(
        cls,
        path: str | Path,
        config: Mapping[str, Any],
        inputs: Mapping[str, Any],
        *,
        may_differ: Collection[str] = (),
        writable: bool = False,
    ) -> RestartFile:
        """The file of an earlier study, refused unless ``config`` and ``inputs`` are the ones it was made with.

        ``may_differ`` names the settings, by dotted name, that the caller
        changes on purpose. ``writable`` continues the study in the file;
        without it the file is only read.
        """
        if not Path(path).is_file():
            raise FileNotFoundError(f"no restart file at {path}")
        # Not mode=ro: SQLite must be able to undo a batch that a killed process left half written.
        connection = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=rw", uri=True)
        try:
            try:
                connection.execute(f"PRAGMA query_only = {not writable}")
                saved = json.loads(connection.execute("SELECT content FROM header").fetchone()[0])
            except (sqlite3.DatabaseError, TypeError, ValueError) as error:
                raise ValueError(f"cannot read {path} as a BREOS restart file: {error}") from error
            if saved.get("format") != FORMAT:
                hint = "; use a new file" if writable else ""
                raise ValueError(
                    f"{path} has restart file format {saved.get('format')} and this BREOS reads {FORMAT}{hint}"
                )
            current = _header(config, inputs)
            difference = _first_difference(saved, current, may_differ)
            if difference is not None:
                raise ValueError(f"cannot restart from {path}: {difference}")
        except BaseException:
            connection.close()
            raise
        changed = [
            f"{name} ({saved['environment'].get(name)}, now {value})"
            for name, value in current["environment"].items()
            if saved["environment"].get(name) != value
        ]
        if changed:
            warnings.warn(
                f"{path} was written on another machine or with other libraries, so the last digits can differ "
                f"from a new run's: {'; '.join(changed)}",
                UserWarning,
                stacklevel=2,
            )
        return cls(connection, saved["config"])

    @classmethod
    def open_earlier(
        cls,
        path: str | Path,
        config: Mapping[str, Any],
        inputs: Mapping[str, Any],
        *,
        horizon: str,
        horizon_label: str,
        battery_prefix: str,
        may_differ: Collection[str] = (),
    ) -> RestartFile:
        """The file of the same study over fewer years, or with another end-of-life rule, only to read.

        ``horizon`` is the dotted name of the setting that holds the years,
        and ``horizon_label`` what the user calls it. ``battery_prefix`` goes
        before each name of :data:`~breos.projection.END_OF_LIFE_RULE`.
        """
        rule = [f"{battery_prefix}{name}" for name in END_OF_LIFE_RULE]
        file = cls.open(path, config, inputs, may_differ=[horizon, *rule, *may_differ])
        current = dict(_settings(config))
        file.new_end_of_life_rule = any(file.config.get(name) != current.get(name) for name in rule)
        years, saved_years = current[horizon], file.config[horizon]
        if years < saved_years:
            file.close()
            raise ValueError(f"{path} has a horizon of {saved_years} year(s); {horizon_label} cannot be less")
        if years == saved_years and not file.new_end_of_life_rule:
            file.close()
            raise ValueError(
                f"{path} already has a horizon of {saved_years} year(s) and this end-of-life rule for the battery; "
                f"set {horizon_label} above that, or change the rule"
            )
        return file

    def write(self, packed: Iterable[tuple[str, bytes]], used: Iterable[str] = ()) -> None:
        """Store a batch of packed records by name: all of them, or none if one fails.

        ``used`` names the new and the earlier records that the study asked
        for with this batch, in its order; :meth:`used` lists them.
        """
        with self._connection:
            self._connection.executemany("INSERT INTO records VALUES (?, ?)", packed)
            self._connection.executemany("INSERT OR IGNORE INTO used VALUES (?)", ((name,) for name in used))

    def change_setting(self, name: str, value: Any) -> None:
        """Make this the file of a study with another value of one setting, which may use other records.

        Every record stays, and the list of used ones starts again.
        """
        header = json.loads(self._connection.execute("SELECT content FROM header").fetchone()[0])
        header["config"][name] = value
        with self._connection:
            self._connection.execute("UPDATE header SET content = ?", (json.dumps(header),))
            self._connection.execute("DELETE FROM used")
        self.config = header["config"]

    def used(self) -> list[str]:
        """The names of the records that the study asked for, in its order."""
        return [name for (name,) in self._connection.execute("SELECT name FROM used ORDER BY rowid")]

    def names(self) -> list[str]:
        """The stored records' names, in the order they were written."""
        return [name for (name,) in self._connection.execute("SELECT name FROM records ORDER BY rowid")]

    def read_packed(self, name: str) -> bytes:
        """The record stored under ``name``, as :func:`pack_record` packed it."""
        row = self._connection.execute("SELECT content FROM records WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        return row[0]

    def read(self, name: str) -> RestartRecord:
        """The record stored under ``name``."""
        return unpack_record(self.read_packed(name))

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> RestartFile:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

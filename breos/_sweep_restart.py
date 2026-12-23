"""The restart file of ``breos sweep``: one record per simulated run."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from breos._restart_file import RestartFile, content_hash, pack_record
from breos.app import App
from breos.app_config import ResolvedAppConfig
from breos.app_inputs import PreparedSimulationInputs, _weather_files_fingerprint
from breos.load_profiles import LOAD_PROFILE_METADATA_KEY
from breos.projection import RestartRecord
from breos.smart_charging import PLANNER_MODES
from breos.weather import WEATHER_METADATA_KEY


def refuse_unsaved_run(run: int, resolved: ResolvedAppConfig) -> None:
    """Refuse a sweep with a run whose state a restart record does not hold."""
    if resolved.cfg["battery_replacement_decision"] == "economic":
        reason = "battery_replacement_decision = 'economic'"
    elif resolved.vehicle is not None:
        reason = "a [vehicle] table"
    elif resolved.smart_charging is not None and resolved.smart_charging.mode in PLANNER_MODES:
        reason = f"smart_charging.mode = {resolved.smart_charging.mode!r}"
    else:
        return
    raise ValueError(f"--restart-file cannot save a sweep with {reason} (run {run}); run it without --restart-file")


def _input_contents(
    resolved: ResolvedAppConfig, inputs: PreparedSimulationInputs, sidecars: Sequence[str]
) -> dict[str, str]:
    """The content of each input that a run read from outside its configuration, as hashes.

    A weather or load file counts by its own digest: the last digits of the
    table prepared from it can depend on the library versions. ``sidecars``
    are the digests of the weather files' metadata that the run read.
    """
    # A module can be registered under any name, so its values are compared.
    modules = [asdict(module) for module in (resolved.pv_params, *resolved.pv_array_modules)]
    contents = {
        "weather": content_hash(inputs.weather),
        "load": inputs.load_data.attrs[LOAD_PROFILE_METADATA_KEY]["sha256"],
        "PV module": hashlib.sha256(json.dumps(modules, default=str).encode()).hexdigest(),
    }
    file_digest = inputs.weather.attrs.get(WEATHER_METADATA_KEY, {}).get("sha256")
    if file_digest is not None:
        contents["weather"] = " ".join([file_digest, *sidecars])
    temperature = resolved.cfg["battery_temperature"]
    if isinstance(temperature, str) and temperature.lower() != "weather":
        contents["battery_temperature"] = content_hash(inputs.temperature_series)
    return contents


class SweepRecords:
    """The records of a sweep's simulated runs, each named by its run number and its inputs' content.

    A run's inputs are compared when it starts, since a sweep prepares them
    one design at a time. With ``shorter``, the file of the same sweep over
    fewer years, a run new to ``file`` starts from its record there.
    """

    def __init__(self, file: RestartFile, shorter: RestartFile | None) -> None:
        self._file = file
        # This sweep's own records replace those of the shorter one.
        self._saved: dict[int, tuple[RestartFile, str]] = {
            json.loads(name)[0]: (source, name)
            for source in (shorter, file)
            if source is not None
            for name in source.names()
        }
        self.n_restarted = 0
        self.n_extended = 0

    def simulate(self, app: App, run: int) -> None:
        """Simulate ``app``, the sweep's run number ``run``, from its record if there is one, and save a new one."""
        source, saved_name = self._saved.get(run, (None, ""))
        name = ""
        weather_files = _weather_files_fingerprint(app._resolved.cfg, app._resolved)

        def saved_record(inputs: PreparedSimulationInputs) -> RestartRecord | None:
            nonlocal name
            if _weather_files_fingerprint(app._resolved.cfg, app._resolved) != weather_files:
                raise ValueError(f"a weather file or its metadata changed while run {run} read it; run the sweep again")
            # Not read again: only this fingerprint is known to be of the files that the run read.
            contents = _input_contents(app._resolved, inputs, [sidecar for _path, _digest, sidecar in weather_files])
            name = json.dumps([run, contents])
            if source is None:
                return None
            saved_contents = json.loads(saved_name)[1]
            for key, content in contents.items():
                if content != saved_contents[key]:
                    raise ValueError(f"cannot restart run {run} from its record: the input {key!r} has other content")
            return source.read(saved_name)

        app._simulate(restart=saved_record)
        if source is self._file:
            self.n_restarted += 1
            return
        self.n_extended += source is not None
        assert app._artifacts is not None and app._artifacts.projection is not None
        record = app._artifacts.projection.restart_record
        assert record is not None
        self._file.write([(name, pack_record(record))])


@contextmanager
def open_sweep_records(
    path: Path, extend_from: Path | None, config: Mapping[str, Any], grid: Mapping[str, Sequence[Any]], years: int
) -> Iterator[SweepRecords]:
    """The records in the file at ``path``, new or from an earlier call of the same sweep over ``years``."""
    header = {
        **config,
        "study": "sweep",
        "projection_years": years,
        "sweep": grid,
        # A run's number depends on it.
        "order of the [sweep] keys": list(grid),
    }
    if extend_from is None:
        shorter = None
    elif "projection_years" in grid:
        raise ValueError("--extend-from cannot extend a sweep that varies projection_years")
    else:
        shorter = RestartFile.open(extend_from, header, {}, may_differ=["projection_years"])
    try:
        if shorter is not None and years <= (saved_years := shorter.config["projection_years"]):
            raise ValueError(f"{extend_from} has a horizon of {saved_years} year(s); set projection_years above that")
        opened = (
            RestartFile.open(path, header, {}, writable=True) if path.exists() else RestartFile.create(path, header, {})
        )
        with opened as file:
            yield SweepRecords(file, shorter)
    finally:
        if shorter is not None:
            shorter.close()

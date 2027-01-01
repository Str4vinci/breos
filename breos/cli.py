"""Command line interface for BREOS."""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import functools
import hashlib
import importlib.util
import itertools
import json
import logging
import logging.handlers
import multiprocessing
import os
import shlex
import signal
import sqlite3
import sys
import tomllib
import warnings
from collections.abc import Callable, Iterator
from contextlib import nullcontext, suppress
from dataclasses import asdict
from multiprocessing.connection import wait
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Sequence

from breos._run_summary import format_run_summary
from breos._sweep_restart import SavedRun, open_sweep_records, refuse_unsaved_run, simulate_saved
from breos._weather_cache import CACHE_DIR_VARIABLE, cache_directory, clear_cache
from breos.app import App, _revalued_config
from breos.app_config import (
    ALLOWED_CONFIG_KEYS,
    APP_CONFIG_FIELDS,
    NESTED_TABLE_SPECS,
    ResolvedAppConfig,
    normalize_config_keys,
    override_config,
    resolve_app_config,
    validate_montecarlo_config,
)
from breos.app_inputs import _input_cache_key, reuse_prepared_inputs
from breos.app_results import _infinity_as_text
from breos.config_schema import MappingOf, unknown_keys_message
from breos.constants import _ROUND_TRIP_EFFICIENCY
from breos.degradation import get_battery_model_profile, list_battery_models
from breos.execution import EXECUTION_BACKENDS, limit_worker_threads
from breos.io import nonfinite_to_none
from breos.load_profiles import PROFILES, resolve_profile_file
from breos.meter_files import METER_SOURCES
from breos.pv_modules import MODULES
from breos.resources import load_config_json
from breos.solar import resolve_pvwatts_losses
from breos.utils import package_version

if TYPE_CHECKING:
    import pandas as pd

# Printed as one line instead of a traceback. ImportError covers a missing
# optional extra, such as numba for execution_backend="numba".
_REPORTED_ERRORS = (ImportError, OSError, TypeError, ValueError, RuntimeError, sqlite3.Error)


def _load_config(path: Path) -> dict[str, Any]:
    return _parse_config(path, path.read_bytes())


def _parse_config(path: Path, raw: bytes) -> dict[str, Any]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".toml":
            data = tomllib.loads(raw.decode("utf-8"))
        elif suffix == ".json":
            data = json.loads(raw)
        else:
            raise ValueError("Config file must be TOML or JSON")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Config file must contain an object at the top level")
    return normalize_config_keys(data)


def _build_config(args: argparse.Namespace) -> dict[str, Any]:
    config = _load_config(args.config) if args.config else {}

    overrides: dict[str, Any] = {}
    for key, field in APP_CONFIG_FIELDS.items():
        if not field.cli_flags:
            continue
        value = getattr(args, key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"'{field.cli_flags[0]}' is empty; give a value or leave the flag out")
        if field.normalizer is not None:
            value = field.normalizer(value)
        overrides[key] = value

    # Every flag sets one top-level scalar, which replaces the file's value.
    return {**override_config(config, overrides), **overrides}


def _json_text(data: Any, what: str, **kwargs: Any) -> str:
    """Serialise user-facing output as strict JSON.

    ``NaN`` and ``Infinity`` are not JSON, and many parsers reject them. A
    payload whose metrics can be undefined goes through
    :func:`breos.io.nonfinite_to_none` first; any non-finite value left after
    that is a bug, so it fails here instead of writing an invalid file.
    """
    try:
        return json.dumps(data, allow_nan=False, **kwargs)
    except ValueError as exc:
        raise ValueError(f"Cannot write {what} as JSON: it contains a non-finite number (NaN or Infinity)") from exc


def _run(args: argparse.Namespace) -> int:
    config = _build_config(args)
    _ignore_unused_runner_sections(config, command="run")
    if args.output:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # The run below gives the same warnings.
            inputs = _run_input_files(resolve_app_config(config))
        if args.config is not None:
            inputs.append(args.config)
        _check_output_paths(inputs, [args.output], "run output", make_parents=False)
    if args.dry_run:
        return _write_payload(_resolved_config_summary(config), args, "the resolved config")

    app = App(config)
    app.simulate()
    # An undefined metric (an LCOE with no production) is reported as null.
    result = nonfinite_to_none(app.result())
    # On a terminal, show the summary; pipes, redirects and --json get the JSON.
    show_summary = not args.json and sys.stdout.isatty()
    if args.output or not show_summary:
        _write_payload(result, args, "the run result")
    if show_summary:
        name = args.config.name if args.config else None
        print(format_run_summary(result, config_name=name, output=args.output))
    return 0


def _write_payload(data: dict[str, Any], args: argparse.Namespace, what: str) -> int:
    indent = args.indent if args.indent > 0 else None
    payload = _json_text(data, what, indent=indent)

    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


# The sections of the resolved-config summary, in output order. Each App key
# names its place through ``AppConfigField.summary``.
_SUMMARY_SECTIONS = ("location", "pv", "inverter", "load", "battery", "economics", "emissions", "simulation")


def _resolved_config_summary(config: dict[str, Any]) -> dict[str, Any]:
    """Summarise a raw App config: :func:`_config_summary` of its resolution."""
    return _config_summary(resolve_app_config(config))


def _config_summary(resolved: ResolvedAppConfig) -> dict[str, Any]:
    """Summarise a resolved App config without fetching weather or simulating.

    Every registered key appears at its ``AppConfigField.summary`` place, as
    configured after defaults and normalisation; ``None`` still means "not
    set" (an escalator that follows ``inflation_rate``, pvlib's albedo). Values
    the resolver derives (the location's coordinates, the tilt, azimuth and
    tracker axis, the module, the inverter AC rating, the load-profile file)
    then replace or join them. Key order within a section follows the
    registry.
    """
    cfg = resolved.cfg
    summary: dict[str, Any] = {"valid": True, **{section: {} for section in _SUMMARY_SECTIONS}}
    for name, field in APP_CONFIG_FIELDS.items():
        # Left out when unset, so the summary of other runs is unchanged.
        if name in ("period", "tariff_option") and cfg.get(name) is None:
            continue
        if field.summary is not None:
            section, key = field.summary.split(".")
            summary[section][key] = cfg.get(name)
    # A table can hold values JSON has no type for, such as a TOML date in
    # [tariff], or an unbounded limit; they are written as text, as in the
    # result's provenance.
    summary = json.loads(json.dumps(_infinity_as_text(summary), default=str))

    # A config is valid before its external profile file is in place, so a
    # missing file is reported rather than raised; several matches still raise.
    try:
        profile_file: str | None = resolve_profile_file(
            cfg["load_profile"], cfg["resolution"], cfg["rlp_directory"], cfg["load_profile_file"]
        ).label
        profile_file_error = None
    except FileNotFoundError as exc:
        profile_file, profile_file_error = None, str(exc)
    summary["location"].update(
        key=resolved.loc_key, latitude=resolved.lat, longitude=resolved.lon, timezone=resolved.timezone
    )
    summary["pv"].update(
        system_kwp=resolved.system_kwp,
        module=resolved.pv_module_key,
        arrays=resolved.pv_arrays or None,
        tilt=resolved.tilt,
        azimuth=resolved.azimuth,
        axis_azimuth=resolved.axis_azimuth,
        losses=resolve_pvwatts_losses(cfg["pv_loss_overrides"]),
    )
    summary["inverter"]["ac_rating_kw"] = (resolved.inverter_ac_capacity_w or 0.0) / 1000
    summary["load"].update(load_profile_file=profile_file, load_profile_file_error=profile_file_error)
    summary["battery"].update(
        round_trip_efficiency=cfg["battery_rte"] if cfg["battery_rte"] is not None else _ROUND_TRIP_EFFICIENCY,
        model_profile=(
            get_battery_model_profile(cfg["blast_model"]).as_dict() if cfg["blast_model"] is not None else None
        ),
    )
    summary["economics"]["currency"] = resolved.currency
    summary["emissions"]["enabled"] = resolved.emissions_params is not None
    summary["notes"] = [
        "This is a resolved configuration check only; no weather fetch or simulation was run.",
        "Packaged defaults are examples. Replace weather, load, PV, inverter, cost, and emissions inputs for real studies.",
    ]
    return summary


def _load_options(category: str) -> list[dict[str, Any]]:
    if category == "locations":
        locations = load_config_json("locations.json")
        return [
            {
                "key": key,
                "name": value.get("name", key),
                "latitude": value["latitude"],
                "longitude": value["longitude"],
                "timezone": value["timezone"],
            }
            for key, value in sorted(locations.items())
        ]

    if category == "modules":
        return [
            {
                "key": key,
                "power_w": module.Mpp,
                "name": module.Name or key,
                "celltype": module.celltype,
                "module_efficiency": module.Module_Efficiency,
                "bifaciality": module.bifaciality,
                "noct_c": module.NOCT,
            }
            for key, module in sorted(MODULES.items())
        ]

    if category == "cost-presets":
        presets = load_config_json("costs.json")
        return [
            {
                "key": key,
                # A preset's prices are in its own currency; BREOS does not convert.
                "currency": value["currency"],
                "electricity_cost_per_kwh": value.get("electricity_cost"),
                "export_price_per_kwh": value.get("electricity_sold_cost"),
                "storage_cost_per_kwh": value.get("storage_cost_per_kwh"),
                "sources": value["sources"],
                # The price groups without a survey or official source behind them.
                "provisional": value["provisional"],
            }
            for key, value in sorted(presets.items())
        ]

    if category == "emissions":
        emissions = load_config_json("emissions.json")
        return [
            {
                "key": key,
                "country": value["country"],
                "grid_intensity_gco2_kwh": value["average_grid_carbon_intensity_gco2_kwh"],
                "year": value["year"],
            }
            for key, value in sorted(emissions.items())
        ]

    if category == "load-profiles":
        return [
            {
                "key": key,
                "name": spec.name,
                "bundled": spec.bundled,
                "files": sorted(set(spec.files.values())),
                "requires_rlp_directory": not spec.bundled and key != "custom",
                "requires_load_profile_file": key == "custom",
            }
            for key, spec in PROFILES.items()
        ]

    if category == "battery-models":
        return list_battery_models()

    raise ValueError(f"Unknown list category: {category}")


def _format_options(category: str, rows: list[dict[str, Any]]) -> str:
    if category == "locations":
        return "\n".join(
            f"{row['key']}: {row['name']} ({row['latitude']}, {row['longitude']}, {row['timezone']})" for row in rows
        )
    if category == "modules":
        lines = []
        for row in rows:
            bifaciality = row["bifaciality"]
            noct = row["noct_c"]
            suffix = f", bifaciality {bifaciality * 100:.1f}%" if bifaciality is not None else ""
            suffix += f", NOCT {noct:.1f}°C" if noct is not None else ""
            lines.append(f"{row['key']}: {row['power_w']} W, {row['name']}{suffix}")
        return "\n".join(lines)
    if category == "cost-presets":
        return "\n".join(
            f"{row['key']}{'*' if row['provisional'] else ''}: buy {row['electricity_cost_per_kwh']} {row['currency']}/kWh, "
            f"sell {row['export_price_per_kwh']} {row['currency']}/kWh, "
            f"battery {row['storage_cost_per_kwh']} {row['currency']}/kWh"
            + (f" (* provisional: {', '.join(row['provisional'])})" if row["provisional"] else "")
            for row in rows
        )
    if category == "emissions":
        return "\n".join(
            f"{row['key']}: {row['country']}, {row['grid_intensity_gco2_kwh']} gCO2/kWh ({row['year']})" for row in rows
        )
    if category == "load-profiles":
        lines = []
        for row in rows:
            if row["bundled"]:
                status = "bundled"
            elif row["requires_load_profile_file"]:
                status = "your CSV via load_profile_file"
            else:
                status = f"external CSV via rlp_directory: {' or '.join(row['files'])}"
            lines.append(f"{row['key']}: {row['name']} ({status})")
        return "\n".join(lines)
    if category == "battery-models":
        return "\n".join(f"{row['key']}: {row['name']} ({row['chemistry']}, {row['cell_format']})" for row in rows)
    raise ValueError(f"Unknown list category: {category}")


def _list_options_command(args: argparse.Namespace) -> int:
    rows = _load_options(args.category)
    if args.json:
        print(_json_text(rows, f"the {args.category} list", indent=2))
    else:
        print(_format_options(args.category, rows))
    return 0


def _validate_config(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    sweep_points = None
    if "sweep" in config:
        # A sweep runs its points, never the base: each point must resolve,
        # and the base may leave out a key the grid supplies.
        grid = _normalise_sweep_grid(config["sweep"])
        base = {key: value for key, value in config.items() if key != "sweep"}
        summaries = [_resolved_config_summary(run_config) for _, run_config in _sweep_run_configs(base, grid)]
        sweep_points = len(summaries)
        payload = {**summaries[0], "sweep": {"points": sweep_points, "summary_of": "the first point"}}
    else:
        payload = _resolved_config_summary(config)
    if args.json:
        print(_json_text(payload, "the config summary", indent=2))
    else:
        print(f"Config OK: {args.config}")
        if sweep_points is not None:
            print(f"Sweep: {sweep_points} points, each valid; the lines below describe the first")
        print(f"Location: {payload['location']['key'] or 'custom'} ({payload['location']['timezone']})")
        print(f"PV: {payload['pv']['n_modules']} modules, {payload['pv']['system_kwp']:.3f} kWp")
        print(f"Inverter AC rating: {payload['inverter']['ac_rating_kw']:.3f} kW")
        load = payload["load"]
        source = load["load_profile_file"] or f"file not found yet: {load['load_profile_file_error']}"
        print(f"Load profile: {load['load_profile']} at {load['resolution']}, from {source}")
        print(f"Battery: {payload['battery']['capacity_kwh']} kWh")
        print(f"Cost preset: {payload['economics']['cost_preset'] or 'none'}")
        print(f"Currency: {payload['economics']['currency']}")
        print(f"Emissions: {payload['emissions']['country'] or 'disabled'}")
        period = payload["simulation"].get("period")
        if period is not None:
            print(f"Period: {period['start']} to {period['end']} (end exclusive); lifetime economics are skipped")
    return 0


def _ignore_unused_runner_sections(
    config: dict[str, Any],
    *,
    command: str,
    used_sections: frozenset[str] = frozenset(),
) -> None:
    """Warn about and remove runner tables that this command cannot use."""
    unused = sorted(({"montecarlo", "sweep"} - used_sections) & config.keys())
    if not unused:
        return
    section_names = ", ".join(f"[{name}]" for name in unused)
    warnings.warn(
        f"breos {command} does not use {section_names}; ignoring these runner sections",
        UserWarning,
        stacklevel=2,
    )
    for name in unused:
        config.pop(name, None)


def _normalise_sweep_grid(raw_grid: Any) -> dict[str, list[Any]]:
    """Validate and normalise a ``[sweep]`` section into parameter lists."""
    if not isinstance(raw_grid, dict):
        raise TypeError("Sweep config must contain a [sweep] table with parameter arrays.")

    grid: dict[str, list[Any]] = {}

    def add_entries(entries: dict[str, Any], prefix: str = "") -> None:
        for raw_key, values in entries.items():
            key = raw_key.replace("-", "_")
            dotted_key = f"{prefix}.{key}" if prefix else key
            if isinstance(values, dict):
                add_entries(values, dotted_key)
                continue
            if not isinstance(values, list) or not values:
                raise ValueError(f"sweep.{dotted_key} must be a non-empty array of values")
            if dotted_key in grid:
                raise ValueError(f"Duplicate sweep key '{dotted_key}'")
            grid[dotted_key] = values

    add_entries(raw_grid)

    if not grid:
        raise ValueError("Sweep config must define at least one parameter under [sweep].")

    for key in grid:
        _check_sweep_key(key)

    keys = set(grid)
    for key in keys:
        parts = key.split(".")
        for index in range(1, len(parts)):
            parent = ".".join(parts[:index])
            if parent in keys:
                raise ValueError(f"Sweep keys '{parent}' and '{key}' conflict")
    return grid


def _sweep_run_configs(
    config: dict[str, Any], grid: dict[str, list[Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Each grid point's varied values and run config, in sweep order."""
    keys = list(grid)
    runs = []
    for values in itertools.product(*(grid[key] for key in keys)):
        varied = dict(zip(keys, values, strict=True))
        runs.append((varied, _apply_sweep_values(config, varied)))
    return runs


def _check_sweep_key(key: str) -> None:
    """Check one sweep key against the config registry.

    A top-level key must be registered. A dotted key must name a key of a
    nested table (``costs``, ``battery_indoor_model``, ``tariff``,
    ``reference_tariff``, ``smart_charging``), and may go further only into a free-form mapping,
    as deep as it allows: ``tariff.import_prices.P1``, or
    ``tariff.import_prices.winter.P1`` for prices by month season. Values are
    checked later, when each run's config is resolved.
    """
    parts = key.split(".")
    top_level = parts[0]
    if top_level not in ALLOWED_CONFIG_KEYS:
        raise ValueError(unknown_keys_message({key: None}, ALLOWED_CONFIG_KEYS, noun="sweep key"))
    if top_level == "costs" and len(parts) == 1:
        # A whole [costs] table per run would drop the file's other overrides.
        available = ", ".join(f"costs.{name}" for name in sorted(NESTED_TABLE_SPECS["costs"].keys))
        raise ValueError(f"Unknown sweep key '{key}'. Available: {available}")
    if len(parts) == 1:
        return
    spec = NESTED_TABLE_SPECS.get(top_level)
    if spec is None:
        tables = ", ".join(f"'{name}'" for name in sorted(NESTED_TABLE_SPECS))
        raise ValueError(f"Unknown sweep key '{key}'. Dotted keys are supported only under {tables}.")
    table_key = parts[1]
    if table_key not in spec.keys:
        available = ", ".join(f"{top_level}.{name}" for name in sorted(spec.keys))
        raise ValueError(f"Unknown sweep key '{key}'. Available: {available}")
    if len(parts) == 2:
        return
    checker = spec.keys[table_key]
    if not isinstance(checker, MappingOf):
        raise ValueError(
            f"Unknown sweep key '{key}'. '{top_level}.{table_key}' is not a table of named entries; "
            f"sweep '{top_level}.{table_key}' itself."
        )
    if len(parts) > 2 + checker.depth:
        if checker.depth == 1:
            levels = f"one more level, the entry name, as in '{top_level}.{table_key}.{parts[2]}'"
        else:
            levels = (
                f"at most {checker.depth} more levels, as in '{top_level}.{table_key}.{parts[2]}' or "
                f"'{top_level}.{table_key}.{parts[2]}.{parts[3]}'"
            )
        raise ValueError(f"Unknown sweep key '{key}'. '{top_level}.{table_key}' takes {levels}.")


def _apply_sweep_values(config: dict[str, Any], varied: dict[str, Any]) -> dict[str, Any]:
    """Return a run config with top-level or dotted sweep values applied.

    A value replaces the base's alternative key, as a CLI flag does
    (``inverter_ac_rating_kw`` over a base ``inverter_loading_ratio``).
    """
    result = override_config(copy.deepcopy(config), varied)
    for key, value in varied.items():
        parts = key.split(".")
        target = result
        for part in parts[:-1]:
            child = target.get(part)
            if child is None:
                child = {}
                target[part] = child
            if not isinstance(child, dict):
                raise TypeError(f"Cannot apply sweep key '{key}': '{part}' is not a table/dict")
            target = child
        target[parts[-1]] = value
    return result


def _dates_as_text(value: Any) -> Any:
    """``value`` with every date, time and datetime as ISO text, inside tables and lists too."""
    if isinstance(value, dict):
        return {key: _dates_as_text(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dates_as_text(item) for item in value]
    return value.isoformat() if isinstance(value, (dt.date, dt.time)) else value


def _csv_cell(value: Any) -> Any:
    """Return a stable scalar representation for CSV output."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def _scalar_result_items(result: dict[str, Any]) -> dict[str, Any]:
    """Keep only top-level scalar result metrics for a sweep row."""
    scalars: dict[str, Any] = {}
    for key, value in result.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            scalars[key] = value
    return scalars


def _write_sweep_csv(rows: list[dict[str, Any]], output: Path) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    # Every cell is made before the file is opened: a value that fails leaves no partial file.
    cells = [{key: _csv_cell(value) for key, value in row.items()} for row in rows]

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cells)


def _sweep_row(
    run_idx: int, varied: dict[str, Any], resolved: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """One sweep CSV row: the run, its varied values, resolved sizing and scalar results."""
    row: dict[str, Any] = {
        "run": run_idx,
        "breos_version": package_version(),
        # Every money column of the row is in this currency.
        "currency": resolved["economics"]["currency"],
    }
    # An unbounded value is "inf", which the JSON summary keeps and replays. A
    # TOML date is its ISO text, which the config takes as well.
    row.update({f"param_{key}": _dates_as_text(_infinity_as_text(value)) for key, value in varied.items()})
    row.update(
        {
            "resolved_location": resolved["location"]["key"] or "custom",
            "resolved_n_modules": resolved["pv"]["n_modules"],
            "resolved_battery_kwh": resolved["battery"]["capacity_kwh"],
            "resolved_pv_kwp": resolved["pv"]["system_kwp"],
            "resolved_inverter_ac_kw": resolved["inverter"]["ac_rating_kw"],
        }
    )
    row.update(_scalar_result_items(result))
    return row


# Money keys a sweep re-prices with App.revalue instead of simulating again.
# Re-pricing them gives the same floats as a new simulation. Tariff, export,
# vehicle, currency and cost-preset changes still simulate: a tariff on its own
# schedule is summed by period and agrees only to rounding, and a cost preset
# can change the currency.
_SWEEP_PRICE_KEYS = frozenset(
    {
        "battery_inverter_lifetime_years",
        "battery_replacement_cost",
        "costs",
        "discount_rate",
        "export_tax",
        "import_price_escalation",
        "inflation_rate",
        "inverter_lifetime_years",
        "loan",
        "om_escalation",
        "replacement_cost_learning",
        "sell_price_inflation",
        "support",
        "terminal_value",
    }
)


def _sweep_price_group_key(run_config: dict[str, Any]) -> str | None:
    """The run's config without its re-priced money keys, or None if it always simulates.

    Economic replacement decides its replacements on the prices, and a run
    with tariff options keeps no flows to choose again from: each simulates.
    """
    config = normalize_config_keys(run_config)
    if config.get("battery_replacement_decision") == "economic" or config.get("tariff_option"):
        return None
    return _config_text({key: value for key, value in config.items() if key not in _SWEEP_PRICE_KEYS})


def _sweep_price_changes(base: dict[str, Any], run_config: dict[str, Any]) -> dict[str, Any] | None:
    """The revalue() changes that turn ``base`` into ``run_config``, or None if they cannot."""
    old, new = normalize_config_keys(base), normalize_config_keys(run_config)
    if any(key in old and key not in new for key in _SWEEP_PRICE_KEYS):
        return None
    changes = {
        key: new[key]
        for key in _SWEEP_PRICE_KEYS
        if key in new and _config_text(new[key]) != _config_text(old.get(key))
    }
    return changes if _config_text(_revalued_config(old, changes)) == _config_text(new) else None


def _config_text(value: Any) -> str:
    """Compare configs as text: 0.0 equals -0.0, which a result can still tell apart."""
    return json.dumps(value, sort_keys=True, default=repr)


class _SweepRun(NamedTuple):
    """One grid point: its place in the grid, varied values, run config and resolved summary."""

    place: int
    varied: dict[str, Any]
    config: dict[str, Any]
    summary: dict[str, Any]
    # The revalue() changes that price the run from the first run of its group; None for that first run.
    changes: dict[str, Any] | None


# The runs that share one simulation, the simulated one first, and what the restart file holds of that one.
_SweepTask = tuple[list[_SweepRun], SavedRun | None]
# Their CSV rows by place in the grid.
_SweepRows = dict[int, dict[str, Any]]
# Takes the number of a simulated run and its record for the restart file.
_SaveRecord = Callable[[int, tuple[str, bytes]], None]


def _run_sweep_group(task: _SweepTask, save: _SaveRecord) -> _SweepRows:
    """Simulate the first run of a group, ``save`` its record if there is a restart file, and price the others from it."""
    (first, *repriced), saved = task
    app = App(first.config)
    if saved is None:
        app.simulate()
    else:
        save(first.place + 1, simulate_saved(app, first.place + 1, saved))
    rows = {first.place: _sweep_row(first.place + 1, first.varied, first.summary, app.result())}
    for run in repriced:
        assert run.changes is not None
        rows[run.place] = _sweep_row(run.place + 1, run.varied, run.summary, app.revalue(run.changes))
    return rows


class _LogToParent(logging.handlers.QueueHandler):
    """Sends a worker's log records, as text, over its connection."""

    queue: Any

    def enqueue(self, record: logging.LogRecord) -> None:
        self.queue.send(("log", record))


def _sweep_worker(connection: Any) -> None:
    """Run the groups that the parent sends, and send it each record, warning, log message and row.

    A message is a pair of its kind and its content. "ready" and "rows" ask for the next group.
    """
    # Ctrl-C reaches every process of the terminal. The parent stops the workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    limit_worker_threads()
    logging.getLogger().addHandler(_LogToParent(connection))
    connection.send(("ready", {}))
    # One input preparation is kept between the groups. Without a parent, the connection ends.
    with reuse_prepared_inputs(), suppress(EOFError):
        while True:
            task = connection.recv()
            answer: tuple[str, Any]
            with warnings.catch_warnings(record=True) as caught:
                try:
                    answer = "rows", _run_sweep_group(task, lambda *record: connection.send(("record", record)))
                except _REPORTED_ERRORS as exc:
                    # Only its text is printed, and some errors of other libraries lose it between processes.
                    answer = "error", str(exc)
            for w in caught:
                connection.send(("warning", (str(w.message), w.category, w.filename, w.lineno)))
            connection.send(answer)


def _run_sweep_groups(
    tasks: Iterator[_SweepTask], n_tasks: int, n_procs: int, save: _SaveRecord, finish: Callable[[_SweepRows], None]
) -> None:
    """Run each group and give its record to ``save`` and its rows to ``finish``, in this process, once they are ready."""
    if n_procs > 1 and n_tasks > 2:
        # The first alone, so that the workers find the downloaded weather and the compiled code on disk.
        finish(_run_sweep_group(next(tasks), save))
        _run_in_sweep_workers(tasks, min(n_procs, n_tasks - 1), save, finish)
        return
    with reuse_prepared_inputs():
        for task in tasks:
            finish(_run_sweep_group(task, save))


def _run_in_sweep_workers(
    tasks: Iterator[_SweepTask], n_procs: int, save: _SaveRecord, finish: Callable[[_SweepRows], None]
) -> None:
    # A fresh process on every system: a forked one would hold the open restart file and none of the solver's threads.
    context = multiprocessing.get_context("spawn")
    # Its connection and process. The connection has another type on Windows.
    workers: dict[Any, Any] = {}
    # One registry for the sweep, so that a warning of another library is shown once. The same for a log message.
    shown: dict[Any, Any] = {}
    logged: set[tuple[str, str]] = set()
    if sys.platform == "win32":
        # It can wait for 63 connections at once.
        n_procs = min(n_procs, 60)
    try:
        for _ in range(n_procs):
            connection, its_end = context.Pipe()
            workers[connection] = context.Process(target=_sweep_worker, args=(its_end,), daemon=True)
            workers[connection].start()
            # Only the worker holds its end now, so the connection ends when the worker does.
            its_end.close()
        busy = list(workers)
        while busy:
            # Not without a limit: on Windows, Ctrl-C does not end such a wait.
            ready: list[Any] = wait(busy, timeout=0.5)
            for connection in ready:
                kind, content = connection.recv()
                if kind == "record":
                    save(*content)
                elif kind == "warning":
                    text, category, filename, line = content
                    warnings.warn_explicit(text, category, filename, line, registry=shown)
                elif kind == "log":
                    if (content.name, content.getMessage()) not in logged:
                        logged.add((content.name, content.getMessage()))
                        logging.getLogger(content.name).handle(content)
                elif kind == "error":
                    raise RuntimeError(content)
                else:
                    finish(content)
                    task = next(tasks, None)
                    if task is None:
                        busy.remove(connection)
                    else:
                        connection.send(task)
    except (EOFError, ConnectionResetError, BrokenPipeError):
        raise RuntimeError(
            "a process of the sweep stopped before its run was done. Without another error above, the computer may "
            "have run out of memory; try a smaller --n-procs"
        ) from None
    finally:
        # Also after an error or Ctrl-C: nothing that a worker still does is needed.
        started = [process for process in workers.values() if process.pid is not None]
        for process in started:
            process.terminate()
        for process in started:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        for connection in workers:
            connection.close()


def _sweep(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    _ignore_unused_runner_sections(config, command="sweep", used_sections=frozenset({"sweep"}))
    raw_grid = config.pop("sweep", None)
    if raw_grid is None:
        raise ValueError("Sweep config must include a [sweep] section.")
    restart_file, extend_from = args.restart_file, args.extend_from
    if extend_from is not None and restart_file is None:
        raise ValueError("--extend-from also needs --restart-file, a new file for the new sweep")
    if args.n_procs < 1:
        raise ValueError("--n-procs must be at least 1")

    grid = _normalise_sweep_grid(raw_grid)
    # Every grid point is resolved before the first one runs, so a bad
    # combination (a tariff period the schedule lacks) fails in seconds, not
    # after the runs before it. Each App is built only when it runs, so a
    # finished run's result is not held until the sweep ends.
    runs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    # Runs that differ only in keys the input stage never reads (a tariff, a
    # battery size) share one preparation of weather, PV and load (#181).
    # They run grouped by input configuration, so the one-entry cache serves
    # each group; the CSV keeps the grid order.
    input_keys: list[str | None] = []
    backends: set[str] = set()
    requested_backends: set[str] = set()
    years = 0
    # A dict keeps each file once, in the order the runs name them.
    inputs = dict.fromkeys([args.config] if extend_from is None else [args.config, extend_from])
    for varied, run_config in _sweep_run_configs(config, grid):
        resolved = resolve_app_config(run_config)
        inputs.update(dict.fromkeys(_run_input_files(resolved)))
        if restart_file is not None:
            refuse_unsaved_run(len(runs) + 1, resolved)
        if extend_from is not None and resolved.period is not None:
            raise ValueError("--extend-from cannot extend a [period] sweep, because it has no project horizon")
        backends.add(resolved.cfg["execution_backend"])
        requested_backends.add(resolved.requested_execution_backend)
        years = years or resolved.cfg["projection_years"]
        runs.append((varied, run_config, _config_summary(resolved)))
        input_keys.append(_input_cache_key(resolved.cfg, resolved))
    outputs = [args.output] if restart_file is None else [restart_file, args.output]
    _check_output_paths(list(inputs), outputs, "sweep output")
    if restart_file is not None:
        _check_writable([restart_file], make_parents=False)
    if len(runs) > 1 and "auto" in requested_backends:
        _suggest_numba("auto")
    # simulated_by[index] is the run whose simulation prices this one: itself,
    # or the first run of its price group when revalue() can reach it.
    simulated_by = list(range(len(runs)))
    changes_for: dict[int, dict[str, Any]] = {}
    first_priced: dict[str, int] = {}
    for index, (_, run_config, _) in enumerate(runs):
        key = _sweep_price_group_key(run_config)
        if key is None:
            continue
        first = first_priced.setdefault(key, index)
        if first != index and (changes := _sweep_price_changes(runs[first][1], run_config)) is not None:
            simulated_by[index] = first
            changes_for[index] = changes
    first_seen: dict[str | None, int] = {}
    for index, key in enumerate(input_keys):
        first_seen.setdefault(key, index)
    # A price group runs whole, where its simulated run prepares inputs: a
    # price key such as battery_replacement_cost is also in the input key.
    order = sorted(
        range(len(runs)), key=lambda index: (first_seen[input_keys[simulated_by[index]]], simulated_by[index])
    )
    groups: dict[int, list[_SweepRun]] = {}
    for index in order:
        groups.setdefault(simulated_by[index], []).append(_SweepRun(index, *runs[index], changes_for.get(index)))
    by_index: dict[int, dict[str, Any]] = {}
    opened: Any = nullcontext()
    if restart_file is not None:
        # What ran, not "auto" or a default that the file leaves out.
        ran = _dates_as_text({**config, "execution_backend": ", ".join(sorted(backends))})
        opened = open_sweep_records(restart_file, extend_from, ran, _dates_as_text(grid), years)
    with opened as records:

        def save(run: int, record: tuple[str, bytes]) -> None:
            records.store(run, record)

        # One by one, so that the records of a long sweep are not all in memory.
        tasks = ((group, None if records is None else records.saved(first + 1)) for first, group in groups.items())
        _run_sweep_groups(tasks, len(groups), args.n_procs, save, by_index.update)
    rows = [by_index[index] for index in range(len(runs))]

    _write_sweep_csv(rows, args.output)

    if args.json:
        payload = {"runs": len(rows), "results_csv": str(args.output), "rows": nonfinite_to_none(rows)}
        if records is not None:
            payload["from_restart_file"] = records.n_restarted
        print(_json_text(payload, "the sweep summary", indent=2))
    else:
        print(f"Sweep: {len(rows)} runs written to {args.output}")
        if records is not None:
            started = f"{records.n_restarted} continued from {restart_file}"
            if extend_from is not None:
                started += f" and {records.n_extended} extended from {extend_from}"
            print(f"Simulated runs: {len(runs) - len(changes_for)}, of which {started}")
    return 0


def _run_input_files(resolved: ResolvedAppConfig) -> list[Path]:
    """The weather, load, battery temperature, price and car trip files that a run reads."""
    from breos.weather import _weather_metadata_sidecar_path, parse_weather_filename

    cfg = resolved.cfg
    cache = Path("weather")
    if cfg["weather_file"] is not None:
        weather = [Path(cfg["weather_file"])]
    elif cfg["weather_provider"] != "pvgis":
        weather = []
    elif resolved.loc_key and cache.is_dir():
        # Every saved typical year of the site: the run picks one of them.
        parsed = [(path, parse_weather_filename(path.name)) for path in cache.iterdir()]
        weather = [p for p, name in parsed if name and (name["location"], name["type"]) == (resolved.loc_key, "tmy")]
    else:
        weather = []
    if resolved.smart_charging is not None:
        weather += [Path(path) for path in resolved.smart_charging.forecast_weather_files]
    return [*weather, *map(_weather_metadata_sidecar_path, weather), *_load_and_vehicle_files(resolved)]


def _load_and_vehicle_files(resolved: ResolvedAppConfig) -> list[Path]:
    """The load, battery temperature and car trip files that a run reads."""
    from breos.vehicle.config import VehicleScheduleSpec

    cfg = resolved.cfg
    files: list[Path] = []
    try:
        load = resolve_profile_file(
            cfg["load_profile"], cfg["resolution"], cfg["rlp_directory"], cfg["load_profile_file"]
        )
        if isinstance(load.source, (str, Path)):
            files.append(Path(load.source))
    except FileNotFoundError:
        pass  # The run reports it.
    for tariff in (resolved.tariff, *(change.tariff for change in resolved.tariff_changes)):
        if tariff is not None and tariff.price_series is not None:
            files.append(Path(tariff.price_series.path))
    temperatures = [cfg["battery_temperature"]]
    if resolved.vehicle is not None:
        temperatures.append(resolved.vehicle.battery_temperature)
        schedule = resolved.vehicle.schedule
        if isinstance(schedule, VehicleScheduleSpec) and schedule.file is not None:
            files.append(Path(schedule.file))
    files += [Path(value) for value in temperatures if isinstance(value, str) and value.lower() != "weather"]
    return files


def _check_output_paths(
    inputs: list[Path], outputs: list[Path], what: str = "Monte Carlo output", make_parents: bool = True
) -> None:
    """Check all destinations before writing any file, including links to existing files."""
    protected = [path.resolve() for path in inputs]
    for output in outputs:
        path = output.resolve()
        for other in protected:
            if path == other or (path.exists() and other.exists() and path.samefile(other)):
                raise ValueError(f"{what} {output} conflicts with an input or another output ({other})")
        protected.append(path)
    _check_writable(outputs, make_parents)


def _check_table_format(path: Path) -> None:
    """Refuse a Parquet table before a long run when nothing can write it."""
    if path.suffix.lower() == ".parquet" and importlib.util.find_spec("pyarrow") is None:
        raise ValueError(f'writing {path} needs pyarrow: pip install "breos[parquet]", or name a .csv file')


def _write_table(table: pd.DataFrame, path: Path) -> None:
    """Write ``table`` as Parquet when the name ends in ``.parquet``, and as CSV otherwise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        table.to_parquet(path, engine="pyarrow", compression="zstd", index=False)
    else:
        table.to_csv(path, index=False)


def _check_writable(outputs: list[Path], make_parents: bool = True) -> None:
    """Refuse a destination that cannot be written, before a long run and without touching the file."""
    for output in outputs:
        if output.is_dir():
            raise ValueError(f"cannot write {output}: it is a folder")
        if output.exists():
            # Only a regular file: a terminal or a pipe can be open for writing whatever its permissions say.
            if output.is_file() and not os.access(output, os.W_OK):
                raise ValueError(f"cannot write {output}: no permission")
            continue
        # A new file needs its folder. A link to a missing file creates that file, so follow it.
        # The studies make the folders of the path as written, never those a link points into.
        folder = output.resolve().parent
        while make_parents and not output.is_symlink() and not folder.exists() and folder != folder.parent:
            folder = folder.parent
        if not folder.is_dir():
            raise ValueError(f"cannot write {output}: {folder} is not an existing folder")
        if not os.access(folder, os.W_OK):
            raise ValueError(f"cannot write {output}: no permission in {folder}")


def _suggest_numba(requested: str | None) -> None:
    """Suggest Numba on stderr for a study of many runs, when ``auto`` does not find it."""
    from breos._numba_dispatch import numba_available

    if requested in (None, "auto") and not numba_available():
        print(
            "breos: Numba is not available, and most studies are much faster with it. "
            'Install it with: pip install "breos[fast]"',
            file=sys.stderr,
        )


def _montecarlo(args: argparse.Namespace) -> int:
    from breos.montecarlo import MonteCarloSettings, run_montecarlo
    from breos.weather import _file_sha256, _weather_metadata_sidecar_path

    raw_config = args.config.read_bytes()
    config_digest = hashlib.sha256(raw_config).hexdigest()
    config = _parse_config(args.config, raw_config)
    _ignore_unused_runner_sections(config, command="montecarlo", used_sections=frozenset({"montecarlo"}))
    if args.rlp_directory is not None:
        config["rlp_directory"] = str(args.rlp_directory)
    if getattr(args, "irradiance_resampling", None) is not None:
        config["irradiance_resampling"] = args.irradiance_resampling
    if getattr(args, "irradiance_decomposition", None) is not None:
        config["irradiance_decomposition"] = args.irradiance_decomposition

    # Report a typo such as [montecarlo].weather_fille before a missing-file
    # error. The runner validates the full App config before weather access.
    mc_cfg = validate_montecarlo_config(config)

    weather_file = args.weather_file or mc_cfg.get("weather_file")
    if not weather_file:
        raise ValueError("Monte Carlo needs a weather file: set [montecarlo].weather_file or pass --weather-file.")

    # A flag beats the checked [montecarlo] table, and a setting neither gives
    # keeps its MonteCarloSettings default. An unset execution_backend lets
    # run_montecarlo fall back to the top-level key, the same order a Python
    # caller gets.
    flags = {
        "n_runs": args.runs,
        "years_per_run": args.years,
        "load_uncertainty": args.load_uncertainty,
        "load_distribution": args.load_distribution,
        "target_year": args.target_year,
        "weather_start_year": args.weather_start_year,
        "weather_end_year": args.weather_end_year,
        "seed": args.seed,
        "collect_yearly": args.collect_yearly,
        "n_procs": args.n_procs,
        "execution_backend": args.execution_backend,
        "model_uncertainty_pct": args.model_uncertainty,
        "import_price_uncertainty": args.import_price_uncertainty,
        "export_price_uncertainty": args.export_price_uncertainty,
        "price_correlation": args.price_correlation,
        "load_level_uncertainty": args.load_level_uncertainty,
        "import_price_growth_uncertainty": args.import_price_growth_uncertainty,
        "investment_uncertainty": args.investment_uncertainty,
        "om_uncertainty": args.om_uncertainty,
    }
    chosen = {name: value for name, value in mc_cfg.items() if name != "weather_file"}
    chosen.update({name: value for name, value in flags.items() if value is not None})
    settings = MonteCarloSettings(weather_file=str(weather_file), **chosen)

    out_path = args.output or Path("monte_carlo_results.csv")
    provenance_path = args.provenance_output or out_path.with_name(f"{out_path.stem}.provenance.json")
    if args.extend_from is not None and args.restart_file is None:
        raise ValueError("--extend-from also needs --restart-file, a new file for the new study")
    outputs = [out_path, provenance_path, *([] if args.restart_file is None else [args.restart_file])]
    yearly_path = None
    if settings.collect_yearly:
        yearly_path = args.yearly_output or out_path.with_name(
            f"{out_path.stem}_yearly{'.parquet' if out_path.suffix.lower() == '.parquet' else '.csv'}"
        )
        outputs.append(yearly_path)
    for table in (out_path, *([] if yearly_path is None else [yearly_path])):
        _check_table_format(table)

    weather_path = Path(settings.weather_file)
    inputs = [args.config, weather_path, *([] if args.extend_from is None else [args.extend_from])]
    sidecar = _weather_metadata_sidecar_path(weather_path)
    if sidecar.exists():
        inputs.append(sidecar)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The study gives the same warnings.
        inputs += _load_and_vehicle_files(resolve_app_config(config, horizon=settings.years_per_run))
    _check_output_paths(inputs, outputs)
    if args.plots:
        # Fail before the run, not after it, when the plots extra is missing.
        import breos.plotting  # noqa: F401

    if args.restart_file is not None:
        _check_writable([args.restart_file], make_parents=False)
    _suggest_numba(settings.execution_backend or config.get("execution_backend"))

    def show(finished: int, runs: int) -> None:
        print(f"\r{finished} of {runs} runs", end="\n" if finished == runs else "", file=sys.stderr, flush=True)

    result = run_montecarlo(
        config,
        settings,
        restart_file=args.restart_file,
        extend_from=args.extend_from,
        progress=show if args.progress else None,
    )
    # The weather loader records the digest when it reads the source, which
    # may have changed by the time a long simulation finishes.
    metadata = result.provenance.get("runtime_weather", {}).get("metadata", {})
    weather_digest = metadata.get("sha256") or _file_sha256(weather_path)
    # Links and folders may have changed during a long study.
    _check_output_paths(inputs, outputs)

    # A file keeps no attrs, so each row names the currency of its money.
    currency = result.provenance["currency"]
    _write_table(result.runs.assign(currency=currency), out_path)
    if yearly_path is not None and result.yearly is not None:
        _write_table(result.yearly.assign(currency=currency), yearly_path)

    provenance = {
        **result.provenance,
        "command": shlex.join([sys.executable, *sys.argv]),
        "config_file": str(args.config.resolve()),
        "config_file_sha256": config_digest,
        "weather_file": str(Path(settings.weather_file).resolve()),
        "weather_file_sha256": weather_digest,
        "runs_csv": str(out_path),
        "runs_csv_sha256": _file_sha256(out_path),
        "yearly_csv": str(yearly_path) if yearly_path is not None else None,
        "yearly_csv_sha256": _file_sha256(yearly_path) if yearly_path is not None else None,
        # A statistic with no defined value is written as null.
        "summary": nonfinite_to_none(result.summary),
        "yield_exceedance": result.yield_exceedance,
        "solver": result.solver,
    }
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(_json_text(provenance, "the Monte Carlo provenance", indent=2, default=str) + "\n")

    plots_dir = None
    if args.plots:
        from contextlib import ExitStack

        from matplotlib import pyplot as plt

        from breos.plotting import _finish, plot_montecarlo_simulation

        # The available metrics determine which plots exist. Check their
        # actual filenames before saving any plot.
        plots_dir = out_path.parent / "plots"
        figures = plot_montecarlo_simulation(result.runs, verbose=False)
        with ExitStack() as stack:
            for figure in figures.values():
                stack.callback(plt.close, figure)
            _check_output_paths(inputs + outputs, [plots_dir / f"{name}.png" for name in figures])
            for name, figure in figures.items():
                _finish(figure, str(plots_dir), f"{name}.png")
        if not args.json:
            print(f"Monte Carlo plots saved to: {plots_dir}")

    limits = None
    if args.sampling_error:
        from breos.montecarlo_statistics import sampling_limits

        limits = sampling_limits(result)
    if args.json:
        payload = {
            "result_schema_version": result.provenance["result_schema_version"],
            "currency": result.provenance["currency"],
            "settings": asdict(settings),
            "summary": nonfinite_to_none(result.summary),
            "yield_exceedance": result.yield_exceedance,
            "solver": result.solver,
            "available_years": result.available_years,
            "results_csv": str(out_path),
            "yearly_csv": str(yearly_path) if yearly_path is not None else None,
            "provenance_json": str(provenance_path),
        }
        if limits is not None:
            payload["sampling_error"] = nonfinite_to_none({"npv_savings": limits.to_dict(orient="index")})
        if args.restart_file is not None:
            payload["restart"] = result.provenance["restart"]
        if plots_dir is not None:
            payload["plots_directory"] = str(plots_dir)
        print(_json_text(payload, "the Monte Carlo summary", indent=2))
        return 0

    print(
        f"Monte Carlo: {settings.n_runs} runs x "
        f"{settings.years_per_run or 'config'} years, "
        f"weather years {min(result.available_years)}-{max(result.available_years)} "
        f"({len(result.available_years)} available)"
    )
    if args.restart_file is not None:
        counts = result.provenance["restart"]
        started = f"{counts['from_restart_file']} continued from {args.restart_file}"
        if args.extend_from is not None:
            started += f" and {counts['from_earlier_study']} extended from {args.extend_from}"
        print(f"Runs: {settings.n_runs}, of which {started}")
    print(f"Per-run results written to: {out_path}")
    if yearly_path is not None:
        print(f"Per-year trajectory results written to: {yearly_path}")
    print(f"Provenance written to: {provenance_path}")
    print(f"{'metric':<28}{'runs':>12}{'mean':>12}{'p5':>12}{'p50':>12}{'p95':>12}")
    for metric, stats in result.summary.items():
        runs = f"{stats['count']}/{stats['n_runs']}"
        if "mean" not in stats:
            print(f"{metric:<28}{runs:>12}{'-':>12}{'-':>12}{'-':>12}{'-':>12}")
            continue
        print(
            f"{metric:<28}{runs:>12}{stats['mean']:>12.2f}{stats['p5']:>12.2f}{stats['p50']:>12.2f}{stats['p95']:>12.2f}"
        )
    exceedance = result.yield_exceedance
    if exceedance is not None:
        model = exceedance["model_uncertainty_pct"]
        basis = f"weather variability {exceedance['variability_pct']:.1f} %" + (
            f" and model uncertainty {model:.1f} %" if model else ", no model uncertainty stated"
        )
        print(f"Annual AC yield exceeded with each probability ({basis}):")
        print(f"{'horizon':<28}{'P50':>12}{'P75':>12}{'P90':>12}{'P99':>12}")
        for horizon, values in exceedance["horizons"].items():
            label = "1 year" if horizon == "1" else f"{horizon}-year mean"
            print(
                f"{label:<28}{values['P50_kwh']:>12.0f}{values['P75_kwh']:>12.0f}"
                f"{values['P90_kwh']:>12.0f}{values['P99_kwh']:>12.0f}"
            )
    payback = result.summary.get("payback_year")
    if payback is not None:
        print(
            f"Paid back within the horizon: {payback['count']} of {payback['n_runs']} runs "
            f"({100.0 * payback['payback_probability']:.1f}%). "
            "Payback statistics cover those runs only."
        )
    if limits is not None:
        names = {"mean": "mean", "p10": "P10", "p50": "P50", "p90": "P90"}
        print(f"Sampling error of npv_savings ({settings.n_runs} runs, 95 % limits):")
        print(f"{'':<12}{'value':>12}{'low':>12}{'high':>12}")
        for name, label in names.items():
            value, low, high = limits.loc[name]
            print(
                f"{label:<12}{value:>12.0f}" + "".join(f"{x:>12.0f}" if x == x else f"{'-':>12}" for x in (low, high))
            )
        value, low, high = 100.0 * limits.loc["negative_probability"]
        print(f"{'runs < 0':<12}{value:>10.1f} %{low:>10.1f} %{high:>10.1f} %")
    return 0


_RUN_FLAG_GROUPS = {
    "location": "location and simulation",
    "simulation": "location and simulation",
    "pv": "PV array",
    "inverter": "inverter",
    "load": "household load",
    "battery": "battery",
    "economics": "economics",
    "emissions": "emissions",
}

_RUN_EXAMPLES = """\
examples:
  breos run --location porto --n-modules 10 --annual-consumption-kwh 4000
  breos run --config quickstart.toml --output result.json
  breos run --config quickstart.toml --battery-kwh 10 --json | jq .npv_savings

Flags override the same keys in --config. Every key, with its default:
https://breos.readthedocs.io/en/latest/getting-started/configuration.html
"""


def _add_run_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Generate App config override flags from the field registry, grouped by section."""
    groups = {title: parser.add_argument_group(title) for title in dict.fromkeys(_RUN_FLAG_GROUPS.values())}
    for key, field in APP_CONFIG_FIELDS.items():
        if not field.cli_flags:
            continue

        title = _RUN_FLAG_GROUPS.get((field.summary or "").split(".")[0], "other")
        if title not in groups:
            groups[title] = parser.add_argument_group(title)
        kwargs: dict[str, Any] = {"dest": key, "help": field.cli_help}
        if field.cli_type is not None:
            kwargs["type"] = field.cli_type
        if field.cli_choices is not None:
            kwargs["choices"] = field.cli_choices
            choices = ", ".join(str(choice) for choice in field.cli_choices)
            if len(choices) > 30:
                kwargs["metavar"] = key.split("_")[-1].upper()
                kwargs["help"] = f"{field.cli_help} One of: {choices}."
        groups[title].add_argument(*field.cli_flags, **kwargs)


def _cache_command(args: argparse.Namespace) -> int:
    folder = cache_directory()
    if folder is None:
        print(f"The cache is off ({CACHE_DIR_VARIABLE}=off).")
    elif args.action == "path":
        print(folder)
    else:
        print(f"Deleted {clear_cache()} stored weather download(s) from {folder}")
    return 0


def _convert_meter(args: argparse.Namespace) -> int:
    year = METER_SOURCES[args.source](args.file)
    year.write_csv(args.output)
    print(year.summary())
    print(f"\nWrote {args.output}. In a community configuration:\n")
    print("[participants.metered]")
    print(f"file = {json.dumps(str(args.output), ensure_ascii=False)}")
    print('import_column = "import_kw"\nexport_column = "export_kw"\nunit = "kW"')
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="breos", description="Run BREOS simulations from the command line.")
    parser.add_argument("--version", action="version", version=f"breos {package_version()}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run",
        help="Run a PV + battery simulation.",
        description="Run a PV + battery simulation. In a terminal it prints a short summary;\n"
        "piped or with --json it prints the full JSON results, unless --output writes them to a file.",
        usage="breos run [--config FILE] [--output FILE] [--json] [config flags]",
        epilog=_RUN_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run.add_argument("--config", type=Path, metavar="FILE", help="TOML or JSON file with App configuration.")
    run.add_argument("--output", type=Path, metavar="FILE", help="Write the JSON results to this file.")
    run.add_argument(
        "--json",
        action="store_true",
        help="Print the JSON results on a terminal too, instead of the summary (not with --output).",
    )
    run.add_argument("--dry-run", action="store_true", help="Validate and print resolved config without simulation.")
    run.add_argument("--indent", type=int, default=2, help="JSON indentation. Use 0 for compact output.")
    _add_run_config_arguments(run)
    run.set_defaults(func=_run)

    list_parser = subparsers.add_parser("list", help="List packaged option keys.")
    list_parser.add_argument(
        "category",
        choices=("locations", "modules", "cost-presets", "emissions", "load-profiles", "battery-models"),
        help="Packaged option category to list.",
    )
    list_parser.add_argument("--json", action="store_true", help="Write machine-readable JSON.")
    list_parser.set_defaults(func=_list_options_command)

    validate = subparsers.add_parser("validate-config", help="Validate and summarize an App config file.")
    validate.add_argument("config", type=Path, help="TOML or JSON config file.")
    validate.add_argument("--json", action="store_true", help="Write machine-readable JSON.")
    validate.set_defaults(func=_validate_config)

    cache = subparsers.add_parser("cache", help="Find or clear the PVGIS and NASA POWER weather kept between runs.")
    cache.add_argument("action", choices=("path", "clear"), help="Print the cache folder, or delete what it holds.")
    cache.set_defaults(func=_cache_command)

    meter = subparsers.add_parser(
        "convert-meter",
        help="Turn a grid operator's meter file into the CSV of a metered community household.",
        description="Turn a grid operator's meter file into the CSV of a metered community household, and print its\n"
        "period, totals, and estimated and filled readings. Supply point and meter numbers are not copied.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    meter.add_argument("--source", choices=tuple(METER_SOURCES), required=True, help="Where the file comes from.")
    meter.add_argument("file", type=Path, help="The file as downloaded.")
    meter.add_argument("output", type=Path, help="The CSV file to write; it must not exist yet.")
    meter.set_defaults(func=_convert_meter)

    sweep = subparsers.add_parser("sweep", help="Run a parameter-grid sweep from a config [sweep] section.")
    sweep.add_argument("--config", type=Path, required=True, help="TOML or JSON config file with a [sweep] section.")
    sweep.add_argument("--output", type=Path, default=Path("sweep_results.csv"), help="Combined results CSV path.")
    sweep.add_argument(
        "--restart-file",
        type=Path,
        metavar="FILE",
        help="Save every simulated run to this file. Give the same command again to continue an interrupted sweep.",
    )
    sweep.add_argument(
        "--extend-from",
        type=Path,
        metavar="FILE",
        help="Start from the saved runs of the same sweep over fewer projection_years, or with another end-of-life "
        "rule for the battery. This file is only read; --restart-file must name another one for the new sweep.",
    )
    sweep.add_argument("--n-procs", type=int, default=1, help="Worker processes for independent runs (default: 1).")
    sweep.add_argument("--json", action="store_true", help="Print machine-readable summary to stdout.")
    sweep.set_defaults(func=_sweep)

    mc = subparsers.add_parser(
        "montecarlo",
        help="Run a Monte Carlo study over weather years and demand uncertainty.",
    )
    mc.add_argument("--config", type=Path, required=True, help="TOML or JSON config file with a [montecarlo] section.")
    mc.add_argument("--weather-file", help="Multi-year historical weather CSV (overrides [montecarlo].weather_file).")
    policy_field = APP_CONFIG_FIELDS["irradiance_resampling"]
    mc.add_argument(*policy_field.cli_flags, choices=policy_field.cli_choices, help=policy_field.cli_help)
    decomposition_field = APP_CONFIG_FIELDS["irradiance_decomposition"]
    mc.add_argument(
        *decomposition_field.cli_flags, choices=decomposition_field.cli_choices, help=decomposition_field.cli_help
    )
    mc.add_argument("--rlp-directory", type=Path, help="Directory containing a licensed external RLP CSV.")
    mc.add_argument("--runs", type=int, help="Number of Monte Carlo runs (trajectories).")
    mc.add_argument(
        "--years", type=int, dest="years", help="Projection years per run. Defaults to config projection_years."
    )
    mc.add_argument(
        "--load-uncertainty",
        type=float,
        help="Demand uncertainty: normal standard deviation or uniform half-width around 1.",
    )
    mc.add_argument(
        "--model-uncertainty",
        type=float,
        help=(
            "One-sigma uncertainty of the PV model's annual yield, in percent: irradiance data, transposition, "
            "PV model and losses together. Adds it to the P50/P90 yield and to each trajectory's PV."
        ),
    )
    for side in ("import", "export"):
        mc.add_argument(
            f"--{side}-price-uncertainty",
            type=float,
            help=(
                f"Standard deviation of the yearly change of the logarithm of the {side} price, such as 0.08. "
                "Each trajectory then has its own price path."
            ),
        )
    mc.add_argument(
        "--price-correlation",
        type=float,
        help="Correlation of the yearly import and export price changes, from -1 to 1; needed with both uncertainties.",
    )
    mc.add_argument(
        "--load-level-uncertainty",
        type=float,
        help=(
            "Standard deviation of one factor on the household's use that each run draws once and keeps, such as 0.1. "
            "--load-uncertainty is drawn again every year."
        ),
    )
    mc.add_argument(
        "--import-price-growth-uncertainty",
        type=float,
        help=(
            "Standard deviation of a difference in the yearly growth of the import price that each run draws once and "
            "keeps, such as 0.01 for one point a year. Not with --import-price-uncertainty."
        ),
    )
    mc.add_argument(
        "--investment-uncertainty",
        type=float,
        help="Standard deviation of the logarithm of one factor on the investment that each run draws once; 0.1 is about 10 %%.",
    )
    mc.add_argument(
        "--om-uncertainty",
        type=float,
        help="Standard deviation of the logarithm of one factor on the yearly operation cost that each run draws once; 0.1 is about 10 %%.",
    )
    mc.add_argument(
        "--load-distribution",
        choices=("normal", "uniform"),
        help="Demand multiplier distribution; uncertainty is sigma for normal or half-width for uniform.",
    )
    mc.add_argument(
        "--target-year", type=int, help="Study calendar year: the weather, load and tariff are all placed on it."
    )
    mc.add_argument("--weather-start-year", type=int, help="First historical weather year eligible for sampling.")
    mc.add_argument("--weather-end-year", type=int, help="Last historical weather year eligible for sampling.")
    mc.add_argument("--seed", type=int, help="Base random seed for reproducible runs.")
    mc.add_argument("--n-procs", type=int, help="Worker processes for independent trajectories (default: 1).")
    mc.add_argument(
        "--execution-backend",
        choices=EXECUTION_BACKENDS,
        help=(
            "Within-day dispatch implementation. 'auto' (default) runs 'numba' when Numba is installed "
            "and 'python' otherwise; 'python' is the numerical reference; 'numba' is the optional "
            'compiled backend and needs: pip install "breos[fast]".'
        ),
    )
    mc.add_argument(
        "--output",
        type=Path,
        help=(
            "Per-run results path (default: monte_carlo_results.csv). A name that ends in .parquet writes Parquet, "
            'which needs: pip install "breos[parquet]".'
        ),
    )
    mc.add_argument("--yearly-output", type=Path, help="Optional per-year trajectory path, CSV or .parquet.")
    mc.add_argument("--provenance-output", type=Path, help="Optional provenance JSON path.")
    mc.add_argument(
        "--collect-yearly",
        action="store_true",
        default=None,
        help="Write one row per run and project year for cost-envelope analysis.",
    )
    mc.add_argument(
        "--restart-file",
        type=Path,
        metavar="FILE",
        help="Save every run to this file. Give the same command again to continue an interrupted study.",
    )
    mc.add_argument(
        "--extend-from",
        type=Path,
        metavar="FILE",
        help="Start from the saved runs of the same study over fewer years, or with another end-of-life rule for "
        "the battery. This file is only read; --restart-file must name another one for the new study.",
    )
    mc.add_argument(
        "--sampling-error",
        action="store_true",
        help="Report how far the statistics of npv_savings can be off because the study has few runs (95%% limits).",
    )
    mc.add_argument("--progress", action="store_true", help="Count the finished runs on standard error.")
    mc.add_argument("--plots", action="store_true", help="Generate Monte Carlo distribution plots next to the CSV.")
    mc.add_argument("--json", action="store_true", help="Write machine-readable JSON summary to stdout.")
    mc.set_defaults(func=_montecarlo)

    return parser


def _format_breos_warning(
    default: Any,
    shown: set[str],
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    line: str | None = None,
) -> str:
    """Print BREOS's own warnings as one plain line, like its errors.

    A warning raised inside the breos package is meant for the user, so the
    source path and code line add nothing, and one command prints each text
    once: a sweep would repeat it for every point. Other libraries keep the default
    format, which names where the warning came from.
    """
    if Path(filename).resolve().is_relative_to(_PACKAGE_DIR):
        text = f"breos: warning: {message}\n"
        if text in shown:
            return ""
        shown.add(text)
        return text
    return str(default(message, category, filename, lineno, line))


_PACKAGE_DIR = Path(__file__).resolve().parent


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Only the format changes: filters and recorders such as pytest.warns still
    # apply. catch_warnings does not restore formatwarning, so restore it here.
    default_format = warnings.formatwarning
    warnings.formatwarning = functools.partial(_format_breos_warning, default_format, set())
    try:
        return _dispatch(args)
    finally:
        warnings.formatwarning = default_format


def _dispatch(args: argparse.Namespace) -> int:
    try:
        return args.func(args)
    except _REPORTED_ERRORS as exc:
        print(f"breos: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

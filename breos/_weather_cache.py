"""PVGIS and NASA POWER downloads kept between runs, in the user's cache folder.

One file per request, named by a digest of every request parameter and holding
the hourly frame, the provider's metadata and the download date. A file that
cannot be read is a miss, and a folder that cannot be written keeps nothing:
the cache never stops a run that could download.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR_VARIABLE = "BREOS_CACHE_DIR"
# The providers change their data rarely, but they do.
MAX_AGE = timedelta(days=90)
_FORMAT = 1
_FOLDERS = ("pvgis-tmy", "nasa-power")

Response = tuple[pd.DataFrame, dict[str, Any]]


def cache_directory() -> Path | None:
    """The folder BREOS keeps downloads in, or None when ``BREOS_CACHE_DIR`` is ``off``."""
    configured = os.environ.get(CACHE_DIR_VARIABLE, "").strip()
    if configured.lower() == "off":
        return None
    if configured:
        return Path(configured).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "breos" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "breos"
    base = os.environ.get("XDG_CACHE_HOME", "")
    return (Path(base) if os.path.isabs(base) else Path.home() / ".cache") / "breos"


def _download_folder(name: str) -> Path | None:
    try:
        root = cache_directory()
    except RuntimeError:  # no home folder
        return None
    return None if root is None else root / name


def clear_cache() -> int:
    """Delete the stored downloads and nothing else; return how many there were."""
    count = 0
    for name in _FOLDERS:
        folder = _download_folder(name)
        if folder is None or not folder.is_dir():
            continue
        stored = list(folder.glob("*.npz"))
        for path in [*stored, *folder.glob("*.tmp")]:
            path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            folder.rmdir()
        count += len(stored)
    return count


def cached_weather(
    request: Mapping[str, Any],
    download: Callable[[], Response],
    *,
    provider: str = "PVGIS",
    folder: str = "pvgis-tmy",
) -> tuple[pd.DataFrame, dict, dict]:
    """The hourly frame and metadata of ``request``, stored or downloaded, and where they came from.

    ``request`` holds every parameter that decides the response. A stored copy
    older than :data:`MAX_AGE` is downloaded again, and used with a warning
    when that download fails.
    """
    import requests

    directory = _download_folder(folder)
    key, path = "", None
    if directory is not None:
        key = json.dumps({"format": _FORMAT, **request}, sort_keys=True)
        path = directory / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.npz"
    stored = None if path is None else _read(path, key)
    if stored is not None and abs(datetime.now(timezone.utc) - stored[2]) <= MAX_AGE:
        logger.info("Using the %s weather downloaded on %s from %s", provider, stored[2].date(), path)
        return stored[0], stored[1], _record("cache", stored[2])
    try:
        frame, metadata = download()
    except requests.RequestException as exc:
        if stored is None:
            raise
        warnings.warn(
            f"The {provider} download failed ({type(exc).__name__}), so this run uses the weather downloaded on "
            f"{stored[2].date()}, which is older than {MAX_AGE.days} days",
            UserWarning,
            stacklevel=3,
        )
        return stored[0], stored[1], _record("cache", stored[2])
    retrieved = datetime.now(timezone.utc).replace(microsecond=0)
    if path is not None:
        try:
            _write(path, key, frame, metadata, retrieved)
        except (OSError, TypeError, ValueError) as exc:
            logger.info("The %s weather was not kept in %s: %s", provider, path.parent, exc)
    return frame, metadata, _record("download", retrieved)


def _record(origin: str, retrieved: datetime) -> dict[str, str]:
    return {"from": origin, "retrieved_utc": retrieved.isoformat()}


def _write(path: Path, key: str, frame: pd.DataFrame, metadata: dict[str, Any], retrieved: datetime) -> None:
    """Write to a temporary file and rename it, so a concurrent run never reads half a file."""
    index = pd.DatetimeIndex(frame.index)
    header = {
        "request": key,
        "retrieved_utc": retrieved.isoformat(),
        "columns": [str(name) for name in frame.columns],
        "index": {"timezone": None if index.tz is None else str(index.tz), "name": index.name},
        "metadata": metadata,
    }
    arrays = {"index": index.to_numpy(dtype=f"datetime64[{index.unit}]")}
    arrays |= {f"column_{i}": frame.iloc[:, i].to_numpy() for i in range(frame.shape[1])}
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            np.savez_compressed(file, header=np.array(json.dumps(header)), **arrays)  # type: ignore[arg-type]
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def _read(path: Path, key: str) -> tuple[pd.DataFrame, dict[str, Any], datetime] | None:
    """The stored frame, metadata and download time, or None without a readable copy of this request."""
    try:
        with np.load(path, allow_pickle=False) as file:
            header = json.loads(str(file["header"]))
            if header["request"] != key:
                return None
            record = header["index"]
            index = pd.DatetimeIndex(file["index"])
            if record["timezone"] is not None:
                index = index.tz_localize("UTC").tz_convert(record["timezone"])
            columns = header["columns"]
            frame = pd.DataFrame({i: file[f"column_{i}"] for i in range(len(columns))}, index=index)
            frame.columns = pd.Index(columns)
            frame.index.name = record["name"]
            retrieved = datetime.fromisoformat(header["retrieved_utc"])
            if retrieved.tzinfo is None:
                raise ValueError("the download time has no time zone")
            return frame, header["metadata"], retrieved
    except FileNotFoundError:
        return None
    except Exception as exc:  # zipfile and NumPy raise many types for a damaged file, and each is a miss
        logger.info("Ignoring the stored weather %s: %s", path, exc)
        return None

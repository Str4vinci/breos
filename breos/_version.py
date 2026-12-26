"""The installed version, read without the libraries a simulation needs."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from typing import Callable


def package_version() -> str:
    """Return the installed BREOS version, or ``"0.0.0+unknown"`` from a source tree.

    ``breos.__version__``, the CLI and every result's provenance read it here,
    so they cannot report different versions for one run.
    """
    try:
        return _read_version(version)
    except PackageNotFoundError:
        return "0.0.0+unknown"


@lru_cache(maxsize=1)
def _read_version(read: Callable[[str], str]) -> str:
    """``read("breos")``, once: it opens and parses the package's metadata file at each call."""
    return read("breos")

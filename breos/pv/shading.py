"""Near shading of an array's plane-of-array irradiance from a shading table.

A layout tool that holds the 3D scene computes, for each array, the fraction
of the beam that nearby objects shade at each sun position, and the share of
the sky dome the array still sees. BREOS reads the table at each step's sun
position and reduces the array's irradiance before the incidence-angle
modifier (design record 0008).

The beam shaded fraction depends on the sun's direction and the geometry
only, so one table serves every weather year and resolution. Angles follow
pvlib: azimuth in degrees clockwise from north, elevation above the horizon.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any

import numpy as np

#: Transposition models whose sky diffuse has a circumsolar part pvlib can
#: separate. That part comes from around the sun's disc, so an object that
#: shades the beam shades it too.
CIRCUMSOLAR_MODELS = ("haydavies", "perez", "perez-driesse")

#: The keys of a ``pv_arrays[i].shading`` table.
SHADING_TABLE_KEYS = ("azimuth_deg", "elevation_deg", "beam_shaded_fraction", "sky_view_factor")


def _plain_numbers(values: Sequence[Any], low: float, high: float) -> tuple[float, ...] | None:
    """``values`` as floats when all are plain numbers from ``low`` to ``high``, else None: a table can hold thousands."""
    if not set(map(type, values)) <= {float, int}:
        return None
    numbers = tuple(map(float, values))
    # A minimum can miss a value that is not a number; a sum cannot.
    if math.isnan(sum(numbers)) or not (low <= min(numbers) and max(numbers) <= high):
        return None
    return numbers


def _axis(values: Any, name: str, low: float, high: float) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError(f"'{name}' must be a non-empty list of numbers")
    axis: list[float] = []
    plain = _plain_numbers(values, low, high)
    for value in values if plain is None else ():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"'{name}' must hold finite numbers")
        if not low <= float(value) <= high:
            raise ValueError(f"'{name}' values must be between {low:g} and {high:g}")
        axis.append(float(value))
    checked = tuple(axis) if plain is None else plain
    if any(b <= a for a, b in zip(checked, checked[1:], strict=False)):
        raise ValueError(f"'{name}' must increase")
    return checked


@dataclass(frozen=True)
class ShadingTable:
    """One array's beam shaded fraction on a grid of sun positions, and its sky view factor.

    ``beam_shaded_fraction`` holds one row per ``elevation_deg`` value and one
    value per ``azimuth_deg`` value, each from 0 (fully lit) to 1 (fully
    shaded). Both axes take any increasing values. The table is read
    bilinearly. The azimuth axis is periodic when it closes the circle: when
    the gap from its last value round through north to its first is no wider
    than its widest step, the last column interpolates to the first across
    north. Otherwise, and on the elevation axis, the nearest edge holds
    outside the grid. An axis that runs from 0 to 360 must give the same
    column at both ends.

    ``sky_view_factor`` is the share of the isotropic sky diffuse the array
    still sees, from 0 to 1; ``sky_view_factor_stated`` records whether the
    caller gave it or it took the default 1.
    """

    azimuth_deg: tuple[float, ...]
    elevation_deg: tuple[float, ...]
    beam_shaded_fraction: tuple[tuple[float, ...], ...]
    sky_view_factor: float = 1.0
    sky_view_factor_stated: bool = False

    def __post_init__(self) -> None:
        azimuth = _axis(self.azimuth_deg, "azimuth_deg", 0.0, 360.0)
        elevation = _axis(self.elevation_deg, "elevation_deg", 0.0, 90.0)
        if azimuth[-1] - azimuth[0] > 360.0:
            raise ValueError("'azimuth_deg' must span at most 360 degrees")
        rows = self.beam_shaded_fraction
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or len(rows) != len(elevation):
            raise ValueError("'beam_shaded_fraction' must have one row per elevation_deg value")
        table: list[tuple[float, ...]] = []
        for i, row in enumerate(rows):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != len(azimuth):
                raise ValueError(f"'beam_shaded_fraction[{i}]' must have one value per azimuth_deg value")
            plain = _plain_numbers(row, 0.0, 1.0)
            if plain is not None:
                table.append(plain)
                continue
            values: list[float] = []
            for value in row:
                if isinstance(value, bool) or not isinstance(value, Real) or not 0.0 <= float(value) <= 1.0:
                    raise ValueError("'beam_shaded_fraction' values must be numbers from 0 to 1")
                values.append(float(value))
            table.append(tuple(values))
        if azimuth[-1] - azimuth[0] == 360.0 and any(row[0] != row[-1] for row in table):
            raise ValueError("'azimuth_deg' runs the full circle, so its first and last columns must match")
        view = self.sky_view_factor
        if isinstance(view, bool) or not isinstance(view, Real) or not 0.0 <= float(view) <= 1.0:
            raise ValueError("'sky_view_factor' must be a number from 0 to 1")
        object.__setattr__(self, "azimuth_deg", azimuth)
        object.__setattr__(self, "elevation_deg", elevation)
        object.__setattr__(self, "beam_shaded_fraction", tuple(table))
        object.__setattr__(self, "sky_view_factor", float(view))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ShadingTable:
        """Build a table from a ``pv_arrays[i].shading`` mapping."""
        unknown = sorted(set(value) - set(SHADING_TABLE_KEYS))
        if unknown:
            raise ValueError(f"unknown shading key(s) {unknown}; valid keys: {', '.join(SHADING_TABLE_KEYS)}")
        missing = [key for key in SHADING_TABLE_KEYS[:3] if key not in value]
        if missing:
            raise ValueError(f"a shading table needs {', '.join(missing)}")
        stated = "sky_view_factor" in value
        return cls(
            azimuth_deg=value["azimuth_deg"],
            elevation_deg=value["elevation_deg"],
            beam_shaded_fraction=value["beam_shaded_fraction"],
            sky_view_factor=value["sky_view_factor"] if stated else 1.0,
            sky_view_factor_stated=stated,
        )

    @property
    def periodic(self) -> bool:
        """Whether the azimuth axis closes the circle, so it interpolates across north."""
        azimuth = self.azimuth_deg
        if len(azimuth) < 2:
            return False
        wrap = azimuth[0] + 360.0 - azimuth[-1]
        return wrap <= max(b - a for a, b in zip(azimuth, azimuth[1:], strict=False))

    def beam_fraction(self, sun_azimuth: Any, sun_elevation: Any) -> np.ndarray:
        """The beam shaded fraction at each sun position, bilinearly from the table.

        The sun on or below the horizon reads the lowest row; it carries no
        beam there, so the value does not matter.
        """
        weights = self.grid_weights(sun_azimuth, sun_elevation)
        return read_grid(np.asarray(self.beam_shaded_fraction, dtype=float), weights)

    def grid_weights(self, sun_azimuth: Any, sun_elevation: Any) -> GridWeights:
        """The table cells and bilinear weights of each sun position, for any table on these axes."""
        azimuth = np.asarray(self.azimuth_deg, dtype=float)
        sun_az = np.mod(np.nan_to_num(np.asarray(sun_azimuth, dtype=float), nan=0.0), 360.0)
        sun_el = np.nan_to_num(np.asarray(sun_elevation, dtype=float), nan=0.0)
        axis = azimuth
        columns = np.arange(azimuth.size)
        if self.periodic:
            if azimuth[-1] - azimuth[0] < 360.0:
                # Extend the axis one step round each side of north.
                axis = np.concatenate(([azimuth[-1] - 360.0], azimuth, [azimuth[0] + 360.0]))
                columns = np.concatenate(([azimuth.size - 1], columns, [0]))
            # Read the sun's azimuth in the axis's own window.
            sun_az = np.where(sun_az < axis[0], sun_az + 360.0, sun_az)
            sun_az = np.where(sun_az > axis[-1], sun_az - 360.0, sun_az)
        a0, a1, wa = _weights(axis, sun_az)
        e0, e1, we = _weights(np.asarray(self.elevation_deg, dtype=float), sun_el)
        return GridWeights(e0, e1, we, columns[a0], columns[a1], wa)

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready summary of the table for the result."""
        return {
            "form": "table",
            "azimuth_points": len(self.azimuth_deg),
            "elevation_points": len(self.elevation_deg),
            "azimuth_periodic": self.periodic,
            "sky_view_factor": self.sky_view_factor,
            "sky_view_factor_stated": self.sky_view_factor_stated,
        }


@dataclass(frozen=True)
class GridWeights:
    """Each sun position's two rows and two columns of a table, and the weight of the second of each."""

    row0: np.ndarray
    row1: np.ndarray
    row_weight: np.ndarray
    column0: np.ndarray
    column1: np.ndarray
    column_weight: np.ndarray


def read_grid(tables: np.ndarray, weights: GridWeights) -> np.ndarray:
    """Bilinear values of one table, or a stack of tables on the same axes, at each sun position.

    ``tables`` has the elevation rows and azimuth columns as its last two
    axes; the result has its leading axes followed by the sun positions.
    """
    w = weights
    low = tables[..., w.row0, w.column0] * (1.0 - w.column_weight) + tables[..., w.row0, w.column1] * w.column_weight
    high = tables[..., w.row1, w.column0] * (1.0 - w.column_weight) + tables[..., w.row1, w.column1] * w.column_weight
    return np.clip(low * (1.0 - w.row_weight) + high * w.row_weight, 0.0, 1.0)


@dataclass(frozen=True, eq=False)
class PanelShade:
    """One panel's fractions on axes it shares with others, whose sun positions are looked up once in ``weights``."""

    fractions: np.ndarray
    sky_view_factor: float
    weights: GridWeights

    def beam_fraction(self, sun_azimuth: Any, sun_elevation: Any) -> np.ndarray:
        """The beam shaded fraction at the sun positions the weights are for."""
        return read_grid(self.fractions, self.weights)


@dataclass(frozen=True, eq=False)
class RowShade:
    """The shade that tracker rows cast on each other, with the array's own shading, if any.

    ``rows`` holds the beam shaded fraction of each step the array is
    evaluated at. Light must pass both, so the kept shares multiply.
    """

    rows: np.ndarray
    near: ArrayShading | None = None

    @property
    def sky_view_factor(self) -> float:
        """The share of the sky the array sees past its near shading; rows hide none here."""
        return 1.0 if self.near is None else self.near.sky_view_factor

    def beam_fraction(self, sun_azimuth: Any, sun_elevation: Any) -> np.ndarray:
        """The beam shaded fraction at the steps the rows were computed for."""
        if self.near is None:
            return self.rows
        return 1.0 - (1.0 - self.rows) * (1.0 - self.near.beam_fraction(sun_azimuth, sun_elevation))


def _weights(axis: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower and upper grid indices and the upper weight of each ``x``; edges hold outside."""
    if axis.size == 1:
        zeros = np.zeros(x.shape, dtype=int)
        return zeros, zeros, np.zeros(x.shape)
    clipped = np.clip(x, axis[0], axis[-1])
    upper = np.clip(np.searchsorted(axis, clipped, side="right"), 1, axis.size - 1)
    lower = upper - 1
    weight = (clipped - axis[lower]) / (axis[upper] - axis[lower])
    return lower, upper, weight


#: The keys of a ``pv_strings[i].module_shading`` table, of each of its
#: ``modules`` and of each module's ``substrings``.
MODULE_SHADING_KEYS = ("azimuth_deg", "elevation_deg", "modules")
MODULE_ENTRY_KEYS = ("beam_shaded_fraction", "substrings", "sky_view_factor")
SUBSTRING_KEYS = ("beam_shaded_fraction", "limiting_shaded_fraction", "halves")
HALF_KEYS = ("beam_shaded_fraction", "limiting_shaded_fraction")


def _keys(value: Any, allowed: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"'{where}' must be a table")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ValueError(f"unknown key(s) {unknown} in '{where}'; valid keys: {', '.join(allowed)}")
    return value


@dataclass(frozen=True)
class ModuleShade:
    """One module's shading: per bypass-diode substring, its mean and limiting tables, and its sky view factor.

    ``mean`` holds each substring's area-mean beam shaded fraction table and
    ``limiting`` the shaded fraction of its most-shaded series cell, or None
    where the shade is even over the substring. ``whole`` records that the
    caller gave one table for the whole module, which every substring then
    shares. ``halves`` holds, per substring, the mean and limiting tables of
    each of its parallel cell strings in the module's order, or None where
    they are shaded alike; the substring's ``mean`` is then their mean.
    """

    mean: tuple[ShadingTable, ...]
    limiting: tuple[ShadingTable | None, ...]
    sky_view_factor: float = 1.0
    whole: bool = False
    sky_view_factor_stated: bool = False
    halves: tuple[tuple[tuple[ShadingTable, ShadingTable | None], ...] | None, ...] = ()

    def substring_halves(self, k: int) -> tuple[tuple[ShadingTable, ShadingTable | None], ...] | None:
        """Substring ``k``'s parallel strings' tables, or None where they are shaded alike."""
        return self.halves[k] if self.halves else None


@dataclass(frozen=True)
class ModuleShading:
    """The shading of each module of one string, in series order, on one grid of sun positions.

    Each module's tables follow :class:`ShadingTable`'s rules on the shared
    axes. ``bypass_diodes`` is the module's number of bypass-diode
    substrings and ``cell_strings_in_parallel`` its cell strings per
    substring, which :meth:`for_module` binds; ``bypass_diodes`` is None
    until then.
    """

    modules: tuple[ModuleShade, ...]
    bypass_diodes: int | None = None
    cell_strings_in_parallel: int = 1

    @classmethod
    def from_mapping(cls, value: Any) -> ModuleShading:
        """Build the shading from a ``pv_strings[i].module_shading`` mapping."""
        table = _keys(value, MODULE_SHADING_KEYS, "module_shading")
        missing = [key for key in ("azimuth_deg", "elevation_deg", "modules") if key not in table]
        if missing:
            raise ValueError(f"module_shading needs {', '.join(missing)}")
        entries = table["modules"]
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)) or not entries:
            raise ValueError("'module_shading.modules' must be a non-empty list, one entry per module")

        def grid(values: Any, where: str) -> ShadingTable:
            try:
                return ShadingTable(table["azimuth_deg"], table["elevation_deg"], values)
            except ValueError as error:
                raise ValueError(f"'{where}': {error}") from None

        modules = []
        for m, raw in enumerate(entries):
            where = f"module_shading.modules[{m}]"
            entry = _keys(raw, MODULE_ENTRY_KEYS, where)
            if ("beam_shaded_fraction" in entry) == ("substrings" in entry):
                raise ValueError(f"'{where}' needs either beam_shaded_fraction or substrings")
            view = entry.get("sky_view_factor", 1.0)
            if isinstance(view, bool) or not isinstance(view, Real) or not 0.0 <= float(view) <= 1.0:
                raise ValueError(f"'{where}.sky_view_factor' must be a number from 0 to 1")
            if "beam_shaded_fraction" in entry:
                whole = grid(entry["beam_shaded_fraction"], f"{where}.beam_shaded_fraction")
                modules.append(ModuleShade((whole,), (None,), float(view), True, "sky_view_factor" in entry))
                continue
            substrings = entry["substrings"]
            if not isinstance(substrings, Sequence) or isinstance(substrings, (str, bytes)) or not substrings:
                raise ValueError(f"'{where}.substrings' must hold one table per bypass diode of the module")
            means: list[ShadingTable] = []
            limits: list[ShadingTable | None] = []
            halves: list[tuple[tuple[ShadingTable, ShadingTable | None], ...] | None] = []
            for k, raw_sub in enumerate(substrings):
                sub_where = f"{where}.substrings[{k}]"
                sub = _keys(raw_sub, SUBSTRING_KEYS, sub_where)
                if "halves" in sub:
                    if set(sub) != {"halves"}:
                        raise ValueError(f"'{sub_where}' gives halves; give its fractions in them only")
                    raw_halves = sub["halves"]
                    if (
                        not isinstance(raw_halves, Sequence)
                        or isinstance(raw_halves, (str, bytes))
                        or len(raw_halves) < 2
                    ):
                        raise ValueError(f"'{sub_where}.halves' must hold one table per parallel cell string")
                    pairs = []
                    for h, raw_half in enumerate(raw_halves):
                        half_where = f"{sub_where}.halves[{h}]"
                        half = _keys(raw_half, HALF_KEYS, half_where)
                        if "beam_shaded_fraction" not in half:
                            raise ValueError(f"'{half_where}' needs beam_shaded_fraction")
                        limit = half.get("limiting_shaded_fraction")
                        pairs.append(
                            (
                                grid(half["beam_shaded_fraction"], f"{half_where}.beam_shaded_fraction"),
                                None if limit is None else grid(limit, f"{half_where}.limiting_shaded_fraction"),
                            )
                        )
                    # The substring's area mean is its strings' mean.
                    mean = np.mean([np.asarray(m.beam_shaded_fraction, dtype=float) for m, _ in pairs], axis=0)
                    means.append(grid(mean.tolist(), f"{sub_where}.halves"))
                    limits.append(None)
                    halves.append(tuple(pairs))
                    continue
                if "beam_shaded_fraction" not in sub:
                    raise ValueError(f"'{sub_where}' needs beam_shaded_fraction or halves")
                means.append(grid(sub["beam_shaded_fraction"], f"{sub_where}.beam_shaded_fraction"))
                limit = sub.get("limiting_shaded_fraction")
                limits.append(None if limit is None else grid(limit, f"{sub_where}.limiting_shaded_fraction"))
                halves.append(None)
            modules.append(
                ModuleShade(
                    tuple(means),
                    tuple(limits),
                    float(view),
                    False,
                    "sky_view_factor" in entry,
                    tuple(halves) if any(h is not None for h in halves) else (),
                )
            )
        return cls(tuple(modules))

    def for_module(self, bypass_diodes: int, cell_strings_in_parallel: int = 1) -> ModuleShading:
        """These tables for a module of ``bypass_diodes`` substrings of ``cell_strings_in_parallel`` cell strings.

        A module given as one table shares it among its substrings; one given
        by substrings must hold one table per bypass diode, and a substring's
        ``halves`` one entry per parallel cell string.
        """
        modules = []
        for m, module in enumerate(self.modules):
            if module.whole:
                module = replace(module, mean=module.mean[:1] * bypass_diodes, limiting=(None,) * bypass_diodes)
            elif len(module.mean) != bypass_diodes:
                raise ValueError(
                    f"modules[{m}].substrings holds {len(module.mean)} tables; the module has {bypass_diodes} "
                    "bypass diodes, one table each"
                )
            for k, halves in enumerate(module.halves):
                if halves is None:
                    continue
                if cell_strings_in_parallel == 1:
                    raise ValueError(
                        f"modules[{m}].substrings[{k}] gives halves, but the module has one cell string per "
                        "substring (cell_strings_in_parallel = 1)"
                    )
                if len(halves) != cell_strings_in_parallel:
                    raise ValueError(
                        f"modules[{m}].substrings[{k}].halves holds {len(halves)} entries; the module has "
                        f"{cell_strings_in_parallel} cell strings in parallel, one entry each"
                    )
            modules.append(module)
        return replace(
            self,
            modules=tuple(modules),
            bypass_diodes=int(bypass_diodes),
            cell_strings_in_parallel=int(cell_strings_in_parallel),
        )

    @property
    def diodes(self) -> int:
        """The bound number of bypass diodes; :meth:`for_module` must have run."""
        if self.bypass_diodes is None:
            raise ValueError("module_shading is not bound to a module yet; call for_module")
        return self.bypass_diodes

    def inconsistency(self, cells: int) -> str | None:
        """Why these tables cannot describe a module of ``cells`` cells, or None when they can.

        Each of a substring's parallel cell strings holds ``cells /
        (cell_strings_in_parallel * bypass_diodes)`` cells in series, at least
        one, and at least two when a limiting fraction is given; its
        most-shaded cell alone shades that share of its area: its mean shaded
        fraction is at least its limiting fraction over its cell count, at
        every node. A substring without ``halves`` gives each string its own
        fractions.
        """
        per_string = cells / (self.cell_strings_in_parallel * self.diodes)
        if per_string < 1:
            return f"the module's bypass_diodes ({self.diodes}) leave fewer than one of its {cells} cells per string"
        for m, module in enumerate(self.modules):
            for k, (mean, limit) in enumerate(zip(module.mean, module.limiting, strict=True)):
                halves = module.substring_halves(k)
                checks = (
                    [("", mean, limit)]
                    if halves is None
                    else [(f".halves[{h}]", half_mean, half_limit) for h, (half_mean, half_limit) in enumerate(halves)]
                )
                for suffix, table, cap in checks:
                    if cap is None:
                        continue
                    where = f"modules[{m}].substrings[{k}]{suffix}"
                    if per_string < 2:
                        return (
                            f"{where} gives a limiting_shaded_fraction, but {cells} cells over "
                            f"{self.diodes} bypass diodes leave fewer than 2 cells per string"
                        )
                    low = np.asarray(cap.beam_shaded_fraction) / per_string - np.asarray(table.beam_shaded_fraction)
                    if (low > 1e-9).any():
                        return (
                            f"{where}: its beam_shaded_fraction is below limiting_shaded_fraction / "
                            f"{per_string:g} at some node, so its most-shaded cell would shade more than its area "
                            "mean allows; take the mean over the same cells as the limiting value"
                        )
        return None

    @property
    def axes(self) -> ShadingTable:
        """A table on the string's axes, for its grid weights."""
        return self.modules[0].mean[0]

    def substring_fractions(self, weights: GridWeights) -> tuple[np.ndarray, np.ndarray]:
        """Each substring's mean and limiting beam shaded fraction at each sun position.

        Both have shape ``(modules, bypass_diodes, steps)``; the limiting
        fraction is never below the mean.
        """
        mean = read_grid(
            np.asarray([[t.beam_shaded_fraction for t in module.mean] for module in self.modules], dtype=float),
            weights,
        )
        limiting = mean.copy()
        for m, module in enumerate(self.modules):
            for k, table in enumerate(module.limiting):
                if table is not None:
                    limiting[m, k] = np.maximum(read_grid(np.asarray(table.beam_shaded_fraction), weights), mean[m, k])
        return mean, limiting

    def half_fractions(
        self, weights: GridWeights, own: tuple[np.ndarray, np.ndarray] | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Each substring's parallel strings' mean and limiting beam shaded fractions at each sun position.

        Both have shape ``(modules, bypass_diodes, cell_strings_in_parallel,
        steps)``; a substring without ``halves`` gives each string its own
        fractions, which are ``own`` where :meth:`substring_fractions` has been read before. None when no
        substring gives ``halves``.
        """
        if not any(module.halves for module in self.modules):
            return None
        mean, limiting = self.substring_fractions(weights) if own is None else own
        strings = self.cell_strings_in_parallel
        half_mean = np.repeat(mean[:, :, None, :], strings, axis=2)
        half_limiting = np.repeat(limiting[:, :, None, :], strings, axis=2)
        for m, module in enumerate(self.modules):
            for k, halves in enumerate(module.halves):
                if halves is None:
                    continue
                for h, (table, cap) in enumerate(halves):
                    half_mean[m, k, h] = read_grid(np.asarray(table.beam_shaded_fraction), weights)
                    half_limiting[m, k, h] = half_mean[m, k, h]
                    if cap is not None:
                        half_limiting[m, k, h] = np.maximum(
                            read_grid(np.asarray(cap.beam_shaded_fraction), weights), half_mean[m, k, h]
                        )
        return half_mean, half_limiting

    @property
    def sky_view_factors(self) -> np.ndarray:
        """Each module's sky view factor."""
        return np.asarray([module.sky_view_factor for module in self.modules], dtype=float)

    def as_config(self) -> dict[str, Any]:
        """The shading as a plain ``module_shading`` mapping of floats, as the result echoes it."""
        axes = self.axes
        config: dict[str, Any] = {"azimuth_deg": list(axes.azimuth_deg), "elevation_deg": list(axes.elevation_deg)}
        modules = []
        for module in self.modules:
            if module.whole:
                entry: dict[str, Any] = {
                    "beam_shaded_fraction": [list(row) for row in module.mean[0].beam_shaded_fraction]
                }
            else:
                substrings = []
                for k, (mean, limit) in enumerate(zip(module.mean, module.limiting, strict=True)):
                    halves = module.substring_halves(k)
                    if halves is not None:
                        echoed = []
                        for table, cap in halves:
                            half: dict[str, Any] = {
                                "beam_shaded_fraction": [list(row) for row in table.beam_shaded_fraction]
                            }
                            if cap is not None:
                                half["limiting_shaded_fraction"] = [list(row) for row in cap.beam_shaded_fraction]
                            echoed.append(half)
                        substrings.append({"halves": echoed})
                        continue
                    sub: dict[str, Any] = {"beam_shaded_fraction": [list(row) for row in mean.beam_shaded_fraction]}
                    if limit is not None:
                        sub["limiting_shaded_fraction"] = [list(row) for row in limit.beam_shaded_fraction]
                    substrings.append(sub)
                entry = {"substrings": substrings}
            if module.sky_view_factor_stated:
                entry["sky_view_factor"] = module.sky_view_factor
            modules.append(entry)
        config["modules"] = modules
        return config

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready summary for the result."""
        axes = self.axes
        return {
            "azimuth_points": len(axes.azimuth_deg),
            "elevation_points": len(axes.elevation_deg),
            "azimuth_periodic": axes.periodic,
            "bypass_diodes": self.diodes,
            "cell_strings_in_parallel": self.cell_strings_in_parallel,
            "substrings_by_halves": sum(h is not None for module in self.modules for h in module.halves),
            "modules_by_substring": sum(not module.whole for module in self.modules),
            "modules_with_limiting_cells": sum(
                any(table is not None for table in module.limiting)
                or any(cap is not None for halves in module.halves if halves for _, cap in halves)
                for module in self.modules
            ),
        }


@dataclass(frozen=True)
class ModuleMeanShading:
    """An array's shading as the mean of its strings' module shading, for the array's irradiance stage.

    The irradiance stage is linear in the shaded fraction and the sky view
    factor, so the array's irradiance at their means is the mean of its
    modules' irradiance. Each string counts once per module.
    """

    strings: tuple[ModuleShading, ...]

    @property
    def sky_view_factor(self) -> float:
        factors = np.concatenate([shading.sky_view_factors for shading in self.strings])
        return float(factors.mean())

    @property
    def sky_view_factor_stated(self) -> bool:
        return any(module.sky_view_factor_stated for shading in self.strings for module in shading.modules)

    def beam_fraction(self, sun_azimuth: Any, sun_elevation: Any) -> np.ndarray:
        total = None
        count = 0
        for shading in self.strings:
            mean, _ = shading.substring_fractions(shading.axes.grid_weights(sun_azimuth, sun_elevation))
            part = mean.sum(axis=(0, 1)) / shading.diodes
            total = part if total is None else total + part
            count += len(shading.modules)
        assert total is not None
        return total / count

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready summary for the result."""
        return {
            "form": "modules",
            "strings": len(self.strings),
            "modules": sum(len(shading.modules) for shading in self.strings),
            "sky_view_factor": self.sky_view_factor,
            "sky_view_factor_stated": self.sky_view_factor_stated,
        }


#: An array's shading: its own table, or the mean of its strings' modules.
ArrayShading = ShadingTable | ModuleMeanShading


def as_shading_table(value: Any) -> ArrayShading | None:
    """An array's shading from a table, a mapping, a module mean, or None."""
    if value is None or isinstance(value, (ShadingTable, ModuleMeanShading)):
        return value
    if isinstance(value, Mapping):
        return ShadingTable.from_mapping(value)
    raise TypeError("'shading' must be a table of azimuth_deg, elevation_deg and beam_shaded_fraction")

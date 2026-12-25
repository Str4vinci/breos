"""The shade that dual-axis trackers cast on each other."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

#: Most trackers in one direction of a :class:`DualAxisLayout`.
MAX_TRACKERS_PER_DIRECTION = 10


@dataclass(frozen=True)
class DualAxisLayout:
    """Equal dual-axis trackers on flat ground, in a grid along east-west and north-south.

    ``width_m`` is the horizontal edge of a tracker's panel area and
    ``height_m`` the edge that rises as it tilts. The spacings are between
    tracker centres; one is needed where its direction has several trackers.
    """

    width_m: float
    height_m: float
    trackers_east_west: int = 1
    trackers_north_south: int = 1
    spacing_east_west_m: float | None = None
    spacing_north_south_m: float | None = None

    def __post_init__(self) -> None:
        # Closer trackers would touch when they turn or lie flat.
        smallest = max(self.width_m, self.height_m)
        for direction in ("east_west", "north_south"):
            count, spacing = getattr(self, f"trackers_{direction}"), getattr(self, f"spacing_{direction}_m")
            if count > MAX_TRACKERS_PER_DIRECTION:
                raise ValueError(f"trackers_{direction} must be at most {MAX_TRACKERS_PER_DIRECTION}, got {count}")
            if count > 1 and spacing is None:
                raise ValueError(f"spacing_{direction}_m is needed with {count} trackers in that direction")
            if spacing is not None and spacing < smallest:
                raise ValueError(
                    f"spacing_{direction}_m ({spacing:g}) must be at least the longer edge of a tracker ({smallest:g})"
                )

    @classmethod
    def from_mapping(cls, value: DualAxisLayout | Mapping[str, Any] | None) -> DualAxisLayout | None:
        """The layout a config table describes, or None without one."""
        if value is None or isinstance(value, DualAxisLayout):
            return value
        return cls(**value)

    def as_dict(self) -> dict[str, Any]:
        """The layout's fields that are set, for the result."""
        return {key: value for key, value in asdict(self).items() if value is not None}

    def shaded_fraction(
        self, zenith: np.ndarray, azimuth: np.ndarray, surface_tilt: np.ndarray, surface_azimuth: np.ndarray
    ) -> np.ndarray:
        """The mean share of the trackers' area that others shade at each step, from angles in degrees.

        All trackers face the same way, so one's shadow on another's plane is
        its own rectangle, moved. The shadows on a tracker can overlap; their
        union counts.
        """
        shaded = np.zeros(len(zenith))
        columns, rows = self.trackers_east_west, self.trackers_north_south
        if columns * rows == 1:
            return shaded
        z, az, tilt, face = (
            np.radians(np.asarray(x, dtype=float)) for x in (zenith, azimuth, surface_tilt, surface_azimuth)
        )
        zero = np.zeros_like(tilt)
        # Vectors as (east, north, up): the sun, the panels' normal, and the
        # directions of the width and of the height.
        sun = np.stack([np.sin(z) * np.sin(az), np.sin(z) * np.cos(az), np.cos(z)])
        normal = np.stack([np.sin(tilt) * np.sin(face), np.sin(tilt) * np.cos(face), np.cos(tilt)])
        across = np.stack([np.cos(face), -np.sin(face), zero])
        upward = np.stack([-np.cos(tilt) * np.sin(face), -np.cos(tilt) * np.cos(face), np.sin(tilt)])
        facing = (sun * normal).sum(axis=0)
        lit = (np.asarray(zenith, dtype=float) < 90.0) & (facing > 1e-9)

        # Every other tracker by its place relative to the shaded one.
        east, north = (a.ravel() for a in np.meshgrid(np.arange(1 - columns, columns), np.arange(1 - rows, rows)))
        other = (east != 0) | (north != 0)
        east, north = east[other], north[other]
        offset = np.stack([east * (self.spacing_east_west_m or 0.0), north * (self.spacing_north_south_m or 0.0)])
        # Along the sun's ray, from the other tracker back to this one's plane.
        along = (normal[:2].T @ offset) / np.where(lit, facing, 1.0)[:, None]
        right = across[:2].T @ offset - along * (sun * across).sum(axis=0)[:, None]
        up = upward[:2].T @ offset - along * (sun * upward).sum(axis=0)[:, None]
        hits = lit[:, None] & (along > 0) & (np.abs(right) < self.width_m) & (np.abs(up) < self.height_m)
        steps = np.flatnonzero(hits.any(axis=1))
        if not len(steps):
            return shaded

        # Only the few shadows that reach a tracker at each step matter.
        most = int(hits[steps].sum(axis=1).max())
        order = np.argsort(~hits[steps], axis=1, kind="stable")[:, :most]
        hit, right, up = (np.take_along_axis(a[steps], order, axis=1) for a in (hits, right, up))
        east, north = east[order], north[order]
        total = np.zeros(len(steps))
        for column in range(columns):
            for row in range(rows):
                there = (0 <= column + east) & (column + east < columns) & (0 <= row + north) & (row + north < rows)
                total += _union_share(hit & there, right / self.width_m, up / self.height_m)
        shaded[steps] = total / (columns * rows)
        return shaded


def _union_share(present: np.ndarray, right: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The share of the unit square that copies of it, moved by ``right`` and ``up``, cover together.

    Arrays are (step, copy). A copy always reaches the left or right edge and
    the bottom or top edge, so in a vertical strip between two copies' ends
    the cover is the highest from the bottom plus the deepest from the top.
    """
    left, end = np.clip(right, 0.0, 1.0), np.clip(1.0 + right, 0.0, 1.0)
    from_bottom = np.where(up < 0, 1.0 + up, 0.0)
    from_top = np.where(up >= 0, 1.0 - up, 0.0)
    edges = np.sort(np.concatenate([left, end, np.zeros((len(right), 1)), np.ones((len(right), 1))], axis=1), axis=1)
    middle = 0.5 * (edges[:, 1:] + edges[:, :-1])
    covers = present[:, None, :] & (left[:, None, :] <= middle[:, :, None]) & (middle[:, :, None] < end[:, None, :])
    bottom = np.where(covers, from_bottom[:, None, :], 0.0).max(axis=2)
    top = np.where(covers, from_top[:, None, :], 0.0).max(axis=2)
    return (np.diff(edges, axis=1) * np.minimum(bottom + top, 1.0)).sum(axis=1)

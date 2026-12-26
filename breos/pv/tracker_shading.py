"""The shade that dual-axis trackers cast on each other."""

from __future__ import annotations

import math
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
        for name in ("width_m", "height_m", "spacing_east_west_m", "spacing_north_south_m"):
            length = getattr(self, name)
            if length is not None and (isinstance(length, (bool, np.bool_)) or not 0.0 < length < math.inf):
                raise ValueError(f"{name} must be a finite number above 0, got {length!r}")
        # Closer trackers would touch when they turn or lie flat.
        smallest = max(self.width_m, self.height_m)
        for direction in ("east_west", "north_south"):
            count, spacing = getattr(self, f"trackers_{direction}"), getattr(self, f"spacing_{direction}_m")
            if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_TRACKERS_PER_DIRECTION:
                raise ValueError(
                    f"trackers_{direction} must be a whole number from 1 to {MAX_TRACKERS_PER_DIRECTION}, got {count!r}"
                )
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
        """The share of the trackers' area, all together, that others shade at each step, from angles in degrees.

        All trackers face the same way, so along the sun's rays each one
        covers an equal rectangle of any plane parallel to them. The lit area
        is the union of those rectangles.
        """
        z, az, tilt, face = (
            np.radians(np.asarray(angle, dtype=float)) for angle in (zenith, azimuth, surface_tilt, surface_azimuth)
        )
        # Vectors as (east, north, up): the sun, the panels' normal, and the
        # directions of the width and of the height.
        sun = np.stack([np.sin(z) * np.sin(az), np.sin(z) * np.cos(az), np.cos(z)])
        normal = np.stack([np.sin(tilt) * np.sin(face), np.sin(tilt) * np.cos(face), np.cos(tilt)])
        across = np.stack([np.cos(face), -np.sin(face), np.zeros_like(tilt)])
        upward = np.stack([-np.cos(tilt) * np.sin(face), -np.cos(tilt) * np.cos(face), np.sin(tilt)])
        facing = (sun * normal).sum(axis=0)
        lit = np.flatnonzero((np.asarray(zenith, dtype=float) < 90.0) & (facing > 1e-9))

        east, north = np.meshgrid(np.arange(self.trackers_east_west), np.arange(self.trackers_north_south))
        centres = np.stack(
            [east.ravel() * (self.spacing_east_west_m or 0.0), north.ravel() * (self.spacing_north_south_m or 0.0)]
        )
        shaded = np.zeros(len(z))
        count = centres.shape[1]
        for some in np.array_split(lit, 1 + len(lit) * count**2 // 2_000_000):
            s = sun[:, some]
            along = (normal[:2, some].T @ centres) / facing[some][:, None]
            right, up = (
                (edge[:2, some].T @ centres - along * (s * edge[:, some]).sum(axis=0)[:, None]) / length
                for edge, length in ((across, self.width_m), (upward, self.height_m))
            )
            shaded[some] = 1.0 - _union_area(right, up) / count
        return np.clip(shaded, 0.0, 1.0)


def _union_area(left: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """The area that unit squares cover together at each step; the corners are (step, square)."""
    order = np.argsort(bottom, axis=1)
    left, bottom = np.take_along_axis(left, order, axis=1), np.take_along_axis(bottom, order, axis=1)
    # Between two neighbouring side edges, the same squares cover a whole strip.
    edges = np.sort(np.concatenate([left, left + 1.0], axis=1), axis=1)
    middle = 0.5 * (edges[:, 1:] + edges[:, :-1])[:, :, None]
    covers = (left[:, None, :] <= middle) & (middle < left[:, None, :] + 1.0)
    # From the lowest square up, each adds what lies above the squares before it.
    lowest = np.broadcast_to(bottom[:, None, :1], covers.shape)
    tops = np.maximum.accumulate(np.where(covers, bottom[:, None, :] + 1.0, lowest), axis=2)
    before = np.concatenate([lowest[:, :, :1], tops[:, :, :-1]], axis=2)
    added = np.where(covers, np.minimum(bottom[:, None, :] + 1.0 - before, 1.0), 0.0)
    return (np.diff(edges, axis=1) * added.sum(axis=2)).sum(axis=1)

"""Many panels at one site: prepare the sun and one orientation once, then evaluate each panel's shade.

Panels that face the same way share the sun angles, the sky model and the
reflection losses, and differ only in their near shading. Here the shared part
is computed once, so ranking the panels of a layout costs one maximum-power
solve per panel. Each panel's power is bit-identical to
:func:`breos.solar.calculate_array_breakdowns` for that panel alone.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from pvlib.location import Location

from breos.pv.model_options import (
    DEFAULT_BIFACIAL_MODEL,
    DEFAULT_DIFFUSE_IAM,
    DEFAULT_IAM_MODEL,
    DEFAULT_PEREZ_MODEL,
    DEFAULT_SOLAR_POSITION,
    DEFAULT_TEMPERATURE_MODEL,
    DEFAULT_TRANSPOSITION_MODEL,
    resolve_pv_model_options,
)
from breos.pv.shading import ModuleMeanShading, ModuleShading, ShadingTable, as_shading_table
from breos.pv_modules import PVModuleParams, get_module
from breos.solar import (
    _DEFAULT_MODULE,
    _irradiance_at_panel,
    _losses_beside_table,
    _module_dc_before_losses,
    _oriented_irradiance,
    _OrientedIrradiance,
    _prepare_solarpos_and_weather,
    _SolarGrid,
    resolve_pvwatts_losses,
)
from breos.weather import WEATHER_METADATA_KEY


def prepare_site(
    weather_data: pd.DataFrame,
    location: Location,
    resolution: str = "h",
    *,
    solar_position: str = DEFAULT_SOLAR_POSITION,
) -> PreparedSite:
    """Compute the sun's position at every weather step, for any number of orientations.

    ``weather_data`` is read as :func:`breos.solar.calculate_array_breakdowns`
    reads it and must step evenly at ``resolution`` (``"h"`` or ``"15min"``).
    It is copied, so later changes to it do not reach the prepared site.
    ``location`` is a :class:`pvlib.location.Location`. ``solar_position``
    sets where in each step the sun is evaluated, as the App's key does.
    """
    if not isinstance(location, Location):
        raise TypeError(f"location must be a pvlib Location, got {type(location).__name__}")
    weather = weather_data.copy()
    # Only BREOS's own metadata is read; a caller's attribute might not pickle.
    weather.attrs = {key: value for key, value in weather.attrs.items() if key == WEATHER_METADATA_KEY}
    return PreparedSite(_prepare_solarpos_and_weather(weather, location, resolution, solar_position))


@dataclass(frozen=True, eq=False)
class PreparedSite:
    """The weather and the sun at one site, from :func:`prepare_site`. It can be pickled."""

    _grid: _SolarGrid = field(repr=False)

    def orientation(
        self,
        *,
        tilt: float,
        azimuth: float,
        module: str | PVModuleParams = _DEFAULT_MODULE,
        tracking: str = "fixed",
        loss_overrides: Mapping[str, float] | None = None,
        transposition_model: str = DEFAULT_TRANSPOSITION_MODEL,
        albedo: float | None = None,
        surface_type: str | None = None,
        model_perez: str = DEFAULT_PEREZ_MODEL,
        iam_model: str = DEFAULT_IAM_MODEL,
        diffuse_iam: str = DEFAULT_DIFFUSE_IAM,
        temperature_model: str = DEFAULT_TEMPERATURE_MODEL,
        bifacial_model: str = DEFAULT_BIFACIAL_MODEL,
        gcr: float = 0.35,
        pvrow_height: float | None = None,
        pvrow_pitch: float | None = None,
    ) -> PreparedOrientation:
        """Compute what every panel with this tilt, azimuth and module shares.

        ``tilt`` and ``azimuth`` are in degrees, azimuth clockwise from north.
        ``module`` is a catalogue name or a module's parameters. The model
        options and ``loss_overrides`` have the names, defaults and checks of
        :func:`breos.solar.calculate_array_breakdowns`. Only fixed panels are
        supported: ``tracking`` other than ``"fixed"`` raises.
        """
        if tracking != "fixed":
            raise ValueError(
                f"a prepared orientation is fixed, got tracking={tracking!r}. "
                "Use calculate_array_breakdowns for an array on a tracker."
            )
        for name, angle in (("tilt", tilt), ("azimuth", azimuth)):
            if isinstance(angle, bool) or not isinstance(angle, Real) or not math.isfinite(angle):
                raise ValueError(f"{name} must be one finite number of degrees, got {angle!r}")
        pv_params = get_module(module) if isinstance(module, str) else copy.copy(module)
        options = resolve_pv_model_options(
            transposition_model=transposition_model,
            albedo=albedo,
            surface_type=surface_type,
            model_perez=model_perez,
            iam_model=iam_model,
            diffuse_iam=diffuse_iam,
            temperature_model=temperature_model,
            bifacial_model=bifacial_model,
            bifaciality=pv_params.bifaciality,
            gcr=gcr,
            pvrow_height=pvrow_height,
            pvrow_pitch=pvrow_pitch,
        )
        losses = resolve_pvwatts_losses(_losses_beside_table(dict(loss_overrides or {})))["components_pct"]
        times, solarpos, weather = self._grid
        return PreparedOrientation(
            times,
            _oriented_irradiance(weather, solarpos, tilt, azimuth, pv_params, options),
            tuple(float(pct) / 100.0 for pct in losses.values()),
        )


@dataclass(frozen=True, eq=False)
class PreparedOrientation:
    """What the panels of one orientation share, from :meth:`PreparedSite.orientation`.

    It cannot be changed and can be pickled, so worker processes and threads
    can evaluate panels from one prepared orientation in any order.
    """

    _times: pd.DatetimeIndex = field(repr=False)
    _oriented: _OrientedIrradiance = field(repr=False)
    _loss_fractions: tuple[float, ...] = field(repr=False)

    def __post_init__(self) -> None:
        # Compute the shared arrays now, not in the first panel, and refuse writes to them.
        oriented = self._oriented
        iam = oriented.iam
        shared = (
            oriented.poa_global,
            oriented.front_effective_irradiance,
            *oriented.shading_parts,
            oriented.rear_effective_irradiance,
            *(iam.beam, iam.sky, iam.ground),
        )
        for array in shared:
            if isinstance(array, np.ndarray):
                array.flags.writeable = False

    def __setstate__(self, state: dict[str, Any]) -> None:
        # NumPy does not pickle an array's read-only flag.
        self.__dict__.update(state)
        self.__post_init__()

    def evaluate(self, shading: Sequence[ShadingTable | Mapping[str, Any]]) -> np.ndarray:
        """DC power after losses in W, with one row per panel and one column per weather step.

        ``shading`` holds one near-shading table per panel, as in
        ``pv_arrays[i].shading`` (see :class:`breos.pv.shading.ShadingTable`).
        A clear panel takes a table of zeros. As elsewhere in BREOS, the
        tables replace the flat ``shading`` loss unless ``loss_overrides``
        states it.

        A panel is one module at the start of its life: there is no age loss.
        Substring shading (``module_shading``) is not supported and raises.
        """
        tables = _panel_tables(shading)
        power = np.empty((len(tables), len(self._times)))
        for row, table in zip(power, tables, strict=True):
            panel = _irradiance_at_panel(self._oriented, table)
            dc, _ = _module_dc_before_losses(
                panel.effective_irradiance, panel.temp_cell, self._oriented.pv_params, 1, self._times, name="dc_power_W"
            )
            row[:] = dc.to_numpy()
            # One loss after the other, in the order calculate_array_breakdowns applies them.
            for fraction in self._loss_fractions:
                row -= row * fraction
        return power


def _panel_tables(shading: Any) -> list[ShadingTable]:
    """Each panel's table, checked before any panel is solved; an error names the panel."""
    if not isinstance(shading, Sequence) or isinstance(shading, (str, bytes)):
        raise TypeError("shading must be a list with one shading table for each panel")
    tables = []
    for i, value in enumerate(shading):
        by_module = isinstance(value, Mapping) and "modules" in value
        if by_module or isinstance(value, (ModuleShading, ModuleMeanShading)):
            raise ValueError(
                f"shading[{i}] is module_shading, which a prepared orientation does not support. "
                "Give one table of beam_shaded_fraction per panel, or use App for substring shading."
            )
        try:
            table = as_shading_table(value)
        except (TypeError, ValueError) as error:
            raise type(error)(f"shading[{i}]: {error}") from error
        if not isinstance(table, ShadingTable):
            raise TypeError(f"shading[{i}] is None; give a panel without shade a table of zeros")
        tables.append(table)
    return tables

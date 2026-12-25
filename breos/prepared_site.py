"""Many panels at one site: prepare the sun and one orientation once, then evaluate each panel's shade.

Panels that face the same way share the sun angles, the sky model and the
reflection losses, and differ only in their near shading. Here the shared part
is computed once, so ranking the panels of a layout costs one maximum-power
solve per panel. On the Python backend each panel's power is bit-identical to
:func:`breos.solar.calculate_array_breakdowns` for that panel alone; the
compiled solve agrees with it to rounding.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
import pvlib
from pvlib.location import Location

from breos.app_config import _PV_CHECKS
from breos.execution import require_backend, resolve_execution_backend
from breos.pv import _solver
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
from breos.pv.shading import (
    SHADING_TABLE_KEYS,
    ModuleMeanShading,
    ModuleShading,
    PanelShade,
    ShadingTable,
    as_shading_table,
)
from breos.pv.tracker_shading import DualAxisLayout
from breos.pv_modules import PVModuleParams, get_module
from breos.solar import (
    _DEFAULT_MODULE,
    _get_cec_params,
    _irradiance_at_panel,
    _losses_beside_table,
    _module_dc_before_losses,
    _oriented_irradiance,
    _OrientedIrradiance,
    _prepare_solarpos_and_weather,
    _PVArray,
    _SolarGrid,
    default_azimuth,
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
    grid = _prepare_solarpos_and_weather(weather, location, resolution, solar_position)
    return PreparedSite(grid, location.latitude)


@dataclass(frozen=True, eq=False)
class PreparedSite:
    """The weather and the sun at one site, from :func:`prepare_site`. It can be pickled."""

    _grid: _SolarGrid = field(repr=False)
    _latitude: float = field(repr=False)

    def orientation(
        self,
        *,
        tilt: float | None = None,
        azimuth: float | None = None,
        module: str | PVModuleParams = _DEFAULT_MODULE,
        tracking: str = "fixed",
        axis_tilt: float = 0.0,
        axis_azimuth: float | None = None,
        max_angle: float = 60.0,
        backtrack: bool = True,
        cross_axis_tilt: float = 0.0,
        dual_axis_max_tilt: float = 90.0,
        dual_axis_layout: DualAxisLayout | Mapping[str, Any] | None = None,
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
        """Compute what every panel with this module and this orientation or tracker shares.

        Fixed panels need ``tilt`` and ``azimuth``, in degrees, azimuth
        clockwise from north. With ``tracking`` ``"single_axis"`` or
        ``"dual_axis"`` the tracker sets both, so they must not be given. The
        tracker's settings, the model options and ``loss_overrides`` have the
        names, defaults and meaning of
        :func:`breos.solar.calculate_array_breakdowns`, and trackers shade each
        other as they do there. ``module`` is a catalogue name or a module's
        parameters.
        """
        angles: dict[str, Any] = {"tilt": tilt, "azimuth": azimuth}
        if tracking != "fixed":
            given = [name for name, angle in angles.items() if angle is not None]
            if given:
                raise ValueError(f"{' and '.join(given)} cannot be set with tracking={tracking!r}")
            angles = {
                "axis_tilt": axis_tilt,
                "axis_azimuth": default_azimuth(self._latitude) if axis_azimuth is None else axis_azimuth,
                "max_angle": max_angle,
                "cross_axis_tilt": cross_axis_tilt,
                "dual_axis_max_tilt": dual_axis_max_tilt,
            }
        for name, angle in angles.items():
            if isinstance(angle, bool) or not isinstance(angle, Real) or not math.isfinite(angle):
                raise ValueError(f"{name} must be one finite number of degrees, got {angle!r}")
        if tracking != "fixed":
            if backtrack is None:
                raise ValueError("backtrack must be true or false")
            for name, value in {**angles, "backtrack": backtrack, "gcr": gcr}.items():
                _PV_CHECKS[name](value, name)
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
        array = _PVArray(
            1,
            pv_params,
            {"gcr": gcr},
            tracking=tracking,
            backtrack=backtrack,
            dual_axis_layout=DualAxisLayout.from_mapping(dual_axis_layout),
            **angles,
        )
        times, solarpos, weather = self._grid
        surface_tilt, surface_azimuth, trackers_shaded = array.orientation(solarpos)
        return PreparedOrientation(
            times,
            _oriented_irradiance(
                weather,
                solarpos,
                surface_tilt,
                surface_azimuth,
                pv_params,
                options,
                trackers_shaded=trackers_shaded,
            ),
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
            *oriented.sun,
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

    def evaluate(
        self,
        shading: Sequence[ShadingTable | Mapping[str, Any]] | Mapping[str, Any],
        *,
        execution_backend: str = "auto",
    ) -> np.ndarray:
        """DC power after losses in W, with one row per panel and one column per weather step.

        ``shading`` holds one near-shading table per panel, as in
        ``pv_arrays[i].shading`` (see :class:`breos.pv.shading.ShadingTable`).
        A clear panel takes a table of zeros. As elsewhere in BREOS, the
        tables replace the flat ``shading`` loss unless ``loss_overrides``
        states it.

        Tables that share their axes can come as one mapping with the same
        keys, which is checked faster: ``beam_shaded_fraction`` is then an
        array with the axes panel, elevation and azimuth, and
        ``sky_view_factor`` one number, or one for each panel.

        ``execution_backend`` is ``"numba"``, ``"python"`` or ``"auto"``,
        which takes Numba where it is installed. The two agree to rounding.

        A panel is one module at the start of its life: there is no age loss.
        Substring shading (``module_shading``) is not supported and raises.
        """
        backend = resolve_execution_backend(execution_backend)
        require_backend(backend)
        solve = _compiled_power if backend == "numba" else _checked_power
        panels = _shared_tables(shading) if isinstance(shading, Mapping) else _panel_tables(shading)
        power = np.empty((len(panels), len(self._times)))
        axes = weights = None
        for row, (table, fractions) in zip(power, panels, strict=True):
            if weights is None or axes != (table.azimuth_deg, table.elevation_deg):
                axes, weights = (table.azimuth_deg, table.elevation_deg), table.grid_weights(*self._oriented.sun)
            row[:] = solve(self._oriented, PanelShade(fractions, table.sky_view_factor, weights), self._times)
            # One loss after the other, in the order calculate_array_breakdowns applies them.
            for fraction in self._loss_fractions:
                row -= row * fraction
        return power


def _checked_power(oriented: _OrientedIrradiance, shade: PanelShade, times: pd.DatetimeIndex) -> np.ndarray:
    panel = _irradiance_at_panel(oriented, shade)
    dc, _ = _module_dc_before_losses(
        panel.effective_irradiance, panel.temp_cell, oriented.pv_params, 1, times, name="dc_power_W"
    )
    return dc.to_numpy()


def _compiled_power(oriented: _OrientedIrradiance, shade: PanelShade, times: pd.DatetimeIndex) -> np.ndarray:
    """The compiled solve; a panel with a step that fails its check is solved again by :func:`_checked_power`."""
    from breos.pv._panel_kernel import module_power

    panel = _irradiance_at_panel(oriented, shade)
    light, dark, series, shunt, diode, adjust = _get_cec_params(oriented.pv_params)
    with np.errstate(all="ignore"):
        cec = pvlib.pvsystem.calcparams_cec(
            panel.effective_irradiance,
            panel.temp_cell,
            oriented.pv_params.alpha_sc,
            diode,
            light,
            dark,
            shunt,
            series,
            adjust,
        )
    photo = _solver.floor_photocurrent(cec[0], light)
    saturation, shunts, diodes = (np.ascontiguousarray(cec[i], dtype=float) for i in (1, 3, 4))
    power = np.empty(photo.shape)
    if module_power(photo, saturation, float(series), shunts, diodes, power):
        return power
    return _checked_power(oriented, shade, times)


def _shared_tables(value: Mapping[str, Any]) -> list[tuple[ShadingTable, np.ndarray]]:
    """Each panel's axes, sky view factor and fractions from one mapping of tables on shared axes."""
    if "beam_shaded_fraction" not in value:
        raise ValueError(f"shading needs {', '.join(SHADING_TABLE_KEYS[:3])}, or give a list with one table per panel")
    fractions = np.asarray(value["beam_shaded_fraction"])
    if fractions.ndim == 2:
        raise TypeError(
            "shading must be a list with one shading table for each panel; a mapping holds the tables of all"
        )
    if fractions.ndim != 3 or fractions.dtype.kind not in "fiu":
        raise ValueError(
            "'beam_shaded_fraction' of shared tables must hold numbers on the axes panel, elevation, azimuth"
        )
    fractions = fractions.astype(float)
    if not ((fractions >= 0.0) & (fractions <= 1.0)).all():
        raise ValueError("'beam_shaded_fraction' values must be numbers from 0 to 1")
    panels, rows, columns = fractions.shape
    view = np.asarray(value.get("sky_view_factor", 1.0))
    if view.dtype.kind not in "fiu" or view.shape not in ((), (panels,)):
        raise ValueError("'sky_view_factor' of shared tables must be one number, or one for each panel")
    view = np.broadcast_to(view, (panels,)).astype(float)
    if not ((view >= 0.0) & (view <= 1.0)).all():
        raise ValueError("'sky_view_factor' must be a number from 0 to 1")
    # The axes, and that they fit the array, are checked once, on a table without shade.
    axes = {key: list(value[key]) for key in SHADING_TABLE_KEYS[:2] if key in value}
    clear = {**value, **axes, "beam_shaded_fraction": [[0.0] * columns] * rows, "sky_view_factor": 1.0}
    table = ShadingTable.from_mapping(clear)
    if table.azimuth_deg[-1] - table.azimuth_deg[0] == 360.0 and (fractions[..., 0] != fractions[..., -1]).any():
        raise ValueError("'azimuth_deg' runs the full circle, so its first and last columns must match")
    by_view = {factor: replace(table, sky_view_factor=factor) for factor in set(view.tolist())}
    return [(by_view[factor], fractions[i]) for i, factor in enumerate(view.tolist())]


def _panel_tables(shading: Any) -> list[tuple[ShadingTable, np.ndarray]]:
    """Each panel's table and its fractions, checked before any panel is solved; an error names the panel."""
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
        tables.append((table, np.asarray(table.beam_shaded_fraction, dtype=float)))
    return tables

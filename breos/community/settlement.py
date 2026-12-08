"""NumPy settlement of quarter-hour meter energies (ADR 0006 K4–K6).

Settlement changes billed balances only. Inputs are already Wh, not the mean
W stored in dispatch frames: the caller converts those exactly once, by 0.25.
No dispatch, configuration, tariffs or ownership are resolved here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

SETTLEMENT_SCHEMA_VERSION = "1.1"
SETTLEMENT_COLUMNS = (
    "Metered_Import",
    "Metered_Export",
    "Pooled_Injection",
    "Coefficient",
    "Shared_Allocated",
    "Shared_Used",
    "Participant_Surplus",
    "Supplier_Import",
    "Own_Export",
    "Attributed_Shared_Used",
    "Attributed_Surplus",
    "Energy_For_Sharing",
    "Shared_Used_Total",
    "Community_Surplus",
    "Own_PV_Export",
    "Own_Battery_Export",
    "Own_Battery_PV_Origin",
    "Own_Battery_Grid_Origin",
    "Own_Battery_Unattributed",
    "Pooled_PV",
    "Pooled_Battery_PV_Origin",
    "Pooled_Battery_Grid_Origin",
    "Pooled_Battery_Unattributed",
    "Attributed_Shared_Used_PV",
    "Attributed_Shared_Used_Battery_PV_Origin",
    "Attributed_Shared_Used_Battery_Grid_Origin",
    "Attributed_Shared_Used_Battery_Unattributed",
    "Attributed_Surplus_PV",
    "Attributed_Surplus_Battery_PV_Origin",
    "Attributed_Surplus_Battery_Grid_Origin",
    "Attributed_Surplus_Battery_Unattributed",
)
_COLUMN = {name: position for position, name in enumerate(SETTLEMENT_COLUMNS)}

# Site ledgers can leave float residue of 1e-14 to 1e-11 Wh of export or import
# where a battery takes the whole surplus or serves the whole load. Exact zero
# tests would read it as a flow: as export, it would exclude a participant from
# receiving a share; as import, it would give a proportional weight to a site
# with no real demand. A flow at or below 1 µWh per interval counts as none
# for those two decisions. Metered and pooled energies keep the raw values.
_RESIDUE_WH = 1e-6


@dataclass(frozen=True)
class MeterBalances:
    """One site's aligned 1-D import and export arrays, in Wh per 15 minutes.

    Import and total export are mutually exclusive in each interval. Optional
    battery export is part of total export. Its optional PV-origin and
    grid-origin parts lie within battery export. All three default to zero.
    Any remaining battery export is unattributed (a fresh battery's opening
    charge or a replacement pack's initial charge). All values must be finite
    and nonnegative. Assets may import but never receive a share.
    """

    import_wh: ArrayLike
    export_wh: ArrayLike
    battery_export_wh: ArrayLike | None = None
    battery_pv_origin_export_wh: ArrayLike | None = None
    battery_grid_origin_export_wh: ArrayLike | None = None


def _meter_arrays(balances: MeterBalances, n: int, site_id: str) -> tuple[NDArray[np.float64], ...]:
    zeros = np.zeros(n)
    arrays = []
    for name, values, optional in (
        ("import", balances.import_wh, False),
        ("export", balances.export_wh, False),
        ("battery export", balances.battery_export_wh, True),
        ("PV-origin battery export", balances.battery_pv_origin_export_wh, True),
        ("grid-origin battery export", balances.battery_grid_origin_export_wh, True),
    ):
        if values is None:
            if not optional:
                raise ValueError(f"{site_id}: {name} is required")
            values = zeros
        array = np.asarray(values, dtype=np.float64)
        if array.shape != (n,):
            raise ValueError(f"{site_id}: {name} must have shape ({n},)")
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            raise ValueError(f"{site_id}: {name} must be finite and nonnegative")
        arrays.append(array)
    imports, exports, battery_exports, pv_origin, grid_origin = arrays
    if np.any((imports > 0) & (exports > 0)):
        raise ValueError(f"{site_id}: simultaneous metered import and export")
    if np.any(battery_exports > exports):
        raise ValueError(f"{site_id}: battery export must not exceed metered export")
    # App computes each origin as battery export times its own clipped
    # fraction, so each part is at most battery export but their sum may
    # exceed it by roundoff; _export_sources absorbs that. Halves keep the
    # sum finite near the float64 maximum.
    if (
        np.any(pv_origin > battery_exports)
        or np.any(grid_origin > battery_exports)
        or not np.all(pv_origin / 2 + grid_origin / 2 <= battery_exports / 2 * (1 + 1e-9) + 0.5e-9)
    ):
        raise ValueError(f"{site_id}: battery export origins must not exceed battery export")
    return imports, exports, battery_exports, pv_origin, grid_origin


def _export_sources(
    total: NDArray[np.float64], battery: NDArray[np.float64], pv: NDArray[np.float64], grid: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Direct PV, PV-origin, grid-origin and unattributed parts of ``total``.

    Grid origin is kept as given; PV origin is capped at what remains, and the
    unattributed part is the remainder, so roundoff never creates energy.
    """
    tracked_pv = np.minimum(pv, np.maximum(battery - grid, 0.0))
    unattributed = np.maximum(battery - grid - tracked_pv, 0.0)
    return np.stack((np.maximum(total - battery, 0.0), tracked_pv, grid, unattributed), axis=-1)


def _sum_in_id_order(values: NDArray[np.float64]) -> NDArray[np.float64]:
    # Rows have already been put in canonical id order. Do not reduce a mapping
    # in its insertion order, or add separately reduced asset/participant sums.
    with np.errstate(over="raise", invalid="raise"):
        try:
            return np.sum(values, axis=0)
        except FloatingPointError as exc:
            raise ValueError("community energy total exceeds float64 range") from exc


def settle_meter_balances(
    participants: Mapping[str, MeterBalances],
    assets: Mapping[str, MeterBalances],
    *,
    index: pd.DatetimeIndex,
    allocation: Literal["fixed", "proportional"],
    coefficients: Mapping[str, float] | None = None,
    pool_participant_export: bool = True,
    pool_battery_export: bool = False,
) -> pd.DataFrame:
    """Allocate metered injections and return settlement schema ``"1.1"``.

    ``index`` labels consecutive 15-minute intervals (interval-start or
    interval-end labels are preserved). DST transitions are checked by elapsed
    time. Inputs must have one value per label, and at least one participant.
    Ids are unique across sites and match ``^[a-z0-9][a-z0-9_-]{0,63}$`` (ADR
    0006 K3).

    Fixed coefficients must name exactly the participants, be finite and
    nonnegative, and sum to 1 within absolute float64 tolerance 1e-12. They are
    renormalised over non-exporting participants, including zero-import sites.
    Proportional allocation takes no configured coefficients. A zero receiver
    denominator leaves all energy as community surplus, without allocation.
    Participant surplus is never redistributed. Exporters receive nothing even
    when their export is not pooled.

    Assets always pool their PV export. Participants pool PV export by default.
    Battery export is pooled only when both pooling switches are true.

    The frame has index levels ``interval``, ``site_type``, ``site_id``. Each
    interval contains all sites in sorted id order, followed by a community row
    (type ``community``, id ``""``). Site types are ``participant`` and ``asset``.
    Site columns (ADR 0006 K6) are zero on community rows. Community columns
    are zero on site rows.
    ``Coefficient`` is dimensionless; every other column is Wh. Version and
    units live in ``DataFrame.attrs``. All numerical work uses NumPy float64;
    pandas only packages the output.

    Roundoff can put total use a few ulps above injection. Community surplus
    is clamped to zero in that case; no energy is redistributed or rounded.
    Closure therefore holds to floating-point precision, as ADR 0006 K6
    specifies for the settlement ledger.
    """
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans or len(index) == 0:
        raise ValueError("index must be a nonempty DatetimeIndex without NaT")
    if not np.all(index[1:] - index[:-1] == pd.Timedelta(minutes=15)):
        raise ValueError("settlement requires consecutive 15-minute intervals")
    if not participants:
        raise ValueError("settlement requires at least one participant")
    if any(
        not isinstance(key, str) or re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", key) is None
        for key in (*participants, *assets)
    ):
        raise ValueError("site ids must match ^[a-z0-9][a-z0-9_-]{0,63}$")
    if set(participants) & set(assets):
        raise ValueError("participant and asset ids must be unique")
    if allocation not in ("fixed", "proportional"):
        raise ValueError("allocation must be 'fixed' or 'proportional'")
    if not isinstance(pool_participant_export, bool):
        raise ValueError("pool_participant_export must be a bool")
    if not isinstance(pool_battery_export, bool):
        raise ValueError("pool_battery_export must be a bool")
    if pool_battery_export and not pool_participant_export:
        raise ValueError("pool_battery_export requires pool_participant_export = true")

    site_ids = sorted((*participants, *assets))
    participant_ids = sorted(participants)
    participant_positions = np.array([site_ids.index(key) for key in participant_ids])
    n = len(index)
    meters = [_meter_arrays(participants[key] if key in participants else assets[key], n, key) for key in site_ids]
    imports, exports, battery_exports, pv_origin, grid_origin = (
        np.stack(columns) for columns in zip(*meters, strict=True)
    )
    is_participant = np.array([key in participants for key in site_ids])
    if np.any(battery_exports[~is_participant]):
        raise ValueError("PV-only assets refuse battery export")
    pv_exports = exports - battery_exports
    unpooled_pv = is_participant[:, None] & (not pool_participant_export)
    pooled = np.where(unpooled_pv, 0.0, exports if pool_battery_export else pv_exports)
    own_pv = np.where(unpooled_pv, pv_exports, 0.0)
    own_battery = np.zeros_like(battery_exports) if pool_battery_export else battery_exports
    own_export = own_pv + own_battery if np.any(own_battery) else own_pv
    energy = _sum_in_id_order(pooled)
    consumption = imports[participant_positions]
    receivers = exports[participant_positions] <= _RESIDUE_WH

    if allocation == "fixed":
        if coefficients is None or set(coefficients) != set(participants):
            raise ValueError("fixed coefficients must name exactly the participants")
        base = np.array([coefficients[key] for key in participant_ids], dtype=np.float64)
        if (
            not np.all(np.isfinite(base))
            or np.any(base < 0)
            or not np.isclose(_sum_in_id_order(base), 1.0, rtol=0, atol=1e-12)
        ):
            raise ValueError("fixed coefficients must be finite, nonnegative and sum to 1 (atol=1e-12)")
        weights = np.where(receivers, base[:, None], 0.0)
    else:
        if coefficients is not None:
            raise ValueError("proportional allocation does not take fixed coefficients")
        weights = np.where(receivers & (consumption > _RESIDUE_WH), consumption, 0.0)
    denominator = _sum_in_id_order(weights)
    effective = np.divide(weights, denominator, out=np.zeros_like(weights), where=denominator > 0)
    allocated = effective * energy
    used = np.minimum(allocated, consumption)
    used_total = _sum_in_id_order(used)
    surplus = np.maximum(energy - used_total, 0.0)
    injection_fraction = np.divide(pooled, energy, out=np.zeros_like(pooled), where=energy > 0)

    # Build one interval-major block. The numeric columns are all float64,
    # including zeros in fields that do not apply to a particular row type.
    values = np.zeros((n, len(site_ids) + 1, len(SETTLEMENT_COLUMNS)), dtype=np.float64)
    sites = values[:, :-1, :]
    sites[:, :, 0] = imports.T
    sites[:, :, 1] = exports.T
    sites[:, :, 2] = pooled.T
    sites[:, participant_positions, 3] = effective.T
    sites[:, participant_positions, 4] = allocated.T
    sites[:, participant_positions, 5] = used.T
    sites[:, participant_positions, 6] = (allocated - used).T
    sites[:, :, 7] = imports.T
    sites[:, participant_positions, 7] = (consumption - used).T
    sites[:, :, 8] = own_export.T
    sites[:, :, 9] = (injection_fraction * used_total).T
    sites[:, :, 10] = (injection_fraction * surplus).T
    values[:, -1, 11:14] = np.stack((energy, used_total, surplus), axis=1)
    sites[:, :, 14] = own_pv.T
    sites[:, :, 15] = own_battery.T
    sources = _COLUMN["Pooled_PV"], _COLUMN["Attributed_Shared_Used_PV"], _COLUMN["Attributed_Surplus_PV"]
    if pool_battery_export:
        sites[:, :, sources[0] : sources[0] + 4] = _export_sources(
            pooled.T, battery_exports.T, pv_origin.T, grid_origin.T
        )
        shares = [
            np.divide(part, pooled, out=np.zeros_like(pooled), where=pooled > 0).T
            for part in (battery_exports, pv_origin, grid_origin)
        ]
        for total_name, start in (("Attributed_Shared_Used", sources[1]), ("Attributed_Surplus", sources[2])):
            total = sites[:, :, _COLUMN[total_name]]
            sites[:, :, start : start + 4] = _export_sources(total, *(total * share for share in shares))
    else:
        own = _COLUMN["Own_Battery_PV_Origin"]
        sites[:, :, own : own + 3] = _export_sources(own_battery.T, own_battery.T, pv_origin.T, grid_origin.T)[..., 1:]
        for start, total_name in zip(
            sources, ("Pooled_Injection", "Attributed_Shared_Used", "Attributed_Surplus"), strict=True
        ):
            sites[:, :, start] = sites[:, :, _COLUMN[total_name]]

    types = ["participant" if key in participants else "asset" for key in site_ids] + ["community"]
    frame_index = _settlement_index(index, types, [*site_ids, ""])
    frame = pd.DataFrame(values.reshape(-1, len(SETTLEMENT_COLUMNS)), index=frame_index, columns=SETTLEMENT_COLUMNS)
    frame.attrs.update(
        settlement_schema_version=SETTLEMENT_SCHEMA_VERSION,
        energy_unit="Wh",
        interval_minutes=15,
        allocation=allocation,
        pool_participant_export=pool_participant_export,
        pool_battery_export=pool_battery_export,
    )
    return frame


def _settlement_index(index: pd.DatetimeIndex, types: list[str], ids: list[str]) -> pd.MultiIndex:
    """The interval-major index ``MultiIndex.from_arrays`` builds, from codes.

    ``from_arrays`` would factorize one string per row and level. Its levels
    are the sorted distinct values, so they are built here directly and each
    row's codes are the positions of its values in them. ``index`` is
    strictly increasing, so its own positions are its codes.
    """
    rows = len(ids)
    type_level, type_codes = np.unique(np.asarray(types, dtype=object), return_inverse=True)
    id_level, id_codes = np.unique(np.asarray(ids, dtype=object), return_inverse=True)
    # from_arrays drops the frequency of the interval level; the stubs type
    # neither freq=None nor array levels and codes.
    levels: list[Any] = [
        # A copy, as from_arrays makes: the ledger must not share the caller's buffer.
        pd.DatetimeIndex(index, freq=cast(Any, None), copy=True),
        pd.Index(type_level.tolist()),
        pd.Index(id_level.tolist()),
    ]
    codes: list[Any] = [
        np.repeat(np.arange(len(index)), rows),
        np.tile(type_codes, len(index)),
        np.tile(id_codes, len(index)),
    ]
    return pd.MultiIndex(levels=levels, codes=codes, names=["interval", "site_type", "site_id"], verify_integrity=False)

"""The within-day dispatch step, written once for both execution backends.

The step is greedy self-consumption, gated by per-step instructions (ADR
0002): may the battery discharge, how much it keeps, and whether it charges
from the grid toward a target. No instructions is the greedy step exactly.

Everything here is scalar code over floats and one output matrix: no dicts, no
closures, no dataclasses. That is what lets :mod:`breos._numba_dispatch_kernels`
compile these same functions when the optional Numba backend is selected,
while the Python backend calls them as they stand. There is no second copy to
keep in step, so the backends cannot drift apart.

Operation order and branch structure are part of the contract: the target is a
bit-identical result on both backends, and the compiled side is built with
``fastmath=False`` so LLVM keeps the order written here.

This module must not import Numba. ``import breos`` reaches it through
:mod:`breos.battery`, and the Numba dependency is optional.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any, Dict, NamedTuple, Optional, Sequence, Tuple, cast

import numpy as np

from breos.constants import DEFAULT_THERMAL_RESISTANCE_K_PER_W, LFP_CAP_DERATE_PER_C_COLD, LFP_CAP_DERATE_PER_C_MODERATE
from breos.dispatch_instructions import DispatchInstructions

if TYPE_CHECKING:
    from breos.battery import BatteryConfig
    from breos.vehicle import AwayChargingConfig, VehicleConfig, VehicleSchedule

# PVWatts part-load curve. The inverter cores live here, beside the day loop,
# because Numba's cache is keyed on this file: an edit to them or to these
# constants must invalidate the compiled kernel.
PVWATTS_REFERENCE_EFFICIENCY = 0.9637
PVWATTS_CURVE_QUADRATIC = -0.0162
PVWATTS_CURVE_LINEAR = 0.9858
PVWATTS_CURVE_CONSTANT = -0.0059

# How close to the site export limit counts as at the limit. Offering a store
# a rounding residue of room would cost it the converter's start-up loss.
SITE_LIMIT_TOLERANCE_W = 1e-6

# Empty schedules use the resolved schedule's readonly array types too, so
# a vehicle without one of them does not introduce another Numba signature.
_EMPTY_EXPORT_FLOORS = np.empty(0, dtype=np.float64)
_EMPTY_EXPORT_FLOORS.setflags(write=False)
_EMPTY_VEHICLE_MASK: np.ndarray = np.empty(0, dtype=np.bool_)
_EMPTY_VEHICLE_COUNTDOWN: np.ndarray = np.empty(0, dtype=np.int64)
_EMPTY_VEHICLE_MASK.setflags(write=False)
_EMPTY_VEHICLE_COUNTDOWN.setflags(write=False)
_EMPTY_VEHICLE_FLOAT: np.ndarray = np.empty(0)
_EMPTY_VEHICLE_FLOAT.setflags(write=False)


def _curve_efficiency(curve_eff: np.ndarray, curve_row: float, point: int) -> float:
    """Efficiency at one output point, interpolated between the voltage rows at ``curve_row``.

    ``curve_row`` is a position among the rows: 1.5 lies halfway between the
    second and third. Past either end it holds the end row.
    """
    last = curve_eff.shape[0] - 1
    if curve_row <= 0.0:
        return curve_eff[0, point]
    if curve_row >= last:
        return curve_eff[last, point]
    lower = int(math.floor(curve_row))
    fraction = curve_row - lower
    return curve_eff[lower, point] + fraction * (curve_eff[lower + 1, point] - curve_eff[lower, point])


def _product_residual(x: float, y: float, z: float) -> float:
    """Compute x*y - z near cancellation, with the product's rounding error restored.

    The caller scales x and z by the same power of two. Splitting the
    unit-sized factors (Dekker's product) works on Python and Numba.
    """
    split = 134217729.0  # 2**27 + 1 for binary64
    cx, cy = split * x, split * y
    x_hi, y_hi = cx - (cx - x), cy - (cy - y)
    x_lo, y_lo = x - x_hi, y - y_hi
    product = x * y
    error = ((x_hi * y_hi - product) + x_hi * y_lo + x_lo * y_hi) + x_lo * y_lo
    return (product - z) + error


def _on_glibc() -> bool:
    try:
        return (os.confstr("CS_GNU_LIBC_VERSION") or "").startswith("glibc")
    except (AttributeError, OSError, ValueError):
        return False


# Whether _square's argument holds for this machine's pow. Other C libraries do not state an error bound.
_POW_IS_GLIBCS = _on_glibc()


def _square(x: float, pow_two: float) -> float:
    """``math.pow(x, pow_two)`` for a ``pow_two`` of 2.0, on glibc mostly without the library call.

    ``x * x`` is the exact square, rounded. glibc states 0.54 units in the
    last place as the worst error of its ``pow``, so it can give another float
    only when the product's own rounding error is over 0.46 units. The library
    is called from 1/2.2 units on, one square in eleven; measured, the two
    differ from 0.49 on. The product's error comes from Dekker's splitting,
    which is exact in the range below.
    """
    # A NumPy scalar would calculate in its own precision, and warn; pow takes a double.
    x = float(x)
    square = x * x
    if not _POW_IS_GLIBCS or not 1e-200 < square < 1e200:
        return math.pow(x, pow_two)
    split = 134217729.0 * x  # 2**27 + 1 for binary64
    high = split - (split - x)
    low = x - high
    error = ((high * high - square) + 2.0 * high * low) + low * low
    # Differs from the square exactly when 1.1 times the error passes half a unit.
    if square + 1.1 * error != square:
        return math.pow(x, pow_two)
    return square


def _curve_ac(
    dc: float, inverter_ac_power: float, curve_ac: np.ndarray, curve_eff: np.ndarray, curve_row: float
) -> float:
    """AC output for DC input ``dc`` at or below the nameplate input, on the efficiency curve.

    The curve gives efficiency against AC output at its points, linear
    between them. Within a segment ``ac = (eta_j - s * a_j) * dc / (1 - s * dc)``
    solves ``ac = eta(ac) * dc`` exactly. Below the first point the inverter
    loses that point's loss in watts, its self-consumption; above the last
    point it keeps that point's efficiency.
    """
    last = curve_ac.shape[0] - 1
    a_lo = curve_ac[0] * inverter_ac_power
    eta_lo = _curve_efficiency(curve_eff, curve_row, 0)
    d_lo = a_lo / eta_lo
    if dc <= d_lo:
        return max(0.0, dc - (d_lo - a_lo))
    for j in range(last):
        a_hi = curve_ac[j + 1] * inverter_ac_power
        eta_hi = _curve_efficiency(curve_eff, curve_row, j + 1)
        d_hi = a_hi / eta_hi
        if dc < d_hi:
            # Scaling distinct curve fractions can round both endpoints to the same AC output.
            if a_hi == a_lo:
                return a_lo
            slope = (eta_hi - eta_lo) / (a_hi - a_lo)
            denominator = 1.0 - slope * dc
            if abs(denominator) < 1e-7:
                # Near parallel lines AC = efficiency(AC)*DC and AC intersect
                # at a poorly conditioned quotient. Interpolate by the signed
                # distances from the two endpoints of the efficiency segment.
                scaled_dc, exponent = math.frexp(dc)
                left = _product_residual(scaled_dc, eta_lo, math.ldexp(a_lo, -exponent))
                right = -_product_residual(scaled_dc, eta_hi, math.ldexp(a_hi, -exponent))
                if left <= 0.0:
                    return a_lo
                if right <= 0.0:
                    return a_hi
                return a_lo + (a_hi - a_lo) * (left / (left + right))
            return (eta_lo - slope * a_lo) * dc / denominator
        a_lo, eta_lo, d_lo = a_hi, eta_hi, d_hi
    return eta_lo * dc


def _curve_dc(
    ac: float, inverter_ac_power: float, curve_ac: np.ndarray, curve_eff: np.ndarray, curve_row: float
) -> float:
    """The least DC input :func:`_curve_ac` needs for AC output ``ac``."""
    last = curve_ac.shape[0] - 1
    a_lo = curve_ac[0] * inverter_ac_power
    eta_lo = _curve_efficiency(curve_eff, curve_row, 0)
    if ac <= a_lo:
        return ac + (a_lo / eta_lo - a_lo)
    for j in range(last):
        a_hi = curve_ac[j + 1] * inverter_ac_power
        eta_hi = _curve_efficiency(curve_eff, curve_row, j + 1)
        if ac < a_hi:
            return ac / (eta_lo + (eta_hi - eta_lo) * (ac - a_lo) / (a_hi - a_lo))
        if ac == a_lo == a_hi:
            return ac / eta_lo
        a_lo, eta_lo = a_hi, eta_hi
    return ac / eta_lo


def _cable_gross(net: float, cable_k: float) -> float:
    """AC leaving the inverter that delivers ``net`` past a cable losing ``cable_k * ac**2``; inf if none can."""
    discriminant = 1.0 - 4.0 * cable_k * net
    if discriminant < 0.0:
        return math.inf
    return 2.0 * net / (1.0 + math.sqrt(discriminant))


def _dc_ac(
    pv_dc_power: float,
    inverter_ac_power: float,
    inverter_efficiency: float,
    ac_output_scale: float,
    pow_two: float,
    curve_ac: Optional[np.ndarray],
    curve_eff: Optional[np.ndarray],
    curve_row: float,
    cable_k: float,
    ac_limit: float = math.inf,
) -> tuple[float, float, float]:
    """Scalar core of :func:`calculate_dc_ac_power`: ``(ac, conversion_loss, clipping_dc)``.

    Written without dataclasses or ``float()`` coercion so the Numba backend
    compiles this same function.

    A ``curve_ac`` of None selects the PVWatts part-load curve. Numba then
    passes nothing for the two curve arguments, which as arrays are sixteen
    words copied to the stack in every call, and compiles no curve code.
    Otherwise
    ``curve_ac`` holds output points as fractions of the AC nameplate and
    ``curve_eff`` one row of efficiencies per DC voltage, read at row position
    ``curve_row`` (:func:`_curve_efficiency`). ``cable_k`` is the AC cable's
    loss over the square of the AC output, per Wh: the cable takes
    ``cable_k * ac**2`` before ``ac_output_scale``. The conversion loss
    includes it. With no curve and no cable the arithmetic is the PVWatts
    path's, operation for operation.

    ``ac_limit`` caps the inverter's AC output below its nameplate, as
    temperature derating does. The efficiency curve and the part-load ratio
    stay on the nameplate ``inverter_ac_power``: a derated inverter converts
    a given DC input as it would without derating, and only the DC above what
    the cap needs is clipped. At or above the nameplate it changes nothing.

    ``pow_two`` carries the literal 2.0 in from a Python caller. CPython
    evaluates ``zeta ** 2`` as a libm ``pow`` call, and for some inputs
    glibc's ``pow`` differs by one ULP from the correctly rounded square.
    With a constant exponent LLVM rewrites the call to ``zeta * zeta`` and
    picks up that one ULP; keeping the exponent opaque until run time
    forces the same libm call on both backends. This is load-bearing for bit
    identity, not a stylistic choice.
    """
    pv_dc_power = max(0.0, pv_dc_power)
    inverter_ac_power = max(0.0, inverter_ac_power)
    inverter_efficiency = min(1.0, max(0.0, inverter_efficiency))
    ac_output_scale = min(1.0, max(0.0, ac_output_scale))
    ac_limit = min(inverter_ac_power, max(0.0, ac_limit))

    if inverter_efficiency <= 0.0 or inverter_ac_power <= 0.0 or ac_limit <= 0.0:
        return 0.0, 0.0, pv_dc_power
    if pv_dc_power <= 0.0:
        return 0.0, 0.0, 0.0

    # A lower-level BatteryConfig may intentionally omit the inverter
    # nameplate. With no rated power there is no part-load ratio to evaluate,
    # so retain the historical unbounded flat-efficiency behavior. App always
    # supplies its sized finite AC rating.
    if not math.isfinite(inverter_ac_power):
        if cable_k > 0.0:
            # Net AC is gross - k*gross**2. Beyond gross = 1/(2*k)
            # more DC would heat the cable and deliver less power.
            gross_limit = min(ac_limit, 0.5 / cable_k)
            used = min(pv_dc_power, gross_limit / inverter_efficiency)
            gross = min(used * inverter_efficiency, gross_limit)
            ac_power = (gross - cable_k * gross * gross) * ac_output_scale
            return ac_power, used - ac_power, pv_dc_power - used
        ac_power = pv_dc_power * inverter_efficiency * ac_output_scale
        return ac_power, pv_dc_power - ac_power, 0.0

    if curve_ac is not None and curve_eff is not None:
        pdc0 = _curve_dc(ac_limit, inverter_ac_power, curve_ac, curve_eff, curve_row)
        dc_used = min(pv_dc_power, pdc0)
        ac_power = max(
            0.0, min(dc_used, ac_limit, _curve_ac(dc_used, inverter_ac_power, curve_ac, curve_eff, curve_row))
        )
        if cable_k > 0.0:
            ac_power = max(0.0, ac_power - cable_k * ac_power * ac_power)
        ac_power *= ac_output_scale
        return ac_power, max(0.0, dc_used - ac_power), max(0.0, pv_dc_power - dc_used)

    # PVWatts defines pdc0 as the DC input at which the inverter reaches its
    # AC nameplate (pac0 = eta_inv_nom * pdc0). BREOS exposes the AC rating,
    # so derive the matching pdc0 here. This is the single conversion path
    # used by both the public solar helper and the App dispatch engine.
    pdc0 = inverter_ac_power / inverter_efficiency
    dc_limit = pdc0
    if ac_limit < inverter_ac_power:
        dc_limit = _dc_for_ac(
            ac_limit, inverter_ac_power, inverter_efficiency, 1.0, curve_ac, curve_eff, curve_row, 0.0
        )
    dc_used = min(pv_dc_power, dc_limit)
    zeta = dc_used / pdc0
    ac_power = max(
        0.0,
        min(
            dc_used,
            ac_limit,
            (inverter_efficiency / PVWATTS_REFERENCE_EFFICIENCY)
            * pdc0
            * (PVWATTS_CURVE_QUADRATIC * _square(zeta, pow_two) + PVWATTS_CURVE_LINEAR * zeta + PVWATTS_CURVE_CONSTANT),
        ),
    )
    if cable_k > 0.0:
        ac_power = max(0.0, ac_power - cable_k * ac_power * ac_power)
    ac_power *= ac_output_scale
    clipping_loss_dc = max(0.0, pv_dc_power - dc_used)
    conversion_loss = max(0.0, dc_used - ac_power)
    return ac_power, conversion_loss, clipping_loss_dc


def _derated_cap(cap: float, derate: float) -> float:
    """``cap`` scaled by the step's derate; a derate of 0 is 0 even for an unbounded ``cap``, never ``inf * 0``."""
    if derate == 0.0:
        return 0.0
    return cap * derate


def _dc_ac_steps(
    pv_dc_power: np.ndarray,
    inverter_ac_power: float,
    inverter_efficiency: float,
    ac_output_scale: float,
    pow_two: float,
    curve_ac: Optional[np.ndarray],
    curve_eff: Optional[np.ndarray],
    curve_rows: np.ndarray,
    cable_k: float,
    ac_derate: np.ndarray,
    ac_power: np.ndarray,
    conversion_loss: np.ndarray,
    clipping_loss_dc: np.ndarray,
) -> None:
    """:func:`_dc_ac` at every step, into the three output arrays; compiled as-is by the Numba backend.

    ``pow_two`` is a parameter here too, so the compiled loop cannot fold it
    into a constant after inlining :func:`_dc_ac`.
    """
    for i in range(ac_power.shape[0]):
        ac_power[i], conversion_loss[i], clipping_loss_dc[i] = _dc_ac(
            pv_dc_power[i],
            inverter_ac_power,
            inverter_efficiency,
            ac_output_scale,
            pow_two,
            curve_ac,
            curve_eff,
            curve_rows[i],
            cable_k,
            _derated_cap(inverter_ac_power, ac_derate[i]),
        )


def _dc_for_ac(
    ac_power_w: float,
    inverter_ac_power: float,
    inverter_efficiency: float,
    ac_output_scale: float,
    curve_ac: Optional[np.ndarray],
    curve_eff: Optional[np.ndarray],
    curve_row: float,
    cable_k: float,
    ac_limit: float = math.inf,
) -> float:
    """Scalar core of :func:`dc_power_for_ac_output`, compiled as-is by the Numba backend.

    Takes the curve, cable and ``ac_limit`` of :func:`_dc_ac` and stays its inverse.
    """
    ac_output_scale = min(1.0, max(0.0, ac_output_scale))
    if ac_output_scale <= 0.0:
        return 0.0
    ac_power_w = ac_power_w / ac_output_scale
    if cable_k > 0.0:
        ac_power_w = _cable_gross(max(0.0, ac_power_w), cable_k)
    inverter_ac_power = max(0.0, inverter_ac_power)
    ac_limit = min(inverter_ac_power, max(0.0, ac_limit))
    ac_target = max(0.0, min(ac_power_w, ac_limit))
    inverter_efficiency = min(1.0, max(0.0, inverter_efficiency))
    if ac_target <= 0.0 or inverter_ac_power <= 0.0 or inverter_efficiency <= 0.0:
        return 0.0
    if not math.isfinite(inverter_ac_power):
        if cable_k > 0.0:
            ac_target = min(ac_target, 0.5 / cable_k)
        return ac_target / inverter_efficiency

    if curve_ac is not None and curve_eff is not None:
        upper = _curve_dc(ac_limit, inverter_ac_power, curve_ac, curve_eff, curve_row)
        if ac_target >= ac_limit:
            return upper
        return min(upper, max(ac_target, _curve_dc(ac_target, inverter_ac_power, curve_ac, curve_eff, curve_row)))

    upper = inverter_ac_power / inverter_efficiency
    if ac_target >= inverter_ac_power:
        return upper

    # Rearrange the PVWatts polynomial in zeta = pdc / pdc0 and take
    # the root on its monotonic operating interval (0 < zeta < 1).
    normalized_ac = ac_target * PVWATTS_REFERENCE_EFFICIENCY / inverter_ac_power
    a = -PVWATTS_CURVE_QUADRATIC
    b = -PVWATTS_CURVE_LINEAR
    c = normalized_ac - PVWATTS_CURVE_CONSTANT
    discriminant = max(0.0, b * b - 4.0 * a * c)
    zeta = (-b - math.sqrt(discriminant)) / (2.0 * a)
    # At unusually high nominal efficiencies the empirical PVWatts curve can
    # exceed 100% conversion efficiency around its peak. The forward helper
    # caps AC output at DC input to preserve energy conservation, so its
    # inverse must also request at least the target amount of DC.
    return min(upper, max(ac_target, zeta * upper))


# Version of the ledger: the per-step columns below and the App's PV loss
# waterfall built from them. Bump it with any change a consumer could see.
# App, Monte Carlo and SimulationSummary all report it.
# The changelog says what each version changed.
LEDGER_SCHEMA_VERSION = "3.2"

# Per-step state columns, by results-frame name, in their row order inside the
# shared buffer matrix. Stored-energy columns are Wh, SOC is a fraction,
# stationary SOH is percent, and T_cell is Celsius. Power is average W.
_STATE_COLUMNS: Tuple[str, ...] = (
    "PV_DC",
    "PV_Production",
    "Houseload",
    "PV_Delta",
    "Import_From_Grid",
    "Battery_Energy",
    "Battery_SOC_Normalized",
    "Battery_SOC_Absolute",
    "Battery_SOH",
    "T_cell",
    "Battery_Charge_Loss",
    "Battery_Discharge_Loss",
    "Battery_Energy_Beginning",
    "Battery_PV_Origin_Energy_Beginning",
    "Battery_PV_Origin_Energy_End",
    "Battery_Grid_Origin_Energy_Beginning",
    "Battery_Grid_Origin_Energy_End",
)

# Explicit per-step energy flows and losses. Every entry is accumulated in Wh
# during the loop and divided by the step length on write, so the frame
# reports average W. Their rows follow the state rows.
_LEDGER_COLUMNS: Tuple[str, ...] = (
    "PV_DC_To_Battery",
    "PV_DC_To_Inverter",
    "PV_DC_Curtailed",
    "PV_AC_To_Load",
    "PV_AC_Export",
    "Battery_Charge_Input",
    "Battery_Charge_Stored",
    # Grid charging (ADR 0002 A6): AC imported for the battery, the DC it
    # becomes after the hybrid inverter's AC-to-DC conversion, and that
    # conversion's loss. The DC is part of Battery_Charge_Input.
    "Grid_AC_To_Battery",
    "Grid_DC_To_Battery",
    "Grid_Charge_Conversion_Loss",
    # AC coupling (ADR 0004 C8): PV inverter AC into the battery inverter and
    # that inverter's charging loss on it. Their difference is part of
    # Battery_Charge_Input. Zero when PV reaches the battery as DC.
    "PV_AC_To_Battery",
    "PV_Charge_Conversion_Loss",
    "Battery_Discharge_DC",
    "Battery_AC_To_Load",
    "PV_Direct_Inverter_Loss",
    "Battery_Inverter_Loss",
    "Inverter_Loss",
    # What the inverter draws from the grid while it converts nothing: no PV
    # DC, no battery charge or discharge. Part of Import_From_Grid.
    "Inverter_Night_Consumption",
    "Standby_Loss",
    "Capacity_Window_Loss",
    "Battery_Replacement_Energy_Removed",
    "Battery_Replacement_Energy_Added",
    "Battery_Energy_Delta",
    # Stored energy by origin (ADR 0002 A8): PV, grid, and an unattributed
    # remainder that holds a fresh or replacement pack's initial energy. Each
    # flow into or out of the store is split here for PV and grid; the
    # unattributed share of a flow is its total minus those two. Every origin
    # then reconciles step by step from the ledger alone.
    "PV_Origin_Battery_Charge_Stored",
    "PV_Origin_Battery_Discharge_DC",
    "PV_Origin_Battery_AC_To_Load",
    "PV_Origin_Standby_Loss",
    "PV_Origin_Capacity_Window_Loss",
    "PV_Origin_Replacement_Energy_Removed",
    "Grid_Origin_Battery_Charge_Stored",
    "Grid_Origin_Battery_Discharge_DC",
    "Grid_Origin_Battery_AC_To_Load",
    "Grid_Origin_Standby_Loss",
    "Grid_Origin_Capacity_Window_Loss",
    "Grid_Origin_Replacement_Energy_Removed",
)

# Every row of the buffer matrix, by the one name it has everywhere: the
# day loop writes it, the buffers expose it and the results frame reports it
# under this name. The day loop addresses rows by the indices below, so the
# order is its contract.
_VEHICLE_STATE_COLUMNS: Tuple[str, ...] = (
    "Vehicle_Plugged",
    "Vehicle_Energy",
    "Vehicle_Energy_Onboard",
    "Vehicle_SOC_Absolute",
    "Vehicle_SOH",
    "Vehicle_PV_Origin_Energy_End",
    "Vehicle_Grid_Origin_Energy_End",
    # Away-charged energy, a part of the grid origin (ADR 0010 G4).
    "Vehicle_Away_Origin_Energy_End",
)
_VEHICLE_LEDGER_COLUMNS: Tuple[str, ...] = (
    "PV_AC_To_Vehicle",
    "Grid_AC_To_Vehicle",
    "Vehicle_Charge_Conversion_Loss",
    "Vehicle_Charge_Input",
    "Vehicle_Charge_Loss",
    "Vehicle_Discharge_DC",
    "Vehicle_Discharge_Loss",
    "Vehicle_Charger_Loss",
    "Vehicle_AC_To_Load",
    "PV_Origin_Vehicle_AC_To_Load",
    "Grid_Origin_Vehicle_AC_To_Load",
    "Vehicle_Departure_Energy",
    "Vehicle_Arrival_Energy",
    "Vehicle_Departure_Shortfall",
    "Vehicle_Drive_Energy",
    "Vehicle_Drive_Unserved",
    "Vehicle_Away_Charge_Purchased",
    "Vehicle_Away_Charge_Loss",
    "PV_Origin_Vehicle_Drive_Energy",
    "Grid_Origin_Vehicle_Drive_Energy",
    "Vehicle_Capacity_Window_Loss",
    "Vehicle_Replacement_Energy_Removed",
    "Vehicle_Replacement_Energy_Added",
    "PV_Origin_Vehicle_Capacity_Window_Loss",
    "Grid_Origin_Vehicle_Capacity_Window_Loss",
    "PV_Origin_Vehicle_Replacement_Energy_Removed",
    "Grid_Origin_Vehicle_Replacement_Energy_Removed",
    "PV_Origin_Vehicle_Charge_Stored",
    "Grid_Origin_Vehicle_Charge_Stored",
    "PV_Origin_Vehicle_Discharge_DC",
    "Grid_Origin_Vehicle_Discharge_DC",
    # Export to the grid in "v2g" (ADR 0010 G4): charger AC through the meter
    # and its origin shares. The away origin is a part of the grid origin, in
    # these columns and in the away-origin removals after them.
    "Vehicle_AC_Export",
    "PV_Origin_Vehicle_AC_Export",
    "Grid_Origin_Vehicle_AC_Export",
    "Away_Origin_Vehicle_AC_Export",
    "Away_Origin_Vehicle_Discharge_DC",
    "Away_Origin_Vehicle_AC_To_Load",
    "Away_Origin_Vehicle_Drive_Energy",
    "Away_Origin_Vehicle_Capacity_Window_Loss",
    "Away_Origin_Vehicle_Replacement_Energy_Removed",
    "Battery_AC_Export",
    "PV_Origin_Battery_AC_Export",
    "Grid_Origin_Battery_AC_Export",
    "Netted_At_Meter",
    "Site_Load_Unserved",
    "Site_PV_DC_Curtailed",
    "Site_Baseline_Grid_Import",
)

_STATE_COLUMNS += _VEHICLE_STATE_COLUMNS
_LEDGER_COLUMNS += _VEHICLE_LEDGER_COLUMNS
_ROW_COLUMNS: Tuple[str, ...] = _STATE_COLUMNS + _LEDGER_COLUMNS
_ROW: Dict[str, int] = {name: row for row, name in enumerate(_ROW_COLUMNS)}
_N_ROWS: int = len(_ROW_COLUMNS)

# Row indices as plain module constants, which Numba freezes at compile time.
R_PV_DC = _ROW["PV_DC"]
R_PV_PRODUCTION = _ROW["PV_Production"]
R_LOAD = _ROW["Houseload"]
R_PV_DELTA = _ROW["PV_Delta"]
R_GRID_IMPORT = _ROW["Import_From_Grid"]
R_BATTERY_ENERGY = _ROW["Battery_Energy"]
R_SOC_NORMALIZED = _ROW["Battery_SOC_Normalized"]
R_SOC_ABSOLUTE = _ROW["Battery_SOC_Absolute"]
R_SOH = _ROW["Battery_SOH"]
R_T_CELL = _ROW["T_cell"]
R_CHARGE_LOSS = _ROW["Battery_Charge_Loss"]
R_DISCHARGE_LOSS = _ROW["Battery_Discharge_Loss"]
R_BATTERY_ENERGY_BEGIN = _ROW["Battery_Energy_Beginning"]
R_PV_ORIGIN_BEGIN = _ROW["Battery_PV_Origin_Energy_Beginning"]
R_PV_ORIGIN_END = _ROW["Battery_PV_Origin_Energy_End"]
R_GRID_ORIGIN_BEGIN = _ROW["Battery_Grid_Origin_Energy_Beginning"]
R_GRID_ORIGIN_END = _ROW["Battery_Grid_Origin_Energy_End"]

L_PV_DC_TO_BATTERY = _ROW["PV_DC_To_Battery"]
L_PV_DC_TO_INVERTER = _ROW["PV_DC_To_Inverter"]
L_PV_DC_CURTAILED = _ROW["PV_DC_Curtailed"]
L_PV_AC_TO_LOAD = _ROW["PV_AC_To_Load"]
L_PV_AC_EXPORT = _ROW["PV_AC_Export"]
L_BATTERY_CHARGE_INPUT = _ROW["Battery_Charge_Input"]
L_BATTERY_CHARGE_STORED = _ROW["Battery_Charge_Stored"]
L_GRID_AC_TO_BATTERY = _ROW["Grid_AC_To_Battery"]
L_GRID_DC_TO_BATTERY = _ROW["Grid_DC_To_Battery"]
L_GRID_CHARGE_CONVERSION_LOSS = _ROW["Grid_Charge_Conversion_Loss"]
L_PV_AC_TO_BATTERY = _ROW["PV_AC_To_Battery"]
L_PV_CHARGE_CONVERSION_LOSS = _ROW["PV_Charge_Conversion_Loss"]
L_BATTERY_DISCHARGE_DC = _ROW["Battery_Discharge_DC"]
L_BATTERY_AC_TO_LOAD = _ROW["Battery_AC_To_Load"]
L_PV_DIRECT_INVERTER_LOSS = _ROW["PV_Direct_Inverter_Loss"]
L_BATTERY_INVERTER_LOSS = _ROW["Battery_Inverter_Loss"]
L_INVERTER_LOSS = _ROW["Inverter_Loss"]
L_INVERTER_NIGHT_CONSUMPTION = _ROW["Inverter_Night_Consumption"]
L_STANDBY_LOSS = _ROW["Standby_Loss"]
L_CAPACITY_WINDOW_LOSS = _ROW["Capacity_Window_Loss"]
L_REPLACEMENT_ENERGY_REMOVED = _ROW["Battery_Replacement_Energy_Removed"]
L_REPLACEMENT_ENERGY_ADDED = _ROW["Battery_Replacement_Energy_Added"]
L_BATTERY_ENERGY_DELTA = _ROW["Battery_Energy_Delta"]
L_PV_ORIGIN_CHARGE_STORED = _ROW["PV_Origin_Battery_Charge_Stored"]
L_PV_ORIGIN_DISCHARGE_DC = _ROW["PV_Origin_Battery_Discharge_DC"]
L_PV_ORIGIN_BATTERY_AC_TO_LOAD = _ROW["PV_Origin_Battery_AC_To_Load"]
L_PV_ORIGIN_STANDBY_LOSS = _ROW["PV_Origin_Standby_Loss"]
L_PV_ORIGIN_CAPACITY_WINDOW_LOSS = _ROW["PV_Origin_Capacity_Window_Loss"]
L_PV_ORIGIN_REPLACEMENT_REMOVED = _ROW["PV_Origin_Replacement_Energy_Removed"]
L_GRID_ORIGIN_CHARGE_STORED = _ROW["Grid_Origin_Battery_Charge_Stored"]
L_GRID_ORIGIN_DISCHARGE_DC = _ROW["Grid_Origin_Battery_Discharge_DC"]
L_GRID_ORIGIN_BATTERY_AC_TO_LOAD = _ROW["Grid_Origin_Battery_AC_To_Load"]
L_GRID_ORIGIN_STANDBY_LOSS = _ROW["Grid_Origin_Standby_Loss"]
L_GRID_ORIGIN_CAPACITY_WINDOW_LOSS = _ROW["Grid_Origin_Capacity_Window_Loss"]
L_GRID_ORIGIN_REPLACEMENT_REMOVED = _ROW["Grid_Origin_Replacement_Energy_Removed"]

# Vehicle states are Wh (SOC, SOH and plugged are fractions); flows are average W.
R_VEHICLE_PLUGGED = _ROW["Vehicle_Plugged"]
R_VEHICLE_ENERGY = _ROW["Vehicle_Energy"]
R_VEHICLE_ENERGY_ONBOARD = _ROW["Vehicle_Energy_Onboard"]
R_VEHICLE_SOC_ABSOLUTE = _ROW["Vehicle_SOC_Absolute"]
R_VEHICLE_SOH = _ROW["Vehicle_SOH"]
R_VEHICLE_PV_ORIGIN_ENERGY_END = _ROW["Vehicle_PV_Origin_Energy_End"]
R_VEHICLE_GRID_ORIGIN_ENERGY_END = _ROW["Vehicle_Grid_Origin_Energy_End"]
R_VEHICLE_AWAY_ORIGIN_ENERGY_END = _ROW["Vehicle_Away_Origin_Energy_End"]
L_PV_AC_TO_VEHICLE = _ROW["PV_AC_To_Vehicle"]
L_GRID_AC_TO_VEHICLE = _ROW["Grid_AC_To_Vehicle"]
L_VEHICLE_CHARGE_CONVERSION_LOSS = _ROW["Vehicle_Charge_Conversion_Loss"]
L_VEHICLE_CHARGE_INPUT = _ROW["Vehicle_Charge_Input"]
L_VEHICLE_CHARGE_LOSS = _ROW["Vehicle_Charge_Loss"]
L_VEHICLE_DISCHARGE_DC = _ROW["Vehicle_Discharge_DC"]
L_VEHICLE_DISCHARGE_LOSS = _ROW["Vehicle_Discharge_Loss"]
L_VEHICLE_CHARGER_LOSS = _ROW["Vehicle_Charger_Loss"]
L_VEHICLE_AC_TO_LOAD = _ROW["Vehicle_AC_To_Load"]
L_PV_ORIGIN_VEHICLE_AC_TO_LOAD = _ROW["PV_Origin_Vehicle_AC_To_Load"]
L_GRID_ORIGIN_VEHICLE_AC_TO_LOAD = _ROW["Grid_Origin_Vehicle_AC_To_Load"]
L_VEHICLE_DEPARTURE_ENERGY = _ROW["Vehicle_Departure_Energy"]
L_VEHICLE_ARRIVAL_ENERGY = _ROW["Vehicle_Arrival_Energy"]
L_VEHICLE_DEPARTURE_SHORTFALL = _ROW["Vehicle_Departure_Shortfall"]
L_VEHICLE_DRIVE_ENERGY = _ROW["Vehicle_Drive_Energy"]
L_VEHICLE_DRIVE_UNSERVED = _ROW["Vehicle_Drive_Unserved"]
L_VEHICLE_AWAY_CHARGE_PURCHASED = _ROW["Vehicle_Away_Charge_Purchased"]
L_VEHICLE_AWAY_CHARGE_LOSS = _ROW["Vehicle_Away_Charge_Loss"]
L_PV_ORIGIN_VEHICLE_DRIVE_ENERGY = _ROW["PV_Origin_Vehicle_Drive_Energy"]
L_GRID_ORIGIN_VEHICLE_DRIVE_ENERGY = _ROW["Grid_Origin_Vehicle_Drive_Energy"]
L_VEHICLE_CAPACITY_WINDOW_LOSS = _ROW["Vehicle_Capacity_Window_Loss"]
L_VEHICLE_REPLACEMENT_ENERGY_REMOVED = _ROW["Vehicle_Replacement_Energy_Removed"]
L_VEHICLE_REPLACEMENT_ENERGY_ADDED = _ROW["Vehicle_Replacement_Energy_Added"]
L_PV_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS = _ROW["PV_Origin_Vehicle_Capacity_Window_Loss"]
L_GRID_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS = _ROW["Grid_Origin_Vehicle_Capacity_Window_Loss"]
L_PV_ORIGIN_VEHICLE_REPLACEMENT_ENERGY_REMOVED = _ROW["PV_Origin_Vehicle_Replacement_Energy_Removed"]
L_GRID_ORIGIN_VEHICLE_REPLACEMENT_ENERGY_REMOVED = _ROW["Grid_Origin_Vehicle_Replacement_Energy_Removed"]
L_PV_ORIGIN_VEHICLE_CHARGE_STORED = _ROW["PV_Origin_Vehicle_Charge_Stored"]
L_GRID_ORIGIN_VEHICLE_CHARGE_STORED = _ROW["Grid_Origin_Vehicle_Charge_Stored"]
L_PV_ORIGIN_VEHICLE_DISCHARGE_DC = _ROW["PV_Origin_Vehicle_Discharge_DC"]
L_GRID_ORIGIN_VEHICLE_DISCHARGE_DC = _ROW["Grid_Origin_Vehicle_Discharge_DC"]
L_VEHICLE_AC_EXPORT = _ROW["Vehicle_AC_Export"]
L_PV_ORIGIN_VEHICLE_AC_EXPORT = _ROW["PV_Origin_Vehicle_AC_Export"]
L_GRID_ORIGIN_VEHICLE_AC_EXPORT = _ROW["Grid_Origin_Vehicle_AC_Export"]
L_AWAY_ORIGIN_VEHICLE_AC_EXPORT = _ROW["Away_Origin_Vehicle_AC_Export"]
L_BATTERY_AC_EXPORT = _ROW["Battery_AC_Export"]
L_PV_ORIGIN_BATTERY_AC_EXPORT = _ROW["PV_Origin_Battery_AC_Export"]
L_GRID_ORIGIN_BATTERY_AC_EXPORT = _ROW["Grid_Origin_Battery_AC_Export"]
L_NETTED_AT_METER = _ROW["Netted_At_Meter"]
L_SITE_LOAD_UNSERVED = _ROW["Site_Load_Unserved"]
L_SITE_PV_DC_CURTAILED = _ROW["Site_PV_DC_Curtailed"]
L_SITE_BASELINE_GRID_IMPORT = _ROW["Site_Baseline_Grid_Import"]
L_AWAY_ORIGIN_VEHICLE_DISCHARGE_DC = _ROW["Away_Origin_Vehicle_Discharge_DC"]
L_AWAY_ORIGIN_VEHICLE_AC_TO_LOAD = _ROW["Away_Origin_Vehicle_AC_To_Load"]
L_AWAY_ORIGIN_VEHICLE_DRIVE_ENERGY = _ROW["Away_Origin_Vehicle_Drive_Energy"]
L_AWAY_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS = _ROW["Away_Origin_Vehicle_Capacity_Window_Loss"]
L_AWAY_ORIGIN_VEHICLE_REPLACEMENT_ENERGY_REMOVED = _ROW["Away_Origin_Vehicle_Replacement_Energy_Removed"]


def lfp_capacity_factor(T_C: float) -> float:
    """
    Temperature-dependent usable capacity factor for LFP batteries.

    Returns a factor in [0.5, 1.0] relative to nominal capacity at 25°C.
    Uses a piecewise-linear model calibrated to typical LFP characterisation data:
      - ≥25°C: 1.0  (capacity doesn't increase meaningfully above reference)
      - 0–25°C: linear derating at LFP_CAP_DERATE_PER_C_MODERATE per °C
      - <0°C:   steeper derating at LFP_CAP_DERATE_PER_C_COLD per °C below 0

    Args:
        T_C: Battery temperature in °C

    Returns:
        Capacity factor (dimensionless, ≤ 1.0)
    """
    if T_C >= 25.0:
        return 1.0
    elif T_C >= 0.0:
        return 1.0 - LFP_CAP_DERATE_PER_C_MODERATE * (25.0 - T_C)
    else:
        base_at_zero = 1.0 - LFP_CAP_DERATE_PER_C_MODERATE * 25.0  # ~0.95
        return max(0.5, base_at_zero - LFP_CAP_DERATE_PER_C_COLD * abs(T_C))


def compute_cell_temperature(
    T_ambient_C: float,
    charge_power_w: float,
    discharge_power_w: float,
    charge_eff: float,
    discharge_eff: float,
    thermal_resistance_k_per_w: float = DEFAULT_THERMAL_RESISTANCE_K_PER_W,
) -> float:
    """
    Compute battery cell temperature using a quasi-steady-state lumped thermal model.

    Heat is generated by ohmic losses during charge and discharge. The cell
    temperature rises above ambient proportional to heat dissipation and
    thermal resistance of the enclosure.

    Valid for hourly (or longer) timesteps where the battery thermal mass
    reaches approximate equilibrium within each step.

    Args:
        T_ambient_C: Ambient temperature (C)
        charge_power_w: Power flowing into the battery this step (W, DC side)
        discharge_power_w: Power drawn from the battery this step (W, DC side)
        charge_eff: Charge efficiency (0-1)
        discharge_eff: Discharge efficiency (0-1)
        thermal_resistance_k_per_w: The pack's thermal resistance to ambient in K/W.
            The default describes a 5 kWh pack; ``BatteryConfig`` scales it
            inversely with the pack's capacity.

    Returns:
        Cell temperature (C)
    """
    # Heat from charging: fraction (1 - eta_charge) is lost as heat
    P_loss_charge = charge_power_w * (1.0 - charge_eff)
    # Heat from discharging: battery delivers more internally than reaches load
    P_loss_discharge = discharge_power_w * (1.0 - discharge_eff)

    P_loss_total = P_loss_charge + P_loss_discharge
    T_cell = T_ambient_C + thermal_resistance_k_per_w * P_loss_total
    return T_cell


def _apply_capacity_window(
    nominal_energy_wh: float,
    soh_fraction: float,
    max_soc: float,
    min_soc: float,
    standby_loss_wh: float,
    energy_wh: float,
    pv_origin_wh: float,
    grid_origin_wh: float,
    t_cell: float,
) -> Tuple[float, float, float, float, float, float, float, float, float, float, float]:
    """Derate the usable SOC window and bleed standby loss, before dispatch.

    Returns ``(energy, pv_origin, grid_origin, emin, emax,
    capacity_window_loss, standby, pv_capacity_window_loss,
    grid_capacity_window_loss, pv_standby, grid_standby)``, all in Wh. Assumes a configured battery; the no-battery case never calls
    this. ``standby_loss_wh`` is already scaled to the timestep.

    ``t_cell`` here is the ambient/indoor temperature at step start, not the
    self-heated cell temperature the thermal model produces later in the same
    step: usable capacity is set by the pack's state *before* this step's
    charge/discharge self-heating, while aging sees the warmed cell. That
    split is intentional.

    A temperature- or SOH-driven fall in ``emax`` is booked as an explicit
    loss — it is neither export nor standby consumption — and the lower
    reserve is a dispatch boundary that must never create energy when it
    rises. Each reduction removes the PV, grid and unattributed origins in
    proportion to their shares, so every origin stays a fraction of what is
    actually stored.
    """
    usable_cap = nominal_energy_wh * soh_fraction
    f_cap = lfp_capacity_factor(t_cell)
    emax = usable_cap * max_soc * f_cap
    emin = usable_cap * min_soc * f_cap

    pv_window_loss = 0.0
    grid_window_loss = 0.0
    capacity_window_loss = max(0.0, energy_wh - emax)
    if capacity_window_loss > 0.0 and energy_wh > 0.0:
        kept = emax / energy_wh
        pv_window_loss = pv_origin_wh
        grid_window_loss = grid_origin_wh
        pv_origin_wh *= kept
        grid_origin_wh *= kept
        pv_window_loss -= pv_origin_wh
        grid_window_loss -= grid_origin_wh
        energy_wh = emax

    pv_standby = 0.0
    grid_standby = 0.0
    removable_for_standby = max(0.0, energy_wh - emin)
    standby = min(standby_loss_wh, removable_for_standby)
    if standby > 0.0 and energy_wh > 0.0:
        kept = (energy_wh - standby) / energy_wh
        pv_standby = pv_origin_wh
        grid_standby = grid_origin_wh
        pv_origin_wh *= kept
        grid_origin_wh *= kept
        pv_standby -= pv_origin_wh
        grid_standby -= grid_origin_wh
        energy_wh -= standby

    return (
        energy_wh,
        pv_origin_wh,
        grid_origin_wh,
        emin,
        emax,
        capacity_window_loss,
        standby,
        pv_window_loss,
        grid_window_loss,
        pv_standby,
        grid_standby,
    )


def _charge(
    surplus_dc: float,
    battery_energy: float,
    emax: float,
    eff_charge: float,
    cap_charge_in_wh: float,
    cap_stored_wh: float,
) -> Tuple[float, float]:
    """Charge from *surplus_dc* up to the window and power limits.

    Returns ``(battery_energy, drawn)``, where ``drawn`` is the DC taken from
    the surplus; ``drawn * eff_charge`` of it is stored.
    """
    room = max(0.0, emax - battery_energy)
    if room <= 0.0 or eff_charge <= 0.0:
        return battery_energy, 0.0
    drawn = min(surplus_dc, room / eff_charge, cap_charge_in_wh, cap_stored_wh / eff_charge)
    return battery_energy + drawn * eff_charge, drawn


def _grid_charge(
    battery_energy: float,
    target_energy: float,
    emax: float,
    eff_charge: float,
    grid_eff: float,
    cap_charge_in_wh: float,
    cap_stored_wh: float,
    inverter_headroom_ac: float,
    site_headroom_ac: float,
    hold_target: bool = False,
) -> Tuple[float, float, float]:
    """Charge from the grid toward *target_energy*, after PV has been allocated.

    Grid AC ``a`` becomes DC charge input ``a * grid_eff``, which then passes
    through the existing charge efficiency like PV charge input (ADR 0002 A6).
    The caps are what PV left of the step's shared limits: charge input,
    stored energy, the inverter's AC rating and the site import limit.

    Returns ``(battery_energy, grid_ac, grid_dc)``.
    """
    room = min(target_energy, emax) - battery_energy
    if room <= 0.0 or eff_charge <= 0.0:
        return battery_energy, 0.0, 0.0
    required_ac = room / eff_charge / grid_eff
    grid_ac = min(
        required_ac,
        cap_charge_in_wh / grid_eff,
        cap_stored_wh / eff_charge / grid_eff,
        inverter_headroom_ac,
        site_headroom_ac,
    )
    if grid_ac <= 0.0:
        return battery_energy, 0.0, 0.0
    grid_dc = grid_ac * grid_eff
    if hold_target and grid_ac == required_ac:
        return min(target_energy, emax), grid_ac, grid_dc
    return battery_energy + grid_dc * eff_charge, grid_ac, grid_dc


def _combined_conversion(
    pv_dc: float,
    battery_dc: float,
    inv_cap_ac_wh: float,
    inv_eff: float,
    ac_output_scale: float,
    pow_two: float,
    curve_ac: Optional[np.ndarray],
    curve_eff: Optional[np.ndarray],
    curve_row: float,
    cable_k: float,
    inv_rating_ac_wh: float,
) -> Tuple[float, float, float]:
    """Convert PV and battery DC at one shared inverter operating point.

    Returns ``(pv_ac, battery_ac, conversion_loss)``, splitting the AC output
    in proportion to each source's share of the DC input. The conversion
    reads the curve at the nameplate ``inv_rating_ac_wh`` and caps the AC
    output at ``inv_cap_ac_wh`` (:func:`_dc_ac`'s ``ac_limit``).
    """
    total_dc = pv_dc + battery_dc
    ac_power, conversion_loss, _clipping_dc = _dc_ac(
        total_dc,
        inv_rating_ac_wh,
        inv_eff,
        ac_output_scale,
        pow_two,
        curve_ac,
        curve_eff,
        curve_row,
        cable_k,
        inv_cap_ac_wh,
    )
    if total_dc <= 0.0:
        return 0.0, 0.0, 0.0
    battery_ac = ac_power * battery_dc / total_dc
    pv_ac = ac_power - battery_ac
    return pv_ac, battery_ac, conversion_loss


def _shared_inverter_export_dc(
    pv_dc: float,
    max_battery_dc: float,
    cap_discharge_ac: float,
    inverter_cap: float,
    inverter_rating: float,
    inverter_eff: float,
    ac_scale: float,
    pow_two: float,
    curve_ac: Optional[np.ndarray],
    curve_eff: Optional[np.ndarray],
    curve_row: float,
    cable_k: float,
    total_ac_target: float,
) -> float:
    """Find the DC the battery can add while preserving all of the PV input."""
    gross_cap = min(inverter_cap, 0.5 / cable_k) if cable_k > 0.0 else inverter_cap
    ac_cap = (gross_cap - cable_k * gross_cap * gross_cap) if cable_k > 0.0 else gross_cap
    total_dc_cap = _dc_for_ac(
        min(ac_cap * ac_scale, total_ac_target),
        inverter_rating,
        inverter_eff,
        ac_scale,
        curve_ac,
        curve_eff,
        curve_row,
        cable_k,
        gross_cap,
    )
    dc = min(max_battery_dc, max(0.0, total_dc_cap - pv_dc))
    if math.isfinite(cap_discharge_ac):
        _, delivered, _ = _combined_conversion(
            pv_dc,
            dc,
            inverter_cap,
            inverter_eff,
            ac_scale,
            pow_two,
            curve_ac,
            curve_eff,
            curve_row,
            cable_k,
            inverter_rating,
        )
        if delivered > cap_discharge_ac:
            lower, upper = 0.0, dc
            for _iteration in range(40):
                midpoint = (lower + upper) / 2.0
                _, delivered, _ = _combined_conversion(
                    pv_dc,
                    midpoint,
                    inverter_cap,
                    inverter_eff,
                    ac_scale,
                    pow_two,
                    curve_ac,
                    curve_eff,
                    curve_row,
                    cable_k,
                    inverter_rating,
                )
                if delivered <= cap_discharge_ac:
                    lower = midpoint
                else:
                    upper = midpoint
            dc = lower
    return dc


def _dispatch_dc_step(
    pv_dc: float,
    load: float,
    battery_energy: float,
    emax: float,
    eff_charge: float,
    eff_discharge: float,
    inv_eff: float,
    cap_charge_in_wh: float,
    cap_discharge_ac_wh: float,
    inv_cap_ac_wh: float,
    ac_output_scale: float,
    cap_stored_wh: float,
    pow_two: float,
    discharge_allowed: bool,
    discharge_floor: float,
    grid_target_energy: float,
    grid_eff: float,
    grid_import_cap_wh: float,
    curve_ac: Optional[np.ndarray],
    curve_eff: Optional[np.ndarray],
    curve_row: float,
    cable_k: float,
    inv_rating_ac_wh: float,
    export_floor: float = math.nan,
    site_export_cap: float = math.inf,
) -> Tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]:
    """Dispatch one DC-coupled timestep; inputs and outputs are Wh.

    PV serves AC load first. Surplus DC then charges the battery before any
    export. On an export step (a finite ``export_floor``) only the surplus
    that cannot be exported charges it: what the inverter would clip or
    ``site_export_cap`` would withhold (ADR 0010 decision 19).
    PV and battery discharge share the inverter AC nameplate.
    ``inv_cap_ac_wh`` is the step's AC output limit, below the nameplate
    ``inv_rating_ac_wh`` while temperature derating holds it down; the
    conversion reads its efficiency against the nameplate.
    ``cap_stored_wh`` limits the stored energy gained or released, on top of
    the DC charge-input and AC discharge limits.

    The instruction inputs (ADR 0002) gate that greedy step without
    replacing it. The battery discharges only if ``discharge_allowed``, and
    never below ``discharge_floor``. A finite ``grid_target_energy`` then
    grid-charges toward it with what PV left of each shared limit, but not
    while PV is exported or the battery has discharged. With
    ``discharge_allowed`` true, ``discharge_floor`` at the minimum energy and a NaN target
    the step is the greedy step, operation for operation.

    Returns the stored energy after the step followed by the step's ledger:
    ``(battery_energy, pv_dc_to_battery, pv_dc_to_inverter, pv_dc_curtailed,
    pv_ac_to_load, pv_ac_export, battery_charge_input, battery_discharge_dc,
    battery_ac_to_load, battery_charge_loss, battery_discharge_loss,
    pv_direct_inverter_loss, battery_inverter_loss, grid_import, grid_ac,
    grid_dc)`` with ``battery_ac_export`` immediately before ``grid_ac``. ``grid_import`` includes ``grid_ac``, and
    ``battery_charge_input`` includes ``grid_dc``.
    """
    pv_dc_curtailed = 0.0
    pv_ac_export = 0.0
    battery_ac_export = 0.0
    energy_before_dispatch = battery_energy
    exporting = not math.isnan(export_floor)
    battery_discharge_dc = 0.0
    battery_ac_to_load = 0.0
    battery_discharge_loss = 0.0
    battery_inverter_loss = 0.0
    drawn = 0.0
    grid_ac = 0.0
    grid_dc = 0.0
    hold_target = discharge_allowed and not math.isnan(grid_target_energy) and discharge_floor >= grid_target_energy

    pv_ac_max, pv_conversion_loss, pv_clipping_dc = _dc_ac(
        pv_dc,
        inv_rating_ac_wh,
        inv_eff,
        ac_output_scale,
        pow_two,
        curve_ac,
        curve_eff,
        curve_row,
        cable_k,
        inv_cap_ac_wh,
    )

    if pv_ac_max >= load:
        pv_ac_to_load = load
        dc_to_load = _dc_for_ac(
            load, inv_rating_ac_wh, inv_eff, ac_output_scale, curve_ac, curve_eff, curve_row, cable_k, inv_cap_ac_wh
        )
        surplus_dc = max(0.0, pv_dc - dc_to_load)
        chargeable_dc = min(surplus_dc, pv_clipping_dc) if exporting else surplus_dc
        if exporting and pv_ac_max - load > site_export_cap:
            dc_at_site_cap = _dc_for_ac(
                load + site_export_cap,
                inv_rating_ac_wh,
                inv_eff,
                ac_output_scale,
                curve_ac,
                curve_eff,
                curve_row,
                cable_k,
                inv_cap_ac_wh,
            )
            chargeable_dc = max(chargeable_dc, min(surplus_dc, pv_dc - dc_at_site_cap))
        battery_energy, drawn = _charge(
            chargeable_dc, battery_energy, emax, eff_charge, cap_charge_in_wh, cap_stored_wh
        )
        remaining_dc = surplus_dc - drawn
        direct_ac, direct_conversion_loss, direct_clipping_dc = _dc_ac(
            dc_to_load + remaining_dc,
            inv_rating_ac_wh,
            inv_eff,
            ac_output_scale,
            pow_two,
            curve_ac,
            curve_eff,
            curve_row,
            cable_k,
            inv_cap_ac_wh,
        )
        pv_ac_export = max(0.0, direct_ac - load)
        if (
            remaining_dc <= 0.0
            and pv_ac_export <= 1e-12 * max(load, inv_rating_ac_wh)
            and not math.isnan(grid_target_energy)
        ):
            # The battery took the whole surplus. Converting the load to DC and
            # back can leave a rounding residue of export, which must not block
            # grid charging. The residue scales with the inverter, not the load,
            # and the bound stays below the energy-balance tolerance. A curve
            # with a jump in output can leave real export, which stays.
            pv_ac_export = 0.0
        dc_export = max(0.0, dc_to_load + remaining_dc - direct_clipping_dc - dc_to_load)
        pv_dc_to_inverter = dc_to_load + dc_export
        pv_dc_curtailed = direct_clipping_dc
        pv_direct_inverter_loss = direct_conversion_loss
        grid_import = 0.0
    else:
        pv_ac_to_load = pv_ac_max
        pv_dc_to_inverter = pv_dc - pv_clipping_dc
        pv_direct_inverter_loss = pv_conversion_loss
        excess_dc = pv_clipping_dc
        deficit = load - pv_ac_max
        if excess_dc > 1e-12:
            # The inverter is saturated by PV. DC above its immediate AC
            # headroom may charge, but battery discharge has no AC headroom.
            battery_energy, drawn = _charge(
                excess_dc, battery_energy, emax, eff_charge, cap_charge_in_wh, cap_stored_wh
            )
            pv_dc_curtailed = excess_dc - drawn
            grid_import = deficit
        else:
            available = max(0.0, battery_energy - discharge_floor)
            # AC correction is applied after the inverter curve and nameplate
            # limit, so the reachable AC ceiling is the scaled nameplate, which
            # the (0, 1] bound keeps at or below the nameplate itself, less
            # what an AC cable takes at it.
            ceiling_ac = inv_cap_ac_wh
            if cable_k > 0.0:
                if math.isinf(ceiling_ac):
                    ceiling_ac = 0.25 / cable_k  # peak of gross - k*gross**2
                else:
                    ceiling_ac = max(0.0, ceiling_ac - cable_k * ceiling_ac * ceiling_ac)
            target_total_ac = min(load, ceiling_ac * ac_output_scale)
            if discharge_allowed and available > 0.0 and eff_discharge > 0.0 and target_total_ac > pv_ac_max:
                total_dc_target = _dc_for_ac(
                    target_total_ac,
                    inv_rating_ac_wh,
                    inv_eff,
                    ac_output_scale,
                    curve_ac,
                    curve_eff,
                    curve_row,
                    cable_k,
                    inv_cap_ac_wh,
                )
                battery_dc = min(
                    available * eff_discharge,
                    max(0.0, total_dc_target - pv_dc),
                    cap_stored_wh * eff_discharge,
                )

                # The public discharge limit is AC delivered. If it binds,
                # solve for the battery DC contribution at the one shared
                # inverter operating point rather than applying a second
                # independent part-load curve.
                conversion = _combined_conversion(
                    pv_dc,
                    battery_dc,
                    inv_cap_ac_wh,
                    inv_eff,
                    ac_output_scale,
                    pow_two,
                    curve_ac,
                    curve_eff,
                    curve_row,
                    cable_k,
                    inv_rating_ac_wh,
                )
                if math.isfinite(cap_discharge_ac_wh):
                    if conversion[1] > cap_discharge_ac_wh:
                        lower = 0.0
                        upper = battery_dc
                        for _iteration in range(40):
                            midpoint = (lower + upper) / 2.0
                            midpoint_battery_ac = _combined_conversion(
                                pv_dc,
                                midpoint,
                                inv_cap_ac_wh,
                                inv_eff,
                                ac_output_scale,
                                pow_two,
                                curve_ac,
                                curve_eff,
                                curve_row,
                                cable_k,
                                inv_rating_ac_wh,
                            )[1]
                            if midpoint_battery_ac < cap_discharge_ac_wh:
                                lower = midpoint
                            else:
                                upper = midpoint
                        battery_dc = upper
                        conversion = _combined_conversion(
                            pv_dc,
                            battery_dc,
                            inv_cap_ac_wh,
                            inv_eff,
                            ac_output_scale,
                            pow_two,
                            curve_ac,
                            curve_eff,
                            curve_row,
                            cable_k,
                            inv_rating_ac_wh,
                        )
                # Unless the cap moved battery_dc, the first call already
                # converted these same arguments.
                pv_delivered_ac, delivered_ac, total_inverter_loss = conversion
                draw = battery_dc / eff_discharge
                if hold_target:
                    # Land exactly on a binding floor: multiplying available
                    # energy by efficiency and dividing it back can undershoot
                    # by an ulp and buy that rounding residue on the next step.
                    if battery_dc == available * eff_discharge:
                        draw = available
                    draw = min(draw, available)
                    battery_energy = (
                        discharge_floor if draw == available else max(discharge_floor, battery_energy - draw)
                    )
                else:
                    # With min_soc = 0 the same rounding can end an ulp below empty.
                    battery_energy = max(0.0, battery_energy - draw)
                total_inverter_dc = pv_dc + battery_dc
                battery_inverter_loss = (
                    total_inverter_loss * battery_dc / total_inverter_dc if total_inverter_dc > 0.0 else 0.0
                )
                battery_discharge_dc = draw
                battery_ac_to_load = delivered_ac
                battery_discharge_loss = draw - battery_dc
                pv_ac_to_load = pv_delivered_ac
                pv_direct_inverter_loss = total_inverter_loss - battery_inverter_loss
                grid_import = max(0.0, load - pv_delivered_ac - delivered_ac)
            else:
                grid_import = deficit

    if exporting and drawn == 0.0 and pv_clipping_dc == 0.0:
        exportable = min(cap_stored_wh - battery_discharge_dc, battery_energy - export_floor)
        if exportable > 0.0 and eff_discharge > 0.0:
            max_draw = battery_discharge_dc + exportable
            battery_dc = _shared_inverter_export_dc(
                pv_dc_to_inverter,
                max_draw * eff_discharge,
                cap_discharge_ac_wh,
                inv_cap_ac_wh,
                inv_rating_ac_wh,
                inv_eff,
                ac_output_scale,
                pow_two,
                curve_ac,
                curve_eff,
                curve_row,
                cable_k,
                load + site_export_cap,
            )
            if battery_dc > battery_discharge_dc * eff_discharge:
                pv_ac, battery_ac, loss = _combined_conversion(
                    pv_dc_to_inverter,
                    battery_dc,
                    inv_cap_ac_wh,
                    inv_eff,
                    ac_output_scale,
                    pow_two,
                    curve_ac,
                    curve_eff,
                    curve_row,
                    cable_k,
                    inv_rating_ac_wh,
                )
                pv_to_load = min(load, pv_ac)
                battery_to_load = min(battery_ac, load - pv_to_load)
                if battery_ac - battery_to_load > 1e-12:
                    draw = min(max_draw, battery_dc / eff_discharge)
                    battery_energy = max(export_floor, energy_before_dispatch - draw)
                    battery_discharge_dc = energy_before_dispatch - battery_energy
                    battery_discharge_loss = max(0.0, battery_discharge_dc - battery_dc)
                    battery_inverter_loss = loss * battery_dc / (pv_dc_to_inverter + battery_dc)
                    pv_direct_inverter_loss = loss - battery_inverter_loss
                    pv_ac_to_load, battery_ac_to_load = pv_to_load, battery_to_load
                    pv_ac_export = max(0.0, pv_ac - pv_ac_to_load)
                    battery_ac_export = battery_ac - battery_ac_to_load
                    grid_import = max(0.0, load - pv_ac_to_load - battery_ac_to_load)

    battery_charge_input = drawn
    if not math.isnan(grid_target_energy) and pv_ac_export <= 0.0 and battery_discharge_dc <= 0.0:
        # PV keeps priority on every limit the two sources share (ADR 0002 A6): grid
        # charge gets the charge input and stored energy PV did not use, the
        # inverter rating less the step's PV AC output, and the site limit
        # less the step's load import.
        battery_energy, grid_ac, grid_dc = _grid_charge(
            battery_energy,
            grid_target_energy,
            emax,
            eff_charge,
            grid_eff,
            cap_charge_in_wh - drawn,
            cap_stored_wh - drawn * eff_charge,
            inv_cap_ac_wh - pv_ac_to_load - pv_ac_export,
            grid_import_cap_wh - grid_import,
            hold_target,
        )
        battery_charge_input = drawn + grid_dc
        grid_import = grid_import + grid_ac

    return (
        battery_energy,
        drawn,
        pv_dc_to_inverter,
        pv_dc_curtailed,
        pv_ac_to_load,
        pv_ac_export,
        battery_charge_input,
        battery_discharge_dc,
        battery_ac_to_load,
        battery_charge_input * (1.0 - eff_charge),
        battery_discharge_loss,
        pv_direct_inverter_loss,
        battery_inverter_loss,
        grid_import,
        battery_ac_export,
        grid_ac,
        grid_dc,
    )


def _battery_inverter_charge(
    ac: float,
    rating_wh: float,
    efficiency: float,
    pow_two: float,
    flat_ac: Optional[np.ndarray],
    flat_eff: Optional[np.ndarray],
) -> float:
    """DC an AC-coupled battery inverter delivers for AC input ``ac`` (ADR 0004 C4).

    The PVWatts core run AC to DC: its input limit is the AC rating
    ``rating_wh`` and its DC output at most ``rating_wh * efficiency``. An
    infinite rating is the flat conversion ``ac * efficiency``.
    """
    return _dc_ac(ac, rating_wh * efficiency, efficiency, 1.0, pow_two, flat_ac, flat_eff, 0.0, 0.0)[0]


def _battery_inverter_charge_input(
    dc: float, rating_wh: float, efficiency: float, flat_ac: Optional[np.ndarray], flat_eff: Optional[np.ndarray]
) -> float:
    """AC input :func:`_battery_inverter_charge` needs for DC output ``dc``, saturating at the rating."""
    return _dc_for_ac(dc, rating_wh * efficiency, efficiency, 1.0, flat_ac, flat_eff, 0.0, 0.0)


def _dispatch_ac_step(
    pv_dc: float,
    pv_ac: float,
    pv_conversion_loss: float,
    pv_clipping_dc: float,
    night: float,
    load: float,
    battery_energy: float,
    emax: float,
    eff_charge: float,
    eff_discharge: float,
    battery_inverter_wh: float,
    battery_inverter_eff: float,
    cap_charge_in_wh: float,
    cap_discharge_ac_wh: float,
    cap_stored_wh: float,
    pow_two: float,
    discharge_allowed: bool,
    discharge_floor: float,
    grid_target_energy: float,
    grid_import_cap_wh: float,
    flat_ac: Optional[np.ndarray],
    flat_eff: Optional[np.ndarray],
    export_floor: float = math.nan,
    site_export_cap: float = math.inf,
    pv_charge_ac: float = math.inf,
) -> Tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]:
    """Dispatch one AC-coupled timestep (ADR 0004 C5, C7); inputs and outputs are Wh.

    The PV inverter has already converted the step: ``pv_ac``,
    ``pv_conversion_loss`` and ``pv_clipping_dc`` are the PV-only run's
    conversion of ``pv_dc``, whatever the battery does. PV AC serves the load
    first, then serves idle PV inverters' draw, then charges the battery
    through its own inverter, then is exported. The battery serves the
    remaining deficit through the same inverter, rated ``battery_inverter_wh``
    (AC, per step; infinite for flat conversion) at nominal efficiency
    ``battery_inverter_eff``. Grid charge
    then runs as in the DC-coupled step, but through the battery inverter:
    PV and grid AC entering it in one step convert at one operating point,
    and the DC is split in proportion to each source's AC.

    ``night`` is the PV inverters' whole draw this step (ADR 0004 M9).
    PV surplus serves it before charging; only the remainder is imported,
    whatever the battery does. It is part of ``grid_import`` before grid
    charge takes what is left of the site limit.

    ``flat_ac`` and ``flat_eff`` are None, which selects the
    PVWatts curve for the battery inverter.

    ``pv_charge_ac`` is the PV AC of inverters that may charge the battery
    (ADR 0004 C15); infinite when every inverter may. The other inverters'
    PV serves the house first, so the surplus that may charge is
    ``min(surplus, pv_charge_ac)``.

    On an export step (a finite ``export_floor``) only the surplus above
    ``site_export_cap`` charges the battery (ADR 0010 decision 19), and a
    battery that charges does not export.

    Returns the house and battery flows of :func:`_dispatch_dc_step`, with
    ``pv_dc_to_battery`` zero and two extra charge flows before the battery
    export. ``battery_charge_input`` is ``pv_dc_charge + grid_dc``.
    """
    battery_ac_export = 0.0
    exporting = not math.isnan(export_floor)
    battery_discharge_dc = 0.0
    battery_ac_to_load = 0.0
    battery_discharge_loss = 0.0
    battery_inverter_loss = 0.0
    pv_ac_to_battery = 0.0
    pv_dc_charge = 0.0
    grid_ac = 0.0
    grid_dc = 0.0
    hold_target = discharge_allowed and not math.isnan(grid_target_energy) and discharge_floor >= grid_target_energy

    pv_ac_to_load = min(pv_ac, load)
    surplus_ac = pv_ac - pv_ac_to_load
    deficit = load - pv_ac_to_load
    pv_to_night = min(surplus_ac, night)
    surplus_ac = surplus_ac - pv_to_night
    energy_before_charge = battery_energy

    # 1. PV surplus charges through the battery inverter.
    room = max(0.0, emax - battery_energy)
    chargeable_ac = min(surplus_ac - site_export_cap if exporting else surplus_ac, pv_charge_ac)
    if chargeable_ac > 0.0 and room > 0.0 and eff_charge > 0.0:
        dc_wanted = min(room / eff_charge, cap_charge_in_wh, cap_stored_wh / eff_charge)
        if dc_wanted > 0.0:
            pv_ac_to_battery = min(
                chargeable_ac,
                _battery_inverter_charge_input(dc_wanted, battery_inverter_wh, battery_inverter_eff, flat_ac, flat_eff),
                battery_inverter_wh,
            )
            pv_dc_charge = min(
                dc_wanted,
                _battery_inverter_charge(
                    pv_ac_to_battery, battery_inverter_wh, battery_inverter_eff, pow_two, flat_ac, flat_eff
                ),
            )
            battery_energy = battery_energy + pv_dc_charge * eff_charge
    pv_ac_export = surplus_ac - pv_ac_to_battery

    # 2. The battery serves the deficit through the battery inverter. A step
    # with a surplus has no deficit, so it never both charges and discharges.
    available = max(0.0, battery_energy - discharge_floor)
    if deficit > 0.0 and discharge_allowed and available > 0.0 and eff_discharge > 0.0:
        ac_target = min(deficit, cap_discharge_ac_wh, battery_inverter_wh)
        battery_dc = min(
            available * eff_discharge,
            _dc_for_ac(ac_target, battery_inverter_wh, battery_inverter_eff, 1.0, flat_ac, flat_eff, 0.0, 0.0),
            cap_stored_wh * eff_discharge,
        )
        battery_ac_to_load = min(
            ac_target,
            _dc_ac(battery_dc, battery_inverter_wh, battery_inverter_eff, 1.0, pow_two, flat_ac, flat_eff, 0.0, 0.0)[0],
        )
        draw = battery_dc / eff_discharge
        if hold_target:
            # Land exactly on a binding floor, as the DC-coupled step does.
            if battery_dc == available * eff_discharge:
                draw = available
            draw = min(draw, available)
            battery_energy = discharge_floor if draw == available else max(discharge_floor, battery_energy - draw)
        else:
            battery_energy = max(0.0, battery_energy - draw)
        battery_discharge_dc = draw
        battery_discharge_loss = draw - battery_dc
        battery_inverter_loss = battery_dc - battery_ac_to_load
    if exporting and pv_ac_to_battery <= 0.0 and eff_discharge > 0.0:
        exportable = min(cap_stored_wh - battery_discharge_dc, battery_energy - export_floor)
        if exportable > 0.0:
            max_draw = battery_discharge_dc + exportable
            headroom = max(0.0, site_export_cap - pv_ac_export)
            ac_target = min(cap_discharge_ac_wh, battery_inverter_wh, deficit + headroom)
            battery_dc = min(
                max_draw * eff_discharge,
                _dc_for_ac(ac_target, battery_inverter_wh, battery_inverter_eff, 1.0, flat_ac, flat_eff, 0.0, 0.0),
            )
            ac = min(
                ac_target,
                _dc_ac(
                    battery_dc, battery_inverter_wh, battery_inverter_eff, 1.0, pow_two, flat_ac, flat_eff, 0.0, 0.0
                )[0],
            )
            if ac - deficit > 1e-12:
                battery_energy = max(export_floor, energy_before_charge - min(max_draw, battery_dc / eff_discharge))
                battery_discharge_dc = energy_before_charge - battery_energy
                battery_discharge_loss = max(0.0, battery_discharge_dc - battery_dc)
                battery_inverter_loss = battery_dc - ac
                battery_ac_to_load = deficit
                battery_ac_export = ac - battery_ac_to_load
    grid_import = max(0.0, deficit - battery_ac_to_load)
    if night > 0.0:
        grid_import = grid_import + (night - pv_to_night)

    # 3. Grid charge toward the target, with what PV left of every shared
    # limit, including the battery inverter's AC input (ADR 0004 C7). Only PV
    # that the site limit lets out blocks it (ADR 0004 C15).
    if (
        not math.isnan(grid_target_energy)
        and min(pv_ac_export, site_export_cap) <= 0.0
        and battery_discharge_dc <= 0.0
        and eff_charge > 0.0
    ):
        goal = min(grid_target_energy, emax)
        if goal - battery_energy > 0.0:
            dc_needed = (goal - energy_before_charge) / eff_charge
            dc_cap = min(cap_charge_in_wh, cap_stored_wh / eff_charge)
            # The inverse saturates at the rating, so a need at or above the
            # rating's DC output is not reachable this step.
            if dc_needed < battery_inverter_wh * battery_inverter_eff:
                required_ac = (
                    _battery_inverter_charge_input(
                        dc_needed, battery_inverter_wh, battery_inverter_eff, flat_ac, flat_eff
                    )
                    - pv_ac_to_battery
                )
            else:
                required_ac = math.inf
            grid_ac = min(
                required_ac,
                _battery_inverter_charge_input(dc_cap, battery_inverter_wh, battery_inverter_eff, flat_ac, flat_eff)
                - pv_ac_to_battery,
                battery_inverter_wh - pv_ac_to_battery,
                grid_import_cap_wh - grid_import,
            )
            if grid_ac > 0.0:
                total_ac = pv_ac_to_battery + grid_ac
                dc_total = _battery_inverter_charge(
                    total_ac, battery_inverter_wh, battery_inverter_eff, pow_two, flat_ac, flat_eff
                )
                grid_dc = dc_total * grid_ac / total_ac
                pv_dc_charge = dc_total - grid_dc
                battery_energy = energy_before_charge + dc_total * eff_charge
                if hold_target and grid_ac == required_ac:
                    battery_energy = goal
                grid_import = grid_import + grid_ac
            else:
                grid_ac = 0.0

    battery_charge_input = pv_dc_charge + grid_dc
    return (
        battery_energy,
        0.0,
        pv_dc - pv_clipping_dc,
        pv_clipping_dc,
        pv_ac_to_load,
        pv_ac_export,
        battery_charge_input,
        battery_discharge_dc,
        battery_ac_to_load,
        battery_charge_input * (1.0 - eff_charge),
        battery_discharge_loss,
        pv_conversion_loss,
        battery_inverter_loss,
        grid_import,
        grid_ac,
        grid_dc,
        pv_ac_to_battery,
        pv_dc_charge,
        battery_ac_export,
    )


def _dispatch_vehicle_step(
    energy: float,
    surplus: float,
    deficit: float,
    site_room: float,
    steps_to_departure: int,
    mode: int,
    target: float,
    ceiling: float,
    floor: float,
    rating_wh: float,
    charger_eff: float,
    eff_c: float,
    eff_d: float,
    s_max: float,
    charge_period: bool,
    discharge_period: bool,
    charge_ahead: bool,
    export_step: bool,
    charge_steps: int,
    export_floor: float,
    pow_two: float,
    flat_ac: Optional[np.ndarray],
    flat_eff: Optional[np.ndarray],
    export_cap: float = math.inf,
    withheld_ac: float = 0.0,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    """Home dispatch in Wh, after the stationary store (ADR 0005 V4/V5, ADR 0010 G2).

    Modes are 0 uncontrolled, 1 V1G, 2 V2H, 3 V2G. A zero departure countdown
    means no scheduled departure: PV/period charging may still run, but
    neither mandatory charging nor the discharge deadline binds.
    Without a charge-period step before the departure (``charge_ahead``
    false), V2H and V2G do not discharge below the departure target.

    ``export_step`` is a V2G step in an export period without stationary
    grid charge. It stores PV toward the mandatory charge, or ``withheld_ac``,
    the surplus the site export limit would curtail, if that is more. A step
    that does not charge serves the house deficit first, then exports with
    the charger rating left, down to ``max(export_floor, the house bound,
    target - charge_steps * s_max)``. ``charge_steps`` counts the
    charge-period steps after this one and before the departure; ``s_max``
    already holds the site import limit, so it is the most one of them can
    return. An export the bound limits lands on it exactly.

    Returns ending energy, PV AC in, grid AC in, DC charge input, battery
    charge loss, stored-energy discharge draw, battery discharge loss,
    charger discharge loss, AC to load, PV-origin charge stored, and AC
    exported.
    """
    need = max(0.0, target - energy)
    future = max(0, steps_to_departure - 1) * s_max
    mandatory = (
        min(s_max, need) if mode == 0 else (min(s_max, max(0.0, need - future)) if steps_to_departure > 0 else 0.0)
    )
    room = max(0.0, (target if mode == 0 else ceiling) - energy)
    room_ac = _battery_inverter_charge_input(room / eff_c, rating_wh, charger_eff, flat_ac, flat_eff)
    pv_ac = min(surplus, rating_wh, room_ac)
    full_charge = rating_wh * charger_eff * eff_c
    desired = min(room, full_charge, max(mandatory, need if charge_period else 0.0))
    total_ac_needed = _battery_inverter_charge_input(desired / eff_c, rating_wh, charger_eff, flat_ac, flat_eff)
    if export_step:
        # The rest of the surplus stays PV export (ADR 0010 G2).
        pv_ac = min(pv_ac, max(total_ac_needed, withheld_ac))
    grid_needed = max(0.0, total_ac_needed - pv_ac)
    grid_ac = min(grid_needed, max(0.0, rating_wh - pv_ac), site_room)
    ac_in = pv_ac + grid_ac
    dc_in = _battery_inverter_charge(ac_in, rating_wh, charger_eff, pow_two, flat_ac, flat_eff)
    stored = dc_in * eff_c
    # One charger operating point for both sources, including its start-up loss.
    pv_stored = stored * pv_ac / ac_in if ac_in > 0.0 else 0.0
    draw = 0.0
    discharge_loss = 0.0
    charger_loss = 0.0
    ac_out = 0.0
    ac_export = 0.0
    if ac_in > 0.0:
        end = energy + stored
        # Reached target and capacity bounds are exact, like hold_target.
        bound = target if mode == 0 else ceiling
        # Check the supplied components, not their rounded sum: PV + (AC
        # request - PV) may be one ulp below the request even when neither
        # source was limited. Such a reached target must still land exactly.
        room_met = pv_ac >= room_ac or grid_ac >= max(0.0, room_ac - pv_ac)
        if stored >= room or (room <= full_charge and room_met):
            end = bound
        elif desired > 0.0 and pv_ac <= total_ac_needed and grid_ac >= grid_needed:
            end = target if desired >= need else energy + desired
        # Derive the stored amount after snapping so origins close in Wh.
        stored = end - energy
        pv_stored = stored * pv_ac / ac_in
        energy = end
    elif (mode >= 2 and discharge_period) or export_step:
        guard = (target - future if charge_ahead else target) if steps_to_departure > 0 else floor
        bound = max(floor, guard)
        available = max(0.0, energy - bound)
        ac_target = min(deficit, rating_wh) if discharge_period else 0.0
        exported = False
        dc_out = 0.0
        bound_g = bound
        above = 0.0
        export_target = min(rating_wh, ac_target + export_cap)
        if export_step and available > 0.0 and ac_target < export_target:
            # House first, then export with the rating left (ADR 0010 G2).
            bound_g = max(export_floor, bound)
            if steps_to_departure > 0:
                bound_g = max(bound_g, target - charge_steps * s_max)
            above = max(0.0, energy - bound_g) * eff_d
            dc_full = _dc_for_ac(export_target, rating_wh, charger_eff, 1.0, flat_ac, flat_eff, 0.0, 0.0)
            if dc_full <= above:
                # (a) The charger at full load leaves the pack above the bound.
                dc_out = dc_full
                exported = True
            elif above > 0.0:
                # (b) All energy above the bound, if it gives the house more
                # than its deficit: the excess is exported.
                ac_above = _dc_ac(above, rating_wh, charger_eff, 1.0, pow_two, flat_ac, flat_eff, 0.0, 0.0)[0]
                if ac_above > ac_target:
                    dc_out = above
                    exported = True
            if exported:
                ac_total = min(
                    export_target, _dc_ac(dc_out, rating_wh, charger_eff, 1.0, pow_two, flat_ac, flat_eff, 0.0, 0.0)[0]
                )
                draw = dc_out / eff_d
                end = energy - draw
                if dc_out >= above:
                    end = bound_g
                    draw = energy - end
                energy = end
                ac_out = min(ac_target, ac_total)
                ac_export = ac_total - ac_out
                discharge_loss = draw - dc_out
                charger_loss = dc_out - ac_total
        if not exported:
            # (c) No export: V2H's discharge to the load, down to its bound.
            dc_needed = _dc_for_ac(ac_target, rating_wh, charger_eff, 1.0, flat_ac, flat_eff, 0.0, 0.0)
            dc_out = min(available * eff_d, dc_needed)
            draw = dc_out / eff_d
            ac_out = min(
                ac_target, _dc_ac(dc_out, rating_wh, charger_eff, 1.0, pow_two, flat_ac, flat_eff, 0.0, 0.0)[0]
            )
            if ac_out > 0.0:
                end = energy - draw
                if available > 0.0 and dc_out >= available * eff_d:
                    end = bound
                    draw = energy - end
                energy = end
                discharge_loss = draw - dc_out
                charger_loss = dc_out - ac_out
            else:
                # A draw too small for the charger to deliver AC is not taken.
                draw = 0.0
    return (
        energy,
        pv_ac,
        grid_ac,
        dc_in,
        dc_in - stored,
        draw,
        discharge_loss,
        charger_loss,
        ac_out,
        pv_stored,
        ac_export,
    )


def _vehicle_charge_ahead(steps_to_departure: np.ndarray, charge_period: np.ndarray | None) -> np.ndarray:
    """Whether a charge-period step remains before each step's departure.

    The steps after this one and before the departure are checked. None
    means no configured charge periods; an array restricts charging even
    when no step matches. A departure past the arrays counts as reachable.
    """
    if charge_period is None:
        return np.ones(len(steps_to_departure), dtype=np.bool_)
    n = len(charge_period)
    positions = np.arange(n, dtype=np.int64)
    # Earliest charge-period step at or after each position; n when none.
    following = np.minimum.accumulate(np.where(charge_period, positions, n)[::-1])[::-1]
    after = np.append(following[1:], n)
    last = positions + steps_to_departure - 1
    return (after <= last) | (last >= n)


def _vehicle_charge_steps_ahead(steps_to_departure: np.ndarray, charge_period: np.ndarray | None) -> np.ndarray:
    """The number of charge-period steps after each step and before its departure (ADR 0010 G2).

    This is ``c`` of the export bound ``T - c * s_ret``. None means no
    configured charge periods, and every count is 0: export then takes only
    energy above the departure target. Unlike :func:`_vehicle_charge_ahead`,
    steps past the arrays are not counted, so a departure after the run's
    last step can recharge only in the charge-period steps the run holds.
    A zero countdown (no departure) gives 0.
    """
    n = len(steps_to_departure)
    if charge_period is None:
        return np.zeros(n, dtype=np.int64)
    # counted[j] is the number of charge-period steps before position j.
    counted = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(charge_period, dtype=np.int64)))
    positions = np.arange(n, dtype=np.int64)
    countdown = np.asarray(steps_to_departure, dtype=np.int64)
    first = np.minimum(positions + 1, n)
    last = np.clip(positions + countdown, first, n)
    return np.where(countdown > 0, counted[last] - counted[first], 0).astype(np.int64)


def _vehicle_drive(
    energy: float,
    pv_origin: float,
    grid_origin: float,
    away_origin: float,
    requested: float,
    floor: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Withdraw one driving leg in Wh, proportionally, never below min_soc."""
    served = min(requested, max(0.0, energy - floor))
    pv_used = served * (pv_origin / energy) if energy > 0.0 else 0.0
    grid_used = served * (grid_origin / energy) if energy > 0.0 else 0.0
    away_used = served * (away_origin / energy) if energy > 0.0 else 0.0
    # A reserve is a withdrawal limit, never a source of energy.
    end = energy - served
    grid_end = max(0.0, grid_origin - grid_used)
    return (
        end,
        max(0.0, pv_origin - pv_used),
        grid_end,
        min(grid_end, max(0.0, away_origin - away_used)),
        served,
        pv_used,
        grid_used,
        away_used,
    )


def _dispatch_vehicle_away_step(
    energy: float,
    pv_origin: float,
    grid_origin: float,
    away_origin: float,
    floor: float,
    drive_first: float,
    park_hours: float,
    drive_second: float,
    away_target: float,
    away_power_w: float,
    away_efficiency: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    """Drive, charge while parked, then drive; away purchases never cross the site meter.

    The stored away charge joins the grid origin and its away part.
    """
    energy, pv_origin, grid_origin, away_origin, first, pv_first, grid_first, away_first = _vehicle_drive(
        energy,
        pv_origin,
        grid_origin,
        away_origin,
        drive_first,
        floor,
    )
    room = max(0.0, away_target - energy)
    purchased = min(away_power_w * park_hours, room / away_efficiency)
    stored = purchased * away_efficiency
    end = energy + stored
    if room > 0.0 and purchased >= room / away_efficiency:
        end = away_target
    stored = end - energy
    grid_origin += stored
    away_origin += stored
    energy, pv_origin, grid_origin, away_origin, second, pv_second, grid_second, away_second = _vehicle_drive(
        end,
        pv_origin,
        grid_origin,
        away_origin,
        drive_second,
        floor,
    )
    served = first + second
    return (
        energy,
        pv_origin,
        grid_origin,
        away_origin,
        served,
        max(0.0, drive_first - first) + max(0.0, drive_second - second),
        purchased,
        purchased - stored,
        pv_first + pv_second,
        grid_first + grid_second,
        away_first + away_second,
    )


def _site_cut_shares(cut_ac: float, pv_ac: float, to_battery: float, charge_ac: float) -> Tuple[float, float]:
    """The shares of the charging and the other inverters' AC that a site export cut takes (ADR 0004 C15).

    Both groups give up the same fraction of their AC that does not charge
    the battery: ``charge_ac - to_battery`` and ``pv_ac - charge_ac``. Every
    argument is in W and ``charge_ac`` is at most ``pv_ac``. The fraction is
    computed once and nothing is divided by one group's AC alone, so an
    inverter at its start, with femtowatts of AC, takes no rounding-driven cut.
    """
    free_charge = max(0.0, charge_ac - to_battery)
    other_ac = max(0.0, pv_ac - charge_ac)
    free = free_charge + other_ac
    rate = min(1.0, cut_ac / free) if free > 0.0 else 0.0
    share_charge = min(1.0, rate * (free_charge / charge_ac)) if charge_ac > 0.0 else 0.0
    share_other = rate if other_ac > 0.0 else 0.0
    return share_charge, share_other


def _cut_site_pv(
    matrix: np.ndarray,
    step: int,
    pv_export: float,
    cut_ac: float,
    pv_dc: float,
    pv_loss: float,
    cut_dc: float,
    cut_loss: float,
) -> None:
    """Withhold ``cut_ac`` of PV export as ``cut_dc`` of curtailed DC and ``cut_loss`` of conversion loss."""
    matrix[L_PV_AC_EXPORT, step] = pv_export - cut_ac
    matrix[L_PV_DC_TO_INVERTER, step] = pv_dc - cut_dc
    matrix[L_PV_DC_CURTAILED, step] += cut_dc
    matrix[L_SITE_PV_DC_CURTAILED, step] = cut_dc
    matrix[L_PV_DIRECT_INVERTER_LOSS, step] = pv_loss - cut_loss
    matrix[L_INVERTER_LOSS, step] -= cut_loss
    matrix[R_PV_PRODUCTION, step] -= cut_ac
    matrix[R_PV_DELTA, step] -= cut_ac


def _apply_site_limits(
    matrix: np.ndarray,
    step: int,
    import_cap_w: float,
    export_cap_w: float,
    charge_ac_w: float = 0.0,
    charge_dc_w: float = 0.0,
    delivered_ac_w: float = 0.0,
) -> None:
    """Apply the final meter limits after allocating the house and store flows.

    ``charge_ac_w`` and ``charge_dc_w`` are the delivered AC and the DC into
    the inverters of the inverters that may charge the battery, 0 when every
    inverter may (ADR 0004 C15). ``delivered_ac_w`` is every inverter's
    delivered AC, which ``charge_ac_w`` equals exactly when the other
    inverters deliver none; the split between the groups uses it.
    """
    matrix[L_SITE_BASELINE_GRID_IMPORT, step] = min(matrix[R_LOAD, step], import_cap_w)
    pv_export = matrix[L_PV_AC_EXPORT, step]
    storage_export = matrix[L_BATTERY_AC_EXPORT, step] + matrix[L_VEHICLE_AC_EXPORT, step]
    cut_ac = max(0.0, pv_export - max(0.0, export_cap_w - storage_export))
    pv_dc = matrix[L_PV_DC_TO_INVERTER, step]
    pv_loss = matrix[L_PV_DIRECT_INVERTER_LOSS, step]
    pv_ac = max(0.0, pv_dc - pv_loss)
    to_battery = matrix[L_PV_AC_TO_BATTERY, step]
    if cut_ac > 0.0 and pv_ac > 0.0 and charge_ac_w > 0.0 and to_battery > 0.0:
        # The PV that charged the battery stays: each group gives up the same
        # share of its AC that did not, with that group's own DC and loss.
        # The groups' AC comes from the delivered AC, as in the inverter
        # report: DC minus loss can differ from it by a rounding residue, which
        # near an inverter's start would turn a whole group's DC into a cut.
        delivered = delivered_ac_w if delivered_ac_w > 0.0 else pv_ac
        charge_ac = min(delivered, charge_ac_w)
        other_ac = max(0.0, delivered - charge_ac)
        charge_dc = min(pv_dc, charge_dc_w)
        share_charge, share_other = _site_cut_shares(cut_ac, delivered, to_battery, charge_ac)
        other_dc = pv_dc - charge_dc
        cut_dc = min(pv_dc, charge_dc * share_charge + other_dc * share_other)
        cut_loss = min(
            pv_loss, max(0.0, charge_dc - charge_ac) * share_charge + max(0.0, other_dc - other_ac) * share_other
        )
        _cut_site_pv(matrix, step, pv_export, cut_ac, pv_dc, pv_loss, cut_dc, cut_loss)
    elif cut_ac > 0.0 and pv_ac > 0.0:
        # Attribute the withheld AC and its proportional conversion loss to
        # curtailed DC, keeping the aggregate inverter energy balance exact.
        share = min(1.0, cut_ac / pv_ac)
        cut_dc, cut_loss = pv_dc * share, pv_loss * share
        _cut_site_pv(matrix, step, pv_export, cut_ac, pv_dc, pv_loss, cut_dc, cut_loss)
    imported = matrix[R_GRID_IMPORT, step]
    if imported > import_cap_w:
        excess = imported - import_cap_w
        night = matrix[L_INVERTER_NIGHT_CONSUMPTION, step]
        night_import = max(0.0, night - max(0.0, pv_ac - matrix[L_PV_AC_TO_LOAD, step]))
        cut_night = min(excess, night_import)
        matrix[L_INVERTER_NIGHT_CONSUMPTION, step] = night - cut_night
        matrix[L_SITE_LOAD_UNSERVED, step] = excess - cut_night
        matrix[R_GRID_IMPORT, step] = import_cap_w


# What one day of dispatch reads, in groups. The functions below pass each group as a plain
# tuple: Numba needs 2.5 us more per call for a named one, and a day's call takes about 7 us.


class DayState(NamedTuple):
    """The stationary battery at the start of a day; the only group that changes on every day of a plain span."""

    battery_energy: float
    pv_origin: float
    grid_origin: float
    soh_fraction: float
    eff_charge: float
    eff_discharge: float


class DayInstructions(NamedTuple):
    """The dispatch instructions (ADR 0002): per-step arrays over the whole run, and their two scalars."""

    discharge_allowed: np.ndarray
    reserve_fraction: np.ndarray
    grid_target_fraction: np.ndarray
    export_soc_floor: np.ndarray
    grid_eff: float
    grid_import_cap_wh: float


class StepSeries(NamedTuple):
    """The inputs of every step of the run."""

    pv_dc_vals: np.ndarray
    load_vals: np.ndarray
    temp_vals: np.ndarray
    curve_rows: np.ndarray
    ac_derate: np.ndarray


class BatteryLimits(NamedTuple):
    """The stationary battery's rating and limits; energies are per step."""

    stationary_active: bool
    nominal_energy_wh: float
    max_soc: float
    min_soc: float
    standby_loss_per_step_wh: float
    cap_charge_in_wh: float
    cap_discharge_ac_wh: float
    cap_stored_wh: float
    thermal_resistance_k_per_w: float


class InverterModel(NamedTuple):
    """The PV inverter's conversion (:func:`_dc_ac`), and its night draw per step."""

    inv_eff: float
    inv_cap_ac_wh: float
    ac_output_scale: float
    curve_ac: Optional[np.ndarray]
    curve_eff: Optional[np.ndarray]
    cable_k: float
    night_wh: float
    pow_two: float


class AcCoupling(NamedTuple):
    """An AC-coupled battery's own inverter, and the PV inverters' conversion over the run (ADR 0004)."""

    battery_inverter_wh: float
    battery_inverter_eff: float
    pv_chain_ac: np.ndarray
    pv_chain_loss: np.ndarray
    pv_chain_clip: np.ndarray
    pv_chain_night: np.ndarray
    pv_charge_ac: np.ndarray
    pv_charge_dc: np.ndarray


class SiteLimits(NamedTuple):
    """The step length and the site's import and export limits."""

    hours_per_step: float
    site_import_cap_w: float
    site_export_cap_w: float


class VehicleDay(NamedTuple):
    """The vehicle: its state at the start of a day, its settings at its present health, and its schedule."""

    vehicle_energy: float
    vehicle_pv_origin: float
    vehicle_grid_origin: float
    vehicle_away_origin: float
    vehicle_was_plugged: bool
    vehicle_soh_fraction: float
    vehicle_retired: bool
    vehicle_mode: int
    vehicle_capacity: float
    vehicle_target: float
    vehicle_ceiling: float
    vehicle_floor: float
    vehicle_export_floor: float
    vehicle_minimum: float
    vehicle_rating_wh: float
    vehicle_charger_eff: float
    vehicle_eff_c: float
    vehicle_eff_d: float
    vehicle_import_cap_wh: float
    vehicle_away_target: float
    vehicle_away_power_w: float
    vehicle_away_efficiency: float
    vehicle_plugged: np.ndarray
    vehicle_countdown: np.ndarray
    vehicle_charge_period: np.ndarray
    vehicle_discharge_period: np.ndarray
    vehicle_charge_ahead: np.ndarray
    vehicle_export_period: np.ndarray
    vehicle_charge_steps: np.ndarray
    vehicle_drive_first: np.ndarray
    vehicle_park_hours: np.ndarray
    vehicle_drive_second: np.ndarray


def _dispatch_day(
    matrix: np.ndarray,
    lo: int,
    hi: int,
    state: Tuple[float, float, float, float, float, float],  # DayState's fields
    instructions: DayInstructions,
    series: StepSeries,
    battery: BatteryLimits,
    inverter: InverterModel,
    coupling: Optional[AcCoupling],
    site: SiteLimits,
    vehicle: Optional[VehicleDay],
) -> None:
    """Dispatch timesteps ``[lo, hi)`` at fixed health, writing rows of *matrix*.

    State of health, resistance-derived efficiencies and the replacement
    decision are unchanged for the duration of the call; the caller advances
    them at the day boundary. Without a stationary pack (or with a retired
    one), stationary_active=False retains the vectorised house rows and
    dispatches only the vehicle. Without a vehicle PV-only stays vectorised.

    ``discharge_allowed``, ``reserve_fraction`` and ``grid_target_fraction``
    are the per-step instruction arrays (ADR 0002), indexed like the inputs.
    A fraction is of each step's usable window, ``emin + f * (emax - emin)``,
    so the energy it names moves with temperature and health (ADR 0002 A7).

    ``curve_ac``, ``curve_eff`` and ``cable_k`` are the inverter's conversion
    (:func:`_dc_ac`), with ``curve_rows`` each step's operating voltage as a
    position among the curve's rows. ``ac_derate`` is each step's AC output limit
    as a fraction of ``inv_cap_ac_wh``; both are indexed like the inputs.
    ``night_wh`` is what the inverter draws from the grid in a step in which
    it converts nothing: no PV DC and no battery charge or discharge.

    ``coupling`` is None for a DC-coupled battery. Otherwise it selects
    :func:`_dispatch_ac_step` for every step (ADR 0004). The PV inverter's
    conversion then comes from the ``pv_chain_*``
    arrays, the PV-only run's AC output, conversion loss, clipped DC and
    night draw in Wh per step, indexed like the inputs; the inverter
    arguments above are not read. ``battery_inverter_wh`` is the battery
    inverter's AC rating per step, infinite for none, at nominal efficiency
    ``battery_inverter_eff``.
    ``pv_charge_ac`` and ``pv_charge_dc`` are the delivered AC and the DC into
    the inverters, Wh per step, of the PV inverters that may charge the
    battery (ADR 0004 C15); both are empty when every inverter may.

    Nothing is returned: the state the next window and the day-close
    replacement path need is the final step's row of *matrix*. When
    ``vehicle`` is None, the vehicle rows of *matrix* must already be zero, as
    :class:`breos.battery._ResultBuffers` allocates them.

    ``coupling`` and ``vehicle`` are tested as ``is not None`` on the argument
    itself, never through a flag or another name: Numba then leaves the unused
    branch out before it compiles, which takes a third off a first run.
    """
    (battery_energy, pv_origin, grid_origin, soh_fraction, eff_charge, eff_discharge) = state
    (discharge_allowed, reserve_fraction, grid_target_fraction, export_soc_floor, grid_eff, grid_import_cap_wh) = (
        instructions
    )
    (pv_dc_vals, load_vals, temp_vals, curve_rows, ac_derate) = series
    (
        stationary_active,
        nominal_energy_wh,
        max_soc,
        min_soc,
        standby_loss_per_step_wh,
        cap_charge_in_wh,
        cap_discharge_ac_wh,
        cap_stored_wh,
        thermal_resistance_k_per_w,
    ) = battery
    (inv_eff, inv_cap_ac_wh, ac_output_scale, curve_ac, curve_eff, cable_k, night_wh, pow_two) = inverter
    if coupling is not None:
        (
            battery_inverter_wh,
            battery_inverter_eff,
            pv_chain_ac,
            pv_chain_loss,
            pv_chain_clip,
            pv_chain_night,
            pv_charge_ac,
            pv_charge_dc,
        ) = coupling
    (hours_per_step, site_import_cap_w, site_export_cap_w) = site
    # From Wh in a step to W. Steps are an hour or a quarter, so this product is exactly the quotient, and faster.
    steps_per_hour = 1.0 / hours_per_step
    if vehicle is not None:
        (
            vehicle_energy,
            vehicle_pv_origin,
            vehicle_grid_origin,
            vehicle_away_origin,
            vehicle_was_plugged,
            vehicle_soh_fraction,
            vehicle_retired,
            vehicle_mode,
            vehicle_capacity,
            vehicle_target,
            vehicle_ceiling,
            vehicle_floor,
            vehicle_export_floor,
            vehicle_minimum,
            vehicle_rating_wh,
            vehicle_charger_eff,
            vehicle_eff_c,
            vehicle_eff_d,
            vehicle_import_cap_wh,
            vehicle_away_target,
            vehicle_away_power_w,
            vehicle_away_efficiency,
            vehicle_plugged,
            vehicle_countdown,
            vehicle_charge_period,
            vehicle_discharge_period,
            vehicle_charge_ahead,
            vehicle_export_period,
            vehicle_charge_steps,
            vehicle_drive_first,
            vehicle_park_hours,
            vehicle_drive_second,
        ) = vehicle
    # The stationary ledger rows after the vehicle ones are cleared every day.
    # Without a vehicle, the vehicle rows stay as allocated: zero.
    matrix[L_BATTERY_AC_EXPORT:, lo:hi] = 0.0
    if vehicle is not None:
        matrix[R_VEHICLE_PLUGGED : R_VEHICLE_AWAY_ORIGIN_ENERGY_END + 1, lo:hi] = 0.0
        matrix[L_PV_AC_TO_VEHICLE:L_BATTERY_AC_EXPORT, lo:hi] = 0.0
    soh_percent = soh_fraction * 100.0
    # No curve: the battery inverter's and the charger's PVWatts curve.
    flat_ac = flat_eff = None
    if vehicle is not None:
        vehicle_s_max = (
            _battery_inverter_charge(
                min(vehicle_rating_wh, vehicle_import_cap_wh),
                vehicle_rating_wh,
                vehicle_charger_eff,
                pow_two,
                flat_ac,
                flat_eff,
            )
            * vehicle_eff_c
        )
    for i in range(lo, hi):
        if stationary_active:
            # Treat negative model/data artefacts as zero generation, matching the
            # public inverter helper and preventing negative PV from being
            # allocated through the shared PV/battery conversion path.
            pv_dc_power = max(0.0, pv_dc_vals[i] * hours_per_step)  # DC power (Wh) before inverter
            load = load_vals[i] * hours_per_step  # AC Load in Wh
            t_ambient = temp_vals[i]
            t_cell = t_ambient  # default; overridden by thermal model below

            battery_energy_beginning = battery_energy
            pv_origin_beginning = pv_origin
            grid_origin_beginning = grid_origin
            (
                battery_energy,
                pv_origin,
                grid_origin,
                emin,
                emax,
                capacity_window_loss,
                battery_standby_loss,
                pv_window_loss,
                grid_window_loss,
                pv_standby_loss,
                grid_standby_loss,
            ) = _apply_capacity_window(
                nominal_energy_wh,
                soh_fraction,
                max_soc,
                min_soc,
                standby_loss_per_step_wh,
                battery_energy,
                pv_origin,
                grid_origin,
                t_cell,
            )

            # Instructions apply to this step's window. A zero reserve and no
            # target leave the greedy floor, emin, exactly as it is.
            reserve = reserve_fraction[i]
            discharge_floor = emin + reserve * (emax - emin) if reserve > 0.0 else emin
            target = grid_target_fraction[i]
            grid_target_energy = emin + target * (emax - emin) if not math.isnan(target) else math.nan
            if discharge_allowed[i] and reserve == target:
                # A shared period holds the target (ADR 0002 A14): reserve and
                # target are one fraction, so the floor is the target energy
                # itself, one bound on the current window (ADR 0002 A7).
                discharge_floor = grid_target_energy

            # Discharge takes from every origin in proportion to its share before
            # dispatch. One share per step is exact only because a step either
            # charges or discharges, which is checked below.
            energy_before_dispatch = battery_energy
            origin_before_dispatch = pv_origin
            grid_before_dispatch = grid_origin
            origin_fraction = (
                min(1.0, max(0.0, origin_before_dispatch / energy_before_dispatch))
                if energy_before_dispatch > 0.0
                else 0.0
            )
            grid_fraction = (
                min(1.0, max(0.0, grid_before_dispatch / energy_before_dispatch))
                if energy_before_dispatch > 0.0
                else 0.0
            )
            export_floor = math.nan
            if len(export_soc_floor) and not math.isnan(export_soc_floor[i]):
                export_floor = max(discharge_floor, min(emax, emax * (export_soc_floor[i] / max_soc)))
            if coupling is not None:
                (
                    battery_energy,
                    pv_dc_to_battery,
                    pv_dc_to_inverter,
                    pv_dc_curtailed,
                    pv_ac_to_load,
                    pv_ac_export,
                    battery_charge_input,
                    battery_discharge_dc,
                    battery_ac_to_load,
                    battery_charge_loss,
                    battery_discharge_loss,
                    pv_direct_inverter_loss,
                    battery_inverter_loss,
                    grid_import,
                    grid_ac,
                    grid_dc,
                    pv_ac_to_battery,
                    pv_dc_charge,
                    battery_ac_export,
                ) = _dispatch_ac_step(
                    pv_dc_power,
                    pv_chain_ac[i],
                    pv_chain_loss[i],
                    pv_chain_clip[i],
                    pv_chain_night[i],
                    load,
                    battery_energy,
                    emax,
                    eff_charge,
                    eff_discharge,
                    battery_inverter_wh,
                    battery_inverter_eff,
                    cap_charge_in_wh,
                    cap_discharge_ac_wh,
                    cap_stored_wh,
                    pow_two,
                    discharge_allowed[i],
                    discharge_floor,
                    grid_target_energy,
                    grid_import_cap_wh,
                    flat_ac,
                    flat_eff,
                    export_floor,
                    site_export_cap_w * hours_per_step,
                    pv_charge_ac[i] if pv_charge_ac.size > 0 else math.inf,
                )
                pv_charge_conversion_loss = pv_ac_to_battery - pv_dc_charge
            else:
                (
                    battery_energy,
                    pv_dc_to_battery,
                    pv_dc_to_inverter,
                    pv_dc_curtailed,
                    pv_ac_to_load,
                    pv_ac_export,
                    battery_charge_input,
                    battery_discharge_dc,
                    battery_ac_to_load,
                    battery_charge_loss,
                    battery_discharge_loss,
                    pv_direct_inverter_loss,
                    battery_inverter_loss,
                    grid_import,
                    battery_ac_export,
                    grid_ac,
                    grid_dc,
                ) = _dispatch_dc_step(
                    pv_dc_power,
                    load,
                    battery_energy,
                    emax,
                    eff_charge,
                    eff_discharge,
                    inv_eff,
                    cap_charge_in_wh,
                    cap_discharge_ac_wh,
                    _derated_cap(inv_cap_ac_wh, ac_derate[i]),
                    ac_output_scale,
                    cap_stored_wh,
                    pow_two,
                    discharge_allowed[i],
                    discharge_floor,
                    grid_target_energy,
                    grid_eff,
                    grid_import_cap_wh,
                    curve_ac,
                    curve_eff,
                    curve_rows[i],
                    cable_k,
                    inv_cap_ac_wh,
                    export_floor,
                    site_export_cap_w * hours_per_step,
                )
                pv_ac_to_battery = 0.0
                pv_charge_conversion_loss = 0.0
                # The DC PV put into the battery: PV DC itself when DC-coupled.
                pv_dc_charge = pv_dc_to_battery
            if battery_charge_input > 0.0 and battery_discharge_dc > 0.0:
                raise ValueError("a dispatch step both charged and discharged the battery")
            night_consumption = 0.0
            if coupling is not None:
                # Keep the whole draw; the AC step nets PV surplus against it
                # before charging and imports only the remainder (ADR 0004 M9).
                night_consumption = pv_chain_night[i]
            elif night_wh > 0.0 and pv_dc_power <= 0.0 and battery_charge_input <= 0.0 and battery_discharge_dc <= 0.0:
                night_consumption = night_wh
                grid_import += night_consumption
            charge_stored = battery_charge_input * eff_charge
            # Each source's charge adds to its own origin: PV DC to PV, grid to grid.
            pv_charge_stored = pv_dc_charge * eff_charge
            grid_charge_stored = grid_dc * eff_charge
            pv_origin_discharge_dc = battery_discharge_dc * origin_fraction
            pv_origin_battery_ac = battery_ac_to_load * origin_fraction
            pv_origin = max(0.0, origin_before_dispatch - pv_origin_discharge_dc + pv_charge_stored)
            pv_origin = min(pv_origin, battery_energy)
            grid_origin_discharge_dc = battery_discharge_dc * grid_fraction
            grid_origin_battery_ac = battery_ac_to_load * grid_fraction
            grid_origin = max(
                0.0,
                min(grid_before_dispatch - grid_origin_discharge_dc + grid_charge_stored, battery_energy - pv_origin),
            )

            # PV output after clipping and the direct PV inverter loss: AC to load
            # and export plus DC to the battery, with or without an inverter rating.
            pv_production = pv_dc_power - pv_dc_curtailed - pv_direct_inverter_loss
            battery_energy_delta = battery_energy - battery_energy_beginning

            # Compute cell temperature via lumped thermal model
            if thermal_resistance_k_per_w > 0:
                # The ledger is in Wh; convert to W for the thermal calculation
                charge_power_w = battery_charge_input * steps_per_hour
                discharge_power_w = battery_discharge_dc * steps_per_hour
                t_cell = compute_cell_temperature(
                    t_ambient,
                    charge_power_w,
                    discharge_power_w,
                    eff_charge,
                    eff_discharge,
                    thermal_resistance_k_per_w,
                )

            soc_normalized = (battery_energy - emin) / (emax - emin) if (emax - emin) > 0 else 0.0
            soc_normalized = max(0.0, min(1.0, soc_normalized))
            soc_absolute = battery_energy / (nominal_energy_wh * soh_fraction) if soh_fraction > 0 else 0.0
            soc_absolute = max(0.0, min(1.0, soc_absolute))

            matrix[R_PV_DC, i] = pv_dc_power * steps_per_hour
            matrix[R_PV_PRODUCTION, i] = pv_production * steps_per_hour
            matrix[R_LOAD, i] = load * steps_per_hour
            matrix[R_PV_DELTA, i] = (pv_production - load) * steps_per_hour
            matrix[R_GRID_IMPORT, i] = grid_import * steps_per_hour
            matrix[R_BATTERY_ENERGY, i] = battery_energy
            matrix[R_SOC_NORMALIZED, i] = soc_normalized
            matrix[R_SOC_ABSOLUTE, i] = soc_absolute
            matrix[R_SOH, i] = soh_percent
            matrix[R_T_CELL, i] = t_cell
            matrix[R_CHARGE_LOSS, i] = battery_charge_loss * steps_per_hour
            matrix[R_DISCHARGE_LOSS, i] = battery_discharge_loss * steps_per_hour
            matrix[R_BATTERY_ENERGY_BEGIN, i] = battery_energy_beginning
            matrix[R_PV_ORIGIN_BEGIN, i] = pv_origin_beginning
            matrix[R_PV_ORIGIN_END, i] = pv_origin
            matrix[R_GRID_ORIGIN_BEGIN, i] = grid_origin_beginning
            matrix[R_GRID_ORIGIN_END, i] = grid_origin

            matrix[L_PV_DC_TO_BATTERY, i] = pv_dc_to_battery * steps_per_hour
            matrix[L_PV_DC_TO_INVERTER, i] = pv_dc_to_inverter * steps_per_hour
            matrix[L_PV_DC_CURTAILED, i] = pv_dc_curtailed * steps_per_hour
            matrix[L_PV_AC_TO_LOAD, i] = pv_ac_to_load * steps_per_hour
            matrix[L_PV_AC_EXPORT, i] = pv_ac_export * steps_per_hour
            matrix[L_BATTERY_CHARGE_INPUT, i] = battery_charge_input * steps_per_hour
            matrix[L_BATTERY_CHARGE_STORED, i] = charge_stored * steps_per_hour
            matrix[L_GRID_AC_TO_BATTERY, i] = grid_ac * steps_per_hour
            matrix[L_GRID_DC_TO_BATTERY, i] = grid_dc * steps_per_hour
            matrix[L_GRID_CHARGE_CONVERSION_LOSS, i] = (grid_ac - grid_dc) * steps_per_hour
            matrix[L_PV_AC_TO_BATTERY, i] = pv_ac_to_battery * steps_per_hour
            matrix[L_PV_CHARGE_CONVERSION_LOSS, i] = pv_charge_conversion_loss * steps_per_hour
            matrix[L_BATTERY_DISCHARGE_DC, i] = battery_discharge_dc * steps_per_hour
            matrix[L_BATTERY_AC_TO_LOAD, i] = battery_ac_to_load * steps_per_hour
            matrix[L_BATTERY_AC_EXPORT, i] = battery_ac_export * steps_per_hour
            matrix[L_PV_ORIGIN_BATTERY_AC_EXPORT, i] = battery_ac_export * origin_fraction * steps_per_hour
            matrix[L_GRID_ORIGIN_BATTERY_AC_EXPORT, i] = battery_ac_export * grid_fraction * steps_per_hour
            matrix[L_PV_DIRECT_INVERTER_LOSS, i] = pv_direct_inverter_loss * steps_per_hour
            matrix[L_BATTERY_INVERTER_LOSS, i] = battery_inverter_loss * steps_per_hour
            matrix[L_INVERTER_LOSS, i] = (pv_direct_inverter_loss + battery_inverter_loss) * steps_per_hour
            matrix[L_INVERTER_NIGHT_CONSUMPTION, i] = night_consumption * steps_per_hour
            matrix[L_STANDBY_LOSS, i] = battery_standby_loss * steps_per_hour
            matrix[L_CAPACITY_WINDOW_LOSS, i] = capacity_window_loss * steps_per_hour
            matrix[L_REPLACEMENT_ENERGY_REMOVED, i] = 0.0
            matrix[L_REPLACEMENT_ENERGY_ADDED, i] = 0.0
            matrix[L_BATTERY_ENERGY_DELTA, i] = battery_energy_delta * steps_per_hour
            matrix[L_PV_ORIGIN_CHARGE_STORED, i] = pv_charge_stored * steps_per_hour
            matrix[L_PV_ORIGIN_DISCHARGE_DC, i] = pv_origin_discharge_dc * steps_per_hour
            matrix[L_PV_ORIGIN_BATTERY_AC_TO_LOAD, i] = pv_origin_battery_ac * steps_per_hour
            matrix[L_PV_ORIGIN_STANDBY_LOSS, i] = pv_standby_loss * steps_per_hour
            matrix[L_PV_ORIGIN_CAPACITY_WINDOW_LOSS, i] = pv_window_loss * steps_per_hour
            matrix[L_PV_ORIGIN_REPLACEMENT_REMOVED, i] = 0.0
            matrix[L_GRID_ORIGIN_CHARGE_STORED, i] = grid_charge_stored * steps_per_hour
            matrix[L_GRID_ORIGIN_DISCHARGE_DC, i] = grid_origin_discharge_dc * steps_per_hour
            matrix[L_GRID_ORIGIN_BATTERY_AC_TO_LOAD, i] = grid_origin_battery_ac * steps_per_hour
            matrix[L_GRID_ORIGIN_STANDBY_LOSS, i] = grid_standby_loss * steps_per_hour
            matrix[L_GRID_ORIGIN_CAPACITY_WINDOW_LOSS, i] = grid_window_loss * steps_per_hour
            matrix[L_GRID_ORIGIN_REPLACEMENT_REMOVED, i] = 0.0

        if vehicle is not None:
            plugged = vehicle_plugged[i]
            # Boundaries are booked before any home or away operation. The
            # previous plug state is carried across windows and project years.
            if vehicle_was_plugged and not plugged:
                matrix[L_VEHICLE_DEPARTURE_ENERGY, i] = vehicle_energy * steps_per_hour
                shortfall = max(0.0, vehicle_target - vehicle_energy)
                if shortfall > 1e-9 * vehicle_capacity:
                    matrix[L_VEHICLE_DEPARTURE_SHORTFALL, i] = shortfall * steps_per_hour
            elif not vehicle_was_plugged and plugged:
                matrix[L_VEHICLE_ARRIVAL_ENERGY, i] = vehicle_energy * steps_per_hour
            if vehicle_retired:
                # A retired pack serves no trips and accepts no energy at
                # home or away. Availability still books site boundaries.
                if not plugged:
                    matrix[L_VEHICLE_DRIVE_UNSERVED, i] = (
                        vehicle_drive_first[i] + vehicle_drive_second[i]
                    ) * steps_per_hour
            elif plugged:
                before = vehicle_energy
                pv_fraction = vehicle_pv_origin / before if before > 0.0 else 0.0
                grid_fraction = vehicle_grid_origin / before if before > 0.0 else 0.0
                away_fraction = vehicle_away_origin / before if before > 0.0 else 0.0
                surplus = matrix[L_PV_AC_EXPORT, i] * hours_per_step
                imported = matrix[R_GRID_IMPORT, i] * hours_per_step
                stationary_grid = matrix[L_GRID_AC_TO_BATTERY, i] * hours_per_step
                night = matrix[L_INVERTER_NIGHT_CONSUMPTION, i] * hours_per_step
                deficit = max(0.0, imported - stationary_grid - night)
                site_room = max(0.0, vehicle_import_cap_wh - imported)
                # No export beside stationary grid charging (ADR 0010 G2).
                export_step = vehicle_mode == 3 and bool(vehicle_export_period[i]) and stationary_grid <= 0.0
                # Below the tolerance the site is at its limit: a rounding
                # residue is neither room to export nor surplus to store.
                export_room_w = site_export_cap_w - matrix[L_PV_AC_EXPORT, i] - matrix[L_BATTERY_AC_EXPORT, i]
                if abs(export_room_w) <= SITE_LIMIT_TOLERANCE_W:
                    export_room_w = 0.0
                (
                    vehicle_energy,
                    pv_ac,
                    grid_ac_v,
                    dc_in,
                    charge_loss_v,
                    draw,
                    discharge_loss_v,
                    charger_loss_v,
                    ac_out,
                    pv_stored,
                    ac_export,
                ) = _dispatch_vehicle_step(
                    vehicle_energy,
                    surplus,
                    deficit,
                    site_room,
                    vehicle_countdown[i],
                    vehicle_mode,
                    vehicle_target,
                    vehicle_ceiling,
                    vehicle_floor,
                    vehicle_rating_wh,
                    vehicle_charger_eff,
                    vehicle_eff_c,
                    vehicle_eff_d,
                    vehicle_s_max,
                    vehicle_charge_period[i],
                    vehicle_discharge_period[i],
                    vehicle_charge_ahead[i],
                    export_step,
                    vehicle_charge_steps[i] if export_step else 0,
                    vehicle_export_floor,
                    pow_two,
                    flat_ac,
                    flat_eff,
                    max(0.0, export_room_w) * hours_per_step,
                    max(0.0, -export_room_w) * hours_per_step,
                )
                grid_stored = dc_in - charge_loss_v - pv_stored
                pv_draw = draw * pv_fraction
                grid_draw = draw * grid_fraction
                away_draw = draw * away_fraction
                vehicle_pv_origin = min(vehicle_energy, max(0.0, vehicle_pv_origin - pv_draw + pv_stored))
                vehicle_grid_origin = min(
                    vehicle_energy - vehicle_pv_origin, max(0.0, vehicle_grid_origin - grid_draw + grid_stored)
                )
                # Home charging adds no away origin; it is a part of the grid origin.
                vehicle_away_origin = min(vehicle_grid_origin, max(0.0, vehicle_away_origin - away_draw))
                # No arithmetic on an unchanged residual: Q3 also pins signed zeros.
                if pv_ac > 0.0:
                    matrix[L_PV_AC_EXPORT, i] = (surplus - pv_ac) * steps_per_hour
                if grid_ac_v > 0.0 or ac_out > 0.0:
                    matrix[R_GRID_IMPORT, i] = (imported + grid_ac_v - ac_out) * steps_per_hour
                matrix[L_PV_AC_TO_VEHICLE, i] = pv_ac * steps_per_hour
                matrix[L_GRID_AC_TO_VEHICLE, i] = grid_ac_v * steps_per_hour
                matrix[L_VEHICLE_CHARGE_CONVERSION_LOSS, i] = (pv_ac + grid_ac_v - dc_in) * steps_per_hour
                matrix[L_VEHICLE_CHARGE_INPUT, i] = dc_in * steps_per_hour
                matrix[L_VEHICLE_CHARGE_LOSS, i] = charge_loss_v * steps_per_hour
                matrix[L_VEHICLE_DISCHARGE_DC, i] = draw * steps_per_hour
                matrix[L_VEHICLE_DISCHARGE_LOSS, i] = discharge_loss_v * steps_per_hour
                matrix[L_VEHICLE_CHARGER_LOSS, i] = charger_loss_v * steps_per_hour
                matrix[L_VEHICLE_AC_TO_LOAD, i] = ac_out * steps_per_hour
                matrix[L_PV_ORIGIN_VEHICLE_AC_TO_LOAD, i] = (ac_out * pv_fraction) * steps_per_hour
                matrix[L_GRID_ORIGIN_VEHICLE_AC_TO_LOAD, i] = (ac_out * grid_fraction) * steps_per_hour
                matrix[L_PV_ORIGIN_VEHICLE_CHARGE_STORED, i] = pv_stored * steps_per_hour
                matrix[L_GRID_ORIGIN_VEHICLE_CHARGE_STORED, i] = grid_stored * steps_per_hour
                matrix[L_PV_ORIGIN_VEHICLE_DISCHARGE_DC, i] = pv_draw * steps_per_hour
                matrix[L_GRID_ORIGIN_VEHICLE_DISCHARGE_DC, i] = grid_draw * steps_per_hour
                matrix[L_AWAY_ORIGIN_VEHICLE_DISCHARGE_DC, i] = away_draw * steps_per_hour
                matrix[L_AWAY_ORIGIN_VEHICLE_AC_TO_LOAD, i] = (ac_out * away_fraction) * steps_per_hour
                matrix[L_VEHICLE_AC_EXPORT, i] = ac_export * steps_per_hour
                matrix[L_PV_ORIGIN_VEHICLE_AC_EXPORT, i] = (ac_export * pv_fraction) * steps_per_hour
                matrix[L_GRID_ORIGIN_VEHICLE_AC_EXPORT, i] = (ac_export * grid_fraction) * steps_per_hour
                matrix[L_AWAY_ORIGIN_VEHICLE_AC_EXPORT, i] = (ac_export * away_fraction) * steps_per_hour
            else:
                (
                    vehicle_energy,
                    vehicle_pv_origin,
                    vehicle_grid_origin,
                    vehicle_away_origin,
                    drive_served,
                    drive_unserved,
                    away_purchased,
                    away_loss,
                    pv_drive,
                    grid_drive,
                    away_drive,
                ) = _dispatch_vehicle_away_step(
                    vehicle_energy,
                    vehicle_pv_origin,
                    vehicle_grid_origin,
                    vehicle_away_origin,
                    vehicle_minimum,
                    vehicle_drive_first[i],
                    vehicle_park_hours[i],
                    vehicle_drive_second[i],
                    vehicle_away_target,
                    vehicle_away_power_w,
                    vehicle_away_efficiency,
                )
                matrix[L_VEHICLE_DRIVE_ENERGY, i] = drive_served * steps_per_hour
                matrix[L_VEHICLE_DRIVE_UNSERVED, i] = drive_unserved * steps_per_hour
                matrix[L_VEHICLE_AWAY_CHARGE_PURCHASED, i] = away_purchased * steps_per_hour
                matrix[L_VEHICLE_AWAY_CHARGE_LOSS, i] = away_loss * steps_per_hour
                matrix[L_PV_ORIGIN_VEHICLE_DRIVE_ENERGY, i] = pv_drive * steps_per_hour
                matrix[L_GRID_ORIGIN_VEHICLE_DRIVE_ENERGY, i] = grid_drive * steps_per_hour
                matrix[L_AWAY_ORIGIN_VEHICLE_DRIVE_ENERGY, i] = away_drive * steps_per_hour
            vehicle_was_plugged = plugged
            matrix[R_VEHICLE_PLUGGED, i] = 1.0 if plugged else 0.0
            matrix[R_VEHICLE_ENERGY, i] = vehicle_energy if plugged else 0.0
            matrix[R_VEHICLE_ENERGY_ONBOARD, i] = vehicle_energy
            matrix[R_VEHICLE_SOC_ABSOLUTE, i] = vehicle_energy / vehicle_capacity if vehicle_capacity > 0.0 else 0.0
            matrix[R_VEHICLE_SOH, i] = vehicle_soh_fraction
            matrix[R_VEHICLE_PV_ORIGIN_ENERGY_END, i] = vehicle_pv_origin
            matrix[R_VEHICLE_GRID_ORIGIN_ENERGY_END, i] = vehicle_grid_origin
            matrix[R_VEHICLE_AWAY_ORIGIN_ENERGY_END, i] = vehicle_away_origin

        if math.isfinite(site_import_cap_w) or math.isfinite(site_export_cap_w):
            if coupling is not None and pv_charge_dc.size > 0:
                _apply_site_limits(
                    matrix,
                    i,
                    site_import_cap_w,
                    site_export_cap_w,
                    pv_charge_ac[i] * steps_per_hour,
                    pv_charge_dc[i] * steps_per_hour,
                    pv_chain_ac[i] * steps_per_hour,
                )
            else:
                _apply_site_limits(matrix, i, site_import_cap_w, site_export_cap_w)
        matrix[L_NETTED_AT_METER, i] = max(
            0.0,
            min(
                matrix[R_GRID_IMPORT, i],
                matrix[L_PV_AC_EXPORT, i] + matrix[L_BATTERY_AC_EXPORT, i] + matrix[L_VEHICLE_AC_EXPORT, i],
            ),
        )


def _shared_dispatch_day(*arguments: Any) -> None:
    """:func:`_dispatch_day`, for :func:`_dispatch_day_candidates`.

    Numba reuses a compiled helper only between callers with the same options.
    Called through here, the day loop has the options of a planner's pass over
    many days, and the two compile it once.
    """
    _dispatch_day(*arguments)


def _dispatch_day_candidates(
    matrix: np.ndarray,
    lo: int,
    hi: int,
    state: DayState,
    instructions: DayInstructions,
    series: StepSeries,
    battery: BatteryLimits,
    inverter: InverterModel,
    coupling: Optional[AcCoupling],
    site: SiteLimits,
    vehicle: Optional[VehicleDay],
    start_energies: np.ndarray,
    reserve_levels: np.ndarray,
    target_levels: np.ndarray,
    candidate_levels: np.ndarray,
    out_import: np.ndarray,
    out_export: np.ndarray,
    out_discharge: np.ndarray,
    out_unserved: np.ndarray,
    out_end: np.ndarray,
) -> None:
    """Run :func:`_dispatch_day` once per candidate of one planner day.

    The first arguments are :func:`_dispatch_day`'s, as :func:`_day_arguments`
    packs them. Three of their values are not read: ``start_energies`` is each
    candidate's start energy, and ``reserve_levels`` and ``target_levels``
    hold one row of instructions per target level, ``candidate_levels`` naming
    each candidate's row. Every candidate dispatches steps ``[lo, hi)`` of
    *matrix* from scratch, as one call of :func:`_dispatch_day` would, and
    leaves its grid import, PV export, battery DC discharge and unserved load
    rows in row ``c`` of ``out_import``, ``out_export``, ``out_discharge`` and
    ``out_unserved`` (columns ``[0, hi - lo)``) and its end energy in
    ``out_end[c]``.

    One call per planner day instead of one per candidate is the point: the
    day's inputs are packed and handed over once. The day loop is the same
    function, so a candidate costs what it did, bit for bit.
    """
    n = hi - lo
    _, pv_origin, grid_origin, soh_fraction, eff_charge, eff_discharge = state
    discharge_allowed, _, _, export_soc_floor, grid_eff, grid_import_cap_wh = instructions
    for c in range(len(start_energies)):
        level = candidate_levels[c]
        # Written only on a step the site import limit leaves short, so the
        # last candidate's entries would stay.
        matrix[L_SITE_LOAD_UNSERVED, lo:hi] = 0.0
        _shared_dispatch_day(
            matrix,
            lo,
            hi,
            # Plain tuples, as _day_arguments packs them: Numba compiles the day anew for a named one.
            (start_energies[c], pv_origin, grid_origin, soh_fraction, eff_charge, eff_discharge),
            (
                discharge_allowed,
                reserve_levels[level],
                target_levels[level],
                export_soc_floor,
                grid_eff,
                grid_import_cap_wh,
            ),
            series,
            battery,
            inverter,
            coupling,
            site,
            vehicle,
        )
        # Step by step: Numba takes seconds to compile the assignment of a slice.
        for k in range(n):
            out_import[c, k] = matrix[R_GRID_IMPORT, lo + k]
            out_export[c, k] = matrix[L_PV_AC_EXPORT, lo + k]
            out_discharge[c, k] = matrix[L_BATTERY_DISCHARGE_DC, lo + k]
            out_unserved[c, k] = matrix[L_SITE_LOAD_UNSERVED, lo + k]
        out_end[c] = matrix[R_BATTERY_ENERGY, hi - 1]


def _day_state(
    battery_energy_wh: float,
    pv_origin_wh: float,
    grid_origin_wh: float,
    soh_fraction: float,
    eff_charge: float,
    eff_discharge: float,
) -> Tuple[Any, ...]:
    """The :class:`DayState` a day starts from.

    Over a span with no vehicle and no daily controller, this and the day's
    bounds are the only arguments that change from one day to the next, so
    the span packs :func:`_day_arguments` once and replaces them.
    """
    # Built as a plain tuple in DayState's order: this runs once per simulated day.
    return (
        float(battery_energy_wh),
        float(pv_origin_wh),
        float(grid_origin_wh),
        float(soh_fraction),
        float(eff_charge),
        float(eff_discharge),
    )


def _contiguous(values: Optional[np.ndarray]) -> np.ndarray:
    return np.empty(0) if values is None else np.ascontiguousarray(values, dtype=np.float64)


def _vehicle_day(
    vehicle_config: Optional["VehicleConfig"],
    hours_per_step: float,
    import_limit_w: float,
    *,
    vehicle_schedule: Optional["VehicleSchedule"] = None,
    vehicle_energy_wh: float = 0.0,
    vehicle_pv_origin_wh: float = 0.0,
    vehicle_grid_origin_wh: float = 0.0,
    vehicle_away_origin_wh: float = 0.0,
    vehicle_charge_period: Optional[np.ndarray] = None,
    vehicle_discharge_period: Optional[np.ndarray] = None,
    vehicle_charge_ahead: Optional[np.ndarray] = None,
    vehicle_export_period: Optional[np.ndarray] = None,
    vehicle_charge_steps: Optional[np.ndarray] = None,
    grid_import_limit_w: float = math.inf,
    vehicle_was_plugged: bool = True,
    vehicle_soh_fraction: float = 1.0,
    vehicle_retired: bool = False,
) -> Optional[Tuple[Any, ...]]:
    """The :class:`VehicleDay` of a day, or None without a ``vehicle_config``.

    ``import_limit_w`` is the site's and the instructions' import limit;
    ``grid_import_limit_w`` is the charging schedule's own.
    """
    config = vehicle_config
    if config is None:
        return None
    away = cast("Optional[AwayChargingConfig]", config.away_charging)
    capacity_wh = float(config.battery_kwh * 1000.0 * vehicle_soh_fraction)
    return tuple(
        VehicleDay(
            vehicle_energy=float(vehicle_energy_wh),
            vehicle_pv_origin=float(vehicle_pv_origin_wh),
            vehicle_grid_origin=float(vehicle_grid_origin_wh),
            vehicle_away_origin=float(vehicle_away_origin_wh),
            vehicle_was_plugged=bool(vehicle_was_plugged),
            vehicle_soh_fraction=float(vehicle_soh_fraction),
            vehicle_retired=bool(vehicle_retired),
            vehicle_mode={"uncontrolled": 0, "v1g": 1, "v2h": 2, "v2g": 3}[config.mode],
            vehicle_capacity=float(capacity_wh),
            vehicle_target=float(config.departure_soc * capacity_wh),
            vehicle_ceiling=float(config.max_soc * capacity_wh),
            vehicle_floor=float(max(config.min_soc, config.v2h_min_soc or 0.0) * capacity_wh),
            # F_g = v2g_min_soc x capacity (ADR 0010 G2); read only on export steps.
            vehicle_export_floor=float((config.v2g_min_soc or 0.0) * capacity_wh),
            vehicle_minimum=float(config.min_soc * capacity_wh),
            vehicle_rating_wh=float(config.charger_ac_rating_kw * 1000.0 * hours_per_step),
            vehicle_charger_eff=float(config.charger_efficiency),
            vehicle_eff_c=float(config.charge_efficiency),
            vehicle_eff_d=float(config.discharge_efficiency),
            vehicle_import_cap_wh=float(min(grid_import_limit_w, import_limit_w) * hours_per_step),
            vehicle_away_target=0.0 if away is None else float(away.target_soc * capacity_wh),
            vehicle_away_power_w=0.0 if away is None else float(away.power_kw * 1000.0),
            vehicle_away_efficiency=1.0 if away is None else float(away.efficiency),
            vehicle_plugged=_EMPTY_VEHICLE_MASK if vehicle_schedule is None else vehicle_schedule.plugged,
            vehicle_countdown=(
                _EMPTY_VEHICLE_COUNTDOWN if vehicle_schedule is None else vehicle_schedule.steps_to_departure
            ),
            vehicle_charge_period=_EMPTY_VEHICLE_MASK if vehicle_charge_period is None else vehicle_charge_period,
            vehicle_discharge_period=(
                _EMPTY_VEHICLE_MASK if vehicle_discharge_period is None else vehicle_discharge_period
            ),
            vehicle_charge_ahead=_EMPTY_VEHICLE_MASK if vehicle_charge_ahead is None else vehicle_charge_ahead,
            vehicle_export_period=_EMPTY_VEHICLE_MASK if vehicle_export_period is None else vehicle_export_period,
            vehicle_charge_steps=_EMPTY_VEHICLE_COUNTDOWN if vehicle_charge_steps is None else vehicle_charge_steps,
            vehicle_drive_first=_EMPTY_VEHICLE_FLOAT if vehicle_schedule is None else vehicle_schedule.drive_first_wh,
            vehicle_park_hours=_EMPTY_VEHICLE_FLOAT if vehicle_schedule is None else vehicle_schedule.park_hours,
            vehicle_drive_second=_EMPTY_VEHICLE_FLOAT if vehicle_schedule is None else vehicle_schedule.drive_second_wh,
        )
    )


def _day_arguments(
    out: Any,
    pv_dc_vals: np.ndarray,
    load_vals: np.ndarray,
    temp_vals: np.ndarray,
    lo: int,
    hi: int,
    *,
    battery_config: "BatteryConfig",
    battery_soh_decimal: float,
    Battery_Energy_Wh: float,
    Battery_PV_Origin_Energy_Wh: float,
    Battery_Grid_Origin_Energy_Wh: float,
    eff_charge: float,
    eff_discharge: float,
    hours_per_step: float,
    standby_loss_per_step_wh: float,
    cap_wh: float,
    cap_charge_wh: float,
    cap_discharge_wh: float,
    cap_stored_wh: float = math.inf,
    instructions: Optional["DispatchInstructions"] = None,
    ac_derate: Optional[np.ndarray] = None,
    curve_rows: Optional[np.ndarray] = None,
    pv_chain: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    pv_charge_ac: Optional[np.ndarray] = None,
    pv_charge_dc: Optional[np.ndarray] = None,
    stationary_active: bool = True,
    vehicle_config: Optional["VehicleConfig"] = None,
    **vehicle: Any,
) -> Tuple[Any, ...]:
    """Pack one day into the arguments of :func:`_dispatch_day`: the matrix, the day's bounds and its groups.

    Both backends pack through here, so they cannot be handed different
    inputs. Scalars are coerced to ``float`` so the compiled backend always
    sees one signature. ``pow_two`` is 2.0; see :func:`_dc_ac` for why it is
    passed rather than written. ``vehicle`` holds the keywords of
    :func:`_vehicle_day`.

    ``instructions`` covers the whole run, not just this day, since the day
    loop indexes it like the inputs. None means greedy dispatch; a caller
    that packs many days passes one no-op set rather than building one per
    day.

    ``ac_derate`` is the inverter's AC output limit per step as a fraction of
    ``cap_wh``, over the whole run like ``instructions``; None is the full
    rating. ``curve_rows`` is each step's position among the efficiency
    curve's voltage rows, likewise; None holds the conversion's own row.
    ``battery_config.inverter_conversion`` supplies the efficiency curve, the
    AC cable and the night consumption.

    An AC-coupled ``battery_config`` needs ``pv_chain``: the PV inverter's
    AC output, conversion loss, clipped DC and night draw in Wh per step over
    the whole run, as the PV-only path computes them (ADR 0004 C3, M2).
    ``pv_charge_ac`` and ``pv_charge_dc`` come together or not at all.
    Its grid charge passes through the battery inverter, so its instructions
    carry no ``grid_charge_efficiency``; the kernels receive NaN. A
    DC-coupled one takes no chain and needs the efficiency.
    """
    ac_coupled = stationary_active and battery_config.coupling == "ac"
    if (
        stationary_active
        and instructions is not None
        and instructions.grid_charge_efficiency is None
        and not ac_coupled
    ):
        raise ValueError(
            "a DC-coupled battery needs a grid_charge_efficiency in its dispatch instructions; "
            "only an AC-coupled battery converts grid charge in its own inverter"
        )
    if ac_coupled:
        if pv_chain is None:
            raise ValueError("an AC-coupled battery needs the PV inverter's conversion, pv_chain")
        if any(len(array) != len(pv_dc_vals) for array in pv_chain):
            raise ValueError("pv_chain must cover the same steps as pv_dc_vals")
        battery_inverter_wh = (
            math.inf
            if battery_config.battery_inverter_ac_capacity_w is None
            else battery_config.battery_inverter_ac_capacity_w * hours_per_step
        )
        assert battery_config.battery_inverter_efficiency is not None
        coupling = tuple(
            AcCoupling(
                battery_inverter_wh=float(battery_inverter_wh),
                battery_inverter_eff=float(battery_config.battery_inverter_efficiency),
                pv_chain_ac=pv_chain[0],
                pv_chain_loss=pv_chain[1],
                pv_chain_clip=pv_chain[2],
                pv_chain_night=pv_chain[3],
                pv_charge_ac=_contiguous(pv_charge_ac),
                pv_charge_dc=_contiguous(pv_charge_dc),
            )
        )
    else:
        coupling = None
        if stationary_active and pv_chain is not None:
            raise ValueError("pv_chain is for an AC-coupled battery; a hybrid inverter converts PV in the step")
    if instructions is None:
        instructions = DispatchInstructions.noop(len(pv_dc_vals))
    if ac_derate is None:
        ac_derate = np.ones(len(pv_dc_vals))
    conversion = battery_config.conversion
    curve_ac, curve_eff, curve_row, cable_k = conversion.kernel_arguments(hours_per_step)
    if curve_rows is None:
        curve_rows = np.full(len(pv_dc_vals), curve_row)
    grid_import_limit_w = min(instructions.grid_import_limit_w, battery_config.site_import_limit_w)
    return (
        out.matrix,
        lo,
        hi,
        _day_state(
            Battery_Energy_Wh,
            Battery_PV_Origin_Energy_Wh,
            Battery_Grid_Origin_Energy_Wh,
            battery_soh_decimal,
            eff_charge,
            eff_discharge,
        ),
        tuple(
            DayInstructions(
                discharge_allowed=instructions.discharge_allowed,
                reserve_fraction=instructions.reserve_fraction,
                grid_target_fraction=instructions.grid_target_fraction,
                export_soc_floor=(
                    _EMPTY_EXPORT_FLOORS if instructions.export_soc_floor is None else instructions.export_soc_floor
                ),
                grid_eff=(
                    math.nan
                    if instructions.grid_charge_efficiency is None
                    else float(instructions.grid_charge_efficiency)
                ),
                grid_import_cap_wh=float(grid_import_limit_w * hours_per_step),
            )
        ),
        tuple(
            StepSeries(
                pv_dc_vals=pv_dc_vals,
                load_vals=load_vals,
                temp_vals=temp_vals,
                curve_rows=curve_rows,
                ac_derate=ac_derate,
            )
        ),
        tuple(
            BatteryLimits(
                stationary_active=stationary_active,
                nominal_energy_wh=float(battery_config.nominal_energy_wh),
                max_soc=float(battery_config.max_soc),
                min_soc=float(battery_config.min_soc),
                standby_loss_per_step_wh=float(standby_loss_per_step_wh),
                cap_charge_in_wh=float(cap_charge_wh),
                cap_discharge_ac_wh=float(cap_discharge_wh),
                cap_stored_wh=float(cap_stored_wh),
                thermal_resistance_k_per_w=float(battery_config.thermal_resistance_k_per_w or 0.0),
            )
        ),
        tuple(
            InverterModel(
                inv_eff=float(battery_config.inverter_efficiency),
                inv_cap_ac_wh=float(cap_wh),
                ac_output_scale=float(battery_config.ac_output_scale),
                curve_ac=curve_ac,
                curve_eff=curve_eff,
                cable_k=float(cable_k),
                night_wh=float(conversion.night_consumption_w * hours_per_step),
                pow_two=2.0,
            )
        ),
        coupling,
        tuple(
            SiteLimits(
                hours_per_step=float(hours_per_step),
                site_import_cap_w=battery_config.site_import_limit_w,
                site_export_cap_w=battery_config.site_export_limit_w,
            )
        ),
        _vehicle_day(vehicle_config, hours_per_step, grid_import_limit_w, **vehicle),
    )


def _run_packed_python(arguments: Sequence[Any]) -> None:
    """Run :func:`_dispatch_day` as Python on a packing of :func:`_day_arguments`."""
    _dispatch_day(*arguments)


def _dispatch_day_python(out: Any, *args: Any, **state: Any) -> None:
    """Run :func:`_dispatch_day` as Python; the reference backend.

    Takes the arguments of :func:`_day_arguments`.
    """
    _run_packed_python(_day_arguments(out, *args, **state))

"""The native degradation model's kernels.

Cycle aging and resistance growth follow Naumann et al. (2020), Eq. 5-6,
with the LFP coefficients; calendar aging is the Arrhenius power law with
Naumann's parameters or those of Lam et al. (2025). The energy balance
calls them once per daily degradation window (``breos.battery``); the
documented names stay importable from ``breos.battery``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from breos.constants import (
    A_Q,
    A_R,
    B_Q,
    B_R,
    C_DOC_Q,
    C_DOC_R,
    CYCLE_LINEAR_PER_FEC,
    CYCLE_LINEAR_SCALE,
    D_DOC_Q,
    D_DOC_R,
    LAM_EA_J_MOL,
    LAM_EXPONENT_B,
    LAM_K0_FRAC,
    LAM_SOC_EXPONENT_N,
    LFP_LAB_EA_J_MOL,
    LFP_LAB_EXPONENT_B,
    LFP_LAB_HIGH_K0_FRAC,
    LFP_LAB_K0_FRAC,
    LFP_LAB_LOW_K0_FRAC,
    LFP_LAB_SOC_EXPONENT_N,
    LFP_LAB_SOC_FLOOR,
    LFP_LAB_XU_EA_J_MOL,
    LFP_LAB_XU_FAST_SHARE,
    LFP_LAB_XU_FAST_SPEED,
    LFP_LAB_XU_K0,
    LFP_LAB_XU_SOC_EXPONENT_N,
    LFP_LAB_XU_SOC_FLOOR,
    NAUMANN_EA_J_MOL,
    NAUMANN_EA_R_J_MOL,
    NAUMANN_EXPONENT_B,
    NAUMANN_EXPONENT_B_R,
    NAUMANN_K0_PERCENT,
    NAUMANN_K0_R_PERCENT,
    NAUMANN_LAM_FIELD_CALIBRATED_EA_J_MOL,
    NAUMANN_LAM_FIELD_CALIBRATED_EXPONENT_B,
    NAUMANN_LAM_FIELD_CALIBRATED_K0_FRAC,
    NAUMANN_LAM_FIELD_CALIBRATED_SOC_EXPONENT_N,
    NAUMANN_LAM_FIELD_CALIBRATED_V2_EA_J_MOL,
    NAUMANN_LAM_FIELD_CALIBRATED_V2_EXPONENT_B,
    NAUMANN_LAM_FIELD_CALIBRATED_V2_K0_FRAC,
    NAUMANN_LAM_FIELD_CALIBRATED_V2_SOC_EXPONENT_N,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_EA_J_MOL,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_EXPONENT_B,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_HIGH_K0_FRAC,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_K0_FRAC,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_LOW_K0_FRAC,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_SOC_EXPONENT_N,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_SOC_FLOOR,
    NAUMANN_SOC_EXPONENT_N,
    NAUMANN_SOC_EXPONENT_N_R,
    R_GAS,
    RESISTANCE_FADE_MIN_EFFICIENCY,
    T_REF_K,
    Z_Q,
    Z_R,
)

# k0, activation energy (J/mol), time exponent b, SOC exponent n, SOC floor, and
# the fast share and fast speed of Xu's equation, both 0.0 for the power law.
CalendarParameters = Tuple[float, float, float, float, float, float, float]
# Naumann's A, B, C_DOC, D_DOC, the FEC exponent Z, the cube's exponent, and the
# linear term per FEC, 0.0 in his law.
CycleCoefficients = Tuple[float, float, float, float, float, float, float]

_FIELD_CALIBRATED_V1 = (
    NAUMANN_LAM_FIELD_CALIBRATED_K0_FRAC,
    NAUMANN_LAM_FIELD_CALIBRATED_EA_J_MOL,
    NAUMANN_LAM_FIELD_CALIBRATED_EXPONENT_B,
    NAUMANN_LAM_FIELD_CALIBRATED_SOC_EXPONENT_N,
    0.0,
    0.0,
    0.0,
)
_V3_SHAPE = (
    NAUMANN_LAM_FIELD_CALIBRATED_V3_EA_J_MOL,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_EXPONENT_B,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_SOC_EXPONENT_N,
    NAUMANN_LAM_FIELD_CALIBRATED_V3_SOC_FLOOR,
    0.0,
    0.0,
)
_LFP_LAB_SHAPE = (LFP_LAB_EA_J_MOL, LFP_LAB_EXPONENT_B, LFP_LAB_SOC_EXPONENT_N, LFP_LAB_SOC_FLOOR, 0.0, 0.0)
# Each calendar model's parameters. The keys are the configurable names
# (breos.app_config.CALENDAR_MODELS).
CALENDAR_PARAMETERS: Mapping[str, CalendarParameters] = {
    # Naumann's laboratory calendar fit, with an assumed SOC power law for the
    # published cubic.
    "naumann": (
        NAUMANN_K0_PERCENT / 100.0,
        NAUMANN_EA_J_MOL,
        NAUMANN_EXPONENT_B,
        NAUMANN_SOC_EXPONENT_N,
        0.0,
        0.0,
        0.0,
    ),
    # The laboratory calendar fit of Lam 2025.
    "naumann_lam": (LAM_K0_FRAC, LAM_EA_J_MOL, LAM_EXPONENT_B, LAM_SOC_EXPONENT_N, 0.0, 0.0, 0.0),
    # The v1 field-calibrated fit, under its own name and the unversioned one.
    "naumann_lam_field_calibrated": _FIELD_CALIBRATED_V1,
    "naumann_lam_field_calibrated_v1": _FIELD_CALIBRATED_V1,
    # The v2 field-calibrated fit, the default in 0.9 and 0.10: Lam's Ea and n fixed, k0 and b fitted.
    "naumann_lam_field_calibrated_v2": (
        NAUMANN_LAM_FIELD_CALIBRATED_V2_K0_FRAC,
        NAUMANN_LAM_FIELD_CALIBRATED_V2_EA_J_MOL,
        NAUMANN_LAM_FIELD_CALIBRATED_V2_EXPONENT_B,
        NAUMANN_LAM_FIELD_CALIBRATED_V2_SOC_EXPONENT_N,
        0.0,
        0.0,
        0.0,
    ),
    # The v3 fit, the default: laboratory storage tests and the home systems of v2 together.
    "naumann_lam_field_calibrated_v3": (NAUMANN_LAM_FIELD_CALIBRATED_V3_K0_FRAC, *_V3_SHAPE),
    # v3 with the rate of the slowest and of the fastest of its five homes.
    "naumann_lam_field_calibrated_v3_low": (NAUMANN_LAM_FIELD_CALIBRATED_V3_LOW_K0_FRAC, *_V3_SHAPE),
    "naumann_lam_field_calibrated_v3_high": (NAUMANN_LAM_FIELD_CALIBRATED_V3_HIGH_K0_FRAC, *_V3_SHAPE),
    # The fit to laboratory storage tests of three LFP cell types: the central
    # rate, and the slowest and the fastest cell type.
    "lfp_lab": (LFP_LAB_K0_FRAC, *_LFP_LAB_SHAPE),
    "lfp_lab_low": (LFP_LAB_LOW_K0_FRAC, *_LFP_LAB_SHAPE),
    "lfp_lab_high": (LFP_LAB_HIGH_K0_FRAC, *_LFP_LAB_SHAPE),
    # Xu's equation fitted to the same tests.
    "lfp_lab_xu": (
        LFP_LAB_XU_K0,
        LFP_LAB_XU_EA_J_MOL,
        1.0,
        LFP_LAB_XU_SOC_EXPONENT_N,
        LFP_LAB_XU_SOC_FLOOR,
        LFP_LAB_XU_FAST_SHARE,
        LFP_LAB_XU_FAST_SPEED,
    ),
}

# Cycles shallower than 1 % of SOC do not age the native model. The limit sits
# 1e-9 lower, so that rounding does not decide whether a cycle of 1 % counts.
MIN_CYCLE_DOC = 0.01 - 1e-9

_CAPACITY_CYCLE_COEFFICIENTS = (A_Q, B_Q, C_DOC_Q, D_DOC_Q, Z_Q, 3.0, 0.0)
# Each cycle model's capacity coefficients; the keys are the configurable names.
CYCLE_PARAMETERS: Mapping[str, CycleCoefficients] = {
    "naumann": _CAPACITY_CYCLE_COEFFICIENTS,
    # Every cycle ages per unit of energy like a full one: the depth factor is its value at full depth.
    "naumann_throughput": (A_Q, B_Q, 0.0, C_DOC_Q * (1.0 - 0.6) ** 3 + D_DOC_Q, Z_Q, 3.0, 0.0),
    "naumann_linear": (
        A_Q * CYCLE_LINEAR_SCALE,
        B_Q * CYCLE_LINEAR_SCALE,
        C_DOC_Q,
        D_DOC_Q,
        Z_Q,
        3.0,
        CYCLE_LINEAR_PER_FEC,
    ),
}
# Resistance growth always follows Naumann.
_RESISTANCE_CYCLE_COEFFICIENTS = (A_R, B_R, C_DOC_R, D_DOC_R, Z_R, 3.0, 0.0)
# The resistance calendar parameters, in CALENDAR_PARAMETERS' order.
_RESISTANCE_CALENDAR_PARAMETERS = (
    NAUMANN_K0_R_PERCENT / 100.0,
    NAUMANN_EA_R_J_MOL,
    NAUMANN_EXPONENT_B_R,
    NAUMANN_SOC_EXPONENT_N_R,
    0.0,
    0.0,
    0.0,
)


def _get_degradation_params(model: str) -> CalendarParameters:
    """A calendar model's row of :data:`CALENDAR_PARAMETERS`; case and hyphens are ignored."""
    params = CALENDAR_PARAMETERS.get(model.lower().replace("-", "_"))
    if params is None:
        raise ValueError(f"Unknown calendar model: {model}. Use one of: {', '.join(CALENDAR_PARAMETERS)}.")
    return params


def check_carried_calendar_model(state: Mapping[str, Any], calendar_model: str, owner: str) -> None:
    """Refuse a carried native state whose calendar model has other parameters than ``calendar_model``.

    Names are compared by parameters, so the unversioned field-calibrated name
    and ``_v1`` match. A state without the key (saved before 0.9.0) is accepted,
    except by a model that counts reference seconds: its seconds are the pack's age.
    """
    carried = state.get("calendar_model")
    if carried is None and counts_reference_seconds(calendar_model) and state.get("cumulative_calendar_seconds"):
        raise ValueError(
            f"{owner} calendar model {calendar_model!r} cannot continue a state that does not name its calendar model"
        )
    if carried is not None and _get_degradation_params(str(carried)) != _get_degradation_params(calendar_model):
        raise ValueError(
            f"{owner} calendar model {calendar_model!r} differs from the carried state's {carried!r}; "
            f"set calendar_model to the one the state was saved with"
        )


def counts_reference_seconds(model: str) -> bool:
    """Whether the calendar model counts seconds at 25 °C and full charge instead of the pack's age."""
    return _get_degradation_params(model)[-1] > 0.0


def check_resistance_fade_model(calendar_model: str, enable_resistance_fade: bool) -> None:
    """Refuse resistance fade with a calendar model that does not count the pack's age, which it needs."""
    if enable_resistance_fade and counts_reference_seconds(calendar_model):
        raise ValueError(f"calendar_model={calendar_model!r} cannot be combined with enable_resistance_fade")


def cycle_coefficients(model: str) -> CycleCoefficients:
    """A cycle model's row of :data:`CYCLE_PARAMETERS`; case and hyphens are ignored."""
    coefficients = CYCLE_PARAMETERS.get(model.lower().replace("-", "_"))
    if coefficients is None:
        raise ValueError(f"Unknown cycle model: {model}. Use one of: {', '.join(CYCLE_PARAMETERS)}.")
    return coefficients


def check_carried_cycle_model(state: Mapping[str, Any], cycle_model: str, owner: str) -> None:
    """Refuse a carried native state aged with another cycle model; a state without the key used Naumann's."""
    carried = str(state.get("cycle_model", "naumann"))
    if cycle_coefficients(carried) != cycle_coefficients(cycle_model):
        raise ValueError(
            f"{owner} cycle model {cycle_model!r} differs from the carried state's {carried!r}; "
            f"set cycle_model to the one the state was saved with"
        )


def _one_cycle_fade(
    doc: float,
    count: float,
    mean_c_rate: float,
    fec_cum: float,
    min_doc_fraction: float,
    coefficients: CycleCoefficients,
) -> Tuple[float, float]:
    """One cycle's fade (fraction) from ``fec_cum`` FEC, and the FEC after it; see :func:`_cycle_fade`.

    The cube's exponent, 3.0, is passed, so that
    compiled code calls the same C function as Python instead of multiplying
    the cube out, which rounds differently.
    """
    a, b, c_doc, d_doc, z, cube, linear = coefficients
    doc = max(0.0, min(1.0, doc))
    if doc < min_doc_fraction:
        return 0.0, fec_cum
    # Energy throughput in FEC; a rainflow count is 1.0 for a full cycle and 0.5 for a half.
    fec_new = fec_cum + doc * count
    k_c = max(0.0, a * mean_c_rate + b)
    k_doc = max(0.0, c_doc * (doc - 0.6) ** cube + d_doc)
    growth = fec_new**z - fec_cum**z + linear * (fec_new - fec_cum)
    return k_c * k_doc * growth / 100.0, fec_new


def _cycle_fade(
    cycles: Sequence[Mapping[str, Any]],
    fec_cum: float,
    min_doc_fraction: float,
    coefficients: CycleCoefficients,
) -> Tuple[float, float]:
    """Cycle aging over ``cycles`` from ``fec_cum`` FEC: the fade (fraction) and the FEC after them.

    The differential form of Naumann's Eq. 5-6: each cycle adds
    ``kC * kDOC * (FEC_new^Z - FEC_old^Z)`` percent, plus the linear term of
    the cycle models that have one.
    """
    fade = 0.0
    for cyc in cycles:
        # A cycle this shallow needs no other field.
        if max(0.0, min(1.0, cyc["doc"])) < min_doc_fraction:
            continue
        step, fec_cum = _one_cycle_fade(
            cyc["doc"], cyc["count"], cyc["mean_c_rate"], fec_cum, min_doc_fraction, coefficients
        )
        fade += step
    return fade, fec_cum


def _calendar_fade(
    parameters: CalendarParameters,
    t_cell_c: float,
    cumulative_seconds: float,
    dt_seconds: float,
    mean_soc_absolute: float,
) -> Tuple[float, float]:
    """One calendar step: the fade (fraction) over ``dt_seconds``, and the seconds after it.

    The Arrhenius power law is
    ``k0 * Arr(T) * ((t + dt)^b - t^b) * (floor + (1 - floor) * SOC^n)``, with ``Arr`` relative to 25 °C.
    Xu's equation, with a fast speed above 0, counts its seconds at 25 °C and
    full charge: a second at half the stress adds half a second.
    """
    k0_frac, activation_energy, time_exponent, soc_exponent, soc_floor, fast_share, fast_speed = parameters
    t_k = t_cell_c + 273.15
    arr_factor = math.exp(-activation_energy / R_GAS * (1.0 / t_k - 1.0 / T_REF_K))
    if fast_speed > 0.0:
        stress = soc_floor + (1.0 - soc_floor) * max(0.0, mean_soc_absolute) ** soc_exponent
        reference_seconds = cumulative_seconds + dt_seconds * arr_factor * stress
        f_old, f_new = k0_frac * cumulative_seconds, k0_frac * reference_seconds
        fast = math.exp(-fast_speed * f_old) - math.exp(-fast_speed * f_new)
        slow = math.exp(-f_old) - math.exp(-f_new)
        return fast_share * fast + (1.0 - fast_share) * slow, reference_seconds
    t_new = cumulative_seconds + dt_seconds
    term_old = math.pow(cumulative_seconds, time_exponent) if cumulative_seconds > 0 else 0.0
    delta_time = math.pow(t_new, time_exponent) - term_old
    soc_stress = soc_floor + (1.0 - soc_floor) * max(0.0, mean_soc_absolute) ** soc_exponent
    return k0_frac * arr_factor * delta_time * soc_stress, t_new


def update_battery_resistance_cyclewise(
    resistance_growth: float,
    cycles: Sequence[Mapping[str, Any]],
    fec_cum: float,
    min_DoD_fraction: float = MIN_CYCLE_DOC,
) -> Tuple[float, float]:
    """
    Calculate cycle-induced resistance growth using Naumann's model.

    Uses the same differential form as capacity fade but with resistance
    parameters (A_R, B_R, C_DOC_R, D_DOC_R, Z_R, 3.0).

    Args:
        resistance_growth: Current cumulative resistance growth (fraction, e.g. 0.05 = 5%)
        cycles: Rainflow cycle dicts, each with ``doc`` (depth, fraction),
            ``count`` (1.0 for a full cycle, 0.5 for a half) and
            ``mean_c_rate``
        fec_cum: Cumulative FEC at start of this period
        min_DoD_fraction: Minimum DOC to count

    Returns:
        Tuple of (new_resistance_growth, delta_resistance_growth)
    """
    delta_R, _fec = _cycle_fade(cycles, fec_cum, min_DoD_fraction, _RESISTANCE_CYCLE_COEFFICIENTS)
    return resistance_growth + delta_R, delta_R


def update_battery_resistance_calendar(
    resistance_growth: float,
    T_cell_C: float,
    cumulative_cal_seconds: float,
    dt_days: float = 1.0,
    mean_soc_absolute: float = 0.5,
) -> Tuple[float, float]:
    """
    Calculate calendar-induced resistance growth using Naumann's model.

    Same Arrhenius + power-law structure as calendar capacity fade,
    but with resistance-specific parameters (see ``breos.constants``).

    Args:
        resistance_growth: Current cumulative resistance growth (fraction)
        T_cell_C: Cell temperature (C)
        cumulative_cal_seconds: Total elapsed calendar seconds
        dt_days: Time step in days
        mean_soc_absolute: Mean absolute SOC during period

    Returns:
        Tuple of (new_resistance_growth, delta_resistance_growth)
    """
    dt_seconds = dt_days * 86400.0
    if dt_seconds <= 0:
        return resistance_growth, 0.0
    dR_fraction, _t_new = _calendar_fade(
        _RESISTANCE_CALENDAR_PARAMETERS, T_cell_C, cumulative_cal_seconds, dt_seconds, mean_soc_absolute
    )
    return resistance_growth + dR_fraction, dR_fraction


def resistance_to_efficiency(
    resistance_growth: float,
    base_charge_eff: float,
    base_discharge_eff: float,
) -> Tuple[float, float]:
    """
    Convert resistance growth to effective charge/discharge efficiencies.

    Ohmic loss is proportional to internal resistance, so each one-way loss
    grows with it:

    eff_new = 1 - (1 - eff_base) * (1 + resistance_growth)

    The whole baseline loss is treated as ohmic. Part of it is conversion
    loss that does not grow with the cell's resistance, so this is an upper
    bound on the efficiency loss. The positive floor for each direction is
    the smaller of its baseline efficiency and ``RESISTANCE_FADE_MIN_EFFICIENCY``.

    Args:
        resistance_growth: Relative resistance growth (fraction, 0=new cell)
        base_charge_eff: Baseline charge efficiency
        base_discharge_eff: Baseline discharge efficiency

    Returns:
        Tuple of (effective_charge_eff, effective_discharge_eff)
    """
    if resistance_growth <= 0:
        return base_charge_eff, base_discharge_eff

    scale = 1.0 + resistance_growth
    return (
        min(base_charge_eff, max(RESISTANCE_FADE_MIN_EFFICIENCY, 1.0 - (1.0 - base_charge_eff) * scale)),
        min(base_discharge_eff, max(RESISTANCE_FADE_MIN_EFFICIENCY, 1.0 - (1.0 - base_discharge_eff) * scale)),
    )


def _update_battery_soh_from_cycles(
    soh_start_fraction: float,
    cycles: List[Dict],
    *,
    fec_cum: float = 0.0,
    min_DoD_fraction: float = MIN_CYCLE_DOC,
    coefficients: CycleCoefficients = _CAPACITY_CYCLE_COEFFICIENTS,
) -> Tuple[float, float, float]:
    qloss_cycle_fraction, fec_cum = _cycle_fade(cycles, fec_cum, min_DoD_fraction, coefficients)
    return max(0.0, soh_start_fraction - qloss_cycle_fraction), qloss_cycle_fraction, fec_cum


def update_battery_soh_calendar(
    soh_start_fraction: float,
    k0_frac: float,
    Ea: float,
    n: float,
    cal_b: float,
    T_cell_C: float = 25.0,
    cumulative_cal_seconds: float = 0.0,
    dt_days: float = 1.0,
    mean_soc_absolute: float = 0.5,
    soc_floor: float = 0.0,
) -> Tuple[float, float, float]:
    """
    Generalized calendar aging using power law physics (Naumann / Lam 2025).

    dSOH = k0_frac * Arr * ((t+dt)^b - t^b) * SOC_stress, with
    SOC_stress = soc_floor + (1 - soc_floor) * SOC^n

    Args:
        soh_start_fraction: Starting SOH as fraction
        k0_frac: Rate constant (fraction per second^b)
        Ea: Activation energy (J/mol)
        n: SOC exponent
        cal_b: Time exponent (0.5 for sqrt-time, 0.75 for Lam)
        T_cell_C: Cell temperature (°C)
        cumulative_cal_seconds: Total elapsed seconds
        dt_days: Time step in days
        mean_soc_absolute: Mean SOC during period
        soc_floor: Share of the ageing at full charge that remains at 0 % SOC

    Returns:
        Tuple of (soh_after, dsoh_fraction, new_cumulative_seconds)
    """
    dt_seconds = dt_days * 86400.0
    if dt_seconds <= 0:
        return soh_start_fraction, 0.0, cumulative_cal_seconds
    d_soh_fraction, t_new = _calendar_fade(
        (k0_frac, Ea, cal_b, n, soc_floor, 0.0, 0.0), T_cell_C, cumulative_cal_seconds, dt_seconds, mean_soc_absolute
    )
    return max(0.0, soh_start_fraction - d_soh_fraction), d_soh_fraction, t_new

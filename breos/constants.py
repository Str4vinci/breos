"""
Physical and model constants for battery degradation models.
"""

import math

R_GAS = 8.31446261815324  # J/(mol*K)

# Reference temperature for calendar aging (25°C)
T_REF_K = 25.0 + 273.15

# === Naumann parameters: calendar 2018 (Table 7), cycle 2020 (Table 6) ===
# Capacity fade
NAUMANN_K0_PERCENT = 0.0012571  # % per sqrt(second) at 25°C, SOC=1.0
NAUMANN_EA_J_MOL = 17126.0  # Activation Energy in J/mol
NAUMANN_EXPONENT_B = 0.5  # Time exponent (Square-root time)
NAUMANN_SOC_EXPONENT_N = 0.75  # SOC exponent; assumed, Naumann 2018 (Table 7) fits a cubic

# Cycle aging parameters (Naumann Eq. 5-10)
A_Q = 0.0630
B_Q = 0.0971
C_DOC_Q = 4.0253
D_DOC_Q = 1.0923
Z_Q = 0.5

A_R = 0.0020
B_R = 0.0021
C_DOC_R = 6.8477
D_DOC_R = 0.91882
Z_R = 1.0

# Calendar resistance fade parameters. Their source is not recorded: they are
# not the fit of Naumann 2018 (Table 7), which is linear in time with an
# activation energy of 71.8 kJ/mol.
NAUMANN_K0_R_PERCENT = 0.0010483  # % per sqrt(second) at 25°C, SOC=1.0
NAUMANN_EA_R_J_MOL = 14406.0  # Activation Energy for resistance (J/mol)
NAUMANN_EXPONENT_B_R = 0.5  # Time exponent (same sqrt-time as capacity)
NAUMANN_SOC_EXPONENT_N_R = 0.75  # SOC exponent for resistance

# Lowest one-way efficiency resistance fade can give; the dispatch divides by it.
RESISTANCE_FADE_MIN_EFFICIENCY = 0.01

# === Lam 2025 Parameters (Derived for LFP, lab conditions) ===
# k0 derived from Lam Fig 3A (0.135% loss per week^0.75) and converted to seconds.
# (0.00135 / (604800^0.75))
LAM_K0_FRAC = 6.17e-8  # Fraction loss per second^0.75 at 25°C, SOC=1.0
LAM_EA_J_MOL = 38500.0  # Activation Energy (0.4 eV converted to J/mol)
LAM_EXPONENT_B = 0.75  # Time exponent (Based on Lam Fig 5A LFP cluster)
LAM_SOC_EXPONENT_N = 0.75  # Assumed, the same as NAUMANN_SOC_EXPONENT_N

# === Laboratory storage fit, three LFP cell types ===
# One power law fitted to the storage tests of Lam et al. (2025), two cell types
# for up to 7.8 years at 24 °C and 4.3 at 45 °C, and of Naumann et al. (2018), one cell
# type for up to 2.4 years at 0 to 40 °C. The capacity lost to the check-up cycles
# is counted with Naumann's cycle law. Ea, b and the SOC response are shared; k0
# is the cell type's own. The central k0 is the geometric mean of the two
# manufacturers; low and high are the slowest and the fastest cell type.
# SOC stress = floor + (1 - floor) * SOC^n.
LFP_LAB_K0_FRAC = 7.2773e-08
LFP_LAB_LOW_K0_FRAC = 6.6210e-08
LFP_LAB_HIGH_K0_FRAC = 8.7775e-08
LFP_LAB_EA_J_MOL = 40660.0
LFP_LAB_EXPONENT_B = 0.7434
LFP_LAB_SOC_EXPONENT_N = 0.504
LFP_LAB_SOC_FLOOR = 0.0473

# === The equation of Xu et al. (2018) on the same laboratory tests ===
# Loss = 1 - a*exp(-B*f) - (1 - a)*exp(-f): a share `a` is lost fast, the rest
# at a constant rate. f grows with time, temperature and state of charge. Xu's
# published numbers are for an LMO cell and are not used; these are fitted to the
# tests above. k0 is per second at 25 °C and full charge.
LFP_LAB_XU_K0 = 3.8171e-10
LFP_LAB_XU_EA_J_MOL = 55598.0
LFP_LAB_XU_SOC_EXPONENT_N = 0.7226
LFP_LAB_XU_SOC_FLOOR = 0.0541
LFP_LAB_XU_FAST_SHARE = 0.04499
LFP_LAB_XU_FAST_SPEED = 30.97

# === Naumann's cycle law with another loss over full equivalent cycles (FEC) ===
# scale * (sqrt(FEC) + linear * FEC) instead of sqrt(FEC), fitted to 100 and
# 180 Ah cells of two data sets up to 1600 FEC. Seven data sets together, up to
# 3700 FEC, do not show the linear part: it is a pessimistic check.
CYCLE_LINEAR_SCALE = 0.46
CYCLE_LINEAR_PER_FEC = 0.0316

# === Naumann + Lam field-calibrated parameters v1 (15-min) ===
# Selected by "naumann_lam_field_calibrated_v1" and the unversioned
# "naumann_lam_field_calibrated", which stays v1 so that older configs give
# the same results. The default until 0.9.0.
# Re-run on 2026-04-12 against the effective 5-system Zenodo LFP field set
# (systems 14, 15, 17, 20, 21) using the finalized validation pipeline.
# Mean RMSE = 4.40pp on the full calibration fit; LOO mean CV RMSE = 6.0pp.
NAUMANN_LAM_FIELD_CALIBRATED_K0_FRAC = 8.019530e-08
NAUMANN_LAM_FIELD_CALIBRATED_EA_J_MOL = 11876.09
NAUMANN_LAM_FIELD_CALIBRATED_EXPONENT_B = 0.7701374
NAUMANN_LAM_FIELD_CALIBRATED_SOC_EXPONENT_N = 0.1010299

# === Naumann + Lam field-calibrated parameters v2 (15-min) ===
# Revalidation on 2026-06-12, Variant C2: Ea and n fixed to Lam lab defaults,
# fitting only k0_frac and cal_b against the Zenodo LFP field set.
# Full-fit RMSE = 4.65pp; LOO mean CV RMSE = 5.49pp; pooled LOO RMSE = 5.61pp.
# The default in 0.9 and 0.10: v1's fitted Ea and n made ageing almost insensitive
# to temperature and state of charge.
NAUMANN_LAM_FIELD_CALIBRATED_V2_K0_FRAC = 3.6244128958919006e-07
NAUMANN_LAM_FIELD_CALIBRATED_V2_EA_J_MOL = LAM_EA_J_MOL
NAUMANN_LAM_FIELD_CALIBRATED_V2_EXPONENT_B = 0.7108636007561147
NAUMANN_LAM_FIELD_CALIBRATED_V2_SOC_EXPONENT_N = LAM_SOC_EXPONENT_N

# === Naumann + Lam field-calibrated parameters v3 (default) ===
# The laboratory storage tests of the lfp_lab models and the capacity tests of the
# same five home systems as v2, fitted together with equal weight. The homes set
# the rate. Corrected against v2: the batteries' ages count from the installation,
# the last test of system 14 is read again, and the last tests of systems 20 and 21
# are lower limits, because both delivered more in normal use.
# SOC stress = floor + (1 - floor) * SOC^n.
NAUMANN_LAM_FIELD_CALIBRATED_V3_K0_FRAC = 1.7574e-07
# The same law with the rate fitted to one home alone, tests as measured: the
# slowest and the fastest of the five (0.80 and 1.27 times v3).
NAUMANN_LAM_FIELD_CALIBRATED_V3_LOW_K0_FRAC = 0.80 * NAUMANN_LAM_FIELD_CALIBRATED_V3_K0_FRAC
NAUMANN_LAM_FIELD_CALIBRATED_V3_HIGH_K0_FRAC = 1.27 * NAUMANN_LAM_FIELD_CALIBRATED_V3_K0_FRAC
NAUMANN_LAM_FIELD_CALIBRATED_V3_EA_J_MOL = 39414.0
NAUMANN_LAM_FIELD_CALIBRATED_V3_EXPONENT_B = 0.71633
NAUMANN_LAM_FIELD_CALIBRATED_V3_SOC_EXPONENT_N = 0.5948
NAUMANN_LAM_FIELD_CALIBRATED_V3_SOC_FLOOR = 0.0385

# Default battery parameters
# For 95% round-trip efficiency, use sqrt(0.95) ≈ 0.9747 for each direction
_ROUND_TRIP_EFFICIENCY = 0.95
DEFAULT_CHARGE_EFFICIENCY = math.sqrt(_ROUND_TRIP_EFFICIENCY)  # ~0.9747
DEFAULT_DISCHARGE_EFFICIENCY = math.sqrt(_ROUND_TRIP_EFFICIENCY)  # ~0.9747
DEFAULT_STANDBY_LOSS_WH = 5.0
DEFAULT_MAX_SOC = 0.90  # LFP long-life window (10-90%); use 1.0 for max performance
DEFAULT_MIN_SOC = 0.10  # LFP long-life window
DEFAULT_EOL_PERCENTAGE = 0.70  # Replace the battery when its SOH falls to 70% of nominal capacity

# === LFP Temperature-Capacity Derating ===
# Piecewise-linear approximation for LFP usable capacity vs. temperature.
# Based on typical LFP characterisation data (Hesse et al. 2017; manufacturer datasheets).
# At residential discharge rates (0.1–0.3C), LFP is relatively temperature-stable:
#   25°C → 100% (reference), 0°C → ~95%, -10°C → ~85%
LFP_CAP_DERATE_PER_C_MODERATE = 0.002  # fraction/°C below 25°C (down to 0°C)
LFP_CAP_DERATE_PER_C_COLD = 0.010  # fraction/°C below 0°C  (steeper derating)

# === Lumped Thermal Model ===
# Quasi-steady-state thermal resistance from pack to ambient.
# 0.05 K/W gives ~1-3°C rise above ambient during typical 0.3C charging
# of a 5 kWh home pack. Heat loss grows with the pack, and so does the
# surface that sheds it, so BatteryConfig scales the default inversely
# with nominal capacity: 0.05 K/W x 5 kWh / capacity. A fixed 0.05 K/W
# put a 60 MWh pack thousands of kelvin above ambient (#492).
DEFAULT_THERMAL_RESISTANCE_K_PER_W = 0.05  # K per W of heat dissipation, for the reference pack
THERMAL_RESISTANCE_REFERENCE_PACK_KWH = 5.0  # pack size the default resistance describes

# === Indoor Temperature Model ===
# Residential batteries are installed indoors (garage, utility room) where
# building thermal mass buffers outdoor temperature extremes.
# T_indoor = clamp(alpha * T_outdoor + (1 - alpha) * T_setpoint, floor, ceiling)
DEFAULT_INDOOR_MODEL_ENABLED = True  # Apply indoor buffering by default
DEFAULT_INDOOR_SETPOINT_C = 22.0  # Indoor comfort midpoint (°C)
DEFAULT_INDOOR_COUPLING_ALPHA = 0.3  # Outdoor influence (0=fully insulated, 1=outdoor)
DEFAULT_INDOOR_FLOOR_C = 15.0  # Min indoor temp — even unheated garage in mild climate
DEFAULT_INDOOR_CEILING_C = 35.0  # Max indoor temp — summer heat buildup

# What a battery whose end-of-life replacement is skipped does next (ADR 0003
# E12): stays in service below its threshold, or is switched off.
SKIPPED_REPLACEMENT_ACTIONS = ("keep", "retire")
# How an end-of-life replacement is decided: on the health threshold alone,
# or on the NPV of replacing, keeping and retiring (ADR 0003 E14).
REPLACEMENT_DECISIONS = ("threshold", "economic")
# A study buys no replacement battery that would serve less than this many
# project years (ADR 0003 E11). ``BatteryConfig`` itself skips none by default:
# one call does not know how much of the project follows it.
DEFAULT_REPLACEMENT_MIN_REMAINING_YEARS = 3.0

# Simulation time steps, and the battery degradation engines.
RESOLUTIONS = ("h", "15min")
DEGRADATION_ENGINES = ("native", "blast")

# Battery topologies (ADR 0004): a hybrid inverter on the DC bus, or a battery
# inverter of its own on the AC bus.
BATTERY_COUPLINGS = ("dc", "ac")

# The C-rate limit of a DC-coupled battery with no power limit set: the
# continuous rating of most home batteries, which their power electronics,
# cooling and warranty set rather than the cells.
DEFAULT_POWER_LIMIT_C_RATE = 0.5


def default_power_limit_c_rate(
    power_limit_c_rate: float | None,
    coupling: str,
    max_charge_power_w: float | None,
    max_discharge_power_w: float | None,
) -> float | None:
    """The C-rate limit a battery runs with: the default replaces an unset one on a DC-coupled battery.

    An absolute limit replaces the default, and an AC-coupled battery is
    limited by its own inverter's rating, so both keep None. A set rate,
    ``math.inf`` included, is returned as it is.
    """
    if power_limit_c_rate is None and coupling == "dc" and max_charge_power_w is None and max_discharge_power_w is None:
        return DEFAULT_POWER_LIMIT_C_RATE
    return power_limit_c_rate

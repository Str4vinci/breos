"""
PV Module Database

Pre-defined PV module specifications for common modules used in simulations.
Add new modules to the MODULES dictionary as needed.

Usage:
    from breos.pv_modules import get_module, list_modules

    # Get a pre-defined module
    pv_params = get_module("Trina_TSM_460NEG9R28")

    # List available modules
    list_modules()

    # Override a parameter
    custom = get_module("Trina_TSM_460NEG9R28")
    custom.Mpp = 455  # Slightly different power (must stay within 2% of Vmp * Imp)

    # Change the STC point together
    from dataclasses import replace
    resized = replace(custom, Mpp=470, Vmp=46.1, Imp=10.20)
"""

import json
import math
from copy import copy
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from typing import Any, ClassVar, Dict, List, Optional

import numpy as np


@dataclass
class PVModuleParams:
    """Datasheet parameters for a PV module.

    Every field holds what the user supplied. The temperature coefficients the
    models use are read-only properties resolved from the current field
    values: ``alpha_sc`` (A/°C), ``beta_voc`` (V/°C) and ``gamma_pmp_effective``
    (%/°C). ``gamma_pmp`` stays ``None`` unless it was given, and
    ``gamma_pmp_effective`` then follows ``T_Pmax_pct``. Because nothing
    derived is stored, in-place edits, ``dataclasses.replace``, a
    ``dataclasses.asdict`` round trip, copies and pickles all see current
    coefficients.

    Field values are validated on construction and on every assignment. A
    rejected assignment leaves the module unchanged. ``Mpp`` must match
    ``Vmp * Imp`` within 2%, so change the STC point together with
    ``dataclasses.replace(module, Mpp=..., Vmp=..., Imp=...)`` when a single
    edit would leave it inconsistent.
    """

    Mpp: float  # W (STC power)
    Vmp: float  # V
    Imp: float  # A
    Voc: float  # V
    Isc: float  # A

    T_Pmax_pct: float  # %/°C
    T_Voc_pct: float  # %/°C
    T_Isc_pct: float  # %/°C

    N_Cells: int  # Number of cells (eg 6*24 or 144)

    Name: Optional[str] = None  # Metadata: specific module model name
    # Module efficiency fraction, e.g. 0.213. Feeds the PVsyst and SAM NOCT
    # cell-temperature models; when unset the PVsyst path uses
    # breos.pv.temperature.DEFAULT_MODULE_EFFICIENCY and noct-sam refuses to run.
    Module_Efficiency: Optional[float] = None
    celltype: str = "monoSi"

    alpha_sc_abs: Optional[float] = None  # A/°C - if provided, overrides T_Isc_pct conversion
    beta_voc_abs: Optional[float] = None  # V/°C - if provided, overrides T_Voc_pct conversion
    gamma_pmp: Optional[float] = None  # %/°C - if provided, overrides T_Pmax_pct
    # Appended after all pre-0.5 fields to preserve positional construction.
    bifaciality: Optional[float] = None  # Metadata: rear/front maximum-power ratio (inert by itself)
    NOCT: Optional[float] = None  # Metadata: nominal operating cell temperature (°C), required by noct-sam
    # Electrical-check metadata, read only by breos.electrical; the energy
    # models never use them.
    T_Vmp_pct: Optional[float] = None  # %/°C - Vmp temperature coefficient
    Max_System_Voltage: Optional[float] = None  # V - IEC maximum system voltage rating
    # A - the datasheet's maximum series fuse rating (IEC 61730 reverse
    # current overload); None when unpublished.
    Max_Series_Fuse_A: Optional[float] = None
    # Bypass diodes, each across one section of the module; read by
    # module-level shading (breos.pv.mismatch).
    bypass_diodes: int = 3
    # Cell strings in parallel within each section: 1 for a full-cell module,
    # 2 for a half-cut one, whose top and bottom halves share each diode. A
    # section's strings hold N_Cells / (cell_strings_in_parallel *
    # bypass_diodes) cells in series each, a whole number.
    cell_strings_in_parallel: int = 1
    # The cell's reverse breakdown voltage, negative, in V; None when unknown.
    # A shaded cell driven past its short-circuit current holds there and
    # passes the current; unknown, it carries no more and its bypass diode
    # takes the section. Datasheets do not state it.
    breakdown_voltage_v: Optional[float] = None

    _POSITIVE_FIELDS = frozenset({"Mpp", "Vmp", "Imp", "Voc", "Isc"})
    _STC_POINT_FIELDS = ("Mpp", "Vmp", "Imp")
    _FINITE_FIELDS = frozenset(
        {"T_Pmax_pct", "T_Voc_pct", "T_Isc_pct", "alpha_sc_abs", "beta_voc_abs", "gamma_pmp", "T_Vmp_pct"}
    )
    _MPP_RELATIVE_TOLERANCE = 0.02

    # Set per instance once __post_init__ has checked the STC point.
    _module_params_ready: ClassVar[bool] = False

    def __setattr__(self, name: str, value: Any) -> None:
        """Validate a field before it is stored; a rejected edit changes nothing."""
        if name in self._POSITIVE_FIELDS:
            self._validate_number(name, value, minimum=0.0, minimum_strict=True)
        elif name in self._FINITE_FIELDS:
            if value is not None or name in {"T_Pmax_pct", "T_Voc_pct", "T_Isc_pct"}:
                self._validate_number(name, value)
            if name == "T_Pmax_pct" and float(value) >= 0:
                raise ValueError("T_Pmax_pct must be negative")
        elif name in ("N_Cells", "bypass_diodes", "cell_strings_in_parallel"):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            if self._module_params_ready:
                layout = {
                    field: getattr(self, field) for field in ("N_Cells", "cell_strings_in_parallel", "bypass_diodes")
                }
                layout[name] = value
                self._check_cell_strings(layout["N_Cells"], layout["cell_strings_in_parallel"], layout["bypass_diodes"])
        elif name == "Module_Efficiency" and value is not None:
            self._validate_number(name, value, minimum=0.0, maximum=1.0, minimum_strict=True)
        elif name == "breakdown_voltage_v" and value is not None:
            self._validate_number(name, value)
            if float(value) >= 0:
                raise ValueError("breakdown_voltage_v must be negative")
        elif name in ("Max_System_Voltage", "Max_Series_Fuse_A") and value is not None:
            self._validate_number(name, value, minimum=0.0, minimum_strict=True)
        elif name == "NOCT" and value is not None:
            self._validate_number(name, value, minimum=0.0, maximum=100.0, minimum_strict=True)
        elif name == "bifaciality" and value is not None:
            try:
                self._validate_number(name, value, minimum=0.0, maximum=1.0, minimum_strict=True)
            except ValueError as exc:
                raise ValueError("bifaciality must be between 0 (exclusive) and 1 (inclusive)") from exc
        elif name == "celltype" and (not isinstance(value, str) or not value.strip()):
            raise ValueError("celltype must be a non-empty string")

        # During __init__ the STC point is checked once, in __post_init__,
        # after all three fields exist.
        if name in self._STC_POINT_FIELDS and self._module_params_ready:
            point = {field: getattr(self, field) for field in self._STC_POINT_FIELDS}
            point[name] = value
            self._validate_stc_point(point["Mpp"], point["Vmp"], point["Imp"])

        if name == "bypass_diodes":
            # A built-in int, so the count serialises wherever it is reported.
            value = int(value)
        object.__setattr__(self, name, value)

    @staticmethod
    def _validate_number(
        name: str,
        value: Any,
        *,
        minimum: Optional[float] = None,
        maximum: Optional[float] = None,
        minimum_strict: bool = False,
    ) -> None:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
        number = float(value)
        if minimum is not None and (number <= minimum if minimum_strict else number < minimum):
            bracket = "greater than" if minimum_strict else "at least"
            raise ValueError(f"{name} must be {bracket} {minimum}")
        if maximum is not None and number > maximum:
            raise ValueError(f"{name} must be at most {maximum}")

    @classmethod
    def _validate_stc_point(cls, mpp: float, vmp: float, imp: float) -> None:
        if not math.isclose(mpp, vmp * imp, rel_tol=cls._MPP_RELATIVE_TOLERANCE):
            raise ValueError(
                f"Mpp must match Vmp * Imp within {cls._MPP_RELATIVE_TOLERANCE:.0%} for a datasheet STC point "
                f"(Mpp={mpp}, Vmp * Imp={vmp * imp:.6g}); use dataclasses.replace() to change "
                "Mpp, Vmp and Imp together"
            )

    @property
    def alpha_sc(self) -> float:
        """Short-circuit-current temperature coefficient in A/°C."""
        if self.alpha_sc_abs is not None:
            return float(self.alpha_sc_abs)
        return float((self.T_Isc_pct * self.Isc) / 100)

    @property
    def beta_voc(self) -> float:
        """Open-circuit-voltage temperature coefficient in V/°C."""
        if self.beta_voc_abs is not None:
            return float(self.beta_voc_abs)
        return float((self.T_Voc_pct * self.Voc) / 100)

    @property
    def gamma_pmp_effective(self) -> float:
        """Maximum-power temperature coefficient in %/°C: ``gamma_pmp`` if set, else ``T_Pmax_pct``."""
        if self.gamma_pmp is not None:
            return float(self.gamma_pmp)
        return float(self.T_Pmax_pct)

    @property
    def T_Vmp_pct_effective(self) -> float:
        """Vmp temperature coefficient in %/°C: ``T_Vmp_pct`` if set, else derived.

        Datasheets rarely publish it. Since ``Pmp = Vmp * Imp``, to first order
        the power coefficient is the sum of the Vmp and Imp coefficients, and
        with the Imp coefficient taken as the Isc one the Vmp coefficient is the
        power coefficient minus the Isc one, ``gamma_pmp_effective - 100 *
        alpha_sc / Isc``, which honours ``gamma_pmp`` and ``alpha_sc_abs``.
        Using the power coefficient alone would understate how far Vmp moves
        with temperature. The derived value is an estimate for crystalline
        silicon; prefer a published coefficient near a sizing boundary.
        """
        if self.T_Vmp_pct is not None:
            return float(self.T_Vmp_pct)
        return float(self.gamma_pmp_effective - 100.0 * self.alpha_sc / self.Isc)

    def __post_init__(self) -> None:
        self._validate_stc_point(self.Mpp, self.Vmp, self.Imp)
        self._check_cell_strings(self.N_Cells, self.cell_strings_in_parallel, self.bypass_diodes)
        object.__setattr__(self, "_module_params_ready", True)

    @staticmethod
    def _check_cell_strings(cells: int, strings: int, diodes: int) -> None:
        # Built-in ints: NumPy's fixed-width product can wrap.
        cells, strings, diodes = int(cells), int(strings), int(diodes)
        if cells % (strings * diodes):
            raise ValueError(
                f"N_Cells ({cells}) must divide into cell_strings_in_parallel ({strings}) strings on each of "
                f"bypass_diodes ({diodes}) sections, every string of whole cells"
            )

    @property
    def cells_in_series(self) -> int:
        """Cell positions in series across the module: ``N_Cells / cell_strings_in_parallel``."""
        return self.N_Cells // self.cell_strings_in_parallel


MODULES: Dict[str, PVModuleParams] = {
    # -------------------------------------------------------------------------
    # 460 W home panel, 1762 x 1134 mm: the default. Trina Vertex S+
    # TSM-NEG9R.28, 460 W class, datasheet TSM_DE_2026_A:
    # https://www-cdn.trinasolar.com/wwwstorage/sites/8/260227_Datasheet_Vertex-S_NEG9R.28_DE_2026_A_web.pdf
    # -------------------------------------------------------------------------
    "Trina_TSM_460NEG9R28": PVModuleParams(
        Mpp=460,
        Vmp=45.4,
        Imp=10.14,
        Voc=53.8,
        Isc=10.81,
        celltype="monoSi",
        Module_Efficiency=0.230,
        T_Pmax_pct=-0.29,
        T_Voc_pct=-0.24,
        T_Isc_pct=0.04,
        # 144 cells at a 53.8 V open circuit are 72 in series.
        N_Cells=144,
        cell_strings_in_parallel=2,
        NOCT=43.0,
        Max_System_Voltage=1500.0,
        Max_Series_Fuse_A=25.0,
        Name="Trina Vertex S+ TSM-460NEG9R.28",
    ),
    "Suntech_STP550S_STC": PVModuleParams(
        Mpp=550,  # W - Maximum Power Point
        Vmp=42.05,  # V - Voltage at MPP
        Imp=13.08,  # A - Current at MPP
        Voc=49.88,  # V - Open circuit voltage
        Isc=14.01,  # A - Short circuit current
        celltype="monoSi",
        Module_Efficiency=0.213,  # fraction - Module Efficiency (21.3 %)
        # Suntech EN-STP-Ultra-V-NO3.02-Rev 2022 coefficients for the
        # monofacial C72/Vmh revision represented by these STC values.
        T_Pmax_pct=-0.34,  # %/°C - Power temperature coefficient
        T_Voc_pct=-0.26,  # %/°C - Voltage temperature coefficient
        T_Isc_pct=0.05,  # %/°C - Current temperature coefficient
        N_Cells=6 * 24,  # 144 half-cells
        cell_strings_in_parallel=2,  # half-cut: top and bottom halves on each diode
        Name="Suntech_STP550S-C72/Vmh",
    ),
    # -------------------------------------------------------------------------
    # 445W Mono-Si Module (Used in max_case.py - Erlangen, Germany)
    # No manufacturer or datasheet is recorded for this entry, so its module
    # efficiency is deliberately left unset rather than back-derived from an
    # assumed frame area. The PVsyst temperature models fall back to
    # breos.pv.temperature.DEFAULT_MODULE_EFFICIENCY for it.
    # -------------------------------------------------------------------------
    "Erlangen_445W": PVModuleParams(
        Mpp=445,  # W - Maximum Power Point
        Vmp=44.3,  # V - Voltage at MPP
        Imp=10.05,  # A - Current at MPP
        Voc=52.6,  # V - Open circuit voltage
        Isc=10.71,  # A - Short circuit current
        celltype="monoSi",
        T_Pmax_pct=-0.30,  # %/°C - Power temperature coefficient
        T_Voc_pct=-0.24,  # %/°C - Voltage temperature coefficient
        T_Isc_pct=0.04,  # %/°C - Current temperature coefficient
        # 144 cells at a 52.6 V open circuit are 72 in series: half-cut.
        N_Cells=144,
        cell_strings_in_parallel=2,
    ),
    # -------------------------------------------------------------------------
    # Generic 400W Module (common 72-cell / 144-half-cell residential panel)
    # Representative mono-PERC specs (LONGi LR4-72HPH-400M family).
    # The published LR4-72HPH bins start well above 400 W, so no datasheet
    # efficiency can be quoted for a 400 W unit of that family without inventing
    # a frame area. Left unset: the PVsyst temperature models fall back to
    # breos.pv.temperature.DEFAULT_MODULE_EFFICIENCY.
    # -------------------------------------------------------------------------
    "Generic_400W": PVModuleParams(
        Mpp=400,
        Vmp=41.0,  # V - Voltage at MPP
        Imp=9.76,  # A - Current at MPP
        Voc=49.3,  # V - Open circuit voltage
        Isc=10.30,  # A - Short circuit current
        celltype="monoSi",
        T_Pmax_pct=-0.35,  # %/°C - Power temperature coefficient
        T_Voc_pct=-0.265,  # %/°C - Voltage temperature coefficient
        T_Isc_pct=0.05,  # %/°C - Current temperature coefficient
        N_Cells=144,  # 72-cell module (144 half-cells)
        cell_strings_in_parallel=2,
        Name="Generic 400W (LONGi LR4-72HPH-400M ref)",
    ),
    # -------------------------------------------------------------------------
    # Generic 600W Bifacial Module (utility-scale, high-voltage 144-half-cell)
    # Representative mono-PERC specs. The 0.70 maximum-power bifaciality, the
    # -0.34 %/°C power coefficient, and the 21.2 % module efficiency are sourced
    # from Trina Solar's 600 W Vertex TSM-DEG20C.20 datasheet (TSM_EN_2020_PA2),
    # which lists 21.2 % at the 600 W bin of its STC electrical-data table:
    # https://d2fp8gxcp7iq0s.cloudfront.net/documents/jz96t7q3r8tgfwMcpj79rB4LgxqrX9QsmzpaVycj.pdf
    # The remaining electricals stay generic: Trina's module is a 120-cell
    # 210 mm design (Voc 41.7 V), whereas this entry represents the 144-half-cell
    # format. Bifaciality remains inert until bifacial modeling is explicitly
    # activated by the caller.
    # -------------------------------------------------------------------------
    "Generic_600W_Bifacial": PVModuleParams(
        Mpp=600,
        Vmp=44.6,
        Imp=13.46,
        Voc=53.7,
        Isc=14.25,
        celltype="monoSi",
        Module_Efficiency=0.212,  # fraction - Module Efficiency (21.2 %)
        T_Pmax_pct=-0.34,
        T_Voc_pct=-0.26,
        T_Isc_pct=0.046,
        N_Cells=144,
        cell_strings_in_parallel=2,  # 144 half-cells
        bifaciality=0.70,
        Name="Generic 600W bifacial (Trina Vertex bifaciality ref)",
    ),
}

# The module of a setup that names none.
DEFAULT_MODULE = "Trina_TSM_460NEG9R28"


def get_module(name: str) -> PVModuleParams:
    """
    Get a PV module by name from the catalog.

    Args:
        name: Module name (case-insensitive)

    Returns:
        PVModuleParams object (copy, safe to modify)

    Raises:
        KeyError: If module name not found

    Example:
        >>> pv_params = get_module("Trina_TSM_460NEG9R28")
        >>> pv_params.Mpp
        460
    """
    name_lower = name.lower()
    for key, value in MODULES.items():
        if key.lower() == name_lower:
            # Return a copy so user can modify without affecting catalog
            return copy(value)

    available = ", ".join(MODULES.keys())
    raise KeyError(f"Module '{name}' not found. Available: {available}")


def list_modules() -> List[str]:
    """
    List all available module names.

    Returns:
        List of module names

    Example:
        >>> list_modules()
        ['Trina_TSM_460NEG9R28', 'Suntech_STP550S_STC', 'Erlangen_445W', 'Generic_400W', 'Generic_600W_Bifacial']
    """
    return list(MODULES.keys())


def get_module_info(name: str) -> str:
    """
    Get a formatted string with module specifications.

    Args:
        name: Module name

    Returns:
        Formatted string with module info
    """
    m = get_module(name)
    return f"""
{name}
{"=" * len(name)}
Power:      {m.Mpp} W
Vmp:        {m.Vmp} V
Imp:        {m.Imp} A
Voc:        {m.Voc} V
Isc:        {m.Isc} A
Cell Type:  {m.celltype}
Cells:      {m.N_Cells}
T_Pmax:     {m.T_Pmax_pct} %/°C
Name:       {m.Name}
Efficiency: {f"{m.Module_Efficiency * 100:.1f} %" if m.Module_Efficiency is not None else "n/a"}
Bifaciality: {f"{m.bifaciality * 100:.1f} %" if m.bifaciality is not None else "n/a"}
NOCT:       {f"{m.NOCT:.1f} °C" if m.NOCT is not None else "n/a (not sourced in bundled catalog)"}
"""


def catalogue_snapshot() -> str:
    """The catalogue's modules and parameters, in its order, as canonical JSON.

    The order matters because the first module is the default.
    """
    entries = [[name, asdict(module)] for name, module in MODULES.items()]
    return json.dumps(entries, sort_keys=True, default=str)


def add_module(name: str, params: PVModuleParams) -> None:
    """
    Add a new module to the catalog (runtime only, not persisted).

    Args:
        name: Module name
        params: PVModuleParams object

    Example:
        >>> add_module("Custom_500W", PVModuleParams(Mpp=500, ...))
    """
    MODULES[name] = params

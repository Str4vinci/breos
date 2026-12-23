"""The IV curve of a series string whose modules are shaded unevenly (design record 0008, level 2).

Each module splits into bypass-diode substrings. A substring is its cells in
series, its shade concentrated: as many cells as its area mean allows at the
irradiance its limiting shaded fraction leaves, one cell at the remainder of
the mean, and the others clear. A shadow that leaves at most one cell partly
shaded, every other cell lit or dark, is described exactly. In a module of several cell strings per substring, such as a
half-cut one (design record 0009), each cell position is that many cells in
parallel; strings shaded alike behave as one string of positions, and
strings shaded differently share the substring's voltage and add their
currents. Each part is a single-diode curve with its share of the module's
series and shunt resistance and diode voltage, used in forward bias. A part
carries no more than its own short-circuit current: the module's shunt is a
fit to the forward curve, and split per cell it would pass amperes in
reverse bias, so above that current the part's voltage falls without limit
and the bypass diode conducts, holding the substring at the diode's forward
voltage, unless the module states its cells' breakdown voltage: past its
short-circuit current a part then holds at its cells' summed breakdown
voltage. Reverse leakage below breakdown is not modelled. The
string carries one current through every substring, and its voltage is
their sum, less the cable's drop.

Steps where every substring of the string sees the same light use the
module's own curve exactly; only the others build the string's curve, on a
grid of currents refined to its global maximum power point.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from breos.execution import solve_in_threads
from breos.pv import _solver
from breos.pv._shared_input import KernelString, solve_shared
from breos.pv.shading import ModuleShading

if TYPE_CHECKING:
    from breos.solar import IrradianceParts

#: Forward voltage of a bypass diode, in V, when the topology does not state
#: it; the value pvlib's partial-shading example assumes.
DEFAULT_BYPASS_DIODE_VOLTAGE_V = 0.5

# Points of the current grid each mismatched step's curve is built on, and
# golden-section steps refining its maximum power point.
_CURVE_POINTS = 120
_GOLDEN_STEPS = 30
_BISECTION_STEPS = 40
# Local maxima of each step's tabled curve refined on the exact curve.
_REFINED_PEAKS = 4
# Reverse-current samples, with a smooth interpolation in log current.
_REVERSE_POINTS = 192
_REVERSE_EXTENSION_POINTS = 64
_GOLDEN_RATIO = (5.0**0.5 - 1.0) / 2.0
# Relative distance of the grid points either side of a part's short-circuit
# current, on its own curve below it and on the bypass diode above it.
_EDGE = 1e-7
# Just above a short-circuit current of 0, where a dark cell breaks down at
# any current: a relative step alone would sample 0 again.
_ABSOLUTE_EDGE = 1e-9
# A substring whose parallel strings are shaded differently is tabled: each
# string's voltage on a grid of its own currents, from reverse current up to
# its cap, and the substring's current on a grid of voltages.
_STRING_POINTS = 240
_SECTION_POINTS = 320


def _concentrated(
    cells: float, mean: np.ndarray, limiting: np.ndarray, limited: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """A chain of ``cells`` cells in three parts: each part's cell count and shaded fraction.

    Where ``limited``, ``floor(cells * mean / limiting)`` cells are at the
    limiting fraction, one cell at what is left of the mean and the rest
    clear; elsewhere every cell is at the mean. Where no cell is clear, the
    remainder's cell is split between the last two parts, so no part is
    empty and every count stays positive.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        dark = np.floor(np.where(limited, cells * mean / limiting, cells - 1.0) + 1e-9)
    dark = np.clip(dark, 1.0, cells - 1.0)
    remainder = np.where(limited, np.clip(cells * mean - dark * limiting, 0.0, 1.0), mean)
    clear = cells - dark - 1.0
    empty = clear < 0.5
    counts = [dark, np.where(empty, 0.5, 1.0), np.where(empty, 0.5, clear)]
    fractions = [np.where(limited, limiting, mean), remainder, np.where(limited & ~empty, 0.0, remainder)]
    return counts, fractions


class _CompiledSteps(NamedTuple):
    """The mismatched steps for :func:`breos.pv._shaded_string_kernel.solve_steps`, in its argument order.

    ``weight`` is how many substrings each unit stands for; ``share``, ``photo``
    and ``shunt`` have the axes step, unit, parallel cell string and part.
    """

    weight: np.ndarray
    share: np.ndarray
    photo: np.ndarray
    shunt: np.ndarray
    saturation: np.ndarray
    series: np.ndarray
    diode: np.ndarray


def compiled_solver_applies(parts: IrradianceParts | None) -> bool:
    """Whether the compiled solvers can take an array's module: one or two cell strings and no breakdown voltage."""
    if parts is None:
        return False
    return parts.pv_params.cell_strings_in_parallel <= 2 and parts.pv_params.breakdown_voltage_v is None


class ShadedStringCurve:
    """One string's power and current from its modules' own shading, at each step.

    ``scale`` is each step's string current over one module's current, from
    the array's static losses, and ``cable_ohm`` the string cable's loop
    resistance. Currents are the string's and voltages its terminal voltage.
    """

    def __init__(
        self,
        shading: ModuleShading,
        parts: IrradianceParts,
        scale: np.ndarray,
        modules: int,
        cable_ohm: float = 0.0,
        bypass_diode_voltage_v: float = DEFAULT_BYPASS_DIODE_VOLTAGE_V,
        compiled: bool = False,
        shared: bool = False,
    ) -> None:
        """``compiled`` solves the mismatched steps with Numba where :func:`compiled_solver_applies`.
        Such a curve gives its power, but not its current at a voltage: a string alone on its
        input also gives its best points within limits, and a ``shared`` one, with other strings
        in parallel, goes to :func:`breos.pv._shared_input.solve_shared` as :meth:`kernel_string`."""
        if len(shading.modules) != modules:
            raise ValueError(f"module_shading has {len(shading.modules)} modules for a string of {modules}")
        diodes = parts.pv_params.bypass_diodes
        parallel = parts.pv_params.cell_strings_in_parallel
        if shading.bypass_diodes is None:
            shading = shading.for_module(diodes, parallel)
            problem = shading.inconsistency(parts.pv_params.N_Cells)
            if problem:
                raise ValueError(f"module_shading: {problem}")
        elif (shading.bypass_diodes, shading.cell_strings_in_parallel) != (diodes, parallel):
            raise ValueError(
                f"module_shading is bound to {shading.bypass_diodes} bypass diodes of "
                f"{shading.cell_strings_in_parallel} cell strings; the module has {diodes} of {parallel}"
            )
        self._solver_location = _solver.solver_location()
        self.parts = parts
        # A shaded cell's breakdown voltage, or -inf: it then carries at most
        # its short-circuit current and its bypass diode takes the substring.
        breakdown = parts.pv_params.breakdown_voltage_v
        self.breakdown_v = -np.inf if breakdown is None else float(breakdown)
        self.scale = np.asarray(scale, dtype=float)
        self.modules = modules
        self.cable_ohm = float(cable_ohm)
        self.bypass_v = float(bypass_diode_voltage_v)
        steps = len(self.scale)
        # Cell positions in series across the module: each is the module's
        # parallel cell strings' cells side by side.
        self.strings = shading.cell_strings_in_parallel
        cells = float(parts.pv_params.N_Cells) / self.strings
        diodes = shading.diodes
        self.cells = cells
        per_substring = cells / diodes

        weights = shading.axes.grid_weights(parts.sun_azimuth, parts.sun_elevation)
        mean, limiting = shading.substring_fractions(weights)
        view = shading.sky_view_factors[:, None, None]
        self._sky_view = shading.sky_view_factors

        def irradiance(fraction: np.ndarray) -> np.ndarray:
            return parts.irradiance(fraction, view)

        # Substrings whose parallel strings are shaded differently.
        fractions = shading.half_fractions(weights, (mean, limiting))
        halved = np.zeros(mean.shape, dtype=bool)
        self._halves: tuple[np.ndarray, ...] | None = None
        if fractions is not None:
            half_mean, half_limiting = fractions
            halved = (half_mean != half_mean[:, :, :1]).any(axis=2) | (half_limiting != half_limiting[:, :, :1]).any(
                axis=2
            )
            self._halves = (parts.irradiance(half_mean, view[..., None]), half_mean, half_limiting)
            # Halves shaded alike are one substring of their shared fractions.
            limiting = np.where(halved, limiting, half_limiting[:, :, 0])

        e_mean = irradiance(mean)
        limited = (limiting > mean) & (per_substring > 1.0)
        counts, part_fractions = _concentrated(per_substring, mean, limiting, limited)
        e_parts = [irradiance(fraction) for fraction in part_fractions]

        lit = (e_mean.max(axis=(0, 1)) > 0) & (self.scale > 0)
        same = np.all(e_mean == e_mean[:1, :1], axis=(0, 1)) & ~limited.any(axis=(0, 1)) & ~halved.any(axis=(0, 1))
        self._halved = halved
        self.uniform = np.flatnonzero(lit & same)
        self.mismatched = np.flatnonzero(lit & ~same)

        # Each string's own mean irradiance, the reference its mismatch is measured from.
        self.mean_irradiance = e_mean.mean(axis=(0, 1))

        self.mpp_bare = np.zeros(steps)
        self.mpp = np.zeros(steps)
        self.v_mp = np.zeros(steps)
        self.i_mp = np.zeros(steps)
        self.v_oc = np.zeros(steps)
        self._uniform_params: tuple[np.ndarray, ...] = ()
        self._table_v = np.zeros((0, _CURVE_POINTS))
        self._table_i = np.zeros((0, _CURVE_POINTS))
        self.dark = np.flatnonzero(~lit & (self.scale > 0))
        self._uniform_curve()
        self._compiled: _CompiledSteps | None = None
        self._shared = shared
        if self.mismatched.size and compiled and compiled_solver_applies(parts):
            self._compiled = self._compiled_steps(e_mean, e_parts, counts, limited, per_substring)
            self._compiled_curve(self._compiled)
        elif self.mismatched.size:
            self._substrings = self._substring_elements(shading, e_mean, e_parts, counts, limited, per_substring, cells)
            self._mismatched_curve()

    # -- uniform steps: the module's own curve -------------------------------------------------

    def _uniform_curve(self) -> None:
        rows = self.uniform
        if not rows.size:
            return
        params = list(self.parts.diode_parameters(self.mean_irradiance[rows], rows))
        bare = _solver.mpp(*params, stage="string_mpp", steps=rows, location=self._solver_location)
        scale = self.scale[rows]
        self.mpp_bare[rows] = self.modules * scale * np.asarray(bare["p_mp"], dtype=float)
        # The cable as each module's share of series resistance, as for an unshaded string.
        params[2] = params[2] + scale * self.cable_ohm / self.modules
        cabled = _solver.mpp(*params, stage="string_mpp", steps=rows, location=self._solver_location)
        self.mpp[rows] = self.modules * scale * np.asarray(cabled["p_mp"], dtype=float)
        self.v_mp[rows] = self.modules * np.asarray(cabled["v_mp"], dtype=float)
        self.i_mp[rows] = scale * np.asarray(cabled["i_mp"], dtype=float)
        self.v_oc[rows] = self.modules * np.asarray(_solver.voltage(0.0, *params, stage="string_voc", steps=rows))
        self._uniform_params = tuple(params)

    # -- mismatched steps with Numba: the maximum power point without a tabled curve ------------

    def _compiled_steps(
        self,
        e_mean: np.ndarray,
        e_parts: list[np.ndarray],
        counts: list[np.ndarray],
        limited: np.ndarray,
        per_substring: float,
    ) -> _CompiledSteps:
        """The mismatched steps as the kernel's arrays: each substring's parts, alike substrings once."""
        from breos.pv._shaded_string_kernel import merge_units

        rows = self.mismatched
        modules, diodes = e_mean.shape[:2]
        light = np.zeros((rows.size, modules * diodes, 2, 3))
        share = np.zeros_like(light)
        for unit in range(modules * diodes):
            m, k = divmod(unit, diodes)
            halved = self._halved[m, k, rows]
            whole = ~halved & ~limited[m, k, rows]
            light[whole, unit, 0, 0] = e_mean[m, k, rows[whole]]
            share[whole, unit, 0, 0] = per_substring / self.cells
            cut = ~halved & limited[m, k, rows]
            for p in range(3):
                light[cut, unit, 0, p] = e_parts[p][m, k, rows[cut]]
                share[cut, unit, 0, p] = counts[p][m, k, rows[cut]] / self.cells
            if self._halves is None or not halved.any():
                continue
            at = np.flatnonzero(halved)
            e_half_mean, half_mean, half_limiting = self._halves
            for h in range(2):
                mean, limiting = half_mean[m, k, h, rows[at]], half_limiting[m, k, h, rows[at]]
                lim = (limiting > mean) & (per_substring > 1.0)
                light[at[~lim], unit, h, 0] = e_half_mean[m, k, h, rows[at[~lim]]]
                share[at[~lim], unit, h, 0] = per_substring / self.cells
                if lim.any():
                    cells, fractions = _concentrated(per_substring, mean[lim], limiting[lim], np.ones(lim.sum(), bool))
                    for p in range(3):
                        light[at[lim], unit, h, p] = self._part_irradiance(m, rows[at[lim]], fractions[p])
                        share[at[lim], unit, h, p] = cells[p] / self.cells
        (weight,) = solve_in_threads(lambda part: (merge_units(share[part], light[part]),), rows.size, 2000)
        kept = int((weight > 0).sum(axis=1).max())
        params = self.parts.diode_parameters(np.moveaxis(light[:, :kept], 0, -1), rows)
        # Steps first: the check names the step from the first axis.
        photo, saturation, series, shunt, diode = by_step = [np.moveaxis(p, -1, 0) for p in params]
        _solver.check_inputs(by_step, "module_shading", steps=rows, location=self._solver_location)
        return _CompiledSteps(
            weight[:, :kept].copy(),
            share[:, :kept].copy(),
            photo.copy(),
            shunt.copy(),
            saturation[:, 0, 0, 0].copy(),
            series[:, 0, 0, 0].copy(),
            diode[:, 0, 0, 0].copy(),
        )

    def _solve_compiled(
        self, steps: _CompiledSteps, scale: np.ndarray, cable_ohm: float, v_min: float, v_max: float, limit: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each step's best power, its module-level current and the open-circuit voltage."""
        from breos.pv._shaded_string_kernel import solve_steps

        cable = scale * cable_ohm

        def solve(part: slice) -> tuple[np.ndarray, ...]:
            own = _CompiledSteps(*(values[part] for values in steps))
            return solve_steps(*own, self.bypass_v, cable[part], float(v_min), float(v_max), limit[part])

        power, current, open_circuit = solve_in_threads(solve, len(scale), 50)
        failed = np.flatnonzero(~(np.isfinite(power) & np.isfinite(open_circuit)))
        if failed.size:
            raise ValueError(
                f"The compiled module shading solver found no finite power on {failed.size} of {power.size} steps "
                f"({self._solver_location}); use execution_backend='python'"
            )
        return scale * power, current, open_circuit

    def kernel_string(self) -> KernelString:
        """This string for the compiled solver of strings in parallel."""
        even: list[tuple[np.ndarray, Sequence[np.ndarray]]] = []
        if self.uniform.size:
            even.append((self.uniform, self._uniform_params))
        if self.dark.size:
            even.append((self.dark, self._dark_params))
        with np.errstate(divide="ignore", invalid="ignore"):
            best_i = np.where(self.scale > 0, self.i_mp / self.scale, 0.0)
        return KernelString(
            1,
            self.modules,
            self.scale,
            even,
            self.mismatched,
            self._compiled,
            self.cable_ohm,
            self.v_mp,
            best_i,
        )

    def _shared_curve(self) -> None:
        """The mismatched steps' maximum power points, from the solver that also takes the string's input."""
        rows = self.mismatched
        for cable_ohm in dict.fromkeys((0.0, self.cable_ohm)):
            string = self.kernel_string()._replace(even=[], cable_ohm=cable_ohm)
            solved = solve_shared([string], rows, self.bypass_v, location=self._solver_location)
            if cable_ohm == 0.0:
                self.mpp_bare[rows] = solved.free
            # The second solve starts from the first one's point.
            self.mpp[rows], self.v_mp[rows], self.v_oc[rows] = solved.free, solved.free_v, solved.open_circuit
            with np.errstate(divide="ignore", invalid="ignore"):
                self.i_mp[rows] = np.where(solved.free_v > 0, solved.free / solved.free_v, 0.0)

    def _compiled_curve(self, steps: _CompiledSteps) -> None:
        if self._shared:
            self._shared_curve()
            return
        rows = self.mismatched
        scale = self.scale[rows]
        unlimited = np.full(rows.size, np.inf)
        self.mpp_bare[rows], current, self.v_oc[rows] = self._solve_compiled(
            steps, scale, 0.0, -np.inf, np.inf, unlimited
        )
        power = self.mpp_bare[rows]
        if self.cable_ohm != 0:
            power, current, _ = self._solve_compiled(steps, scale, self.cable_ohm, -np.inf, np.inf, unlimited)
        self.mpp[rows] = power
        self.i_mp[rows] = scale * current
        with np.errstate(divide="ignore", invalid="ignore"):
            self.v_mp[rows] = np.where(self.i_mp[rows] > 0, power / self.i_mp[rows], 0.0)

    # -- mismatched steps: the string's curve from its substrings ------------------------------

    def _substring_elements(
        self,
        shading: ModuleShading,
        e_mean: np.ndarray,
        e_parts: list[np.ndarray],
        counts: list[np.ndarray],
        limited: np.ndarray,
        per_substring: float,
        cells: float,
    ) -> list[_Substring]:
        """Each distinct substring's count and its parts' single-diode parameters on the mismatched steps."""
        rows = self.mismatched
        groups: dict[tuple[Any, ...], list[tuple[int, int]]] = {}
        for m, module in enumerate(shading.modules):
            for k in range(shading.diodes):
                halves = module.substring_halves(k)
                key = (
                    id(module.mean[k]),
                    id(module.limiting[k]),
                    module.sky_view_factor,
                    None if halves is None else tuple(id(t) for pair in halves for t in pair),
                )
                groups.setdefault(key, []).append((m, k))

        def element(irradiance: np.ndarray, share: Any) -> tuple[np.ndarray, ...]:
            photo, saturation, series, shunt, diode = self.parts.diode_parameters(irradiance, rows)
            params = (photo, saturation, series * share, shunt * share, diode * share)
            # The most current the part carries before it breaks down or needs its bypass diode.
            # A dark part's can come out a roundoff below 0, which would break it
            # down at open circuit.
            # Isc never exceeds the photocurrent; at vanishing light rounding can say otherwise.
            short_circuit = np.clip(
                np.asarray(_solver.current(0.0, *params, stage="substring_isc", steps=rows), dtype=float),
                0.0,
                params[0],
            )
            return params + (short_circuit, np.broadcast_to(share * cells * self.breakdown_v, rows.shape))

        # Most substrings are lit like the brightest on most steps: they share
        # its curve there, and only the others are solved.
        brightest = np.max(np.where(limited[:, :, rows], -np.inf, e_mean[:, :, rows]), axis=(0, 1))
        brightest = np.where(np.isfinite(brightest), brightest, e_mean[:, :, rows].max(axis=(0, 1)))
        self._reference = [element(brightest, per_substring / cells)]
        substrings: list[_Substring] = []
        # Each part's photocurrent: the curve's knees lie just below them.
        photocurrents = [self._reference[0][0]]
        # Each part's short-circuit current, where its substring drops to the bypass diode.
        short_circuits = [self._reference[0][5]]
        weights, merged = self._merge_alike(
            list(groups.values()), e_mean, e_parts, counts, limited, brightest, per_substring
        )
        for members, weight, absorbed in zip(groups.values(), weights, merged, strict=True):
            m, k = members[0]
            # Only the steps whose parallel strings are shaded differently need
            # a half section; on the others the halves are one substring.
            halved = self._halved[m, k, rows]
            split = halved & ~absorbed
            own = (limited[m, k, rows] | (e_mean[m, k, rows] != brightest)) & ~halved & ~absorbed
            if limited[m, k, rows].any():
                # Unlimited steps split the substring the same way at one irradiance.
                parts = [element(e[m, k, rows], c[m, k, rows] / cells) for e, c in zip(e_parts, counts, strict=True)]
            else:
                parts = [element(e_mean[m, k, rows], per_substring / cells)]
            photocurrents.extend(p[0] for p in parts)
            short_circuits.extend(p[5] for p in parts)
            section = None
            if halved.any():
                # Built on every step its halves differ, merged or not: its
                # table and the grid's points then do not depend on merging.
                section = self._half_section(m, k, rows[halved], per_substring, cells)
                # The section's knees and caps on its own steps; elsewhere the
                # first part's repeat a point the grid already holds.
                for values, fill, into in (
                    (section.knees, parts[0][0], photocurrents),
                    (section.caps, parts[0][5], short_circuits),
                ):
                    for value in values:
                        spread = np.array(fill, dtype=float)
                        spread[halved] = value
                        into.append(spread)
            substrings.append(_Substring(weight, parts, own, section, split, np.cumsum(halved) - 1))
        self._photocurrents = np.asarray(photocurrents)
        self._short_circuits = np.asarray(short_circuits)
        return substrings

    def _merge_alike(
        self,
        groups: list[list[tuple[int, int]]],
        e_mean: np.ndarray,
        e_parts: list[np.ndarray],
        counts: list[np.ndarray],
        limited: np.ndarray,
        brightest: np.ndarray,
        per_substring: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Each group's weight on the mismatched steps, and the steps another group alike solves for it.

        On a step where two groups are built from the same inputs their
        curves are one: the first solves it at both groups' weight and the
        other's weight there is 0. Steps on the brightest curve are left as
        they are; they cost nothing to share. Whether a group's parts and
        each of its half section's chains are concentrated is decided over
        all its steps, so groups merge only where that choice agrees too.
        """
        rows = self.mismatched

        def inputs(m: int, k: int) -> np.ndarray:
            arrays = [e_mean[m, k, rows], limited[m, k, rows], self._halved[m, k, rows]]
            arrays += [e[m, k, rows] for e in e_parts] + [c[m, k, rows] for c in counts]
            if self._halves is not None:
                arrays += [table[m, k, h, rows] for table in self._halves for h in range(self.strings)]
            arrays.append(np.broadcast_to(self._sky_view[m], rows.shape))
            arrays.append(np.broadcast_to(limited[m, k, rows].any(), rows.shape))
            if self._halves is not None:
                halved = self._halved[m, k, rows]
                _, half_mean, half_limiting = self._halves
                for h in range(self.strings):
                    lim = (half_limiting[m, k, h, rows] > half_mean[m, k, h, rows]) & (per_substring > 1.0)
                    arrays.append(np.broadcast_to((lim & halved).any(), rows.shape))
            return np.stack([np.asarray(a, dtype=float) for a in arrays])

        firsts = [members[0] for members in groups]
        features = [inputs(m, k) for m, k in firsts]
        solved = [limited[m, k, rows] | (e_mean[m, k, rows] != brightest) | self._halved[m, k, rows] for m, k in firsts]
        weights = [np.full(rows.size, float(len(members))) for members in groups]
        merged = [np.zeros(rows.size, dtype=bool) for _ in groups]
        for h in range(len(groups)):
            for g in range(h):
                alike = solved[h] & ~merged[h] & ~merged[g] & np.all(features[g] == features[h], axis=0)
                weights[g][alike] += weights[h][alike]
                merged[h] |= alike
            weights[h][merged[h]] = 0.0
        return weights, merged

    def _half_section(self, m: int, k: int, rows: np.ndarray, per_substring: float, cells: float) -> _HalfSection:
        """Substring ``k`` of module ``m``, whose parallel strings are shaded differently, on the steps ``rows``.

        Each string's shade is concentrated as a substring's is, with one
        cell per position: a position's share of the
        module's current and diode saturation, and the string count times
        its share of the resistances.
        """
        assert self._halves is not None
        e_half_mean, half_mean, half_limiting = self._halves
        strings = self.strings

        def element(irradiance: np.ndarray, count: Any) -> tuple[np.ndarray, ...]:
            photo, saturation, series, shunt, diode = self.parts.diode_parameters(irradiance, rows)
            share = count / cells
            params = (
                photo / strings,
                saturation / strings,
                series * share * strings,
                shunt * share * strings,
                diode * share,
            )
            # Isc never exceeds the photocurrent; at vanishing light rounding can say otherwise.
            short_circuit = np.clip(
                np.asarray(_solver.current(0.0, *params, stage="substring_isc", steps=rows), dtype=float),
                0.0,
                params[0],
            )
            return params + (short_circuit, np.broadcast_to(count * self.breakdown_v, rows.shape))

        chains = []
        for h in range(strings):
            mean = half_mean[m, k, h, rows]
            limit = half_limiting[m, k, h, rows]
            lim = (limit > mean) & (per_substring > 1.0)
            if lim.any():
                counts, fractions = _concentrated(per_substring, mean, limit, lim)
                chains.append(
                    [
                        element(self._part_irradiance(m, rows, fraction), count)
                        for fraction, count in zip(fractions, counts, strict=True)
                    ]
                )
            else:
                chains.append([element(e_half_mean[m, k, h, rows], per_substring)])
        return _HalfSection(chains, self.bypass_v, float(self.parts.pv_params.Isc) / strings, rows)

    def _part_irradiance(self, m: int, rows: np.ndarray, shaded: np.ndarray) -> np.ndarray:
        """A cell of module ``m`` on the steps ``rows``: its irradiance at the beam ``shaded`` fraction."""
        fraction = np.zeros(len(self.scale))
        fraction[rows] = shaded
        return self.parts.irradiance(fraction, self._sky_view[m])[rows]

    def _substring_voltage(self, current: np.ndarray, parts: Any, rows: Any) -> np.ndarray:
        """One substring's voltage at ``current`` on the mismatched steps ``rows``, held by its bypass diode."""
        shape = (-1,) + (1,) * (current.ndim - 1)
        voltage = np.zeros(current.shape)
        for params in parts:
            voltage += _part_voltage(
                current,
                [p[rows].reshape(shape) for p in params],
                self.mismatched[rows] if self.mismatched.size else rows,
                self._solver_location,
            )
        return np.maximum(voltage, -self.bypass_v)

    def _voltage(self, current: np.ndarray, select: np.ndarray | None = None) -> np.ndarray:
        """The string's voltage before its cable at module-level ``current``.

        ``select`` holds positions among the mismatched steps, one per row of
        ``current``; all of them, in order, when None.
        """
        if select is None:
            select = np.arange(self.mismatched.size)
        reference = self._substring_voltage(current, self._reference, select)
        total = np.zeros(current.shape)
        for substring in self._substrings:
            voltage = reference.copy()
            mine = np.flatnonzero(substring.own[select])
            if mine.size:
                voltage[mine] = self._substring_voltage(current[mine], substring.parts, select[mine])
            if substring.section is not None:
                cut = np.flatnonzero(substring.split[select])
                if cut.size:
                    voltage[cut] = substring.section.voltage(current[cut], substring.position[select[cut]])
            total += substring.weight[select].reshape((-1,) + (1,) * (current.ndim - 1)) * voltage
        return total

    def _current_grid(self) -> np.ndarray:
        """Each mismatched step's module-level currents for its curve, dense below every photocurrent."""
        currents = self._photocurrents
        levels = np.quantile(currents, [0.0, 0.25, 0.5, 0.75, 1.0], axis=0).T
        top = currents.max(axis=0)
        unit = np.linspace(0.0, 1.0, _CURVE_POINTS)
        knee = np.array([0.98, 0.995])
        # Negative current, above open circuit, for the start-up voltage of
        # strings in parallel: a brighter string can drive up to its own
        # short-circuit current back through this one.
        reverse = -float(self.parts.pv_params.Isc) * 1.5 * np.geomspace(1e-4, 1.0, 24)
        pieces = [top[:, None] * unit[None, :], np.broadcast_to(reverse, (len(top), reverse.size))]
        for j in range(levels.shape[1]):
            pieces.append(levels[:, j : j + 1] * np.concatenate((unit[:: max(_CURVE_POINTS // 24, 1)], knee))[None, :])
        # Every part's own knee, and both sides of its short-circuit current,
        # where its substring drops to the bypass diode: the table then reads
        # the voltage's jump there at that current.
        pieces.append((currents.T[:, :, None] * knee[None, None, :]).reshape(len(top), -1))
        pieces.append(self._short_circuits.T * (1.0 - _EDGE))
        above = self._short_circuits.T * (1.0 + _EDGE)
        pieces.append(above + _ABSOLUTE_EDGE if np.isfinite(self.breakdown_v) else above)
        return np.sort(np.concatenate(pieces, axis=1), axis=1)

    def _mismatched_curve(self) -> None:
        rows = self.mismatched
        scale = self.scale[rows]
        grid = self._current_grid()
        bare = self._voltage(grid)
        drop = (scale * self.cable_ohm)[:, None] * grid
        self._table_i = grid
        self._table_v = bare - drop
        self.v_oc[rows] = self._voltage(np.zeros(len(rows)))
        everything = np.arange(len(rows))
        unlimited = np.full(len(rows), np.inf)
        bare_power, bare_current = self._refine(everything, grid, bare, False, unlimited, -np.inf, np.inf)
        self.mpp_bare[rows] = bare_power
        if self.cable_ohm == 0:
            # Without a cable both curves are one.
            power, current = bare_power, bare_current
        else:
            power, current = self._refine(everything, grid, self._table_v, True, unlimited, -np.inf, np.inf)
        self.mpp[rows] = power
        self.i_mp[rows] = scale * current
        with np.errstate(divide="ignore", invalid="ignore"):
            self.v_mp[rows] = np.where(scale * current > 0, power / (scale * current), 0.0)

    @cached_property
    def _dark_params(self) -> list[np.ndarray]:
        """Generate dark-step parameters only when their current is queried."""
        rows = self.dark
        params = list(self.parts.diode_parameters(self.mean_irradiance[rows], rows))
        params[2] = params[2] + self.scale[rows] * self.cable_ohm / self.modules
        return params

    @cached_property
    def _reverse_curve(self) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
        """Table the reverse branch on its first query, keeping the forward MPP grid."""
        rows = self.mismatched
        params = self.parts.diode_parameters(self.mean_irradiance[rows], rows)
        saturation = np.asarray(params[1])
        amps = np.r_[0.0, np.geomspace(1e-16, 1.5 * float(self.parts.pv_params.Isc), _REVERSE_POINTS)]
        current = np.broadcast_to(-amps, (len(rows), len(amps)))
        self._extend_reverse(current[:, -1], np.arange(len(rows)))
        corners = []
        for substring in self._substrings:
            # A section merged into an alike one has no split step and no
            # reverse band of its own; _extend_reverse skips it the same way.
            if substring.section is not None and substring.split.any():
                corner = np.zeros(len(rows))
                split = substring.split
                mapping, reverse_i, _ = substring.section._reverse_bands[0]
                corner[split] = reverse_i[mapping[substring.position[split]], -1]
                corners.append(np.clip(corner, current[:, -1], 0.0))
        if corners:
            edges = [
                np.clip(corner * factor, current[:, -1], 0.0) for corner in corners for factor in (0.96, 1.0, 1.04)
            ]
            current = np.sort(np.column_stack((current, *edges)), axis=1)[:, ::-1]
        voltage = self._voltage(current) - (self.scale[rows] * self.cable_ohm)[:, None] * current
        log_current = np.log1p(-current / saturation[:, None])
        polynomial = _interpolation_coefficients(voltage, log_current)
        if corners:
            start = np.clip(np.arange(current.shape[1] - 1) - 2, 0, current.shape[1] - 6)
            for corner in corners:
                crosses = (current[:, start] >= corner[:, None]) & (current[:, start + 5] <= corner[:, None])
                polynomial[2][crosses] = False
        return voltage, saturation, (*polynomial, -current)

    def _terminal_voltage(self, current: np.ndarray, select: np.ndarray, cabled: bool) -> np.ndarray:
        voltage = self._voltage(current, select)
        if cabled:
            voltage = voltage - self.scale[self.mismatched[select]] * self.cable_ohm * current
        return voltage

    def _refine(
        self,
        select: np.ndarray,
        grid: np.ndarray,
        table: np.ndarray,
        cabled: bool,
        current_limit: np.ndarray,
        v_min: float,
        v_max: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The best power and its module-level current on the mismatched steps ``select``, within the limits.

        The table is exact at its points. Brackets around its best local
        maxima, and around where the voltage range and the current limit cut
        the curve, are refined on the exact curve: cut to what the limits
        allow by bisection, then searched by golden section.
        """
        scale = self.scale[self.mismatched[select]]
        rows = np.arange(len(select))
        points = grid.shape[1]
        feasible = (table >= v_min) & (table <= v_max) & (grid <= current_limit[:, None])
        power = np.where(feasible, scale[:, None] * grid * table, -np.inf)
        best_power = np.max(power, axis=1).clip(min=0.0)
        best_current = grid[rows, np.argmax(power, axis=1)]
        # A repeated current, to rounding, is one point of the curve: only its
        # first copy can be a peak.
        tolerance = 1e-9 * np.abs(grid).max(axis=1, keepdims=True)
        repeat = np.zeros_like(grid, dtype=bool)
        repeat[:, 1:] = grid[:, 1:] - grid[:, :-1] <= tolerance
        # Peaks among distinct currents: a repeat's power, which differs only
        # by rounding, does not compete with its first copy.
        distinct = np.where(repeat, -np.inf, power)
        peak = np.zeros_like(power, dtype=bool)
        peak[:, 1:-1] = (distinct[:, 1:-1] >= distinct[:, :-2]) & (distinct[:, 1:-1] >= distinct[:, 2:])
        peak[:, 0] = distinct[:, 0] >= distinct[:, 1]
        peak[:, -1] = distinct[:, -1] >= distinct[:, -2]
        candidate = peak & feasible & ~repeat
        ranked = np.argsort(np.where(candidate, power, -np.inf), axis=1)[:, ::-1][:, :_REFINED_PEAKS]

        def neighbours(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # The nearest distinct currents below and above point ``k``.
            here = grid[rows, k][:, None]
            below = np.clip((grid < here - tolerance).sum(axis=1) - 1, 0, points - 1)
            above = np.clip((grid <= here + tolerance).sum(axis=1), 0, points - 1)
            return below, above

        brackets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for j in range(ranked.shape[1]):
            k = ranked[:, j]
            below, above = neighbours(k)
            brackets.append((below, above, candidate[rows, k]))
        # Where a limit cuts the curve between two points, the best point can
        # lie between them with neither point allowed.
        if np.isfinite(v_max):
            k = np.clip((table > v_max).sum(axis=1), 1, points - 1)
            brackets.append((k - 1, k, (table[:, 0] > v_max) & (table[:, -1] <= v_max)))
        if np.isfinite(v_min):
            k = np.clip((table >= v_min).sum(axis=1), 1, points - 1)
            brackets.append((k - 1, k, (table[:, 0] >= v_min) & (table[:, -1] < v_min)))
        if np.isfinite(current_limit).any():
            k = np.clip((grid <= current_limit[:, None]).sum(axis=1), 1, points - 1)
            brackets.append((k - 1, k, np.isfinite(current_limit) & (grid[:, -1] > current_limit)))

        def at(current: np.ndarray) -> np.ndarray:
            # The power at ``current``; -inf where the limits do not allow it.
            voltage = self._terminal_voltage(current, select, cabled)
            allowed = (voltage >= v_min) & (voltage <= v_max) & (current <= current_limit)
            return np.where(allowed, scale * current * voltage, -np.inf)

        def bisect(low: np.ndarray, high: np.ndarray, target: float) -> tuple[np.ndarray, np.ndarray]:
            # The voltage falls with current: the currents just above and just
            # below ``target`` where it crosses or jumps across it.
            for _ in range(_BISECTION_STEPS):
                middle = 0.5 * (low + high)
                above = self._terminal_voltage(middle, select, cabled) > target
                low, high = np.where(above, middle, low), np.where(above, high, middle)
            return low, high

        for lo_k, hi_k, usable in brackets:
            if not usable.any():
                continue
            low, high = grid[rows, lo_k], grid[rows, hi_k]
            v_low, v_high = table[rows, lo_k], table[rows, hi_k]
            ok = usable & (v_high <= v_max) & (v_low >= v_min) & (low <= current_limit)
            if np.isfinite(v_max):
                cut = ok & (v_low > v_max)
                if cut.any():
                    above, below = bisect(low.copy(), high.copy(), v_max)
                    low = np.where(cut, below, low)
                    # The current at v_max is at least the one just above it, also where the voltage
                    # falls past v_max at a bypass diode's switch.
                    value = np.where(cut & (above <= current_limit), scale * above * v_max, -np.inf)
                    better = value > best_power
                    best_power = np.where(better, value, best_power)
                    best_current = np.where(better, above, best_current)
            if np.isfinite(v_min):
                cut = ok & (v_high < v_min)
                if cut.any():
                    high = np.where(cut, bisect(low.copy(), high.copy(), v_min)[0], high)
            high = np.minimum(high, current_limit)
            ok &= low <= high
            if not ok.any():
                continue
            a, b = low.copy(), np.where(ok, high, low)
            c, d = b - _GOLDEN_RATIO * (b - a), a + _GOLDEN_RATIO * (b - a)
            fc, fd = at(c), at(d)
            for _ in range(_GOLDEN_STEPS):
                # Each step keeps one interior point and evaluates one new one.
                left = fc >= fd
                a, b = np.where(left, a, c), np.where(left, d, b)
                new = np.where(left, b - _GOLDEN_RATIO * (b - a), a + _GOLDEN_RATIO * (b - a))
                fnew = at(new)
                c, d, fc, fd = (
                    np.where(left, new, d),
                    np.where(left, c, new),
                    np.where(left, fnew, fd),
                    np.where(left, fc, fnew),
                )
            for point in (low, np.where(ok, high, low), 0.5 * (a + b)):
                value = np.where(ok, at(point), -np.inf)
                better = value > best_power
                best_power = np.where(better, value, best_power)
                best_current = np.where(better, point, best_current)
        return best_power.clip(min=0.0), best_current

    # -- the solver's view ---------------------------------------------------------------------

    def constrained_mpp(
        self, rows: np.ndarray, v_min: float, v_max: float, current_limit: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The string's best power, and its terminal voltage, on the steps ``rows`` (a boolean mask) with
        the voltage in ``[v_min, v_max]`` and the current at most ``current_limit``; 0 where no point
        qualifies."""
        selected = np.flatnonzero(rows)
        out = np.zeros(selected.size)
        voltage = np.zeros(selected.size)
        feasible = (self.v_oc[selected] >= v_min) & (current_limit >= 0.0) & (v_min <= v_max)
        mismatched = np.isin(selected, self.mismatched) & feasible
        if mismatched.any():
            select = np.searchsorted(self.mismatched, selected[mismatched])
            scale = self.scale[selected[mismatched]]
            with np.errstate(divide="ignore", invalid="ignore"):
                limit = np.where(scale > 0, current_limit / scale, np.inf)
            if self._compiled is not None:
                chosen = _CompiledSteps(*(values[select] for values in self._compiled))
                power, current, _ = self._solve_compiled(chosen, scale, self.cable_ohm, v_min, v_max, limit)
            else:
                power, current = self._refine(
                    select, self._table_i[select], self._table_v[select], True, limit, v_min, v_max
                )
            out[mismatched] = power
            with np.errstate(divide="ignore", invalid="ignore"):
                voltage[mismatched] = np.where(power > 0, power / (scale * current), 0.0)
        uniform = feasible & np.isin(selected, self.uniform)
        if uniform.any():
            out[uniform], voltage[uniform] = self._uniform_constrained(selected[uniform], v_min, v_max, current_limit)
        return out, voltage

    def _uniform_constrained(
        self, steps: np.ndarray, v_min: float, v_max: float, current_limit: float
    ) -> tuple[np.ndarray, np.ndarray]:
        positions = np.searchsorted(self.uniform, steps)
        params = [p[positions] for p in self._uniform_params]
        scale = self.scale[steps]
        v_mp, i_mp = self.v_mp[steps], self.i_mp[steps]
        result = self.mpp[steps].copy()
        operating_v = v_mp.copy()
        bound = (v_mp < v_min) | (v_mp > v_max) | (i_mp > current_limit)
        if not bound.any():
            return result, operating_v
        # One module's curve: the best point is the nearest edge of what the limits allow.
        p = [x[bound] for x in params]
        s = scale[bound]
        with np.errstate(divide="ignore", invalid="ignore"):
            module_limit = np.where(s > 0, current_limit / s, np.inf)
        feasible = (v_min <= self.v_oc[steps[bound]]) & (v_min <= v_max) & (module_limit >= 0.0)
        at_limit = np.zeros(int(bound.sum()))
        binding = feasible & np.isfinite(module_limit) & (module_limit < p[0])
        if binding.any():
            isc = _solver.current(
                0.0,
                *[x[binding] for x in p],
                stage="string_isc",
                steps=steps[bound][binding],
                location=self._solver_location,
            )
            binding[binding] = module_limit[binding] < isc
        if binding.any():
            at_limit[binding] = self.modules * _solver.voltage(
                module_limit[binding],
                *[x[binding] for x in p],
                stage="string_current_limit",
                location=self._solver_location,
                steps=steps[bound][binding],
            ).clip(min=0.0)
        lower = np.maximum(v_min, at_limit)
        feasible &= lower <= np.minimum(v_max, self.v_oc[steps[bound]])
        voltage = np.where(feasible, np.clip(v_mp[bound], lower, v_max), 0.0)
        current = s * np.clip(
            _solver.current(
                voltage / self.modules,
                *p,
                stage="string_voltage_limit",
                feasible=feasible,
                steps=steps[bound],
                location=self._solver_location,
            ),
            0.0,
            None,
        )
        result[bound] = np.where(feasible, np.minimum(voltage * current, result[bound]), 0.0)
        operating_v[bound] = np.where(result[bound] > 0, voltage, 0.0)
        return result, operating_v

    def _require_table(self) -> None:
        if self._compiled is not None:
            raise ValueError("A curve built with compiled=True has no table, so it only gives its best points")

    def current(self, voltage: np.ndarray, rows: np.ndarray, signed: bool = False) -> np.ndarray:
        """The string's current at terminal ``voltage`` on the steps ``rows``, a boolean mask.

        ``voltage`` has one row per selected step and any further columns. The
        current is never negative unless ``signed``, as when solving where
        strings in parallel cancel at open circuit.
        """
        self._require_table()
        selected = np.flatnonzero(rows)
        out = np.zeros(voltage.shape)
        if not selected.size:
            return out
        uniform = np.isin(selected, self.uniform)
        if uniform.any():
            positions = np.searchsorted(self.uniform, selected[uniform])
            shape = (-1,) + (1,) * (voltage.ndim - 1)
            params = [p[positions].reshape(shape) for p in self._uniform_params]
            scale = self.scale[selected[uniform]].reshape(shape)
            module = np.asarray(
                _solver.current(
                    voltage[uniform] / self.modules,
                    *params,
                    stage="string_current",
                    steps=selected[uniform],
                    location=self._solver_location,
                ),
                dtype=float,
            )
            out[uniform] = scale * (module if signed else np.clip(module, 0.0, None))
        mismatched = np.isin(selected, self.mismatched)
        dark = np.isin(selected, self.dark)
        if dark.any():
            positions = np.searchsorted(self.dark, selected[dark])
            shape = (-1,) + (1,) * (voltage.ndim - 1)
            params = [p[positions].reshape(shape) for p in self._dark_params]
            module = _solver.current(
                voltage[dark] / self.modules,
                *params,
                stage="string_current",
                steps=selected[dark],
                location=self._solver_location,
            )
            scale = self.scale[selected[dark]].reshape(shape)
            out[dark] = scale * (module if signed else np.clip(module, 0.0, None))
        if mismatched.any():
            positions = np.searchsorted(self.mismatched, selected[mismatched])
            table_v, table_i = self._table_v, self._table_i
            if positions.size != len(table_v):
                table_v, table_i = table_v[positions], table_i[positions]
            scale = self.scale[selected[mismatched]]
            target = voltage[mismatched]
            columns = target.reshape(len(positions), -1)
            values = np.stack([_table_current(table_v, table_i, columns[:, j]) for j in range(columns.shape[1])], 1)
            if signed:
                reverse = columns > self.v_oc[selected[mismatched], None]
                if reverse.any():
                    reverse_v, saturation, coefficients = self._reverse_curve
                    active = reverse.any(axis=1)
                    select = positions[active]
                    measured = -_polynomial_interp(
                        reverse_v,
                        coefficients,
                        columns[active],
                        select,
                        saturation,
                    )
                    values[active] = np.where(reverse[active], measured, values[active])
                    missing = columns > reverse_v[positions, -1:]
                    if missing.any():
                        r, c = np.nonzero(missing)
                        values[r, c] = self._reverse_current(columns[r, c], positions[r], values[r, c])
            out[mismatched] = (scale[:, None] * values).reshape(target.shape)
        return out

    def terminal_voltage(self, current: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """The string's voltage after its cable at module-level ``current``, exact.

        ``current`` has one row per position among the mismatched steps and
        any number of columns.
        """
        self._require_table()
        drop = self.scale[self.mismatched[positions]] * self.cable_ohm
        return self._voltage(current, positions) - drop.reshape((-1,) + (1,) * (current.ndim - 1)) * current

    def table_bounds(
        self, low_v: np.ndarray, high_v: np.ndarray, positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Module-level currents of the table's points that bound the curve's at ``high_v`` from below and
        at ``low_v`` from above, one per position among the mismatched steps."""
        self._require_table()
        points = self._table_v.shape[1]
        below = _table_position(self._table_v, positions, high_v) - 1
        above = _table_position(self._table_v, positions, low_v)
        return self._table_i[positions, np.maximum(below, 0)], self._table_i[positions, np.minimum(above, points - 1)]

    def table_bracket(self, voltage: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The table's voltages two intervals below and above each ``voltage`` on the steps ``rows``.

        These are initial search brackets, not bounds on the exact peak's
        displacement from a chord's peak. The caller must check optima at
        their edges. Repeated voltages count once; ``voltage`` itself on the
        steps without a table.
        """
        self._require_table()
        below, above = voltage.astype(float), voltage.astype(float)
        selected = np.flatnonzero(rows)
        mismatched = np.isin(selected, self.mismatched)
        if mismatched.any():
            positions = np.searchsorted(self.mismatched, selected[mismatched])
            target = voltage[mismatched]
            select = np.repeat(positions, target.reshape(len(positions), -1).shape[1])
            table_v, points = self._table_v, self._table_v.shape[1]
            low, high = target.ravel(), target.ravel()
            for _ in range(2):
                # The next distinct voltage of the table on either side.
                above_high = _table_position(table_v, select, high)
                high = np.where(above_high > 0, table_v[select, np.maximum(above_high - 1, 0)], high)
                below_low = _table_position(table_v, select, np.nextafter(low, -np.inf))
                low = np.where(below_low < points, table_v[select, np.minimum(below_low, points - 1)], low)
            below[mismatched], above[mismatched] = low.reshape(target.shape), high.reshape(target.shape)
        return below, above

    def _extend_reverse(self, current: np.ndarray, select: np.ndarray) -> None:
        """Give each split substring enough reverse range for the string's current."""
        for substring in self._substrings:
            if substring.section is not None:
                split = substring.split[select]
                if split.any():
                    substring.section.extend_reverse(current[split], substring.position[select[split]])

    def _reverse_current(self, voltage: np.ndarray, select: np.ndarray, initial: np.ndarray) -> np.ndarray:
        """Invert the exact reverse branch, so its table cannot create a jump at darkness."""
        steps = self.mismatched[select]
        drop = self.scale[steps] * self.cable_ohm

        def at(current: np.ndarray) -> np.ndarray:
            self._extend_reverse(current, select)
            return self._voltage(current, select) - drop * current

        def fail(message: str, bad: np.ndarray) -> None:
            raise _solver._problem(message, "string_reverse_current", bad, params, steps, self._solver_location)

        params = list(self.parts.diode_parameters(self.mean_irradiance[steps], steps))
        tolerance = 1e-8 + 1e-10 * np.abs(voltage)
        low = self._table_i[select, 0].copy()
        high = np.zeros(len(select))
        for _ in range(8):
            expand = at(low) < voltage
            if not expand.any():
                break
            low = np.where(expand, low * 2.0, low)
        bracket_low, bracket_high = at(low), at(high)
        invalid = (
            ~np.isfinite(bracket_low)
            | ~np.isfinite(bracket_high)
            | (bracket_low < voltage - tolerance)
            | (bracket_high > voltage + tolerance)
        )
        if invalid.any():
            fail("Electrical reverse-current bracket failed", invalid)
        # The mean module is a close starting point when every part is dark;
        # interpolation is closer for a lit string with uneven shading.
        params[2] = params[2] + drop / self.modules
        mean = _solver.current(
            voltage / self.modules, *params, stage="string_current", steps=steps, location=self._solver_location
        )
        current = np.clip(np.where(mean < 0, mean, initial), low, high)
        for iteration in range(60):
            found = at(current)
            done = np.abs(found - voltage) <= tolerance
            if done.all():
                break
            low = np.where(~done & (found > voltage), current, low)
            high = np.where(~done & (found <= voltage), current, high)
            candidate = (low + high) / 2
            if iteration < 6:
                delta = np.maximum(np.abs(current) * 1e-4, 1e-14)
                slope = (found - at(current - delta)) / delta
                newton = current - np.divide(found - voltage, slope, out=np.zeros_like(current), where=slope != 0)
                candidate = np.where((newton > low) & (newton < high), newton, candidate)
            current = np.where(done, current, candidate)
        residual = at(current) - voltage
        invalid = ~np.isfinite(current) | ~np.isfinite(residual) | (np.abs(residual) > tolerance)
        if invalid.any():
            fail("Electrical reverse-current residual failed", invalid)
        return current

    def own_mean_power(self) -> np.ndarray:
        """The string's power at its maximum power point with every module at the string's mean irradiance, bare."""
        steps = len(self.scale)
        power = np.zeros(steps)
        rows = np.flatnonzero((self.mean_irradiance > 0) & (self.scale > 0))
        if rows.size:
            params = self.parts.diode_parameters(self.mean_irradiance[rows], rows)
            mpp = _solver.mpp(*params, stage="string_mpp", steps=rows, location=self._solver_location)
            power[rows] = self.modules * self.scale[rows] * np.asarray(mpp["p_mp"], dtype=float)
        return power


def _part_voltage(
    current: np.ndarray, params: Sequence[np.ndarray], steps: Any = None, location: Any = None
) -> np.ndarray:
    """A part's voltage at ``current``: its forward curve up to its short-circuit current, its breakdown beyond.

    ``params`` are its single-diode parameters, its short-circuit current and
    its cells' summed breakdown voltage, broadcastable against ``current``.
    Without a breakdown voltage (-inf) the part carries no more than its
    short-circuit current.
    """
    *diode, short_circuit, breakdown = params
    part = _solver.voltage(
        current, *diode, stage="part_voltage", steps=steps, feasible=current <= short_circuit, location=location
    )
    part = np.asarray(part, dtype=float)
    return np.where(current > short_circuit, breakdown, part)


def _table_position(table_v: np.ndarray, select: np.ndarray, voltage: np.ndarray) -> np.ndarray:
    """How many points of row ``select`` of the table lie above each ``voltage``, the voltages falling along it."""
    points = table_v.shape[1]
    low, high = np.zeros(voltage.size, dtype=int), np.full(voltage.size, points, dtype=int)
    for _ in range(points.bit_length()):
        middle = (low + high) // 2
        greater = table_v[select, np.minimum(middle, points - 1)] > voltage
        active = low < high
        low = np.where(active & greater, middle + 1, low)
        high = np.where(active & ~greater, middle, high)
    return low


def _table_current(table_v: np.ndarray, table_i: np.ndarray, voltage: np.ndarray, signed: bool = False) -> np.ndarray:
    """Each row's current at ``voltage`` on its curve, the voltages falling along the row.

    Above the open-circuit voltage the current is 0, or, when ``signed``,
    the curve's first segment extended into negative current.
    """
    points = table_v.shape[1]
    index = np.arange(len(voltage))
    low, high = np.zeros(len(voltage), dtype=int), np.full(len(voltage), points, dtype=int)
    for _ in range(points.bit_length()):
        middle = (low + high) // 2
        greater = table_v[index, np.minimum(middle, points - 1)] > voltage
        active = low < high
        low = np.where(active & greater, middle + 1, low)
        high = np.where(active & ~greater, middle, high)
    above = low
    upper = np.clip(above, 1, points - 1)
    lower = upper - 1
    v0, v1 = table_v[index, lower], table_v[index, upper]
    i0, i1 = table_i[index, lower], table_i[index, upper]
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.clip(np.where(v0 != v1, (v0 - voltage) / (v0 - v1), 0.0), 0.0, 1.0)
        current = i0 + weight * (i1 - i0)
        if signed:
            # Above open circuit, extend the curve's first segment of falling
            # voltage into negative current.
            first = np.argmax(table_v < table_v[:, :1] - 1e-9, axis=1)
            vf, i_first = table_v[index, first], table_i[index, first]
            slope = np.where(first > 0, (i_first - table_i[:, 0]) / (vf - table_v[:, 0]), 0.0)
            extended = table_i[:, 0] + slope * (voltage - table_v[:, 0])
            current = np.where(above == 0, extended, current)
        else:
            # The reverse-current part of the table lies above open circuit.
            current = np.clip(np.where(above == 0, 0.0, current), 0.0, None)
    return np.where(above >= points, table_i[:, -1], current)


def _interpolation_coefficients(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    """Local six-point polynomials, with linear interpolation at repeated knots."""
    rows, points = x.shape
    start = np.clip(np.arange(points - 1) - 2, 0, points - 6)
    stencil = start[:, None] + np.arange(6)
    width = np.diff(x)
    nodes = np.take(x, stencil, axis=1) - x[:, :-1, None]
    np.divide(nodes, width[:, :, None], out=nodes, where=width[:, :, None] != 0)
    coefficients = np.take(y, stencil, axis=1).copy()
    valid = (width > 0) & np.all(np.diff(nodes, axis=2) > 0, axis=2)
    for order in range(1, 6):
        delta = coefficients[:, :, order:] - coefficients[:, :, order - 1 : -1]
        span = nodes[:, :, order:] - nodes[:, :, :-order]
        coefficients[:, :, order:] = np.divide(delta, span, out=np.zeros_like(delta), where=span != 0)
    return nodes, coefficients, valid, y


def _polynomial_interp(
    x: np.ndarray, polynomial: tuple[np.ndarray, ...], query: np.ndarray, select: np.ndarray, saturation: np.ndarray
) -> np.ndarray:
    """Evaluate the local polynomial, bounded by its interval's endpoint values."""
    nodes, coefficients, valid, y, amps = polynomial
    x = x[select]
    rows, points = x.shape
    span = float(np.max(x) - np.min(x)) + 1.0
    offset = (np.arange(rows) * 2.0 * span)[:, None]
    clipped = np.clip(query, x[:, :1], x[:, -1:])
    position = np.searchsorted((x + offset).ravel(), (clipped + offset).ravel(), side="left").reshape(query.shape)
    interval = np.clip(position - 1 - (np.arange(rows) * points)[:, None], 0, points - 2)
    row = np.arange(rows)[:, None]
    left, right = x[row, interval], x[row, interval + 1]
    fraction = np.divide(clipped - left, right - left, out=np.zeros_like(clipped), where=right > left)
    source = select[:, None]
    c, n = coefficients[source, interval], nodes[source, interval]
    value = c[:, :, -1]
    for order in range(4, -1, -1):
        value = c[:, :, order] + (fraction - n[:, :, order]) * value
    lower, upper = y[source, interval], y[source, interval + 1]
    linear = amps[source, interval] + fraction * (amps[source, interval + 1] - amps[source, interval])
    measured = saturation[select, None] * np.expm1(np.clip(value, lower, upper))
    return np.where(valid[source, interval], measured, linear)


def _rowwise_interp(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Row by row, ``y`` at ``query`` on the piecewise-linear curve through ``(x, y)``.

    ``x`` rises along each row; ``query`` has one row per row of ``x`` and
    any number of columns, and holds at the ends of its row's ``x``.
    """
    rows, points = x.shape
    span = float(np.nanmax(x) - np.nanmin(x)) + 1.0
    offset = (np.arange(rows, dtype=float) * 2.0 * span)[:, None]
    clipped = np.clip(query, x[:, :1], x[:, -1:])
    flat = (x + offset).ravel()
    # On a run of equal ``x`` this takes the first point's ``y``.
    position = np.searchsorted(flat, (clipped + offset).ravel(), side="left").reshape(query.shape)
    index = np.clip(position - 1 - (np.arange(rows) * points)[:, None], 0, points - 2)
    x0, x1 = np.take_along_axis(x, index, 1), np.take_along_axis(x, index + 1, 1)
    y0, y1 = np.take_along_axis(y, index, 1), np.take_along_axis(y, index + 1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(x1 > x0, (clipped - x0) / (x1 - x0), 0.0)
    return y0 + weight * (y1 - y0)


class _Substring(NamedTuple):
    """Identical substrings of a string, on its mismatched steps.

    ``weight`` is how many substrings each step's curve stands for: their
    count, plus any substrings lit alike on that step, or 0 where another
    group solves it. ``parts`` are the substring's parts in series; ``own`` marks the steps
    they are solved on, the others sharing the brightest substring's curve.
    On the ``split`` steps its parallel strings are shaded differently and
    ``section`` holds it instead, at row ``position`` of its table.
    """

    weight: np.ndarray
    parts: list[tuple[np.ndarray, ...]]
    own: np.ndarray
    section: _HalfSection | None
    split: np.ndarray
    position: np.ndarray


class _HalfSection:
    """A substring of parallel cell strings shaded differently, on the mismatched steps it was built on.

    Each string is its parts in series and carries at most its smallest
    part's short-circuit current. The strings share the substring's voltage
    and add their currents; the bypass diode holds the substring at minus its
    forward voltage once their sum falls short of the string's current.
    """

    def __init__(
        self, chains: list[list[tuple[np.ndarray, ...]]], bypass_v: float, chain_isc: float, steps: Any = None
    ) -> None:
        self.bypass_v = bypass_v
        rows = chains[0][0][0].shape[0]
        unit = np.unique(
            np.concatenate((np.linspace(0.0, 1.0, _STRING_POINTS - 64), 1.0 - np.geomspace(1e-7, 0.25, 40)))
        )
        # Above its open circuit a chain takes current back from the others,
        # up to what the brightest of them drives: at least a chain's
        # short-circuit current at STC (``chain_isc``), whatever its own light.
        caps = [np.min([p[5] for p in parts], axis=0) for parts in chains]
        reach = np.maximum(np.max(caps, axis=0), chain_isc)
        reverse = -1.5 * np.geomspace(1e-4, 1.0, 24)[::-1]
        tables = []
        knees = []
        brightest: list[np.ndarray] = []
        corners = []
        top = np.full(rows, -np.inf)
        for parts, cap in zip(chains, caps, strict=True):
            part_caps = np.asarray([p[5] for p in parts])
            breaks = np.isfinite(parts[0][6]).any()
            pieces = [reach[:, None] * reverse[None, :]]
            if breaks:
                # Past its short-circuit current a part holds at its breakdown
                # voltage, so the chain carries current up to its largest
                # part's, each part's jump tabled on both sides.
                pieces.append(part_caps.max(axis=0)[:, None] * unit[None, :])
                below = part_caps[:, :, None] * (1.0 - np.geomspace(1e-7, 0.25, 40))[None, None, :]
                above = part_caps[:, :, None] * (1.0 + np.array([_EDGE, 1e-4]))[None, None, :] + _ABSOLUTE_EDGE
                for edges in (below, above):
                    pieces.append(edges.transpose(1, 0, 2).reshape(rows, -1))
                current = np.sort(np.concatenate(pieces, axis=1), axis=1)
            else:
                pieces.append(cap[:, None] * unit[None, :])
                current = np.concatenate(pieces, axis=1)
            voltage = np.zeros(current.shape)
            if not breaks:
                for params in parts:
                    diode = [p[:, None] for p in params[:5]]
                    voltage += np.asarray(
                        _solver.voltage(current, *diode, stage="half_voltage", steps=steps), dtype=float
                    )
            else:
                for params in parts:
                    voltage += _part_voltage(current, [p[:, None] for p in params], steps)
                # The voltages on both sides of each jump, for the substring's voltage grid.
                for part_cap in part_caps:
                    for edge in (part_cap * (1.0 - _EDGE), part_cap * (1.0 + _EDGE) + _ABSOLUTE_EDGE):
                        at = sum(_part_voltage(edge[:, None], [p[:, None] for p in q], steps)[:, 0] for q in parts)
                        corners.append(at)
            # The voltage falls as the current rises: tabled against falling voltage, it rises.
            tables.append((-voltage, current))
            knees.append(np.min([p[0] for p in parts], axis=0))
            if breaks:
                brightest.append(np.max([p[0] for p in parts], axis=0))
            top = np.maximum(top, voltage[:, 0])
        # The substring's current over a grid of voltages from its bypass clamp up past open circuit.
        levels = np.concatenate(
            [np.linspace(0.0, 1.0, _SECTION_POINTS - 8 * len(chains))[None, :].repeat(rows, 0)]
            + [
                ((-t[0][:, [-1, -8, -16, -24, -40, -60, -90, -120]] + bypass_v) / (top + bypass_v)[:, None])
                for t in tables
            ],
            axis=1,
        )
        if corners:
            levels = np.concatenate(
                [levels] + [((np.asarray(c) + bypass_v) / (top + bypass_v))[:, None] for c in corners], axis=1
            )
        volts = np.sort(-bypass_v + np.clip(levels, 0.0, 1.0) * (top + bypass_v)[:, None], axis=1)
        total = np.zeros(volts.shape)
        for falling, current in tables:
            total += _rowwise_interp(falling, current, -volts)
        # Current rises as the voltage falls: the substring's curve against rising current.
        self._current = total[:, ::-1]
        self._voltage = volts[:, ::-1]
        # Where the diode takes over: the most the strings carry together;
        # with breakdown, also the substring's currents at each jump of a
        # string, so the string's own table samples both sides of them.
        self.caps = [self._current[:, -1]]
        if corners:
            at = np.clip(np.stack(corners, axis=1), -bypass_v, top[:, None])
            jumps = np.zeros(at.shape)
            for falling, current in tables:
                jumps += _rowwise_interp(falling, current, -at)
            self.caps.extend(jumps.T)
        self.knees = [sum(knees)] + ([sum(brightest)] if brightest else [])
        self._chains = chains
        self._chain_reach = reach
        self._steps = steps
        self._solver_location = _solver.solver_location()
        self._reverse_reach = np.zeros(rows)
        self._reverse_bands: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    @cached_property
    def _chain_tables(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Recreate the original reverse knots only when an extension needs them."""
        reverse = -1.5 * np.geomspace(1e-4, 1.0, 24)[::-1]
        current = self._chain_reach[:, None] * np.r_[reverse, 0.0][None, :]
        tables = []
        for chain in self._chains:
            voltage = np.zeros(current.shape)
            for part in chain:
                voltage += _solver.voltage(
                    current,
                    *[p[:, None] for p in part[:5]],
                    stage="half_reverse_voltage",
                    steps=self._steps,
                    location=self._solver_location,
                )
            tables.append((-voltage, current))
        return tables

    def extend_reverse(self, current: np.ndarray, rows: np.ndarray) -> None:
        """Append a reverse band without changing the existing forward curve."""
        required = np.zeros(len(self._reverse_reach))
        np.minimum.at(required, rows, current)
        selected = np.flatnonzero(required < self._reverse_reach)
        if not selected.size:
            return
        safe = np.min([-falling[selected, 0] for falling, _ in self._chain_tables], axis=0)
        anchor = np.argmax(self._voltage[selected] <= safe[:, None], axis=1)
        anchor_v = self._voltage[selected, anchor].copy()
        anchor_i = self._current[selected, anchor].copy()
        for mapping, table_i, table_v in self._reverse_bands:
            found = mapping[selected]
            present = found >= 0
            anchor_v[present] = table_v[found[present], 0]
            anchor_i[present] = table_i[found[present], 0]
        photo = [np.min([p[0][selected] for p in chain], axis=0) for chain in self._chains]
        tables = []
        steps = np.asarray(self._steps)[selected] if self._steps is not None else selected
        for k, (chain, (falling, amps)) in enumerate(zip(self._chains, self._chain_tables, strict=True)):
            # One chain may carry the requested reverse current plus all the
            # forward current the other chains can still supply.
            bound = -required[selected] + sum(p for j, p in enumerate(photo) if j != k)
            bound = np.maximum(bound, -amps[selected, 0]) * 1.1
            reverse = -np.geomspace(bound, -amps[selected, 0], _REVERSE_EXTENSION_POINTS, axis=1)[:, :-1]
            volts = np.zeros(reverse.shape)
            for part in chain:
                volts += _solver.voltage(
                    reverse,
                    *[p[selected, None] for p in part[:5]],
                    stage="half_reverse_voltage",
                    steps=steps,
                    location=self._solver_location,
                )
            tables.append(
                (np.concatenate((-volts, falling[selected]), axis=1), np.concatenate((reverse, amps[selected]), axis=1))
            )
        top = np.min([-falling[:, 0] for falling, _ in tables], axis=0)
        volts = anchor_v[:, None] + (top - anchor_v)[:, None] * np.linspace(0.0, 1.0, 2 * _REVERSE_EXTENSION_POINTS)
        total = np.zeros_like(volts)
        for falling, amps in tables:
            total += _rowwise_interp(falling, amps, -volts)
        total[:, 0] = anchor_i
        mapping = np.full(len(self._reverse_reach), -1, dtype=int)
        mapping[selected] = np.arange(len(selected))
        self._reverse_bands.append((mapping, total[:, ::-1], volts[:, ::-1]))
        self._reverse_reach[selected] = total[:, -1]

    def voltage(self, current: np.ndarray, rows: Any) -> np.ndarray:
        """The substring's voltage at ``current`` on the steps ``rows`` of its table."""
        shape = current.shape
        table_i, table_v = self._current[rows], self._voltage[rows]
        query = current.reshape(table_i.shape[0], -1)
        voltage = _rowwise_interp(table_i, table_v, query)
        for mapping, reverse_i, reverse_v in self._reverse_bands:
            selected = mapping[rows]
            present = selected >= 0
            if present.any():
                i, v = reverse_i[selected[present]], reverse_v[selected[present]]
                extended = _rowwise_interp(i, v, query[present])
                voltage[present] = np.where(query[present] < i[:, -1:], extended, voltage[present])
        # Beyond what the strings carry together, the bypass diode takes the current.
        voltage = np.where(query > table_i[:, -1:], -self.bypass_v, voltage)
        return np.maximum(voltage, -self.bypass_v).reshape(shape)

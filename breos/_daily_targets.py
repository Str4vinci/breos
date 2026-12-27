"""One grid-charge target per day, chosen by a gridded dynamic program.

This is private groundwork for daily-persistence smart charging (plan step
7), not public API. It ports the daily-target dynamic program of the legacy
research tool (``tools/compute_a2_daily_sc_oracle.py`` at ``07dc0e40``,
``solve_daily_sc_schedule``). The policy class is the fixed-target
instruction layout with one change: every charge step of a day takes that
day's target, chosen from a grid of usable fractions. The discharge gate, the
reserve, the grid-charge efficiency and the import limit stay as given, with
one exception: under ``overlap_policy = "hold_target"`` a step that may both
discharge and grid-charge holds its target as its discharge floor, so its
reserve is the day's target too (ADR 0002 A18).

The state is stored energy at a day boundary and the stage cost is the day's
import cost less its export revenue, plus an optional wear cost on the energy
the battery discharges. Under a site import limit the load it leaves unserved
comes first: the solve minimises that, then the cost among the schedules that
serve the same load (ADR 0002 A12, amended for 0.9.1). Unserved load has no
price, so on cost alone a schedule that serves less would look cheaper. Standing charges are left out: they are the same for
every schedule and cannot move the argmin. Each transition is one
day of the production dispatch step, :func:`breos._dispatch._dispatch_day`,
run on a scratch buffer by the selected backend. There is no second battery
model to drift from the first.

The value function lives on a uniform grid of stored energy and is read back
by linear interpolation. The forward pass carries the exact, unsnapped
energy, so the grid only limits how close to optimal the schedule is. A
schedule's cost is what production physics gives when the schedule is
replayed, not the planner's own number: the planner holds state of health and
the efficiencies fixed over its whole window, as the legacy tool held them
over a project year.

Days are civil days (ADR 0002 A1), given as the resolved tariff's
``day_starts``, or charge windows (ADR 0002 A19): a "day" then runs from the
start of one charge window to the start of the next
(:func:`charge_window_day_starts`).
The planner only needs a partition of the steps.
Production still advances health on positional degradation windows, so a
closed-loop controller that plans civil days will run a degradation window
in two ``_dispatch_day`` calls when a civil day starts inside it. Carrying
the stored energy and both origins from the first call into the second gives
the same energy as one call. The day-close replacement path must then take
``battery_energy_beginning`` from the call that holds the window's last step.

Two choices depart from the legacy tool on purpose. The terminal refill is
priced at the cheapest step that may grid-charge, not the cheapest step of
the window: energy cannot be bought back in a period the instructions never
charge in, and a cheaper period elsewhere would undervalue what the battery
holds at the end and push a rolling controller to drain it. The refill
target is the max-SOC energy at the last step's temperature, the most the
battery can then hold, rather than at the reference capacity.

The wear cost (ADR 0002 A17) is a planning weight, not a degradation model:
a price per kWh of DC energy drawn from the store (``Battery_Discharge_DC``),
which makes cycling that the price spread only just pays for not worth
choosing. It never enters the replayed cost, and realised ageing still comes
from the degradation model. Discharge alone is counted, not the mean of
charge and discharge: energy charged and still held at the window's end is
not yet cycled, and the terminal refill already values it at energy cost
only. At 0, the default, every decision is the one the planner makes without it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import Any, Callable, Sequence

import numpy as np

from breos._dispatch import (
    L_PV_AC_EXPORT,
    L_SITE_LOAD_UNSERVED,
    R_GRID_IMPORT,
    _day_arguments,
    _dispatch_day_candidates,
    lfp_capacity_factor,
)
from breos.battery import (
    BatteryConfig,
    _dispatch_no_battery_vectorized,
    _pv_inverter_conversion,
    _read_only_view,
    _ResultBuffers,
    _step_energy_cap,
)
from breos.dispatch_instructions import DispatchInstructions
from breos.execution import is_pv_only_dispatch, validate_execution_backend
from breos.tariffs import ResolvedTariff
from breos.utils import get_hours_per_step

# The closed-loop controller replans each day over this many days.
DEFAULT_HORIZON_DAYS = 2
# 0.0, 0.1, ..., 1.0 of the usable window.
DEFAULT_TARGET_LEVELS = 11
DEFAULT_SOC_STATES = 21
# A later level must beat the best so far by more than this to replace it.
_TIE_TOLERANCE = 1e-12
# Schedules whose unserved load differs by no more than this serve the same load.
_UNSERVED_TOLERANCE_WH = 1e-6


def target_grid(target_levels: int | Sequence[float]) -> np.ndarray:
    """The candidate targets, as usable fractions in increasing order.

    An integer ``n`` spaces ``n`` levels evenly from 0 to 1; one level is 0.
    A sequence is taken as the levels themselves. The order matters: ties go
    to the lowest target, so grid energy that does not pay for itself is not
    bought.
    """
    if isinstance(target_levels, Integral) and not isinstance(target_levels, bool):
        if target_levels < 1:
            raise ValueError("'target_levels' must be at least 1")
        return np.linspace(0.0, 1.0, int(target_levels))
    levels = np.array(target_levels, dtype=np.float64)
    if levels.ndim != 1 or len(levels) == 0:
        raise ValueError("'target_levels' must be a positive integer or a non-empty sequence of fractions")
    if not np.isfinite(levels).all() or ((levels < 0.0) | (levels > 1.0)).any():
        raise ValueError("'target_levels' must be fractions between 0 and 1")
    if (np.diff(levels) <= 0.0).any():
        raise ValueError("'target_levels' must be strictly increasing")
    return levels


def daily_target_instructions(
    instructions: DispatchInstructions, day_starts: Sequence[int], targets: Sequence[float] | np.ndarray
) -> DispatchInstructions:
    """``instructions`` with every charge step of day ``d`` targeting ``targets[d]``.

    A charge step is one with a finite grid target; the other steps and every
    other field are kept. ``day_starts`` is the first step of every day
    followed by the step count, as :attr:`ResolvedTariff.day_starts`. A NaN
    target leaves its day with no grid charge.

    A charge step that also allows discharge holds its target
    (``overlap_policy = "hold_target"``, ADR 0002 A14 and A18): its reserve
    becomes the day's target, so the discharge floor follows the target. On
    a NaN day the reserve there is 0, the floor of a target-0 day: with no
    target there is nothing to hold, and the reserve the layout gives such a
    step is only the target it was built with.
    """
    starts = _checked_day_starts(day_starts, len(instructions))
    values = np.asarray(targets, dtype=np.float64)
    n_days = len(starts) - 1
    if values.shape != (n_days,):
        raise ValueError(f"'targets' must hold one target per day ({n_days}), got shape {values.shape}")
    per_step = np.repeat(values, np.diff(starts))
    base = instructions.grid_target_fraction
    reserve = instructions.reserve_fraction
    held = instructions.discharge_allowed & ~np.isnan(base)
    if held.any():
        reserve = np.where(held, np.nan_to_num(per_step, nan=0.0), reserve)
    return DispatchInstructions(
        discharge_allowed=instructions.discharge_allowed,
        reserve_fraction=reserve,
        grid_target_fraction=np.where(np.isnan(base), np.nan, per_step),
        grid_charge_efficiency=instructions.grid_charge_efficiency,
        grid_import_limit_w=instructions.grid_import_limit_w,
    )


def charge_window_starts(charge: np.ndarray, *, previous_charge: bool = False) -> np.ndarray:
    """Where a charge window starts: a charge step that does not follow one.

    ``charge`` marks the charge steps in time order. A window is a maximal run
    of consecutive charge steps, so adjacent charge periods form one window and
    a window may cross midnight or last several days (an off-peak weekend).
    ``previous_charge`` says whether the step before the first was a charge
    step; the first step starts a window when it is a charge step and that one
    was not.
    """
    charge = np.asarray(charge, dtype=np.bool_)
    before = np.empty_like(charge)
    if len(charge):
        before[0] = previous_charge
        before[1:] = charge[:-1]
    return charge & ~before


def charge_window_day_starts(instructions: DispatchInstructions) -> tuple[int, ...]:
    """Day starts that give one target per charge window, for a planning problem.

    A charge step is one with a finite grid target. Each window start begins
    a planning day that runs to the next window start, so a target holds from
    its window's start until the next window starts. Step 0 always begins a
    day: the steps before the first window, if any, form a day of their own.
    """
    charge = ~np.isnan(instructions.grid_target_fraction)
    starts = np.flatnonzero(charge_window_starts(charge))
    return (0, *(int(start) for start in starts if start > 0), len(instructions))


def _checked_day_starts(day_starts: Sequence[int], n_steps: int) -> np.ndarray:
    starts = np.asarray(day_starts)
    if starts.ndim != 1 or len(starts) < 1 or not np.issubdtype(starts.dtype, np.integer):
        raise ValueError("'day_starts' must be a 1-D sequence of step positions")
    if starts[0] != 0 or starts[-1] != n_steps or (np.diff(starts) <= 0).any():
        raise ValueError(
            f"'day_starts' must rise strictly from 0 to the step count ({n_steps}), as ResolvedTariff.day_starts does"
        )
    return starts.astype(np.int64)


@dataclass(frozen=True)
class DailyTargetProblem:
    """What the planner sees over its window, one entry per step.

    ``pv_dc_w``, ``load_w`` and ``temperature_c`` are what the planner
    believes: truth for an offline oracle, a forecast for a controller. The
    tariff prices and ``day_starts`` are known. ``instructions`` is the
    fixed-target layout the targets are placed on. ``soh_fraction`` and the
    two efficiencies are the battery's state at the start of the window and
    hold for all of it; None takes the configured values.
    """

    pv_dc_w: np.ndarray
    load_w: np.ndarray
    temperature_c: np.ndarray
    import_price_per_kwh: np.ndarray
    export_price_per_kwh: np.ndarray
    day_starts: tuple[int, ...]
    instructions: DispatchInstructions
    battery_config: BatteryConfig
    hours_per_step: float
    soh_fraction: float | None = None
    eff_charge: float | None = None
    eff_discharge: float | None = None

    def __post_init__(self) -> None:
        n = len(self.instructions)
        for name in ("pv_dc_w", "load_w", "temperature_c", "import_price_per_kwh", "export_price_per_kwh"):
            array = np.array(getattr(self, name), dtype=np.float64)
            if array.shape != (n,):
                raise ValueError(f"'{name}' must hold one value per instruction step ({n}), got shape {array.shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"'{name}' must be finite")
            # Read-only, as the run's own series are, so Numba compiles the
            # day once for both.
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "day_starts", tuple(int(s) for s in _checked_day_starts(self.day_starts, n)))
        if not (math.isfinite(self.hours_per_step) and self.hours_per_step > 0.0):
            raise ValueError("'hours_per_step' must be finite and positive")

    @classmethod
    def from_tariff(
        cls,
        tariff: ResolvedTariff,
        instructions: DispatchInstructions,
        battery_config: BatteryConfig,
        *,
        pv_dc_w: Any,
        load_w: Any,
        temperature_c: Any,
        freq: str,
        decision_boundary: str = "civil_day",
        **state: float,
    ) -> DailyTargetProblem:
        """A problem on ``tariff``'s calendar: its prices, and its civil days or charge windows.

        ``decision_boundary`` is ``"civil_day"``, one target per civil day, or
        ``"charge_window_start"``, one per charge window of ``instructions``
        (ADR 0002 A19). Windows need a step that is not a charge step: with
        every step a charge step, a window never ends.
        """
        if decision_boundary == "civil_day":
            day_starts = tuple(tariff.day_starts)
        elif decision_boundary == "charge_window_start":
            if len(instructions) and not np.isnan(instructions.grid_target_fraction).any():
                raise ValueError(
                    "'decision_boundary' = 'charge_window_start' needs a step outside the charge periods: "
                    "with every step a charge step, a charge window never ends"
                )
            day_starts = charge_window_day_starts(instructions)
        else:
            raise ValueError("'decision_boundary' must be 'civil_day' or 'charge_window_start'")
        return cls(
            pv_dc_w=pv_dc_w,
            load_w=load_w,
            temperature_c=temperature_c,
            import_price_per_kwh=np.asarray(tariff.import_price_per_kwh),
            export_price_per_kwh=np.asarray(tariff.export_price_per_kwh),
            day_starts=day_starts,
            instructions=instructions,
            battery_config=battery_config,
            hours_per_step=get_hours_per_step(freq),
            **state,
        )

    @property
    def n_days(self) -> int:
        return len(self.day_starts) - 1

    def health(self) -> tuple[float, float, float]:
        """``(soh_fraction, eff_charge, eff_discharge)``, the configured value for each one left None."""
        config = self.battery_config
        return (
            config.initial_soh / 100.0 if self.soh_fraction is None else float(self.soh_fraction),
            config.charge_efficiency if self.eff_charge is None else float(self.eff_charge),
            config.discharge_efficiency if self.eff_discharge is None else float(self.eff_discharge),
        )

    def horizon(self, first_day: int, horizon_days: int = DEFAULT_HORIZON_DAYS) -> DailyTargetProblem:
        """The same problem over days ``[first_day, first_day + horizon_days)``, cut at the last day.

        A controller then swaps in its forecast for the believed PV, load and
        temperature, with :func:`dataclasses.replace`.
        """
        if not 0 <= first_day < self.n_days:
            raise ValueError(f"'first_day' must be a day of the problem (0 to {self.n_days - 1})")
        if horizon_days < 1:
            raise ValueError("'horizon_days' must be at least 1")
        last = min(self.n_days, first_day + horizon_days)
        lo, hi = self.day_starts[first_day], self.day_starts[last]
        return DailyTargetProblem(
            pv_dc_w=self.pv_dc_w[lo:hi],
            load_w=self.load_w[lo:hi],
            temperature_c=self.temperature_c[lo:hi],
            import_price_per_kwh=self.import_price_per_kwh[lo:hi],
            export_price_per_kwh=self.export_price_per_kwh[lo:hi],
            day_starts=tuple(start - lo for start in self.day_starts[first_day : last + 1]),
            instructions=self.instructions.take(slice(lo, hi)),
            battery_config=self.battery_config,
            hours_per_step=self.hours_per_step,
            soh_fraction=self.soh_fraction,
            eff_charge=self.eff_charge,
            eff_discharge=self.eff_discharge,
        )


@dataclass(frozen=True)
class DailyTargetPlan:
    """A planned schedule and what the planner expects it to cost.

    ``objective`` is ``stage_cost`` plus ``wear_cost`` plus
    ``terminal_cost``, in the tariff's currency. ``stage_cost`` is import
    cost less export revenue over the window; ``wear_cost`` is the planning
    weight on the energy the battery discharges, 0 unless the solve set
    one; ``terminal_cost`` buys back, at the cheapest import price of a step
    that may grid-charge, the stored energy that ends below the terminal
    target. ``unserved_wh`` is the load that the site import limit leaves
    unserved over the window. It has no price and is not in ``objective``.
    """

    targets: np.ndarray
    objective: float
    stage_cost: float
    terminal_cost: float
    start_energy_wh: float
    end_energy_wh: float
    soc_grid_wh: np.ndarray = field(repr=False)
    wear_cost: float = 0.0
    unserved_wh: float = 0.0


def full_terminal_energy_wh(problem: DailyTargetProblem) -> float:
    """The default terminal target: the max-SOC energy at the last step's temperature, at the problem's health."""
    config = problem.battery_config
    usable_wh = config.nominal_energy_wh * problem.health()[0]
    temperatures = problem.temperature_c
    end_capacity = lfp_capacity_factor(float(temperatures[-1])) if len(temperatures) else 1.0
    return usable_wh * config.max_soc * end_capacity


def _resolve_dispatch_candidates(execution_backend: str) -> Any:
    """:func:`breos._dispatch._dispatch_day_candidates` on ``execution_backend``, compiled for numba."""
    validate_execution_backend(execution_backend)
    if execution_backend == "python":
        return _dispatch_day_candidates
    from breos._numba_dispatch import require_numba_dispatch_candidates

    return require_numba_dispatch_candidates()


class _DayEvaluator:
    """Run one day of production dispatch on a scratch buffer and price it."""

    def __init__(
        self,
        problem: DailyTargetProblem,
        levels: np.ndarray,
        execution_backend: str,
        wear_cost_per_kwh: float = 0.0,
    ) -> None:
        config = problem.battery_config
        hours = problem.hours_per_step
        self.problem = problem
        self.wear_cost_per_kwh = wear_cost_per_kwh
        self.buffers = _ResultBuffers(len(problem.instructions))
        # Contiguous and read-only, as the run's own arrays are: Numba compiles the day anew for other types.
        pv_dc_w, load_w, temperature_c = (
            _read_only_view(np.array(values)) for values in (problem.pv_dc_w, problem.load_w, problem.temperature_c)
        )
        self.series = (pv_dc_w, load_w, temperature_c)
        self.dispatch_candidates = _resolve_dispatch_candidates(execution_backend)
        # Row k is daily_target_instructions at levels[k] on every day: the
        # per-level arrays are all that differ between levels. Adding 0.0
        # turns a -0.0 level into 0.0, as DispatchInstructions does.
        base = problem.instructions.grid_target_fraction
        held = problem.instructions.discharge_allowed & ~np.isnan(base)
        column = np.asarray(levels, dtype=np.float64)[:, None] + 0.0
        self.target_levels = _read_only_view(np.where(np.isnan(base), np.nan, column))
        self.reserve_levels = _read_only_view(np.where(held, column, problem.instructions.reserve_fraction))
        self.scratch = (*(np.empty((0, 0)) for _ in range(4)), np.empty(0))
        self.grid_days: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        soh, eff_charge, eff_discharge = problem.health()
        if config.conversion.night_consumption_w > 0.0:
            # The inverter's night draw is a cost of the system, not of a
            # target: planned without it, it cannot change dispatch.
            config = replace(config, inverter_conversion=replace(config.conversion, night_consumption_w=0.0))
        cap_wh = _step_energy_cap(config.inverter_ac_capacity_w, hours)
        pv_chain = None
        if config.coupling == "ac" and not is_pv_only_dispatch(
            config.nominal_energy_wh, config.max_soc, config.min_soc
        ):
            # An AC-coupled battery's PV inverter does not depend on it, so the
            # forecast PV converts once, on the scalar curve row at the full
            # rating, as the dispatch below runs (ADR 0004 M7, ADR 0007 D9).
            ac, loss, clip, _night = _pv_inverter_conversion(
                np.maximum(0.0, self.series[0] * hours),
                battery_config=config,
                hours_per_step=hours,
                cap_wh=cap_wh,
                execution_backend=execution_backend,
            )
            pv_chain = (ac, loss, clip, np.zeros(len(ac)))
        self.state: dict[str, Any] = {
            "battery_config": config,
            "battery_soh_decimal": soh,
            # Origins never feed a dispatch decision, so they cannot move a cost.
            "Battery_PV_Origin_Energy_Wh": 0.0,
            "Battery_Grid_Origin_Energy_Wh": 0.0,
            "eff_charge": eff_charge,
            "eff_discharge": eff_discharge,
            "hours_per_step": hours,
            "standby_loss_per_step_wh": config.standby_loss_wh * hours,
            "cap_wh": cap_wh,
            "cap_charge_wh": _step_energy_cap(config.max_charge_power_w, hours),
            "cap_discharge_wh": _step_energy_cap(config.max_discharge_power_w, hours),
            "cap_stored_wh": _step_energy_cap(config.stored_power_limit_w, hours),
            "pv_chain": pv_chain,
        }
        # Packed once: run_many gives each call its day's bounds, start
        # energies and per-level instructions.
        self.day_arguments = _day_arguments(
            self.buffers, *self.series, 0, 0, Battery_Energy_Wh=0.0, instructions=problem.instructions, **self.state
        )
        n_steps = len(problem.instructions)
        self.step_arrays = [
            value
            for value in (
                *(value for group in self.day_arguments[3:] if group is not None for value in group),
                problem.import_price_per_kwh,
                problem.export_price_per_kwh,
            )
            if isinstance(value, np.ndarray) and value.ndim == 1 and len(value) == n_steps
        ]

    def run(self, day: int, energy_wh: float, level: int) -> tuple[float, float]:
        """``(cost, end_energy_wh)`` of ``day`` from ``energy_wh`` at target level ``level``.

        ``cost`` is what the planner minimises: the day's import cost less
        export revenue, plus its wear cost.
        """
        money, wear, end_energy, _unserved = self.run_priced(day, energy_wh, level)
        return money + wear, end_energy

    def run_priced(self, day: int, energy_wh: float, level: int) -> tuple[float, float, float, float]:
        """``(import cost less export revenue, wear cost, end_energy_wh, unserved_wh)`` of one day, as :meth:`run`."""
        money, wear, end, unserved = self.run_many(day, np.array([float(energy_wh)]), np.array([level], dtype=np.int64))
        return float(money[0]), float(wear[0]), float(end[0]), float(unserved[0])

    def run_many(
        self, day: int, energies_wh: np.ndarray, levels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`run_priced` of ``day`` for each pair of ``energies_wh`` and ``levels``, in one dispatch call.

        Returns the money, wear, end-energy and unserved-load arrays, one entry per pair,
        each entry bit for bit what one dispatch call per candidate gives:
        every candidate is the same day dispatch, priced with the same dot
        products and sum over the same contiguous steps.
        """
        problem = self.problem
        lo, hi = problem.day_starts[day], problem.day_starts[day + 1]
        energies_wh = np.ascontiguousarray(energies_wh, dtype=np.float64)
        levels = np.ascontiguousarray(levels, dtype=np.int64)
        n = len(energies_wh)
        width = hi - lo
        if self.scratch[0].shape[0] < n or self.scratch[0].shape[1] < width:
            rows, cols = max(n, self.scratch[0].shape[0]), max(width, self.scratch[0].shape[1])
            self.scratch = (*(np.empty((rows, cols)) for _ in range(4)), np.empty(rows))
        imports, exports, discharge, unserved_w, ends = self.scratch
        matrix, _, _, *groups = self.day_arguments
        self.dispatch_candidates(
            matrix, lo, hi, *groups, energies_wh, self.reserve_levels, self.target_levels, levels, *self.scratch
        )
        hours = problem.hours_per_step
        # np.vecdot runs each row through the dot product ``a @ b`` runs; a
        # matrix-vector product would not, and could differ in the last bit.
        money_w = np.vecdot(imports[:n, :width], problem.import_price_per_kwh[lo:hi]) - np.vecdot(
            exports[:n, :width], problem.export_price_per_kwh[lo:hi]
        )
        money = money_w * hours / 1000.0
        wear = discharge[:n, :width].sum(axis=1) * hours / 1000.0 * self.wear_cost_per_kwh
        return money, wear, ends[:n].copy(), unserved_w[:n, :width].sum(axis=1) * hours

    def run_grid(self, day: int, grid: np.ndarray, states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(cost, end_energy_wh, unserved_wh)`` of ``day`` by state and level, from the energies ``grid[states]``.

        A day whose every input is the same, bit for bit, as one already run
        (a persistence forecast repeats one day over the horizon) runs only
        from the states that day did not: the dispatch reads only its steps.
        """
        lo, hi = self.problem.day_starts[day], self.problem.day_starts[day + 1]
        key = b"".join(
            array[..., lo:hi].tobytes() for array in (self.reserve_levels, self.target_levels, *self.step_arrays)
        )
        n_levels = len(self.target_levels)
        if key not in self.grid_days:
            shape = (len(grid), n_levels)
            self.grid_days[key] = (np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan))
        costs, ends, unserved = self.grid_days[key]
        missing = states[np.isnan(ends[states, 0])]
        if len(missing):
            levels = np.tile(np.arange(n_levels, dtype=np.int64), len(missing))
            money, wear, end_wh, unserved_wh = self.run_many(day, np.repeat(grid[missing], n_levels), levels)
            costs[missing] = (money + wear).reshape(-1, n_levels)
            ends[missing] = end_wh.reshape(-1, n_levels)
            unserved[missing] = unserved_wh.reshape(-1, n_levels)
        return costs[states], ends[states], unserved[states]


def _neighbours(grid: np.ndarray, energies_wh: np.ndarray) -> np.ndarray:
    """The indices of ``grid`` that ``np.interp`` at any of ``energies_wh`` reads, in order."""
    above = np.searchsorted(grid, energies_wh.ravel(), side="right")
    used = np.zeros(len(grid) + 1, dtype=bool)
    used[np.maximum(above - 1, 0)] = True
    used[above] = True
    return np.flatnonzero(used[: len(grid)])


def _window_cost(matrix: np.ndarray, problem: DailyTargetProblem, lo: int, hi: int) -> float:
    """Import cost less export revenue of steps ``[lo, hi)`` as ``matrix`` holds them."""
    money_w = float(
        matrix[R_GRID_IMPORT, lo:hi] @ problem.import_price_per_kwh[lo:hi]
        - matrix[L_PV_AC_EXPORT, lo:hi] @ problem.export_price_per_kwh[lo:hi]
    )
    return money_w * problem.hours_per_step / 1000.0


def check_wear_cost(value: float, name: str = "wear_cost_per_kwh") -> float:
    """``value`` as a float, if it is a finite wear cost of at least 0."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"'{name}' must be a finite number of at least 0")
    result = float(value)
    if not (math.isfinite(result) and result >= 0.0):
        raise ValueError(f"'{name}' must be a finite number of at least 0")
    return result


def solve_daily_targets(
    problem: DailyTargetProblem,
    *,
    initial_energy_wh: float | None = None,
    target_levels: int | Sequence[float] = DEFAULT_TARGET_LEVELS,
    soc_states: int = DEFAULT_SOC_STATES,
    terminal_energy_wh: float | None = None,
    free_terminal: bool = False,
    execution_backend: str = "python",
    wear_cost_per_kwh: float = 0.0,
) -> DailyTargetPlan:
    """Pick one charge target per day of ``problem`` that minimises its cost.

    Under a site import limit the plan first minimises the load left
    unserved, then the cost.

    ``initial_energy_wh`` defaults to a full battery at the configured max
    SOC, as a fresh simulation starts. Unless ``free_terminal``, energy that
    ends the window below ``terminal_energy_wh`` is bought back at the
    cheapest import price of a step with a grid target (of any step if none
    has one), through both charge efficiencies. The default target is the
    max-SOC energy at the last step's temperature. Without the refill the
    plan would drain the battery on the last day, a gain the next window
    pays for.

    ``wear_cost_per_kwh`` adds that price, in the tariff's currency, per kWh
    of DC energy the battery discharges in each day's dispatch to the cost
    the plan minimises (ADR 0002 A17). It is a planning weight: it can move
    the targets, and the plan reports it as ``wear_cost``, apart from the
    import and export money of ``stage_cost``. At 0, the default, the plan is
    the one the planner makes without it.

    With no battery, or a single level, there is nothing to choose: the days
    are chained at the lowest level.
    """
    levels = target_grid(target_levels)
    wear_per_kwh = check_wear_cost(wear_cost_per_kwh)
    if isinstance(soc_states, bool) or not isinstance(soc_states, Integral) or soc_states < 2:
        raise ValueError("'soc_states' must be an integer of at least 2")
    config = problem.battery_config
    soh, eff_charge, _eff_discharge = problem.health()
    usable_wh = config.nominal_energy_wh * soh
    temperatures = problem.temperature_c
    start = usable_wh * config.max_soc if initial_energy_wh is None else float(initial_energy_wh)
    target = full_terminal_energy_wh(problem) if terminal_energy_wh is None else float(terminal_energy_wh)
    if not (math.isfinite(start) and math.isfinite(target)):
        raise ValueError("'initial_energy_wh' and 'terminal_energy_wh' must be finite")

    # Unrounded, unlike the legacy tool: the grid must span the window the
    # dispatch computes from these same temperatures.
    factors = [lfp_capacity_factor(float(t)) for t in np.unique(temperatures)]
    soc_grid = np.linspace(
        config.min_soc * usable_wh * min(factors, default=1.0),
        config.max_soc * usable_wh * max(factors, default=1.0),
        int(soc_states),
    )
    chargeable = ~np.isnan(problem.instructions.grid_target_fraction)
    refill_prices = problem.import_price_per_kwh[chargeable] if chargeable.any() else problem.import_price_per_kwh
    # Stored energy refilled from the grid passes the grid-charge conversion:
    # the instructions' efficiency for a DC-coupled battery, the battery
    # inverter's nominal efficiency for an AC-coupled one (ADR 0004 C11).
    grid_charge_efficiency = (
        problem.instructions.grid_charge_efficiency if config.coupling == "dc" else config.battery_inverter_efficiency
    )
    assert grid_charge_efficiency is not None
    # Never below zero: a negative price must not pay for an empty battery.
    refill_per_wh = (
        max(float(refill_prices.min(initial=math.inf)), 0.0) / 1000.0 / (grid_charge_efficiency * eff_charge)
    )

    def terminal_cost(end_wh: Any) -> Any:
        shortfall = np.maximum(0.0, target - np.asarray(end_wh, dtype=np.float64))
        return np.zeros_like(shortfall) if free_terminal else shortfall * refill_per_wh

    n_days = problem.n_days
    if is_pv_only_dispatch(config.nominal_energy_wh, config.max_soc, config.min_soc):
        # The PV-only path never reads the instructions, so no level differs.
        buffers = _ResultBuffers(len(problem.instructions))
        _dispatch_no_battery_vectorized(
            buffers,
            problem.pv_dc_w,
            problem.load_w,
            problem.temperature_c,
            battery_config=config,
            hours_per_step=problem.hours_per_step,
            cap_wh=_step_energy_cap(config.inverter_ac_capacity_w, problem.hours_per_step),
            execution_backend=execution_backend,
        )
        stage = sum(
            _window_cost(buffers.matrix, problem, problem.day_starts[day], problem.day_starts[day + 1])
            for day in range(n_days)
        )
        unserved = float(buffers.matrix[L_SITE_LOAD_UNSERVED].sum()) * problem.hours_per_step
        return _plan(np.full(n_days, levels[0]), float(stage), 0.0, 0.0, 0.0, soc_grid, unserved_wh=unserved)

    evaluator = _DayEvaluator(problem, levels, execution_backend, wear_per_kwh)
    if len(levels) == 1:
        energy, stage, wear, unserved = start, 0.0, 0.0, 0.0
        for day in range(n_days):
            cost, day_wear, energy, day_unserved = evaluator.run_priced(day, energy, 0)
            stage += cost
            wear += day_wear
            unserved += day_unserved
        targets = np.full(n_days, levels[0])
        return _plan(targets, stage, float(terminal_cost(energy)), start, energy, soc_grid, wear, unserved)

    if n_days == 0:
        return _plan(np.empty(0), 0.0, float(terminal_cost(start)), start, start, soc_grid)

    # The costs to go are read only at the grid energies on either side of an
    # energy that a day can end at, so each day runs from those alone: first
    # day 0 from the exact energy, then each later day from what it needs.
    n_levels = len(levels)
    every_level = np.arange(n_levels, dtype=np.int64)
    first_day = evaluator.run_many(0, np.full(n_levels, start), every_level)
    limited = math.isfinite(config.site_import_limit_w)

    def run_later_days(every_state: bool = False) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        needed, reached = [], first_day[2]
        for day in range(1, n_days):
            states = np.arange(len(soc_grid)) if every_state else _neighbours(soc_grid, reached)
            costs, ends, day_short = evaluator.run_grid(day, soc_grid, states)
            needed.append((states, costs, ends, day_short))
            reached = ends
        return needed

    needed = run_later_days()
    if limited and (first_day[3].any() or any(day_short.any() for *_, day_short in needed)):
        # Unserved load decides before cost, so an interpolated value of it
        # could pass for a real shortfall. With the energies that day 0 ends
        # at on the grid, a two-day plan reads no interpolated value.
        soc_grid = np.union1d(soc_grid, first_day[2])
        evaluator.grid_days.clear()
        needed = run_later_days()

    plan = _chain(evaluator, levels, start, first_day, needed, soc_grid, terminal_cost, limited)
    if plan is None:
        # A later day of the plan starts between the energies that were run,
        # so it can end where no cost to go was computed.
        plan = _chain(evaluator, levels, start, first_day, run_later_days(True), soc_grid, terminal_cost, limited)
        assert plan is not None
    return plan


_Days = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _chain(
    evaluator: _DayEvaluator,
    levels: np.ndarray,
    start: float,
    first_day: _Days,
    needed: list[_Days],
    soc_grid: np.ndarray,
    terminal_cost: Callable[[Any], Any],
    limited: bool,
) -> DailyTargetPlan | None:
    """The cheapest plan over the days that ran, or None where it needs a state that did not run."""
    n_days, n_levels = len(needed) + 1, len(levels)
    every_level = np.arange(n_levels, dtype=np.int64)
    # Backward pass: the cheapest cost to go from each of those energies at
    # each day boundary. The others are NaN, and no interpolation here reads them.
    values = np.full((n_days + 1, len(soc_grid)), np.nan)
    values[n_days] = terminal_cost(soc_grid)
    # The unserved load to go, of the schedule each cost to go belongs to. It
    # is read only under a site import limit; without one, cost alone decides.
    short_to_go = np.full_like(values, np.nan)
    short_to_go[n_days] = 0.0
    for day in range(n_days - 1, 0, -1):
        states, costs, ends, day_short = needed[day - 1]
        totals = costs + np.interp(ends, soc_grid, values[day + 1])
        if limited:
            short = day_short + np.interp(ends, soc_grid, short_to_go[day + 1])
            totals = _of_least_unserved(totals, short)
            short_to_go[day, states] = np.take_along_axis(short, totals.argmin(axis=1)[:, None], axis=1)[:, 0]
        values[day, states] = totals.min(axis=1)

    # Forward pass from the exact energy; the grid only prices what follows.
    schedule = np.empty(n_days)
    energy, stage, wear, unserved = start, 0.0, 0.0, 0.0
    for day in range(n_days):
        money, day_wear, end_wh, day_short = (
            first_day if day == 0 else evaluator.run_many(day, np.full(n_levels, energy), every_level)
        )
        to_go = np.interp(end_wh, soc_grid, values[day + 1])
        if np.isnan(to_go).any():
            return None
        totals = money + day_wear + to_go
        if limited:
            totals = _of_least_unserved(totals, day_short + np.interp(end_wh, soc_grid, short_to_go[day + 1]))
        best_total, best_level, best_cost, best_wear, best_end = math.inf, 0, 0.0, 0.0, energy
        for level, total in enumerate(totals.tolist()):
            # Levels rise, and a strict margin keeps a tie on the lower one.
            if total < best_total - _TIE_TOLERANCE:
                best_total, best_level = total, level
                best_cost, best_wear, best_end = float(money[level]), float(day_wear[level]), float(end_wh[level])
        schedule[day] = levels[best_level]
        stage += best_cost
        wear += best_wear
        unserved += float(day_short[best_level])
        energy = best_end
    return _plan(schedule, stage, float(terminal_cost(energy)), start, energy, soc_grid, wear, unserved)


def _of_least_unserved(totals: np.ndarray, short_wh: np.ndarray) -> np.ndarray:
    """``totals`` by level (last axis), infinite where a level leaves more load unserved than the best one."""
    return np.where(short_wh <= short_wh.min(axis=-1, keepdims=True) + _UNSERVED_TOLERANCE_WH, totals, math.inf)


def _plan(
    targets: np.ndarray,
    stage: float,
    terminal: float,
    start_wh: float,
    end_wh: float,
    soc_grid: np.ndarray,
    wear: float = 0.0,
    unserved_wh: float = 0.0,
) -> DailyTargetPlan:
    return DailyTargetPlan(
        targets=targets,
        objective=float(stage + wear + terminal),
        stage_cost=float(stage),
        terminal_cost=terminal,
        start_energy_wh=float(start_wh),
        end_energy_wh=float(end_wh),
        soc_grid_wh=soc_grid,
        wear_cost=float(wear),
        unserved_wh=float(unserved_wh),
    )

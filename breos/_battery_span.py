"""Many days of a battery run in one compiled call.

``breos.battery._simulate_core`` closes each day in Python: it calls the
dispatch, ages the pack and keeps the day's record. On the Numba backend, with
the native ageing model, :func:`battery_span` does that for a run of days
without returning to Python. It calls the same
:func:`breos._dispatch._dispatch_day` and the ageing of
:mod:`breos.degradation._native_day_kernel`.

Rare days stay in Python. When a day would replace or retire the pack, record
an end of life, close the last rainflow cycles or hit a check that raises, the
kernel undoes that day's ageing and returns with the day dispatched but not
closed. The core then closes it with the code the Python backend runs, and
calls the kernel again for the days after it. So an event has one
implementation, and the kernel holds only what an ordinary day does.

The kernel dispatches every day into the same one-day matrix, which stays in
the processor's caches, and copies out the rows the run keeps. That matrix holds a step's
values side by side, unlike the run's, so a step is written to one place and
the totals add whole steps at once. A detailed run keeps them
all. A summary year needs only the totals, which :mod:`breos._row_totals` adds
up day by day, and the few rows its tariffs weigh: :meth:`BatterySpan.summarize`.
Workers running such years side by side then share far less memory traffic.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

import numpy as np

from breos._dispatch import (
    _N_ROWS,
    _ROW,
    _ROW_COLUMNS,
    R_BATTERY_ENERGY,
    R_GRID_ORIGIN_END,
    R_PV_ORIGIN_END,
    R_SOC_ABSOLUTE,
    R_T_CELL,
    AcCoupling,
    BatteryLimits,
    DayInstructions,
    DayState,
    InverterModel,
    SiteLimits,
    StepSeries,
    VehicleDay,
    _dispatch_day,
)
from breos._row_totals import LANES, RowTotals, add_day, aligned_rows, finish_totals, numpys_block, row_totals
from breos.constants import RESISTANCE_FADE_MIN_EFFICIENCY
from breos.degradation._native_day_kernel import (
    D_MEAN_SOC,
    D_RESISTANCE_GROWTH,
    D_ROUND_TRIP,
    D_SOH,
    DAY_RECORD_SIZE,
    H_RESISTANCE,
    HEALTH_SIZE,
    MAX_MEAN_STEPS,
    P_CALENDAR_SECONDS,
    P_CUMULATIVE_CALENDAR,
    P_CUMULATIVE_CYCLE,
    P_FEC,
    P_FEC_ALL_PACKS,
    P_SOH,
    P_START_SOC,
    P_START_TEMPERATURE,
    PACK_STATE_SIZE,
    FadeModel,
    PackRules,
    RainflowArrays,
    ResistanceModel,
    age_battery_day,
    copy_values,
    open_next_day,
    save_rainflow,
    undo_battery_day,
)
from breos.degradation.native import (
    _CAPACITY_CYCLE_COEFFICIENTS,
    _RESISTANCE_CALENDAR_PARAMETERS,
    _RESISTANCE_CYCLE_COEFFICIENTS,
)
from breos.degradation.protocol import MIN_CYCLE_DOC, NativeDegradationAdapter, _CompiledRainflowCounter

if TYPE_CHECKING:
    import pandas as pd

    from breos.battery import BatteryConfig, _AgingState

# Room for turning points beyond a day's, in rows of 24 bytes.
_SPARE_POINTS = 512


def coupling_day(coupling: AcCoupling, lo: int, hi: int) -> Any:
    """``coupling`` over steps ``[lo, hi)``. The last two arrays are empty when every inverter may charge."""
    (battery_inverter_wh, battery_inverter_eff, chain_ac, chain_loss, chain_clip, chain_night, charge_ac, charge_dc) = (
        coupling
    )
    return (
        battery_inverter_wh,
        battery_inverter_eff,
        chain_ac[lo:hi],
        chain_loss[lo:hi],
        chain_clip[lo:hi],
        chain_night[lo:hi],
        charge_ac[lo:hi],
        charge_dc[lo:hi],
    )


def battery_span(
    matrix: np.ndarray,
    lo: int,
    n_steps: int,
    steps_per_day: int,
    state: DayState,
    instructions: DayInstructions,
    series: StepSeries,
    battery: BatteryLimits,
    inverter: InverterModel,
    coupling: Optional[AcCoupling],
    site: SiteLimits,
    vehicle: Optional[VehicleDay],
    step_seconds: float,
    min_doc_fraction: float,
    finalize: bool,
    health: np.ndarray,
    pack: np.ndarray,
    rainflow: RainflowArrays,
    fade: FadeModel,
    resistance: ResistanceModel,
    rules: PackRules,
    records: np.ndarray,
    saved: RainflowArrays,
    pack_before: np.ndarray,
    steps: np.ndarray,
    kept: np.ndarray,
    totals: RowTotals,
) -> int:
    """Dispatch and close the days from step ``lo``; return the first step of the day left open.

    A returned step below ``n_steps`` is the start of a day that is dispatched
    but not closed: the caller closes it. ``pack`` and ``health`` then hold
    the state that day started from. Day ``d`` from step 0 writes row ``d`` of
    ``records``.

    ``steps`` is the one-day matrix, a row per step. Its column ``kept[k, 0]``
    goes to row ``kept[k, 1]`` of ``matrix``, and ``totals`` adds them all
    up.
    """
    day = steps.T
    (discharge_allowed, reserve_fraction, grid_target_fraction, export_soc_floor, grid_eff, grid_import_cap) = (
        instructions
    )
    (pv_dc, load, temperature, curve_rows, ac_derate) = series
    (energy, pv_origin, grid_origin, soh_fraction, eff_charge, eff_discharge) = state
    while lo < n_steps:
        hi = min(lo + steps_per_day, n_steps)
        record = records[lo // steps_per_day]
        n = hi - lo
        # Plain tuples, as _day_arguments packs the groups.
        day_instructions: Any = (
            discharge_allowed[lo:hi],
            reserve_fraction[lo:hi],
            grid_target_fraction[lo:hi],
            export_soc_floor[lo:hi],
            grid_eff,
            grid_import_cap,
        )
        day_series: Any = (pv_dc[lo:hi], load[lo:hi], temperature[lo:hi], curve_rows[lo:hi], ac_derate[lo:hi])
        _dispatch_day(
            day,
            0,
            n,
            (energy, pv_origin, grid_origin, soh_fraction, eff_charge, eff_discharge),
            day_instructions,
            day_series,
            battery,
            inverter,
            None if coupling is None else coupling_day(coupling, lo, hi),
            site,
            vehicle,
        )
        for k in range(len(kept)):
            copy_values(matrix[kept[k, 1], lo:hi], day[kept[k, 0], :n])
        if finalize and hi == n_steps:
            # The last cycles close in Python.
            return lo
        growth, python_closes = age_battery_day(
            pack,
            rainflow,
            pack_before,
            saved,
            day[R_SOC_ABSOLUTE, :n],
            day[R_T_CELL, :n],
            step_seconds,
            min_doc_fraction,
            fade,
            resistance,
            rules,
            health[H_RESISTANCE],
            record,
            hi,
            n_steps,
        )
        if python_closes:
            undo_battery_day(pack, rainflow, pack_before, saved)
            return lo
        energy = day[R_BATTERY_ENERGY, n - 1]
        pv_origin = day[R_PV_ORIGIN_END, n - 1]
        grid_origin = day[R_GRID_ORIGIN_END, n - 1]
        soh_fraction, eff_charge, eff_discharge = open_next_day(health, pack, growth, resistance, record)
        add_day(steps, lo, hi, totals)
        lo = hi
    finish_totals(totals)
    return lo


# -- between the core and a kernel --------------------------------------------

# The keys of a day's record in the kernel's column order.
_RECORD_FIELDS = (
    "SOH",
    "Cycle_Degradation",
    "Calendar_Degradation",
    "Cumulative_Cycle_Degradation",
    "Cumulative_Calendar_Degradation",
    "Cumulative_FEC",
    "Cumulative_FEC_All_Packs",
    "Cumulative_Calendar_Seconds",
)


def _battery_day_records(times: "pd.DatetimeIndex", rows: np.ndarray, resistance: bool) -> list[dict[str, Any]]:
    """The records :func:`breos.battery._apply_daily_degradation` appends, in its key order."""
    records = []
    for time, values in zip(times, rows.tolist(), strict=True):
        record = {"Datetime": time, **dict(zip(_RECORD_FIELDS, values, strict=False))}
        record["Total_Degradation"] = 1.0 - values[D_SOH]
        record["Mean_SOC_Absolute"] = values[D_MEAN_SOC]
        if resistance:
            record["Resistance_Growth"] = values[D_RESISTANCE_GROWTH]
            record["Effective_RTE"] = values[D_ROUND_TRIP]
        records.append(record)
    return records


def _adapter_model(adapter: NativeDegradationAdapter) -> FadeModel:
    return FadeModel(
        _CAPACITY_CYCLE_COEFFICIENTS,
        (
            float(adapter._k0_fraction),
            float(adapter._activation_energy),
            float(adapter._time_exponent),
            float(adapter._soc_exponent),
        ),
    )


def _resistance_model(battery_config: "BatteryConfig") -> ResistanceModel:
    return ResistanceModel(
        enabled=bool(battery_config.enable_resistance_fade),
        compensated_sum=sys.version_info >= (3, 12),
        fade=FadeModel(_RESISTANCE_CYCLE_COEFFICIENTS, _RESISTANCE_CALENDAR_PARAMETERS),
        base_charge_efficiency=float(battery_config.charge_efficiency),
        base_discharge_efficiency=float(battery_config.discharge_efficiency),
        minimum_efficiency=RESISTANCE_FADE_MIN_EFFICIENCY,
    )


def _compiled_native(adapter: object) -> Optional[NativeDegradationAdapter]:
    """``adapter`` if it is the native model with its rainflow state on arrays, else None."""
    if type(adapter) is NativeDegradationAdapter and isinstance(adapter._rainflow, _CompiledRainflowCounter):
        return adapter
    return None


def _ready_rainflow(adapter: NativeDegradationAdapter, step_seconds: float, steps_per_day: int) -> RainflowArrays:
    """The counter's own arrays, with room for a day and many open turning points more than it holds.

    A count's open turning points grow slowly; a pass that runs out of room
    leaves the day to Python, which grows the arrays.
    """
    counter = adapter._rainflow
    assert isinstance(counter, _CompiledRainflowCounter)
    if counter._step_seconds is None:
        counter._step_seconds = step_seconds
    counter._ensure_capacity(int(counter._istate[0]) + steps_per_day + 1 + _SPARE_POINTS)
    return RainflowArrays(
        counter._points_f, counter._points_i, counter._fstate, counter._istate, counter._out_f, counter._out_i
    )


def _in_doubles(*values: Any) -> bool:
    """Whether no value is a NumPy number of another type, which Python would add up in its own precision."""
    return not any(isinstance(value, np.number) and not isinstance(value, np.float64) for value in values)


def _saved_rainflow(like: RainflowArrays) -> RainflowArrays:
    """Arrays for a saved copy of ``like``."""
    return RainflowArrays(
        np.empty_like(like.points_f),
        np.empty_like(like.points_i),
        np.empty_like(like.fstate),
        np.empty_like(like.istate),
        np.empty((0, 4)),
        np.empty((0, 2), dtype=np.int64),
    )


class SpanBattery:
    """A stationary pack's ageing state as the arrays a compiled pass works on, and back.

    The state's owners stay ``_AgingState`` and the ageing adapter.
    """

    def __init__(
        self,
        config: "BatteryConfig",
        aging: "_AgingState",
        adapter: NativeDegradationAdapter,
        *,
        n_steps: int,
        steps_per_day: int,
        step_seconds: float,
    ) -> None:
        self._config, self._aging, self._adapter = config, aging, adapter
        self._n_steps, self._steps_per_day, self._step_seconds = n_steps, steps_per_day, step_seconds
        self.records = np.empty((-(-n_steps // steps_per_day), DAY_RECORD_SIZE))
        self.fade, self.resistance = _adapter_model(adapter), _resistance_model(config)
        self.health = np.empty(HEALTH_SIZE)
        self.pack = np.empty(PACK_STATE_SIZE)

    @staticmethod
    def supports(lifecycle: object, aging: "_AgingState", *, steps_per_day: int, step_seconds: float) -> bool:
        """Whether the pack ages on the compiled native model, on one step length and in float64."""
        adapter = _compiled_native(lifecycle)
        # A carried count on another step length is refused by the Python path.
        return (
            adapter is not None
            and steps_per_day <= MAX_MEAN_STEPS
            and _in_doubles(*SpanBattery._state(aging))
            and adapter._rainflow._step_seconds in (None, step_seconds)
        )

    @staticmethod
    def _state(aging: "_AgingState") -> tuple[float, ...]:
        """The values of ``health``, then those of ``pack``."""
        return (
            aging.resistance_growth,
            aging.eff_charge,
            aging.eff_discharge,
            aging.lowest_soh_percent,
            aging.soh_fraction,
            aging.fec_cum,
            aging.cumulative_cal_seconds,
            aging.cumulative_cycle_deg,
            aging.cumulative_cal_deg,
            aging.fec_lifetime,
            aging.day_start_soc,
            aging.day_start_t_cell,
        )

    def load(self) -> tuple[Any, ...]:
        """The pack's present state: the kernels' arguments from ``health`` to ``records``."""
        aging, config = self._aging, self._config
        state = self._state(aging)
        self.health[:], self.pack[:] = state[:HEALTH_SIZE], state[HEALTH_SIZE:]
        within_limit = config.replacement_limit is None or aging.n_replacements < config.replacement_limit
        rules = PackRules(
            eol_fraction=float(config.eol_percentage),
            can_replace=bool(config.enable_replacement and within_limit and not aging.retired),
            allow_terminal_replacement=bool(config.allow_terminal_replacement),
            steps_after_span=int(config.replacement_years_after_span) * self._n_steps,
            min_remaining_steps=float(config.replacement_min_remaining_years * self._n_steps),
            past_end_of_life=bool(aging.past_end_of_life),
            retired=bool(aging.retired),
        )
        rainflow = _ready_rainflow(self._adapter, self._step_seconds, self._steps_per_day)
        return self.health, self.pack, rainflow, self.fade, self.resistance, rules, self.records

    def store(self) -> None:
        """Hand the state after the last closed day back to the core and the ageing model."""
        aging, adapter = self._aging, self._adapter
        values = self.pack.tolist()
        aging.soh_fraction = adapter._soh = values[P_SOH]
        aging.soh_percent = aging.soh_fraction * 100.0
        aging.fec_cum = adapter._fec = values[P_FEC]
        aging.cumulative_cal_seconds = adapter._calendar_seconds = values[P_CALENDAR_SECONDS]
        aging.cumulative_cycle_deg = values[P_CUMULATIVE_CYCLE]
        aging.cumulative_cal_deg = values[P_CUMULATIVE_CALENDAR]
        aging.fec_lifetime = values[P_FEC_ALL_PACKS]
        aging.day_start_soc = values[P_START_SOC]
        aging.day_start_t_cell = values[P_START_TEMPERATURE]
        aging.resistance_growth, aging.eff_charge, aging.eff_discharge, aging.lowest_soh_percent = self.health.tolist()

    def day_records(self, index: "pd.DatetimeIndex", lo: int, end: int) -> list[dict[str, Any]]:
        """The records of the days closed between steps ``lo`` and ``end``."""
        first, last, closing = _closed_days(lo, end, self._steps_per_day, self._n_steps)
        return _battery_day_records(index[closing], self.records[first:last], self.resistance.enabled)


def _closed_days(lo: int, end: int, steps_per_day: int, n_steps: int) -> tuple[int, int, np.ndarray]:
    """The first day from step ``lo``, the day after the last before ``end``, and each day's closing step."""
    first, last = lo // steps_per_day, -(-end // steps_per_day)
    return first, last, np.minimum(np.arange(first + 1, last + 1) * steps_per_day, n_steps) - 1


# The rows a run without a vehicle writes; the others stay as allocated, zero.
_BATTERY_ROWS = np.array([row for row, name in enumerate(_ROW_COLUMNS) if "Vehicle" not in name], dtype=np.int64)
_ALL_ROWS = np.column_stack((_BATTERY_ROWS, _BATTERY_ROWS))


class BatterySpan:
    """Runs a span's ordinary battery days compiled, between the days the core closes itself."""

    def __init__(
        self,
        *,
        run_kernel: Callable[..., int],
        battery: SpanBattery,
        index: "pd.DatetimeIndex",
        steps_per_day: int,
        step_seconds: float,
        finalize: bool,
        keep_records: bool,
    ) -> None:
        self._run_kernel, self._battery, self._index = run_kernel, battery, index
        self._steps_per_day, self._step_seconds = steps_per_day, step_seconds
        self._finalize, self._keep_records = bool(finalize), keep_records
        # A step's values side by side. The vehicle's stay zero.
        self._day = aligned_rows(steps_per_day, _N_ROWS)

    def advance(self, lo: int, packed: Sequence[Any], tracking: list[dict[str, Any]]) -> int:
        """Run the days from step ``lo`` on ``packed``, the packing of ``_day_arguments`` for that day.

        Returns ``len(index)``, or the start of a day that is dispatched and
        waits for the core to close it. The ageing state is then as the core
        left it after the last closed day.
        """
        end = self._run(packed[0], lo, packed, self._battery.load(), _ALL_ROWS, row_totals(0, LANES, LANES))
        if end > lo:
            self._battery.store()
            if self._keep_records:
                tracking.extend(self._battery.day_records(self._index, lo, end))
        return end

    def _run(
        self, matrix: np.ndarray, lo: int, packed: Sequence[Any], state: Any, kept: np.ndarray, totals: RowTotals
    ) -> int:
        return self._run_kernel(
            matrix,
            lo,
            len(self._index),
            self._steps_per_day,
            *packed[3:],
            self._step_seconds,
            MIN_CYCLE_DOC,
            self._finalize,
            *state,
            _saved_rainflow(state[2]),
            np.empty(PACK_STATE_SIZE),
            self._day,
            kept,
            totals,
        )

    def summarize(self, packed: Sequence[Any], columns: Iterable[str]) -> Optional["SummedYear"]:
        """The totals of a whole year of ordinary days, with the full rows of ``columns``.

        None, with the ageing state as it was, when a day needs the core to
        close it: the year then runs on :meth:`advance`. The year that closes
        the last rainflow cycles always has such a day, so it is not tried.
        """
        n_steps = len(self._index)
        if self._finalize or n_steps < LANES or self._steps_per_day % LANES != 0:
            return None
        block = numpys_block(n_steps)
        if block is None:
            return None
        names = sorted(set(columns))
        # A weighted frame column that is no row of the matrix, such as the replacement flag.
        if not _ROW.keys() >= set(names):
            return None
        kept = np.array([(_ROW[name], k) for k, name in enumerate(names)], dtype=np.int64).reshape(-1, 2)
        rows = np.empty((len(names), n_steps))
        state = self._battery.load()
        rainflow = state[2]
        untouched = _saved_rainflow(rainflow)
        save_rainflow(rainflow, untouched)
        totals = row_totals(_N_ROWS, n_steps, block)
        # NumPy reports a total that overflows, so such a year is added up by NumPy.
        if self._run(rows, 0, packed, state, kept, totals) < n_steps or not np.isfinite(totals.pieces[0]).all():
            save_rainflow(untouched, rainflow)
            return None
        self._battery.store()
        last = (n_steps - 1) % self._steps_per_day
        return SummedYear(
            sums=dict(zip(_ROW_COLUMNS, totals.pieces[0, :_N_ROWS].tolist(), strict=True)),
            columns=dict(zip(names, rows, strict=True)),
            opening=tuple(packed[3][:3]),
            closing=tuple(
                float(self._day[last, row]) for row in (R_BATTERY_ENERGY, R_PV_ORIGIN_END, R_GRID_ORIGIN_END)
            ),
        )


@dataclass(frozen=True)
class SummedYear:
    """What a summary reads of a battery year whose rows were not kept."""

    sums: dict[str, float]
    # The rows asked for, by frame name.
    columns: dict[str, np.ndarray]
    # Stored energy and its PV and grid origins, Wh, at the first step's start and the last one's end.
    opening: tuple[float, ...]
    closing: tuple[float, ...]

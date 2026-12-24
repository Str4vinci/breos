"""Many days of a run with a vehicle in one compiled call.

``breos.battery._simulate_core`` closes each day in Python: it packs the day's
arguments, calls the compiled dispatch, ages the stationary pack and the
vehicle's, and writes the closing step's rows. On the Numba backend, with the
native ageing model, :func:`vehicle_span` does that for a run of days without
returning to Python. It calls the same :func:`breos._dispatch._dispatch_day`
and the ageing of :mod:`breos.degradation._native_day_kernel`.

Rare days stay in Python. When a day would replace or retire a pack, record an
end of life, close the last rainflow cycles or hit a check that raises, the
kernel undoes that day's ageing and returns with the day dispatched but not
closed. The core then closes it with the code the Python backend runs, and
calls the kernel again for the days after it. So an event has one
implementation, and the kernel holds only what an ordinary day does.

:mod:`breos._battery_span` is the same for a run without a vehicle.
"""

from __future__ import annotations

from collections import UserList
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, Sequence

import numpy as np

from breos._battery_span import (
    _RECORD_FIELDS,
    SpanBattery,
    _adapter_model,
    _closed_days,
    _compiled_native,
    _in_doubles,
    _ready_rainflow,
    _saved_rainflow,
)
from breos._dispatch import (
    L_AWAY_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS,
    L_GRID_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS,
    L_PV_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS,
    L_VEHICLE_CAPACITY_WINDOW_LOSS,
    R_BATTERY_ENERGY,
    R_GRID_ORIGIN_END,
    R_PV_ORIGIN_END,
    R_SOC_ABSOLUTE,
    R_SOH,
    R_T_CELL,
    R_VEHICLE_AWAY_ORIGIN_ENERGY_END,
    R_VEHICLE_ENERGY,
    R_VEHICLE_ENERGY_ONBOARD,
    R_VEHICLE_GRID_ORIGIN_ENERGY_END,
    R_VEHICLE_PLUGGED,
    R_VEHICLE_PV_ORIGIN_ENERGY_END,
    R_VEHICLE_SOC_ABSOLUTE,
    R_VEHICLE_SOH,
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
from breos.degradation._native_day_kernel import (
    D_MEAN_TEMPERATURE,
    DAY_RECORD_SIZE,
    H_RESISTANCE,
    HEALTH_SIZE,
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
    age_pack_day,
    copy_values,
    needs_end_of_life_check,
    open_next_day,
    save_rainflow,
    undo_battery_day,
)
from breos.degradation.protocol import MIN_CYCLE_DOC, NativeDegradationAdapter

if TYPE_CHECKING:
    import pandas as pd

    from breos.battery import BatteryConfig, _AgingState
    from breos.vehicle.config import VehicleConfig
    from breos.vehicle.lifecycle import VehicleLifecycle


class VehicleWindow(NamedTuple):
    """The vehicle's nominal capacity, and its SOC settings as fractions of the present capacity."""

    nominal_wh: float
    departure_soc: float
    max_soc: float
    floor_soc: float
    export_floor_soc: float
    min_soc: float
    away_target_soc: float


def vehicle_span(
    matrix: np.ndarray,
    lo: int,
    n_steps: int,
    steps_per_day: int,
    state: DayState,
    instructions: DayInstructions,
    series: StepSeries,
    battery: BatteryLimits,
    inverter: InverterModel,
    coupling: AcCoupling,
    site: SiteLimits,
    vehicle: VehicleDay,
    window: VehicleWindow,
    vehicle_temperature: np.ndarray,
    step_seconds: float,
    min_doc_fraction: float,
    finalize: bool,
    age_stationary: bool,
    health: np.ndarray,
    pack: np.ndarray,
    rainflow: RainflowArrays,
    fade: FadeModel,
    resistance: ResistanceModel,
    rules: PackRules,
    records: np.ndarray,
    vehicle_pack: np.ndarray,
    vehicle_rainflow: RainflowArrays,
    vehicle_fade: FadeModel,
    vehicle_rules: PackRules,
    vehicle_records: np.ndarray,
    saved: RainflowArrays,
    vehicle_saved: RainflowArrays,
    pack_before: np.ndarray,
    vehicle_before: np.ndarray,
) -> int:
    """Dispatch and close the days from step ``lo``; return the first step of the day left open.

    A returned step below ``n_steps`` is the start of a day that is dispatched
    but not closed: the caller closes it. ``pack``, ``vehicle_pack`` and
    ``health`` then hold the state that day started from. Day ``d`` from step
    0 writes row ``d`` of ``records`` and ``vehicle_records``.
    """
    (battery_energy, pv_origin, grid_origin, soh_fraction, eff_charge, eff_discharge) = state
    vehicle_enabled = vehicle[0]
    (vehicle_energy, vehicle_pv, vehicle_grid, vehicle_away, was_plugged) = vehicle[1:6]
    vehicle_retired = vehicle[7]
    vehicle_mode = vehicle[8]
    (rating_wh, charger_eff, eff_c, eff_d, import_cap_wh) = vehicle[15:20]
    (away_power_w, away_efficiency) = vehicle[21:23]
    (plugged, countdown, charge_period, discharge_period) = vehicle[23:27]
    (charge_ahead, export_period, charge_steps, drive_first, park_hours, drive_second) = vehicle[27:33]
    hours = site[0]
    while lo < n_steps:
        hi = min(lo + steps_per_day, n_steps)
        day = lo // steps_per_day
        vehicle_soh = vehicle_pack[P_SOH]
        capacity = window.nominal_wh * vehicle_soh
        _dispatch_day(
            matrix,
            lo,
            hi,
            DayState(battery_energy, pv_origin, grid_origin, soh_fraction, eff_charge, eff_discharge),
            instructions,
            series,
            battery,
            inverter,
            coupling,
            site,
            VehicleDay(
                vehicle_enabled,
                vehicle_energy,
                vehicle_pv,
                vehicle_grid,
                vehicle_away,
                was_plugged,
                vehicle_soh,
                vehicle_retired,
                vehicle_mode,
                capacity,
                window.departure_soc * capacity,
                window.max_soc * capacity,
                window.floor_soc * capacity,
                window.export_floor_soc * capacity,
                window.min_soc * capacity,
                rating_wh,
                charger_eff,
                eff_c,
                eff_d,
                import_cap_wh,
                window.away_target_soc * capacity,
                away_power_w,
                away_efficiency,
                plugged,
                countdown,
                charge_period,
                discharge_period,
                charge_ahead,
                export_period,
                charge_steps,
                drive_first,
                park_hours,
                drive_second,
            ),
        )
        if age_stationary and rules.retired:
            matrix[R_SOH, lo:hi] = soh_fraction * 100.0
        if finalize and hi == n_steps:
            # The last cycles close in Python.
            return lo
        last = hi - 1
        growth = 0.0
        python_closes = False
        if age_stationary:
            growth, python_closes = age_battery_day(
                pack,
                rainflow,
                pack_before,
                saved,
                matrix[R_SOC_ABSOLUTE, lo:hi],
                matrix[R_T_CELL, lo:hi],
                step_seconds,
                min_doc_fraction,
                fade,
                resistance,
                rules,
                health[H_RESISTANCE],
                records[day],
                hi,
                n_steps,
            )
        if vehicle_enabled and not python_closes:
            copy_values(vehicle_before, vehicle_pack)
            save_rainflow(vehicle_rainflow, vehicle_saved)
            if (
                age_pack_day(
                    vehicle_pack,
                    vehicle_rainflow,
                    matrix[R_VEHICLE_SOC_ABSOLUTE, lo:hi],
                    vehicle_temperature[lo:hi],
                    step_seconds,
                    min_doc_fraction,
                    vehicle_fade,
                    vehicle_records[day],
                )
                < 0
            ):
                python_closes = True
            elif needs_end_of_life_check(vehicle_pack[P_SOH], vehicle_rules, hi, n_steps):
                python_closes = True
                copy_values(vehicle_pack, vehicle_before)
                save_rainflow(vehicle_saved, vehicle_rainflow)
        if python_closes:
            if age_stationary:
                undo_battery_day(pack, rainflow, pack_before, saved)
            return lo

        battery_energy = matrix[R_BATTERY_ENERGY, last]
        pv_origin = matrix[R_PV_ORIGIN_END, last]
        grid_origin = matrix[R_GRID_ORIGIN_END, last]
        if age_stationary:
            soh_fraction, eff_charge, eff_discharge = open_next_day(health, pack, growth, resistance, records[day])
        if vehicle_enabled:
            # As VehicleLifecycle.close: the day's fade can leave the pack over its ceiling.
            vehicle_energy = matrix[R_VEHICLE_ENERGY_ONBOARD, last]
            vehicle_pv = matrix[R_VEHICLE_PV_ORIGIN_ENERGY_END, last]
            vehicle_grid = matrix[R_VEHICLE_GRID_ORIGIN_ENERGY_END, last]
            vehicle_away = matrix[R_VEHICLE_AWAY_ORIGIN_ENERGY_END, last]
            was_plugged = matrix[R_VEHICLE_PLUGGED, last] != 0.0
            capacity = window.nominal_wh * vehicle_pack[P_SOH]
            clipped = max(0.0, vehicle_energy - window.max_soc * capacity)
            if clipped > 0.0:
                pv_loss = clipped * vehicle_pv / vehicle_energy if vehicle_energy > 0.0 else 0.0
                grid_loss = clipped * vehicle_grid / vehicle_energy if vehicle_energy > 0.0 else 0.0
                away_loss = clipped * vehicle_away / vehicle_energy if vehicle_energy > 0.0 else 0.0
                matrix[L_VEHICLE_CAPACITY_WINDOW_LOSS, last] = clipped / hours
                matrix[L_PV_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS, last] = pv_loss / hours
                matrix[L_GRID_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS, last] = grid_loss / hours
                matrix[L_AWAY_ORIGIN_VEHICLE_CAPACITY_WINDOW_LOSS, last] = away_loss / hours
                vehicle_energy -= clipped
                vehicle_pv -= pv_loss
                vehicle_grid -= grid_loss
                vehicle_away = min(vehicle_grid, max(0.0, vehicle_away - away_loss))
            matrix[R_VEHICLE_ENERGY_ONBOARD, last] = vehicle_energy
            matrix[R_VEHICLE_ENERGY, last] = vehicle_energy if was_plugged else 0.0
            matrix[R_VEHICLE_PV_ORIGIN_ENERGY_END, last] = vehicle_pv
            matrix[R_VEHICLE_GRID_ORIGIN_ENERGY_END, last] = vehicle_grid
            matrix[R_VEHICLE_AWAY_ORIGIN_ENERGY_END, last] = vehicle_away
            matrix[R_VEHICLE_SOH, last] = vehicle_pack[P_SOH]
            matrix[R_VEHICLE_SOC_ABSOLUTE, last] = vehicle_energy / capacity if capacity > 0.0 else 0.0
        lo = hi
    return lo


# -- between the core and the kernel ------------------------------------------


class DailyRecords(UserList):
    """A list of daily records whose compiled days become dicts when it is first read.

    The projection never reads them, and building them costs more than the
    days they describe.
    """

    def __init__(self, records: Sequence[dict[str, Any]] = ()) -> None:
        self._records = list(records)
        self._waiting: list[Callable[[], list[dict[str, Any]]]] = []

    @property
    def data(self) -> list[dict[str, Any]]:  # type: ignore[override]
        while self._waiting:
            self._records.extend(self._waiting.pop(0)())
        return self._records

    def append(self, item: dict[str, Any]) -> None:
        # Without reading ``data``: a day Python closes would build every day before it.
        self._waiting.append(lambda: [item])

    # Lazy only within the run that made it: a copy, and a pickle to another process, is the plain list.
    def __copy__(self) -> list[dict[str, Any]]:  # type: ignore[override]
        return list(self.data)

    def __reduce__(self) -> tuple[Any, ...]:
        return list, (list(self.data),)

    def later(self, build: Callable[[], list[dict[str, Any]]]) -> None:
        self._waiting.append(build)


def _vehicle_day_records(times: "pd.DatetimeIndex", rows: np.ndarray) -> list[dict[str, Any]]:
    """The records :meth:`VehicleLifecycle.close` appends."""
    fields = (*_RECORD_FIELDS, "Mean_SOC_Absolute", "Mean_Temperature_C")
    return [
        {"Datetime": time, **dict(zip(fields, values, strict=True))}
        for time, values in zip(times, rows[:, : D_MEAN_TEMPERATURE + 1].tolist(), strict=True)
    ]


# What the kernel takes for a pack the run does not have.
_NO_RAINFLOW = RainflowArrays(
    np.empty((0, 2)),
    np.empty(0, dtype=np.int64),
    np.empty(0),
    np.empty(0, dtype=np.int64),
    np.empty((0, 4)),
    np.empty((0, 2), dtype=np.int64),
)
_NO_FADE = FadeModel((0.0, 0.0, 0.0, 0.0, 1.0, 3.0), (0.0, 0.0, 1.0, 1.0))
_NO_RESISTANCE = ResistanceModel(False, False, _NO_FADE, 1.0, 1.0, 0.0)
_NO_RULES = PackRules(-1.0, False, False, 0, 0.0, False, True)


class VehicleSpan:
    """Runs a span's ordinary days compiled, between the days the core closes itself.

    ``aging`` and ``lifecycle`` are the stationary pack's, or None for a run
    without one.
    """

    def __init__(
        self,
        *,
        run_kernel: Callable[..., int],
        vehicle_config: "VehicleConfig",
        vehicle_lifecycle: "VehicleLifecycle",
        vehicle_temperature: np.ndarray,
        allow_terminal_replacement: bool,
        years_after_span: int,
        index: "pd.DatetimeIndex",
        steps_per_day: int,
        hours_per_step: float,
        finalize: bool,
        battery_config: "BatteryConfig",
        aging: Optional["_AgingState"] = None,
        lifecycle: Optional[NativeDegradationAdapter] = None,
        keep_battery_records: bool = False,
    ) -> None:
        self._run_kernel = run_kernel
        self._vehicle_lifecycle = vehicle_lifecycle
        self._index = index
        self._steps_per_day = steps_per_day
        self._step_seconds = hours_per_step * 3600.0
        self._finalize = bool(finalize)
        self._keep_battery_records = keep_battery_records
        n_steps = len(index)
        n_days = -(-n_steps // steps_per_day)
        temperature = np.ascontiguousarray(vehicle_temperature, dtype=np.float64).view()
        temperature.flags.writeable = False
        self._temperature = temperature
        config = vehicle_config
        away = config.away_charging
        self._window = VehicleWindow(
            nominal_wh=float(config.battery_kwh * 1000.0),
            departure_soc=float(config.departure_soc),
            max_soc=float(config.max_soc),
            floor_soc=float(max(config.min_soc, config.v2h_min_soc or 0.0)),
            export_floor_soc=float(config.v2g_min_soc or 0.0),
            min_soc=float(config.min_soc),
            away_target_soc=0.0 if away is None else float(away.target_soc),  # type: ignore[union-attr]
        )
        self._vehicle_model = _adapter_model(vehicle_lifecycle.lifecycle)  # type: ignore[arg-type]
        self._vehicle_rules = dict(
            eol_fraction=float(config.eol_percentage),
            allow_terminal_replacement=bool(allow_terminal_replacement),
            steps_after_span=int(years_after_span) * n_steps,
            min_remaining_steps=float(config.replacement_min_remaining_years * n_steps),
        )
        self._vehicle_can_replace = bool(config.enable_replacement)
        self._vehicle_records = np.empty((n_days, DAY_RECORD_SIZE))
        self._battery = (
            None
            if lifecycle is None or aging is None
            else SpanBattery(
                battery_config,
                aging,
                lifecycle,
                n_steps=n_steps,
                steps_per_day=steps_per_day,
                step_seconds=self._step_seconds,
            )
        )

    @staticmethod
    def supports(
        vehicle_lifecycle: "VehicleLifecycle",
        lifecycle: object,
        aging: "_AgingState",
        *,
        has_battery: bool,
        step_seconds: float,
    ) -> bool:
        """Whether both packs age on the compiled native model, on one step length and in float64."""
        numbers = [*VehicleSpan._state(vehicle_lifecycle), *(SpanBattery._state(aging) if has_battery else ())]
        if not _in_doubles(*numbers):
            return False
        adapters = [vehicle_lifecycle.lifecycle, *([lifecycle] if has_battery else [])]
        native = [_compiled_native(adapter) for adapter in adapters]
        # A carried count on another step length is refused by the Python path.
        return all(
            adapter is not None and adapter._rainflow._step_seconds in (None, step_seconds) for adapter in native
        )

    @staticmethod
    def _state(vehicle: "VehicleLifecycle") -> tuple[float, ...]:
        """The values of the car's ``pack``."""
        return (
            vehicle.soh,
            vehicle.fec,
            vehicle.calendar_seconds,
            vehicle.cycle_deg,
            vehicle.calendar_deg,
            vehicle.fec_all,
            vehicle.start_soc,
            vehicle.start_temperature,
        )

    def advance(self, lo: int, packed: Sequence[Any], battery_tracking: list[dict[str, Any]]) -> int:
        """Run the days from step ``lo`` on ``packed``, the packing of ``_day_arguments`` for that day.

        Returns ``len(index)``, or the start of a day that is dispatched and
        waits for the core to close it. The lifecycles and the ageing state
        are then as the core left them after the last closed day.
        """
        vehicle, battery = self._vehicle_lifecycle, self._battery
        adapter = vehicle.lifecycle
        assert isinstance(adapter, NativeDegradationAdapter)
        vehicle_rainflow = _ready_rainflow(adapter, self._step_seconds, self._steps_per_day)
        vehicle_pack = np.array(self._state(vehicle), dtype=np.float64)
        battery_arguments = (
            (
                np.empty(HEALTH_SIZE),
                np.empty(PACK_STATE_SIZE),
                _NO_RAINFLOW,
                _NO_FADE,
                _NO_RESISTANCE,
                _NO_RULES,
                np.empty((0, DAY_RECORD_SIZE)),
            )
            if battery is None
            else battery.load()
        )
        n_steps = len(self._index)
        end = self._run_kernel(
            packed[0],
            lo,
            n_steps,
            self._steps_per_day,
            *packed[3:],
            self._window,
            self._temperature,
            self._step_seconds,
            MIN_CYCLE_DOC,
            self._finalize,
            battery is not None,
            *battery_arguments,
            vehicle_pack,
            vehicle_rainflow,
            self._vehicle_model,
            PackRules(
                can_replace=self._vehicle_can_replace and not vehicle.retired,
                past_end_of_life=bool(vehicle.past_eol),
                retired=bool(vehicle.retired),
                **self._vehicle_rules,  # type: ignore[arg-type]
            ),
            self._vehicle_records,
            _saved_rainflow(battery_arguments[2]),
            _saved_rainflow(vehicle_rainflow),
            np.empty(PACK_STATE_SIZE),
            np.empty(PACK_STATE_SIZE),
        )
        if end == lo:
            return end

        values = vehicle_pack.tolist()
        vehicle.soh = adapter._soh = values[P_SOH]
        vehicle.fec = adapter._fec = values[P_FEC]
        vehicle.calendar_seconds = adapter._calendar_seconds = values[P_CALENDAR_SECONDS]
        vehicle.cycle_deg = values[P_CUMULATIVE_CYCLE]
        vehicle.calendar_deg = values[P_CUMULATIVE_CALENDAR]
        vehicle.fec_all = values[P_FEC_ALL_PACKS]
        vehicle.start_soc = values[P_START_SOC]
        vehicle.start_temperature = values[P_START_TEMPERATURE]
        first, last, closing = _closed_days(lo, end, self._steps_per_day, n_steps)
        index, vehicle_rows = self._index, self._vehicle_records[first:last]
        vehicle.tracking.later(lambda: _vehicle_day_records(index[closing], vehicle_rows))
        if battery is not None:
            battery.store()
            if self._keep_battery_records:
                battery_tracking.extend(battery.day_records(index, lo, end))
        return end

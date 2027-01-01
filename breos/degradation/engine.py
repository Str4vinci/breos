"""BLAST degradation engine adapter.

This module is intentionally integration-neutral: it wraps vendored BLAST model
instances for incremental stepping, but it does not alter BREOS dispatch,
configuration, or replacement behavior.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Callable

import numpy as np

from breos.degradation.blast import models
from breos.degradation.blast.degradation_model import BatteryDegradationModel
from breos.degradation.profiles import BATTERY_MODEL_REGISTRY, BLAST_STATE_SCHEMA_VERSION
from breos.degradation.validation import BlastWarningCollector

BLAST_MODEL_CLASSES = {key: getattr(models, profile.class_name) for key, profile in BATTERY_MODEL_REGISTRY.items()}


class BlastNumericalError(RuntimeError):
    """A BLAST model produced a non-finite state; results are unusable."""


def _as_1d_float_array(name: str, values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def normalize_step_inputs(t_secs: Any, soc: Any, temperature_c: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and normalize one BLAST update chunk."""

    t_secs_array = _as_1d_float_array("t_secs", t_secs)
    soc_array = _as_1d_float_array("soc", soc)
    temperature_array = _as_1d_float_array("temperature_c", temperature_c)

    if temperature_array.size == 1 and t_secs_array.size > 1:
        temperature_array = np.full(t_secs_array.shape, temperature_array.item())

    if not (t_secs_array.size == soc_array.size == temperature_array.size):
        raise ValueError("t_secs, soc, and temperature_c must have the same length")
    if t_secs_array.size < 2:
        raise ValueError("BLAST update chunks need at least two time points")
    if not np.all(np.diff(t_secs_array) > 0):
        raise ValueError("t_secs must be strictly increasing")
    if np.any((soc_array < -1e-12) | (soc_array > 1 + 1e-12)):
        raise ValueError("soc must be normalized to the range [0, 1]")

    return t_secs_array, soc_array, temperature_array


def build_endpoint_day(
    step_seconds: float,
    soc_samples: Any,
    temperature_c_samples: Any,
    start_soc: float,
    start_temperature_c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a full-day endpoint grid from buffered post-step samples.

    BREOS buffers post-step samples. BLAST derives elapsed time and cycle
    throughput from first differences, so the prior anchor must be prepended.
    """

    if not np.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError("step_seconds must be a positive finite value")

    soc_post = _as_1d_float_array("soc_samples", soc_samples)
    temperature_post = _as_1d_float_array("temperature_c_samples", temperature_c_samples)
    if temperature_post.size == 1 and soc_post.size > 1:
        temperature_post = np.full(soc_post.shape, temperature_post.item())
    if temperature_post.size != soc_post.size:
        raise ValueError("soc_samples and temperature_c_samples must have the same length")
    if soc_post.size == 0:
        raise ValueError("daily endpoint construction needs at least one sample")

    t_secs = np.arange(soc_post.size + 1, dtype=float) * float(step_seconds)
    soc = np.concatenate(([float(start_soc)], soc_post))
    temperature_c = np.concatenate(([float(start_temperature_c)], temperature_post))
    # The arrays are one-dimensional, of one length of at least two, and
    # finite apart from their new first elements. ``t_secs`` steps by
    # ``float(step_seconds)``, so if its last element is positive and finite
    # the step is a positive float64 and the grid is strictly increasing.
    # (A positive long double can round to a zero step.) Only the SOC range
    # is left to check; any other failure goes through the full check, which
    # raises the same error as before.
    if not (0.0 < t_secs[-1] < np.inf and np.isfinite(soc[0]) and np.isfinite(temperature_c[0])):
        return normalize_step_inputs(t_secs, soc, temperature_c)
    if np.any((soc < -1e-12) | (soc > 1 + 1e-12)):
        raise ValueError("soc must be normalized to the range [0, 1]")
    return t_secs, soc, temperature_c


def check_snapshot(blast_model_key: str, snapshot: Mapping[str, Any]) -> None:
    """Refuse a ``state_snapshot`` of another BLAST model or of another layout."""
    snapshot_key = snapshot.get("blast_model_key")
    if snapshot_key is not None and snapshot_key != blast_model_key:
        raise ValueError(f"Snapshot blast_model_key {snapshot_key!r} does not match {blast_model_key!r}")
    schema_version = snapshot.get("schema_version", BLAST_STATE_SCHEMA_VERSION)
    if schema_version != BLAST_STATE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported BLAST state schema {schema_version!r}; expected {BLAST_STATE_SCHEMA_VERSION!r}")


def _is_plain(values: Any) -> bool:
    """Whether the compiled day can read ``values``: a contiguous one-dimensional float64 array."""
    return (
        isinstance(values, np.ndarray)
        and values.ndim == 1
        and values.dtype == np.float64
        and values.flags.c_contiguous
        and values.flags.aligned
    )


class CompiledBlastDay:
    """The compiled day of one BLAST model, with the state it advances.

    ``load`` takes the newest values from a vendored model and ``store``
    writes them back, so a run can change between the two at any day.
    :mod:`breos.degradation._blast_kernel` holds the equations and explains
    how they keep the vendored model's bits.
    """

    def __init__(self, blast_model_key: str) -> None:
        from breos.degradation import _blast_kernel as kernel

        self._layout = kernel
        self._run: Callable[..., int] = kernel.DAY_KERNELS[blast_model_key]
        self._loops = kernel.loop_table()
        self._cell = np.zeros(kernel.CELL_SIZE)
        self._next = np.zeros(kernel.CELL_SIZE)
        self._limits = np.empty(kernel.N_LIMITS)

    def load(self, model: Any, collector: BlastWarningCollector) -> None:
        layout = self._layout
        self._cell[:] = 0.0
        # The kernels read only the running totals; the rest is one day's own.
        for field, position in (("t_days", layout.T_DAYS), ("efc", layout.EFC)):
            self._cell[position] = model.stressors[field][-1]
        for start, group in ((layout.STATES, model.states), (layout.OUTPUTS, model.outputs)):
            for offset, values in enumerate(group.values()):
                self._cell[start + offset] = values[-1]
        parameters = [*model._params_life.values()]
        curve = np.empty((2, 0))
        if hasattr(model, "_ocv"):
            parameters.append(model.cap)
            curve = np.array([model._soc_index, model._ocv], dtype=float)
        self._parameters = tuple(float(value) for value in parameters)
        self._scalar = float(model._degradation_scalar)
        self._curve = curve
        self._limits[:] = collector.pending_limits()

    def store(self, model: Any) -> None:
        layout = self._layout
        cell = self._cell
        for position, field in enumerate(layout.STRESSOR_FIELDS):
            if field in model.stressors:
                model.stressors[field] = cell[position : position + 1].copy()
        for start, group in (
            (layout.RATES, model.rates),
            (layout.STATES, model.states),
            (layout.OUTPUTS, model.outputs),
        ):
            for offset, field in enumerate(group):
                group[field] = cell[start + offset : start + offset + 1].copy()

    def step(
        self,
        step_seconds: float,
        soc: np.ndarray,
        temperature_c: np.ndarray,
        start_soc: float,
        start_temperature_c: float,
        collector: BlastWarningCollector,
    ) -> bool:
        """Advance one day; False leaves the state as it was, for the vendored model to run the day."""
        layout = self._layout
        # Twice when an input is outside a limit: recording the warning lifts
        # that limit, as the check reports each field once.
        for _ in range(2):
            status = self._run(
                step_seconds,
                start_soc,
                start_temperature_c,
                soc,
                temperature_c,
                self._limits,
                self._parameters,
                self._scalar,
                self._curve,
                self._loops,
                self._cell,
                self._next,
            )
            if status != layout.DAY_OUT_OF_RANGE:
                break
            collector.check_experimental_range(
                *build_endpoint_day(step_seconds, soc, temperature_c, start_soc, start_temperature_c)
            )
            self._limits[:] = collector.pending_limits()
        if status != layout.DAY_DONE:
            return False
        for _ in range(int(self._next[layout.ZERO_RATES])):
            # Divides a state by a zero rate, for numpy's warning at the
            # vendored line. The compiled day has the result already.
            BatteryDegradationModel._update_power_state(np.float64(1.0), 1.0, np.float64(0.0), 0.5)
        self._cell, self._next = self._next, self._cell
        return True

    @property
    def t_days(self) -> float:
        return float(self._cell[self._layout.T_DAYS])

    @property
    def efc(self) -> float:
        return float(self._cell[self._layout.EFC])

    @property
    def capacity(self) -> float:
        return float(self._cell[self._layout.OUTPUTS])


class BlastEngine:
    """Thin wrapper around one vendored BLAST model instance.

    The vendored models append each update to NumPy arrays and read back only
    the newest element, so a long run spent its time copying ever longer
    arrays. After each update the engine drops all but the newest element of
    every array, which is all a continued run needs. A vendored method that
    reads older elements of ``model``, such as
    ``update_battery_state_repeating``, is not available through the engine.

    After :meth:`compile_days`, :meth:`step_day` advances the state in
    compiled code. ``model`` stays the way to read and write the state: it is
    brought up to date when it is asked for.
    """

    _ARRAY_GROUPS = ("states", "outputs", "stressors", "rates")

    def __init__(self, blast_model_key: str, **model_kwargs: Any):
        if blast_model_key not in BLAST_MODEL_CLASSES:
            available = ", ".join(BLAST_MODEL_CLASSES)
            raise KeyError(f"Unknown BLAST model key {blast_model_key!r}. Available: {available}")
        self.blast_model_key = blast_model_key
        self._model_kwargs = dict(model_kwargs)
        self._compiled: CompiledBlastDay | None = None
        # Which of the two holds the newest state. Both may, right after a load.
        self._model_is_current = True
        self._compiled_is_current = False
        self.model = self._new_model()
        self._warning_collector = BlastWarningCollector(blast_model_key)

    @property
    def model(self) -> Any:
        if not self._model_is_current:
            assert self._compiled is not None
            self._compiled.store(self._model)
            self._model_is_current = True
        # The caller may change the model it receives.
        self._compiled_is_current = False
        return self._model

    @model.setter
    def model(self, model: Any) -> None:
        self._model = model
        self._model_is_current = True
        self._compiled_is_current = False

    def compile_days(self) -> None:
        """Run :meth:`step_day` in compiled code from here on, where possible.

        Needs Numba. With compilation switched off (``NUMBA_DISABLE_JIT``), or
        a numpy whose ufuncs do not look as expected, the vendored model
        keeps running each day; the results are the same.
        """
        from breos._numba_dispatch import numba_jit_enabled

        if not numba_jit_enabled():
            return
        try:
            self._compiled = CompiledBlastDay(self.blast_model_key)
        except RuntimeError:
            return
        self._compiled_is_current = False

    def _new_model(self):
        return BLAST_MODEL_CLASSES[self.blast_model_key](**self._model_kwargs)

    def step(self, t_secs_day: Any, soc_abs_day: Any, t_cell_day_c: Any) -> float:
        """Update by one time chunk and return current SoH fraction."""

        return self.step_normalized(*normalize_step_inputs(t_secs_day, soc_abs_day, t_cell_day_c))

    def step_day(
        self,
        step_seconds: float,
        soc_samples: np.ndarray,
        temperature_c_samples: np.ndarray,
        start_soc: float,
        start_temperature_c: float,
    ) -> float:
        """Update by one day of post-step samples and return the current SoH fraction.

        The arguments are those of :func:`build_endpoint_day`.
        """
        compiled = self._compiled
        if compiled is not None and _is_plain(soc_samples) and _is_plain(temperature_c_samples):
            if not self._compiled_is_current:
                compiled.load(self._model, self._warning_collector)
                self._compiled_is_current = True
            if compiled.step(
                step_seconds,
                soc_samples,
                temperature_c_samples,
                start_soc,
                start_temperature_c,
                self._warning_collector,
            ):
                self._model_is_current = False
                self._warning_collector.check_aging_horizon(compiled.t_days)
                return compiled.capacity
        return self.step_normalized(
            *build_endpoint_day(step_seconds, soc_samples, temperature_c_samples, start_soc, start_temperature_c)
        )

    def step_normalized(self, t_secs: np.ndarray, soc: np.ndarray, temperature_c: np.ndarray) -> float:
        """:meth:`step` for arrays :func:`normalize_step_inputs` already returned.

        :func:`build_endpoint_day` returns them, so its caller skips a second
        validation of the same arrays.
        """

        self._warning_collector.check_experimental_range(t_secs, soc, temperature_c)
        self.model.update_battery_state(t_secs, soc, temperature_c)
        self._warning_collector.check_aging_horizon(float(self.model.stressors["t_days"][-1]))
        self._check_finite_update()
        self._drop_history()
        return self.soh()

    def _drop_history(self) -> None:
        """Keep only the newest element of each model array."""

        for group_name in self._ARRAY_GROUPS:
            group = getattr(self.model, group_name)
            for key, values in group.items():
                if len(values) > 1:
                    group[key] = values[-1:].copy()

    def _check_finite_update(self) -> None:
        """Raise ``BlastNumericalError`` if the update produced a non-finite value.

        Inspects the newest entry of every ``states`` and ``outputs`` array, not
        only capacity ``q``: a state-domain overshoot can corrupt an internal
        loss term one or more steps before it surfaces in ``q``. Only the most
        recent entry is read, which the update just applied always populates, so
        the intentional initial NaN sentinels in ``stressors`` and ``rates`` are
        never inspected.
        """

        offending = [
            f"{group_name}.{field}"
            for group_name in ("states", "outputs")
            for field, values in getattr(self.model, group_name).items()
            if not np.isfinite(values[-1])
        ]
        if offending:
            elapsed_days = float(self.model.stressors["t_days"][-1])
            raise BlastNumericalError(
                f"BLAST model {self.blast_model_key!r} produced non-finite values in "
                f"{', '.join(offending)} after {elapsed_days:.0f} simulated days. This "
                "indicates a state-update instability; the engine state is corrupt and "
                "the simulation cannot continue."
            )

    def warning_records(self, category: str | None = None) -> list[dict[str, Any]]:
        """Return JSON-safe, deduplicated warnings accumulated by this run."""
        return self._warning_collector.records(category)

    def soh(self) -> float:
        """Return current BLAST capacity fraction."""

        if not self._model_is_current:
            assert self._compiled is not None
            return self._compiled.capacity
        return float(self._model.outputs["q"][-1])

    def efc(self) -> float:
        """Return the equivalent full cycles so far."""

        if not self._model_is_current:
            assert self._compiled is not None
            return self._compiled.efc
        return float(self._model.stressors["efc"][-1])

    def reset(self, snapshot: Mapping[str, Any] | None = None) -> None:
        """Reset to a fresh beginning-of-life model instance, or to the pack of ``snapshot``.

        The run's warnings stay, and those of the snapshot join them.
        """

        self.model = self._new_model()
        if snapshot is not None:
            self._load_model_state(snapshot)
            self._warning_collector.add(snapshot.get("warnings", ()))

    def _load_model_state(self, snapshot: Mapping[str, Any]) -> None:
        for group_name in self._ARRAY_GROUPS:
            # In the model's own order, by which the compiled day finds each field.
            fields = getattr(self.model, group_name)
            group = {key: np.asarray(snapshot[group_name][key], dtype=float) for key in fields}
            setattr(self.model, group_name, group)

    def state_snapshot(self, *, serializable: bool = True) -> dict[str, Any]:
        """Copy the model state a later run continues from: the newest value of each array."""

        snapshot: dict[str, Any] = {
            "schema_version": BLAST_STATE_SCHEMA_VERSION,
            "blast_model_key": self.blast_model_key,
            "model_kwargs": deepcopy(self._model_kwargs),
            "warnings": self.warning_records(),
        }
        for group_name in self._ARRAY_GROUPS:
            newest = {key: np.asarray(value)[-1:] for key, value in getattr(self.model, group_name).items()}
            snapshot[group_name] = {
                key: (value.tolist() if serializable else value.copy()) for key, value in newest.items()
            }
        return snapshot

    @classmethod
    def from_snapshot(cls, blast_model_key: str, snapshot: dict[str, Any]) -> "BlastEngine":
        """Rebuild an engine from a previous ``state_snapshot`` result."""

        check_snapshot(blast_model_key, snapshot)
        engine = cls(blast_model_key, **snapshot.get("model_kwargs", {}))
        engine._warning_collector = BlastWarningCollector(blast_model_key, snapshot.get("warnings", []))
        engine._load_model_state(snapshot)
        return engine

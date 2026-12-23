"""The repeated day that stands for a used battery's life before the project."""

import math
from dataclasses import dataclass

import numpy as np

from breos.degradation.protocol import DegradationDay

STEPS_PER_DAY = 96
MAX_CYCLES_PER_DAY = 4


@dataclass(frozen=True)
class BatteryHistory:
    """The day a used pack repeated before the project; the defaults are the reference day."""

    temperature: float = 25.0
    min_soc: float = 0.2
    max_soc: float = 0.8
    cycles_per_day: float = 1.0

    def day_soc(self, day: int) -> np.ndarray:
        """The state of charge after each step of ``day``: whole cycles from ``max_soc`` down and back.

        A rate with a fraction puts its whole cycles on as many days as it
        needs; a day without a cycle rests at ``max_soc``.
        """
        rate = self.cycles_per_day
        cycles = math.floor(rate * (day + 1) + 1e-9) - math.floor(rate * day + 1e-9)
        phase = np.arange(1, STEPS_PER_DAY + 1) * cycles / STEPS_PER_DAY % 1.0
        return self.min_soc + (self.max_soc - self.min_soc) * np.abs(1.0 - 2.0 * phase)

    def day(self, number: int, *, finalize_cycles: bool = False) -> DegradationDay:
        """Day ``number`` as the ageing models read it."""
        step_seconds = 86400 // STEPS_PER_DAY
        return DegradationDay(
            soc=self.day_soc(number),
            time_ticks=(number * STEPS_PER_DAY + np.arange(1, STEPS_PER_DAY + 1)) * step_seconds,
            ticks_per_second=1.0,
            temperature_c=np.full(STEPS_PER_DAY, float(self.temperature)),
            step_seconds=float(step_seconds),
            start_soc=self.max_soc,
            start_temperature_c=self.temperature,
            finalize_cycles=finalize_cycles,
        )

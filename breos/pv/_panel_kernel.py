"""The compiled maximum power point of one whole module at every weather step.

It solves the same single-diode equation as :mod:`breos.pv._solver`, by
Newton's method on the junction voltage, and checks each answer the same way.
It reports a step it cannot solve and check, and the caller then solves the
panel with that module. The two agree to rounding, not bit for bit.

Importing this module needs Numba.
"""

import math

import numpy as np
from numba import njit

from breos.pv._shaded_string_kernel import _OPTIONS


@njit(**_OPTIONS)
def module_power(photo, saturation, series, shunt, diode, power):
    """Write the maximum power of each step into ``power``; return whether every step passed its check."""
    for k in range(photo.size):
        light = photo[k]
        if light == 0.0:
            power[k] = 0.0
            continue
        dark, leak, scale = saturation[k], 1.0 / shunt[k], diode[k]
        if not (light > 0.0 and dark > 0.0 and scale > 0.0):  # also refuses a value that is not a number
            return False
        open_circuit = scale * math.log1p(light / dark)
        junction = open_circuit
        settled = False
        for _ in range(50):
            carried = dark * math.exp(junction / scale)
            slope = -carried / scale - leak  # of the current, by the junction voltage
            curve = -carried / (scale * scale)
            current = (light - carried) + dark - junction * leak
            voltage = junction - current * series
            voltage_slope = 1.0 - slope * series
            gradient = slope * voltage + current * voltage_slope
            step = gradient / (curve * voltage + 2.0 * slope * voltage_slope - current * curve * series)
            junction -= step
            if abs(step) <= 1e-10 * open_circuit:
                settled = True
                break
        on_curve = light - dark * math.expm1(junction / scale) - junction * leak
        voltage = junction - on_curve * series
        # The bounds of the checked solver: a point in the first quadrant, below open and short circuit.
        if not (
            settled
            and on_curve > 0.0
            and 0.0 < voltage <= open_circuit * (1.0 + 1e-7)
            and on_curve <= light / (1.0 + series * leak) * (1.0 + 1e-7)
        ):
            return False
        power[k] = voltage * on_curve
        if not np.isfinite(power[k]):
            return False
    return True

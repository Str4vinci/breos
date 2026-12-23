"""AC-coupled batteries (ADR 0004): configuration and ledger columns.

The AC dispatch step itself is tested in ``test_ac_dispatch.py``.
"""

import numpy as np
import pandas as pd

from breos.battery import BatteryConfig, simulate_energy_balance

AC_COLUMNS = ("PV_AC_To_Battery", "PV_Charge_Conversion_Loss")


def _day():
    index = pd.date_range("2025-06-01", periods=24, freq="h", tz="UTC")
    hours = np.arange(24)
    pv = pd.Series(np.clip(np.sin((hours - 6) / 12 * np.pi), 0.0, None) * 4000.0, index=index)
    load = pd.DataFrame({"Load": 600.0 + 400.0 * (hours >= 18)}, index=index)
    return pv, load, pd.Series(25.0, index=index)


def _simulate(config, backend="python"):
    pv, load, temperature = _day()
    return simulate_energy_balance(
        pv_dc=pv,
        houseload=load,
        battery_config=config,
        freq="h",
        temperature_series=temperature,
        execution_backend=backend,
    )[0]


def _ac(**overrides):
    return BatteryConfig(
        **{
            "nominal_energy_wh": 10000.0,
            "coupling": "ac",
            "battery_inverter_efficiency": 0.96,
            **overrides,
        }
    )


def test_ac_coupling_without_a_battery_is_the_pv_only_run():
    # ADR 0004 P2 at the BatteryConfig level: no battery, no battery inverter.
    dc = _simulate(BatteryConfig(nominal_energy_wh=0.0, inverter_ac_capacity_w=3000.0))
    ac = _simulate(_ac(nominal_energy_wh=0.0, inverter_ac_capacity_w=3000.0, battery_inverter_ac_capacity_w=2000.0))
    pd.testing.assert_frame_equal(dc, ac, check_exact=True)
    for column in AC_COLUMNS:
        assert (ac[column] == 0.0).all()

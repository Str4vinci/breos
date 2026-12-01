"""Stationary battery export using the dispatch kernel and energy ledger."""

import numpy as np
import pandas as pd
import pytest

from breos.battery import BatteryConfig, simulate_energy_balance
from breos.dispatch_instructions import DispatchInstructions
from tests.backend_parity import BACKENDS
from tests.energy_conservation import assert_energy_conservation, assert_origin_reconciliation


def run(coupling, backend, freq, pv, load, *, export=True, initial_energy=5000.0):
    config = BatteryConfig(
        nominal_energy_wh=5000.0,
        standby_loss_wh=0.0,
        min_soc=0.1,
        max_soc=1.0,
        inverter_ac_capacity_w=3000.0,
        inverter_efficiency=0.96,
        max_discharge_power_w=2000.0,
        coupling=coupling,
        **({"battery_inverter_ac_capacity_w": 2500.0, "battery_inverter_efficiency": 0.96} if coupling == "ac" else {}),
    )
    index = pd.date_range("2025-03-01", periods=len(pv), freq=freq, tz="UTC")
    instructions = DispatchInstructions(
        np.ones(len(index), dtype=bool),
        np.zeros(len(index)),
        np.full(len(index), np.nan),
        None if coupling == "ac" else 0.95,
        np.inf,
        np.full(len(index), 0.6) if export else None,
    )
    frame = simulate_energy_balance(
        pd.Series(pv, index=index, dtype=float),
        pd.DataFrame({"Load": load}, index=index),
        config,
        temperature_series=pd.Series(25.0, index=index),
        initial_energy_wh=initial_energy,
        initial_pv_origin_energy_wh=initial_energy / 2,
        initial_grid_origin_energy_wh=initial_energy / 4,
        freq=freq,
        execution_backend=backend,
        dispatch_instructions=instructions,
    )[0]
    assert_energy_conservation(frame, config)
    assert_origin_reconciliation(frame, pd.Timedelta(freq if freq != "h" else "1h").total_seconds() / 3600.0)
    return frame


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("coupling", ["ac", "dc"])
@pytest.mark.parametrize("freq", ["h", "15min"])
def test_load_first_and_export_respects_power_and_soc(coupling, backend, freq):
    frame = run(coupling, backend, freq, [0.0, 0.0], [600.0, 0.0])
    first = frame.iloc[0]
    assert first["Battery_AC_To_Load"] == pytest.approx(600.0)
    assert 0 < first["Battery_AC_Export"] <= 1400.0 + 1e-8
    assert first["Import_From_Grid"] == pytest.approx(0.0, abs=1e-8)
    assert (frame["Battery_Energy"] >= 3000.0).all()
    assert first["PV_Origin_Battery_AC_Export"] == pytest.approx(first["Battery_AC_Export"] / 2)
    assert first["Grid_Origin_Battery_AC_Export"] == pytest.approx(first["Battery_AC_Export"] / 4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dc_coupled_battery_exports_only_into_free_inverter_capacity(backend):
    frame = run("dc", backend, "h", [2000.0, 6000.0], [500.0, 500.0], initial_energy=4200.0)
    first, second = frame.iloc[0], frame.iloc[1]
    assert first["Battery_AC_Export"] > 0.0
    assert first["PV_DC_To_Battery"] == 0.0 and first["PV_DC_Curtailed"] == 0.0
    assert first["PV_AC_Export"] + first["PV_AC_To_Load"] + first["Battery_AC_Export"] <= 3000.0 + 1e-7
    assert second["Battery_AC_Export"] == 0.0 and second["PV_DC_To_Battery"] > 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_ac_coupled_pack_leaves_surplus_pv_on_the_meter_in_an_export_period(backend):
    frame = run("ac", backend, "h", [1200.0], [500.0], initial_energy=4200.0)
    first = frame.iloc[0]
    assert first["PV_AC_Export"] > 0.0 and first["Battery_AC_Export"] > 0.0
    assert first["PV_AC_To_Battery"] == 0.0

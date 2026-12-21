"""Stationary battery export using the dispatch kernel and energy ledger."""

import numpy as np
import pandas as pd
import pytest

from breos.battery import BatteryConfig, simulate_energy_balance
from breos.dispatch_instructions import DispatchInstructions
from tests.backend_parity import BACKENDS, assert_frames_bit_equal
from tests.energy_conservation import assert_energy_conservation, assert_origin_reconciliation


def run(coupling, backend, freq, pv, load, *, export=True, initial_energy=5000.0, **site):
    config = BatteryConfig(
        **site,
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


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("freq", ["h", "15min"])
@pytest.mark.parametrize("coupling", ["ac", "dc"])
@pytest.mark.parametrize("limit", [0.0, 700.0])
def test_a_pack_stores_the_pv_that_the_site_limit_withholds(coupling, backend, freq, limit):
    frame = run(coupling, backend, freq, [2000.0] * 2, [300.0] * 2, initial_energy=1000.0, site_export_limit_w=limit)
    np.testing.assert_allclose(frame["PV_AC_Export"], limit, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(frame["Site_PV_DC_Curtailed"], 0.0, atol=1e-6)
    assert (frame["Battery_Charge_Input"] > 0.0).all()
    assert (frame["Battery_AC_Export"] == 0.0).all() and (frame["Battery_Discharge_DC"] == 0.0).all()
    if limit == 0.0:
        # With nothing to export, the step is the step outside an export period.
        stored = run(
            coupling,
            backend,
            freq,
            [2000.0] * 2,
            [300.0] * 2,
            initial_energy=1000.0,
            export=False,
            site_export_limit_w=0.0,
        )
        np.testing.assert_allclose(frame["Battery_Energy"], stored["Battery_Energy"], rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("coupling", ["ac", "dc"])
def test_a_full_pack_leaves_the_withheld_pv_curtailed(coupling, backend):
    frame = run(coupling, backend, "h", [2000.0], [300.0], site_export_limit_w=700.0)
    first = frame.iloc[0]
    assert first["Battery_Charge_Input"] == 0.0 and first["Battery_AC_Export"] == 0.0
    assert first["PV_AC_Export"] == pytest.approx(700.0)
    assert first["Site_PV_DC_Curtailed"] > 0.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("coupling", ["ac", "dc"])
def test_a_site_limit_that_does_not_bind_moves_no_number(coupling, backend):
    flows = ([0.0, 900.0, 2000.0, 6000.0], [600.0, 300.0, 300.0, 500.0])
    free = run(coupling, backend, "h", *flows, initial_energy=4200.0)
    limited = run(coupling, backend, "h", *flows, initial_energy=4200.0, site_export_limit_w=20000.0)
    # The baseline column is written only at a site with a limit.
    baseline = "Site_Baseline_Grid_Import"
    assert_frames_bit_equal(free.drop(columns=baseline), limited.drop(columns=baseline), "slack site limit: ")

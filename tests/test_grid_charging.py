"""Grid charging and dispatch instructions in the canonical step (ADR 0002 A6-A8, #178)."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from breos._dispatch import lfp_capacity_factor
from breos.battery import BatteryConfig, simulate_energy_balance, simulate_energy_balance_summary
from breos.dispatch_instructions import DispatchInstructions
from breos.equipment import EfficiencyCurve
from breos.inverter import InverterConversion
from tests.backend_parity import BACKENDS
from tests.energy_conservation import assert_energy_conservation, assert_origin_reconciliation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "parity"))
from harness import INSTRUCTION_SCENARIOS, RESOLUTIONS, build, build_instructed  # noqa: E402

EFF = 0.95


def _simulate(pv, load, temperature, config, instructions=None, backend="python", **kwargs):
    results, *_ = simulate_energy_balance(
        pv_dc=pv,
        houseload=load,
        battery_config=config,
        freq=kwargs.pop("freq", "h"),
        temperature_series=temperature,
        dispatch_instructions=instructions,
        execution_backend=backend,
        **kwargs,
    )
    return results


def _night(hours=6, load_w=300.0, temperature_c=25.0):
    index = pd.date_range("2025-03-01", periods=hours, freq="h", tz="UTC")
    return (
        pd.Series(0.0, index=index),
        pd.DataFrame({"Load": load_w}, index=index),
        pd.Series(temperature_c, index=index),
    )


def _charge_everywhere(n, target, *, efficiency=EFF, limit_w=math.inf):
    return DispatchInstructions(
        discharge_allowed=np.zeros(n, dtype=bool),
        reserve_fraction=np.zeros(n),
        grid_target_fraction=np.full(n, target),
        grid_charge_efficiency=efficiency,
        grid_import_limit_w=limit_w,
    )


def _pack(**overrides):
    settings = {
        "nominal_energy_wh": 10000.0,
        "min_soc": 0.1,
        "max_soc": 0.9,
        "standby_loss_wh": 0.0,
        "thermal_resistance_k_per_w": 0.0,
        "enable_replacement": False,
    }
    return BatteryConfig(**{**settings, **overrides})


def _window(config, temperature_c=25.0):
    f_cap = lfp_capacity_factor(temperature_c)
    return config.nominal_energy_wh * config.min_soc * f_cap, config.nominal_energy_wh * config.max_soc * f_cap


# --- no-op instructions ---------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scenario", ["baseline", "replacement", "carried_state", "c_rate_limited", "blast"])
@pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")
def test_noop_instructions_are_the_greedy_step_bit_for_bit(scenario, backend):
    pv, load, temp, cfg, sim = build(scenario, "h")
    noop = DispatchInstructions(
        discharge_allowed=np.ones(len(pv), dtype=bool),
        reserve_fraction=np.zeros(len(pv)),
        grid_target_fraction=np.full(len(pv), np.nan),
        grid_charge_efficiency=0.8,
        grid_import_limit_w=10.0,
    )
    greedy = _simulate(pv, load, temp, BatteryConfig(**cfg), None, backend, **sim)
    instructed = _simulate(pv, load, temp, BatteryConfig(**cfg), noop, backend, **sim)
    pd.testing.assert_frame_equal(greedy, instructed, check_exact=True)


# --- conservation and origins under grid charging --------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("freq", RESOLUTIONS)
@pytest.mark.parametrize("scenario", INSTRUCTION_SCENARIOS)
@pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")
def test_instructed_runs_conserve_energy_and_reconcile_origins(scenario, freq, backend):
    pv, load, temp, cfg, sim = build_instructed(scenario, freq)
    config = BatteryConfig(**cfg)
    results = _simulate(pv, load, temp, config, sim.pop("dispatch_instructions"), backend, freq=freq, **sim)

    assert_energy_conservation(results, config)
    assert_origin_reconciliation(results, 0.25 if freq == "15min" else 1.0)
    if scenario == "discharge_window":
        # A discharge gate without a grid target never charges from the grid.
        assert results["Grid_AC_To_Battery"].sum() == 0.0
        assert results["Grid_Origin_Battery_Charge_Stored"].sum() == 0.0
        hour = pd.DatetimeIndex(results["Datetime"]).hour
        assert results["Battery_Discharge_DC"][(hour < 17) | (hour >= 23)].sum() == 0.0
        assert results["Battery_Discharge_DC"].sum() > 0.0
    elif scenario != "noop_instructions":
        assert results["Grid_Origin_Battery_Charge_Stored"].sum() > 0.0
        assert results["Grid_Origin_Battery_AC_To_Load"].sum() > 0.0
    if scenario == "fixed_target_replacement":
        assert results["Battery_Replaced"].any()
        assert results["Grid_Origin_Replacement_Energy_Removed"].sum() > 0.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scenario", ["fixed_target_limited", "reserve_floor", "fixed_target_blast"])
@pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")
def test_the_summary_path_applies_the_same_instructions(scenario, backend):
    # Monte Carlo and the optimizer take the summary path, with its reduced
    # buffers; it must dispatch exactly as the detailed one does.
    pv, load, temp, cfg, sim = build_instructed(scenario, "h")
    kwargs = {**sim, "execution_backend": backend}
    detailed = simulate_energy_balance(
        pv_dc=pv, houseload=load, battery_config=BatteryConfig(**cfg), freq="h", temperature_series=temp, **kwargs
    )[0]
    summary = simulate_energy_balance_summary(
        pv_dc=pv, houseload=load, battery_config=BatteryConfig(**cfg), freq="h", temperature_series=temp, **kwargs
    )

    assert summary.column_sums["Grid_AC_To_Battery"] > 0.0
    for column in ("Grid_AC_To_Battery", "Grid_Charge_Conversion_Loss", "Import_From_Grid", "Battery_Discharge_DC"):
        assert summary.column_sums[column] == detailed[column].sum(), column
    assert summary.carried_grid_origin_energy_wh == detailed["Battery_Grid_Origin_Energy_End"].iloc[-1]


# --- the grid-charge sub-step ---------------------------------------------


def test_grid_charge_reaches_the_target_through_both_efficiencies():
    pv, load, temperature = _night()
    config = _pack(max_charge_power_w=10000.0)
    emin, emax = _window(config)
    results = _simulate(pv, load, temperature, config, _charge_everywhere(6, 0.5), initial_energy_wh=emin)

    target = emin + 0.5 * (emax - emin)
    assert results["Battery_Energy_End"].iloc[-1] == pytest.approx(target, rel=1e-12)
    first = results.iloc[0]
    assert first["Grid_DC_To_Battery"] == pytest.approx(first["Grid_AC_To_Battery"] * EFF, rel=1e-12)
    assert first["Battery_Charge_Stored"] == pytest.approx(first["Grid_DC_To_Battery"] * config.charge_efficiency)
    assert first["Import_From_Grid"] == pytest.approx(300.0 + first["Grid_AC_To_Battery"])
    # Grid charge is charge input, so the cell loss sees it (A6).
    assert first["Battery_Charge_Input"] == first["Grid_DC_To_Battery"]
    assert first["Battery_Charge_Loss"] > 0.0
    # It adds to the grid origin only.
    assert results["Battery_PV_Origin_Energy_End"].iloc[-1] == 0.0
    assert results["Battery_Grid_Origin_Energy_End"].iloc[-1] == pytest.approx(target - emin, rel=1e-12)
    # Once there, it holds: no further import for the battery.
    assert results["Grid_AC_To_Battery"].iloc[-1] == 0.0


def test_the_target_is_a_fraction_of_the_window_that_moves_with_temperature():
    """A7: the same fraction names less energy on a cold night."""
    reached = {}
    for temperature_c in (25.0, 5.0):
        pv, load, temperature = _night(temperature_c=temperature_c)
        config = _pack()
        emin, emax = _window(config, temperature_c)
        results = _simulate(pv, load, temperature, config, _charge_everywhere(6, 0.5), initial_energy_wh=emin)
        reached[temperature_c] = results["Battery_Energy_End"].iloc[-1]
        assert reached[temperature_c] == pytest.approx(emin + 0.5 * (emax - emin), rel=1e-12)
    assert reached[5.0] < reached[25.0]


@pytest.mark.parametrize(
    ("config_kwargs", "limit_w", "bound"),
    [
        # The battery's own charge-input limit: DC after conversion.
        ({"max_charge_power_w": 800.0}, math.inf, ("Grid_DC_To_Battery", 800.0)),
        # The C-rate bounds the stored energy: 0.08 C of 10 kWh.
        ({"power_limit_c_rate": 0.08}, math.inf, ("Battery_Charge_Stored", 800.0)),
        # The site limit counts the load's own import too.
        ({}, 1000.0, ("Import_From_Grid", 1000.0)),
        # The inverter's AC rating bounds the grid-charge AC input.
        ({"inverter_ac_capacity_w": 600.0}, math.inf, ("Grid_AC_To_Battery", 600.0)),
    ],
    ids=["charge-power", "c-rate", "site-import", "inverter"],
)
def test_grid_charge_respects_every_shared_limit(config_kwargs, limit_w, bound):
    pv, load, temperature = _night()
    config = _pack(**config_kwargs)
    emin, _ = _window(config)
    results = _simulate(
        pv, load, temperature, config, _charge_everywhere(6, 1.0, limit_w=limit_w), initial_energy_wh=emin
    )
    column, limit = bound
    assert results[column].max() == pytest.approx(limit, rel=1e-12)
    assert (results[column] <= limit * (1 + 1e-12)).all()


def test_pv_keeps_priority_on_the_inverter_and_charge_limits():
    """A6: a grid target never takes a shared limit from PV in the same step."""
    index = pd.date_range("2025-06-01 10:00", periods=1, freq="h", tz="UTC")
    pv = pd.Series(2000.0, index=index)
    load = pd.DataFrame({"Load": 2400.0}, index=index)
    temperature = pd.Series(25.0, index=index)
    config = _pack(inverter_ac_capacity_w=3000.0, max_charge_power_w=5000.0)
    emin, _ = _window(config)
    greedy = _simulate(pv, load, temperature, config, None, initial_energy_wh=emin)
    charged = _simulate(pv, load, temperature, config, _charge_everywhere(1, 1.0), initial_energy_wh=emin)

    for column in ("PV_AC_To_Load", "PV_DC_To_Battery", "PV_DC_To_Inverter", "PV_AC_Export"):
        assert charged[column].iloc[0] == greedy[column].iloc[0], column
    # The grid gets what PV left of the inverter's 3 kW.
    step = charged.iloc[0]
    assert step["Grid_AC_To_Battery"] == pytest.approx(3000.0 - step["PV_AC_To_Load"], rel=1e-12)


def test_no_grid_charge_while_pv_is_exported():
    index = pd.date_range("2025-06-01 08:00", periods=8, freq="h", tz="UTC")
    pv = pd.Series(4000.0, index=index)
    load = pd.DataFrame({"Load": 300.0}, index=index)
    temperature = pd.Series(25.0, index=index)
    # A slow charger, so PV surplus is exported while the pack is below target.
    config = _pack(max_charge_power_w=500.0)
    emin, _ = _window(config)
    results = _simulate(pv, load, temperature, config, _charge_everywhere(8, 1.0), initial_energy_wh=emin)

    assert (results["PV_AC_Export"] > 0.0).all()
    assert (results["Grid_AC_To_Battery"] == 0.0).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_grid_charge_runs_when_the_battery_takes_all_the_surplus(backend):
    """An ulp of export left by converting the load to DC and back is not export."""
    n = 200
    index = pd.date_range("2025-06-01", periods=n, freq="h", tz="UTC")
    load = np.linspace(100.0, 2000.0, n)
    config = _pack(nominal_energy_wh=1e6, inverter_ac_capacity_w=4000.0)
    results = _simulate(
        pd.Series(load * 1.1 + 100.0, index=index),
        pd.DataFrame({"Load": load}, index=index),
        pd.Series(25.0, index=index),
        config,
        _charge_everywhere(n, 1.0, limit_w=500.0),
        backend=backend,
        initial_energy_wh=_window(config)[0],
    )
    assert (results["PV_DC_To_Battery"] > 0.0).all()
    assert (results["PV_AC_Export"] == 0.0).all()
    np.testing.assert_allclose(results["Grid_AC_To_Battery"], 500.0, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_jump_in_the_efficiency_curve_keeps_its_export(backend):
    """The battery takes the whole surplus, but the curve still gives 1 kWh more than the load."""
    index = pd.date_range("2025-06-01", periods=1, freq="h", tz="UTC")
    curve = EfficiencyCurve((0.25, 1.0), ((0.2, 0.7999999999999998),))
    config = _pack(inverter_ac_capacity_w=3000.0, inverter_conversion=InverterConversion.build(curve))
    results = _simulate(
        pd.Series(4000.0, index=index),
        pd.DataFrame({"Load": 2000.0}, index=index),
        pd.Series(25.0, index=index),
        config,
        _charge_everywhere(1, 1.0, limit_w=500.0),
        backend=backend,
        initial_energy_wh=_window(config)[0],
    )
    assert results["PV_AC_Export"].iloc[0] == pytest.approx(1000.0)
    assert results["Grid_AC_To_Battery"].iloc[0] == 0.0
    assert_energy_conservation(results, config)


@pytest.mark.parametrize("backend", BACKENDS)
def test_grid_charge_runs_under_a_near_zero_load(backend):
    """The rounding residue scales with the inverter, so a tiny load must not block grid charging."""
    index = pd.date_range("2025-06-01", periods=1, freq="h", tz="UTC")
    config = _pack(inverter_ac_capacity_w=3000.0)
    results = _simulate(
        pd.Series(4000.0, index=index),
        pd.DataFrame({"Load": 0.001}, index=index),
        pd.Series(25.0, index=index),
        config,
        _charge_everywhere(1, 1.0, limit_w=500.0),
        backend=backend,
        initial_energy_wh=_window(config)[0],
    )
    assert results["PV_AC_Export"].iloc[0] == 0.0
    assert results["Grid_AC_To_Battery"].iloc[0] == pytest.approx(500.0, rel=1e-12)
    assert_energy_conservation(results, config)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_small_jump_in_the_efficiency_curve_keeps_its_export(backend):
    """Export of a microwatt-hour from a curve jump is real and stays in the energy balance."""
    index = pd.date_range("2025-06-01", periods=1, freq="h", tz="UTC")
    curve = EfficiencyCurve((0.25, 1.0), ((0.2, 0.799999),))
    config = _pack(inverter_ac_capacity_w=3000.0, inverter_conversion=InverterConversion.build(curve))
    results = _simulate(
        pd.Series(4000.0, index=index),
        pd.DataFrame({"Load": 2500.0}, index=index),
        pd.Series(25.0, index=index),
        config,
        _charge_everywhere(1, 1.0, limit_w=500.0),
        backend=backend,
        initial_energy_wh=_window(config)[0],
    )
    assert results["PV_AC_Export"].iloc[0] > 0.0
    assert_energy_conservation(results, config)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("coupling", ["dc", "ac"])
def test_a_battery_filled_to_nominal_can_start_the_next_run(coupling, backend):
    """With max_soc = 1, rounding can end the charge a few ulps above nominal."""
    index = pd.date_range("2025-06-01", periods=1, freq="h", tz="UTC")
    pv, load, temperature = (pd.Series(value, index=index) for value in (340.0, 140.0, 25.0))
    limits = {"inverter_ac_capacity_w": 6000.0, "power_limit_c_rate": math.inf}
    if coupling == "ac":
        pv[:] = load[:] = 0.0
        limits = {"coupling": "ac", "battery_inverter_efficiency": 0.96, "battery_inverter_ac_capacity_w": 5000.0}
    instructions = _charge_everywhere(1, 1.0, efficiency=None if coupling == "ac" else EFF)
    above = 0
    for nominal in np.linspace(1500.0, 4000.0, 26):
        config = _pack(nominal_energy_wh=nominal, min_soc=0.0, max_soc=1.0, charge_efficiency=0.95, **limits)
        inputs = (pv, load.to_frame("Load"), temperature, config, instructions, backend)
        end = _simulate(*inputs, initial_energy_wh=0.0)["Battery_Energy_End"].iloc[-1]
        assert end == pytest.approx(nominal, rel=1e-12)
        above += end > nominal
        _simulate(*inputs, initial_energy_wh=end, initial_grid_origin_energy_wh=end)
    assert above > 0


def test_discharge_gate_and_reserve_floor():
    pv, load, temperature = _night(hours=12, load_w=800.0)
    config = _pack()
    emin, emax = _window(config)
    start = emax
    blocked = DispatchInstructions(
        discharge_allowed=np.zeros(12, dtype=bool),
        reserve_fraction=np.zeros(12),
        grid_target_fraction=np.full(12, np.nan),
        grid_charge_efficiency=EFF,
        grid_import_limit_w=math.inf,
    )
    held = _simulate(pv, load, temperature, config, blocked, initial_energy_wh=start)
    assert (held["Battery_Discharge_DC"] == 0.0).all()
    assert (held["Import_From_Grid"] == 800.0).all()

    reserve = DispatchInstructions(
        discharge_allowed=np.ones(12, dtype=bool),
        reserve_fraction=np.full(12, 0.6),
        grid_target_fraction=np.full(12, np.nan),
        grid_charge_efficiency=EFF,
        grid_import_limit_w=math.inf,
    )
    floored = _simulate(pv, load, temperature, config, reserve, initial_energy_wh=start)
    floor = emin + 0.6 * (emax - emin)
    assert floored["Battery_Discharge_DC"].sum() > 0.0
    assert floored["Battery_Energy_End"].min() == pytest.approx(floor, rel=1e-12)
    assert floored["Import_From_Grid"].iloc[-1] == 800.0


def test_grid_charge_heats_the_cell():
    pv, load, temperature = _night()
    config = _pack(thermal_resistance_k_per_w=0.01)
    emin, _ = _window(config)
    results = _simulate(pv, load, temperature, config, _charge_everywhere(6, 0.8), initial_energy_wh=emin)

    charging = results["Grid_DC_To_Battery"] > 0.0
    assert charging.any()
    assert (results.loc[charging, "T_cell"] > 25.0).all()


@pytest.mark.parametrize("scenario", ["fixed_target", "fixed_target_blast"])
@pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")
def test_grid_charging_is_aged_like_pv_charging(scenario):
    """Native and BLAST degradation both see grid charge as throughput."""
    pv, load, temp, cfg, sim = build_instructed(scenario, "h")
    config = BatteryConfig(**cfg)
    instructions = sim.pop("dispatch_instructions")
    *_, greedy_degradation = simulate_energy_balance(
        pv_dc=pv, houseload=load, battery_config=config, freq="h", temperature_series=temp, **sim
    )
    *_, charged_degradation = simulate_energy_balance(
        pv_dc=pv,
        houseload=load,
        battery_config=config,
        freq="h",
        temperature_series=temp,
        dispatch_instructions=instructions,
        **sim,
    )
    assert (
        charged_degradation["Cumulative_FEC_All_Packs"].iloc[-1]
        > greedy_degradation["Cumulative_FEC_All_Packs"].iloc[-1]
    )
    assert charged_degradation["SOH"].iloc[-1] < greedy_degradation["SOH"].iloc[-1]


def test_instructions_must_cover_the_simulation():
    pv, load, temperature = _night()
    with pytest.raises(ValueError, match="dispatch_instructions cover 5 steps; the simulation has 6"):
        _simulate(pv, load, temperature, _pack(), _charge_everywhere(5, 0.5))

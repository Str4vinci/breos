"""An inverter whose PV does not charge the AC-coupled battery: ``inverters[i].charges_battery`` (ADR 0004 C15)."""

import math
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from breos.app_config import resolve_app_config
from breos.inverter import convert_units
from tests.backend_parity import BACKENDS, assert_frames_bit_equal, needs_numba
from tests.energy_conservation import assert_energy_conservation, assert_origin_reconciliation
from tests.test_ac_several_inverters import APP_AC, PV_SIDE, TOU, _ac, _inputs, _run
from tests.test_community_runner import offline_deps  # noqa: F401
from tests.test_multi_inverter import TWO_INVERTERS, timeseries
from tests.test_vehicle_config import VEHICLE

FIXED = {
    "mode": "fixed_target",
    "target_usable_fraction": 0.5,
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
}
PLANNER = {"mode": "daily_persistence", "charge_periods": ["off_peak"], "discharge_periods": ["peak"]}


def eligible_ac(flags, freq="h", rich=False):
    """The delivered PV AC of the inverters that charge, shared as the dispatch shares the feeder loss."""
    pv, _, _, units = _inputs(3, freq, rich)
    hours = 1.0 if freq == "h" else 0.25
    converted = convert_units(pv.to_numpy() * hours, units, inverter_efficiency=0.96, hours_per_step=hours)
    unit_ac = np.array([inverter["ac"] for inverter in converted.inverters])
    total = unit_ac.sum(axis=0)
    share = np.where(total > 0, unit_ac[list(flags)].sum(axis=0) / np.where(total > 0, total, 1.0), 0.0)
    return converted.ac * share / hours


# --- the dispatch -------------------------------------------------------------


@pytest.mark.parametrize("rich", [False, True], ids=["plain", "curve-derate-cable-night"])
@pytest.mark.parametrize("freq", ["h", "15min"])
@pytest.mark.parametrize("flags", [(True, False), (False, True)], ids=["first-charges", "second-charges"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_pv_charges_the_battery_up_to_the_charging_inverters_ac(backend, flags, freq, rich):
    # An empty pack and a battery inverter too large to bind: each step charges the
    # surplus, or the charging inverters' AC where that is smaller.
    big = {"nominal_energy_wh": 1e7, "battery_inverter_ac_capacity_w": None, "battery_inverter_efficiency": 1.0}
    every = _run(_ac(**big), backend, freq, rich, initial_energy_wh=0.0)
    capped = _run(_ac(**big, pv_inverters_charge=flags), backend, freq, rich, initial_energy_wh=0.0)
    limit = eligible_ac(flags, freq, rich)
    np.testing.assert_allclose(
        capped["PV_AC_To_Battery"], np.minimum(every["PV_AC_To_Battery"], limit), rtol=1e-12, atol=1e-9
    )
    assert (capped["PV_AC_To_Battery"] < every["PV_AC_To_Battery"] - 1e-6).any()
    assert (capped["PV_AC_To_Battery"] > 0).any()
    # The PV side is the PV-only system's, and what does not charge is exported.
    for column in PV_SIDE:
        np.testing.assert_array_equal(capped[column], every[column], err_msg=column)
    np.testing.assert_allclose(
        capped["PV_AC_To_Battery"] + capped["PV_AC_Export"],
        every["PV_AC_To_Battery"] + every["PV_AC_Export"],
        rtol=1e-12,
        atol=1e-9,
    )
    assert_energy_conservation(capped, _ac(**big, pv_inverters_charge=flags))


# --- App ----------------------------------------------------------------------


def mixed(**extra):
    cfg = deepcopy({**TWO_INVERTERS, **APP_AC, **extra})
    cfg["inverters"][1]["charges_battery"] = False
    return cfg


def test_an_app_run_charges_only_from_the_charging_inverter(trina, _patch_weather):
    every, _ = timeseries({**TWO_INVERTERS, **APP_AC})
    frame, result = timeseries(mixed())
    for column in PV_SIDE:
        np.testing.assert_array_equal(frame[column].to_numpy(), every[column].to_numpy(), err_msg=column)
    assert 0.0 < frame["PV_AC_To_Battery"].sum() < every["PV_AC_To_Battery"].sum()
    assert result["provenance"]["resolved_config"]["inverters"][1]["charges_battery"] is False


@pytest.mark.parametrize("bad", [0, 1, "false", None])
def test_the_key_must_be_true_or_false(trina, bad):
    cfg = mixed()
    cfg["inverters"][1]["charges_battery"] = bad
    with pytest.raises((TypeError, ValueError), match="charges_battery"):
        resolve_app_config(cfg)


@pytest.mark.parametrize(
    "extra,message",
    [
        ({"battery_coupling": "dc"}, "AC-coupled battery"),
        ({"electrical_fidelity": "aggregate"}, "electrical_fidelity = 'string'"),
        ({"tariff": TOU, "smart_charging": PLANNER}, "plans with"),
    ],
    ids=["dc-coupled", "aggregate", "planner"],
)
def test_unsupported_setups_are_refused(trina, extra, message):
    with pytest.raises(ValueError, match=message):
        resolve_app_config(mixed(**extra))


def no_charging_inverter(**extra):
    cfg = mixed(**extra)
    cfg["inverters"][0]["charges_battery"] = False
    return cfg


@pytest.mark.parametrize(
    "smart_charging",
    [
        None,
        {"mode": "disabled"},
        {"mode": "discharge_only", "discharge_periods": ["peak"]},
        {**FIXED, "target_usable_fraction": 0.0},
        {**FIXED, "target_usable_fraction": (0.0,) * 12},
    ],
    ids=["greedy", "disabled", "discharge-only", "zero-target", "zero-monthly-targets"],
)
def test_a_battery_with_no_charging_inverter_needs_grid_charging(trina, smart_charging):
    extra = {} if smart_charging is None else {"tariff": TOU, "smart_charging": smart_charging}
    with pytest.raises(ValueError, match="No connected inverter has charges_battery = true"):
        resolve_app_config(no_charging_inverter(**extra))


def test_a_tariff_change_cannot_leave_the_battery_without_a_source(trina):
    change = [{"from_year": 2, "tariff": TOU, "smart_charging": {"mode": "disabled"}}]
    with pytest.raises(ValueError, match="tariff_change 1.*No connected inverter has charges_battery = true"):
        resolve_app_config(
            no_charging_inverter(tariff=TOU, smart_charging=FIXED, projection_years=3, tariff_change=change)
        )


def test_a_battery_with_no_charging_inverter_runs_on_grid_charge_and_a_baseline_runs(trina, _patch_weather):
    frame, _ = timeseries(no_charging_inverter(tariff=TOU, smart_charging=FIXED))
    assert frame["PV_AC_To_Battery"].sum() == 0.0
    assert frame["Grid_AC_To_Battery"].sum() > 0.0
    resolve_app_config(no_charging_inverter(battery_kwh=0.0))


def test_an_inverter_with_no_strings_does_not_count_as_charging(trina):
    cfg = no_charging_inverter()
    cfg["inverters"].append({**cfg["inverters"][0], "charges_battery": True})
    with pytest.raises(ValueError, match="No connected inverter"):
        resolve_app_config(cfg)


# --- review follow-ups ----------------------------------------------------------


def one_step(pv_w, shares, flags, backend, *, target=0.9, energy_wh=1000.0, limit=math.inf):
    """One hourly step, no load, a grid target and a pack with room, beside two inverter units."""
    from breos.battery import simulate_energy_balance
    from breos.dispatch_instructions import DispatchInstructions
    from breos.inverter import InverterConversion, InverterUnits

    index = pd.date_range("2025-06-01 12:00", periods=1, freq="h", tz="UTC")
    units = InverterUnits(
        ac_capacity_w=(3000.0, 3000.0),
        efficiency=(0.96, 0.96),
        conversions=(InverterConversion(), InverterConversion()),
        shares=pd.DataFrame({0: [shares[0]], 1: [shares[1]]}, index=index),
        ac_derate=pd.DataFrame(1.0, index=index, columns=[0, 1]),
        curve_rows=pd.DataFrame(0.0, index=index, columns=[0, 1]),
    )
    battery = _ac(nominal_energy_wh=8000.0, pv_inverters_charge=flags, site_export_limit_w=limit)
    instructions = DispatchInstructions(
        discharge_allowed=np.full(1, False),
        reserve_fraction=np.full(1, 0.0),
        grid_target_fraction=np.full(1, target),
        grid_charge_efficiency=None,
        grid_import_limit_w=math.inf,
    )
    frame = simulate_energy_balance(
        pv_dc=pd.Series(pv_w, index=index),
        houseload=pd.DataFrame({"Load": 0.0}, index=index),
        battery_config=battery,
        freq="h",
        temperature_series=pd.Series(25.0, index=index),
        inverter_units=units,
        initial_energy_wh=energy_wh,
        dispatch_instructions=instructions,
        execution_backend=backend,
    )[0]
    assert_energy_conservation(frame, battery)
    return frame.iloc[0]


@pytest.mark.parametrize("pv_w", [1042.0, 1000.3 / 0.96, 777.7])
@pytest.mark.parametrize("backend", BACKENDS)
def test_pv_all_from_the_charging_inverter_does_not_round_into_an_export(backend, pv_w):
    # Every watt is the charging inverter's, so the step is the all-true step:
    # a rounded-down cap would leave a tiny export that blocks grid charging.
    every = one_step(pv_w, (1.0, 0.0), (True, True), backend)
    mixed_step = one_step(pv_w, (1.0, 0.0), (True, False), backend)
    assert every["Grid_AC_To_Battery"] > 0.0
    for column in ("PV_AC_To_Battery", "PV_AC_Export", "Grid_AC_To_Battery", "Battery_Energy_End"):
        assert mixed_step[column] == every[column], column


@pytest.mark.parametrize("backend", BACKENDS)
def test_export_from_the_other_inverter_blocks_grid_charging_and_its_absence_allows_it(backend):
    exporting = one_step(2000.0, (0.0, 1.0), (True, False), backend)
    assert exporting["PV_AC_Export"] > 0.0 and exporting["PV_AC_To_Battery"] == 0.0
    assert exporting["Grid_AC_To_Battery"] == 0.0
    dark = one_step(0.0, (0.0, 1.0), (True, False), backend)
    assert dark["PV_AC_Export"] == 0.0 and dark["Grid_AC_To_Battery"] > 0.0
    # PV that a zero export limit curtails whole is not exported (#627).
    withheld = one_step(2000.0, (0.0, 1.0), (True, False), backend, limit=0.0)
    assert withheld["PV_AC_Export"] == 0.0 and withheld["Site_PV_DC_Curtailed"] > 0.0
    assert withheld["Grid_AC_To_Battery"] == dark["Grid_AC_To_Battery"]
    partly = one_step(2000.0, (0.0, 1.0), (True, False), backend, limit=100.0)
    assert partly["PV_AC_Export"] == pytest.approx(100.0) and partly["Grid_AC_To_Battery"] == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_site_without_load_or_export_curtails_all_pv_that_the_battery_cannot_take(backend):
    step = one_step(4000.0, (0.5, 0.5), (True, False), backend, limit=0.0)
    assert step["PV_AC_To_Battery"] > 0.0 and step["PV_AC_Export"] == 0.0
    assert step["Site_PV_DC_Curtailed"] == pytest.approx(2000.0)


@needs_numba
@pytest.mark.parametrize("limit", [math.inf, 300.0], ids=["no-limit", "export-limit"])
@pytest.mark.parametrize("rich", [False, True], ids=["plain", "curve-derate-cable-night"])
@pytest.mark.parametrize("freq", ["h", "15min"])
@pytest.mark.parametrize("flags", [(True, False), (False, True)], ids=["first-charges", "second-charges"])
def test_both_backends_agree_bit_for_bit(flags, freq, rich, limit):
    battery = _ac(pv_inverters_charge=flags, site_export_limit_w=limit)
    python = _run(battery, "python", freq, rich, initial_energy_wh=0.0)
    numba = _run(battery, "numba", freq, rich, initial_energy_wh=0.0)
    assert_frames_bit_equal(python, numba, f"{flags} {freq} {rich}")
    assert_origin_reconciliation(python, 1.0 if freq == "h" else 0.25)


def test_a_vehicle_charges_from_pv_the_battery_may_not_take(trina, _patch_weather):
    vehicle = {"vehicle": deepcopy(VEHICLE), "start_date": "2025-01-01", "tariff": TOU, "smart_charging": FIXED}
    frame, _ = timeseries(no_charging_inverter(**vehicle))
    assert frame["PV_AC_To_Battery"].sum() == 0.0
    assert frame["PV_AC_To_Vehicle"].sum() > 0.0 and frame["Grid_AC_To_Battery"].sum() > 0.0
    assert_origin_reconciliation(frame, 1.0)


# --- under a site export limit ------------------------------------------------


def charging_dc(flags, freq="h", rich=False):
    """The DC into the charging inverters after clipping, W."""
    pv, _, _, units = _inputs(3, freq, rich)
    hours = 1.0 if freq == "h" else 0.25
    converted = convert_units(pv.to_numpy() * hours, units, inverter_efficiency=0.96, hours_per_step=hours)
    members = [unit for unit, charges in zip(converted.inverters, flags, strict=True) if charges]
    return sum(unit["dc"] - unit["clipping"] for unit in members) / hours


@pytest.mark.parametrize("rich", [False, True], ids=["plain", "curve-derate-cable-night"])
@pytest.mark.parametrize("freq", ["h", "15min"])
@pytest.mark.parametrize("flags", [(True, False), (False, True)], ids=["first-charges", "second-charges"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_an_export_limit_cuts_each_group_in_proportion_to_its_ac_that_does_not_charge(backend, flags, freq, rich):
    free = _run(_ac(pv_inverters_charge=flags), backend, freq, rich, initial_energy_wh=0.0)
    battery = _ac(pv_inverters_charge=flags, site_export_limit_w=300.0)
    limited = _run(battery, backend, freq, rich, initial_energy_wh=0.0)
    # The limit takes only PV export: the battery charges as without it.
    np.testing.assert_array_equal(limited["PV_AC_To_Battery"], free["PV_AC_To_Battery"])
    pv_dc = free["PV_DC_To_Inverter"].to_numpy()
    pv_ac = pv_dc - free["PV_Direct_Inverter_Loss"].to_numpy()
    cut_ac = pv_ac - (limited["PV_DC_To_Inverter"] - limited["PV_Direct_Inverter_Loss"]).to_numpy()
    np.testing.assert_allclose(cut_ac, np.maximum(0.0, free["PV_AC_Export"] - 300.0), rtol=1e-12, atol=1e-9)

    # Rule 3: each group gives up the same share of its AC that did not charge.
    to_battery = free["PV_AC_To_Battery"].to_numpy()
    charge_ac = np.minimum(pv_ac, eligible_ac(flags, freq, rich))
    charge_dc = np.minimum(pv_dc, charging_dc(flags, freq, rich))
    free_charge, other = np.maximum(0.0, charge_ac - to_battery), pv_ac - charge_ac
    cut_charge = np.divide(cut_ac * free_charge, free_charge + other, out=np.zeros_like(cut_ac), where=cut_ac > 0)
    share_charge = np.divide(cut_charge, charge_ac, out=np.zeros_like(cut_ac), where=charge_ac > 0)
    share_other = np.divide(cut_ac - cut_charge, other, out=np.zeros_like(cut_ac), where=other > 0)
    uniform = np.divide(pv_dc * cut_ac, pv_ac, out=np.zeros_like(cut_ac), where=pv_ac > 0)
    split = (cut_ac > 0) & (to_battery > 0)
    expected = np.where(split, charge_dc * share_charge + (pv_dc - charge_dc) * share_other, uniform)
    assert split.any()
    np.testing.assert_allclose(limited["Site_PV_DC_Curtailed"], expected, rtol=1e-9, atol=1e-9)
    # The charging inverters keep the AC that charged the battery, and the
    # unequal efficiencies make this split differ from one share for all.
    assert ((1.0 - share_charge) * charge_ac >= to_battery - 1e-9)[split].all()
    assert (np.abs(expected - uniform) > 1e-6)[split].any()
    assert_energy_conservation(limited, battery)


@pytest.mark.parametrize("feeder", [False, True])
def test_the_inverter_report_reconciles_under_an_export_limit(trina, _patch_weather, feeder):
    cable = {"length_m": 25, "cross_section_mm2": 4, "phases": 1, "voltage_v": 230}
    cfg = mixed(projection_years=1, export={"site_export_limit_kva": 0})
    if feeder:
        cfg["ac_cable"] = cable
    frame, result = timeseries(cfg)
    block = result["pv_loss_waterfall"]["inverter"]
    rows = block["inverters"]
    shared = block["ac_cable"]["loss_kwh"] if feeder else 0
    assert result["site_pv_dc_curtailed_kwh"] > 0 and frame["PV_AC_To_Battery"].sum() > 0
    assert sum(row["site_curtailment_kwh"] for row in rows) == pytest.approx(
        result["site_pv_dc_curtailed_kwh"], abs=0.02
    )
    assert sum(row["conversion_loss_kwh"] for row in rows) + shared == pytest.approx(
        block["direct_pv_conversion_loss_kwh"], abs=0.02
    )
    delivered = (frame["PV_DC_To_Inverter"] - frame["PV_Direct_Inverter_Loss"]).sum() / 1000.0
    assert sum(row["ac_output_kwh"] for row in rows) - shared == pytest.approx(delivered, abs=0.02)
    for row in rows:
        assert row["dc_input_kwh"] == pytest.approx(
            row["clipping_kwh"] + row["site_curtailment_kwh"] + row["conversion_loss_kwh"] + row["ac_output_kwh"],
            abs=0.03,
        )
    # The hybrid gives the battery its AC; the old inverter is marked.
    assert rows[0]["ac_output_kwh"] >= frame["PV_AC_To_Battery"].sum() / 1000.0
    assert "charges_battery" not in rows[0] and rows[1]["charges_battery"] is False


def test_a_vehicle_and_an_export_limit_run_over_degrading_years(trina, _patch_weather):
    vehicle = {"vehicle": deepcopy(VEHICLE), "start_date": "2025-01-01"}
    cfg = mixed(**vehicle, projection_years=2, pv_degradation_rate=0.02, export={"site_export_limit_kva": 0})
    frame, result = timeseries(cfg)
    assert frame["PV_AC_To_Vehicle"].sum() > 0.0 and frame["PV_AC_To_Battery"].sum() > 0.0
    assert result["site_pv_dc_curtailed_kwh"] > 0.0 and frame["PV_AC_Export"].max() <= 1e-9
    assert_origin_reconciliation(frame, 1.0)

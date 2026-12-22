"""An inverter whose PV does not charge the AC-coupled battery: ``inverters[i].charges_battery`` (ADR 0004 C15)."""

import math
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from breos import App
from breos.app_config import resolve_app_config
from breos.battery import BatteryConfig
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


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_inverter_charging_moves_no_number(backend):
    pd.testing.assert_frame_equal(
        _run(_ac(pv_inverters_charge=(True, True)), backend), _run(_ac(), backend), check_exact=True
    )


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


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_battery_limits_still_bind_below_the_charging_inverters_ac(backend):
    battery = _ac(battery_inverter_ac_capacity_w=400.0, pv_inverters_charge=(True, False))
    frame = _run(battery, backend)
    assert frame["PV_AC_To_Battery"].max() <= 400.0 + 1e-9
    assert (frame["PV_AC_To_Battery"] <= eligible_ac((True, False)) + 1e-9).all()
    assert frame["PV_AC_To_Battery"].max() == pytest.approx(400.0)
    assert_energy_conservation(frame, battery)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_inverter_with_no_pv_charges_nothing_and_one_with_all_of_it_charges_as_all(backend):
    pv, load, temperature, units = _inputs()
    shares = pd.DataFrame({0: 1.0, 1: 0.0}, index=units.shares.index)
    first_only = units.__class__(
        ac_capacity_w=units.ac_capacity_w,
        efficiency=units.efficiency,
        conversions=units.conversions,
        shares=shares,
        ac_derate=units.ac_derate,
        curve_rows=units.curve_rows,
        feeder_cable_k_per_w=units.feeder_cable_k_per_w,
    )
    from breos.battery import simulate_energy_balance

    def run(flags):
        return simulate_energy_balance(
            pv_dc=pv,
            houseload=load,
            battery_config=_ac(pv_inverters_charge=flags),
            freq="h",
            temperature_series=temperature,
            inverter_units=first_only,
            execution_backend=backend,
        )[0]

    assert run((False, True))["PV_AC_To_Battery"].sum() == 0.0
    pd.testing.assert_frame_equal(run((True, False)), run((True, True)), check_exact=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_inverter_that_does_not_charge_leaves_only_grid_charging(backend):
    pv, load, temperature, _ = _inputs()
    from breos.battery import simulate_energy_balance

    frame = simulate_energy_balance(
        pv_dc=pv,
        houseload=load,
        battery_config=BatteryConfig(
            nominal_energy_wh=8000.0,
            coupling="ac",
            battery_inverter_ac_capacity_w=2500.0,
            battery_inverter_efficiency=0.95,
            pv_inverters_charge=(False,),
        ),
        freq="h",
        temperature_series=temperature,
        execution_backend=backend,
    )[0]
    assert frame["PV_AC_To_Battery"].sum() == 0.0
    assert frame["PV_AC_Export"].sum() > 0.0


def test_the_battery_config_refuses_a_flag_with_a_dc_battery_or_a_non_boolean():
    with pytest.raises(ValueError, match="needs coupling = 'ac'"):
        BatteryConfig(nominal_energy_wh=8000.0, pv_inverters_charge=(True, False))
    with pytest.raises(ValueError, match="booleans"):
        _ac(pv_inverters_charge=(1, 0))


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


def test_grid_charging_stays_blocked_while_any_pv_is_exported(trina, _patch_weather):
    frame, _ = timeseries(mixed(tariff=TOU, smart_charging=FIXED))
    assert frame["Grid_AC_To_Battery"].sum() > 0.0
    exporting = frame["PV_AC_Export"] > 0.0
    assert exporting.any() and (frame.loc[exporting, "Grid_AC_To_Battery"] == 0.0).all()


def test_revaluation_refuses_a_change_of_the_key(trina, _patch_weather):
    app = App({**TWO_INVERTERS, **APP_AC})
    app.simulate()
    with pytest.raises(ValueError, match="inverters"):
        app.revalue({"inverters": mixed()["inverters"]})


@pytest.mark.parametrize("bad", [0, 1, "false", None])
def test_the_key_must_be_true_or_false(trina, bad):
    cfg = mixed()
    cfg["inverters"][1]["charges_battery"] = bad
    with pytest.raises((TypeError, ValueError), match="charges_battery"):
        resolve_app_config(cfg)


def test_an_array_does_not_take_the_key(trina):
    cfg = deepcopy({**TWO_INVERTERS, **APP_AC})
    cfg["pv_arrays"][1]["charges_battery"] = False
    with pytest.raises(ValueError, match=r"pv_arrays\[1\]\.charges_battery.*on the inverter"):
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
    ],
    ids=["greedy", "disabled", "discharge-only", "zero-target"],
)
def test_a_battery_with_no_charging_inverter_needs_grid_charging(trina, smart_charging):
    extra = {} if smart_charging is None else {"tariff": TOU, "smart_charging": smart_charging}
    with pytest.raises(ValueError, match="No connected inverter has charges_battery = true"):
        resolve_app_config(no_charging_inverter(**extra))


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


def test_the_battery_config_refuses_mixed_flags_without_units():
    pv, load, temperature, _ = _inputs()
    from breos.battery import simulate_energy_balance

    with pytest.raises(ValueError, match="needs inverter_units"):
        simulate_energy_balance(
            pv_dc=pv,
            houseload=load,
            battery_config=_ac(pv_inverters_charge=(True, False)),
            freq="h",
            temperature_series=temperature,
        )


def test_a_vehicle_charges_from_pv_the_battery_may_not_take(trina, _patch_weather):
    vehicle = {"vehicle": deepcopy(VEHICLE), "start_date": "2025-01-01", "tariff": TOU, "smart_charging": FIXED}
    frame, _ = timeseries(no_charging_inverter(**vehicle))
    assert frame["PV_AC_To_Battery"].sum() == 0.0
    assert frame["PV_AC_To_Vehicle"].sum() > 0.0 and frame["Grid_AC_To_Battery"].sum() > 0.0
    assert_origin_reconciliation(frame, 1.0)


@pytest.mark.parametrize("extra", [{}, {"export": {"site_export_limit_kva": 0}}], ids=["no-limit", "export-limit"])
def test_a_community_participant_with_an_old_inverter_runs_as_alone(trina, offline_deps, extra):  # noqa: F811
    from breos.community.config import parse_community_config
    from breos.community.runner import run_community
    from tests.test_community_runner import assert_same_projection

    participant = {"id": "home", "annual_consumption_kwh": 3500, **mixed(**extra)}
    participant.pop("location")
    raw = {
        "community": {
            "location": "porto",
            "start_date": "2026-01-01",
            "resolution": "15min",
            "projection_years": 2,
            "allocation": "proportional",
            "shared_energy_price": 0,
            "shared_network_charge": 0,
            "surplus_price": 0,
        },
        "participants": [participant],
    }
    parsed = parse_community_config(raw)
    community = run_community(parsed, deps=offline_deps, retain_site_frames=True)
    app = App({**parsed.community.shared.app_payload(), **{k: v for k, v in participant.items() if k != "id"}})
    app.simulate()
    assert_same_projection(community.sites["home"].projection, app._artifacts.projection)
    assert app.timeseries()["PV_AC_To_Battery"].sum() > 0.0


# --- under a site export limit ------------------------------------------------


def charging_dc(flags, freq="h", rich=False):
    """The DC into the charging inverters after clipping, W."""
    pv, _, _, units = _inputs(3, freq, rich)
    hours = 1.0 if freq == "h" else 0.25
    converted = convert_units(pv.to_numpy() * hours, units, inverter_efficiency=0.96, hours_per_step=hours)
    members = [unit for unit, charges in zip(converted.inverters, flags, strict=True) if charges]
    return sum(unit["dc"] - unit["clipping"] for unit in members) / hours


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_inverter_charging_under_an_export_limit_moves_no_number(backend):
    pd.testing.assert_frame_equal(
        _run(_ac(pv_inverters_charge=(True, True), site_export_limit_w=300.0), backend),
        _run(_ac(site_export_limit_w=300.0), backend),
        check_exact=True,
    )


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


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_battery_that_takes_no_pv_keeps_the_one_share_cut(backend):
    # A full pack that may not discharge: no PV charges it, so the cut is the
    # PV-only one, whatever the flags (ADR 0004 P3).
    from breos.dispatch_instructions import DispatchInstructions

    steps = 72
    held = DispatchInstructions(
        discharge_allowed=np.full(steps, False),
        reserve_fraction=np.zeros(steps),
        grid_target_fraction=np.full(steps, np.nan),
        grid_charge_efficiency=None,
        grid_import_limit_w=math.inf,
    )

    def run(flags):
        battery = _ac(pv_inverters_charge=flags, site_export_limit_w=300.0, standby_loss_wh=0.0)
        full = battery.nominal_energy_wh * battery.max_soc
        return _run(battery, backend, initial_energy_wh=full, dispatch_instructions=held)

    every, mixed_run = run((True, True)), run((True, False))
    assert every["Site_PV_DC_Curtailed"].sum() > 0.0 and every["PV_AC_To_Battery"].sum() == 0.0
    pd.testing.assert_frame_equal(mixed_run, every, check_exact=True)


@pytest.mark.parametrize(
    "cut_ac,pv_ac,to_battery,charge_ac,expected",
    [
        (2.0, 6.0, 1.0, 3.0, (0.8 / 3.0, 1.2 / 3.0)),
        (2.0, 5.0, 3.0, 5.0, (0.4, 0.0)),  # every watt from the charging inverters
        (2.0, 5.0, 3.0, 3.0, (0.0, 1.0)),  # the battery took all of their AC
        (0.0, 5.0, 3.0, 4.0, (0.0, 0.0)),
        (2.0, 5.0, 3.0, 5.0 - 4e-15, (0.4, 1.0)),  # femtowatts from the others take the same rate
    ],
    ids=["split", "no-other-ac", "no-free-charging-ac", "no-cut", "femtowatt-other-ac"],
)
def test_the_cut_shares_stay_within_each_groups_ac(cut_ac, pv_ac, to_battery, charge_ac, expected):
    from breos._dispatch import _site_cut_shares

    shares = _site_cut_shares(cut_ac, pv_ac, to_battery, charge_ac)
    assert shares == pytest.approx(expected, rel=2e-15, abs=0.0)
    assert shares[0] * charge_ac + shares[1] * (pv_ac - charge_ac) == pytest.approx(cut_ac, rel=1e-14)


def _near_start_pv():
    """24 DC steps a few ULPs either side of a 10 kW inverter's start at a 50 % share."""
    start = min(np.roots([-0.0162, 0.9858, -0.0059])) * 20000.0 / 0.96
    return start + np.arange(-4, 20) * np.spacing(start)


@pytest.mark.parametrize(
    "pv,capacities,efficiencies,shares,battery_ac_w,limit_w",
    [
        (np.arange(20.0, 44.0), (1500.0, 10000.0), (0.97, 0.96), (0.5, 0.5), 1.0, 0.0),
        (_near_start_pv(), (9990.0, 10000.0), (0.96, 0.96), (0.5, 0.5), 0.01, 0.0),
        (_near_start_pv(), (1500.0, 10000.0), (0.96, 0.96), (0.5, 0.5), 2.0, 10.0),
        (_near_start_pv(), (10000.0, 1500.0), (0.96, 0.96), (0.5, 0.5), 2.0, 0.0),
        (_near_start_pv(), (9990.0, 10000.0), (0.96, 0.96), (0.5, 0.5), 0.1, 0.0),
        (np.linspace(200000.0, 220000.0, 24), (300000.0, 10000.0), (0.96, 0.96), (0.9997, 0.0003), 0.01, 0.0),
    ],
    ids=[
        "other-below-start",
        "other-just-above-start",
        "other-just-above-start-partial-cut",
        "charging-just-above-start",
        "other-a-few-ulps-above-start",
        "300-kw-beside-one-at-its-start",
    ],
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_an_inverter_near_its_start_takes_no_cut_of_its_dc_as_rounding(
    backend, pv, capacities, efficiencies, shares, battery_ac_w, limit_w
):
    # Low light on one inverter: it delivers no AC, or a few femtowatts, so
    # nearly all its DC is loss. A rounding difference in its AC must not
    # decide its cut: the dispatch and the inverter report must agree, and
    # energy must balance at any size of plant.
    from breos.battery import simulate_energy_balance
    from breos.inverter import InverterConversion, InverterUnits
    from breos.runners.app import _site_cut_by_group

    index = pd.date_range("2025-06-01", periods=24, freq="h", tz="UTC")
    units = InverterUnits(
        ac_capacity_w=capacities,
        efficiency=efficiencies,
        conversions=(InverterConversion(), InverterConversion()),
        shares=pd.DataFrame({0: shares[0], 1: shares[1]}, index=index),
        ac_derate=pd.DataFrame(1.0, index=index, columns=[0, 1]),
        curve_rows=pd.DataFrame(0.0, index=index, columns=[0, 1]),
    )
    battery = BatteryConfig(
        nominal_energy_wh=10000.0,
        coupling="ac",
        battery_inverter_ac_capacity_w=battery_ac_w,
        battery_inverter_efficiency=1.0,
        pv_inverters_charge=(True, False),
        site_export_limit_w=limit_w,
    )
    frame = simulate_energy_balance(
        pv_dc=pd.Series(pv, index=index),
        houseload=pd.DataFrame({"Load": 0.0}, index=index),
        battery_config=battery,
        freq="h",
        temperature_series=pd.Series(25.0, index=index),
        inverter_units=units,
        initial_energy_wh=0.0,
        execution_backend=backend,
    )[0]
    assert_energy_conservation(frame, battery)
    converted = convert_units(pv, units, execution_backend="python")
    charging = frame["PV_AC_To_Battery"].to_numpy() > 0.0
    near_start = (converted.inverters[0]["ac"] < 1e-12) | (converted.inverters[1]["ac"] < 1e-12)
    assert (charging & near_start).sum() >= 4
    cut = frame["Site_PV_DC_Curtailed"].to_numpy()
    before = frame["PV_DC_To_Inverter"].to_numpy() + cut
    charge_dc = converted.group((True, False))[1]
    share_charge, share_other = _site_cut_by_group(frame, converted, (True, False), cut / before, 1.0)
    np.testing.assert_allclose(
        cut, share_charge * charge_dc + share_other * (before - charge_dc), rtol=1e-12, atol=1e-12
    )
    # An inverter that delivers nothing gives up none of its DC, and the cut
    # never reaches the charging inverters' AC that charged the battery.
    dead = converted.inverters[1]["ac"] == 0.0
    assert (share_other[dead & charging] == 0.0).all()
    assert (cut[dead] <= charge_dc[dead] * (1 + 1e-15)).all()
    charge_ac = converted.group((True, False))[0]
    to_battery = frame["PV_AC_To_Battery"].to_numpy()
    kept = (1.0 - share_charge) * charge_ac
    assert (kept >= to_battery - 4 * np.spacing(charge_ac))[charging].all()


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

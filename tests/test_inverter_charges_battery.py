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
        ({"export": {"site_export_limit_kva": 2.0}}, "site export limit"),
    ],
    ids=["dc-coupled", "aggregate", "planner", "export-limit"],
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


def one_step(pv_w, shares, flags, backend, *, target=0.9, energy_wh=1000.0):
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
    battery = _ac(nominal_energy_wh=8000.0, pv_inverters_charge=flags)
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


@needs_numba
@pytest.mark.parametrize("rich", [False, True], ids=["plain", "curve-derate-cable-night"])
@pytest.mark.parametrize("freq", ["h", "15min"])
@pytest.mark.parametrize("flags", [(True, False), (False, True)], ids=["first-charges", "second-charges"])
def test_both_backends_agree_bit_for_bit(flags, freq, rich):
    battery = _ac(pv_inverters_charge=flags)
    python = _run(battery, "python", freq, rich, initial_energy_wh=0.0)
    numba = _run(battery, "numba", freq, rich, initial_energy_wh=0.0)
    assert_frames_bit_equal(python, numba, f"{flags} {freq} {rich}")
    assert_origin_reconciliation(python, 1.0 if freq == "h" else 0.25)


def test_the_battery_config_refuses_a_flag_with_an_export_limit_or_mixed_flags_without_units():
    with pytest.raises(ValueError, match="site export limit"):
        _ac(pv_inverters_charge=(True, False), site_export_limit_w=2000.0)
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


def test_a_community_participant_with_an_old_inverter_runs_as_alone(trina, offline_deps):  # noqa: F811
    from breos.community.config import parse_community_config
    from breos.community.runner import run_community
    from tests.test_community_runner import assert_same_projection

    participant = {"id": "home", "annual_consumption_kwh": 3500, **mixed()}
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

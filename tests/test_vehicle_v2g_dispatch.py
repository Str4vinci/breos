"""ADR 0010 G2: the vehicle's export step, reference cases VG1–VG6 and invariants GQ2–GQ7."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from breos._dispatch import _vehicle_charge_ahead, _vehicle_charge_steps_ahead
from breos.battery import BatteryConfig, _simulate_core
from breos.dispatch_instructions import DispatchInstructions
from breos.tariffs import TariffPrices, TariffSchedule, resolve_tariff
from breos.vehicle import VehicleCarry, VehicleConfig, VehicleSchedule
from tests.backend_parity import BACKENDS, assert_frames_bit_equal
from tests.energy_conservation import assert_energy_conservation, assert_vehicle_conservation
from tests.test_vehicle_dispatch import stationary

pytestmark = pytest.mark.usefixtures("vehicle_full_health")

PERIODS = ("peak", "off_peak", "standard")
# The vehicle of ADR 0010's reference cases: T = 32 000, F_h = 12 000, F_g = 20 000.
TARGET = 32000.0
S_MAX = 6678.5
REL = 1e-9


def vehicle(mode="v2g", **overrides):
    settings = dict(
        mode=mode,
        battery_kwh=40.0,
        departure_soc=0.8,
        min_soc=0.1,
        max_soc=1.0,
        v2h_min_soc=0.3,
        charger_ac_rating_kw=7.4,
        charger_efficiency=0.95,
        charge_efficiency=0.95,
        discharge_efficiency=0.95,
        battery_cost_per_kwh=120.0,
        charger_cost=2500.0,
        enable_replacement=False,
        charge_periods=("off_peak",),
        discharge_periods=("peak",),
        schedule={key: {"arrive": "18:00", "depart": "08:00", "trip_kwh": 9.0} for key in ("weekday", "weekend")},
    )
    if mode == "v2g":
        settings.update(v2g_min_soc=0.5, export_periods=("peak",), v2g_cost=0.0)
    return VehicleConfig(**(settings | overrides))


def run(
    labels,
    load,
    energy=None,
    mode="v2g",
    backend="python",
    *,
    pv=None,
    plugged=None,
    countdown=None,
    freq="h",
    **kwargs,
):
    n = len(labels)
    hours = 1.0 if freq == "h" else 0.25
    index = pd.date_range("2025-06-01", periods=n, freq=freq, tz="UTC")
    tariff = resolve_tariff(
        index,
        list(labels),
        TariffSchedule("test", "1", "UTC", "daily", PERIODS),
        TariffPrices("EUR", {"peak": 0.3, "off_peak": 0.12, "standard": 0.2}, {"all": 0.0}),
        timezone="UTC",
    )
    cfg = kwargs.pop("vehicle_config", None) or vehicle(mode)
    battery = kwargs.pop("battery_config", BatteryConfig(nominal_energy_wh=0.0))
    plugged = np.ones(n, dtype=bool) if plugged is None else np.asarray(plugged, dtype=bool)
    countdown = np.arange(n, 0, -1) if countdown is None else np.asarray(countdown)
    zeros = np.zeros(n)
    carry = kwargs.pop("vehicle_carry", None)
    core = _simulate_core(
        pv_dc=pd.Series(zeros if pv is None else pv, index=index, dtype=float),
        houseload=pd.DataFrame({"Load": load}, index=index, dtype=float),
        temperature_series=pd.Series(25.0, index=index),
        freq=freq,
        battery_config=battery,
        vehicle_config=cfg,
        vehicle_schedule=VehicleSchedule(index, hours, plugged, countdown, zeros, zeros, zeros),
        vehicle_tariff=tariff,
        initial_vehicle_energy_wh=None if carry is not None else energy,
        vehicle_carry=carry,
        execution_backend=backend,
        **kwargs,
    )
    frame = core.buffers.to_frame(core.rng)
    assert_energy_conservation(frame, battery)
    assert_vehicle_conservation(frame, cfg, hours, initial_energy_wh=energy, initial_carry=carry)
    return frame


def assert_close(frame, expected):
    for column, values in expected.items():
        np.testing.assert_allclose(frame[column], values, rtol=REL, atol=1e-9, err_msg=column)


VG1_LABELS = ("peak", "peak", "off_peak", "off_peak", "standard")


def test_charge_steps_ahead_counts_charge_period_steps_before_the_departure():
    charge = np.array([False, False, True, True, False])
    np.testing.assert_array_equal(_vehicle_charge_steps_ahead(np.arange(5, 0, -1), charge), [2, 2, 1, 0, 0])
    # No charge periods configured: export only above the target (decision 3).
    np.testing.assert_array_equal(_vehicle_charge_steps_ahead(np.arange(5, 0, -1), None), [0] * 5)
    # No departure, and a departure past the arrays: only the steps the run holds count.
    np.testing.assert_array_equal(_vehicle_charge_steps_ahead(np.array([0, 9, 9, 9, 9]), charge), [0, 2, 1, 0, 0])
    # Where c > 0 a charge-period step is ahead, as A17's mask says.
    steps = _vehicle_charge_steps_ahead(np.arange(5, 0, -1), charge)
    assert ((steps > 0) <= _vehicle_charge_ahead(np.arange(5, 0, -1), charge)).all()


# Full-precision values of ADR 0010's reference cases, from the helper scripts
# beside the record (vg_reference_cases.py, vg5_vg6_cases.py).
VG1_V2G = {
    "Vehicle_AC_To_Load": [1000.0, 1000.0, 0.0, 0.0, 0.0],
    "Vehicle_AC_Export": [6400.0, 610.9620963964869, 0.0, 0.0, 0.0],
    "Vehicle_Discharge_DC": [8199.445983379504, 1800.5540166204955, 0.0, 0.0, 0.0],
    "Grid_AC_To_Vehicle": [0.0, 0.0, 7400.0, 5885.422166980309, 0.0],
    "Vehicle_Energy": [21800.554016620496, 20000.0, 26678.5, 32000.0, 32000.0],
}


@pytest.mark.parametrize("backend", BACKENDS)
def test_vg1_export_within_the_bound_bought_back_in_the_charge_period(backend):
    v2g = run(VG1_LABELS, [1000.0] * 5, 30000.0, backend=backend)
    assert_close(v2g, VG1_V2G)
    # The bound binds at k = 4 and the charge period reaches the target: exact landings.
    assert v2g["Vehicle_Energy"].iloc[1] == 20000.0
    assert v2g["Vehicle_Energy"].iloc[3] == TARGET
    # Export does not lower the import, and PV_AC_Export stays PV only.
    assert_close(v2g, {"Import_From_Grid": [0.0, 0.0, 8400.0, 6885.422166980309, 1000.0]})
    assert (v2g["PV_AC_Export"] == 0.0).all()

    v2h = run(VG1_LABELS, [1000.0] * 5, 30000.0, mode="v2h", backend=backend)
    assert_close(v2h, {"Vehicle_Discharge_DC": [1134.8477222358451] * 2 + [0.0] * 3})
    assert (v2h["Vehicle_AC_Export"] == 0.0).all()
    np.testing.assert_allclose(v2h["Grid_AC_To_Vehicle"].sum(), 4718.638642195957, rtol=REL)
    exported = v2g["Vehicle_AC_Export"].sum() / 1000.0
    extra = (v2g["Grid_AC_To_Vehicle"].sum() - v2h["Grid_AC_To_Vehicle"].sum()) / 1000.0
    np.testing.assert_allclose([exported, extra], [7.010962096396487, 8.566783524784352], rtol=REL)
    # The two price rows of the record, before wear.
    np.testing.assert_allclose(exported * 0.22 - extra * 0.12, 0.514398, atol=5e-7)
    np.testing.assert_allclose(exported * 0.10 - extra * 0.12, -0.326918, atol=5e-7)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("labels", "energy", "export", "draw", "end"),
    [
        # One charge-period step ahead: c = 1, bound 25 321.5.
        (("peak", "off_peak", "standard"), 30000.0, 3233.370979922651, 4678.5, 25321.5),
        # None ahead, pack above T: c = 0, bound T.
        (("peak", "standard"), 34000.0, 793.6874202468525, 2000.0, 32000.0),
        # None ahead, pack below T: no export, and A17 holds the house discharge at T.
        (("peak", "standard"), 30000.0, 0.0, 0.0, 30000.0),
    ],
)
def test_vg2_the_bound_without_enough_charge_period_steps(backend, labels, energy, export, draw, end):
    frame = run(labels, [1000.0] * len(labels), energy, backend=backend)
    first = frame.iloc[0]
    np.testing.assert_allclose(first["Vehicle_AC_Export"], export, rtol=REL, atol=1e-9)
    np.testing.assert_allclose(first["Vehicle_Discharge_DC"], draw, rtol=REL, atol=1e-9)
    assert first["Vehicle_Energy"] == end
    assert first["Vehicle_AC_To_Load"] == (1000.0 if export else 0.0)


VG3_LABELS = ("peak", "off_peak", "off_peak", "off_peak", "standard", "standard")
VG3_PV = [5000.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_vg3_pv_in_an_export_period_is_not_stored(backend):
    frame = run(VG3_LABELS, [1000.0] * 6, 36000.0, backend=backend, pv=VG3_PV)
    first = frame.iloc[0]
    assert first["PV_AC_To_Vehicle"] == 0.0
    np.testing.assert_allclose(first["PV_AC_Export"], 3800.0, rtol=REL)
    np.testing.assert_allclose(first["Vehicle_AC_Export"], 7400.0, rtol=REL)
    np.testing.assert_allclose(first["Vehicle_Discharge_DC"], 8199.445983379504, rtol=REL)
    np.testing.assert_allclose(first["Vehicle_Energy"], 27800.554016620496, rtol=REL)
    np.testing.assert_allclose(first["PV_AC_Export"] + first["Vehicle_AC_Export"], 11200.0, rtol=REL)
    # V2H stores the same surplus, as ADR 0005's VH1.
    v2h = run(VG3_LABELS, [1000.0] * 6, 36000.0, mode="v2h", backend=backend, pv=VG3_PV)
    np.testing.assert_allclose(v2h["PV_AC_To_Vehicle"].iloc[0], 3800.0, rtol=REL)
    assert v2h["Vehicle_AC_Export"].iloc[0] == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("freq", ["h", "15min"])
@pytest.mark.parametrize("limit", [0.0, 2000.0])
def test_the_vehicle_stores_the_pv_that_the_site_limit_withholds(backend, freq, limit):
    labels = ["peak"] * 4 + ["standard"] * 2
    battery = BatteryConfig(nominal_energy_wh=0.0, site_export_limit_w=limit)
    frame = run(labels, [1000.0] * 6, 33000.0, backend=backend, pv=VG3_PV, freq=freq, battery_config=battery)
    first = frame.iloc[0]
    np.testing.assert_allclose(first["PV_AC_Export"], limit, atol=1e-6)
    np.testing.assert_allclose(first["PV_AC_To_Vehicle"], 3800.0 - limit, rtol=REL)
    assert first["Site_PV_DC_Curtailed"] == pytest.approx(0.0, abs=1e-6)
    assert first["Vehicle_AC_Export"] == 0.0 and first["Vehicle_Discharge_DC"] == 0.0
    # The mandatory charge comes before PV export, and the limit adds nothing to it.
    due = run(
        labels,
        [1000.0] * 6,
        20000.0,
        backend=backend,
        pv=VG3_PV,
        freq=freq,
        battery_config=battery,
        countdown=[1, 0, 0, 0, 0, 0],
    )
    np.testing.assert_allclose(due["PV_AC_To_Vehicle"].iloc[0], 3800.0, rtol=REL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_mandatory_charge_below_the_withheld_pv_adds_nothing_to_it(backend):
    # 1000 Wh is due before departure, about 1050 W of PV; the limit withholds 1800 W.
    battery = BatteryConfig(nominal_energy_wh=0.0, site_export_limit_w=2000.0)
    settings = dict(backend=backend, pv=VG3_PV, countdown=[1, 0, 0, 0, 0, 0])
    labels, load = ["peak"] * 4 + ["standard"] * 2, [1000.0] * 6
    unlimited = run(labels, load, 31000.0, **settings).iloc[0]
    assert 1000.0 < unlimited["PV_AC_To_Vehicle"] < 1800.0
    first = run(labels, load, 31000.0, battery_config=battery, **settings).iloc[0]
    np.testing.assert_allclose(first["PV_AC_To_Vehicle"], 1800.0, rtol=REL)
    np.testing.assert_allclose(first["PV_AC_Export"], 2000.0, rtol=REL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("coupling", ["dc", "ac"])
def test_a_rounding_residue_of_export_room_does_not_start_the_charger(backend, coupling):
    # The pack stores the surplus above the limit and the PV export fills it.
    n = 12
    battery = replace(stationary(coupling), site_export_limit_w=1234.567)
    instructions = DispatchInstructions(
        np.ones(n, dtype=bool),
        np.zeros(n),
        np.full(n, np.nan),
        None if coupling == "ac" else 0.95,
        np.inf,
        np.full(n, 0.5),
    )
    frame = run(
        ["peak"] * n,
        [321.0] * n,
        36000.0,
        backend=backend,
        pv=np.linspace(2100.0, 2900.0, n),
        freq="15min",
        countdown=np.zeros(n, dtype=int),
        battery_config=battery,
        dispatch_instructions=instructions,
        initial_energy_wh=battery.nominal_energy_wh * 0.2,
    )
    assert (frame["Battery_Charge_Input"] > 0.0).all()
    assert (frame["Vehicle_Discharge_DC"] == 0.0).all() and (frame["PV_AC_To_Vehicle"] == 0.0).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_vg4_export_takes_the_origins_in_proportion(backend):
    carry = VehicleCarry(30000.0, 15000.0, 9000.0, away_origin_energy_wh=3000.0)
    frame = run(VG1_LABELS, [1000.0] * 5, backend=backend, vehicle_carry=carry)
    first = frame.iloc[0]
    draw, end = 8199.445983379504, 21800.554016620496
    expected = {
        "PV_Origin_Vehicle_Discharge_DC": draw * 0.5,
        "Grid_Origin_Vehicle_Discharge_DC": draw * 0.3,
        "Away_Origin_Vehicle_Discharge_DC": draw * 0.1,
        "PV_Origin_Vehicle_AC_Export": 3200.0,
        "Grid_Origin_Vehicle_AC_Export": 1920.0,
        "Away_Origin_Vehicle_AC_Export": 640.0,
        "PV_Origin_Vehicle_AC_To_Load": 500.0,
        "Grid_Origin_Vehicle_AC_To_Load": 300.0,
        "Away_Origin_Vehicle_AC_To_Load": 100.0,
        "Vehicle_PV_Origin_Energy_End": end * 0.5,
        "Vehicle_Grid_Origin_Energy_End": end * 0.3,
        "Vehicle_Away_Origin_Energy_End": end * 0.1,
    }
    for column, value in expected.items():
        np.testing.assert_allclose(first[column], value, rtol=REL, err_msg=column)
    # Unattributed: the remainder of each flow, 1280 Wh of the export.
    unattributed = first["Vehicle_AC_Export"] - first["PV_Origin_Vehicle_AC_Export"]
    np.testing.assert_allclose(unattributed - first["Grid_Origin_Vehicle_AC_Export"], 1280.0, rtol=REL)


VG5_LABELS = (*VG1_LABELS, "standard")


@pytest.mark.parametrize("backend", BACKENDS)
def test_vg5_a_site_import_limit_makes_a_departure_short(backend):
    kwargs = dict(
        plugged=[True] * 5 + [False],
        countdown=[5, 4, 3, 2, 1, 0],
        grid_import_limit_w=5000.0,
        backend=backend,
    )
    load = [1000.0, 1000.0, 3000.0, 3000.0, 1000.0, 1000.0]
    v2g = run(VG5_LABELS, load, 30000.0, **kwargs)
    v2h = run(VG5_LABELS, load, 30000.0, mode="v2h", **kwargs)
    v2g_energy = [22952.317590704748, 21817.469868468903, 23614.774918823812, 25412.07996917872, 29031.176117469797]
    v2h_energy = [28865.152277764155, 27730.30455552831, 29527.60960588322, 31324.91465623813, 32000.0]
    assert_close(v2g.iloc[:5], {"Vehicle_Energy": v2g_energy})
    assert_close(v2g, {"Vehicle_AC_Export": [5369.188668901214, 0.0, 0.0, 0.0, 0.0, 0.0]})
    assert_close(v2h.iloc[:5], {"Vehicle_Energy": v2h_energy})
    # s_ret is the s_max the site limit already caps: the landing is exact.
    assert v2g["Vehicle_Energy"].iloc[0] == 22952.317590704748
    assert v2h["Vehicle_Energy"].iloc[4] == TARGET
    # The shortfall is booked in the existing departure columns.
    np.testing.assert_allclose(v2g["Vehicle_Departure_Shortfall"].iloc[5], 2968.8238825302033, rtol=REL)
    assert (v2h["Vehicle_Departure_Shortfall"] == 0.0).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_vg6_a_pv_period_named_for_export_earns_less_than_v2h(backend):
    labels = ("peak", "peak", "standard", "standard")
    # 3125 W DC through the 0.96 inverter is a 3000 W AC surplus with no load.
    pv = [3125.0, 3125.0, 0.0, 0.0]
    load = [0.0, 0.0, 2000.0, 2000.0]
    cfg = {"discharge_periods": ()}
    v2g = run(labels, load, TARGET, backend=backend, pv=pv, vehicle_config=vehicle(**cfg))
    v2h = run(labels, load, TARGET, mode="v2h", backend=backend, pv=pv, vehicle_config=vehicle("v2h", **cfg))
    assert (v2g["Vehicle_AC_Export"] == 0.0).all()
    assert (v2g["Vehicle_Energy"] == TARGET).all()
    np.testing.assert_allclose(v2g["PV_AC_Export"].sum(), 6000.0, rtol=REL)
    np.testing.assert_allclose(v2g["Import_From_Grid"].sum(), 4000.0, rtol=REL)
    assert_close(
        v2h,
        {
            "Vehicle_Energy": [34710.250763526834, 37420.50152705367, 35195.116510545544, 32969.73149403742],
            "Vehicle_Discharge_DC": [0.0, 0.0, 2225.385016508121, 2225.385016508121],
            "PV_AC_Export": [0.0] * 4,
            "Import_From_Grid": [0.0] * 4,
        },
    )
    net = {
        name: frame["PV_AC_Export"].sum() / 1000.0 * 0.05 - frame["Import_From_Grid"].sum() / 1000.0 * 0.30
        for name, frame in (("v2g", v2g), ("v2h", v2h))
    }
    np.testing.assert_allclose(net["v2g"] - net["v2h"], -0.9, rtol=REL)


# --- invariants -----------------------------------------------------------------


def _days(n_days, per_hour=1):
    """Labels and a plug schedule: home 17:00 to 08:00, peak 18-22, off-peak 00-07."""
    hours = np.repeat(np.tile(np.arange(24), n_days), per_hour)
    labels = np.where((hours >= 18) & (hours < 22), "peak", np.where(hours < 7, "off_peak", "standard"))
    plugged = (hours >= 17) | (hours < 8)
    countdown = np.zeros(len(hours), dtype=np.int64)
    for i in range(len(hours)):
        if plugged[i]:
            j = i
            while j < len(hours) and plugged[j]:
                j += 1
            countdown[i] = j - i
    pv = np.clip(np.sin((hours - 6) / 12 * np.pi), 0.0, None) * 6000.0
    load = 400.0 + 900.0 * ((hours >= 18) & (hours < 23))
    return tuple(labels), plugged, countdown, pv, load


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("coupling", ["none", "dc", "ac"])
def test_gq2_gq3_gq4_over_days_with_both_backends(backend, coupling):
    labels, plugged, countdown, pv, load = _days(3)
    battery = {
        "none": BatteryConfig(nominal_energy_wh=0.0),
        "dc": BatteryConfig(nominal_energy_wh=5000.0),
        "ac": BatteryConfig(
            nominal_energy_wh=5000.0,
            coupling="ac",
            battery_inverter_efficiency=0.96,
            battery_inverter_ac_capacity_w=3000.0,
        ),
    }[coupling]
    kwargs = dict(plugged=plugged, countdown=countdown, pv=pv, battery_config=battery)
    v2g = run(labels, load, 30000.0, backend=backend, **kwargs)
    export = v2g["Vehicle_AC_Export"]
    assert export.sum() > 0.0
    # GQ4: export only on plugged export-period steps without stationary grid
    # charge, never beside a charge, and the pack stays at or above the bound.
    peak = np.array(labels) == "peak"
    assert (export[~(peak & plugged)] == 0.0).all()
    assert (export[v2g["Grid_AC_To_Battery"] > 0.0] == 0.0).all()
    steps = _vehicle_charge_steps_ahead(countdown, np.array(labels) == "off_peak")
    bound = np.maximum(20000.0, TARGET - steps * S_MAX)
    exported = export.to_numpy() > 0.0
    assert (v2g["Vehicle_Energy"].to_numpy()[exported] >= bound[exported] - 1e-7).all()
    # GQ3: the stationary battery does not see the vehicle.
    alone = _simulate_core(
        pv_dc=pd.Series(pv, index=v2g["Datetime"]),
        houseload=pd.DataFrame({"Load": load}, index=pd.DatetimeIndex(v2g["Datetime"])),
        temperature_series=pd.Series(25.0, index=pd.DatetimeIndex(v2g["Datetime"])),
        freq="h",
        battery_config=battery,
        execution_backend=backend,
    )
    stationary = alone.buffers.to_frame(alone.rng)
    for column in ("Battery_Energy", "Battery_AC_To_Load", "Battery_Discharge_DC", "Battery_Charge_Input"):
        np.testing.assert_array_equal(v2g[column], stationary[column], err_msg=column)
    # GQ5 for this case: no short departure.
    assert (v2g["Vehicle_Departure_Shortfall"] == 0.0).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_gq2_v2g_without_a_plugged_export_step_equals_v2h_bit_for_bit(backend):
    labels, plugged, countdown, pv, load = _days(2)
    # The export period moves to the hours the vehicle is away.
    labels = tuple(
        ("standard" if label == "peak" else label) if home else "peak" for label, home in zip(labels, plugged)
    )
    kwargs = dict(plugged=plugged, countdown=countdown, pv=pv, backend=backend)
    # Discharge to the house in every period, so V2H does discharge.
    v2g = run(labels, load, 30000.0, vehicle_config=vehicle(discharge_periods=()), **kwargs)
    v2h = run(labels, load, 30000.0, vehicle_config=vehicle("v2h", discharge_periods=()), **kwargs)
    assert v2h["Vehicle_AC_To_Load"].sum() > 0.0
    assert_frames_bit_equal(v2g, v2h, "v2g without export steps: ")


@pytest.mark.parametrize("backend", BACKENDS)
def test_gq6_no_house_load_the_export_bound_leaves_nothing_to_buy_back(backend):
    labels, plugged, countdown, _, _ = _days(3)
    kwargs = dict(plugged=plugged, countdown=countdown, backend=backend)
    load = np.zeros(len(labels))
    v2g = run(labels, load, 30000.0, **kwargs)
    off = run(labels, load, 30000.0, mode="v2h", **kwargs)
    assert v2g["Vehicle_AC_Export"].sum() > 0.0
    outside = np.array(labels) != "off_peak"
    np.testing.assert_allclose(
        v2g["Grid_AC_To_Vehicle"][outside].sum(), off["Grid_AC_To_Vehicle"][outside].sum(), rtol=REL, atol=1e-9
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_export_beside_stationary_grid_charging(backend):
    labels = ("peak", "peak", "off_peak", "standard")
    n = len(labels)
    battery = BatteryConfig(nominal_energy_wh=5000.0)
    # The stationary battery charges from the grid on the first step only.
    instructions = DispatchInstructions(
        discharge_allowed=np.array([False] * n),
        reserve_fraction=np.zeros(n),
        grid_target_fraction=np.array([1.0, np.nan, np.nan, np.nan]),
        grid_charge_efficiency=0.95,
        grid_import_limit_w=math.inf,
    )
    frame = run(
        labels, [1000.0] * n, 30000.0, backend=backend, battery_config=battery, dispatch_instructions=instructions
    )
    assert frame["Grid_AC_To_Battery"].iloc[0] > 0.0
    assert frame["Vehicle_AC_Export"].iloc[0] == 0.0
    assert frame["Vehicle_AC_Export"].iloc[1] > 0.0


@pytest.mark.parametrize("freq", ["h", "15min"])
def test_v2g_parity_python_numba_bit_for_bit(freq):
    pytest.importorskip("numba")
    labels, plugged, countdown, pv, load = _days(3, 1 if freq == "h" else 4)
    frames = [
        run(labels, load, 30000.0, backend=backend, plugged=plugged, countdown=countdown, pv=pv, freq=freq)
        for backend in ("python", "numba")
    ]
    assert frames[0]["Vehicle_AC_Export"].sum() > 0.0
    assert_frames_bit_equal(*frames, "v2g: ")


def test_away_origin_is_carried_and_never_above_the_grid_origin():
    labels, plugged, countdown, pv, load = _days(2)
    carry = VehicleCarry(30000.0, 6000.0, 12000.0, away_origin_energy_wh=12000.0)
    frame = run(labels, load, plugged=plugged, countdown=countdown, pv=pv, vehicle_carry=carry)
    assert (frame["Vehicle_Away_Origin_Energy_End"] <= frame["Vehicle_Grid_Origin_Energy_End"]).all()
    assert frame["Away_Origin_Vehicle_AC_Export"].sum() > 0.0
    with pytest.raises(ValueError, match="away_origin"):
        run(labels, load, plugged=plugged, countdown=countdown, vehicle_carry=replace(carry, grid_origin_energy_wh=1.0))

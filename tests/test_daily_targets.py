"""The daily charge-target planner behind daily-persistence smart charging (plan step 7)."""

import itertools
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from breos._daily_targets import (
    DEFAULT_HORIZON_DAYS,
    DailyTargetProblem,
    _DayEvaluator,
    daily_target_instructions,
    solve_daily_targets,
    target_grid,
)
from breos._dispatch import lfp_capacity_factor
from breos.app_config import resolve_tariff_spec
from breos.battery import BatteryConfig, simulate_energy_balance
from breos.dispatch_instructions import DispatchInstructions
from breos.smart_charging import SmartChargingSpec, period_layout, resolve_instructions
from tests.backend_parity import BACKENDS

OFF_PEAK, PEAK, EXPORT = 0.10, 0.30, 0.05


def _days(n_days, steps_per_day=24, pv_peaks=(600.0, 3500.0, 1500.0, 300.0)):
    """PV, load, off-peak mask and import price for ``n_days`` synthetic days."""
    hours_per_step = 24 / steps_per_day
    hour = (np.arange(n_days * steps_per_day) % steps_per_day) * hours_per_step
    day = np.arange(n_days * steps_per_day) // steps_per_day
    shape = np.where((hour >= 8) & (hour < 18), np.sin(np.pi * (hour - 8) / 10), 0.0)
    pv = shape * np.resize(np.asarray(pv_peaks), n_days)[day]
    load = np.where((hour >= 18) & (hour < 23), 1400.0, 350.0)
    cheap = (hour < 8) | (hour >= 22)
    return pv, load, cheap, np.where(cheap, OFF_PEAK, PEAK)


def _layout(cheap, *, efficiency=1.0, limit_w=math.inf):
    """Fixed-target instructions: grid charge off-peak, discharge on peak."""
    return DispatchInstructions(
        discharge_allowed=~cheap,
        reserve_fraction=np.zeros(len(cheap)),
        grid_target_fraction=np.where(cheap, 0.0, np.nan),
        grid_charge_efficiency=efficiency,
        grid_import_limit_w=limit_w,
    )


def _pack(**overrides):
    settings = {
        "nominal_energy_wh": 5000.0,
        "min_soc": 0.1,
        "max_soc": 0.9,
        "charge_efficiency": 0.95,
        "discharge_efficiency": 0.95,
        "standby_loss_wh": 2.0,
        "thermal_resistance_k_per_w": 0.0,
        "inverter_efficiency": 0.96,
        "enable_replacement": False,
    }
    return BatteryConfig(**{**settings, **overrides})


def _problem(n_days=4, *, config=None, steps_per_day=24, temperature_c=25.0, efficiency=1.0, n_steps=None, **kwargs):
    pv, load, cheap, price = _days(n_days, steps_per_day)
    n = len(pv) if n_steps is None else n_steps
    starts = (*range(0, n, steps_per_day), n)
    return DailyTargetProblem(
        pv_dc_w=pv[:n],
        load_w=load[:n],
        temperature_c=np.broadcast_to(temperature_c, (len(pv),))[:n],
        import_price_per_kwh=price[:n],
        export_price_per_kwh=np.full(n, EXPORT),
        day_starts=starts,
        instructions=_layout(cheap[:n], efficiency=efficiency),
        battery_config=_pack() if config is None else config,
        hours_per_step=24 / steps_per_day,
        **kwargs,
    )


def _priced_run(problem, instructions, **kwargs):
    """Production physics for ``instructions`` over ``problem``, priced at its tariff."""
    index = pd.date_range("2026-03-02", periods=len(problem.pv_dc_w), freq="h", tz="UTC")
    results, *_ = simulate_energy_balance(
        pv_dc=pd.Series(problem.pv_dc_w, index=index),
        houseload=pd.DataFrame({"Load": problem.load_w}, index=index),
        battery_config=problem.battery_config,
        freq="h",
        temperature_series=pd.Series(problem.temperature_c, index=index),
        dispatch_instructions=instructions,
        **kwargs,
    )
    cost = (
        results["Import_From_Grid"].to_numpy() @ problem.import_price_per_kwh
        - results["PV_AC_Export"].to_numpy() @ problem.export_price_per_kwh
    ) / 1000
    return results, cost


# --- the legacy dynamic program ------------------------------------------


@pytest.mark.parametrize(
    ("n_steps", "targets", "objective", "terminal_cost", "end_energy_wh"),
    [
        (96, [0.9, 0.1, 0.0, 1.0], 5.393975446817737, 0.0, 4500.0),
        (68, [0.9, 0.1, 0.0], 2.5598835185905546, 0.3235974145891044, 1425.8245614035086),
    ],
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_the_plan_matches_the_legacy_dynamic_program(
    n_steps, targets, objective, terminal_cost, end_energy_wh, backend
):
    # Expected values are the legacy solve_daily_sc_schedule at 07dc0e40 on
    # the same inputs: 11 levels, 21 SOC states, a flat inverter and no power
    # limits, where the legacy kernel and the BREOS step agree.
    plan = solve_daily_targets(_problem(n_steps=n_steps), initial_energy_wh=1200.0, execution_backend=backend)
    np.testing.assert_array_equal(plan.targets, targets)
    assert plan.objective == pytest.approx(objective, rel=1e-12)
    assert plan.terminal_cost == pytest.approx(terminal_cost, rel=1e-12, abs=1e-15)
    assert plan.end_energy_wh == pytest.approx(end_energy_wh, rel=1e-12)
    assert plan.objective == plan.stage_cost + plan.terminal_cost


def test_a_horizon_without_days_plans_nothing():
    plan = solve_daily_targets(_problem(n_steps=0), terminal_energy_wh=0.0, free_terminal=True)
    assert (len(plan.targets), plan.objective, plan.end_energy_wh) == (0, 0.0, plan.start_energy_wh)


def _limited_pack():
    return _pack(inverter_ac_capacity_w=2500.0, max_charge_power_w=1500.0, max_discharge_power_w=2000.0)


def _cheapest_schedule_cost(problem, efficiency, wear_cost_per_kwh=0.0):
    """The lowest objective of every one of the 11**3 schedules of a 3-day problem.

    Each schedule is chained through the planner's own day transitions from
    the unsnapped energy and priced with the same refill and wear cost, so it
    is the exact optimum the gridded value function approximates.
    """
    levels = np.linspace(0.0, 1.0, 11)
    evaluator = _DayEvaluator(problem, levels, "python", wear_cost_per_kwh)
    refill_per_wh = OFF_PEAK / 1000 / (efficiency * 0.95)
    best = math.inf
    for schedule in itertools.product(range(len(levels)), repeat=3):
        energy, cost = 1200.0, 0.0
        for day, level in enumerate(schedule):
            day_cost, energy = evaluator.run(day, energy, level)
            cost += day_cost
        best = min(best, cost + max(0.0, 4500.0 - energy) * refill_per_wh)
    return best


@pytest.mark.parametrize("wear", [0.0, 0.05], ids=["no-wear", "wear"])
@pytest.mark.parametrize(("config", "efficiency"), [(None, 1.0), (_limited_pack(), 0.93)], ids=["plain", "limited"])
def test_the_plan_is_the_cheapest_of_every_schedule(config, efficiency, wear):
    problem = _problem(3, config=config, efficiency=efficiency)
    plan = solve_daily_targets(problem, initial_energy_wh=1200.0, wear_cost_per_kwh=wear)
    assert plan.objective == pytest.approx(_cheapest_schedule_cost(problem, efficiency, wear), rel=0, abs=1e-12)


def test_a_two_state_grid_interpolates_close_to_the_optimum():
    # With only the window's two ends on the grid, reading the value
    # function between them keeps the plan within 0.001 of the optimum; a
    # nearest-state lookup misses by 0.009 here.
    problem = _problem(3)
    plan = solve_daily_targets(problem, initial_energy_wh=1200.0, soc_states=2)
    gap = plan.objective - _cheapest_schedule_cost(problem, 1.0)
    assert 0.0 <= gap < 1e-3


def test_the_planner_compiles_only_the_production_signature():
    # Production hands the kernel writable buffer and series arrays (only the
    # instruction arrays are read-only). Checked on every signature compiled
    # so far, so the result does not depend on which test compiled it.
    pytest.importorskip("numba")
    from breos._numba_dispatch import require_numba_dispatch_candidates

    problem = _problem(2)
    solve_daily_targets(problem, target_levels=3, soc_states=3, execution_backend="numba")
    signatures = require_numba_dispatch_candidates().signatures
    assert signatures
    for signature in signatures:
        # The buffer matrix, then PV, load and temperature.
        assert all(argument.mutable for argument in signature[:4]), signature


@pytest.mark.parametrize("steps_per_day", [24, 96])
def test_python_and_numba_plans_agree_bit_for_bit(steps_per_day):
    pytest.importorskip("numba")
    config = _limited_pack()
    temperature = 8.0 + 10.0 * np.sin(np.arange(3 * steps_per_day) / steps_per_day * 2 * np.pi)
    problem = _problem(3, config=config, steps_per_day=steps_per_day, temperature_c=temperature, efficiency=0.93)
    python = solve_daily_targets(problem, initial_energy_wh=900.0, execution_backend="python")
    numba = solve_daily_targets(problem, initial_energy_wh=900.0, execution_backend="numba")
    np.testing.assert_array_equal(python.targets, numba.targets)
    assert (python.objective, python.end_energy_wh) == (numba.objective, numba.end_energy_wh)


# --- degenerate problems ---------------------------------------------------


def test_one_level_is_the_forced_chain_production_physics_gives():
    # One day: the production run holds health fixed until the day closes,
    # as the planner does, so the two are the same dispatch.
    problem = _problem(1)
    plan = solve_daily_targets(problem, initial_energy_wh=1200.0, target_levels=[0.6])
    results, cost = _priced_run(
        problem, daily_target_instructions(problem.instructions, problem.day_starts, [0.6]), initial_energy_wh=1200.0
    )
    assert plan.targets.tolist() == [0.6]
    assert plan.stage_cost == pytest.approx(cost, rel=1e-12)
    assert plan.end_energy_wh == results["Battery_Energy_End"].iloc[-1]


def test_one_level_chains_the_days_from_each_end_energy():
    problem = _problem(3)
    plan = solve_daily_targets(problem, initial_energy_wh=1200.0, target_levels=1)
    energy, stage = 1200.0, 0.0
    for day in range(3):
        step = solve_daily_targets(problem.horizon(day, 1), initial_energy_wh=energy, target_levels=1)
        energy, stage = step.end_energy_wh, stage + step.stage_cost
    assert plan.targets.tolist() == [0.0, 0.0, 0.0]
    assert (plan.end_energy_wh, plan.stage_cost) == (energy, pytest.approx(stage, rel=1e-12))


def test_no_battery_has_no_choice_and_prices_the_pv_only_balance():
    problem = _problem(2, config=_pack(nominal_energy_wh=0.0))
    plan = solve_daily_targets(problem)
    _results, cost = _priced_run(problem, None)
    assert plan.targets.tolist() == [0.0, 0.0]
    assert plan.stage_cost == pytest.approx(cost, rel=1e-12)
    assert (plan.terminal_cost, plan.start_energy_wh, plan.end_energy_wh) == (0.0, 0.0, 0.0)


def test_ties_go_to_the_lowest_target():
    # A full battery that may never discharge: every target leaves the same
    # dispatch, so every level costs the same.
    problem = _problem(2, config=_pack(standby_loss_wh=0.0))
    problem = replace(problem, instructions=replace(problem.instructions, discharge_allowed=np.zeros(48, dtype=bool)))
    plan = solve_daily_targets(problem, target_levels=[0.3, 0.6, 1.0])
    assert plan.targets.tolist() == [0.3, 0.3]


# --- the end of the horizon --------------------------------------------------


def test_a_terminal_shortfall_is_bought_back_at_the_cheapest_price_through_both_efficiencies():
    problem = _problem(n_steps=68, efficiency=0.9)
    plan = solve_daily_targets(problem, initial_energy_wh=1200.0)
    full_wh = 5000.0 * 0.9
    assert plan.end_energy_wh < full_wh
    expected = (full_wh - plan.end_energy_wh) / 1000 * OFF_PEAK / (0.9 * 0.95)
    assert plan.terminal_cost == pytest.approx(expected, rel=1e-12)


def test_the_refill_is_priced_where_the_battery_may_grid_charge():
    # Two midday peak steps at 0.02: cheap, but the instructions never charge there.
    problem = _problem(n_steps=68)
    prices = problem.import_price_per_kwh.copy()
    prices[[12, 13]] = 0.02
    problem = replace(problem, import_price_per_kwh=prices)
    plan = solve_daily_targets(problem, initial_energy_wh=1200.0)
    shortfall_wh = 4500.0 - plan.end_energy_wh
    assert plan.terminal_cost == pytest.approx(shortfall_wh / 1000 * OFF_PEAK / 0.95, rel=1e-12)

    # With no step that may grid-charge, the cheapest step of the window prices it.
    never = replace(problem.instructions, grid_target_fraction=np.full(68, np.nan))
    idle = solve_daily_targets(replace(problem, instructions=never), initial_energy_wh=1200.0)
    assert idle.terminal_cost == pytest.approx((4500.0 - idle.end_energy_wh) / 1000 * 0.02 / 0.95, rel=1e-12)


def test_the_refill_target_is_full_at_the_last_steps_temperature():
    problem = _problem(n_steps=68, temperature_c=np.linspace(20.0, 10.0, 96))
    plan = solve_daily_targets(problem, initial_energy_wh=1200.0)
    target_wh = 4500.0 * lfp_capacity_factor(problem.temperature_c[-1])
    assert target_wh < 4500.0
    assert plan.terminal_cost == pytest.approx((target_wh - plan.end_energy_wh) / 1000 * OFF_PEAK / 0.95, rel=1e-12)


def test_the_refill_cost_stops_the_last_day_draining_the_battery():
    problem = _problem(efficiency=0.9)
    refill = solve_daily_targets(problem, initial_energy_wh=1200.0)
    free = solve_daily_targets(problem, initial_energy_wh=1200.0, free_terminal=True)
    # Refilling ends full at no terminal cost; free to end empty, the plan
    # skips the last night's charge and leaves the battery at its floor.
    assert (refill.targets[-1], refill.end_energy_wh, refill.terminal_cost) == (1.0, 4500.0, 0.0)
    assert (free.targets[-1], free.end_energy_wh, free.terminal_cost) == (0.0, 500.0, 0.0)
    assert free.stage_cost < refill.stage_cost


# --- instructions, civil days and horizons ----------------------------------------


def test_daily_targets_replace_only_the_charge_steps_of_their_day():
    cheap = np.array([True, False, True, True, False, True])
    base = _layout(cheap, efficiency=0.9, limit_w=4000.0)
    placed = daily_target_instructions(base, (0, 2, 5, 6), [0.4, np.nan, 1.0])
    np.testing.assert_array_equal(placed.grid_target_fraction, [0.4, np.nan, np.nan, np.nan, np.nan, 1.0])
    np.testing.assert_array_equal(placed.discharge_allowed, base.discharge_allowed)
    np.testing.assert_array_equal(placed.reserve_fraction, base.reserve_fraction)
    assert (placed.grid_charge_efficiency, placed.grid_import_limit_w) == (0.9, 4000.0)
    with pytest.raises(ValueError, match="one target per day"):
        daily_target_instructions(base, (0, 2, 5, 6), [0.4, 0.5])
    with pytest.raises(ValueError, match="rise strictly from 0"):
        daily_target_instructions(base, (0, 2, 5), [0.4, 0.5])


def test_a_problem_on_a_tariff_plans_its_civil_days():
    # Lisbon summer on a UTC index: civil days start at 23:00 UTC.
    index = pd.date_range("2026-07-01", periods=72, freq="h", tz="UTC")
    tariff = resolve_tariff_spec(
        {
            "tariff": {
                "schedule": "pt_mainland_2026_daily_bi",
                "currency": "EUR",
                "import_prices": {"peak": PEAK, "off_peak": OFF_PEAK},
                "export_prices": {"all": EXPORT},
            },
            "costs": None,
            "resolution": "h",
        },
        "Europe/Lisbon",
    ).resolve(index, "Europe/Lisbon")
    spec = SmartChargingSpec(
        mode="fixed_target",
        target_usable_fraction=0.5,
        charge_periods=("off_peak",),
        discharge_periods=("peak",),
        grid_charge_efficiency=0.95,
    )
    pv, load, _cheap, _price = _days(3)
    problem = DailyTargetProblem.from_tariff(
        tariff,
        resolve_instructions(spec, tariff),
        _pack(),
        pv_dc_w=pv,
        load_w=load,
        temperature_c=np.full(72, 25.0),
        freq="h",
    )
    assert problem.day_starts == tariff.day_starts == (0, 23, 47, 71, 72)
    plan = solve_daily_targets(problem, target_levels=3, soc_states=5)
    assert len(plan.targets) == tariff.n_days == 4


def test_a_horizon_is_cut_at_the_last_day():
    problem = _problem(4, soh_fraction=0.9, eff_charge=0.9)
    window = problem.horizon(1)
    assert DEFAULT_HORIZON_DAYS == 2
    assert window.day_starts == (0, 24, 48)
    np.testing.assert_array_equal(window.load_w, problem.load_w[24:72])
    assert window.health() == problem.health() == (0.9, 0.9, 0.95)
    assert problem.horizon(3, 5).day_starts == (0, 24)
    with pytest.raises(ValueError, match="'first_day'"):
        problem.horizon(4)


def test_a_planner_holds_the_given_health_for_its_window():
    faded = solve_daily_targets(_problem(2, soh_fraction=0.8), initial_energy_wh=1000.0)
    fresh = solve_daily_targets(_problem(2), initial_energy_wh=1000.0)
    assert faded.soc_grid_wh[-1] == pytest.approx(0.8 * fresh.soc_grid_wh[-1])
    assert faded.objective != fresh.objective


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"target_levels": 0}, ValueError, "at least 1"),
        ({"target_levels": [0.5, 0.2]}, ValueError, "strictly increasing"),
        ({"target_levels": [0.5, 1.2]}, ValueError, "between 0 and 1"),
        ({"soc_states": 1}, ValueError, "at least 2"),
        ({"initial_energy_wh": math.nan}, ValueError, "must be finite"),
        ({"wear_cost_per_kwh": -0.01}, ValueError, "'wear_cost_per_kwh' must be a finite number of at least 0"),
        ({"wear_cost_per_kwh": math.inf}, ValueError, "'wear_cost_per_kwh' must be a finite number of at least 0"),
        ({"wear_cost_per_kwh": math.nan}, ValueError, "'wear_cost_per_kwh' must be a finite number of at least 0"),
        ({"wear_cost_per_kwh": True}, TypeError, "'wear_cost_per_kwh' must be a finite number"),
    ],
)
def test_bad_planner_settings_are_rejected(kwargs, error, message):
    with pytest.raises(error, match=message):
        solve_daily_targets(_problem(1), **kwargs)


def test_target_grid_defaults_to_tenths():
    np.testing.assert_allclose(target_grid(11), np.arange(11) / 10)
    assert target_grid(1).tolist() == [0.0]


# --- the wear cost ------------------------------------------------------------


def _planned_discharge_kwh(problem, plan, initial_energy_wh):
    """The DC energy the battery discharges over ``plan``'s schedule, on the planner's own day transitions."""
    energy, total = initial_energy_wh, 0.0
    for day, target in enumerate(plan.targets):
        # One level and a wear cost of 1 per kWh: the day's wear cost is its kWh.
        step = solve_daily_targets(
            problem.horizon(day, 1), initial_energy_wh=energy, target_levels=[target], wear_cost_per_kwh=1.0
        )
        energy, total = step.end_energy_wh, total + step.wear_cost
    return total


def _narrow_spread_problem():
    # Off-peak energy at 0.22 only just pays for the round trip to a 0.30
    # peak: 0.22 / (0.95 * 0.95 * 0.96) = 0.254 per kWh delivered.
    problem = _problem(3)
    cheap = ~np.isnan(problem.instructions.grid_target_fraction)
    return replace(problem, import_price_per_kwh=np.where(cheap, 0.22, PEAK))


def test_without_a_wear_cost_the_plan_is_unchanged():
    problem = _problem(n_steps=68)
    default = solve_daily_targets(problem, initial_energy_wh=1200.0)
    zero = solve_daily_targets(problem, initial_energy_wh=1200.0, wear_cost_per_kwh=0)
    np.testing.assert_array_equal(zero.targets, default.targets)
    assert (zero.objective, zero.stage_cost, zero.terminal_cost, zero.end_energy_wh) == (
        default.objective,
        default.stage_cost,
        default.terminal_cost,
        default.end_energy_wh,
    )
    assert default.wear_cost == zero.wear_cost == 0.0


def test_a_wear_cost_stops_grid_charging_the_spread_barely_pays_for():
    problem = _narrow_spread_problem()
    free = solve_daily_targets(problem, initial_energy_wh=1200.0)
    worn = solve_daily_targets(problem, initial_energy_wh=1200.0, wear_cost_per_kwh=0.05)
    grid = {}
    for name, plan in (("free", free), ("worn", worn)):
        instructions = daily_target_instructions(problem.instructions, problem.day_starts, plan.targets)
        results, _cost = _priced_run(problem, instructions, initial_energy_wh=1200.0)
        grid[name] = results["Grid_AC_To_Battery"].sum()
    assert grid["free"] > 0.0
    assert grid["worn"] == 0.0
    # The wear cost is a weight on the plan, kept apart from its money.
    assert worn.stage_cost > free.stage_cost
    assert worn.wear_cost == pytest.approx(0.05 * _planned_discharge_kwh(problem, worn, 1200.0), rel=1e-12)
    assert worn.objective == worn.stage_cost + worn.wear_cost + worn.terminal_cost


def test_a_higher_wear_cost_never_plans_more_discharge():
    problem = _problem(3)
    discharged = [
        _planned_discharge_kwh(
            problem, solve_daily_targets(problem, initial_energy_wh=1200.0, wear_cost_per_kwh=w), 1200.0
        )
        for w in np.linspace(0.0, 0.4, 9)
    ]
    assert all(later <= earlier + 1e-9 for earlier, later in zip(discharged, discharged[1:]))
    assert discharged[-1] < discharged[0]


# --- held targets (ADR 0002 A18) ----------------------------------------------


def _hold_problem(n_days=3, **kwargs):
    """``_problem`` under Always dispatch: discharge on every step, grid-charge off-peak, the target held."""
    problem = _problem(n_days, **kwargs)
    cheap = ~np.isnan(problem.instructions.grid_target_fraction)
    # The layout's target and reserve are placeholders; each candidate replaces both.
    layout = replace(
        problem.instructions,
        discharge_allowed=np.ones(len(cheap), dtype=bool),
        reserve_fraction=np.where(cheap, 1.0, 0.0),
        grid_target_fraction=np.where(cheap, 1.0, np.nan),
    )
    return replace(problem, instructions=layout)


def test_a_day_target_above_the_layouts_held_floor_is_placed():
    # The upcoming publication's probe: Always dispatch, the layout built at
    # target 0, and a day target of 0.5 above that floor.
    spec = SmartChargingSpec(
        mode="fixed_target",
        target_usable_fraction=0.0,
        charge_periods=("off_peak",),
        discharge_periods=("off_peak", "peak"),
        grid_charge_efficiency=0.95,
        overlap_policy="hold_target",
    )
    labels = np.array(["off_peak", "off_peak", "peak", "peak"], dtype=object)
    placed = daily_target_instructions(period_layout(spec, labels, 0.0), [0, 4], [0.5])
    np.testing.assert_array_equal(placed.grid_target_fraction, [0.5, 0.5, np.nan, np.nan])
    np.testing.assert_array_equal(placed.reserve_fraction, [0.5, 0.5, 0.0, 0.0])


def test_a_held_floor_follows_each_days_target_and_nothing_else_moves():
    # Per day: a charge-only step, a held step, a discharge-only step with a
    # reserve of its own, and an idle step.
    base = DispatchInstructions(
        discharge_allowed=np.tile([False, True, True, False], 3),
        reserve_fraction=np.tile([0.0, 0.3, 0.2, 0.0], 3),
        grid_target_fraction=np.tile([0.3, 0.3, np.nan, np.nan], 3),
        grid_charge_efficiency=0.9,
        grid_import_limit_w=4000.0,
    )
    placed = daily_target_instructions(base, (0, 4, 8, 12), [0.8, np.nan, 0.1])
    np.testing.assert_array_equal(
        placed.grid_target_fraction, [0.8, 0.8, np.nan, np.nan] + [np.nan] * 4 + [0.1, 0.1, np.nan, np.nan]
    )
    # The held step's floor is the day's target, and 0 on the day with none.
    np.testing.assert_array_equal(
        placed.reserve_fraction, [0.0, 0.8, 0.2, 0.0] + [0.0, 0.0, 0.2, 0.0] + [0.0, 0.1, 0.2, 0.0]
    )
    np.testing.assert_array_equal(placed.discharge_allowed, base.discharge_allowed)
    assert (placed.grid_charge_efficiency, placed.grid_import_limit_w) == (0.9, 4000.0)
    # A NaN day holds the same floor as a target-0 day.
    zero = daily_target_instructions(base, (0, 4, 8, 12), [0.8, 0.0, 0.1])
    np.testing.assert_array_equal(placed.reserve_fraction, zero.reserve_fraction)


def test_a_held_target_plan_is_what_production_dispatches():
    # One day: production holds health fixed until the day closes, as the
    # planner does, so the plan's cost and end energy are production's. A
    # full start and a terminal target below full keep the day's target
    # under 1, so there is room above the held floor.
    problem = _hold_problem(1)
    plan = solve_daily_targets(problem, initial_energy_wh=4500.0, terminal_energy_wh=2500.0)
    assert 0.0 < plan.targets[0] < 1.0
    instructions = daily_target_instructions(problem.instructions, problem.day_starts, plan.targets)
    results, cost = _priced_run(problem, instructions, initial_energy_wh=4500.0)
    held = ~np.isnan(instructions.grid_target_fraction)
    np.testing.assert_array_equal(instructions.reserve_fraction[held], plan.targets[0])
    assert plan.stage_cost == pytest.approx(cost, rel=1e-12)
    assert plan.end_energy_wh == results["Battery_Energy_End"].iloc[-1]
    # Always dispatch: off-peak, the battery discharges above the held floor
    # and the grid charges below it, never both in one step.
    discharge = results["Battery_Discharge_DC"].to_numpy()[held]
    grid = results["Grid_AC_To_Battery"].to_numpy()[held]
    assert discharge.sum() > 0.0 and grid.sum() > 0.0
    assert not ((discharge > 0.0) & (grid > 0.0)).any()


@pytest.mark.parametrize("steps_per_day", [24, 96])
def test_python_and_numba_plan_a_held_target_alike(steps_per_day):
    pytest.importorskip("numba")
    temperature = 8.0 + 10.0 * np.sin(np.arange(3 * steps_per_day) / steps_per_day * 2 * np.pi)
    problem = _hold_problem(
        3, config=_limited_pack(), steps_per_day=steps_per_day, temperature_c=temperature, efficiency=0.93
    )
    python = solve_daily_targets(problem, initial_energy_wh=900.0, execution_backend="python")
    numba = solve_daily_targets(problem, initial_energy_wh=900.0, execution_backend="numba")
    np.testing.assert_array_equal(python.targets, numba.targets)
    assert (python.objective, python.end_energy_wh) == (numba.objective, numba.end_energy_wh)


def test_the_inverters_night_consumption_does_not_move_the_targets():
    from breos.inverter import InverterConversion

    night = _pack(inverter_conversion=InverterConversion(night_consumption_w=6.0))
    plain = solve_daily_targets(_problem(), initial_energy_wh=1200.0)
    drawn = solve_daily_targets(_problem(config=night), initial_energy_wh=1200.0)
    np.testing.assert_array_equal(drawn.targets, plain.targets)
    assert drawn.objective == plain.objective


# --- batched candidates ------------------------------------------------------


def _bits(values):
    return np.asarray(values, dtype=np.float64).view(np.int64).tolist()


def _one_candidate_at_a_time(problem, levels, day, energies, level_index, backend, wear_cost_per_kwh):
    """A day's candidates as the planner ran them before batching: one dispatch each, priced from the buffer."""
    from breos._dispatch import (
        L_BATTERY_DISCHARGE_DC,
        L_PV_AC_EXPORT,
        L_SITE_LOAD_UNSERVED,
        R_BATTERY_ENERGY,
        R_GRID_IMPORT,
    )
    from breos.battery import _resolve_dispatch_day, _ResultBuffers

    evaluator = _DayEvaluator(problem, levels, backend, wear_cost_per_kwh)
    buffers = _ResultBuffers(len(problem.instructions))
    lo, hi = problem.day_starts[day], problem.day_starts[day + 1]
    hours = problem.hours_per_step
    money, wear, end, unserved = [], [], [], []
    for energy, level in zip(energies, level_index, strict=True):
        buffers.matrix[L_SITE_LOAD_UNSERVED] = 0.0
        instructions = daily_target_instructions(
            problem.instructions, problem.day_starts, np.full(problem.n_days, levels[level])
        )
        _resolve_dispatch_day(backend)(
            buffers,
            *evaluator.series,
            lo,
            hi,
            Battery_Energy_Wh=float(energy),
            instructions=instructions,
            **evaluator.state,
        )
        matrix = buffers.matrix
        money_w = float(
            matrix[R_GRID_IMPORT, lo:hi] @ problem.import_price_per_kwh[lo:hi]
            - matrix[L_PV_AC_EXPORT, lo:hi] @ problem.export_price_per_kwh[lo:hi]
        )
        money.append(money_w * hours / 1000.0)
        wear.append(float(matrix[L_BATTERY_DISCHARGE_DC, lo:hi].sum()) * hours / 1000.0 * wear_cost_per_kwh)
        end.append(float(matrix[R_BATTERY_ENERGY, hi - 1]))
        unserved.append(float(matrix[L_SITE_LOAD_UNSERVED, lo:hi].sum()) * hours)
    return money, wear, end, unserved


def _varied_problem():
    temperature = 8.0 + 10.0 * np.sin(np.arange(3 * 96) / 96 * 2 * np.pi)
    return _problem(3, config=_limited_pack(), steps_per_day=96, temperature_c=temperature, efficiency=0.93)


def _short_problem(limit_w=700.0):
    """Evenings whose load passes the site import limit."""
    return _problem(3, config=_pack(site_import_limit_w=limit_w))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("build", [_varied_problem, _hold_problem, _short_problem], ids=["varied", "held", "short"])
def test_a_batch_of_candidates_costs_what_each_one_costs_alone(backend, build):
    problem = build()
    levels = target_grid(5)
    energies = np.repeat(np.linspace(300.0, 4800.0, 4), len(levels))
    level_index = np.tile(np.arange(len(levels)), 4)
    evaluator = _DayEvaluator(problem, levels, backend, 0.17)
    for day in range(problem.n_days):
        batched = evaluator.run_many(day, energies, level_index)
        alone = _one_candidate_at_a_time(problem, levels, day, energies, level_index, backend, 0.17)
        for got, expected in zip(batched, alone, strict=True):
            assert _bits(got) == _bits(expected)


@pytest.mark.parametrize("build", [_problem, _hold_problem], ids=["plain", "held"])
@pytest.mark.parametrize("levels", [target_grid(4), target_grid([-0.0, 0.5])], ids=["grid", "negative-zero"])
def test_the_level_rows_are_the_target_instructions_of_each_level(build, levels):
    problem = build()
    evaluator = _DayEvaluator(problem, levels, "python")
    for row, level in enumerate(levels):
        expected = daily_target_instructions(problem.instructions, problem.day_starts, np.full(problem.n_days, level))
        assert evaluator.reserve_levels[row].tobytes() == expected.reserve_fraction.astype(np.float64).tobytes()
        assert evaluator.target_levels[row].tobytes() == expected.grid_target_fraction.astype(np.float64).tobytes()


def test_a_day_identical_to_one_already_run_reuses_its_candidates(monkeypatch):
    problem = _problem(2, config=_pack(site_import_limit_w=700.0))
    repeated = replace(problem, pv_dc_w=np.tile(problem.pv_dc_w[:24], 2))
    levels, grid = target_grid(3), np.linspace(500.0, 4500.0, 5)
    ran = []
    run_many = _DayEvaluator.run_many

    def counted(self, day, energies_wh, levels):
        ran.append((day, energies_wh.tolist()))
        return run_many(self, day, energies_wh, levels)

    monkeypatch.setattr(_DayEvaluator, "run_many", counted)
    evaluator = _DayEvaluator(repeated, levels, "python")
    evaluator.run_grid(1, grid, np.array([1, 3]))
    costs, ends, unserved = evaluator.run_grid(0, grid, np.array([0, 1, 3]))
    # Day 0 is day 1 again, so only its new state runs.
    assert ran == [(1, [1500.0] * 3 + [3500.0] * 3), (0, [500.0] * 3)]
    fresh = _DayEvaluator(repeated, levels, "python").run_grid(0, grid, np.array([0, 1, 3]))
    assert unserved.any()
    assert [_bits(values) for values in (costs, ends, unserved)] == [_bits(values) for values in fresh]

    # One bit of one input apart, the days are run apart.
    pv = np.tile(problem.pv_dc_w[:24], 2)
    pv[24 + 12] = np.nextafter(pv[24 + 12], np.inf)
    evaluator = _DayEvaluator(replace(problem, pv_dc_w=pv), levels, "python")
    ran.clear()
    for day in (1, 0):
        evaluator.run_grid(day, grid, np.array([1]))
    assert [day for day, _ in ran] == [1, 0]


def test_the_neighbours_are_the_grid_points_an_interpolation_reads():
    from breos._daily_targets import _neighbours

    grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    for energies in ([2.5], [0.0], [9.0], [3.0], [1.0, 4.9], [5.0], [2.0, 2.2, 2.9], [-1.0, 5.0]):
        states = _neighbours(grid, np.array(energies))
        values = np.array([7.0, 1.0, -3.0, 2.0, 11.0])
        read = np.full(5, np.nan)
        read[states] = values[states]
        assert _bits(np.interp(energies, grid, read)) == _bits(np.interp(energies, grid, values))
    assert _neighbours(grid, np.array([[2.5, 2.5], [2.1, 4.5]])).tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("soc_states", [2, 7, 41])
@pytest.mark.parametrize(
    "build",
    [_varied_problem, _hold_problem, _problem, _short_problem],
    ids=["varied", "held", "repeated-days", "short"],
)
def test_the_plan_is_the_one_from_every_battery_state(monkeypatch, backend, soc_states, build):
    problem = build()
    settings = dict(target_levels=5, soc_states=soc_states, wear_cost_per_kwh=0.03, execution_backend=backend)
    starts = (500.0, 1234.5, 4500.0)
    pruned = [solve_daily_targets(problem, initial_energy_wh=start, **settings) for start in starts]
    monkeypatch.setattr("breos._daily_targets._neighbours", lambda grid, energies: np.arange(len(grid)))
    for start, plan in zip(starts, pruned, strict=True):
        full = solve_daily_targets(problem, initial_energy_wh=start, **settings)
        assert _bits(plan.targets) == _bits(full.targets)
        for name in ("objective", "stage_cost", "terminal_cost", "end_energy_wh", "wear_cost", "unserved_wh"):
            assert _bits([getattr(plan, name)]) == _bits([getattr(full, name)]), name


def _every_schedule(problem, levels, start_wh):
    """``(unserved Wh, objective)`` of each schedule of ``levels``, from production dispatch, with a free end."""
    rows = {}
    for targets in itertools.product(levels, repeat=problem.n_days):
        instructions = daily_target_instructions(problem.instructions, problem.day_starts, list(targets))
        results, cost = _priced_run(problem, instructions, initial_energy_wh=start_wh)
        rows[targets] = (results["Site_Load_Unserved"].sum(), cost)
    return rows


def test_a_plan_under_a_site_import_limit_serves_the_load_first_and_then_saves():
    # Dear off-peak energy: on cost alone it never pays to charge.
    problem = _short_problem()
    problem = replace(problem, import_price_per_kwh=np.where(problem.import_price_per_kwh == OFF_PEAK, 0.35, PEAK))
    levels = (0.0, 0.5, 1.0)
    rows = _every_schedule(problem, levels, 1200.0)
    least = min(unserved for unserved, _ in rows.values())
    cheapest = min(cost for unserved, cost in rows.values() if unserved <= least + 1e-6)
    assert least < rows[0.0, 0.0, 0.0][0] and rows[0.0, 0.0, 0.0][1] < cheapest
    plan = solve_daily_targets(
        problem, initial_energy_wh=1200.0, target_levels=levels, soc_states=81, free_terminal=True
    )
    unserved, cost = rows[tuple(plan.targets)]
    assert unserved == pytest.approx(least, abs=1e-6) and plan.unserved_wh == pytest.approx(unserved, rel=1e-3)
    assert cost == pytest.approx(cheapest, rel=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_two_day_plan_leaves_no_load_unserved_that_a_schedule_can_serve(backend):
    # 1410 Wh above the minimum cover 1010 Wh late on day 0 and the 400 Wh that
    # day 1 needs above the limit. Day 0 ends between two points of the 800 Wh
    # grid; interpolated there, day 1 seemed to miss 200 Wh, and the plan held
    # the battery and left 10 Wh of day 0 unserved.
    hours = np.arange(48)
    load = np.zeros(48)
    load[23], load[24] = 1010.0, 1400.0
    problem = DailyTargetProblem(
        pv_dc_w=np.zeros(48),
        load_w=load,
        temperature_c=np.full(48, 25.0),
        import_price_per_kwh=np.full(48, 0.2),
        export_price_per_kwh=np.zeros(48),
        day_starts=(0, 24, 48),
        instructions=DispatchInstructions(
            discharge_allowed=hours >= 23,
            reserve_fraction=np.zeros(48),
            grid_target_fraction=np.where(hours == 23, 0.0, np.nan),
            grid_charge_efficiency=1.0,
            grid_import_limit_w=math.inf,
        ),
        battery_config=_pack(
            nominal_energy_wh=20000.0,
            charge_efficiency=1.0,
            discharge_efficiency=1.0,
            standby_loss_wh=0.0,
            inverter_efficiency=1.0,
            site_import_limit_w=1000.0,
        ),
        hours_per_step=1.0,
    )
    plan = solve_daily_targets(problem, initial_energy_wh=3410.0, execution_backend=backend)
    assert plan.targets[0] == 0.0 and plan.unserved_wh == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_site_import_limit_that_does_not_bind_moves_no_plan(backend):
    free = solve_daily_targets(_problem(3), initial_energy_wh=1200.0, execution_backend=backend)
    slack = solve_daily_targets(_short_problem(50000.0), initial_energy_wh=1200.0, execution_backend=backend)
    assert _bits(slack.targets) == _bits(free.targets) and slack.unserved_wh == 0.0
    for name in ("objective", "stage_cost", "terminal_cost", "end_energy_wh"):
        assert getattr(slack, name) == getattr(free, name), name

"""The daily charge-target planner behind daily-persistence smart charging (plan step 7)."""

import itertools
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from breos._daily_targets import (
    DailyTargetProblem,
    _DayEvaluator,
    daily_target_instructions,
    solve_daily_targets,
)
from breos.battery import BatteryConfig, simulate_energy_balance
from breos.dispatch_instructions import DispatchInstructions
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
            money, wear, energy, _ = evaluator.run_priced(day, energy, level)
            cost += money + wear
        best = min(best, cost + max(0.0, 4500.0 - energy) * refill_per_wh)
    return best


@pytest.mark.parametrize("wear", [0.0, 0.05], ids=["no-wear", "wear"])
@pytest.mark.parametrize(("config", "efficiency"), [(None, 1.0), (_limited_pack(), 0.93)], ids=["plain", "limited"])
def test_the_plan_is_the_cheapest_of_every_schedule(config, efficiency, wear):
    problem = _problem(3, config=config, efficiency=efficiency)
    plan = solve_daily_targets(problem, initial_energy_wh=1200.0, wear_cost_per_kwh=wear)
    assert plan.objective == pytest.approx(_cheapest_schedule_cost(problem, efficiency, wear), rel=0, abs=1e-12)


@pytest.mark.parametrize("steps_per_day", [24, 96])
@pytest.mark.parametrize("held", [False, True])
def test_python_and_numba_plans_agree_bit_for_bit(steps_per_day, held):
    pytest.importorskip("numba")
    config = _limited_pack()
    temperature = 8.0 + 10.0 * np.sin(np.arange(3 * steps_per_day) / steps_per_day * 2 * np.pi)
    build = _hold_problem if held else _problem
    problem = build(3, config=config, steps_per_day=steps_per_day, temperature_c=temperature, efficiency=0.93)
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
    # A target at the energy already stored can leave a rounding error, in Wh.
    assert grid["worn"] == pytest.approx(0.0, abs=1e-9)
    # The wear cost is a weight on the plan, kept apart from its money.
    assert worn.stage_cost > free.stage_cost
    assert worn.wear_cost == pytest.approx(0.05 * _planned_discharge_kwh(problem, worn, 1200.0), rel=1e-12)
    assert worn.objective == worn.stage_cost + worn.wear_cost + worn.terminal_cost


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


# --- batched candidates ------------------------------------------------------


def _short_problem(limit_w=700.0):
    """Evenings whose load passes the site import limit."""
    return _problem(3, config=_pack(site_import_limit_w=limit_w))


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


def test_a_plan_over_many_stages_is_the_cheapest_of_every_schedule():
    """Each combination of three levels over six hours, run through the same dispatch."""
    n = 6
    layout = DispatchInstructions(np.ones(n, bool), np.ones(n), np.ones(n), 0.95, np.inf)
    problem = DailyTargetProblem(
        pv_dc_w=np.array([0.0, 0.0, 900.0, 0.0, 0.0, 0.0]),
        load_w=np.array([200.0, 300.0, 400.0, 900.0, 200.0, 900.0]),
        temperature_c=np.full(n, 25.0),
        import_price_per_kwh=np.array([0.10, 0.02, 0.15, 0.40, 0.05, 0.50]),
        export_price_per_kwh=np.full(n, 0.03),
        day_starts=tuple(range(n + 1)),
        instructions=layout,
        battery_config=BatteryConfig(nominal_energy_wh=2000.0, inverter_ac_capacity_w=3000.0),
        hours_per_step=1.0,
    )
    settings = {"initial_energy_wh": 500.0, "target_levels": 3, "free_terminal": True}
    plan = solve_daily_targets(problem, **settings, soc_states=401)
    costs = []
    for levels in itertools.product((0.0, 0.5, 1.0), repeat=n):
        energy, cost = 500.0, 0.0
        for step, level in enumerate(levels):
            stage = solve_daily_targets(
                problem.horizon(step, 1), initial_energy_wh=energy, target_levels=[level], free_terminal=True
            )
            energy, cost = stage.end_energy_wh, cost + stage.stage_cost
        costs.append(cost)
    assert plan.stage_cost == pytest.approx(min(costs), abs=1e-4)
    assert len(set(plan.targets)) > 1


def test_a_plan_counts_every_stage_it_plans():
    """An hour that starts between the energies that were run once ended where no cost was known, and cost nothing."""
    rng, n = np.random.default_rng(51), 24
    hours = np.arange(n)
    problem = DailyTargetProblem(
        pv_dc_w=np.round(np.maximum(0, 2500 * np.sin((hours - 6) / 12 * np.pi)) * rng.uniform(0, 1), 0),
        load_w=rng.integers(1, 30, n) * 100.0,
        temperature_c=np.full(n, 25.0),
        import_price_per_kwh=rng.integers(1, 40, n) / 100.0,
        export_price_per_kwh=rng.integers(0, 10, n) / 100.0,
        day_starts=tuple(range(n + 1)),
        instructions=DispatchInstructions(np.ones(n, bool), np.ones(n), np.ones(n), 0.95, np.inf),
        battery_config=BatteryConfig(
            nominal_energy_wh=5000.0,
            inverter_ac_capacity_w=3000.0,
            coupling="ac",
            battery_inverter_ac_capacity_w=2500.0,
            battery_inverter_efficiency=0.95,
        ),
        hours_per_step=1.0,
        soh_fraction=0.76,
    )
    plan = solve_daily_targets(problem, initial_energy_wh=1500.0, free_terminal=True)
    energy, cost = 1500.0, 0.0
    for step, level in enumerate(plan.targets):
        hour = solve_daily_targets(
            problem.horizon(step, 1), initial_energy_wh=energy, target_levels=[level], free_terminal=True
        )
        energy, cost = hour.end_energy_wh, cost + hour.stage_cost
    assert (plan.stage_cost, plan.end_energy_wh) == pytest.approx((cost, energy))

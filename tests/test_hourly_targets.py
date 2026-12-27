"""``smart_charging.target_interval = "hour"``: the day planner with one target per hour (ADR 0002 A22)."""

import itertools

import numpy as np
import pytest

from breos import App
from breos._daily_persistence import hour_starts
from breos._daily_targets import DailyTargetProblem, solve_daily_targets
from breos.battery import BatteryConfig
from breos.dispatch_instructions import DispatchInstructions
from tests.offline_app import BASE, TOU, simulate_offline

DAY = {
    "mode": "daily_persistence",
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
    "grid_charge_efficiency": 0.95,
}
HOUR = {
    **DAY,
    "charge_periods": ["off_peak", "peak"],
    "discharge_periods": ["off_peak", "peak"],
    "overlap_policy": "hold_target",
    "target_interval": "hour",
}


def _app(smart, **config):
    return simulate_offline({**BASE, "projection_years": 1, "tariff": TOU, "smart_charging": smart, **config})


def _bill(app):
    row = app._artifacts.yearly_df.iloc[0]
    return row["Import_Cost"] - row["Export_Revenue"]


def test_hour_starts():
    hourly = [(3600 * hour, 0) for hour in (22, 23, 0, 1)]
    assert hour_starts((0, 2, 4), hourly) == (0, 1, 2, 3, 4)
    # A span that starts at 05:30 keeps to the clock's hours.
    assert hour_starts((0, 8), [(19800 + 900 * step, 0) for step in range(8)]) == (0, 2, 6, 8)
    # So does a clock that goes back half an hour, from 02:00 to 01:30.
    keys = [(3600 + 900 * step, 0) for step in range(4)] + [(5400, 1), (6300, 1), (7200, 0)]
    assert hour_starts((0, 7), keys) == (0, 4, 6, 7)


def test_hourly_plan_is_the_cheapest_of_every_schedule_of_targets():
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


def test_a_plan_counts_every_hour_it_plans():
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


def test_hourly_targets_lower_the_bill_and_both_backends_agree():
    pytest.importorskip("numba")
    hourly = _app(HOUR, execution_backend="numba")
    assert _bill(hourly) < _bill(_app(DAY, execution_backend="numba"))
    record = hourly.result()["provenance"]["smart_charging"]
    assert (record["target_interval"], record["planner_version"]) == ("hour", "3")
    window = {"period": {"start": "2025-03-24", "end": "2025-04-03"}}  # With the spring clock change.
    python, numba = (_app(HOUR, execution_backend=name, **window) for name in ("python", "numba"))
    assert python._artifacts.yearly_df.equals(numba._artifacts.yearly_df)


def test_quarter_hours_of_one_hour_share_a_target():
    pytest.importorskip("numba")
    app = _app(HOUR, resolution="15min", period={"start": "2025-06-01", "end": "2025-06-06"}, execution_backend="numba")
    target = app._artifacts.projection.controller_instructions.grid_target_fraction.reshape(-1, 4)
    assert (target[24:] == target[24:, :1]).all()  # The first day has no forecast, so no target.
    assert np.ptp(target[24:, 0].reshape(-1, 24), axis=1).max() > 0


def test_day_targets_keep_their_record_and_results():
    default, stated = _app(DAY), _app({**DAY, "target_interval": "day"})
    assert default._artifacts.yearly_df.equals(stated._artifacts.yearly_df)
    assert "target_interval" not in stated.result()["provenance"]["smart_charging"]


@pytest.mark.parametrize(
    "smart, extra, message",
    [
        ({**HOUR, "charge_periods": ["off_peak"], "decision_boundary": "charge_window_start"}, {}, "each civil day"),
        ({**HOUR, "target_interval": "minute"}, {}, "target_interval"),
        (HOUR, {"export": {"site_import_limit_kva": 3.0}}, "site import limit"),
        (
            {**DAY, "mode": "fixed_target", "target_usable_fraction": 0.5, "target_interval": "hour"},
            {},
            "does not take",
        ),
    ],
)
def test_refusals(smart, extra, message):
    with pytest.raises(ValueError, match=message):
        App({**BASE, "tariff": TOU, "smart_charging": smart, **extra})

"""No dispatch policy beats the perfect-foresight LP bound on a four-day bill."""

import pandas as pd
import pytest

from breos.dispatch_instructions import DispatchInstructions
from tests.offline_app import TOU
from tools.oracles.daily_target_dp import run_daily_target_oracle
from tools.oracles.lp_bound import run_lp_bound
from tools.oracles.replay import prepare_replay, replay_instructions

BASE = {"location": "porto", "n_modules": 8, "annual_consumption_kwh": 4000, "battery_kwh": 5.0, "projection_years": 1}
FIXED = {
    "mode": "fixed_target",
    "target_usable_fraction": 0.5,
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
    "grid_charge_efficiency": 0.95,
    "grid_import_limit_w": 5000,
}

pytestmark = [
    pytest.mark.usefixtures("_patch_weather"),
    pytest.mark.filterwarnings("ignore:'projection_years'"),
]


def test_no_policy_costs_less_than_the_bound():
    end = (pd.Timestamp("2025-03-01") + pd.Timedelta(days=4)).date().isoformat()
    case = prepare_replay(
        {
            **BASE,
            "tariff": TOU,
            "smart_charging": FIXED,
            "start_date": "2025-01-01",
            "period": {"start": "2025-03-01", "end": end},
        }
    )
    dp = run_daily_target_oracle(case, target_levels=6, soc_states=9)
    greedy = replay_instructions(case, DispatchInstructions.noop(len(case.index)))
    result = run_lp_bound(case, covering={"daily_target_dp": dp.replay, "greedy": greedy})
    bound = result.bound.objective
    costs = {
        "fixed_target": result.reference.first_year_step_cost.sum(),
        "daily_target_dp": dp.replay.first_year_step_cost.sum(),
        "greedy": greedy.first_year_step_cost.sum(),
        "lp_schedule": result.lp_replay.first_year_step_cost.sum(),
    }
    assert result.bound_is_strict
    assert all(bound < cost for cost in costs.values()), (bound, costs)
    assert costs["lp_schedule"] == min(costs.values())

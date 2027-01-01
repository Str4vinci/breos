"""Prices per unit that depend on the size of the equipment (ADR 0003 E17)."""

import math

import numpy as np
import pandas as pd
import pytest

from breos import App
from breos.app_config import COSTS_TABLE
from breos.cli import _normalise_sweep_grid, _sweep_run_configs
from breos.economics import CostParams, calculate_costs, cost_params_from_config, price_at_size, size_prices

STORAGE = [[50, 500], [200, 375], [1000, 300]]
SIZED = {
    "storage_cost_per_kwh": [[2, 600], [8, 300]],
    "installation_cost_per_kwp": [[1, 900], [10, 600]],
    "inverter_cost_per_kw_hybrid": [[1, 200], [10, 100]],
    "inverter_cost_per_kw_simple": [[1, 100], [10, 50]],
}


def test_the_price_is_a_power_law_between_two_sizes_and_flat_outside():
    points = size_prices(STORAGE, "costs.storage_cost_per_kwh")
    assert [price_at_size(points, size) for size in (0, 10, 50, 200, 1000, 5000)] == [500, 500, 500, 375, 300, 300]
    # Halfway in the logarithm of the size is the geometric mean of the prices.
    assert price_at_size(points, 100) == pytest.approx(math.sqrt(500 * 375))
    sizes = np.geomspace(10, 5000, 400)
    assert (np.diff([size * price_at_size(points, size) for size in sizes]) > 0).all()


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        ([50, 500], TypeError, "In a sweep, put each price list in a list of its own"),
        ([[50, 500, 1], [60, 400, 1]], TypeError, r"\[size, price\] pairs"),
        ([[50, True], [60, 400]], TypeError, r"\[size, price\] pairs"),
        ([], ValueError, "at least two"),
        ([[50, 500]], ValueError, "at least two"),
        ([[50, 500], [50, 400]], ValueError, "sizes that rise"),
        ([[0, 500], [50, 400]], ValueError, "above 0"),
        ([[50, 500], [60, 0]], ValueError, "above 0"),
        ([[50, 500], [60, math.inf]], ValueError, "above 0"),
        ([[50, 500], [60, 400]], ValueError, r"makes size 60 cheaper in total \(24000\) than size 50 \(25000\)"),
    ],
)
def test_a_wrong_price_list_is_refused(value, error, message):
    with pytest.raises(error, match=message):
        COSTS_TABLE.validate({"storage_cost_per_kwh": value})


def test_an_equal_total_is_allowed_and_other_prices_take_no_list():
    assert size_prices([[3, 0.1], [30, 0.01]], "x") == ((3.0, 0.1), (30.0, 0.01))
    with pytest.raises(TypeError, match="module_cost_per_w"):
        COSTS_TABLE.validate({"module_cost_per_w": STORAGE})
    with pytest.raises(TypeError, match="module_cost_per_w.*only"):
        cost_params_from_config({"module_cost_per_w": STORAGE})


def test_costs_are_those_of_the_prices_at_the_system_size():
    sized = cost_params_from_config({**SIZED, "battery_inverter_cost_per_kw": [[1, 300], [4, 150]]})
    assert math.isnan(sized.battery_cost_per_kwh)  # never a number before the size is known
    system = {"n_modules": 10, "module_power_w": 400.0, "inverter_ac_capacity_w": 3000.0}
    for battery_wh, coupling, battery_inverter_w in ((4000.0, "dc", None), (4000.0, "ac", 2000.0), (0.0, "dc", None)):
        plain = CostParams(
            battery_cost_per_kwh=600 * 0.5**0.5,
            installation_cost_per_kwp=900 * (600 / 900) ** math.log10(4),
            inverter_cost_per_kw=200 * 0.5 ** math.log10(3),
            inverter_cost_per_kw_nobatt=100 * 0.5 ** math.log10(3),
            battery_inverter_cost_per_kw=300 * 0.5**0.5,
        )
        args = dict(
            battery_capacity_wh=battery_wh,
            battery_coupling=coupling,
            battery_inverter_ac_capacity_w=battery_inverter_w,
            **system,
        )
        assert calculate_costs(cost_params=sized, **args) == pytest.approx(calculate_costs(cost_params=plain, **args))


def _app(costs):
    run = App(
        {
            "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "UTC"},
            "start_date": "2023-01-01",
            "n_modules": 10,
            "annual_consumption_kwh": 3500,
            "battery_kwh": 4.0,
            "projection_years": 4,
            "battery_eol_percentage": 0.97,
            "terminal_value": {"basis": "battery_health_fraction"},
            "costs": costs,
        }
    )
    run.simulate()
    return run


def test_the_app_replacements_residual_value_and_revalue_use_the_price_at_the_size(_patch_weather):
    sized = _app(SIZED)
    result = sized.result()
    used = result["provenance"]["economics"]["size_prices"]
    assert set(used) == set(SIZED) - {"inverter_cost_per_kw_simple"}  # a hybrid inverter is paid
    assert used["storage_cost_per_kwh"] == {"size": 4.0, "unit": "kWh", "price_per_unit": pytest.approx(600 * 0.5**0.5)}
    assert result["provenance"]["resolved_config"]["costs"] == SIZED

    numbers = {key: entry["price_per_unit"] for key, entry in used.items()}
    plain = _app(numbers)
    expected = plain.result()
    assert "size_prices" not in expected["provenance"]["economics"]
    assert expected["battery_replacements"] > 0
    revalued = (sized.revalue({"costs": numbers}), plain.revalue({"costs": SIZED}))
    pd.testing.assert_frame_equal(sized._artifacts.cost_projection, plain._artifacts.cost_projection)
    for other in (result, *revalued):
        for name in ("npv_savings", "total_investment", "lcoe_per_kwh"):
            assert other[name] == expected[name], name


def test_the_optimizer_prices_each_design_at_its_own_size(synthetic_weather):
    pytest.importorskip("pymoo")
    from breos.load_profiles import load_profile
    from breos.optimization import evaluate_design_list, optimize_system_multi_objective

    load = load_profile("demandlib_h0", 3500, start_date="2023-01-01", timezone="UTC")
    config = {
        "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "UTC"},
        "constraints": {"budget": 6000.0, "max_area_m2": 100.0, "max_modules": 8, "max_battery_kwh": 6.0},
        "simulation": {"resolution": "h", "years_projection": 2},
        "optimization": {"method": "size_grid", "max_designs": 60},
    }
    designs = pd.DataFrame({"Modules": [4, 8, 8], "Battery_kWh": [0.0, 4.0, 6.0], "Tilt": 30.0, "Azimuth": 180.0})

    def listed(costs, rows):
        table = evaluate_design_list(synthetic_weather, load, {**config, "costs": costs}, designs=rows)
        return table.details["evaluated"]

    table = listed(SIZED, designs)
    prices = table[[f"Projected_Unit_Price_{key}" for key in sorted(SIZED)]]
    assert np.isnan(prices.iloc[0]["Projected_Unit_Price_storage_cost_per_kwh"])
    assert np.isnan(prices.iloc[0]["Projected_Unit_Price_inverter_cost_per_kw_hybrid"])
    for row in range(3):
        numbers = {key: prices.iloc[row][f"Projected_Unit_Price_{key}"] for key in SIZED}
        alone = listed({k: v for k, v in numbers.items() if v == v}, designs.iloc[[row]]).iloc[0]
        for name in ("Projected_Initial_Cost", "Projected_NPV"):
            assert alone[name] == table.iloc[row][name]

    # A design at the limit of the budget is kept by the check before the simulation and by the score.
    budget = float(table.iloc[1]["Projected_Initial_Cost"])
    for limit, kept in ((budget, True), (np.nextafter(budget, 0), False)):
        config["constraints"]["budget"] = float(limit)
        found = optimize_system_multi_objective(synthetic_weather, load, {**config, "costs": SIZED}).details[
            "evaluated"
        ]
        feasible = found[found["Projected_Initial_Cost"] <= limit]
        assert len(feasible) and (feasible["Constraint_Budget"] <= 0).all()
        at = listed(SIZED, designs.iloc[[1]]).iloc[0]
        assert (at["Constraint_Budget"] <= 0) == kept


def test_a_sweep_takes_a_price_list_in_a_list_of_its_own():
    grid = _normalise_sweep_grid({"costs": {"storage_cost_per_kwh": [400, STORAGE]}})
    runs = _sweep_run_configs({"costs": {}}, grid)
    assert [config["costs"]["storage_cost_per_kwh"] for _, config in runs] == [400, STORAGE]


def test_sizes_of_one_total_cost_exactly_that_total():
    points = size_prices([[10, 500], [20, 250]], "x")
    sizes = np.linspace(10, 20, 1001)
    totals = np.array([size * price_at_size(points, size) for size in sizes])
    assert (totals <= 5000.0).all()
    np.testing.assert_allclose(totals, 5000.0, rtol=1e-15)
    # Both budget checks of the optimizer read this investment.
    params = cost_params_from_config(
        {"storage_cost_per_kwh": points, "other_costs": 1000, "installation_cost_battery": 0}
    )
    for size in range(10, 21):
        costs = calculate_costs(0, 400.0, size * 1000.0, params)
        assert costs["total_initial_cost"] <= 6000.0


def test_monte_carlo_records_the_prices_used(tmp_path, write_multiyear_weather):
    from breos.montecarlo import MonteCarloSettings, run_montecarlo

    weather = write_multiyear_weather(tmp_path / "multi.csv")
    settings = MonteCarloSettings(weather_file=str(weather), n_runs=2, years_per_run=2, seed=1, n_procs=1)
    config = {"location": "porto", "n_modules": 8, "annual_consumption_kwh": 4000, "battery_kwh": 4.0}

    def study(costs):
        return run_montecarlo({**config, "projection_years": 2, "costs": costs}, settings)

    sized = study(SIZED)
    used = sized.provenance["economics"]["size_prices"]
    plain = study({key: entry["price_per_unit"] for key, entry in used.items()})
    pd.testing.assert_series_equal(sized.runs["npv_savings"], plain.runs["npv_savings"])

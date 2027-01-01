"""Support and a loan in the sizing search and in a list of designs."""

import json
import sqlite3
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymoo")

from breos import pick_designs
from breos.financing import (
    Loan,
    Support,
    financed_projection,
    fitted_financing,
    fitted_own_money,
    own_money_over,
    owner_payments,
)
from breos.load_profiles import load_profile
from breos.optimization import (
    NoFeasibleDesignError,
    evaluate_design_list,
    evaluate_projected_design,
    optimize_system_multi_objective,
)
from breos.optimization_config import resolve_optimization_config
from breos.plotting import plot_pareto_front

CONFIG = {
    "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "UTC"},
    "constraints": {"budget": 100000.0, "max_area_m2": 100.0, "max_modules": 12, "max_battery_kwh": 6.0},
    "simulation": {"resolution": "h", "years_projection": 3},
    "optimization": {"method": "size_grid", "max_designs": 60},
}
SUPPORT = [{"share": 0.3, "cap": 1500.0, "paid_in_years": [2]}, {"amount": 200.0}]
LOAN = {"share": 0.4, "rate": 0.04, "years": 2}
FINANCED = {"support": SUPPORT, "loan": LOAN, "financials": {"npv_objective": "financed"}}
DESIGNS = pd.DataFrame({"Modules": [4, 4, 10], "Battery_kWh": [0.0, 5.0, 6.0], "Tilt": 30.0, "Azimuth": 180.0})


@pytest.fixture
def run(synthetic_weather):
    def call(function, tables=None, **arguments):
        load = load_profile("demandlib_h0", 3500, start_date="2023-01-01", timezone="UTC")
        config = dict(CONFIG)
        for name, table in (tables or {}).items():
            merged = name != "optimization" and isinstance(table, dict)
            config[name] = {**CONFIG.get(name, {}), **table} if merged else table
        return function(synthetic_weather, load, config, **arguments)

    return call


def _list(run, tables=None, **arguments):
    return run(evaluate_design_list, tables, designs=DESIGNS, **arguments).details["evaluated"]


def test_a_design_has_the_owners_money_of_its_projection(run):
    design = run(evaluate_projected_design, FINANCED, n_modules=4, battery_kwh=5.0, tilt=30.0, azimuth=180.0)
    owner = financed_projection(design.financial, [Support(**scheme) for scheme in SUPPORT], Loan(**LOAN))
    metrics = design.metrics
    assert metrics["Projected_IRR"] == pytest.approx(financed_projection(design.financial).irr)
    assert metrics["Projected_Financed_NPV"] == pytest.approx(owner.npv)
    assert metrics["Projected_Own_Money"] == pytest.approx(owner.own_money)
    assert metrics["Projected_Support_Total"] == pytest.approx(owner.support_total)
    assert metrics["Projected_Loan_Payment_per_Year"] == pytest.approx(owner.loan_payment_per_year)
    assert metrics["Projected_Lowest_Cash_Balance"] == pytest.approx(owner.lowest_cash_balance)
    assert not metrics["Projected_Support_Limited"] and not metrics["Projected_Loan_Limited"]
    assert design.provenance["financing"] == {"support": SUPPORT, "loan": LOAN, "npv_objective": "financed"}
    # The list gives the same, and the columns of a design without a battery too.
    table = _list(run, FINANCED)
    for name in (name for name in table if name.startswith("Projected_") and table[name].dtype == float):
        np.testing.assert_allclose(table[name].iloc[1], metrics[name], rtol=1e-12, err_msg=name)
    assert table["Projected_Financed_NPV"].notna().all()


def test_support_and_loan_leave_the_other_columns_as_they_are(run):
    plain = _list(run)
    with pytest.warns(UserWarning, match="npv_objective = 'financed'"):
        beside = _list(run, {"support": SUPPORT, "loan": LOAN})
    pd.testing.assert_frame_equal(beside[list(plain)], plain)
    financed = _list(run, FINANCED)
    np.testing.assert_array_equal(financed["NPV"], plain["NPV"])
    np.testing.assert_array_equal(financed["Objective_NPV"], beside["Projected_Financed_NPV"])


def test_designs_are_valued_after_the_tax_on_export(run):
    plain = _list(run)
    tax = {"rate": 0.3, "free_income": 50.0}
    taxed = _list(run, {"export_tax": tax})
    design = run(
        evaluate_projected_design, {"export_tax": tax}, n_modules=10, battery_kwh=6.0, tilt=30.0, azimuth=180.0
    )
    due = design.financial["Cost_Export_Tax"]
    np.testing.assert_allclose(due, 0.3 * (design.financial["Revenue_Export"] - 50.0))
    assert due.gt(0).all()
    untaxed = run(evaluate_projected_design, n_modules=10, battery_kwh=6.0, tilt=30.0, azimuth=180.0)
    np.testing.assert_allclose(design.financial["Cost_System_Annual"] - untaxed.financial["Cost_System_Annual"], due)
    # The search values its designs from the rows alone.
    assert taxed["NPV"].iloc[2] == pytest.approx(design.metrics["Projected_NPV"], rel=1e-12)
    assert taxed["NPV"].iloc[2] < plain["NPV"].iloc[2]
    assert design.provenance["economics"]["export_tax"] == tax


def _plotted(designs):
    figure = plot_pareto_front(designs)
    plt.close(figure)
    return figure.axes[0].get_ylabel()


def test_the_objective_moves_the_search_the_picks_and_the_plot(run):
    # A grant that pays for a battery makes one worth buying.
    grant = {"support": [{"amount": 6000.0}], "financials": {"npv_objective": "financed"}}
    plain, financed = run(optimize_system_multi_objective), run(optimize_system_multi_objective, grant)
    assert plain.details["objective_names"][1] == "Projected_NPV"
    assert financed.details["objective_names"][1] == "Projected_Financed_NPV"
    table = financed.details["evaluated"]
    best = pick_designs(financed, []).iloc[0]
    assert best["Objective_NPV"] == table.loc[table["Feasible"], "Projected_Financed_NPV"].max()
    assert best["Projected_Initial_Cost"] > pick_designs(plain, []).iloc[0]["Projected_Initial_Cost"]
    levels = pick_designs(financed, [0.3])
    gap = levels["Objective_NPV"] - levels["Objective_NPV"].iloc[0]
    np.testing.assert_allclose(levels["NPV_vs_Best"], gap)
    assert _plotted(financed).startswith("NPV with support and loan")
    assert _plotted(plain).startswith("NPV savings")
    assert _plotted(table).startswith("NPV with support and loan")
    assert _plotted(table.drop(columns="Projected_Financed_NPV")).startswith("NPV that the search")
    # A free loan without discounting changes no NPV, so only the result says which one was the objective.
    free = {"loan": {"share": 0.5, "rate": 0.0, "years": 2}, "financials": {"discount_rate": 0.0}}
    with pytest.warns(UserWarning, match="npv_objective"):
        free = run(evaluate_design_list, free, designs=DESIGNS)
    assert _plotted(free).startswith("NPV savings")


def test_the_own_money_limit(run):
    limits = {"max_own_money": 3000.0}
    result = run(optimize_system_multi_objective, {**FINANCED, "constraints": limits})
    table = result.details["evaluated"]
    np.testing.assert_allclose(table["Constraint_Own_Money"], table["Projected_Own_Money"] - 3000.0)
    assert (table["Projected_Own_Money"] <= 3000.0).all() and table["Projected_Initial_Cost"].max() > 3000.0
    # Without support or a loan the owner pays the whole investment.
    table = _list(run, {"constraints": limits})
    np.testing.assert_allclose(table["Constraint_Own_Money"], table["Projected_Initial_Cost"] - 3000.0)
    with pytest.raises(NoFeasibleDesignError, match="constraints.max_own_money"):
        run(optimize_system_multi_objective, {"constraints": {"max_own_money": 1.0}})
    # An NSGA-II search with a ZEB constraint too keeps each value under its own name.
    nsga2 = {"method": "nsga2", "pop_size": 8, "n_gen": 2, "seed": 1}
    tables = {**FINANCED, "optimization": nsga2, "constraints": {**limits, "enforce_zeb": True}}
    try:
        table = run(optimize_system_multi_objective, tables).details["evaluated"]
    except NoFeasibleDesignError as error:
        table = error.evaluated
    np.testing.assert_allclose(table["Constraint_ZEB"], 1.0 - table["Projected_ZEB_Ratio"])
    np.testing.assert_allclose(table["Constraint_Own_Money"], table["Projected_Own_Money"] - 3000.0)


def test_a_restart_file_from_before_support_still_works(run, tmp_path):
    _list(run, restart_file=tmp_path / "plain.breos")
    with sqlite3.connect(tmp_path / "plain.breos") as connection:
        header = json.loads(connection.execute("SELECT content FROM header").fetchone()[0])["config"]
    new = {"support", "loan", "financials.npv_objective", "constraints.max_own_money"}
    assert "constraints.budget" in header and not new & set(header)
    with pytest.raises(ValueError, match="npv_objective was not set"):
        _list(run, FINANCED, restart_file=tmp_path / "plain.breos")


@pytest.mark.parametrize(
    ("support", "loan", "expected", "limited"),
    [
        ([{"amount": 900}], {"amount": 200, "rate": 0.0, "years": 2}, (900, 100, 0), (False, True)),
        ([{"amount": 900}, {"amount": 300, "paid_in_years": [2]}], None, (750, 0, 250), (True, False)),
        ([{"amount": 1500}], {"share": 0.5, "rate": 0.0, "years": 2}, (1000, 0, 0), (True, True)),
        ([{"share": 1.0, "paid_in_years": [2]}], {"share": 1.0, "rate": 0.0, "years": 2}, (0, 1000, 0), (False, False)),
        ([], None, (0, 0, 1000), (False, False)),
    ],
)
def test_what_does_not_fit_a_small_design_is_reduced(support, loan, expected, limited):
    schemes, borrowed, *flags = fitted_financing(
        1000.0, [Support(**scheme) for scheme in support], loan and Loan(**loan)
    )
    paid, money, _, _ = owner_payments(1000.0, 3, schemes, borrowed)
    own = fitted_own_money(1000.0, 3, [Support(**scheme) for scheme in support], loan and Loan(**loan))
    assert (paid[0], money[0], own) == pytest.approx(expected) and tuple(flags) == limited


def test_settings_that_cannot_work_are_refused():
    def resolve(**tables):
        return resolve_optimization_config({**CONFIG, **tables})

    with pytest.raises(ValueError, match=r"needs \[\[support\]\] or a \[loan\]"):
        resolve(financials={"npv_objective": "financed"})
    with pytest.raises(ValueError, match="after the project of 3 years"):
        resolve(support=[{"amount": 1.0, "paid_in_years": [4]}])
    with pytest.raises(TypeError, match=r"\[\[support\]\]"):
        resolve(support={"amount": 1.0})
    with pytest.raises(ValueError, match="principal|rate"):
        resolve(loan={"principal": 1.0})
    with pytest.warns(UserWarning, match="constraints.budget too"):
        resolve(constraints={"max_own_money": 3000.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve(constraints={"max_own_money": 3000.0, "budget": 9000.0})


def test_a_limit_that_the_own_money_meets_exactly_is_met():
    # 3000 less 10 % and 57 % is 990 and a rounding error.
    own = fitted_own_money(3000.0, 20, [Support(share=0.1)], Loan(share=0.57, rate=0.04, years=5))
    assert own != 990.0 and own_money_over(own, 990.0, 3000.0) == 0.0
    assert own_money_over(own, 989.99, 3000.0) == pytest.approx(0.01)
    # One cent left to borrow is still borrowed.
    assert fitted_own_money(1000.01, 20, [Support(amount=1000.0)], Loan(amount=500.0, rate=0.04, years=5)) == 0.0


def test_the_grid_finds_the_one_size_within_the_own_money(run):
    # The payment of year one shrinks the support of a small design, so only the largest size needs no own money.
    sizes = pd.DataFrame({"Modules": [1, 2, 1, 2], "Battery_kWh": [0.0, 0.0, 1.0, 1.0], "Tilt": 30.0, "Azimuth": 180.0})
    costs = run(evaluate_design_list, designs=sizes).details["evaluated"]["Projected_Initial_Cost"]
    later = 0.75 * (costs[3] + costs[:3].max()) / 2.0
    tables = {
        "support": [{"share": 0.5}, {"amount": later, "paid_in_years": [1]}],
        "loan": {"share": 0.6, "rate": 0.04, "years": 2},
        "financials": {"npv_objective": "financed"},
        "constraints": {"max_own_money": 0.0, "max_modules": 2, "max_battery_kwh": 1.0},
    }
    feasible = run(evaluate_design_list, tables, designs=sizes).details["evaluated"]["Feasible"]
    assert feasible.tolist() == [False, False, False, True]
    table = run(optimize_system_multi_objective, tables).details["evaluated"]
    assert set(zip(table["Modules"], table["Battery_kWh"], strict=True)) == {(2, 1.0)}


def test_the_flags_of_each_table_are_true_or_false(run):
    nsga2 = {"method": "nsga2", "pop_size": 4, "n_gen": 1, "seed": 1}
    details = run(optimize_system_multi_objective, {**FINANCED, "optimization": nsga2}).details
    for table in (details["pareto"], details["evaluated"]):
        assert table["Projected_Loan_Limited"].dtype == table["Projected_Support_Limited"].dtype == bool

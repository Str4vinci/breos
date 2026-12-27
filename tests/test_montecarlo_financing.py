"""``[[support]]`` and ``[loan]`` in Monte Carlo."""

import numpy as np
import pytest

from breos.app_config import resolve_app_config, support_and_loan
from breos.financing import financed_projection
from breos.montecarlo import MonteCarloSettings, build_year_cache, run_montecarlo

BASE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 3500,
    "battery_kwh": 5.0,
    "cost_preset": "residential_pt",
    # Old enough to be replaced within the study.
    "battery_eol_percentage": 0.98,
    "battery_replacement_min_remaining_years": 1.0,
}
FINANCED = {
    "support": [{"share": 0.3, "cap": 1500.0, "paid_in_years": [2]}, {"amount": 200}],
    "loan": {"share": 0.3, "rate": 0.0432, "years": 8},
}
OWNER = ["financed_npv", "financed_payback_year", "financed_irr", "lowest_cash_balance"]


@pytest.fixture
def study(tmp_path, write_multiyear_weather):
    weather = tmp_path / "weather_file.csv"
    write_multiyear_weather(weather, years=(2020, 2021, 2022))

    def run(config, years=6, cached=False, file=None, old=None, **settings):
        settings = MonteCarloSettings(
            weather_file=str(weather), years_per_run=years, **{"n_runs": 3, "seed": 5, "target_year": 2026, **settings}
        )
        return run_montecarlo(
            config,
            settings,
            year_cache=build_year_cache(config, settings) if cached else None,
            restart_file=file and tmp_path / file,
            extend_from=old and tmp_path / old,
        )

    return run


def test_each_run_has_the_owners_money_of_its_yearly_table(study):
    result = study({**BASE, **FINANCED}, years=20, collect_yearly=True)
    support, loan = support_and_loan(resolve_app_config({**BASE, **FINANCED}).cfg)
    assert result.yearly["Cost_Replacement"].gt(0).any()
    for run, table in result.yearly.groupby("run"):
        row = result.runs.set_index("run").loc[run]
        table = table.reset_index(drop=True)
        rate = result.provenance["resolved_config"]["discount_rate"]
        first = table.iloc[0]
        table.attrs = {
            "discount_rate": rate,
            "total_investment": first["Cost_System_Cumulative"] - first["Cost_System_Annual"],
        }
        alone, owner = financed_projection(table), financed_projection(table, support, loan)
        assert row["irr"] == pytest.approx(alone.irr, abs=1e-9)
        assert row["financed_irr"] == pytest.approx(owner.irr, abs=1e-9)
        assert row["financed_npv"] == pytest.approx(owner.npv, abs=1e-6)
        assert row["lowest_cash_balance"] == pytest.approx(owner.lowest_cash_balance, abs=1e-6)
        record = result.provenance["financing"]
        assert record["own_money"] == pytest.approx(owner.own_money)
        assert record["support_total"] == pytest.approx(owner.support_total)
        assert (record["loan_payment_per_year"], record["debt_at_end"]) == pytest.approx(
            (owner.loan_payment_per_year, owner.debt_at_end)
        )


def test_support_and_loan_change_nothing_else(study):
    plain, financed = study(BASE), study({**BASE, **FINANCED})
    assert financed.runs[list(plain.runs)].equals(plain.runs)
    assert set(financed.runs) - set(plain.runs) == set(OWNER) and "financing" not in plain.provenance
    # One support on day one moves every run by the same amount.
    grant = study({**BASE, "support": [{"amount": 1000}]}).runs
    np.testing.assert_allclose(grant["financed_npv"] - grant["npv_savings"], 1000.0)
    assert "payback_probability" in financed.summary["financed_payback_year"]
    # The frames, more workers and a prepared cache give the same bits.
    for settings in ({"collect_yearly": True}, {"n_procs": 2}, {"cached": True}):
        assert study({**BASE, **FINANCED}, **settings).runs.equals(financed.runs), settings


def test_a_longer_study_from_a_restart_file_prices_support_and_loan_again(study):
    config = {**BASE, **FINANCED}
    study(config, years=4, file="short.breos")
    longer = study(config, years=6, file="long.breos", old="short.breos")
    assert longer.runs.equals(study(config).runs)


@pytest.mark.parametrize("cached", [False, True])
def test_the_years_of_the_study_limit_the_support(study, cached):
    late = {**BASE, "support": [{"amount": 500, "paid_in_years": [5]}]}
    assert len(study({**late, "projection_years": 3}, cached=cached).runs) == 3
    with pytest.raises(ValueError, match="after the project of 4 years"):
        build_year_cache(late, MonteCarloSettings(weather_file="unused.csv", years_per_run=4))
    with pytest.raises(ValueError, match="after the project of 4 years"):
        study({**late, "projection_years": 12}, years=4, cached=cached)


def test_a_study_in_which_no_run_has_a_return_says_so(study):
    # Paid in full by others: no own money, so no return on it. 0.29 and 0.71 of it add up to slightly less than all.
    result = study({**BASE, "support": [{"share": 0.29}], "loan": {"share": 0.71, "rate": 0.04, "years": 5}})
    assert result.summary["financed_irr"] == {"count": 0, "n_runs": 3}
    assert result.provenance["financing"]["own_money"] == 0.0


def test_uncertain_prices_reach_the_owners_money(study):
    prices = {"import_price_uncertainty": 0.1, "export_price_uncertainty": 0.1, "price_correlation": 0.5}
    grant = {**BASE, "support": [{"amount": 1000}]}
    known, uncertain = study(grant), study(grant, **prices)
    assert not uncertain.runs["irr"].equals(known.runs["irr"])
    np.testing.assert_allclose(uncertain.runs["financed_npv"] - uncertain.runs["npv_savings"], 1000.0)
    assert uncertain.summary["financed_npv"]["negative_probability"] == (uncertain.runs["financed_npv"] < 0).mean()
    assert study(grant, **prices, collect_yearly=True).runs.equals(uncertain.runs)

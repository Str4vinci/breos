"""``[[tariff_change]]``: the system's tariff and battery control from a later project year (ADR 0002 A21)."""

import pytest

from breos import App
from tests.offline_app import BASE, CREDIT, FLAT_REFERENCE, TOU, offline_weather, simulate_offline

FLAT = {
    "currency": "EUR",
    "import_prices": {"all": 0.16},
    "export_prices": {"all": 0.03},
    "fixed_charge_per_day": 0.35,
}
CHARGING = {
    "mode": "fixed_target",
    "target_usable_fraction": 0.8,
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
    "grid_charge_efficiency": 0.95,
}
TARIFF_RUN = {**BASE, "tariff": TOU}
SYSTEM_MONEY = ["Import_Cost", "Export_Revenue", "Grid_Charge_Cost", "Fixed_Charge"]
NO_SYSTEM_MONEY = ["Baseline_Import_Cost", "Baseline_Fixed_Charge"]


def _yearly(config):
    return simulate_offline(config)._artifacts.yearly_df


def _change(tariff=FLAT, year=3, **extra):
    return [{"from_year": year, "tariff": tariff, **extra}]


@pytest.mark.parametrize("smart", [None, CHARGING], ids=["greedy", "charging"])
def test_a_change_to_the_same_tariff_changes_nothing(smart):
    config = {**TARIFF_RUN, "smart_charging": smart}
    same = _change(TOU, 2, **({} if smart is None else {"smart_charging": smart}))
    before, after = simulate_offline(config).result(), simulate_offline({**config, "tariff_change": same}).result()
    for key in ("npv_savings", "lcoe_per_kwh", "payback_year", "financial_projection", "yearly"):
        assert after.get(key) == before.get(key), key


@pytest.mark.parametrize("reference", [None, FLAT_REFERENCE], ids=["first tariff", "reference tariff"])
def test_later_years_pay_the_new_tariff_and_the_no_system_household_keeps_its_own(reference):
    config = {**TARIFF_RUN, "reference_tariff": reference}
    first, second = _yearly(config), _yearly({**config, "tariff": {**TOU, **FLAT}})
    changed = _yearly({**config, "tariff_change": _change({**TOU, **FLAT})})
    assert changed.loc[:1, SYSTEM_MONEY].equals(first.loc[:1, SYSTEM_MONEY])
    assert changed.loc[2:, SYSTEM_MONEY].equals(second.loc[2:, SYSTEM_MONEY])
    assert changed[NO_SYSTEM_MONEY].equals(first[NO_SYSTEM_MONEY])
    # Self-consumption never reads a price, so a flat tariff is the bi-hourly one with equal prices.
    flat = _yearly({**config, "tariff_change": _change()})
    assert flat[SYSTEM_MONEY].to_numpy() == pytest.approx(changed[SYSTEM_MONEY].to_numpy())


@pytest.mark.parametrize("backend", ["python", "numba"])
def test_the_battery_stops_charging_from_the_grid_when_the_change_says_so(backend):
    if backend == "numba":
        pytest.importorskip("numba")
    config = {**TARIFF_RUN, "execution_backend": backend, "smart_charging": CHARGING}
    app = simulate_offline({**config, "tariff_change": _change(smart_charging={"mode": "disabled"})})
    cost = app._artifacts.yearly_df["Grid_Charge_Cost"]
    assert (cost[:2] > 0).all() and cost[2] == 0
    records = app.result()["provenance"]["tariff_changes"]
    assert [record["from_year"] for record in records] == [3]
    assert "smart_charging" not in records[0]


def test_grid_charging_can_start_with_a_change():
    app = simulate_offline({**TARIFF_RUN, "tariff_change": _change(TOU, smart_charging=CHARGING)})
    cost = app._artifacts.yearly_df["Grid_Charge_Cost"]
    assert (cost[:2] == 0).all() and cost[2] > 0
    result = app.result()
    assert result["provenance"]["tariff_changes"][0]["smart_charging"]["mode"] == "fixed_target"
    assert result["smart_charging"]["mode"] == "disabled"
    assert [row["grid_charge_ac_kwh"] > 0 for row in result["smart_charging"]["yearly"]] == [False, False, True]


def test_a_project_can_start_on_a_flat_tariff():
    changed = _yearly({**BASE, "tariff": FLAT, "tariff_change": _change(TOU)})
    first = _yearly({**TARIFF_RUN, "tariff_change": _change(FLAT, 2) + _change(TOU, 3)})
    assert changed.loc[1:, SYSTEM_MONEY].equals(first.loc[1:, SYSTEM_MONEY])


def test_a_network_credit_that_ends_counts_as_zero_afterwards():
    yearly = _yearly({**TARIFF_RUN, "tariff": {**TOU, "annual_network_credit": CREDIT}, "tariff_change": _change()})
    assert (yearly["Network_Credit"][:2] > 0).all() and yearly["Network_Credit"][2] == 0
    assert (yearly["Baseline_Network_Credit"] > 0).all()


def test_revalue_simulates_again_with_a_change_before_or_after():
    plain, changed = simulate_offline(TARIFF_RUN), simulate_offline({**TARIFF_RUN, "tariff_change": _change()})
    with offline_weather():
        added = plain.revalue({"tariff_change": _change()})
        removed = changed.revalue({"tariff_change": None})
    for revalued, fresh in ((added, changed), (removed, plain)):
        assert revalued["npv_savings"] == fresh.result()["npv_savings"]
        assert revalued["provenance"]["revaluation"]["method"] == "resimulated"


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"tariff": None}, r"needs a \[tariff\]"),
        ({"tariff_change": _change(year=9)}, "after the project"),
        ({"tariff_change": _change(year=3) + _change(year=3)}, "later than"),
        ({"smart_charging": CHARGING}, "say how the battery runs"),
        ({"tariff_change": _change({**FLAT, "currency": "GBP"})}, "GBP"),
        ({"tariff_change": _change(smart_charging=CHARGING)}, "period"),
        ({"period": {"start": "2025-01-01", "end": "2025-02-01"}}, "not supported with"),
        (
            {
                "smart_charging": {
                    "mode": "daily_persistence",
                    "charge_periods": ["off_peak"],
                    "discharge_periods": ["peak"],
                    "grid_charge_efficiency": 0.95,
                },
                "tariff_change": _change(smart_charging={"mode": "disabled"}),
            },
            "daily_persistence",
        ),
    ],
)
def test_refusals(changes, message):
    with pytest.raises(ValueError, match=message):
        App({**TARIFF_RUN, "tariff_change": _change(), **changes})


def test_monte_carlo_refuses_a_change():
    from breos.montecarlo import MonteCarloSettings, run_montecarlo

    with pytest.raises(ValueError, match="'tariff_change' is not supported with Monte Carlo"):
        run_montecarlo({**TARIFF_RUN, "tariff_change": _change()}, MonteCarloSettings(weather_file="unused.csv"))


def test_a_tariff_that_is_not_a_table_is_refused_by_name():
    with pytest.raises(TypeError, match="'tariff' must be a table"):
        App({**BASE, "tariff": "flat", "tariff_change": _change()})

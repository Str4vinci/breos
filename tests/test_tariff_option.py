"""``[[tariff_option]]``: each project year on the cheapest tariff on offer (ADR 0002 A24)."""

from datetime import date

import numpy as np
import pytest

from breos import App
from breos.cli import _resolved_config_summary
from tests.offline_app import BASE, CREDIT, FIXED_TARGET, FLAT_REFERENCE, TOU, revalue_offline, simulate_offline

FLAT = {
    "currency": "EUR",
    "import_prices": {"all": 0.16},
    "export_prices": {"all": 0.03},
    "fixed_charge_per_day": 0.35,
}
SYSTEM_MONEY = ["Import_Cost", "Export_Revenue", "Fixed_Charge"]
NO_SYSTEM_MONEY = ["Baseline_Import_Cost", "Baseline_Fixed_Charge"]
MONEY_RESULTS = ("npv_savings", "lcoe_per_kwh", "payback_year", "financial", "yearly")


def _offers(*offers):
    return {**BASE, "tariff_option": [{"name": name, **tariff} for name, tariff in offers]}


def _records(result):
    return {record["name"]: record for record in result["provenance"]["tariff_options"]}


@pytest.mark.parametrize("backend", ["python", "numba"])
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"resolution": "15min"},
        {"start_date": "2024-01-01"},
        {"reference_tariff": FLAT_REFERENCE},
        {"export": {"site_import_limit_kva": 0.4}},
    ],
    ids=["hourly", "15min", "leap", "reference", "site limit"],
)
def test_one_tariff_offered_twice_is_the_plain_run(extra, backend):
    if backend == "numba":
        pytest.importorskip("numba")
    base = {**BASE, **extra, "execution_backend": backend}
    tariff = {**TOU, "annual_network_credit": CREDIT}
    options = _offers(("a", tariff), ("b", tariff))["tariff_option"]
    plain = simulate_offline({**base, "tariff": tariff}).result()
    chosen = simulate_offline({**base, "tariff_option": options}).result()
    for key in MONEY_RESULTS:
        assert chosen[key] == plain[key], key
    assert "tariff_option" not in plain["provenance"]["resolved_config"]
    assert chosen["tariff_by_year"] == ["a"] * 3
    assert chosen["reference_tariff_by_year"] == (None if "reference_tariff" in extra else ["a"] * 3)


def test_each_household_pays_its_own_cheapest_tariff():
    # The system imports less and exports, so it can prefer another tariff than the home without it.
    exporter = {**FLAT, "import_prices": {"all": 0.30}, "export_prices": {"all": 0.29}}
    app = simulate_offline(_offers(("flat", FLAT), ("exporter", exporter)))
    result, yearly = app.result(), app._artifacts.yearly_df
    assert result["tariff_by_year"] == ["exporter"] * 3
    assert result["reference_tariff_by_year"] == ["flat"] * 3
    runs = {
        name: simulate_offline({**BASE, "tariff": {**TOU, **tariff}})._artifacts.yearly_df
        for name, tariff in (("flat", FLAT), ("exporter", exporter))
    }
    assert yearly[SYSTEM_MONEY].to_numpy() == pytest.approx(runs["exporter"][SYSTEM_MONEY].to_numpy())
    assert yearly[NO_SYSTEM_MONEY].to_numpy() == pytest.approx(runs["flat"][NO_SYSTEM_MONEY].to_numpy())
    bills = _records(result)
    for name, frame in runs.items():
        year1 = frame.iloc[0]
        assert bills[name]["bill_by_year"][0] == pytest.approx(
            year1["Import_Cost"] - year1["Export_Revenue"] + year1["Fixed_Charge"]
        )
        assert bills[name]["no_system_bill_by_year"][0] == pytest.approx(
            year1["Baseline_Import_Cost"] + year1["Baseline_Fixed_Charge"]
        )


def test_the_escalation_of_the_prices_alone_can_change_the_cheapest():
    config = {
        **_offers(("low", FLAT)), "battery_kwh": 0, "pv_degradation_rate": 0.0,
        "import_price_escalation": 0.02, "sell_price_inflation": 0.0,
    }  # fmt: skip
    exported = simulate_offline(config).result()["grid_export_kwh"]
    # 0.20 cheaper in the first year; its dearer fixed charge then rises and its export price does not.
    extra_fixed = (exported * 0.10 - 0.20) / 365
    high = {**FLAT, "export_prices": {"all": 0.13}, "fixed_charge_per_day": 0.35 + extra_fixed}
    config["tariff_option"].append({"name": "high", **high})
    assert simulate_offline(config).result()["tariff_by_year"] == ["high", "low", "low"]


def test_offers_have_years_and_a_tie_keeps_last_years():
    config = _offers(
        ("a", {**TOU, "from_year": 2}), ("b", {**TOU, "until_year": 2}), ("dear", {**TOU, "fixed_charge_per_day": 9.0})
    )
    result = simulate_offline(config).result()
    # Year 2 ties, and "b" is what the home already has; year 3 has to leave it.
    assert result["tariff_by_year"] == result["reference_tariff_by_year"] == ["b", "b", "a"]
    records = _records(result)
    assert records["a"]["bill_by_year"][0] is None and records["b"]["bill_by_year"][2] is None
    assert None not in records["dear"]["bill_by_year"]


def test_bills_equal_in_the_first_year_stay_equal_when_prices_rise():
    # 18.25 a year each: less than 0.20 a day with a credit, and 0.05 a day without.
    free = {"import_prices": {"all": 0.0}, "export_prices": {"all": 0.0}, "currency": "EUR"}
    credit = {"amount_per_year": 54.75, "network_fixed_per_year": 73.0, "network_import_prices": {"all": 0.0}}
    first = {**free, "fixed_charge_per_day": 0.20, "annual_network_credit": credit}
    config = {**_offers(("a", first), ("b", {**free, "fixed_charge_per_day": 0.05})), "import_price_escalation": 0.02}
    result = simulate_offline(config).result()
    assert result["tariff_by_year"] == result["reference_tariff_by_year"] == ["a"] * 3


def test_a_tie_after_the_old_offer_ends_takes_the_first_listed():
    cheap = {**TOU, "fixed_charge_per_day": 0.1, "until_year": 1}
    result = simulate_offline(_offers(("b", TOU), ("a", TOU), ("cheap", cheap))).result()
    assert result["tariff_by_year"] == ["cheap", "b", "b"]


def test_a_retired_battery_can_change_the_cheapest():
    retire = {
        "battery_eol_percentage": 0.95, "battery_replacement_min_remaining_years": 3,
        "battery_skipped_replacement_action": "retire", "projection_years": 4,
    }  # fmt: skip
    imported = [row["Import_kWh"] for _, row in simulate_offline({**BASE, **retire})._artifacts.yearly_df.iterrows()]
    assert imported[-1] > 1.2 * imported[0]
    # The import at which the two bills are equal lies between the two.
    level = (imported[0] + imported[-1]) / 2
    dear_energy = {**FLAT, "import_prices": {"all": 0.26}, "fixed_charge_per_day": 1.35 - 0.10 * level / 365}
    result = simulate_offline(
        {**_offers(("fixed", {**FLAT, "fixed_charge_per_day": 1.35}), ("energy", dear_energy)), **retire}
    ).result()
    assert result["tariff_by_year"][0] == "energy" and result["tariff_by_year"][-1] == "fixed"


def test_a_bill_can_be_below_zero():
    paid = {**FLAT, "export_prices": {"all": 0.60}}
    result = simulate_offline(_offers(("flat", FLAT), ("paid", paid))).result()
    assert result["tariff_by_year"] == ["paid"] * 3
    assert _records(result)["paid"]["bill_by_year"][0] < 0


def test_a_fixed_reference_leaves_the_bills_of_that_home_empty():
    result = simulate_offline({**_offers(("a", TOU)), "reference_tariff": FLAT_REFERENCE}).result()
    assert result["provenance"]["tariff_options"][0]["no_system_bill_by_year"] is None


def test_the_record_of_a_run_replays_and_other_runs_have_no_empty_key():
    study = date(2026, 4, 2)
    config = _offers(("a", {**TOU, "study_date": study, "until_year": np.int64(3)}))
    config["smart_charging"] = {"mode": "Disabled"}
    result = simulate_offline(config).result()
    record = result["provenance"]["resolved_config"]
    assert simulate_offline(record).result()["npv_savings"] == result["npv_savings"]
    assert "tariff_option" not in _resolved_config_summary(BASE)["economics"]
    assert "tariff_option" in _resolved_config_summary(config)["economics"]


def test_a_year_on_a_tariff_without_a_network_credit_has_none():
    credit = {**TOU, "annual_network_credit": CREDIT, "until_year": 1}
    yearly = simulate_offline(_offers(("credit", credit), ("plain", TOU)))._artifacts.yearly_df
    for column in ("Network_Credit", "Baseline_Network_Credit"):
        assert yearly[column][0] > 0 and (yearly[column][1:] == 0).all()


def test_the_run_takes_the_currency_of_its_offers():
    pounds = {**FLAT, "currency": "GBP"}
    config = {**_offers(("a", pounds), ("b", {**TOU, "currency": "GBP"})), "cost_preset": "residential_gb"}
    assert simulate_offline(config).result()["provenance"]["currency"] == "GBP"


def test_revalue_simulates_again_with_offers_before_or_after():
    plain = simulate_offline({**BASE, "tariff": TOU})
    offers = _offers(("tou", TOU), ("flat", FLAT))
    chosen = simulate_offline(offers)
    added = revalue_offline(plain, {"tariff": None, "tariff_option": offers["tariff_option"]})
    removed = revalue_offline(chosen, {"tariff_option": None, "tariff": TOU})
    for revalued, fresh in ((added, chosen), (removed, plain)):
        assert revalued["npv_savings"] == fresh.result()["npv_savings"]
        assert revalued["provenance"]["revaluation"]["method"] == "resimulated"
        assert revalued["provenance"]["resolved_config"] == fresh.result()["provenance"]["resolved_config"]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"tariff": TOU}, r"not supported with \[tariff\]"),
        ({"smart_charging": FIXED_TARGET}, "smart_charging"),
        ({"period": {"start": "2025-01-01", "end": "2025-02-01"}}, "window"),
        ({"battery_replacement_decision": "economic"}, "economic"),
        ({"costs": {"electricity_cost": 0.2}}, "electricity_cost"),
        ({"tariff_option": [{"name": "a", **FLAT, "from_year": 2}]}, "project year 1"),
        ({"tariff_option": [{"name": "a", **FLAT, "until_year": 9}]}, "within the project"),
        ({"tariff_option": [{"name": "a", **FLAT}, {"name": "a", **TOU}]}, "also named"),
        ({"tariff_option": [{"name": "a", **FLAT}, {"name": "b", **FLAT, "currency": "GBP"}]}, "GBP"),
        ({"tariff_option": [{"name": "a", "currency": "EUR", "price_file": "prices.csv"}]}, "price_file"),
        ({"tariff_option": []}, "tariff_option"),
        ({"tariff_option": [{"name": "a", **FLAT, "import_prices": {"all": 0.1, "flat": 0.5}}]}, "one flat price"),
        ({"tariff_option": [{"name": "a", **FLAT, "export_prices": {"flat": 0.5}}]}, "one flat price"),
        ({"tariff_option": [{"name": "a", **FLAT, "study_date": "2026-04-02"}]}, "applies to a schedule"),
        ({"tariff_change": [{"from_year": 2, "tariff": FLAT}]}, "tariff_change"),
        ({"export": {"prices": {"peak": 0.2}}}, "export"),
        ({"tariff_option": {"name": "a", **FLAT}}, r"\[\[tariff_option\]\]"),
    ],
)
def test_what_the_offers_refuse(changes, message):
    with pytest.raises((ValueError, TypeError), match=message):
        App({**_offers(("a", FLAT)), **changes})

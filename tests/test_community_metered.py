"""A community house known only by its measured import and export (ADR 0006)."""

import numpy as np
import pandas as pd
import pytest

from breos.community.config import parse_community_config
from breos.community.money import price_community
from breos.community.results import build_result
from breos.community.runner import run_community
from breos.load_profiles import load_meter_readings
from tests.community_conservation import assert_settlement_closure
from tests.offline_app import TOU
from tests.test_community_runner import SHARED, offline_deps  # noqa: F401

PRICES = {"electricity_cost": 0.2, "electricity_sold_cost": 0.05, "daily_power_cost": 0.3}
BUYER = {"id": "buyer", "annual_consumption_kwh": 3000, "costs": PRICES}


def community(*participants, location="porto", **changes):
    return {
        "community": {
            **SHARED,
            "location": location,
            "projection_years": 3,
            "import_price_escalation": 0.02,
            "sell_price_inflation": 0.01,
            **changes,
        },
        "participants": list(participants),
    }


def metered(path, **changes):
    table = {"file": str(path), "import_column": "in", "export_column": "out", "unit": "W"}
    return {"id": "house", "metered": table, "costs": PRICES, **changes}


def write(path, index, imported, exported):
    stamps = [stamp.isoformat() for stamp in index]
    pd.DataFrame({"time": stamps, "in": imported, "out": exported}).to_csv(path, index=False)
    return path


def restamp(frame, start, rows):
    """The readings, repeated as needed, at ``rows`` quarter-hours from ``start``."""
    index = pd.date_range(start, periods=rows, freq="15min", tz="UTC")
    return frame.iloc[np.arange(rows) % len(frame)].assign(time=[stamp.isoformat() for stamp in index])


def day_and_night(index):
    """Export from 09:00 to 16:00, import otherwise, different in every row."""
    sun = (index.hour >= 9) & (index.hour < 16)
    level = 500.0 + np.arange(len(index)) / 100.0
    return np.where(sun, 0.0, level), np.where(sun, level, 0.0)


@pytest.fixture
def year_file(tmp_path):
    index = pd.date_range("2026-01-01", periods=35040, freq="15min", tz="UTC")
    return write(tmp_path / "house.csv", index, *day_and_night(index))


def test_readings_of_a_simulated_pv_house_settle_like_the_house(tmp_path, offline_deps):  # noqa: F811
    utc = {"latitude": 41.1, "longitude": -8.6, "timezone": "UTC"}
    pv = {"id": "house", "n_modules": 8, "annual_consumption_kwh": 3500, "battery_kwh": 3, "costs": PRICES}
    simulated = run_community(parse_community_config(community(pv, BUYER, location=utc)), deps=offline_deps)
    site = simulated.sites["house"]
    imported, exported = (np.asarray(wh) * 4 for wh in (site.meters[0].import_wh, site.meters[0].export_wh))
    path = write(tmp_path / "house.csv", site.index, imported, exported)
    measured = run_community(parse_community_config(community(metered(path), BUYER, location=utc)), deps=offline_deps)
    expected, actual = simulated.settlements[1], measured.settlements[1]
    assert expected.xs("community", level="site_type")["Shared_Used_Total"].sum() > 0
    energy = [name for name in expected if "Battery" not in name]
    np.testing.assert_allclose(actual[energy], expected[energy], rtol=1e-9, atol=1e-9)
    assert_settlement_closure(actual)


def test_zero_export_is_a_house_without_pv(tmp_path, offline_deps):  # noqa: F811
    load_only = {"id": "house", "annual_consumption_kwh": 3500, "costs": PRICES}
    utc = {"latitude": 41.1, "longitude": -8.6, "timezone": "UTC"}
    expected = run_community(parse_community_config(community(load_only, location=utc)), deps=offline_deps)
    site = expected.sites["house"]
    path = write(tmp_path / "house.csv", site.index, site.load_w, 0.0)
    actual = run_community(parse_community_config(community(metered(path), location=utc)), deps=offline_deps)
    np.testing.assert_allclose(actual.settlements[1], expected.settlements[1], rtol=1e-12)
    costs = [price_community(run).participants["house"].cashflows for run in (actual, expected)]
    np.testing.assert_allclose(costs[0]["Cost_System_Annual"], costs[1]["Cost_System_Annual"], rtol=1e-12)


@pytest.mark.parametrize("tariff", [False, True], ids=["flat", "tariff"])
def test_a_house_alone_saves_nothing_and_sharing_is_its_only_gain(year_file, offline_deps, tariff):  # noqa: F811
    house = metered(year_file)
    if tariff:
        house = {"id": "house", "metered": house["metered"], "tariff": TOU}
    run = run_community(parse_community_config(community(house, BUYER)), deps=offline_deps)
    money = price_community(run)
    account = money.participants["house"]
    assert account.npv_alone == 0.0
    assert account.npv_savings == pytest.approx(account.community_benefit)
    assert account.community_benefit != 0.0
    assert account.benefit_residual == pytest.approx(0.0, abs=1e-9)
    index = pd.date_range("2026", "2027", freq="15min", inclusive="left", tz="UTC")
    imported, exported = (watts / 4000 for watts in day_and_night(index))
    import_price, day_price = 0.2, 0.3
    if tariff:
        # The daily two-rate cycle: off-peak from 22:00 to 08:00 on the legal clock.
        hour = index.tz_convert("Europe/Lisbon").hour
        import_price, day_price = np.where((hour >= 8) & (hour < 22), 0.28, 0.11), 0.25
    years = np.arange(3)
    bought, sold = (imported * import_price).sum() + 365 * day_price, exported.sum() * 0.05
    by_hand = bought * 1.02**years - sold * 1.01**years
    np.testing.assert_allclose(account.alone_cashflows["Cost_System_Annual"], by_hand, rtol=1e-9)
    # The meter does not show these.
    peaks = build_result(run, money).peak_power
    assert peaks["Load_Peak_kW"][["house", "all sites"]].isna().all()
    assert peaks.loc["house", "Import_Peak_kW"] == pytest.approx(imported.max() * 4)
    assert account.energy[["Load_Wh", "Own_PV_Production_Wh"]].isna().all(axis=None)
    assert money.yearly["Shared_Coverage_Of_Load"].isna().all()
    assert money.yearly["Shared_Coverage_Of_Metered_Import"].gt(0).all()


def test_export_kept_out_of_the_pool_still_earns_the_house_its_own_price(year_file, offline_deps):  # noqa: F811
    config = community(metered(year_file), BUYER, pool_participant_export=False)
    account = price_community(run_community(parse_community_config(config), deps=offline_deps)).participants["house"]
    assert account.cashflows["Revenue_Export"].gt(0).all()
    # Nothing is shared, so nothing is gained.
    assert account.npv_savings == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("start", ["2025-12-20 00:00", "2025-03-29 23:00", "2024-10-01 00:00"])
def test_every_reading_keeps_its_own_instant_of_the_year(tmp_path, start):
    """Also in the repeated autumn hour, and where the clocks change on other dates in the two years."""
    index = pd.date_range(start, periods=35040, freq="15min", tz="UTC")
    imported, exported = day_and_night(index)
    # In the repeated hour of 2026 the first occurrence imports and the second exports.
    repeated = np.flatnonzero((index.month == 10) & (index.day == 25) & (index.hour < 2))
    imported[repeated], exported[repeated] = np.repeat([400.0, 0.0], 4), np.repeat([0.0, 300.0], 4)
    path = write(tmp_path / "house.csv", index.tz_convert("Europe/Lisbon"), imported, exported)
    study = pd.date_range("2026", "2027", freq="15min", inclusive="left", tz="Europe/Lisbon")
    readings = load_meter_readings(path, "in", "out", "W", study, "Europe/Lisbon")
    expected = pd.DataFrame({"Import": imported, "Export": exported}, index=[t.replace(year=2026) for t in index])
    np.testing.assert_array_equal(readings, expected.sort_index())


@pytest.mark.parametrize("zone", ["Europe/Berlin", "Australia/Sydney"])
def test_a_leap_day_that_one_year_lacks_is_dropped_or_repeats_the_day_before(tmp_path, zone):
    def year(start, end):
        return pd.date_range(start, end, freq="15min", inclusive="left", tz=zone)

    common, leap = year("2027", "2028"), year("2027-03-01", "2028-03-01")
    for source, study, day_read in ((leap, common, None), (common, year("2028", "2029"), "2027-02-28")):
        path = write(tmp_path / "house.csv", source, np.arange(len(source)), 0.0)
        readings = load_meter_readings(path, "in", "out", "W", study, zone)["Import"]
        assert readings.is_unique == (day_read is None)
        assert len(set(np.arange(len(source))) - set(readings)) == (96 if day_read is None else 0)
        if day_read:
            np.testing.assert_array_equal(readings.loc["2028-02-29"], readings.loc["2028-02-28"])


@pytest.mark.parametrize(
    "spoil,match",
    [
        (
            lambda frame: frame.assign(**{"in": frame["in"] + (frame.index == 40)}),
            r"house.*same quarter-hour in 1 rows.*data row 40",
        ),
        (lambda frame: frame.drop(index=500), "house.*not evenly spaced"),
        (lambda frame: frame.iloc[:-1], "house.*35039 quarter-hours. It needs 365 days"),
        # The last reading of the 28 February after a leap day is missing.
        (lambda frame: restamp(frame, "2024-02-29", 365 * 96 - 1), "house.*35039 quarter-hours. It needs 365 days"),
        (lambda frame: restamp(frame, "2026-01-01", 366 * 96), "house.*longer than one year"),
        (lambda frame: restamp(frame, "2027-06-01", 365 * 96), "house.*no reading for 96 quarter-hours.*2026-05-31"),
        (lambda frame: restamp(frame, "2026-01-01 00:00:00.5", 365 * 96), "house.*start on a quarter-hour"),
        (lambda frame: frame.assign(time=frame["time"].where(frame.index == 0, frame["time"].str[:-6])), "UTC offset"),
        (lambda frame: frame.assign(time=frame["time"].str[:-6]), "house.*UTC offset"),
        (lambda frame: frame.drop(columns="time"), "house.*UTC offset"),
        (lambda frame: frame.iloc[::4], "house.*not evenly spaced"),
        (lambda frame: frame.assign(out=-frame["out"]), "house.*negative"),
        (lambda frame: frame.rename(columns={"out": "other"}), "house.*'out'"),
    ],
    ids=[
        "overlap",
        "gap",
        "short",
        "leap day",
        "long",
        "June",
        "half second",
        "one offset",
        "no offset",
        "no time",
        "hourly",
        "negative",
        "column",
    ],
)
def test_readings_that_are_not_a_net_quarter_hour_year_are_refused(year_file, offline_deps, spoil, match):  # noqa: F811
    spoil(pd.read_csv(year_file)).to_csv(year_file, index=False)
    with pytest.raises(ValueError, match=match):
        run_community(parse_community_config(community(metered(year_file))), deps=offline_deps)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"n_modules": 8}, "metered household.*n_modules"),
        ({"battery_kwh": 5}, "metered household.*battery_kwh"),
        ({"annual_consumption_kwh": 3000}, "metered household.*annual_consumption_kwh"),
        ({"export": {"site_import_limit_kva": 5}}, "metered household.*export"),
        ({"metered": {"file": "a.csv", "import_column": "in", "unit": "W"}}, "export_column"),
        ({"metered": {"file": "a.csv", "import_column": "in", "export_column": "in", "unit": "W"}}, "two columns"),
        ({"metered": {"file": "a.csv", "import_column": "in", "export_column": "out", "unit": "MW"}}, "unit"),
    ],
)
def test_a_metered_house_refuses_what_its_readings_already_hold(changes, match):
    with pytest.raises(ValueError, match=f"participant 'house'.*{match}"):
        parse_community_config(community({**metered("a.csv"), **changes}))

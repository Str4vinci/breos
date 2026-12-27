"""``tariff.price_file``: a price for each hour or quarter hour (ADR 0002 A23)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from breos import App
from breos.app_config import resolve_app_config
from breos.price_file import read_price_file
from tests.offline_app import BASE, TOU, offline, simulate_offline

PLANNED = {"mode": "daily_persistence", "grid_charge_efficiency": 0.95}


def _prices(zone="Europe/Lisbon", freq="h", start="2025-01-01", end="2026-01-01"):
    index = pd.date_range(start, end, freq=freq, inclusive="left", tz=zone)
    hour = index.hour.to_numpy()
    buy = np.where(hour < 6, 0.05, np.where(hour < 18, 0.15, 0.35)) + 0.0001 * index.dayofyear.to_numpy()
    return pd.DataFrame({"import_price_per_kwh": buy, "export_price_per_kwh": 0.3 * buy}, index=index)


def _write(path, prices):
    table = prices.reset_index(names="date")
    table["date"] = [stamp.isoformat() for stamp in table["date"]]
    table.to_csv(path, index=False)
    return str(path)


def _tariff(path):
    return {"currency": "EUR", "price_file": path, "fixed_charge_per_day": 0.3}


@pytest.fixture
def price_file(tmp_path):
    return _write(tmp_path / "prices.csv", _prices())


def _config(path, **config):
    return {**BASE, "projection_years": 2, "tariff": _tariff(path), **config}


@pytest.mark.parametrize("backend", ["python", "numba"])
@pytest.mark.parametrize("resolution", ["h", "15min"])
def test_every_step_pays_its_own_price(price_file, backend, resolution):
    if backend == "numba":
        pytest.importorskip("numba")
    app = simulate_offline(_config(price_file, resolution=resolution, execution_backend=backend, projection_years=1))
    frame, row = app._artifacts.first_year_results_df, app._artifacts.yearly_df.iloc[0]
    hours = pd.DatetimeIndex(frame["Datetime"]).tz_convert("UTC").floor("h")
    prices = _prices().tz_convert("UTC").loc[hours]
    scale = {"h": 1.0, "15min": 0.25}[resolution] / 1000.0
    for column, flow, price in (
        ("Import_Cost", "Import_From_Grid", "import_price_per_kwh"),
        ("Baseline_Import_Cost", "Houseload", "import_price_per_kwh"),
        ("Export_Revenue", "PV_AC_Export", "export_price_per_kwh"),
    ):
        expected = float(frame[flow].to_numpy() @ prices[price].to_numpy()) * scale
        assert row[column] == pytest.approx(expected, rel=1e-9), column
    assert row["Fixed_Charge"] == pytest.approx(0.3 * 365)


def test_the_planner_buys_in_cheap_hours_and_lowers_the_bill(price_file):
    greedy, planned = (
        simulate_offline(_config(price_file, smart_charging=smart, projection_years=1)) for smart in (None, PLANNED)
    )
    bills = [
        row["Import_Cost"] - row["Export_Revenue"]
        for row in (app._artifacts.yearly_df.iloc[0] for app in (greedy, planned))
    ]
    assert bills[1] < bills[0]
    frame = planned._artifacts.first_year_results_df
    hour = pd.DatetimeIndex(frame["Datetime"]).tz_convert("Europe/Lisbon").hour
    bought = frame["Grid_AC_To_Battery"].groupby(np.asarray(hour)).sum()
    assert bought[bought > 0].index.max() < 18 and bought[:6].sum() > 0.8 * bought.sum()
    record = planned.result()["provenance"]
    assert record["smart_charging"]["target_interval"] == "hour"
    assert record["tariff"]["price_file"]["rows"] == 8760 and "import_prices" not in record["tariff"]


def test_negative_prices_are_paid_and_do_not_reward_an_empty_battery(tmp_path):
    prices = _prices()
    prices.loc[prices.index.hour == 3, "import_price_per_kwh"] = -0.10
    prices.loc[prices.index.hour == 12, "export_price_per_kwh"] = -0.20
    path = _write(tmp_path / "negative.csv", prices)
    app = simulate_offline(_config(path, smart_charging=PLANNED, projection_years=1))
    frame = app._artifacts.first_year_results_df
    hour = pd.DatetimeIndex(frame["Datetime"]).tz_convert("Europe/Lisbon").hour.to_numpy()
    assert frame["Grid_AC_To_Battery"][hour == 3].sum() > 0
    assert frame["PV_AC_Export"][hour == 12].sum() > 0


@pytest.mark.parametrize("smart", [None, PLANNED], ids=["greedy", "planned"])
def test_revalue_gives_the_numbers_of_a_new_run(tmp_path, price_file, smart):
    """Another file, another fixed charge, period prices, and a reference tariff added or removed."""
    dearer = _prices()
    dearer["import_price_per_kwh"] *= np.linspace(0.8, 1.6, len(dearer))
    other = _write(tmp_path / "other.csv", dearer)
    reference = {"currency": "EUR", "import_prices": {"all": 0.2}, "fixed_charge_per_day": 0.1}
    base = _config(price_file, smart_charging=smart)
    cases = [
        (base, {"tariff": {"price_file": other}}),
        (base, {"tariff": {"fixed_charge_per_day": 0.5}}),
        ({**base, "reference_tariff": reference}, {"reference_tariff": None}),
        (base, {"reference_tariff": reference}),
        (base, {"discount_rate": 0.07}),
    ]
    fetch, weather = offline()
    for config, change in cases:
        merged = {**config, **change}
        if "tariff" in change:
            merged["tariff"] = {**config["tariff"], **change["tariff"]}
        with fetch, weather:
            revalued = simulate_offline(config).revalue(change)
        assert revalued["npv_savings"] == pytest.approx(simulate_offline(merged).result()["npv_savings"], abs=0.011), (
            change
        )


def test_revalue_keeps_the_prices_the_run_read(tmp_path):
    path = _write(tmp_path / "prices.csv", _prices())
    app = simulate_offline(_config(path))
    _write(path, _prices() * 2)
    assert (
        app.revalue({"discount_rate": 0.05})["grid_import_cost_year1_prices"]
        == (app.result()["grid_import_cost_year1_prices"])
    )


def test_a_sweep_does_not_write_over_its_price_file(price_file):
    from breos.cli import _run_input_files

    later = {**BASE, "tariff": TOU, "tariff_change": [{"from_year": 2, "tariff": _tariff(price_file)}]}
    for config in (_config(price_file), later):
        assert Path(price_file) in _run_input_files(resolve_app_config(config))


def _broken(prices, tmp_path, edit):
    path = _write(tmp_path / "broken.csv", prices)
    lines = open(path).read().splitlines()
    edit(lines)
    (tmp_path / "broken.csv").write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda lines: lines.pop(10), r"line 11 .*60 minutes after the line before"),
        (lambda lines: lines.insert(10, lines[9]), r"line 11 .*every interval is needed once"),
        (lambda lines: lines.__setitem__(4, lines[4].replace("+00:00", "")), "line 5 .*UTC offset"),
        (lambda lines: lines.__setitem__(4, lines[4].split(",")[0] + ",,0.1"), "line 5 .*import_price_per_kwh is not"),
        (lambda lines: lines.__setitem__(0, "date,price,export_price_per_kwh"), "no column import_price_per_kwh"),
        (lambda lines: lines.__setitem__(0, f"{lines[0]},date"), "more than one column date"),
    ],
    ids=["missing", "repeated", "no offset", "empty price", "column", "column twice"],
)
def test_a_bad_file_names_its_first_bad_line(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        read_price_file(_broken(_prices(end="2025-01-03"), tmp_path, edit))


def test_the_file_covers_every_step_of_the_run(tmp_path):
    quarter = _write(tmp_path / "quarter.csv", _prices(freq="15min"))
    with pytest.raises(ValueError, match="resolution = '15min'"):
        simulate_offline(_config(quarter))
    short = _write(tmp_path / "short.csv", _prices(end="2025-12-31"))
    with pytest.raises(ValueError, match="no price for 2025-12-31T00:00:00"):
        simulate_offline(_config(short))
    window = {"start": "2025-03-29", "end": "2025-04-01"}
    assert (
        simulate_offline(_config(short, projection_years=1, period=window))._artifacts.yearly_df["Import_Cost"][0] > 0
    )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"smart_charging": {**PLANNED, "mode": "fixed_target", "target_usable_fraction": 0.5}}, "daily_persistence"),
        ({"smart_charging": {**PLANNED, "forecast_horizon_days": 2}}, "forecast_horizon_days"),
        ({"tariff": {**TOU, "price_file": "x.csv"}}, "remove tariff.export_prices"),
        ({"tariff": {"currency": "EUR"}}, "or a price_file"),
        ({"tariff": {"currency": "EUR", "price_file": "no.csv"}}, "not found"),
    ],
)
def test_refusals(price_file, change, message):
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        App({**_config(price_file), **change})


def test_studies_refuse_it(price_file):
    from breos.community.config import _refuse_unsupported
    from breos.montecarlo import MonteCarloSettings, run_montecarlo

    with pytest.raises(ValueError, match="with Monte Carlo"):
        run_montecarlo(_config(price_file), MonteCarloSettings(weather_file="unused.csv"))
    with pytest.raises(ValueError, match="in a community"):
        _refuse_unsupported(resolve_app_config(_config(price_file)))


def test_a_tariff_change_can_start_or_end_a_price_file(price_file):
    period = {**TOU}
    for first, later in ((_tariff(price_file), period), (period, _tariff(price_file))):
        config = {**_config(price_file), "tariff": first}
        changed = simulate_offline(
            {**config, "tariff_change": [{"from_year": 2, "tariff": later}]}
        )._artifacts.yearly_df
        for row, tariff in enumerate((first, later)):
            alone = simulate_offline({**config, "tariff": tariff})._artifacts.yearly_df
            for column in ("Import_Cost", "Export_Revenue", "Fixed_Charge"):
                assert changed[column][row] == alone[column][row]

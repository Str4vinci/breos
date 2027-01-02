"""``smart_charging.target_interval = "hour"``: a plan for each hour, made on the last days at once (ADR 0002 A22)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from breos import App
from breos._controller import ObservedCivilDay
from breos._daily_persistence import DailyPersistenceController, PastDays
from breos._dispatch import _dispatch_ac_step, _dispatch_dc_step
from breos._hourly_plan import cost_at, plan_battery, plan_hours, stage_flows, stage_opening, stage_starts
from breos.battery import BatteryConfig
from breos.smart_charging import SmartChargingSpec
from tests.controller_cases import _core, _Recording, _scenario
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


CONFIG = BatteryConfig(nominal_energy_wh=5000.0, min_soc=0.0, max_soc=1.0, inverter_ac_capacity_w=4000.0)
BATTERY = plan_battery(CONFIG, 1.0, 0.95, 0.95, 0.95)
AC_BATTERY = plan_battery(
    replace(CONFIG, coupling="ac", battery_inverter_ac_capacity_w=2000.0, battery_inverter_efficiency=0.94),
    1.0,
    0.95,
    0.95,
    None,
)


def _plan(pv, load, buy, sell=0.05, *, battery=BATTERY, backend="python", wear=0.0, charge=True, discharge=True):
    """The plan of hourly steps for the possible days ``pv`` and ``load`` (W), all as probable."""
    load = np.atleast_2d(np.asarray(load, dtype=float))
    pv = np.broadcast_to(np.asarray(pv, dtype=float), load.shape).copy()
    n = load.shape[1]
    return plan_hours(
        pv,
        load,
        np.ones(len(load)),
        np.asarray(buy, dtype=float),
        np.full(n, sell),
        np.broadcast_to(charge, n).copy(),
        np.broadcast_to(discharge, n).copy(),
        np.arange(n),
        hours_per_step=1.0,
        battery=battery,
        levels=11,
        wear_cost_per_kwh=wear,
        execution_backend=backend,
    )


# -- the plan ---------------------------------------------------------------------


@pytest.mark.parametrize("coupling", ["dc", "ac"])
def test_a_stage_flows_as_the_dispatch_step_does(coupling):
    """At a constant inverter efficiency, for random PV, load, stored energy, orders and limits."""
    rng = np.random.default_rng(7)
    curve = np.array([0.0, 1.0])
    seen = {"export": 0, "discharge": 0, "grid charge": 0, "clipped": 0}
    for _ in range(4000):
        config = BatteryConfig(
            nominal_energy_wh=5000.0,
            min_soc=0.0,
            max_soc=1.0,
            inverter_ac_capacity_w=float(rng.choice([1500.0, 4000.0])),
            max_charge_power_w=float(rng.choice([50.0, 900.0, 3000.0])),
            max_discharge_power_w=float(rng.choice([50.0, 700.0, 3000.0])),
            ac_output_scale=float(rng.choice([0.97, 1.0])),
            **(
                {}
                if coupling == "dc"
                else {"battery_inverter_ac_capacity_w": 1200.0, "battery_inverter_efficiency": 0.94}
            ),
            coupling=coupling,
        )
        # Not together with a limit in W in a config; the plan and the dispatch take both.
        battery = plan_battery(config, 1.0, 0.96, 0.95, 0.93 if coupling == "dc" else None)
        battery = battery._replace(
            max_stored_w=float(rng.choice([800.0, 2500.0])), grid_import_w=float(rng.choice([1000.0, math.inf]))
        )
        hours = float(rng.choice([0.25, 1.0]))
        pv, load = rng.choice([0.0, 1.0], 2, p=[0.3, 0.7]) * rng.uniform(0, 4500, 2) * hours
        energy, order = rng.uniform(0, 5000, 2)
        target = order if rng.random() < 0.5 else math.nan
        opening = stage_opening(energy, pv, load, hours, battery)
        export, taken = opening.export, min(max(0.0, energy - order), opening.most)
        end, imported = stage_flows(energy, opening, taken, target, hours, battery)
        rating, site = battery.pv_inverter_w * hours, battery.grid_import_w * hours
        limits = [battery.max_charge_w * hours, battery.max_discharge_w * hours, battery.max_stored_w * hours]
        if coupling == "dc":
            out = _dispatch_dc_step(
                pv, load, energy, 5000.0, 0.96, 0.95, 0.96, limits[0], limits[1], rating, battery.ac_output_scale,
                limits[2], 2.0, True, order, target, 0.93, site, curve, np.full((1, 2), 0.96), 0.0, 0.0, rating,
            )  # fmt: skip
            got = out[0], out[13], out[5], out[7]
            grid = out[15]
        else:
            pv_ac = min(pv * 0.96, rating) * battery.ac_output_scale
            out = _dispatch_ac_step(
                pv, pv_ac, 0.0, 0.0, 0.0, load, energy, 5000.0, 0.96, 0.95, battery.battery_inverter_w * hours, 0.94,
                *limits, 2.0, True, order, target, site, curve, np.full((1, 2), 0.94),
            )  # fmt: skip
            got = out[0], out[13], out[5], out[7]
            grid = out[14]
        assert (end, imported, export, taken) == pytest.approx(got, abs=1e-6)
        for name, flow in (("export", export), ("discharge", taken), ("grid charge", grid)):
            seen[name] += flow > 0
        seen["clipped"] += pv * 0.96 > rating
    assert min(seen.values()) > 100


@pytest.mark.parametrize("battery", [BATTERY, AC_BATTERY], ids=["dc", "ac"])
def test_both_backends_plan_the_same(battery):
    pytest.importorskip("numba")
    rng = np.random.default_rng(3)
    for _ in range(5):
        days = rng.integers(1, 11)
        case = {
            "pv": rng.uniform(0, 4000, (days, 24)) * (np.abs(np.arange(24) - 12) < 6),
            "load": rng.uniform(0, 2500, (days, 24)),
            "buy": rng.uniform(-0.05, 0.4, 24),
            "charge": rng.random(24) < 0.8,
            "discharge": rng.random(24) < 0.8,
            "battery": battery,
            "wear": 0.02,
        }
        for python, numba in zip(*(_plan(**case, backend=name) for name in ("python", "numba")), strict=True):
            np.testing.assert_array_equal(python, numba)


@pytest.mark.parametrize("battery", [BATTERY, AC_BATTERY], ids=["dc", "ac"])
def test_a_plan_is_the_one_that_works_every_level_out(battery):
    """Each level on each day from the start, one by one, with NumPy's sums of the quarter hours."""
    rng = np.random.default_rng(8)
    starts, levels, hours = np.arange(0, 48, 4), 6, 1.0
    limits = battery._replace(max_charge_w=1500.0, max_discharge_w=900.0, max_stored_w=1400.0, grid_import_w=2000.0)
    for case in range(8):
        days = int(rng.integers(1, 5))
        pv, load = rng.uniform(0, 4000, (days, 48)), rng.uniform(0, 2500, (days, 48))
        buy, sell = rng.uniform(-0.05, 0.4, 48), rng.uniform(0.0, 0.2, 48)
        charge, discharge = (np.repeat(rng.random(12) < 0.8, 4) for _ in range(2))
        weights = 0.75 ** np.arange(days)
        reserve, target = plan_hours(
            pv, load, weights, buy, sell, charge, discharge, starts,
            hours_per_step=0.25, battery=limits, levels=levels, wear_cost_per_kwh=0.02, execution_backend="python",
        )  # fmt: skip
        pv, load = (np.add.reduceat(values, starts, axis=1) * 0.25 for values in (pv, load))
        buy, sell = (np.add.reduceat(values, starts) / 4 / 1000.0 for values in (buy, sell))
        weights = weights / weights.sum()
        step, to_go = limits.usable_wh / (levels - 1), np.zeros(levels)
        for stage in reversed(range(12)):
            orders, best = [], np.empty(levels)
            for held in range(levels):
                costs = {}
                first = 0 if discharge[4 * stage] else held
                for order in range(first, levels if charge[4 * stage] else held + 1):
                    costs[order] = 0.0
                    for day in range(days):
                        opening = stage_opening(held * step, pv[day, stage], load[day, stage], hours, limits)
                        taken = min(max(0.0, held * step - order * step), opening.most)
                        aim = order * step if order > held else math.nan
                        end, imported = stage_flows(held * step, opening, taken, aim, hours, limits)
                        money = imported * buy[stage] - opening.export * sell[stage] + taken * (0.02 / 1000.0)
                        costs[order] += weights[day] * (money + cost_at(end, to_go, step))
                best[held], order = math.inf, held
                for tried, cost in costs.items():
                    if cost < best[held] - 1e-9:
                        best[held], order = cost, tried
                orders.append((order, order > held))
            to_go = best
            bought = [order for order, buys in orders if buys]
            kept = max(bought + [order for order, buys in orders if not buys])
            assert set(reserve[4 * stage : 4 * stage + 4]) == {kept / (levels - 1) if discharge[4 * stage] else 0.0}
            np.testing.assert_array_equal(
                target[4 * stage : 4 * stage + 4], max(bought) / (levels - 1) if bought else math.nan
            )


def test_it_keeps_energy_for_a_dearer_hour_without_buying_more():
    # 0.30 to 0.33 pays for keeping what is stored, not for the losses of buying it.
    reserve, target = _plan(0.0, [2000, 2000], [0.30, 0.33])
    assert reserve[0] >= 0.4 and reserve[1] == 0.0
    assert np.isnan(target).all()


def test_it_buys_only_when_the_difference_pays_for_losses_and_wear():
    prices = [0.10, 0.10, 0.40, 0.40]
    assert np.nanmax(_plan(0.0, [300, 300, 2000, 2000], prices)[1][:2]) >= 0.9
    assert np.isnan(_plan(0.0, [300, 300, 2000, 2000], prices, wear=0.35)[1]).all()
    assert np.isnan(_plan(0.0, [300, 300, 2000, 2000], prices, charge=False)[1]).all()


def test_a_flat_price_gives_plain_self_consumption():
    """Also when the past days had different sun: valuing only their mean once made it buy."""
    sun = np.where(np.arange(24) == 12, 1.0, 0.0) * np.array([[0.0], [5000.0], [2500.0]])
    reserve, target = _plan(sun, np.full((3, 24), 400.0), np.full(24, 0.30))
    assert (reserve == 0.0).all() and np.isnan(target).all()


def test_it_leaves_room_for_the_sun():
    prices = np.where(np.arange(24) < 6, 0.10, 0.30)
    sun = np.where(np.abs(np.arange(24) - 12) < 3, 1.0, 0.0)
    dark, bright = (np.nanmax(_plan(sun * peak, np.full(24, 400.0), prices)[1], initial=0.0) for peak in (0.0, 3000.0))
    assert dark == 1.0 and bright < 0.7


def test_a_negative_price_fills_the_battery():
    reserve, target = _plan(0.0, [500, 500, 500], [0.2, -0.05, 0.2])
    assert target[1] == 1.0 and reserve[1] == 1.0


def test_cheap_hours_on_both_sides_of_midnight_are_used_with_two_days():
    hour = np.arange(48) % 24
    prices, load = np.where((hour >= 22) | (hour < 8), 0.10, 0.30), np.full(48, 500.0)
    # Too slow to fill between midnight and 8:00, so the hours before midnight are needed.
    slow = BATTERY._replace(max_stored_w=450.0)
    one, two = (_plan(0.0, load[:n], prices[:n], battery=slow)[1] for n in (24, 48))
    assert np.isnan(one[8:24]).all()
    assert np.isnan(two[8:22]).all() and np.nanmin(two[22:24]) > 0.0
    # They are bought for tomorrow's prices, not for today's.
    flat = np.where(np.arange(48) < 24, prices, 0.10)
    assert np.isnan(_plan(0.0, load, flat, battery=slow)[1][8:]).all()


def test_periods_that_only_charge_can_fill_for_periods_that_only_discharge():
    cheap = np.arange(4) < 2
    reserve, target = _plan(0.0, [300, 300, 2000, 2000], [0.1, 0.1, 0.4, 0.4], charge=cheap, discharge=~cheap)
    assert np.nanmax(target[:2]) >= 0.9 and np.isnan(target[2:]).all()
    assert (reserve == 0.0).all()


def test_an_empty_battery_orders_nothing():
    reserve, target = _plan(0.0, [500, 500], [0.1, 0.4], battery=BATTERY._replace(usable_wh=0.0))
    assert (reserve == 0.0).all() and np.isnan(target).all()


def test_stage_starts():
    def starts(days, keys, charge, discharge):
        return np.flatnonzero(stage_starts(days, *np.array(keys).T, charge, discharge)).tolist()

    allowed = np.ones(8, dtype=bool)
    hourly = [(3600 * hour, 0) for hour in (22, 23, 0, 1)]
    assert starts((0, 2, 4), hourly, allowed[:4], allowed[:4]) == [0, 1, 2, 3]
    # A span that starts at 05:30 keeps to the clock's hours.
    quarters = [(19800 + 900 * step, 0) for step in range(8)]
    assert starts((0, 8), quarters, allowed, allowed) == [0, 2, 6]
    # A permission that changes within an hour cuts it.
    late = np.arange(8) >= 3
    assert starts((0, 8), quarters, late, allowed) == [0, 2, 3, 6]
    assert starts((0, 8), quarters, allowed, late) == [0, 2, 3, 6]
    # So does a clock that goes back half an hour, from 02:00 to 01:30.
    keys = [(3600 + 900 * step, 0) for step in range(4)] + [(5400, 1), (6300, 1), (7200, 0)]
    assert starts((0, 7), keys, allowed[:7], allowed[:7]) == [0, 4, 6]


def test_a_past_day_keeps_the_forecast_it_was_planned_on():
    keys = tuple((3600 * hour, 0) for hour in range(24))

    def day(ordinal, power):
        return ObservedCivilDay(ordinal, keys, (power,) * 24, (1.0,) * 24, (20.0,) * 24)

    past = PastDays().with_day(day(0, 5.0), 2)
    assert past.days[0].forecast_pv_dc_w is None
    past = replace(past, forecast=(1, keys, np.full(24, 7.0)))
    assert past.with_day(day(0, 5.0), 2) is past  # A day counts once.
    past = past.with_day(day(1, 6.0), 2)
    assert past.days[1].forecast_pv_dc_w.tolist() == [7.0] * 24
    # The forecast of day 1 is not the forecast of day 2, and the oldest day goes.
    past = past.with_day(day(2, 6.0), 2)
    assert [known.logical_day_ordinal for known in past.days] == [1, 2] and past.days[1].forecast_pv_dc_w is None


def _hourly_controller(days=2, **settings):
    spec = SmartChargingSpec(
        mode="daily_persistence",
        overlap_policy="hold_target",
        charge_periods=("off_peak", "mid", "peak"),
        discharge_periods=("off_peak", "mid", "peak"),
        grid_charge_efficiency=0.95,
        target_interval="hour",
        forecast_horizon_days=days,
        **settings,
    )
    return DailyPersistenceController(spec, 1.0, "python")


@pytest.mark.parametrize("truth", ["pv", "load"])
def test_a_day_changes_only_plans_made_after_it(truth):
    # Berlin winter on a UTC index: civil days start at 23:00 UTC.
    scenario = _scenario("2024-01-10T00:00Z", 7 * 24, "h", "Europe/Berlin")
    starts = scenario.tariff.day_starts
    series = getattr(scenario, truth).copy()
    series.iloc[starts[3] : starts[4]] = 3000.0
    first, second = (_Recording(_hourly_controller()) for _ in range(2))
    _core(scenario, "python", controller=first)
    _core(replace(scenario, **{truth: series}), "python", controller=second)
    plans, changed = ([decision.instructions for decision in seen.decisions] for seen in (first, second))
    assert plans[:4] == changed[:4]
    assert plans[4] != changed[4]


# -- in a run ---------------------------------------------------------------------


def test_hourly_plans_lower_the_bill():
    pytest.importorskip("numba")
    hourly = _app(HOUR, execution_backend="numba")
    assert _bill(hourly) < _bill(_app(DAY, execution_backend="numba"))
    record = hourly.result()["provenance"]["smart_charging"]
    assert (record["target_interval"], record["planner_version"]) == ("hour", "4")
    assert (record["past_days"], record["past_day_weight"], record["planner_terminal_policy"]) == (10, 0.75, "free")
    assert "soc_states" not in record


@pytest.mark.parametrize("dates", [("2025-03-27", "2025-04-02"), ("2025-10-24", "2025-10-29")])
@pytest.mark.parametrize("coupling", ["dc", "ac", "capped export", "two arrays"])
def test_both_backends_agree_across_a_clock_change(dates, coupling):
    pytest.importorskip("numba")
    smart, extra = {**HOUR, "target_levels": 5}, {}
    if coupling == "ac":
        del smart["grid_charge_efficiency"]
        extra = {
            "battery_coupling": "ac",
            "battery_inverter_ac_rating_kw": 2.5,
            "costs": {"battery_inverter_cost_per_kw": 120.0},
            "battery_inverter_efficiency": 0.95,
        }
    elif coupling == "capped export":
        extra = {"export": {"site_export_limit_kva": 0.5}}
    elif coupling == "two arrays":
        module = "Generic_400W"
        extra = {
            "n_modules": None,
            "pv_arrays": [
                {"modules": 4, "module": module, "tilt": 30, "azimuth": 90},
                {"modules": 4, "module": module, "tilt": 30, "azimuth": 270},
            ],
        }
    window = {"period": dict(zip(("start", "end"), dates, strict=True))}
    python, numba = (_app(smart, execution_backend=name, **window, **extra) for name in ("python", "numba"))
    assert python._artifacts.yearly_df.equals(numba._artifacts.yearly_df)


def test_a_plan_passes_the_year_and_a_new_battery():
    """The golden base replaces its pack within three years; the second year starts with the first one's days."""
    pytest.importorskip("numba")
    app = _app(HOUR, execution_backend="numba", projection_years=3)
    yearly = app._artifacts.yearly_df
    assert yearly["Replacements"].tolist() == [0, 1, 0]
    target = app._artifacts.projection.controller_instructions.grid_target_fraction
    per_year = target.reshape(3, -1)
    assert np.isnan(per_year[0, :24]).all()  # Nothing to learn from on the first day only.
    # Both later years open with the days that the year before ended with.
    assert (~np.isnan(per_year)).any(axis=1).all() and (~np.isnan(per_year[1:, :24])).any(axis=1).all()


@pytest.mark.slow
def test_twenty_years_of_plans():
    pytest.importorskip("numba")
    yearly = _app(HOUR, execution_backend="numba", projection_years=20)._artifacts.yearly_df
    assert yearly["Replacements"].sum() > 1
    self_use = _app(None, execution_backend="numba", projection_years=20)._artifacts.yearly_df
    bills = (frame["Import_Cost"] - frame["Export_Revenue"] for frame in (yearly, self_use))
    assert (next(bills) < next(bills)).all()


def test_quarter_hours_of_one_hour_share_a_target():
    pytest.importorskip("numba")
    app = _app(HOUR, resolution="15min", period={"start": "2025-01-10", "end": "2025-01-16"}, execution_backend="numba")
    target = app._artifacts.projection.controller_instructions.grid_target_fraction.reshape(-1, 4)
    np.testing.assert_array_equal(target, np.repeat(target[:, :1], 4, axis=1))
    assert np.isnan(target[:24]).all()  # The first day has no past day to plan on.
    assert not np.isnan(target[24:]).all()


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
        ({**HOUR, "soc_states": 21}, {}, "'smart_charging.soc_states' has no effect"),
        ({**HOUR, "target_levels": 1}, {}, "target_levels' must be at least 2"),
        ({**HOUR, "forecast_horizon_days": 3}, {}, "must be 1 or 2"),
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

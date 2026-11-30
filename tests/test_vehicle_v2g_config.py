"""ADR 0010 PR 1: the [export] section and the "v2g" vehicle keys, refusals, warnings and provenance."""

import warnings
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import breos
from breos.app import _check_currency_change, _revalued_config
from breos.app_config import merge_defaults, resolve_app_config, resolve_app_revaluation, validate_config
from breos.community.config import _site_payload
from breos.optimization_config import resolve_optimization_config
from breos.projection import tariff_records
from breos.tariffs import ExportSpec, resolve_export_prices
from breos.vehicle import VehicleConfig
from breos.vehicle.economics import require_vehicle_prices
from breos.vehicle.export import EXPORT_CAP_NOTE, vehicle_export_record, vehicle_round_trip_efficiency
from breos.vehicle.households import household_configs, vehicle_provenance
from tests.test_tariff_month_seasons import _quarterly
from tests.test_vehicle_config import AWAY, BASE, VEHICLE

TRI = {
    "schedule": "pt_mainland_2026_daily_tri",
    "currency": "EUR",
    "import_prices": {"peak": 0.30, "mid_peak": 0.20, "off_peak": 0.10},
    "export_prices": {"all": 0.05},
}
# ADR 0005 V2's equipment: charger 0.94, battery 0.95 each way.
V2G = {
    **VEHICLE,
    "mode": "v2g",
    "charge_efficiency": 0.95,
    "discharge_efficiency": 0.95,
    "charge_periods": ["off_peak"],
    "export_periods": ["peak"],
    "v2g_cost": 400,
}
EXPORT = {"prices": {"peak": 0.22}}
SITE = {**BASE, "resolution": "15min", "tariff": TRI}


def config(vehicle=None, **extra):
    """An App config with the v2g vehicle and its [export] prices unless ``extra`` replaces them."""
    return {**SITE, "vehicle": deepcopy(V2G if vehicle is None else vehicle), "export": deepcopy(EXPORT), **extra}


def checked(vehicle=None, **extra):
    value = {key: item for key, item in config(vehicle, **extra).items() if item is not None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return validate_config(merge_defaults(value))


def warned(vehicle=None, **extra):
    value = {key: item for key, item in config(vehicle, **extra).items() if item is not None}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_config(merge_defaults(value))
    return [str(item.message) for item in caught if issubclass(item.category, UserWarning)]


# --- defaults --------------------------------------------------------------


def test_v2g_defaults_follow_the_record():
    vehicle = checked().vehicle
    assert vehicle.mode == "v2g" and vehicle.reference_mode == "v2h"
    assert vehicle.v2h_min_soc == vehicle.min_soc and vehicle.v2g_min_soc == vehicle.v2h_min_soc
    assert vehicle.export_periods == ("peak",) and vehicle.v2g_cost == 400
    raised = checked({**V2G, "v2h_min_soc": 0.3}).vehicle
    assert raised.v2g_min_soc == 0.3
    assert checked({**V2G, "v2h_min_soc": 0.3, "v2g_min_soc": 0.5}).vehicle.v2g_min_soc == 0.5
    assert checked({**V2G, "v2g_cost": 0}).vehicle.v2g_cost == 0
    assert checked({**V2G, "reference_mode": "v1g"}).vehicle.reference_mode == "v1g"


def test_v2g_accepts_discharge_periods_as_v2h_does():
    vehicle = checked({**V2G, "discharge_periods": ["peak", "mid_peak"]}).vehicle
    assert vehicle.discharge_periods == ("peak", "mid_peak")


def test_v2g_keys_leave_other_vehicles_and_no_vehicle_unchanged():
    assert checked(VEHICLE, export=None).export is None
    resolved = resolve_app_config(BASE)
    assert resolved.export is None and "export" not in resolved.cfg
    v2h = checked(VEHICLE, export=None).vehicle
    assert v2h.export_periods == () and v2h.v2g_min_soc is None and v2h.v2g_cost is None


def test_references_of_a_v2g_study_never_export():
    configs = household_configs(checked({**V2G, "v2h_min_soc": 0.3, "discharge_periods": ["peak"]}).vehicle)
    assert {key: item.mode for key, item in configs.items()} == {"R0": "uncontrolled", "R1": "v2h", "R2": "v2g"}
    for key in ("R0", "R1"):
        assert configs[key].export_periods == () and configs[key].v2g_min_soc is None
        assert configs[key].v2g_cost is None
    assert configs["R1"].v2h_min_soc == 0.3 and configs["R1"].discharge_periods == ("peak",)


def test_economics_needs_both_v2g_prices():
    vehicle = checked().vehicle
    require_vehicle_prices(vehicle)
    for name in ("charger_cost", "v2g_cost"):
        broken = VehicleConfig.__new__(VehicleConfig)
        for field, value in vars(vehicle).items():
            object.__setattr__(broken, field, value)
        object.__setattr__(broken, name, None)
        with pytest.raises(ValueError, match=f"vehicle.{name}"):
            require_vehicle_prices(broken)


# --- refusals --------------------------------------------------------------


@pytest.mark.parametrize(
    ("vehicle", "extra", "message"),
    [
        (None, {"tariff": None}, r"vehicle.mode = 'v2g' needs a \[tariff\]"),
        ({k: v for k, v in V2G.items() if k != "export_periods"}, {}, r"needs 'vehicle.export_periods'"),
        ({k: v for k, v in V2G.items() if k != "v2g_cost"}, {}, r"needs 'vehicle.v2g_cost'"),
        ({k: v for k, v in V2G.items() if k != "charger_cost"}, {}, r"V2G vehicle needs 'vehicle.charger_cost'"),
        ({**V2G, "reference_mode": "v2g"}, {}, r"vehicle.reference_mode"),
        ({**V2G, "export_periods": ["off_peak"]}, {}, r"export_periods and charge_periods must be disjoint"),
        (
            {**V2G, "discharge_periods": ["mid_peak"], "export_periods": ["peak"]},
            {},
            r"export_periods' must lie within vehicle.discharge_periods",
        ),
        ({**V2G, "export_periods": ["evening"]}, {}, r"vehicle.export_periods' has unknown tariff period"),
        ({**V2G, "v2h_min_soc": 0.5, "v2g_min_soc": 0.4}, {}, r"v2h_min_soc <= v2g_min_soc <= max_soc"),
        ({**V2G, "max_soc": 0.9, "v2g_min_soc": 0.95}, {}, r"v2h_min_soc <= v2g_min_soc <= max_soc"),
        (None, {"export": None}, r"'vehicle.export_periods' needs '\[export\].prices'"),
        (None, {"export": {"prices": {"mid_peak": 0.2}}}, r"names peak, which '\[export\].prices' does not price"),
        (None, {"export": {"prices": {"evening": 0.2}}}, r"'export.prices' has period\(s\) evening"),
        (None, {"export": {"prices": {"peak": -0.1}}}, r"export.prices"),
        (None, {"export": {"prices": {"peak": 0.2, "q1": {"peak": 0.2}}}}, r"'export.prices' mixes prices"),
        (None, {"export": {}}, r"export.prices"),
        (None, {"export": {**EXPORT, "feed_back_credit_per_kwh": 0.05}}, r"feed_back_credit_per_kwh"),
        ({**V2G, "export_prices": {"peak": 0.2}}, {}, r"vehicle.export_prices"),
        (
            None,
            {"smart_charging": {"mode": "discharge_only", "discharge_periods": ["mid_peak"]}, "battery_kwh": 5},
            None,
        ),
    ],
)
def test_v2g_refusals_name_their_rule(vehicle, extra, message):
    if message is None:
        # Not a refusal: a home battery may discharge in other periods.
        assert checked(vehicle, **extra).vehicle.mode == "v2g"
        return
    with pytest.raises((ValueError, TypeError), match=message):
        checked(vehicle, **extra)


@pytest.mark.parametrize("mode", ["uncontrolled", "v1g", "v2h"])
@pytest.mark.parametrize(("key", "value"), [("export_periods", ["peak"]), ("v2g_min_soc", 0.5), ("v2g_cost", 0)])
def test_v2g_keys_are_refused_in_every_other_mode(mode, key, value):
    vehicle = {**VEHICLE, "mode": mode, key: value}
    with pytest.raises(ValueError, match=rf"'vehicle.{key}' needs mode = 'v2g'"):
        checked(vehicle, export=None)


def test_export_without_a_tariff_or_an_exporting_store_is_refused():
    with pytest.raises(ValueError, match=r"'\[export\]' needs a \[tariff\]"):
        checked(VEHICLE, tariff=None)
    with pytest.raises(ValueError, match=r"'\[export\]' needs a \[tariff\]"):
        validate_config(merge_defaults({**BASE, "export": EXPORT}))
    with pytest.raises(ValueError, match="no store names export_periods"):
        checked(VEHICLE)
    with pytest.raises(ValueError, match="no store names export_periods"):
        validate_config(merge_defaults({**SITE, "export": EXPORT}))


def test_a_period_cannot_be_vehicle_export_and_battery_charge():
    smart = {
        "mode": "fixed_target",
        "target_usable_fraction": 0.5,
        "charge_periods": ["peak"],
        "discharge_periods": ["off_peak"],
        "grid_charge_efficiency": 0.95,
    }
    with pytest.raises(ValueError, match="both vehicle.export_periods and smart_charging.charge_periods: peak"):
        checked(smart_charging=smart, battery_kwh=5)
    smart.update(charge_periods=["mid_peak"], discharge_periods=["peak"])
    assert checked(smart_charging=smart, battery_kwh=5).vehicle.mode == "v2g"


def test_every_vehicle_refusal_also_applies_to_v2g(monkeypatch):
    with pytest.raises(ValueError, match="daily_persistence.*not supported with"):
        checked(smart_charging={"mode": "daily_persistence"})
    with pytest.raises(ValueError, match=r"'\[vehicle\]' is not supported by the optimizer"):
        resolve_optimization_config({"location": "porto", "vehicle": V2G})
    with pytest.raises(ValueError, match="not supported in community sites"):
        _site_payload({"vehicle": V2G}, asset=False)
    blast = {**V2G, "degradation_engine": "blast", "blast_model": "nmc_gr_50ah_b1"}
    with pytest.raises(ValueError, match="vehicle.degradation_engine=blast.*Monte Carlo"):
        checked(blast, montecarlo={"weather_file": "missing.csv"})


def test_v2g_mixed_season_shapes_and_season_coverage():
    seasonal = {
        **SITE,
        "resolution": "h",
        "tariff": {
            "custom_schedule": _quarterly("Europe/Lisbon"),
            "currency": "EUR",
            "import_prices": {
                "q1": {"low": 0.25, "standard": 0.33, "high": 0.42},
                "q2": {"standard": 0.31},
                "q3": {"standard": 0.30},
                "q4": {"low": 0.25, "standard": 0.33, "high": 0.42},
            },
            "export_prices": {"all": 0.08},
        },
    }
    vehicle = {**V2G, "charge_periods": ["low"], "export_periods": ["high"]}
    with pytest.raises(ValueError, match=r"names high, which '\[export\].prices' does not price in season\(s\) q4"):
        checked(vehicle, **{**seasonal, "export": {"prices": {"q1": {"high": 0.5}}}})
    with pytest.raises(ValueError, match="'export.prices.q2' prices high, which season 'q2' never uses"):
        checked(vehicle, **{**seasonal, "export": {"prices": {"q1": {"high": 0.5}, "q2": {"high": 0.5}}}})
    resolved = checked(vehicle, **{**seasonal, "export": {"prices": {"q1": {"high": 0.5}, "q4": {"high": 0.2}}}})
    record = vehicle_export_record(resolved.vehicle, resolved.tariff, resolved.export)
    efficiency = 0.94**2 * 0.95**2
    assert [(row["season"], row["export_price"], row["import_price"]) for row in record["margin_table"]] == [
        ("q1", 0.5, 0.25),
        ("q4", 0.2, 0.25),
    ]
    assert [row["margin"] for row in record["margin_table"]] == [0.5 * efficiency - 0.25, 0.2 * efficiency - 0.25]


# --- warnings --------------------------------------------------------------


def test_a_profitable_v2g_configuration_warns_nothing():
    assert warned() == []


def test_margin_table_uses_the_round_trip_of_the_record():
    resolved = checked({**V2G, "charge_periods": ["off_peak", "mid_peak"], "export_periods": ["peak"]})
    assert vehicle_round_trip_efficiency(resolved.vehicle) == pytest.approx(0.797449, abs=1e-15)
    record = vehicle_export_record(resolved.vehicle, resolved.tariff, resolved.export)
    efficiency = 0.94**2 * 0.95 * 0.95
    assert record["round_trip_efficiency"] == efficiency and record["export_cap"] is None
    assert record["margin_table"] == [
        {
            "season": None,
            "export_period": "peak",
            "charge_period": charge,
            "export_price": 0.22,
            "import_price": price,
            "margin": 0.22 * efficiency - price,
        }
        for charge, price in (("off_peak", 0.10), ("mid_peak", 0.20))
    ]
    # Sold at 1.254 times its purchase price before wear, as the record says.
    assert 1 / efficiency == pytest.approx(1.254, abs=5e-4)


def test_no_positive_margin_warns():
    messages = warned(export={"prices": {"peak": 0.12}})
    assert len(messages) == 1 and "No pair of vehicle.export_periods and vehicle.charge_periods" in messages[0]
    assert "0.797449" in messages[0]


def test_v2g_without_charge_periods_warns_and_records_the_cap_but_no_table():
    vehicle = {key: value for key, value in V2G.items() if key != "charge_periods"}
    messages = warned(vehicle, export={"prices": {"peak": 0.01}})
    assert len(messages) == 1 and "export takes only the energy above the departure target" in messages[0]
    resolved = checked(vehicle)
    record = vehicle_export_record(resolved.vehicle, resolved.tariff, resolved.export)
    assert record["margin_table"] is None and record["export_cap"] == EXPORT_CAP_NOTE


def test_v2g_with_a_site_import_limit_warns():
    messages = warned(smart_charging={"mode": "disabled", "grid_import_limit_w": 7400})
    assert len(messages) == 1 and "smart_charging.grid_import_limit_w" in messages[0]


def test_away_charging_cheaper_than_export_warns():
    assert warned({**V2G, "away_charging": {**AWAY, "price": 0.3}}) == []
    messages = warned({**V2G, "away_charging": {**AWAY, "price": 0.1}}, export={"prices": {"peak": 0.22, "all": 0.15}})
    assert (
        len(messages) == 1
        and "away_charging.price (0.1) is below the lowest [export].prices value (0.15)" in messages[0]
    )


# --- the per-step price array ------------------------------------------------


def _tri_steps():
    tariff = checked().tariff
    index = pd.date_range("2026-01-05", periods=96, freq="15min", tz="Europe/Lisbon")
    return tariff.resolve(index, "Europe/Lisbon")


def test_export_prices_resolve_per_step_by_period_with_the_all_fallback():
    resolved = _tri_steps()
    labels = np.array(resolved.period_labels)
    prices = ExportSpec({"peak": 0.22, "all": 0.05}).resolve(resolved)
    assert prices.shape == (96,) and not prices.flags.writeable
    assert set(labels) == {"peak", "mid_peak", "off_peak"}
    np.testing.assert_array_equal(prices, np.where(labels == "peak", 0.22, 0.05))
    partial = ExportSpec({"peak": 0.22}).resolve(resolved)
    np.testing.assert_array_equal(partial, np.where(labels == "peak", 0.22, 0.0))


def test_export_prices_resolve_per_step_by_month_season():
    resolved = checked(
        {**V2G, "charge_periods": ["low"], "export_periods": ["high"]},
        resolution="h",
        tariff={
            "custom_schedule": _quarterly("Europe/Lisbon"),
            "currency": "EUR",
            "import_prices": {"all": 0.3},
            "export_prices": {"all": 0.08},
        },
        export={"prices": {"q1": {"high": 0.5, "all": 0.1}, "q2": {"all": 0.07}, "q4": {"high": 0.2}}},
    )
    index = pd.date_range("2026-01-01", "2027-01-01", freq="h", inclusive="left", tz="Europe/Lisbon")
    tariff = resolved.tariff.resolve(index, "Europe/Lisbon")
    prices = resolved.export.resolve(tariff)
    labels, quarter = np.array(tariff.period_labels), (index.month - 1) // 3
    high = labels == "high"
    assert high.any() and set(labels[(quarter == 1) | (quarter == 2)]) == {"standard"}
    expected = np.select(
        [(quarter == 0) & high, quarter == 0, quarter == 1, (quarter == 3) & high], [0.5, 0.1, 0.07, 0.2], 0.0
    )
    np.testing.assert_array_equal(prices, expected)


def test_season_prices_need_a_tariff_with_month_seasons():
    with pytest.raises(ValueError, match="no month seasons"):
        ExportSpec({"q1": {"peak": 0.2}}).resolve(_tri_steps())


def test_export_spec_pickles_and_records_its_shape():
    import pickle

    spec = ExportSpec({"q1": {"high": 0.5}, "q4": {"all": 0.2}})
    assert pickle.loads(pickle.dumps(spec)) == spec
    assert spec.record() == {"prices": {"q1": {"high": 0.5}, "q4": {"all": 0.2}}}


# --- revalue -----------------------------------------------------------------


def test_revalue_replaces_export_prices_whole_and_revalidates_them():
    old = config(export={"prices": {"peak": 0.22, "mid_peak": 0.15}})
    merged = _revalued_config(old, {"export": {"prices": {"all": 0.18}}})
    assert merged["export"] == {"prices": {"all": 0.18}}
    resolved = resolve_app_config(old)
    revalued = resolve_app_revaluation(resolved, merged, ["export"])
    assert dict(revalued.export.prices) == {"all": 0.18}
    assert dict(resolved.export.prices) == {"peak": 0.22, "mid_peak": 0.15}
    with pytest.raises(ValueError, match=r"names peak, which '\[export\].prices' does not price"):
        resolve_app_revaluation(resolved, _revalued_config(old, {"export": {"prices": {"mid_peak": 0.2}}}), ["export"])
    with pytest.raises(ValueError, match=r"'vehicle.export_periods' needs '\[export\].prices'"):
        resolve_app_revaluation(resolved, _revalued_config(old, {"export": None}), ["export"])


def test_v2g_cost_is_a_vehicle_price_revalue_may_change():
    old = config()
    resolved = resolve_app_config(old)
    revalued = resolve_app_revaluation(resolved, _revalued_config(old, {"vehicle": {"v2g_cost": 900}}), ["vehicle"])
    assert revalued.vehicle == replace(resolved.vehicle, v2g_cost=900)


def test_a_currency_change_must_restate_export_prices_and_v2g_cost():
    resolved = resolve_app_config(config())
    with pytest.raises(ValueError, match=r"export.prices.*vehicle.v2g_cost|vehicle.v2g_cost.*export.prices"):
        _check_currency_change(resolved, "USD", {"currency": "USD"})
    with pytest.raises(ValueError, match="export.prices") as raised:
        _check_currency_change(resolved, "USD", {"currency": "USD", "vehicle": {"v2g_cost": 0}})
    assert "v2g_cost" not in str(raised.value)


# --- provenance ----------------------------------------------------------------


def test_vehicle_provenance_records_the_export_screen_only_for_v2g():
    schedule = SimpleNamespace(schedule_hash=lambda: "hash")
    v2g = checked()
    record = vehicle_provenance(v2g.vehicle, schedule, tariff=v2g.tariff, export=v2g.export)
    assert record["config"]["export_periods"] == ("peak",) and record["config"]["v2g_cost"] == 400
    assert record["config"]["v2g_min_soc"] == v2g.vehicle.v2h_min_soc
    assert record["export"] == vehicle_export_record(v2g.vehicle, v2g.tariff, v2g.export)
    assert record["households"]["R1"]["mode"] == "v2h"
    v2h = checked(VEHICLE, export=None)
    plain = vehicle_provenance(v2h.vehicle, schedule, tariff=v2h.tariff, export=None)
    assert "export" not in plain
    assert not {"export_periods", "v2g_min_soc", "v2g_cost"} & set(plain["config"])


def test_tariff_record_carries_the_export_prices_only_with_export():
    resolved = resolve_app_config(config(export={"prices": {"peak": 0.22, "all": 0.0}}))
    tariff = _tri_steps()
    records = tariff_records(resolved, tariff, None, calendar_year=2026)
    assert records["tariff"]["storage_export_prices"] == {"peak": 0.22, "all": 0.0}
    plain = resolve_app_config({**SITE, "vehicle": VEHICLE})
    assert "storage_export_prices" not in tariff_records(plain, tariff, None, calendar_year=2026)["tariff"]


# --- simulate refuses until the dispatch exists ----------------------------------


def test_v2g_validates_but_simulate_and_montecarlo_refuse_before_any_input(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("the v2g refusal must come before inputs are read")

    monkeypatch.setattr("breos.app_inputs.load_consumption_profile", unexpected)
    monkeypatch.setattr("breos.montecarlo._weather_years", unexpected)
    app = breos.App(config())
    assert app._resolved.vehicle.mode == "v2g"
    with pytest.raises(NotImplementedError, match="vehicle.mode = 'v2g' passes validation, but its dispatch"):
        app.simulate()
    settings = breos.MonteCarloSettings(weather_file="nonexistent.csv", n_runs=1)
    with pytest.raises(NotImplementedError, match="dispatch is not built yet"):
        breos.run_montecarlo(config(), settings)


# --- review fixes --------------------------------------------------------------


def test_new_vehicle_fields_follow_the_released_ones():
    from dataclasses import fields

    names = [field.name for field in fields(VehicleConfig)]
    assert names[-3:] == ["v2g_min_soc", "export_periods", "v2g_cost"]
    assert names.index("charge_efficiency") == names.index("v2h_min_soc") + 1


def test_a_seasonal_pv_export_list_leaves_the_margin_table_flat():
    resolved = checked(
        {**V2G, "charge_periods": ["low"], "export_periods": ["high"]},
        resolution="h",
        tariff={
            "custom_schedule": _quarterly("Europe/Lisbon"),
            "currency": "EUR",
            "import_prices": {"all": 0.1},
            "export_prices": {"q1": {"all": 0.08}, "q2": {"all": 0.07}, "q3": {"all": 0.07}, "q4": {"all": 0.08}},
        },
        export={"prices": {"all": 0.3}},
    )
    table = vehicle_export_record(resolved.vehicle, resolved.tariff, resolved.export)["margin_table"]
    assert [(row["season"], row["export_period"], row["charge_period"]) for row in table] == [(None, "high", "low")]


@pytest.mark.parametrize("price", [-0.15, float("nan"), float("inf")])
def test_the_export_price_resolver_refuses_negative_and_non_finite_prices(price):
    with pytest.raises(ValueError, match="finite number at or above 0"):
        resolve_export_prices({"peak": price, "all": 0.05}, _tri_steps())

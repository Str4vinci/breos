"""The [smart_charging] table, the fixed-target controller and its instruction contract (ADR 0002, #178)."""

import pytest

from breos.app import App
from breos.smart_charging import SmartChargingSpec

BASE = {"location": "porto", "n_modules": 8, "annual_consumption_kwh": 4000, "battery_kwh": 5.0, "projection_years": 3}
TOU = {
    "schedule": "pt_mainland_2026_daily_bi",
    "currency": "EUR",
    "import_prices": {"peak": 0.28, "off_peak": 0.11},
    "export_prices": {"all": 0.05},
}
FIXED = {
    "mode": "fixed_target",
    "target_usable_fraction": 0.5,
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
    "grid_charge_efficiency": 0.95,
    "grid_import_limit_w": 5000,
}


def _app(smart_charging, **extra):
    return App({**BASE, "tariff": TOU, **extra, "smart_charging": smart_charging})


def _without(table, *keys):
    return {key: value for key, value in table.items() if key not in keys}


# --- [smart_charging] validation --------------------------------------------


@pytest.mark.parametrize(
    ("table", "extra", "error", "message"),
    [
        (
            {**FIXED, "target_usable_fraction": 50},
            {},
            ValueError,
            r"'smart_charging\.target_usable_fraction' must be between 0 and 1",
        ),
        (
            {**FIXED, "charge_periods": ["night"]},
            {},
            ValueError,
            r"'smart_charging\.charge_periods' has period\(s\) night that schedule 'pt_mainland_2026_daily_bi' "
            r"does not have\. Its periods: off_peak, peak\.",
        ),
        (
            {**FIXED, "discharge_periods": ["peak", "off_peak"]},
            {},
            ValueError,
            r"'smart_charging\.charge_periods' and 'smart_charging\.discharge_periods' share off_peak; "
            r"every step either charges or discharges;",
        ),
        (
            _without(FIXED, "grid_charge_efficiency"),
            {},
            ValueError,
            r"'smart_charging' needs smart_charging\.grid_charge_efficiency for mode = 'fixed_target'",
        ),
        (
            {**FIXED, "grid_charge_efficiency": 1.05},
            {},
            ValueError,
            r"'smart_charging\.grid_charge_efficiency' must be between 0 and 1 \(exclusive of the lower bound\)",
        ),
        *(
            (
                {"mode": "discharge_only", "discharge_periods": ["peak"], key: value},
                {},
                ValueError,
                rf"'discharge_only' does not take smart_charging\.{key}: it never charges from the grid",
            )
            for key, value in (("target_usable_fraction", 0.5), ("grid_import_limit_w", 5000))
        ),
        (
            FIXED,
            {"tariff": None},
            ValueError,
            r"'smart_charging\.mode' = 'fixed_target' needs a \[tariff\]",
        ),
        (
            FIXED,
            {"battery_kwh": 0.0},
            ValueError,
            r"'smart_charging\.mode' = 'fixed_target' needs a battery; set battery_kwh > 0",
        ),
    ],
)
def test_smart_charging_config_is_checked_at_construction(table, extra, error, message):
    with pytest.raises(error, match=message):
        _app(table, **extra)


def test_disabled_needs_neither_a_tariff_nor_a_battery():
    resolved = App({**BASE, "battery_kwh": 0.0, "smart_charging": {"mode": "disabled"}})._resolved

    assert resolved.smart_charging == SmartChargingSpec(mode="disabled")
    assert App(BASE)._resolved.smart_charging is None


# --- App runs ----------------------------------------------------------------


def _record_app_artifacts(monkeypatch):
    import breos.app as app_module

    artifacts = []
    run_app = app_module.run_app_simulation

    def record(*args):
        result = run_app(*args)
        artifacts.append(result)
        return result

    monkeypatch.setattr(app_module, "run_app_simulation", record)
    return artifacts


@pytest.mark.usefixtures("_patch_weather")
def test_a_fixed_target_app_run_pays_for_its_grid_charging():
    greedy = App({**BASE, "tariff": TOU, "emissions_country": "PT"})
    smart = _app(FIXED, emissions_country="PT")
    greedy.simulate()
    smart.simulate()
    plain, charged = greedy.result(), smart.result()
    grid_charge_kwh = smart._artifacts.first_year_results_df["Grid_AC_To_Battery"].sum() / 1000
    year1 = charged["smart_charging"]["yearly"][0]

    assert year1["battery_ac_to_load_kwh"]["grid_origin"] > 0.0
    # Grid charging happens only off peak, at 0.11 per kWh, and is part of the grid import cost.
    grid_charge = charged["grid_charge_cost_year1_prices"]
    assert grid_charge == pytest.approx(grid_charge_kwh * 0.11, abs=0.006)
    assert 0.0 < grid_charge <= charged["grid_import_cost_year1_prices"]

    # Grid energy shifted through the battery is imported, so it earns no
    # avoided emissions, and its round-trip loss counts against the system
    # (A10): self-consumed CO2 falls by the grid charge net of its delivery.
    assert charged["grid_import_kwh"] > plain["grid_import_kwh"]
    assert charged["co2_avoided_self_consumption_year1_kg"] < plain["co2_avoided_self_consumption_year1_kg"]
    ci = smart._resolved.emissions_params.avoided_intensity_gco2_kwh
    shift = year1["battery_ac_to_load_kwh"]["grid_origin"] - year1["grid_charge_ac_kwh"]
    assert charged["co2_avoided_self_consumption_year1_kg"] == pytest.approx(
        (charged["self_consumption_kwh"] + shift) * ci / 1000, abs=0.05
    )


# --- The fixed-target controller ---------------------------------------------


def test_monte_carlo_runs_fixed_target_charging(tmp_path, write_multiyear_weather):
    from breos.montecarlo import MonteCarloSettings, run_montecarlo

    weather = write_multiyear_weather(tmp_path / "multi.csv")
    settings = MonteCarloSettings(weather_file=str(weather), n_runs=2, years_per_run=2, seed=3, collect_yearly=True)
    greedy = run_montecarlo({**BASE, "tariff": TOU}, settings)
    charged = run_montecarlo({**BASE, "tariff": TOU, "smart_charging": FIXED}, settings)

    assert (greedy.yearly["Grid_AC_To_Battery_kWh"] == 0.0).all()
    assert (charged.yearly["Grid_AC_To_Battery_kWh"] > 0.0).all()
    assert (charged.yearly["Import_kWh"] > greedy.yearly["Import_kWh"]).all()
    record = charged.provenance["smart_charging"]
    assert record["mode"] == "fixed_target"
    assert record["schedule_hash"] == charged.provenance["tariff"]["schedule_hash"]
    assert "smart_charging" not in greedy.provenance

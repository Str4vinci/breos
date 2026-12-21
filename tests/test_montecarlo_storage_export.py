"""Home-battery export and site connection limits through Monte Carlo."""

import pytest

import breos.montecarlo as mc
from tests.test_battery_export_config import TARGET
from tests.test_montecarlo import _base_config
from tests.test_vehicle_v2g_config import TRI

SITE_METRICS = ("mean_site_load_unserved_kwh", "mean_site_pv_dc_curtailed_kwh")


def config(**export):
    return {
        **_base_config(),
        "start_date": "2025-01-01",
        "projection_years": 2,
        "resolution": "15min",
        "tariff": TRI,
        "smart_charging": {**TARGET, "export_periods": ["peak"]},
        "export": {"prices": {"peak": 0.22}, **export},
    }


@pytest.fixture
def weather(tmp_path, write_multiyear_weather):
    return write_multiyear_weather(tmp_path / "one.csv", years=(2021,))


def run(weather, cfg):
    settings = mc.MonteCarloSettings(
        weather_file=str(weather), n_runs=2, years_per_run=2, load_uncertainty=0.1, seed=7, collect_yearly=True
    )
    return mc.run_montecarlo(cfg, settings)


def test_battery_export_reaches_the_runs_and_the_summary(weather):
    result = run(weather, config())
    assert (result.runs["mean_battery_export_kwh"] > 0).all()
    for column in ("mean_pv_export_kwh", "mean_battery_export_kwh"):
        assert result.summary[column]["count"] == 2
        assert result.summary[column]["mean"] == pytest.approx(result.runs[column].mean())
    assert not set(SITE_METRICS) & set(result.runs)


def test_site_limits_reach_the_summary(weather):
    result = run(weather, config(site_import_limit_kva=0.5, site_export_limit_kva=0.5))
    assert (result.runs["mean_site_load_unserved_kwh"] > 0).all()
    assert (result.runs["mean_site_pv_dc_curtailed_kwh"] > 0).all()
    for column in SITE_METRICS:
        assert result.summary[column]["count"] == 2
        assert result.summary[column]["mean"] == pytest.approx(result.runs[column].mean())

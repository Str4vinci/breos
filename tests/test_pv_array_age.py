"""An array already in service when the simulation starts: ``pv_arrays[i].age_years``."""

import math
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from breos import App, app_inputs
from breos.app_config import resolve_app_config
from breos.app_inputs import reuse_prepared_inputs
from breos.community.config import parse_community_config
from breos.community.runner import run_community
from breos.montecarlo import build_year_cache, run_montecarlo
from breos.solar import _combined_age_pct
from tests.test_community_runner import assert_same_projection, offline_deps  # noqa: F401
from tests.test_montecarlo_year_cache import BASE as MC_BASE
from tests.test_montecarlo_year_cache import _result_bits, _settings
from tests.test_multi_inverter import EAST, TWO_INVERTERS, WEST

RATE = 0.01
BASE = {
    "location": "porto",
    "annual_consumption_kwh": 4000,
    "battery_kwh": 0.0,
    "pv_degradation_rate": RATE,
    "projection_years": 3,
}


def aged(array, years):
    return {**array, "age_years": years}


def run(cfg):
    app = App({**BASE, **cfg})
    app.simulate()
    return app


def pv_dc(app):
    return app.timeseries()["PV_DC"].to_numpy()


def yearly_dc(app):
    return [row["pv_dc_generation_kwh"] for row in app.result()["yearly"]]


def stages(app):
    return {stage["key"]: stage for stage in app.result()["pv_loss_waterfall"]["stages"]}


@pytest.mark.parametrize("bad", [True, "3", None, math.nan, math.inf, -1.0])
def test_the_age_must_be_a_finite_number_of_at_least_zero(trina, bad):
    with pytest.raises((TypeError, ValueError), match=r"pv_arrays\[1\]\.age_years"):
        resolve_app_config({**BASE, "pv_arrays": [EAST, aged(WEST, bad)]})


def test_an_age_of_zero_moves_no_number(trina, _patch_weather):
    new = run({"pv_arrays": [EAST, WEST]})
    explicit = run({"pv_arrays": [aged(EAST, 0), aged(WEST, 0)]})
    pd.testing.assert_frame_equal(new.timeseries(), explicit.timeseries())
    for key in ("yearly", "pv_loss_waterfall"):
        assert new.result()[key] == explicit.result()[key], key
    assert "initial_age" not in stages(new)


def test_a_degradation_rate_of_zero_leaves_an_old_array_as_new(trina, _patch_weather):
    new = run({"pv_arrays": [EAST, WEST], "pv_degradation_rate": 0.0})
    old = run({"pv_arrays": [EAST, aged(WEST, 12)], "pv_degradation_rate": 0.0})
    np.testing.assert_array_equal(pv_dc(old), pv_dc(new))
    assert "initial_age" not in stages(old)


@pytest.mark.parametrize("reverse", [False, True], ids=["old-last", "old-first"])
def test_each_array_starts_degraded_by_its_own_age_in_every_year(trina, _patch_weather, reverse):
    # Without string fidelity or cables the DC is the arrays' sum, so the
    # compound age is exact in every year: (1 - rate) ** (age + year).
    age = 2.5
    east, west = run({"pv_arrays": [EAST]}), run({"pv_arrays": [WEST]})
    arrays = [EAST, aged(WEST, age)]
    both = run({"pv_arrays": arrays[::-1] if reverse else arrays})

    np.testing.assert_allclose(pv_dc(both), pv_dc(east) + pv_dc(west) * (1 - RATE) ** age, rtol=1e-12, atol=1e-9)
    for year, (total, e, w) in enumerate(zip(yearly_dc(both), yearly_dc(east), yearly_dc(west), strict=True)):
        assert total == pytest.approx(e + w * (1 - RATE) ** age, abs=0.02), year
    assert yearly_dc(both)[2] == pytest.approx(
        yearly_dc(east)[0] * (1 - RATE) ** 2 + yearly_dc(west)[0] * (1 - RATE) ** (age + 2), abs=0.02
    )

    # The waterfall's new stage removes the old array's age loss.
    lost = stages(west)["pvwatts_static"]["energy_kwh"] * (1 - (1 - RATE) ** age)
    removed = stages(both)["pvwatts_static"]["energy_kwh"] - stages(both)["initial_age"]["energy_kwh"]
    assert removed == pytest.approx(lost, abs=0.02)
    assert both.result()["pv_kwp"] == pytest.approx(east.result()["pv_kwp"] + west.result()["pv_kwp"])


def test_the_combined_age_percentage_weights_by_energy_and_is_zero_without_production():
    def breakdown(static, pct):
        series = pd.Series([static])
        return SimpleNamespace(
            age_degradation_pct=pct, dc_after_static_losses=series, age_degradation_loss=series * pct / 100
        )

    assert _combined_age_pct([breakdown(300.0, 0.0), breakdown(100.0, 10.0)]) == pytest.approx(2.5)
    assert _combined_age_pct([breakdown(0.0, 0.0), breakdown(0.0, 10.0)]) == 0.0
    assert _combined_age_pct([breakdown(0.0, 10.0), breakdown(0.0, 10.0)]) == 0.0


def test_a_dark_aged_array_reports_no_initial_age(trina, _patch_weather, monkeypatch):
    real = app_inputs._prepare_solarpos_and_weather

    def dark(weather, *args, **kwargs):
        weather = weather.copy()
        weather[["ghi", "dni", "dhi"]] = 0.0
        return real(weather, *args, **kwargs)

    monkeypatch.setattr(app_inputs, "_prepare_solarpos_and_weather", dark)
    app = run({"pv_arrays": [aged(EAST, 8)], "timeseries_pv_stages": True, "projection_years": 1})
    assert "initial_age" not in stages(app)
    assert "PV_DC_Loss_Initial_Age" not in app.timeseries()


@pytest.mark.parametrize("period", [None, {"start": "2025-06-01", "end": "2025-06-08"}], ids=["annual", "period"])
def test_separate_inverters_and_cables_see_the_aged_array_and_the_stages_balance(trina, _patch_weather, period):
    cfg = deepcopy(TWO_INVERTERS)
    for string in cfg["pv_strings"]:
        string.update(cable_length_m=25, cable_cross_section_mm2=4)
    cfg = {**cfg, "start_date": "2025-01-01", "timeseries_pv_stages": True, **({"period": period} if period else {})}
    new = run(cfg)
    cfg["pv_arrays"][1] = aged(cfg["pv_arrays"][1], 8)
    old = run(cfg)

    # Only the west array aged: the east inverter still clips exactly as
    # before, and no rating moves.
    ts_new, ts_old = new.timeseries(), old.timeseries()
    np.testing.assert_allclose(ts_old["PV_DC_Curtailed"], ts_new["PV_DC_Curtailed"], rtol=1e-9, atol=1e-9)
    assert ts_old["PV_DC"].sum() < ts_new["PV_DC"].sum()
    assert old.result()["pv_kwp"] == new.result()["pv_kwp"]
    assert old._resolved.inverter_ac_capacity_w == new._resolved.inverter_ac_capacity_w

    # The stage columns and the waterfall both end at the dispatched PV DC.
    assert ts_old["PV_DC_Loss_Initial_Age"].sum() > 0 and "PV_DC_Loss_Initial_Age" not in ts_new
    losses = ts_old.filter(regex="^PV_DC_Loss_(Initial_Age|Shading|String|Parallel|MPPT)").sum(axis=1)
    np.testing.assert_allclose(ts_old["PV_DC_Stage_Static_Losses"] - losses, ts_old["PV_DC"], atol=1e-6)
    waterfall = old.result()["pv_loss_waterfall"]
    assert [s["key"] for s in waterfall["stages"]][5:7] == ["pvwatts_static", "initial_age"]
    last = waterfall["stages"][-1]["energy_kwh"]
    assert last == pytest.approx(waterfall["energy_balance"]["pv_dc"]["generation_kwh"], abs=0.02)


def test_an_old_array_eases_a_binding_input_current_limit(trina, _patch_weather):
    cfg = deepcopy(TWO_INVERTERS)
    cfg = {**cfg, "timeseries_pv_stages": True}
    cfg["inverters"][1]["mppts"][0]["max_input_current_a"] = 6
    new = run(cfg)
    cfg["pv_arrays"][1] = aged(cfg["pv_arrays"][1], 8)
    old = run(cfg)
    limit_new = stages(new)["pvwatts_static"]["energy_kwh"] - stages(new)["mppt_limits"]["energy_kwh"]
    assert limit_new > 0
    # The age acts before the limit: the clipped current is lower, so less is lost to the limit.
    loss = {name: app.timeseries()["PV_DC_Loss_MPPT_Limit"].sum() for name, app in (("new", new), ("old", old))}
    assert 0 <= loss["old"] < loss["new"]
    waterfall = old.result()["pv_loss_waterfall"]
    assert waterfall["stages"][-1]["key"] == "mppt_limits"
    assert waterfall["stages"][-1]["energy_kwh"] == pytest.approx(
        waterfall["energy_balance"]["pv_dc"]["generation_kwh"], abs=0.02
    )


def test_a_reused_preparation_follows_a_change_of_rate(trina, _patch_weather):
    arrays = {"pv_arrays": [EAST, aged(WEST, 10)]}
    fresh = pv_dc(run({**arrays, "pv_degradation_rate": 0.02}))
    with reuse_prepared_inputs():
        run({**arrays, "pv_degradation_rate": 0.01})
        reused = pv_dc(run({**arrays, "pv_degradation_rate": 0.02}))
    np.testing.assert_array_equal(reused, fresh)


def test_a_monte_carlo_year_cache_follows_a_change_of_rate(trina, tmp_path, write_multiyear_weather):
    settings = _settings(write_multiyear_weather(tmp_path / "multi.csv"))
    cfg = {**{k: v for k, v in MC_BASE.items() if k != "n_modules"}, "pv_arrays": [EAST, aged(WEST, 10)]}
    cache = build_year_cache(cfg, settings)
    faster = {**cfg, "pv_degradation_rate": 0.02}
    fresh = _result_bits(run_montecarlo(faster, settings))
    assert _result_bits(run_montecarlo(faster, settings, year_cache=cache)) == fresh
    assert _result_bits(run_montecarlo(cfg, settings, year_cache=cache)) != fresh


def test_a_community_site_with_an_old_array_runs_as_alone(trina, offline_deps):  # noqa: F811
    participant = {"id": "home", "annual_consumption_kwh": 3500, "pv_arrays": [EAST, aged(WEST, 10)]}
    raw = {
        "community": {
            "location": "porto",
            "start_date": "2026-01-01",
            "resolution": "15min",
            "projection_years": 2,
            "allocation": "proportional",
            "shared_energy_price": 0,
            "shared_network_charge": 0,
            "surplus_price": 0,
        },
        "participants": [participant],
    }
    parsed = parse_community_config(raw)
    community = run_community(parsed, deps=offline_deps, retain_site_frames=True)
    app = App({**parsed.community.shared.app_payload(), **{k: v for k, v in participant.items() if k != "id"}})
    app.simulate()
    assert_same_projection(community.sites["home"].projection, app._artifacts.projection)
    assert "initial_age" in stages(app)

"""An absolute inverter AC rating, resolved once and read by every consumer (#181)."""

import pytest

from breos import App
from breos.app_config import build_costs_dict, override_config, resolve_app_config
from breos.cli import _apply_sweep_values, _build_config, build_parser
from tests.offline_app import offline_weather
from tools.generate_app_golden import SCENARIOS

BASE = {**SCENARIOS["native_h_battery"], "execution_backend": "python"}


def test_the_rating_sets_the_resolved_capacity():
    resolved = resolve_app_config({**BASE, "inverter_ac_rating_kw": 3.2})
    assert resolved.inverter_ac_capacity_w == 3200.0
    # The ratio no longer sizes anything, so it is reported unset.
    assert resolved.cfg["inverter_loading_ratio"] is None
    # The cost parameters carry the ratio the rating implies.
    peak_w = resolved.cfg["n_modules"] * resolved.avg_module_power_w
    assert resolved.cost_params.dc_ac_ratio == peak_w / 3200.0


def test_without_the_rating_the_ratio_sizes_the_inverter():
    resolved = resolve_app_config(BASE)
    assert resolved.cfg["inverter_ac_rating_kw"] is None
    assert resolved.inverter_ac_capacity_w == BASE["n_modules"] * resolved.avg_module_power_w / 1.25


def test_rating_and_ratio_are_exclusive():
    with pytest.raises(ValueError, match="both size the inverter; set one of them"):
        resolve_app_config({**BASE, "inverter_ac_rating_kw": 3.2, "inverter_loading_ratio": 1.2})


@pytest.mark.parametrize("rating", [0, -1.0, float("nan")])
def test_a_bad_rating_is_refused(rating):
    with pytest.raises(ValueError, match="inverter_ac_rating_kw"):
        resolve_app_config({**BASE, "inverter_ac_rating_kw": rating})


@pytest.mark.parametrize("config", [{"inverter_ac_rating_kw": 3.2}, {"inverter_loading_ratio": 1.4}])
def test_capex_prices_the_rating_that_clips(config):
    resolved = resolve_app_config({**BASE, **config})
    costs = build_costs_dict(resolved.cfg, resolved)
    kw = resolved.inverter_ac_capacity_w / 1000
    assert costs["inverter_cost"] == resolved.cost_params.inverter_cost_per_kw * kw


def test_the_run_clips_and_reports_at_the_rating():
    with offline_weather():
        low = App({**BASE, "inverter_ac_rating_kw": 1.5})
        low.simulate()
        high = App({**BASE, "inverter_ac_rating_kw": 6.0})
        high.simulate()
    low_result, high_result = low.result(), high.result()
    assert low_result["pv_loss_waterfall"]["inverter"]["ac_capacity_kw"] == 1.5
    assert high_result["pv_loss_waterfall"]["inverter"]["ac_capacity_kw"] == 6.0
    # A smaller inverter clips more and costs less.
    assert low_result["total_investment"] < high_result["total_investment"]
    assert low_result["usable_ac_system_production_kwh"] < high_result["usable_ac_system_production_kwh"]
    assert low_result["provenance"]["resolved_config"]["inverter_ac_rating_kw"] == 1.5


def test_a_later_layer_replaces_the_other_sizing_key():
    assert override_config({"inverter_loading_ratio": 1.25, "n_modules": 8}, {"inverter_ac_rating_kw": 3.0}) == {
        "n_modules": 8
    }
    # Both in the one layer is still refused when the config resolves.
    both = {"inverter_ac_rating_kw": 3.0, "inverter_loading_ratio": 1.2}
    assert override_config({}, both) == {}
    swept = _apply_sweep_values({**BASE, "inverter_loading_ratio": 1.25}, {"inverter_ac_rating_kw": 3.0})
    assert "inverter_loading_ratio" not in swept
    assert resolve_app_config(swept).inverter_ac_capacity_w == 3000.0


def test_a_swept_table_replaces_the_whole_table():
    base = {"smart_charging": {"mode": "discharge_only", "discharge_periods": ["peak"]}}
    disabled = {"smart_charging": {"mode": "disabled"}}
    assert _apply_sweep_values(base, disabled) == disabled


def test_a_cli_flag_replaces_the_file_ratio(tmp_path):
    config_file = tmp_path / "system.toml"
    config_file.write_text(
        'location = "porto"\nn_modules = 8\nannual_consumption_kwh = 4000\ninverter_loading_ratio = 1.25\n'
    )
    args = build_parser().parse_args(["run", "--config", str(config_file), "--inverter-ac-rating-kw", "3.3"])
    config = _build_config(args)
    assert config["inverter_ac_rating_kw"] == 3.3
    assert "inverter_loading_ratio" not in config

"""A replacement the economic decision may delay below the threshold (#549, ADR 0003 E18)."""

from __future__ import annotations

import pytest

from breos import App
from breos import projection as projection_module
from breos.projection import swap_healths
from tests.test_app_replacement_control import _optimizer_design
from tests.test_terminal_replacement import _app

# A battery that ages fast enough to cross several healths in a few years.
FAST = {
    "projection_years": 6,
    "battery_eol_percentage": 0.95,
    "calendar_model": "naumann_lam_field_calibrated_v1",
    "battery_replacement_min_remaining_years": 1.0,
}
DELAY = {"battery_replacement_decision": "economic", "battery_replacement_delay_to": 0.85}
CHEAP = {"battery_replacement_cost": 80.0, "costs": {"electricity_cost": 1.5}}


def test_the_healths_tried():
    assert swap_healths(0.8, 0.55) == (0.8, 0.75, 0.7, 0.65, 0.6, 0.55)
    assert swap_healths(0.7, 0.62) == (0.7, 0.65, 0.62)
    assert swap_healths(0.7, 0.68) == (0.7, 0.68)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"battery_replacement_delay_to": 0.5}, "needs the replacement decision 'economic'"),
        ({**DELAY, "battery_eol_percentage": 0.85}, "must be below the end-of-life threshold, 0.85; got 0.85"),
        ({**DELAY, "battery_replacement_delay_to": 55}, "battery_replacement_delay_to"),
    ],
)
def test_a_wrong_delay_is_refused(config, message):
    base = {"location": "porto", "n_modules": 6, "annual_consumption_kwh": 3000, "battery_kwh": 5.0}
    with pytest.raises(ValueError, match=message):
        App({**base, **config})


@pytest.fixture(scope="module")
def plans():
    """A decided run, and the projection and its NPV of every sequence of swaps it tried, simulated whole."""
    tried = {}
    original = projection_module.decide_delayed_replacements

    def keep(run, npv, healths, **options):
        def recorded(limit, plan):
            shared = run(limit, plan)
            whole = run(limit, projection_module.SwapPlan(plan.healths))
            tried[plan.healths, limit[1]] = (shared, whole, float(npv(shared)), float(npv(whole)))
            return shared

        return original(recorded, npv, healths, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(projection_module, "decide_delayed_replacements", keep)
        app = _app(**FAST, **DELAY, **CHEAP)
    return app, tried


def test_a_run_that_shares_years_is_the_whole_run(plans):
    _, tried = plans
    assert max(len(healths) for healths, _ in tried) >= 2
    for shared, whole, shared_npv, whole_npv in tried.values():
        assert shared_npv == whole_npv
        assert shared.carry.soh_pct == whole.carry.soh_pct
        assert shared.yearly_df.equals(whole.yearly_df)
        swaps = [[e for e in run.end_of_life_events if e["action"] == "replaced"] for run in (shared, whole)]
        assert swaps[0] == swaps[1]


def test_every_sequence_is_compared_and_the_best_one_reported(plans):
    app, tried = plans
    result = app.result()
    record = result["battery_replacement_decision"]
    assert record["healths"] == [0.95, 0.9, 0.85]
    made = {key: npv for key, (run, _, npv, _) in tried.items() if run.total_replacements == len(key[0])}
    reported = {(tuple(b["replaced_at_health"]), b["then"] or "keep"): b["npv"] for b in record["branches"]}
    assert reported == {key: pytest.approx(npv, abs=0.005) for key, npv in made.items()}
    assert record["chosen"]["npv"] == max(reported.values()) == result["npv_savings"]
    assert record["extra_projections"] == len(reported) - 1

    plain = _app(**FAST, **CHEAP)
    assert record["threshold_npv"] == plain.result()["npv_savings"]
    assert record["threshold_replacements"] == plain.result()["battery_replacements"]
    economic = _app(**FAST, **CHEAP, battery_replacement_decision="economic").result()
    assert result["npv_savings"] >= economic["npv_savings"]
    for branch in economic["battery_replacement_decision"]["branches"]:
        key = ((0.95,) * branch["replacements"], branch["then"] or "keep")
        assert reported[key] == branch["npv"]


def test_the_best_sequence_is_found_by_schedules_of_thresholds(plans):
    """Each single swap is what the threshold rule gives at that health, when it swaps once."""
    app, _ = plans
    for branch in app.result()["battery_replacement_decision"]["branches"]:
        if branch["then"] is None and branch["replaced_at_health"] and len(set(branch["replaced_at_health"])) == 1:
            health = branch["replaced_at_health"][0]
            alone = _app(**{**FAST, "battery_eol_percentage": health}, **CHEAP).result()
            if alone["battery_replacements"] == branch["replacements"]:
                assert alone["npv_savings"] == branch["npv"]


def test_a_delayed_swap_reports_the_crossing_and_the_swap(plans):
    app, _ = plans
    result = app.result()
    chosen = result["battery_replacement_decision"]["chosen"]
    assert chosen["replaced_at_health"] and chosen["replaced_at_health"][0] < 0.95  # otherwise this tests nothing
    crossing, swap = result["battery_end_of_life_events"][:2]
    assert (crossing["action"], crossing["reason"]) == ("deferred", "economic")
    assert crossing["soh_pct"] <= 95.0 and crossing["time_years"] < swap["time_years"]
    decision = crossing["decision"]
    assert (decision["chosen"], decision["replace_at_health"]) == ("defer", chosen["replaced_at_health"][0])
    assert decision["npv"]["defer"] == max(decision["npv"].values()) == result["npv_savings"]
    assert swap["action"] == "replaced" and swap["soh_pct"] <= 100 * decision["replace_at_health"]
    assert result["battery_replacements"] == len(chosen["replaced_at_health"])
    assert result["battery_first_end_of_life_action"] == "deferred"


@pytest.mark.parametrize("backend", ["python", "numba"])
def test_both_backends_decide_alike(plans, backend):
    if backend == "numba":
        pytest.importorskip("numba")
    app, _ = plans
    other = _app(**FAST, **DELAY, **CHEAP, execution_backend=backend).result()
    assert (
        other["battery_replacement_decision"]["chosen"]["replaced_at_health"]
        == (app.result()["battery_replacement_decision"]["chosen"]["replaced_at_health"])
    )
    assert other["npv_savings"] == pytest.approx(app.result()["npv_savings"], abs=0.01)


def test_app_and_the_optimizer_delay_alike(monkeypatch):
    from tests.offline_app import serve_app_inputs
    from tests.test_app_replacement_control import _design_inputs, _optimizer_app

    weather, load = _design_inputs()
    serve_app_inputs(monkeypatch, weather, load)
    battery = {
        "eol_percentage": 0.97,
        "replacement_min_remaining_years": 1.0,
        "calendar_model": "naumann_lam_field_calibrated_v1",
        "replacement_cost": 5.0,
        "replacement_decision": "economic",
        "replacement_delay_to": 0.9,
    }
    app = _optimizer_app(load, 4, **battery).result()
    design = _optimizer_design(4, **battery).metrics
    assert app["npv_savings"] == round(design["Projected_NPV"], 2)
    assert app["battery_replacements"] == design["Projected_Total_Replacements"]
    runs = design["Projected_Replacement_Decision_Projections"]
    assert runs == app["battery_replacement_decision"]["extra_projections"] + 1 > 3


@pytest.mark.parametrize(
    ("battery", "message"),
    [
        ({"replacement_delay_to": 0.5}, "needs the replacement decision 'economic'"),
        ({"replacement_delay_to": 0.75, "replacement_decision": "economic", "eol_percentage": 0.7}, "must be below"),
    ],
)
def test_the_optimizer_refuses_a_wrong_delay(battery, message):
    with pytest.raises(ValueError, match=message):
        _optimizer_design(3, **battery)

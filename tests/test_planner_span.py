"""The compiled pass over a daily planner's days repeats the day-by-day planner bit for bit."""

import dataclasses

import numpy as np
import pytest

from breos import _daily_targets, _planner_span
from breos._controller import _ControllerSession
from breos._daily_persistence import PastDays
from breos._planner_span import PlannerSpan
from breos.utils import get_hours_per_step
from tests.backend_parity import needs_numba
from tests.controller_cases import FREQS, _battery, _core, _scenario, _steps_per_day
from tests.offline_app import BASE, TOU, simulate_offline
from tests.test_daily_persistence import SPEC

DAYS = 24


def _controller(freq, backend, **settings):
    from breos._daily_persistence import DailyPersistenceController

    return DailyPersistenceController(dataclasses.replace(SPEC, **settings), get_hours_per_step(freq), backend)


def _busy(start, days, freq, zone):
    """A scenario whose load changes from day to day, so that the planner's targets do too."""
    steps = _steps_per_day(freq)
    scenario = _scenario(start, days * steps, freq, zone)
    factor = np.repeat(np.random.default_rng(5).uniform(0.2, 5.0, days), steps)
    return dataclasses.replace(scenario, load=scenario.load.mul(factor, axis=0))


def _hourly_prices(scenario):
    """The scenario on prices that change every step, which every term of the plan's cost then moves."""
    rng = np.random.default_rng(11)
    prices = rng.uniform(0.05, 0.4, scenario.n_steps)
    # Some hours without grid charging are the cheapest: a refill cannot use them.
    prices[(np.asarray(scenario.tariff.period_labels) == "peak") & (rng.random(scenario.n_steps) < 0.3)] = 0.005
    tariff = dataclasses.replace(
        scenario.tariff,
        import_price_per_kwh=tuple(prices.tolist()),
        export_price_per_kwh=tuple(rng.uniform(0.0, 0.1, scenario.n_steps).tolist()),
    )
    return dataclasses.replace(scenario, tariff=tariff)


def _split_hours(scenario):
    """The scenario with periods that change within the hour, at other steps each day."""
    labels = np.random.default_rng(4).choice(["off_peak", "mid", "peak"], scenario.n_steps, p=[0.4, 0.3, 0.3])
    tariff = dataclasses.replace(scenario.tariff, period_labels=tuple(labels.tolist()))
    return dataclasses.replace(scenario, tariff=tariff)


def _run(scenario, backend, *, settings=None, battery=None, **kwargs):
    return _core(
        scenario,
        backend,
        controller=_controller(scenario.freq, backend, **(settings or {})),
        battery=_battery(**(battery or {})),
        initial_energy_wh=600.0,
        **kwargs,
    )


def _carried(run):
    """The session's carry, with the days an hourly plan remembers as values that compare."""
    carry = run.controller_carry
    if not isinstance(carry.policy_state, PastDays):
        return carry
    days = [
        (day.logical_day_ordinal, day.slot_keys, day.pv_dc_w.tolist(), day.load_w.tolist(), day.forecast_pv_dc_w)
        for day in carry.policy_state.days
    ]
    return dataclasses.replace(carry, policy_state=(days, carry.policy_state.forecast))


def _assert_same(expected, actual):
    assert expected.buffers.matrix.tobytes() == actual.buffers.matrix.tobytes()
    assert expected.controller_instructions == actual.controller_instructions
    assert expected.controller_instructions.instruction_hash() == actual.controller_instructions.instruction_hash()
    assert _carried(expected) == _carried(actual)
    assert repr(expected.aging) == repr(actual.aging)
    assert repr(expected.degradation_tracking) == repr(actual.degradation_tracking)
    assert expected.degradation_periods == actual.degradation_periods


@pytest.fixture
def decisions(monkeypatch):
    """The steps the Python controller decided at."""
    seen = []
    decide = _ControllerSession.decide
    monkeypatch.setattr(
        _ControllerSession,
        "decide",
        lambda self, position, state: (seen.append(position), decide(self, position, state))[1],
    )
    return seen


AC = dict(coupling="ac", battery_inverter_ac_capacity_w=2500.0, battery_inverter_efficiency=0.96)
# A plan for each hour, free to charge and discharge in any.
HOURLY = dict(
    target_interval="hour",
    soc_states=None,
    overlap_policy="hold_target",
    charge_periods=("off_peak", "mid", "peak"),
    discharge_periods=("off_peak", "mid", "peak"),
    target_levels=11,
)
CASES = {
    # Berlin across its spring change and New York across its fall change; midnights fall inside the ageing days.
    "spring": (("2024-03-20T10:00Z", "Europe/Berlin"), {}, {}),
    "fall": (("2024-10-24T15:00Z", "America/New_York"), {}, {}),
    "utc": (("2024-06-01T00:00Z", "UTC"), {}, {}),
    "one day ahead": (("2024-01-10T00:00Z", "Europe/Berlin"), dict(forecast_horizon_days=1), {}),
    "four days ahead": (("2024-01-10T00:00Z", "Europe/Berlin"), dict(forecast_horizon_days=4, soc_states=12), {}),
    "wear cost": (("2024-02-10T00:00Z", "Europe/Berlin"), dict(wear_cost_per_kwh=0.03), {}),
    "ac coupled": (
        ("2024-02-10T00:00Z", "Europe/Berlin"),
        dict(grid_charge_efficiency=None, battery_coupling="ac"),
        AC,
    ),
    "replaced": (("2024-06-01T00:00Z", "Europe/Berlin"), {}, dict(initial_soh=70.05)),
    "hourly prices": (("2024-01-10T00:00Z", "Europe/Berlin"), dict(target_levels=21, soc_states=9), {}),
    # Charging in the last hours too: the value of the energy left at the day's end decides here.
    "hourly prices, one day": (
        ("2024-01-10T00:00Z", "Europe/Berlin"),
        dict(
            target_levels=21,
            forecast_horizon_days=1,
            charge_periods=("off_peak", "mid"),
            discharge_periods=("peak",),
        ),
        {},
    ),
    "hourly prices, three days": (("2024-04-10T00:00Z", "UTC"), dict(target_levels=21, forecast_horizon_days=3), {}),
    "hourly plan, spring": (("2024-03-12T10:00Z", "Europe/Berlin"), HOURLY, {}),
    # A day of 25 hours, with days the compiled pass plans again after it.
    "hourly plan, fall": (("2024-10-10T15:00Z", "Europe/Berlin"), HOURLY, {}),
    "hourly plan, utc": (("2024-06-01T00:00Z", "UTC"), {**HOURLY, "wear_cost_per_kwh": 0.01}, {}),
    "hourly plan, one day": (
        ("2024-01-10T00:00Z", "America/New_York"),
        {**HOURLY, "forecast_horizon_days": 1, "target_levels": 21},
        {},
    ),
    "hourly plan, ac coupled": (
        ("2024-02-10T00:00Z", "Europe/Berlin"),
        {**HOURLY, "grid_charge_efficiency": None, "battery_coupling": "ac"},
        AC,
    ),
    "hourly plan, split hours": (
        ("2024-06-01T00:00Z", "Europe/Berlin"),
        {**HOURLY, "charge_periods": ("off_peak", "mid"), "discharge_periods": ("peak", "mid")},
        {},
    ),
    "hourly plan, replaced": (("2024-06-01T00:00Z", "Europe/Berlin"), HOURLY, dict(initial_soh=70.1)),
    "small steps": (("2024-01-10T00:00Z", "Europe/Berlin"), dict(target_levels=21, soc_states=9), {}),
}


@needs_numba
@pytest.mark.parametrize("freq", FREQS)
@pytest.mark.parametrize("case", CASES)
def test_compiled_days_match_the_day_by_day_planner(case, freq, decisions, monkeypatch):
    (start, zone), settings, battery = CASES[case]
    scenario = _busy(start, 34 if case == "hourly plan, fall" else DAYS, freq, zone)
    if case.startswith("hourly prices"):
        scenario = _hourly_prices(scenario)
    if case.endswith("split hours"):
        scenario = _split_hours(_hourly_prices(scenario))
    compiled = _run(scenario, "numba", settings=settings, battery=battery)
    in_python = len(decisions)
    decisions.clear()
    with monkeypatch.context() as patch:
        patch.setattr(PlannerSpan, "supports", staticmethod(lambda *args: False))
        day_by_day = _run(scenario, "numba", settings=settings, battery=battery)
    assert in_python < len(decisions) - 5
    _assert_same(day_by_day, compiled)
    # The case is one where the planner has something to decide.
    targets = compiled.controller_instructions.grid_target_fraction
    assert len(np.unique(targets[~np.isnan(targets)])) > 1
    if case.endswith("replaced"):
        assert compiled.buffers.replaced.any()


@needs_numba
def test_compiled_days_match_the_python_backend():
    scenario = _busy("2024-03-24T10:00Z", 12, "h", "Europe/Berlin")
    _assert_same(_run(scenario, "python"), _run(scenario, "numba"))


@needs_numba
@pytest.mark.parametrize("finalize", [True, False])
@pytest.mark.parametrize("settings", [{}, HOURLY], ids=["target per day", "plan per hour"])
def test_the_session_resumes_from_any_day(settings, finalize, monkeypatch):
    # Every third day is left to Python, so the compiled pass stops and starts
    # with a civil day half done, a day's record pending and a carry to rebuild.
    plain_days = _ControllerSession._plain_days

    def fewer(self, days_before):
        plain = plain_days(self, days_before)
        plain[::3] = False
        return plain

    scenario = _busy("2024-01-10T00:00Z", DAYS, "h", "America/New_York")
    with monkeypatch.context() as patch:
        patch.setattr(PlannerSpan, "supports", staticmethod(lambda *args: False))
        expected = _run(scenario, "numba", settings=settings, finalize_degradation=finalize)
    monkeypatch.setattr(_ControllerSession, "_plain_days", fewer)
    _assert_same(expected, _run(scenario, "numba", settings=settings, finalize_degradation=finalize))


@needs_numba
def test_an_hourly_plan_starts_a_year_on_the_days_of_the_year_before(monkeypatch):
    """Those days had that year's PV output; the compiled pass reads only its own year's."""
    smart = {
        **{name: HOURLY[name] for name in ("target_interval", "overlap_policy", "target_levels")},
        "mode": "daily_persistence",
        "charge_periods": ["off_peak", "peak"],
        "discharge_periods": ["off_peak", "peak"],
        "grid_charge_efficiency": 0.95,
    }
    config = {**BASE, "tariff": TOU, "smart_charging": smart, "pv_degradation_rate": 0.1, "execution_backend": "numba"}
    compiled = simulate_offline({**config, "projection_years": 3})
    monkeypatch.setattr(PlannerSpan, "supports", staticmethod(lambda *args: False))
    day_by_day = simulate_offline({**config, "projection_years": 3})
    runs = [app._artifacts.projection for app in (day_by_day, compiled)]
    hashes = [run.controller_instructions.instruction_hash() for run in runs]
    assert hashes[0] == hashes[1]
    assert runs[0].yearly_df.equals(runs[1].yearly_df)


@needs_numba
def test_a_choice_that_rounding_could_change_goes_to_the_python_planner(decisions, monkeypatch):
    from breos import _numba_dispatch

    scenario = _busy("2024-01-10T00:00Z", 8, "h", "Europe/Berlin")
    # The pass's own functions, not compiled, so that their constants can be changed.
    monkeypatch.setattr(_numba_dispatch, "_run_planner_span_numba", _planner_span.planner_span)
    expected = _run(scenario, "numba")
    plain = len(decisions)
    decisions.clear()
    monkeypatch.setattr(_planner_span, "_ROUNDOFF", 1.0)
    _assert_same(expected, _run(scenario, "numba"))
    # Every civil day the run touches.
    assert len(decisions) == 9 > plain


@needs_numba
def test_equal_runs_tie_on_the_lower_target_without_the_python_planner(decisions, monkeypatch):
    # In summer a full battery makes every target the same run: a tie, but not a doubtful one.
    scenario = _scenario("2024-06-10T00:00Z", 12 * 24, "h", "UTC")
    scenario = dataclasses.replace(scenario, load=scenario.load * 0.02)
    run = _run(scenario, "numba")
    assert len(decisions) < 8
    targets = run.controller_instructions.grid_target_fraction[5 * 24 : 9 * 24]
    assert set(targets[~np.isnan(targets)]) == {_daily_targets.target_grid(5)[0]}


@needs_numba
@pytest.mark.parametrize("settings", [{}, HOURLY], ids=["day", "hour"])
@pytest.mark.parametrize("finalize", [False, True])
def test_a_run_that_ends_inside_a_long_civil_day_leaves_it_open(settings, finalize):
    # The last block of 24 hours lies inside 27 October, which has 25.
    scenario = _busy("2024-10-25T22:15Z", 2, "15min", "Europe/Berlin")
    runs = [
        _run(scenario, backend, settings=settings, finalize_degradation=finalize) for backend in ("python", "numba")
    ]
    _assert_same(*runs)
    carry = runs[1].controller_carry
    assert carry.complete_days_observed == 0 and carry.last_complete_observed_day is None
    assert carry.pending_day.captured_slots == 97 and len(carry.pending_day.slot_keys) == 100


@needs_numba
@pytest.mark.parametrize("settings", [{}, HOURLY], ids=["target per day", "plan per hour"])
def test_a_run_that_ends_with_a_civil_day_carries_no_decision(settings):
    # 26 days from a midnight in Berlin. The last ageing day starts an hour into the long day the run ends with.
    scenario = _busy("2024-10-01T23:00Z", 26, "h", "Europe/Berlin")
    runs = [_run(scenario, name, settings=settings, finalize_degradation=False) for name in ("python", "numba")]
    _assert_same(*runs)
    assert runs[1].controller_carry.active_day_decision is None


@needs_numba
@pytest.mark.parametrize("days", [1, 2, 3, 4, 9, 12])
@pytest.mark.parametrize("settings", [dict(forecast_horizon_days=4), HOURLY], ids=["target per day", "plan per hour"])
def test_a_run_shorter_than_the_days_it_needs(settings, days):
    scenario = _busy("2024-06-01T00:00Z", days, "h", "UTC")
    _assert_same(_run(scenario, "python", settings=settings), _run(scenario, "numba", settings=settings))


@needs_numba
def test_a_controller_of_ones_own_decides_every_day():
    from breos._daily_persistence import DailyPersistenceController

    decided = []

    class Own(DailyPersistenceController):
        def decide_day(self, *args, **kwargs):
            decided.append(1)
            return super().decide_day(*args, **kwargs)

    scenario = _busy("2024-06-01T00:00Z", 10, "h", "UTC")
    _core(scenario, "numba", controller=Own(SPEC, 1.0, "numba"), battery=_battery(), initial_energy_wh=600.0)
    assert len(decided) == 10


@needs_numba
def test_missing_prices_raise_like_the_day_by_day_planner():
    scenario = _busy("2024-06-01T00:00Z", 10, "h", "UTC")
    tariff = dataclasses.replace(scenario.tariff)
    object.__setattr__(tariff, "import_price_per_kwh", tariff.import_price_per_kwh[:72])
    scenario = dataclasses.replace(scenario, tariff=tariff)
    messages = []
    for backend in ("python", "numba"):
        with pytest.raises((IndexError, ValueError)) as error:
            _run(scenario, backend, settings=dict(forecast_horizon_days=1))
        messages.append(repr(error.value))
    assert messages[0] == messages[1]


@needs_numba
@pytest.mark.parametrize("case", ["one day ahead", "ac coupled"])
def test_a_planner_run_compiles_the_day_once(case, monkeypatch):
    """Numba compiles the day anew for every other set of argument types."""
    from numba import typeof

    from breos import _numba_dispatch

    observed, types = _numba_dispatch._run_observed, {}

    def record(kernel, arguments):
        first = 4 if kernel.__name__ == "planner_span_kernel" else 3
        types.setdefault(kernel.__name__, set()).add(tuple(typeof(group) for group in arguments[first : first + 8]))
        if first == 3:
            # Each candidate's reserve and target levels take the place of two of the instructions.
            assert not any(levels.flags.writeable for levels in arguments[12:14])
        return observed(kernel, arguments)

    monkeypatch.setattr(_numba_dispatch, "_run_observed", record)
    (start, zone), settings, battery = CASES[case]
    _run(_busy(start, DAYS, "h", zone), "numba", settings=settings, battery=battery)
    assert types.keys() == {"planner_span_kernel", "_dispatch_day_candidates"}
    assert len(set.union(*types.values())) == 1, types

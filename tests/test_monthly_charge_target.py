"""``smart_charging.target_usable_fraction`` as twelve monthly targets."""

import numpy as np
import pytest

from breos import App
from tests.offline_app import BASE, TOU, simulate_offline

CHARGING = {
    "mode": "fixed_target",
    "target_usable_fraction": 0.6,
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
    "grid_charge_efficiency": 0.95,
}
WINTER = [0.9, 0.8, 0.5, 0.2, 0, 0, 0, 0, 0.1, 0.4, 0.8, 0.9]


def _app(target, **config):
    smart = {**CHARGING, "target_usable_fraction": target, **config.pop("smart", {})}
    return simulate_offline({**BASE, "tariff": TOU, "smart_charging": smart, **config})


def test_twelve_equal_targets_give_the_run_of_one_number():
    one, twelve = _app(0.6), _app([0.6] * 12)
    assert twelve._artifacts.instructions.instruction_hash() == one._artifacts.instructions.instruction_hash()
    assert twelve._artifacts.yearly_df.equals(one._artifacts.yearly_df)
    assert twelve.result()["provenance"]["smart_charging"]["target_usable_fraction"] == [0.6] * 12


@pytest.mark.parametrize("backend", ["python", "numba"])
def test_each_step_takes_the_target_of_its_local_month(backend):
    if backend == "numba":
        pytest.importorskip("numba")
    app = _app(
        WINTER,
        execution_backend=backend,
        smart={"overlap_policy": "hold_target", "discharge_periods": ["peak", "off_peak"]},
    )
    set_, index = app._artifacts.instructions, app._artifacts.resolved_tariff.index
    month = index.tz_convert("Europe/Lisbon").month.to_numpy()
    charging = ~np.isnan(set_.grid_target_fraction)
    assert set(month[charging]) == set(range(1, 13))
    np.testing.assert_array_equal(set_.grid_target_fraction[charging], np.array(WINTER)[month[charging] - 1])
    np.testing.assert_array_equal(set_.reserve_fraction[charging], set_.grid_target_fraction[charging])
    bought = app._artifacts.first_year_results_df["Grid_AC_To_Battery"].to_numpy()
    assert bought[month == 1].sum() > 0 and bought[month == 7].sum() == 0


@pytest.mark.parametrize(
    "target, message", [([0.5] * 11, "list of twelve"), ([0.5] * 11 + [1.2], r"target_usable_fraction\[11\]")]
)
def test_refusals(target, message):
    with pytest.raises(ValueError, match=message):
        App({**BASE, "tariff": TOU, "smart_charging": {**CHARGING, "target_usable_fraction": target}})

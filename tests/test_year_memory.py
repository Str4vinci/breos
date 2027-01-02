"""The years of a projection share one results matrix without seeing each other's values."""

import copy
import re

import numpy as np
import pandas as pd
import pytest

from breos import App, battery
from breos.battery import _ROW_COLUMNS, BatteryConfig, share_year_memory, simulate_energy_balance_summary
from tools import generate_app_golden as golden

DAYS = 120
INDEX = pd.date_range("2025-01-01", periods=DAYS * 24, freq="h")

CASES = {
    "dc": {},
    "ac": {"coupling": "ac", "battery_inverter_ac_capacity_w": 2000.0, "battery_inverter_efficiency": 0.95},
    "site limit": {"site_export_limit_w": 800.0},
    "replaced": {"eol_percentage": 0.99},
    "retired": {"eol_percentage": 0.99, "enable_replacement": False, "skipped_replacement_action": "retire"},
}


def _summary(options):
    hour = INDEX.hour.to_numpy()
    pv = pd.Series(np.maximum(0.0, np.sin((hour - 6) / 12 * np.pi)) * 4000, index=INDEX)
    load = pd.DataFrame({"load": np.random.default_rng(4).gamma(2, 300, len(INDEX))}, index=INDEX)
    config = BatteryConfig(nominal_energy_wh=5000, **options)
    return simulate_energy_balance_summary(pv, load, config, freq="h", return_degradation_state=True)


@pytest.mark.parametrize("case", CASES)
def test_a_year_writes_over_every_value_of_the_year_before(case):
    expected = _summary(CASES[case])
    with share_year_memory():
        used = battery._year_memory.take(len(INDEX), vehicle=False)
        for row, name in enumerate(_ROW_COLUMNS):
            if "Vehicle" not in name:
                used[row] = np.nan
        del used
        reused = _summary(CASES[case])
    assert repr(reused) == repr(expected)


def test_a_matrix_still_in_use_is_not_handed_out():
    with share_year_memory():
        first = battery._year_memory.take(48, vehicle=False)
        view = first[3]
        first = None
        second = battery._year_memory.take(48, vehicle=False)
        assert not np.shares_memory(view, second)
        address = second.ctypes.data
        second = None
        assert battery._year_memory.take(48, vehicle=False).ctypes.data == address
    assert battery._year_memory.take(48, vehicle=False) is None
    assert battery._year_memory.matrix is None


@pytest.mark.parametrize("scenario", ["native_h_pv_only", "ac_coupled_tou_h", "blast_h_battery"])
def test_a_projection_is_the_same_with_and_without_shared_memory(monkeypatch, scenario):
    monkeypatch.setattr("breos.app.fetch_tmy_weather_data", golden._fake_fetch)
    monkeypatch.setattr("breos.app.load_weather", lambda **options: None)

    def rows():
        app = App(copy.deepcopy(golden.SCENARIOS[scenario]))
        app.simulate()
        # Whether Numba compiled or loaded its kernels depends on the machine's cache.
        return re.sub(r"'jit_cache': '\w+'", "", repr(app.result()))

    shared = rows()
    monkeypatch.setattr(battery._YearMemory, "take", lambda self, n_steps, *, vehicle: None)
    assert rows() == shared

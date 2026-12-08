"""Battery replacement NPV discounts each outlay from its swap instant."""

import pytest

from tests.offline_app import offline_weather
from tools.generate_app_golden import SCENARIOS


@pytest.fixture(scope="module")
def replacement_app():
    from breos import App

    with offline_weather():
        # v1 ages fast enough for two swaps in this scenario.
        calendar = {"calendar_model": "naumann_lam_field_calibrated_v1"}
        app = App({**SCENARIOS["native_h_replacement"], **calendar, "execution_backend": "auto"})
        app.simulate()
        return app


@pytest.fixture(scope="module")
def replacement_result(replacement_app):
    return replacement_app.result()


def test_replacement_npv_discounts_each_outlay_from_its_swap_instant(replacement_result):
    discount_rate = replacement_result["provenance"]["resolved_config"]["discount_rate"]
    rows = [row for row in replacement_result["financial"] if row.get("cost_replacement")]
    expected = sum(row["cost_replacement"] / (1 + discount_rate) ** row["replacement_time_years"] for row in rows)

    assert replacement_result["battery_replacements"] == 2
    assert len(rows) == 2
    assert replacement_result["battery_replacement_cost_npv"] == pytest.approx(expected, abs=0.02)
    # t = 0 prices, neither inflated nor discounted, beside the discounted total.
    assert replacement_result["battery_replacement_cost_t0_prices"] == 5000.0
    assert replacement_result["battery_replacement_cost_npv"] < replacement_result["battery_replacement_cost_t0_prices"]

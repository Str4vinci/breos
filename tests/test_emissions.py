"""Tests for the emissions module."""

import numpy as np
import pytest

from breos.emissions import EmissionsParams, calculate_co2_projection


def _last_year(params, pv_kwh, export_kwh, grid_shift_kwh=None):
    shift = None if grid_shift_kwh is None else np.array([grid_shift_kwh])
    return calculate_co2_projection(np.array([pv_kwh]), np.array([export_kwh]), params, shift).iloc[-1]


class TestCO2Projection:
    def test_separate_export_factor_sums_exactly(self):
        params = EmissionsParams(
            average_grid_carbon_intensity_gco2_kwh=100.0,
            export_displacement_carbon_intensity_gco2_kwh=25.0,
        )
        year = _last_year(params, 10.0, 6.0)

        assert year["CO2_Avoided_SelfConsumed_kg"] == pytest.approx(0.4)
        assert year["CO2_Avoided_Export_kg"] == pytest.approx(0.15)
        assert year["CO2_Avoided_Total_kg"] == pytest.approx(
            year["CO2_Avoided_SelfConsumed_kg"] + year["CO2_Avoided_Export_kg"]
        )

    def test_grid_shift_counts_against_self_consumption(self):
        params = EmissionsParams(average_grid_carbon_intensity_gco2_kwh=100.0)
        year = _last_year(params, 10.0, 6.0, grid_shift_kwh=-1.0)
        # (10 - 6 - 1) kWh * 100 g/kWh
        assert year["CO2_Avoided_SelfConsumed_kg"] == pytest.approx(0.3)
        assert year["CO2_Avoided_CI_gCO2_kWh"] == 100.0

    def test_export_factor_falls_back_to_avoided_grid_factor(self):
        params = EmissionsParams(marginal_grid_carbon_intensity_gco2_kwh=300.0)
        year = _last_year(params, 10.0, 6.0)
        assert year["CO2_Avoided_Export_kg"] == pytest.approx(1.8)
        assert params.average_intensity_gco2_kwh == 300.0

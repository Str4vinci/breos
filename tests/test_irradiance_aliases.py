"""One irradiance alias map for the resampler, the PV model and horizon shading (#211)."""

import pytest

from breos.utils import find_irradiance_column, irradiance_component


@pytest.mark.parametrize(
    ("column", "component"),
    [
        ("ghi", "ghi"),
        ("GHI", "ghi"),
        ("Shortwave_Radiation", "ghi"),
        ("direct_normal_irradiance", "dni"),
        ("temp_air", None),
    ],
)
def test_irradiance_component_is_case_insensitive(column, component):
    assert irradiance_component(column) == component


def test_find_irradiance_column_prefers_exact_then_earlier_aliases():
    assert find_irradiance_column(["GHI", "ghi"], "ghi") == "ghi"
    assert find_irradiance_column(["shortwave_radiation", "GHI"], "ghi") == "GHI"
    assert find_irradiance_column(["temp_air"], "dni") is None

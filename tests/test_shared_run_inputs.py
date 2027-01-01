"""The shortcuts around the day loop give what the full route gives."""

import numpy as np
import pandas as pd
import pytest

from breos import battery, projection
from breos.app_results import _row_dicts, monthly_to_dicts
from breos.inverter import InverterConversion, InverterUnits
from breos.load_profiles import load_profile
from breos.projection import ProjectionYear, _SharedAlignment
from breos.utils import dominant_year
from breos.weather import _align_temperature_to_index

INDEX = pd.date_range("2025-01-01", periods=72, freq="h", tz="Europe/Lisbon")


def _series(seed: int, index: pd.DatetimeIndex = INDEX) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).uniform(0.0, 3000.0, len(index)), index=index)


def _year(**series) -> ProjectionYear:
    return ProjectionYear(pv_degradation_factor=1.0, **series)


def _assert_same_alignment(shared, year, temperature):
    got = shared.align(year, temperature, "h")
    expected = _SharedAlignment().align(year, temperature, "h")
    assert got.index.equals(expected.index)
    for name in ("pv_dc_w", "load_w", "temperature_c"):
        np.testing.assert_array_equal(getattr(got, name), getattr(expected, name))


def test_a_projection_aligns_again_when_a_shared_series_changes(monkeypatch):
    calls = []
    align = projection.align_simulation_inputs
    monkeypatch.setattr(projection, "align_simulation_inputs", lambda *a, **k: calls.append(1) or align(*a, **k))
    load, temperature = _series(1).to_frame("load"), _series(2) / 100
    shared = _SharedAlignment()

    first = shared.align(_year(pv_dc=_series(3), houseload=load), temperature, "h")
    second = shared.align(_year(pv_dc=_series(4), houseload=load), temperature, "h")
    assert len(calls) == 1
    np.testing.assert_array_equal(second.pv_dc_w, _series(4).to_numpy())
    assert second.load_w is first.load_w

    _assert_same_alignment(shared, _year(pv_dc=_series(4), houseload=_series(5).to_frame("load")), temperature)
    _assert_same_alignment(shared, _year(pv_dc=_series(4), houseload=load), _series(6) / 100)


def test_a_year_with_a_missing_pv_value_still_raises():
    load = _series(1).to_frame("load")
    shared = _SharedAlignment()
    shared.align(_year(pv_dc=_series(3), houseload=load), None, "h")
    broken = _series(4)
    broken.iloc[5] = np.nan
    with pytest.raises(ValueError) as full:
        _SharedAlignment().align(_year(pv_dc=broken, houseload=load), None, "h")
    with pytest.raises(ValueError) as short:
        shared.align(_year(pv_dc=broken, houseload=load), None, "h")
    assert str(short.value) == str(full.value)


def test_the_frame_built_from_the_matrix_has_every_column_at_its_place():
    out = battery._ResultBuffers(len(INDEX))
    out.matrix[:] = np.random.default_rng(7).normal(size=out.matrix.shape)
    columns = {name: np.array(out.columns[name]) for name in battery._FRAME_COLUMNS}
    frame = out.to_frame(INDEX)
    pd.testing.assert_frame_equal(frame, pd.DataFrame({"Datetime": INDEX, **columns}), check_exact=True)


def test_only_columns_said_to_be_zero_are_left_unread():
    columns = {name: np.full(3, 0.1) for name in ("PV_DC", "Vehicle_Energy")}
    assert battery._column_sums(columns) == {"PV_DC": 0.1 + 0.1 + 0.1, "Vehicle_Energy": 0.1 + 0.1 + 0.1}
    assert battery._column_sums(columns, battery._VEHICLE_COLUMNS)["Vehicle_Energy"] == 0.0
    assert {"Battery_AC_Export", "Netted_At_Meter", "Site_Load_Unserved"}.isdisjoint(battery._VEHICLE_COLUMNS)


@pytest.mark.parametrize("start", ["2025-01-01", "2024-12-31 22:00", "2025-06-30 12:00"])
def test_dominant_year_is_the_most_common_year(start):
    index = pd.date_range(start, periods=8760, freq="h", tz="UTC")
    for case in (index, index.tz_convert("Europe/Lisbon"), index[::-1]):
        assert dominant_year(case) == int(case.year.value_counts().idxmax())


def test_a_changed_load_profile_does_not_reach_the_next_call():
    first = load_profile("demandlib_h0", 4000, "2025-01-01", freq="h")
    kept = first.copy()
    first.iloc[:] = 0.0
    first["extra"] = 1.0
    pd.testing.assert_frame_equal(load_profile("demandlib_h0", 4000, "2025-01-01", freq="h"), kept, check_exact=True)


def test_temperature_on_the_simulation_index_equals_the_search():
    readings = _series(8) / 100
    direct = _align_temperature_to_index(readings, INDEX, label="temperature")
    # One more reading takes the general route.
    longer = pd.concat([readings, pd.Series([1.0], index=[INDEX[-1] + pd.Timedelta("1h")])])
    pd.testing.assert_series_equal(
        direct, _align_temperature_to_index(longer, INDEX, label="temperature"), check_exact=True, check_names=False
    )


def test_row_dicts_equal_iterrows():
    frame = pd.DataFrame({"Year": [1, 2], "kWh": [0.1, np.nan], "Count": [3, 4]})
    mixed = frame.assign(Label=["a", None])
    for case in (frame, mixed):
        rows = [dict(row) for _, row in case.iterrows()]
        assert repr(_row_dicts(case)) == repr(rows)


def test_the_monthly_table_leaves_the_results_frame_unchanged():
    frame = battery._ResultBuffers(len(INDEX)).to_frame(INDEX)
    before = frame.copy()
    monthly_to_dicts(frame, "h")
    pd.testing.assert_frame_equal(frame, before)


def test_changed_inverter_units_are_aligned_again():
    def units(share: float) -> InverterUnits:
        shares = pd.DataFrame({0: share, 1: 1.0 - share}, index=INDEX)
        ones = pd.DataFrame(1.0, index=INDEX, columns=[0, 1])
        conversion = InverterConversion()
        return InverterUnits(
            ac_capacity_w=(2000.0, 3000.0),
            efficiency=(None, None),
            conversions=(conversion, conversion),
            shares=shares,
            ac_derate=ones,
            curve_rows=ones * 0.0,
        )

    load, shared = _series(1).to_frame("load"), _SharedAlignment()
    for share in (0.25, 0.5):
        year = _year(pv_dc=_series(3), houseload=load, inverter_units=units(share))
        aligned = shared.align(year, None, "h")
        assert (aligned.inverter_units.shares[0] == share).all()

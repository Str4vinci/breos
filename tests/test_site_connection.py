"""Site import and export constraints through the App facade."""

import numpy as np
import pytest

from breos._dispatch import _ROW, _apply_site_limits
from breos._run_summary import format_run_summary
from breos.battery import (
    _PV_ONLY_ROWS,
    BatteryConfig,
    _apply_site_limits_to_steps,
    _PvOnlySummaryBuffers,
    _ResultBuffers,
    simulate_energy_balance_summary,
)
from tests.backend_parity import BACKENDS, assert_frames_bit_equal, needs_numba
from tests.energy_conservation import assert_energy_conservation, assert_vehicle_conservation
from tests.offline_app import BASE, simulate_offline
from tests.test_battery_export_config import TARGET, config
from tests.test_vehicle_v2g_config import V2G


@pytest.mark.parametrize("freq", ["h", "15min"])
def test_pv_only_site_respects_zero_export_and_counts_unserved_load(freq):
    cfg = {
        **BASE,
        "resolution": freq,
        "battery_kwh": 0,
        "projection_years": 1,
        "export": {"site_import_limit_kva": 0.1, "site_export_limit_kva": 0, "site_power_factor": 0.9},
    }
    app = simulate_offline(cfg)
    result = app.result()
    frame = app.timeseries()
    assert frame["Import_From_Grid"].max() == pytest.approx(90.0)
    assert (frame["PV_AC_Export"] == 0.0).all()
    assert frame["Site_Load_Unserved"].sum() > 0.0
    assert frame["Site_PV_DC_Curtailed"].sum() > 0.0
    assert result["site_load_unserved_kwh"] > 0.0 and result["site_pv_dc_curtailed_kwh"] > 0.0
    assert result["provenance"]["site_connection"]["import_limit_w"] == pytest.approx(90.0)
    summary = format_run_summary(result)
    assert "Unserved load" in summary and f"{result['site_load_unserved_kwh']:.2f} kWh" in summary
    assert "Site PV curtailment" in summary and f"{result['site_pv_dc_curtailed_kwh']:.2f} kWh DC" in summary
    assert result["site_baseline_grid_import_kwh"] < result["consumption_kwh"]
    assert result["grid_independence_pct"] == pytest.approx(
        100.0 * (1 - (result["site_load_unserved_kwh"] + result["grid_import_kwh"]) / result["consumption_kwh"]),
        abs=0.01,
    )
    from breos.projection import build_pv_only_battery_config

    assert_energy_conservation(frame, build_pv_only_battery_config(app._resolved.cfg, app._resolved))
    with pytest.raises(ValueError, match="same site connection limits"):
        app.revalue({"export": {"site_import_limit_kva": 0.2}})


def _shared_site(backend, coupling, import_limit_kva=2.0, **overrides):
    controls = {**TARGET, "charge_periods": ["mid_peak"]}
    kwargs = {}
    if coupling == "ac":
        controls.pop("grid_charge_efficiency")
        kwargs = {
            "battery_inverter_ac_rating_kw": 2.5,
            "battery_inverter_efficiency": 0.94,
            "costs": {"battery_inverter_cost_per_kw": 120.0},
        }
    return config(
        controls,
        vehicle=V2G,
        execution_backend=backend,
        battery_coupling=coupling,
        projection_years=1,
        export={"prices": {"peak": 0.22}, "site_export_limit_kva": 1.0, "site_import_limit_kva": import_limit_kva},
        **kwargs,
        **overrides,
    )


@needs_numba
@pytest.mark.parametrize("coupling", ["dc", "ac"])
@pytest.mark.parametrize(("import_limit_kva", "active"), [(0.5, "Site_Load_Unserved"), (2.0, "Vehicle_AC_Export")])
def test_site_limits_parity_python_numba_bit_for_bit(coupling, import_limit_kva, active):
    window = {"start": "2023-03-20", "end": "2023-04-03"}
    python, numba = (
        simulate_offline(_shared_site(backend, coupling, import_limit_kva=import_limit_kva, period=window)).timeseries()
        for backend in ("python", "numba")
    )
    # A tight import limit leaves load unserved; only a wide one leaves the vehicle energy to export.
    for column in (active, "Site_PV_DC_Curtailed", "Battery_AC_Export"):
        assert python[column].sum() > 0.0, column
    assert_frames_bit_equal(python, numba, "site limits: ")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("coupling", ["dc", "ac"])
def test_site_limit_is_shared_by_pv_stationary_battery_and_vehicle(backend, coupling):
    app = simulate_offline(_shared_site(backend, coupling))
    frame = app.timeseries()
    exports = frame["PV_AC_Export"] + frame["Battery_AC_Export"] + frame["Vehicle_AC_Export"]
    assert frame["Import_From_Grid"].max() <= 2000.0 + 1e-8
    assert exports.max() == pytest.approx(1000.0)
    assert (exports <= 1000.0 + 1e-8).all()
    assert frame["PV_AC_Export"].max() == pytest.approx(1000.0)
    assert frame["Battery_AC_Export"].max() > 0.0
    assert frame["Vehicle_AC_Export"].max() > 0.0
    from breos.projection import build_battery_config

    assert_energy_conservation(frame, build_battery_config(app._resolved.cfg, app._resolved, initial_soh=100.0))
    # The whole-site identity counts stationary export and unserved load.
    from breos.utils import get_hours_per_step

    assert_vehicle_conservation(frame, app._resolved.vehicle, get_hours_per_step(app._resolved.cfg["resolution"]))
    # Each household's bill shows the demand its site limit left unserved.
    result = app.result()
    households = result["vehicle"]["households"]
    assert set(households) == {"R0", "R1", "R2"}
    for household in households.values():
        assert household["totals"]["site_load_unserved_kwh"] == sum(
            year["site_load_unserved_kwh"] for year in household["yearly"]
        )
    assert households["R2"]["totals"]["site_load_unserved_kwh"] == pytest.approx(
        result["site_load_unserved_kwh"], abs=0.01
    )


def _limit_inputs(n_steps, storage_export):
    """Per-step flows that reach every branch of the meter limits: no cut, a
    partial cut, a cut capped at the whole AC, and imports above the cap
    with and without night draw. Some zeros are negative."""
    rng = np.random.default_rng(7)
    rows = {}
    for name in _PV_ONLY_ROWS + ("Battery_AC_Export", "Vehicle_AC_Export"):
        values = rng.uniform(0.0, 3000.0, n_steps)
        values[rng.random(n_steps) < 0.2] = 0.0
        values[rng.random(n_steps) < 0.05] = -0.0
        rows[name] = values
    rows["Inverter_Loss"] = rows["PV_Direct_Inverter_Loss"]
    if not storage_export:
        rows["Battery_AC_Export"] = rows["Vehicle_AC_Export"] = np.zeros(n_steps)
    return rows


def _step_by_step(rows, steps, caps):
    reference = _ResultBuffers(len(rows["PV_DC"]))
    reference.zero_fill()
    for name, values in rows.items():
        reference.matrix[_ROW[name]] = values
    for step in range(*steps.indices(reference.matrix.shape[1])):
        _apply_site_limits(reference.matrix, step, *caps)
    return reference.matrix


CAPS = [(1500.0, 800.0), (float("inf"), 0.0), (2000.0, float("inf")), (0.0, 0.0)]


@pytest.mark.parametrize("caps", CAPS)
@pytest.mark.parametrize("steps", [slice(None), slice(40, 170)])
def test_meter_limits_on_many_steps_equal_the_step_by_step_limits(caps, steps):
    rows = _limit_inputs(200, storage_export=True)
    # Each loss row must be cut from its own values.
    rows["Inverter_Loss"] = rows["PV_Direct_Inverter_Loss"] + 25.0
    vectorized = _ResultBuffers(200)
    vectorized.zero_fill()
    for name, values in rows.items():
        vectorized.matrix[_ROW[name]] = values
    _apply_site_limits_to_steps(vectorized.columns, steps, *caps)
    assert vectorized.matrix.tobytes() == _step_by_step(rows, steps, caps).tobytes()


@pytest.mark.parametrize("caps", CAPS)
def test_meter_limits_on_the_summary_buffer_equal_the_full_buffer(caps):
    # The reduced buffer shares one array between the two inverter-loss rows.
    rows = _limit_inputs(200, storage_export=False)
    summary = _PvOnlySummaryBuffers(200, site_limited=True)
    for name in _PV_ONLY_ROWS:
        summary.columns[name][:] = rows[name]
    _apply_site_limits_to_steps(summary.columns, slice(None), *caps)
    reference = _step_by_step(rows, slice(None), caps)
    for name, values in summary.columns.items():
        if name in _ROW:
            assert values.tobytes() == reference[_ROW[name]].tobytes(), name


def test_a_longdouble_site_limit_keeps_the_step_by_step_arithmetic(monkeypatch):
    # A wider limit type sets the scalar version's precision, which the
    # element-wise version cannot repeat, so those runs stay step by step.
    import breos.battery as battery_module
    from tests.test_ac_coupling import _day, _simulate

    def refuse(*args):
        raise AssertionError("element-wise limits ran on a longdouble limit")

    monkeypatch.setattr(battery_module, "_apply_site_limits_to_steps", refuse)
    config = BatteryConfig(nominal_energy_wh=0.0, site_export_limit_w=np.longdouble("800.1"))
    frame = _simulate(config)
    assert (frame["PV_AC_Export"] <= 800.1 + 1e-9).all()
    pv, load, temperature = _day()
    summary = simulate_energy_balance_summary(pv, load, config, freq="h", temperature_series=temperature)
    assert summary.column_sums["PV_AC_Export"] == frame["PV_AC_Export"].sum()


def test_a_summary_run_with_site_limits_equals_the_detailed_run():
    from tests.test_ac_coupling import _day, _simulate

    config = BatteryConfig(nominal_energy_wh=0.0, site_import_limit_w=300.0, site_export_limit_w=800.0)
    frame = _simulate(config)
    pv, load, temperature = _day()
    weight = np.linspace(0.1, 0.3, len(frame))
    summary = simulate_energy_balance_summary(
        pv,
        load,
        config,
        freq="h",
        temperature_series=temperature,
        weights={"baseline": ("Site_Baseline_Grid_Import", weight)},
    )
    assert summary.column_sums["Site_PV_DC_Curtailed"] > 0.0
    assert summary.column_sums["Site_Load_Unserved"] > 0.0
    for name, total in summary.column_sums.items():
        assert total == frame[name].sum(), name
    assert summary.weighted_sums["baseline"] == pytest.approx(
        (frame["Site_Baseline_Grid_Import"] * weight).sum(), rel=1e-12
    )

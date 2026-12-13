"""Site import and export constraints through the App facade."""

import pytest

from breos._run_summary import format_run_summary
from tests.backend_parity import BACKENDS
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


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("coupling", ["dc", "ac"])
def test_site_limit_is_shared_by_pv_stationary_battery_and_vehicle(backend, coupling):
    controls = {**TARGET, "charge_periods": ["mid_peak"]}
    kwargs = {}
    if coupling == "ac":
        controls.pop("grid_charge_efficiency")
        kwargs = {
            "battery_inverter_ac_rating_kw": 2.5,
            "battery_inverter_efficiency": 0.94,
            "costs": {"battery_inverter_cost_per_kw": 120.0},
        }
    cfg = config(
        controls,
        vehicle=V2G,
        execution_backend=backend,
        battery_coupling=coupling,
        projection_years=1,
        export={"prices": {"peak": 0.22}, "site_export_limit_kva": 1.0, "site_import_limit_kva": 2.0},
        **kwargs,
    )
    app = simulate_offline(cfg)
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

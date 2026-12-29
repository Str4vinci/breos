"""What the plot functions return, whether they leave the figure open, and that they read DST CSVs.

Every plot returns its figure, or a dict of figures keyed by file name. With
no output directory it saves nothing and leaves the figure open; with one it
saves the figure, closes it and still returns it. The inputs are small
synthetic frames shaped like the results each plot documents.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from breos import plotting  # noqa: E402
from tests.conftest import _build_synthetic_weather  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _results(year: int = 2023) -> pd.DataFrame:
    """A year of hourly results with the energy, battery and cell-temperature columns."""
    index = pd.date_range(f"{year}-01-01", periods=8760, freq="h", tz="UTC")
    hour = index.hour.to_numpy()
    pv = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * 2000.0
    load = np.full(len(index), 500.0)
    return pd.DataFrame(
        {
            "Datetime": index,
            "PV_Production": pv,
            "Houseload": load,
            "Import_From_Grid": np.clip(load - pv, 0, None),
            "PV_AC_Export": np.clip(pv - load, 0, None),
            "Battery_Energy": 2000.0 + 500.0 * np.sin(hour / 24 * 2 * np.pi),
            "Battery_SOH": np.linspace(100.0, 96.0, len(index)),
            "T_cell": 20.0 + 5.0 * np.sin(hour / 24 * 2 * np.pi),
        }
    )


def _degradation() -> pd.DataFrame:
    days = pd.date_range("2023-01-01", periods=365, freq="D", tz="UTC")
    ramp = np.linspace(0.0, 0.04, len(days))
    return pd.DataFrame(
        {
            "Datetime": days,
            "SOH": 100.0 - 100.0 * ramp,
            "Cumulative_Cycle_Degradation": ramp / 2,
            "Cumulative_Calendar_Degradation": ramp / 2,
            "Cumulative_FEC": np.arange(len(days), dtype=float),
            "Resistance_Growth": ramp,
            "Effective_RTE": 0.95 - ramp,
        }
    )


def _cost_projection(years: int = 10) -> pd.DataFrame:
    """A cost projection that pays back in year 5, with the CO2 columns."""
    year = np.arange(1, years + 1)
    no_system = 1000.0 * year
    with_system = 5000.0 + 0.0 * year
    co2_total = np.full(years, 1700.0)
    co2_self = np.full(years, 800.0)
    frame = pd.DataFrame(
        {
            "Year": year,
            "Cost_No_Sys_Cumulative_NPV": no_system,
            "Cost_System_Cumulative_NPV": with_system,
            "Cost_System_Annual_NPV": np.zeros(years),
            "Savings_Cumulative_NPV": no_system - with_system,
            "CO2_Avoided_Total_kg": co2_total,
            "CO2_Avoided_SelfConsumed_kg": co2_self,
            "CO2_Avoided_Total_Cumulative_kg": np.cumsum(co2_total),
            "CO2_Avoided_SelfConsumed_Cumulative_kg": np.cumsum(co2_self),
        }
    )
    frame.attrs.update(total_investment=5000.0, currency="EUR")
    return frame


def _mc_runs(npv_mean: float = 5300.0) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    runs = pd.DataFrame(
        {
            "run": np.arange(40),
            "npv_savings": rng.normal(npv_mean, 100.0, 40),
            "payback_year": [8.0] * 30 + [np.nan] * 10,
            "payback_year_interpolated": list(np.linspace(6.0, 12.0, 30)) + [np.nan] * 10,
            "lcoe_per_kwh": rng.normal(0.2, 0.01, 40),
            "final_soh_pct": rng.normal(80.0, 1.0, 40),
            "mean_grid_independence_pct": rng.normal(55.0, 2.0, 40),
        }
    )
    runs.attrs["currency"] = "EUR"
    return runs


def _sweep() -> pd.DataFrame:
    rows = [
        {"param_n_modules": n, "param_battery_kwh": kwh, "grid_independence_pct": 40 + n + kwh, "npv_savings": 100 * n}
        for n in (4, 8)
        for kwh in (0.0, 5.0)
    ]
    return pd.DataFrame(rows)


def _orientation() -> pd.DataFrame:
    rows = [
        {"param_tilt": tilt, "param_azimuth": azimuth, "usable_ac_system_production_kwh": 1000 - abs(azimuth - 180)}
        for tilt in (10, 35)
        for azimuth in (90, 180, 270)
    ]
    return pd.DataFrame(rows)


def _pareto() -> pd.DataFrame:
    gi = np.linspace(45.0, 90.0, 6)
    frame = pd.DataFrame(
        {
            "Modules": 10,
            "Battery_kWh": np.linspace(0.0, 20.0, 6),
            "Grid_Independence_%": gi,
            "NPV": 4000.0 - 10.0 * (gi - 45.0) ** 2,
            "Projected_CO2_Avoided_SelfConsumed_kg": 100.0 * gi,
            "Projected_NPV": 4000.0 - 10.0 * (gi - 45.0) ** 2,
        }
    )
    frame.attrs["currency"] = "EUR"
    return frame


def _waterfall() -> dict:
    stages = [
        {"key": "horizontal_reference_dc", "label": "Horizontal reference", "energy_kwh": 1200.0},
        {
            "key": "transposition",
            "label": "Plane-of-array transposition",
            "energy_kwh": 1300.0,
            "delta_kwh": 100.0,
            "delta_pct_of_previous": 8.33,
        },
        {
            "key": "bifacial_rear_gain",
            "label": "Bifacial rear gain",
            "energy_kwh": 1300.0,
            "delta_kwh": 0.0,
            "delta_pct_of_previous": 0.0,
        },
        {
            "key": "temperature",
            "label": "Cell temperature",
            "energy_kwh": 1200.0,
            "delta_kwh": -100.0,
            "delta_pct_of_previous": -7.7,
        },
    ]
    return {"stages": stages}


_HISTORICAL = {2021: _build_synthetic_weather(2021), 2022: _build_synthetic_weather(2022)}

# Each plot, called with the output directory (None or a path) it is given.
PLOTS = {
    "yearly_graphs": lambda d: plotting.yearly_graphs(_results(), d),
    "weekly_graphs": lambda d: plotting.weekly_graphs(_results(), 10, d),
    "plot_monthly_comparison": lambda d: plotting.plot_monthly_comparison(_results(), d),
    "plot_monthly_balance": lambda d: plotting.plot_monthly_balance(_results(), d),
    "plot_load_duration": lambda d: plotting.plot_load_duration(_results(), d),
    "plot_timeseries": lambda d: plotting.plot_timeseries(_results().set_index("Datetime"), ["Houseload"], d),
    "plot_cell_temperature": lambda d: plotting.plot_cell_temperature(_results(), d),
    "plot_battery_soh_timeseries": lambda d: plotting.plot_battery_soh_timeseries(_results(), d),
    "degradation_plots": lambda d: plotting.degradation_plots(_degradation(), d),
    "plot_resistance_and_efficiency": lambda d: plotting.plot_resistance_and_efficiency(_degradation(), d),
    "plot_breakeven": lambda d: plotting.plot_breakeven(_cost_projection(), d),
    "plot_breakeven_comparison": lambda d: plotting.plot_breakeven_comparison([_cost_projection()], ["PV"], d),
    "plot_co2_savings": lambda d: plotting.plot_co2_savings(_cost_projection(), d),
    "plot_montecarlo_simulation": lambda d: plotting.plot_montecarlo_simulation(_mc_runs(), d, verbose=False),
    "plot_montecarlo_npv_distribution": lambda d: plotting.plot_montecarlo_npv_distribution(_mc_runs(), d),
    "plot_montecarlo_grid_independence_distribution": (
        lambda d: plotting.plot_montecarlo_grid_independence_distribution(_mc_runs(), d)
    ),
    "plot_montecarlo_final_soh_distribution": lambda d: plotting.plot_montecarlo_final_soh_distribution(_mc_runs(), d),
    "plot_breakeven_distribution": lambda d: plotting.plot_breakeven_distribution([6.0, 7.5, 9.0], 4, d),
    "plot_breakeven_cdf": lambda d: plotting.plot_breakeven_cdf([6.0, 7.5, 9.0, np.nan], d),
    "plot_breakeven_summary_bar": lambda d: plotting.plot_breakeven_summary_bar(3, 4, d),
    "plot_weather_monthly_comparison": (
        lambda d: plotting.plot_weather_monthly_comparison(_build_synthetic_weather(), _HISTORICAL, d)
    ),
    "plot_weather_annual_ghi_distribution": (
        lambda d: plotting.plot_weather_annual_ghi_distribution(_build_synthetic_weather(), _HISTORICAL, d)
    ),
    "plot_sweep_heatmap": lambda d: plotting.plot_sweep_heatmap(_sweep(), "grid_independence_pct", d),
    "plot_orientation_landscape": (
        lambda d: plotting.plot_orientation_landscape(_orientation(), "usable_ac_system_production_kwh", d)
    ),
    "plot_pareto_front": lambda d: plotting.plot_pareto_front(_pareto(), d, color_by="Battery_kWh"),
    "plot_pv_loss_waterfall": (
        lambda d: plotting.plot_pv_loss_waterfall(_waterfall(), output_path=d and f"{d}/pv_loss_waterfall.png")
    ),
}

# The figures of the plots that draw several, by file name.
MULTI_FIGURE = {
    "degradation_plots": {
        "battery_degradation_soh",
        "battery_degradation_components_per_battery",
        "battery_degradation_fec",
        "battery_resistance_growth",
        "battery_effective_rte",
    },
    "plot_resistance_and_efficiency": {"battery_resistance_growth", "battery_effective_rte"},
    "plot_breakeven": {"breakeven_cumulative", "breakeven_annual"},
    "plot_co2_savings": {"co2_avoided_yearly", "co2_avoided_cumulative"},
    "plot_montecarlo_simulation": {
        "montecarlo_npv_distribution",
        "montecarlo_grid_independence_distribution",
        "montecarlo_final_soh_distribution",
        "montecarlo_lcoe_distribution",
        "breakeven_histogram",
        "breakeven_cdf",
        "breakeven_summary_bar",
    },
}


def _figures(name, returned):
    if name in MULTI_FIGURE:
        assert isinstance(returned, dict)
        assert set(returned) == MULTI_FIGURE[name]
        return list(returned.values())
    return [returned]


def test_every_public_plot_is_covered():
    import inspect

    public = {
        name
        for name, obj in inspect.getmembers(plotting, inspect.isfunction)
        if obj.__module__ == plotting.__name__ and not name.startswith("_")
    }
    assert public - set(PLOTS) == {"set_presentation_mode"}


@pytest.mark.parametrize("name", sorted(PLOTS))
def test_without_a_directory_the_figure_is_returned_open(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    figures = _figures(name, PLOTS[name](None))

    assert figures and all(isinstance(fig, Figure) for fig in figures)
    assert sorted(fig.number for fig in figures) == sorted(plt.get_fignums())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", sorted(PLOTS))
def test_with_a_directory_the_figure_is_saved_closed_and_returned(name, tmp_path):
    figures = _figures(name, PLOTS[name](str(tmp_path)))

    assert figures and all(isinstance(fig, Figure) for fig in figures)
    assert plt.get_fignums() == []
    written = list(tmp_path.rglob("*.png"))
    assert len(written) == len(figures)
    assert all(path.stat().st_size > 0 for path in written)


# A DST-zone run writes its results CSV with two UTC offsets, and pandas 3
# refused to parse them as one column (#216).
DST_PLOTS = {
    "yearly_graphs": lambda r, d: plotting.yearly_graphs(r, d),
    "weekly_graphs": lambda r, d: plotting.weekly_graphs(r, 13, d),
    "plot_cell_temperature": lambda r, d: plotting.plot_cell_temperature(r, d),
    "plot_battery_soh_timeseries": lambda r, d: plotting.plot_battery_soh_timeseries(r, d),
    "plot_monthly_comparison": lambda r, d: plotting.plot_monthly_comparison(r, d),
    "plot_monthly_balance": lambda r, d: plotting.plot_monthly_balance(r, d),
}


@pytest.mark.parametrize("name", sorted(DST_PLOTS))
def test_energy_plots_read_a_dst_crossing_results_csv(name, tmp_path):
    berlin = _results()
    berlin["Datetime"] = berlin["Datetime"].dt.tz_convert("Europe/Berlin")
    berlin.to_csv(tmp_path / "results.csv", index=False)
    results = pd.read_csv(tmp_path / "results.csv")
    assert results["Datetime"].str.endswith("+02:00").any() and results["Datetime"].str.endswith("+01:00").any()

    out = tmp_path / "plots"
    out.mkdir()
    DST_PLOTS[name](results, str(out))

    assert list(out.rglob("*.png"))


def test_waterfall_counts_pv_exported_through_the_vehicle_once():
    """PV that charges a V2G vehicle and is exported later is an end use, not a gain (#563)."""
    ac = {
        "direct_pv_to_load_kwh": 1985.37,
        "export_kwh": 2894.78,
        "usable_system_production_kwh": 8341.99,
        "pv_origin_vehicle_to_load_kwh": 212.82,
        "pv_to_vehicle_kwh": 5326.77,
        "pv_origin_vehicle_export_kwh": 3249.02,
    }
    waterfall = {
        "stages": [
            {"key": "horizontal_reference_dc", "energy_kwh": 11000.0},
            {"key": "transposition", "energy_kwh": 10691.48},
        ],
        "inverter": {"direct_pv_conversion_loss_kwh": 484.56},
        "energy_balance": {"pv_dc": {"curtailed_kwh": 0.0}, "ac_delivery": ac},
    }

    rows = plotting._flow_rows(waterfall, waterfall["stages"])
    after_dc = rows[[label for _, label, _ in rows].index("PV DC output") + 1 :]

    assert all(value <= 1e-9 for kind, _, value in after_dc if kind == "step")
    end_uses = plotting._flow_end_uses(ac)
    assert after_dc[-1][2] == pytest.approx(sum(value for *_, value in end_uses))
    assert ("Grid export via vehicle", "#3a2a9a", 3249.02) in end_uses


@pytest.mark.parametrize("nominal", [False, True], ids=["npv", "nominal"])
def test_the_annual_savings_bars_leave_the_investment_out(nominal):
    projection = _cost_projection(3)
    projection["Cost_System_Cumulative_NPV"] = 5000.0 + np.array([400.0, 850.0, 1300.0])
    projection["Cost_System_Annual_NPV"] = [400.0, 450.0, 450.0]
    if nominal:
        projection = projection.rename(columns=lambda name: name.removesuffix("_NPV"))
    figure = plotting.plot_breakeven(projection)["breakeven_annual"]
    heights = [bar.get_height() for bar in figure.axes[0].patches]
    assert heights == pytest.approx([600.0, 550.0, 550.0])


def test_degradation_plots_draw_cycle_fade_without_calendar_fade():
    frame = _degradation().drop(columns="Cumulative_Calendar_Degradation")
    figure = plotting.degradation_plots(frame)["battery_degradation_components_per_battery"]
    assert [band.get_label() for band in figure.axes[0].collections] == ["Cycle"]

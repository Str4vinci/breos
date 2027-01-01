"""
BREOS - Building Renewable Energy Optimization Software

Python library for PV and battery energy-system simulation and optimization.
Supports both hourly ('h') and 15-minute ('15min') time resolutions.

Modules:
--------
- weather: Weather data fetching and interpolation
- solar: PV production calculations
- load_profiles: Load profile management
- battery: Energy balance and degradation simulation
- economics: Cost analysis and projections
- optimization: System sizing and tilt optimization
- plotting: Visualization utilities
- emissions: CO2 savings calculations

Usage:
------
>>> import breos
>>> app = breos.App({"location": "porto", "n_modules": 10, "annual_consumption_kwh": 4000})
>>> app.simulate()
>>> result = app.result()
"""

import typing as _typing

# The names below are imported on first use: PEP 562 keeps ``import breos`` and
# the command line from loading pandas, pvlib and SciPy before they are needed.
# Type checkers read this block; at run time ``_EXPORTS`` says where a name
# lives, and tests/test_lazy_imports.py keeps the two and ``__all__`` equal.
if _typing.TYPE_CHECKING:
    __version__: str
    from breos.app import App
    from breos.battery import (
        BatteryConfig,
        simulate_energy_balance,
    )
    from breos.community import Community
    from breos.degradation import (
        BATTERY_MODEL_REGISTRY,
        BatteryModelProfile,
        get_battery_model_profile,
        list_battery_models,
    )
    from breos.economics import (
        CostParams,
        calculate_costs,
        calculate_lcoe_from_projection,
        cost_analysis_projection,
        cost_params_from_config,
        find_payback_year,
    )
    from breos.emissions import (
        EmissionsParams,
        calculate_co2_projection,
    )
    from breos.inverter import (
        InverterConversionResult,
        calculate_dc_ac_power,
        dc_power_for_ac_output,
    )
    from breos.io import (
        InputRepairReport,
        load_results,
        repair_series,
    )
    from breos.load_profiles import (
        load_profile,
        scale_to_annual_consumption,
    )
    from breos.montecarlo import (
        MonteCarloResult,
        MonteCarloSettings,
        MonteCarloYearCache,
        PricePath,
        build_year_cache,
        run_montecarlo,
    )
    from breos.montecarlo_statistics import RunComparison, compare_runs, sampling_limits
    from breos.nasa_power import fetch_nasa_power_weather
    from breos.optimization import (
        OptimizationResult,
        ProjectedDesignResult,
        battery_steps,
        evaluate_design_list,
        evaluate_projected_design,
        extend_search_horizon,
        optimize_system_multi_objective,
        pick_designs,
    )
    from breos.prepared_site import prepare_site
    from breos.pv.decomposition import decompose_ghi
    from breos.pv_modules import (
        get_module,
        get_module_info,
        list_modules,
    )
    from breos.solar import (
        PVModuleParams,
        calculate_multi_array_production,
        calculate_pv_production_ac,
        calculate_pv_production_dc,
        calculate_pv_production_dc_tracking,
        dc_to_ac,
        default_azimuth,
        estimate_optimal_tilt,
    )
    from breos.weather import (
        apply_indoor_temperature_model,
        fetch_forecast_archive,
        fetch_satellite_weather,
        fetch_tmy_weather_data,
        fetch_weather_data,
        load_weather,
        read_epw_file,
    )

_EXPORTS = {
    "App": "breos.app",
    "BatteryConfig": "breos.battery",
    "simulate_energy_balance": "breos.battery",
    "Community": "breos.community",
    "BATTERY_MODEL_REGISTRY": "breos.degradation",
    "BatteryModelProfile": "breos.degradation",
    "get_battery_model_profile": "breos.degradation",
    "list_battery_models": "breos.degradation",
    "CostParams": "breos.economics",
    "calculate_costs": "breos.economics",
    "calculate_lcoe_from_projection": "breos.economics",
    "cost_analysis_projection": "breos.economics",
    "cost_params_from_config": "breos.economics",
    "find_payback_year": "breos.economics",
    "EmissionsParams": "breos.emissions",
    "calculate_co2_projection": "breos.emissions",
    "InverterConversionResult": "breos.inverter",
    "calculate_dc_ac_power": "breos.inverter",
    "dc_power_for_ac_output": "breos.inverter",
    "InputRepairReport": "breos.io",
    "load_results": "breos.io",
    "repair_series": "breos.io",
    "load_profile": "breos.load_profiles",
    "scale_to_annual_consumption": "breos.load_profiles",
    "MonteCarloResult": "breos.montecarlo",
    "MonteCarloSettings": "breos.montecarlo",
    "MonteCarloYearCache": "breos.montecarlo",
    "PricePath": "breos.montecarlo",
    "build_year_cache": "breos.montecarlo",
    "run_montecarlo": "breos.montecarlo",
    "RunComparison": "breos.montecarlo_statistics",
    "compare_runs": "breos.montecarlo_statistics",
    "sampling_limits": "breos.montecarlo_statistics",
    "OptimizationResult": "breos.optimization",
    "ProjectedDesignResult": "breos.optimization",
    "battery_steps": "breos.optimization",
    "evaluate_design_list": "breos.optimization",
    "evaluate_projected_design": "breos.optimization",
    "extend_search_horizon": "breos.optimization",
    "optimize_system_multi_objective": "breos.optimization",
    "pick_designs": "breos.optimization",
    "prepare_site": "breos.prepared_site",
    "decompose_ghi": "breos.pv.decomposition",
    "get_module": "breos.pv_modules",
    "get_module_info": "breos.pv_modules",
    "list_modules": "breos.pv_modules",
    "PVModuleParams": "breos.solar",
    "calculate_multi_array_production": "breos.solar",
    "calculate_pv_production_ac": "breos.solar",
    "calculate_pv_production_dc": "breos.solar",
    "calculate_pv_production_dc_tracking": "breos.solar",
    "dc_to_ac": "breos.solar",
    "default_azimuth": "breos.solar",
    "estimate_optimal_tilt": "breos.solar",
    "apply_indoor_temperature_model": "breos.weather",
    "fetch_forecast_archive": "breos.weather",
    "fetch_satellite_weather": "breos.weather",
    "fetch_nasa_power_weather": "breos.nasa_power",
    "fetch_tmy_weather_data": "breos.weather",
    "fetch_weather_data": "breos.weather",
    "load_weather": "breos.weather",
    "read_epw_file": "breos.weather",
}

# The submodules that ``import breos`` alone has always made reachable.
_SUBMODULES = frozenset(
    {
        "app",
        "app_config",
        "app_inputs",
        "app_results",
        "battery",
        "cec_fit",
        "community",
        "config_schema",
        "constants",
        "data",
        "degradation",
        "dispatch_instructions",
        "economics",
        "electrical",
        "emissions",
        "equipment",
        "exceedance",
        "execution",
        "financing",
        "holidays",
        "inverter",
        "io",
        "load_profiles",
        "montecarlo",
        "montecarlo_statistics",
        "nasa_power",
        "optimization",
        "optimization_config",
        "prepared_site",
        "price_file",
        "projection",
        "pv",
        "pv_modules",
        "repair",
        "resources",
        "result_schema",
        "runners",
        "smart_charging",
        "solar",
        "tariff_options",
        "tariffs",
        "utils",
        "vehicle",
        "weather",
    }
)

__all__ = [
    # Public facade
    "App",
    "Community",
    # Version
    "__version__",
    # Configuration and result objects
    "BatteryConfig",
    "CostParams",
    "EmissionsParams",
    "InverterConversionResult",
    "OptimizationResult",
    "PVModuleParams",
    # Weather
    "load_weather",
    "fetch_tmy_weather_data",
    "fetch_nasa_power_weather",
    "decompose_ghi",
    "fetch_weather_data",
    "fetch_forecast_archive",
    "fetch_satellite_weather",
    "read_epw_file",
    # Solar
    "calculate_pv_production_dc",
    "calculate_pv_production_dc_tracking",
    "calculate_multi_array_production",
    "calculate_pv_production_ac",
    "prepare_site",
    "dc_to_ac",
    "estimate_optimal_tilt",
    "default_azimuth",
    # PV module catalogue
    "get_module",
    "get_module_info",
    "list_modules",
    # Load Profiles
    "load_profile",
    "scale_to_annual_consumption",
    # Inverter
    "calculate_dc_ac_power",
    "dc_power_for_ac_output",
    # Battery
    "simulate_energy_balance",
    "apply_indoor_temperature_model",
    "list_battery_models",
    "get_battery_model_profile",
    "BatteryModelProfile",
    "BATTERY_MODEL_REGISTRY",
    # Emissions
    "calculate_co2_projection",
    # Economics
    "calculate_costs",
    "cost_analysis_projection",
    "cost_params_from_config",
    "find_payback_year",
    "calculate_lcoe_from_projection",
    # Optimization
    "battery_steps",
    "evaluate_design_list",
    "extend_search_horizon",
    "optimize_system_multi_objective",
    "pick_designs",
    "evaluate_projected_design",
    "ProjectedDesignResult",
    # Monte Carlo
    "run_montecarlo",
    "build_year_cache",
    "MonteCarloSettings",
    "MonteCarloResult",
    "MonteCarloYearCache",
    "PricePath",
    "sampling_limits",
    "compare_runs",
    "RunComparison",
    # I/O
    "load_results",
    # Input repair
    "repair_series",
    "InputRepairReport",
]


def _import(module: str) -> _typing.Any:
    """Import ``module`` with the cyclic garbage collector paused.

    Loading pandas, pvlib and SciPy creates a few hundred thousand objects that
    all stay, and the collector would walk them again and again: about a
    quarter of the import time.
    """
    import gc
    from importlib import import_module

    enabled = gc.isenabled()
    gc.disable()
    try:
        return import_module(module)
    finally:
        if enabled:
            gc.enable()


def __getattr__(name: str) -> _typing.Any:
    value: _typing.Any
    if name in _EXPORTS:
        value = getattr(_import(_EXPORTS[name]), name)
    elif name in _SUBMODULES:
        value = _import(f"breos.{name}")
    elif name == "__version__":
        # From the installed package metadata, so it always matches the version
        # declared in pyproject.toml. The CLI and result provenance read the
        # same helper, and docs/conf.py the same metadata.
        from breos._version import package_version

        value = package_version()
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS, *_SUBMODULES, "__version__"})

"""Monte Carlo simulation over weather and demand uncertainty.

Each Monte Carlo *run* is a full multi-year projection, like the deterministic
:class:`breos.App`. The difference is that for every projection year the inputs
are resampled:

* an annual weather realization is drawn (with replacement) from a multi-year
  weather file, and
* the demand is scaled by a random multiplier from the configured normal or
  bounded-uniform distribution.

Battery state-of-health carries across years exactly as in the deterministic
pipeline, so degradation compounds over each trajectory. Aggregating many runs
gives the spread of NPV savings, payback year, grid independence, and
end-of-life state-of-health.

BREOS does not bundle weather data: point ``weather_file`` at your own
multi-year historical CSV (see ``configs/examples/montecarlo.toml``).
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import signal
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Mapping, Sequence, cast

import numpy as np
import pandas as pd
from pvlib.location import Location

from breos._projection_money import ProjectedMoney, money_from_frames
from breos._restart_file import RestartFile, pack_record, unpack_record
from breos.app import App
from breos.app_config import ResolvedAppConfig, resolve_app_config, support_and_loan
from breos.app_inputs import (
    INPUT_INDEPENDENT_KEYS,
    InverterSteps,
    build_inverter_ac_derate,
    build_inverter_curve_row,
    build_pv_production_breakdown,
    config_cache_key,
    load_consumption_profile,
    require_hourly_weather_on_local_hours,
    resample_hourly_weather,
    warn_if_weather_far_away,
    weather_input_frequency,
)
from breos.app_results import _infinity_as_text
from breos.battery import (
    LEDGER_SCHEMA_VERSION,
    AlignedSimulationInputs,
    align_simulation_inputs,
    simulate_energy_balance_summary,
)
from breos.degradation.results import used_battery_provenance
from breos.dispatch_instructions import DispatchInstructions
from breos.economics import CostFactors, PriceFactors, projection_rates_record, resolve_escalation_rates
from breos.exceedance import yield_exceedance
from breos.execution import (
    aggregate_jit_cache_states,
    backend_provenance,
    config_has_battery,
    limit_worker_threads,
    observed_jit_cache_state,
    require_backend,
    reset_jit_cache_observation,
    resolve_execution_backend,
    validate_requested_backend,
)
from breos.financing import FinancedProjection, Loan, Support, own_money_on_day_one, owner_money, owner_payments
from breos.load_profiles import LOAD_PROFILE_METADATA_KEY
from breos.projection import (
    ProjectionYear,
    PvOnlyYears,
    RestartRecord,
    build_costs_dict,
    build_pv_only_battery_config,
    first_end_of_life_metrics,
    replacement_pack,
    run_projection,
    site_demand_kwh,
    starting_pack,
    tariff_records,
    value_projection,
    value_year_rows_only,
)
from breos.pv._solver import SolverDiagnostics
from breos.pv.decomposition import decompose_ghi
from breos.pv.model_options import (
    DEFAULT_SOLAR_POSITION,
    resolve_solar_position_method,
    solar_position_record,
    solar_position_warning_scope,
    warn_solar_position_fallback,
)
from breos.result_schema import RESULT_SCHEMA_VERSION
from breos.smart_charging import PLANNER_MODES, resolve_instructions, smart_charging_provenance
from breos.tariffs import ReferenceTariffSpec, ResolvedTariff, TariffSpec, refuse_price_file
from breos.utils import find_irradiance_column, irradiance_component, package_version
from breos.vehicle import VehicleConfig, VehicleSchedule, resolve_vehicle_schedule
from breos.vehicle.households import (
    VehicleHouseholds,
    household_configs,
    run_vehicle_baseline,
    value_vehicle_households,
    vehicle_provenance,
)
from breos.weather import (
    _file_sha256,
    _weather_metadata_sidecar_path,
    _weather_years,
    build_battery_temperature_series,
    fill_leap_day,
    location_indoor_model,
    resample_to_15min,
    weather_metadata,
)

# The settings that None or 0 turns off, with their draws.
_OPTIONAL_UNCERTAINTIES = (
    "import_price_uncertainty",
    "export_price_uncertainty",
    "load_level_uncertainty",
    "import_price_growth_uncertainty",
    "investment_uncertainty",
    "om_uncertainty",
)
# Standard deviations from the middle to the 10 % and 90 % points of a normal distribution.
_P90_SIGMAS = NormalDist().inv_cdf(0.9)
PATH_PRICES = ("import", "export")
# A larger setting is most likely meant in percent.
MAX_PRICE_GROWTH_UNCERTAINTY = 0.1
# Keeps the price above 0 in every year.
_LOWEST_PRICE_GROWTH = -0.5
# Per-run columns summarized across runs, under the same names.
_SUMMARY_METRICS = (
    "npv_savings",
    "terminal_health_credit",
    "terminal_health_credit_npv",
    "npv_savings_terminal_adjusted",
    "payback_year",
    "payback_year_interpolated",
    "lcoe_per_kwh",
    "final_soh_pct",
    "mean_grid_independence_pct",
    "lifetime_grid_independence_pct",
    "total_replacements",
    "irr",
    "financed_npv",
    "financed_payback_year",
    "financed_irr",
    "lowest_cash_balance",
)
# A run without a payback year did not pay back within the horizon.
_PAYBACK_METRICS = ("payback_year", "payback_year_interpolated", "financed_payback_year")
# A run in which no yearly return fits has none, so these too keep their counts when no run has one.
_RETURN_METRICS = ("irr", "financed_irr")
_VEHICLE_COMPARISON_METRICS = (
    "npv_savings_household_adjusted",
    "household_adjusted_comparable",
    "vehicle_benefit_npv",
    "vehicle_benefit_comparable",
)


@dataclass(frozen=True)
class PricePath:
    """A projection of the import or the export price that a study follows.

    ``central``, ``low`` and ``high`` are multiples of the configured price,
    without inflation, at the ends of the project ``years`` listed. Year 1 has
    the configured price, the years between are interpolated, and the last
    multiple stays. ``low`` and ``high``, given together or not at all, are
    the 10 % and the 90 % point of the runs in each of these years. Without
    them every run follows ``central``. ``source`` is kept in the provenance.
    """

    price: str
    years: Sequence[int]
    central: Sequence[float]
    low: Sequence[float] | None = None
    high: Sequence[float] | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        for name in ("years", "central", "low", "high"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, tuple(getattr(self, name)))
        where = f"montecarlo.price_path for {self.price!r}"
        if self.price not in PATH_PRICES:
            raise ValueError(f"montecarlo.price_path: price must be 'import' or 'export', got {self.price!r}")
        if (self.low is None) != (self.high is None):
            raise ValueError(f"{where}: give low and high together, or neither")
        if not self.years or any(int(year) != year or year < 2 for year in self.years):
            raise ValueError(f"{where}: years must be whole project years from 2; year 1 has the configured price")
        if any(later <= earlier for earlier, later in pairwise(self.years)):
            raise ValueError(f"{where}: years must rise")
        bands = [band for band in (self.low, self.central, self.high) if band is not None]
        if any(len(band) != len(self.years) for band in bands):
            raise ValueError(f"{where}: central, low and high need one number for each of the {len(self.years)} years")
        for point in zip(*bands, strict=True):
            if not all(math.isfinite(value) and value >= 0.0 for value in point) or sorted(point) != list(point):
                raise ValueError(f"{where}: needs finite numbers with 0 <= low <= central <= high, got {point}")
            if self.price == "import" and not min(point) > 0.0:
                raise ValueError(f"{where}: an import price must stay above 0")
        # A restart file compares them as text, where 1 and 1.0 differ.
        object.__setattr__(self, "years", tuple(int(year) for year in self.years))
        for name in ("central", "low", "high"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, tuple(float(value) for value in getattr(self, name)))

    @property
    def has_range(self) -> bool:
        return self.low is not None

    def ratios(self, place: float, years: int) -> np.ndarray:
        """The multiple of the configured price in project years 1 to ``years``, without inflation.

        ``place`` is where the run stands in the range, in standard
        deviations: 0 is ``central``, and ±1.28 are ``high`` and ``low``.
        """

        def every_year(band: Sequence[float]) -> np.ndarray:
            return np.interp(np.arange(1, years + 1), (1, *self.years), (1.0, *band))

        central = every_year(self.central)
        edge = self.low if place < 0.0 else self.high
        if edge is None or place == 0.0:
            return central
        share = abs(place) / _P90_SIGMAS
        if self.price == "import":
            return central * (every_year(edge) / central) ** share
        return np.maximum(central + share * (every_year(edge) - central), 0.0)


@dataclass(frozen=True)
class MonteCarloSettings:
    """Knobs controlling a Monte Carlo study."""

    weather_file: str
    n_runs: int = 100
    years_per_run: int | None = None  # None -> use config projection_years
    load_uncertainty: float = 0.10
    load_distribution: str = "normal"
    target_year: int = 2025
    weather_start_year: int | None = None
    weather_end_year: int | None = None
    seed: int | None = None
    min_load_scale: float = 0.0
    max_load_scale: float | None = None
    collect_yearly: bool = False
    n_procs: int = 1
    # "python" is the reference implementation. "numba" selects the optional
    # compiled within-day dispatch kernel and requires breos[fast]; it is
    # checked before any trajectory starts. "auto" runs "numba" when Numba is
    # installed and "python" otherwise. None inherits the App config's
    # top-level ``execution_backend``, which itself defaults to "auto"; see
    # :func:`run_montecarlo`.
    execution_backend: str | None = None
    # One-sigma uncertainty of the PV model's annual yield, in percent: the
    # irradiance data, transposition, PV model and loss assumptions together.
    # Stated by the caller; None leaves it out. Each trajectory then draws one
    # persistent yield factor, and the yield exceedance values include it.
    model_uncertainty_pct: float | None = None
    # Standard deviation of the yearly change of the logarithm of the import
    # and the export price, stated by the caller; None or 0 leaves it out. Each
    # trajectory then has a price path of its own, a random walk whose mean is
    # the configured escalation.
    import_price_uncertainty: float | None = None
    export_price_uncertainty: float | None = None
    # Correlation of the two changes in one year, from -1 to 1; needed with both.
    price_correlation: float | None = None
    # Standard deviation of one factor on the household's use that a
    # trajectory draws once and keeps, unlike ``load_uncertainty``, which each
    # year draws again. None or 0 leaves it out.
    load_level_uncertainty: float | None = None
    # Standard deviation of a difference in the yearly growth of the import
    # price that a trajectory draws once and keeps: 0.01 is one point a year.
    # None or 0 leaves it out. Not with ``import_price_uncertainty``.
    import_price_growth_uncertainty: float | None = None
    # Standard deviations of the logarithm of one factor on the investment of
    # day one, and of one on the yearly operation cost. Each has the mean 1,
    # is drawn once for a trajectory and kept. None or 0 leaves it out.
    investment_uncertainty: float | None = None
    om_uncertainty: float | None = None
    # Projections of the import and the export price, one of each at most, as
    # PricePath objects or tables with its fields.
    price_path: Sequence[PricePath] = ()

    @property
    def draws_for_a_run(self) -> bool:
        """Whether a trajectory draws something of its own that it keeps, apart from the PV model factor."""
        return any(getattr(self, name) for name in _OPTIONAL_UNCERTAINTIES) or any(
            path.has_range for path in self.price_path
        )

    @property
    def uncertain_prices(self) -> bool:
        """Whether each trajectory has prices of its own."""
        return bool(
            self.import_price_uncertainty
            or self.export_price_uncertainty
            or self.import_price_growth_uncertainty
            or self.price_path
        )

    def __post_init__(self) -> None:
        # Checked when the settings are made, so build_year_cache refuses
        # what run_montecarlo refuses.
        if self.n_runs < 1:
            raise ValueError("n_runs must be at least 1")
        if self.years_per_run is not None and self.years_per_run < 1:
            raise ValueError("years_per_run must be at least 1")
        if not (math.isfinite(self.load_uncertainty) and self.load_uncertainty >= 0.0):
            raise ValueError("load_uncertainty must be a finite, non-negative number")
        if self.model_uncertainty_pct is not None and not (
            math.isfinite(self.model_uncertainty_pct) and self.model_uncertainty_pct >= 0.0
        ):
            raise ValueError("model_uncertainty_pct must be a finite, non-negative number or None")
        for name in _OPTIONAL_UNCERTAINTIES:
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be a finite, non-negative number or None")
        for name in ("investment_uncertainty", "om_uncertainty"):
            if (getattr(self, name) or 0.0) > 1.0:
                raise ValueError(f"{name} is a fraction, at most 1; 0.1 is 10 %")
        paths = tuple(PricePath(**path) if isinstance(path, Mapping) else path for path in self.price_path)
        object.__setattr__(self, "price_path", paths)
        if len({path.price for path in paths}) < len(paths):
            raise ValueError("montecarlo.price_path: give one path for 'import' and one for 'export' at most")
        for price, names in (
            ("import", ("import_price_uncertainty", "import_price_growth_uncertainty")),
            ("export", ("export_price_uncertainty",)),
        ):
            for name in names:
                if getattr(self, name) and any(path.price == price for path in paths):
                    raise ValueError(
                        f"{name} and a price_path for {price!r} both say how the price can move; set one. "
                        "A path has its range in low and high"
                    )
        if self.price_correlation is not None and not -1.0 <= self.price_correlation <= 1.0:
            raise ValueError("price_correlation must be from -1 to 1")
        two_ranges = sum(path.has_range for path in paths) == 2
        if (bool(self.import_price_uncertainty and self.export_price_uncertainty) or two_ranges) != (
            self.price_correlation is not None
        ):
            raise ValueError(
                "price_correlation, from -1 to 1, is needed with both import_price_uncertainty and "
                "export_price_uncertainty, or with low and high in both price paths, and only then"
            )
        if self.import_price_growth_uncertainty and self.import_price_uncertainty:
            raise ValueError(
                "import_price_growth_uncertainty and import_price_uncertainty both widen the import price; set one"
            )
        if (self.import_price_growth_uncertainty or 0.0) > MAX_PRICE_GROWTH_UNCERTAINTY:
            raise ValueError(
                f"import_price_growth_uncertainty is a fraction a year, at most {MAX_PRICE_GROWTH_UNCERTAINTY:g}; "
                "0.01 is one point a year"
            )
        # The load scale multiplies demand, so a negative bound would make demand negative.
        if not (math.isfinite(self.min_load_scale) and self.min_load_scale >= 0.0):
            raise ValueError(f"min_load_scale must be a finite, non-negative number, got {self.min_load_scale}")
        # None is the way to leave demand unbounded above. An infinite bound would
        # say the same thing, but it cannot be written to strict JSON provenance.
        if self.max_load_scale is not None and not math.isfinite(self.max_load_scale):
            raise ValueError(
                "max_load_scale must be a finite number, or None to leave the load scale unbounded, "
                f"got {self.max_load_scale}"
            )
        if self.max_load_scale is not None and not self.max_load_scale >= self.min_load_scale:
            raise ValueError(
                f"max_load_scale must be at least min_load_scale ({self.min_load_scale}), got {self.max_load_scale}"
            )
        if self.load_distribution not in {"normal", "uniform"}:
            raise ValueError("load_distribution must be 'normal' or 'uniform'")
        if self.n_procs < 1:
            raise ValueError("n_procs must be at least 1")
        if self.execution_backend is not None:
            validate_requested_backend(self.execution_backend)
        if (
            self.weather_start_year is not None
            and self.weather_end_year is not None
            and self.weather_start_year > self.weather_end_year
        ):
            raise ValueError("weather_start_year must not be later than weather_end_year")


def _solver_summary(by_weather_year: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Recovery counts for prepared source years, counted once per weather year."""
    years = deepcopy(by_weather_year or {})
    stages: dict[str, int] = {}
    for record in years.values():
        for stage, count in record["by_stage"].items():
            stages[stage] = stages.get(stage, 0) + count
    return {
        "by_weather_year": years,
        "total": {
            "recovered_steps": sum(record["recovered_steps"] for record in years.values()),
            "by_stage": dict(sorted(stages.items())),
        },
    }


@dataclass
class MonteCarloResult:
    """Outcome of a Monte Carlo study.

    ``solver`` reports recoveries by source weather year and their total,
    counted once per prepared year rather than per trajectory draw.
    """

    runs: pd.DataFrame  # one row per run
    summary: dict[str, dict[str, float]]  # metric -> descriptive statistics and quantiles
    settings: MonteCarloSettings
    available_years: list[int] = field(default_factory=list)
    yearly: pd.DataFrame | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    # P50/P75/P90/P99 annual yield over the weather years, for one year and
    # the study horizon (breos.exceedance). None with fewer than two years or zero mean yield.
    yield_exceedance: dict[str, Any] | None = None
    # Recoveries in the parent's prepared inputs, by source weather year and
    # summed over those years; not multiplied by trajectory sampling.
    solver: dict[str, Any] = field(default_factory=_solver_summary)


def _sample_pv_model_factor(settings: MonteCarloSettings, run_idx: int) -> float:
    """One trajectory's PV yield factor from the model uncertainty; 1 without one.

    Drawn from the run's own child stream, ``SeedSequence(seed).spawn(n_runs)[run_idx].spawn(1)[0]``,
    so stating an uncertainty leaves every weather year and load scale draw as it was.
    """
    sigma = settings.model_uncertainty_pct
    if not sigma:
        return 1.0
    rng = np.random.default_rng(np.random.SeedSequence(settings.seed, spawn_key=(run_idx, 0)))
    return max(0.0, 1.0 + float(rng.normal(0.0, sigma / 100.0)))


def _run_entropy(settings: MonteCarloSettings) -> int:
    """What a trajectory's own prices and load level are drawn from: the seed, or fresh entropy without one."""
    return cast(int, np.random.SeedSequence(settings.seed).entropy)


def _sample_price_factors(settings: MonteCarloSettings, run_idx: int, entropy: int, years: int) -> PriceFactors:
    """One trajectory's factors on the escalated import and export price of each year.

    The logarithm of each is a random walk from 0 in year 1, with a drift that
    keeps the mean of the factor at 1. The draws come from the run's own
    stream, ``SeedSequence(entropy, spawn_key=(run_idx, 1))``, two for each
    year in order, so a longer horizon keeps its first years.
    """
    rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(run_idx, 1)))
    imports, own = rng.standard_normal((years - 1, 2)).T
    correlation = settings.price_correlation or 0.0
    exports = correlation * imports + math.sqrt(1.0 - correlation**2) * own

    def factors(shocks: np.ndarray, sigma: float | None) -> np.ndarray:
        sigma = sigma or 0.0
        return np.exp(np.concatenate(([0.0], np.cumsum(sigma * shocks - sigma**2 / 2.0))))

    return PriceFactors(
        factors(imports, settings.import_price_uncertainty), factors(exports, settings.export_price_uncertainty)
    )


def _sample_import_price_growth(settings: MonteCarloSettings, run_idx: int, entropy: int, growth: float) -> float:
    """One trajectory's yearly growth of the import price: the configured ``growth`` plus one normal draw."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(run_idx, 4)))
    drawn = growth + float(rng.normal(0.0, settings.import_price_growth_uncertainty or 0.0))
    return max(drawn, _LOWEST_PRICE_GROWTH)


def _follow_price_paths(
    factors: PriceFactors, settings: MonteCarloSettings, run_idx: int, entropy: int | None, cfg: Mapping[str, Any]
) -> PriceFactors:
    """``factors`` with those of the prices that follow a projection.

    A run draws one place in the range of each and keeps it, from its own
    stream, ``SeedSequence(entropy, spawn_key=(run_idx, 5))``.
    """
    places = {"import": 0.0, "export": 0.0}
    if entropy is not None:
        rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(run_idx, 5)))
        first, own = rng.standard_normal(2)
        correlation = settings.price_correlation or 0.0
        places = {"import": first, "export": correlation * first + math.sqrt(1.0 - correlation**2) * own}
    years = len(factors.imports)
    for path in settings.price_path:
        ratios = path.ratios(float(places[path.price]), years)
        if path.price == "import":
            # The valuation raises the import price by inflation.
            factors = factors._replace(imports=ratios)
        else:
            factors = factors._replace(exports=ratios * (1.0 + cfg["inflation_rate"]) ** np.arange(years, dtype=float))
    return factors


def _sample_cost_factors(settings: MonteCarloSettings, run_idx: int, entropy: int) -> CostFactors:
    """One trajectory's lasting factors on the investment and the operation cost, each with the mean 1."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(run_idx, 3)))
    investment, operation = (
        math.exp(sigma * draw - sigma**2 / 2.0)
        for sigma, draw in zip(
            (settings.investment_uncertainty or 0.0, settings.om_uncertainty or 0.0),
            rng.standard_normal(2),
            strict=True,
        )
    )
    return CostFactors(investment, operation)


def _sample_load_level(settings: MonteCarloSettings, run_idx: int, entropy: int) -> float:
    """One trajectory's lasting factor on the household's use, not below 0."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(run_idx, 2)))
    return max(0.0, float(rng.normal(1.0, settings.load_level_uncertainty or 0.0)))


def _sample_load_scale(
    rng: np.random.Generator,
    load_uncertainty: float,
    min_scale: float,
    max_scale: float | None,
    distribution: str = "normal",
    level: float = 1.0,
) -> float:
    """Draw a year's demand multiplier, apply the run's ``level`` and enforce the configured physical bounds."""
    if distribution == "normal":
        scale = float(rng.normal(1.0, load_uncertainty))
    else:
        scale = float(rng.uniform(1.0 - load_uncertainty, 1.0 + load_uncertainty))
    scale = max(float(min_scale), scale * level)
    if max_scale is not None:
        scale = min(float(max_scale), scale)
    return scale


def _index_weather(df: pd.DataFrame) -> pd.DataFrame:
    """A weather year, indexed on the file's clock, in UTC as the deterministic pipeline has it.

    The years are read without 29 February, so a leap target year gets a copy
    of 28 February, as an App run of that year does. The day is filled on the
    file's own clock, where it was dropped: in UTC, a file written at +01:00
    would still have an hour dated 29 February, and the fill would be skipped.
    """
    w = fill_leap_day(df)
    return w.tz_localize("UTC") if cast(pd.DatetimeIndex, w.index).tz is None else w.tz_convert("UTC")


def _load_weather_years(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    settings: MonteCarloSettings,
    *,
    runtime_weather: dict[str, Any] | None = None,
) -> dict[int, pd.DataFrame]:
    """Read the weather file into per-year frames at the study resolution."""
    freq = cfg["resolution"]
    weather_by_year = _weather_years(settings.weather_file, target_year=settings.target_year)
    complete = sorted(weather_by_year)
    if settings.weather_start_year is not None:
        weather_by_year = {
            year: frame for year, frame in weather_by_year.items() if year >= settings.weather_start_year
        }
    if settings.weather_end_year is not None:
        weather_by_year = {year: frame for year, frame in weather_by_year.items() if year <= settings.weather_end_year}
    if complete and not weather_by_year:
        raise ValueError(
            f"No complete year of {settings.weather_file} lies between weather_start_year = "
            f"{settings.weather_start_year} and weather_end_year = {settings.weather_end_year}; "
            f"it has {', '.join(map(str, complete))}"
        )
    if not weather_by_year:
        raise ValueError(
            f"No complete years found in weather file: {settings.weather_file}. "
            "Provide a multi-year historical CSV with a 'date' column."
        )

    warn_if_weather_far_away(next(iter(weather_by_year.values())), resolved.lat, resolved.lon)

    indexed_by_year: dict[int, pd.DataFrame] = {}
    for year, df in weather_by_year.items():
        weather = _index_weather(df)
        # Simulate on the columns each irradiance component is read from; a
        # blank spare alias, such as `shortwave_radiation` beside `ghi`, would
        # stop the resampler although the year was kept for its readings.
        used = {find_irradiance_column(weather.columns, c) for c in ("ghi", "dni", "dhi")}
        weather = weather.drop(
            columns=[c for c in weather.columns if irradiance_component(c) is not None and c not in used]
        )
        require_hourly_weather_on_local_hours(weather, freq, resolved.timezone)
        if cfg.get("irradiance_decomposition") is not None:
            # On the restamped year at its own resolution, as App does: the
            # resampler and the PV model both need the split.
            weather = decompose_ghi(
                weather,
                Location(resolved.lat, resolved.lon, tz=resolved.timezone),
                cfg["irradiance_decomposition"],
                solar_position=cfg.get("solar_position", DEFAULT_SOLAR_POSITION),
            )
        input_frequency = weather_input_frequency(weather)
        weather = resample_hourly_weather(
            weather,
            freq,
            latitude=resolved.lat,
            longitude=resolved.lon,
            resample=resample_to_15min,
            irradiance_resampling=cfg.get("irradiance_resampling", "auto"),
        )
        if runtime_weather is not None and not runtime_weather:
            # The same resolution the PV model applies, so a spelling such as
            # "Mid-Interval" is recorded with the offset it actually gets, and
            # "auto" with the method it resolves to on this weather.
            solar_position = solar_position_record(cfg.get("solar_position", DEFAULT_SOLAR_POSITION), weather, freq)
            runtime_weather.update(
                {
                    "representative_source_year": int(year),
                    "input_resolution": input_frequency,
                    "output_resolution": str(freq),
                    "solar_position_requested": solar_position["requested"],
                    "solar_position_method": solar_position["resolved"],
                    "solar_position_offset_minutes": solar_position["offset_minutes"],
                    "metadata": weather_metadata(weather),
                }
            )
        indexed_by_year[year] = weather
    return indexed_by_year


_PvYears = tuple[dict[int, pd.Series], dict[int, pd.Series], dict[int, InverterSteps]]


# Every weather year computes the sun position, and an "auto" fallback warns
# once for the study, not once per year.
@solar_position_warning_scope()
def _build_pv_years(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    weather_by_year: dict[int, pd.DataFrame],
    *,
    solver_by_year: dict[int, dict[str, Any]] | None = None,
) -> _PvYears:
    """Build each year's first-year DC production, battery temperature and inverter series.

    The production is undegraded by the projection years; an array with
    ``age_years`` starts at its initial age.

    All read the weather frames without writing to them, which is what lets
    a :class:`MonteCarloYearCache` build them again from the frames it holds.
    The inverter series are its temperature derating and its efficiency
    curve's row at each step's operating voltage, each None when not modelled.
    ``solver_by_year`` retains the recovery record from each prepared year.
    """
    dc_by_year: dict[int, pd.Series] = {}
    temp_by_year: dict[int, pd.Series] = {}
    inverter_by_year: dict[int, InverterSteps] = {}
    for year, weather in weather_by_year.items():
        breakdown = build_pv_production_breakdown(cfg, resolved, weather)
        if solver_by_year is not None:
            solver_by_year[year] = deepcopy(breakdown.solver_diagnostics or SolverDiagnostics().result())
        dc_by_year[year] = breakdown.dc_after_losses
        temp_by_year[year] = build_battery_temperature_series(
            cfg["battery_temperature"],
            index=cast(pd.DatetimeIndex, dc_by_year[year].index),
            weather_df=weather,
            indoor_model=location_indoor_model(cfg["battery_location"], cfg["battery_indoor_model"]),
        )
        inverter_by_year[year] = InverterSteps(
            build_inverter_ac_derate(resolved, weather, cast(pd.DatetimeIndex, dc_by_year[year].index)),
            build_inverter_curve_row(resolved, breakdown),
        )
    return dc_by_year, temp_by_year, inverter_by_year


# Config keys the PV layer of the year cache never reads, directly or through
# the ResolvedAppConfig fields it reads. They are the input-independent keys
# of the App sweep, plus the demand keys and the runner's own section: a
# Monte Carlo study loads its demand apart from the year cache, and reads its
# weather from MonteCarloSettings, not the config. Each is pinned by a test
# that changes it and compares the year cache. A key not listed here is part
# of the cache key, so a new key costs a rebuild, never a wrong reuse.
YEAR_CACHE_INDEPENDENT_KEYS: frozenset[str] = INPUT_INDEPENDENT_KEYS | frozenset(
    {
        # Demand.
        "annual_consumption_kwh",
        "load_profile",
        "load_profile_file",
        "load_profile_column",
        "load_profile_unit",
        "rlp_directory",
        "start_date",
        # The [montecarlo] section, read by the CLI into MonteCarloSettings.
        "montecarlo",
    }
)


def _weather_cache_key(
    cfg: dict[str, Any], resolved: ResolvedAppConfig, settings: MonteCarloSettings
) -> dict[str, Any]:
    """Everything the weather layer of the year cache reads.

    The path is kept as given, made absolute but not resolved through links,
    because that is the path the study's provenance records. The metadata
    sidecar carries the file's timestamp and radiation timing, which move
    the sun, so it is part of the weather too.
    """
    path = os.path.abspath(os.fspath(settings.weather_file))
    sidecar = _weather_metadata_sidecar_path(path)
    return {
        "weather_file": path,
        "weather_file_sha256": _file_sha256(path),
        "weather_metadata_sidecar_sha256": _file_sha256(sidecar) if sidecar.is_file() else None,
        "target_year": settings.target_year,
        "weather_start_year": settings.weather_start_year,
        "weather_end_year": settings.weather_end_year,
        "resolution": cfg["resolution"],
        "latitude": resolved.lat,
        "longitude": resolved.lon,
        # The hourly weather is checked against local hours in this zone.
        "timezone": resolved.timezone,
        "irradiance_resampling": cfg.get("irradiance_resampling", "auto"),
        "irradiance_decomposition": cfg.get("irradiance_decomposition"),
        "solar_position": resolve_solar_position_method(cfg.get("solar_position", DEFAULT_SOLAR_POSITION)),
    }


def _pv_cache_key(cfg: dict[str, Any]) -> str | None:
    """The resolved config without :data:`YEAR_CACHE_INDEPENDENT_KEYS`, as canonical JSON.

    A ``battery_temperature`` CSV is keyed on its contents as well as its
    path, so a file rewritten in place is read again. None when a value is
    not plain JSON data, which the key could not represent faithfully; the
    PV layer is then built afresh for every run.
    """
    key = config_cache_key(cfg, YEAR_CACHE_INDEPENDENT_KEYS)
    temperature = cfg.get("battery_temperature")
    if key is None or not isinstance(temperature, (str, os.PathLike)) or str(temperature).lower() == "weather":
        return key
    return json.dumps([key, _file_sha256(temperature)])


def _with_study_backend(cfg: dict[str, Any], settings: MonteCarloSettings) -> dict[str, Any]:
    """``cfg`` with the study's own backend, which also picks the solver of strings with module shading."""
    if settings.execution_backend is None:
        return cfg
    return {**cfg, "execution_backend": resolve_execution_backend(settings.execution_backend)}


class MonteCarloYearCache:
    """The per-year weather and PV inputs of a Monte Carlo study, for reuse.

    Build one with :func:`build_year_cache` and pass it to
    :func:`run_montecarlo` as ``year_cache`` to run many designs over one
    weather file without preparing the weather again for each.

    It holds two layers. The weather layer is each weather year read,
    restamped and resampled to the study resolution. It is keyed on the
    weather file's absolute path, its SHA-256 and that of its metadata
    sidecar, the year window and target year, the resolution, the
    coordinates, ``irradiance_resampling``, ``irradiance_decomposition``
    and the solar-position method, and a study whose weather key differs is
    refused. The PV layer is each year's DC production and battery
    temperature. It is keyed on the resolved config without
    :data:`YEAR_CACHE_INDEPENDENT_KEYS`, such as the battery sizing and
    dispatch, inverter, cost and demand settings, and on
    the contents of a ``battery_temperature`` CSV. A study with another PV
    key, such as another module count or battery temperature, builds the PV
    layer again from the cached weather and keeps it in place of the old
    one, so run the designs grouped by PV configuration to reuse each PV
    layer fully.

    The weather file is read once, when the cache is built: a warning it
    raises then does not repeat for each study. A study may replace the PV
    layer, so the cache is not safe to share between threads running
    studies at once.
    """

    def __init__(
        self,
        weather_key: dict[str, Any],
        weather_by_year: dict[int, pd.DataFrame],
        runtime_weather: dict[str, Any],
        pv_key: str | None,
        dc_by_year: dict[int, pd.Series],
        temp_by_year: dict[int, pd.Series],
        inverter_by_year: dict[int, InverterSteps],
        solver_by_year: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self._weather_key = weather_key
        self._weather_by_year = weather_by_year
        self._runtime_weather = runtime_weather
        self._pv_key = pv_key
        self._dc_by_year = dc_by_year
        self._temp_by_year = temp_by_year
        self._inverter_by_year = inverter_by_year
        self._solver_by_year = (
            deepcopy(solver_by_year)
            if solver_by_year is not None
            else {year: SolverDiagnostics().result() for year in dc_by_year}
        )

    @property
    def pv_key(self) -> str | None:
        """The PV configuration of the PV layer it holds, or None if it cannot be reused."""
        return self._pv_key

    @property
    def available_years(self) -> list[int]:
        """The weather years a study samples from."""
        return sorted(int(year) for year in self._weather_by_year)

    def __repr__(self) -> str:
        return f"MonteCarloYearCache(weather_file={self._weather_key['weather_file']!r}, years={self.available_years})"

    def _years_for(
        self,
        cfg: dict[str, Any],
        resolved: ResolvedAppConfig,
        settings: MonteCarloSettings,
        *,
        solver_by_year: dict[int, dict[str, Any]] | None = None,
    ) -> tuple[dict[int, pd.Series], dict[int, pd.Series], dict[int, InverterSteps], dict[str, Any]]:
        """The DC, temperature and inverter series and weather record for one study."""
        weather_key = _weather_cache_key(cfg, resolved, settings)
        if weather_key != self._weather_key:
            differing = ", ".join(name for name in weather_key if weather_key[name] != self._weather_key.get(name))
            raise ValueError(
                f"year_cache was built for other weather inputs ({differing} differ); "
                "build one for this study with build_year_cache(config, settings)"
            )
        pv_key = _pv_cache_key(cfg)
        if pv_key is None or pv_key != self._pv_key:
            rebuilt_solver: dict[int, dict[str, Any]] = {}
            rebuilt = _build_pv_years(cfg, resolved, self._weather_by_year, solver_by_year=rebuilt_solver)
            _refuse_a_changed_file(cfg, pv_key)
            self._dc_by_year, self._temp_by_year, self._inverter_by_year = rebuilt
            self._solver_by_year = rebuilt_solver
            self._pv_key = pv_key
        if solver_by_year is not None:
            solver_by_year.update(deepcopy(self._solver_by_year))
        # New dicts over the shared series: a study reads them and never
        # writes to them, and its provenance keeps its own weather record.
        return (
            dict(self._dc_by_year),
            dict(self._temp_by_year),
            dict(self._inverter_by_year),
            deepcopy(self._runtime_weather),
        )


def _refuse_a_changed_file(cfg: dict[str, Any], pv_key: Any) -> None:
    """Refuse a PV layer whose battery temperature file changed while its years were built one by one."""
    if _pv_cache_key(cfg) != pv_key:
        raise ValueError("the battery temperature file changed while BREOS read it; build the year cache again")


def _reject_period(cfg: dict[str, Any]) -> None:
    """Refuse a [period] window, before any weather is loaded or cached."""
    if cfg.get("period") is not None:
        raise ValueError(
            "'period' is not supported with Monte Carlo: each trajectory simulates whole weather years and "
            "their lifetime economics. Remove 'period', or run the window with breos.App."
        )


def _reject_several_tariffs(cfg: dict[str, Any]) -> None:
    """Refuse tariff changes and options, which a study would leave out of every trajectory."""
    for key in ("tariff_change", "tariff_option"):
        if cfg.get(key):
            raise ValueError(
                f"{key!r} is not supported with Monte Carlo yet. Remove it, or run the system with breos.App."
            )


def _reject_uncertain_costs(resolved: ResolvedAppConfig, settings: MonteCarloSettings) -> None:
    """Refuse what would read a trajectory's investment or operation cost elsewhere than in its valuation."""
    for name in ("investment_uncertainty", "om_uncertainty"):
        if getattr(settings, name) and resolved.vehicle is not None:
            raise ValueError(f"{name} is not supported with [vehicle] yet")
    if settings.investment_uncertainty and (resolved.cfg["support"] or resolved.cfg["loan"]):
        raise ValueError(
            "investment_uncertainty is not supported with [[support]] or [loan], whose amounts are those of one "
            "investment"
        )


def _reject_uncertain_prices(resolved: ResolvedAppConfig, settings: MonteCarloSettings) -> None:
    """Refuse what would read a trajectory's prices elsewhere than in its valuation."""
    _reject_uncertain_costs(resolved, settings)
    if not settings.uncertain_prices:
        return
    reference = resolved.reference_tariff
    for path in settings.price_path:
        if path.price == "export":
            own = "sell_price_inflation" if resolved.cfg["sell_price_inflation"] else None
        elif reference is not None and reference.import_price_escalation is not None:
            own = "reference_tariff.import_price_escalation"
        else:
            own = None if resolved.cfg["import_price_escalation"] is None else "import_price_escalation"
        if own is not None:
            raise ValueError(f"a price_path for {path.price!r} gives the growth of that price; remove {own}")
    if resolved.cfg["battery_replacement_decision"] == "economic":
        raise ValueError(
            "import_price_uncertainty, export_price_uncertainty, import_price_growth_uncertainty and price_path are not "
            "supported with battery_replacement_decision = 'economic': the decision would know the prices of later years"
        )
    if resolved.vehicle is not None:
        raise ValueError(
            "import_price_uncertainty, export_price_uncertainty, import_price_growth_uncertainty and price_path are not "
            "supported with [vehicle] yet"
        )


def _reject_app_weather(cfg: dict[str, Any]) -> None:
    """Refuse the App's choice of one-year weather: a study samples ``MonteCarloSettings.weather_file``."""
    if cfg.get("weather_file") is not None:
        raise ValueError(
            "'weather_file' names the App's one-year weather and is not used by Monte Carlo, which samples the "
            "years of MonteCarloSettings.weather_file ([montecarlo].weather_file in a config file). "
            "Remove 'weather_file' from the config."
        )
    if cfg["weather_provider"] != "pvgis":
        raise ValueError(
            f"weather_provider = {cfg['weather_provider']!r} is not used by Monte Carlo, which samples the years of "
            "MonteCarloSettings.weather_file ([montecarlo].weather_file in a config file). "
            "Remove 'weather_provider' and 'weather_year' from the config."
        )


def _reject_several_string_inverters(resolved: ResolvedAppConfig) -> None:
    """Refuse string-level energy with several inverters, before any weather is loaded or any trajectory runs.

    Each trajectory carries one DC series, converted by one inverter; several
    inverters each convert their own share (ADR 0007 D10), in breos.App only.
    """
    electrical = resolved.electrical
    if electrical is not None and electrical.fidelity == "string" and len(electrical.inverters) > 1:
        raise ValueError(
            f"electrical_fidelity = 'string' with {len(electrical.inverters)} inverters runs in breos.App only; "
            "Monte Carlo converts each trajectory's DC through one inverter. Run the design with breos.App, or "
            "use electrical_fidelity = 'aggregate'."
        )


def _reject_planned_smart_charging(resolved: ResolvedAppConfig) -> None:
    """Refuse daily-persistence smart charging, before any weather is loaded or any trajectory runs.

    Every trajectory replays one set of static instructions, and that mode
    decides its instructions day by day from each run's own observations.
    """
    spec = resolved.smart_charging
    if spec is not None and spec.mode in PLANNER_MODES:
        raise ValueError(
            f"smart_charging mode = '{spec.mode}' is experimental and runs in breos.App and the optimizer only; Monte Carlo "
            "shares one set of static instructions across trajectories. Use mode = 'fixed_target' or "
            "'discharge_only', or run the design with breos.App."
        )


def _reject_unsupported_vehicle(resolved: ResolvedAppConfig) -> None:
    if resolved.vehicle is not None and resolved.vehicle.degradation_engine == "blast":
        raise ValueError("vehicle.degradation_engine=blast is not supported with Monte Carlo yet")


def build_year_cache(config: dict[str, Any], settings: MonteCarloSettings) -> MonteCarloYearCache:
    """Prepare the per-year weather and PV inputs once, for many Monte Carlo studies.

    Args:
        config: An App configuration dict, as for :func:`run_montecarlo`.
        settings: Monte Carlo controls. Only the weather settings are read:
            ``weather_file``, ``target_year``, ``weather_start_year`` and
            ``weather_end_year``, and ``execution_backend``, which picks the
            solver of strings with module shading. The irradiance policy
            comes from the App config's ``irradiance_resampling``.

    Returns:
        A :class:`MonteCarloYearCache` to pass to :func:`run_montecarlo` as
        ``year_cache``. Its results are the same, bit for bit, as a study
        run without it.
    """
    resolved = resolve_app_config(config, horizon=settings.years_per_run)
    _reject_unsupported_vehicle(resolved)
    cfg = _with_study_backend(resolved.cfg, settings)
    require_backend(cfg["execution_backend"])
    _reject_period(cfg)
    _reject_several_tariffs(cfg)
    refuse_price_file(resolved.tariff, "with Monte Carlo")
    _reject_uncertain_prices(resolved, settings)
    _reject_app_weather(cfg)
    _reject_planned_smart_charging(resolved)
    _reject_several_string_inverters(resolved)
    weather_key = _weather_cache_key(cfg, resolved, settings)
    runtime_weather: dict[str, Any] = {}
    weather_by_year = _load_weather_years(cfg, resolved, settings, runtime_weather=runtime_weather)
    solver_by_year: dict[int, dict[str, Any]] = {}
    pv_key = _pv_cache_key(cfg)
    dc_by_year, temp_by_year, inverter_by_year = _build_pv_years(
        cfg, resolved, weather_by_year, solver_by_year=solver_by_year
    )
    _refuse_a_changed_file(cfg, pv_key)
    return MonteCarloYearCache(
        weather_key,
        weather_by_year,
        runtime_weather,
        pv_key,
        dc_by_year,
        temp_by_year,
        inverter_by_year,
        solver_by_year,
    )


def _align_years(
    cfg: dict[str, Any],
    base_load: pd.DataFrame,
    dc_by_year: dict[int, pd.Series],
    temp_by_year: dict[int, pd.Series],
    inverter_by_year: dict[int, InverterSteps],
    *,
    has_battery: bool,
) -> dict[int, AlignedSimulationInputs]:
    """Align each weather year's inputs once for the whole study.

    Trajectories differ by two scalars, a PV degradation factor and a sampled
    load multiplier, and the alignment depends on neither.

    Aligning here rather than in the worker matters twice: the work happens
    once for the study instead of once per worker, and on a forking platform
    the arrays are shared with the workers rather than copied into each.
    """
    freq = cfg["resolution"]
    return {
        year: align_simulation_inputs(
            dc_power,
            base_load,
            temp_by_year[year] if has_battery else None,
            freq=freq,
            inverter_ac_derate=inverter_by_year[year].ac_derate,
            inverter_curve_row=inverter_by_year[year].curve_row,
        )
        for year, dc_power in dc_by_year.items()
    }


# Each (weather year, project year) pair holds the PV input, three conversion
# outputs and any per-step derating and curve rows. At eight bytes per value,
# 19 weather years over 20 project years at 15-minute resolution take about
# 407 MiB without the optional inputs. Above the budget, skip the cache.
_PV_CHAIN_CACHE_MAX_BYTES = 1 << 30

# Below this many trajectories per distinct weather year there is not enough
# reuse to pay for building the cache at all.
_PV_CHAIN_CACHE_MIN_REUSE = 4


def _pv_chain_cache_is_worthwhile(
    n_runs: int,
    n_years: int,
    years_per_run: int,
    n_steps: int,
    n_procs: int,
    *,
    arrays_per_pair: int = 4,
) -> bool:
    """Decide whether memoizing the PV chain pays for this study.

    Three things have to hold. The study has to reuse each pair often enough
    to earn the build; the cache has to fit the budget; and the workers have
    to be able to share it. That last one is why the start method matters:
    ``fork`` hands a worker the parent's pages copy-on-write, so one cache
    serves every worker, while a start method that pickles the pool's
    ``initargs`` would send a full copy to each one and turn a saving into a
    per-worker cost.
    """
    if n_runs < _PV_CHAIN_CACHE_MIN_REUSE * n_years:
        return False
    if arrays_per_pair * n_years * years_per_run * n_steps * 8 > _PV_CHAIN_CACHE_MAX_BYTES:
        return False
    return n_procs == 1 or multiprocessing.get_start_method() == "fork"


def _prepare_pv_chains(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    aligned_by_year: dict[int, AlignedSimulationInputs],
    settings: MonteCarloSettings,
    years_per_run: int,
) -> dict[tuple[int, int], AlignedSimulationInputs] | None:
    """Memoize the PV-only DC-to-AC conversion per weather and project year.

    A PV-only trajectory converts DC to AC before it looks at the load, so
    the conversion depends only on which weather year was drawn and which
    project year it is being aged to.

    Returns ``None`` when the study is not shaped to benefit, in which case
    every run computes its own conversion.
    """
    if config_has_battery(cfg) or resolved.vehicle is not None or settings.model_uncertainty_pct:
        # Vehicle households use the frame path to retain exchanges for App's
        # valuation, rather than this aligned PV-only conversion memo.
        # A trajectory's model factor scales its PV, which a memoized
        # conversion cannot follow.
        return None
    any_year = next(iter(aligned_by_year.values()))
    if not _pv_chain_cache_is_worthwhile(
        settings.n_runs,
        len(aligned_by_year),
        years_per_run,
        len(any_year.index),
        settings.n_procs,
        arrays_per_pair=4 + (any_year.inverter_ac_derate is not None) + (any_year.inverter_curve_row is not None),
    ):
        return None

    batt_cfg = build_pv_only_battery_config(cfg, resolved)
    degradation_rate = cfg["pv_degradation_rate"]
    freq = cfg["resolution"]
    return {
        (year, year_idx): aligned.scaled(pv_factor=(1 - degradation_rate) ** year_idx).with_pv_only_chain(
            batt_cfg, freq=freq, execution_backend=cast(str, settings.execution_backend)
        )
        for year, aligned in aligned_by_year.items()
        for year_idx in range(years_per_run)
    }


@dataclass(frozen=True)
class _Study:
    """What every trajectory of a study reads: built once, and installed once per worker process."""

    cfg: dict[str, Any]
    resolved: ResolvedAppConfig
    available_years: np.ndarray
    years_per_run: int
    settings: MonteCarloSettings
    aligned_by_year: dict[int, AlignedSimulationInputs]
    # Each (weather year, project year)'s PV chain, already scaled; None
    # when memoizing them does not pay (_pv_chain_cache_is_worthwhile).
    pv_chains: dict[tuple[int, int], AlignedSimulationInputs] | None = None
    tariff: ResolvedTariff | None = None
    instructions: DispatchInstructions | None = None
    # Prices each trajectory's no-system household on its own sampled load,
    # so the with- and without-system costs stay paired.
    reference_tariff: ResolvedTariff | None = None
    vehicle_temperature_by_year: dict[int, pd.Series] | None = None
    vehicle_schedule: VehicleSchedule | None = None
    # What the study's PV-only years share, filled as trajectories draw them.
    pv_only_years: PvOnlyYears = field(default_factory=dict)


def _vehicle_frame_year(year: ProjectionYear, schedule: VehicleSchedule, temperature: pd.Series) -> ProjectionYear:
    """Present one sampled draw to App's retained-flow household path."""
    aligned = year.aligned
    assert aligned is not None and aligned.pv_chain is None
    index = aligned.index
    return replace(
        year,
        aligned=None,
        pv_dc=pd.Series(aligned.pv_dc_w, index=index),
        houseload=pd.DataFrame({"Load": aligned.load_w}, index=index),
        temperature_series=pd.Series(aligned.temperature_c, index=index),
        inverter_ac_derate=None
        if aligned.inverter_ac_derate is None
        else pd.Series(aligned.inverter_ac_derate, index=index),
        inverter_curve_row=None
        if aligned.inverter_curve_row is None
        else pd.Series(aligned.inverter_curve_row, index=index),
        vehicle_schedule=schedule,
        vehicle_temperature_series=temperature,
    )


def _vehicle_run_metrics(block: dict[str, Any]) -> dict[str, Any]:
    """Flatten App's numeric household results for runs tables and statistics."""
    adjusted, benefit = block["household_adjusted_npv"], block["vehicle_benefit"]
    metrics = {
        "npv_savings_household_adjusted": adjusted["npv"],
        "household_adjusted_comparable": adjusted["comparable"],
        "vehicle_benefit_npv": math.nan if benefit is None else benefit["npv"],
        "vehicle_benefit_comparable": None if benefit is None else benefit["comparable"],
    }
    for label, comparison in (("r2_r0", adjusted), ("r2_r1", benefit)):
        for output in ("wear", "replacement_outlays_difference"):
            metrics[f"vehicle_{output}_{label}_npv"] = math.nan if comparison is None else comparison[f"{output}_npv"]
    for name in ("away_cost_difference_npv", "unserved_cost_difference_npv"):
        metrics[f"vehicle_household_adjusted_{name}"] = adjusted[name]
    if benefit is not None:
        for name in (
            "operating_savings_npv",
            "home_bill_savings_npv",
            "export_revenue_gain_npv",
            "away_savings_npv",
            "unserved_savings_npv",
            "charger_premium",
        ):
            metrics[f"vehicle_benefit_{name}"] = benefit[name]
    households = block["households"]
    if households["R2"]["mode"] == "v2g":
        # App's V2G figures of the paired comparison, per trajectory. NaN
        # where App gives none: no R1, an R1 that is not V2H (no wear
        # ratio), or no export to divide the wear by.
        for name in ("vehicle_export_revenue_npv", "wear_npv_per_kwh_exported"):
            value = None if benefit is None else benefit.get(name)
            metrics[f"vehicle_benefit_{name}"] = math.nan if value is None else value
    for key, household in households.items():
        prefix = f"vehicle_{key.lower()}_"
        metrics.update({prefix + name: value for name, value in household["totals"].items()})
        for name in (
            "final_soh_fraction",
            "retired",
            "replacement_outlays_npv",
            "terminal_pack_credit_npv",
            "home_bill_npv",
            "export_revenue_npv",
            "away_purchases_npv",
            "unserved_driving_cost_npv",
            "operating_cost_npv",
        ):
            metrics[prefix + name] = household[name]
        if "vehicle_export_revenue_npv" in household:
            metrics[prefix + "vehicle_export_revenue_npv"] = household["vehicle_export_revenue_npv"]
        for name in ("grid_import_kwh", "grid_export_kwh"):
            metrics[prefix + name] = sum(year[name] for year in household["yearly"])
    return metrics


def _owner_metrics(cfg: dict[str, Any], money: ProjectedMoney) -> dict[str, float]:
    """The yearly return of one run and, with support or a loan, the owner's own money, by the App's names."""
    support, loan = support_and_loan(cfg)

    def owner(support: Sequence[Support] = (), loan: Loan | None = None) -> FinancedProjection:
        return owner_money(
            money.investment,
            money.savings,
            money.savings_npv,
            money.replacement,
            money.replaced_at,
            discount_rate=cfg["discount_rate"],
            support=support,
            loan=loan,
        )

    def number(value: float | None) -> float:
        return float("nan") if value is None else float(value)

    metrics = {"irr": number(owner().irr)}
    if support or loan is not None:
        financed = owner(support, loan)
        metrics.update(
            financed_npv=financed.npv,
            financed_payback_year=number(financed.payback_year),
            financed_irr=number(financed.irr),
            lowest_cash_balance=financed.lowest_cash_balance,
        )
    return metrics


def _financing_record(cfg: dict[str, Any], resolved: ResolvedAppConfig, years: int) -> dict[str, Any]:
    """What support and a loan give in every run of a study, whose investment is one number."""
    support, loan = support_and_loan(cfg)
    if not support and loan is None:
        return {}
    investment = float(build_costs_dict(cfg, resolved)["total_initial_cost"])
    support_paid, loan_money, payment, debt = owner_payments(investment, years, support, loan)
    return {
        "financing": {
            "own_money": own_money_on_day_one(investment, support_paid, loan_money),
            "support_total": float(support_paid.sum()),
            "loan_payment_per_year": payment,
            "debt_at_end": debt,
        }
    }


def _simulate_trajectory(
    study: _Study,
    rng: np.random.Generator,
    pv_model_factor: float = 1.0,
    price_factors: PriceFactors | None = None,
    entropy: int | None = None,
    load_level: float | None = None,
    import_price_growth: float | None = None,
    cost_factors: CostFactors | None = None,
    *,
    record_restart: bool = False,
    saved: RestartRecord | None = None,
    new_end_of_life_rule: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Run one Monte Carlo trajectory; return its summary metrics and, if the study keeps them, its years.

    ``pv_model_factor`` scales the trajectory's PV in every year: a model
    bias persists, unlike the weather. ``price_factors`` multiplies the
    escalated prices of each year, ``import_price_growth`` is the growth they
    follow, for the metrics, ``load_level`` multiplies the load of every
    year, and ``cost_factors`` the investment and the operation cost; None
    leaves each out. ``entropy``, what these were drawn from, goes
    into the restart record. ``record_restart`` adds the packed
    restart record to the metrics. With ``saved``, the record of the run over
    as many years or fewer, only the years that the horizon, or the
    ``new_end_of_life_rule``, can change are simulated, and ``rng`` must be
    in the state the record holds.
    """
    cfg, resolved, settings = study.cfg, study.resolved, study.settings
    available_years, aligned_by_year, pv_chains = study.available_years, study.aligned_by_year, study.pv_chains
    degradation_rate = cfg["pv_degradation_rate"]
    has_battery = config_has_battery(cfg)

    def year_inputs(year_idx: int) -> ProjectionYear:
        pv_degradation_factor = (1 - degradation_rate) ** year_idx
        if saved is not None and year_idx < len(saved.rows):
            # A year that runs again was drawn before the saved state of the generator.
            year, load_scale = saved.rows[year_idx]["Weather_Year"], saved.rows[year_idx]["Load_Scale"]
        else:
            year = int(available_years[rng.integers(len(available_years))])
            load_scale = _sample_load_scale(
                rng,
                settings.load_uncertainty,
                settings.min_load_scale,
                settings.max_load_scale,
                settings.load_distribution,
                1.0 if load_level is None else load_level,
            )
        # Scaling after alignment rather than before it: elementwise the same
        # product, because reindexing only selects elements and zero-fills.
        # With a PV chain memoized for this pair the PV side is already
        # scaled, and scaling the load does not invalidate the chain.
        if pv_chains is None:
            aligned = aligned_by_year[year].scaled(
                pv_factor=pv_degradation_factor * pv_model_factor, load_factor=load_scale
            )
        else:
            aligned = pv_chains[(year, year_idx)].scaled(load_factor=load_scale)
        return ProjectionYear(
            pv_degradation_factor=pv_degradation_factor,
            aligned=aligned,
            extra={"Weather_Year": year, "Load_Scale": load_scale},
        )

    vehicle_result = None
    if resolved.vehicle is None:
        projection = run_projection(
            cfg,
            resolved,
            study.years_per_run,
            year_inputs,
            has_battery=has_battery,
            execution_backend=cast(str, settings.execution_backend),
            tariff=study.tariff,
            instructions=study.instructions,
            reference_tariff=study.reference_tariff,
            record_restart=record_restart,
            restart_from=None if saved is None else (saved, new_end_of_life_rule),
            rows_only=not settings.collect_yearly,
            pv_only_years=study.pv_only_years,
        )
    else:
        # Consume precisely the original year/scale draws, once. Household
        # callbacks only read these materialised years; none resamples them.
        sampled = tuple(year_inputs(i) for i in range(study.years_per_run))
        assert study.vehicle_schedule is not None and study.vehicle_temperature_by_year is not None
        years = tuple(
            _vehicle_frame_year(
                year, study.vehicle_schedule, study.vehicle_temperature_by_year[int(year.extra["Weather_Year"])]
            )
            for year in sampled
        )
        configs = household_configs(resolved.vehicle)
        limit = (cfg.get("smart_charging") or {}).get("grid_import_limit_w")
        grid_limit = math.inf if limit is None else float(limit)

        def system_run(vehicle: VehicleConfig):
            return run_projection(
                cfg,
                resolved,
                study.years_per_run,
                years.__getitem__,
                has_battery=has_battery,
                execution_backend=cast(str, settings.execution_backend),
                tariff=study.tariff,
                instructions=study.instructions,
                reference_tariff=study.reference_tariff,
                vehicle_config=vehicle,
                grid_import_limit_w=grid_limit,
                record_priced_flows=True,
            )

        projection = system_run(configs["R2"])
        runs = {
            "R0": run_vehicle_baseline(
                study.years_per_run,
                years.__getitem__,
                configs["R0"],
                freq=cfg["resolution"],
                execution_backend=cast(str, settings.execution_backend),
                grid_import_limit_w=grid_limit,
                site_import_limit_w=float("inf") if resolved.export is None else resolved.export.site_limits_w[0],
            ),
            "R2": projection,
        }
        if "R1" in configs:
            runs["R1"] = system_run(configs["R1"])
        value, vehicle_result = value_vehicle_households(
            cfg, resolved, VehicleHouseholds(runs, study.vehicle_schedule), study.tariff, study.reference_tariff
        )

    # From the rows alone unless the study keeps the years or the frames have
    # to value them; both give the same figures.
    rows_value = (
        value_year_rows_only(cfg, resolved, projection, price_factors, cost_factors) if projection.year_rows else None
    )
    trajectory = None
    if rows_value is not None:
        money, terminal = rows_value.money, rows_value.terminal_health
    else:
        if vehicle_result is None:
            projection = projection.with_frame()
            value = value_projection(cfg, resolved, projection, price_factors, cost_factors)
        money, terminal = money_from_frames(value.yearly_df, value.cost_projection), value.terminal_health
        if settings.collect_yearly:
            trajectory = value.yearly_df.merge(
                value.cost_projection, on="Year", how="left", suffixes=("", "_Financial")
            )
            if price_factors is not None:
                trajectory["Import_Price_Factor"], trajectory["Export_Price_Factor"] = price_factors
    yearly = money.columns

    def total(name: str) -> float:
        return float(np.sum(np.asarray(yearly[name], dtype=float)))

    def mean(name: str) -> float:
        return float(np.mean(np.asarray(yearly[name], dtype=float)))

    current_soh = projection.carry.soh_pct
    total_replacements = projection.total_replacements
    payback_year, payback_year_interpolated = money.payback_year, money.payback_year_interpolated
    npv_savings = float(money.savings_npv[-1])
    lifetime_load = float(np.sum(np.asarray(site_demand_kwh(yearly), dtype=float)))
    lifetime_import = total("Import_kWh")
    if "Site_Load_Unserved_kWh" in yearly:
        lifetime_import += total("Site_Load_Unserved_kWh")
    lifetime_gi = 100.0 * (1.0 - lifetime_import / lifetime_load) if lifetime_load > 0.0 else 0.0

    metrics = {
        "npv_savings": npv_savings,
        "payback_year": payback_year if payback_year is not None else float("nan"),
        "payback_year_interpolated": payback_year_interpolated
        if payback_year_interpolated is not None
        else float("nan"),
        "lcoe_per_kwh": money.lcoe_per_kwh,
        "final_soh_pct": float(current_soh) if has_battery else float("nan"),
        "mean_grid_independence_pct": mean("Grid_Independence_%"),
        "lifetime_grid_independence_pct": lifetime_gi,
        "total_replacements": int(total_replacements),
        "total_replacement_cost_t0_prices": money.total_replacement_cost,
        "pv_model_factor": float(pv_model_factor),
        # The trajectory's first end-of-life crossing (ADR 0003 E11); NaN
        # and None without one.
        **first_end_of_life_metrics(projection.end_of_life_events),
        "mean_pv_dc_generation_kwh": mean("PV_DC_Generation_kWh"),
        "mean_direct_pv_ac_load_kwh": mean("Direct_PV_AC_Load_kWh"),
        "mean_pv_origin_battery_ac_load_kwh": mean("PV_Origin_Battery_AC_Load_kWh"),
        "mean_self_consumption_kwh": mean("Self_Consumption_kWh"),
        "mean_usable_ac_system_production_kwh": mean("PV_Production_kWh"),
        "mean_import_kwh": mean("Import_kWh"),
        "mean_export_kwh": mean("Export_kWh"),
    }
    for name in ("Site_Load_Unserved", "Site_PV_DC_Curtailed"):
        if (column := f"{name}_kWh") in yearly:
            metrics[f"mean_{name.lower()}_kwh"] = mean(column)
    for source in ("PV", "Battery", "Vehicle"):
        column = f"{source}_Export_kWh"
        if column in yearly:
            metrics[f"mean_{source.lower()}_export_kwh"] = mean(column)
    metrics.update(
        terminal_health_credit=terminal.nominal if terminal else float("nan"),
        terminal_health_credit_npv=terminal.npv if terminal else float("nan"),
        npv_savings_terminal_adjusted=terminal.adjusted_npv if terminal else float("nan"),
    )
    if price_factors is not None:
        for name, factors in zip(("import", "export"), price_factors, strict=True):
            metrics[f"final_{name}_price_factor"] = float(factors[-1])
    if load_level is not None:
        metrics["load_level"] = load_level
    if import_price_growth is not None:
        metrics["import_price_growth"] = import_price_growth
    if settings.investment_uncertainty and cost_factors is not None:
        metrics["investment_factor"] = cost_factors.investment
    if settings.om_uncertainty and cost_factors is not None:
        metrics["om_factor"] = cost_factors.operation
    metrics.update(_owner_metrics(cfg, money))
    if terminal is not None:
        metrics["_terminal_value_provenance"] = terminal.provenance
    if vehicle_result is not None:
        metrics.update(_vehicle_run_metrics(vehicle_result))
    if projection.restart_record is not None:
        sampling = {"pv_model_factor": float(pv_model_factor), "generator": rng.bit_generator.state}
        if entropy is not None:
            # Named for the price paths, which were the first to need it: saved studies hold this key.
            sampling["price_entropy"] = entropy
        metrics["_restart_record"] = pack_record(replace(projection.restart_record, sampling=sampling))
    return metrics, trajectory


def _summarize(runs: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Describe each metric across runs.

    The ``p*`` keys are quantiles: ``p10`` is the value 10 % of runs fall
    below. A bankable P90 of a quantity that should be high, such as
    ``npv_savings``, is its ``p10``; of one that should be low, such as
    ``lcoe_per_kwh``, its ``p90``.

    Each entry gives ``count``, the number of runs its statistics cover, out
    of ``n_runs``. Runs without a value are left out of the statistics. For
    the payback metrics, such a run did not pay back within the horizon, so
    their statistics are conditional on payback. ``payback_probability`` is
    the unconditional share of runs that paid back. ``negative_probability``
    of ``npv_savings`` and ``financed_npv`` is the share of runs that end with
    a loss. A payback entry is kept with only these counts when no run paid back.
    """
    summary: dict[str, dict[str, float]] = {}
    n_runs = len(runs)
    vehicle_metrics = tuple(
        column
        for column in map(str, runs.columns)
        if column.startswith("vehicle_") or column in _VEHICLE_COMPARISON_METRICS
    )
    for col in (
        *_SUMMARY_METRICS,
        *vehicle_metrics,
        "mean_pv_export_kwh",
        "mean_battery_export_kwh",
        "mean_vehicle_export_kwh",
        "mean_site_load_unserved_kwh",
        "mean_site_pv_dc_curtailed_kwh",
        "final_import_price_factor",
        "final_export_price_factor",
        "load_level",
        "import_price_growth",
        "investment_factor",
        "om_factor",
    ):
        if col not in runs.columns:
            continue
        # A non-finite value (an infinite LCOE with no production) is no
        # value, like NaN: it would make the mean infinite and the spread NaN.
        values = pd.to_numeric(runs[col], errors="coerce")
        if pd.api.types.is_bool_dtype(values.dtype):
            values = values.astype(float)
        series = values[np.isfinite(values)]
        is_payback = col in _PAYBACK_METRICS
        if series.empty and not is_payback and col not in _RETURN_METRICS:
            continue
        entry: dict[str, float] = {}
        if not series.empty:
            entry = {
                "mean": float(series.mean()),
                "std": 0.0 if len(series) == 1 else float(series.std()),
                "p5": float(series.quantile(0.05)),
                "p2_5": float(series.quantile(0.025)),
                "p10": float(series.quantile(0.10)),
                "p25": float(series.quantile(0.25)),
                "p50": float(series.quantile(0.50)),
                "p75": float(series.quantile(0.75)),
                "p90": float(series.quantile(0.90)),
                "p95": float(series.quantile(0.95)),
                "p97_5": float(series.quantile(0.975)),
                "min": float(series.min()),
                "max": float(series.max()),
            }
        entry["count"] = len(series)
        entry["n_runs"] = n_runs
        if col in ("npv_savings", "financed_npv"):
            # The share of runs with a loss.
            entry["negative_probability"] = float((series < 0.0).mean())
        if is_payback:
            entry["payback_probability"] = len(series) / n_runs
        summary[col] = entry
    return summary


_WORKER_STUDY: _Study | None = None


def _yield_exceedance(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    aligned_by_year: dict[int, AlignedSimulationInputs],
    settings: MonteCarloSettings,
    years_per_run: int,
) -> dict[str, Any] | None:
    """P50/P75/P90/P99 annual AC yield over the weather years, for one year and ``years_per_run``.

    Each weather year's yield is the system's first-year AC output without a
    battery, so it measures the weather and the PV system alone. It is
    undegraded by the projection years; an array with ``age_years`` counts at
    its initial age.
    None with fewer than two weather years or no production in any year.
    """
    if len(aligned_by_year) < 2:
        return None
    battery_config = build_pv_only_battery_config(cfg, resolved)
    yields = {
        year: simulate_energy_balance_summary(aligned=aligned, battery_config=battery_config).total_pv_wh / 1000.0
        for year, aligned in aligned_by_year.items()
    }
    if all(value == 0.0 for value in yields.values()):
        return None
    result = yield_exceedance(yields, model_uncertainty_pct=settings.model_uncertainty_pct)
    return result.as_dict(horizons=(1, years_per_run))


def _resolve_study_tariff(
    tariff: TariffSpec | ReferenceTariffSpec | None,
    timezone: str,
    aligned_by_year: dict[int, AlignedSimulationInputs],
) -> ResolvedTariff | None:
    """Resolve the configured tariff, or the reference tariff, once for the whole study.

    Every sampled weather year is restamped to the target year, so all of them
    share one calendar and one resolved tariff (ADR 0002 A2).
    """
    return None if tariff is None else tariff.resolve(_study_calendar(aligned_by_year), timezone)


def _study_calendar(aligned_by_year: dict[int, AlignedSimulationInputs]) -> pd.DatetimeIndex:
    calendars = [inputs.index for inputs in aligned_by_year.values()]
    calendar = calendars[0]
    if any(not other.equals(calendar) for other in calendars[1:]):
        raise ValueError("Monte Carlo weather years do not share one calendar, so one tariff cannot price them")
    return pd.DatetimeIndex(calendar)


def _initialize_pool_worker(study: _Study) -> None:
    """Initialise a pool worker: one native thread, then the trajectory inputs."""
    global _WORKER_STUDY
    # Ctrl-C reaches every process of the terminal. The parent stops the workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    limit_worker_threads()
    _WORKER_STUDY = study


def _run_trajectory_index(
    run_idx: int,
    study: _Study | None = None,
    saved_record: bytes | None = None,
    record_restart: bool = False,
    new_end_of_life_rule: bool = False,
) -> tuple[int, dict[str, Any], pd.DataFrame | None, str | None]:
    """Evaluate one deterministic per-run random stream, from the run's packed restart record if there is one.

    A serial study passes its own ``study``; a pool worker reads the one its
    initializer installed. The process-wide context is only for pool workers,
    so studies run at the same time from threads cannot read each other's.
    """
    if study is None:
        study = _WORKER_STUDY
    if study is None:
        raise RuntimeError("Monte Carlo worker context was not initialized")
    settings = study.settings
    # One observation window per trajectory: that is the unit of work whose
    # compile cost is being attributed. A no-op on the Python backend.
    reset_jit_cache_observation(cast(str, settings.execution_backend))
    # Each run takes its own child of the base seed's SeedSequence, the same
    # stream as SeedSequence(seed).spawn(n_runs)[run_idx], so studies under
    # different base seeds share no trajectory. Without a seed, every run
    # draws fresh entropy.
    rng = np.random.default_rng(np.random.SeedSequence(settings.seed, spawn_key=(run_idx,)))
    if saved_record is None:
        saved, pv_model_factor = None, _sample_pv_model_factor(settings, run_idx)
        entropy = _run_entropy(settings) if settings.draws_for_a_run else None
    else:
        # From the record and not drawn again, so a study without a seed keeps its draws too.
        saved = unpack_record(saved_record)
        assert saved.sampling is not None
        pv_model_factor, rng.bit_generator.state = saved.sampling["pv_model_factor"], saved.sampling["generator"]
        entropy = saved.sampling.get("price_entropy")
    price_factors = load_level = import_price_growth = None
    if settings.uncertain_prices:
        ones = np.ones(study.years_per_run)
        price_factors = PriceFactors(ones, ones)
        if entropy is not None:
            price_factors = _sample_price_factors(settings, run_idx, entropy, study.years_per_run)
        if entropy is not None and settings.import_price_growth_uncertainty:
            growth = resolve_escalation_rates(study.cfg["inflation_rate"], study.cfg["import_price_escalation"])[
                "import_price_escalation"
            ]
            import_price_growth = _sample_import_price_growth(settings, run_idx, entropy, growth)
            ratio = (1.0 + import_price_growth) / (1.0 + growth)
            price_factors = price_factors._replace(imports=ratio ** np.arange(study.years_per_run, dtype=float))
        price_factors = _follow_price_paths(price_factors, settings, run_idx, entropy, study.cfg)
    if entropy is not None and settings.load_level_uncertainty:
        load_level = _sample_load_level(settings, run_idx, entropy)
    cost_factors = None
    if entropy is not None and (settings.investment_uncertainty or settings.om_uncertainty):
        cost_factors = _sample_cost_factors(settings, run_idx, entropy)
    metrics, trajectory = _simulate_trajectory(
        study,
        rng,
        pv_model_factor=pv_model_factor,
        price_factors=price_factors,
        entropy=entropy,
        load_level=load_level,
        import_price_growth=import_price_growth,
        cost_factors=cost_factors,
        record_restart=record_restart,
        saved=saved,
        new_end_of_life_rule=new_end_of_life_rule,
    )
    # None from a numba run means no compiled dispatch call was observed -- a
    # trajectory can legitimately never enter the kernel. Record that as
    # "unknown" rather than aborting: the trajectory's results are valid either
    # way, and provenance that admits it could not tell is more useful than no
    # results at all. On the Python backend there is nothing to report.
    jit_cache_state = None
    if settings.execution_backend == "numba":
        jit_cache_state = observed_jit_cache_state(settings.execution_backend) or "unknown"
    return run_idx, metrics, trajectory, jit_cache_state


def _input_file_digests(cfg: dict[str, Any], settings: MonteCarloSettings) -> dict[str, dict[str, Any]]:
    """The digests of the weather file, its metadata sidecar and a battery temperature file."""
    sidecar = _weather_metadata_sidecar_path(settings.weather_file)
    files: dict[str, dict[str, Any]] = {
        "weather_file": {
            "sha256": _file_sha256(settings.weather_file),
            "sidecar sha256": _file_sha256(sidecar) if sidecar.is_file() else None,
        }
    }
    temperature = cfg["battery_temperature"]
    if isinstance(temperature, (str, os.PathLike)) and str(temperature).lower() != "weather":
        files["battery_temperature"] = {"sha256": _file_sha256(temperature)}
    return files


def _restart_header(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    settings: MonteCarloSettings,
    years_per_run: int,
    files: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The settings and the inputs that a study's restart file is compared by.

    ``files`` holds the digests of the input files: the last digits of what
    is prepared from them can depend on the library versions.
    """
    # The horizon is years_per_run, and these change no number of a run.
    left_out = ["execution_backend", "n_procs", "collect_yearly"]
    # None and 0 both leave it certain.
    left_out += [name for name in _OPTIONAL_UNCERTAINTIES if not getattr(settings, name)]
    if settings.price_correlation is None:
        left_out.append("price_correlation")
    if not settings.price_path:
        left_out.append("price_path")
    # Where a projection comes from changes no number.
    compared = asdict(replace(settings, price_path=tuple(replace(path, source=None) for path in settings.price_path)))
    config = {
        **{key: value for key, value in cfg.items() if key != "projection_years"},
        "study": "Monte Carlo",
        "montecarlo": {
            **{key: value for key, value in compared.items() if key not in left_out},
            "years_per_run": years_per_run,
        },
        # A module can be registered under any name, so its values are compared too.
        "pv_module_values": {
            str(array): asdict(module)
            for array, module in enumerate(resolved.pv_array_modules or (resolved.pv_params,))
        },
    }
    inputs = {name: pd.DataFrame() for name in files}
    for name, metadata in files.items():
        inputs[name].attrs.update(metadata)
    return config, inputs


# Small, since an interruption loses the batch that was running.
_BATCH_RUNS_PER_WORKER = 8


def _run_task(task: tuple[Any, ...]) -> tuple[int, dict[str, Any], pd.DataFrame | None, str | None]:
    """:func:`_run_trajectory_index` with its arguments as one, for ``Pool.imap``."""
    return _run_trajectory_index(*task)


def _run_with_restart_file(
    study: _Study, pool: Any, file: RestartFile, earlier: RestartFile | None, finished: Callable[[int], None]
) -> tuple[list[tuple[int, dict[str, Any], pd.DataFrame | None, str | None]], dict[str, int]]:
    """Every run's output, and how many runs started from a record of ``file`` and of ``earlier``.

    Only the parent process calls it, so only the parent uses the files.
    Workers get and return packed records, and each batch is stored whole.
    ``finished`` hears the number of finished runs after each run, and of a
    batch's last run once the batch is stored.
    """
    n_runs, size = study.settings.n_runs, _BATCH_RUNS_PER_WORKER * study.settings.n_procs
    saved, saved_earlier = set(file.names()), set() if earlier is None else set(earlier.names())
    outputs = []
    started = {"from_restart_file": 0, "from_earlier_study": 0}
    for start in range(0, n_runs, size):
        names = [str(run_idx + 1) for run_idx in range(start, min(start + size, n_runs))]
        tasks = []
        for run_idx, name in enumerate(names, start):
            source = file if name in saved else earlier if name in saved_earlier else None
            saved_record = None if source is None else source.read_packed(name)
            new_rule = source is not None and source.new_end_of_life_rule
            tasks.append((run_idx, study if pool is None else None, saved_record, name not in saved, new_rule))
            started["from_restart_file"] += source is file
            started["from_earlier_study"] += source is not None and source is earlier
        batch = []
        for output in map(_run_task, tasks) if pool is None else pool.imap(_run_task, tasks):
            batch.append(output)
            if len(batch) < len(tasks):
                finished(start + len(batch))
        file.write(
            (name, metrics.pop("_restart_record"))
            for name, (_run_idx, metrics, *_rest) in zip(names, batch, strict=True)
            if name not in saved
        )
        outputs.extend(batch)
        finished(len(outputs))
    return outputs, started


def run_montecarlo(
    config: dict[str, Any],
    settings: MonteCarloSettings,
    *,
    year_cache: MonteCarloYearCache | None = None,
    restart_file: str | Path | None = None,
    extend_from: str | Path | None = None,
    progress: Callable[[int, int], object] | None = None,
) -> MonteCarloResult:
    """Run a Monte Carlo study over weather years and demand uncertainty.

    Args:
        config: An App configuration dict (same keys as :class:`breos.App`).
        settings: Monte Carlo controls (weather file, runs, uncertainty, seed).
        year_cache: Per-year weather and PV inputs from :func:`build_year_cache`,
            reused instead of prepared again. A sweep over designs builds it
            once and passes it to every study. Raises ``ValueError`` when it
            was built for other weather inputs; see
            :class:`MonteCarloYearCache` for what it reuses.
        restart_file: Path of a file that saves every run. Make the same
            call again to continue an interrupted study: it simulates the
            missing runs, and of each saved run only the last project years
            (3, the default of ``battery_replacement_min_remaining_years``).
            The result is bit for bit that of an uninterrupted study.
            ``n_procs`` and ``collect_yearly`` may change. Without a
            ``seed``, the saved runs keep what they drew and the missing
            ones draw afresh.
        extend_from: The ``restart_file`` of the same study over fewer
            ``years_per_run``, or with another end-of-life rule for the
            battery: ``battery_eol_percentage``, ``battery_lifetime_years``,
            ``battery_enable_replacement``,
            ``battery_allow_terminal_replacement``,
            ``battery_replacement_min_remaining_years`` and
            ``battery_skipped_replacement_action``. Both can change in one
            call. Each run in it simulates only the years that the change
            can affect, and only new years draw; the other runs are simulated
            in full. The result is bit for bit that of a new study with the
            same ``seed``. The file is only read, and ``restart_file`` must
            name another one.
        progress: Called in this process after each run, in the order of the
            runs, with the number of finished runs and ``n_runs``. An
            exception it raises stops the study, ends the worker processes
            and reaches the caller. With a ``restart_file`` the stored
            batches of runs are kept. It changes no result.

    The weather, the load and any tariff share the ``settings.target_year``
    calendar. The load is the one an App run of that year would build. The
    config's ``start_date`` is validated but not used for the load or weather,
    and ``provenance["load_profile"]["calendar_year"]`` records the year the
    load was built for. A leap target year's 29 February copies 28 February's
    weather, as in the App.

    The dispatch backend is ``settings.execution_backend`` when set, else the
    config's top-level ``execution_backend``, else ``"auto"``. The CLI
    applies the same order after its own ``--execution-backend`` flag and
    ``[montecarlo].execution_backend``, so a study selects the same backend
    from Python and from ``breos montecarlo``. ``"auto"`` is resolved once,
    before any trajectory, so every worker runs the parent's backend. The
    returned result's ``settings`` records the backend that ran, and
    ``provenance["execution"]["requested_execution_backend"]`` the name asked for.

    Returns:
        A :class:`MonteCarloResult` with one row per run and summary
        statistics. With ``restart_file``, ``provenance["restart"]`` counts
        the runs that started from it, ``from_restart_file``, and from
        ``extend_from``, ``from_earlier_study``.

    Raises:
        ValueError: If a file belongs to another study, input or BREOS
            version; the message names the first difference. Also if
            ``extend_from`` is given without another file as ``restart_file``
            or covers more years, or as many with the same end-of-life rule,
            or if ``restart_file`` is given with
            ``battery_replacement_decision = "economic"`` or a ``[vehicle]``
            table.
    """
    if progress is not None and not callable(progress):
        raise TypeError("progress must be a callable that takes the finished runs and all runs")
    if extend_from is not None and (
        restart_file is None or Path(restart_file).resolve() == Path(extend_from).resolve()
    ):
        raise ValueError("extend_from also needs restart_file, a different file for the new settings")
    resolved = resolve_app_config(config, horizon=settings.years_per_run)
    _reject_unsupported_vehicle(resolved)
    cfg = resolved.cfg
    if restart_file is not None and (cfg["battery_replacement_decision"] == "economic" or resolved.vehicle is not None):
        raise ValueError(
            "a restart file cannot save a study with battery_replacement_decision = 'economic' or a [vehicle] table; "
            "run it without one"
        )
    _reject_planned_smart_charging(resolved)
    _reject_several_string_inverters(resolved)
    if settings.execution_backend is None:
        requested_backend = resolved.requested_execution_backend
        settings = replace(settings, execution_backend=cfg["execution_backend"])
    else:
        requested_backend = settings.execution_backend
        settings = replace(settings, execution_backend=resolve_execution_backend(settings.execution_backend))
    cfg = _with_study_backend(cfg, settings)
    if cfg["degradation_engine"] == "blast":
        raise ValueError("degradation_engine='blast' is not supported with Monte Carlo yet")
    _reject_period(cfg)
    _reject_several_tariffs(cfg)
    refuse_price_file(resolved.tariff, "with Monte Carlo")
    _reject_uncertain_prices(resolved, settings)
    _reject_app_weather(cfg)
    if cfg["horizon_profile"] is not None:
        raise ValueError(
            "'horizon_profile' is not supported with Monte Carlo weather files yet because their "
            "terrain-horizon provenance is unknown"
        )
    years_per_run = settings.years_per_run or cfg["projection_years"]

    # Resolve the dispatch backend before any input is loaded, so a missing
    # optional dependency stops a 10,000-trajectory study immediately rather
    # than hours into it.
    has_battery = config_has_battery(cfg)
    # Computed before the workers start, which then share the packs where a process is forked.
    used_batteries = (
        used_battery_provenance(cfg["degradation_engine"], starting_pack(cfg), replacement_pack(cfg))
        if has_battery
        else {}
    )
    execution = backend_provenance(
        cast(str, settings.execution_backend),
        pv_only=not has_battery and resolved.vehicle is None,
        requested=requested_backend,
    )

    input_files = {} if restart_file is None else _input_file_digests(cfg, settings)

    # One "auto" fallback warning per study. A year cache that reuses its PV
    # layer builds nothing that warns, so the study warns from its weather
    # record; a study that built its PV layer and warned does not warn again.
    solver_by_year: dict[int, dict[str, Any]] = {}
    with solar_position_warning_scope():
        if year_cache is None:
            runtime_weather: dict[str, Any] = {}
            weather_by_year = _load_weather_years(cfg, resolved, settings, runtime_weather=runtime_weather)
            dc_by_year, temp_by_year, inverter_by_year = _build_pv_years(
                cfg, resolved, weather_by_year, solver_by_year=solver_by_year
            )
            if resolved.vehicle is None:
                # Only a vehicle's battery temperature reads the frames again.
                weather_by_year = {}
        else:
            dc_by_year, temp_by_year, inverter_by_year, runtime_weather = year_cache._years_for(
                cfg, resolved, settings, solver_by_year=solver_by_year
            )
            if resolved.vehicle is not None:
                weather_by_year = year_cache._weather_by_year
        warn_solar_position_fallback(
            runtime_weather.get("solar_position_requested", ""), runtime_weather.get("solar_position_method", "")
        )
    available_years = np.array(sorted(dc_by_year.keys()))

    deps = App._runtime_dependencies()
    # Every weather year is restamped to target_year, so the load is built on
    # that calendar too: H0 day types then match the study year's weekdays, as
    # in an App run of that year. The year of start_date does not enter.
    base_load = load_consumption_profile(
        {**cfg, "start_date": f"{settings.target_year}-01-01"}, deps, timezone=resolved.timezone
    )
    aligned_by_year = _align_years(
        cfg,
        base_load,
        dc_by_year,
        temp_by_year,
        inverter_by_year,
        has_battery=has_battery,
    )
    vehicle_temperature_by_year = None
    vehicle_schedule = None
    if resolved.vehicle is not None:
        vehicle_temperature_by_year = {
            year: build_battery_temperature_series(
                resolved.vehicle.battery_temperature,
                index=cast(pd.DatetimeIndex, dc_by_year[year].index),
                weather_df=weather,
                indoor_model={"enabled": False},
            )
            for year, weather in weather_by_year.items()
        }
        vehicle_schedule = resolve_vehicle_schedule(
            resolved.vehicle,
            _study_calendar(aligned_by_year),
            timezone=resolved.timezone,
            reference_year=settings.target_year,
        )
    pv_chains = _prepare_pv_chains(cfg, resolved, aligned_by_year, settings, years_per_run)
    tariff = _resolve_study_tariff(resolved.tariff, resolved.timezone, aligned_by_year)
    reference_tariff = _resolve_study_tariff(resolved.reference_tariff, resolved.timezone, aligned_by_year)
    # Every sampled weather year shares the tariff's calendar, so one set of
    # smart-charging instructions serves every trajectory and year.
    spec = resolved.smart_charging
    instructions = resolve_instructions(spec, tariff) if spec is not None and has_battery else None

    # The weather frames and the raw load profile are not passed to the
    # workers: alignment consumed them here, and a worker only ever reads the
    # aligned arrays.
    study = _Study(
        cfg,
        resolved,
        available_years,
        years_per_run,
        settings,
        aligned_by_year,
        pv_chains,
        tariff,
        instructions,
        reference_tariff,
        vehicle_temperature_by_year,
        vehicle_schedule,
    )
    restart_counts = None

    def finished(runs: int) -> None:
        if progress is not None:
            progress(runs, settings.n_runs)

    if restart_file is not None:
        if _input_file_digests(cfg, settings) != input_files:
            raise ValueError("the weather or battery temperature file changed while BREOS read it; run the study again")
        header, inputs = _restart_header(
            cfg,
            resolved,
            settings,
            years_per_run,
            {**input_files, "load_profile": base_load.attrs[LOAD_PROFILE_METADATA_KEY]},
        )
        with (
            # First, because an SQLite connection must not cross a fork.
            nullcontext()
            if settings.n_procs == 1
            else Pool(settings.n_procs, initializer=_initialize_pool_worker, initargs=(study,)) as pool,
            nullcontext()
            if extend_from is None
            else RestartFile.open_earlier(
                extend_from,
                header,
                inputs,
                horizon="montecarlo.years_per_run",
                horizon_label="years_per_run (--years)",
                battery_prefix="battery_",
            ) as earlier,
            RestartFile.open(restart_file, header, inputs, writable=True)
            if RestartFile.has_study(restart_file)
            else RestartFile.create(restart_file, header, inputs) as file,
        ):
            outputs, restart_counts = _run_with_restart_file(study, pool, file, earlier, finished)
    else:
        outputs = []
        with (
            nullcontext()
            if settings.n_procs == 1
            else Pool(settings.n_procs, initializer=_initialize_pool_worker, initargs=(study,)) as pool
        ):
            runs = range(settings.n_runs)
            for output in (
                (_run_trajectory_index(run_idx, study) for run_idx in runs)
                if pool is None
                else pool.imap(_run_trajectory_index, runs)
            ):
                outputs.append(output)
                finished(len(outputs))

    rows: list[dict[str, Any]] = []
    yearly_frames: list[pd.DataFrame] = []
    jit_cache_states: list[str] = []
    terminal_records = []
    for run_idx, metrics, trajectory, jit_cache_state in outputs:
        terminal_record = metrics.pop("_terminal_value_provenance", None)
        if terminal_record is not None:
            terminal_records.append({"run": run_idx + 1, **terminal_record})
        rows.append({"run": run_idx + 1, **metrics})
        if jit_cache_state is not None:
            jit_cache_states.append(jit_cache_state)
        if trajectory is not None:
            trajectory.insert(0, "run", run_idx + 1)
            yearly_frames.append(trajectory)

    if settings.execution_backend == "numba":
        execution["jit_cache"] = aggregate_jit_cache_states(jit_cache_states)

    runs_df = pd.DataFrame(rows)
    currency = resolved.currency
    # Plot labels read the currency from the frame.
    runs_df.attrs["currency"] = currency
    yearly_df = pd.concat(yearly_frames, ignore_index=True) if yearly_frames else None
    exceedance = _yield_exceedance(cfg, resolved, aligned_by_year, settings, years_per_run)
    solver = _solver_summary(solver_by_year)
    return MonteCarloResult(
        runs=runs_df,
        summary=_summarize(runs_df),
        settings=settings,
        available_years=[int(y) for y in available_years],
        yearly=yearly_df,
        yield_exceedance=exceedance,
        solver=solver,
        provenance={
            "breos_version": package_version(),
            "result_schema_version": RESULT_SCHEMA_VERSION,
            # Every money column and summary is in this currency; BREOS does not convert.
            "currency": currency,
            # The config's own request, "auto" by default; settings and the
            # execution block name the backend that ran.
            # An unbounded limit is written "inf", as JSON has no infinity.
            # TOML dates become text, so the record can be written as JSON.
            "resolved_config": json.loads(
                json.dumps(
                    _infinity_as_text({**cfg, "execution_backend": resolved.requested_execution_backend}), default=str
                )
            ),
            "settings": asdict(settings),
            "available_weather_years": [int(y) for y in available_years],
            "solver": deepcopy(solver),
            "runtime_weather": runtime_weather,
            # The load is built for target_year; resolved_config keeps the
            # start_date the user gave, which Monte Carlo does not use.
            "load_profile": {
                **base_load.attrs.get(LOAD_PROFILE_METADATA_KEY, {}),
                "calendar_year": settings.target_year,
            },
            "random_stream": (
                "numpy.random.default_rng(numpy.random.SeedSequence(base_seed).spawn(n_runs)[zero_based_run_index])"
            ),
            **(
                {
                    "price_model": "log-normal random walk from year 1, mean 1, on the escalated prices",
                    "price_random_stream": "numpy.random.SeedSequence(base_seed, spawn_key=(zero_based_run_index, 1))",
                }
                if settings.import_price_uncertainty or settings.export_price_uncertainty
                else {}
            ),
            **(
                {
                    "import_price_growth_model": "configured growth plus one normal draw for each run, kept for all years",
                    "import_price_growth_random_stream": (
                        "numpy.random.SeedSequence(base_seed, spawn_key=(zero_based_run_index, 4))"
                    ),
                }
                if settings.import_price_growth_uncertainty
                else {}
            ),
            **(
                {
                    "load_level_model": "one normal draw around 1 for each run, not below 0, on every year's load scale",
                    "load_level_random_stream": (
                        "numpy.random.SeedSequence(base_seed, spawn_key=(zero_based_run_index, 2))"
                    ),
                }
                if settings.load_level_uncertainty
                else {}
            ),
            **(
                {
                    "price_path_model": (
                        "multiples of the configured price, without inflation; one normal draw for each run and price, "
                        "kept for all years, is the run's place between low (10 % of the runs) and high (90 %)"
                    ),
                    "price_path_random_stream": (
                        "numpy.random.SeedSequence(base_seed, spawn_key=(zero_based_run_index, 5))"
                    ),
                }
                if settings.price_path
                else {}
            ),
            **(
                {
                    "cost_model": "one log-normal draw with mean 1 for each run and cost, kept for all years",
                    "cost_random_stream": "numpy.random.SeedSequence(base_seed, spawn_key=(zero_based_run_index, 3))",
                }
                if settings.investment_uncertainty or settings.om_uncertainty
                else {}
            ),
            "execution": execution,
            **({} if restart_counts is None else {"restart": restart_counts}),
            **used_batteries,
            "economics": {
                **projection_rates_record(cfg),
                **({"size_prices": resolved.size_prices} if resolved.size_prices else {}),
            },
            **_financing_record(cfg, resolved, years_per_run),
            **(
                {"terminal_value": {"basis": "battery_health_fraction", "trajectories": terminal_records}}
                if terminal_records
                else {}
            ),
            "ledger_schema_version": LEDGER_SCHEMA_VERSION,
            # As App records it: the resolved import and export limits in W.
            **(
                {"site_connection": resolved.export.site_limit_record()}
                if resolved.export is not None and resolved.export.has_site_limit
                else {}
            ),
            **(
                {
                    "vehicle": {
                        **vehicle_provenance(
                            resolved.vehicle, vehicle_schedule, tariff=resolved.tariff, export=resolved.export
                        ),
                        "pairing": "weather/load drawn once per project year; persistent trajectory PV factor; shared by R0/R1/R2",
                        "load_scale_applies_to": "house load only",
                    }
                }
                if resolved.vehicle is not None and vehicle_schedule is not None
                else {}
            ),
            **tariff_records(resolved, tariff, reference_tariff, calendar_year=settings.target_year),
            **(
                {"smart_charging": smart_charging_provenance(spec, instructions, tariff)}
                if spec is not None and instructions is not None and tariff is not None
                else {}
            ),
        },
    )

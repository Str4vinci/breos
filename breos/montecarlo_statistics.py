"""How sure the statistics of a Monte Carlo study are, and two systems compared run by run."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from breos.app_config import APP_CONFIG_FIELDS, resolve_costs
from breos.montecarlo import MonteCarloResult

__all__ = ["RunComparison", "compare_runs", "sampling_limits"]

CONFIDENCE = 0.95
# What makes one system another: its PV, its battery, its inverters and what they cost.
_SYSTEM_GROUPS = ("pv.", "battery.", "inverter.")
_SYSTEM_KEYS = frozenset(
    key for key, entry in APP_CONFIG_FIELDS.items() if str(entry.summary).startswith(_SYSTEM_GROUPS)
)
# Checked below by their values, or without effect on the numbers of a study.
_KEYS_COMPARED_ELSEWHERE = frozenset(
    {
        "battery_replacement_cost",
        "cost_preset",
        "costs",
        "emissions_country",
        "execution_backend",
        "export",
        "export_emissions_factor_gco2_kwh",
        "export_tax",
        "import_price_escalation",
        "load_profile_file",
        "loan",
        "montecarlo",
        "om_escalation",
        "projection_years",
        "start_date",
        "support",
        "sweep",
        "tariff",
        "timeseries_pv_stages",
    }
)
_SETTINGS_WITHOUT_EFFECT = frozenset(
    {"collect_yearly", "execution_backend", "n_procs", "weather_file", "years_per_run"}
)


def _finite_values(result: MonteCarloResult, metric: str) -> pd.Series:
    """The metric of each run, by run."""
    if metric not in result.runs:
        raise ValueError(f"the study has no column {metric!r} in its runs")
    values = pd.to_numeric(result.runs.set_index("run")[metric], errors="coerce").astype(float)
    missing = int((~np.isfinite(values)).sum())
    if missing:
        raise ValueError(
            f"{missing} of {len(values)} runs have no value of {metric!r}, for example because they did not pay back. "
            "Use a metric that every run has, such as 'npv_savings'"
        )
    return values


def _share(count: int, runs: int) -> tuple[float, float, float]:
    """A share of the runs with its Wilson limits."""
    low, high = stats.binomtest(count, runs).proportion_ci(CONFIDENCE, method="wilson")
    return count / runs, float(low), float(high)


def _statistics(values: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """The mean and three quantiles, each with its limits; a limit is NaN when the runs are too few for one."""
    runs, ordered = len(values), np.sort(values)
    mean, half = float(values.mean()), math.nan
    if runs > 1:
        half = float(stats.t.ppf((1 + CONFIDENCE) / 2, runs - 1) * values.std(ddof=1) / math.sqrt(runs))
    rows = {"mean": (mean, mean - half, mean + half)}
    tail = (1 - CONFIDENCE) / 2
    for name, share in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
        # The number of runs below the true quantile is binomial, so the
        # quantile lies between two of the sorted runs, counted from 1.
        low, high = int(stats.binom.ppf(tail, runs, share)), int(stats.binom.ppf(1 - tail, runs, share)) + 1
        rows[name] = (
            float(np.quantile(values, share)),
            float(ordered[low - 1]) if low >= 1 else math.nan,
            float(ordered[high - 1]) if high <= runs else math.nan,
        )
    return rows


def _table(rows: Mapping[str, tuple[float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame.from_dict(dict(rows), orient="index", columns=["value", "low", "high"])


def sampling_limits(result: MonteCarloResult, metric: str = "npv_savings") -> pd.DataFrame:
    """How far the statistics of a study can be from those of a study with endless runs.

    Returns a table with the ``value`` and the 95 % limits ``low`` and
    ``high`` of the mean, ``p10``, ``p50`` and ``p90`` of ``metric``, and of
    ``negative_probability``, the share of runs below 0. A limit is NaN when
    the study has too few runs for it: P10 and P90 need 36. The limits cover
    the number of runs alone. They say nothing about the assumptions of the
    study.

    The limits of the mean come from Student's t distribution, those of the
    quantiles from the sorted runs and the binomial distribution, and those of
    the share from Wilson's interval.

    Raises:
        ValueError: If a run has no value of ``metric``, as with a payback.
    """
    values = _finite_values(result, metric).to_numpy()
    return _table({**_statistics(values), "negative_probability": _share(int((values < 0.0).sum()), len(values))})


@dataclass(frozen=True)
class RunComparison:
    """Two Monte Carlo studies compared run by run; see :func:`compare_runs`.

    ``difference`` is the metric of the second study minus that of the first,
    by run. ``statistics`` has the ``value`` and the 95 % sampling limits
    ``low`` and ``high`` of its mean, ``p10``, ``p50`` and ``p90``, and of two
    shares of the runs: ``second_higher`` and ``equal``.
    """

    metric: str
    difference: pd.Series
    statistics: pd.DataFrame


def _plain(value: Any) -> Any:
    """A value of a record as plain data, so that a tuple equals the list it was written as."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items() if item is not None}
    return [_plain(item) for item in value] if isinstance(value, (list, tuple)) else value


def _conditions(result: MonteCarloResult) -> dict[str, Any]:
    """What two studies must share for their difference to come from the system alone, by the name to report."""
    record = result.provenance
    config = record["resolved_config"]
    settings = record["settings"]
    weather = record["runtime_weather"]
    conditions: dict[str, Any] = {
        **{
            # None and 0 both leave an uncertainty out.
            f"montecarlo.{key}": None if key.endswith(("_uncertainty", "_uncertainty_pct")) and not value else value
            for key, value in settings.items()
            if key not in _SETTINGS_WITHOUT_EFFECT
        },
        "years_per_run": settings["years_per_run"] or config["projection_years"],
        **{
            key: value
            for key, value in config.items()
            if key not in _SYSTEM_KEYS and key not in _KEYS_COMPARED_ELSEWHERE
        },
        **{
            key: record["economics"].get(key)
            for key in ("import_price_escalation", "export_price_escalation", "om_escalation", "export_tax")
        },
        "the weather file": {
            **weather,
            "metadata": {key: value for key, value in weather.get("metadata", {}).items() if key != "path"},
        },
        "the weather years": record["available_weather_years"],
        "the load profile": record["load_profile"],
        "currency": record["currency"],
        "the BREOS version": record["breos_version"],
        # It limits the home without the system too.
        "the import limit of the site": (record.get("site_connection") or {}).get("import_limit_w"),
    }
    if config.get("reference_tariff") is None:
        # The home without the system pays the tariff of the system.
        conditions["tariff"] = config.get("tariff")
        if config.get("tariff") is None:
            costs = resolve_costs(config)
            conditions["the flat electricity prices"] = [
                getattr(costs, name) for name in ("electricity_cost", "electricity_sold_cost", "daily_power_cost")
            ]
    conditions["montecarlo.price_path"] = [
        {key: value for key, value in path.items() if key != "source"}
        for path in sorted(settings["price_path"], key=lambda path: path["price"])
    ]
    return {name: _plain(value) for name, value in conditions.items()}


def compare_runs(first: MonteCarloResult, second: MonteCarloResult, metric: str = "npv_savings") -> RunComparison:
    """Compare two systems run by run, each in the same weather, with the same use and the same prices.

    Two studies with the same ``seed`` draw the same years, load, prices and
    cost factors for each run, so the difference between their runs comes from
    the system. It is much narrower than the spread of either study. The
    studies may differ in the PV system, the battery, the inverters, smart
    charging, support, a loan, and the costs. With the same
    ``[reference_tariff]`` in both they may also have different tariffs.

    Both studies draw one factor on the investment for each run
    (``investment_uncertainty``), so the comparison assumes that both systems
    turn out dearer or cheaper by the same percentage.

    Raises:
        ValueError: If the studies have no ``seed``, if anything else differs
            between them (the message names it), or if a run has no value of
            ``metric``, as with a payback.
    """
    if not isinstance(first, MonteCarloResult) or not isinstance(second, MonteCarloResult):
        raise TypeError("compare_runs takes two results of run_montecarlo")
    if first.settings.seed is None or second.settings.seed is None:
        raise ValueError("compare_runs needs two studies with the same seed, so that each run draws the same in both")
    if any(result.provenance["resolved_config"].get("vehicle") is not None for result in (first, second)):
        raise ValueError("compare_runs does not support [vehicle] yet")
    left, right = _conditions(first), _conditions(second)
    different = sorted(name for name in left.keys() | right.keys() if left.get(name) != right.get(name))
    if first.provenance["resolved_config"].get("reference_tariff") is None:
        # A system that sells nothing from its battery needs no price for it.
        sold = [(result.provenance["resolved_config"].get("export") or {}).get("prices") for result in (first, second)]
        if None not in sold and _plain(sold[0]) != _plain(sold[1]):
            different.append("export.prices")
    if different:
        raise ValueError(f"the studies must differ in the system alone, and they also differ in {', '.join(different)}")
    before, after = _finite_values(first, metric), _finite_values(second, metric)
    if not before.index.equals(after.index) or not before.index.is_unique:
        raise ValueError("the studies do not have the same runs")
    difference = (after - before).rename(f"{metric}_difference")
    values = difference.to_numpy()
    shares = {
        "second_higher": _share(int((values > 0.0).sum()), len(values)),
        "equal": _share(int((values == 0.0).sum()), len(values)),
    }
    return RunComparison(metric, difference, _table({**_statistics(values), **shares}))

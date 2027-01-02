"""
Economics module for cost analysis and projections.

This module handles:
- CAPEX calculations (PV, battery, installation)
- OPEX calculations (maintenance, grid costs)
- Multi-year cost projections with inflation and degradation
- Payback period analysis
"""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from numbers import Real
from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from breos.tariffs import DEFAULT_CURRENCY

# Default battery and replacement cost per kWh of battery capacity (currency/kWh)
BATTERY_REPLACEMENT_COST_PER_KWH: float = 500.0

# Where a replacement year carries no recorded instant, the outlay is booked
# at the middle of that year. The simulation records the real instant and the
# runners carry it through, so this covers summaries built before the instant
# was carried and callers that supply none; mid-year is the least biased
# choice for an unknown day. The resolved time is reported back in the
# projection's ``Replacement_Time_Years`` column, so the assumption is visible
# rather than buried here.
DEFAULT_REPLACEMENT_YEAR_FRACTION: float = 0.5

# A PV or hybrid inverter's service life in whole years, or NEVER_REPLACED (ADR 0003 E15).
DEFAULT_INVERTER_LIFETIME_YEARS: int = 15
NEVER_REPLACED = "never"
# One life for the whole inverter cost, or each inverter's (share of the cost, life).
InverterLifetimes = Union[int, str, Sequence[Tuple[float, Union[int, str]]]]

# Canonical translation from the public cost-catalogue/config vocabulary to
# CostParams attributes. App presets, App ``[costs]`` overrides, and the
# lower-level ``cost_params_from_config`` helper all share this mapping.
COST_CONFIG_KEY_TO_PARAM: dict[str, str] = {
    "electricity_cost": "electricity_cost",
    "electricity_sold_cost": "electricity_sold_cost",
    "daily_power_cost": "daily_power_cost",
    "module_cost_per_w": "module_cost_per_w",
    "storage_cost_per_kwh": "battery_cost_per_kwh",
    "inverter_cost_per_kw_hybrid": "inverter_cost_per_kw",
    "inverter_cost_per_kw_simple": "inverter_cost_per_kw_nobatt",
    "battery_inverter_cost_per_kw": "battery_inverter_cost_per_kw",
    "inverter_cost_fixed": "inverter_cost_fixed",
    "battery_inverter_cost_fixed": "battery_inverter_cost_fixed",
    "inverter_replacement_labour": "inverter_replacement_labour",
    "battery_replacement_cost_fixed": "battery_replacement_cost_fixed",
    "installation_cost_per_module": "installation_cost_per_module",
    "installation_cost_per_kwp": "installation_cost_per_kwp",
    "installation_cost_pv": "installation_cost_pv",
    "installation_cost_battery": "battery_installation_cost",
    "other_cost_per_module": "other_cost_per_module",
    "other_costs": "other_cost_fixed",
    "land_cost": "land_cost",
    "maintenance_cost_per_panel": "maintenance_cost_per_panel",
    "maintenance_cost": "maintenance_cost_fixed",
    "operation_cost": "operation_cost",
}


# The prices per unit that may depend on the size of the equipment, and the unit of that size.
SIZE_PRICE_UNITS: dict[str, str] = {
    "storage_cost_per_kwh": "kWh",
    "installation_cost_per_kwp": "kWp",
    "inverter_cost_per_kw_hybrid": "kW",
    "inverter_cost_per_kw_simple": "kW",
    "battery_inverter_cost_per_kw": "kW",
}
SizePrices = Tuple[Tuple[float, float], ...]


# The flat energy prices, which a time-of-use tariff replaces.
FLAT_PRICE_COST_KEYS: tuple[str, ...] = ("electricity_cost", "electricity_sold_cost", "daily_power_cost")
# The cost keys :func:`calculate_costs` prices only with a battery, and only without one.
BATTERY_COST_KEYS: tuple[str, ...] = (
    "storage_cost_per_kwh",
    "installation_cost_battery",
    "inverter_cost_per_kw_hybrid",
    "battery_inverter_cost_per_kw",
    "battery_inverter_cost_fixed",
    "battery_replacement_cost_fixed",
)
PV_ONLY_COST_KEYS: tuple[str, ...] = ("inverter_cost_per_kw_simple",)


def default_amount_cost_keys(*, tariff: bool, battery: bool | None, coupling: str = "dc") -> tuple[str, ...]:
    """The cost keys a run prices with whose :class:`CostParams` default is an amount of money.

    Those defaults are amounts in the default currency, EUR; a zero default
    is zero in any currency and is left out. ``tariff`` drops the flat energy
    prices a tariff replaces. ``battery`` keeps the keys priced with a
    battery (True), without one (False), or both (None, for a search that
    may install either). With ``coupling = "ac"`` the PV inverter is priced
    at the simple rate, battery or not, and the hybrid rate never (ADR 0004
    C9).
    """
    defaults = CostParams()
    skipped = set(FLAT_PRICE_COST_KEYS if tariff else ())
    if battery is False:
        skipped.update(BATTERY_COST_KEYS)
    elif coupling == "ac":
        skipped.add("inverter_cost_per_kw_hybrid")
    elif battery is True:
        skipped.update(PV_ONLY_COST_KEYS)
    # A key with no default (None) is never read from a default.
    return tuple(
        key
        for key, param in COST_CONFIG_KEY_TO_PARAM.items()
        if key not in skipped and getattr(defaults, param) not in (0, None)
    )


# The one default set for every projection entry point (ADR 0003 E6). Both are
# nominal annual rates; an explicit 0.0 is valid and used as given, so callers
# test for an absent key, never a falsy value.
DEFAULT_DISCOUNT_RATE = 0.03
DEFAULT_INFLATION_RATE = 0.02


@dataclass
class CostParams:
    """Cost parameters for economic analysis."""

    # Electricity prices
    electricity_cost: float = 0.27  # currency/kWh purchased
    electricity_sold_cost: float = 0.06  # currency/kWh sold to grid
    daily_power_cost: float = 0.30  # currency per day connection fee

    # Equipment costs
    module_cost_per_w: float = 0.125  # currency/W
    battery_cost_per_kwh: float = BATTERY_REPLACEMENT_COST_PER_KWH  # currency/kWh
    dc_ac_ratio: float = 1.25  # DC/AC sizing ratio for inverter CAPEX
    inverter_cost_per_kw: float = 102.48  # currency/kW (with battery)
    inverter_cost_per_kw_nobatt: float = 48.37  # currency/kW (without battery)
    installation_cost_per_module: float = 350.0  # currency/module
    battery_installation_cost: float = 350.0  # currency, fixed
    other_cost_per_module: float = 50.0  # currency/module: cables, etc.
    other_cost_fixed: float = 0.0  # currency, fixed misc. costs
    land_cost: float = 0.0

    # Operations
    maintenance_cost_per_panel: float = 10.0  # currency/panel/year
    maintenance_cost_fixed: float = 0.0  # currency/year, fixed
    operation_cost: float = 0.0  # currency/year, additional

    # Analysis parameters
    inflation_rate: float = DEFAULT_INFLATION_RATE
    sell_price_inflation: float = 0.0
    discount_rate: float = DEFAULT_DISCOUNT_RATE
    pv_degradation_rate: float = 0.005

    # An AC-coupled battery's own inverter, currency/kW of its AC rating (ADR
    # 0004 C9). It comes last so positional construction keeps its order. No
    # default: BREOS has no sourced price, and a missing price must never
    # price as zero. An explicit 0 states that another price, such as a
    # bundled battery price per kWh, already includes it.
    battery_inverter_cost_per_kw: Optional[float] = None
    inverter_cost_fixed: float = 0.0  # currency per PV or hybrid inverter, whatever its size
    battery_inverter_cost_fixed: float = 0.0  # currency, the same for an AC-coupled battery's own inverter
    inverter_replacement_labour: float = 0.0  # currency per inverter replaced on its own schedule
    battery_replacement_cost_fixed: float = 0.0  # currency per battery replacement, beside the pack
    installation_cost_per_kwp: float = 0.0  # currency/kWp of modules, for a price quoted per installed kWp
    installation_cost_pv: float = 0.0  # currency, fixed, for a system with PV modules
    # Prices by size, by config key (SIZE_PRICE_UNITS): each replaces the
    # field of that price, which price_for_system fills in for one system.
    size_prices: Dict[str, SizePrices] = field(default_factory=dict)


# The error for the 0.6 cost key, in App and the optimizer.
PANEL_WP_REMOVED = (
    "costs.panel_wp was removed in 0.7.0: CAPEX is priced at the selected module's own "
    "rating. Remove the key, or select a module with the wattage you meant."
)


def cost_params_from_config(
    costs_config: Optional[Dict[str, Any]] = None,
    financials_config: Optional[Dict[str, Any]] = None,
) -> CostParams:
    """Build :class:`CostParams` from BREOS cost and financial config keys.

    Missing keys fall back to the :class:`CostParams` dataclass defaults, so
    the config and direct-construction paths cannot diverge.
    """
    costs_config = costs_config or {}
    financials_config = financials_config or {}
    if "panel_wp" in costs_config:
        raise ValueError(PANEL_WP_REMOVED)
    defaults = CostParams()

    params = {
        param_key: costs_config.get(config_key, getattr(defaults, param_key))
        for config_key, param_key in COST_CONFIG_KEY_TO_PARAM.items()
    }
    # Lower-level callers can also supply the two energy prices through
    # ``financials_config``; an explicit costs value still takes precedence.
    for key in ("electricity_cost", "electricity_sold_cost"):
        if key not in costs_config:
            params[key] = financials_config.get(key, getattr(defaults, key))
    params.update(
        dc_ac_ratio=costs_config.get("dc_ac_ratio", defaults.dc_ac_ratio),
        inflation_rate=financials_config.get("inflation_rate", defaults.inflation_rate),
        sell_price_inflation=financials_config.get("sell_price_inflation", defaults.sell_price_inflation),
        discount_rate=financials_config.get("discount_rate", defaults.discount_rate),
        pv_degradation_rate=financials_config.get("pv_degradation_rate", defaults.pv_degradation_rate),
    )
    return CostParams(**split_size_prices(params))


def size_prices(value: Any, where: str) -> SizePrices:
    """A price list ``[[size, price], ...]``, checked, as pairs of floats.

    Sizes rise, every size and price is above 0, and the total, size times
    price, never falls from one size to the next: with the power law that
    :func:`price_at_size` draws between two sizes it then never falls at all.
    """
    pairs = isinstance(value, (list, tuple)) and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in value)
    if not pairs or any(isinstance(x, bool) or not isinstance(x, Real) for p in value for x in p):
        raise TypeError(
            f"'{where}' must be a number or a list of [size, price] pairs, such as [[50, 500], [200, 375]], got "
            f"{value!r}. In a sweep, put each price list in a list of its own"
        )
    points = tuple((float(size), float(price)) for size, price in value)
    if len(points) < 2:
        raise ValueError(f"'{where}' needs at least two [size, price] pairs; give one price as a plain number")
    if any(not math.isfinite(x) or x <= 0.0 for point in points for x in point):
        raise ValueError(f"'{where}' needs finite sizes and prices above 0; give a price of 0 as a plain number")
    for (size, price), (larger, its_price) in zip(points, points[1:], strict=False):
        if larger <= size:
            raise ValueError(f"'{where}' needs sizes that rise, got {size:g} and then {larger:g}")
        # The margin is for rounding: an equal total is allowed.
        if larger * its_price < size * price * (1 - 1e-12):
            raise ValueError(
                f"'{where}' makes size {larger:g} cheaper in total ({larger * its_price:g}) than size {size:g} "
                f"({size * price:g})"
            )
    return points


def price_at_size(points: SizePrices, size: float) -> float:
    """The price per unit at ``size``: a power law between two sizes, the nearest size's price outside them."""
    if size <= points[0][0]:
        return points[0][1]
    for (low, low_price), (high, high_price) in zip(points, points[1:], strict=False):
        if size == high:
            return high_price
        if size < high:
            total = low * low_price
            if math.isclose(total, high * high_price, rel_tol=1e-12):
                # One total for every size between them: rounding must not put one above a budget the others meet.
                price = total / size
                return price if price * size <= total else math.nextafter(price, 0.0)
            share = math.log(size / low) / math.log(high / low)
            return low_price * (high_price / low_price) ** share
    return points[-1][1]


def split_size_prices(params: Dict[str, Any]) -> Dict[str, Any]:
    """:class:`CostParams` arguments with every price list moved to ``size_prices``.

    The field of a moved price becomes NaN, so that money computed without
    :func:`price_for_system` is NaN and not wrong.
    """
    lists = {key: params[name] for key, name in COST_CONFIG_KEY_TO_PARAM.items() if _is_list(params.get(name))}
    if not lists:
        return params
    checked = {key: size_prices(value, f"costs.{key}") for key, value in lists.items() if key in SIZE_PRICE_UNITS}
    if len(checked) < len(lists):
        key = min(set(lists) - set(checked))
        raise TypeError(f"'costs.{key}' must be a number; only {', '.join(SIZE_PRICE_UNITS)} take prices by size")
    return {**params, **{COST_CONFIG_KEY_TO_PARAM[key]: math.nan for key in checked}, "size_prices": checked}


def _is_list(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _inverter_power_kw(
    cost_params: CostParams, total_power_kw: float, inverter_ac_capacity_w: Optional[float]
) -> float:
    if inverter_ac_capacity_w is not None:
        return inverter_ac_capacity_w / 1000
    if cost_params.dc_ac_ratio > 0:
        return total_power_kw / cost_params.dc_ac_ratio
    return total_power_kw


def price_for_system(
    cost_params: CostParams,
    *,
    n_modules: int,
    module_power_w: float,
    battery_capacity_wh: float,
    inverter_ac_capacity_w: Optional[float] = None,
    battery_inverter_ac_capacity_w: Optional[float] = None,
) -> Tuple[CostParams, Dict[str, Dict[str, Any]]]:
    """``cost_params`` with each price by size at this system's size, and a record of the prices used.

    The size is the whole system's: nominal battery kWh, kWp of modules, kW
    AC of all inverters. The record maps a config key to its ``size``,
    ``unit`` and ``price_per_unit``, for the equipment this system has.
    Without prices by size the parameters come back as they are.
    """
    if not cost_params.size_prices:
        return cost_params, {}
    pv_kwp = n_modules * module_power_w / 1000
    inverter_kw = _inverter_power_kw(cost_params, pv_kwp, inverter_ac_capacity_w)
    sizes = {
        # calculate_costs reads 1 Wh or less as no battery.
        "storage_cost_per_kwh": battery_capacity_wh / 1000 if battery_capacity_wh > 1 else 0.0,
        "installation_cost_per_kwp": pv_kwp,
        "inverter_cost_per_kw_hybrid": inverter_kw,
        "inverter_cost_per_kw_simple": inverter_kw,
        "battery_inverter_cost_per_kw": (battery_inverter_ac_capacity_w or 0.0) / 1000,
    }
    # calculate_costs pays one of the two inverter prices.
    hybrid = battery_capacity_wh > 1 and battery_inverter_ac_capacity_w is None
    unpaid = "inverter_cost_per_kw_simple" if hybrid else "inverter_cost_per_kw_hybrid"
    prices: Dict[str, Any] = {}
    record: Dict[str, Dict[str, Any]] = {}
    for key, points in cost_params.size_prices.items():
        size = float(sizes[key])
        price = price_at_size(size_prices(points, f"costs.{key}"), size)
        prices[COST_CONFIG_KEY_TO_PARAM[key]] = price
        if size > 0.0 and key != unpaid:
            record[key] = {"size": size, "unit": SIZE_PRICE_UNITS[key], "price_per_unit": price}
    return replace(cost_params, size_prices={}, **prices), record


def _is_calculated_price(configured: Any) -> bool:
    return configured is None or (isinstance(configured, str) and configured.strip().lower() in {"auto", "calculate"})


def replacement_event_cost(battery_kwh: float, cost_per_kwh: float, configured: Any = None) -> float:
    """The t = 0 price of one battery pack replacement.

    The physics reports when a pack is swapped and its nominal capacity; the
    economics prices each swap here, so App, Monte Carlo and the optimizer
    price replacements the same way. ``configured`` is an explicit price per
    replacement, as the optimizer's ``battery.replacement_cost`` gives it;
    ``None``, ``"auto"`` or ``"calculate"`` prices the pack at
    ``cost_per_kwh``, to which :func:`calculate_costs` adds an AC-coupled
    battery's inverter.

    Raises:
        ValueError: If ``configured`` is not a finite non-negative number or
            one of the words above.
    """
    if _is_calculated_price(configured):
        return float(battery_kwh) * float(cost_per_kwh)
    if isinstance(configured, bool):
        raise ValueError("battery.replacement_cost must be a non-negative number or 'calculate'")
    try:
        price = float(configured)
    except (TypeError, ValueError) as exc:
        raise ValueError("battery.replacement_cost must be a non-negative number or 'calculate'") from exc
    if not np.isfinite(price) or price < 0.0:
        raise ValueError("battery.replacement_cost must be a non-negative number or 'calculate'")
    return price


def _price(name: str, value: Any) -> float:
    """``value`` as a float: a narrow NumPy number would round or overflow in a sum."""
    if isinstance(value, bool) or not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def calculate_costs(
    n_modules: int,
    module_power_w: float,
    battery_capacity_wh: float = 0.0,
    cost_params: Optional[CostParams] = None,
    replacement_cost_each: Optional[Union[float, str]] = None,
    inverter_ac_capacity_w: Optional[float] = None,
    battery_coupling: str = "dc",
    battery_inverter_ac_capacity_w: Optional[float] = None,
    battery_inverter_own_life: bool = False,
    replacement_cost_per_kwh: Optional[float] = None,
    n_inverters: int = 1,
) -> Dict[str, float]:
    """
    Calculate system costs (CAPEX) and return cost dictionary.

    Args:
        n_modules: Number of PV modules
        module_power_w: Power per module in Watts (STC)
        battery_capacity_wh: Battery capacity in Wh (0 for no battery)
        cost_params: Cost parameters
        replacement_cost_each: The whole t = 0 price of one battery
            replacement, as :func:`replacement_event_cost` takes it.
            ``None`` prices the pack at ``cost_params.battery_cost_per_kwh``
            plus ``cost_params.battery_replacement_cost_fixed`` and, for an
            AC-coupled battery, its inverter, which is replaced with it.
        inverter_ac_capacity_w: The inverter AC rating to price, in W, the one
            the dispatch clips at. ``None`` sizes it as the DC peak over
            ``cost_params.dc_ac_ratio``.
        battery_coupling: ``"dc"`` for a hybrid inverter, priced at
            ``inverter_cost_per_kw`` with a battery; ``"ac"`` for a battery
            inverter of its own (ADR 0004 C9). With ``"ac"`` the PV inverter
            is priced at ``inverter_cost_per_kw_nobatt``, battery or not.
        battery_inverter_ac_capacity_w: The AC-coupled battery inverter's AC
            rating, in W, priced at
            ``cost_params.battery_inverter_cost_per_kw``. Required with
            ``"ac"`` and a battery, priced at nothing without one, and
            refused with ``"dc"``.
        battery_inverter_own_life: Whether that inverter is replaced on its
            own schedule, so that a battery replacement prices the pack alone.
        replacement_cost_per_kwh: The t = 0 price per kWh of a replacement
            that costs something else than ``cost_params.battery_cost_per_kwh``,
            as a used battery does. Not read when ``replacement_cost_each``
            is the whole price.
        n_inverters: Number of PV or hybrid inverters, which share the AC
            rating; each pays ``cost_params.inverter_cost_fixed``. None is
            counted where the rating is 0.

    Returns:
        Dictionary with cost breakdown and totals. ``replacement_cost_each``
        is what the projection prices each simulated replacement at, and
        ``replacement_inverter_cost_each`` and ``replacement_fixed_cost_each``
        the battery inverter's and the fixed part of it, which
        ``replacement_cost_learning`` leaves alone.
        ``battery_inverter_cost``, part of ``total_initial_cost``, is 0 unless
        an AC-coupled battery is priced. ``inverter_count`` and
        ``battery_inverter_count`` are the inverters installed, which
        ``inverter_cost_fixed`` and ``inverter_replacement_labour`` are paid
        for. ``pv_cost``, ``inverter_cost``,
        ``battery_cost``, ``battery_inverter_cost``, ``installation_cost``,
        ``other_costs`` and ``land_cost`` sum to ``total_initial_cost``.

    Raises:
        ValueError: If an AC-coupled battery has no battery inverter price or
            rating, or a value is not a finite non-negative number.
    """
    if cost_params is None:
        cost_params = CostParams()
    if battery_coupling not in ("dc", "ac"):
        raise ValueError(f"battery_coupling must be 'dc' or 'ac', got {battery_coupling!r}")

    cost_params, _ = price_for_system(
        cost_params,
        n_modules=n_modules,
        module_power_w=module_power_w,
        battery_capacity_wh=battery_capacity_wh,
        inverter_ac_capacity_w=inverter_ac_capacity_w,
        battery_inverter_ac_capacity_w=battery_inverter_ac_capacity_w,
    )
    total_power_kw = n_modules * module_power_w / 1000
    inverter_power_kw = _inverter_power_kw(cost_params, total_power_kw, inverter_ac_capacity_w)
    has_battery = battery_capacity_wh > 1

    pv_cost = cost_params.module_cost_per_w * module_power_w * n_modules

    installation_cost = cost_params.installation_cost_per_module * n_modules
    for name, amount in (("installation_cost_per_kwp", total_power_kw), ("installation_cost_pv", int(n_modules > 0))):
        value = _price(name, getattr(cost_params, name))
        if value:
            installation_cost += value * amount
    if has_battery:
        installation_cost += cost_params.battery_installation_cost

    # Battery costs
    ac_battery = has_battery and battery_coupling == "ac"
    if has_battery:
        battery_cost = (battery_capacity_wh / 1000) * cost_params.battery_cost_per_kwh
    else:
        battery_cost = 0.0
    if has_battery and not ac_battery:
        inverter_cost = cost_params.inverter_cost_per_kw * inverter_power_kw
    else:
        # A PV-only system's inverter, and an AC-coupled system's PV inverter.
        inverter_cost = cost_params.inverter_cost_per_kw_nobatt * inverter_power_kw
    fixed = {
        name: _price(name, getattr(cost_params, name))
        for name in (
            "inverter_cost_fixed",
            "battery_inverter_cost_fixed",
            "inverter_replacement_labour",
            "battery_replacement_cost_fixed",
        )
    }
    if isinstance(n_inverters, bool) or n_inverters != int(n_inverters) or n_inverters < 1:
        raise ValueError(f"n_inverters must be a whole number, at least 1, got {n_inverters!r}")
    inverter_count = int(n_inverters) if inverter_power_kw > 0.0 else 0
    inverter_cost += inverter_count * fixed["inverter_cost_fixed"]
    battery_inverter_cost = 0.0
    battery_inverter_count = 0
    if ac_battery:
        price = cost_params.battery_inverter_cost_per_kw
        if price is None:
            raise ValueError(
                "an AC-coupled battery needs battery_inverter_cost_per_kw, the price of its own inverter per kW of "
                "AC rating; it has no default. Set 0 if another price already includes it"
            )
        if battery_inverter_ac_capacity_w is None:
            raise ValueError("an AC-coupled battery needs battery_inverter_ac_capacity_w to price its inverter")
        price = _price("battery_inverter_cost_per_kw", price)
        battery_inverter_w = _price("battery_inverter_ac_capacity_w", battery_inverter_ac_capacity_w)
        battery_inverter_count = int(battery_inverter_ac_capacity_w > 0.0)
        battery_inverter_cost = price * battery_inverter_w / 1000
        battery_inverter_cost += battery_inverter_count * fixed["battery_inverter_cost_fixed"]
    elif battery_coupling == "dc" and battery_inverter_ac_capacity_w is not None:
        raise ValueError(
            "battery_inverter_ac_capacity_w prices an AC-coupled battery's inverter; this one is DC-coupled"
        )

    other_costs = (cost_params.other_cost_per_module * n_modules) + cost_params.other_cost_fixed

    annual_operation_cost = (
        cost_params.maintenance_cost_per_panel * n_modules
        + cost_params.maintenance_cost_fixed
        + cost_params.operation_cost
    )

    total_initial_cost = (
        pv_cost + inverter_cost + battery_cost + installation_cost + cost_params.land_cost + other_costs
    )
    if ac_battery:
        total_initial_cost += battery_inverter_cost

    if replacement_cost_per_kwh is not None:
        _price("replacement_cost_per_kwh", replacement_cost_per_kwh)
    replacement_price = replacement_event_cost(
        battery_capacity_wh / 1000,
        cost_params.battery_cost_per_kwh if replacement_cost_per_kwh is None else replacement_cost_per_kwh,
        replacement_cost_each,
    )
    # A configured price is the whole price, whatever it includes.
    calculated = _is_calculated_price(replacement_cost_each)
    replacement_inverter = battery_inverter_cost if calculated and not battery_inverter_own_life else 0.0
    replacement_fixed = fixed["battery_replacement_cost_fixed"] if calculated and has_battery else 0.0
    replacement_price += replacement_inverter + replacement_fixed

    return {
        "electricity_cost": cost_params.electricity_cost,
        "electricity_sold_cost": cost_params.electricity_sold_cost,
        "daily_power_cost": cost_params.daily_power_cost,
        "total_initial_cost": total_initial_cost,
        "annual_operation_cost": annual_operation_cost,
        "pv_cost": pv_cost,
        "inverter_cost": inverter_cost,
        "battery_cost": battery_cost,
        "battery_inverter_cost": battery_inverter_cost,
        "installation_cost": installation_cost,
        "other_costs": other_costs,
        "land_cost": float(cost_params.land_cost),
        "replacement_cost_each": replacement_price,
        "replacement_inverter_cost_each": replacement_inverter,
        "replacement_fixed_cost_each": replacement_fixed,
        "inverter_count": inverter_count,
        "battery_inverter_count": battery_inverter_count,
        "inverter_cost_fixed": fixed["inverter_cost_fixed"],
        "inverter_replacement_labour": fixed["inverter_replacement_labour"],
    }


def replacement_booking_time(
    relative_years,
    year_fractions=None,
    has_replacement=None,
) -> np.ndarray:
    """Project time, in years from commissioning, at which replacements are booked.

    A battery replacement is a single transaction on the day the pack is
    swapped, not a flow spread over the year it falls in. Booking it at a
    calendar-year granularity is what makes the inflation and the discount
    disagree: inflating by ``(1 + i) ** (year - 1)`` values the outlay at the
    start of the year while discounting by ``(1 + d) ** year`` values it at
    the end, so neither matches the swap. This returns the instant both should
    use.

    Args:
        relative_years: 1-based projection years.
        year_fractions: Position of the swap within its year, in ``[0, 1]``.
            ``None`` or a non-finite entry falls back to
            :data:`DEFAULT_REPLACEMENT_YEAR_FRACTION`. Where a year holds more
            than one replacement, the caller supplies the cost-weighted mean
            instant; discounting is not linear in time, so that aggregate is
            exact only when the events share a year-fraction, which is
            adequate for the sub-annual pack lives it would take to reach it.
        has_replacement: Mask of years that carry a replacement. Years outside
            it return NaN.

    Returns:
        Array of project times. A swap 109 days into year 11 gives 10.299.
    """
    years = np.asarray(relative_years, dtype=float)
    if year_fractions is None:
        fractions = np.full(years.shape, np.nan, dtype=float)
    else:
        fractions = np.asarray(year_fractions, dtype=float)
    fractions = np.where(np.isfinite(fractions), fractions, DEFAULT_REPLACEMENT_YEAR_FRACTION)
    booked = years - 1.0 + fractions
    if has_replacement is None:
        return booked
    return np.where(np.asarray(has_replacement, dtype=bool), booked, np.nan)


def _discount_factor(discount_rate: float, years: Any) -> Any:
    """``1 / (1 + r) ** t`` for a number, an array or a Series of times ``years`` (years from t = 0)."""
    return 1 / ((1 + discount_rate) ** years)


def _booking_exponents(replacement_time: np.ndarray, relative_years) -> np.ndarray:
    """Fill the NaN of non-replacement years so the power is finite.

    Those years carry a zero outlay, so the exponent cannot reach the result;
    it only has to not be NaN.
    """
    years = np.asarray(relative_years, dtype=float)
    return np.where(np.isfinite(replacement_time), replacement_time, years)


def replacement_fraction_from_steps(replacement_steps, n_steps: int) -> float:
    """Mean within-year position of the interval ends where a pack was swapped.

    ``Battery_Replaced`` flags the last interval run by the old pack. The swap
    occurs at that interval's end, so the zero-based step index advances by
    one before it is divided by the year's step count. On an hourly year, the
    interval at index 2616 ends at step boundary 2617 of 8760.

    Returns:
        Fraction in ``(0, 1]``, or NaN when the year holds no replacement.
    """
    if len(replacement_steps) == 0 or n_steps <= 0:
        return float("nan")
    steps = np.asarray(replacement_steps, dtype=float)
    return float(np.mean((steps + 1.0) / float(n_steps)))


def _discount_annual_with_replacement(
    annual: np.ndarray,
    replacement: np.ndarray,
    discount_factors: np.ndarray,
    replacement_exponents: np.ndarray,
    discount_rate: float,
) -> np.ndarray:
    """Discount the annual system cost, taking the replacement from its own instant.

    Every other component is a flow spread over its year and keeps the
    year-end convention it has always had; the replacement is a single dated
    transaction, so it is pulled out, discounted from the swap, and added
    back.
    """
    replacement_discount = _discount_factor(discount_rate, replacement_exponents)
    return (annual - replacement) * discount_factors + replacement * replacement_discount


def _replacement_npv(replacement: np.ndarray, replacement_exponents: np.ndarray, discount_rate: float) -> float:
    """The replacement outlays discounted from their swap instants, as the system NPV counts them."""
    outlay = np.asarray(replacement, dtype=float)
    discount = _discount_factor(discount_rate, np.asarray(replacement_exponents, dtype=float))
    return float(np.sum(outlay * discount))


def _replacement_outlays_t0(counts: Any, each: float) -> np.ndarray:
    """``each`` summed once per replacement, for each entry of ``counts``.

    Summed one event at a time from 0.0, as the physics layer once added its
    per-event cost, so the totals are the same floats (ADR 0003 E4).
    """
    totals = []
    for count in np.asarray(counts, dtype=float):
        if count < 0 or count != np.floor(count):
            raise ValueError(f"a year's Replacements must be a whole non-negative count, got {count!r}")
        total = 0.0
        for _ in range(int(count)):
            total += each
        totals.append(total)
    return np.asarray(totals, dtype=float)


def replacement_total_t0(replacement_cost: Any) -> float:
    """The replacements at t = 0 prices, summed year by year as the projection loop once did.

    An explicit ``+=`` loop, not ``sum()``: from Python 3.12 the built-in sums
    floats with compensation, so its total would depend on the Python version.
    """
    total = 0.0
    for value in replacement_cost:
        total += float(value)
    return total


def _replacement_cost_each(costs: Dict[str, float], n_events: float) -> float:
    if "replacement_cost_each" in costs:
        return float(costs["replacement_cost_each"])
    if n_events > 0:
        raise ValueError(
            "costs has no 'replacement_cost_each', so the simulated battery replacements cannot be priced; "
            "build costs with calculate_costs, or set it from replacement_event_cost"
        )
    return 0.0


_CO2_COLUMNS = (
    "CO2_Avoided_Total_kg",
    "CO2_Avoided_SelfConsumed_kg",
    "CO2_Avoided_Total_Cumulative_kg",
    "CO2_Avoided_SelfConsumed_Cumulative_kg",
    "CO2_Avoided_CI_gCO2_kWh",
    "CO2_Avoided_CI_Type",
    "Average_Grid_CI_gCO2_kWh",
    "Marginal_Grid_CI_gCO2_kWh",
    "CO2_Avoided_Export_kg",
    "CO2_Avoided_Export_Cumulative_kg",
)


def _with_columns(frame: pd.DataFrame, columns: Mapping[str, Any]) -> pd.DataFrame:
    """``frame`` with ``columns`` set as by one assignment after the other, the new ones in one step.

    Each column pandas adds alone rebuilds the column index, which costs more
    than all the arithmetic on a few year rows. ``frame`` may be changed. A
    Series must have its index.
    """
    added = {}
    for name, values in columns.items():
        if name in frame.columns:
            frame[name] = values
        else:
            added[name] = values
    if not added:
        return frame
    block = pd.DataFrame(added, index=frame.index)
    block.columns.name = frame.columns.name
    out = pd.concat([frame, block], axis=1)
    if frame.columns.dtype == object:  # pandas 3 makes it a string index
        out.columns = out.columns.astype(object)
    out.attrs = frame.attrs
    return out


def price_year_rows(yearly_summary_df: pd.DataFrame, costs: Dict[str, float]) -> pd.DataFrame:
    """Add the year-1-price money columns to flat-priced year rows.

    ``Import_Cost`` is ``Import_kWh`` times the import price, ``Export_Revenue``
    ``Export_kWh`` times the export price, ``Baseline_Import_Cost`` the load
    bought without a system, and ``Fixed_Charge`` the daily charge for the
    simulated duration, ``Simulated_Hours / 24`` days.
    ``Baseline_Fixed_Charge``, the fixed charge without a system, is
    ``Fixed_Charge`` unless a reference tariff set it. A row with
    ``Billed_Days`` (a [period] window) is billed on those civil days instead,
    and a row without either is billed as a 365-day year. ``Replacement_Cost`` is
    the year's ``Replacements`` at ``costs["replacement_cost_each"]``, t = 0
    prices. Columns already present (TOU valuation sets them) are kept.
    The operation order is the one the projection used before these columns
    existed, so flat results are the same floats.
    """
    priced = yearly_summary_df.copy()
    if "Replacement_Cost" not in priced.columns:
        if "Replacements" in priced.columns:
            counts = pd.to_numeric(priced["Replacements"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            # Right after the count, where the year rows carried the money
            # before ledger schema 3.0, so the column order is unchanged.
            position = list(priced.columns).index("Replacements") + 1
        else:
            counts, position = np.zeros(len(priced)), len(priced.columns)
        each = _replacement_cost_each(costs, float(np.sum(counts)))
        priced.insert(position, "Replacement_Cost", _replacement_outlays_t0(counts, each))
    days: Any = priced["Simulated_Hours"].astype(float).fillna(8760.0) / 24 if "Simulated_Hours" in priced else 365
    if "Billed_Days" in priced:
        # A [period] window bills its civil days, whatever DST does to its hours.
        days = priced["Billed_Days"].astype(float).fillna(days)
    netted = priced.get("Netted_At_Meter_kWh", 0.0)
    computed = {
        "Import_Cost": lambda: (priced["Import_kWh"] - netted) * costs["electricity_cost"],
        "Export_Revenue": lambda: (priced["Export_kWh"] - netted) * costs["electricity_sold_cost"],
        "Fixed_Charge": lambda: days * costs["daily_power_cost"],
        "Baseline_Import_Cost": lambda: (
            priced.get("Site_Baseline_Grid_Import_kWh", priced["Load_kWh"]) * costs["electricity_cost"]
        ),
        # After Fixed_Charge: without a reference tariff the household pays
        # the same fixed charge with or without the system.
        "Baseline_Fixed_Charge": lambda: added["Fixed_Charge"] if "Fixed_Charge" in added else priced["Fixed_Charge"],
    }
    added: Dict[str, Any] = {}
    for column, value in computed.items():
        if column not in priced.columns:
            added[column] = value()
    return _with_columns(priced, added)


def _grid_shift_kwh(yearly: pd.DataFrame) -> Optional[np.ndarray]:
    """Per year, grid-origin battery delivery minus grid-charge import (ADR 0002 A10).

    None when the year rows carry no grid-charge columns, so emissions keep
    their old arithmetic exactly.
    """
    columns = ("Grid_Origin_Battery_AC_Load_kWh", "Grid_AC_To_Battery_kWh")
    if not all(column in yearly.columns for column in columns):
        return None
    return (yearly[columns[0]] - yearly[columns[1]]).to_numpy(dtype=float)


def resolve_escalation_rates(
    inflation_rate: float, import_price_escalation: Optional[float] = None, om_escalation: Optional[float] = None
) -> Dict[str, float]:
    """The escalation rate of each flow (ADR 0003 E2).

    Import energy and the fixed charge escalate at ``import_price_escalation``
    and O&M at ``om_escalation``; either left as None inherits
    ``inflation_rate``, today's single escalator.
    """
    return {
        "import_price_escalation": inflation_rate if import_price_escalation is None else import_price_escalation,
        "om_escalation": inflation_rate if om_escalation is None else om_escalation,
    }


def projection_rates_record(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The rates and the inverter life a projection used, for provenance (ADR 0003 E1, E2, E15).

    All rates are nominal annual rates. ``real_discount_rate`` is the discount rate
    net of general inflation, ``(1 + d) / (1 + inflation) - 1``; BREOS records
    the rates it used, not whether the user meant a nominal or real study.
    """
    rates = resolve_escalation_rates(
        cfg["inflation_rate"], cfg.get("import_price_escalation"), cfg.get("om_escalation")
    )
    lifetime = cfg.get("inverter_lifetime_years", DEFAULT_INVERTER_LIFETIME_YEARS)
    return {
        "basis": "nominal",
        "inflation_rate": float(cfg["inflation_rate"]),
        "import_price_escalation": float(rates["import_price_escalation"]),
        "export_price_escalation": float(cfg["sell_price_inflation"]),
        "om_escalation": float(rates["om_escalation"]),
        "replacement_cost_learning": float(cfg.get("replacement_cost_learning", 0.0)),
        "discount_rate": float(cfg["discount_rate"]),
        "real_discount_rate": (1 + cfg["discount_rate"]) / (1 + cfg["inflation_rate"]) - 1,
        # A plain int for the JSON of the result: the config keeps 12.0 or a NumPy integer as given.
        "inverter_lifetime_years": lifetime if isinstance(lifetime, str) else int(lifetime),
        **({"export_tax": asdict(ExportTax(**cfg["export_tax"]))} if cfg.get("export_tax") else {}),
    }


def inverter_replacement_years(lifetime_years: Union[int, str], horizon_years: int) -> list[int]:
    """The project years at whose end an inverter is replaced (ADR 0003 E15).

    One swap every ``lifetime_years``, whole years, while at least one project
    year is left for the new inverter: 15 and 20 years give ``[15]``, 15 and
    15 years give ``[]``. ``"never"`` gives ``[]``.
    """
    if lifetime_years == NEVER_REPLACED:
        return []
    if isinstance(lifetime_years, (bool, str)) or lifetime_years != int(lifetime_years) or lifetime_years < 1:
        raise ValueError(f"an inverter lifetime must be whole years, at least 1, or 'never', got {lifetime_years!r}")
    return list(range(int(lifetime_years), int(horizon_years), int(lifetime_years)))


def _inverter_outlays_t0(
    year_rows: pd.DataFrame,
    costs: Mapping[str, float],
    lifetimes: InverterLifetimes,
    battery_inverter_lifetime: Union[int, str, None],
) -> Tuple[np.ndarray, int]:
    """:func:`_inverter_swaps_t0` of a frame of year rows."""
    hours = None
    if battery_inverter_lifetime is not None and "Battery_In_Service_Hours" in year_rows.columns:
        hours = pd.to_numeric(year_rows["Battery_In_Service_Hours"], errors="coerce").fillna(0.0).to_numpy()
    return _inverter_swaps_t0(
        len(year_rows), costs, lifetimes, battery_inverter_lifetime, battery_in_service_hours=hours
    )


def _inverter_swaps_t0(
    n_years: int,
    costs: Mapping[str, float],
    lifetimes: InverterLifetimes,
    battery_inverter_lifetime: Union[int, str, None],
    *,
    battery_in_service_hours: Optional[np.ndarray],
) -> Tuple[np.ndarray, int]:
    """Each year's inverter replacements at t = 0 prices, and how many there are (ADR 0003 E15)."""
    several = isinstance(lifetimes, Sequence) and not isinstance(lifetimes, str)
    shares: list[Tuple[float, Any]] = list(cast(Sequence, lifetimes)) if several else [(1.0, lifetimes)]
    parts = np.array([share for share, _ in shares], dtype=float)
    if not (np.all(parts >= 0.0) and np.isclose(parts.sum(), 1.0)):
        raise ValueError(f"the inverters' shares of the cost must be non-negative and sum to 1, got {parts.tolist()}")
    inverter_cost, battery_inverter_cost = costs.get("inverter_cost", 0.0), costs.get("battery_inverter_cost", 0.0)
    fixed, labour = costs.get("inverter_cost_fixed", 0.0), costs.get("inverter_replacement_labour", 0.0)
    # A costs dictionary built by hand has an inverter where it gives a price.
    count = int(costs.get("inverter_count", len(shares) if inverter_cost > 0.0 else 0))
    if several and count not in (0, len(shares)) and (fixed or labour):
        raise ValueError(f"{len(shares)} inverter lifetimes are given for the {count} inverters that costs prices")
    # Each inverter pays its share of the price per kW, a fixed price and its
    # labour. One lifetime is that of every inverter.
    each = min(count, 1) if several else count
    by_size = inverter_cost - count * fixed
    bought = [
        (each, share * by_size + each * (fixed + labour), inverter_replacement_years(life, n_years))
        for share, life in shares
    ]
    if battery_inverter_lifetime is not None:
        years = inverter_replacement_years(battery_inverter_lifetime, n_years)
        if battery_in_service_hours is not None:
            # No new inverter for a battery that a retirement has switched off.
            years = [year for year in years if battery_in_service_hours[year] > 0.0]
        battery_count = int(costs.get("battery_inverter_count", battery_inverter_cost > 0.0))
        bought.append((battery_count, battery_inverter_cost + battery_count * labour, years))
    outlays, swaps = np.zeros(n_years), 0
    for number, cost, years in bought:
        if number and cost > 0.0:
            swaps += number * len(years)
            for year in years:
                outlays[year - 1] += cost
    return outlays, swaps


def _replacement_outlay(base: np.ndarray, exponents: np.ndarray, inflation_rate: float, learning: float) -> np.ndarray:
    """``C0 × (1 + inflation)^t × (1 − learning)^t`` at each swap instant ``t`` (ADR 0003 E2)."""
    outlay = base * (1 + inflation_rate) ** exponents
    # Without learning, skipping the factor keeps the floats of plain inflation.
    return outlay if learning == 0.0 else outlay * (1 - learning) ** exponents


def _replacement_outlays(
    replacement_base: np.ndarray,
    replacements: np.ndarray,
    costs: Mapping[str, float],
    exponents: np.ndarray,
    inflation_rate: float,
    learning: float,
) -> np.ndarray:
    """Each year's battery replacements, ``replacement_base`` at t = 0 prices, as they are paid at ``exponents``."""
    # Learning is the pack's: an inverter swapped with it and the fixed part keep
    # their price. A Replacement_Cost the caller supplied is one whole price, as a
    # configured one is, so only the calculated price has parts to set aside.
    calculated = np.isclose(replacement_base, replacements * costs.get("replacement_cost_each", 0.0), rtol=1e-9)
    beside_pack = costs.get("replacement_inverter_cost_each", 0.0) + costs.get("replacement_fixed_cost_each", 0.0)
    kept_base = np.where(calculated, replacements * beside_pack, 0.0)
    return _replacement_outlay(replacement_base - kept_base, exponents, inflation_rate, learning) + _replacement_outlay(
        kept_base, exponents, inflation_rate, 0.0
    )


@dataclass(frozen=True)
class TerminalHealthCredit:
    """An accounting sensitivity beside the unadjusted NPV (ADR 0003 E10)."""

    nominal: float
    npv: float
    adjusted_npv: float
    provenance: Dict[str, Any]


def terminal_health_credit(
    *,
    final_soh_fraction: Optional[float],
    threshold: float,
    replacement_cost_each: float,
    inflation_rate: float,
    replacement_cost_learning: float,
    discount_rate: float,
    horizon_years: int,
    npv_savings: float,
    allow_terminal_replacement: bool,
    replacement_health: float = 1.0,
    enable_replacement: bool = True,
    replacement_min_remaining_years: float = 0.0,
    skipped_replacement_action: str = "keep",
) -> TerminalHealthCredit:
    """Credit the installed pack's capacity health above its physical EOL threshold.

    ``None`` health denotes no battery. ``replacement_health`` is the health at
    which ``replacement_cost_each`` buys a pack: a pack at least that healthy
    is worth the full price. The full pack is priced as a replacement
    booked at exactly t = T, with the outlay routine's t = 0 price convention,
    and discounted from that instant. No cashflow or replacement is changed.
    Capacity health omits resistance-related limits; this is not resale value.
    A pack kept or retired below its threshold (ADR 0003 E11, E12), for
    instance with ``enable_replacement`` off, has no health above it, so it
    earns no credit.
    """
    inputs = {
        "threshold": threshold,
        "replacement_cost_each": replacement_cost_each,
        "inflation_rate": inflation_rate,
        "replacement_cost_learning": replacement_cost_learning,
        "discount_rate": discount_rate,
        "horizon_years": horizon_years,
        "npv_savings": npv_savings,
        "replacement_health": replacement_health,
    }
    if final_soh_fraction is not None:
        inputs["final_soh_fraction"] = final_soh_fraction
    for name, value in inputs.items():
        if not np.isfinite(value):
            raise ValueError(f"terminal health credit: {name} must be finite")
    if not 0 <= threshold < 1:
        raise ValueError("terminal health credit: threshold must be at least 0 and below 1")
    if not threshold < replacement_health <= 1:
        raise ValueError("terminal health credit: replacement_health must be above the threshold and at most 1")
    if replacement_cost_each < 0 or horizon_years < 1:
        raise ValueError("terminal health credit: price must be non-negative and horizon at least 1")
    if inflation_rate <= -1 or discount_rate <= -1 or not 0 <= replacement_cost_learning < 1:
        raise ValueError("terminal health credit: invalid escalation, learning or discount rate")
    fraction = (
        float(np.clip((final_soh_fraction - threshold) / (replacement_health - threshold), 0, 1))
        if final_soh_fraction is not None
        else 0.0
    )
    full_price = float(
        _replacement_outlay(
            np.array([replacement_cost_each]),
            np.array([horizon_years], dtype=float),
            inflation_rate,
            replacement_cost_learning,
        )[0]
    )
    nominal = full_price * fraction
    # Reuse replacement discounting at t = T, also the year-T convention.
    npv = _replacement_npv(np.array([nominal]), np.array([horizon_years]), discount_rate)
    adjusted = npv_savings + npv
    if not all(np.isfinite(value) for value in (full_price, nominal, npv, adjusted)):
        raise ValueError("terminal health credit: valuation must be finite")
    return TerminalHealthCredit(
        nominal=nominal,
        npv=npv,
        adjusted_npv=adjusted,
        provenance={
            "basis": "battery_health_fraction",
            "formula_version": "1.0",
            **(
                {"formula": "clip((h - h*) / (1 - h*), 0, 1)"}
                if replacement_health == 1
                else {
                    "formula": "clip((h - h*) / (h_r - h*), 0, 1)",
                    "replacement_health": replacement_health,
                }
            ),
            "final_soh_fraction": final_soh_fraction,
            "threshold": threshold,
            "health_fraction": fraction,
            "price_basis": "full_replacement_pack_t0_prices",
            "replacement_cost_each_t0_prices": replacement_cost_each,
            "replacement_pack_price_year_t": full_price,
            "inflation_rate": inflation_rate,
            "replacement_cost_learning": replacement_cost_learning,
            "discount_rate": discount_rate,
            "horizon_years": horizon_years,
            "booking_time_years": horizon_years,
            "timing": "end_of_horizon_after_degradation_and_replacement",
            "replacement_policy": {
                "enable_replacement": enable_replacement,
                "allow_terminal_replacement": allow_terminal_replacement,
                "replacement_min_remaining_years": replacement_min_remaining_years,
                "skipped_replacement_action": skipped_replacement_action,
            },
        },
    )


# Column order of a cost projection. Columns a stage does not produce (CO2
# without emissions) are left out; any other column a caller added to the
# cashflows follows, in its own order.
COST_PROJECTION_COLUMNS = (
    "Year",
    "Load_kWh",
    "Cost_No_Sys_Annual",
    "Cost_No_Sys_Cumulative",
    "Cost_No_Sys_Import",
    "Cost_No_Sys_Fixed_Charge",
    "Cost_No_Sys_Network_Charge",
    "Cost_No_Sys_Network_Credit",
    "PV_Production_kWh",
    "Export_kWh",
    "Degradation_Factor",
    "Cost_Import",
    "Revenue_Export",
    "Cost_Export_Tax",
    "Cost_Operation",
    "Cost_Daily",
    "Cost_Network_Charge",
    "Cost_Network_Credit",
    "Replacement_Time_Years",
    "Cost_Replacement",
    "Cost_Inverter_Replacement",
    "Cost_System_Annual",
    "Cost_System_Cumulative",
    "Cost_No_Sys_Annual_NPV",
    "Cost_System_Annual_NPV",
    "Cost_No_Sys_Cumulative_NPV",
    "Cost_System_Cumulative_NPV",
    "Savings_Cumulative",
    "Savings_Cumulative_NPV",
)


def _validated_year_rows(yearly_summary_df: pd.DataFrame, num_years: int) -> pd.DataFrame:
    """The year rows ordered by their ``Year`` labels, which must be exactly 1 through ``num_years``."""
    expected_years = pd.Index(range(1, num_years + 1), name="Year")
    numeric_years = pd.to_numeric(yearly_summary_df["Year"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric_years).all() or not np.equal(numeric_years, np.floor(numeric_years)).all():
        raise ValueError("yearly_summary_df Year values must be finite integers")

    yearly_index = pd.Index(numeric_years.astype(int), name="Year")
    if yearly_index.has_duplicates:
        raise ValueError("yearly_summary_df Year values must be unique")
    if not yearly_index.difference(expected_years).empty or not expected_years.difference(yearly_index).empty:
        raise ValueError(f"yearly_summary_df Year values must cover exactly 1 through {num_years}")

    # Reorder the rows by their validated year labels so each financial row
    # stays attached to the simulation year it describes.
    rows = yearly_summary_df.drop(columns="Year")
    rows.index = yearly_index
    rows = rows.reindex(expected_years)
    rows.insert(0, "Year", expected_years)
    return rows.reset_index(drop=True)


def _values(frame: pd.DataFrame, column: str) -> np.ndarray:
    """A column's numbers as a numpy array, floats in double precision; a missing value is NaN."""
    series = frame[column]
    if pd.api.types.is_float_dtype(series.dtype):
        return series.to_numpy(dtype=float, na_value=np.nan)
    if isinstance(series.dtype, np.dtype) and series.dtype != object:
        return series.to_numpy()
    return pd.to_numeric(series.astype(object).where(series.notna(), np.nan)).to_numpy()


@dataclass(frozen=True)
class ExportTax:
    """A yearly tax on what a system earns with its export (ADR 0003 E19).

    ``rate`` is the tax on one unit of taxable income, from 0 (excluded) to 1.
    The first ``free_income`` of each year, in the currency of the run and not
    adjusted for inflation, pays nothing.
    """

    rate: float
    free_income: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.rate <= 1.0:
            raise ValueError(f"export_tax.rate must be above 0 and at most 1, got {self.rate}")
        if not (np.isfinite(self.free_income) and self.free_income >= 0.0):
            raise ValueError(f"export_tax.free_income must be a finite number, at least 0, got {self.free_income}")

    def of(self, income: np.ndarray) -> np.ndarray:
        """The tax on each year's ``income``, at the prices of that year."""
        return self.rate * np.maximum(income - self.free_income, 0.0)


class PriceFactors(NamedTuple):
    """Factors on the escalated prices, one for each project year.

    ``imports`` multiplies what follows the import price: imported energy, the
    fixed charge and the network credit, for the household with the system and
    the one without it. ``exports`` multiplies the export revenue.
    """

    imports: np.ndarray
    exports: np.ndarray


class CostFactors(NamedTuple):
    """Factors on the investment of day one and on the yearly operation cost."""

    investment: float = 1.0
    operation: float = 1.0

    def apply(self, costs: Mapping[str, Any]) -> Dict[str, Any]:
        """``costs``, as :func:`calculate_costs` returns them, with both factors."""
        return {
            **costs,
            "total_initial_cost": costs["total_initial_cost"] * self.investment,
            "annual_operation_cost": costs["annual_operation_cost"] * self.operation,
        }


def value_year_rows(
    year_rows: pd.DataFrame,
    costs: Dict[str, float],
    *,
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    sell_price_inflation: float = 0.0,
    import_price_escalation: Optional[float] = None,
    om_escalation: Optional[float] = None,
    replacement_cost_learning: float = 0.0,
    baseline_import_price_escalation: Optional[float] = None,
    inverter_lifetime_years: InverterLifetimes = DEFAULT_INVERTER_LIFETIME_YEARS,
    battery_inverter_lifetime_years: Union[int, str, None] = None,
    price_factors: Optional[PriceFactors] = None,
    export_tax: Optional[ExportTax] = None,
) -> pd.DataFrame:
    """Turn priced year rows into each year's component cashflows (the valuation stage).

    ``year_rows`` are rows 1 through N, in order, carrying the year-1-price
    money of :func:`price_year_rows`. Energy, fixed-charge and O&M flows are
    escalated from year-1 prices; each replacement is priced at t = 0 and
    inflated to its swap instant, ``Replacement_Time_Years``.
    ``replacement_cost_learning`` lowers the pack's price, not the fixed part
    of a replacement, ``costs["replacement_fixed_cost_each"]``, nor that of an
    AC-coupled battery's inverter, ``costs["replacement_inverter_cost_each"]``.
    A ``Replacement_Cost`` other than the calculated one is a whole price.
    The no-system cost, ``Baseline_Import_Cost`` plus ``Baseline_Fixed_Charge``,
    escalates at ``baseline_import_price_escalation``, a reference tariff's;
    None uses the import escalation. Nothing is discounted here.
    ``attrs["total_replacement_cost"]`` is the replacements at t = 0 prices.

    ``costs["inverter_cost"]``, the PV or hybrid inverter, is paid again at
    the end of each year of :func:`inverter_replacement_years`, inflated to
    it, in ``Cost_Inverter_Replacement``; ``attrs["inverter_replacements"]``
    counts the swaps and ``attrs["total_inverter_replacement_cost"]`` is
    their cost at t = 0 prices. ``inverter_lifetime_years`` can give each of
    several inverters its ``(share of the AC rating, lifetime)``.
    ``battery_inverter_lifetime_years`` adds ``costs["battery_inverter_cost"]``
    on its own schedule, while the battery is in service; None leaves that
    inverter to the battery replacements.

    Rows with an annual network credit (ADR 0002 A15) carry each credit and
    its cap basis, the eligible network charges, at year-1 prices:
    ``Network_Credit`` and ``Network_Charge`` for the system household,
    ``Baseline_Network_Credit`` and ``Baseline_Network_Charge`` for the
    no-system one. Each escalates with its household's import prices and is
    subtracted from its yearly cost, ``Cost_System_Annual`` or
    ``Cost_No_Sys_Annual``. Rows without them value as before, bit for bit.

    ``price_factors`` multiplies the escalated prices of each year; see
    :class:`PriceFactors`. ``export_tax`` adds ``Cost_Export_Tax``, the tax on
    the year's ``Revenue_Export``, to the yearly cost of the system.
    """

    # Arrays until the frame at the end: a pandas column costs far more than its few values.
    years = _values(year_rows, "Year")
    rates = resolve_escalation_rates(inflation_rate, import_price_escalation, om_escalation)
    inflation_factors = (1 + rates["import_price_escalation"]) ** (years - 1)
    baseline_factors = (
        inflation_factors
        if baseline_import_price_escalation is None
        else (1 + baseline_import_price_escalation) ** (years - 1)
    )
    om_factors = (1 + rates["om_escalation"]) ** (years - 1)
    sell_inflation_factors = (1 + sell_price_inflation) ** (years - 1)
    if price_factors is not None:
        # Both households buy in one market.
        inflation_factors = inflation_factors * price_factors.imports
        baseline_factors = baseline_factors * price_factors.imports
        sell_inflation_factors = sell_inflation_factors * price_factors.exports

    flows: Dict[str, Any] = {"Year": years}
    if "Load_kWh" in year_rows.columns:
        flows["Load_kWh"] = year_rows["Load_kWh"]
    # Summed before escalating, as the no-system cost always was, so a run
    # without a reference tariff gives the same floats.
    flows["Cost_No_Sys_Annual"] = (
        _values(year_rows, "Baseline_Import_Cost") + _values(year_rows, "Baseline_Fixed_Charge")
    ) * baseline_factors
    flows["Cost_No_Sys_Import"] = _values(year_rows, "Baseline_Import_Cost") * baseline_factors
    flows["Cost_No_Sys_Fixed_Charge"] = _values(year_rows, "Baseline_Fixed_Charge") * baseline_factors
    if "Baseline_Network_Credit" in year_rows.columns:
        flows["Cost_No_Sys_Network_Charge"] = _values(year_rows, "Baseline_Network_Charge") * baseline_factors
        flows["Cost_No_Sys_Network_Credit"] = _values(year_rows, "Baseline_Network_Credit") * baseline_factors
        flows["Cost_No_Sys_Annual"] = flows["Cost_No_Sys_Annual"] - flows["Cost_No_Sys_Network_Credit"]
    flows["PV_Production_kWh"] = year_rows["PV_Production_kWh"]
    flows["Export_kWh"] = year_rows["Export_kWh"]
    flows["Degradation_Factor"] = year_rows["PV_Degradation_Factor"]
    flows["Cost_Import"] = _values(year_rows, "Import_Cost") * inflation_factors
    flows["Revenue_Export"] = _values(year_rows, "Export_Revenue") * sell_inflation_factors
    flows["Cost_Operation"] = costs["annual_operation_cost"] * om_factors
    flows["Cost_Daily"] = _values(year_rows, "Fixed_Charge") * inflation_factors
    if "Network_Credit" in year_rows.columns:
        flows["Cost_Network_Charge"] = _values(year_rows, "Network_Charge") * inflation_factors
        flows["Cost_Network_Credit"] = _values(year_rows, "Network_Credit") * inflation_factors

    # The replacement outlay is booked at the instant the pack is swapped:
    # inflated to it here and discounted from it later. The annual flows
    # keep the year-end convention.
    replacement_base = pd.to_numeric(year_rows["Replacement_Cost"], errors="coerce").fillna(0.0).to_numpy()
    replacements = (
        pd.to_numeric(year_rows["Replacements"], errors="coerce").fillna(0.0).to_numpy()
        if "Replacements" in year_rows.columns
        else np.zeros(len(year_rows))
    )
    replacement_time = replacement_booking_time(
        years.astype(float),
        (
            pd.to_numeric(year_rows["Replacement_Year_Fraction"], errors="coerce").to_numpy()
            if "Replacement_Year_Fraction" in year_rows.columns
            else None
        ),
        # A year with a swap, priced or free: a free swap still has an instant.
        (replacement_base > 0.0) | (replacements > 0.0),
    )
    flows["Replacement_Time_Years"] = replacement_time
    replacement_exponents = _booking_exponents(replacement_time, years.astype(float))
    flows["Cost_Replacement"] = _replacement_outlays(
        replacement_base, replacements, costs, replacement_exponents, inflation_rate, replacement_cost_learning
    )
    # At a year end, so it is discounted with the year's other flows.
    inverter_outlays, swaps = _inverter_outlays_t0(
        year_rows, costs, inverter_lifetime_years, battery_inverter_lifetime_years
    )
    flows["Cost_Inverter_Replacement"] = inverter_outlays * (1 + inflation_rate) ** years
    flows["Cost_System_Annual"] = (
        flows["Cost_Import"]
        - flows["Revenue_Export"]
        + flows["Cost_Operation"]
        + flows["Cost_Daily"]
        + flows["Cost_Replacement"]
        + flows["Cost_Inverter_Replacement"]
    )
    if "Cost_Network_Credit" in flows:
        flows["Cost_System_Annual"] = flows["Cost_System_Annual"] - flows["Cost_Network_Credit"]
    if export_tax is not None:
        flows["Cost_Export_Tax"] = export_tax.of(flows["Revenue_Export"])
        flows["Cost_System_Annual"] = flows["Cost_System_Annual"] + flows["Cost_Export_Tax"]
    frame = pd.DataFrame(flows, index=year_rows.index)
    frame.attrs["total_replacement_cost"] = replacement_total_t0(replacement_base)
    frame.attrs["inverter_replacements"] = swaps
    frame.attrs["total_inverter_replacement_cost"] = float(inverter_outlays.sum())
    return frame


def discount_cashflows(
    flows: pd.DataFrame,
    *,
    total_investment: float,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    currency: str = DEFAULT_CURRENCY,
) -> pd.DataFrame:
    """Accumulate and discount component cashflows, and compute the metrics (the discounting stage).

    ``flows`` is the output of :func:`value_year_rows`. Annual flows are
    discounted at year end, a replacement from its swap instant. Adds the
    cumulative, NPV and savings columns and sets ``attrs``: ``currency``,
    ``total_investment``, ``discount_rate``, ``payback_year``, ``final_npv_savings``,
    ``replacement_cost_npv``, the totals of :func:`value_year_rows` and
    ``lcoe_per_kwh``, the one LCOE every runner reports.
    """
    years = _values(flows, "Year")
    no_system = _values(flows, "Cost_No_Sys_Annual")
    system = _values(flows, "Cost_System_Annual")
    replacement = _values(flows, "Cost_Replacement").astype(float)
    discount_factors = _discount_factor(discount_rate, years)
    replacement_exponents = _booking_exponents(_values(flows, "Replacement_Time_Years").astype(float), years)

    added = {
        "Cost_No_Sys_Cumulative": no_system.cumsum(),
        "Cost_System_Cumulative": total_investment + system.cumsum(),
        "Cost_No_Sys_Annual_NPV": no_system * discount_factors,
        "Cost_System_Annual_NPV": _discount_annual_with_replacement(
            system, replacement, discount_factors, replacement_exponents, discount_rate
        ),
    }
    added["Cost_No_Sys_Cumulative_NPV"] = added["Cost_No_Sys_Annual_NPV"].cumsum()
    added["Cost_System_Cumulative_NPV"] = total_investment + added["Cost_System_Annual_NPV"].cumsum()
    added["Savings_Cumulative"] = added["Cost_No_Sys_Cumulative"] - added["Cost_System_Cumulative"]
    added["Savings_Cumulative_NPV"] = added["Cost_No_Sys_Cumulative_NPV"] - added["Cost_System_Cumulative_NPV"]
    proj = pd.DataFrame(
        {
            column: added[column] if column in added else flows[column]
            for column in COST_PROJECTION_COLUMNS
            if column in added or column in flows.columns
        },
        index=flows.index,
    )
    extra = flows.loc[:, ~flows.columns.isin(COST_PROJECTION_COLUMNS)]
    if extra.shape[1]:
        proj = pd.concat([proj, extra], axis=1)
    proj.columns.name = flows.columns.name

    proj.attrs = deepcopy(flows.attrs)
    proj.attrs["currency"] = currency
    proj.attrs["total_investment"] = total_investment
    proj.attrs["discount_rate"] = discount_rate
    proj.attrs["payback_year"] = find_payback_year(proj)
    proj.attrs["final_npv_savings"] = added["Savings_Cumulative_NPV"][-1]
    proj.attrs["replacement_cost_npv"] = _replacement_npv(replacement, replacement_exponents, discount_rate)
    proj.attrs["lcoe_per_kwh"] = calculate_lcoe_from_projection(
        proj, total_investment=total_investment, discount_rate=discount_rate
    )
    return proj


def add_co2_projection(proj: pd.DataFrame, year_rows: pd.DataFrame, emissions_params) -> None:
    """Add each year's avoided CO2 to a cost projection, in place (the emissions stage)."""
    co2 = _co2_columns(proj, year_rows, emissions_params)
    for column in _CO2_COLUMNS:
        proj[column] = co2[column].values
    proj.attrs.update(_lifetime_co2(co2))


def _lifetime_co2(co2: pd.DataFrame) -> Dict[str, float]:
    return {
        "lifetime_co2_avoided_total_kg": float(co2["CO2_Avoided_Total_Cumulative_kg"].iloc[-1]),
        "lifetime_co2_avoided_self_consumed_kg": float(co2["CO2_Avoided_SelfConsumed_Cumulative_kg"].iloc[-1]),
        "lifetime_co2_avoided_export_kg": float(co2["CO2_Avoided_Export_Cumulative_kg"].iloc[-1]),
    }


def _co2_columns(proj: pd.DataFrame, year_rows: pd.DataFrame, emissions_params) -> pd.DataFrame:
    """The :data:`_CO2_COLUMNS` of a cost projection's years.

    Use avoided purchases on a full ledger. This includes grid-supplied
    inverter night draw and excludes energy from an unattributed initial
    battery charge. Partial ledgers retain the generation-based calculation.
    Import and export that offset each other in a step (``Netted_At_Meter_kWh``)
    never cross the meter, so both are net here, as on the bill.
    """
    from breos.emissions import calculate_co2_projection

    netted = year_rows["Netted_At_Meter_kWh"].to_numpy() if "Netted_At_Meter_kWh" in year_rows else 0.0
    household = {}
    baseline = "Load_kWh"
    if "Baseline_Import_kWh" in year_rows:
        baseline = "Baseline_Import_kWh"
    elif "Site_Baseline_Grid_Import_kWh" in year_rows:
        baseline = "Site_Baseline_Grid_Import_kWh"
    # A vehicle's import is valued against its reference household only.
    # Without that baseline, the house-only baselines would credit vehicle charging.
    raw_vehicle = "Grid_AC_To_Vehicle_kWh" in year_rows and baseline != "Baseline_Import_kWh"
    if not raw_vehicle and {
        baseline,
        "Import_kWh",
        "Battery_AC_To_Load_kWh",
        "PV_Origin_Battery_AC_Load_kWh",
        "Grid_Origin_Battery_AC_Load_kWh",
    }.issubset(year_rows):
        vehicle = baseline == "Baseline_Import_kWh"
        zeros = np.zeros(len(year_rows))
        household = {
            "yearly_baseline_import_kwh": year_rows[baseline].to_numpy(),
            "yearly_baseline_away_kwh": year_rows["Baseline_Away_kWh"].to_numpy() if vehicle else zeros,
            "yearly_import_kwh": year_rows["Import_kWh"].to_numpy() - netted,
            "yearly_away_kwh": year_rows["Vehicle_Away_Charge_Purchased_kWh"].to_numpy() if vehicle else zeros,
            "yearly_unattributed_battery_kwh": (
                year_rows["Battery_AC_To_Load_kWh"]
                - year_rows["PV_Origin_Battery_AC_Load_kWh"]
                - year_rows["Grid_Origin_Battery_AC_Load_kWh"]
            ).to_numpy(),
        }
    pv_export = None
    if not household and "PV_Export_kWh" in year_rows:
        pv_export = year_rows["PV_Export_kWh"].to_numpy(copy=True)
        for source in ("Battery", "Vehicle"):
            column = f"PV_Origin_{source}_AC_Export_kWh"
            if column in year_rows:
                pv_export += year_rows[column].to_numpy()
        # Each export source loses its proportional share of the offset, as on the bill.
        export = year_rows["Export_kWh"].to_numpy()
        pv_export = pv_export * np.divide(export - netted, export, out=np.ones(len(export)), where=export > 0.0)
    return calculate_co2_projection(
        proj["PV_Production_kWh"].to_numpy(),
        proj["Export_kWh"].to_numpy() - netted,
        emissions_params,
        None if household else _grid_shift_kwh(year_rows),
        yearly_pv_export_kwh=pv_export,
        **household,
    )


def _recorded_currency(frame: pd.DataFrame) -> Optional[str]:
    """The currency a frame records: ``attrs["currency"]``, else its ``currency`` column, else None.

    BREOS writes a ``currency`` column into the CSVs it saves, since a CSV
    keeps no attrs; a column that names more than one currency raises.
    """
    if frame.attrs.get("currency") is not None:
        return str(frame.attrs["currency"])
    if "currency" not in frame.columns:
        return None
    codes = sorted({str(code) for code in frame["currency"].dropna()})
    if len(codes) > 1:
        raise ValueError(f"The input's currency column names several currencies ({', '.join(codes)}); keep them apart")
    return codes[0] if codes else None


def write_cost_projection(proj: pd.DataFrame, results_directory: str, scenario_name: str = "") -> str:
    """Write a cost projection to ``cost_projection[_<scenario>].csv`` in ``results_directory``; return the path.

    The ``currency`` column names the currency the frame records
    (``attrs["currency"]``, else its own ``currency`` column); a frame that
    records none is written without one.
    """
    import os

    os.makedirs(results_directory, exist_ok=True)
    suffix = f"_{scenario_name}" if scenario_name else ""
    path = f"{results_directory}/cost_projection{suffix}.csv"
    # A CSV keeps no attrs, so each row names the currency of its money.
    currency = _recorded_currency(proj)
    (proj if currency is None else proj.assign(currency=currency)).to_csv(path, index=False)
    return path


def cost_analysis_projection(
    yearly_summary_df: pd.DataFrame,
    costs: Dict[str, float],
    num_years: int = 20,
    inflation_rate: float = DEFAULT_INFLATION_RATE,
    sell_price_inflation: float = 0.0,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    *,
    results_directory: Optional[str] = None,
    scenario_name: str = "",
    emissions_params=None,
    currency: str = DEFAULT_CURRENCY,
    import_price_escalation: Optional[float] = None,
    om_escalation: Optional[float] = None,
    replacement_cost_learning: float = 0.0,
    baseline_import_price_escalation: Optional[float] = None,
    inverter_lifetime_years: InverterLifetimes = DEFAULT_INVERTER_LIFETIME_YEARS,
    battery_inverter_lifetime_years: Union[int, str, None] = None,
    price_factors: Optional[PriceFactors] = None,
    export_tax: Optional[ExportTax] = None,
) -> pd.DataFrame:
    """
    Perform multi-year cost projection analysis from simulated year rows.

    Includes inflation and the discount rate; PV degradation is already in
    the simulated rows. The work runs in four stages, each also public:
    :func:`price_year_rows` and :func:`value_year_rows` turn energy into
    component cashflows, :func:`discount_cashflows` discounts them and
    computes the metrics, :func:`add_co2_projection` adds avoided emissions,
    and :func:`write_cost_projection` writes the file.

    Args:
        yearly_summary_df: One row per simulated project year, with ``Year``
            1 through ``num_years``, ``PV_Production_kWh``, ``Import_kWh``,
            ``Export_kWh``, etc., as the App, Monte Carlo and the optimizer
            produce them. Each year's ``Replacements`` are priced at
            ``costs["replacement_cost_each"]`` unless the rows already carry
            ``Replacement_Cost``.
        costs: Dictionary with cost parameters (from calculate_costs())
        num_years: Number of years to project
        inflation_rate: General annual inflation. Import energy, the fixed
            charge and O&M escalate at it unless their own rate is given,
            and replacement prices always inflate at it.
        sell_price_inflation: Annual escalation of the export price
        discount_rate: Nominal discount rate for NPV calculations
        results_directory: Optional directory to save results
        scenario_name: Optional name suffix for saved files
        emissions_params: Optional :class:`~breos.emissions.EmissionsParams`;
            when given, the avoided-emissions columns are added.
        currency: The currency every money input is in. BREOS does not
            convert; it is recorded as ``attrs["currency"]`` for labels.
        baseline_import_price_escalation: Annual escalation of the
            no-system cost, a reference tariff's; None uses the import
            escalation.
        inverter_lifetime_years: Whole years after which the PV or hybrid
            inverter, ``costs["inverter_cost"]``, is bought again, or
            ``"never"``; see :func:`inverter_replacement_years`. With several
            inverters, a ``(share of the AC rating, lifetime)`` for each.
        battery_inverter_lifetime_years: The same for an AC-coupled battery's
            inverter, ``costs["battery_inverter_cost"]``. Build ``costs`` with
            ``battery_inverter_own_life=True`` then. None replaces it with
            the battery.
        price_factors: Factors by year on the escalated import and export
            prices, for a price path that does not grow evenly; see
            :class:`PriceFactors`.
        export_tax: A yearly tax on the export income; see :class:`ExportTax`.

    Returns:
        DataFrame with yearly cost projections

    Raises:
        ValueError: If ``yearly_summary_df`` is missing, empty or has no
            ``Year`` column, or its ``Year`` labels are not exactly 1 through
            ``num_years``.
    """
    if not isinstance(yearly_summary_df, pd.DataFrame) or yearly_summary_df.empty:
        raise ValueError("cost_analysis_projection needs yearly_summary_df, one row per simulated project year")
    if "Year" not in yearly_summary_df.columns:
        raise ValueError(
            "yearly_summary_df has no Year column: cost_analysis_projection takes one row per project year, "
            "not a per-step results frame"
        )
    year_rows = _validated_year_rows(yearly_summary_df, num_years)
    year_rows = price_year_rows(year_rows, costs)

    flows = value_year_rows(
        year_rows,
        costs,
        inflation_rate=inflation_rate,
        sell_price_inflation=sell_price_inflation,
        import_price_escalation=import_price_escalation,
        om_escalation=om_escalation,
        replacement_cost_learning=replacement_cost_learning,
        baseline_import_price_escalation=baseline_import_price_escalation,
        inverter_lifetime_years=inverter_lifetime_years,
        battery_inverter_lifetime_years=battery_inverter_lifetime_years,
        price_factors=price_factors,
        export_tax=export_tax,
    )
    proj = discount_cashflows(
        flows, total_investment=costs["total_initial_cost"], discount_rate=discount_rate, currency=currency
    )
    if emissions_params is not None:
        co2 = _co2_columns(proj, year_rows, emissions_params)
        proj = _with_columns(proj, {column: co2[column].values for column in _CO2_COLUMNS})
        proj.attrs.update(_lifetime_co2(co2))
    if results_directory:
        write_cost_projection(proj, results_directory, scenario_name)
    return proj


def _initial_investment(cost_projection: pd.DataFrame) -> Optional[float]:
    """Return the year-0 investment a projection starts from, if it records one.

    ``cost_analysis_projection`` stores it in ``attrs["total_investment"]``.
    A projection read back from CSV has no attrs, so the investment is
    recovered from the first row of the cumulative system cost, which is the
    investment plus that year's cost.
    """
    investment = cost_projection.attrs.get("total_investment")
    for cumulative, annual in (
        ("Cost_System_Cumulative_NPV", "Cost_System_Annual_NPV"),
        ("Cost_System_Cumulative", "Cost_System_Annual"),
    ):
        if investment is None and {cumulative, annual} <= set(cost_projection.columns):
            investment = cost_projection[cumulative].iloc[0] - cost_projection[annual].iloc[0]
    if investment is None:
        return None
    return float(investment)


def _from_year_zero(years: np.ndarray, values: np.ndarray, year_zero: float) -> Tuple[np.ndarray, np.ndarray]:
    """``years`` and ``values`` with a year-0 point holding ``year_zero`` when they start after year 0."""
    if len(years) and years[0] > 0.0:
        return np.concatenate(([0.0], years)), np.concatenate(([float(year_zero)], values))
    return years, values


def _payback_points(
    cost_projection: pd.DataFrame, initial_investment: Optional[float]
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return the years and cumulative discounted savings payback is read from.

    When the projection starts after year 0 and the investment is known, a
    year-0 point with savings of minus the investment is prepended.

    Raises:
        ValueError: If a year, a savings value or the investment is NaN or
            infinite. Payback is undefined on such a series, and reading it
            anyway would report NaN or a false crossing.
    """
    if (
        "Savings_Cumulative_NPV" not in cost_projection.columns
        or "Year" not in cost_projection.columns
        or cost_projection.empty
    ):
        return None

    years = cost_projection["Year"].to_numpy(dtype=float)
    savings = cost_projection["Savings_Cumulative_NPV"].to_numpy(dtype=float)
    if initial_investment is None:
        initial_investment = _initial_investment(cost_projection)
    if initial_investment is not None:
        years, savings = _from_year_zero(years, savings, -float(initial_investment))
    if not (np.isfinite(years).all() and np.isfinite(savings).all()):
        raise ValueError(
            "Payback needs finite years, Savings_Cumulative_NPV and initial investment; "
            "the projection contains NaN or infinite values"
        )
    return years, savings


def _sustained_payback_index(savings: np.ndarray) -> Optional[int]:
    """Index of the first point from which savings stay >= 0 to the horizon.

    ``savings`` must be finite (see :func:`_payback_points`). Returns None
    when the last point is negative, that is when the savings never recover
    for good.
    """
    negative = np.flatnonzero(savings < 0.0)
    if negative.size == 0:
        return 0
    last_negative = int(negative[-1])
    if last_negative == len(savings) - 1:
        return None
    return last_negative + 1


def find_payback_year(cost_projection: pd.DataFrame, initial_investment: Optional[float] = None) -> Optional[int]:
    """Return the sustained discounted payback year, as a whole year.

    The integer counterpart of :func:`find_payback_year_interpolated`, under the same
    rule: the first year from which cumulative discounted savings
    (``Savings_Cumulative_NPV``) are zero or above and stay so to the end of
    the simulated period. The series starts at year 0 with minus the
    investment (see :func:`find_payback_year_interpolated`), so it is the whole year
    in which the savings cross zero for the last time, and a system that pays
    back within its first year reports 1. If a battery replacement turns the
    savings negative again, payback is the later recovery.

    Args:
        cost_projection: DataFrame from :func:`cost_analysis_projection`.
        initial_investment: Year-0 investment. Defaults to
            ``cost_projection.attrs["total_investment"]``, or to the value
            recovered from the system cost columns.

    Returns:
        The payback year, or None when the savings do not stay nonnegative
        through the last projected year, or the projection has no savings
        column.

    Raises:
        ValueError: If the years, the savings or the investment contain NaN
            or infinite values.
    """
    points = _payback_points(cost_projection, initial_investment)
    if points is None:
        return None
    years, savings = points
    index = _sustained_payback_index(savings)
    return None if index is None else int(years[index])


def find_payback_year_interpolated(
    cost_projection: pd.DataFrame, initial_investment: Optional[float] = None
) -> Optional[float]:
    """Return the sustained discounted payback, interpolated between years.

    Sustained discounted payback within the simulated period: the earliest
    time at which cumulative discounted savings (``Savings_Cumulative_NPV``)
    reach zero or above and remain nonnegative through the end of the
    projection. The series starts at year 0 with minus the initial
    investment, and the crossing is interpolated linearly between the annual
    points, including between years 0 and 1. If a battery replacement turns
    the savings negative again, payback is the later recovery.

    The result is fractional, not exact: a straight line between year-end
    points only approximates when within the year the savings cross zero.

    The year-0 point is taken from ``initial_investment`` when given, else
    from ``cost_projection.attrs["total_investment"]``, else from the first
    row of ``Cost_System_Cumulative_NPV`` minus ``Cost_System_Annual_NPV``
    (or their nominal counterparts), as in a projection read back from CSV.
    A projection that already has a year-0 row, or records no investment, is
    read as it is; its first row then pays back at that row's year if the
    savings stay nonnegative from it.

    Returns:
        The payback in years, or None when the savings do not stay
        nonnegative through the last projected year, or the projection has no
        savings column.

    Raises:
        ValueError: If the years, the savings or the investment contain NaN
            or infinite values.
    """
    points = _payback_points(cost_projection, initial_investment)
    if points is None:
        return None
    years, savings = points
    index = _sustained_payback_index(savings)
    if index is None:
        return None
    if index == 0:
        return float(years[0])
    # savings[index - 1] < 0 <= savings[index], so the fraction is in (0, 1].
    before, after = savings[index - 1], savings[index]
    fraction = -before / (after - before)
    return float(years[index - 1] + fraction * (years[index] - years[index - 1]))


# Discounted lifetime production at or below this is none. A battery's discharge leaves a
# rounding residue of about 1e-16 kWh of PV in a system that produces nothing.
_NO_PRODUCTION_KWH = 1e-6


def calculate_lcoe_from_projection(
    cost_projection: pd.DataFrame,
    total_investment: Optional[float] = None,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
) -> float:
    """Calculate LCOE from a simulated multi-year projection.

    This variant is intended for simulation outputs that already contain
    year-by-year PV production and replacement costs. It uses system CAPEX,
    operation costs, and replacement costs as the cost basis; grid import
    charges, fixed grid charges, and export revenue are excluded because those
    are tariff outcomes rather than generation costs.

    Args:
        cost_projection: DataFrame from :func:`cost_analysis_projection`.
        total_investment: System CAPEX. If omitted, uses
            ``cost_projection.attrs["total_investment"]``, which
            :func:`cost_analysis_projection` records.
        discount_rate: Discount rate used for production and annual costs.

    Returns:
        LCOE per kWh, in the currency of the inputs. Infinite for a system
        that produces nothing.
    """
    if cost_projection.empty:
        return float("inf")
    if "PV_Production_kWh" not in cost_projection.columns:
        raise ValueError("cost_projection must include 'PV_Production_kWh'")

    if total_investment is None:
        total_investment = cost_projection.attrs.get("total_investment")
    if total_investment is None:
        raise ValueError("total_investment is required when cost_projection.attrs does not record it")

    def numbers(column: str) -> pd.Series:
        return pd.to_numeric(cost_projection[column], errors="coerce").astype(float)

    years = (
        numbers("Year")
        if "Year" in cost_projection.columns
        else pd.Series(range(1, len(cost_projection) + 1), index=cost_projection.index)
    )
    discount_factors = _discount_factor(discount_rate, years)

    production = numbers("PV_Production_kWh").fillna(0.0)
    operation = (
        numbers("Cost_Operation").fillna(0.0)
        if "Cost_Operation" in cost_projection.columns
        else pd.Series(0.0, index=cost_projection.index)
    )
    if "Cost_Inverter_Replacement" in cost_projection.columns:
        # Paid at a year end, as O&M is.
        operation = operation + numbers("Cost_Inverter_Replacement").fillna(0.0)
    replacement = (
        numbers("Cost_Replacement").fillna(0.0)
        if "Cost_Replacement" in cost_projection.columns
        else pd.Series(0.0, index=cost_projection.index)
    )

    # The replacement is discounted from the swap instant when the projection
    # carries it, matching how the NPV above books the same outlay.
    if "Replacement_Time_Years" in cost_projection.columns:
        replacement_time = numbers("Replacement_Time_Years")
        replacement_discount_factors = _discount_factor(discount_rate, replacement_time.fillna(years))
    else:
        replacement_discount_factors = discount_factors

    npv_costs = float(total_investment) + float(
        ((operation * discount_factors) + (replacement * replacement_discount_factors)).sum()
    )
    npv_production = float((production * discount_factors).sum())

    return npv_costs / npv_production if npv_production > _NO_PRODUCTION_KWH else float("inf")

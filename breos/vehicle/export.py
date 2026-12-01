"""Validation-time screens of a "v2g" vehicle's export periods (ADR 0010 G2, G7)."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Mapping, cast

from breos.tariffs import ExportSpec, TariffSpec, storage_export_margins
from breos.vehicle.config import AwayChargingConfig, VehicleConfig

# What provenance.vehicle records for a "v2g" vehicle without charge_periods.
EXPORT_CAP_NOTE = (
    "charge_periods is unset, so export takes only the energy above the departure target (ADR 0010 decision 3)"
)


def vehicle_round_trip_efficiency(config: VehicleConfig) -> float:
    """The vehicle's nominal full-load round trip from grid AC back to grid AC."""
    return config.charger_efficiency**2 * config.charge_efficiency * config.discharge_efficiency


def vehicle_margin_table(config: VehicleConfig, tariff: TariffSpec, export: ExportSpec) -> list[dict[str, Any]] | None:
    """The margin of each export period ``p`` over each charge period ``q``, or None without charge_periods.

    ``margin(p, q) = export_price[p] × η_rt − import_price[q]``, with
    ``η_rt`` from :func:`vehicle_round_trip_efficiency`: a screen of the
    periods the user chose, at nominal efficiencies and year-1 prices, not
    the dispatch's realised round trip. When the import or export prices
    are given by month season, the table has one row per season and pair,
    for each season in which the schedule uses both periods; ``season`` is
    None otherwise.
    """
    if not config.charge_periods:
        return None
    return [
        asdict(row)
        for row in storage_export_margins(
            tariff, export, config.export_periods, config.charge_periods, vehicle_round_trip_efficiency(config)
        )
    ]


def vehicle_export_record(
    config: VehicleConfig, tariff: TariffSpec | None, export: ExportSpec | None
) -> dict[str, Any] | None:
    """What provenance.vehicle records of a "v2g" vehicle's export screen, or None for any other vehicle."""
    if config.mode != "v2g" or tariff is None or export is None:
        return None
    return {
        "round_trip_efficiency": vehicle_round_trip_efficiency(config),
        "margin_table": vehicle_margin_table(config, tariff, export),
        "export_cap": None if config.charge_periods else EXPORT_CAP_NOTE,
    }


def _lowest_price(prices: Mapping[str, Any]) -> float:
    return min(_lowest_price(value) if isinstance(value, Mapping) else float(value) for value in prices.values())


def vehicle_export_warnings(
    config: VehicleConfig, tariff: TariffSpec, export: ExportSpec, *, grid_import_limit_w: float | None
) -> list[str]:
    """The warnings ADR 0010 G7 gives a "v2g" vehicle; they do not refuse the configuration."""
    if config.mode != "v2g":
        return []
    messages = []
    table = vehicle_margin_table(config, tariff, export)
    if table is None:
        messages.append(
            "vehicle.mode = 'v2g' without vehicle.charge_periods: export takes only the energy above the "
            "departure target, since no charge period buys exported energy back (ADR 0010 decision 3)"
        )
    elif table and not any(row["margin"] > 0.0 for row in table):
        efficiency = vehicle_round_trip_efficiency(config)
        messages.append(
            "No pair of vehicle.export_periods and vehicle.charge_periods has a positive margin: "
            f"export price × {efficiency:.6g} (the vehicle's round trip) does not exceed the import price for any "
            "of them, so energy bought to export loses money. The result reports the loss; "
            "provenance.vehicle.export.margin_table lists each pair (ADR 0010 G2)"
        )
    if export.site_import_limit_kva is not None:
        messages.append(
            "vehicle.mode = 'v2g' with export.site_import_limit_kva: available charging power can be lower "
            "than the export bound assumes. The results report any short departures and unserved driving"
        )
    elif grid_import_limit_w is not None and math.isfinite(grid_import_limit_w):
        messages.append(
            "vehicle.mode = 'v2g' with smart_charging.grid_import_limit_w: a charge-period step can then store "
            "less than the export bound counts on, so a departure after an export can be short. Short departures "
            "and unserved driving report it (ADR 0010 G2)"
        )
    away = cast(AwayChargingConfig | None, config.away_charging)
    if away is not None:
        lowest = _lowest_price(export.prices)
        if away.price < lowest:
            messages.append(
                f"vehicle.away_charging.price ({away.price:g}) is below the lowest [export].prices value "
                f"({lowest:g}): energy charged away can be exported at home at a higher price than it was "
                "bought at, before conversion losses (ADR 0010 decision 7)"
            )
    return messages

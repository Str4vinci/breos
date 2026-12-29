"""Plain-text summary of a run result, printed by ``breos run`` on a terminal.

The summary reads only the result dict that ``App.result()`` returns, so it
shows the same numbers as the JSON. A line whose value is missing (no battery,
a period run without lifetime economics) is left out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_LABEL_WIDTH = 26


def _number(value: float, decimals: int = 0) -> str:
    """Format a number without commas: 5000, 12 345, -4675, 0.102."""
    text = f"{value:.{decimals}f}"
    if text.startswith("-") and float(text) == 0:
        text = text[1:]
    sign, digits = ("-", text[1:]) if text.startswith("-") else ("", text)
    whole, dot, fraction = digits.partition(".")
    if len(whole) >= 5:
        groups = [whole[max(i - 3, 0) : i] for i in range(len(whole), 0, -3)]
        whole = " ".join(reversed(groups))
    return f"{sign}{whole}{dot}{fraction}"


def _value(result: dict[str, Any], key: str) -> float | None:
    """A number from the result, or None when it is missing or not a number."""
    value = result.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _metric_row(
    result: dict[str, Any], label: str, key: str, unit: str, decimals: int = 0, note: str = ""
) -> list[str]:
    """The row for one result key, or no row when the key has no value."""
    value = _value(result, key)
    return [] if value is None else [_row(label, _number(value, decimals), unit, note)]


def _percent_note(result: dict[str, Any], key: str, words: str) -> str:
    value = _value(result, key)
    return "" if value is None else f"{_number(value, 1)} % {words}"


def _percent_row(result: dict[str, Any], label: str, key: str) -> list[str]:
    """The row for a fraction, in percent, or no row when the key has no value."""
    value = _value(result, key)
    return [] if value is None else [_row(label, _number(value * 100, 1), "%")]


def _row(label: str, value: str, unit: str = "", note: str = "") -> str:
    """One line: label, the number right-aligned, then its unit and a note."""
    line = f"  {label:<{_LABEL_WIDTH}}{value:>8} {unit:<8}"
    return f"{line}  {note}".rstrip() if note else line.rstrip()


def _text_row(label: str, text: str) -> str:
    """A line whose value is words, not a number: it starts at the number column."""
    return f"  {label:<{_LABEL_WIDTH}}{text}"


def _header(result: dict[str, Any], config_name: str | None) -> str:
    provenance = result.get("provenance") or {}
    resolved = provenance.get("resolved_config") or {}
    location = resolved.get("location") or {}
    parts = [f"BREOS {provenance.get('breos_version', '')}".rstrip()]
    if config_name:
        parts.append(config_name)
    name = location.get("preset")
    lat, lon = location.get("latitude"), location.get("longitude")
    if lat is not None and lon is not None:
        coords = f"({lat:.2f}, {lon:.2f})"
        parts.append(f"{str(name).title()} {coords}" if name else coords)
    source = (provenance.get("weather") or {}).get("source")
    if source:
        parts.append(str(source).replace("_", " "))
    return ", ".join(parts)


def _system(result: dict[str, Any]) -> str:
    provenance = result.get("provenance") or {}
    resolved = provenance.get("resolved_config") or {}
    inverter = (result.get("pv_loss_waterfall") or {}).get("inverter") or {}
    parts = []
    pv_kwp = _value(result, "pv_kwp")
    if pv_kwp is not None:
        modules = result.get("n_modules")
        parts.append(f"{_number(pv_kwp, 1)} kWp PV" + (f" ({modules} modules)" if modules else ""))
    ac_kw = inverter.get("ac_capacity_kw")
    if ac_kw:
        parts.append(f"{_number(ac_kw, 1)} kW inverter")
    battery_kwh = _value(result, "battery_kwh")
    if battery_kwh:
        coupling = str(resolved.get("battery_coupling") or "").upper()
        parts.append(
            f"{_number(battery_kwh, 1).removesuffix('.0')} kWh battery" + (f" ({coupling})" if coupling else "")
        )
    elif battery_kwh is not None:
        parts.append("no battery")
    return "System: " + ", ".join(parts) if parts else ""


def _energy_block(result: dict[str, Any]) -> list[str]:
    vehicle_year = _vehicle_study_year1(result)
    # The self-consumption percentage is on the AC PV that reached the house
    # or the grid, so that is the production figure shown. With a vehicle it
    # leaves out PV that charged the vehicle (only PV the vehicle gave back to
    # the house counts), so both lines say they cover the house only.
    if vehicle_year is None:
        production_label, self_label, self_words = "PV delivered (AC)", "Self-consumed PV", "of delivered PV"
    else:
        production_label, self_label, self_words = (
            "PV to house and grid (AC)",
            "PV used by the house",
            "of PV to house and grid",
        )
    lines = _metric_row(result, production_label, "usable_ac_system_production_kwh", "kWh")
    lines += _metric_row(result, "House load", "consumption_kwh", "kWh")
    if vehicle_year is not None:
        pv_charge = _value(vehicle_year, "pv_ac_charge_kwh") or 0.0
        charge = pv_charge + (_value(vehicle_year, "grid_ac_charge_kwh") or 0.0)
        lines.append(_row("Vehicle charging at home", _number(charge), "kWh", f"{_number(pv_charge)} kWh from PV"))
    self_note = _percent_note(result, "self_consumption_pct", self_words)
    lines += _metric_row(result, self_label, "self_consumption_kwh", "kWh", note=self_note)
    import_note = _percent_note(result, "grid_independence_pct", "grid independence")
    if vehicle_year is not None:
        import_note = f"house and vehicle, {import_note}" if import_note else "house and vehicle"
    lines += _metric_row(result, "Grid import", "grid_import_kwh", "kWh", note=import_note)
    lines += _metric_row(result, "Grid export", "grid_export_kwh", "kWh", note=_export_split_note(result))
    lines += _metric_row(result, "Unserved load", "site_load_unserved_kwh", "kWh", decimals=2)
    lines += _metric_row(result, "Site PV curtailment", "site_pv_dc_curtailed_kwh", "kWh DC", decimals=2)
    period = result.get("period") or {}
    if period:
        title = f"Energy, {period.get('start')} to {period.get('end')} (end exclusive, {period.get('days')} days)"
    else:
        title = "Year 1 energy"
    return [title, *lines] if lines else []


def _export_split_note(result: dict[str, Any]) -> str:
    """The PV, battery and vehicle shares of the grid export, when the battery or vehicle exports."""
    values = [(name, _value(result, f"{name.lower()}_export_kwh")) for name in ("PV", "battery", "vehicle")]
    if not any(value is not None and value > 0 for name, value in values[1:]):
        return ""
    return ", ".join(f"{name} {_number(value)}" for name, value in values if value is not None) + " kWh"


def _vehicle_study_year1(result: dict[str, Any]) -> dict[str, Any] | None:
    """Year 1 of the studied household (R2, ADR 0005 V8) in a vehicle run, else None."""
    households = (result.get("vehicle") or {}).get("households") or {}
    yearly = (households.get("R2") or {}).get("yearly") or []
    return yearly[0] if yearly else None


def _years(count: int) -> str:
    return "1 year" if count == 1 else f"{count} years"


def _battery_block(result: dict[str, Any]) -> list[str]:
    degradation = result.get("degradation") or {}
    final_soh = _value(degradation, "final_soh_pct")
    if not _value(result, "battery_kwh") or final_soh is None:
        return []
    years = len(result.get("yearly") or [])
    replaced = [event for event in degradation.get("replacement_events") or [] if event.get("count")]
    note = ""
    if replaced:
        note = "replaced in year " + ", ".join(str(event.get("year")) for event in replaced)
    if result.get("period"):
        title = "Battery at the end of the period"
    else:
        title = f"Battery over {_years(years)}" if years else "Battery"
    return [title, _row("Health at the end", _number(final_soh, 1), "%", note)]


def _price_source(config: dict[str, Any], currency: str) -> str:
    """Where the run's prices come from: a preset or the defaults, then what the config sets itself."""
    preset = config.get("cost_preset")
    own = [f"[{table}]" for table in ("costs", "tariff", "reference_tariff", "vehicle") if config.get(table)]
    if config.get("tariff_option"):
        own.append("[[tariff_option]]")
    if (config.get("export") or {}).get("prices"):
        own.append("[export]")
    if config.get("battery_replacement_cost") is not None:
        own.append("battery_replacement_cost")
    if preset:
        source = f"cost preset {preset}"
    elif currency == "EUR":
        source = "BREOS defaults (no cost preset)"
    else:
        # The defaults are in EUR, so a run in other money must set every price.
        return "your own config"
    return f"{source} and your own {', '.join(own)}" if own else source


def _economics_block(result: dict[str, Any]) -> list[str]:
    if _value(result, "npv_savings") is None:
        if (result.get("period") or {}).get("lifetime_economics") == "skipped":
            return ["Economics: skipped, a period shorter than a year has no project lifetime."]
        return []
    provenance = result.get("provenance") or {}
    currency = provenance.get("currency") or ""
    economics = provenance.get("economics") or {}
    years = len(result.get("yearly") or [])
    title = "Economics"
    details = [_years(years) if years else "", currency]
    discount_rate = _value(economics, "discount_rate")
    if discount_rate is not None:
        details.append(f"{_number(discount_rate * 100, 1).removesuffix('.0')} % discount rate")
    title += ", " + ", ".join(d for d in details if d)
    lines = [title, _text_row("Prices from", _price_source(provenance.get("resolved_config") or {}, currency))]
    lines += _metric_row(result, "Investment", "total_investment", currency)
    lines += _metric_row(result, "Net present value", "npv_savings", currency)
    payback = result.get("payback_year")
    if payback is not None:
        lines.append(_row("Discounted payback", str(payback), "year" if payback == 1 else "years"))
    else:
        lines.append(_text_row("Discounted payback", f"not within {_years(years)}" if years else "not reached"))
    lines += _percent_row(result, "Yearly return", "irr")
    if _value(result, "financed_npv") is not None:
        lines += _metric_row(result, "Own money on day one", "own_money", currency)
        lines += _metric_row(result, "NPV with support/loan", "financed_npv", currency)
        lines += _percent_row(result, "Return on own money", "financed_irr")
    lines += _metric_row(result, "LCOE", "lcoe_per_kwh", f"{currency}/kWh", decimals=3)
    vehicle = result.get("vehicle") or {}
    note = "" if result.get("household_adjusted_comparable", True) else "not comparable"
    lines += _metric_row(result, "NPV with vehicle costs", "npv_savings_household_adjusted", currency, note=note)
    label = f"{str(vehicle.get('mode', '')).upper()} benefit vs {str(vehicle.get('reference_mode', '')).upper()}"
    note = "" if result.get("vehicle_benefit_comparable", True) else "not comparable"
    lines += _metric_row(result, label, "vehicle_benefit_npv", currency, note=note)
    return lines


def format_run_summary(result: dict[str, Any], config_name: str | None = None, output: Path | None = None) -> str:
    """Return the terminal summary of ``result``."""
    system = _system(result)
    blocks = [
        [_header(result, config_name)],
        [system] if system else [],
        _energy_block(result),
        _battery_block(result),
        _economics_block(result),
    ]
    if output is not None:
        footer = f"Full results written to {output} (JSON, result schema {result.get('result_schema_version')})."
    else:
        footer = "Full results: add --output result.json, or pipe the command to get JSON."
    blocks.append([footer])
    return "\n\n".join("\n".join(block) for block in blocks if block)

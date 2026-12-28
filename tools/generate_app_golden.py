"""Write, or check, the App-level golden baseline.

The baseline pins what ``App.result()`` returns for a handful of fixed
configurations, field by field, so a refactor of the dispatch or the year loop
can be checked against the numbers the App reported before it. A scenario
with a ``community`` table runs ``Community`` instead and pins every site's
unrounded accounts. Each scenario is one JSON file with one line per field.
Floats are written by their ``repr``, which reads back to the same bits.

It pins calculated outputs and the identifiers that say what was run.
Descriptive text is left out, so a wording fix does not fail it: warning
messages, waterfall stage labels, and the BLAST model profile, which is
registry metadata.

Many ``App.result()`` fields are rounded for reporting, and storing them
exactly does not recover the precision the rounding dropped. This is a baseline
for reported results; the conservation and parity checks in #184 test the
underlying series.

The runs never touch the network. Weather is a deterministic synthetic year
(the test suite's own builder), passed in where the App would fetch PVGIS.

``tests/test_app_golden.py`` compares against the committed file with a
relative tolerance of 1e-9, because BREOS does not promise bit identity
across platforms or library versions. ``--check`` compares bit for bit, which
is the right test on the machine that wrote the file.

Usage:
    python tools/generate_app_golden.py            # rewrite the baseline
    python tools/generate_app_golden.py --check    # compare bit for bit
"""

from __future__ import annotations

import argparse
import calendar
import dataclasses
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.parity.app_parity import flatten  # noqa: E402

GOLDEN_DIR = PROJECT_ROOT / "tests" / "fixtures" / "app_golden"
SCHEMA = "breos-app-golden-v1"

# Fields that record where and how a run happened rather than what it found.
EXCLUDED_PREFIXES = ("provenance.execution", "provenance.breos_version")
# Descriptive text: warning messages, stage labels and the model profile.
EXCLUDED_PATTERN = re.compile(r"(?:^|\.)model_profile\.|\.(?:message|label)$")

_COMMON = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 4000,
    "start_date": "2025-01-01",
    "projection_years": 3,
    "cost_preset": "residential_pt",
    "emissions_country": "PT",
    # A pack that wears out in the last of the three years is replaced too.
    "battery_replacement_min_remaining_years": 0,
}

# Native and BLAST aging, hourly and 15-minute, with and without a pack
# replacement inside the projection. A raised end-of-life threshold brings
# one or two replacements into the three projected years.
SCENARIOS: dict[str, dict[str, Any]] = {
    "native_h_pv_only": {**_COMMON, "battery_kwh": 0, "resolution": "h"},
    "native_h_battery": {**_COMMON, "battery_kwh": 5, "resolution": "h"},
    "native_h_replacement": {**_COMMON, "battery_kwh": 5, "resolution": "h", "battery_eol_percentage": 0.93},
    "native_15min_replacement": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "15min",
        "battery_eol_percentage": 0.93,
    },
    "blast_h_battery": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "h",
        "degradation_engine": "blast",
        "blast_model": "nmc_gr_50ah_b1",
    },
    "blast_15min_replacement": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "15min",
        "degradation_engine": "blast",
        "blast_model": "nmc_gr_50ah_b1",
        "battery_eol_percentage": 0.95,
    },
}

_TOU = {
    "schedule": "pt_mainland_2026_daily_bi",
    "currency": "EUR",
    "import_prices": {"peak": 0.231, "off_peak": 0.121},
    "export_prices": {"all": 0.05},
    "fixed_charge_per_day": 0.30,
}

_STRING_INVERTER = {
    "nominal_power_w": 3000,
    "inverter_efficiency": 0.97,
    "max_dc_voltage_v": 600,
    "min_mppt_voltage_v": 80,
    "max_mppt_voltage_v": 500,
    "startup_voltage_v": 80,
    "night_consumption_w": 2.0,
    "mppts": [{"max_input_current_a": 16, "max_short_circuit_current_a": 20, "max_strings": 1}],
}
_CLEAR = [[0.0] * 4] * 3
_CHIMNEY_ON_FIRST_MODULE = {
    "azimuth_deg": [0, 90, 180, 270],
    "elevation_deg": [0, 30, 45],
    "modules": [
        {
            "substrings": [
                {
                    "beam_shaded_fraction": [[0, 0.1, 0.05, 0], [0, 0.05, 0.02, 0], [0, 0, 0, 0]],
                    "limiting_shaded_fraction": [[0, 1, 0.6, 0], [0, 0.6, 0.3, 0], [0, 0, 0, 0]],
                },
                {"beam_shaded_fraction": _CLEAR},
                {"beam_shaded_fraction": _CLEAR},
            ]
        },
        *[{"beam_shaded_fraction": _CLEAR}] * 3,
    ],
}

_UNSHADED = {**_CHIMNEY_ON_FIRST_MODULE, "modules": [{"beam_shaded_fraction": _CLEAR}] * 4}

# Peaks of 09:00-10:30 and 18:00-20:30 leave the mid-peak hours, when PV can
# charge a store whose export periods are the peaks.
_TOU_TRI = {
    **_TOU,
    "schedule": "pt_mainland_2026_daily_tri",
    "import_prices": {"peak": 0.28, "mid_peak": 0.18, "off_peak": 0.11},
}

_BERLIN_DAY_NIGHT = {
    "identifier": "golden_berlin_day_night",
    "version": "1",
    "timezone": "Europe/Berlin",
    "cycle": "daily",
    "periods": ["peak", "off_peak"],
    "rules": [
        {
            "days": "all",
            "season": "all",
            "intervals": {"off_peak": [["00:00", "07:00"], ["22:00", "24:00"]], "peak": [["07:00", "22:00"]]},
        }
    ],
}

# One scenario per feature that the six cases above never reach. Each keeps
# the Porto house and changes only what its feature needs.
SCENARIOS |= {
    # Grid charging to a fixed target, with time-of-use periods on the local
    # clock: 15-minute steps cross both clock changes of the year.
    "tou_fixed_target_15min": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "15min",
        "tariff": _TOU,
        "smart_charging": {
            "mode": "fixed_target",
            "target_usable_fraction": 0.5,
            "charge_periods": ["off_peak"],
            "discharge_periods": ["peak"],
            "grid_charge_efficiency": 0.95,
            "grid_import_limit_w": 2000,
        },
    },
    # An AC-coupled pack behind its own converter, with a PV inverter small
    # enough to clip.
    "ac_coupled_tou_h": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "h",
        "inverter_ac_rating_kw": 2.0,
        "battery_coupling": "ac",
        "battery_inverter_ac_rating_kw": 2.5,
        "battery_inverter_efficiency": 0.95,
        "tariff": _TOU,
        "costs": {"battery_inverter_cost_per_kw": 120.0},
    },
    # Home battery export at peak through a site connection whose import and
    # export limits both bind. An export period stores only the PV above the
    # export limit, so the three-period tariff gives the battery mid-peak
    # hours to charge.
    "battery_export_site_limit_15min": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "15min",
        "tariff": _TOU_TRI,
        "smart_charging": {"mode": "discharge_only", "discharge_periods": ["peak"], "export_periods": ["peak"]},
        "export": {
            "prices": {"peak": 0.22},
            "site_import_limit_kva": 1.0,
            "site_export_limit_kva": 1.5,
            "site_power_factor": 0.9,
        },
    },
    # A vehicle that exports at peak, priced against vehicle-to-home, with its
    # own aging and pack replacements. The two-period peak covers every PV
    # hour, and an export period stores no PV, so V2G here exports grid energy.
    "vehicle_v2g_h": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "h",
        "tariff": _TOU,
        "export": {"prices": {"peak": 0.22}},
        "vehicle": {
            "mode": "v2g",
            "reference_mode": "v2h",
            "battery_kwh": 40,
            "schedule": {
                "weekday": {"arrive": "18:30", "depart": "07:45", "trip_kwh": 9},
                "weekend": {"arrive": "14:00", "depart": "10:00", "trip_kwh": 12},
            },
            "min_soc": 0.10,
            "max_soc": 1.0,
            "departure_soc": 0.80,
            "v2h_min_soc": 0.30,
            "charger_ac_rating_kw": 7.4,
            "charger_efficiency": 0.94,
            "charge_efficiency": 0.95,
            "discharge_efficiency": 0.95,
            "charge_periods": ["off_peak"],
            "discharge_periods": ["peak"],
            "export_periods": ["peak"],
            "v2g_min_soc": 0.50,
            "v2g_cost": 400,
            "charger_cost": 2500,
            "battery_cost_per_kwh": 120,
            "battery_temperature": "weather",
            "eol_percentage": 0.97,
            "enable_replacement": True,
            "replacement_min_remaining_years": 1,
        },
    },
    # Two inverters, one string each, with a chimney's shadow across one
    # substring of one module: the string-level mismatch the flat shading
    # loss cannot show.
    "string_shading_two_inverters_h": {
        **_COMMON,
        "battery_kwh": 0,
        "resolution": "h",
        "pv_arrays": [{"modules": 8, "module": "Suntech_STP550S_STC", "tilt": 30, "azimuth": 180}],
        "inverters": [_STRING_INVERTER, _STRING_INVERTER],
        "pv_strings": [
            {"inverter": 0, "mppt": 0, "array": 0, "modules": 4, "module_shading": _CHIMNEY_ON_FIRST_MODULE},
            {"inverter": 1, "mppt": 0, "array": 0, "modules": 4, "module_shading": _UNSHADED},
        ],
        "electrical_environment": {"min_design_temp_c": -5, "max_ambient_temp_c": 40},
        "electrical_fidelity": "string",
    },
    # Two households and a shared roof sharing PV at one location: one with
    # its own PV, battery and time-of-use tariff, one with load only. Shares
    # and coefficients are unequal, so a swapped or evened split shows.
    "community_15min": {
        "community": {
            "location": "porto",
            "start_date": "2026-01-01",
            "resolution": "15min",
            "projection_years": 2,
            "allocation": "fixed",
            "shared_energy_price": 0.10,
            "shared_network_charge": 0.02,
            "surplus_price": 0.04,
        },
        "assets": [
            {
                "id": "shared-roof",
                "n_modules": 12,
                "ownership": {"home-pv": 0.7, "home-load": 0.3},
                "cost_preset": "residential_pt",
                "costs": {"electricity_cost": 0.20, "daily_power_cost": 0.0},
            }
        ],
        "participants": [
            {
                "id": "home-pv",
                "coefficient": 0.35,
                "annual_consumption_kwh": 3500,
                "n_modules": 6,
                "battery_kwh": 5,
                "cost_preset": "residential_pt",
                "tariff": {**_TOU, "import_prices": {"peak": 0.28, "off_peak": 0.11}, "fixed_charge_per_day": 0.25},
            },
            {
                "id": "home-load",
                "coefficient": 0.65,
                "annual_consumption_kwh": 3000,
                "costs": {"electricity_cost": 0.20, "daily_power_cost": 0.25},
            },
        ],
    },
    # A leap year, with resistance fade carried through a replacement.
    "leap_resistance_replacement_h": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "h",
        "start_date": "2028-01-01",
        "battery_eol_percentage": 0.93,
        "enable_resistance_fade": True,
    },
    # The daily planner in Berlin, where the simulated UTC year ends inside a
    # local day. It plans each day from the energy and health left, across the
    # year end and after a replacement. A coarse grid keeps it quick.
    "daily_planner_berlin_h": {
        **_COMMON,
        "location": "berlin",
        "projection_years": 2,
        "battery_kwh": 5,
        "resolution": "h",
        "battery_eol_percentage": 0.94,
        "tariff": {
            **{key: value for key, value in _TOU.items() if key != "schedule"},
            "custom_schedule": _BERLIN_DAY_NIGHT,
        },
        "smart_charging": {
            "mode": "daily_persistence",
            "charge_periods": ["off_peak"],
            "discharge_periods": ["peak"],
            "grid_charge_efficiency": 0.95,
            "target_levels": 5,
            "soc_states": 7,
        },
    },
    # A pack replaced once, whose successor reaches end of life with less than
    # the minimum service time left and is retired: the project ends PV-only.
    "retired_pack_h": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "h",
        "battery_eol_percentage": 0.95,
        "battery_replacement_min_remaining_years": 1,
        "battery_skipped_replacement_action": "retire",
    },
    # An older inverter whose PV does not charge the AC-coupled battery, beside
    # one that does. The battery discharges in every period, but off-peak only
    # down to its grid-charging target, and the site's export is limited.
    "old_inverter_held_target_h": {
        **_COMMON,
        "battery_kwh": 5,
        "resolution": "h",
        "battery_coupling": "ac",
        "battery_inverter_ac_rating_kw": 2.5,
        "battery_inverter_efficiency": 0.95,
        "pv_arrays": [{"modules": 8, "module": "Suntech_STP550S_STC", "tilt": 30, "azimuth": 180}],
        "inverters": [_STRING_INVERTER, {**_STRING_INVERTER, "charges_battery": False}],
        "pv_strings": [{"inverter": i, "mppt": 0, "array": 0, "modules": 4} for i in (0, 1)],
        "electrical_environment": {"min_design_temp_c": -5, "max_ambient_temp_c": 40},
        "electrical_fidelity": "string",
        "tariff": _TOU,
        "smart_charging": {
            "mode": "fixed_target",
            "target_usable_fraction": 0.5,
            "charge_periods": ["off_peak"],
            "discharge_periods": ["peak", "off_peak"],
            "overlap_policy": "hold_target",
        },
        "export": {"site_export_limit_kva": 1.0},
        "costs": {"battery_inverter_cost_per_kw": 120.0},
    },
}


def synthetic_weather(year: int = 2025, freq: str = "h") -> pd.DataFrame:
    """Return the test suite's synthetic year: sinusoidal sun and temperature, UTC, hourly or 15-minute."""
    steps_per_hour = 1 if freq == "h" else 4
    n_steps = 8760 * steps_per_hour
    index = pd.date_range(start=f"{year}-01-01", periods=n_steps, freq=freq, tz="UTC")
    hour_of_year = np.arange(n_steps, dtype=float) / steps_per_hour
    day_of_year = hour_of_year / 24.0
    hour_of_day = hour_of_year % 24
    solar_angle = np.clip(np.sin((hour_of_day - 6) / 12 * np.pi), 0, 1)
    seasonal = 0.6 + 0.4 * np.sin((day_of_year - 80) / 365 * 2 * np.pi)
    ghi = solar_angle * seasonal * 800
    temp_air = 15 + 8 * np.sin((day_of_year - 80) / 365 * 2 * np.pi) + 4 * np.sin((hour_of_day - 14) / 24 * 2 * np.pi)
    return pd.DataFrame(
        {"ghi": ghi, "dni": ghi * 0.7, "dhi": ghi * 0.3, "temp_air": temp_air, "wind_speed": np.full(n_steps, 3.0)},
        index=index,
    )


def _fake_fetch(*_args, **kwargs):
    from breos.weather import fill_leap_day

    year = int(kwargs.get("sample_year") or 2025)
    leap = calendar.isleap(year)
    weather = synthetic_weather(year - leap)
    # Instant samples at their labels: solar_position = "auto" then puts the
    # sun at the labels, as "interval-start" does, without a fallback warning.
    weather.attrs["breos_weather_metadata"] = {
        "source": "synthetic_golden",
        "radiation_time_basis": "instant",
        "timestamp_label_basis": "instant",
        "irradiance_time_offset_hours": 0.0,
        "horizon": {"status": "not_applied", "provider": "pvgis", "profile": None},
    }
    if leap:
        # As the PVGIS fetch does: the preceding year's 8760 hours,
        # restamped, with 29 February copied from 28 February and recorded.
        weather.index = weather.index + pd.DateOffset(years=1)
        weather = fill_leap_day(weather)
    return weather, {"inputs": {"location": {"latitude": 41.1579, "longitude": -8.6291, "elevation": 0}}}


def _leaf(value: Any) -> Any:
    # A missing value, such as a year without a replacement, is null as in App results.
    return None if isinstance(value, (float, np.floating)) and math.isnan(value) else value


def _frame(frame: pd.DataFrame) -> dict[str, Any]:
    # Column by column, so each value keeps its column's type: iterrows would
    # make a row's integers floats unless a text column makes it objects.
    columns = {str(column): frame[column].tolist() for column in frame.columns}
    return {
        str(row): {column: _leaf(values[position]) for column, values in columns.items()}
        for position, row in enumerate(frame.index)
    }


def _community_record(result: Any) -> dict[str, Any]:
    """Return a community's accounts as plain data: every site's money and energy by year."""
    sites: dict[str, Any] = {}
    for site_id, account in {**result.participants, **result.assets}.items():
        record = {
            "costs": dict(account.costs),
            "energy": _frame(account.energy),
            "yearly": _frame(account.yearly),
            "cashflows": _frame(account.cashflows),
        }
        if hasattr(account, "alone_cashflows"):
            record["alone_cashflows"] = _frame(account.alone_cashflows)
            record["benefit_parts"] = dict(account.benefit_parts)
            health = account.terminal_health
            record["terminal_health"] = None if health is None else dataclasses.asdict(health)
        for field in (
            "net_present_cost",
            "owned_asset_investment",
            "npv_savings",
            "npv_alone",
            "community_benefit",
            "benefit_residual",
            "terminal_adjusted_npv",
        ):
            if hasattr(account, field):
                record[field] = getattr(account, field)
        sites[site_id] = record
    return {
        "currency": result.currency,
        "ownership": {key: value if isinstance(value, str) else dict(value) for key, value in result.ownership.items()},
        "totals": dict(result.totals),
        "yearly": _frame(result.yearly),
        "sites": sites,
    }


def run_scenario(name: str) -> dict[str, Any]:
    """Run one scenario offline and return its flattened result, volatile fields removed."""
    from breos import App, Community

    config = SCENARIOS[name]
    with (
        mock.patch("breos.app.fetch_tmy_weather_data", _fake_fetch),
        mock.patch("breos.app.load_weather", lambda **_kwargs: None),
    ):
        if "community" in config:
            community = Community({**config, "community": {**config["community"], "execution_backend": "python"}})
            community.simulate()
            result = _community_record(community.result())
        else:
            app = App({**config, "execution_backend": "python"})
            app.simulate()
            result = app.result()
    # The whole result, before any field is dropped, must be plain JSON.
    json.dumps(result)
    return {
        key: value
        for key, value in flatten(result).items()
        if not key.startswith(EXCLUDED_PREFIXES) and not EXCLUDED_PATTERN.search(key)
    }


def golden_path(name: str) -> Path:
    return GOLDEN_DIR / f"{name}.json"


def load_golden(name: str) -> dict[str, Any]:
    """Return the committed fields of one scenario."""
    return json.loads(golden_path(name).read_text())["fields"]


def _bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def encode(value: Any) -> Any:
    """Return one leaf as a JSON scalar; a float's ``repr`` reads back to the same bits."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"no golden encoding for {type(value).__name__}: {value!r}")


def compare(name: str, actual: dict[str, Any], expected: dict[str, Any], *, rel: float = 0.0) -> list[str]:
    """Return a line per field that differs; ``rel=0`` compares floats bit for bit."""
    differences = [f"{name}: missing {key}" for key in sorted(set(expected) - set(actual))]
    differences += [f"{name}: unexpected {key}" for key in sorted(set(actual) - set(expected))]
    for key in sorted(set(actual) & set(expected)):
        got, want = encode(actual[key]), expected[key]
        if type(got) is not type(want):
            differences.append(f"{name}: {key}: expected {type(want).__name__} {want!r}, got {got!r}")
        elif isinstance(want, float):
            if _bits(got) == _bits(want):
                continue
            if rel and (math.isclose(got, want, rel_tol=rel, abs_tol=rel) or (math.isnan(got) and math.isnan(want))):
                continue
            differences.append(f"{name}: {key}: {got!r} != {want!r}")
        elif got != want:
            differences.append(f"{name}: {key}: {got!r} != {want!r}")
    return differences


def _environment() -> dict[str, str]:
    import pvlib

    try:
        commit = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "breos_commit": commit,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pvlib": pvlib.__version__,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare bit for bit instead of writing")
    args = parser.parse_args(argv)

    results = {name: run_scenario(name) for name in SCENARIOS}
    if args.check:
        differences = [line for name in SCENARIOS for line in compare(name, results[name], load_golden(name))]
        for line in differences:
            print(line)
        print(f"{'FAIL' if differences else 'PASS'}: {len(differences)} difference(s)")
        return 1 if differences else 0

    environment = _environment()
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for stale in GOLDEN_DIR.glob("*.json"):
        if stale.stem not in SCENARIOS:
            stale.unlink()
    for name, fields in results.items():
        payload = {
            "schema": SCHEMA,
            "scenario": name,
            "generated_with": environment,
            "fields": {key: encode(value) for key, value in fields.items()},
        }
        golden_path(name).write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"wrote {GOLDEN_DIR.relative_to(PROJECT_ROOT)}: {sum(len(r) for r in results.values())} fields")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

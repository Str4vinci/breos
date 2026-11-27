"""Study 19: property fuzz of the economic replacement decision (#403, PR #522).

Random configurations (seeded per case) through App, Monte Carlo and the projected optimizer.
For each case the threshold rule and the economic decision both run, and these properties are
checked; a violated property or an unexpected exception is recorded with the case's config.

App
  A1 economic objective >= threshold objective (NPV, terminal-adjusted with a terminal value)
  A2 the record's threshold_npv equals the threshold run's objective exactly
  A3 chosen.npv equals the result's objective and the best branch's NPV
  A4 extra_projections == 2 * threshold replacements; economic replacements <= threshold's
  A5 every decided crossing's choice is the argmax of its alternatives
  A6 a second economic run is identical (result dict without timings/provenance)
  A7 choosing (0, keep|retire) at the first crossing reproduces the run with replacement
     disabled and that skipped action (when the threshold run's first crossing is a swap)
Monte Carlo
  M1 per run: the same draws (weather year, load scale) under both rules
  M2 per run: economic NPV >= threshold NPV
Optimizer (projected design study)
  O1 Projected_NPV(economic) >= Projected_NPV(threshold)
  O2 Projected_Threshold_Rule_NPV == threshold Projected_NPV exactly
  O3 decision projections == 1 + 2 * threshold replacements

Expected refusals (ValueError from config validation) are counted, not flagged.

Usage: uv run python fuzz.py {app,mc,opt} --start N --count N [--workers N]
Output: data/<kind>/<start>.pkl (one per block of 50 cases), resumable.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import random
import sys
import time
import traceback
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _shared import sizing as S  # noqa: E402

DATA = S.DATA
OUT = HERE / "data"
BLAST = ("lfp_gr_250ah_prismatic", "lmo_gr_nissanleaf_66ah_2nd", "nmc_gr_50ah_b1", "nca_gr_panasonic_3ah",
         "nmc811_grsi_lgm50_5ah", "lfp_gr_sonymurata_3ah")
CAL = ("naumann_lam_field_calibrated", "naumann_lam_field_calibrated_v2")
SMART = {"mode": "fixed_target", "target_usable_fraction": 0.5, "charge_periods": ["off_peak"],
         "discharge_periods": ["peak"], "grid_charge_efficiency": 0.95, "grid_import_limit_w": 6900}
TARIFF = {"schedule": "pt_mainland_2026_daily_bi", "currency": "EUR",
          "import_prices": {"peak": 0.2310, "off_peak": 0.1210}, "export_prices": {"all": 0.05},
          "fixed_charge_per_day": 0.30}
IGNORE = {"provenance", "timings", "runtime", "execution"}


def location(site):
    lat, lon, tz = S.SITES[site]
    return {"latitude": lat, "longitude": lon, "timezone": tz, "name": site}


def sample_app(seed: int) -> dict:
    r = random.Random(seed)
    site = r.choice(list(S.SITES))
    cfg = {
        "location": location(site),
        "weather_file": str(DATA / f"{site}_tmy_pvgis.csv"),
        "n_modules": r.randint(2, 20),
        "annual_consumption_kwh": r.choice([2000, 3500, 5000, 8000]),
        "battery_kwh": r.choice([1.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0]),
        "cost_preset": "residential_pt",
        "projection_years": r.choice([3, 5, 10, 15, 20, 25, 30]),
        "resolution": "15min" if r.random() < 0.08 else "h",
        "battery_eol_percentage": r.choice([0.5, 0.6, 0.7, 0.7, 0.8, 0.8, 0.9, 0.95]),
        "discount_rate": r.choice([0.0, 0.02, 0.03, 0.06, 0.1]),
        "inflation_rate": r.choice([0.0, 0.02, 0.04]),
    }
    if r.random() < 0.4:
        cfg["degradation_engine"] = "blast"
        cfg["blast_model"] = r.choice(BLAST)
    else:
        cfg["calendar_model"] = r.choice(CAL)
    if r.random() < 0.3:
        cfg["battery_replacement_cost"] = r.choice([0.0, 500.0, 2000.0, 8000.0, 50000.0])
    if r.random() < 0.25:
        cfg["battery_replacement_min_remaining_years"] = r.choice([0.5, 1.0, 2.0, 5.0])
        cfg["battery_skipped_replacement_action"] = r.choice(["keep", "retire"])
    if r.random() < 0.2:
        cfg["battery_allow_terminal_replacement"] = False
    if r.random() < 0.25:
        cfg["terminal_value"] = {"basis": "battery_health_fraction"}
    if site in ("porto", "lisbon") and r.random() < 0.5:  # the schedule is in Lisbon time
        cfg["tariff"] = TARIFF
        if r.random() < 0.5:
            cfg["smart_charging"] = SMART
    if r.random() < 0.15:
        cfg["battery_coupling"] = "ac"
    if r.random() < 0.1:
        cfg["battery_rte"] = r.choice([0.8, 0.9])
    return cfg


def run_app(cfg: dict) -> dict:
    from breos import App

    app = App(cfg)
    app.simulate()
    return app.result()


def strip(res):
    if isinstance(res, dict):
        return {k: strip(v) for k, v in res.items() if k not in IGNORE and "time" not in k.lower() and "jit" not in k.lower()}
    if isinstance(res, list):
        return [strip(v) for v in res]
    return res


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - arrays and frames
        return repr(a) == repr(b)


def app_case(seed: int) -> dict:
    cfg = sample_app(seed)
    row = {"seed": seed, "config": repr(cfg), "status": "ok", "violations": "", "error": ""}
    v = []
    t0 = time.perf_counter()
    try:
        thr = run_app(cfg)
    except ValueError as e:
        row.update(status="refused", error=str(e)[:300])
        return row
    t1 = time.perf_counter()
    eco = run_app({**cfg, "battery_replacement_decision": "economic"})
    t2 = time.perf_counter()
    rec = eco.get("battery_replacement_decision")
    row.update(threshold_s=t1 - t0, economic_s=t2 - t1, thr_rep=thr["battery_replacements"],
               eco_rep=eco["battery_replacements"], has_battery=cfg["battery_kwh"] > 0)
    if rec is None:
        v.append("no_record")
    else:
        o_thr, o_eco = rec["threshold_npv"], rec["chosen"]["npv"]
        obj_key = rec.get("objective")
        row.update(objective=obj_key, thr_npv=o_thr, eco_npv=o_eco, gain=o_eco - o_thr,
                   chosen=f"{rec['chosen']['replacements']}-{rec['chosen']['then']}")
        thr_obj = thr["npv_savings_terminal_adjusted"] if obj_key != "npv" else thr["npv_savings"]
        eco_obj = eco["npv_savings_terminal_adjusted"] if obj_key != "npv" else eco["npv_savings"]
        if o_eco < o_thr - 1e-9:
            v.append("A1")
        if round(o_thr, 2) != round(thr_obj, 2):
            v.append(f"A2:{o_thr}!={thr_obj}")
        branch_best = max([b["npv"] for b in rec.get("branches", [])] or [o_eco])
        if round(o_eco, 2) != round(eco_obj, 2) or abs(branch_best - o_eco) > 1e-6:
            v.append(f"A3:{o_eco},{eco_obj},{branch_best}")
        if rec["extra_projections"] != 2 * rec["threshold_replacements"] or rec["threshold_replacements"] != thr["battery_replacements"]:
            v.append("A4a")
        if eco["battery_replacements"] > thr["battery_replacements"]:
            v.append("A4b")
        for ev in eco.get("battery_end_of_life_events") or []:
            d = ev.get("decision")
            if d and d["chosen"] != max(d["npv"], key=d["npv"].get) and len(set(d["npv"].values())) == len(d["npv"]):
                v.append("A5")
        again = run_app({**cfg, "battery_replacement_decision": "economic"})
        if not same(strip(eco), strip(again)):
            diff = [k for k in strip(eco) if not same(strip(eco)[k], strip(again).get(k))]
            v.append(f"A6:{diff[:5]}")
        first = (thr.get("battery_end_of_life_events") or [{}])[0]
        if rec["chosen"]["replacements"] == 0 and rec["chosen"]["then"] and first.get("action") == "replaced":
            off = run_app({**cfg, "battery_enable_replacement": False,
                           "battery_skipped_replacement_action": rec["chosen"]["then"],
                           "battery_replacement_min_remaining_years": 0.0})
            if off["npv_savings"] != eco["npv_savings"]:
                v.append(f"A7:{off['npv_savings']}!={eco['npv_savings']}")
            row["a7_checked"] = True
    row["violations"] = ";".join(v)
    if v:
        row["status"] = "violation"
    return row


def sample_mc(seed: int) -> tuple[dict, dict]:
    r = random.Random(10_000_000 + seed)
    cfg = sample_app(seed)
    site = cfg["location"]["name"]
    cfg.pop("weather_file")
    if cfg.pop("degradation_engine", None):  # Monte Carlo refuses BLAST
        cfg.pop("blast_model")
        cfg["calendar_model"] = r.choice(CAL)
    cfg["resolution"] = "h"
    years = r.choice([5, 10, 20])
    cfg["projection_years"] = years
    st = {"weather_file": str(DATA / f"{site}_pvgis_sarah3_2005_2023.csv"), "n_runs": r.choice([3, 5, 8]),
          "years_per_run": years, "seed": seed, "collect_yearly": True, "target_year": 2026,
          "load_uncertainty": r.choice([0.0, 0.1, 0.2])}
    return cfg, st


def mc_case(seed: int) -> dict:
    from breos.montecarlo import MonteCarloSettings, run_montecarlo

    cfg, st = sample_mc(seed)
    row = {"seed": seed, "config": repr((cfg, st)), "status": "ok", "violations": "", "error": ""}
    try:
        thr = run_montecarlo(cfg, MonteCarloSettings(**st))
    except ValueError as e:
        row.update(status="refused", error=str(e)[:300])
        return row
    eco = run_montecarlo({**cfg, "battery_replacement_decision": "economic"}, MonteCarloSettings(**st))
    v = []
    draws = [c for c in ("run", "Year", "Weather_Year", "Load_Scale") if c in thr.yearly.columns]
    if not thr.yearly[draws].equals(eco.yearly[draws]):
        v.append("M1")
    npv_col = next(c for c in ("npv_savings", "NPV_Savings", "npv") if c in thr.runs.columns)
    d = eco.runs[npv_col].to_numpy() - thr.runs[npv_col].to_numpy()
    if (d < -0.005).any():
        v.append(f"M2:{d.min():.2f}")
    row.update(n_runs=len(thr.runs), gain_min=float(d.min()), gain_max=float(d.max()),
               thr_rep=float(thr.yearly["Replacements"].sum()), eco_rep=float(eco.yearly["Replacements"].sum()),
               violations=";".join(v), status="violation" if v else "ok")
    return row


def opt_case(seed: int) -> dict:
    r = random.Random(20_000_000 + seed)
    site = r.choice(list(S.SITES))
    batt: dict = {"eol_percentage": r.choice([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])}
    if r.random() < 0.4:
        batt.update(degradation_engine="blast", blast_model=r.choice(BLAST))
    else:
        batt["calendar_model"] = r.choice(CAL)
    if r.random() < 0.25:
        batt.update(replacement_min_remaining_years=r.choice([1.0, 2.0, 5.0]),
                    skipped_replacement_action=r.choice(["keep", "retire"]))
    over = {"battery": batt, "financials": {"discount_rate": r.choice([0.0, 0.03, 0.08])}}
    if r.random() < 0.3:
        over["costs"] = {"storage_cost_per_kwh": r.choice([150.0, 300.0, 900.0])}
    wkey = r.choice(["tmy", *S.YEARS])
    m, b = r.randint(2, 20), float(r.randint(1, 15))
    row = {"seed": seed, "config": repr((site, wkey, over, m, b)), "status": "ok", "violations": "", "error": ""}
    try:
        thr = S.score(S.design_study(site, S.site_config(site, over), S.weather(site, wkey)), m, b)
    except ValueError as e:
        row.update(status="refused", error=str(e)[:300])
        return row
    eco_over = S.merge(S.merge({}, over), {"battery": {"replacement_decision": "economic"}})
    eco = S.score(S.design_study(site, S.site_config(site, eco_over), S.weather(site, wkey)), m, b)
    v = []
    if eco["Projected_NPV"] < thr["Projected_NPV"] - 1e-9:
        v.append("O1")
    if eco["Projected_Threshold_Rule_NPV"] != thr["Projected_NPV"]:
        v.append(f"O2:{eco['Projected_Threshold_Rule_NPV'] - thr['Projected_NPV']:.3g}")
    if eco["Projected_Replacement_Decision_Projections"] != 1 + 2 * thr["Projected_Total_Replacements"]:
        v.append("O3")
    row.update(gain=eco["Projected_NPV"] - thr["Projected_NPV"], thr_rep=thr["Projected_Total_Replacements"],
               eco_rep=eco["Projected_Total_Replacements"], violations=";".join(v), status="violation" if v else "ok")
    return row


KINDS = {"app": app_case, "mc": mc_case, "opt": opt_case}


def guarded(args):
    kind, seed = args
    warnings.simplefilter("ignore")
    try:
        return KINDS[kind](seed)
    except Exception as e:  # noqa: BLE001 - every unexpected failure is a finding
        return {"seed": seed, "status": "error", "error": f"{type(e).__name__}: {e}"[:500],
                "traceback": traceback.format_exc()[-3000:], "violations": ""}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=list(KINDS))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    out = OUT / a.kind
    out.mkdir(parents=True, exist_ok=True)
    block = 50
    with mp.Pool(a.workers, maxtasksperchild=20) as pool:
        for b0 in range(a.start, a.start + a.count, block):
            path = out / f"{b0:07d}.pkl"
            if path.exists():
                continue
            t = time.time()
            rows = pool.map(guarded, [(a.kind, s) for s in range(b0, b0 + block)], chunksize=1)
            df = pd.DataFrame(rows)
            df.to_pickle(path)
            c = df["status"].value_counts().to_dict()
            print(f"{time.strftime('%H:%M:%S')} {a.kind} {b0}: {c} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()

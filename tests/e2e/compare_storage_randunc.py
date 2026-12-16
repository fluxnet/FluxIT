"""Side-by-side comparison of storage + random-uncertainty columns.

Targeted comparator for the new EP-aligned columns added in the
``output: single-point storage`` and ``output: Finkelstein & Sims 2001``
commits. Run after ``tests/e2e/e2e_run.py`` finishes.

Usage:
    python tests/e2e/compare_storage_randunc.py <test_folder>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# (ep_col, fluxit_col, label, unit)
PAIRS = [
    # Storage
    ("SH_SINGLE",   "SH_SINGLE",   "SH (storage)",     "W/m^2"),
    ("SLE_SINGLE",  "SLE_SINGLE",  "SLE (storage)",    "W/m^2"),
    ("SET_SINGLE",  "SET_SINGLE",  "SET (storage)",    "mm/hour"),
    ("SC_SINGLE",   "SC_SINGLE",   "SC (storage)",     "umol/m^2/s"),
    ("SH2O_SINGLE", "SH2O_SINGLE", "SH2O (storage)",   "mmol/m^2/s"),
    # Random uncertainty
    ("TAU_RANDUNC_HF",  "TAU_RANDUNC_HF",  "TAU randunc",  "kg/(m s^2)"),
    ("H_RANDUNC_HF",    "H_RANDUNC_HF",    "H randunc",    "W/m^2"),
    ("LE_RANDUNC_HF",   "LE_RANDUNC_HF",   "LE randunc",   "W/m^2"),
    ("ET_RANDUNC_HF",   "ET_RANDUNC_HF",   "ET randunc",   "mm/hour"),
    ("FC_RANDUNC_HF",   "FC_RANDUNC_HF",   "FC randunc",   "umol/m^2/s"),
    ("FH2O_RANDUNC_HF", "FH2O_RANDUNC_HF", "FH2O randunc", "mmol/m^2/s"),
    # Per-flux NR (EP-aligned)
    ("TAU_NR",  "TAU_NR",  "TAU nr",  "#"),
    ("H_NR",    "H_NR",    "H nr",    "#"),
    ("LE_NR",   "LE_NR",   "LE nr",   "#"),
    ("FC_NR",   "FC_NR",   "FC nr",   "#"),
    ("FH2O_NR", "FH2O_NR", "FH2O nr", "#"),
    # Wind/thermo extras (latest commit)
    ("AIR_MV",                    "AIR_MV",                    "molar vol moist air", "m^3/mol"),
    ("AIR_CP",                    "AIR_CP",                    "specific heat moist", "J/kg/K"),
    ("DRYAIR_PARTIAL_PRESSURE",   "DRYAIR_PARTIAL_PRESSURE",   "P_dry",            "kPa"),
    ("DRYAIR_MV",                 "DRYAIR_MV",                 "molar vol dry air", "m^3/mol"),
    ("VAPOR_DRYAIR_RATIO",        "VAPOR_DRYAIR_RATIO",        "rho_w/rho_d",      "kg/kg"),
    ("WS_MAX",                    "WS_MAX",                    "max wind speed",   "m/s"),
    ("WD_SIGMA",                  "WD_SIGMA",                  "WD stdev (Yamartino)", "deg"),
    ("U_UNROT",                   "U_UNROT",                   "U pre-rotation",   "m/s"),
    ("V_UNROT",                   "V_UNROT",                   "V pre-rotation",   "m/s"),
    ("W_UNROT",                   "W_UNROT",                   "W pre-rotation",   "m/s"),
]


def _fit_stats(ev: np.ndarray, cv: np.ndarray) -> dict:
    m = np.isfinite(ev) & np.isfinite(cv)
    if m.sum() < 3:
        return {"n": int(m.sum()), "slope": np.nan, "intercept": np.nan,
                "r2": np.nan, "rmse": np.nan, "max_abs": np.nan,
                "ep_mean": np.nan, "fluxit_mean": np.nan}
    e, c = ev[m], cv[m]
    if np.std(e) < 1e-30:
        slope, intercept = 1.0, float(np.mean(c - e))
    else:
        slope, intercept = np.polyfit(e, c, 1)
    pred = slope * e + intercept
    ss_res = float(np.sum((c - pred) ** 2))
    ss_tot = float(np.sum((c - np.mean(c)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else (1.0 if ss_res == 0 else np.nan)
    rmse = float(np.sqrt(np.mean((c - e) ** 2)))
    return {
        "n": int(m.sum()),
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "rmse": rmse,
        "max_abs": float(np.max(np.abs(c - e))),
        "ep_mean": float(np.mean(e)),
        "fluxit_mean": float(np.mean(c)),
    }


def main(folder: Path) -> int:
    ep_files = sorted(folder.glob("out_eddypro/*fluxnet*.csv"))
    fluxit_files = sorted(folder.glob("out_fluxit/*output*.csv"))
    if not ep_files or not fluxit_files:
        print(f"Missing outputs in {folder}")
        return 1

    ep = pd.read_csv(ep_files[-1], na_values=["-9999", "-9999.0", "NaN", ""])
    fluxit = pd.read_csv(fluxit_files[-1], na_values=["", "NaN", "-9999", "-9999.0"])
    ep["_slot"] = ep["TIMESTAMP_END"].astype(str)
    fluxit["_slot"] = fluxit["ts_label"].str.replace("_", "", regex=False)
    ep = ep.set_index("_slot").sort_index()
    fluxit = fluxit.set_index("_slot").sort_index()
    common = ep.index.intersection(fluxit.index)
    print(f"Common slots: {len(common)} (EP={len(ep)}, FluxIT={len(fluxit)})")
    print()
    print(f"{'Variable':<20}{'unit':<14}{'n':>5}  {'slope':>8}  {'inter':>10}  "
          f"{'R^2':>7}  {'RMSE':>10}  {'EP mean':>10}  {'FluxIT mean':>10}")
    print("-" * 110)

    for ep_col, fluxit_col, label, unit in PAIRS:
        if ep_col not in ep.columns or fluxit_col not in fluxit.columns:
            print(f"{label:<20}{unit:<14}     missing column "
                  f"(EP={ep_col in ep.columns}, FluxIT={fluxit_col in fluxit.columns})")
            continue
        ev = pd.to_numeric(ep.loc[common, ep_col], errors="coerce").to_numpy()
        cv = pd.to_numeric(fluxit.loc[common, fluxit_col], errors="coerce").to_numpy()
        s = _fit_stats(ev, cv)
        print(f"{label:<20}{unit:<14}{s['n']:>5}  {s['slope']:>8.4f}  "
              f"{s['intercept']:>10.3g}  {s['r2']:>7.4f}  "
              f"{s['rmse']:>10.3g}  {s['ep_mean']:>10.3g}  {s['fluxit_mean']:>10.3g}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(Path(sys.argv[1])))

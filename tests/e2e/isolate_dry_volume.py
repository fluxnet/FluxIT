"""Isolation test for EP_DIFFERENCES.md section 8 (dry molar volume from the sonic temperature).

    python tests/e2e/isolate_dry_volume.py <workspace> [<workspace> ...]

EddyPro divides a scalar covariance by ``Vd = R * T_sonic / p_d`` while FluxIT uses the
humidity-corrected air temperature, so every scalar flux EddyPro publishes is low by the
factor ``T_air / T_sonic`` of the slot. The rubric of ``docs/TESTING_DESIGN.md`` section 8
accepts that attribution only when the corrected regression returns to the pass band: this
tool regresses FluxIT on ``EP * T_sonic / T_air`` (both temperatures from EddyPro's own
``full_output``) next to the plain regression, for LE, FC and FH2O (H is untouched by the
molar volume). A workspace is a folder holding ``out_eddypro`` and ``out_fluxit``.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_compare import load_fluxit

# H is the control: the molar volume never enters it, so its corrected slope must move AWAY.
PAIRS = [("LE", "LE"), ("co2_flux", "FC"), ("h2o_flux", "FH2O"), ("H", "H (control)")]


def load_ep_full_output(ws: Path) -> pd.DataFrame:
    cands = sorted(ws.glob("out_eddypro/*full_output*.csv"))
    if not cands:
        raise SystemExit(f"{ws}: no full_output")
    df = pd.read_csv(cands[-1], skiprows=[0, 2], na_values=["-9999", "-9999.0", "NaN", ""])
    df["_slot"] = (df["date"].astype(str).str.replace("-", "", regex=False)
                   + df["time"].astype(str).str.replace(":", "", regex=False))
    return df.set_index("_slot").sort_index()


def ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan")
    slope, icpt = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return float(slope), float(icpt), r2


def main() -> None:
    print(f"{'workspace':34s} {'var':11s} {'n':>4s} {'slope':>8s} {'slope*Ts/Ta':>11s} {'r2':>8s} {'mean Ts/Ta':>10s}")
    for arg in sys.argv[1:]:
        ws = Path(arg)
        try:
            ep = load_ep_full_output(ws)
            fl = load_fluxit(ws)
        except SystemExit as e:   # a workspace without both outputs is reported, not fatal
            print(f"{ws.name:30s} skipped: {e}")
            continue
        both = ep.join(fl, how="inner", lsuffix="_ep", rsuffix="_fl")
        ratio = (pd.to_numeric(both["sonic_temperature"], errors="coerce")
                 / pd.to_numeric(both["air_temperature"], errors="coerce")).to_numpy(float)
        for ep_col, label in PAIRS:
            fl_col = label.split()[0]
            if fl_col not in fl.columns or ep_col not in ep.columns:
                continue
            e = pd.to_numeric(both[ep_col + ("_ep" if ep_col + "_ep" in both.columns else "")], errors="coerce").to_numpy(float)
            f = pd.to_numeric(both[fl_col + ("_fl" if fl_col + "_fl" in both.columns else "")], errors="coerce").to_numpy(float)
            s0, _, r2 = ols(e, f)
            s1, _, _ = ols(e * ratio, f)
            n = int(np.sum(np.isfinite(e) & np.isfinite(f)))
            print(f"{ws.name:34s} {label:11s} {n:4d} {s0:8.5f} {s1:11.5f} {r2:8.5f} {np.nanmean(ratio):10.5f}")


if __name__ == "__main__":
    main()

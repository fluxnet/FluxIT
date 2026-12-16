"""Test interpolation methods: verify gap filling after filtering.

Runs FluxIT with amplitude limits + WD filter + despiking to create gaps,
then tests each interpolation method to verify:
1. No crash
2. Zero NaN remaining in numeric columns after interpolation

Usage:
    python tests/e2e/test_interpolation.py <test_folder>
"""

import argparse
import configparser
import shutil
import subprocess
import sys
from pathlib import Path

METHODS = ["linear", "spline", "pchip", "akima", "nearest", "ffill"]


def run_fluxit(ini_path: Path) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, "-m", "fluxit.run",
         "--project-settings", str(ini_path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False, result.stderr[:2000]
    return True, ""


def check_output(out_dir: Path) -> tuple[int, int]:
    """Returns (n_rows, n_nan) from the latest output CSV."""
    import pandas as pd
    candidates = sorted(out_dir.glob("fluxit__*__output.csv"))
    if not candidates:
        return 0, -1
    df = pd.read_csv(candidates[-1], na_values=["", "NaN"])
    # Count NaN in numeric flux/concentration columns
    check_cols = [c for c in df.columns if any(
        c.startswith(p) for p in ["H", "FC", "FH2O", "TAU", "USTAR", "LE"]
    ) and "NREX" not in c and "SCF" not in c and "FLAG" not in c
      and "NUM_SPIKES" not in c]
    n_nan = 0
    for c in check_cols:
        n_nan += df[c].isna().sum()
    return len(df), n_nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("test_folder", type=Path)
    args = parser.parse_args()
    folder = args.test_folder.resolve()

    base_ini = sorted(f for f in folder.glob("fluxit_project_*.ini")
                       if "1file" not in f.stem.lower())[0]
    out_dir = folder / "out_fluxit"
    tmp_ini = folder / "_tmp_interp_test.ini"

    # Read base config
    cfg = configparser.ConfigParser(allow_no_value=True, comment_prefixes=(";",))
    cfg.optionxform = str
    cfg.read(str(base_ini), encoding="utf-8")

    # Enable filters to create gaps
    cfg.set("raw", "physical_thresholds", "basic")
    cfg.set("raw", "physical_thresholds.max.WS", "30.0")
    cfg.set("raw", "physical_thresholds.min.W", "-1.0")
    cfg.set("raw", "physical_thresholds.max.W", "1.0")
    cfg.set("raw", "physical_thresholds.min.T_SONIC", "233.15")
    cfg.set("raw", "physical_thresholds.max.T_SONIC", "323.15")
    cfg.set("raw", "physical_thresholds.min.CO2_MIXING_RATIO", "350e-6")
    cfg.set("raw", "physical_thresholds.max.CO2_MIXING_RATIO", "850e-6")
    cfg.set("raw", "physical_thresholds.min.H2O_MIXING_RATIO", "0.0")
    cfg.set("raw", "physical_thresholds.max.H2O_MIXING_RATIO", "40e-3")
    cfg.set("raw", "wind_direction.ranges", "20-60")
    cfg.set("raw", "despiking", "mauder13")
    cfg.set("raw", "despiking.mauder13.zlim", "7.0")
    cfg.set("raw", "despiking.mauder13.max_pass", "1")

    # Limit to 10 slots for speed
    cfg.set("project", "start_date", "2023-06-01T00:00")
    cfg.set("project", "end_date", "2023-06-01T05:00")

    print(f"Base config: {base_ini.name}")
    print(f"Filters: W=+-1, CO2=350-850, WD=20-60, mauder13 despiking")
    print(f"Slots: 10 (first 5 hours)")
    print()

    results = []
    for method in METHODS:
        cfg.set("raw", "interpolation", method)
        with open(tmp_ini, "w", encoding="utf-8") as f:
            cfg.write(f)

        # Clean output
        if out_dir.exists():
            for item in list(out_dir.rglob("*")):
                if item.is_file():
                    item.unlink()

        ok, err = run_fluxit(tmp_ini)
        if ok:
            n_rows, n_nan = check_output(out_dir)
            status = "PASS" if n_nan == 0 else f"FAIL ({n_nan} NaN)"
        else:
            n_rows, n_nan = 0, -1
            status = f"CRASH: {err[:200]}"

        results.append((method, ok, n_rows, n_nan, status))
        print(f"  {method:10s}: {status} ({n_rows} rows)")

    # Cleanup
    if tmp_ini.exists():
        tmp_ini.unlink()

    print()
    all_pass = all(r[1] and r[3] == 0 for r in results)
    if all_pass:
        print("ALL METHODS PASS")
    else:
        print("SOME METHODS FAILED")
        for method, ok, n_rows, n_nan, status in results:
            if not ok or n_nan != 0:
                print(f"  {method}: {status}")


if __name__ == "__main__":
    main()

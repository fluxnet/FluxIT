"""Compare the 4 consistency-run outputs and verify they match.

Loads the 4 CSVs from out_consistency/, aligns by ts_label,
and checks that all numeric columns are identical (within tolerance).

Usage:
    python tests/e2e/consistency_compare.py <test_folder>
    python tests/e2e/consistency_compare.py <test_folder> --atol 1e-10
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = "out_consistency"

MODES = [
    ("mode1_raw",         "Mode 1: raw"),
    ("mode2_cache",       "Mode 2: cache (after raw)"),
    ("mode3_store",       "Mode 3: store"),
    ("mode4_store_cache", "Mode 4: cache (after store)"),
]

# Columns to skip in comparison (metadata, not numeric results)
SKIP_COLS = {"project_id", "timestamp", "ts_label", "status", "reason",
             "file_path", "file_hash", "_slot"}


def load_mode(results_dir: Path, stem: str) -> pd.DataFrame:
    path = results_dir / f"{stem}.csv"
    if not path.exists():
        raise SystemExit(f"Missing: {path}")
    df = pd.read_csv(path, na_values=["", "NaN"])
    df["_slot"] = df["ts_label"].astype(str)
    return df.set_index("_slot").sort_index()


def compare_pair(ref: pd.DataFrame, other: pd.DataFrame,
                 ref_label: str, other_label: str,
                 atol: float) -> list[str]:
    """Compare two DataFrames, return list of discrepancy messages."""
    issues = []

    # Check row alignment
    if not ref.index.equals(other.index):
        missing = set(ref.index) - set(other.index)
        extra = set(other.index) - set(ref.index)
        if missing:
            issues.append(f"  slots in {ref_label} but not {other_label}: {sorted(missing)[:5]}")
        if extra:
            issues.append(f"  slots in {other_label} but not {ref_label}: {sorted(extra)[:5]}")
        shared = ref.index.intersection(other.index)
        ref = ref.loc[shared]
        other = other.loc[shared]

    # Check column sets
    ref_cols = set(ref.columns) - SKIP_COLS
    other_cols = set(other.columns) - SKIP_COLS
    if ref_cols != other_cols:
        only_ref = ref_cols - other_cols
        only_other = other_cols - ref_cols
        if only_ref:
            issues.append(f"  columns only in {ref_label}: {sorted(only_ref)[:10]}")
        if only_other:
            issues.append(f"  columns only in {other_label}: {sorted(only_other)[:10]}")

    # Compare numeric values
    common_cols = sorted(ref_cols & other_cols)
    n_checked = 0
    n_mismatch = 0
    mismatch_details = []

    for col in common_cols:
        r = pd.to_numeric(ref[col], errors="coerce")
        o = pd.to_numeric(other[col], errors="coerce")
        # Both NaN = match; one NaN other not = mismatch
        both_nan = r.isna() & o.isna()
        one_nan = r.isna() ^ o.isna()
        nan_mismatches = one_nan.sum()

        valid = r.notna() & o.notna()
        if valid.sum() == 0 and nan_mismatches == 0:
            continue

        n_checked += 1
        diff = np.abs(r[valid].values - o[valid].values)
        max_diff = diff.max() if len(diff) > 0 else 0.0

        if nan_mismatches > 0 or max_diff > atol:
            n_mismatch += 1
            parts = []
            if nan_mismatches > 0:
                parts.append(f"NaN mismatches={nan_mismatches}")
            if max_diff > atol:
                parts.append(f"max_diff={max_diff:.2e}")
            mismatch_details.append(f"    {col}: {', '.join(parts)}")

    if mismatch_details:
        issues.append(f"  {n_mismatch}/{n_checked} columns differ:")
        issues.extend(mismatch_details)

    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare consistency run outputs")
    parser.add_argument("test_folder", type=Path, help="Path to e2e test directory")
    parser.add_argument("--atol", type=float, default=1e-10,
                        help="Absolute tolerance for numeric comparison (default: 1e-10)")
    args = parser.parse_args()

    folder = args.test_folder.resolve()
    results_dir = folder / RESULTS_DIR

    if not results_dir.is_dir():
        raise SystemExit(f"No {RESULTS_DIR}/ found. Run consistency_run.py first.")

    # Load all 4 modes
    frames = {}
    for stem, label in MODES:
        frames[stem] = load_mode(results_dir, stem)
        n = len(frames[stem])
        print(f"  {label}: {n} slots")
    print()

    # Compare all modes against mode 1 (the reference)
    ref_stem, ref_label = MODES[0]
    ref = frames[ref_stem]
    all_ok = True

    for stem, label in MODES[1:]:
        print(f"Comparing {ref_label} vs {label}:")
        issues = compare_pair(ref, frames[stem], ref_label, label, args.atol)
        if issues:
            all_ok = False
            for line in issues:
                print(line)
        else:
            print("  MATCH (all numeric columns identical)")
        print()

    if all_ok:
        print("ALL MODES MATCH.")
    else:
        print("DIFFERENCES FOUND — see details above.")


if __name__ == "__main__":
    main()

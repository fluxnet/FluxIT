"""
QC comparison orchestrator — fluxit vs RFlux qcStat.

Two modes:

    Default (single slot)
        python run_compare.py
    Batch (full DE-Geb week, ~335 slots)
        python run_compare.py --batch

Both modes:
1. Run fluxit on the configured time window (writes per-slot Feather
   dumps at after_despike_raw_data + a multi-row output CSV with QC
   stats).
2. Invoke the R harness on the Feather(s).
3. Match fluxit QC values to R metrics via RFLUX_TO_FLUXIT and write
   per-slot diff and summary CSVs.

`--skip-fluxit` reuses existing outputs (debug aid, both modes).

Path-portability limitation
---------------------------

This harness was authored on a specific developer machine and has two
external dependencies that are absolute paths:

* The DE-Geb test dataset at
  ``<your e2e folder>\\de-geb\\``
  (referenced from ``configs/de-geb_qc-dump*.ini``).
* The RFlux R source tree at ``<RFlux clone>\\R\\``
  (named by the ``RFLUX_DIR`` env var, which ``qc_compare_r.R`` reads; no default).

Outputs (Feather dumps, fluxit CSV, R metrics CSV, comparison/summary)
are written into a dev-local ``OUTPUT_ROOT`` to keep the repo clean of
regenerable artifacts.  Adjust ``OUTPUT_ROOT`` below if your test data
folder lives elsewhere.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
# `<repo>/tests/e2e/qc_compare/run_compare.py` → repo root is 3 parents up.
REPO_ROOT = HERE.parent.parent.parent
R_SCRIPT = HERE / "qc_compare_r.R"

INI_SINGLE = HERE / "configs" / "de-geb_qc-dump.ini"
INI_BATCH  = HERE / "configs" / "de-geb_qc-dump-batch.ini"

# The configs name the test tree as ${E2E_ROOT} and the raw data as
# ${DATA_ROOT} (tests/e2e/e2e_paths.py); ``main`` refines ROOTS from the
# command line, and run_fluxit resolves a config into a copy beside the
# outputs before running it.
sys.path.insert(0, str(HERE.parent))
import e2e_paths  # noqa: E402

ROOTS = e2e_paths.roots()
# Outputs go to a dev-local folder under the test tree (regenerable; not versioned).
OUTPUT_ROOT = Path(ROOTS["E2E_ROOT"]) / "qc_compare"
OUT_SINGLE = OUTPUT_ROOT / "out"
OUT_BATCH  = OUTPUT_ROOT / "out_batch"


# Map: R metric name -> fluxit output column. None = R-only.
RFLUX_TO_FLUXIT: dict[str, str | None] = {
    # Source 1
    "FMR_H":   "H_FMR_STAT",
    "FMR_Fc":  "FC_FMR_STAT",
    "FMR_LE":  "LE_FMR_STAT",
    "FMR_TAU": "TAU_FMR_STAT",
    "LGD_H":   "H_LGD_STAT",
    "LGD_Fc":  "FC_LGD_STAT",
    "LGD_LE":  "LE_LGD_STAT",
    "LGD_TAU": "TAU_LGD_STAT",
    # Source 2
    "LSR_H":   "H_LSR_STAT",
    "LSR_Fc":  "FC_LSR_STAT",
    "LSR_LE":  "LE_LSR_STAT",
    "LSR_TAU": "TAU_LSR_STAT",
    # Source 3
    "HF5_u":   "U_HF5_STAT",     "HF5_v":   "V_HF5_STAT",     "HF5_w":   "W_HF5_STAT",
    "HF5_ts":  "T_SONIC_HF5_STAT",
    "HF5_co2": "CO2_MIXING_RATIO_HF5_STAT",  "HF5_h2o": "H2O_MIXING_RATIO_HF5_STAT",
    "HF10_u":   "U_HF10_STAT",   "HF10_v":   "V_HF10_STAT",   "HF10_w":   "W_HF10_STAT",
    "HF10_ts":  "T_SONIC_HF10_STAT",
    "HF10_co2": "CO2_MIXING_RATIO_HF10_STAT", "HF10_h2o": "H2O_MIXING_RATIO_HF10_STAT",
    "HD5_u":   "U_HD5_STAT",     "HD5_v":   "V_HD5_STAT",     "HD5_w":   "W_HD5_STAT",
    "HD5_ts":  "T_SONIC_HD5_STAT",
    "HD5_co2": "CO2_MIXING_RATIO_HD5_STAT",  "HD5_h2o": "H2O_MIXING_RATIO_HD5_STAT",
    "HD10_u":   "U_HD10_STAT",   "HD10_v":   "V_HD10_STAT",   "HD10_w":   "W_HD10_STAT",
    "HD10_ts":  "T_SONIC_HD10_STAT",
    "HD10_co2": "CO2_MIXING_RATIO_HD10_STAT", "HD10_h2o": "H2O_MIXING_RATIO_HD10_STAT",
    "KID_u":   "U_KID_STAT",     "KID_v":   "V_KID_STAT",     "KID_w":   "W_KID_STAT",
    "KID_ts":  "T_SONIC_KID_STAT",
    "KID_co2": "CO2_MIXING_RATIO_KID_STAT",  "KID_h2o": "H2O_MIXING_RATIO_KID_STAT",
    # Source 5
    "M98_H":   "H_M98_STAT",
    "M98_Fc":  "FC_M98_STAT",
    "M98_LE":  "LE_M98_STAT",
    "M98_TAU": "TAU_M98_STAT",
    # qcStat extras (per IPT variable)
    "Skew_u":   "U_SKEW_STAT",   "Skew_v":   "V_SKEW_STAT",   "Skew_w":   "W_SKEW_STAT",
    "Skew_ts":  "T_SONIC_SKEW_STAT",
    "Skew_co2": "CO2_MIXING_RATIO_SKEW_STAT", "Skew_h2o": "H2O_MIXING_RATIO_SKEW_STAT",
    "Kurt_u":   "U_KURT_STAT",   "Kurt_v":   "V_KURT_STAT",   "Kurt_w":   "W_KURT_STAT",
    "Kurt_ts":  "T_SONIC_KURT_STAT",
    "Kurt_co2": "CO2_MIXING_RATIO_KURT_STAT", "Kurt_h2o": "H2O_MIXING_RATIO_KURT_STAT",
    "KID0_u":   "U_KID0_STAT",   "KID0_v":   "V_KID0_STAT",   "KID0_w":   "W_KID0_STAT",
    "KID0_ts":  "T_SONIC_KID0_STAT",
    "KID0_co2": "CO2_MIXING_RATIO_KID0_STAT", "KID0_h2o": "H2O_MIXING_RATIO_KID0_STAT",
    "AL1_u":   "U_AL1_STAT",     "AL1_v":   "V_AL1_STAT",     "AL1_w":   "W_AL1_STAT",
    "AL1_ts":  "T_SONIC_AL1_STAT",
    "AL1_co2": "CO2_MIXING_RATIO_AL1_STAT",  "AL1_h2o": "H2O_MIXING_RATIO_AL1_STAT",
    "DDI_u":   "U_DDI_STAT",     "DDI_v":   "V_DDI_STAT",     "DDI_w":   "W_DDI_STAT",
    "DDI_ts":  "T_SONIC_DDI_STAT",
    "DDI_co2": "CO2_MIXING_RATIO_DDI_STAT",  "DDI_h2o": "H2O_MIXING_RATIO_DDI_STAT",
    "DIP_u":   "U_DIP_STAT",     "DIP_v":   "V_DIP_STAT",     "DIP_w":   "W_DIP_STAT",
    "DIP_ts":  "T_SONIC_DIP_STAT",
    "DIP_co2": "CO2_MIXING_RATIO_DIP_STAT",  "DIP_h2o": "H2O_MIXING_RATIO_DIP_STAT",
    # qcStat extras (per flux pair)
    "N0_H":   "H_N0_STAT",
    "N0_Fc":  "FC_N0_STAT",
    "N0_LE":  "LE_N0_STAT",
    "N0_TAU": "TAU_N0_STAT",
    "COV_wts":  "H_COV_STAT",
    "COV_wco2": "FC_COV_STAT",
    "COV_wh2o": "LE_COV_STAT",
    # Slot
    "SADiag": "SA_DIAG_ZERO_COUNT",
}

# FluxIT reports COV in SI; R reports in raw input units.
COV_UNIT_FACTOR = {
    "FC_COV_STAT": 1e6,
    "LE_COV_STAT": 1e3,
}


# ── Helpers ──────────────────────────────────────────────────────────────

def clean_dir(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def resolved_ini(ini: Path, out_root: Path) -> Path:
    """A copy of ``ini`` with the snapshots' ``${E2E_ROOT}`` / ``${DATA_ROOT}``
    placeholders resolved (``e2e_paths``), written beside the outputs so the
    configuration under ``configs/`` never changes."""
    out_root.mkdir(parents=True, exist_ok=True)
    dest = out_root / ini.name
    dest.write_text(e2e_paths.resolve(ini.read_text(encoding="utf-8"), ROOTS),
                    encoding="utf-8")
    return dest


def run_fluxit(ini: Path) -> Path:
    ini = resolved_ini(ini, OUTPUT_ROOT)
    cmd = [sys.executable, "-m", "fluxit.run", "--project-settings", str(ini)]
    print(f"[fluxit] $ {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    sys.stdout.write(res.stdout[-2000:])
    sys.stderr.write(res.stderr[-2000:])
    if res.returncode != 0:
        raise RuntimeError(f"fluxit run failed (exit {res.returncode})")


def parse_fluxit_csv(out_dir: Path) -> pd.DataFrame:
    csvs = sorted((out_dir / "fluxit").glob("fluxit__*__output.csv"))
    if not csvs:
        raise RuntimeError(f"No fluxit output CSV in {out_dir / 'fluxit'}")
    df = pd.read_csv(csvs[-1])
    if "ts_label" not in df.columns:
        raise RuntimeError("fluxit output CSV missing ts_label column")
    return df


def find_feather_dir(out_dir: Path) -> Path:
    fdir = out_dir / "feather"
    if not fdir.exists():
        raise RuntimeError(f"No feather directory at {fdir}")
    return fdir


def find_single_feather(out_dir: Path) -> Path:
    feathers = list((out_dir / "feather").rglob("*after_despike_raw_data*.feather"))
    if len(feathers) != 1:
        raise RuntimeError(f"Expected exactly one feather, got {len(feathers)}")
    return feathers[0]


def run_r_harness(mode: str, in_path: Path, out_csv: Path) -> None:
    cmd = ["Rscript", str(R_SCRIPT), mode, str(in_path), str(out_csv)]
    print(f"[R] $ {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    sys.stdout.write(res.stdout[-2000:])
    sys.stderr.write(res.stderr[-2000:])
    if res.returncode != 0:
        raise RuntimeError(f"R harness failed (exit {res.returncode})")


# ── Diff computation (vectorised, works for single or many slots) ────────

def build_diff(r_long: pd.DataFrame, fluxit_wide: pd.DataFrame) -> pd.DataFrame:
    """Build a long diff frame: one row per (slot, r_metric)."""
    rows: list[dict] = []
    fluxit_wide = fluxit_wide.set_index("ts_label")
    fluxit_index = fluxit_wide.index.astype(str)
    for slot in sorted(r_long["slot"].unique()):
        fluxit_slot = str(slot)
        # fluxit ts_label uses no underscore between date and time:
        # "202306010030". The R harness emits "20230601_0030".
        # Try both.
        candidate_keys = [fluxit_slot, fluxit_slot.replace("_", "")]
        fluxit_key = None
        for k in candidate_keys:
            if k in fluxit_index:
                fluxit_key = k
                break
        fluxit_row = fluxit_wide.loc[fluxit_key] if fluxit_key is not None else None
        r_slot = r_long[r_long["slot"] == slot].set_index("metric")["value"]
        for r_name, fluxit_label in RFLUX_TO_FLUXIT.items():
            r_val = r_slot.get(r_name)
            fluxit_val = None
            note = ""
            if fluxit_label is None:
                note = "R-only"
            elif fluxit_row is None:
                note = "no fluxit row for this slot"
            elif fluxit_label not in fluxit_row.index:
                note = f"fluxit column missing: {fluxit_label}"
            else:
                fluxit_val = fluxit_row[fluxit_label]
                if fluxit_label in COV_UNIT_FACTOR and pd.notna(fluxit_val):
                    fluxit_val = float(fluxit_val) * COV_UNIT_FACTOR[fluxit_label]
            diff = None
            rel = None
            if r_val is not None and fluxit_val is not None and pd.notna(r_val) and pd.notna(fluxit_val):
                try:
                    diff = float(fluxit_val) - float(r_val)
                    rel = abs(diff) / max(abs(float(r_val)), 1e-12)
                except Exception:
                    pass
            rows.append({
                "slot": slot,
                "r_metric": r_name,
                "fluxit_label": fluxit_label,
                "r_value": r_val,
                "fluxit_value": fluxit_val,
                "abs_diff": diff,
                "rel_diff": rel,
                "note": note,
            })
    return pd.DataFrame(rows)


def tier(rel: float | None) -> str:
    if rel is None or pd.isna(rel):
        return "n/a"
    if rel < 1e-9:
        return "EXACT"
    if rel < 1e-6:
        return "fp-eq"
    if rel < 1e-3:
        return "match"
    if rel < 1e-2:
        return "minor"
    return "differ"


def summarise_per_metric(diff: pd.DataFrame) -> pd.DataFrame:
    """Per-metric summary across all slots."""
    agg: list[dict] = []
    for m, grp in diff.groupby("r_metric", sort=False):
        rel = grp["rel_diff"].dropna()
        n_total = len(grp)
        n_compared = len(rel)
        agg.append({
            "r_metric": m,
            "fluxit_label": grp["fluxit_label"].iloc[0],
            "n_slots": n_total,
            "n_compared": n_compared,
            "n_match_1e3": int((rel < 1e-3).sum()),
            "n_minor_1e2": int(((rel >= 1e-3) & (rel < 1e-2)).sum()),
            "n_differ":    int((rel >= 1e-2).sum()),
            "rel_diff_max":  float(rel.max())  if n_compared else float("nan"),
            "rel_diff_p99":  float(rel.quantile(0.99)) if n_compared else float("nan"),
            "rel_diff_p50":  float(rel.median())       if n_compared else float("nan"),
        })
    return pd.DataFrame(agg)


def print_summary(diff: pd.DataFrame, summary: pd.DataFrame, n_slots: int) -> None:
    n_total = len(diff)
    rel = diff["rel_diff"].dropna()
    n_cmp = len(rel)
    tier_counts = diff["rel_diff"].apply(tier).value_counts().to_dict()

    print(f"\n[batch summary]  {n_slots} slots × {len(RFLUX_TO_FLUXIT)} metrics = {n_total} rows")
    print(f"  Compared (R & fluxit both available): {n_cmp}")
    for t in ("EXACT", "fp-eq", "match", "minor", "differ", "n/a"):
        cnt = tier_counts.get(t, 0)
        print(f"  {t:6s}  {cnt}")
    print()
    print("Per-metric summary (max rel_diff across slots, top 20 worst):")
    s = summary.sort_values("rel_diff_max", ascending=False).head(20)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 50)
    print(s.to_string(index=False))


# ── Mode dispatch ────────────────────────────────────────────────────────

def run_single(skip_fluxit: bool) -> None:
    if not skip_fluxit:
        clean_dir(OUT_SINGLE)
        run_fluxit(INI_SINGLE)
    feather = find_single_feather(OUT_SINGLE)
    print(f"[feather] {feather}")
    r_csv = OUT_SINGLE / "r_metrics.csv"
    run_r_harness("--single", feather, r_csv)
    r_wide = pd.read_csv(r_csv)
    r_long = r_wide.assign(slot="single").rename(columns={"metric": "metric"})[["slot", "metric", "value"]]
    fluxit_wide = parse_fluxit_csv(OUT_SINGLE)
    fluxit_wide = fluxit_wide.assign(ts_label="single")  # match the synthetic slot label
    diff = build_diff(r_long, fluxit_wide)
    summary = summarise_per_metric(diff)
    diff.to_csv(OUT_SINGLE / "comparison.csv", index=False)
    summary.to_csv(OUT_SINGLE / "summary.csv", index=False)
    print_summary(diff, summary, n_slots=1)


def run_batch(skip_fluxit: bool, ini: Path | None = None, out: Path | None = None,
              skip_r: bool = False) -> None:
    ini = ini or INI_BATCH
    out = out or OUT_BATCH
    if not skip_fluxit:
        # A fluxit-only re-run (--skip-r) must not lose the R metrics.
        stash = None
        r_csv_path = out / "r_metrics_long.csv"
        if skip_r and r_csv_path.exists():
            stash = r_csv_path.read_bytes()
        clean_dir(out)
        run_fluxit(ini)
        if stash is not None:
            r_csv_path.write_bytes(stash)
    fdir = find_feather_dir(out)
    r_csv = out / "r_metrics_long.csv"
    if not skip_r:
        run_r_harness("--batch", fdir, r_csv)
    r_long = pd.read_csv(r_csv)
    fluxit_wide = parse_fluxit_csv(out)
    diff = build_diff(r_long, fluxit_wide)
    summary = summarise_per_metric(diff)
    diff.to_csv(out / "comparison.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    n_slots = r_long["slot"].nunique()
    print_summary(diff, summary, n_slots=n_slots)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", action="store_true",
                   help="Run on the full DE-Geb week (~335 slots) instead of one slot")
    p.add_argument("--skip-fluxit", action="store_true",
                   help="Reuse existing fluxit outputs and feather dump")
    p.add_argument("--skip-r", action="store_true",
                   help="Reuse an existing r_metrics_long.csv (batch mode)")
    p.add_argument("--ini", type=Path, default=None,
                   help="Batch mode: project INI to run (default: DE-Geb week). "
                        "Must write its outputs under the --out root "
                        "(<out>/fluxit + <out>/feather).")
    p.add_argument("--out", type=Path, default=None,
                   help="Batch mode: output root matching the INI's output/"
                        "intermediate dirs (default: OUT_BATCH)")
    e2e_paths.add_root_arguments(p)
    args = p.parse_args()
    global OUTPUT_ROOT, OUT_SINGLE, OUT_BATCH
    ROOTS.update(e2e_paths.roots(args))
    missing = e2e_paths.check(ROOTS)
    if missing:
        sys.exit("The configs' roots do not resolve:\n  " + "\n  ".join(missing))
    OUTPUT_ROOT = Path(ROOTS["E2E_ROOT"]) / "qc_compare"
    OUT_SINGLE, OUT_BATCH = OUTPUT_ROOT / "out", OUTPUT_ROOT / "out_batch"
    if args.batch:
        run_batch(args.skip_fluxit, ini=args.ini, out=args.out, skip_r=args.skip_r)
    else:
        run_single(args.skip_fluxit)


if __name__ == "__main__":
    main()

"""Run FluxIT in 4 modes that must produce identical results.

Mode 1: from raw data          (clean everything)
Mode 2: from reuse cache       (keep cache from mode 1, clear output)
Mode 3: from store             (clean everything, onboard, then process)
Mode 4: from reuse cache       (keep cache from mode 3, clear output)

Creates a temporary project INI per mode with the right settings,
saves each output to out_consistency/<mode>.csv in the test folder.

Usage:
    python tests/e2e/consistency_run.py <test_folder>
"""

import argparse
import configparser
import shutil
import subprocess
import sys
import time
from pathlib import Path

RESULTS_DIR = "out_consistency"


def find_project_ini(folder: Path) -> Path:
    matches = sorted(folder.glob("fluxit_project_*.ini"))
    if not matches:
        raise SystemExit(f"No fluxit_project_*.ini in {folder}")
    return matches[0]


def clean_output_dir(folder: Path) -> None:
    """Remove output CSVs and project INIs from out_fluxit, keep cache/store."""
    out = folder / "out_fluxit"
    if not out.exists():
        return
    for f in out.iterdir():
        if f.is_file():
            f.unlink()


def clean_everything(folder: Path) -> None:
    """Wipe out_fluxit entirely (output, cache, store)."""
    out = folder / "out_fluxit"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()


def write_temp_ini(base_ini: Path, overrides: dict, dest: Path) -> Path:
    """Copy the project INI with key overrides applied."""
    cfg = configparser.ConfigParser(allow_no_value=True, comment_prefixes=(";",))
    cfg.optionxform = str  # preserve case
    cfg.read(str(base_ini), encoding="utf-8")

    for dotkey, value in overrides.items():
        section, key = dotkey.rsplit(".", 1)
        if not cfg.has_section(section):
            cfg.add_section(section)
        if value is None:
            cfg.remove_option(section, key)
        else:
            cfg.set(section, key, value)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        cfg.write(f)
    return dest


def run_fluxit(ini_path: Path, command: str | None = None) -> tuple[bool, float]:
    """Run fluxit with the given INI. Returns (success, elapsed_seconds)."""
    cmd = [sys.executable, "-m", "fluxit.run"]
    if command:
        cmd.append(command)
    cmd.extend(["--project-settings", str(ini_path)])

    t0 = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0

    if result.returncode != 0:
        print(f"    FAILED (exit {result.returncode})")
        if result.stderr:
            print(result.stderr[:2000])
        return False, elapsed
    return True, elapsed


def find_latest_output(folder: Path) -> Path | None:
    """Find the most recent fluxit output CSV in out_fluxit/."""
    out = folder / "out_fluxit"
    candidates = sorted(out.glob("fluxit__*__output.csv"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def save_result(folder: Path, output_csv: Path, mode_name: str) -> Path:
    """Copy the output CSV to out_consistency/<mode>.csv."""
    dest_dir = folder / RESULTS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{mode_name}.csv"
    shutil.copy2(output_csv, dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FluxIT consistency tests (4 modes)")
    parser.add_argument("test_folder", type=Path, help="Path to e2e test directory")
    args = parser.parse_args()

    folder = args.test_folder.resolve()
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    base_ini = find_project_ini(folder)
    out_fluxit = folder / "out_fluxit"
    store_dir = out_fluxit / "store"
    tmp_dir = folder / RESULTS_DIR / "_tmp"
    results_dir = folder / RESULTS_DIR

    # Clean results from prior consistency runs
    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True)

    print(f"Base project: {base_ini.name}")
    print()

    # ── Mode 1: from raw data ───────────────────────────────────────────────
    print("Mode 1: from raw data")
    clean_everything(folder)
    ini1 = write_temp_ini(base_ini, {
        "reuse.prior_results_folder": None,  # no reuse
        "io.store_dir": None,                # no store
    }, tmp_dir / "mode1.ini")
    ok, t = run_fluxit(ini1)
    if not ok:
        raise SystemExit("Mode 1 failed")
    out = find_latest_output(folder)
    if not out:
        raise SystemExit("Mode 1 produced no output")
    save_result(folder, out, "mode1_raw")
    print(f"    done ({t:.1f}s) -> {out.name}")

    # ── Mode 2: from reuse cache (after mode 1) ────────────────────────────
    print("Mode 2: from reuse cache (after mode 1)")
    clean_output_dir(folder)  # remove CSVs/INIs but keep reuse_cache/
    ini2 = write_temp_ini(base_ini, {
        "reuse.prior_results_folder": str(out_fluxit),
        "io.store_dir": None,
    }, tmp_dir / "mode2.ini")
    ok, t = run_fluxit(ini2)
    if not ok:
        raise SystemExit("Mode 2 failed")
    out = find_latest_output(folder)
    if not out:
        raise SystemExit("Mode 2 produced no output")
    save_result(folder, out, "mode2_cache")
    print(f"    done ({t:.1f}s) -> {out.name}")

    # ── Mode 3: from store (onboard + process) ─────────────────────────────
    print("Mode 3: from store (onboard + process)")
    clean_everything(folder)
    ini3 = write_temp_ini(base_ini, {
        "reuse.prior_results_folder": None,
        "io.store_dir": str(store_dir),
    }, tmp_dir / "mode3.ini")
    # Step 1: onboard
    ok, t1 = run_fluxit(ini3, "onboard")
    if not ok:
        raise SystemExit("Mode 3 onboard failed")
    print(f"    onboard done ({t1:.1f}s)")
    # Step 2: process from store
    ok, t2 = run_fluxit(ini3, "process")
    if not ok:
        raise SystemExit("Mode 3 process failed")
    out = find_latest_output(folder)
    if not out:
        raise SystemExit("Mode 3 produced no output")
    save_result(folder, out, "mode3_store")
    print(f"    process done ({t2:.1f}s) -> {out.name}")

    # ── Mode 4: from reuse cache (after mode 3) ────────────────────────────
    print("Mode 4: from reuse cache (after mode 3)")
    clean_output_dir(folder)  # remove CSVs but keep reuse_cache/ and store/
    ini4 = write_temp_ini(base_ini, {
        "reuse.prior_results_folder": str(out_fluxit),
        "io.store_dir": str(store_dir),
    }, tmp_dir / "mode4.ini")
    ok, t = run_fluxit(ini4)
    if not ok:
        raise SystemExit("Mode 4 failed")
    out = find_latest_output(folder)
    if not out:
        raise SystemExit("Mode 4 produced no output")
    save_result(folder, out, "mode4_store_cache")
    print(f"    done ({t:.1f}s) -> {out.name}")

    # Clean up temp INIs
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    print(f"\nAll 4 outputs saved to {results_dir}")
    print("Run consistency_compare.py to check they match.")


if __name__ == "__main__":
    main()

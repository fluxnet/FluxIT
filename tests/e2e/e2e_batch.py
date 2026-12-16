"""Run e2e tests in parallel with isolated output folders.

Each test gets its own output directories (out_fluxit/, out_eddypro/) under
a per-test workspace, so multiple tests can run simultaneously without
interfering. Raw data is shared (read-only).

Usage:
    python tests/e2e/e2e_batch.py                      # run ALL tests
    python tests/e2e/e2e_batch.py test6 test10          # run by name (substring match)
    python tests/e2e/e2e_batch.py bedor_test1           # run a specific snapshot
    python tests/e2e/e2e_batch.py --random 5            # run 5 randomly-picked tests
    python tests/e2e/e2e_batch.py --random 5 --seed 42  # reproducible random selection
    python tests/e2e/e2e_batch.py --list                # list available tests
    python tests/e2e/e2e_batch.py --workers 4           # limit parallelism
    python tests/e2e/e2e_batch.py --fluxit-only             # skip EddyPro
    python tests/e2e/e2e_batch.py --no-compare          # skip comparison step

Paths
-----

The FluxIT project files (`fluxit_project_*.ini`) and EP project files
(`*.eddypro`) snapshotted under `tests/e2e/configs/` name their raw data
and the dev-local test tree through two placeholders, `${DATA_ROOT}` and
`${E2E_ROOT}` (`e2e_paths.py`). Each resolves from `--data-root` /
`--e2e-root`, else `FLUXIT_E2E_DATA_ROOT` / `FLUXIT_E2E_ROOT`, else the
authoring machine's path, when a snapshot is copied into its workspace; the
snapshot itself never changes. The workspace root is `<E2E_ROOT>/batch_runs`.
Until 2026-10-19 the snapshots held the absolute paths, and a fresh machine
had to edit them by hand (NEXT.md, "Test harness and CI").

Caveats
-------

* `eddypro_fcc.exe` runs after `eddypro_rp.exe` whenever the project needs
  it (an in-situ spectral correction, Horst 1997 / Ibrom et al. 2007 / Fratini et al. 2012,
  or the ensemble spectra outputs; `e2e_run.ep_needs_fcc`), its log in
  `ep_fcc.log`. Those projects stop at `-9999` fluxes after rp alone.
* The default subprocess timeout is 600 s (10 min) per stage. For
  long-period tests this may be insufficient. Adjust `--timeout-sec`
  or run those tests interactively via `e2e_run.py`.
"""

from __future__ import annotations

import argparse
import configparser
import random
import re
import shutil
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from e2e_run import EDDYPRO_FCC, ep_needs_fcc  # noqa: E402
import e2e_paths  # noqa: E402
CONFIGS_DIR = SCRIPT_DIR / "configs"
COMPARE_SCRIPT = SCRIPT_DIR / "e2e_compare.py"
# EddyPro binary. Overridable so the harness is reproducible on a machine with
# a different install location or version:
#     set FLUXIT_EDDYPRO_RP=D:\apps\EddyPro-7.0.9\bin\eddypro_rp.exe
# The default is the install this comparison campaign was run against; the
# version actually used is recorded alongside the regression results.
EDDYPRO_RP = Path(os.environ.get(
    "FLUXIT_EDDYPRO_RP",
    r"C:\Program Files\LI-COR\EddyPro-7.0.9\bin\eddypro_rp.exe"))

# Workspace root for isolated output dirs (outside the repo): under the test
# tree the snapshots name as ${E2E_ROOT}.
def workspace_root(roots: dict[str, str]) -> Path:
    return Path(roots["E2E_ROOT"]) / "batch_runs"


def discover_tests() -> list[Path]:
    """Return sorted list of test config directories."""
    if not CONFIGS_DIR.is_dir():
        return []
    return sorted(
        d for d in CONFIGS_DIR.iterdir()
        if d.is_dir() and any(d.glob("fluxit_project_*.ini"))
    )


def match_tests(tests: list[Path], patterns: list[str]) -> list[Path]:
    """Filter tests by substring match against folder name."""
    if not patterns:
        return tests
    matched = []
    for t in tests:
        if any(p.lower() in t.name.lower() for p in patterns):
            matched.append(t)
    return matched


# ---------------------------------------------------------------------------
# Per-test workspace setup
# ---------------------------------------------------------------------------

def _replace_ini_value(text: str, key: str, new_value: str) -> str:
    """Replace a key=value line in INI text, preserving formatting."""
    import re
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)(.*)$", re.MULTILINE)
    escaped = new_value.replace("\\", "\\\\")
    return pattern.sub(rf"\g<1>{escaped}", text)


def _rewrite_fluxit_config(src_ini: Path, out_dir: Path, store_dir: Path,
                           roots: dict[str, str]) -> Path:
    """Copy FluxIT config with its placeholders resolved, overriding
    output_dir and store_dir to isolated paths."""
    text = e2e_paths.resolve(src_ini.read_text(encoding="utf-8"), roots)
    text = _replace_ini_value(text, "output_dir", str(out_dir))
    text = _replace_ini_value(text, "store_dir", str(store_dir))
    # Uncomment store_dir if it was commented out
    store_escaped = str(store_dir).replace("\\", "\\\\")
    text = re.sub(r"^;\s*store_dir\s*=.*$", f"store_dir = {store_escaped}",
                  text, flags=re.MULTILINE)
    dest = out_dir.parent / src_ini.name
    dest.write_text(text, encoding="utf-8")
    return dest


def _rewrite_ep_config(src_ep: Path, out_dir: Path, roots: dict[str, str]) -> Path:
    """Copy EP config with its placeholders resolved, overriding out_path to
    the isolated path."""
    text = e2e_paths.resolve(src_ep.read_text(encoding="utf-8"), roots)
    text = _replace_ini_value(text, "out_path", str(out_dir))
    dest = out_dir.parent / src_ep.name
    dest.write_text(text, encoding="utf-8")
    return dest


def setup_workspace(test_dir: Path, run_ep: bool = True, run_fluxit: bool = True,
                    roots: dict[str, str] | None = None) -> dict:
    """Create an isolated workspace for one test. Returns paths dict.

    Only the outputs of the legs that will run are wiped: a --fluxit-only run
    must not delete the EddyPro output of an earlier run, which may include
    the manually-run fcc stage (eddypro_spectral_analysis) and is expensive to
    regenerate; likewise --ep-only keeps FluxIT's output and store.
    """
    roots = roots or e2e_paths.roots()
    ws = workspace_root(roots) / test_dir.name
    out_fluxit = ws / "out_fluxit"
    out_ep = ws / "out_eddypro"
    store = ws / "store.fluxit"

    # Clean previous run -- only for the legs about to run
    to_clean = ([out_fluxit, store] if run_fluxit else []) + ([out_ep] if run_ep else [])
    for d in to_clean:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    for d in (out_fluxit, out_ep, store):
        d.mkdir(parents=True, exist_ok=True)

    # Rewrite configs with isolated output paths
    fluxit_candidates = sorted(
        f for f in test_dir.glob("fluxit_project_*.ini")
        if "1file" not in f.stem.lower()
    )
    ep_candidates = sorted(
        f for f in test_dir.glob("*.eddypro")
        if "1file" not in f.stem.lower() and "minimal" not in f.stem.lower()
    )

    fluxit_ini = (_rewrite_fluxit_config(fluxit_candidates[0], out_fluxit, store, roots)
                  if fluxit_candidates else None)
    ep_ini = _rewrite_ep_config(ep_candidates[0], out_ep, roots) if ep_candidates else None

    return {
        "test_name": test_dir.name,
        "test_dir": test_dir,
        "workspace": ws,
        "out_fluxit": out_fluxit,
        "out_ep": out_ep,
        "store": store,
        "fluxit_ini": fluxit_ini,
        "ep_ini": ep_ini,
    }


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def run_one_test(test_dir: Path, run_ep: bool, run_fluxit: bool, run_compare: bool,
                 timeout_sec: int = 600, roots: dict[str, str] | None = None) -> dict:
    """Run EP + FluxIT + compare for one test. Returns result dict."""
    t0 = time.perf_counter()
    result = {
        "test": test_dir.name,
        "ep_ok": None,
        "fluxit_ok": None,
        "compare_output": None,
        "errors": [],
    }

    try:
        ws = setup_workspace(test_dir, run_ep=run_ep, run_fluxit=run_fluxit, roots=roots)
    except Exception as e:
        result["errors"].append(f"setup failed: {e}")
        result["elapsed"] = time.perf_counter() - t0
        return result

    # Run EddyPro
    if run_ep and ws["ep_ini"]:
        try:
            t_ep = time.perf_counter()
            # EddyPro unzips GHG archives by shelling out to a bare 7z.exe it
            # ships next to eddypro_rp.exe (e2e_run._ep_env): without its bin
            # folder on PATH every archive fails with Error(14) and the run
            # exits 1 in seconds. The ASCII-input tests never noticed.
            ep_env = dict(os.environ)
            ep_env["PATH"] = str(EDDYPRO_RP.parent) + os.pathsep + ep_env.get("PATH", "")
            proc = subprocess.run(
                [str(EDDYPRO_RP), str(ws["ep_ini"])],
                cwd=str(ws["workspace"]),
                capture_output=True, text=True, timeout=timeout_sec,
                env=ep_env,
            )
            (ws["workspace"] / "ep_run.log").write_text(
                (proc.stdout or "") + (proc.stderr or ""), encoding="utf-8", errors="replace")
            result["ep_time"] = time.perf_counter() - t_ep
            # EP sometimes returns non-zero even on success (Fortran STOP).
            # Check stdout for the success marker as fallback.
            graceful = "executed gracefully" in (proc.stdout or "")
            result["ep_ok"] = proc.returncode == 0 or graceful
            if not result["ep_ok"]:
                result["errors"].append(f"EP exit {proc.returncode}")
            elif ep_needs_fcc(ws["ep_ini"]):
                # An in-situ spectral correction: rp wrote no fluxes, fcc finishes
                # the run from rp's binned (co)spectra (e2e_run.ep_needs_fcc).
                t_fcc = time.perf_counter()
                fcc = subprocess.run(
                    [str(EDDYPRO_FCC), str(ws["ep_ini"])],
                    cwd=str(ws["workspace"]),
                    capture_output=True, text=True, timeout=timeout_sec,
                    env=ep_env,
                )
                (ws["workspace"] / "ep_fcc.log").write_text(
                    (fcc.stdout or "") + (fcc.stderr or ""), encoding="utf-8", errors="replace")
                result["fcc_time"] = time.perf_counter() - t_fcc
                result["ep_ok"] = fcc.returncode == 0 or "executed gracefully" in (fcc.stdout or "")
                if not result["ep_ok"]:
                    result["errors"].append(f"EP fcc exit {fcc.returncode}")
        except Exception as e:
            result["ep_ok"] = False
            result["errors"].append(f"EP exception: {e}")

    # Run FluxIT
    if run_fluxit and ws["fluxit_ini"]:
        try:
            t_fluxit = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-m", "fluxit.run",
                 "--project-settings", str(ws["fluxit_ini"])],
                capture_output=True, text=True, timeout=timeout_sec,
            )
            result["fluxit_time"] = time.perf_counter() - t_fluxit
            result["fluxit_ok"] = proc.returncode == 0
            if not result["fluxit_ok"]:
                result["errors"].append(f"FluxIT exit {proc.returncode}")
                if proc.stderr:
                    result["errors"].append(proc.stderr[:500])
        except Exception as e:
            result["fluxit_ok"] = False
            result["errors"].append(f"FluxIT exception: {e}")

    # Check for slot-level errors in FluxIT output
    if result.get("fluxit_ok"):
        fluxit_csvs = sorted(ws["out_fluxit"].glob("*output*.csv"))
        if fluxit_csvs:
            import csv
            with open(fluxit_csvs[-1], encoding="utf-8") as f:
                reader = csv.DictReader(f)
                n_err = sum(1 for row in reader if row.get("status") == "error")
            if n_err > 0:
                result["fluxit_slot_errors"] = n_err
                result["errors"].append(f"FluxIT: {n_err} slot errors")

    # Compare
    if run_compare and result.get("ep_ok") and result.get("fluxit_ok"):
        try:
            proc = subprocess.run(
                [sys.executable, str(COMPARE_SCRIPT), str(ws["workspace"])],
                capture_output=True, text=True, timeout=120,
            )
            result["compare_output"] = proc.stdout
            if proc.returncode != 0:
                result["errors"].append("compare failed")
        except Exception as e:
            result["errors"].append(f"compare exception: {e}")

    result["elapsed"] = time.perf_counter() - t0
    return result


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_summary(results: list[dict]) -> None:
    """Print a summary table of all test results."""
    print("\n" + "=" * 80)
    print("  BATCH RESULTS")
    print("=" * 80)
    print(f"  {'Test':<40s} {'EP':>5s} {'FluxIT':>5s} {'Errs':>5s} {'Time':>8s}")
    print("  " + "-" * 68)

    all_pass = True
    for r in results:
        ep = "PASS" if r.get("ep_ok") else ("SKIP" if r["ep_ok"] is None else "FAIL")
        fluxit = "PASS" if r.get("fluxit_ok") else ("SKIP" if r["fluxit_ok"] is None else "FAIL")
        n_err = len(r.get("errors", []))
        elapsed = r.get("elapsed", 0)
        status_char = " " if n_err == 0 else "!"
        print(f"{status_char} {r['test']:<40s} {ep:>5s} {fluxit:>5s} {n_err:>5d} {elapsed:>7.1f}s")
        if n_err > 0:
            all_pass = False
            for e in r["errors"]:
                print(f"    -> {e[:100]}")

    print()
    if all_pass:
        print("  All tests passed.")
    else:
        failed = [r["test"] for r in results if r.get("errors")]
        print(f"  {len(failed)} test(s) with errors: {', '.join(failed)}")

    # Print comparison details for passing tests
    for r in results:
        if r.get("compare_output"):
            print(f"\n{'=' * 80}")
            print(f"  {r['test']} -- comparison")
            print("=" * 80)
            print(r["compare_output"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run e2e tests in parallel with isolated outputs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "tests", nargs="*", default=[],
        help="Test name substrings to match (default: all tests)",
    )
    parser.add_argument("--list", action="store_true", help="List available tests and exit")
    parser.add_argument("--random", type=int, default=None, metavar="N",
                        help="Pick N tests at random from those matching the "
                             "name filter (or from all tests if no filter). "
                             "Useful for spot-checking a large config corpus.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for --random selection (for reproducibility).")
    parser.add_argument("--workers", type=int, default=3, help="Max parallel tests (default: 3)")
    parser.add_argument("--fluxit-only", action="store_true", help="Skip EddyPro")
    parser.add_argument("--ep-only", action="store_true", help="Skip FluxIT")
    parser.add_argument("--no-compare", action="store_true", help="Skip comparison step")
    parser.add_argument("--timeout-sec", type=int, default=600,
                        help="Per-subprocess timeout in seconds (default: 600). "
                             "Long-period in_situ tests may need more.")
    e2e_paths.add_root_arguments(parser)
    args = parser.parse_args()

    roots = e2e_paths.roots(args)
    missing = e2e_paths.check(roots)
    if missing:
        print("The snapshots' roots do not resolve:\n  " + "\n  ".join(missing))
        return
    print("Roots: " + ", ".join(f"${{{k}}} = {v}" for k, v in roots.items()))

    all_tests = discover_tests()
    if not all_tests:
        print(f"No test configs found in {CONFIGS_DIR}")
        return

    if args.list:
        print(f"Available tests ({len(all_tests)}):")
        for t in all_tests:
            print(f"  {t.name}")
        return

    selected = match_tests(all_tests, args.tests)
    if not selected:
        print(f"No tests matched: {args.tests}")
        print(f"Available: {[t.name for t in all_tests]}")
        return

    if args.random is not None:
        if args.random < 1:
            print(f"--random must be >= 1; got {args.random}")
            return
        rng = random.Random(args.seed)
        if args.random >= len(selected):
            print(f"--random {args.random} >= {len(selected)} matched test(s); "
                  f"running all of them.")
        else:
            selected = rng.sample(selected, args.random)
            selected.sort(key=lambda t: t.name)
            seed_str = f", seed={args.seed}" if args.seed is not None else ""
            print(f"Randomly selected {len(selected)} test(s){seed_str}.")

    run_ep = not args.fluxit_only
    run_fluxit = not args.ep_only
    run_compare = not args.no_compare and run_ep and run_fluxit

    workspace_root(roots).mkdir(parents=True, exist_ok=True)

    print(f"Running {len(selected)} test(s) with {args.workers} worker(s):")
    for t in selected:
        print(f"  {t.name}")
    print()

    t_total = time.perf_counter()

    if args.workers == 1:
        results = [
            run_one_test(t, run_ep, run_fluxit, run_compare, args.timeout_sec, roots)
            for t in selected
        ]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for i, t in enumerate(selected):
                # Stagger the first wave: EddyPro instances launched in the same
                # second have collided on a file at start-up (error 86, "could not
                # retrieve files from directory", campaign of 2026-09-13).
                if run_ep and 0 < i < args.workers:
                    time.sleep(15)
                futures[pool.submit(run_one_test, t, run_ep, run_fluxit, run_compare,
                                    args.timeout_sec, roots)] = t
            for future in as_completed(futures):
                test_dir = futures[future]
                try:
                    r = future.result()
                except Exception as e:
                    r = {"test": test_dir.name, "errors": [str(e)], "elapsed": 0}
                results.append(r)
                print(f"  done: {r['test']} ({r.get('elapsed', 0):.1f}s)")

    # Sort results by test name for consistent output
    results.sort(key=lambda r: r["test"])

    total_elapsed = time.perf_counter() - t_total
    print_summary(results)
    print(f"\n  Total wall time: {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()

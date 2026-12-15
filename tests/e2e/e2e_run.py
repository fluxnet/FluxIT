"""Run EddyPro and FluxIT on an e2e test directory.

Locates the .eddypro and fluxit_project_*.ini files in the test folder,
then runs both tools **in parallel** (each as its own subprocess) and
reports timing and exit status once both complete.  Use ``--serial``
to run EP first, then FluxIT.

Usage:
    python tests/e2e/e2e_run.py <test_folder>
    python tests/e2e/e2e_run.py <test_folder> --ep-only
    python tests/e2e/e2e_run.py <test_folder> --fluxit-only
    python tests/e2e/e2e_run.py <test_folder> --serial
"""

import argparse
import os
import subprocess
import sys
import shutil
import time
from pathlib import Path

OUTPUT_DIRS = ["out_fluxit", "out_eddypro", "out_ep_minimal", "out_fluxit_1file", "out_eddypro_1file"]
MAX_CLEAN_RETRIES = 10
CLEAN_RETRY_DELAY = 3

# EP .eddypro keys and FluxIT .ini keys to display before each run
_EP_KEYS = [
    "tlag_meth", "rot_meth", "detrend_meth", "hf_meth", "lf_meth",
    "wpl_meth", "foot_meth", "filter_sr", "filter_al", "test_sr", "test_al",
    "wdf_apply", "wdf_sect_1_start", "wdf_sect_1_end",
    "gill_wm_wboost", "col_diag_72", "col_diag_anem",
    "al_u_max", "al_w_max", "al_co2_min", "al_co2_max",
    "al_h2o_min", "al_h2o_max",
]
_FLUXIT_KEYS = [
    "adjust_coordinates", "physical_thresholds", "despiking", "qc",
    "interpolation", "detrending", "timelag", "rotation",
    "wpl", "spectral_corrections", "wind_direction.ranges",
]


def _print_settings_summary(folder: Path, run_ep: bool, run_fluxit: bool) -> None:
    """Print key config settings from both project files before running."""
    import configparser
    print("\nSettings summary:")
    if run_ep:
        candidates = [f for f in sorted(folder.glob("*.eddypro"))
                      if "1file" not in f.stem.lower()]
        if candidates:
            ep_cfg = {}
            for line in candidates[0].read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith(";"):
                    k, _, v = line.partition("=")
                    ep_cfg[k.strip()] = v.strip()
            print(f"  EP ({candidates[0].name}):")
            for k in _EP_KEYS:
                if k in ep_cfg:
                    print(f"    {k} = {ep_cfg[k]}")

    if run_fluxit:
        candidates = [f for f in sorted(folder.glob("fluxit_project_*.ini"))
                      if "1file" not in f.stem.lower()]
        if candidates:
            cfg = configparser.ConfigParser(allow_no_value=True, comment_prefixes=(";",))
            cfg.optionxform = str
            cfg.read(str(candidates[0]), encoding="utf-8")
            print(f"  FluxIT ({candidates[0].name}):")
            for k in _FLUXIT_KEYS:
                for section in cfg.sections():
                    if cfg.has_option(section, k):
                        print(f"    {k} = {cfg.get(section, k)}")
                        break
    print()

# EddyPro binary. Overridable so the harness is reproducible on a machine with
# a different install location or version:
#     set FLUXIT_EDDYPRO_RP=D:\apps\EddyPro-7.0.9\bin\eddypro_rp.exe
# The default is the install this comparison campaign was run against; the
# version actually used is recorded alongside the regression results.
EDDYPRO_RP = Path(os.environ.get(
    "FLUXIT_EDDYPRO_RP",
    r"C:\Program Files\LI-COR\EddyPro-7.0.9\bin\eddypro_rp.exe"))


def find_one(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if not matches:
        raise SystemExit(f"No file matching '{pattern}' in {folder}")
    if len(matches) > 1:
        print(f"  warning: multiple matches for '{pattern}', using {matches[0].name}")
    return matches[0]


def _ep_project(test_folder: Path) -> Path:
    candidates = [f for f in sorted(test_folder.glob("*.eddypro"))
                  if "1file" not in f.stem.lower()
                  and "minimal" not in f.stem.lower()]
    if not candidates:
        candidates = sorted(test_folder.glob("*.eddypro"))
    if not candidates:
        raise SystemExit(f"No .eddypro file in {test_folder}")
    return candidates[0]


def _fluxit_project(test_folder: Path) -> Path:
    candidates = [f for f in sorted(test_folder.glob("fluxit_project_*.ini"))
                  if "1file" not in f.stem.lower()]
    if not candidates:
        candidates = sorted(test_folder.glob("fluxit_project_*.ini"))
    if not candidates:
        raise SystemExit(f"No fluxit_project_*.ini in {test_folder}")
    return candidates[0]


def _launch(cmd: list[str], cwd: Path, log_path: Path,
            env: dict | None = None) -> subprocess.Popen:
    """Launch a subprocess, redirecting stdout+stderr to *log_path*."""
    f = open(log_path, "wb")
    return subprocess.Popen(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT,
                            env=env)


def _ep_env() -> dict:
    """EddyPro's environment: its bin folder first on PATH.

    EddyPro unzips GHG archives by shelling out to a bare ``7z.exe``
    (``set_os_environment.f90``), which it ships next to ``eddypro_rp.exe``.
    Launched from a test folder it cannot find it and skips every archive
    with ``Error(14)``. The ASCII-input tests never hit this.
    """
    env = dict(os.environ)
    env["PATH"] = str(EDDYPRO_RP.parent) + os.pathsep + env.get("PATH", "")
    return env


# EddyPro's second executable, next to the first. eddypro_rp hands over to it
# (EddyProProj%fcc_follows, eddypro-rp_main.f90) whenever the spectral
# correction is in-situ (Horst 1997, Ibrom et al. 2007, Fratini et al. 2012) or the
# ensemble spectra / cospectra outputs are requested; rp then writes no
# FLUXNET file and no fluxes, and fcc finishes the run from rp's binned
# (co)spectra. Until 2026-09-14 the harness ran rp only, so those projects
# stopped at -9999 fluxes unless fcc was run by hand.
EDDYPRO_FCC = EDDYPRO_RP.with_name("eddypro_fcc.exe")
_FCC_HF_METH = {"2", "3", "4"}          # horst_97, ibrom_07, fratini_12


def ep_needs_fcc(ep_project: Path) -> bool:
    """True when eddypro_rp leaves the run for eddypro_fcc to finish."""
    keys: dict[str, str] = {}
    for line in ep_project.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and not line.lstrip().startswith((";", "#", "[")):
            k, _, v = line.partition("=")
            keys[k.strip()] = v.strip()
    return (keys.get("hf_meth", "0") in _FCC_HF_METH
            or keys.get("out_mean_cosp", "0") == "1"
            or keys.get("out_mean_spec", "0") == "1")


def run_eddypro_fcc(test_folder: Path, ep_project: Path) -> int:
    """Run eddypro_fcc on a project rp has prepared; synchronous."""
    log_path = test_folder / "ep_fcc.log"
    t0 = time.perf_counter()
    proc = _launch([str(EDDYPRO_FCC), str(ep_project)], test_folder, log_path,
                   env=_ep_env())
    return _wait_and_report("EddyPro fcc", proc, t0, log_path)


def _wait_and_report(label: str, proc: subprocess.Popen, t0: float,
                     log_path: Path) -> int:
    rc = proc.wait()
    elapsed = time.perf_counter() - t0
    if rc != 0:
        print(f"  {label} FAILED (exit {rc}) after {elapsed:.1f}s — see {log_path.name}")
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            print("    last log lines:")
            for line in tail:
                print(f"      {line}")
        except Exception:
            pass
    else:
        print(f"  {label} finished in {elapsed:.1f}s (log: {log_path.name})")
    return rc


def run_eddypro(test_folder: Path, parallel: bool = False
                ) -> tuple[subprocess.Popen, float, Path, str] | None:
    """Launch EP.  Returns (proc, t0, log, label) when parallel=True,
    else runs synchronously (returns None)."""
    ep_project = _ep_project(test_folder)
    print(f"  EddyPro project: {ep_project.name}")
    log_path = test_folder / "ep_run.log"
    t0 = time.perf_counter()
    proc = _launch([str(EDDYPRO_RP), str(ep_project)], test_folder, log_path,
                   env=_ep_env())
    if parallel:
        return (proc, t0, log_path, "EddyPro")
    rc = _wait_and_report("EddyPro", proc, t0, log_path)
    if rc == 0 and ep_needs_fcc(ep_project):
        run_eddypro_fcc(test_folder, ep_project)
    return None


def run_fluxit(test_folder: Path, parallel: bool = False
               ) -> tuple[subprocess.Popen, float, Path, str] | None:
    fluxit_project = _fluxit_project(test_folder)
    print(f"  FluxIT project: {fluxit_project.name}")
    log_path = test_folder / "fluxit_run.log"
    t0 = time.perf_counter()
    proc = _launch([sys.executable, "-m", "fluxit.run",
                    "--project-settings", str(fluxit_project)],
                   test_folder, log_path)
    if parallel:
        return (proc, t0, log_path, "FluxIT")
    _wait_and_report("FluxIT", proc, t0, log_path)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EP and FluxIT for e2e comparison")
    parser.add_argument("test_folder", type=Path, help="Path to e2e test directory")
    parser.add_argument("--ep-only", action="store_true", help="Run EddyPro only")
    parser.add_argument("--fluxit-only", action="store_true", help="Run FluxIT only")
    parser.add_argument("--serial", action="store_true",
                        help="Run EP then FluxIT sequentially (default: parallel)")
    args = parser.parse_args()

    folder = args.test_folder.resolve()
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    do_ep = not args.fluxit_only
    do_fluxit = not args.ep_only

    # Clean output folders and store dirs before running — mandatory, no exceptions.
    # The FluxIT store (*.fluxit) is owned by FluxIT and only cleaned when FluxIT runs;
    # EP runs read no store and must not wipe it.
    dirs_to_clean = []
    if do_ep:
        dirs_to_clean.append("out_eddypro")
    if do_fluxit:
        dirs_to_clean.append("out_fluxit")
        for p in folder.glob("*.fluxit"):
            if p.is_dir():
                dirs_to_clean.append(p.name)
    for name in dirs_to_clean:
        d = folder / name
        if d.exists():
            # Delete contents first, then try to remove and recreate the dir
            for item in list(d.rglob("*")):
                if item.is_file():
                    item.unlink()
            # Try to remove subdirectories bottom-up
            for item in sorted(d.rglob("*"), reverse=True):
                if item.is_dir():
                    try:
                        item.rmdir()
                    except OSError:
                        pass
        d.mkdir(parents=True, exist_ok=True)
        remaining = [f for f in d.rglob("*") if f.is_file()]
        if remaining:
            raise SystemExit(f"{name}/ not empty after cleaning: {remaining[:5]}")
        print(f"  cleaned {name}/")

    # Print key settings from both configs before running
    _print_settings_summary(folder, do_ep, do_fluxit)

    parallel = (do_ep and do_fluxit and not args.serial)

    if parallel:
        print("Launching EddyPro and FluxIT in parallel...")
        ep = run_eddypro(folder, parallel=True)
        fluxit = run_fluxit(folder, parallel=True)
        # wait for both, reporting each as it finishes in completion order
        pending = {ep[0]: ep, fluxit[0]: fluxit}
        while pending:
            for proc in list(pending):
                if proc.poll() is not None:
                    _proc, t0, log_path, label = pending.pop(proc)
                    rc = _wait_and_report(label, proc, t0, log_path)
                    if label == "EddyPro" and rc == 0 and ep_needs_fcc(_ep_project(folder)):
                        run_eddypro_fcc(folder, _ep_project(folder))   # FluxIT keeps running
            if pending:
                time.sleep(1.0)
    else:
        if do_ep:
            print("Running EddyPro...")
            run_eddypro(folder)
        if do_fluxit:
            print("Running FluxIT...")
            run_fluxit(folder)

    print("Done.")


if __name__ == "__main__":
    main()

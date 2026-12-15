"""One-shot EP→FluxIT comparison starting from a foreign EddyPro bundle.

The typical user ran EddyPro on *another machine*, so every path inside
their ``.eddypro`` (raw data, metadata, biomet, dynamic metadata, output)
points somewhere that doesn't exist locally. This wrapper re-homes such a
bundle, derives the matching FluxIT config via ``fluxit.ep2fluxit``, runs BOTH
engines on the same local inputs, and prints the R² comparison — the full
``ep2fluxit → run EP → run FluxIT → compare`` chain the individual e2e scripts
don't stitch together.

What it does
------------
1. Reads the source ``.eddypro`` and, for each companion input, uses the
   ``--<thing>`` override if given, else the path recorded in the
   ``.eddypro`` (``proj_file`` → metadata, ``biom_file`` → biomet data,
   ``dyn_metadata_file`` → dynamic metadata).
2. Stages a self-contained test folder: copies the companions in and
   rewrites the ``.eddypro`` path keys (``data_path``, ``proj_file``,
   ``biom_file``, ``dyn_metadata_file``, ``out_path``) to local paths so
   EddyPro can run.
3. Runs ``fluxit.ep2fluxit`` on the re-homed ``.eddypro`` → FluxIT bundle
   (``fluxit_project_*.ini`` + metadata + biomet), converting the biomet
   data CSV to ICOS L2 and pinning FluxIT's output to ``out_fluxit/``.
4. Delegates to ``e2e_run.py`` (runs EP fresh + FluxIT) then ``e2e_compare.py``.

Usage
-----
    python tests/e2e/e2e_from_ep.py <site.eddypro> --out <folder> \
        --raw-dir <DIR> [--metadata FILE] [--biomet-metadata FILE] \
        [--biomet-data FILE] [--dynamic-metadata FILE] \
        [--input-timezone TZ] [--slot-minutes N] [--force] [--serial] \
        [--stage-only]  [-- <args forwarded to e2e_compare.py>]

Run it with the interpreter that has fluxit installed (e.g. the project
``.venv``), since it invokes ``fluxit.run`` under ``sys.executable``.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from fluxit.ep2fluxit._common import get_int, get_str, is_truthy, read_ep_ini  # noqa: E402
from fluxit.ep2fluxit.cli import RunOptions, run as ep2fluxit_run  # noqa: E402


# EP .eddypro path keys we re-home. Values are plain ``key=value`` lines
# (EP writes no spaces around ``=``), unique across sections.
def _rewrite_eddypro(text: str, replacements: dict[str, str]) -> tuple[str, list[str]]:
    """Return (rewritten text, list of keys not found).

    Each key in *replacements* whose ``key=...`` line exists has its value
    replaced in place; the original spacing style is preserved. Keys not
    present are reported so the caller can decide whether that's fatal.
    """
    done: set[str] = set()
    out_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.lstrip()
        replaced = False
        if "=" in stripped and not stripped.startswith(";"):
            key = stripped.split("=", 1)[0].strip()
            if key in replacements and key not in done:
                indent = line[: len(line) - len(stripped)]
                # Preserve whether the source used spaces around '='.
                sep = " = " if line.split("=", 1)[0].endswith(" ") else "="
                out_lines.append(f"{indent}{key}{sep}{replacements[key]}")
                done.add(key)
                replaced = True
        if not replaced:
            out_lines.append(line)
    missing = [k for k in replacements if k not in done]
    return "\n".join(out_lines) + ("\n" if text.endswith("\n") else ""), missing


def _resolve(override: pathlib.Path | None, ep_value: str,
             label: str, *, must_exist: bool) -> pathlib.Path | None:
    """Pick the override if given, else the ``.eddypro`` value; validate."""
    if override is not None:
        p = override.expanduser().resolve()
    elif ep_value:
        p = pathlib.Path(ep_value).expanduser()
        p = p.resolve() if p.exists() else p
    else:
        return None
    if must_exist and not p.exists():
        src = "your override" if override else "the .eddypro"
        raise SystemExit(
            f"{label} not found (from {src}): {p}\n"
            f"  Pass an explicit local path override for {label}."
        )
    return p


def stage_bundle(args: argparse.Namespace) -> tuple[pathlib.Path, pathlib.Path]:
    """Build the re-homed test folder. Returns (staging_dir, staged_eddypro)."""
    src_ep = args.eddypro.expanduser().resolve()
    if not src_ep.exists():
        raise SystemExit(f".eddypro not found: {src_ep}")

    staging = args.out.expanduser().resolve()
    staging.mkdir(parents=True, exist_ok=True)
    out_eddypro = staging / "out_eddypro"
    out_fluxit = staging / "out_fluxit"

    proj = {}
    for _sec, body in read_ep_ini(src_ep).items():
        proj.update(body)

    # ── Resolve each companion (override else .eddypro value) ──
    raw_dir = _resolve(args.raw_dir, get_str(proj, "data_path"),
                       "raw dir", must_exist=True)
    if raw_dir is None or not raw_dir.is_dir():
        raise SystemExit(
            "No raw-data directory. Pass --raw-dir pointing at the local "
            "raw EC files (the .eddypro's data_path is foreign)."
        )
    metadata = _resolve(args.metadata, get_str(proj, "proj_file"),
                        "metadata", must_exist=True)
    if metadata is None:
        raise SystemExit(
            "No .metadata file. Pass --metadata (the .eddypro's proj_file "
            "is empty or foreign)."
        )
    # Only inherit the .eddypro's biom_file when EP actually reads an external
    # biomet file (use_biom 2=file, 3=folder); use_biom 0/1 has no CSV to reuse.
    # An explicit --biomet-data always wins.
    ep_ext_biomet = get_int(proj, "use_biom", 0) in (2, 3)
    biomet_ep_value = get_str(proj, "biom_file") if ep_ext_biomet else ""
    biomet_data = _resolve(args.biomet_data, biomet_ep_value,
                           "biomet data", must_exist=True) \
        if (args.biomet_data or biomet_ep_value) else None
    # Likewise only inherit dyn_metadata_file when EP has it enabled.
    dyn_ep_value = get_str(proj, "dyn_metadata_file") if is_truthy(
        proj.get("use_dyn_md_file")) else ""
    dynamic = _resolve(args.dynamic_metadata, dyn_ep_value,
                       "dynamic metadata", must_exist=True) \
        if (args.dynamic_metadata or dyn_ep_value) else None
    biomet_metadata = args.biomet_metadata.expanduser().resolve() \
        if args.biomet_metadata else None
    if biomet_metadata is not None and not biomet_metadata.exists():
        raise SystemExit(f"biomet metadata not found: {biomet_metadata}")

    # ── Stage companions into the folder (self-contained bundle) ──
    staged_md = staging / metadata.name
    shutil.copyfile(metadata, staged_md)
    staged_biomet_data = None
    if biomet_data is not None:
        staged_biomet_data = staging / biomet_data.name
        shutil.copyfile(biomet_data, staged_biomet_data)
    staged_dynamic = None
    if dynamic is not None:
        staged_dynamic = staging / dynamic.name
        shutil.copyfile(dynamic, staged_dynamic)
    staged_biomet_md = None
    if biomet_metadata is not None:
        staged_biomet_md = staging / biomet_metadata.name
        shutil.copyfile(biomet_metadata, staged_biomet_md)

    # ── Rewrite the .eddypro path keys → local ──
    repl = {
        "data_path": str(raw_dir),
        "proj_file": str(staged_md),
        "out_path": str(out_eddypro),
    }
    if staged_biomet_data is not None:
        # Point EP at the (EP-format) biomet CSV and force external-file mode
        # so EP and FluxIT see the same biomet inputs. FluxIT instead consumes the
        # ICOS-L2 conversion, wired by ep2fluxit.
        repl["biom_file"] = str(staged_biomet_data)
        repl["use_biom"] = "2"
    if staged_dynamic is not None:
        repl["dyn_metadata_file"] = str(staged_dynamic)
        repl["use_dyn_md_file"] = "1"

    staged_ep = staging / src_ep.name
    new_text, missing = _rewrite_eddypro(src_ep.read_text(encoding="utf-8",
                                                           errors="replace"), repl)
    staged_ep.write_text(new_text, encoding="utf-8")
    # data_path/proj_file/out_path are mandatory in any real EP project;
    # their absence means a malformed source file.
    for k in ("data_path", "proj_file", "out_path"):
        if k in missing:
            raise SystemExit(f"Source .eddypro has no '{k}=' line: {src_ep}")

    # ── Generate the FluxIT bundle via ep2fluxit on the re-homed .eddypro ──
    opts = RunOptions(
        eddypro=staged_ep,
        metadata=staged_md,
        biomet_metadata=staged_biomet_md,
        biomet_data=staged_biomet_data,
        dynamic_metadata=staged_dynamic,
        out_dir=staging,
        site_id=args.id,
        input_timezone=args.input_timezone,
        slot_minutes=args.slot_minutes,
        force=True,  # staging is ours to overwrite
    )
    result = ep2fluxit_run(opts)
    print(f"ep2fluxit wrote {len(result.written)} file(s):")
    for p in result.written:
        print(f"  {p.name}")

    # ── Pin FluxIT output_dir → out_fluxit (ep2fluxit derived it from EP out_path,
    #    which now points at out_eddypro; the two engines must not collide) ──
    fluxit_projects = sorted(staging.glob("fluxit_project_*.ini"))
    if not fluxit_projects:
        raise SystemExit("ep2fluxit produced no fluxit_project_*.ini")
    fluxit_proj = fluxit_projects[0]
    _pin_fluxit_output_dir(fluxit_proj, out_fluxit)
    print(f"  FluxIT output_dir pinned to {out_fluxit.name}/")

    return staging, staged_ep


def _pin_fluxit_output_dir(fluxit_proj: pathlib.Path, out_fluxit: pathlib.Path) -> None:
    """Rewrite (or insert) [io] output_dir in the FluxIT project."""
    lines = fluxit_proj.read_text(encoding="utf-8").splitlines()
    in_io = False
    wrote = False
    out: list[str] = []
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if in_io and not wrote:
                out.append(f"output_dir = {out_fluxit}")
                wrote = True
            in_io = (s == "[io]")
        if in_io and s.split("=", 1)[0].strip() == "output_dir":
            out.append(f"output_dir = {out_fluxit}")
            wrote = True
            continue
        out.append(line)
    if in_io and not wrote:  # [io] was the last section
        out.append(f"output_dir = {out_fluxit}")
        wrote = True
    if not wrote:  # no [io] section at all — append one
        out.append("[io]")
        out.append(f"output_dir = {out_fluxit}")
    fluxit_proj.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    # Split off args after a bare '--' to forward to e2e_compare.py.
    argv = sys.argv[1:]
    compare_args: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, compare_args = argv[:i], argv[i + 1:]

    p = argparse.ArgumentParser(
        description="Re-home a foreign EddyPro bundle, then ep2fluxit → run EP+FluxIT → compare.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("eddypro", type=pathlib.Path, help="Source .eddypro project file.")
    p.add_argument("--out", type=pathlib.Path, required=True,
                   help="Staging/test folder to build and run in.")
    p.add_argument("--raw-dir", type=pathlib.Path,
                   help="Local raw EC data dir (overrides the .eddypro data_path).")
    p.add_argument("--metadata", type=pathlib.Path,
                   help="Local .metadata (overrides the .eddypro proj_file).")
    p.add_argument("--biomet-metadata", type=pathlib.Path,
                   help="EP -biomet.metadata (for FluxIT biomet metadata generation).")
    p.add_argument("--biomet-data", type=pathlib.Path,
                   help="EP-input biomet data CSV (overrides the .eddypro biom_file).")
    p.add_argument("--dynamic-metadata", type=pathlib.Path,
                   help="EP dynamic metadata CSV (overrides the .eddypro dyn_metadata_file).")
    p.add_argument("--id", help="Override site id (used in output filenames).")
    p.add_argument("--input-timezone", default="UTC",
                   help="Timezone of EP dynamic-metadata timestamps (default UTC).")
    p.add_argument("--slot-minutes", type=int, default=30,
                   help="Biomet slot length in minutes (default 30).")
    p.add_argument("--force", action="store_true",
                   help="(reserved) staging is always overwritten.")
    p.add_argument("--serial", action="store_true",
                   help="Run EP then FluxIT sequentially (default: parallel).")
    p.add_argument("--stage-only", action="store_true",
                   help="Build the bundle but don't run/compare.")
    args = p.parse_args(argv)

    staging, _ = stage_bundle(args)

    if args.stage_only:
        print(f"\nStaged bundle at {staging} (--stage-only; not running).")
        return

    run_cmd = [sys.executable, str(_HERE / "e2e_run.py"), str(staging)]
    if args.serial:
        run_cmd.append("--serial")
    print(f"\n=== e2e_run: {' '.join(run_cmd)} ===")
    rc = subprocess.call(run_cmd)
    if rc != 0:
        raise SystemExit(f"e2e_run.py failed (exit {rc}); skipping compare.")

    cmp_cmd = [sys.executable, str(_HERE / "e2e_compare.py"), str(staging), *compare_args]
    print(f"\n=== e2e_compare: {' '.join(cmp_cmd)} ===")
    raise SystemExit(subprocess.call(cmp_cmd))


if __name__ == "__main__":
    main()

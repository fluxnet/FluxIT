"""Author a baseline EddyPro project for a site that has raw data and a ``.metadata`` but
no ``.eddypro``, then stage it for both engines with ``e2e_from_ep.py --stage-only``.

    python tests/e2e/author_eddypro.py --site US-MBP --metadata <file.metadata> \
        --raw-dir <folder> --prototype "TOA5_1982.ts_data20230118_yyyy_mm_dd_HHMM.dat" \
        --start 2023-06-15 --end 2023-06-28 --out <stage folder> [--window-dir <folder>]

Baseline = the DE-Geb ``test1_minimal`` project (double rotation, block average, no
time-lag compensation, no despiking, absolute limits on, no spectral correction, Foken
QC) with ``wpl_meth=1``: an open path needs the Webb terms and a closed path reporting
densities needs EddyPro's point-by-point conversion (EP_DIFFERENCES.md 7i). The flux
variable columns (``col_co2`` ...) are read off the metadata's ``col_N_variable`` lines.
``--window-dir`` hardlinks the raw files whose name lies in [start, end] into that
folder and points both engines at it, so FluxIT, which has no date range, reads the
same window EddyPro does.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "configs" / "degeb_test1_minimal" / "De-Geb.eddypro"
EP_COL_KEYS = {"co2": "col_co2", "h2o": "col_h2o", "ch4": "col_ch4", "n2o": "col_n2o",
               "air_t": "col_air_t", "air_p": "col_air_p",
               "int_t_1": "col_int_t_1", "int_t_2": "col_int_t_2", "int_p": "col_int_p",
               # the template's diagnostic columns must not survive: EddyPro refuses a project
               # whose diagnostic column is "ignore" in the metadata (warning 1001, column n)
               "diag_72": "col_diag_72", "diag_75": "col_diag_75", "diag_77": "col_diag_77",
               "anemometer_diagnostic": "col_diag_anem"}
# The baseline runs without diagnostic filtering on either side, so these stay 0 even
# when the metadata carries a diagnostic column.
NO_DIAG_FILTER = {"diag_72", "diag_75", "diag_77", "anemometer_diagnostic"}
# col_ts names an ALTERNATIVE fast thermometer; pointing it at the sonic's own temperature
# column makes EddyPro drop that column from the sonic set and stop with "u, v, w and a
# fast temperature missing" (define_used_variables.f90). It stays 0.
ALWAYS_ZERO = {"col_ts", "col_cell_t"}


def sub_key(text: str, key: str, value: str, add_if_missing: bool = False) -> str:
    pat = re.compile(rf"^{re.escape(key)}=.*$", re.MULTILINE)
    if not pat.search(text):
        if add_if_missing:
            return text.rstrip("\n") + f"\n{key}={value}\n"
        raise KeyError(key)
    return pat.sub(lambda _m: f"{key}={value}", text, count=1)


def columns_of(metadata: Path) -> dict[str, int]:
    found: dict[str, int] = {}
    for line in metadata.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"col_(\d+)_variable=(\w+)", line.strip())
        if m and m.group(2) in EP_COL_KEYS and m.group(2) not in found:
            found[m.group(2)] = int(m.group(1))
    return found


# Manufacturers EddyPro's metadata uses for sonic anemometers (its "other_sonic" is the generic one).
_SONIC_MAKERS = {"csi", "campbell", "gill", "metek", "rmyoung", "rm young", "young", "other_sonic"}


def master_sonic_of(metadata: Path) -> str | None:
    """EddyPro's ``master_sonic``: the anemometer instrument that owns a ``u`` column.

    Without it EddyPro reports u, v, w and the fast temperature as missing (error 23).
    A SmartFlux ``.metadata`` lists the wind twice, once under the LI-7200 that logged
    it and once under the sonic, so the u column is chosen by its instrument's maker.
    """
    text = metadata.read_text(encoding="utf-8", errors="replace")
    makers = {m.group(1): m.group(2).strip().lower()
              for m in re.finditer(r"instr_(\d+)_manufacturer=(.*)$", text, re.MULTILINE)}
    models = {m.group(1): m.group(2).strip() for m in re.finditer(r"instr_(\d+)_model=(\S+)", text)}
    sonics = {models[n] for n, mk in makers.items() if mk in _SONIC_MAKERS and n in models}
    for m in re.finditer(r"col_(\d+)_variable=u\s*$", text, re.MULTILINE):
        inst = re.search(rf"col_{m.group(1)}_instrument=(\S+)", text)
        if inst and inst.group(1) in sonics:
            return inst.group(1)
    return None


def name_date(name: str, prototype: str) -> str | None:
    """YYYYMMDD from a file name laid out like the prototype (positional tokens)."""
    if len(name) != len(prototype):
        return None
    pick = {}
    for tok in ("yyyy", "mm", "dd"):
        i = prototype.find(tok)
        if i < 0:
            return None
        pick[tok] = name[i:i + len(tok)]
    if not all(v.isdigit() for v in pick.values()):
        return None
    return pick["yyyy"] + pick["mm"] + pick["dd"]


def link_window(raw_dir: Path, prototype: str, start: str, end: str, window_dir: Path,
                link_sub: tuple[str, str] | None = None) -> int:
    """Hardlink the window's files; ``link_sub`` = (regex, repl) renames the links, for
    names that carry a token no prototype can hold (US-MBP's card-conversion date)."""
    window_dir.mkdir(parents=True, exist_ok=True)
    a, b = start.replace("-", ""), end.replace("-", "")
    n = 0
    for f in sorted(raw_dir.iterdir()):
        if f.name.startswith("._") or not f.is_file():
            continue
        d = name_date(f.name, prototype)
        if d is None or not (a <= d <= b):
            continue
        name = re.sub(link_sub[0], link_sub[1], f.name) if link_sub else f.name
        dst = window_dir / name
        if not dst.exists():
            try:
                os.link(f, dst)
            except OSError:
                shutil.copyfile(f, dst)
        n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--site", required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--prototype", required=True)
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD, inclusive")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window-dir", type=Path, default=None)
    p.add_argument("--input-timezone", default="UTC")
    p.add_argument("--extra", nargs="*", default=[], help="key=value pairs forced into the .eddypro")
    p.add_argument("--template", type=Path, default=TEMPLATE,
                   help="baseline .eddypro to derive from (default: DE-Geb test1_minimal; "
                        "use usjo3_test1_minimal/US-Jo3.eddypro for GHG input)")
    p.add_argument("--link-sub", default=None,
                   help="REGEX=REPL applied to the linked file names (the prototype then "
                        "describes the renamed files: pass --prototype for the renamed form "
                        "and --raw-prototype for the originals)")
    p.add_argument("--raw-prototype", default=None, help="prototype of the ORIGINAL names when --link-sub renames them")
    args = p.parse_args()

    raw_dir = args.raw_dir
    if args.window_dir:
        sub = tuple(args.link_sub.split("=", 1)) if args.link_sub else None
        n = link_window(args.raw_dir, args.raw_prototype or args.prototype, args.start, args.end,
                        args.window_dir, sub)
        print(f"{args.site}: {n} raw files linked into {args.window_dir}")
        raw_dir = args.window_dir

    src_dir = args.out / "authored"
    src_dir.mkdir(parents=True, exist_ok=True)
    meta_copy = src_dir / args.metadata.name
    shutil.copyfile(args.metadata, meta_copy)
    cols = columns_of(args.metadata)
    t = args.template.read_text(encoding="utf-8", errors="replace")
    t = sub_key(t, "project_id", f"{args.site.replace('-', '')}_baseline")
    t = sub_key(t, "file_prototype", args.prototype)
    t = sub_key(t, "data_path", raw_dir.as_posix())
    t = sub_key(t, "proj_file", meta_copy.as_posix())
    t = sub_key(t, "out_path", (args.out / "out_eddypro").as_posix())
    t = sub_key(t, "pr_start_date", args.start)
    t = sub_key(t, "pr_start_time", "00:00")
    t = sub_key(t, "pr_end_date", args.end)
    t = sub_key(t, "pr_end_time", "23:59")
    t = sub_key(t, "wpl_meth", "1")
    sonic = master_sonic_of(args.metadata)
    if sonic:
        t = sub_key(t, "master_sonic", sonic, add_if_missing=True)
    for var, key in EP_COL_KEYS.items():
        t = sub_key(t, key, "0" if var in NO_DIAG_FILTER else str(cols.get(var, 0)), add_if_missing=True)
    for key in ALWAYS_ZERO:
        t = sub_key(t, key, "0", add_if_missing=True)
    for kv in args.extra:
        k, v = kv.split("=", 1)
        t = sub_key(t, k, v, add_if_missing=True)
    ep_path = src_dir / f"{args.site}.eddypro"
    ep_path.write_text(t, encoding="utf-8")
    print(f"{args.site}: columns {cols}, master_sonic {sonic}; wrote {ep_path}")

    cmd = [sys.executable, str(HERE / "e2e_from_ep.py"), str(ep_path), "--out", str(args.out),
           "--raw-dir", str(raw_dir), "--metadata", str(meta_copy), "--id", args.site,
           "--input-timezone", args.input_timezone, "--stage-only"]
    print(" ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

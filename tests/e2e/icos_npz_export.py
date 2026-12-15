"""Turn an ICOS_npz station into an e2e test: ICOS-style raw CSV plus matched EddyPro and
FluxIT configurations, so both engines read the same bytes.

    python tests/e2e/icos_npz_export.py --sites DE-HoH DK-Sor [--days 14] [--start YYYYMMDD]
        [--npz-root <data root>/ICOS_npz] [--meta-dir <campaign>/icos_meta]
        [--campaign <campaign folder>] [--configs tests/e2e/configs] [--skip-export]

For each station:
1. picks the window: the ``--days`` consecutive days with the most files whose span holds
   no instrument change or gap (the EF dates of the station's ECMD and the gaps in
   ``summary_2023.csv``), unless ``--start`` fixes it;
2. writes ``<campaign>/icos_l0/<SITE>/raw/<SITE>_EC_yyyymmddHHMM_Lnn_Fnn.csv`` from the npz
   arrays: header ``U,V,W,T_SONIC,CO2_CONC,H2O_CONC,T_CELL,PRESS_CELL``, NaN as -9999, CRLF,
   the file name (window END) kept from the npz;
3. writes ``<campaign>/icos_l0/<SITE>/<SITE>.metadata`` (EddyPro, 8 columns, molar
   densities in mmol_m3) and the FluxIT metadata INI from the station's ECMD row at the
   window start;
4. writes ``<configs>/icos_<SITE>_test1_minimal/`` with ``<SITE>.eddypro`` and
   ``fluxit_project_<site>.ini`` derived from ``degeb_test1_minimal`` (the baseline stage:
   double rotation, block average, covmax off, Vickers off, WPL on, no spectral correction),
   which ``e2e_batch.py`` then discovers like any other test.

The time-stamp convention follows the DE-Geb test exactly (EddyPro ``tstamp_end=0``,
``pc_time_settings=local``; FluxIT ``utc_offset`` from the ECMD and no ``input_timestamp``
key), so the two engines agree with each other as they do on DE-Geb.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2e_paths

TEMPLATE_DIR = HERE / "configs" / "degeb_test1_minimal"
COLUMNS = ["U", "V", "W", "T_SONIC", "CO2_CONC", "H2O_CONC", "T_CELL", "PRESS_CELL"]
NPZ_KEYS = ["u", "v", "w", "Ts", "rho_CO2", "rho_H2O", "T_cell", "P_cell"]

# EddyPro instrument codes and FluxIT model names for what the 21 stations run.
SA_CODES = {"hs_50_1": ("gill", "hs_50_1", "hs-50")}
GA_CODES = {"li7200_1": ("licor", "li7200_1", "LI-7200"), "li7200rs_1": ("licor", "li7200rs_1", "LI-7200RS")}


def pad12(s: str) -> str:
    s = (s or "").strip()
    return (s + "000000")[:12] if s else ""


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def ecmd_state_at(rows: list[dict], t12: str) -> dict:
    before = [r for r in rows if pad12(r["DATE_OF_VARIATION_EF"]) <= t12]
    return before[-1] if before else rows[0]


def station_files(npz_root: Path, site: str) -> tuple[list[Path], str]:
    files = sorted(npz_root.glob(f"igbp_*/{site}/{site}_EC_*.npz"))
    if not files:
        sys.exit(f"{site}: no npz files under {npz_root}")
    series = sorted({re.search(r"_(L\d+_F\d+)\.npz$", f.name).group(1) for f in files})
    keep = series[0]
    files = [f for f in files if f.name.endswith(f"_{keep}.npz")]
    return files, keep


def stamp_of(path: Path) -> str:
    return re.search(r"_EC_(\d{12})_", path.name).group(1)


def choose_window(files: list[Path], days: int, blocked: list[str], start: str | None) -> tuple[str, str, list[Path]]:
    """(start_day, end_day_exclusive, files) — days as YYYYMMDD, by the stamp's date part."""
    by_day: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        by_day[stamp_of(f)[:8]].append(f)
    day_list = sorted(by_day)
    if start:
        d0 = dt.datetime.strptime(start, "%Y%m%d").replace(tzinfo=dt.UTC)
        d1 = d0 + dt.timedelta(days=days)
        sel = [f for d in day_list if start <= d < d1.strftime("%Y%m%d") for f in by_day[d]]
        return start, d1.strftime("%Y%m%d"), sel
    best = None
    for d in day_list:
        d0 = dt.datetime.strptime(d, "%Y%m%d").replace(tzinfo=dt.UTC)
        d1 = d0 + dt.timedelta(days=days)
        a, b = d0.strftime("%Y%m%d") + "0000", d1.strftime("%Y%m%d") + "0000"
        if any(a <= t < b for t in blocked):
            continue
        sel = [f for dd in day_list if a[:8] <= dd < b[:8] for f in by_day[dd]]
        n = len(sel)
        if best is None or n > best[0]:
            best = (n, a[:8], b[:8], sel)
    if best is None:
        sys.exit("no window without an instrument change or gap; pass --start")
    n, a, b, sel = best
    if n < 0.9 * 48 * days:
        print(f"  warning: best window {a}..{b} holds only {n} of {48 * days} files")
    return a, b, sel


def export_csvs(files: list[Path], raw_dir: Path) -> int:
    raw_dir.mkdir(parents=True, exist_ok=True)
    header = ",".join(COLUMNS)
    n = 0
    for f in files:
        out = raw_dir / (f.stem + ".csv")
        if out.exists():
            n += 1
            continue
        d = np.load(f)
        arr = np.column_stack([np.asarray(d[k], dtype=np.float64) for k in NPZ_KEYS])
        arr = np.where(np.isfinite(arr), arr, -9999.0)
        np.savetxt(out, arr, fmt="%.6f", delimiter=",", header=header, comments="", newline="\r\n")
        n += 1
    return n


def ep_metadata_text(site: str, st: dict, hz: int, meta_path: Path, series: str) -> str:
    sa_manu, sa_code, _ = SA_CODES[st["SA_MODEL"]]
    ga_manu, ga_code, _ = GA_CODES[st["GA_MODEL"]]
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S")
    canopy = st["CANOPY_HEIGHT"] if st["CANOPY_HEIGHT"] not in ("", "NA") else "0.3"
    flow = st["GA_FLOWRATE"] if st["GA_FLOWRATE"] not in ("", "NA") else "15"

    def col(i, var, inst, mtype, unit):
        return (f"col_{i}_variable={var}\ncol_{i}_instrument={inst}\ncol_{i}_measure_type={mtype}\n"
                f"col_{i}_unit_in={unit}\ncol_{i}_min_value=0.000000\ncol_{i}_max_value=0.000000\n"
                f"col_{i}_conversion=\ncol_{i}_unit_out=\ncol_{i}_a_value=1.000000\ncol_{i}_b_value=0.000000\n"
                f"col_{i}_nom_timelag=0.00\ncol_{i}_min_timelag=0.00\ncol_{i}_max_timelag=0.00\n")

    cols = (col(1, "u", sa_code, "", "m_sec") + col(2, "v", sa_code, "", "m_sec") + col(3, "w", sa_code, "", "m_sec")
            + col(4, "ts", sa_code, "", "kelvin")
            + col(5, "co2", ga_code, "molar_density", "mmol_m3") + col(6, "h2o", ga_code, "molar_density", "mmol_m3")
            + col(7, "int_t_1", ga_code, "", "celsius") + col(8, "int_p", ga_code, "", "kpa"))
    return (
        "[Project]\ntitle=\nid=\n"
        f"creation_date={now}\nlast_change_date={now}\nstart_date=\nend_date=\n"
        f"file_name={meta_path.as_posix()}\nsw_version=7.0.9\nini_version=3.2.2\n\n"
        "[Files]\ndata_path=\nsaved_native=0\ntimestamp=0\niso_format=0\nend_of_line=crlf\nenable_processing=1\ntstamp_end=0\n\n"
        f"[Site]\nsite_name={site}\nsite_id={site}\naltitude={st['ALTITUDE']}\nlatitude={st['LATITUDE']}\n"
        f"longitude={st['LONGITUDE']}\ncanopy_height={canopy}\ndisplacement_height=0\nroughness_length=0\n\n"
        "[Station]\nstation_name=\nstation_id=\n\n"
        f"[Timing]\nacquisition_frequency={hz}.000\nfile_duration=30\npc_time_settings=local\n\n"
        "[Instruments]\n"
        f"instr_1_manufacturer={sa_manu}\ninstr_1_model={sa_code}\ninstr_1_sw_version=\ninstr_1_id=\n"
        f"instr_1_height={st['SA_HEIGHT']}\ninstr_1_wformat=uvw\ninstr_1_wref=spar\ninstr_1_north_offset={st['SA_NORTH_OFFSET']}\n"
        "instr_1_northward_separation=0.00\ninstr_1_eastward_separation=0.00\ninstr_1_vertical_separation=0.00\n"
        "instr_1_vpath_length=1.0000\ninstr_1_hpath_length=1.0000\ninstr_1_tau=0.1000\n"
        f"instr_2_manufacturer={ga_manu}\ninstr_2_model={ga_code}\ninstr_2_sw_version=\ninstr_2_id=\n"
        f"instr_2_tube_length={st['GA_TUBE_LENGTH']}\ninstr_2_tube_diameter={st['GA_TUBE_DIAMETER']}\ninstr_2_tube_flowrate={flow}\n"
        f"instr_2_northward_separation={st['GA_NORTHWARD_SEPARATION']}\ninstr_2_eastward_separation={st['GA_EASTWARD_SEPARATION']}\n"
        f"instr_2_vertical_separation={st['GA_VERTICAL_SEPARATION']}\n"
        "instr_2_vpath_length=1.0000\ninstr_2_hpath_length=1.0000\ninstr_2_tau=0.1000\ninstr_2_kw=0.150000\ninstr_2_ko=0.008500\n\n"
        "[FileDescription]\nseparator=comma\nheader_rows=1\ndata_label=Not set\n" + cols
    )


def fluxit_metadata_text(site: str, st: dict, hz: int, utc: str) -> str:
    _, _, sa_model = SA_CODES[st["SA_MODEL"]]
    _, _, ga_model = GA_CODES[st["GA_MODEL"]]
    canopy = st["CANOPY_HEIGHT"] if st["CANOPY_HEIGHT"] not in ("", "NA") else "0.3"
    canopy_note = "" if st["CANOPY_HEIGHT"] not in ("", "NA") else "   ; ECMD has no survey: assumed"
    flow = st["GA_FLOWRATE"] if st["GA_FLOWRATE"] not in ("", "NA") else "15"
    flow_note = "" if st["GA_FLOWRATE"] not in ("", "NA") else "   ; ECMD NA: LI-7200RS nominal"
    sign = "+" if int(float(utc)) >= 0 else "-"
    return (
        f"; {site}: from the ICOS ETC L2 BADM (campaign-2026-09/icos_meta), state at the window start\n"
        f"[Site]\nname = {site}\nlatitude = {st['LATITUDE']}\nlongitude = {st['LONGITUDE']}\nelevation = {st['ALTITUDE']}\n"
        f"utc_offset = {sign}{abs(int(float(utc))):02d}:00\nsampling_frequency = {hz}\n"
        f"measurement_height = {st['SA_HEIGHT']}\ncanopy_height = {canopy}{canopy_note}\nmagnetic_offset = 0\n\n"
        f"[instrument.A]\nid = {sa_model}\ntype = anemometer\nmodel = {sa_model}\nheight = {st['SA_HEIGHT']}\n"
        f"north_offset = {st['SA_NORTH_OFFSET']}\nwformat = uvw\nwref = spar\n\n"
        f"[instrument.B]\nid = {ga_model}\ntype = gas_analyzer\nmodel = {ga_model}\npath_type = closed\n"
        f"tube_length = {st['GA_TUBE_LENGTH']}\ntube_inner_diam = {st['GA_TUBE_DIAMETER']}\nflow_rate = {flow}{flow_note}\n"
        f"offset_east = {st['GA_EASTWARD_SEPARATION']}\noffset_north = {st['GA_NORTHWARD_SEPARATION']}\n"
        f"offset_vertical = {st['GA_VERTICAL_SEPARATION']}\n\n"
        "[vid.U@A]\nsource_units = m/s\n\n[vid.V@A]\nsource_units = m/s\n\n[vid.W@A]\nsource_units = m/s\n\n"
        "[vid.T_SONIC@A]\nsource_units = K\n\n"
        "[vid.CO2_MOLAR_DENSITY@B]\nsource_units = mmol/m^3\n\n[vid.H2O_MOLAR_DENSITY@B]\nsource_units = mmol/m^3\n\n"
        "[vid.T_CELL@B]\nsource_units = degC\n\n[vid.PRESS_CELL@B]\nsource_units = kPa\n\n"
        "[profile.icos_npz_v1]\nseparator = comma\nheader_rows = 1\n"
        "columns = U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@B, H2O_MOLAR_DENSITY@B, T_CELL@B, PRESS_CELL@B\n"
        "expected_cols = 8\n\n[metadata.defaults]\nprofile_id = icos_npz_v1\n"
    )


def sub_key(text: str, key: str, value: str) -> str:
    pat = re.compile(rf"^{re.escape(key)}=.*$", re.MULTILINE)
    if not pat.search(text):
        raise KeyError(key)
    # a callable replacement: Windows paths carry backslashes re.sub would read as escapes
    return pat.sub(lambda _m: f"{key}={value}", text, count=1)


def sub_ini(text: str, key: str, value: str, insert_after: str | None = None) -> str:
    pat = re.compile(rf"^{re.escape(key)}\s*=.*$", re.MULTILINE)
    if not pat.search(text):
        if insert_after is None:
            raise KeyError(key)
        anchor = re.compile(rf"^{re.escape(insert_after)}\s*=.*$", re.MULTILINE)
        if not anchor.search(text):
            raise KeyError(insert_after)
        return anchor.sub(lambda m: f"{m.group(0)}\n{key} = {value}", text, count=1)
    return pat.sub(lambda _m: f"{key} = {value}", text, count=1)


def write_eddypro(site: str, st: dict, series: str, raw_dir: Path, meta_path: Path, site_dir: Path,
                  a: str, b: str, out: Path) -> None:
    tpl = (TEMPLATE_DIR / "De-Geb.eddypro").read_text(encoding="utf-8", errors="replace")
    t = tpl
    t = sub_key(t, "project_id", f"{site.replace('-', '')}_icos")
    t = sub_key(t, "file_name", out.as_posix())
    t = sub_key(t, "file_prototype", f"{site}_EC_yyyymmddHHMM_{series}.csv")
    t = sub_key(t, "data_path", raw_dir.as_posix())
    t = sub_key(t, "proj_file", meta_path.as_posix())
    t = sub_key(t, "out_path", (site_dir / "out_eddypro").as_posix())
    t = sub_key(t, "pr_start_date", f"{a[:4]}-{a[4:6]}-{a[6:]}")
    t = sub_key(t, "pr_start_time", "00:00")
    end = dt.datetime.strptime(b, "%Y%m%d").replace(tzinfo=dt.UTC) - dt.timedelta(days=1)
    t = sub_key(t, "pr_end_date", end.strftime("%Y-%m-%d"))
    t = sub_key(t, "pr_end_time", "23:59")
    # wpl_meth=1: for a closed path reporting molar densities EddyPro's "WPL" is the
    # point-by-point conversion to mixing ratios with the cell T and P; with 0 it
    # publishes the raw density covariance as the flux (DK-Sor trial: FC = 1000 x
    # w/co2_cov). FluxIT converts a closed-path density at the raw stage whatever
    # the WPL setting, so 0 on the EddyPro side is not the same experiment.
    for key, val in (("col_co2", "5"), ("col_h2o", "6"), ("col_int_t_1", "7"), ("col_int_p", "8"),
                     ("wpl_meth", "1"),
                     ("biom_file", ""), ("biom_dir", ""), ("dyn_metadata_file", "")):
        try:
            t = sub_key(t, key, val)
        except KeyError:
            pass
    if st["GA_MODEL"] == "li7200rs_1":
        t = t.replace("li7200_1", "li7200rs_1")
    out.write_text(t, encoding="utf-8")


def write_fluxit_project(site: str, series: str, raw_dir: Path, md_path: Path, site_dir: Path, out: Path) -> None:
    tpl = (TEMPLATE_DIR / "fluxit_project_de-geb.ini").read_text(encoding="utf-8", errors="replace")
    t = tpl
    t = sub_ini(t, "id", site.upper())
    t = sub_ini(t, "file_name_template", f"{site}_EC_yyyymmddHHMM_{series}.csv")
    t = sub_ini(t, "base_file", str(md_path))
    t = sub_ini(t, "raw_data_dir", str(raw_dir))
    t = sub_ini(t, "output_dir", str(site_dir / "out_fluxit"))
    # No store_dir: e2e_batch.py adds one per workspace at rewrite time (a second
    # line would be a DuplicateOptionError), and a direct run defaults it beside raw.
    out.write_text(t, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sites", nargs="+", required=True)
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--start", default=None, help="YYYYMMDD; one site only")
    roots = e2e_paths.roots()  # $FLUXIT_E2E_DATA_ROOT / $FLUXIT_E2E_ROOT, else the test data
    p.add_argument("--npz-root", type=Path, default=Path(roots["DATA_ROOT"]) / "ICOS_npz")
    p.add_argument("--campaign", type=Path, default=Path(roots["E2E_ROOT"]) / "campaign-2026-09")
    p.add_argument("--meta-dir", type=Path, default=None)
    p.add_argument("--configs", type=Path, default=HERE / "configs")
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()
    meta_dir = args.meta_dir or (args.campaign / "icos_meta")
    summary = {r["SITEID"]: r for r in read_csv_rows(meta_dir / "summary_2023.csv")}

    for site in args.sites:
        s = summary[site]
        ecmd = read_csv_rows(meta_dir / site / f"{site}_ecmd.csv")
        files, series = station_files(args.npz_root, site)
        blocked = [t for t in s["CHANGES_IN_WINDOW"].split(";") if t]
        for g in s["GAPS_IN_WINDOW"].split(";"):
            if g:
                a_, b_ = g.split("..")
                blocked += [a_, b_]
        a, b, sel = choose_window(files, args.days, blocked, args.start)
        st = ecmd_state_at(ecmd, a + "0000")
        hz = int(s["HZ"])
        site_dir = args.campaign / "icos_l0" / site
        raw_dir = site_dir / "raw"
        print(f"{site}: {a}..{b} {len(sel)} files, {hz} Hz, series {series}, "
              f"SA {st['SA_MODEL']} {st['SA_HEIGHT']} m off {st['SA_NORTH_OFFSET']}, GA {st['GA_MODEL']}, "
              f"sep N/E/V {st['GA_NORTHWARD_SEPARATION']}/{st['GA_EASTWARD_SEPARATION']}/{st['GA_VERTICAL_SEPARATION']} cm, "
              f"canopy {st['CANOPY_HEIGHT']}")
        if not args.skip_export:
            n = export_csvs(sel, raw_dir)
            print(f"  {n} csv in {raw_dir}")
        site_dir.mkdir(parents=True, exist_ok=True)
        meta_path = site_dir / f"{site}.metadata"
        meta_path.write_text(ep_metadata_text(site, st, hz, meta_path, series), encoding="utf-8")
        cfg = args.configs / f"icos_{site}_test1_minimal"
        cfg.mkdir(parents=True, exist_ok=True)
        md_path = cfg / f"fluxit_metadata_{site.lower()}.ini"
        md_path.write_text(fluxit_metadata_text(site, st, hz, s["UTC_OFFSET"]), encoding="utf-8")
        write_eddypro(site, st, series, raw_dir, meta_path, site_dir, a, b, cfg / f"{site}.eddypro")
        write_fluxit_project(site, series, raw_dir, md_path, site_dir, cfg / f"fluxit_project_{site.lower()}.ini")
        (cfg / "WINDOW.txt").write_text(f"{site} {a}..{b} {len(sel)} files\n", encoding="utf-8")
        print(f"  config: {cfg}")


if __name__ == "__main__":
    main()

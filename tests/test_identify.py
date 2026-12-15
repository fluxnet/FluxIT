"""identify, per file: what each file is and how FluxIT would read it.

Every kind is built here, small and synthetic: a GHG archive (one half
hour, several, no stamp, not a zip), Campbell TOB1 / TOB3 / TOA5 as time
series and as summary tables, an EasyFlux DL bundle, delimited text named
per slot or holding several days, EddyPro and FluxIT metadata, change logs,
biomet tables, and what is not recognised. The bench sets are in
``test_identify_bench.py``.
"""
# The times are files' own clocks, which carry no zone.
# ruff: noqa: DTZ001
from __future__ import annotations

import io
import json
import struct
import tarfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from fluxit import identify as ident
from fluxit.identify import identify, identify_file, infer_template, walk

CS_EPOCH = datetime(1990, 1, 1)


# ── builders ─────────────────────────────────────────────────────────

_EP_METADATA = (";GHG_METADATA\n[Site]\nsite_name=Test\naltitude=10\n"
                "latitude=50.0\nlongitude=8.0\ncanopy_height=0.1\n"
                "[Station]\nstation_name=T\n[Timing]\nacquisition_frequency=10\n"
                "file_duration=30\n[Instruments]\ninstr_1_manufacturer=gill\n"
                "[FileDescription]\nseparator=tab\ncol_1_variable=u\n")
_EP_BIOMET_METADATA = (";GHG_BIOMET_METADATA\n[BiometFileDescription]\n"
                       "biomet_separator=tab\n[BiometVariables]\n"
                       "biomet_1_variable=DATE\n")


def _ghg(path: Path, members: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
    return path


def _ghg_halfhour(folder: Path, stamp: str = "2024-10-09T000000",
                  logger: str = "AIU-1464", biomet: bool = True,
                  metadata: str = _EP_METADATA) -> Path:
    base = f"{stamp}_{logger}"
    members = {f"{base}.data": "Model:\tLI-7200\nDATAH\tSeconds\tCO2\n"
                               "DATA\t1728428400\t400\n",
               f"{base}.metadata": metadata}
    if biomet:
        members[f"{base}-biomet.data"] = "DATAH\tDATE\tTIME\tTA_1_1_1\n"
        members[f"{base}-biomet.metadata"] = _EP_BIOMET_METADATA
    return _ghg(folder / f"{base}.ghg", members)


def _tob1(path: Path, t0: datetime, n: int, step_s: float,
          table: str = "Time_Series") -> Path:
    hdr = (f'"TOB1","Stn","CR1000X","123","CR1000X.Std","CPU:t.cr1x","1",'
           f'"{table}"\r\n'
           '"SECONDS","NANOSECONDS","RECORD","Ux","Ts"\r\n'
           '"SECONDS","NANOSECONDS","RN","m s-1","deg C"\r\n'
           '"","","","Smp","Smp"\r\n'
           '"ULONG","ULONG","ULONG","IEEE4","IEEE4"\r\n').encode("ascii")
    recs = bytearray()
    for i in range(n):
        t = t0 + timedelta(seconds=i * step_s)
        secs = int((t - CS_EPOCH).total_seconds())
        ns = t.microsecond * 1000
        recs += struct.pack("<IIIff", secs, ns, i, 1.0, 20.0)
    path.write_bytes(hdr + bytes(recs))
    return path


def _tob3(path: Path, t0: datetime, n_written: int, n_frames: int,
          interval: str = "50 MSEC", step_s: float = 0.05) -> Path:
    """A TOB3 with one 3-float record per frame; frames past ``n_written``
    are never-written ring slots (zeros)."""
    stamp = 17261
    lines = [('"TOB3","Stn","GRANITE9","1195","os","CPU:t.CRB","1",'
              '"2026-07-18 00:00:00"'),
             (f'"TimeSeries","{interval}","28","1900800","{stamp}",'
              '"Sec100Usec","0","0","1"'),
             '"Ux","Uy","Uz"', '"m/s","m/s","m/s"', '"Smp","Smp","Smp"',
             '"IEEE4L","IEEE4L","IEEE4L"']
    hdr = ("\r\n".join(lines) + "\r\n").encode("ascii")
    body = bytearray()
    for i in range(n_frames):
        if i < n_written:
            t = t0 + timedelta(seconds=i * step_s)
            whole = int((t - CS_EPOCH).total_seconds())
            sub = round((t - CS_EPOCH).total_seconds() % 1 * 1e4)
            body += struct.pack("<III", whole, sub, 1000 + i)
            body += struct.pack("<fff", 1.0, 2.0, 0.1)
            body += struct.pack("<I", stamp << 16)
        else:
            body += bytes(28)
    path.write_bytes(hdr + bytes(body))
    return path


def _toa5(path: Path, t0: datetime, n: int, step_s: float,
          table: str = "ts_data") -> Path:
    head = (f'"TOA5","1982","CR5000","1982","CR5000.Std.07","CPU:x.CR5","1",'
            f'"{table}"\r\n"TIMESTAMP","RECORD","Ux","Uy","Uz"\r\n'
            '"TS","RN","m/s","m/s","m/s"\r\n"","","Smp","Smp","Smp"\r\n')
    rows = []
    for i in range(n):
        t = t0 + timedelta(seconds=i * step_s)
        stamp = t.strftime("%Y-%m-%d %H:%M:%S") + (
            f".{t.microsecond // 100000}" if t.microsecond else "")
        rows.append(f'"{stamp}",{i},1.0,2.0,0.1\r\n')
    path.write_text(head + "".join(rows), encoding="ascii", newline="")
    return path


def _numeric_rows(n: int, cols: int = 6) -> str:
    return "".join(",".join(f"{(i + j) * 0.01:.4f}" for j in range(cols)) + "\n"
                   for i in range(n))


def _kind(f) -> str:
    return f.kind


def _roles(f) -> dict[str, bool]:
    return {r.group: r.readable for r in f.roles}


# ── LI-COR GHG ───────────────────────────────────────────────────────

def test_a_ghg_half_hour_is_raw_data_with_its_metadata_and_biomet(tmp_path):
    f = identify_file(_ghg_halfhour(tmp_path))
    assert f.kind == "ghg"
    assert _roles(f) == {"raw": True, "base_metadata": True, "biomet": True}
    assert f.start == datetime(2024, 10, 9, 0, 0)
    assert f.end == datetime(2024, 10, 9, 0, 30)          # file_duration = 30
    assert f.details["template"] == "yyyy-mm-ddTHHMM??_AIU-1464.ghg"
    assert "embedded metadata and biomet" in f.what


def test_a_ghg_without_a_stamp_in_its_name_is_named_but_not_read(tmp_path):
    p = _ghg_halfhour(tmp_path)
    q = p.rename(tmp_path / "renamed_AIU-1464.ghg")
    f = identify_file(q)
    assert f.kind == "ghg"
    assert not any(r.readable for r in f.roles)
    assert "no time stamp" in f.roles[0].reason


def test_a_ghg_holding_several_half_hours_is_read_in_pieces(tmp_path):
    # fluxit-037: it had "no reader yet"; it now has one (fluxit.ghg_archive)
    members = {}
    for stamp in ("2026-04-10T000000", "2026-04-10T003000"):
        members[f"{stamp}_ATS-1.data"] = "DATAH\tSeconds\n"
        members[f"{stamp}_ATS-1.metadata"] = _EP_METADATA
    f = identify_file(_ghg(tmp_path / "2026-04-10_two_ATS-1.ghg", members))
    assert f.kind == "ghg-multi"
    assert _roles(f) == {"raw": True, "base_metadata": True}
    assert not f.roles[0].reason.startswith(ident.NO_READER)
    assert f.details["template"] == "yyyy-mm-ddTHHMM??_ATS-1.ghg"
    assert f.details["periods"] == 2
    assert (f.start, f.end) == (datetime(2026, 4, 10, 0, 0),
                                datetime(2026, 4, 10, 1, 0))


def test_a_ghg_that_is_not_a_zip_is_not_recognised(tmp_path):
    p = tmp_path / "2024-10-09T000000_X.ghg"
    p.write_text("not a zip")
    f = identify_file(p)
    assert f.ignored and "not a zip" in f.reason


# ── Campbell ─────────────────────────────────────────────────────────

def test_a_tob1_time_series_is_raw_data(tmp_path):
    t0 = datetime(2026, 4, 27, 0, 0, 0, 100000)
    f = identify_file(_tob1(tmp_path / "TOB1_ts.dat", t0, 600, 0.1))
    assert f.kind == "tob1" and _roles(f) == {"raw": True}
    assert f.details["interval_seconds"] == pytest.approx(0.1)
    assert f.start == t0 and f.end == t0 + timedelta(seconds=59.9)
    assert "10 Hz" in f.what


def test_a_tob1_with_another_extension_is_named_but_not_read(tmp_path):
    f = identify_file(_tob1(tmp_path / "ts.bin", datetime(2026, 1, 1), 50, 0.1))
    assert f.kind == "tob1" and _roles(f) == {"raw": False}
    assert ".dat" in f.roles[0].reason


def test_a_tob1_summary_table_is_readable_biomet(tmp_path):
    f = identify_file(_tob1(tmp_path / "flux.dat", datetime(2026, 7, 13, 15),
                            48, 1800, table="CSFlux"))
    assert f.kind == "campbell-table"
    assert _roles(f) == {"biomet": True}
    assert "format = campbell" in f.roles[0].how
    assert "every 30 min" in f.what


def test_a_one_record_campbell_table_is_ignored(tmp_path):
    f = identify_file(_tob1(tmp_path / "meta.dat", datetime(2026, 1, 1), 1, 1))
    assert f.ignored and f.kind == "campbell-record"


def test_a_tob3_time_series_is_named_with_its_time_from_the_frames(tmp_path):
    t0 = datetime(2026, 7, 18, 0, 0, 0, 50000)
    p = _tob3(tmp_path / "TimeSeries_1195.dat", t0, n_written=200, n_frames=260)
    f = identify_file(p)
    assert f.kind == "tob3" and _roles(f) == {"raw": True}
    assert "TOB3 reader" in f.roles[0].how
    assert f.start == t0
    # the last WRITTEN frame, not the zeroed ring slots after it
    assert f.end == t0 + timedelta(seconds=199 * 0.05)
    assert f.details["frames_written"] == 200


def test_a_tob3_summary_table_is_readable_biomet(tmp_path):
    # fluxit-223: TOB3 tables had no biomet reader; its header declares the
    # record interval, so even one record is placed
    from fluxit.biomet_tables import read_campbell_table
    t0 = datetime(2026, 11, 3, 17, 0)
    p = _tob3(tmp_path / "Biomet.dat", t0, n_written=1, n_frames=4,
              interval="30 MIN", step_s=1800)
    f = identify_file(p)
    assert f.kind == "campbell-table" and _roles(f) == {"biomet": True}
    assert f.details["format"] == "TOB3" and "every 30 min" in f.what
    t = read_campbell_table(p)
    assert t is not None and len(t.values) == 1
    assert int(t.end[0]) - int(t.start[0]) == 1800


def _tob3_paused(path: Path, t0: datetime, stamp: int = 17261) -> Path:
    """A pre-sized TOB3 of four 12-byte records per 64-byte frame: frames 0-4
    whole, a 2 s pause after frame 2 (record numbers jump by 40, as a logger
    pause leaves them), frame 5 holding one minor frame of two records
    packed against its end, then never-written (zero) frames."""
    lines = [('"TOB3","Stn","GRANITE9","1218","os","CPU:t.CRB","1",'
              '"2026-09-21 11:11:19"'),
             f'"TimeSeries_CRD","50 MSEC","64","1900800","{stamp}","Sec100Usec","0","0","1"',
             '"Ux","Uy","Uz"', '"m/s","m/s","m/s"', '"Smp","Smp","Smp"',
             '"IEEE4L","IEEE4L","IEEE4L"']
    hdr = ("\r\n".join(lines) + "\r\n").encode("ascii")

    def head(i_rec: int, rec: int) -> bytes:
        t = t0 + timedelta(seconds=i_rec * 0.05)
        whole = int((t - CS_EPOCH).total_seconds())
        sub = round((t - CS_EPOCH).total_seconds() % 1 * 1e4)
        return struct.pack("<III", whole, sub, rec)

    rec4 = struct.pack("<fff", 1.0, 2.0, 0.1)
    body = bytearray()
    for i in range(5):
        i_rec = 4 * i + (40 if i >= 3 else 0)
        body += head(i_rec, 1000 + i_rec) + rec4 * 4 + struct.pack("<I", stamp << 16)
    minor = head(60, 1060) + rec4 * 2 + struct.pack("<I", stamp << 16 | 1 << 15 | 40)
    body += bytes(64 - len(minor)) + minor
    body += bytes(64 * 20)
    path.write_bytes(hdr + bytes(body))
    return path


def test_a_pre_sized_tob3_ends_at_its_last_record(tmp_path):
    # fluxit-223: Farm Eagle's files are sized in advance; a pause inside the
    # file broke the record-number check, and end came back None
    from fluxit import tob3
    t0 = datetime(2026, 9, 21, 11, 11, 19, 50000)
    p = _tob3_paused(tmp_path / "TimeSeries_SN1218.dat", t0)
    f = identify_file(p)
    assert f.kind == "tob3" and _roles(f) == {"raw": True}
    assert f.details["frames_written"] == 6
    assert f.start == t0
    assert f.end == t0 + timedelta(seconds=61 * 0.05)   # the minor frame's 2nd
    first, last = tob3.time_range(p)
    assert (f.start, f.end) == (first.to_pydatetime(), last.to_pydatetime())
    df, _hdr = tob3.read_tob3(p)
    assert len(df) == 22


def test_a_toa5_time_series_is_per_slot_text_with_a_template(tmp_path):
    p = _toa5(tmp_path / "TOA5_1982.ts_data20230504_2023_05_01_0030.dat",
              datetime(2023, 5, 1, 0, 0, 0, 100000), 50, 0.1)
    f = identify_file(p)
    assert f.kind == "text-slot" and _roles(f) == {"raw": True}
    assert f.details["header_rows"] == 4
    assert f.details["template"] == "TOA5_1982.ts_data20230504_yyyy_mm_dd_HHMM.dat"


def test_a_toa5_summary_table_is_biomet(tmp_path):
    f = identify_file(_toa5(tmp_path / "TOA5_met.dat", datetime(2023, 5, 1), 10,
                            1800, table="Met30"))
    assert f.kind == "campbell-table" and _roles(f) == {"biomet": True}


def test_an_easyflux_bundle_is_raw_and_its_biomet_readable(tmp_path):
    ts = _tob1(tmp_path / "a.dat", datetime(2026, 8, 3, 20, 30, 0, 100000),
               100, 0.1)
    bm = _tob1(tmp_path / "b.dat", datetime(2026, 8, 3, 20, 30), 30, 60,
               table="Biomet")
    tar = tmp_path / "fluxcor_2026-08-03.tar"
    with tarfile.open(tar, "w") as tf:
        tf.add(ts, arcname="70306.Time_Series_830.dat")
        tf.add(bm, arcname="70306.Biomet_830.dat")
    f = identify_file(tar)
    assert f.kind == "dl-bundle"
    assert _roles(f) == {"raw": True, "biomet": True}
    assert "format = campbell" in f.roles[1].how
    assert f.start == datetime(2026, 8, 3, 20, 30, 0, 100000)
    assert f.end == f.start + timedelta(seconds=9.9)


def test_a_tar_without_a_time_series_is_not_recognised(tmp_path):
    tar = tmp_path / "x.tar"
    with tarfile.open(tar, "w") as tf:
        data = b"hello"
        info = tarfile.TarInfo("notes.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    assert identify_file(tar).ignored


# ── delimited text ───────────────────────────────────────────────────

def test_icos_ascii_with_a_header_and_no_time_column_is_per_slot_text(tmp_path):
    p = tmp_path / "BE-Dor_EC_202409010000_v01.csv"
    p.write_text("U,V,W,T_SONIC,CO2,H2O\n" + _numeric_rows(1500))
    f = identify_file(p)
    assert f.kind == "text-slot" and _roles(f) == {"raw": True}
    assert f.details["header_rows"] == 1
    assert f.details["template"] == "BE-Dor_EC_yyyymmddHHMM_v01.csv"


def test_headerless_text_is_per_slot_text_with_no_header_row(tmp_path):
    p = tmp_path / "SE-Nor_EC_202409010030_v01.csv"
    p.write_text(_numeric_rows(1500))
    f = identify_file(p)
    assert f.kind == "text-slot" and f.details["header_rows"] == 0
    # The names are a list, empty without a header, as for every kind; the
    # width is n_columns. An int in columns stopped a UI's import
    # ("'int' object is not iterable") on the ICOS header-less set.
    assert f.details["columns"] == [] and f.details["n_columns"] == 6


def test_headerless_text_of_two_widths_are_two_groups(tmp_path):
    for stamp, cols in (("202409010000", 6), ("202409010030", 6), ("202409010100", 7),
                        ("202409010130", 7)):
        (tmp_path / f"SE-Nor_EC_{stamp}_v01.csv").write_text(_numeric_rows(1500, cols))
    r = identify([tmp_path])
    widths = sorted(sorted(ident.identify_file(Path(p)).details["n_columns"] for p in c.files)
                    for c in r.groups["raw"])
    assert widths == [[6, 6], [7, 7]]


def test_per_slot_text_without_a_time_in_its_name_cannot_be_placed(tmp_path):
    p = tmp_path / "rawdata.csv"
    p.write_text("U,V,W\n" + _numeric_rows(1500, 3))
    f = identify_file(p)
    assert f.kind == "text-slot" and _roles(f) == {"raw": False}
    assert "name" in f.roles[0].reason


def test_text_whose_time_stamps_span_days_is_multi_day_text(tmp_path):
    t0 = datetime(2023, 8, 24, 7, 30, 0, 50000)
    rows = [f"{(t0 + timedelta(seconds=0.05 * i)).strftime('%Y%m%d%H%M%S.%f')[:-4]}"
            f",0.1,0.2,0.3\n" for i in range(400)]
    end = t0 + timedelta(days=3)
    rows.append(f"{end.strftime('%Y%m%d%H%M%S.%f')[:-4]},0.1,0.2,0.3\n")
    p = tmp_path / "DE-Geb_EC_202308240800_L01_F01.csv"
    p.write_text('"TIMESTAMP","U","V","W"\n' + "".join(rows))
    f = identify_file(p)
    assert f.kind == "text-multiday" and _roles(f) == {"raw": True}
    assert "TIMESTAMP@<handle>" in f.roles[0].how                   # fluxit-033
    assert f.details["time_format"] == "%Y%m%d%H%M%S.%f"
    assert f.start == t0 and f.end == end


def test_text_with_a_time_column_over_one_slot_is_per_slot(tmp_path):
    t0 = datetime(2023, 8, 24, 7, 30, 0, 50000)
    rows = [f"{(t0 + timedelta(seconds=0.05 * i)).strftime('%Y%m%d%H%M%S.%f')[:-4]}"
            f",0.1,0.2,0.3\n" for i in range(36000)]
    p = tmp_path / "DE-Geb_EC_202308240800_L01_F01.csv"
    p.write_text('"TIMESTAMP","U","V","W"\n' + "".join(rows))
    f = identify_file(p)
    assert f.kind == "text-slot" and _roles(f) == {"raw": True}
    assert f.details["sampling_hz"] == 20.0


def test_a_licor_data_member_on_its_own_is_ignored(tmp_path):
    p = tmp_path / "x.data"
    p.write_text("Model:\tLI-7200\nDATAH\tSeconds\tCO2\nDATA\t1\t400\n")
    f = identify_file(p)
    assert f.ignored and f.kind == "licor-data"


# ── metadata ─────────────────────────────────────────────────────────

def test_an_eddypro_metadata_is_base_metadata_through_ep2fluxit(tmp_path):
    p = tmp_path / "site.metadata"
    p.write_text(_EP_METADATA)
    f = identify_file(p)
    assert f.kind == "eddypro-metadata" and _roles(f) == {"base_metadata": True}
    assert "ep2fluxit --metadata" in f.roles[0].how


def test_an_eddypro_metadata_without_its_marker_is_known_by_its_sections(tmp_path):
    p = tmp_path / "BE-Dor.metadata"
    p.write_text(_EP_METADATA.replace(";GHG_METADATA\n", "[Project]\ntitle=\n"))
    assert identify_file(p).kind == "eddypro-metadata"


def test_an_eddypro_biomet_metadata_completes_the_base(tmp_path):
    p = tmp_path / "x-biomet.metadata"
    p.write_text(_EP_BIOMET_METADATA)
    f = identify_file(p)
    assert f.kind == "eddypro-biomet-metadata"
    assert "--biomet-metadata" in f.roles[0].how


def test_an_eddypro_project_is_ignored_with_the_reason(tmp_path):
    p = tmp_path / "site.eddypro"
    p.write_text(";EDDYPRO_PROCESSING\n[RawProcess_General]\nx=1\n")
    f = identify_file(p)
    assert f.ignored and f.kind == "eddypro-project"


def test_a_fluxit_metadata_ini_is_base_metadata(tmp_path):
    p = tmp_path / "metadata_site.ini"
    p.write_text("[Site]\nname = s\nlatitude = 50\n\n[instrument.A]\n"
                 "type = anemometer\n\n[profile.p1]\ncolumns = U@A\n")
    f = identify_file(p)
    assert f.kind == "fluxit-metadata" and _roles(f) == {"base_metadata": True}


def test_a_fluxit_project_ini_is_ignored(tmp_path):
    p = tmp_path / "project.ini"
    p.write_text("[project]\nid = s\n\n[io]\nraw_data_dir = data\n")
    f = identify_file(p)
    assert f.ignored and f.kind == "fluxit-project"


@pytest.mark.parametrize("name,body,kind,fmt", [
    ("metadata_changes_s.csv",
     "timestamp_utc,Site.canopy_height\n2024-01-01T00:00:00,0.3\n",
     "fluxit-changes", "wide"),
    ("changes_long.csv",
     "timestamp_utc,key,value\n2024-01-01T00:00:00,Site.canopy_height,0.3\n",
     "fluxit-changes", "long"),
    ("metadata_overrides_s.csv",
     "timestamp_utc,Site.canopy_height\n2024-01-01T00:00:00,0.3\n",
     "fluxit-overrides", "wide"),
])
def test_change_logs_and_overrides(tmp_path, name, body, kind, fmt):
    p = tmp_path / name
    p.write_text(body)
    f = identify_file(p)
    assert f.kind == kind and f.details["format"] == fmt
    group = "overrides" if "override" in kind else "changes"
    assert _roles(f) == {group: True}
    assert f.start == datetime(2024, 1, 1)


def test_a_parquet_change_log(tmp_path):
    p = tmp_path / "metadata_changes.parquet"
    pd.DataFrame({"timestamp_utc": ["2024-01-01T00:00:00"],
                  "Site.canopy_height": [0.3]}).to_parquet(p)
    f = identify_file(p)
    assert f.kind == "fluxit-changes"


def test_an_eddypro_dynamic_metadata_is_changes_through_ep2fluxit(tmp_path):
    p = tmp_path / "dyn.txt"
    p.write_text("date,time,canopy_height,master_sonic_height\n"
                 "2022-11-04,00:00,0.15,2.08\n2023-05-01,12:00,0.4,2.08\n")
    f = identify_file(p)
    assert f.kind == "eddypro-dynamic-metadata"
    assert _roles(f) == {"changes": True}
    assert (f.start, f.end) == (datetime(2022, 11, 4), datetime(2023, 5, 1, 12))


# ── biomet ───────────────────────────────────────────────────────────

def test_an_icos_l2_meteo_csv_is_biomet(tmp_path):
    p = tmp_path / "ICOSETC_XX_METEO_L2.csv"
    p.write_text("TIMESTAMP_START,TIMESTAMP_END,TA_1,SW_IN_1,RH_1\n"
                 "202401010030,202401010100,1.5,0,90\n"
                 "202401010100,202401010130,1.4,0,91\n")
    f = identify_file(p)
    assert f.kind == "icos-l2" and _roles(f) == {"biomet": True}
    assert (f.start, f.end) == (datetime(2024, 1, 1, 0, 30),
                                datetime(2024, 1, 1, 1, 30))


@pytest.mark.parametrize("text,expected", [
    ("202211230030", datetime(2022, 11, 23, 0, 30)),
    ("20230824073000.05", datetime(2023, 8, 24, 7, 30, 0, 50000)),
    ('"2023-05-01 00:00:00.1"', datetime(2023, 5, 1, 0, 0, 0, 100000)),
    ("2024-09-01T12:30", datetime(2024, 9, 1, 12, 30)),
    ("2022113", None),
    ("0.130834", None),
])
def test_time_stamps_are_read_digit_for_digit(text, expected):
    assert ident._parse_time(text) == expected


def test_icos_timestamps_with_other_names_is_a_plain_biomet_csv(tmp_path):
    p = tmp_path / "biomet.csv"
    p.write_text('"","TIMESTAMP_START","TIMESTAMP_END","Air_TempC_Avg","RH"\n'
                 '"1","202301010000","202301010030",-3.5,100\n')
    f = identify_file(p)
    assert f.kind == "biomet-csv" and _roles(f) == {"biomet": True}


@pytest.mark.parametrize("body,layout", [
    (("date,time,DOY,Ta,Pa\n[yyyy-mm-dd],[HH:MM],[ddd.ddd],[K],[Pa]\n"
      "2022-11-23,00:30,327.02,280.0,96910\n2022-11-23,01:00,327.04,280.1,96930\n"),
     "EddyPro output"),
    (("TIMESTAMP_1,Ta,Pa\nyyyymmddHHMM,degC,kPa\n202211230030,7.0,96.9\n"
      "202211230100,7.1,96.9\n"), "EddyPro input"),
])
def test_an_eddypro_biomet_csv_is_biomet_through_ep2fluxit(tmp_path, body, layout):
    p = tmp_path / "eddypro_biomet.csv"
    p.write_text(body)
    f = identify_file(p)
    assert f.kind == "eddypro-biomet" and _roles(f) == {"biomet": True}
    assert layout in f.details["layout"]
    assert f.start == datetime(2022, 11, 23, 0, 30)
    assert f.end == datetime(2022, 11, 23, 1, 0)


def test_a_half_hourly_csv_with_a_timestamp_is_a_plain_biomet_csv(tmp_path):
    p = tmp_path / "met.csv"
    rows = "".join(f"2024-01-01 {h:02d}:{m:02d}:00,1.0,2.0\n"
                   for h in range(3) for m in (0, 30))
    p.write_text("TIMESTAMP,TA,RH\n" + rows)
    f = identify_file(p)
    assert f.kind == "biomet-csv" and _roles(f) == {"biomet": True}


def test_a_table_of_dated_events_is_not_a_time_series(tmp_path):
    p = tmp_path / "ecmd.csv"
    p.write_text("DATE_OF_VARIATION,SITEID,SA_MODEL,HEIGHT\n"
                 "202111231220,BE-Dor,HS-50,2.08\n"
                 "202206010930,BE-Dor,HS-50,2.10\n"
                 "202310231010,BE-Dor,HS-50,2.04\n")
    assert identify_file(p).ignored


# ── not recognised ───────────────────────────────────────────────────

@pytest.mark.parametrize("name,content", [
    ("README.md", b"# A title\n\nSome prose, with a comma.\nMore words here.\n"),
    ("badm.json", b'{"site": "BE-Dor"}\n'),
    ("blob.bin", b"\x00\x01\x02\x03" * 100),
    ("empty.csv", b""),
    ("archive.zip", b"PK\x03\x04" + b"\x00" * 30),
])
def test_what_is_not_recognised_says_why(tmp_path, name, content):
    p = tmp_path / name
    p.write_bytes(content)
    f = identify_file(p)
    assert f.ignored and f.reason


# ── the template a name gives ────────────────────────────────────────

def test_the_template_follows_the_stamp_that_varies():
    names = [f"TOA5_1982.ts_data{card}_2023_05_{d:02d}_{h:02d}{m:02d}.dat"
             for card, d in (("20230504", 1), ("20230531", 6))
             for h in (0, 1) for m in (0, 30)]
    template, why = infer_template(names)
    # the card date differs between the names: ? (task 260)
    assert template == "TOA5_1982.ts_data????????_yyyy_mm_dd_HHMM.dat", why


def test_a_single_name_takes_the_stamp_nearest_its_end():
    assert infer_template(["TOA5_1982.ts_data20230504_2023_05_01_0000.dat"])[0] \
        == "TOA5_1982.ts_data20230504_yyyy_mm_dd_HHMM.dat"
    assert infer_template(["BE-Dor_EC_202409010000_v01.csv"])[0] \
        == "BE-Dor_EC_yyyymmddHHMM_v01.csv"


def test_a_name_without_a_time_gives_no_template_and_says_why():
    template, why = infer_template(["data_2024_09_01.csv"])
    assert template is None and "time" in why


def test_the_template_is_read_back_by_fluxits_own_reader():
    from fluxit.timeline import extract_timestamp_from_filename
    name = "site_2024-09-01_1230_raw.csv"
    template, _ = infer_template([name])
    assert extract_timestamp_from_filename(
        name, {"file_name_template": template}) == datetime(2024, 9, 1, 12, 30)


# ── the walk ─────────────────────────────────────────────────────────

def test_the_walk_takes_subfolders_by_default_and_not_when_told(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "sub" / "b.txt").write_text("x")
    files, missing, skipped = walk([tmp_path])
    assert {f.name for f in files} == {"a.txt", "b.txt"}
    assert missing == [] and skipped == []
    files, _, _ = walk([tmp_path], recursive=False)
    assert {f.name for f in files} == {"a.txt"}
    files, missing, _ = walk([tmp_path / "nowhere", tmp_path / "a.txt",
                              tmp_path])
    assert missing == [str(tmp_path / "nowhere")]
    assert len(files) == 2                       # a.txt listed once


def test_the_walk_leaves_a_fluxit_store_alone(tmp_path):
    store = tmp_path / "site.fluxit"
    (store / "ec").mkdir(parents=True)
    (store / "manifest.json").write_text("{}")
    (tmp_path / "a.txt").write_text("x")
    files, _, skipped = walk([tmp_path])
    assert [f.name for f in files] == ["a.txt"]
    assert skipped and "store" in skipped[0]["reason"]


def test_a_metadata_copied_out_of_an_archive_is_that_archive_s(tmp_path):
    arc = _ghg_halfhour(tmp_path)
    copy = tmp_path / "2024-10-09T000000_AIU-1464.metadata"
    copy.write_bytes(_EP_METADATA.encode())
    other = tmp_path / "meta"
    other.mkdir()
    edited = other / "2024-10-09T000000_AIU-1464.metadata"
    edited.write_bytes(_EP_METADATA.replace("canopy_height=0.1",
                                            "canopy_height=0.5").encode())
    by_name = {Path(f.path): f for f in identify([tmp_path]).files}
    assert by_name[copy].details["copy_of"].startswith(str(arc))
    assert "copy_of" not in by_name[edited].details


def test_identify_reads_a_sniff_not_the_payload(tmp_path, monkeypatch):
    """A 6 MB text file and a 3 MB TOB1 are identified from a few kB."""
    big = tmp_path / "BE-Dor_EC_202409010000_v01.csv"
    big.write_text("U,V,W,T_SONIC,CO2,H2O\n" + _numeric_rows(150_000))
    tob = _tob1(tmp_path / "TOB1_x.dat", datetime(2026, 1, 1), 150_000, 0.1)
    read = []
    real_open = open

    class Counting:
        def __init__(self, fh):
            self._fh = fh

        def read(self, n=-1):
            b = self._fh.read(n)
            read.append(len(b))
            return b

        def readline(self, *a):
            b = self._fh.readline(*a)
            read.append(len(b))
            return b

        def __getattr__(self, name):
            return getattr(self._fh, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._fh.close()

    monkeypatch.setattr(ident, "open",
                        lambda *a, **k: Counting(real_open(*a, **k)),
                        raising=False)
    for p in (big, tob):
        read.clear()
        f = identify_file(p)
        assert f.roles and f.roles[0].readable
        assert sum(read) < 64 * 1024, (p.name, sum(read), p.stat().st_size)


def test_the_cli_prints_the_table_and_json(tmp_path, capsys):
    _ghg_halfhour(tmp_path)
    assert ident.main([str(tmp_path)]) == 0
    assert "2024-10-09T000000_AIU-1464.ghg" in capsys.readouterr().out
    assert ident.main([str(tmp_path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["fluxit_identify"] == ident.SCHEMA_VERSION
    assert doc["files"][0]["kind"] == "ghg"
    assert ident.main([str(tmp_path / "nowhere")]) == 1

"""Campbell summary tables as biomet sources (``[biomet] format = campbell``).

A TOA5 or TOB1 summary table names its columns and gives their units in its
own header, and the logger stamps a record when it stores it, at the end of
the interval it covers. These tests pin what onboarding takes from that:
the store names (the ``_1_1_1`` sensor is the bare primary, and the logger's
own bare column wins over it), the records' edges and their UTC placement,
the conversion from the declared units (the metadata's ``[biomet.vid.*]``
over them), the refusal of a unit FluxIT does not read, and the files that
are not biomet tables (a time series, a single record). identify names both
tables readable biomet with the keys that read them.
"""
# The stamps are a logger's naive clock.
# ruff: noqa: DTZ001
from __future__ import annotations

import logging
import struct
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from fluxit import biomet_tables, identify
from fluxit import run as fluxit_run
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store

CS_EPOCH = datetime(1990, 1, 1)
UTC_OFFSET_S = 3600                     # the harness site: UTC+1

_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
sampling_frequency = 10
utc_offset = +01:00
input_timestamp = local_standard
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
wformat = uvw
wref = spar

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A
expected_cols = 4

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[metadata.defaults]
profile_id = v1
"""

# A summary table as EasyFlux writes one: position-1 sensors as _1_1_1, the
# bare G beside its G_1_1_1, a second sensor, a string column.
COLUMNS = [("TA_1_1_1", "deg C", "IEEE4"), ("RH_1_1_1", "%", "IEEE4"),
           ("PA", "kPa", "IEEE4"), ("WS", "m s-1", "IEEE4"),
           ("WD", "decimal degrees", "IEEE4"), ("G", "W m-2", "IEEE4"),
           ("G_1_1_1", "W m-2", "IEEE4"), ("TA_1_1_2", "deg C", "IEEE4"),
           ("e_amb", "kPa", "IEEE4"), ("note", "", "ASCII(8)")]


def _rows(n: int) -> list[dict]:
    return [{"TA_1_1_1": 20.0 + 0.5 * i, "RH_1_1_1": 60.0 + i, "PA": 86.5 - 0.01 * i,
             "WS": 2.0 + 0.1 * i, "WD": (350.0 + 5 * i) % 360, "G": 10.0 + i,
             "G_1_1_1": 99.0, "TA_1_1_2": 21.0, "e_amb": 1.2, "note": "ok"}
            for i in range(n)]


def write_tob1(path, t0: datetime, n: int, step_s: float, columns=COLUMNS,
               rows=None, table: str = "Biomet"):
    """A TOB1 table: SECONDS, NANOSECONDS, RECORD, then ``columns``."""
    rows = rows if rows is not None else _rows(n)
    names = ["SECONDS", "NANOSECONDS", "RECORD"] + [c for c, _u, _t in columns]
    units = ["SECONDS", "NANOSECONDS", "RN"] + [u for _c, u, _t in columns]
    types = ["ULONG", "ULONG", "ULONG"] + [t for _c, _u, t in columns]

    def line(vals):
        return ",".join(f'"{v}"' for v in vals) + "\r\n"
    hdr = (line(["TOB1", "Stn", "CR1000X", "70306", "CR1000X.Std", "CPU:t.cr1x",
                 "1", table]) + line(names) + line(units)
           + line(["", "", ""] + ["Smp"] * len(columns)) + line(types)).encode("ascii")
    fmt = "<III" + "".join("f" if t == "IEEE4" else f"{t[6:-1]}s" for _c, _u, t in columns)
    body = bytearray()
    for i in range(n):
        t = t0 + timedelta(seconds=i * step_s)
        secs = int((t - CS_EPOCH).total_seconds())
        vals = [rows[i][c].encode("ascii") if t_.startswith("ASCII") else rows[i][c]
                for c, _u, t_ in columns]
        body += struct.pack(fmt, secs, t.microsecond * 1000, i, *vals)
    path.write_bytes(hdr + bytes(body))
    return path


def write_toa5(path, t0: datetime, n: int, step_s: float, columns=COLUMNS,
               rows=None, table: str = "Met30"):
    """A TOA5 table: TIMESTAMP, RECORD, then ``columns``; None is NAN."""
    rows = rows if rows is not None else _rows(n)

    def line(vals):
        return ",".join(f'"{v}"' for v in vals) + "\r\n"
    head = (line(["TOA5", "Stn", "CR1000X", "70306", "CR1000X.Std", "CPU:t.cr1x",
                  "1", table]) + line(["TIMESTAMP", "RECORD"] + [c for c, _u, _t in columns])
            + line(["TS", "RN"] + [u for _c, u, _t in columns])
            + line(["", ""] + ["Avg"] * len(columns)))
    out = []
    for i in range(n):
        t = t0 + timedelta(seconds=i * step_s)
        stamp = t.strftime("%Y-%m-%d %H:%M:%S") + (
            f".{t.microsecond // 100000}" if t.microsecond else "")
        cells = []
        for c, _u, ty in columns:
            v = rows[i][c]
            cells.append('"NAN"' if v is None else (f'"{v}"' if ty.startswith("ASCII") else f"{v}"))
        out.append(f'"{stamp}",{i},' + ",".join(cells) + "\r\n")
    path.write_text(head + "".join(out), encoding="ascii", newline="")
    return path


def _project(path, md, raw, out, store, biomet_lines):
    path.write_text(
        "[project]\nid = BM\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
        f"[biomet]\n{biomet_lines}\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    (raw / "20250101_0000_test.csv").write_text(
        "\n".join("1.0,0.1,0.05,290.0" for _ in range(200)) + "\n", encoding="utf-8")
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"

    def configure(biomet_lines, md_text=None):
        if md_text is not None:
            md.write_text(md_text, encoding="utf-8")
        _project(ini, md, raw, out, store_dir, biomet_lines)

    def cli(*argv):
        monkeypatch.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    def stored():
        return Store.open(store_dir).read_biomet().sort_values(BIOMET_TS_START) \
            .reset_index(drop=True)

    return {"tmp": tmp_path, "store": store_dir, "cli": cli,
            "configure": configure, "stored": stored}


def _utc(local: datetime) -> int:
    return int((local - datetime(1970, 1, 1)).total_seconds()) - UTC_OFFSET_S


T0 = datetime(2025, 1, 1, 0, 30)          # the first record ends at 00:30


# ── What is read, and under which name ──────────────────────────────────

@pytest.mark.parametrize("writer", [write_tob1, write_toa5], ids=["TOB1", "TOA5"])
def test_a_summary_table_onboards_by_its_header(site, writer):
    p = writer(site["tmp"] / "met.dat", T0, 6, 1800)
    site["configure"](f"format = campbell\ndata_file = {p}\n")
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    want = pd.DataFrame(_rows(6))
    assert len(got) == 6
    # each record ends at its stamp and lasts the stamps' spacing
    assert got[BIOMET_TS_END].tolist() == [_utc(T0 + timedelta(minutes=30 * i)) for i in range(6)]
    assert (got[BIOMET_TS_END] - got[BIOMET_TS_START]).eq(1800).all()
    # the _1_1_1 sensor is the bare primary; the logger's own bare G wins
    assert {"TA", "RH", "PA", "WS", "WD", "G", "e_amb"} <= set(got.columns)
    assert {"TA_1_1_2", "G_1_1_1"} <= set(got.columns)
    assert not {"TA_1_1_1", "RH_1_1_1", "note",
                "SECONDS", "NANOSECONDS", "RECORD", "TIMESTAMP"} & set(got.columns)
    # TOB1 holds IEEE4: the values as their float32 read them
    as_written = np.float32 if writer is write_tob1 else np.float64

    def vals(c):
        return want[c].to_numpy(as_written).astype(np.float64)
    # the declared units, converted: deg C -> K, kPa -> Pa; the rest as declared
    np.testing.assert_allclose(got["TA"], vals("TA_1_1_1") + 273.15, rtol=0, atol=1e-9)
    np.testing.assert_allclose(got["TA_1_1_2"], vals("TA_1_1_2") + 273.15, rtol=0, atol=1e-9)
    np.testing.assert_allclose(got["G_1_1_1"], vals("G_1_1_1"), rtol=0, atol=1e-9)
    np.testing.assert_allclose(got["PA"], vals("PA") * 1000.0, rtol=1e-12)
    np.testing.assert_allclose(got["RH"], vals("RH_1_1_1"), rtol=1e-12)
    np.testing.assert_allclose(got["G"], vals("G"), rtol=1e-12)
    np.testing.assert_allclose(got["e_amb"], vals("e_amb"), rtol=1e-12)   # untyped: as read
    units = Store.open(site["store"]).manifest.biomet_units
    assert units["TA"] == "K" and units["PA"] == "Pa"


def test_tables_in_toa5_and_tob1_are_one_format(site):
    a = write_tob1(site["tmp"] / "a.dat", T0, 4, 1800)
    b = write_toa5(site["tmp"] / "b.dat", T0 + timedelta(hours=2), 4, 1800)
    site["configure"](f"format = campbell\ndata_files = {a}, {b}\n")
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    assert len(got) == 8 and got["source_file"].tolist() == ["a.dat"] * 4 + ["b.dat"] * 4


def test_missing_values_are_nan(site):
    rows = _rows(4)
    rows[1]["TA_1_1_1"] = None                # TOA5 "NAN"
    rows[2]["PA"] = -9999.0                   # the suite's sentinel
    p = write_toa5(site["tmp"] / "met.dat", T0, 4, 1800, rows=rows)
    site["configure"](f"format = campbell\ndata_file = {p}\n")
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    assert np.isnan(got["TA"][1]) and np.isnan(got["PA"][2])
    assert not np.isnan(got["TA"][0]) and not np.isnan(got["PA"][1])


# ── Units ───────────────────────────────────────────────────────────────

def test_a_unit_in_the_metadata_wins_over_the_header(site):
    p = write_tob1(site["tmp"] / "met.dat", T0, 4, 1800)
    site["configure"](f"format = campbell\ndata_file = {p}\n",
                      md_text=_MD + "\n[biomet.vid.PA]\nsource_units = hPa\n")
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    want = pd.DataFrame(_rows(4))["PA"].to_numpy(np.float32).astype(np.float64)
    np.testing.assert_allclose(got["PA"], want * 100.0, rtol=1e-12)


def test_a_unit_fluxit_does_not_read_is_refused_with_the_fix(site):
    cols = [("TA_1_1_1", "Deg_Cent", "IEEE4"), ("RH_1_1_1", "%", "IEEE4")]
    rows = [{"TA_1_1_1": 20.0, "RH_1_1_1": 50.0}, {"TA_1_1_1": 21.0, "RH_1_1_1": 51.0}]
    p = write_toa5(site["tmp"] / "met.dat", T0, 2, 1800, columns=cols, rows=rows)
    site["configure"](f"format = campbell\ndata_file = {p}\n")
    with pytest.raises(ValueError, match=r"column TA declares the unit 'Deg_Cent'.*"
                                         r"\[biomet\.vid\.TA\] source_units"):
        site["cli"]("onboard", "biomet")
    # declared in the metadata, the same file reads
    site["configure"](f"format = campbell\ndata_file = {p}\n",
                      md_text=_MD + "\n[biomet.vid.TA]\nsource_units = degC\n")
    site["cli"]("onboard", "biomet")
    np.testing.assert_allclose(site["stored"]()["TA"], [293.15, 294.15], atol=1e-9)


def test_a_unit_that_does_not_convert_is_refused(site):
    cols = [("TA_1_1_1", "m s-1", "IEEE4"), ("RH_1_1_1", "%", "IEEE4")]
    rows = [{"TA_1_1_1": 20.0, "RH_1_1_1": 50.0}, {"TA_1_1_1": 21.0, "RH_1_1_1": 51.0}]
    p = write_toa5(site["tmp"] / "met.dat", T0, 2, 1800, columns=cols, rows=rows)
    site["configure"](f"format = campbell\ndata_file = {p}\n")
    with pytest.raises(ValueError, match=r"column TA in 'm \* s\*\*-1' does not convert to K"):
        site["cli"]("onboard", "biomet")


@pytest.mark.parametrize("text, unit", [
    ("deg C", "degC"), ("Deg C", "degC"), ("C", "degC"), ("%", "percent"),
    ("m s-1", "m * s**-1"), ("W m-2", "W * m**-2"), ("kg m-1 s-2", "kg * m**-1 * s**-2"),
    ("umol m-2 s-1", "umol * m**-2 * s**-1"), ("decimal degrees", "deg"),
    ("kPa", "kPa"), ("mbar", "mbar"), ("W/m^2", "W/m^2"), ("", None),
    ("ugCH4 m-2 s-1", None), ("fraction", None), ("Klvin", None)])
def test_campbell_units_in_the_registry_s_spelling(text, unit):
    assert biomet_tables.campbell_unit(text) == unit


# ── EasyFlux DL bundles ─────────────────────────────────────────────────

BIOMET_COLUMNS = COLUMNS[:5]               # TA, RH (as _1_1_1), PA, WS, WD


def write_bundle(path, t_end: datetime, with_biomet: bool = True):
    """A half-hour bundle: a 10 Hz Time_Series and, optionally, 30
    one-minute Biomet records ending at ``t_end``."""
    import tarfile
    work = path.parent.parent / f"_work_{path.stem}"     # not in a biomet source
    work.mkdir()
    ts = write_tob1(work / "ts.dat", t_end - timedelta(minutes=30) + timedelta(seconds=0.1),
                    20, 0.1, columns=[("Ux", "m s-1", "IEEE4")],
                    rows=[{"Ux": 1.0}] * 20, table="Time_Series")
    with tarfile.open(path, "w") as tf:
        tf.add(ts, arcname="70306.Time_Series_830.dat")
        if with_biomet:
            bm = write_tob1(work / "bm.dat", t_end - timedelta(minutes=29), 30, 60,
                            columns=BIOMET_COLUMNS, rows=_rows(30), table="Biomet")
            tf.add(bm, arcname="70306.Biomet_830.dat")
    return path


def test_a_bundle_s_biomet_table_onboards_from_a_folder_of_bundles(site, caplog):
    folder = site["tmp"] / "bundles"
    folder.mkdir()
    write_bundle(folder / "fluxcor_2025-01-01_00-30-09.tar", datetime(2025, 1, 1, 0, 30))
    write_bundle(folder / "fluxcor_2025-01-01_01-00-09.tar", datetime(2025, 1, 1, 1, 0))
    write_bundle(folder / "fluxcor_2025-01-01_01-30-09.tar", datetime(2025, 1, 1, 1, 30),
                 with_biomet=False)
    caplog.set_level(logging.INFO, logger="fluxit")
    site["configure"](f"format = campbell\ndata_dir = {folder}\n")
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    assert len(got) == 60                                 # 30 + 30; the third has none
    assert got[BIOMET_TS_END].tolist() == [
        _utc(datetime(2025, 1, 1, 0, 1) + timedelta(minutes=i)) for i in range(60)]
    assert (got[BIOMET_TS_END] - got[BIOMET_TS_START]).eq(60).all()
    want = pd.DataFrame(_rows(30))["TA_1_1_1"].to_numpy(np.float32).astype(np.float64)
    np.testing.assert_allclose(got["TA"][:30], want + 273.15, atol=1e-9)
    assert any("01-30-09.tar" in r.getMessage() and "no Biomet table" in r.getMessage()
               for r in caplog.records)


def test_identify_names_a_bundle_s_biomet_readable(tmp_path):
    (tmp_path / "logger").mkdir()
    p = write_bundle(tmp_path / "logger" / "fluxcor_2025-01-01_00-30-09.tar",
                     datetime(2025, 1, 1, 0, 30))
    f = identify.identify_file(p)
    assert [(r.group, r.readable) for r in f.roles] == [("raw", True), ("biomet", True)]
    (bio,) = identify.identify([p]).groups["biomet"]
    assert bio.readable and bio.kind == "dl-bundle"
    # the bundles' folder, walked for bundles only
    assert bio.ini == {"biomet.format": "campbell",
                       "biomet.data_dir": [str(tmp_path / "logger")],
                       "biomet.glob_pattern": "*.tar"}


# ── Files that are not biomet tables ────────────────────────────────────

def test_a_time_series_beside_the_tables_is_left_to_the_ec_stream(site, caplog):
    folder = site["tmp"] / "logger"
    folder.mkdir()
    write_tob1(folder / "met.dat", T0, 4, 1800)
    write_tob1(folder / "ts.dat", datetime(2025, 1, 1, 0, 0, 0, 100000), 50, 0.1,
               table="Time_Series")
    caplog.set_level(logging.INFO, logger="fluxit")
    site["configure"](f"format = campbell\ndata_dir = {folder}\n")
    site["cli"]("onboard", "biomet")
    assert set(site["stored"]()["source_file"]) == {"met.dat"}
    assert any("ts.dat" in r.getMessage() and "time series" in r.getMessage()
               for r in caplog.records)


def test_a_table_of_one_record_is_not_read(site, caplog):
    a = write_tob1(site["tmp"] / "a.dat", T0, 4, 1800)
    one = write_toa5(site["tmp"] / "one.dat", T0 + timedelta(hours=3), 1, 1800)
    site["configure"](f"format = campbell\ndata_files = {a}, {one}\n")
    site["cli"]("onboard", "biomet")
    assert set(site["stored"]()["source_file"]) == {"a.dat"}
    assert any("one.dat" in r.getMessage() and "1 record" in r.getMessage()
               for r in caplog.records if r.levelno == logging.WARNING)


# ── Change detection, and the run without a store ──────────────────────

def test_onboarding_again_rewrites_nothing(site, caplog):
    p = write_tob1(site["tmp"] / "met.dat", T0, 4, 1800)
    site["configure"](f"format = campbell\ndata_file = {p}\n")
    site["cli"]("onboard", "biomet")
    caplog.set_level(logging.INFO, logger="fluxit")
    site["cli"]("onboard", "biomet")
    assert any("Biomet unchanged" in r.getMessage() for r in caplog.records)


def test_a_run_without_a_store_refuses_a_campbell_table(tmp_path):
    from fluxit.biomet import load_biomet_bundle
    p = write_tob1(tmp_path / "met.dat", T0, 4, 1800)
    cfg = {"biomet.format": "campbell", "biomet.data_file": str(p),
           "__ini_path__": str(tmp_path / "project.ini")}
    with pytest.raises(ValueError, match="read into the store"):
        load_biomet_bundle(cfg, None, None, store=None)


# ── identify ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("writer", [write_tob1, write_toa5], ids=["TOB1", "TOA5"])
def test_identify_names_a_summary_table_readable_biomet(tmp_path, writer):
    p = writer(tmp_path / "met.dat", T0, 6, 1800)
    f = identify.identify_file(p)
    assert f.kind == "campbell-table"
    assert [(r.group, r.readable) for r in f.roles] == [("biomet", True)]
    assert "format = campbell" in f.roles[0].how
    r = identify.identify([tmp_path])
    (bio,) = r.groups["biomet"]
    assert bio.readable
    assert bio.ini == {"biomet.format": "campbell", "biomet.data_files": str(p)}


def test_the_summary_line_is_identify_s():
    assert biomet_tables.SUMMARY_MIN_INTERVAL_S == identify._HF_MAX_INTERVAL_S

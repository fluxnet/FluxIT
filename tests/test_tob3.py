"""Campbell TOB3: FluxIT reads what Campbell's converter reads.

The test data's ``fixtures/tob3`` (``tests/testdata.py``) holds synthetic TOB3 files, one rule each, beside the
TOB1 and TOA5 that ``csidft_convert.exe`` (the converter a host application ran)
wrote from them, or its refusal; ``cases.json`` says what each is for. They
were made by
``docs/evidence/2026-11-04-tob3-against-the-converter/make_fixtures.py``. Then
a TOB3 onboards into a store as its TOB1 does, and, where the bench is
present, the bench's TOB3 decodes to its TOB1 conversion bit for bit.
"""
# The times are the logger's own clock, which carries no zone.
# ruff: noqa: DTZ001
from __future__ import annotations

import csv
import gzip
import json
import struct
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit import tob1, tob3
from fluxit.io import SourceCollisionError
from fluxit.store import Store
from fluxit.timeline import FileClock, check_raw_name_collisions

FIX = testdata.path("fixtures", "tob3")
CASES: dict[str, dict] = (json.loads((FIX / "cases.json").read_text())
                          if (FIX / "cases.json").is_file() else {})
_NEEDS_FIX = testdata.needs(FIX)
_BENCH = testdata.bench()
_LOGAN = _BENCH / "csi-tob1" / "data" / "logan"

#: The types the converter writes into its TOB1, as stored.
_TOB1_TYPES = {"ULONG": "<u4", "LONG": "<i4", "IEEE4": "<f4", "IEEE8": "<f8",
               "USHORT": "<u2", "SHORT": "<i2", "INT1": "i1", "FP2": ">u2"}


def _converter_tob1(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """The converter's TOB1, read by its own header line, every type it
    writes included (FluxIT's TOB1 reader knows no INT1)."""
    raw = path.read_bytes()
    pos, lines = 0, []
    for _ in range(5):
        end = raw.index(b"\n", pos) + 1
        lines.append(raw[pos:end].decode("ascii").strip())
        pos = end
    names = next(csv.reader([lines[1]]))
    types = next(csv.reader([lines[4]]))
    dt = np.dtype([(f"f{i}", _TOB1_TYPES.get(t) or f"S{t[6:-1]}")
                   for i, t in enumerate(types)])
    return names, types, np.frombuffer(raw[pos:], dtype=dt)


def _converter_toa5(path: Path) -> list[list[str]]:
    return list(csv.reader(path.read_text().splitlines()))[4:]


def _stamp(seconds: int, nanoseconds: int) -> str:
    """A time as the converter prints it in TOA5."""
    t = datetime(1990, 1, 1) + timedelta(seconds=int(seconds))
    s = t.strftime("%Y-%m-%d %H:%M:%S")
    return s + ("." + f"{int(nanoseconds):09d}".rstrip("0") if nanoseconds else "")


_MARKERS = {"NAN": np.nan, "INF": np.inf, "-INF": -np.inf}


def _toa5_value(text: str) -> float:
    return _MARKERS[text] if text in _MARKERS else float(text)


_READ = sorted(n for n, c in CASES.items() if c["fluxit"] == "reads" and n != "fp2_all")


@_NEEDS_FIX
def test_the_fixture_corpus_is_whole():
    assert len(_READ) >= 30
    for name, c in CASES.items():
        if name == "fp2_all":
            continue
        assert (FIX / f"{name}.dat").is_file()
        refused = (FIX / f"{name}.refused").is_file()
        assert refused == c["converter"].startswith("refuses"), name


@_NEEDS_FIX
@pytest.mark.parametrize("name", _READ)
def test_tob3_is_read_as_the_converter_reads_it(name):
    df, _hdr = tob3.read_tob3(FIX / f"{name}.dat")
    names, types, ref = _converter_tob1(FIX / f"{name}.tob1")
    rows = _converter_toa5(FIX / f"{name}.toa5")
    assert list(df.columns) == names
    assert len(df) == len(ref) == len(rows)
    for i, (col, typ) in enumerate(zip(names, types)):
        got, want = df[col].to_numpy(), ref[f"f{i}"]
        if typ == "FP2":
            texts = [r[i - 1] for r in rows]       # TOA5 has no NANOSECONDS column
            assert np.array_equal(got, [_toa5_value(t) for t in texts], equal_nan=True)
        elif typ.startswith("ASCII"):
            assert list(got) == [b.decode("latin-1").rstrip("\x00").strip() for b in want]
        else:
            native = want.astype(want.dtype.newbyteorder("="))
            assert got.dtype == native.dtype, col
            if native.dtype.kind == "f":
                width = {4: np.uint32, 8: np.uint64}[native.itemsize]
                assert np.array_equal(got.view(width), native.view(width)), col
            else:
                assert np.array_equal(got, native), col
    stamps = [_stamp(s, n) for s, n in zip(df["SECONDS"], df["NANOSECONDS"])]
    assert stamps == [r[0] for r in rows]
    assert [int(r[1]) for r in rows] == df["RECORD"].tolist()


@_NEEDS_FIX
@pytest.mark.parametrize("name", sorted(n for n, c in CASES.items()
                                        if c["fluxit"] == "refuses"))
def test_what_fluxit_does_not_read_is_refused_with_the_reason(name):
    with pytest.raises(tob3.Tob3Error) as e:
        tob3.read_tob3(FIX / f"{name}.dat")
    assert str(e.value)


@_NEEDS_FIX
def test_files_the_converter_refuses_are_refused_by_fluxit_too():
    refused = {n for n, c in CASES.items() if c["converter"].startswith("refuses")}
    assert refused == {"minor_size_zero", "resolution_SecMsec", "type_UINT1"}
    assert all(CASES[n]["fluxit"] == "refuses" for n in refused)


@_NEEDS_FIX
def test_a_first_frame_without_a_valid_stamp_leaves_nothing_to_read():
    df, _ = tob3.read_tob3(FIX / "first_frame_bad.dat")
    assert df.empty and list(df.columns) == ["SECONDS", "NANOSECONDS", "RECORD", "X"]
    with pytest.raises(tob3.Tob3Error, match="no record"):
        tob3.time_range(FIX / "first_frame_bad.dat")


@_NEEDS_FIX
def test_reading_stops_at_a_bad_frame_and_says_what_it_leaves(caplog):
    with caplog.at_level("WARNING", logger="fluxit"):
        df, _ = tob3.read_tob3(FIX / "stops_at_bad_frame.dat")
    assert df["RECORD"].tolist() == [1, 2]
    assert "1 valid frame(s) after it are not read" in caplog.text


@_NEEDS_FIX
def test_the_unwritten_tail_of_a_ring_is_not_a_warning(caplog):
    with caplog.at_level("WARNING", logger="fluxit"):
        tob3.read_tob3(FIX / "tail_unwritten.dat")
    assert caplog.text == ""


@_NEEDS_FIX
def test_fp2_is_read_as_the_converter_reads_every_code():
    with gzip.open(FIX / "fp2_all.toa5.gz", "rt", encoding="ascii") as fh:
        # as printed in the TOA5: the markers quoted
        want = np.array([_toa5_value(t.strip('"')) for t in fh.read().split()])
    got = tob3.fp2_values(np.arange(65536, dtype=np.uint16))
    assert want.size == 65536
    assert np.array_equal(got, want, equal_nan=True)
    assert np.isnan(got[0x9FFE]) and got[0x1FFF] == np.inf and got[0x9FFF] == -np.inf
    assert got[0x2003] == 0.3 and got[0xFFFF] == -8.191


@_NEEDS_FIX
def test_the_time_range_spans_the_records_whatever_their_order():
    t0, t1 = tob3.time_range(FIX / "time_backwards.dat")
    df, _ = tob3.read_tob3(FIX / "time_backwards.dat")
    t = tob1.naive_datetimes(df)
    assert (t0, t1) == (t.min(), t.max())
    assert t.iloc[0] > t.iloc[-1]          # read in ring order, not sorted


@_NEEDS_FIX
def test_the_header_is_read_and_its_refusals_say_why(tmp_path):
    h = tob3.read_header(FIX / "types.dat")
    assert h.header_bytes == 1024 and h.records_per_frame == 3
    assert h.interval_ns == 50_000_000 and h.resolution_ns == 100_000
    assert h.frame_columns[:4] == ["SECONDS", "NANOSECONDS", "RECORD", "A"]
    assert tob3.is_tob3(FIX / "types.dat") and not tob3.is_tob3(FIX / "types.tob1")
    with pytest.raises(tob3.Tob3Error, match="BOOL"):
        tob3.read_header(FIX / "type_BOOL.dat")
    with pytest.raises(tob3.Tob3Error, match="event-driven"):
        tob3.read_header(FIX / "interval_0.dat")
    with pytest.raises(tob3.Tob3Error, match="resolution"):
        tob3.read_header(FIX / "resolution_SecMsec.dat")
    with pytest.raises(tob3.Tob3Error, match="invalid subframe size"):
        tob3.read_tob3(FIX / "minor_size_zero.dat")
    with pytest.raises(tob3.Tob3Error, match="damaged"):
        tob3.read_tob3(FIX / "wrapped_damaged.dat")


# ---------------------------------------------------------------------------
# Onboarding: a TOB3 becomes the store its TOB1 conversion becomes
# ---------------------------------------------------------------------------

_STAMP = 0x2B6D
_COLS = '"Ux","Ts"\r\n"m s-1","deg C"\r\n"Smp","Smp"\r\n'


def _write_tob3(path: Path, epoch0_naive: int, n: int, per_frame: int = 10,
                hz: float = 1.0) -> None:
    """n end-stamped samples, ``per_frame`` to a frame, Ux = 1 + 0.001 i."""
    fs = 12 + per_frame * 8 + 4
    head = ('"TOB3","T","CR1000X","1","CR1000X.Std","CPU:t.cr1x","1","2026-01-01 00:00:00"\r\n'
            f'"Time_Series","{round(1000 / hz)} MSEC","{fs}","100000","{_STAMP}",'
            '"Sec100Usec","0","0","1"\r\n' + _COLS + '"IEEE4L","IEEE4L"\r\n').encode()
    dt_ns = round(1e9 / hz)
    body = bytearray()
    for f0 in range(1, n + 1, per_frame):
        t_ns = (epoch0_naive - tob1.CS_EPOCH_UNIX) * 10**9 + f0 * dt_ns
        secs, ns = divmod(t_ns, 10**9)
        body += struct.pack("<III", secs, ns // 100_000, f0)
        for i in range(f0, f0 + per_frame):
            body += struct.pack("<ff", 1.0 + 0.001 * i, 20.0)
        body += struct.pack("<I", _STAMP << 16)
    body += bytes(3 * fs)                         # never-written ring slots
    path.write_bytes(head + bytes(body))


def _write_tob1(path: Path, epoch0_naive: int, n: int, hz: float = 1.0) -> None:
    head = (b'"TOB1","T","CR1000X","1","CR1000X.Std","CPU:t.cr1x","1","Time_Series"\r\n'
            b'"SECONDS","NANOSECONDS","RECORD","Ux","Ts"\r\n'
            b'"SECONDS","NANOSECONDS","RN","m s-1","deg C"\r\n'
            b'"","","","Smp","Smp"\r\n"ULONG","ULONG","ULONG","IEEE4","IEEE4"\r\n')
    dt_ns = round(1e9 / hz)
    body = bytearray()
    for i in range(1, n + 1):
        secs, ns = divmod((epoch0_naive - tob1.CS_EPOCH_UNIX) * 10**9 + i * dt_ns, 10**9)
        body += struct.pack("<IIIff", secs, ns, i, 1.0 + 0.001 * i, 20.0)
    path.write_bytes(head + bytes(body))


def _site(tmp_path: Path, name: str, write, monkeypatch):
    root = tmp_path / name
    raw = root / "raw"
    raw.mkdir(parents=True)
    epoch0 = 1777240000 // 1800 * 1800
    write(raw, epoch0)
    md = root / "metadata.ini"
    md.write_text(
        "[Site]\nname = T\nlatitude = 40.0\nlongitude = -100.0\n"
        "elevation = 100\nsampling_frequency = 1\nutc_offset = -06:00\n"
        "input_timestamp = local_standard\ninput_timestamp_reference = start\n\n"
        "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = custom\n"
        "path_length = 125\nhpath_length = 110\nresponse_time = 20\nheight = 3.0\n\n"
        "[profile.campbell]\nseparator = comma\nheader_rows = 5\n"
        "columns = IGNORE, IGNORE, IGNORE, U@A, T_SONIC@A\nexpected_cols = 5\n\n"
        "[vid.U@A]\nsource_units = m/s\n\n[vid.T_SONIC@A]\nsource_units = degC\n\n"
        "[metadata.defaults]\nprofile_id = campbell\n", encoding="utf-8")
    ini = root / "project.ini"
    store_dir = root / "store"
    ini.write_text(
        "[project]\nid = CAMPBELL\nversion = 0.0.1\nfile_name_template = unused\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {root / 'out'}\nstore_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    (root / "out").mkdir()
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(store_dir), epoch0


def test_a_tob3_onboards_into_the_store_its_tob1_conversion_makes(tmp_path, monkeypatch):
    s3, epoch0 = _site(tmp_path, "tob3", lambda raw, e0: _write_tob3(
        raw / "TimeSeries_T.dat", e0, n=3600), monkeypatch)
    s1, _ = _site(tmp_path, "tob1", lambda raw, e0: _write_tob1(
        raw / "TOB1_TimeSeries_T.dat", e0, n=3600), monkeypatch)
    e3 = sorted(s3.manifest.file_index, key=lambda e: e.timestamp)
    e1 = sorted(s1.manifest.file_index, key=lambda e: e.timestamp)
    start = epoch0 + 6 * 3600                     # the logger keeps -06:00
    assert [e.timestamp for e in e3] == [e.timestamp for e in e1] == [start, start + 1800]
    assert [e.chunk_rows for e in e3] == [e.chunk_rows for e in e1] == [[300] * 6] * 2
    assert all(e.source_file == "TimeSeries_T.dat" for e in e3)
    a, b = s3.read_slot(start, 3600), s1.read_slot(start, 3600)
    assert len(a) == 3600
    pd.testing.assert_frame_equal(a, b)
    assert a["U@A"].iloc[0] == pytest.approx(1.001)
    assert a["T_SONIC@A"].iloc[0] == pytest.approx(293.15)


def test_an_unchanged_tob3_is_not_read_again(tmp_path, monkeypatch, caplog):
    def write(raw, e0):
        _write_tob3(raw / "TimeSeries_T.dat", e0, n=1800)
    _site(tmp_path, "a", write, monkeypatch)
    caplog.clear()
    with caplog.at_level("INFO"):
        fluxit_run.main()
    assert "Nothing to onboard" in caplog.text


def test_two_tob3_files_of_one_name_are_refused(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        _write_tob3(tmp_path / d / "TimeSeries.dat", 1777240000 // 1800 * 1800, n=20)
    clock = FileClock.single({"Site.utc_offset": "+00:00"}, {"project.file_name_template": "x"})
    with pytest.raises(SourceCollisionError):
        check_raw_name_collisions([tmp_path / "a" / "TimeSeries.dat",
                                   tmp_path / "b" / "TimeSeries.dat"], clock)


# ---------------------------------------------------------------------------
# The bench: the TOB3 decodes to its TOB1 conversion, bit for bit
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _LOGAN.is_dir(), reason=f"the test bench is absent: {_LOGAN}")
def test_the_bench_tob3_is_its_tob1_conversion_bit_for_bit():
    """The bench's TOB1 is byte-identical to what tob3_convert.py writes
    from the TOB3 (checked in the evidence); the decoded frames agree on
    every column, its type and every bit."""
    a, _h = tob3.read_tob3(_LOGAN / "TimeSeries_SN1195_07180000_07190000_2026.dat")
    b, _ = tob1.read_tob1(
        _LOGAN / "TOB1_TimeSeries_SN1195_07180000_07190000_2026_2026_199_0000.dat")
    assert len(a) == 1727981 and list(a.columns) == list(b.columns)
    assert list(a.dtypes) == list(b.dtypes)
    for c in b.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind == "f":
            assert np.array_equal(x.view(np.uint32), y.view(np.uint32)), c
        else:
            assert np.array_equal(x, y), c
    assert tob3.time_range(_LOGAN / "TimeSeries_SN1195_07180000_07190000_2026.dat") == \
        tob1.time_range(_LOGAN / "TOB1_TimeSeries_SN1195_07180000_07190000_2026_2026_199_0000.dat")

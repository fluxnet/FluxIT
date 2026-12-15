"""EasyFlux DL bundles: the Time_Series table is raw data, read as the same
TOB1 on disk is read; members are known by their table name, as a host
application's ``parsers/tar_extract.py`` knew them; a folder of bundles onboards into
the store the extracted TOB1s make. Where the bench is present, its bundle is
read too.
"""
from __future__ import annotations

import io
import struct
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit import dl_bundle, tob1
from fluxit import run as fluxit_run
from fluxit.campbell import placed_by_payload
from fluxit.store import Store

_BENCH = testdata.bench()
_BUNDLE = _BENCH / "csi-tob1" / "data" / "logan" / "fluxcor_2026-08-03_21-00-09.732.tar"


def _tob1_bytes(table: str, epoch0_naive: int, n: int, hz: float = 1.0,
                cols: tuple[str, ...] = ("Ux", "Ts")) -> bytes:
    """A TOB1 table: n end-stamped records, Ux = 1 + 0.001 i, Ts = 20."""
    head = (f'"TOB1","70306","CR1000X","70306","CR1000X.Std","CPU:t.cr1x","1","{table}"\r\n'
            '"SECONDS","NANOSECONDS","RECORD",' + ",".join(f'"{c}"' for c in cols) + "\r\n"
            '"SECONDS","NANOSECONDS","RN",' + ",".join('"u"' for _ in cols) + "\r\n"
            '"","","",' + ",".join('"Smp"' for _ in cols) + "\r\n"
            '"ULONG","ULONG","ULONG",' + ",".join('"IEEE4"' for _ in cols) + "\r\n").encode()
    dt_ns = round(1e9 / hz)
    body = bytearray()
    for i in range(1, n + 1):
        secs, ns = divmod((epoch0_naive - tob1.CS_EPOCH_UNIX) * 10**9 + i * dt_ns, 10**9)
        body += struct.pack("<III", secs, ns, i)
        body += struct.pack("<" + "f" * len(cols), 1.0 + 0.001 * i, *([20.0] * (len(cols) - 1)))
    return head + bytes(body)


_METADATA = (b'"TOA5","70306","CR1000X","70306","CR1000X.Std","CPU:t.cr1x","1","MetaData"\r\n'
             b'"TIMESTAMP","RECORD","latitude"\r\n"TS","RN","deg"\r\n"","","Smp"\r\n'
             b'"2026-08-03 21:00:00",830,41.766\r\n')


def _bundle(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def _easyflux_bundle(path: Path, epoch0: int, n: int = 1800) -> Path:
    return _bundle(path, {
        "70306.Time_Series_830.dat": _tob1_bytes("Time_Series", epoch0, n),
        "70306.Biomet_830.dat": _tob1_bytes("Biomet", epoch0, n // 60, hz=1 / 60,
                                            cols=("TA_1_1_1",)),
        "70306.MetaData_830.dat": _METADATA})


def _member_read_as_a_file(tmp_path: Path, bundle: Path, name: str) -> pd.DataFrame:
    """What the host did: extract the member, read it as a TOB1."""
    out = tmp_path / "extracted"
    out.mkdir(exist_ok=True)
    with tarfile.open(bundle) as tf:
        (out / name).write_bytes(tf.extractfile(name).read())
    return tob1.read_tob1(out / name)[0]


# ── which member is which ──────────────────────────────────────────────

@pytest.mark.parametrize(("line", "kind"), [
    (b'"TOB1","1","CR1000X","1","os","p","1","Time_Series"', "time_series"),
    (b'"TOB1","1","CR1000X","1","os","p","1","TimeSeries"', "time_series"),
    (b'"TOB1","1","CR1000X","1","os","p","1","fast_timeseries_20Hz"', "time_series"),
    (b'"TOB1","1","CR1000X","1","os","p","1","Biomet"', "biomet"),
    (b'"TOB1","1","CR1000X","1","os","p","1","Biomet_TimeSeries"', "biomet"),
    (b'"TOA5","1","CR1000X","1","os","p","1","MetaData"', "metadata"),
    (b'"TOA5","1","CR1000X","1","os","p","1","Time_Series"', None),
    (b'"TOB1","1","CR1000X","1","os","p","1","CSFlux"', None),
    (b'"TOB3","1","GRANITE9","1","os","p","1","2026-07-18 00:00:00"', None),
    (b"not a header", None),
])
def test_a_member_is_known_by_its_table_name_as_the_app_knew_it(line, kind):
    assert dl_bundle.classify(line + b"\r\n") == kind


def test_the_time_series_is_found_by_its_header_not_its_name(tmp_path):
    epoch0 = 1785787200 // 1800 * 1800
    p = _bundle(tmp_path / "b.tar", {
        "fast.dat": _tob1_bytes("Time_Series", epoch0, 10),
        "70306.Time_Series_1.dat": _tob1_bytes("CSFlux", epoch0, 3)})
    assert dl_bundle.tables(p) == {"time_series": ["fast.dat"]}
    assert len(dl_bundle.read_table(p)[0]) == 10


# ── values ─────────────────────────────────────────────────────────────

def test_the_tables_are_read_as_the_extracted_files_are(tmp_path):
    p = _easyflux_bundle(tmp_path / "fluxcor_2026-08-03_21-00-09.732.tar",
                         1785787200 // 1800 * 1800)
    for kind, member in (("time_series", "70306.Time_Series_830.dat"),
                         ("biomet", "70306.Biomet_830.dat")):
        got, hdr = dl_bundle.read_table(p, kind)
        pd.testing.assert_frame_equal(got, _member_read_as_a_file(tmp_path, p, member))
        assert hdr.table_name == ("Time_Series" if kind == "time_series" else "Biomet")
    got, _ = dl_bundle.read_table(p)
    assert len(got) == 1800 and got["Ux"].iloc[0] == np.float32(1.001)


def test_the_time_range_is_the_time_series_first_and_last_record(tmp_path):
    epoch0 = 1785787200 // 1800 * 1800
    p = _easyflux_bundle(tmp_path / "b.tar", epoch0)
    t0, t1 = dl_bundle.time_range(p)
    df = _member_read_as_a_file(tmp_path, p, "70306.Time_Series_830.dat")
    t = tob1.naive_datetimes(df)
    assert (t0, t1) == (t.iloc[0], t.iloc[-1])
    assert t0 == pd.Timestamp(epoch0 + 1, unit="s")


# ── what is not a bundle ───────────────────────────────────────────────

def test_a_tar_without_one_time_series_is_refused_with_the_reason(tmp_path):
    epoch0 = 1785787200 // 1800 * 1800
    none = _bundle(tmp_path / "none.tar", {"70306.MetaData_1.dat": _METADATA})
    two = _bundle(tmp_path / "two.tar", {
        "a.dat": _tob1_bytes("Time_Series", epoch0, 5),
        "b.dat": _tob1_bytes("Time_Series", epoch0, 5)})
    assert not dl_bundle.is_dl_bundle(none) and placed_by_payload(none) is None
    with pytest.raises(dl_bundle.BundleError, match="no time series table"):
        dl_bundle.read_table(none)
    assert dl_bundle.is_dl_bundle(two)
    with pytest.raises(dl_bundle.BundleError, match="2 time series tables"):
        dl_bundle.read_table(two)
    with pytest.raises(dl_bundle.BundleError, match="is a TOA5 table, not a TOB1 or TOB3"):
        dl_bundle.read_table(none, "metadata")
    assert dl_bundle.read_metadata(none) == {"latitude": 41.766}
    not_tar = tmp_path / "x.tar"
    not_tar.write_text("not a tar")
    assert not dl_bundle.is_dl_bundle(not_tar)


# ── onboarding ─────────────────────────────────────────────────────────

def _onboard(root: Path, write, monkeypatch) -> Store:
    raw = root / "raw"
    raw.mkdir(parents=True)
    write(raw)
    md = root / "metadata.ini"
    md.write_text(
        "[Site]\nname = T\nlatitude = 41.766\nlongitude = -111.855\n"
        "elevation = 1356\nsampling_frequency = 1\nutc_offset = -07:00\n"
        "input_timestamp = local_standard\ninput_timestamp_reference = start\n\n"
        "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = custom\n"
        "path_length = 125\nhpath_length = 110\nresponse_time = 20\nheight = 2.0\n\n"
        "[profile.ts]\nseparator = comma\nheader_rows = 5\n"
        "columns = IGNORE, IGNORE, IGNORE, U@A, T_SONIC@A\nexpected_cols = 5\n\n"
        "[vid.U@A]\nsource_units = m/s\n\n[vid.T_SONIC@A]\nsource_units = degC\n\n"
        "[metadata.defaults]\nprofile_id = ts\n", encoding="utf-8")
    ini = root / "project.ini"
    (root / "out").mkdir()
    ini.write_text(
        "[project]\nid = BUNDLE\nversion = 0.0.1\nfile_name_template = unused\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(root / "store")


def test_bundles_onboard_into_the_store_their_extracted_tables_make(tmp_path, monkeypatch):
    epoch0 = 1785787200 // 1800 * 1800
    starts = (epoch0, epoch0 + 1800)

    def bundles(raw):
        for i, e0 in enumerate(starts):
            _easyflux_bundle(raw / f"fluxcor_{i}.tar", e0)

    def extracted(raw):
        for i, e0 in enumerate(starts):
            (raw / f"70306.Time_Series_{i}.dat").write_bytes(
                _tob1_bytes("Time_Series", e0, 1800))

    sb = _onboard(tmp_path / "bundles", bundles, monkeypatch)
    se = _onboard(tmp_path / "extracted", extracted, monkeypatch)
    eb = sorted(sb.manifest.file_index, key=lambda e: e.timestamp)
    ee = sorted(se.manifest.file_index, key=lambda e: e.timestamp)
    first = epoch0 + 7 * 3600                    # the logger keeps -07:00
    assert [e.timestamp for e in eb] == [e.timestamp for e in ee] == [first, first + 1800]
    assert [e.source_file for e in eb] == ["fluxcor_0.tar", "fluxcor_1.tar"]
    assert [e.chunk_rows for e in eb] == [e.chunk_rows for e in ee] == [[300] * 6] * 2
    pd.testing.assert_frame_equal(sb.read_slot(first, 3600), se.read_slot(first, 3600))
    assert len(sb.read_slot(first, 3600)) == 3600


# ── Campbell's TAR: three TOB3 tables ─────────────────────────────────

_STAMP = 0x3A2B


def _tob3_bytes(table: str, interval: str, step_s: float, first_naive: int,
                n: int, cols: tuple[str, ...], per_frame: int = 5,
                spare_frames: int = 3, value0: float = 1.0) -> bytes:
    """A TOB3 table, big-endian floats as the TAR's: ``n`` records stamped
    from ``first_naive`` (naive epoch seconds) every ``step_s``, ``per_frame``
    to a frame, then ``spare_frames`` never-written (zero) frames, as a
    pre-sized table has. Record i of column j is ``value0 + i + j``."""
    rec = 4 * len(cols)
    fs = 12 + per_frame * rec + 4
    lines = ['"TOB3","72779","CR1000X","72779","CR1000X.9","CPU:t.cr1x","1","2026-11-03 16:18:46"',
             f'"{table}","{interval}","{fs}","19798","{_STAMP}","Sec100Usec","0","0","1"',
             ",".join(f'"{c}"' for c in cols), ",".join('""' for _ in cols),
             ",".join('"Smp"' for _ in cols), ",".join('"IEEE4B"' for _ in cols)]
    body = bytearray()
    for f0 in range(0, n, per_frame):
        t = (first_naive - tob1.CS_EPOCH_UNIX) + f0 * step_s
        body += struct.pack("<III", int(t), round(t % 1 * 1e4), f0)
        for i in range(f0, f0 + per_frame):
            body += struct.pack(">" + "f" * len(cols),
                                *(value0 + i + j for j in range(len(cols))))
        body += struct.pack("<I", _STAMP << 16)
    body += bytes(fs * spare_frames)
    return ("\r\n".join(lines) + "\r\n").encode("ascii") + bytes(body)


def _campbell_tar(path: Path, start_naive: int, n: int = 1800) -> Path:
    """One half hour of Campbell's TAR at 1 Hz: the time series from
    ``start_naive`` + 1 s, the Biomet and Metadata records at its end."""
    end = start_naive + 1800
    return _bundle(path, {
        "TOB3_72779.Time_Series_x.dat": _tob3_bytes(
            "Time_Series", "1 SEC", 1.0, start_naive + 1, n, ("Ux", "Ts")),
        "TOB3_72779.Biomet_x.dat": _tob3_bytes(
            "Biomet", "30 MIN", 1800.0, end, 1, ("TA_1_1_1", "PA"), per_frame=1,
            value0=20.0),
        "TOB3_72779.Metadata_x.dat": _tob3_bytes(
            "Metadata", "30 MIN", 1800.0, end, 1, ("latitude", "height_canopy"),
            per_frame=1, value0=41.0)})


@pytest.mark.parametrize(("first", "second", "kind"), [
    (b'"TOB3","1","CR1000X","1","os","p","1","t"', b'"Time_Series","100 MSEC"', "time_series"),
    (b'"TOB3","1","CR1000X","1","os","p","1","t"', b'"Biomet","30 MIN"', "biomet"),
    (b'"TOB3","1","CR1000X","1","os","p","1","t"', b'"Metadata","30 MIN"', "metadata"),
    (b'"TOB3","1","CR1000X","1","os","p","1","t"', b'"Flux_CSFormat","30 MIN"', None),
])
def test_a_tob3_member_is_known_by_the_table_its_second_line_names(first, second, kind):
    assert dl_bundle.classify(first + b"\r\n", second + b"\r\n") == kind


def test_a_campbell_tar_reads_its_three_tob3_tables(tmp_path):
    start = 1785787200 // 1800 * 1800
    p = _campbell_tar(tmp_path / "72779.EasyFlux_Pro_2026_08_03_2000.tar", start)
    assert dl_bundle.is_dl_bundle(p) and placed_by_payload(p) == "dl-bundle"
    assert dl_bundle.member_format(p) == "TOB3"
    ts, hdr = dl_bundle.read_table(p)
    assert (len(ts), hdr.table_name, list(ts.columns)) == (
        1800, "Time_Series", ["SECONDS", "NANOSECONDS", "RECORD", "Ux", "Ts"])
    assert ts["Ux"].iloc[0] == np.float32(1.0)                 # big-endian read
    first, last = pd.Timestamp(start + 1, unit="s"), pd.Timestamp(start + 1800, unit="s")
    assert dl_bundle.time_range(p) == (first, last)
    assert dl_bundle.span(p) == (first, last, 1800)
    bm, bh = dl_bundle.read_table(p, "biomet")
    assert len(bm) == 1 and dl_bundle.record_interval(bh) == 1800.0
    assert dl_bundle.read_metadata(p) == {"latitude": 41.0, "height_canopy": 42.0}


def test_a_campbell_tar_s_one_biomet_record_is_the_half_hour_it_ends(tmp_path):
    from fluxit.biomet_tables import read_campbell_table
    start = 1785787200 // 1800 * 1800
    t = read_campbell_table(_campbell_tar(tmp_path / "a.tar", start))
    assert t is not None and list(t.values.columns) == ["TA", "PA"]
    assert t.values["TA"].tolist() == [20.0]
    end_naive = start + 1800
    assert (int(t.end[0]) - int(t.start[0]), int(t.end[0])) == (1800, end_naive)


def test_campbell_tars_onboard_into_the_store_their_tob3_files_make(tmp_path, monkeypatch):
    start = 1785787200 // 1800 * 1800
    starts = (start, start + 1800)

    def tars(raw):
        for i, s in enumerate(starts):
            _campbell_tar(raw / f"72779.EasyFlux_Pro_{i}.tar", s)

    def extracted(raw):
        for i, s in enumerate(starts):
            (raw / f"TOB3_72779.Time_Series_{i}.dat").write_bytes(_tob3_bytes(
                "Time_Series", "1 SEC", 1.0, s + 1, 1800, ("Ux", "Ts")))

    st = _onboard(tmp_path / "tars", tars, monkeypatch)
    se = _onboard(tmp_path / "extracted", extracted, monkeypatch)
    et = sorted(st.manifest.file_index, key=lambda e: e.timestamp)
    ee = sorted(se.manifest.file_index, key=lambda e: e.timestamp)
    first = start + 7 * 3600                    # the logger keeps -07:00
    assert [e.timestamp for e in et] == [e.timestamp for e in ee] == [first, first + 1800]
    assert [e.chunk_rows for e in et] == [e.chunk_rows for e in ee] == [[300] * 6] * 2
    pd.testing.assert_frame_equal(st.read_slot(first, 3600), se.read_slot(first, 3600))


def test_two_files_for_one_piece_say_which_one_the_store_keeps(tmp_path, monkeypatch, caplog):
    # a half hour retrieved twice under two names: one piece, one file kept
    start = 1785787200 // 1800 * 1800

    def twice(raw):
        _campbell_tar(raw / "72779.EasyFlux_Pro_a.tar", start)
        _campbell_tar(raw / "copy_72779.EasyFlux_Pro_a.tar", start)

    caplog.set_level("WARNING", logger="fluxit")
    st = _onboard(tmp_path / "twice", twice, monkeypatch)
    assert len(st.manifest.file_index) == 1
    assert "come from more than one raw file" in caplog.text
    assert "72779.EasyFlux_Pro_a.tar" in caplog.text


# ── the bench ──────────────────────────────────────────────────────────

_CSI_TAR = _BENCH / "csi-tar" / "data"


@pytest.mark.skipif(not _CSI_TAR.is_dir(), reason=f"the test bench is absent: {_CSI_TAR}")
@pytest.mark.parametrize(("scenario", "spans"), [
    # (archive stamp, records, first, last) of each archive, as the README says
    ("normal-operation", [("1618", 6731, "16:18:47", "16:30:00")]
     + [(s, 18000, None, None) for s in ("1630", "1700", "1730", "1800", "1900")]),
    ("power-failure", [(s, 18000, None, None) for s in ("1830", "1900", "1930")]
     + [("2103", 15859, "21:03:34.2", "21:30:00")]
     + [(s, 18000, None, None) for s in ("2130", "2200")]),
    ("card-swap", [(s, 18000, None, None) for s in ("0000", "0030")]
     + [("0127", 1283, "01:27:51.8", "01:30:00")]
     + [(s, 18000, None, None) for s in ("0130", "0200", "0230")]),
])
def test_each_csi_tar_scenario_is_read_archive_by_archive(scenario, spans):
    from fluxit.identify import identify
    r = identify([_CSI_TAR / scenario])
    files = sorted(r.files, key=lambda f: f.path)
    assert [f.kind for f in files] == ["dl-bundle"] * 6
    for f, (stamp, n, first, last) in zip(files, spans):
        assert f.path.endswith(f"_{stamp}.tar")
        # changes: the archives' Metadata tables, read by --from-tar (D44)
        assert {x.group: x.readable for x in f.roles} == {"raw": True, "biomet": True,
                                                          "changes": True}
        assert f.details["time_series_records"] == n
        meta = f.details["metadata_table"]
        assert len(meta) == 19 and {"sonic_azimuth", "latitude", "hemisphere_NS",
                                    "height_canopy", "separation_x_irga"} <= set(meta)
        day = f.start.strftime("%Y-%m-%d")
        if first is not None:
            assert (f.start, f.end) == (pd.Timestamp(f"{day} {first}"),
                                        pd.Timestamp(f"{day} {last}"))
        else:
            hh, mm = int(stamp[:2]), int(stamp[2:])
            t0 = pd.Timestamp(f"{day}") + pd.Timedelta(hours=hh, minutes=mm)
            assert (f.start, f.end) == (t0 + pd.Timedelta("100ms"), t0 + pd.Timedelta("30min"))
    assert [g for g in r.groups] and not r.conflicts

@pytest.mark.skipif(not _BUNDLE.is_file(), reason=f"the test bench is absent: {_BUNDLE}")
def test_the_bench_bundle_is_read_as_its_extracted_tables(tmp_path):
    assert placed_by_payload(_BUNDLE) == "dl-bundle"
    assert dl_bundle.tables(_BUNDLE) == {
        "time_series": ["70306.Time_Series_830.dat"],
        "biomet": ["70306.Biomet_830.dat"],
        "metadata": ["70306.MetaData_830.dat"]}
    ts, hdr = dl_bundle.read_table(_BUNDLE)
    assert (len(ts), hdr.table_name, len(ts.columns)) == (18000, "Time_Series", 16)
    assert dl_bundle.time_range(_BUNDLE) == (pd.Timestamp("2026-08-03 20:30:00.1"),
                                             pd.Timestamp("2026-08-03 21:00:00"))
    pd.testing.assert_frame_equal(
        ts, _member_read_as_a_file(tmp_path, _BUNDLE, "70306.Time_Series_830.dat"))
    bm, _ = dl_bundle.read_table(_BUNDLE, "biomet")
    pd.testing.assert_frame_equal(
        bm, _member_read_as_a_file(tmp_path, _BUNDLE, "70306.Biomet_830.dat"))
    assert len(bm) == 30
    # A test program with no sensors: every value of both tables is NaN.
    assert ts.iloc[:, 3:].isna().all().all() and bm.iloc[:, 3:].isna().all().all()

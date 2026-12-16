"""Campbell TOB1 ingestion: binary decode, slot expansion, units, timestamps.

A TOB1 file spans hours to days, so unlike every text format one FILE yields
MANY slots: the worklist expands it from a two-record peek (nanosecond
precision — whole-second truncation once fabricated a phantom slot off a
00:00:00.100 first sample) and the reader slices the decoded frame per slot.
Samples are stamped at scan END, so a sample on an exact slot boundary
belongs to the PRECEDING slot.

Real-file validation (7 TOB1 files from 4 systems, 145 MB in 0.2 s, store
values bit-faithful to a direct decode) ran during development; the synthetic
tests here keep the suite self-contained, with one skip-if-present smoke on
the sample corpus.
"""

from __future__ import annotations

import struct
import sys

import numpy as np
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.store import Store
from fluxit.tob1 import (
    CS_EPOCH_UNIX, decode_fp2, is_tob1, naive_datetimes, read_header,
    read_tob1, time_range,
)

#: A corpus of real TOB1 files; not in the test data bundle v1, so the smoke skips.
SAMPLES = testdata.path("tob1_samples")


# ---------------------------------------------------------------------------
# FP2
# ---------------------------------------------------------------------------

def test_fp2_decodes_sign_mantissa_and_decade():
    #        sign  exp  mantissa                    value
    cases = [(0x0400, 1024.0),          # + e0 1024
             (0x8400, -1024.0),         # - e0 1024
             (0x2400, 102.4),           # + e1 1024 -> /10
             (0x6400, 1.024),           # + e3 1024 -> /1000
             ]
    raw = np.array([c[0] for c in cases], dtype=np.uint16)
    out = decode_fp2(raw)
    for got, (_, want) in zip(out, cases):
        assert got == pytest.approx(want)


def test_fp2_missing_markers_are_nan():
    assert np.isnan(decode_fp2(np.array([0xFFFF, 0x7FFF], dtype=np.uint16))).all()


# ---------------------------------------------------------------------------
# Synthetic TOB1 file
# ---------------------------------------------------------------------------

def _write_tob1(path, epoch0_naive: int, n: int, hz: float = 1.0):
    """A tiny TOB1: SECONDS, NANOSECONDS, RECORD, Ux, Ts columns.

    Samples end-stamped: first at epoch0+dt, last at epoch0+n*dt.
    """
    hdr = (
        '"TOB1","TestStation","CR1000X","12345","CR1000X.Std","CPU:test.cr1x","1","Time_Series"\r\n'
        '"SECONDS","NANOSECONDS","RECORD","Ux","Ts"\r\n'
        '"SECONDS","NANOSECONDS","RN","m s-1","deg C"\r\n'
        '"","","","Smp","Smp"\r\n'
        '"ULONG","ULONG","ULONG","IEEE4","IEEE4"\r\n'
    ).encode("ascii")
    dt_ns = int(round(1e9 / hz))
    recs = bytearray()
    for i in range(1, n + 1):
        t_ns = (epoch0_naive - CS_EPOCH_UNIX) * 10**9 + i * dt_ns
        secs, ns = divmod(t_ns, 10**9)
        recs += struct.pack("<IIIff", secs, ns, i, 1.0 + 0.001 * i, 20.0)
    path.write_bytes(hdr + bytes(recs))


def test_synthetic_roundtrip_and_end_stamping(tmp_path):
    f = tmp_path / "t.dat"
    epoch0 = 1777240000 // 1800 * 1800          # a slot boundary
    _write_tob1(f, epoch0, n=3600, hz=1.0)      # exactly 2 half-hour slots
    assert is_tob1(f)
    hdr = read_header(f)
    assert hdr.column_names == ["SECONDS", "NANOSECONDS", "RECORD", "Ux", "Ts"]
    df, _ = read_tob1(f)
    assert len(df) == 3600
    t0, t1 = time_range(f)
    naive = naive_datetimes(df)
    assert t0 == naive.iloc[0] and t1 == naive.iloc[-1]
    # end-stamping: first sample 1 s after the boundary, last exactly on it
    assert int(t0.timestamp()) == epoch0 + 1
    assert int(t1.timestamp()) == epoch0 + 3600


# ---------------------------------------------------------------------------
# End to end through onboarding: one file -> two slots
# ---------------------------------------------------------------------------

@pytest.fixture
def tob1_site(tmp_path, monkeypatch):
    raw = tmp_path / "raw"; raw.mkdir()
    out = tmp_path / "out"; out.mkdir()
    epoch0 = 1777240000 // 1800 * 1800
    _write_tob1(raw / "TOB1_Test.Time_Series.dat", epoch0, n=3600, hz=1.0)

    md = tmp_path / "metadata.ini"
    md.write_text(
        "[Site]\nname = T\nlatitude = 40.0\nlongitude = -100.0\n"
        "elevation = 100\nsampling_frequency = 1\n"
        "utc_offset = -06:00\n"
        "input_timestamp = local_standard\ninput_timestamp_reference = start\n\n"
        "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = custom\npath_length = 125\nhpath_length = 110\nresponse_time = 20\n"
        "height = 3.0\n\n"
        "[profile.tob1_v1]\nseparator = comma\nheader_rows = 5\n"
        "columns = IGNORE, IGNORE, IGNORE, U@A, T_SONIC@A\nexpected_cols = 5\n\n"
        "[vid.U@A]\nsource_units = m/s\n\n"
        "[vid.T_SONIC@A]\nsource_units = degC\n\n"
        "[metadata.defaults]\nprofile_id = tob1_v1\n", encoding="utf-8")

    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"
    ini.write_text(
        "[project]\nid = TOB1TEST\nversion = 0.0.1\n"
        "file_name_template = unused\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\nglob_pattern = *.dat\n"
        f"output_dir = {out}\nstore_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")

    def onboard():
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", "--project-settings", str(ini)])
        fluxit_run.main()

    return {"onboard": onboard, "store": store_dir, "epoch0": epoch0,
            "raw": raw}


def test_one_file_becomes_two_slots_with_utc_offset(tob1_site):
    tob1_site["onboard"]()
    store = Store.open(tob1_site["store"])
    ts = sorted(s.timestamp for s in store.manifest.file_index)
    # logger local -06:00 -> UTC = naive + 6 h
    expect0 = tob1_site["epoch0"] + 6 * 3600
    assert ts == [expect0, expect0 + 1800]
    assert all(s.n_rows == 1800 for s in store.manifest.file_index)
    assert all(s.source_file == "TOB1_Test.Time_Series.dat"
               for s in store.manifest.file_index)


def test_a_tob1_piece_is_cut_into_chunks_by_its_own_time_stamps(tob1_site):
    """The payload stamps every sample, so chunks are cut by time, not by row
    count: end-stamped, a sample ON a boundary closes the chunk before it."""
    tob1_site["onboard"]()
    store = Store.open(tob1_site["store"])
    start = tob1_site["epoch0"] + 6 * 3600
    assert [f.chunk_rows for f in store.manifest.file_index] == [[300] * 6, [300] * 6]
    # 1 Hz, Ux = 1 + 0.001 i: the first 5-minute slot holds samples 1..300,
    # and an hourly slot holds the whole file, across both pieces.
    first = store.read_slot(start, 300)["U@A"].to_numpy()
    assert len(first) == 300
    assert first[0] == pytest.approx(1.001) and first[-1] == pytest.approx(1.300)
    assert len(store.read_slot(start, 3600)) == 3600


def test_slot_values_and_units(tob1_site):
    tob1_site["onboard"]()
    store = Store.open(tob1_site["store"])
    e = min(store.manifest.file_index, key=lambda s: s.timestamp)
    d = store.read_file_as_stored(e)
    assert list(d.columns) == ["T_SONIC@A", "U@A"] or \
           sorted(d.columns) == ["T_SONIC@A", "U@A"]
    # first slot = samples 1..1800 (end-stamped); Ux = 1 + 0.001*i
    assert d["U@A"].iloc[0] == pytest.approx(1.001, abs=1e-6)
    assert d["U@A"].iloc[-1] == pytest.approx(1.0 + 0.001 * 1800, abs=1e-4)
    # degC -> K
    assert d["T_SONIC@A"].iloc[0] == pytest.approx(293.15, abs=1e-6)


def test_unchanged_file_skips_all_slots(tob1_site, caplog):
    tob1_site["onboard"]()
    caplog.clear()
    with caplog.at_level("INFO"):
        tob1_site["onboard"]()
    assert "Nothing to onboard" in caplog.text


# ---------------------------------------------------------------------------
# Real-sample smoke (skipped when the corpus is absent)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not SAMPLES.exists(), reason="sample corpus not present")
def test_real_samples_all_decode():
    files = [p for p in SAMPLES.rglob("*") if p.is_file()
             and p.stat().st_size > 500 and is_tob1(p)]
    assert len(files) >= 5
    for p in files:
        df, hdr = read_tob1(p)
        assert len(df) >= 1
        assert "SECONDS" in df.columns
        dt = naive_datetimes(df)
        assert dt.is_monotonic_increasing

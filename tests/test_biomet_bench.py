"""Biomet from the test bench, onboarded with FluxIT alone.

The EasyFlux DL bundle of ``csi-tob1`` holds a Biomet table whose every
value is NaN (a test program with no sensors wired), so it is checked for
its names and stamps, and its values are checked on a scratch bundle: the
bench bundle's own members with the Biomet member's records replaced by a
week of real records from Logan's CSFlux table, under the Biomet table's own
header. The expected values are decoded here with ``struct``, apart from
``fluxit.tob1``. The bench is read in place and never written. Skipped
where it is absent.
"""
# The stamps are a logger's naive clock.
# ruff: noqa: DTZ001
from __future__ import annotations

import io
import struct
import sys
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store

_BENCH = testdata.bench()
_LOGAN = _BENCH / "csi-tob1" / "data" / "logan"
_BUNDLE = _LOGAN / "fluxcor_2026-08-03_21-00-09.732.tar"
_CSFLUX = _LOGAN / "TOB1_CSFlux_SN1195_07131434_07200000_2026_2026_194_1500.dat"

pytestmark = pytest.mark.skipif(not _BUNDLE.is_file() or not _CSFLUX.is_file(),
                                reason=f"the test bench is absent: {_LOGAN}")

CS_EPOCH = datetime(1990, 1, 1)
UTC_OFFSET_S = -7 * 3600                # the project below: UTC-7

_MD = """[Site]
latitude = 41.7
longitude = -111.8
elevation = 1400
measurement_height = 3.0
sampling_frequency = 10
utc_offset = -07:00
input_timestamp = local_standard
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.0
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

_STRUCT = {"ULONG": "I", "LONG": "i", "USHORT": "H", "SHORT": "h", "IEEE4": "f",
           "IEEE8": "d"}


def _csv(line: bytes) -> list[str]:
    return [t.strip().strip('"') for t in line.decode("ascii").strip().split(",")]


def _decode(raw: bytes) -> tuple[list[bytes], list[str], list[str], list[dict]]:
    """A TOB1's five header lines, its names and units, and its records
    decoded with struct: every field by its declared type."""
    lines, pos = [], 0
    for _ in range(5):
        end = raw.index(b"\n", pos) + 1
        lines.append(raw[pos:end])
        pos = end
    names, units, types = _csv(lines[1]), _csv(lines[2]), _csv(lines[4])
    fmt = "<" + "".join(_STRUCT.get(t, f"{t[6:-1]}s" if t.startswith("ASCII") else "?")
                        for t in types)
    size = struct.calcsize(fmt)
    recs = [dict(zip(names, struct.unpack_from(fmt, raw, pos + k * size)))
            for k in range((len(raw) - pos) // size)]
    return lines, names, units, recs


def _member(tar: Path, name_part: str) -> tuple[str, bytes]:
    with tarfile.open(tar) as tf:
        (info,) = [m for m in tf.getmembers() if name_part in m.name]
        return info.name, tf.extractfile(info).read()


def _scratch_bundle(folder: Path) -> tuple[Path, list[str], list[dict]]:
    """The bench bundle with its Biomet member's records replaced by
    CSFlux's for the Biomet table's columns, under the Biomet header."""
    bm_name, bm_raw = _member(_BUNDLE, "Biomet")
    bm_lines, bm_names, _units, _recs = _decode(bm_raw)
    _l, _n, _u, cs_recs = _decode(_CSFLUX.read_bytes())
    assert set(bm_names) <= set(_n), "the Biomet table's columns are all in CSFlux"
    types = _csv(bm_lines[4])
    fmt = "<" + "".join(_STRUCT[t] for t in types)
    body = b"".join(struct.pack(fmt, *(r[n] for n in bm_names)) for r in cs_recs)
    folder.mkdir(parents=True)
    out = folder / "fluxcor_scratch_logan.tar"
    with tarfile.open(_BUNDLE) as src, tarfile.open(out, "w") as dst:
        for info in src.getmembers():
            data = src.extractfile(info).read()
            if info.name == bm_name:
                data = b"".join(bm_lines) + body
            new = tarfile.TarInfo(info.name)
            new.size = len(data)
            dst.addfile(new, io.BytesIO(data))
    return out, bm_names, cs_recs


def _onboard(tmp: Path, biomet_lines: str, monkeypatch) -> Store:
    raw = tmp / "raw"
    raw.mkdir()
    (raw / "20260803_2030_test.csv").write_text("1.0,0.1,0.05,290.0\n" * 50, encoding="utf-8")
    md = tmp / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    (tmp / "out").mkdir()
    ini = tmp / "project.ini"
    ini.write_text(
        "[project]\nid = LOGAN\nversion = 0.0.1\nfile_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {tmp / 'out'}\nstore_dir = {tmp / 'store'}\n\n"
        f"[biomet]\n{biomet_lines}\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "biomet", "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(tmp / "store")


def _utc(seconds_since_cs_epoch: int) -> int:
    local = CS_EPOCH + timedelta(seconds=seconds_since_cs_epoch)
    return int((local - datetime(1970, 1, 1)).total_seconds()) - UTC_OFFSET_S


# ── The EasyFlux DL bundle's Biomet table ───────────────────────────────

def test_the_bench_bundle_s_biomet_table_onboards_names_and_stamps(tmp_path, monkeypatch):
    folder = tmp_path / "bundles"
    folder.mkdir()
    (folder / _BUNDLE.name).write_bytes(_BUNDLE.read_bytes())    # a copy: the bench stays
    store = _onboard(tmp_path, f"format = campbell\ndata_dir = {folder}\n", monkeypatch)
    got = store.read_biomet().sort_values(BIOMET_TS_START).reset_index(drop=True)
    *_header, recs = _decode(_member(_BUNDLE, "Biomet")[1])
    assert len(got) == len(recs) == 30
    # WD, WS, WS_MAX, PA as written; TA/RH_1_1_1 the bare primaries; the
    # other two sensors are distinct positions, kept beside them under their
    # own names, never merged into the primary (d4f0f02)
    assert set(got.columns) - {BIOMET_TS_START, BIOMET_TS_END, "source_file"} == \
        {"WD", "WS", "WS_MAX", "PA", "TA", "RH",
         "TA_1_1_2", "TA_1_1_3", "RH_1_1_2", "RH_1_1_3"}
    assert got[BIOMET_TS_END].tolist() == [_utc(r["SECONDS"]) for r in recs]
    assert (got[BIOMET_TS_END] - got[BIOMET_TS_START]).eq(60).all()
    assert got.drop(columns=[BIOMET_TS_START, BIOMET_TS_END, "source_file"]).isna().all().all()


def test_a_bundle_of_real_logan_records_onboards_every_value(tmp_path, monkeypatch):
    bundle, _names, recs = _scratch_bundle(tmp_path / "bundles")
    store = _onboard(tmp_path, f"format = campbell\ndata_dir = {bundle.parent}\n", monkeypatch)
    got = store.read_biomet().sort_values(BIOMET_TS_START).reset_index(drop=True)
    assert len(got) == len(recs) == 307
    assert got[BIOMET_TS_END].tolist() == [_utc(r["SECONDS"]) for r in recs]
    assert (got[BIOMET_TS_END] - got[BIOMET_TS_START]).eq(1800).all()   # CSFlux: 30 min

    def col(name):
        return np.array([r[name] for r in recs], dtype=np.float64)
    # the header's units, converted: deg C -> K, kPa -> Pa, the rest as written
    np.testing.assert_array_equal(got["TA"].to_numpy(), col("TA_1_1_1") + 273.15)
    np.testing.assert_array_equal(got["PA"].to_numpy(), col("PA") * 1000.0)
    for name, src in (("RH", "RH_1_1_1"), ("WS", "WS"), ("WD", "WD"), ("WS_MAX", "WS_MAX")):
        np.testing.assert_array_equal(got[name].to_numpy(), col(src))
    # the other sensors, each under its own name and converted like the primary
    for k in ("2", "3"):
        np.testing.assert_array_equal(got[f"TA_1_1_{k}"].to_numpy(), col(f"TA_1_1_{k}") + 273.15)
        np.testing.assert_array_equal(got[f"RH_1_1_{k}"].to_numpy(), col(f"RH_1_1_{k}"))
    assert not got[["TA", "RH", "PA", "WS", "WD"]].isna().any().any()
    units = store.manifest.biomet_units
    assert (units["TA"], units["PA"], units["RH"], units["WS"], units["WD"]) == \
        ("K", "Pa", "percent", "m/s", "deg")
    assert (units["TA_1_1_2"], units["RH_1_1_2"]) == ("K", "percent")

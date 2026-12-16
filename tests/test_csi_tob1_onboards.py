"""The bench set ``csi-tob1`` onboards into stores with FluxIT alone.

``fluxit.identify`` finds its raw sources -- the EA4 and San Joaquin TOB1s,
Logan's TOB1 days, Logan's TOB3 and the EasyFlux DL bundle -- and names
each readable. Each is onboarded into a store of its own, under a minimal
description written here from the table's own header (the set has no
station metadata), for its first hour; the store holds the decoded
samples, and Logan's TOB3 day makes the store its TOB1 conversion makes.
The bench is read in place and never written. Skipped where it is absent.
"""
from __future__ import annotations

import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit import dl_bundle, tob1, tob3
from fluxit import run as fluxit_run
from fluxit.identify import identify
from fluxit.store import Store

_BENCH = testdata.bench()
_SET = _BENCH / "csi-tob1" / "data"

pytestmark = pytest.mark.skipif(not _SET.is_dir(),
                                reason=f"the test bench is absent: {_SET}")

_SONIC = {"Ux": "U@A", "Uy": "V@A", "Uz": "W@A", "T_SONIC": "T_SONIC@A"}


def _frame_columns(path: Path) -> list[str]:
    """The decoded frame's columns, from the file's header only."""
    if path.suffix.lower() == ".tar":
        name = dl_bundle.tables(path)[dl_bundle.TIME_SERIES][0]
        with tarfile.open(path) as tf:
            fh = tf.extractfile(name)
            lines = [fh.readline() for _ in range(2)]
        return tob1._parse_csv_line(lines[1].decode("ascii").strip())
    if tob3.is_tob3(path):
        return tob3.read_header(path).frame_columns
    return tob1.read_header(path).column_names


def _decoded(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".tar":
        return dl_bundle.read_table(path)[0]
    if tob3.is_tob3(path):
        return tob3.read_tob3(path)[0]
    return tob1.read_tob1(path)[0]


def _onboard(root: Path, cand, monkeypatch) -> Store:
    """One candidate into a store, its first hour, under a description
    written from its header: the sonic's four columns, the rest IGNORE."""
    f0 = Path(cand.files[0])
    cols = _frame_columns(f0)
    hz = round(1.0 / cand_interval(cand))
    names = [_SONIC.get(c, "IGNORE") for c in cols]
    root.mkdir(parents=True)
    md = root / "metadata.ini"
    md.write_text(
        "[Site]\nname = bench\nlatitude = 41.766\nlongitude = -111.855\n"
        f"elevation = 1356\nsampling_frequency = {hz}\nutc_offset = -07:00\n"
        "input_timestamp = local_standard\ninput_timestamp_reference = start\n\n"
        "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = custom\n"
        "path_length = 125\nhpath_length = 110\nresponse_time = 20\nheight = 2.0\n\n"
        f"[profile.p]\nseparator = comma\nheader_rows = 5\ncolumns = {', '.join(names)}\n"
        f"expected_cols = {len(names)}\n\n"
        "[vid.U@A]\nsource_units = m/s\n\n[vid.V@A]\nsource_units = m/s\n\n"
        "[vid.W@A]\nsource_units = m/s\n\n[vid.T_SONIC@A]\nsource_units = degC\n\n"
        "[metadata.defaults]\nprofile_id = p\n", encoding="utf-8")
    start = pd.Timestamp(cand.first).floor("30min")
    end = start + pd.Timedelta(hours=1)
    sources = "\n    ".join(cand.ini["io.raw_data_dir"])
    ext = f0.suffix.lower()
    (root / "out").mkdir()
    ini = root / "project.ini"
    ini.write_text(
        f"[project]\nid = CSI\nversion = 0.0.1\nfile_name_template = any{ext}\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {sources}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\n\n"
        f"[onboarding]\nstart_date = {start:%Y-%m-%d %H:%M}\nend_date = {end:%Y-%m-%d %H:%M}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(root / "store")


def cand_interval(cand) -> float:
    return 0.05 if "20 Hz" in cand.what else 0.1


@pytest.fixture(scope="module")
def raw():
    r = identify([_SET])
    return {(c.kind, Path(c.files[0]).parent.name, len(c.files)): c
            for c in r.groups["raw"]}, r


def test_identify_names_every_raw_source_of_csi_tob1_readable(raw):
    cands, r = raw
    assert sorted(cands) == [("dl-bundle", "logan", 1), ("tob1", "ea4", 1),
                             ("tob1", "logan", 2), ("tob1", "san-joaquin", 2),
                             ("tob3", "logan", 1)]
    assert all(c.readable for c in cands.values())
    assert [c.group for c in r.conflicts] == ["raw"]       # Logan's TOB1 x TOB3


@pytest.mark.parametrize("key", [("tob1", "ea4", 1), ("tob1", "san-joaquin", 2),
                                 ("tob1", "logan", 2), ("tob3", "logan", 1),
                                 ("dl-bundle", "logan", 1)])
def test_each_raw_source_onboards_its_first_hour(raw, key, tmp_path, monkeypatch):
    cand = raw[0][key]
    store = _onboard(tmp_path / key[0], cand, monkeypatch)
    entries = sorted(store.manifest.file_index, key=lambda e: e.timestamp)
    per_piece = round(1800 / cand_interval(cand))
    expected = 1 if key[0] == "dl-bundle" else 2            # the bundle is half an hour
    assert len(entries) == expected
    assert all(e.n_rows == per_piece for e in entries)
    assert {e.source_file for e in entries} == {Path(cand.files[0]).name}
    # The store holds the decoded samples, in order.
    df = _decoded(Path(cand.files[0]))
    got = store.read_slot(entries[0].timestamp, 1800 * expected)["U@A"].to_numpy()
    want = df["Ux"].to_numpy(np.float64)[:len(got)]
    assert len(got) == per_piece * expected
    assert np.array_equal(got, want, equal_nan=True)


def test_logan_s_tob3_day_makes_the_store_its_tob1_conversion_makes(raw, tmp_path,
                                                                    monkeypatch):
    s3 = _onboard(tmp_path / "tob3", raw[0][("tob3", "logan", 1)], monkeypatch)
    s1 = _onboard(tmp_path / "tob1", raw[0][("tob1", "logan", 2)], monkeypatch)
    e3 = sorted(s3.manifest.file_index, key=lambda e: e.timestamp)
    e1 = sorted(s1.manifest.file_index, key=lambda e: e.timestamp)
    assert [(e.timestamp, e.n_rows, e.chunk_rows) for e in e3] == \
        [(e.timestamp, e.n_rows, e.chunk_rows) for e in e1]
    pd.testing.assert_frame_equal(s3.read_slot(e3[0].timestamp, 3600),
                                  s1.read_slot(e1[0].timestamp, 3600))

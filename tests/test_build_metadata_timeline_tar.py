"""The TAR mode of the metadata timeline builder (fluxit-273, DESIGN.md
D44): the Metadata records of Campbell TAR archives, and loose configuration
tables, become a base INI completed from the first record plus a changes CSV
of every later difference, over an authored base that describes the
instruments."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata
from test_campbell_station import EAGLE_COLUMNS, EAGLE_UNITS, EAGLE_VALUES

from fluxit import build_metadata_timeline as bmt
from fluxit import campbell_station
from fluxit.metadata import load_metadata_changes

BASE = """; the instruments, as Import's Instruments step writes them
[Site]
site_id = demo
utc_offset = -07:00

[instrument.A]
type = anemometer
model = generic_sonic

[instrument.B]
type = gas_analyzer
model = generic_open_path
"""

HANDLES = {"sonic": "A", "co2_h2o_analyser": "B"}


def _table(path: Path, when: str, **changes) -> Path:
    """A loose TOA5 station configuration: Farm Eagle's record, its time
    ``when``, the columns ``changes`` names set to other values."""
    values = [changes.get(c, v) for c, v in zip(EAGLE_COLUMNS, EAGLE_VALUES, strict=True)]
    q = lambda xs: ",".join(f'"{x}"' for x in xs)
    lines = ['"TOA5","1218","GRANITE9","1218","GRANITE9.4.0.0","CPU:p.CRB","","stn_confg_array"',
             q(("TIMESTAMP", "RECORD") + EAGLE_COLUMNS), q(("TS", "RN") + EAGLE_UNITS),
             q(("", "") + ("Smp",) * len(EAGLE_COLUMNS)),
             f'"{when}",0,' + ",".join(str(v) for v in values)]
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))
    return path


def _base(tmp_path: Path, text: str = BASE) -> Path:
    p = tmp_path / "base.ini"
    p.write_text(text, encoding="utf-8")
    return p


# ── the pieces ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("ns, ew, refused", [
    (1, -1, False), (-1, 1, False), (1, 7, False), (0, 0, True),
    (1.04223609, 1.04223609, True), (None, None, True)])
def test_a_record_is_refused_whole_only_when_neither_hemisphere_code_is_a_sign(ns, ew, refused):
    values = {"latitude": 41.7, "longitude": 111.8}
    if ns is not None:
        values.update(hemisphere_NS=ns, hemisphere_EW=ew)
    why = bmt.tar_record_refusal(values)
    assert (why is not None) == refused
    if refused:
        assert "neither +1 nor -1" in why and "none of its figures is taken" in why


def test_a_four_byte_float_is_written_as_the_shortest_text_that_reads_back():
    assert bmt.tar_ini_value(float(np.float32(1356.3))) == "1356.3"
    assert bmt.tar_ini_value(float(np.float32(0.1))) == "0.1"
    assert bmt.tar_ini_value(0.71) == "0.71"                # a float64, not a float32
    assert bmt.tar_ini_value(-106.102136) == "-106.102136"
    assert bmt.tar_ini_value(-0.0) == "0"
    assert bmt.tar_ini_value("geographic") == "geographic"


def test_keys_are_added_under_their_sections_and_the_text_is_kept():
    text = "; a comment\n[Site]\nsite_id = x  ; inline\n\n[instrument.A]\nmodel = m\n"
    out = bmt._add_keys(text, {"Site.latitude": "41.7", "instrument.A.height": "2.5",
                               "instrument.C.height": "1"})
    assert out.startswith("; a comment\n[Site]\nlatitude = 41.7\nsite_id = x  ; inline\n")
    assert "[instrument.A]\nheight = 2.5\nmodel = m\n" in out
    assert out.endswith("\n[instrument.C]\nheight = 1\n")


def _rec(t: str, src: str, **keys) -> bmt.TarRecord:
    return bmt.TarRecord(src, pd.Timestamp(t), None, {k: str(v) for k, v in keys.items()})


def test_states_follow_the_record_time_and_identical_neighbours_collapse():
    recs = [_rec("2026-11-03 18:00", "c", h=2), _rec("2026-11-03 16:30", "a", h=1),
            _rec("2026-11-03 17:00", "b", h=1), _rec("2026-11-03 19:00", "d", h=1)]
    states = bmt.tar_states(recs)
    assert [s.source for s in states] == ["a", "c", "d"]
    assert bmt.count_tar_changes(recs) == 2


# ── the mode ───────────────────────────────────────────────────────────

def test_the_first_record_fills_the_base_and_a_later_one_is_a_change(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _table(src / "a_TOA5.dat", "2026-11-03 16:30:00")
    _table(src / "b_TOA5.dat", "2026-11-03 17:30:00", height_canopy=0.3,
           height_measurement=2.8)
    _table(src / "c_TOA5.dat", "2026-11-03 18:00:00", height_canopy=0.3,
           height_measurement=2.8)
    r = bmt.timeline_from_tar(src, base=_base(tmp_path), handles=HANDLES)
    assert (r.n_archives, r.n_loose, r.listed) == (0, 3, [])
    flat = bmt._flat_from_ini_text(r.base_text)
    assert flat["Site.latitude"] == "41.76499" and flat["Site.longitude"] == "-111.87"
    assert flat["Site.canopy_height"] == "0.1" and flat["instrument.A.height"] == "2.5"
    assert flat["instrument.A.north_offset"] == "180"
    assert flat["instrument.A.angle_frame"] == "geographic"
    assert flat["instrument.A.model"] == "generic_sonic"    # the authored base stays
    assert r.base_text.startswith("; the instruments")
    # one change, the two figures that moved, at 17:30 local standard = 00:30 UTC
    assert r.changes_rows == [{"timestamp_utc": "2026-11-04 00:30:00",
                               "Site.canopy_height": "0.3", "instrument.A.height": "2.8"}]
    assert r.n_states == 2
    out = tmp_path / "changes.csv"
    out.write_text(r.changes_csv_text(), encoding="utf-8")
    (ts, delta), = load_metadata_changes(out.name, tmp_path)
    assert ts == int(pd.Timestamp("2026-11-04 00:30", tz="UTC").timestamp())
    assert delta == {"Site.canopy_height": 0.3, "instrument.A.height": 2.8}


def test_a_figure_the_base_gives_is_kept_and_said(tmp_path):
    base = _base(tmp_path, BASE.replace("utc_offset = -07:00",
                                        "utc_offset = -07:00\ncanopy_height = 0.5"))
    _table(tmp_path / "a_TOA5.dat", "2026-11-03 16:30:00")
    r = bmt.timeline_from_tar(tmp_path / "a_TOA5.dat", base=base, handles=HANDLES)
    assert bmt._flat_from_ini_text(r.base_text)["Site.canopy_height"] == "0.5"
    assert r.kept == [{"key": "Site.canopy_height", "base": "0.5", "record": "0.1"}]
    assert "Site.canopy_height" not in r.filled
    assert any("the base's value is kept" in n for n in r.notes)


def test_a_role_without_a_handle_is_left_out_and_said(tmp_path):
    _table(tmp_path / "a_TOA5.dat", "2026-11-03 16:30:00")
    r = bmt.timeline_from_tar(tmp_path / "a_TOA5.dat", base=_base(tmp_path), handles=None)
    assert not any(k.startswith("instrument.") for k in r.filled)
    assert "Site.latitude" in r.filled
    assert any("no handle was given" in n for n in r.notes)


def test_a_handle_the_base_does_not_describe_is_an_error(tmp_path):
    _table(tmp_path / "a_TOA5.dat", "2026-11-03 16:30:00")
    with pytest.raises(ValueError, match=r"no instrument 'C'"):
        bmt.timeline_from_tar(tmp_path / "a_TOA5.dat", base=_base(tmp_path),
                              handles={"sonic": "C"})
    with pytest.raises(ValueError, match="not a role"):
        bmt.timeline_from_tar(tmp_path / "a_TOA5.dat", base=_base(tmp_path),
                              handles=["anemometer=A"])


def test_an_archive_without_a_metadata_table_and_a_refused_record_are_listed(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    with tarfile.open(src / "x.tar", "w") as tf:
        data = b"not a table\n"
        info = tarfile.TarInfo("72779.Other_1.dat")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    _table(src / "signal_TOA5.dat", "2026-11-03 16:30:00", hemisphere_NS=0,
           hemisphere_EW=0)
    _table(src / "good_TOA5.dat", "2026-11-03 17:00:00")
    r = bmt.timeline_from_tar(src, base=_base(tmp_path), handles=HANDLES)
    reasons = {Path(i["path"]).name: i["reason"] for i in r.listed}
    assert set(reasons) == {"x.tar", "signal_TOA5.dat"}
    assert "neither +1 nor -1" in reasons["signal_TOA5.dat"]
    assert r.changes_rows == [] and "Site.latitude" in r.filled


def test_the_command_line_writes_the_base_the_changes_and_the_report(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    _table(src / "a_TOA5.dat", "2026-11-03 16:30:00")
    _table(src / "b_TOA5.dat", "2026-11-03 17:30:00", height_canopy=0.3)
    out = tmp_path / "out"
    rc = bmt.main(["--from-tar", str(src), "--authored-base", str(_base(tmp_path)),
                   "--handle", "sonic=A", "--handle", "co2_h2o_analyser=B",
                   "--out-dir", str(out), "--id", "demo"])
    assert rc == 0
    assert (out / "metadata_demo.ini").is_file()
    assert (out / "metadata_changes_demo.csv").read_text().splitlines() == [
        "timestamp_utc,Site.canopy_height", "2026-11-04 00:30:00,0.3"]
    report = json.loads((out / "metadata_report_demo.json").read_text())
    assert report["changes"] == 1 and report["states"] == 2 and report["listed"] == []
    assert report["changes_file"].endswith("metadata_changes_demo.csv")
    assert "Metadata validation" in capsys.readouterr().out


def test_the_command_line_needs_the_authored_base(tmp_path):
    with pytest.raises(SystemExit):
        bmt.main(["--from-tar", str(tmp_path), "--out-dir", str(tmp_path / "o")])


# ── the bench ──────────────────────────────────────────────────────────

_BENCH = testdata.bench()
_CSI_TAR = _BENCH / "csi-tar" / "data" / "normal-operation"
_DEMO = _BENCH / "csi-tar-demo" / "data"


@pytest.mark.skipif(not _CSI_TAR.is_dir(), reason=f"the test bench is absent: {_CSI_TAR}")
def test_csi_tar_s_test_signal_is_refused_and_changes_nothing(tmp_path):
    base = _base(tmp_path)
    r = bmt.timeline_from_tar(_CSI_TAR, base=base, handles=HANDLES)
    assert r.n_archives == 6 and len(r.listed) == 6
    assert all("neither +1 nor -1" in i["reason"] for i in r.listed)
    assert r.changes_rows == [] and r.filled == [] and r.n_states == 1
    assert r.base_text == base.read_text(encoding="utf-8")


@pytest.mark.skipif(not _DEMO.is_dir(), reason=f"the test bench is absent: {_DEMO}")
def test_csi_tar_demo_gives_farm_eagle_s_site_and_no_change(tmp_path):
    r = bmt.timeline_from_tar(_DEMO, base=_base(tmp_path), handles=HANDLES)
    assert r.n_archives == 6 and r.listed == [] and r.changes_rows == []
    flat = bmt._flat_from_ini_text(r.base_text)
    # the table stores them as 4-byte floats: 41.76499 reads back 41.7649918
    assert float(flat["Site.latitude"]) == pytest.approx(41.76499, abs=1e-5)
    assert float(flat["Site.longitude"]) == pytest.approx(-111.87, abs=1e-5)
    assert (flat["Site.elevation"], flat["Site.canopy_height"]) == ("1356.3", "0.1")
    assert (flat["instrument.A.height"], flat["instrument.A.north_offset"]) == ("2.5", "180")
    assert r.state_files == [("base", str(_DEMO / "72779.EasyFlux_Pro_2026_11_03_1618.tar"))]


@pytest.mark.skipif(not _DEMO.is_dir(), reason=f"the test bench is absent: {_DEMO}")
def test_a_later_archive_s_grown_canopy_and_raised_sonic_are_its_changes(tmp_path,
                                                                        monkeypatch):
    """csi-tar-demo with the archives from 17:30 on reading a canopy of 0.3 m
    and a sonic at 2.8 m (the scratch evidence of fluxit-273 writes them into
    the archives' Metadata tables with bench's tar-metadata builder)."""
    read = campbell_station.read

    def grown(path):
        rec = read(path)
        if Path(path).stem.rsplit("_", 1)[1] >= "1730":
            rec.values = dict(rec.values, height_canopy=0.3, height_measurement=2.8)
        return rec

    monkeypatch.setattr(campbell_station, "read", grown)
    r = bmt.timeline_from_tar(_DEMO, base=_base(tmp_path), handles=HANDLES)
    # 17:30 local standard (the archive's first record) = 00:30 UTC
    assert r.changes_rows == [{"timestamp_utc": "2026-11-04 00:30:00",
                               "Site.canopy_height": "0.3", "instrument.A.height": "2.8"}]
    assert r.state_files[1] == ("2026-11-04 00:30:00",
                                str(_DEMO / "72779.EasyFlux_Pro_2026_11_03_1730.tar"))

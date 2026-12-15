"""identify's ``changes`` candidate for Campbell TAR archives with a station
configuration (fluxit-273, DESIGN.md D44): the site and positions their
Metadata tables record, the changes counted as
``build_metadata_timeline --from-tar`` counts them, a loose configuration
table in their folder joining it."""
from __future__ import annotations

import shutil
import tarfile
from pathlib import Path

import pandas as pd
import pytest
import testdata
from test_build_metadata_timeline_tar import BASE, HANDLES, _table
from test_dl_bundle import _bundle, _tob3_bytes

from fluxit import build_metadata_timeline as bmt
from fluxit import campbell_station
from fluxit.identify import identify


def _naive(t: str) -> int:
    return int(pd.Timestamp(t).timestamp())


def _tar(folder: Path, start: str, when: str, **changes) -> Path:
    """A Campbell TAR: a TOB3 Time_Series of 10 Hz records from ``start``,
    and a Metadata table holding Farm Eagle's record at ``when``."""
    cfg = _table(folder / "cfg.tmp", when, **changes)
    stamp = pd.Timestamp(start).strftime("%Y_%m_%d_%H%M")
    p = _bundle(folder / f"72779.EasyFlux_Pro_{stamp}.tar", {
        f"TOB3_72779.Time_Series_{stamp}.dat": _tob3_bytes(
            "Time_Series", "100 MSEC", 0.1, _naive(start), 20, ("Ux", "Ts")),
        f"TOB3_72779.Metadata_{stamp}.dat": cfg.read_bytes()})
    cfg.unlink()
    return p


def _changes(r):
    (c,) = r.groups["changes"]
    return c


def test_tar_archives_with_a_configuration_offer_their_changes(tmp_path):
    _tar(tmp_path, "2026-11-03 16:18", "2026-11-03 16:30:00")
    _tar(tmp_path, "2026-11-03 16:30", "2026-11-03 17:00:00")
    _tar(tmp_path, "2026-11-03 17:30", "2026-11-03 18:00:00", height_canopy=0.3)
    c = _changes(identify(tmp_path))
    assert c.kind == "dl-bundle" and c.readable and len(c.files) == 3
    assert c.what == "the site and positions the Metadata tables of 3 archives record: 1 change"
    assert c.command[:4] == ["python", "-m", "fluxit.build_metadata_timeline", "--from-tar"]
    assert c.command[4] == str(tmp_path)
    assert "--authored-base" in c.command and "sonic=<handle>" in c.command
    assert c.notes[0].startswith("needs the instruments described in Import")


def test_the_mode_dates_the_change_at_the_archive_s_first_record(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _tar(src, "2026-11-03 16:18", "2026-11-03 16:30:00")
    _tar(src, "2026-11-03 17:30", "2026-11-03 18:00:00", height_canopy=0.3)
    base = tmp_path / "base.ini"
    base.write_text(BASE, encoding="utf-8")
    r = bmt.timeline_from_tar(src, base=base, handles=HANDLES)
    # the archive's data start, 17:30:00.1 to the minute, not its record's 18:00
    assert r.changes_rows == [{"timestamp_utc": "2026-11-04 00:30:00",
                               "Site.canopy_height": "0.3"}]


def test_a_refused_record_is_counted_out_and_said(tmp_path):
    _tar(tmp_path, "2026-11-03 16:18", "2026-11-03 16:30:00", hemisphere_NS=0,
         hemisphere_EW=0)
    _tar(tmp_path, "2026-11-03 16:30", "2026-11-03 17:00:00")
    c = _changes(identify(tmp_path))
    assert c.what.endswith("of 2 archives record: 0 changes")
    assert any(n.startswith("1 of the 2 records is refused whole") for n in c.notes)


def test_a_loose_configuration_beside_them_joins_and_stays_ignored(tmp_path):
    _tar(tmp_path, "2026-11-03 16:18", "2026-11-03 16:30:00")
    _table(tmp_path / "Metadata.dat", "2026-11-03 17:00:00", height_measurement=2.8)
    r = identify(tmp_path)
    c = _changes(r)
    assert c.what == ("the site and positions the Metadata tables of 1 archive and "
                      "1 loose table record: 1 change")
    assert str(tmp_path / "Metadata.dat") in c.files
    assert [f.name for f in r.ignored] == ["Metadata.dat"]
    assert any("Metadata.dat" in n for n in c.notes)


def test_a_folder_without_tar_archives_has_no_such_candidate(tmp_path):
    _table(tmp_path / "Metadata.dat", "2026-11-03 17:00:00")
    assert identify(tmp_path).groups["changes"] == []


# ── the bench ──────────────────────────────────────────────────────────

_BENCH = testdata.bench()
_CSI_TAR = _BENCH / "csi-tar" / "data" / "normal-operation"
_DEMO = _BENCH / "csi-tar-demo" / "data"


@pytest.mark.skipif(not _CSI_TAR.is_dir(), reason=f"the test bench is absent: {_CSI_TAR}")
def test_csi_tar_offers_no_change_and_says_its_records_are_refused():
    r = identify(_CSI_TAR)
    c = _changes(r)
    assert c.what == "the site and positions the Metadata tables of 6 archives record: 0 changes"
    assert any(n.startswith("6 of the 6 records are refused whole") for n in c.notes)
    # the station configuration a UI's pre-fill reads is as before
    assert len(r.station_configuration) == 6
    assert r.groups["base_metadata"] == [] and r.conflicts == []


@pytest.mark.skipif(not _DEMO.is_dir(), reason=f"the test bench is absent: {_DEMO}")
def test_csi_tar_demo_offers_farm_eagle_s_site_and_no_change():
    c = _changes(identify(_DEMO))
    assert c.what == "the site and positions the Metadata tables of 6 archives record: 0 changes"
    assert not any("refused" in n for n in c.notes)


@pytest.mark.skipif(not _DEMO.is_dir(), reason=f"the test bench is absent: {_DEMO}")
def test_csi_tar_demo_with_a_loose_metadata_table_and_a_grown_canopy(tmp_path, monkeypatch):
    for p in sorted(_DEMO.glob("*.tar")):
        shutil.copyfile(p, tmp_path / p.name)
    with tarfile.open(_DEMO / "72779.EasyFlux_Pro_2026_11_03_1900.tar") as tf:
        m = next(m for m in tf.getmembers() if "metadata" in m.name.lower())
        (tmp_path / "Metadata.dat").write_bytes(tf.extractfile(m).read())
    read = campbell_station.read

    def grown(path):
        rec = read(path)
        if Path(path).name == "Metadata.dat" or Path(path).stem.rsplit("_", 1)[1] >= "1730":
            rec.values = dict(rec.values, height_canopy=0.3, height_measurement=2.8)
        return rec

    monkeypatch.setattr(campbell_station, "read", grown)
    c = _changes(identify(tmp_path))
    assert c.what == ("the site and positions the Metadata tables of 6 archives and "
                      "1 loose table record: 1 change")

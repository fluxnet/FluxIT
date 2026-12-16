"""identify, grouped: the result as the onboarding INI takes it.

Raw sources, base metadata, changes, overrides and biomet, each a list of
candidates; conflicts (two candidates for one slot) and the empty case
(nothing FluxIT can read) named as such; the JSON a UI reads and the
table the CLI prints. Small synthetic folders; the bench is in
``test_identify_bench.py``.
"""
# The times are files' own clocks, which carry no zone.
# ruff: noqa: DTZ001
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import testdata
from test_identify import (  # the builders, shared
    _EP_METADATA,
    _ghg_halfhour,
    _numeric_rows,
    _tob1,
    _tob3,
)

from fluxit import identify as ident
from fluxit.identify import identify, render_table

_TOB3_BOOL = testdata.path("fixtures", "tob3", "type_BOOL.dat")

_FLUXIT_INI = ("[Site]\nname = s\nlatitude = 50\n\n[instrument.A]\n"
               "type = anemometer\n\n[profile.p1]\ncolumns = U@A\n")


def _cands(r, group):
    return r.groups[group]


def _one(r, group):
    cands = r.groups[group]
    assert len(cands) == 1, [c.what for c in cands]
    return cands[0]


def test_a_folder_of_ghg_archives_is_raw_sources_with_embedded_metadata(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for stamp in ("2024-10-09T000000", "2024-10-09T003000", "2024-10-09T010000"):
        _ghg_halfhour(data, stamp)
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "2024-10-09T000000_AIU-1464.metadata").write_bytes(
        _EP_METADATA.encode())
    r = identify([tmp_path])
    raw = _one(r, "raw")
    assert raw.kind == "ghg" and raw.readable and len(raw.files) == 3
    assert raw.ini["io.raw_data_dir"] == [str(data)]
    assert (raw.first, raw.last) == (datetime(2024, 10, 9, 0, 0),
                                     datetime(2024, 10, 9, 1, 30))
    base = _one(r, "base_metadata")
    assert base.kind == "ghg" and base.readable
    assert base.copies == [str(meta / "2024-10-09T000000_AIU-1464.metadata")]
    assert base.command[:4] == ["python", "-m", "fluxit.build_metadata_timeline",
                                "--from-ghg"]
    bio = _one(r, "biomet")
    assert bio.ini == {"biomet.format": "ghg", "biomet.data_dir": [str(data)]}
    assert r.conflicts == [] and not r.empty
    assert r.groups["changes"] == [] and r.groups["overrides"] == []


def test_two_descriptions_of_one_station_are_a_base_metadata_conflict(tmp_path):
    (tmp_path / "site.metadata").write_text(_EP_METADATA)
    (tmp_path / "fluxit_metadata_site.ini").write_text(_FLUXIT_INI)
    r = identify([tmp_path])
    kinds = sorted(c.kind for c in _cands(r, "base_metadata"))
    assert kinds == ["eddypro-metadata", "fluxit-metadata"]
    (conflict,) = r.conflicts
    assert conflict.group == "base_metadata"
    assert sorted(conflict.candidates) == ["base-1", "base-2"]
    ini = next(c for c in _cands(r, "base_metadata") if c.kind == "fluxit-metadata")
    assert ini.ini == {"metadata.base_file":
                       str(tmp_path / "fluxit_metadata_site.ini")}


def test_one_description_in_two_folders_is_one_candidate(tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "metadata.ini").write_text(_FLUXIT_INI)
    r = identify([tmp_path])
    base = _one(r, "base_metadata")
    assert len(base.files) == 2 and r.conflicts == []


def test_a_biomet_metadata_completes_the_base_and_competes_with_nothing(tmp_path):
    (tmp_path / "site.metadata").write_text(_EP_METADATA)
    (tmp_path / "site-biomet.metadata").write_text(
        ";GHG_BIOMET_METADATA\n[BiometFileDescription]\nx=1\n")
    r = identify([tmp_path])
    assert len(_cands(r, "base_metadata")) == 2
    assert [c.supplement for c in _cands(r, "base_metadata")] == [False, True]
    assert r.conflicts == []


def test_two_change_logs_are_a_conflict(tmp_path):
    for name, h in (("metadata_changes_a.csv", 0.3), ("metadata_changes_b.csv", 0.4)):
        (tmp_path / name).write_text(
            f"timestamp_utc,Site.canopy_height\n2024-01-01T00:00:00,{h}\n")
    (tmp_path / "metadata_overrides_a.csv").write_text(
        "timestamp_utc,Site.canopy_height\n2024-01-01T00:00:00,0.2\n")
    r = identify([tmp_path])
    assert len(_cands(r, "changes")) == 2
    over = _one(r, "overrides")
    assert over.ini == {"metadata.overrides.path":
                        str(tmp_path / "metadata_overrides_a.csv"),
                        "metadata.overrides.format": "wide"}
    assert [c.group for c in r.conflicts] == ["changes"]


def test_tob1_and_tob3_of_the_same_day_are_a_raw_conflict(tmp_path):
    t0 = datetime(2026, 7, 18, 0, 0, 0, 50000)
    _tob1(tmp_path / "TOB1_TimeSeries_0718.dat", t0, 400, 0.05,
          table="TimeSeries")
    _tob3(tmp_path / "TimeSeries_0718.dat", t0, 300, 300)
    r = identify([tmp_path])
    raw = _cands(r, "raw")
    assert sorted(c.kind for c in raw) == ["tob1", "tob3"]
    assert [c.readable for c in raw] == [True, True]    # both read (fluxit-032)
    (conflict,) = r.conflicts
    assert conflict.group == "raw" and conflict.candidates == ["raw-1", "raw-2"]
    assert "cover the same time" in conflict.what
    assert sorted(Path(p).name for p in conflict.examples[0]) == \
        ["TOB1_TimeSeries_0718.dat", "TimeSeries_0718.dat"]


def test_one_file_name_in_two_places_is_a_raw_conflict(tmp_path):
    for sub in ("card1", "card2"):
        (tmp_path / sub).mkdir()
        _ghg_halfhour(tmp_path / sub)
    r = identify([tmp_path])
    raw = _one(r, "raw")
    assert len(raw.files) == 2
    what = [c.what for c in r.conflicts if c.group == "raw"]
    assert any("held in more than one place" in w for w in what)
    assert any("same time" in w for w in what)


def test_per_slot_text_gets_its_template_and_its_folder(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for hhmm in ("0000", "0030", "0100"):
        (data / f"BE-Dor_EC_20240901{hhmm}_v01.csv").write_text(
            "U,V,W,T_SONIC\n" + _numeric_rows(1200, 4))
    r = identify([tmp_path])
    raw = _one(r, "raw")
    assert raw.kind == "text-slot" and raw.readable
    assert raw.ini == {"io.raw_data_dir": [str(data)],
                       "project.file_name_template":
                       "BE-Dor_EC_yyyymmddHHMM_v01.csv"}
    # no time column: each file lasts the step between the names
    assert (raw.first, raw.last) == (datetime(2024, 9, 1, 0, 0),
                                     datetime(2024, 9, 1, 1, 30))


def test_a_source_folder_holding_other_files_of_the_kind_lists_files(tmp_path):
    for hhmm in ("0000", "0030"):
        (tmp_path / f"BE-Dor_EC_20240901{hhmm}_v01.csv").write_text(
            "U,V,W,T_SONIC\n" + _numeric_rows(1200, 4))
    (tmp_path / "notes.csv").write_text("a,b\nx,y\n")      # also a .csv
    r = identify([tmp_path])
    raw = _one(r, "raw")
    assert raw.ini["io.raw_data_dir"] == sorted(raw.files)


def test_a_folder_of_unrelated_files_is_empty(tmp_path):
    (tmp_path / "README.md").write_text("# Notes\n\nNothing to see, here.\n")
    (tmp_path / "site.json").write_text('{"a": 1}')
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (tmp_path / "list.csv").write_text("name,colour\napple,red\npear,green\n")
    r = identify([tmp_path])
    assert r.empty
    assert all(not c for c in r.groups.values())
    assert r.notes[0].startswith("nothing importable")
    assert len(r.ignored) == 4


@testdata.needs(_TOB3_BOOL)
def test_kinds_without_a_reader_alone_are_empty_and_say_so(tmp_path):
    # A TOB3 has a reader since fluxit-032; one it refuses stands in.
    shutil.copyfile(_TOB3_BOOL, tmp_path / "TimeSeries.dat")
    r = identify([tmp_path])
    assert r.empty and len(r.groups["raw"]) == 1
    assert "cannot read" in r.notes[0] and "BOOL" in r.notes[0]


def test_metadata_without_raw_data_is_not_empty_but_says_raw_is_missing(tmp_path):
    (tmp_path / "site.metadata").write_text(_EP_METADATA)
    r = identify([tmp_path])
    assert not r.empty
    assert r.notes[0].startswith("no raw data")


def test_nothing_found_is_empty(tmp_path):
    r = identify([tmp_path])
    assert r.empty and r.notes == ["nothing importable: no files found"]


def test_the_json_has_the_groups_the_conflicts_and_every_file(tmp_path):
    _ghg_halfhour(tmp_path)
    (tmp_path / "site.metadata").write_text(_EP_METADATA)
    (tmp_path / "README.md").write_text("# x\n\nprose here, and there.\n")
    r = identify(tmp_path)
    doc = json.loads(r.to_json())
    assert doc["fluxit_identify"] == ident.SCHEMA_VERSION
    assert set(doc["groups"]) == set(ident.GROUPS)
    assert doc["empty"] is False
    assert [c["kind"] for c in doc["groups"]["base_metadata"]] == \
        ["ghg", "eddypro-metadata"]
    assert doc["conflicts"][0]["group"] == "base_metadata"
    assert len(doc["files"]) == 3
    assert doc["ignored"][0]["name"] == "README.md"
    by_kind = {f["kind"]: f for f in doc["files"]}
    assert [r_["candidate"] for r_ in by_kind["ghg"]["roles"]] == \
        ["raw-1", "base-1", "biomet-1"]
    assert by_kind["ghg"]["start"] == "2024-10-09T00:00:00"


def test_the_table_names_the_groups_and_the_conflicts(tmp_path, capsys):
    _ghg_halfhour(tmp_path)
    (tmp_path / "site.metadata").write_text(_EP_METADATA)
    text = render_table(identify([tmp_path]))
    for word in ("RAW SOURCES", "BASE METADATA", "BIOMET", "CONFLICTS"):
        assert word in text
    assert ident.main([str(tmp_path), "--files"]) == 0
    assert "FILES" in capsys.readouterr().out
    out = tmp_path.parent / f"{tmp_path.name}.json"
    assert ident.main([str(tmp_path), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["empty"] is False

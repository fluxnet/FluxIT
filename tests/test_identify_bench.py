"""identify on every set of the test bench, read in place.

The bench (the test data's ``bench`` sets, ``tests/testdata.py``) is only
read: identify opens files, never writes, and these tests copy what they
need elsewhere. Every file of every set is named, and three outcomes are
pinned: ``ghg-week`` is raw sources with their embedded metadata;
``icos-ascii`` is raw sources, a base-metadata conflict between the
EddyPro ``.metadata`` and ``fluxit_metadata_be-dor.ini`` (and the BADM-derived
``.metadata`` beside the latter), and the biomet CSV; a folder of unrelated
files is empty. Skipped where the bench is absent.
"""
# The times are files' own clocks, which carry no zone.
# ruff: noqa: DTZ001
from __future__ import annotations

import fnmatch
import shutil
from datetime import datetime
from pathlib import Path

import pytest
import testdata

from fluxit.identify import identify

_BENCH = testdata.bench()

pytestmark = pytest.mark.skipif(
    not (_BENCH / "ghg-week").is_dir(),
    reason=f"the test bench is absent: {_BENCH} has no ghg-week")

# Per set: (pattern on the path relative to the set, kind), first match wins.
_ICOS_META = [
    ("meta/badm/BE-Dor.metadata", "eddypro-metadata"),
    ("meta/badm/fluxit_metadata_be-dor.ini", "fluxit-metadata"),
    ("meta/badm/*", "unrecognised"),        # BADM tables and JSON
    ("meta/BE-Dor.metadata", "eddypro-metadata"),
    ("meta/BE-Dor.eddypro", "eddypro-project"),
    ("meta/BE-Dor_dynamic_metadata.txt", "eddypro-dynamic-metadata"),
    ("meta/BE-Dor_ecmd.csv", "unrecognised"),
    ("meta/eddypro_BE-Dor_biomet_*_adv.csv", "eddypro-biomet"),
    ("README.md", "unrecognised"),
]
_GHG_REPLICA = [
    ("data/*.ghg", "ghg"),
    ("meta/*-biomet.metadata", "eddypro-biomet-metadata"),
    ("meta/*.metadata", "eddypro-metadata"),
    ("*.md", "unrecognised"),
]
EXPECTED: dict[str, list[tuple[str, str]]] = {
    "ghg-week": [
        ("data/*.ghg", "ghg"),
        ("meta/*-biomet.metadata", "eddypro-biomet-metadata"),
        ("meta/*.metadata", "eddypro-metadata"),
        ("README.md", "unrecognised"),
    ],
    "csi-week": [
        ("data/TOA5_1982.ts_data*.dat", "text-slot"),
        ("meta/MBP.metadata", "eddypro-metadata"),
        ("meta/biomet.csv", "biomet-csv"),
        ("meta/readme.txt", "unrecognised"),
        ("README.md", "unrecognised"),
    ],
    "csi-tob1": [
        ("data/san-joaquin/TOB1_*.dat", "tob1"),
        ("data/ea4/TOB1_*.dat", "tob1"),
        ("data/logan/TOB1_TimeSeries_*.dat", "tob1"),
        ("data/logan/TOB1_CSFlux_*.dat", "campbell-table"),
        ("data/logan/TimeSeries_*.dat", "tob3"),
        ("data/logan/fluxcor_*.tar", "dl-bundle"),
        ("meta/70306.MetaData_*.dat", "campbell-station-config"),
        ("meta/CR1000Xe_EasyFlux100_Flux_CSFormat.dat", "campbell-record"),
        ("README.md", "unrecognised"),
    ],
    "samples": [
        ("arctic_tundra/*.ghg", "ghg-multi"),
        ("arctic_tundra/*.metadata", "eddypro-metadata"),
        ("2025-04-03T063000_AIU-1464.ghg", "ghg"),
        ("2025-04-03T063000_AIU-1464.metadata", "eddypro-metadata"),
        ("DE-Geb_EC_*.csv", "text-slot"),
        ("README.md", "unrecognised"),
    ],
    "icos-ascii": [("data/BE-Dor_EC_*.csv", "text-slot")] + _ICOS_META,
    "icos-ascii-noheader": [("data/BE-Dor_EC_*.csv", "text-slot")] + _ICOS_META,
    "icos-dk-sor": [                         # built by bench-050
        ("data/DK-Sor_EC_*.csv", "text-slot"),
        ("meta/DK-Sor.metadata", "eddypro-metadata"),
        ("meta/fluxit_metadata_dk-sor.ini", "fluxit-metadata"),
        ("meta/DK-Sor_biomet_*.csv", "eddypro-biomet"),
        ("meta/badm/*", "unrecognised"),     # BADM tables and their source
        ("meta/DK-Sor_badm.json", "unrecognised"),
        ("meta/DK-Sor_canopy.csv", "unrecognised"),
        ("meta/DK-Sor_mounting.csv", "unrecognised"),
        ("README.md", "unrecognised"),
    ],
    "synthetic/ghg-base-week": _GHG_REPLICA,
    "synthetic/ghg-canopy-height": _GHG_REPLICA,
    "synthetic/ghg-extra-column": _GHG_REPLICA,
    "synthetic/ghg-sensor-separation": _GHG_REPLICA,
}

_RESULTS: dict[str, object] = {}


def _identified(set_name: str):
    if set_name not in _RESULTS:
        root = _BENCH / set_name
        if not root.is_dir():
            pytest.skip(testdata.skip_reason(root))
        _RESULTS[set_name] = identify([root])
    return _RESULTS[set_name]


def _rel(set_name: str, path: str) -> str:
    return Path(path).relative_to(_BENCH / set_name).as_posix()


@pytest.mark.parametrize("set_name", sorted(EXPECTED))
def test_every_file_of_every_set_is_named(set_name):
    r = _identified(set_name)
    root = _BENCH / set_name
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*")
               if p.is_file()}
    assert {_rel(set_name, f.path) for f in r.files} == on_disk
    wrong = []
    for f in r.files:
        rel = _rel(set_name, f.path)
        want = next((k for pat, k in EXPECTED[set_name]
                     if fnmatch.fnmatchcase(rel, pat)), None)
        assert want is not None, f"no expectation for {set_name}/{rel}"
        if f.kind != want:
            wrong.append((rel, f.kind, want, f.reason))
    assert not wrong, wrong[:5]
    assert r.missing == [] and r.skipped == []


def test_ghg_week_is_raw_sources_with_their_embedded_metadata():
    r = _identified("ghg-week")
    (raw,) = r.groups["raw"]
    assert raw.kind == "ghg" and raw.readable and len(raw.files) == 336
    assert raw.ini["io.raw_data_dir"] == [str(_BENCH / "ghg-week" / "data")]
    assert (raw.first, raw.last) == (datetime(2025, 4, 5, 0, 0),
                                     datetime(2025, 4, 12, 0, 0))
    (base,) = r.groups["base_metadata"]
    assert base.kind == "ghg" and base.readable and len(base.files) == 336
    # the .metadata files in meta/ are byte-for-byte copies of the first
    # archive's members: the same description, not a second one
    assert sorted(_rel("ghg-week", p) for p in base.copies) == [
        "meta/2025-04-05T000000_AIU-1464-biomet.metadata",
        "meta/2025-04-05T000000_AIU-1464.metadata"]
    (bio,) = r.groups["biomet"]
    assert bio.kind == "ghg" and bio.ini["biomet.format"] == "ghg"
    assert r.groups["changes"] == [] and r.groups["overrides"] == []
    assert r.conflicts == [] and not r.empty


def test_icos_ascii_is_raw_sources_a_base_conflict_and_the_biomet_csv():
    r = _identified("icos-ascii")
    (raw,) = r.groups["raw"]
    assert raw.kind == "text-slot" and raw.readable and len(raw.files) == 2920
    assert raw.ini == {
        "io.raw_data_dir": [str(_BENCH / "icos-ascii" / "data")],
        "project.file_name_template": "BE-Dor_EC_yyyymmddHHMM_v01.csv"}
    base = {_rel("icos-ascii", c.files[0]): c for c in r.groups["base_metadata"]}
    assert set(base) == {"meta/BE-Dor.metadata",
                         "meta/badm/fluxit_metadata_be-dor.ini",
                         "meta/badm/BE-Dor.metadata"}
    (conflict,) = r.conflicts
    assert conflict.group == "base_metadata"
    assert base["meta/BE-Dor.metadata"].id in conflict.candidates
    assert base["meta/badm/fluxit_metadata_be-dor.ini"].id in conflict.candidates
    (bio,) = r.groups["biomet"]
    assert bio.kind == "eddypro-biomet" and bio.readable
    assert _rel("icos-ascii", bio.files[0]).startswith("meta/eddypro_BE-Dor_biomet_")
    (changes,) = r.groups["changes"]
    assert changes.kind == "eddypro-dynamic-metadata"
    assert not r.empty


def test_icos_ascii_noheader_is_per_slot_text_without_a_header_row():
    r = _identified("icos-ascii-noheader")
    (raw,) = r.groups["raw"]
    assert len(raw.files) == 144 and raw.readable
    hdr = {f.details["header_rows"] for f in r.files if f.kind == "text-slot"}
    assert hdr == {0}


def test_csi_week_takes_its_template_from_the_stamp_that_varies():
    r = _identified("csi-week")
    (raw,) = r.groups["raw"]
    assert len(raw.files) == 336
    # the card date changes between dumps: ? (task 260)
    assert raw.ini["project.file_name_template"] == \
        "TOA5_1982.ts_data????????_yyyy_mm_dd_HHMM.dat"
    assert (raw.first, raw.last) == (datetime(2023, 5, 1, 0, 0, 0, 100000),
                                     datetime(2023, 5, 8, 0, 0))


def test_csi_tob1_names_logan_s_tob1_and_tob3_of_one_day_a_conflict():
    r = _identified("csi-tob1")
    raw = {c.kind: c for c in r.groups["raw"] if c.kind in ("tob3", "dl-bundle")}
    assert raw["tob3"].readable and raw["dl-bundle"].readable
    (conflict,) = [c for c in r.conflicts if c.group == "raw"]
    names = sorted(Path(p).name for p in conflict.examples[0])
    assert names == ["TOB1_TimeSeries_SN1195_07180000_07190000_2026_2026_199_0000.dat",
                     "TimeSeries_SN1195_07180000_07190000_2026.dat"]


def test_csi_tob1_meta_alone_is_empty():
    r = identify([_BENCH / "csi-tob1" / "meta"])
    assert r.empty and r.notes[0].startswith("nothing importable")


def test_samples_de_geb_is_one_half_hour_named_by_its_end():
    r = _identified("samples")
    (f,) = [f for f in r.files if f.name.startswith("DE-Geb_EC_")]
    assert f.kind == "text-slot"
    assert (f.start, f.end) == (datetime(2023, 8, 24, 7, 30, 0, 50000),
                                datetime(2023, 8, 24, 8, 0))
    assert f.details["name_marks"] == "end"


def test_farm_eagle_s_pre_sized_tob3_ends_where_the_reader_does():
    # fluxit-223: each file is sized for 1 900 800 records and a day fills
    # 91 % of it; identify gave end=None where a pause or a part-filled last
    # frame broke its record-number check, and 0.3 s too late elsewhere
    from fluxit import tob3
    from fluxit.identify import identify_file
    root = _BENCH / "farm-eagle-tob3" / "data"
    if not root.is_dir():
        pytest.skip("bench set farm-eagle-tob3 is absent")
    for name in ("TimeSeries_SN1218_09211111_09220000_2026.dat",
                 "TimeSeries_SN1218_10020000_10030000_2026.dat"):
        f = identify_file(root / name)
        first, last = tob3.time_range(root / name)
        assert f.kind == "tob3"
        assert (f.start, f.end) == (first.to_pydatetime(), last.to_pydatetime())
    assert f.end == datetime(2026, 10, 3)


@testdata.needs(_BENCH / "icos-ascii" / "meta")
def test_a_folder_of_unrelated_files_is_empty(tmp_path):
    for rel in ("README.md", "csi-week/meta/readme.txt",
                "icos-ascii/meta/badm/BE-Dor_badm.json",
                "icos-ascii/meta/badm/ICOSETC_BE-Dor_SITEINFO_INTERIM_L2.csv",
                "icos-ascii/meta/BE-Dor_ecmd.csv",
                "icos-ascii/meta/BE-Dor.eddypro"):
        src = _BENCH / rel
        shutil.copyfile(src, tmp_path / src.name)
    r = identify([tmp_path])
    assert r.empty and len(r.ignored) == 6
    assert all(not c for c in r.groups.values())

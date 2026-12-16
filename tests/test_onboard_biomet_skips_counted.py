"""Biomet onboarding says which of its sources it left out, as EC onboarding does.

Biomet onboarding applies the onboarding period too, and said nothing about
the sources it left out. It now writes two notes into the store manifest's
``onboard_notes`` (source ``onboard``, subject ``biomet``):
``biomet-outside-period`` (info) for sources wholly outside the period, and
``biomet-no-records`` (warning) for sources that yielded no records. Each
stream replaces only its own notes, so EC and biomet onboarding keep each
other's. Nothing onboarded changes.

Sites: the ICOS L2 table site of ``test_onboard_biomet`` and the GHG archive
site of ``test_ghg_ingestion`` (archives named in local standard time at
UTC+01:00).
"""
from __future__ import annotations

import json
import logging
import sys
import zipfile

import pytest
from test_ghg_ingestion import _ec_member, _write_archive, _write_pair
from test_onboard_biomet import _biomet_csv, site  # noqa: F401  (the fixture)

from fluxit import run as fluxit_run
from fluxit.notes import BIOMET_ONBOARD_CODES, NOTE_CODES, NOTE_VALUES
from fluxit.store import Store


def _notes(store: Store, code: str) -> list[dict]:
    return [n for n in store.manifest.onboard_notes if n["code"] == code]


def _one(store: Store, code: str, level: str) -> dict:
    (note,) = _notes(store, code)
    assert note["level"] == level
    assert note["source"] == "onboard"
    assert note["subject"] == "biomet"
    assert set(note["values"]) == set(NOTE_VALUES[code])
    json.dumps(note)
    return note


def test_the_codes_are_catalogued():
    assert BIOMET_ONBOARD_CODES == {"biomet-outside-period", "biomet-no-records"}
    for code in BIOMET_ONBOARD_CODES:
        assert NOTE_CODES[code].origin == "onboard"
        assert NOTE_VALUES[code][:2] == ("count", "files")


# ── Tables ──────────────────────────────────────────────────────────────

def _tables(st, start, end):
    st["configure"](f"data_files = {st['tmp'] / 'bm_*.csv'}\n")
    with st["ini"].open("a", encoding="utf-8") as fh:
        fh.write(f"\n[onboarding]\nstart_date = {start}\nend_date = {end}\n")


def test_a_table_wholly_outside_the_period_is_counted(site, caplog):  # noqa: F811
    _biomet_csv(site["tmp"] / "bm_a.csv", start="202501010000", n=4 * 48)
    _biomet_csv(site["tmp"] / "bm_b.csv", start="202502010000", n=48)
    _tables(site, "2025-01-02 00:00", "2025-01-03 00:00")
    caplog.set_level(logging.INFO, logger="fluxit")
    site["cli"]("onboard", "biomet")
    store = Store.open(site["store"])
    assert len(store.read_biomet()) == 48, "bm_a's day, as before"
    note = _one(store, "biomet-outside-period", "info")
    assert note["values"] == {"count": 1, "files": ["bm_b.csv"],
                              "start": "2025-01-02T00:00:00", "end": "2025-01-03T00:00:00"}
    assert [r.getMessage() for r in caplog.records].count(note["message"]) == 1
    assert not _notes(store, "biomet-no-records")


def test_a_table_with_no_records_is_counted(site, caplog):  # noqa: F811
    _biomet_csv(site["tmp"] / "bm_a.csv", start="202501010000", n=48)
    _biomet_csv(site["tmp"] / "bm_empty.csv", n=0)
    _tables(site, "2025-01-01 00:00", "2025-02-01 00:00")
    caplog.set_level(logging.INFO, logger="fluxit")
    site["cli"]("onboard", "biomet")
    store = Store.open(site["store"])
    assert len(store.read_biomet()) == 48
    note = _one(store, "biomet-no-records", "warning")
    assert note["values"] == {"count": 1, "files": ["bm_empty.csv"]}
    assert note["message"] in [r.getMessage() for r in caplog.records
                               if r.levelno == logging.WARNING]


def test_sources_that_yield_nothing_still_leave_their_notes(site):  # noqa: F811
    _biomet_csv(site["tmp"] / "bm_b.csv", start="202502010000", n=48)
    _tables(site, "2025-01-02 00:00", "2025-01-03 00:00")
    site["cli"]("onboard", "biomet")
    store = Store.open(site["store"])
    assert not store.has_biomet()
    assert _one(store, "biomet-outside-period", "info")["values"]["count"] == 1


def test_a_period_that_leaves_nothing_out_drops_the_note(site):  # noqa: F811
    _biomet_csv(site["tmp"] / "bm_a.csv", start="202501010000", n=48)
    _biomet_csv(site["tmp"] / "bm_b.csv", start="202502010000", n=48)
    _tables(site, "2025-01-01 00:00", "2025-01-02 00:00")
    site["cli"]("onboard", "biomet")
    assert _notes(Store.open(site["store"]), "biomet-outside-period")
    _tables(site, "2025-01-01 00:00", "2025-03-01 00:00")
    site["cli"]("onboard", "biomet")
    assert Store.open(site["store"]).manifest.onboard_notes == []


# ── GHG archives ────────────────────────────────────────────────────────

def _no_biomet_archive(folder, name_local: str, epoch_utc: int):
    """An archive with its EC member only."""
    hh, mi = int(name_local[11:13]), int(name_local[13:15])
    arc = folder / f"{name_local}_TEST-0001.ghg"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr(f"{name_local}_TEST-0001.data",
                    _ec_member(f"{hh:02d}:{mi:02d}:00", epoch_utc))
    return arc


@pytest.fixture
def ghg_site(tmp_path, monkeypatch):
    """Archives at 13:30 and 14:00 on 27 Sep (local), one at 14:30 with no
    biomet member, and one on 28 Sep; the period is 27 Sep."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (tmp_path / "out").mkdir()
    _write_archive(raw, "2024-09-27T133000", 1727440200)
    _write_archive(raw, "2024-09-27T140000", 1727442000)
    _no_biomet_archive(raw, "2024-09-27T143000", 1727443800)
    _write_archive(raw, "2024-09-28T100000", 1727514000)
    md = tmp_path / "metadata.ini"
    _write_pair(md)
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = GHGTEST\nversion = 0.0.1\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\nglob_pattern = *.ghg\n"
        f"output_dir = {tmp_path / 'out'}\nstore_dir = {tmp_path / 'store'}\n\n"
        f"[biomet]\nformat = ghg\ndata_dir = {raw}\n\n"
        "[onboarding]\nstart_date = 2024-09-27 00:00\nend_date = 2024-09-28 00:00\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")

    def onboard(*what) -> Store:
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", *what, "--project-settings", str(ini)])
        fluxit_run.main()
        return Store.open(tmp_path / "store")

    return onboard


_LATE = "2024-09-28T100000_TEST-0001.ghg"
_BARE = "2024-09-27T143000_TEST-0001.ghg"


def test_archives_outside_the_period_and_without_records_are_counted(ghg_site):
    store = ghg_site("biomet")
    assert len(store.read_biomet()) == 6, "the two archives with biomet, 3 rows each"
    assert _one(store, "biomet-outside-period", "info")["values"] == {
        "count": 1, "files": [_LATE],
        "start": "2024-09-27T00:00:00", "end": "2024-09-28T00:00:00"}
    assert _one(store, "biomet-no-records", "warning")["values"] == {
        "count": 1, "files": [_BARE]}


def test_an_unchanged_rerun_keeps_both_notes(ghg_site, caplog):
    first = ghg_site("biomet").manifest.onboard_notes
    caplog.set_level(logging.INFO, logger="fluxit")
    again = ghg_site("biomet").manifest.onboard_notes
    assert any(r.getMessage().startswith("Biomet unchanged") for r in caplog.records)
    assert again == first


def test_ec_and_biomet_onboarding_keep_each_others_notes(ghg_site):
    both = ghg_site()                       # EC, then biomet
    codes = [n["code"] for n in both.manifest.onboard_notes]
    assert "files-outside-period" in codes, "EC: the 28 Sep archive"
    assert {"biomet-outside-period", "biomet-no-records"} <= set(codes)
    assert ghg_site("ec").manifest.onboard_notes == both.manifest.onboard_notes
    assert ghg_site("biomet").manifest.onboard_notes == both.manifest.onboard_notes

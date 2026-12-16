"""Onboarding counts every kind of file it leaves out, as one coded note each.

After fluxit-058 the files outside the period were a note
(``files-outside-period``), but the other skips passed as one error line per
file or nothing at all. Each kind is now one note per run in the store
manifest's ``onboard_notes`` (source ``onboard``, subject ``onboarding``):
level warning for files onboarding could not read, info for files it left out
on purpose; values the ``count`` of files and ``files``, the first few names.
The existing log lines stay. Nothing onboarded changes.

Two synthetic sites: the five half-hour files of ``test_files_outside_period``
(template ``yyyymmdd_HHMM_test.csv``, so the pattern is ``*.csv``), and the
multi-day text station of ``test_multiday_text``.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest
from test_files_outside_period import _NAMES, _write_metadata, _write_project
from test_multiday_text import _write_multiday, _write_station

from fluxit import multiday_text
from fluxit import run as fluxit_run
from fluxit.notes import NOTE_CODES, NOTE_VALUES, SKIP_NOTE_FILES
from fluxit.store import Store

_SKIP_CODES = ("pieces-outside-period", "files-outside-pattern", "files-not-raw",
               "files-no-template", "files-multiday-undeclared",
               "files-slots-unreadable", "files-read-failed")


@pytest.fixture
def csv_site(tmp_path, monkeypatch):
    """The five-file site; ``extra`` maps more file names to their text."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    md = tmp_path / "metadata.ini"
    _write_metadata(md)
    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"

    def onboard(extra: dict[str, str] | None = None, *, names=_NAMES) -> Store:
        for i, name in enumerate(names):
            (raw / name).write_text(f"{i},1\n{i},2\n", encoding="utf-8")
        for name, text in (extra or {}).items():
            (raw / name).write_text(text, encoding="utf-8")
        _write_project(ini, md, raw, out, store_dir, "2025-01-01 00:00", "2025-01-02 00:00")
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", "ec", "--project-settings", str(ini)])
        fluxit_run.main()
        return Store.open(store_dir)

    onboard.raw = raw
    return onboard


def _onboard_station(ini: Path, monkeypatch) -> Store:
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "ec", "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(ini.parent / "store")


def _notes(store: Store, code: str) -> list[dict]:
    return [n for n in store.manifest.onboard_notes if n["code"] == code]


def _one(store: Store, code: str, level: str) -> dict:
    (note,) = _notes(store, code)
    assert note["level"] == level
    assert note["source"] == "onboard"
    assert note["subject"] == "onboarding"
    assert set(note["values"]) == set(NOTE_VALUES[code])
    json.dumps(note)
    return note


def _lines(caplog, note: dict) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage() == note["message"]]


def test_the_codes_are_catalogued():
    for code in _SKIP_CODES:
        assert NOTE_CODES[code].origin == "onboard", code
        assert NOTE_VALUES[code][:2] == ("count", "files"), code


def test_files_the_pattern_does_not_match_are_counted(csv_site, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    store = csv_site({"readme.txt": "a note\n", "logger.log": "boot\n"})
    assert len(store.manifest.file_index) == 5, "the raw files still onboarded"
    note = _one(store, "files-outside-pattern", "info")
    assert note["values"] == {"count": 2, "files": ["logger.log", "readme.txt"],
                              "pattern": "*.csv"}
    assert len(_lines(caplog, note)) == 1


def test_a_source_the_pattern_leaves_empty_still_says_why(csv_site):
    store = csv_site({"readme.txt": "a note\n"}, names=[])
    assert store.manifest.file_index == []
    assert _one(store, "files-outside-pattern", "info")["values"]["count"] == 1


def test_files_that_are_not_raw_data_are_counted(csv_site, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    store = csv_site({"site_notes.csv": "This file says something about the site.\n"})
    assert len(store.manifest.file_index) == 5
    note = _one(store, "files-not-raw", "info")
    assert note["values"] == {"count": 1, "files": ["site_notes.csv"]}
    assert not _notes(store, "files-no-template")


def test_names_no_template_reads_are_counted(csv_site, caplog, monkeypatch):
    # A raw table under a name no template reads: declared raw (it is the kind
    # the templates read) but not placeable.
    monkeypatch.setattr("fluxit.onboard.declared_raw", lambda p, clock: True)
    caplog.set_level(logging.INFO, logger="fluxit")
    store = csv_site({f"copy_{i}.csv": "0,1\n0,2\n" for i in range(7)})
    assert len(store.manifest.file_index) == 5
    note = _one(store, "files-no-template", "warning")
    assert note["values"]["count"] == 7
    assert note["values"]["files"] == [f"copy_{i}.csv" for i in range(SKIP_NOTE_FILES)]
    assert note["message"].endswith(", ...."), "more names than it lists"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(m.startswith("7 file(s) match no file_name_template") and "Templates:" in m
               for m in warnings), "the existing line stays"


def test_multiday_text_no_profile_reads_is_counted(tmp_path, monkeypatch, caplog):
    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_three_days.csv")
    caplog.set_level(logging.INFO, logger="fluxit")
    store = _onboard_station(_write_station(tmp_path / "st", raw.parent, declared=False),
                             monkeypatch)
    assert store.manifest.file_index == []
    note = _one(store, "files-multiday-undeclared", "warning")
    assert note["values"] == {"count": 1, "files": ["SITE_EC_three_days.csv"]}
    assert _lines(caplog, note)
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("several days" in m for m in errors), "the per-file error stays"


def test_files_whose_slots_cannot_be_read_are_counted(tmp_path, monkeypatch, caplog):
    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_three_days.csv")

    def boom(*args, **kwargs):
        raise ValueError("no stamps")

    monkeypatch.setattr(multiday_text, "piece_starts", boom)
    caplog.set_level(logging.INFO, logger="fluxit")
    store = _onboard_station(_write_station(tmp_path / "st", raw.parent), monkeypatch)
    assert store.manifest.file_index == []
    note = _one(store, "files-slots-unreadable", "warning")
    assert note["values"] == {"count": 1, "files": ["SITE_EC_three_days.csv"]}
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(m.startswith("Cannot enumerate slots of TEXT") for m in errors), \
        "the per-file error stays"


def test_the_pieces_of_a_file_partly_inside_the_period_are_counted(tmp_path, monkeypatch,
                                                                      caplog):
    """Two of the file's three half hours lie on 1 Sep, one on 3 Sep."""
    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_three_days.csv")
    ini = _write_station(tmp_path / "st", raw.parent)
    ini.write_text(ini.read_text(encoding="utf-8")
                   + "\n[onboarding]\nstart_date = 2024-09-01 00:00\n"
                     "end_date = 2024-09-02 00:00\n", encoding="utf-8")
    caplog.set_level(logging.INFO, logger="fluxit")
    store = _onboard_station(ini, monkeypatch)
    assert len(store.manifest.file_index) == 2
    note = _one(store, "pieces-outside-period", "info")
    assert note["values"] == {"count": 1, "files": ["SITE_EC_three_days.csv"], "pieces": 1,
                              "start": "2024-09-01T00:00:00", "end": "2024-09-02T00:00:00"}
    assert not _notes(store, "files-outside-period"), "the file is not wholly outside"
    assert len(_lines(caplog, note)) == 1


def test_files_whose_read_failed_are_counted(csv_site, caplog, monkeypatch):
    from fluxit import onboard as ob
    reader = ob._READERS[".csv"]

    def failing(path, *args, **kwargs):
        if Path(path).name == _NAMES[2]:
            raise ValueError("broken")
        return reader(path, *args, **kwargs)

    monkeypatch.setitem(ob._READERS, ".csv", failing)
    caplog.set_level(logging.INFO, logger="fluxit")
    store = csv_site()
    assert len(store.manifest.file_index) == 4
    note = _one(store, "files-read-failed", "warning")
    assert note["values"] == {"count": 1, "files": [_NAMES[2]]}
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "Skipped 1 of 5 files due to onboarding errors." in warnings, "the line stays"


def test_a_run_that_skips_nothing_drops_the_last_runs_notes(csv_site):
    assert _notes(csv_site({"readme.txt": "a note\n"}), "files-outside-pattern")
    (csv_site.raw / "readme.txt").unlink()
    assert csv_site().manifest.onboard_notes == []

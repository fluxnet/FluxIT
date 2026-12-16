"""Onboarding says which raw files its period left out.

Raw files outside ``[onboarding] start_date`` .. ``end_date`` used to be
passed over without a word: a period that left every file out logged only
"Nothing to onboard: 0 file(s) already in the store and unchanged", which
also reads as a period whose every file was skipped for another reason.
They are now counted, in one log line and one coded
note (``files-outside-period``, level info) in the store manifest's
``onboard_notes``. Nothing onboarded changes.

The site: five half-hour files on 2025-01-01, named in local standard time
at UTC+01:00, from 00:00 to 02:00.
"""
from __future__ import annotations

import json
import logging
import sys

import pytest

from fluxit import run as fluxit_run
from fluxit.notes import NOTE_CODES, NOTE_VALUES
from fluxit.store import Store

_NAMES = [f"20250101_{hhmm}_test.csv" for hhmm in ("0000", "0030", "0100", "0130", "0200")]


def _write_metadata(path):
    path.write_text(
        "[Site]\nlatitude = 48.476\nlongitude = 2.780\n"
        "sampling_frequency = 0.00111\nutc_offset = +01:00\nfile_duration = 30\n"
        "input_timestamp = local_standard\ninput_timestamp_reference = start\n\n"
        "[instrument.main]\nid = main\ntype = anemometer\nmodel = custom\n"
        "path_length = 125\nhpath_length = 110\nresponse_time = 20\n\n"
        "[profile.test]\nseparator = comma\nheader_rows = 0\n"
        "columns = U@main, V@main\nexpected_cols = 2\n\n"
        "[vid.U@main]\nsource_units = m/s\n\n[vid.V@main]\nsource_units = m/s\n\n"
        "[metadata.defaults]\nprofile_id = test\n", encoding="utf-8")


def _write_project(path, md, raw, out, store, start, end):
    path.write_text(
        "[project]\nid = TEST\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[onboarding]\nstart_date = {start}\nend_date = {end}\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n",
        encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    for i, name in enumerate(_NAMES):
        (raw / name).write_text(f"{i},1\n{i},2\n", encoding="utf-8")
    md = tmp_path / "metadata.ini"
    _write_metadata(md)
    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"

    def onboard(start: str, end: str) -> Store:
        _write_project(ini, md, raw, out, store_dir, start, end)
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", "ec", "--project-settings", str(ini)])
        fluxit_run.main()
        return Store.open(store_dir)

    return onboard


def _outside(store: Store) -> list[dict]:
    return [n for n in store.manifest.onboard_notes
            if n["code"] == "files-outside-period"]


def _outside_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if "outside the onboarding period" in r.getMessage()]


def test_the_code_is_catalogued():
    assert NOTE_CODES["files-outside-period"].origin == "onboard"
    assert NOTE_VALUES["files-outside-period"] == (
        "count", "start", "end", "first_file", "first_time", "last_file", "last_time")


def test_a_period_that_leaves_files_out_says_which(site, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    store = site("2025-01-01 00:30", "2025-01-01 01:30")
    assert len(store.manifest.file_index) == 2, "00:30 and 01:00 onboarded"
    (note,) = _outside(store)
    assert note["level"] == "info"
    assert note["source"] == "onboard"
    assert note["subject"] == "onboarding"
    assert note["values"] == {
        "count": 3, "start": "2025-01-01T00:30:00", "end": "2025-01-01T01:30:00",
        "first_file": "20250101_0000_test.csv", "first_time": "2025-01-01T00:00:00",
        "last_file": "20250101_0200_test.csv", "last_time": "2025-01-01T02:00:00"}
    json.dumps(note)
    (line,) = _outside_lines(caplog)
    assert line == note["message"]
    assert line.startswith("3 raw file(s) fall outside the onboarding period "
                           "2025-01-01 00:30 .. 2025-01-01 01:30")


def test_a_period_that_leaves_every_file_out_says_so_beside_nothing_to_onboard(site, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    store = site("2025-02-01 00:00", "2025-02-02 00:00")
    assert store.manifest.file_index == []
    (note,) = _outside(store)
    assert note["values"]["count"] == 5
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("Nothing to onboard: 0 file(s)") for m in messages)
    assert len(_outside_lines(caplog)) == 1


def test_a_period_that_leaves_none_out_says_nothing_and_drops_the_last_note(site, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    assert _outside(site("2025-01-01 00:30", "2025-01-01 01:30")), "the narrow run's note"
    caplog.clear()
    store = site("2025-01-01 00:00", "2025-01-01 02:30")
    assert len(store.manifest.file_index) == 5
    assert _outside(store) == []
    assert _outside_lines(caplog) == []

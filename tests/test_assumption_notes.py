"""What FluxIT assumed in placing files in time, as coded notes.

When ``Site.utc_offset`` is not declared FluxIT infers it from the position;
when ``input_timestamp``, ``input_timestamp_reference`` or ``file_duration``
is not declared it assumes a default. It said so only in the log, which the
host's To do cannot act on. Each assumption is
now also a note (:mod:`fluxit.notes`) -- ``utc-offset-inferred`` and
``time-key-assumed``, subject the key -- once per key and value, in the
pre-flight report's JSON (``notes``) and the store manifest
(``onboard_notes``). The value used does not change.

On the bench (the test data's ``bench`` sets, ``tests/testdata.py``; skipped where absent): ``icos-ascii``
described from its EddyPro ``BE-Dor.metadata`` declares no ``utc_offset``
(its ``file_duration`` is carried over since task 206); ``ghg-week`` scraped declares all four keys.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit import timeline
from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.ep2fluxit.cli import RunOptions
from fluxit.ep2fluxit.cli import run as ep2fluxit
from fluxit.identify import identify
from fluxit.metadata import build_md_index
from fluxit.notes import LEVELS, NOTE_CODES, NOTE_VALUES
from fluxit.store import Manifest, Store

_BENCH = testdata.bench()
_ICOS = _BENCH / "icos-ascii"
_WEEK = _BENCH / "ghg-week"

_TEMPLATE = "yyyymmdd_HHMM.csv"


@pytest.fixture
def brussels(monkeypatch):
    """The position lookup, fixed: the libraries are beside the point."""
    timeline._infer_zone_from_latlon.cache_clear()
    monkeypatch.setattr(timeline, "_infer_zone_from_latlon",
                        lambda lat, lon: ("Europe/Brussels", timedelta(hours=1)))


def _codes(notes) -> list[tuple[str, str, dict]]:
    return [(n.code, n.subject, dict(n.values)) for n in notes]


# ── The clock ──────────────────────────────────────────────────────────

def test_an_inferred_offset_is_a_note_with_the_position_and_zone(brussels):
    clock = timeline.FileClock.single({
        "Site.latitude": "50.3119", "Site.longitude": "4.9681",
        "Site.input_timestamp": "local_standard",
        "Site.input_timestamp_reference": "start", "Site.file_duration": "30",
        "file_name_template": _TEMPLATE})
    assert clock.keys(0).utc_offset == timedelta(hours=1), "the value used is unchanged"
    (note,) = clock.assumption_notes()
    assert (note.code, note.subject, note.level, note.source) == (
        "utc-offset-inferred", "Site.utc_offset", "warning", "timeline")
    assert dict(note.values) == {"utc_offset": "+01:00", "latitude": 50.3119,
                                 "longitude": 4.9681, "time_zone": "Europe/Brussels"}
    assert "Europe/Brussels" in note.message and "+01:00" in note.message


def test_each_time_key_a_placement_used_is_one_note_whatever_the_files():
    clock = timeline.FileClock.single({"Site.utc_offset": "+01:00",
                                       "file_name_template": _TEMPLATE})
    assert clock.assumption_notes() == [], "nothing placed, nothing assumed yet"
    clock.place_instant(datetime(2026, 7, 18, 10, 0))  # noqa: DTZ001 -- a logger's clock has no zone
    assert _codes(clock.assumption_notes()) == [
        ("time-key-assumed", "Site.input_timestamp", {"value": "local_standard"})]
    for hhmm in ("1000", "1030", "1100"):
        clock.place(f"20260718_{hhmm}.csv")
    assert _codes(clock.assumption_notes()) == [
        ("time-key-assumed", "Site.input_timestamp", {"value": "local_standard"}),
        ("time-key-assumed", "Site.input_timestamp_reference", {"value": "start"}),
        ("time-key-assumed", "Site.file_duration", {"value": 30}),
    ]


def test_a_declared_key_is_no_note():
    clock = timeline.FileClock.single({
        "Site.utc_offset": "+01:00", "Site.input_timestamp": "utc",
        "Site.input_timestamp_reference": "end", "Site.file_duration": "30",
        "file_name_template": _TEMPLATE})
    clock.place("20260718_1000.csv")
    assert clock.assumption_notes() == []


def test_every_state_that_infers_says_so_once_per_value(brussels):
    base = {"Site.latitude": "50.3", "Site.longitude": "4.9",
            "file_name_template": _TEMPLATE, "Site.file_duration": "30",
            "Site.input_timestamp": "local_standard",
            "Site.input_timestamp_reference": "start"}
    # A second state, the same inference: one note. A third declares it.
    md = build_md_index({"flat": base, "instruments": {}, "vids": {}, "profiles": {}},
                        [(1_780_000_000, {"Site.latitude": "50.4"}),
                         (1_790_000_000, {"Site.utc_offset": "+02:00"})])
    clock = timeline.FileClock.from_index(md)
    assert clock.n_states == 3
    assert [n.values["utc_offset"] for n in clock.assumption_notes()] == ["+01:00"]


def test_the_log_line_stays(caplog):
    timeline._ASSUMED_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        timeline.FileClock.single({"Site.utc_offset": "+01:00",
                                   "file_name_template": _TEMPLATE}).place("20260718_1000.csv")
    assert "file_duration is not declared" in caplog.text


def test_the_codes_are_catalogued_with_their_values():
    clock = timeline.FileClock.single({"Site.utc_offset": "+01:00",
                                       "file_name_template": _TEMPLATE})
    clock.place("20260718_1000.csv")
    for n in clock.assumption_notes():
        assert n.code in NOTE_CODES and NOTE_CODES[n.code].origin == "timeline"
        assert n.level in LEVELS
        assert tuple(n.values) == NOTE_VALUES[n.code]
        assert json.loads(json.dumps(n.to_dict()))["values"] == dict(n.values)


def test_a_manifest_keeps_its_onboard_notes(tmp_path):
    m = Manifest(onboard_notes=[{"code": "time-key-assumed", "values": {"value": 30}}])
    m.save(tmp_path / "manifest.json")
    assert Manifest.load(tmp_path / "manifest.json").onboard_notes == m.onboard_notes
    old = tmp_path / "old.json"
    old.write_text('{"version": 2}', encoding="utf-8")
    assert Manifest.load(old).onboard_notes == []


# ── The bench: pre-flight JSON and the onboarded store ────────────────

def _project(root: Path, md: Path, data: Path, template: str | None) -> Path:
    ini = root / "project.ini"
    ini.write_text(
        "[project]\nid = BENCH\nversion = 0\n"
        + (f"file_name_template = {template}\n" if template else "") + "\n"
        f"[metadata]\nbase_file = {md}\nvalidation = warn\n\n"
        f"[io]\nraw_data_dir = {data}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n",
        encoding="utf-8")
    return ini


def _icos_ascii(root: Path) -> Path:
    data = root / "data"
    data.mkdir()
    for f in sorted((_ICOS / "data").glob("BE-Dor_EC_*.csv"))[:2]:
        shutil.copy2(f, data / f.name)
    res = ep2fluxit(RunOptions(metadata=_ICOS / "meta" / "BE-Dor.metadata",
                               out_dir=root / "ep2fluxit"))
    (md,) = [p for p in res.written if p.suffix == ".ini"]
    (group,) = identify([data]).groups["raw"]
    return _project(root, md, data, group.ini["project.file_name_template"])


def _ghg_week(root: Path) -> Path:
    data = root / "data"
    data.mkdir()
    for a in sorted((_WEEK / "data").glob("*.ghg"))[:2]:
        shutil.copy2(a, data / a.name)
    scraped = scrape_ghg_folder(data)
    md = root / "metadata.ini"
    md.write_text(scraped.base_text, encoding="utf-8")
    return _project(root, md, data, None)


def _run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["python", *argv])
    fluxit_run.main()


def _preflight_and_onboard(monkeypatch, ini: Path) -> tuple[list, list]:
    report = ini.parent / "preflight_report.json"
    with pytest.raises(SystemExit):
        _run(monkeypatch, "preflight", "--project-settings", str(ini),
             "--report", str(report))
    _run(monkeypatch, "onboard", "ec", "--project-settings", str(ini))
    manifest = Store.open(ini.parent / "store").manifest
    assert len(manifest.file_index) == 2, "both files onboarded"
    return json.loads(report.read_text(encoding="utf-8"))["notes"], manifest.onboard_notes


def _summary(notes: list[dict]) -> list[tuple]:
    return [(n["code"], n["subject"], n["level"], n["source"], n["values"]) for n in notes]


@testdata.needs(_ICOS / "data")
def test_icos_ascii_says_what_it_assumed(tmp_path, monkeypatch):
    if not timeline._utc_inference_available():
        pytest.skip("timezonefinder/pytz not installed")
    pre, onboarded = _preflight_and_onboard(monkeypatch, _icos_ascii(tmp_path))
    expected = [
        ("utc-offset-inferred", "Site.utc_offset", "warning", "timeline",
         {"utc_offset": "+01:00", "latitude": 50.31187, "longitude": 4.96811,
          "time_zone": "Europe/Brussels"}),
    ]
    # BE-Dor.metadata declares file_duration=30, and the converter carries it
    # (task 206): only the UTC offset is left to infer.
    assert _summary(pre) == expected
    assert _summary(onboarded) == expected


@pytest.mark.skipif(not (_WEEK / "data").is_dir(),
                    reason=f"the test bench is absent: {_WEEK / 'data'}")
def test_ghg_week_declares_everything_and_says_nothing(tmp_path, monkeypatch):
    pre, onboarded = _preflight_and_onboard(monkeypatch, _ghg_week(tmp_path))
    assert pre == [] and onboarded == []

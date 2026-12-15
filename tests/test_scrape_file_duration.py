"""The scrape declares ``[Site] file_duration`` from each ``.metadata``.

Every scraped GHG station warned "[Site] file_duration is
not declared; assuming '30 minutes'". The EddyPro ``.metadata`` inside each
archive says how long its file lasts (``[Timing] file_duration``, minutes);
the converter left it out, so the scrape now declares it, per state. On the
bench's ``ghg-week`` (skipped where the bench is absent) the scraped timeline
declares 30 and neither the pre-flight nor onboarding warns; on its arctic
samples the day members' 1440 and the half hours' 30 are two states.
"""
from __future__ import annotations

import logging
import shutil
import sys

import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit import timeline
from fluxit.build_metadata_timeline import _ep_file_duration, scrape_ghg_folder

_BENCH = testdata.bench()
_WEEK = _BENCH / "ghg-week" / "data"
_ARCTIC = _BENCH / "samples" / "arctic_tundra"
_UNDECLARED = "[Site] file_duration is not declared"

needs_week = pytest.mark.skipif(not _WEEK.is_dir(),
                                reason=f"the test bench is absent: {_WEEK}")


@pytest.mark.parametrize(("text", "want"), [
    (";GHG_METADATA\n[Timing]\nacquisition_frequency=10\nfile_duration=30\n", "30"),
    ("[Timing]\nfile_duration=1440\n", "1440"),
    ("[Timing]\nfile_duration = 30.0 ; minutes\n", "30"),
    ("[timing]\nfile_duration=7.5\n", "7.5"),
    ("[Timing]\nfile_duration=0\n", None),
    ("[Timing]\nfile_duration=-30\n", None),
    ("[Timing]\nfile_duration=half an hour\n", None),
    ("[Timing]\nacquisition_frequency=10\n", None),
    ("[Site]\nfile_duration=30\n", None),
    ("not an ini [", None),
])
def test_the_file_duration_a_description_declares(text, want):
    assert _ep_file_duration(text) == want


def _site_section(base_text: str) -> str:
    return base_text.split("[Site]\n", 1)[1].split("\n[", 1)[0]


@pytest.fixture(scope="module")
def week(tmp_path_factory) -> dict:
    scraped = scrape_ghg_folder(_WEEK)
    root = tmp_path_factory.mktemp("ghg_week_duration")
    data = root / "data"
    data.mkdir()
    for a in sorted(_WEEK.glob("*.ghg"))[:3]:
        shutil.copy2(a, data / a.name)
    base = root / "metadata.ini"
    base.write_text(scraped.base_text, encoding="utf-8")
    ini = root / "project.ini"
    ini.write_text(
        "[project]\nid = KH\nversion = 0\n\n"
        f"[metadata]\nbase_file = {base}\nvalidation = warn\n\n"
        f"[io]\nraw_data_dir = {data}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\nmissing_values = NaN\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n",
        encoding="utf-8")
    return {"scraped": scraped, "ini": ini}


@needs_week
def test_the_scraped_week_declares_its_file_duration(week):
    scraped = week["scraped"]
    assert "file_duration = 30" in _site_section(scraped.base_text).splitlines()
    assert not [r for r in scraped.changes_rows if "Site.file_duration" in r]


@needs_week
@pytest.mark.parametrize("command", ["preflight", "onboard"])
def test_neither_preflight_nor_onboarding_warns_it_is_undeclared(week, command,
                                                                 monkeypatch, caplog):
    # the assumption is announced once per process: forget earlier ones
    monkeypatch.setattr(timeline, "_ASSUMED_WARNED", set())
    monkeypatch.setattr(sys, "argv", ["python", command, "--project-settings", str(week["ini"])])
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        try:
            fluxit_run.main()
        except SystemExit:
            pass
    said = [r.getMessage() for r in caplog.records]
    assert not [m for m in said if _UNDECLARED in m], said
    assert not [m for m in said if "file_duration" in m and "assum" in m]


@pytest.mark.skipif(not _ARCTIC.is_dir(), reason=f"the test bench is absent: {_ARCTIC}")
def test_a_change_of_file_duration_is_a_state():
    scraped = scrape_ghg_folder(_ARCTIC)
    assert "file_duration = 1440" in _site_section(scraped.base_text).splitlines()
    (row,) = [r for r in scraped.changes_rows if "Site.file_duration" in r]
    # the 2026-04-10 half hours, 00:00 local = 23:00 UTC the day before
    assert (row["timestamp_utc"], row["Site.file_duration"]) == ("2026-04-09 23:00:00", "30")

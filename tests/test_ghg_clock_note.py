"""A GHG period's ``Seconds`` field against its Date and Time, as a coded
note (``archive-clock``, ``fluxit.ghg_archive.clock_notes``).

The two are the logger's one instant written twice: ``Seconds`` its UTC
epoch, Date and Time its local clock. Where they part, the archive is still
placed by Date and Time; the note says so, with the two times, the
difference and the UTC offset under which they would agree, once per
difference a time zone can make (or once per archive for any other), so a
reader (a UI) shows it every time rather than parsing a log line
fluxit says once per process.
"""
# A logger's Date and Time have no zone: naive datetimes are the point.
# ruff: noqa: DTZ001
from __future__ import annotations

import pathlib
import zipfile
from datetime import datetime, timedelta

import pytest
import testdata

from fluxit import ghg_archive
from fluxit.build_metadata_timeline import _payload_timezone, scrape_ghg_folder
from fluxit.notes import NOTE_VALUES
from fluxit.timeline import FileClock

_BENCH = testdata.bench()
_ARCTIC = _BENCH / "samples" / "arctic_tundra"
_KRONENHOF = _BENCH / "ghg-week" / "data"

_ID = "TST-0001"
_OFFSET = timedelta(hours=1)          # Etc/GMT-1
_DAY = datetime(2026, 4, 10)
_EPOCH = datetime(1970, 1, 1)
_DATAH = "DATAH\tSeconds\tNanoseconds\tDate\tTime\tU (m/s)"


def _utc(t: datetime) -> int:
    return int((t - _OFFSET - _EPOCH).total_seconds())


def _member(start: datetime, n: int, shift: int = 0, datah: str = _DATAH) -> str:
    """An EC member of ``n`` one-second rows; ``Seconds`` ``shift`` s off
    its Date and Time read at UTC+1."""
    lines = ["Model:\tLI-7200\nTimezone:\tEtc/GMT-1\n" + datah]
    for i in range(n):
        t = start + timedelta(seconds=i)
        lines.append(f"DATA\t{_utc(t) + shift}\t0\t{t:%Y-%m-%d}\t{t:%H:%M:%S}:000\t1.0")
    return "\n".join(lines) + "\n"


def _archive(path: pathlib.Path, shift: int, periods: int = 2) -> pathlib.Path:
    with zipfile.ZipFile(path, "w") as zf:
        for k in range(periods):
            start = _DAY + timedelta(minutes=30 * k)
            zf.writestr(f"{start:%Y-%m-%dT%H%M%S}_{_ID}.data", _member(start, 60, shift))
    return path


def _clock() -> FileClock:
    return FileClock.single({"Site.utc_offset": "+01:00",
                             "Site.input_timestamp": "local_standard",
                             "Site.input_timestamp_reference": "start",
                             "Site.file_duration": "30"})


def _reading(archive: str, member: str, seconds: int, utc: int):
    r = ghg_archive.ClockReading(archive, member, seconds, "2026-04-10 00:00:00:000",
                                 datetime(2026, 4, 10))
    return r, utc, _OFFSET


# ── The note ─────────────────────────────────────────────────────────

def test_a_time_zone_difference_is_one_note_with_its_counts_and_the_offset_it_suggests():
    utc = _utc(_DAY)
    notes = ghg_archive.clock_notes([
        _reading("a.ghg", "a.data", utc + 25200, utc),
        _reading("b.ghg", "b1.data", utc + 25200, utc),
        _reading("b.ghg", "b2.data", utc + 25200, utc),
    ])
    (note,) = notes
    assert (note.level, note.code, note.subject) == ("warning", "archive-clock",
                                                    "Site.utc_offset")
    assert note.values == {
        "archive": "a.ghg", "member": "a.data", "seconds": utc + 25200,
        "date_time": "2026-04-10 00:00:00:000", "date_time_utc": utc,
        "utc_offset": "+01:00", "difference": 25200,
        "suggested_utc_offset": "-06:00", "periods": 3, "archives": 2,
        "differences": 1}
    assert tuple(note.values) == NOTE_VALUES["archive-clock"]
    assert "UTC-06:00" in note.message and "3 periods in 2 archive(s)" in note.message
    assert note.to_dict()["values"]["suggested_utc_offset"] == "-06:00"


def test_a_seconds_that_does_not_move_is_one_note_per_archive():
    """The arctic multi-day archive's case: every period's Seconds is the
    same number, so each disagrees by another amount, none a time zone's."""
    stuck = 1764531200
    days = [_utc(_DAY + timedelta(days=k)) for k in range(3)]
    notes = ghg_archive.clock_notes(
        [_reading("x.ghg", f"d{k}.data", stuck, u) for k, u in enumerate(days)]
        + [_reading("y.ghg", "y.data", stuck, days[0])])
    assert [n.values["archive"] for n in notes] == ["x.ghg", "y.ghg"]
    x = notes[0].values
    assert (x["member"], x["difference"], x["periods"], x["differences"],
            x["suggested_utc_offset"]) == ("d0.data", stuck - days[0], 3, 3, None)
    assert "no whole-hour UTC offset" in notes[0].message


def test_clocks_that_agree_within_two_seconds_make_no_note():
    utc = _utc(_DAY)
    assert ghg_archive.clock_notes([_reading("a.ghg", "a.data", utc + 2, utc),
                                    _reading("a.ghg", "b.data", utc - 2, utc)]) == []


@pytest.mark.parametrize("offset,difference,expected", [
    (3600, 25200, "-06:00"), (3600, -3600, "+02:00"), (0, 0, "+00:00"),
    (3600, 1800, None),                  # not a whole number of hours
    (3600, -14 * 3600, None),            # +15:00 is no time zone
    (-5 * 3600, -9 * 3600, "+04:00")])
def test_the_offset_it_suggests(offset, difference, expected):
    assert ghg_archive.suggested_utc_offset(offset, difference) == expected


def test_a_period_with_nothing_to_compare_gives_no_reading():
    t = _DAY
    whole = _member(t, 2).encode()
    assert ghg_archive.first_clock(whole, "a.ghg", "a.data").seconds == _utc(t)
    no_seconds = _member(t, 2, datah=_DATAH.replace("Seconds", "Secs")).encode()
    assert ghg_archive.first_clock(no_seconds, "a.ghg", "a.data") is None
    no_date = _member(t, 2, datah=_DATAH.replace("Date", "Datum")).encode()
    assert ghg_archive.first_clock(no_date, "a.ghg", "a.data") is None
    cut = whole[:whole.index(b"\nDATA\t") + 12]      # the row runs past the head
    assert ghg_archive.first_clock(cut, "a.ghg", "a.data") is None


# ── Onboarding: through the metadata, nothing placed differently ─────

def test_onboarding_reads_it_through_the_metadata_and_places_by_date_and_time(tmp_path):
    p = _archive(tmp_path / f"2026-04-10_seven_hours_{_ID}.ghg", shift=25200)
    (note,) = ghg_archive.archive_clock_notes(p, _clock())
    assert (note.values["archive"], note.values["difference"], note.values["periods"],
            note.values["utc_offset"], note.values["suggested_utc_offset"]) == (
        p.name, 25200, 2, "+01:00", "-06:00")
    assert ghg_archive.piece_starts(p, _clock(), 1800) == [_utc(_DAY), _utc(_DAY) + 1800]
    agree = _archive(tmp_path / f"2026-04-10_agree_{_ID}.ghg", shift=0)
    assert ghg_archive.archive_clock_notes(agree, _clock()) == []


def test_a_one_period_archive_is_read_too(tmp_path):
    p = _archive(tmp_path / f"{_DAY:%Y-%m-%dT%H%M%S}_{_ID}.ghg", shift=-3600, periods=1)
    assert not ghg_archive.is_multi(p)
    (note,) = ghg_archive.archive_clock_notes(p, _clock())
    assert (note.values["difference"], note.values["suggested_utc_offset"]) == (-3600, "+02:00")


# ── The scrape, on the bench ─────────────────────────────────────────

@pytest.mark.skipif(not _ARCTIC.is_dir(), reason=f"the test bench is absent: no {_ARCTIC}")
def test_the_scrape_notes_the_arctic_archives_clocks():
    """Bench samples, station ATS-0001: the multi-day archive's Seconds is
    1764531200 in every period (-7,788,400 s on its first day); the
    multi-profile one's runs 7 h ahead of Date and Time at Etc/GMT-1."""
    r = scrape_ghg_folder(_ARCTIC)
    clock = [n.to_dict() for n in r.coded_notes if n.code == "archive-clock"]
    assert [(n["values"]["archive"], n["values"]["difference"],
             n["values"]["suggested_utc_offset"], n["values"]["periods"],
             n["values"]["differences"]) for n in clock] == [
        ("2026-03-01_to_2026-03-05_ATS-0001.ghg", -7788400, None, 5, 5),
        ("2026-04-10_multi-profile_ATS-0001.ghg", 25200, "-06:00", 2, 1)]
    multi = clock[1]["values"]
    assert (multi["member"], multi["seconds"], multi["date_time"],
            multi["date_time_utc"], multi["utc_offset"]) == (
        "2026-04-10T000000_ATS-0001.data", 1775800800, "2026-04-10 00:00:00:000",
        1775775600, "+01:00")
    assert r.notes.count(clock[1]["message"]) == 1


@pytest.mark.skipif(not _KRONENHOF.is_dir(), reason=f"the test bench is absent: no {_KRONENHOF}")
def test_kronenhofs_clocks_agree_in_every_archive():
    """Bench ghg-week: every archive's first row is read from the head the
    scrape reads, and its Seconds agrees with its Date and Time in the zone
    it declares -- so the scrape's no archive-clock note
    (``test_notes_coded.test_kronenhofs_notes``) is an agreement, not a
    comparison that never ran."""
    import pandas as pd
    pairs = []
    archives = sorted(_KRONENHOF.glob("*.ghg"))
    assert archives
    for p in archives:
        with zipfile.ZipFile(p) as zf:
            (m,) = ghg_archive.members(zf)
            with zf.open(m.data) as fh:
                head = fh.read(ghg_archive.CLOCK_HEAD_BYTES)
        r = ghg_archive.first_clock(head, p.name, m.name)
        assert r is not None, p.name
        local = pd.Timestamp(r.naive).tz_localize(_payload_timezone(head))
        pairs.append((r, int(local.tz_convert("UTC").value // 10**9), local.utcoffset()))
    assert ghg_archive.clock_notes(pairs) == []

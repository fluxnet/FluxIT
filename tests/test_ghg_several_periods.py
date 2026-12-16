"""A GHG archive holding several file periods is cut into pieces by its own
stamps, as a TOB1 file is; its biomet is read period by period.

Synthetic archives at 1 Hz, local time UTC+1 (``Etc/GMT-1``), with ``Date``
and ``Time`` fields and a ``Seconds`` field that agrees with them. Each
period's members are also written as a one-period archive of their own, and
onboarding either must store the same samples in the same chunks.
"""
# The stamps are a logger's clock, which carries no zone.
# ruff: noqa: DTZ001
from __future__ import annotations

import logging
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fluxit import ghg_archive
from fluxit import run as fluxit_run
from fluxit.campbell import placed_by_payload
from fluxit.store import BIOMET_TS_START, Store
from fluxit.timeline import FileClock

_ID = "TST-0001"
_OFFSET = timedelta(hours=1)          # Etc/GMT-1
_DAY = datetime(2026, 4, 10)          # local midnight = 2026-04-09 23:00 UTC
_MIDNIGHT_UTC = int((_DAY - _OFFSET - datetime(1970, 1, 1)).total_seconds())

_PREAMBLE = ("Model:\tLI-7200 Enclosed CO2/H2O Analyzer\nSN:\t72H-0000\n"
             f"Instrument:\t{_ID}\nFile Type:\t2\nSoftware Version:\t8.9.0\n"
             "Timestamp:\t{hms}\nTimezone:\tEtc/GMT-1\n")
_DATAH = "DATAH\tSeconds\tNanoseconds\tDate\tTime\tU (m/s)\tV (m/s)"


def _u(t: datetime) -> float:
    """A value that says when it was sampled: seconds since local midnight."""
    return round((t - _DAY).total_seconds() / 1000.0, 6)


def _ec_member(start: datetime, n: int, datah: str = _DATAH) -> str:
    lines = [_PREAMBLE.format(hms=f"{start:%H:%M:%S}") + datah]
    for i in range(n):
        t = start + timedelta(seconds=i)
        utc = int((t - _OFFSET - datetime(1970, 1, 1)).total_seconds())
        lines.append(f"DATA\t{utc}\t0\t{t:%Y-%m-%d}\t{t:%H:%M:%S}:000"
                     f"\t{_u(t)}\t2.0")
    return "\n".join(lines) + "\n"


def _biomet_member(start: datetime, n: int) -> str:
    hdr = ("Instrument:\tsmart2-test\nFile Type:\t2\nSoftware Version:\t8.9.0\n"
           f"Timestamp:\t{start:%H:%M:%S}\nTimezone:\tEtc/GMT-1\n"
           "DATAH\tDATE\tTIME\tTA_1_1_1(C)\tRH_1_1_1(%)")
    rows = [f"DATA\t{t:%Y-%m-%d}\t{t:%H:%M:%S}:000\t{_u(t)}\t50.0"
            for t in (start + timedelta(minutes=i) for i in range(n))]
    return hdr + "\n" + "\n".join(rows) + "\n"


def _stem(start: datetime) -> str:
    return f"{start:%Y-%m-%dT%H%M%S}_{_ID}"


def _period(zf: zipfile.ZipFile, start: datetime, seconds: int,
            datah: str = _DATAH) -> None:
    zf.writestr(f"{_stem(start)}.data", _ec_member(start, seconds, datah))
    zf.writestr(f"{_stem(start)}-biomet.data", _biomet_member(start, seconds // 60))


def _archive(path: Path, periods: list[tuple[datetime, int]]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for start, seconds in periods:
            _period(zf, start, seconds)
    return path


_PAIR = (
    "[Site]\nname = T\nlatitude = 50.0\nlongitude = 8.0\nelevation = 100\n"
    "sampling_frequency = 1\nutc_offset = +01:00\nfile_duration = 30\n"
    "input_timestamp = local_standard\ninput_timestamp_reference = {ref}\n\n"
    "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = custom\n"
    "path_length = 125\nhpath_length = 110\nresponse_time = 20\nheight = 3.0\n\n"
    "[profile.ghg_v1]\nseparator = tab\nheader_rows = 8\n"
    "columns = IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, U@A, V@A\nexpected_cols = 7\n\n"
    "[vid.U@A]\nsource_units = m/s\n\n[vid.V@A]\nsource_units = m/s\n\n"
    "[biomet.vid.TA]\nsource_units = degC\n\n"
    "[metadata.defaults]\nprofile_id = ghg_v1\n\n"
    f"[project]\nfile_name_template = yyyy-mm-ddTHHMM00_{_ID}.ghg\n")


def _site(root: Path, ref: str = "start") -> dict:
    raw = root / "raw"
    raw.mkdir(parents=True)
    md = root / "metadata.ini"
    md.write_text(_PAIR.format(ref=ref), encoding="utf-8")
    ini = root / "project.ini"
    ini.write_text(
        "[project]\nid = GHGMULTI\nversion = 0\n\n"
        f"[metadata]\nbase_file = {md}\nvalidation = warn\n\n"
        f"[io]\nraw_data_dir = {raw}\nglob_pattern = *.ghg\n"
        f"output_dir = {root / 'out'}\nstore_dir = {root / 'store'}\n\n"
        f"[biomet]\nformat = ghg\ndata_dir = {raw}\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n",
        encoding="utf-8")
    return {"root": root, "raw": raw, "ini": ini, "store": root / "store"}


def _clock(ref: str = "start") -> FileClock:
    return FileClock.single({"Site.utc_offset": "+01:00",
                             "Site.input_timestamp": "local_standard",
                             "Site.input_timestamp_reference": ref,
                             "Site.file_duration": "30"})


def _onboard(monkeypatch, site: dict, *stream: str) -> Store:
    monkeypatch.setattr(sys, "argv", ["python", "onboard", *stream,
                                      "--project-settings", str(site["ini"])])
    fluxit_run.main()
    return Store.open(site["store"])


def _stored(store: Store) -> dict[int, tuple[pd.DataFrame, list[int]]]:
    return {e.timestamp: (store.read_file_as_stored(e), list(e.chunk_rows))
            for e in store.manifest.file_index}


_HALF_HOURS = [(_DAY, 1800), (_DAY + timedelta(minutes=30), 1800),
               (_DAY + timedelta(minutes=60), 1800)]


def test_it_is_placed_by_its_payload_and_a_one_period_archive_is_not(tmp_path):
    multi = _archive(tmp_path / f"2026-04-10_three_{_ID}.ghg", _HALF_HOURS)
    one = _archive(tmp_path / f"{_stem(_DAY)}.ghg", _HALF_HOURS[:1])
    assert ghg_archive.is_multi(multi) and not ghg_archive.is_multi(one)
    assert placed_by_payload(multi) == "ghg-multi"
    assert placed_by_payload(one) is None
    with zipfile.ZipFile(multi) as zf:
        ms = ghg_archive.members(zf)
    assert [m.name for m in ms] == [f"{_stem(s)}.data" for s, _n in _HALF_HOURS]
    assert all(m.biomet_data and m.metadata is None for m in ms)


def test_every_half_hour_is_stored_as_its_one_period_archive_stores_it(tmp_path, monkeypatch):
    multi = _site(tmp_path / "multi")
    _archive(multi["raw"] / f"2026-04-10_three_{_ID}.ghg", _HALF_HOURS)
    single = _site(tmp_path / "single")
    for start, n in _HALF_HOURS:
        _archive(single["raw"] / f"{_stem(start)}.ghg", [(start, n)])

    got = _stored(_onboard(monkeypatch, multi, "ec"))
    want = _stored(_onboard(monkeypatch, single, "ec"))

    assert sorted(got) == [_MIDNIGHT_UTC + k * 1800 for k in range(3)]
    assert sorted(got) == sorted(want)
    for ts in want:
        d, chunks = got[ts]
        pd.testing.assert_frame_equal(d, want[ts][0])
        assert chunks == want[ts][1] == [300] * 6
        # the first sample of the piece is its own start, local time
        start = datetime(1970, 1, 1) + timedelta(seconds=ts) + _OFFSET
        assert d["U@A"].iloc[0] == pytest.approx(_u(start))


def test_a_day_long_member_is_cut_into_half_hours_by_its_stamps(tmp_path, monkeypatch):
    site = _site(tmp_path)
    # a day, then half a day: the archive the bench's arctic sample is
    _archive(site["raw"] / f"2026-04-10_to_2026-04-11_{_ID}.ghg",
             [(_DAY, 86400), (_DAY + timedelta(days=1), 43200)])
    store = _onboard(monkeypatch, site, "ec")
    got = _stored(store)
    assert sorted(got) == [_MIDNIGHT_UTC + k * 1800 for k in range(48 + 24)]
    for ts, (d, chunks) in got.items():
        assert len(d) == 1800 and chunks == [300] * 6
        start = datetime(1970, 1, 1) + timedelta(seconds=ts) + _OFFSET
        u = d["U@A"].to_numpy()
        assert u[0] == pytest.approx(_u(start))
        assert u[-1] == pytest.approx(_u(start + timedelta(seconds=1799)))
    # one archive, one name in the store, its pieces under it
    assert list(store.onboarded_files()) == [f"2026-04-10_to_2026-04-11_{_ID}.ghg"]


def test_pieces_follow_the_end_reference_as_multi_day_text_does(tmp_path):
    """Under an end reference a stamp on a boundary closes the piece before
    it: the period's first sample, stamped 00:00:00 local, lands in the piece
    that starts at 23:30 local."""
    p = _archive(tmp_path / f"2026-04-10_two_{_ID}.ghg", _HALF_HOURS[:2])
    starts = ghg_archive.piece_starts(p, _clock("end"), 1800)
    assert starts == [_MIDNIGHT_UTC - 1800, _MIDNIGHT_UTC, _MIDNIGHT_UTC + 1800]
    # the piece before midnight holds one row, stamped on its end
    lo = (_MIDNIGHT_UTC - 1800 + 3600) * 10**9
    text, ns = ghg_archive.read_piece(p, lo, lo + 1800 * 10**9, end_ref=True)
    assert len(ns) == 1 and text.count(b"\nDATA\t") == 1
    assert ns[0] == lo + 1800 * 10**9


def test_every_period_s_biomet_is_read_once_under_its_own_state(tmp_path, monkeypatch):
    site = _site(tmp_path)
    _archive(site["raw"] / f"2026-04-10_three_{_ID}.ghg", _HALF_HOURS)
    store = _onboard(monkeypatch, site, "biomet")
    bio = store.read_biomet().sort_values(BIOMET_TS_START)
    assert len(bio) == 3 * 30, "one record a minute, three half hours"
    assert bio[BIOMET_TS_START].tolist() == [_MIDNIGHT_UTC + 60 * k for k in range(90)]
    # TA declared degC: the value says when it was taken, in kelvin
    assert bio["TA"].iloc[45] == pytest.approx(_u(_DAY + timedelta(minutes=45)) + 273.15)
    assert list(store.manifest.biomet_files) == [f"2026-04-10_three_{_ID}.ghg"]


def test_preflight_notes_it_as_placed_by_its_stamps(tmp_path, monkeypatch):
    import json
    site = _site(tmp_path)
    _archive(site["raw"] / f"2026-04-10_three_{_ID}.ghg", _HALF_HOURS)
    report = tmp_path / "preflight.json"
    monkeypatch.setattr(sys, "argv", ["python", "preflight", "--project-settings",
                                      str(site["ini"]), "--report", str(report)])
    with pytest.raises(SystemExit):
        fluxit_run.main()
    j = json.loads(report.read_text(encoding="utf-8"))
    (f,) = j["files"]
    assert "placed by its own time stamps" in f["note"]
    assert "template_unmatched" not in {x["kind"] for x in j["findings"]}


def test_seconds_that_disagree_with_date_and_time_are_warned_about_once(
        tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(ghg_archive, "_SECONDS_WARNED", set())
    p = tmp_path / f"2026-04-10_seconds_{_ID}.ghg"
    with zipfile.ZipFile(p, "w") as zf:
        for start, n in _HALF_HOURS[:2]:
            text = _ec_member(start, n).replace("DATA\t17", "DATA\t18")
            zf.writestr(f"{_stem(start)}.data", text)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        starts = ghg_archive.piece_starts(p, _clock(), 1800)
    assert starts == [_MIDNIGHT_UTC, _MIDNIGHT_UTC + 1800], "placed by Date and Time"
    warned = [r for r in caplog.records if "Seconds field" in r.getMessage()]
    assert len(warned) == 1 and p.name in warned[0].getMessage()


def test_an_archive_whose_periods_overlap_or_carry_no_date_is_refused(tmp_path):
    clock = _clock()
    overlap = _archive(tmp_path / f"overlap_{_ID}.ghg",
                       [(_DAY, 1800), (_DAY + timedelta(minutes=20), 1800)])
    with pytest.raises(ValueError, match="overlap"):
        ghg_archive.piece_starts(overlap, clock, 1800)
    nodate = tmp_path / f"nodate_{_ID}.ghg"
    with zipfile.ZipFile(nodate, "w") as zf:
        for start, n in _HALF_HOURS[:2]:
            zf.writestr(f"{_stem(start)}.data",
                        _ec_member(start, n).replace("\tDate\tTime\t", "\tD\tT\t"))
    with pytest.raises(ValueError, match="no Date and Time"):
        ghg_archive.piece_starts(nodate, clock, 1800)


def test_a_piece_spanning_two_members_with_other_columns_is_refused(tmp_path):
    p = tmp_path / f"offgrid_{_ID}.ghg"
    other = _DATAH.replace("V (m/s)", "W (m/s)")
    with zipfile.ZipFile(p, "w") as zf:
        _period(zf, _DAY, 900)
        _period(zf, _DAY + timedelta(minutes=15), 900, datah=other)
    lo = (_MIDNIGHT_UTC + 3600) * 10**9
    with pytest.raises(ValueError, match="DATAH"):
        ghg_archive.read_piece(p, lo, lo + 1800 * 10**9, end_ref=False)


def test_stamps_read_the_ghg_time_format_to_the_millisecond():
    ns = ghg_archive.stamps_ns(["2026-04-10", "2026-04-10", "bad", None],
                               ["00:29:59:900", "00:00:00:050", "00:00:00:000", "x"])
    want = np.array(["2026-04-10T00:29:59.900", "2026-04-10T00:00:00.050"],
                    dtype="datetime64[ns]").view("int64")
    assert ns[:2].tolist() == want.tolist()
    assert ns[2] == ns[3] == np.iinfo(np.int64).min

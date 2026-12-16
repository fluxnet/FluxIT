"""GHG archives holding several file periods, on the bench's arctic samples.

``samples\\arctic_tundra`` holds two such archives, read in place (the bench
is only read): ``2026-03-01_to_2026-03-05_ATS-0001.ghg``, five day-long
members of which the last is half a day, and
``2026-04-10_multi-profile_ATS-0001.ghg``, two half hours of two analysers
(an LI-7200, then an LI-7500 with one column fewer). identify calls both
readable; the scrape dates each period by its member's name; onboarding
stores every half hour; and a half hour holds what its own one-period
archive stores -- an archive the test cuts out of the member by row count,
for the day members too. Skipped where the bench is absent.
"""
# The stamps are a logger's clock, which carries no zone.
# ruff: noqa: DTZ001, DTZ007
from __future__ import annotations

import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.identify import identify
from fluxit.metadata import load_metadata_types
from fluxit.store import BIOMET_TS_START, Store
from fluxit.validate_metadata import check_log_file

_BENCH = testdata.bench()
_ARCTIC = _BENCH / "samples" / "arctic_tundra"
_DAYS = "2026-03-01_to_2026-03-05_ATS-0001.ghg"
_PROFILES = "2026-04-10_multi-profile_ATS-0001.ghg"

pytestmark = pytest.mark.skipif(
    not ((_ARCTIC / _DAYS).is_file() and (_ARCTIC / _PROFILES).is_file()),
    reason=f"the test bench is absent: {_ARCTIC} lacks the two archives")

_OFFSET = timedelta(hours=1)               # Timezone: Etc/GMT-1
_HZ = 10


def _utc(local: datetime) -> int:
    return int((local - _OFFSET - datetime(1970, 1, 1)).total_seconds())


def _local(utc: int) -> datetime:
    return datetime(1970, 1, 1) + timedelta(seconds=utc) + _OFFSET


#: Every half hour the archives hold: 4 days and a half of one, two of the other.
_HALF_HOURS = ([_utc(datetime(2026, 3, 1) + timedelta(minutes=30 * k))
                for k in range(4 * 48 + 24)]
               + [_utc(datetime(2026, 4, 10)), _utc(datetime(2026, 4, 10, 0, 30))])

#: The half hours compared with their own one-period archive: one inside a
#: day member, the last of the half-day member, both of the other archive.
_COMPARED = {
    datetime(2026, 3, 3, 12, 0): (_DAYS, "2026-03-03T000000_ATS-0001.data"),
    datetime(2026, 3, 5, 11, 30): (_DAYS, "2026-03-05T000000_ATS-0001.data"),
    datetime(2026, 4, 10, 0, 0): (_PROFILES, "2026-04-10T000000_ATS-0001.data"),
    datetime(2026, 4, 10, 0, 30): (_PROFILES, "2026-04-10T003000_ATS-0001.data"),
}


def _run(*argv: str) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["python", *argv])
        fluxit_run.main()


def _project(root: Path, raw: Path, scraped, biomet: bool) -> Path:
    base = root / "metadata.ini"
    base.write_text(scraped.base_text, encoding="utf-8")
    md = f"[metadata]\nbase_file = {base}\nvalidation = warn\n"
    if scraped.changes_rows:
        changes = root / "changes.csv"
        changes.write_text(scraped.changes_csv_text(), encoding="utf-8")
        md += f"changes.path = {changes}\nchanges.format = wide\n"
    ini = root / "project.ini"
    ini.write_text(
        "[project]\nid = ATS\nversion = 0\n\n" + md + "\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\n\n"
        + (f"[biomet]\nformat = ghg\ndata_dir = {raw}\n\n" if biomet else "")
        + "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 2\nretries = 1\n\n"
        "[units]\nenabled = true\n",
        encoding="utf-8")
    return ini


def _cut(archive: str, member: str, start: datetime) -> bytes:
    """The half hour from ``start`` cut out of a member by row count (10 Hz,
    no gaps), checked against its first and last rows' Time."""
    with zipfile.ZipFile(_ARCTIC / archive) as zf:
        payload = zf.read(member)
    lines = payload.split(b"\n")
    first = next(i for i, ln in enumerate(lines) if ln.startswith(b"DATA\t"))
    opened = datetime.strptime(member[:17], "%Y-%m-%dT%H%M%S")
    i0 = first + int((start - opened).total_seconds()) * _HZ
    rows = lines[i0:i0 + 1800 * _HZ]
    assert rows[0].split(b"\t")[7] == f"{start:%H:%M:%S}:000".encode()
    end = start + timedelta(seconds=1800 - 1 / _HZ)
    assert rows[-1].split(b"\t")[7] == f"{end:%H:%M:%S}:900".encode()
    return b"\n".join(lines[:first] + rows) + b"\n"


@pytest.fixture(scope="module")
def scraped():
    return scrape_ghg_folder(_ARCTIC)


@pytest.fixture(scope="module")
def multi(tmp_path_factory, scraped) -> Store:
    root = tmp_path_factory.mktemp("arctic_multi")
    _run("onboard", "--project-settings", str(_project(root, _ARCTIC, scraped, biomet=True)))
    return Store.open(root / "store")


@pytest.fixture(scope="module")
def single(tmp_path_factory, scraped) -> Store:
    root = tmp_path_factory.mktemp("arctic_single")
    raw = root / "raw"
    raw.mkdir()
    for start, (archive, member) in _COMPARED.items():
        stem = f"{start:%Y-%m-%dT%H%M%S}_ATS-0001"
        with zipfile.ZipFile(raw / f"{stem}.ghg", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{stem}.data", _cut(archive, member, start))
    _run("onboard", "ec", "--project-settings", str(_project(root, raw, scraped, biomet=False)))
    return Store.open(root / "store")


def test_identify_calls_both_archives_readable():
    r = identify([_ARCTIC])
    archives = [f for f in r.files if f.kind == "ghg-multi"]
    assert sorted(f.name for f in archives) == [_DAYS, _PROFILES]
    for f in archives:
        assert {x.group: x.readable for x in f.roles} == \
            {"raw": True, "base_metadata": True, "biomet": True}
        assert f.details["template"] == "yyyy-mm-ddTHHMM??_ATS-0001.ghg"
    assert {f.name: f.details["periods"] for f in archives} == {_DAYS: 5, _PROFILES: 2}
    (raw,) = r.groups["raw"]
    assert raw.kind == "ghg-multi" and raw.readable
    assert raw.ini["io.raw_data_dir"] == [str(_ARCTIC)]
    base = next(c for c in r.groups["base_metadata"] if c.kind == "ghg-multi")
    assert base.readable and base.command[:4] == \
        ["python", "-m", "fluxit.build_metadata_timeline", "--from-ghg"]
    (bio,) = r.groups["biomet"]
    assert bio.readable and bio.ini["biomet.format"] == "ghg"


def test_the_scrape_dates_each_period_by_its_member(scraped):
    assert scraped.n_skipped == 0
    files = dict(scraped.state_files)
    assert files["base"] == f"2026-03-01T000000_ATS-0001.data in {_DAYS}"
    # the LI-7500 half hour: 00:30 local is 23:30 UTC the day before
    assert files["2026-04-09 23:30:00"] == f"2026-04-10T003000_ATS-0001.data in {_PROFILES}"
    (row,) = [r for r in scraped.changes_rows if r["timestamp_utc"] == "2026-04-09 23:30:00"]
    assert row["instrument.B.path_type"] == "open"
    assert "yyyy-mm-ddTHHMM??_ATS-0001.ghg" in scraped.base_text


def test_the_changes_csv_passes_the_type_check(scraped, tmp_path):
    """A key one row changes and another does not (the LI-7500 profile's
    ``expected_cols``) is written as the int it is, not as ``15.0``: the
    import used to stop at "'...expected_cols': 15.0 is not an int"."""
    changes = tmp_path / "changes.csv"
    changes.write_text(scraped.changes_csv_text(), encoding="utf-8")
    df = pd.read_csv(changes, dtype=str)
    keys = [k for k in df.columns if k.endswith(".expected_cols")]
    assert keys, "the arctic changes carry an expected_cols change"
    assert all("." not in v for k in keys for v in df[k].dropna())
    types = load_metadata_types(None, tmp_path)
    findings = check_log_file(changes, "wide", "changes", types)
    assert [f for f in findings if f.code == "value-type"] == []


def test_every_half_hour_is_stored(multi):
    entries = sorted(multi.manifest.file_index, key=lambda e: e.timestamp)
    assert [e.timestamp for e in entries] == _HALF_HOURS
    assert {e.n_rows for e in entries} == {1800 * _HZ}
    assert {tuple(e.chunk_rows) for e in entries} == {(300 * _HZ,) * 6}
    assert sorted(multi.onboarded_files()) == [_DAYS, _PROFILES]


def test_a_half_hour_stores_what_its_one_period_archive_stores(multi, single):
    got = {e.timestamp: e for e in multi.manifest.file_index}
    want = {e.timestamp: e for e in single.manifest.file_index}
    assert sorted(want) == sorted(_utc(s) for s in _COMPARED)
    for ts, w in want.items():
        g = got[ts]
        assert list(g.chunk_rows) == list(w.chunk_rows), _local(ts)
        pd.testing.assert_frame_equal(multi.read_file_as_stored(g),
                                      single.read_file_as_stored(w))
    # the two analysers' half hours were read under their own profiles
    a = multi.read_file_as_stored(got[_utc(datetime(2026, 4, 10, 0, 0))])
    b = multi.read_file_as_stored(got[_utc(datetime(2026, 4, 10, 0, 30))])
    assert a["U@A"].notna().all() and b["U@A"].notna().all()


def test_every_period_s_biomet_is_stored(multi):
    n = 0
    for name in (_DAYS, _PROFILES):
        with zipfile.ZipFile(_ARCTIC / name) as zf:
            for m in zf.namelist():
                if m.endswith("-biomet.data"):
                    n += sum(ln.startswith(b"DATA\t") for ln in zf.read(m).split(b"\n"))
    bio = multi.read_biomet()
    assert len(bio) == n
    assert bio[BIOMET_TS_START].min() == _utc(datetime(2026, 3, 1))
    assert bio[BIOMET_TS_START].max() == _utc(datetime(2026, 4, 10, 0, 59))
    assert sorted(multi.manifest.biomet_files) == [_DAYS, _PROFILES]

"""The bench set ``icos-ascii`` onboards with FluxIT alone, and so does a
multi-day CSV made from its half hours.

``fluxit.identify`` names the set's 2920 files per-slot text with the
template ``BE-Dor_EC_yyyymmddHHMM_v01.csv``. ``ep2fluxit`` turns the set's
EddyPro ``.metadata`` into the FluxIT description, and the first two hours
go into a store. The bench has no multi-day text, so one is built here.
Four of the set's half hours, on three days, get a time-stamp column and are
concatenated into one file. identify names that file multi-day text,
readable. Under the same description with the stamp column declared, it
makes the store its four per-slot files make. Without the declaration it is
refused, with the reason. The bench is read in place and never written.
Skipped where it is absent.
"""
# The stamps are a file's naive clock.
# ruff: noqa: DTZ001, DTZ007
from __future__ import annotations

import logging
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.ep2fluxit.cli import RunOptions
from fluxit.ep2fluxit.cli import run as ep2fluxit
from fluxit.identify import identify
from fluxit.store import Store

_BENCH = testdata.bench()
_SET = _BENCH / "icos-ascii"
_DATA = _SET / "data"

pytestmark = testdata.needs(_DATA)

TEMPLATE = "BE-Dor_EC_yyyymmddHHMM_v01.csv"
HZ = 20
N = 1800 * HZ
FMT = "%Y%m%d%H%M%S.%f"
# Four half hours, by the end their names stamp (input_timestamp_reference = end)
ENDS = ["202409010030", "202409010100", "202409021230", "202409030100"]
UTC_OFFSET = timedelta(hours=1)      # BE-Dor, local standard time


def _name(end: str) -> str:
    return TEMPLATE.replace("yyyymmddHHMM", end)


def _start(end: str) -> datetime:
    return datetime.strptime(end, "%Y%m%d%H%M") - timedelta(minutes=30)


def _utc(local: datetime) -> int:
    return int((local - UTC_OFFSET - datetime(1970, 1, 1)).total_seconds())


@pytest.fixture(scope="module")
def described(tmp_path_factory) -> Path:
    """The FluxIT description of BE-Dor, from the set's EddyPro .metadata."""
    out = tmp_path_factory.mktemp("ep2fluxit")
    res = ep2fluxit(RunOptions(metadata=_SET / "meta" / "BE-Dor.metadata", out_dir=out))
    (ini,) = [p for p in res.written if p.suffix == ".ini"]
    return ini


def _project(root: Path, md: Path, raw: list[str], window: tuple[str, str] | None = None
             ) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "out").mkdir(exist_ok=True)
    sources = "\n    ".join(raw)
    onboarding = (f"[onboarding]\nstart_date = {window[0]}\nend_date = {window[1]}\n\n"
                  if window else "")
    ini = root / "project.ini"
    ini.write_text(
        f"[project]\nid = BE-DOR\nversion = 0.0.1\nfile_name_template = {TEMPLATE}\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {sources}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\n\n" + onboarding +
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    return ini


def _onboard(ini: Path, monkeypatch) -> Store:
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(ini.parent / "store")


def _entries(store: Store):
    return sorted(store.manifest.file_index, key=lambda e: e.timestamp)


# ── icos-ascii as it is ─────────────────────────────────────────────────

def test_identify_names_icos_ascii_per_slot_text_with_the_compact_template():
    r = identify([_DATA])
    (raw,) = r.groups["raw"]
    assert raw.kind == "text-slot" and raw.readable
    assert raw.ini["project.file_name_template"] == TEMPLATE
    assert raw.ini["io.raw_data_dir"] == [str(_DATA)]
    assert len(raw.files) == 2920


def test_icos_ascii_onboards_its_first_two_hours_with_fluxit_alone(
        described, tmp_path, monkeypatch):
    r = identify([_DATA])
    (raw,) = r.groups["raw"]
    ini = _project(tmp_path, described, raw.ini["io.raw_data_dir"],
                   ("2024-09-01 00:00", "2024-09-01 02:00"))
    store = _onboard(ini, monkeypatch)
    entries = _entries(store)
    first = datetime(2024, 9, 1)
    assert [e.timestamp for e in entries] == \
        [_utc(first + timedelta(minutes=30 * k)) for k in range(4)]
    assert [e.source_file for e in entries] == \
        [_name(f"20240901{h}") for h in ("0030", "0100", "0130", "0200")]
    for e in entries:
        src = pd.read_csv(_DATA / e.source_file)
        assert e.n_rows == len(src) == N
        got = store.read_slot(e.timestamp, 1800)
        assert np.array_equal(got["U@A"].to_numpy(), src["U"].to_numpy(np.float64))
        assert np.array_equal(got["T_SONIC@A"].to_numpy(), src["T_SONIC"].to_numpy(np.float64))


# ── A multi-day CSV made of icos-ascii half hours ──────────────────────

def _multiday_csv(path: Path) -> Path:
    """The four half hours, each row prefixed with its stamp: the end of its
    scan interval (00:00:00.05 .. 00:30:00.00), to the hundredth."""
    lines: list[str] = []
    for end in ENDS:
        with open(_DATA / _name(end), encoding="utf-8") as fh:
            header = fh.readline()
            rows = fh.read().splitlines()
        if not lines:
            lines.append("TIMESTAMP," + header)
        t0 = _start(end)
        for i, row in enumerate(rows):
            stamp = (t0 + timedelta(seconds=(i + 1) / HZ)).strftime(FMT)[:-4]
            lines.append(f"{stamp},{row}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _declared(described: Path, root: Path) -> Path:
    """The same description, its profile declaring the stamp column."""
    text = described.read_text(encoding="utf-8")
    assert "columns = U@A," in text and "expected_cols = 12" in text
    text = (text.replace("columns = U@A,", "columns = TIMESTAMP@C, U@A,")
                .replace("expected_cols = 12", "expected_cols = 13")
            + f"\n[vid.TIMESTAMP@C]\nsource_units = datetime\nformat = {FMT}\n")
    root.mkdir(parents=True, exist_ok=True)
    out = root / "fluxit_metadata_be-dor_multiday.ini"
    out.write_text(text, encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def multiday(tmp_path_factory) -> Path:
    return _multiday_csv(tmp_path_factory.mktemp("multiday") / "BE-Dor_EC_multiday.csv")


def test_identify_names_the_multiday_csv_readable(multiday):
    r = identify([multiday.parent])
    (raw,) = r.groups["raw"]
    assert raw.kind == "text-multiday" and raw.readable
    (f,) = r.files
    assert f.details["time_column"] == "TIMESTAMP" and f.details["time_format"] == FMT
    assert f.start == _start(ENDS[0]) + timedelta(seconds=1 / HZ)
    assert f.end == datetime.strptime(ENDS[-1], "%Y%m%d%H%M")


def test_the_multiday_csv_makes_the_store_its_half_hours_make(
        described, multiday, tmp_path, monkeypatch):
    md = _declared(described, tmp_path / "md")
    per_slot = tmp_path / "per_slot"
    per_slot.mkdir()
    for end in ENDS:                                  # copies; the bench stays as it is
        shutil.copyfile(_DATA / _name(end), per_slot / _name(end))
    a = _onboard(_project(tmp_path / "a", described, [str(per_slot)]), monkeypatch)
    b = _onboard(_project(tmp_path / "b", md, [str(multiday.parent)]), monkeypatch)
    ea, eb = _entries(a), _entries(b)
    assert [e.timestamp for e in eb] == [_utc(_start(end)) for end in ENDS]
    assert {e.source_file for e in eb} == {multiday.name}
    assert [(e.timestamp, e.n_rows, e.chunk_rows) for e in ea] == \
        [(e.timestamp, e.n_rows, e.chunk_rows) for e in eb]
    assert all(e.n_rows == N and e.chunk_rows == [N // 6] * 6 for e in eb)
    for x, y in zip(ea, eb):
        pd.testing.assert_frame_equal(a.read_slot(x.timestamp, 1800),
                                      b.read_slot(y.timestamp, 1800))


def test_the_multiday_csv_is_refused_with_the_reason_without_the_declaration(
        described, multiday, tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    store = _onboard(_project(tmp_path, described, [str(multiday.parent)]), monkeypatch)
    assert store.manifest.file_index == []
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(multiday.name in m and "several days" in m and "'TIMESTAMP'" in m
               and FMT in m for m in errors), errors

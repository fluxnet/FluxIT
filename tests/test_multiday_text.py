"""Delimited text holding several days, onboarded in pieces cut by its stamps.

A synthetic 10 Hz station (utc_offset +01:00, local standard time): files
are written here, onboarded through ``fluxit.run onboard`` and the store
read back. The multi-day file holds half hours on different days with gaps
between them, so its pieces are the ones that hold samples, each the rows
stamped in it, and the chunks are cut by the stamps. A profile that does not
declare the stamp column has the file refused, with the reason, whatever
its name. Per-slot text with a stamp column is still placed by its name.
"""
# The stamps are a logger's naive clock.
# ruff: noqa: DTZ001, DTZ007
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fluxit import identify as ident
from fluxit import multiday_text
from fluxit import run as fluxit_run
from fluxit.io import SourceCollisionError
from fluxit.store import Store
from fluxit.timeline import FileClock

HZ = 10
N = 1800 * HZ                       # samples in a half hour
FMT = "%Y%m%d%H%M%S.%f"
TEMPLATE = "SITE_EC_yyyymmddHHMM_v01.csv"
UTC_OFFSET = timedelta(hours=1)


def _stamp(t: datetime) -> str:
    return t.strftime(FMT)[:-5]     # tenths of a second, as a logger writes them


def _half_hour(start: datetime, k: int, *, end_stamped: bool = True) -> list[str]:
    """One half hour of rows from ``start`` (local standard), the k-th: U
    numbers the half hour and the sample, so every row is identifiable."""
    first = 1 if end_stamped else 0
    rows = []
    for i in range(N):
        t = start + timedelta(seconds=(i + first) / HZ)
        rows.append(f"{_stamp(t)},{k + i / 1e6:.6f},0.5,0.01,{290 + k:.1f}\n")
    return rows


def _values(k: int) -> np.ndarray:
    return np.round(k + np.arange(N) / 1e6, 6)


STARTS = [datetime(2024, 9, 1, 0, 0), datetime(2024, 9, 1, 0, 30),
          datetime(2024, 9, 3, 12, 0)]


def _write_multiday(path: Path, starts=STARTS, *, end_stamped: bool = True,
                    header: bool = True) -> Path:
    lines = ['"TIMESTAMP","U","V","W","T_SONIC"\n'] if header else []
    for k, s in enumerate(starts):
        lines += _half_hour(s, k, end_stamped=end_stamped)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _write_station(root: Path, raw: list[Path] | Path, *, declared: bool = True,
                   reference: str = "end", file_duration: int | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    first = "TIMESTAMP@C" if declared else "IGNORE"
    md = root / "metadata.ini"
    md.write_text(
        "[Site]\nname = site\nlatitude = 50.3\nlongitude = 4.97\nelevation = 250\n"
        f"sampling_frequency = {HZ}\nutc_offset = +01:00\n"
        "input_timestamp = local_standard\n"
        f"input_timestamp_reference = {reference}\n"
        + (f"file_duration = {file_duration}\n" if file_duration else "") + "\n"
        "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = custom\n"
        "path_length = 125\nhpath_length = 110\nresponse_time = 20\nheight = 2.0\n\n"
        f"[profile.p]\nseparator = comma\nheader_rows = 1\n"
        f"columns = {first}, U@A, V@A, W@A, T_SONIC@A\nexpected_cols = 5\n\n"
        f"[vid.TIMESTAMP@C]\nsource_units = datetime\nformat = {FMT}\n\n"
        "[vid.U@A]\nsource_units = m/s\n\n[vid.V@A]\nsource_units = m/s\n\n"
        "[vid.W@A]\nsource_units = m/s\n\n[vid.T_SONIC@A]\nsource_units = K\n\n"
        "[metadata.defaults]\nprofile_id = p\n", encoding="utf-8")
    sources = "\n    ".join(str(r) for r in (raw if isinstance(raw, list) else [raw]))
    (root / "out").mkdir(exist_ok=True)
    ini = root / "project.ini"
    ini.write_text(
        f"[project]\nid = SITE\nversion = 0.0.1\nfile_name_template = {TEMPLATE}\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {sources}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    return ini


def _onboard(ini: Path, monkeypatch) -> Store:
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(ini.parent / "store")


def _utc(local: datetime) -> int:
    return int((local - UTC_OFFSET - datetime(1970, 1, 1)).total_seconds())


def _entries(store: Store):
    return sorted(store.manifest.file_index, key=lambda e: e.timestamp)


# ── Onboarding ──────────────────────────────────────────────────────────

def test_multiday_text_onboards_the_pieces_it_holds(tmp_path, monkeypatch):
    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_three_days.csv")
    store = _onboard(_write_station(tmp_path / "st", raw.parent), monkeypatch)
    entries = _entries(store)
    assert [e.timestamp for e in entries] == [_utc(s) for s in STARTS]
    assert all(e.n_rows == N and e.chunk_rows == [N // 6] * 6 for e in entries)
    assert {e.source_file for e in entries} == {raw.name}
    for k, e in enumerate(entries):
        got = store.read_slot(e.timestamp, 1800)
        assert np.array_equal(got["U@A"].to_numpy(), _values(k))
        assert np.all(got["T_SONIC@A"].to_numpy() == 290 + k)


def test_its_pieces_equal_the_per_slot_files_they_were_cut_from(tmp_path, monkeypatch):
    """The same half hours as three per-slot files, named by their end."""
    per_slot = tmp_path / "slots"
    for k, s in enumerate(STARTS):
        end = s + timedelta(minutes=30)
        name = TEMPLATE.replace("yyyymmddHHMM", end.strftime("%Y%m%d%H%M"))
        (per_slot / name).parent.mkdir(parents=True, exist_ok=True)
        (per_slot / name).write_text('"TIMESTAMP","U","V","W","T_SONIC"\n'
                                     + "".join(_half_hour(s, k)), encoding="utf-8")
    a = _onboard(_write_station(tmp_path / "a", per_slot), monkeypatch)
    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_three_days.csv")
    b = _onboard(_write_station(tmp_path / "b", raw.parent), monkeypatch)
    ea, eb = _entries(a), _entries(b)
    assert [(e.timestamp, e.n_rows, e.chunk_rows) for e in ea] == \
        [(e.timestamp, e.n_rows, e.chunk_rows) for e in eb]
    for x, y in zip(ea, eb):
        pd.testing.assert_frame_equal(a.read_slot(x.timestamp, 1800),
                                      b.read_slot(y.timestamp, 1800))


def test_the_reference_decides_the_piece_of_a_stamp_on_a_boundary(tmp_path, monkeypatch):
    """Start-stamped samples (00:00:00.0 .. 00:29:59.9): under ``start`` each
    half hour is one piece; under ``end`` its first sample closes the piece
    before it."""
    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_three_days.csv", end_stamped=False)
    s = _onboard(_write_station(tmp_path / "start", raw.parent, reference="start"),
                 monkeypatch)
    assert [(e.timestamp, e.n_rows) for e in _entries(s)] == [(_utc(t), N) for t in STARTS]
    e = _onboard(_write_station(tmp_path / "end", raw.parent, reference="end"), monkeypatch)
    got = {x.timestamp: x.n_rows for x in _entries(e)}
    half = 1800
    a, b, c = (_utc(t) for t in STARTS)
    assert got == {a - half: 1,          # 00:00:00.0, alone before midnight's piece
                   a: N,                 # 00:00:00.1 .. 00:29:59.9 and 00:30:00.0
                   b: N - 1,             # 00:30:00.1 .. 00:59:59.9
                   c - half: 1,          # 12:00:00.0
                   c: N - 1}


@pytest.mark.parametrize("name", ["SITE_EC_202409011200_v01.csv", "SITE_EC_three_days.csv"])
def test_it_is_refused_with_the_reason_when_its_profile_declares_no_stamps(
        tmp_path, monkeypatch, caplog, name):
    """Whether or not a template reads its name, the file is not laid into
    one slot: the error says it holds several days and what to declare."""
    raw = _write_multiday(tmp_path / "raw" / name)
    caplog.set_level(logging.INFO, logger="fluxit")
    store = _onboard(_write_station(tmp_path / "st", raw.parent, declared=False), monkeypatch)
    assert store.manifest.file_index == []
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(name in m and "several days" in m and "TIMESTAMP@<handle>" in m
               and FMT in m for m in errors), errors


def test_per_slot_text_with_a_stamp_column_is_still_placed_by_its_name(tmp_path, monkeypatch):
    """One half hour, named by its end: the name places it and the rows are
    laid by count, as before; its stamps span half an hour, not days."""
    s = STARTS[0]
    name = TEMPLATE.replace("yyyymmddHHMM", "202409010030")
    raw = tmp_path / "raw" / name
    raw.parent.mkdir(parents=True)
    raw.write_text('"TIMESTAMP","U","V","W","T_SONIC"\n' + "".join(_half_hour(s, 0)),
                   encoding="utf-8")
    store = _onboard(_write_station(tmp_path / "st", raw.parent), monkeypatch)
    (e,) = _entries(store)
    assert e.timestamp == _utc(s) and e.n_rows == N and e.chunk_rows == [N // 6] * 6


def test_two_multiday_files_of_one_name_are_refused(tmp_path, monkeypatch):
    a = _write_multiday(tmp_path / "raw" / "2024" / "SITE_EC_days.csv")
    _write_multiday(tmp_path / "raw" / "2025" / "SITE_EC_days.csv",
                    [s.replace(year=2025) for s in STARTS])
    with pytest.raises(SourceCollisionError):
        _onboard(_write_station(tmp_path / "st", a.parent.parent), monkeypatch)


def test_stamps_going_back_in_time_are_refused(tmp_path, monkeypatch, caplog):
    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_days.csv",
                          [STARTS[1], STARTS[0], STARTS[2]])
    caplog.set_level(logging.INFO, logger="fluxit")
    store = _onboard(_write_station(tmp_path / "st", raw.parent), monkeypatch)
    assert store.manifest.file_index == []
    assert any("go back in time" in r.getMessage() for r in caplog.records)


def test_rows_whose_stamp_does_not_read_are_left_out_and_said(tmp_path, monkeypatch, caplog):
    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_days.csv")
    lines = raw.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[100] = "NaN" + lines[100][lines[100].index(","):]
    raw.write_text("".join(lines), encoding="utf-8")
    caplog.set_level(logging.INFO, logger="fluxit")
    store = _onboard(_write_station(tmp_path / "st", raw.parent), monkeypatch)
    entries = _entries(store)
    assert [e.n_rows for e in entries] == [N - 1, N, N]
    assert any("does not read" in r.getMessage() for r in caplog.records)


def test_quoted_iso_stamps_and_a_four_line_header_are_read(tmp_path, monkeypatch):
    """TOA5-style text: four header lines, the stamp quoted ISO. (The
    per-slot reader cannot take an ISO stamp column; the pieces read it as
    text.)"""
    p = tmp_path / "raw" / "TOA5_site.ts_data.dat"
    lines = ['"TOA5","logger","CR3000","1","x","y","z","ts_data"\n',
             '"TIMESTAMP","Ux","Uy","Uz","Ts"\n', '"TS","m/s","m/s","m/s","C"\n',
             '"","Smp","Smp","Smp","Smp"\n']
    for k, s in enumerate(STARTS):
        for row in _half_hour(s, k):
            stamp, rest = row.split(",", 1)
            t = datetime.strptime(stamp, FMT)
            lines.append(f'"{t:%Y-%m-%d %H:%M:%S}.{t.microsecond // 100000}",{rest}')
    p.parent.mkdir(parents=True)
    p.write_text("".join(lines), encoding="utf-8")
    ini = _write_station(tmp_path / "st", p.parent)
    md = ini.parent / "metadata.ini"
    md.write_text(md.read_text(encoding="utf-8")
                  .replace("header_rows = 1", "header_rows = 4")
                  .replace(f"format = {FMT}", "format = %Y-%m-%d %H:%M:%S.%f"),
                  encoding="utf-8")
    # The template need not read the name, but its extension is what is listed.
    ini.write_text(ini.read_text(encoding="utf-8")
                   .replace(TEMPLATE, "TOA5_yyyymmdd_HHMM.dat"), encoding="utf-8")
    store = _onboard(ini, monkeypatch)
    entries = _entries(store)
    assert [(e.timestamp, e.n_rows) for e in entries] == [(_utc(s), N) for s in STARTS]
    assert np.array_equal(store.read_slot(entries[2].timestamp, 1800)["U@A"].to_numpy(),
                          _values(2))


# ── The pieces, the span ────────────────────────────────────────────────

def _clock(reference: str = "end") -> FileClock:
    return FileClock.single({"Site.utc_offset": "+01:00",
                             "Site.input_timestamp": "local_standard",
                             "Site.input_timestamp_reference": reference,
                             "file_name_template": TEMPLATE})


def _column() -> multiday_text.StampColumn:
    return multiday_text.StampColumn("TIMESTAMP@C", 0, FMT, ",", 1, "utf-8", 5)


def test_piece_starts_are_exactly_the_pieces_that_hold_samples(tmp_path):
    """Gaps of every length, against the brute-force answer from every stamp."""
    rng = np.random.default_rng(7)
    t0 = datetime(2024, 9, 1)
    keep = sorted(rng.choice(np.arange(0, 4 * 48), size=23, replace=False))
    lines = ['"TIMESTAMP","U","V","W","T_SONIC"\n']
    stamps = []
    for k in keep:                   # 30 s of 10 Hz at a random place in piece k
        base = t0 + timedelta(minutes=30 * int(k), seconds=int(rng.integers(0, 1700)))
        for i in range(300):
            t = base + timedelta(seconds=(i + 1) / HZ)
            stamps.append(t)
            lines.append(f"{_stamp(t)},1,2,3,290\n")
    p = tmp_path / "gaps.csv"
    p.write_text("".join(lines), encoding="utf-8")
    sp = multiday_text.span(p, _column())
    assert sp is not None and sp.seconds > multiday_text.MULTIDAY_SPAN_SECONDS
    got = multiday_text.piece_starts(p, sp, _clock(), 1800)
    want = sorted({(_utc(t) * 10**9 - 1) // (1800 * 10**9) * 1800 for t in stamps})
    assert got == want


def test_a_day_file_with_a_few_samples_too_many_stays_one_file(tmp_path):
    t0 = datetime(2024, 9, 1)
    rows = [f"{_stamp(t0 + timedelta(seconds=(i + 1) / HZ))},1,2,3,290\n" for i in range(50)]
    late = t0 + timedelta(days=1, seconds=0.3)       # 3 samples past midnight
    rows.append(f"{_stamp(late)},1,2,3,290\n")
    p = tmp_path / "day.csv"
    p.write_text('"TIMESTAMP","U","V","W","T_SONIC"\n' + "".join(rows), encoding="utf-8")
    assert multiday_text.span(p, _column()).seconds > 86400
    assert multiday_text.multiday(p, [_column()]) is None


def test_identify_draws_the_multiday_line_where_onboarding_does():
    assert ident._MULTIDAY_SPAN.total_seconds() == multiday_text.MULTIDAY_SPAN_SECONDS


# ── identify, preflight ─────────────────────────────────────────────────

def test_identify_names_multiday_text_readable_with_its_stamps_format(tmp_path):
    p = _write_multiday(tmp_path / "SITE_EC_three_days.csv")
    f = ident.identify_file(p)
    assert f.kind == "text-multiday"
    assert [r.readable for r in f.roles] == [True]
    assert f.details["time_column"] == "TIMESTAMP" and f.details["time_format"] == FMT
    assert "TIMESTAMP@<handle>" in f.roles[0].how and FMT in f.roles[0].how
    r = ident.identify([tmp_path])
    (cand,) = r.groups["raw"]
    assert cand.kind == "text-multiday" and cand.readable
    assert cand.ini["io.raw_data_dir"] == [str(tmp_path)]
    assert any("own time stamps" in n for n in cand.notes)


def test_preflight_places_multiday_text_by_its_stamps_or_names_the_refusal(tmp_path):
    from fluxit.config import (
        build_syscfg_from_cfg,
        load_project_settings,
        normalize_cfg,
    )
    from fluxit.metadata import (
        build_md_index,
        load_metadata_base_ini,
        load_metadata_changes,
        load_metadata_types,
    )
    from fluxit.preflight import run_preflight

    raw = _write_multiday(tmp_path / "raw" / "SITE_EC_three_days.csv")
    for declared in (True, False):
        ini = _write_station(tmp_path / f"st{declared}", raw.parent, declared=declared)
        cfg = normalize_cfg(load_project_settings(str(ini)), str(ini))
        cfg["__ini_path__"] = str(ini)
        md_index = build_md_index(load_metadata_base_ini(str(ini.parent / "metadata.ini")),
                                  load_metadata_changes(None, ini.parent, "wide"),
                                  load_metadata_types(None, ini.parent))
        syscfg = build_syscfg_from_cfg(cfg, str(ini))
        rep = run_preflight(cfg, md_index, syscfg)
        (facts,) = rep.files
        kinds = [f.kind for f in rep.findings if raw.name in f.files]
        if declared:
            assert "several days" in facts.note and kinds == []
        else:
            assert kinds == ["multiday_text"]

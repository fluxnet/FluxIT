"""Scrape and onboard over a set of sources, on real archives.

The bench's ``ghg-week`` (one week of LI-COR SMARTFlux archives from
Kronenhof, the test data's ``bench`` sets, ``tests/testdata.py``) is copied --
six archives of it -- into a scratch folder and never touched in place. The
three older copies get another canopy height, so the union of the two halves
holds two metadata states and the scrape has a transition to write.

What is pinned: a set of folders scrapes to the bytes a flat folder holding
their union scrapes to; adding the older half second moves the base to the
oldest archive and makes the former base's differing keys the first change;
onboarding over the set re-reads exactly the files whose resolved metadata
changed; a name held twice is refused with both paths; and an INI with one
``raw_data_dir`` reads as it always did. Skipped where the bench is absent.
"""
from __future__ import annotations

import logging
import re
import shutil
import sys
import zipfile
from pathlib import Path

import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.build_metadata_timeline import (
    _flat_from_ini_text,
    _is_telemetry_key,
    load_timeline_files,
    scrape_ghg_folder,
)
from fluxit.build_metadata_timeline import (
    main as timeline_main,
)
from fluxit.config import build_syscfg_from_cfg, load_project_settings
from fluxit.io import SourceCollisionError
from fluxit.metadata import md_effective_at
from fluxit.store import Store

_BENCH = testdata.bench()
_WEEK = _BENCH / "ghg-week" / "data"

pytestmark = pytest.mark.skipif(
    not _WEEK.is_dir(), reason=f"the test bench is absent: {_WEEK} is not a folder")

_N_OLD, _N_NEW = 3, 3
_OLD_CANOPY = "0.3"          # the week's own is 0.2 (Agroflux, April 2025)


def _with_canopy(src: Path, dst: Path, canopy: str) -> None:
    """Copy an archive, its EC ``.metadata`` member saying another canopy height."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info)
            if info.filename.endswith(".metadata") and not info.filename.endswith("-biomet.metadata"):
                text, n = re.subn(r"(?m)^canopy_height=[^\r\n]*", f"canopy_height={canopy}",
                                  data.decode("utf-8"), count=1)
                assert n == 1, src.name
                data = text.encode("utf-8")
            zout.writestr(info, data)


@pytest.fixture(scope="module")
def pool(tmp_path_factory) -> dict:
    """The six archives, prepared once: the older half with its canopy changed."""
    root = tmp_path_factory.mktemp("ghg_week_pool")
    archives = sorted(_WEEK.glob("*.ghg"))[: _N_OLD + _N_NEW]
    old, new = archives[:_N_OLD], archives[_N_OLD:]
    for a in old:
        _with_canopy(a, root / a.name, _OLD_CANOPY)
    for a in new:
        shutil.copy2(a, root / a.name)
    return {"root": root, "old": [a.name for a in old], "new": [a.name for a in new]}


def _place(pool: dict, folder: Path, names) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copy2(pool["root"] / n, folder / n)
    return folder


@pytest.fixture
def layout(pool, tmp_path) -> dict:
    """flat/ holds all six; A/ the older half; B/ the newer half, its last
    archive in B/sub/."""
    flat = _place(pool, tmp_path / "flat", pool["old"] + pool["new"])
    a = _place(pool, tmp_path / "A", pool["old"])
    b = _place(pool, tmp_path / "B", pool["new"][:-1])
    _place(pool, b / "sub", pool["new"][-1:])
    return {"flat": flat, "A": a, "B": b, "tmp": tmp_path, **pool}


# ── 1. The scrape over a set ─────────────────────────────────────────────

def test_two_folders_scrape_to_the_bytes_of_the_flat_folder(layout):
    flat = scrape_ghg_folder(layout["flat"])
    split = scrape_ghg_folder([layout["A"], layout["B"]])
    reordered = scrape_ghg_folder([layout["B"], layout["A"]])

    assert flat.changes_rows, "the union holds two states: the comparison covers a transition"
    assert flat.n_archives == split.n_archives == _N_OLD + _N_NEW
    for r in (split, reordered):
        assert r.base_text == flat.base_text
        assert r.changes_csv_text() == flat.changes_csv_text()


def test_the_cli_takes_several_sources_and_writes_the_same_files(layout):
    tmp = layout["tmp"]
    assert timeline_main(["--from-ghg", str(layout["flat"]), "--out-dir", str(tmp / "o_flat"),
                          "--id", "kh"]) == 0
    assert timeline_main(["--from-ghg", str(layout["A"]), "--from-ghg", str(layout["B"]),
                          "--out-dir", str(tmp / "o_repeat"), "--id", "kh"]) == 0
    assert timeline_main(["--from-ghg", str(layout["A"]), str(layout["B"]),
                          "--out-dir", str(tmp / "o_list"), "--id", "kh"]) == 0
    written = sorted(p.name for p in (tmp / "o_flat").iterdir())
    assert {"metadata_kh.ini", "metadata_changes_kh.csv"} <= set(written)
    for out in ("o_repeat", "o_list"):
        assert sorted(p.name for p in (tmp / out).iterdir()) == written
        for name in written:
            assert (tmp / out / name).read_bytes() == (tmp / "o_flat" / name).read_bytes(), name


def test_adding_the_older_half_second_moves_the_base_to_the_oldest_archive(layout):
    newer = scrape_ghg_folder(layout["B"])
    both = scrape_ghg_folder([layout["B"], layout["A"]])
    flat = scrape_ghg_folder(layout["flat"])

    assert newer.changes_rows == []
    assert both.base_text == flat.base_text
    assert both.state_files[0][1] == layout["old"][0]
    old_base, new_base = _flat_from_ini_text(both.base_text), _flat_from_ini_text(newer.base_text)
    assert old_base["Site.canopy_height"] == _OLD_CANOPY

    # The former base, less what the scrape never compares, is the first change.
    differing = {k for k in old_base.keys() | new_base.keys()
                 if old_base.get(k) != new_base.get(k) and not _is_telemetry_key(k)}
    first = both.changes_rows[0]
    changed = {k for k, v in first.items() if k != "timestamp_utc" and str(v) != ""}
    assert changed == differing
    assert {k: str(first[k]) for k in changed} == {k: new_base[k] for k in changed}
    assert float(first["Site.canopy_height"]) == pytest.approx(0.2)
    # ... dated at the first archive of the newer half (its name ends the file).
    md = load_timeline_files(*_write_pair(both, layout["tmp"] / "pair"))
    assert md_effective_at(md, _utc(first["timestamp_utc"]))["Site.canopy_height"] in ("0.2", 0.2)


# ── 2. Onboarding over the set ───────────────────────────────────────────

def _utc(stamp: str) -> int:
    import pandas as pd
    return int(pd.Timestamp(stamp, tz="UTC").value // 10**9)


def _write_pair(result, folder: Path) -> tuple[Path, Path | None]:
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / "metadata.ini"
    base.write_text(result.base_text, encoding="utf-8")
    changes = None
    if result.changes_rows:
        changes = folder / "changes.csv"
        changes.write_text(result.changes_csv_text(), encoding="utf-8")
    return base, changes


def _project(tmp: Path, name: str, sources: list[Path], result, store: Path | None) -> Path:
    base, changes = _write_pair(result, tmp / f"md_{name}")
    raw = "\n    ".join(str(s) for s in sources)
    chg = f"changes.path = {changes}\nchanges.format = wide\n" if changes else ""
    store_line = f"store_dir = {store}\n" if store else ""
    ini = tmp / f"project_{name}.ini"
    ini.write_text(
        "[project]\nid = KH\nversion = 0\n\n"
        # The scraped week declares SA_DIAG without a rule for its sonic
        # (validation's diag-rule-missing); that is the user's to give and
        # beside the point here.
        f"[metadata]\nbase_file = {base}\n{chg}validation = warn\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {tmp / 'out'}\n{store_line}"
        "missing_values = NaN\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n",
        encoding="utf-8")
    return ini


def _onboard(monkeypatch, ini: Path, *extra: str) -> None:
    monkeypatch.setattr(sys, "argv",
                        ["python", "onboard", "ec", "--project-settings", str(ini), *extra])
    fluxit_run.main()


_SUMMARY = re.compile(r"Onboarding (\d+) file\(s\): (\d+) new, (\d+) changed, (\d+) unchanged "
                      r"but re-read under new metadata \((\d+) skipped\)")
_RESTATED = re.compile(r"File (\S+) is unchanged but its metadata is not")


def _counts(caplog) -> dict:
    (m,) = [_SUMMARY.search(r.getMessage()) for r in caplog.records
            if _SUMMARY.search(r.getMessage())]
    total, new, changed, restated, skipped = map(int, m.groups())
    assert total == new + changed + restated
    names = {_RESTATED.search(r.getMessage()).group(1) for r in caplog.records
             if _RESTATED.search(r.getMessage())}
    return {"new": new, "changed": changed, "restated": restated, "skipped": skipped,
            "restated_names": names}


def test_adding_the_older_half_second_re_reads_only_what_its_metadata_changed(
        layout, monkeypatch, caplog):
    tmp, store_dir = layout["tmp"], layout["tmp"] / "store"
    newer = scrape_ghg_folder(layout["B"])
    _onboard(monkeypatch, _project(tmp, "newer", [layout["B"]], newer, store_dir))
    before = {e.source_file: e.timestamp for e in Store.open(store_dir).manifest.file_index}
    assert sorted(before) == sorted(layout["new"])

    both = scrape_ghg_folder([layout["B"], layout["A"]])
    md_before = load_timeline_files(*_write_pair(newer, tmp / "cmp_newer"))
    md_after = load_timeline_files(*_write_pair(both, tmp / "cmp_both"))
    expected = {name for name, ts in before.items()
                if md_effective_at(md_before, ts) != md_effective_at(md_after, ts)}

    caplog.clear()
    # The names of the files re-read are logged at DEBUG.
    with caplog.at_level(logging.DEBUG, logger="fluxit"):
        _onboard(monkeypatch, _project(tmp, "both", [layout["B"], layout["A"]], both, store_dir),
                 "--log-level", "debug")
    got = _counts(caplog)
    assert got["new"] == _N_OLD and got["changed"] == 0
    assert got["restated_names"] == expected
    assert got["restated"] == len(expected) and got["skipped"] == _N_NEW - len(expected)
    index = Store.open(store_dir).manifest.file_index
    assert sorted(e.source_file for e in index) == sorted(layout["old"] + layout["new"])


def test_adding_the_newer_half_second_reads_only_the_new_files(layout, monkeypatch, caplog):
    tmp, store_dir = layout["tmp"], layout["tmp"] / "store"
    older = scrape_ghg_folder(layout["A"])
    _onboard(monkeypatch, _project(tmp, "older", [layout["A"]], older, store_dir))

    both = scrape_ghg_folder([layout["A"], layout["B"]])
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="fluxit"):
        _onboard(monkeypatch, _project(tmp, "both", [layout["A"], layout["B"]], both, store_dir))
    got = _counts(caplog)
    assert (got["new"], got["changed"], got["restated"], got["skipped"]) == (_N_NEW, 0, 0, _N_OLD)


def test_onboarding_two_folders_stores_what_the_flat_folder_stores(layout, monkeypatch):
    tmp = layout["tmp"]
    flat = scrape_ghg_folder(layout["flat"])
    _onboard(monkeypatch, _project(tmp, "flat", [layout["flat"]], flat, tmp / "s_flat"))
    _onboard(monkeypatch, _project(tmp, "split", [layout["A"], layout["B"]], flat, tmp / "s_split"))
    one, two = Store.open(tmp / "s_flat"), Store.open(tmp / "s_split")
    assert one.onboarded_files() == two.onboarded_files()
    assert [(e.source_file, e.timestamp, e.n_rows) for e in one.manifest.file_index] \
        == [(e.source_file, e.timestamp, e.n_rows) for e in two.manifest.file_index]
    for e1, e2 in zip(one.manifest.file_index, two.manifest.file_index):
        assert one.read_file(e1).equals(two.read_file(e2)), e1.source_file


# ── 3. A name held twice ─────────────────────────────────────────────────

def test_a_name_in_two_sources_is_an_error_naming_both(layout, monkeypatch):
    twin = layout["new"][0]
    _place(layout, layout["A"] / "copies", [twin])
    in_a, in_b = layout["A"] / "copies" / twin, layout["B"] / twin

    with pytest.raises(SourceCollisionError) as scrape_err:
        scrape_ghg_folder([layout["A"], layout["B"]])
    assert str(in_a) in str(scrape_err.value) and str(in_b) in str(scrape_err.value)

    flat = scrape_ghg_folder(layout["flat"])
    ini = _project(layout["tmp"], "twins", [layout["A"], layout["B"]], flat,
                   layout["tmp"] / "s_twins")
    with pytest.raises(SourceCollisionError) as onboard_err:
        _onboard(monkeypatch, ini)
    assert str(in_a) in str(onboard_err.value) and str(in_b) in str(onboard_err.value)
    store = layout["tmp"] / "s_twins"
    assert not (store / "manifest.json").exists() or not Store.open(store).onboarded_files()


# ── 4. One raw_data_dir reads as it always did ───────────────────────────

def test_a_single_dir_ini_is_read_as_before(layout, monkeypatch, caplog):
    tmp = layout["tmp"]
    flat = scrape_ghg_folder(layout["flat"])
    ini = _project(tmp, "single", [layout["flat"]], flat, store=None)
    syscfg = build_syscfg_from_cfg(load_project_settings(str(ini)), str(ini))
    assert syscfg.input_dir == layout["flat"].resolve()
    assert syscfg.sources == (syscfg.input_dir,)
    # The default store, beside the folder, as {raw_data_dir}.fluxit.
    assert syscfg.store_dir == layout["flat"].resolve().parent / "flat.fluxit"

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="fluxit"):
        _onboard(monkeypatch, ini)
    store = Store.open(syscfg.store_dir)
    assert sorted(store.onboarded_files()) == sorted(layout["old"] + layout["new"])
    assert store.manifest.source_raw_dir == str(layout["flat"].resolve())
    assert "Input directory resolved to: " + str(layout["flat"].resolve()) in caplog.text

"""Onboarding over a set of sources: ``io.raw_data_dir`` takes several.

One source per line, each a folder (walked recursively) or a single file.
The files read are those one folder holding the union would list;
onboarding stays incremental over the set; a bare file name that a run
would read twice is an error naming both paths, because the store knows a
file by its bare name and the second would silently replace the first. With
several sources the store has no default location. One line reads exactly as
the key always read.

Synthetic data; ``test_several_sources_bench.py`` repeats the substance on
the bench's real archives.
"""
from __future__ import annotations

import logging
import pathlib
import sys
from types import SimpleNamespace

import pytest

from fluxit import run as fluxit_run
from fluxit.config import build_syscfg_from_cfg, load_project_settings, raw_data_entries
from fluxit.io import SourceCollisionError, find_source_files
from fluxit.store import Store
from fluxit.timeline import check_raw_name_collisions

# ── config: io.raw_data_dir and the store ────────────────────────────────

def test_one_line_is_one_entry_and_continuation_lines_are_more():
    assert raw_data_entries("D:/site/2021") == ["D:/site/2021"]
    assert raw_data_entries("D:/a, b;c") == ["D:/a, b;c"]        # commas are path characters
    assert raw_data_entries("D:/a\nE:/b\n\n  F:/c.ghg  ") == ["D:/a", "E:/b", "F:/c.ghg"]
    assert raw_data_entries(None) == [] and raw_data_entries("") == []


def _ini(tmp_path, raw_lines: list[str], store: str | None = None) -> pathlib.Path:
    raw = "\n    ".join(raw_lines)
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = T\n\n"
        f"[io]\nraw_data_dir = {raw}   ; the raw data\n"
        f"output_dir = {tmp_path / 'out'}\n"
        + (f"store_dir = {store}\n" if store else ""),
        encoding="utf-8")
    return ini


def _syscfg(ini: pathlib.Path):
    return build_syscfg_from_cfg(load_project_settings(str(ini)), str(ini))


def test_one_raw_data_dir_reads_as_it_always_did(tmp_path):
    (tmp_path / "raw").mkdir()
    s = _syscfg(_ini(tmp_path, ["raw"]))
    assert s.input_dir == (tmp_path / "raw").resolve()
    assert s.sources == (s.input_dir,)
    assert s.store_dir == tmp_path.resolve() / "raw.fluxit"

    with pytest.raises(ValueError, match=r"^Missing or invalid \[io\]\.raw_data_dir in INI\.$"):
        _syscfg(_ini(tmp_path, ["nowhere"]))


def test_several_entries_one_per_line_folders_and_files(tmp_path):
    for d in ("y2021", "y2022"):
        (tmp_path / d).mkdir()
    (tmp_path / "late.ghg").write_bytes(b"")
    s = _syscfg(_ini(tmp_path, ["y2022", str(tmp_path / "y2021"), "late.ghg"],
                     store=str(tmp_path / "site.fluxit")))
    assert s.sources == tuple((tmp_path / n).resolve() for n in ("y2022", "y2021", "late.ghg"))
    assert s.input_dir == s.sources[0]
    assert s.store_dir == (tmp_path / "site.fluxit").resolve()


def test_several_entries_need_a_store_dir(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    with pytest.raises(ValueError, match=r"store_dir.*no default") as err:
        _syscfg(_ini(tmp_path, ["a", "b"]))
    # ... and say which one keeps the store a one-source run used.
    assert str(tmp_path.resolve() / "a.fluxit") in str(err.value)


def test_a_missing_entry_is_named(tmp_path):
    (tmp_path / "a").mkdir()
    with pytest.raises(ValueError, match="do not exist") as err:
        _syscfg(_ini(tmp_path, ["a", "gone"], store=str(tmp_path / "s")))
    assert str((tmp_path / "gone").resolve()) in str(err.value)


# ── the names a run reads ────────────────────────────────────────────────

def test_only_names_the_run_reads_may_not_repeat(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "README.txt").write_text("notes\n", encoding="utf-8")
        (tmp_path / d / "desktop.ini").write_text("[x]\n", encoding="utf-8")
    files = find_source_files([tmp_path / "a", tmp_path / "b"])
    clock = SimpleNamespace(reads_name=lambda name: name.endswith(".csv"))
    check_raw_name_collisions(files, clock)          # nothing a template reads repeats

    (tmp_path / "a" / "20250101_0000_test.csv").write_text("1\n", encoding="utf-8")
    (tmp_path / "b" / "20250101_0000_test.csv").write_text("1\n", encoding="utf-8")
    files = find_source_files([tmp_path / "a", tmp_path / "b"])
    with pytest.raises(SourceCollisionError, match="20250101_0000_test.csv"):
        check_raw_name_collisions(files, clock)


# ── onboarding ───────────────────────────────────────────────────────────

_MD = """[Site]
latitude = 48.476
longitude = 2.780
sampling_frequency = 0.00111
utc_offset = +00:00
input_timestamp = local_standard
input_timestamp_reference = start

[instrument.main]
id = main
type = anemometer
model = custom
path_length = 125
hpath_length = 110
response_time = 20
height = 3.0

[profile.test]
separator = comma
header_rows = 0
columns = U@main, V@main, W@main
expected_cols = 3

[vid.U@main]
source_units = m/s

[vid.V@main]
source_units = m/s

[vid.W@main]
source_units = m/s

[metadata.defaults]
profile_id = test
"""


@pytest.fixture
def site(tmp_path, monkeypatch):
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store = tmp_path / "store"

    def add(folder: str, stamp: str):
        d = tmp_path / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / f"20250101_{stamp}_test.csv").write_text("1,2,0.10\n3,4,-0.05\n",
                                                      encoding="utf-8")

    def onboard(*sources: str, store_dir=store):
        raw = "\n    ".join(str(tmp_path / s) for s in sources)
        ini = tmp_path / "project.ini"
        ini.write_text(
            "[project]\nid = TEST\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {tmp_path / 'out'}\n"
            + (f"store_dir = {store_dir}\n" if store_dir else "")
            + "\n[time]\nslot_minutes = 30\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n[units]\nenabled = true\n",
            encoding="utf-8")
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", "ec", "--project-settings", str(ini)])
        fluxit_run.main()

    return SimpleNamespace(add=add, onboard=onboard, store=store, root=tmp_path)


def _summary(caplog) -> str:
    return next(r.getMessage() for r in caplog.records
                if r.getMessage().startswith(("Onboarding ", "Nothing to onboard")))


def test_onboarding_reads_every_source_and_skips_what_it_has(site, caplog):
    site.add("y1", "0000")
    site.add("y1/sub", "0030")
    site.add("y2", "0100")
    site.add("loose", "0130")
    site.onboard("y1")
    assert sorted(Store.open(site.store).onboarded_files()) == [
        "20250101_0000_test.csv", "20250101_0030_test.csv"]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="fluxit"):
        site.onboard("y1", "y2", "loose/20250101_0130_test.csv")
    assert "2 new, 0 changed, 0 unchanged but re-read under new metadata (2 skipped)" \
        in _summary(caplog)
    store = Store.open(site.store)
    assert len(store.onboarded_files()) == 4
    assert store.manifest.source_raw_dir == str((site.root / "y1").resolve())


def test_onboarding_refuses_a_name_in_two_sources(site):
    site.add("y1", "0000")
    site.add("y2/copy", "0000")
    with pytest.raises(SourceCollisionError) as err:
        site.onboard("y1", "y2")
    for folder in ("y1", "y2/copy"):
        assert str((site.root / folder).resolve() / "20250101_0000_test.csv") in str(err.value)


def test_onboarding_several_sources_without_a_store_dir_is_refused(site):
    site.add("y1", "0000")
    site.add("y2", "0030")
    with pytest.raises(ValueError, match="store_dir"):
        site.onboard("y1", "y2", store_dir=None)

"""``process`` parses the store's manifest a fixed number of times, not once per slot.

The slot loader opened the store for every slot, and opening parses
``manifest.json``: on a one-year record that was 37 % of the run, growing with
the square of the record (docs/evidence/2026-09-21-five-minute-chunks-cost.md,
section 3). Here the same project is processed with two files and with six,
and the number of parses must not follow the number of slots.
"""

from pathlib import Path

import pandas as pd
from test_run_from_store import _run_main, _write_metadata_ini, _write_project_ini

from fluxit import store as fluxit_store


def _process_counting_parses(monkeypatch, tmp_path: Path, n_files: int) -> tuple[int, int]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    for i in range(n_files):
        hh, mm = divmod(30 * i, 60)
        (raw_dir / f"20250101_{hh:02d}{mm:02d}_test.csv").write_text(
            f"1,2,0.1{i}\n3,4,-0.0{i}\n", encoding="utf-8")
    metadata_ini = tmp_path / "metadata.ini"
    _write_metadata_ini(metadata_ini)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    ini = tmp_path / "project.ini"
    _write_project_ini(ini, metadata_ini, raw_dir, out_dir, tmp_path / "store")
    _run_main(monkeypatch, ["python", "onboard", "--project-settings", str(ini)])

    parses = []
    load = fluxit_store.Manifest.load.__func__

    def counting(cls, path):
        parses.append(path)
        return load(cls, path)

    monkeypatch.setattr(fluxit_store.Manifest, "load", classmethod(counting))
    _run_main(monkeypatch, ["python", "process", "--project-settings", str(ini)])
    out = pd.read_csv(out_dir / "fluxit__TEST__output.csv")
    return len(parses), int((out["status"] == "ok").sum())


def test_manifest_parses_do_not_follow_the_number_of_slots(monkeypatch, tmp_path):
    few, ok_few = _process_counting_parses(monkeypatch, tmp_path / "two", 2)
    many, ok_many = _process_counting_parses(monkeypatch, tmp_path / "six", 6)
    assert (ok_few, ok_many) == (2, 6)
    assert many == few


def test_a_store_rewritten_in_the_same_process_is_read_afresh(monkeypatch, tmp_path):
    # Two different stores processed back to back in one process: the second
    # must not be served the first one's manifest.
    _, ok_a = _process_counting_parses(monkeypatch, tmp_path / "a", 2)
    _, ok_b = _process_counting_parses(monkeypatch, tmp_path / "b", 3)
    assert (ok_a, ok_b) == (2, 3)

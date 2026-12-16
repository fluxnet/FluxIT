"""End-to-end proof that processing from the store matches processing
from raw files for a config with NO store-requiring feature (spectral
corrections off). This is the contract behind the store un-gating: an
explicitly configured, existing store is the data source for any
method, and yields the same output as streaming the raw files.

Also covers the onboard progress log line that host UIs scrape.
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

from fluxit import run as fluxit_run


def _write_metadata_ini(path: Path) -> None:
    path.write_text(
        "[Site]\n"
        "latitude = 48.476\n"
        "longitude = 2.780\n"
        "sampling_frequency = 0.00111\n"  # 2 samples / 1800 s
        "utc_offset = +00:00\n"
        "input_timestamp = utc\n"
        "input_timestamp_reference = start\n\n"
        "[instrument.main]\n"
        "id = main\n"
        "type = anemometer\n"
        "model = custom\npath_length = 125\nhpath_length = 110\nresponse_time = 20\n\n"
        "[profile.test]\n"
        "separator = comma\n"
        "header_rows = 0\n"
        "columns = U@main, V@main, W@main\n"
        "expected_cols = 3\n\n"
        "[vid.U@main]\nsource_units = m/s\n\n"
        "[vid.V@main]\nsource_units = m/s\n\n"
        "[vid.W@main]\nsource_units = m/s\n\n"
        "[metadata.defaults]\nprofile_id = test\n",
        encoding="utf-8",
    )


def _write_project_ini(path: Path, metadata_ini: Path, raw_dir: Path,
                       out_dir: Path, store_dir: Path | None) -> None:
    store_section = f"store_dir = {store_dir}\n" if store_dir else ""
    path.write_text(
        "[project]\n"
        "id = TEST\n"
        "version = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        "[metadata]\n"
        f"base_file = {metadata_ini}\n\n"
        "[io]\n"
        f"raw_data_dir = {raw_dir}\n"
        f"output_dir = {out_dir}\n"
        f"{store_section}\n"
        "[time]\n"
        "slot_minutes = 30\n"
        "input_timezone = UTC\n\n"
        "[runtime]\n"
        "num_workers = 1\n"
        "retries = 1\n\n"
        # Units stay enabled: the store holds SI-harmonized data and its
        # reader labels columns SI unconditionally, so enabled=false would
        # compare mislabeled units (raw: dimensionless vs store: SI) even
        # though values match. Real deployments run with units enabled.
        "[units]\n"
        "enabled = true\n\n"
        "[output]\n"
        "dynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8",
    )


class _InlineFuture:
    def __init__(self, fn, *args, **kwargs):
        try:
            self._result = fn(*args, **kwargs)
            self._exc = None
        except Exception as e:
            self._result = None
            self._exc = e

    def result(self):
        if self._exc:
            raise self._exc
        return self._result


class _InlineExecutor:
    def __init__(self, *args, **kwargs):
        # Emulate the real executor: run the initializer once, with initargs.
        # slot_task reads run-constant shared state from worker globals set
        # there, so skipping this would not exercise the production path.
        init = kwargs.get("initializer")
        if init is not None:
            init(*kwargs.get("initargs", ()))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        return _InlineFuture(fn, *args, **kwargs)


def _run_main(monkeypatch, argv: list[str]) -> None:
    monkeypatch.setattr(fluxit_run, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(fluxit_run, "as_completed", lambda futures: futures)
    monkeypatch.setattr(sys, "argv", argv)
    try:
        fluxit_run.main()
    except SystemExit as e:
        # The fixture logs wind only: with no sonic temperature no slot has
        # a flux, and a processing run exits so once its rows are written.
        assert e.code == fluxit_run.EXIT_NO_FLUX


def test_store_run_matches_raw_run(monkeypatch, tmp_path, caplog):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "20250101_0000_test.csv").write_text("1,2,0.10\n3,4,-0.05\n",
                                                    encoding="utf-8")
    (raw_dir / "20250101_0030_test.csv").write_text("5,6,0.02\n7,8,-0.03\n",
                                                    encoding="utf-8")

    metadata_ini = tmp_path / "metadata.ini"
    _write_metadata_ini(metadata_ini)

    # ── Run 1: raw streaming (no store configured) ──
    out_raw = tmp_path / "out_raw"
    out_raw.mkdir()
    ini_raw = tmp_path / "project_raw.ini"
    _write_project_ini(ini_raw, metadata_ini, raw_dir, out_raw, None)
    _run_main(monkeypatch, ["python", "--project-settings", str(ini_raw)])
    df_raw = pd.read_csv(out_raw / "fluxit__TEST__output.csv")
    assert (df_raw["status"] == "ok").all()

    # ── Onboard into a store ──
    store_dir = tmp_path / "store"
    out_store = tmp_path / "out_store"
    out_store.mkdir()
    ini_store = tmp_path / "project_store.ini"
    _write_project_ini(ini_store, metadata_ini, raw_dir, out_store,
                       store_dir)
    with caplog.at_level(logging.INFO):
        _run_main(monkeypatch, ["python", "onboard",
                                "--project-settings", str(ini_store)])
    assert (store_dir / "manifest.json").exists()
    # Progress line contract scraped by host UIs
    assert any("Progress: onboarded 2 / 2 files" in r.message
               for r in caplog.records)

    # ── Run 2: process from the store (spectral corrections off) ──
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _run_main(monkeypatch, ["python", "process",
                                "--project-settings", str(ini_store)])
    assert any("Processing from store" in r.message
               for r in caplog.records)
    df_store = pd.read_csv(out_store / "fluxit__TEST__output.csv")
    assert (df_store["status"] == "ok").all()

    # ── Outputs must be identical apart from provenance columns ──
    drop = [c for c in ("file_path", "file_hash") if c in df_raw.columns]
    pd.testing.assert_frame_equal(
        df_raw.drop(columns=drop).reset_index(drop=True),
        df_store.drop(columns=drop).reset_index(drop=True),
    )

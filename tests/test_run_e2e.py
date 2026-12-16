import sys
from pathlib import Path

import pandas as pd
import pytest

from fluxit import run as fluxit_run


def test_main_runs_end_to_end(monkeypatch, tmp_path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()
    out_dir.mkdir()

    # Minimal metadata: one profile with U, V and W (rotation needs w)
    metadata_ini = tmp_path / "metadata.ini"
    metadata_ini.write_text(
        "[Site]\n"
        "latitude = 48.476\n"
        "longitude = 2.780\n\n"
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

    # Raw data matching the template
    raw_file = raw_dir / "20250101_0000_test.csv"
    raw_file.write_text("1,2,0.10\n3,4,-0.05\n", encoding="utf-8")

    # Minimal project.ini
    project_ini = tmp_path / "project.ini"
    project_ini.write_text(
        "[project]\n"
        "id = TEST\n"
        "version = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        "[metadata]\n"
        f"base_file = {metadata_ini}\n\n"
        "[io]\n"
        f"raw_data_dir = {raw_dir}\n"
        f"output_dir = {out_dir}\n\n"
        "[time]\n"
        "slot_minutes = 30\n"
        "input_timezone = UTC\n\n"
        "[runtime]\n"
        "num_workers = 1\n"
        "retries = 1\n\n"
        "[units]\n"
        "enabled = false\n\n"
        "[output]\n"
        "dynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8",
    )

    # Inline executor to avoid spawning processes during tests
    class InlineFuture:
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

    class InlineExecutor:
        def __init__(self, *args, **kwargs):
            # Emulate the real executor: run the initializer once, with
            # initargs — slot_task reads shared state from worker globals.
            init = kwargs.get("initializer")
            if init is not None:
                init(*kwargs.get("initargs", ()))

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, *args, **kwargs):
            return InlineFuture(fn, *args, **kwargs)

    monkeypatch.setattr(fluxit_run, "ProcessPoolExecutor", InlineExecutor)
    monkeypatch.setattr(fluxit_run, "as_completed", lambda futures: futures)
    monkeypatch.setattr(sys, "argv", ["python", "--project-settings", str(project_ini)])

    # Wind only: with no sonic temperature there is no air temperature, so
    # no flux; the row is written and the run says so in its exit status.
    with pytest.raises(SystemExit) as exc:
        fluxit_run.main()
    assert exc.value.code == fluxit_run.EXIT_NO_FLUX

    out_file = out_dir / "fluxit__TEST__output.csv"
    assert out_file.exists()
    df = pd.read_csv(out_file)
    assert df.loc[0, "status"] == "ok"
    assert df.loc[0, "NO_FLUX_REASON"] == "air temperature missing"
    # With a single SA, output columns use bare names (no instrument suffix)
    assert "U" in df.columns and "V" in df.columns

"""A run in which every processed slot fails exits with a status that says
so (REPORT-001, finding 12; open since 2026-09-13). The rows still carry
the reason; the status is for the caller that only sees the status."""
from __future__ import annotations

import sys

import pandas as pd
import pytest
from test_planar_fit_e2e import (  # tests/ is on sys.path, the repo root is not
    _MD,
    _slot_csv,
)

from fluxit import run as fluxit_run


def test_a_run_whose_every_slot_fails_exits_nothing_processed(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = EX\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {tmp_path / 'store'}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        # a rotation callable that cannot be imported fails every slot
        "[raw]\ncorrect_anemometer_tilt = custom\n\n"
        "[raw.correct_anemometer_tilt]\ncustom_callable = no_such_module.nowhere:rotate\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, direction_deg=30.0 + 60.0 * i)

    monkeypatch.setattr(sys, "argv", ["python", "run", "--project-settings", str(ini)])
    with pytest.raises(SystemExit) as e:
        fluxit_run.main()
    assert e.value.code == fluxit_run.EXIT_NOTHING_PROCESSED == 3

    (path,) = out.glob("fluxit__EX__output.csv")
    df = pd.read_csv(path)
    rows = df[df["status"].isin(["ok", "error"])]
    assert len(rows) == 2 and (rows["status"] == "error").all()

"""A row with no result still carries its slot's FLUXNET timestamps.

The output contract has TIMESTAMP_START / TIMESTAMP_END on every row; a
slot that failed, was skipped or had no file wrote -9999 in both, and a
reader that timestamps with them lost the row's place in time.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import timedelta

from fluxit.config import SysCfg, normalize_cfg
from fluxit.writer import OrderedWriter, ResultRow


@dataclass
class _Slot:
    timestamp: int
    ts_label: str
    file_path: str = "/p"
    store_dir: object = None


_KEYS = ["TIMESTAMP_START", "TIMESTAMP_END", "DOY_START", "DOY_END", "FC"]


def _rows(tmp_path, utc_offset):
    cfg = normalize_cfg({"project.id": "T", "units.enabled": "false",
                         "units.output_profile": "FLUXNET"},
                        str(tmp_path / "p.ini"))
    syscfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv",
                    output_format="csv", slot_seconds=1800,
                    input_timezone="UTC", glob_pattern="*", cfg=cfg)
    writer = OrderedWriter(syscfg, [_Slot(0, "0"), _Slot(1800, "1"), _Slot(3600, "2")],
                           project_id="T", project_version="v",
                           slot_res_keys=_KEYS, utc_offset=utc_offset)
    writer.submit(ResultRow(timestamp=0, ts_label="0",
                            data={"TIMESTAMP_START": "197001010100",
                                  "TIMESTAMP_END": "197001010130",
                                  "DOY_START": 1.0417, "DOY_END": 1.0625,
                                  "FC": 1.0},
                            file_path="/p", file_hash="h", status="ok"))
    writer.submit(ResultRow(timestamp=1800, ts_label="1", data={},
                            file_path=None, file_hash=None,
                            status="error", reason="ValueError: x"))
    writer.submit(ResultRow(timestamp=3600, ts_label="2", data={},
                            file_path=None, file_hash=None,
                            status="skip", reason="not_in_store"))
    writer.close()
    with syscfg.output_path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_a_failed_or_skipped_slot_keeps_its_fluxnet_timestamps(tmp_path):
    rows = _rows(tmp_path, timedelta(hours=1))
    assert (rows[1]["TIMESTAMP_START"], rows[1]["TIMESTAMP_END"]) == (
        "197001010130", "197001010200")
    assert (rows[2]["TIMESTAMP_START"], rows[2]["TIMESTAMP_END"]) == (
        "197001010200", "197001010230")
    assert rows[1]["DOY_START"] not in ("", "-9999")
    # A result stays missing.
    assert rows[1]["FC"] == rows[2]["FC"] == "-9999"


def test_without_the_offset_the_writer_invents_no_timestamp(tmp_path):
    rows = _rows(tmp_path, None)
    assert rows[1]["TIMESTAMP_START"] == "-9999"

"""A row with no result still carries its slot's NIGHT and SW_IN_POT.

Both are the sun at the slot's midpoint over the site, never a measurement,
as TIMESTAMP_START / _END are the slot's (test_writer_slot_timestamps). A
skipped slot wrote -9999 in both, so a reader that marks the nights by
NIGHT cut every night that touched a gap in the record at the gap and lost
the nights a gap held whole (fluxit-225: Farm Eagle, whose 27 Sep and 4 Oct
are missing, showed two nights fewer and five of seven hours).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import timedelta

from fluxit.config import SysCfg, normalize_cfg
from fluxit.output_fluxnet import derive_night_swin
from fluxit.writer import OrderedWriter, ResultRow


@dataclass
class _Slot:
    timestamp: int
    ts_label: str
    file_path: str = "/p"
    store_dir: object = None


_KEYS = ["TIMESTAMP_START", "TIMESTAMP_END", "NIGHT", "SW_IN_POT", "FC"]
# 2026-09-27 00:00 and 12:00 UTC: midnight and midday at 0 deg longitude.
_MIDNIGHT, _NOON = 1_790_467_200, 1_790_510_400
_SITE = (42.0, 0.0)


def _rows(tmp_path, position):
    cfg = normalize_cfg({"project.id": "T", "units.enabled": "false",
                         "units.output_profile": "FLUXNET"},
                        str(tmp_path / "p.ini"))
    syscfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv",
                    output_format="csv", slot_seconds=1800,
                    input_timezone="UTC", glob_pattern="*", cfg=cfg)
    slots = [_Slot(_MIDNIGHT, "0"), _Slot(_MIDNIGHT + 1800, "1"), _Slot(_NOON, "2")]
    writer = OrderedWriter(syscfg, slots, project_id="T", project_version="v",
                           slot_res_keys=_KEYS, utc_offset=timedelta(0), position=position)
    writer.submit(ResultRow(timestamp=_MIDNIGHT, ts_label="0",
                            data={"NIGHT": 1, "SW_IN_POT": 0.0, "FC": 1.0},
                            file_path="/p", file_hash="h", status="ok"))
    writer.submit(ResultRow(timestamp=_MIDNIGHT + 1800, ts_label="1", data={},
                            file_path=None, file_hash=None,
                            status="skip", reason="not_in_store"))
    writer.submit(ResultRow(timestamp=_NOON, ts_label="2", data={},
                            file_path=None, file_hash=None,
                            status="error", reason="ValueError: x"))
    writer.close()
    with syscfg.output_path.open(newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["status"]]


def test_a_skipped_or_failed_slot_keeps_its_night_and_potential_radiation(tmp_path):
    rows = _rows(tmp_path, lambda ts: _SITE)
    assert [r["NIGHT"] for r in rows] == ["1", "1", "0"]
    assert float(rows[1]["SW_IN_POT"]) == 0.0
    noon = derive_night_swin(_NOON, 1800, timedelta(0), *_SITE)["SW_IN_POT"]
    assert noon > 900
    assert float(rows[2]["SW_IN_POT"]) == noon
    # A result stays missing.
    assert rows[1]["FC"] == rows[2]["FC"] == "-9999"


def test_a_fixed_position_serves_as_well_as_one_in_force_at_the_slot(tmp_path):
    rows = _rows(tmp_path, _SITE)
    assert [r["NIGHT"] for r in rows] == ["1", "1", "0"]


def test_without_the_position_the_writer_invents_no_night(tmp_path):
    rows = _rows(tmp_path, lambda ts: None)
    assert rows[1]["NIGHT"] == rows[2]["NIGHT"] == "-9999"
    assert rows[2]["SW_IN_POT"] == "-9999"
    assert _rows(tmp_path, None)[1]["NIGHT"] == "-9999"

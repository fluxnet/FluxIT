"""A row whose output scaling fails is written as a failed slot (fluxit-285).

The writer used to catch any exception from ``_scale_metrics_for_output``,
log one warning per row and write the row unscaled: SI values under a
header and a unit table that name the profile's units. That is how
``test_extra_columns_bench`` broke unseen from fluxit-255 to fluxit-282.
Such a row is now a failed slot: ``status`` "error", a reason naming the
scaling failure and the exception, no data, and the slot's own timestamps
as any failed slot has; the run goes on, and each distinct error is logged
once at error level with the number of slots it hit.
"""
from __future__ import annotations

import csv
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta

from fluxit import run as fluxit_run
from fluxit import writer as writer_mod
from fluxit.config import SysCfg, normalize_cfg
from fluxit.timeline import Slot
from fluxit.writer import OrderedWriter, ResultRow


@dataclass
class _Slot:
    timestamp: int
    ts_label: str
    file_path: str = "/p"
    store_dir: object = None


_KEYS = ["TIMESTAMP_START", "TIMESTAMP_END", "DOY_START", "DOY_END", "FC", "H"]


def _syscfg(tmp_path) -> SysCfg:
    cfg = normalize_cfg({"project.id": "T", "units.output_profile": "FLUXNET"},
                        str(tmp_path / "p.ini"))
    return SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv",
                  output_format="csv", slot_seconds=1800, input_timezone="UTC",
                  glob_pattern="*", cfg=cfg)


def _ok(i: int) -> ResultRow:
    return ResultRow(timestamp=1800 * i, ts_label=f"t{i}",
                     data={"FC": float(i + 1), "H": 10.0 * (i + 1)},
                     file_path=f"/p{i}", file_hash=f"h{i}", status="ok", reason="processed")


def _failing_on(monkeypatch, bad_fc: set[float], exc: Exception):
    """Make the writer's scaling raise ``exc`` for the rows whose FC is in
    ``bad_fc``; every other row is scaled by the real function."""
    real = writer_mod._scale_metrics_for_output

    def scale(cfg, flat, *args, **kwargs):
        if (flat or {}).get("FC") in bad_fc:
            raise exc
        return real(cfg, flat, *args, **kwargs)

    monkeypatch.setattr(writer_mod, "_scale_metrics_for_output", scale)


def _read(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_five(tmp_path, name: str) -> tuple[list[dict], list[ResultRow]]:
    (tmp_path / name).mkdir()
    syscfg = _syscfg(tmp_path / name)
    writer = OrderedWriter(syscfg, [_Slot(1800 * i, f"t{i}") for i in range(5)],
                           project_id="T", project_version="v", slot_res_keys=_KEYS,
                           utc_offset=timedelta(hours=1))
    written: list[ResultRow] = []
    for i in range(5):
        written += writer.submit(_ok(i))
    writer.close()
    return _read(syscfg.output_path), written


def test_a_row_whose_scaling_fails_is_a_failed_slot_with_no_data(tmp_path, monkeypatch, caplog):
    reference, _ = _write_five(tmp_path, "ref")
    _failing_on(monkeypatch, {2.0, 4.0}, KeyError("no unit for FC"))
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        rows, written = _write_five(tmp_path, "run")

    assert [r["ts_label"] for r in rows] == [f"t{i}" for i in range(5)]
    starts = {1: "197001010130", 3: "197001010230"}  # slot start, UTC+1
    for i in (1, 3):
        row = rows[i]
        assert row["status"] == "error"
        assert row["reason"] == "output scaling failed: KeyError: 'no unit for FC'"
        # No data: every result column is the missing value.
        assert row["FC"] == row["H"] == "-9999"
        # The slot's own timestamps, as for any failed slot.
        assert row["TIMESTAMP_START"] == starts[i]
        assert row["DOY_START"] not in ("", "-9999")
        # The file columns stay, as a slot that failed in its worker keeps them.
        assert (row["file_path"], row["file_hash"]) == (f"/p{i}", f"h{i}")
        # The row handed back to the run says so, for its summary.
        assert (written[i].status, written[i].reason, written[i].data) == (
            "error", row["reason"], {})
    # The other slots are unaffected: written exactly as without the failures.
    for i in (0, 2, 4):
        assert rows[i] == reference[i]
        assert rows[i]["status"] == "ok" and rows[i]["FC"] not in ("", "-9999")
    # One error line for the one distinct error, with the slots it hit;
    # no warning per row.
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "2 slot(s)" in errors[0].getMessage()
    assert "KeyError: 'no unit for FC'" in errors[0].getMessage()
    assert not [r for r in caplog.records if "Final output scaling failed" in r.getMessage()]


def test_each_distinct_error_is_logged_once(tmp_path, monkeypatch, caplog):
    real = writer_mod._scale_metrics_for_output

    def scale(cfg, flat, *args, **kwargs):
        fc = (flat or {}).get("FC")
        if fc in (1.0, 3.0):
            raise ValueError("bad profile")
        if fc == 2.0:
            raise TypeError("not a unit")
        return real(cfg, flat, *args, **kwargs)

    monkeypatch.setattr(writer_mod, "_scale_metrics_for_output", scale)
    syscfg = _syscfg(tmp_path)
    writer = OrderedWriter(syscfg, [_Slot(1800 * i, f"t{i}") for i in range(4)],
                           project_id="T", project_version="v", slot_res_keys=_KEYS)
    with caplog.at_level(logging.ERROR, logger="fluxit"):
        for i in range(4):
            writer.submit(_ok(i))
        writer.close()

    messages = sorted(r.getMessage() for r in caplog.records if r.levelno == logging.ERROR)
    assert len(messages) == 2
    assert "1 slot(s)" in messages[0] and "TypeError: not a unit" in messages[0]
    assert "2 slot(s)" in messages[1] and "ValueError: bad profile" in messages[1]
    assert [r["status"] for r in _read(syscfg.output_path)] == ["error", "error", "error", "ok"]


def test_a_long_message_makes_a_short_reason(tmp_path, monkeypatch):
    _failing_on(monkeypatch, {1.0}, RuntimeError("x" * 500 + "\nsecond line"))
    syscfg = _syscfg(tmp_path)
    writer = OrderedWriter(syscfg, [_Slot(0, "t0")], project_id="T", project_version="v",
                           slot_res_keys=_KEYS)
    writer.submit(_ok(0))
    writer.close()
    reason = _read(syscfg.output_path)[0]["reason"]
    assert reason.startswith("output scaling failed: RuntimeError: xxx")
    assert len(reason) <= 200
    assert "\n" not in reason and "second line" not in reason


def test_the_storage_chain_restarts_after_a_row_that_failed_scaling(tmp_path, monkeypatch):
    """A row written as failed is a gap in the record, as any failed slot
    is: the next slot's single-point storage does not reach across it."""
    _failing_on(monkeypatch, {2.0}, RuntimeError("boom"))
    writer = OrderedWriter(_syscfg(tmp_path), [_Slot(1800 * i, f"t{i}") for i in range(3)],
                           project_id="T", project_version="v", slot_res_keys=_KEYS)
    writer.submit(_ok(0))
    assert writer._prev_storage_ts == 0
    writer.submit(_ok(1))
    assert writer._prev_storage_inputs is None and writer._prev_storage_ts is None
    writer.submit(_ok(2))
    assert writer._prev_storage_ts == 3600
    writer.close()


def test_the_run_counts_a_row_that_failed_scaling_as_failed(tmp_path, monkeypatch):
    """``run._collect_rows`` hands the run's summary the rows as written, so a
    slot computed "ok" but written failed is counted with the failures; the
    placeholders of slots that have no file are not counted, as before."""
    _failing_on(monkeypatch, {3.0}, RuntimeError("boom"))
    n = 5
    slots = [Slot(timestamp=1800 * i, ts_label=f"t{i}",
                  file_path=None if i == 4 else tmp_path / f"f{i}") for i in range(n)]
    lock = threading.Lock()

    def stand_in(slot, cfg):
        return _ok(slot.timestamp // 1800)

    monkeypatch.setattr(fluxit_run, "slot_task", stand_in)
    syscfg = _syscfg(tmp_path)
    writer = OrderedWriter(syscfg, slots, project_id="T", project_version="v",
                           slot_res_keys=_KEYS)
    counted: list[tuple[str, str, str | None]] = []

    def account(row):
        with lock:
            counted.append((row.ts_label, row.status, row.reason))
        return row

    with ThreadPoolExecutor(max_workers=2) as ex:
        day_futs = {ex.submit(fluxit_run.process_day_task,
                              [(slots[i], None) for i in idxs]): idxs
                    for idxs in ([0, 1], [2, 3])}
        fluxit_run._collect_rows(ex, day_futs, slots, lambda s: None, writer, account,
                                 lambda rows: None, 3)
    writer.close()

    assert sorted(counted) == [
        ("t0", "ok", "processed"), ("t1", "ok", "processed"),
        ("t2", "error", "output scaling failed: RuntimeError: boom"),
        ("t3", "ok", "processed")]
    assert [r["status"] for r in _read(syscfg.output_path)] == [
        "ok", "ok", "error", "ok", "missing"]

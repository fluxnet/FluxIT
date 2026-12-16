"""The rows a run's pool returns reach the ordered writer (fluxit-272).

Grey's Long Soroe run (DK-Sor, 2928 half hours, 8 with no raw file) logged
"Progress: wrote 1156 / 2928" for most of its flux calculation while the
progress bar read 100 %: row 1157 was 20230525_0230, a half hour the store
holds no data for. ``slot_task`` returns such a slot as "skip"
(``not_in_store``), and the run treated every row that was not "ok" as a
failure to retry, so the skipped slot went back to the pool twice more, and
its retries were only collected after the last day batch: the writer held
every later row in its buffer until then.

``run._collect_rows`` is that loop. These tests drive it with a thread pool
and a stand-in ``slot_task`` (``process_day_task`` calls it by its module
name, so the stand-in reaches the day batches too) and a real writer.
"""
from __future__ import annotations

import csv
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from fluxit import run as fluxit_run
from fluxit.config import SysCfg
from fluxit.timeline import Slot
from fluxit.writer import OrderedWriter, ResultRow

N = 6
#: Two days of three slots each, as ``run.main`` groups them.
DAYS = [[0, 1, 2], [3, 4, 5]]


def _syscfg(tmp_path):
    return SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv", output_format="csv",
                  glob_pattern="*", slot_seconds=1800, input_timezone="UTC",
                  num_workers=3, max_retries=3,
                  cfg={"project.id": "T", "project.version": "0"})


def _slots(tmp_path):
    return [Slot(timestamp=1800 * i, ts_label=f"t{i}", file_path=tmp_path / f"f{i}")
            for i in range(N)]


def _row(slot, status="ok", reason=None):
    i = slot.timestamp // 1800
    data = {"U": float(i)} if status == "ok" else {}
    return ResultRow(timestamp=slot.timestamp, ts_label=slot.ts_label, data=data,
                     file_path=f"f{i}", file_hash=f"h{i}", status=status, reason=reason)


class _Calls:
    """How many times the stand-in ran each slot, thread-safe."""

    def __init__(self):
        self.lock = threading.Lock()
        self.n: dict[int, int] = {}

    def add(self, i: int) -> int:
        with self.lock:
            self.n[i] = self.n.get(i, 0) + 1
            return self.n[i]


def _collect(tmp_path, monkeypatch, behave, checkpoint=None):
    """Run the two days through ``_collect_rows``; ``behave(i, attempt,
    slot)`` is the stand-in's answer for slot ``i``. Returns the output's
    rows by label and the calls per slot."""
    calls = _Calls()

    def stand_in(slot, cfg):
        i = slot.timestamp // 1800
        return behave(i, calls.add(i), slot)

    monkeypatch.setattr(fluxit_run, "slot_task", stand_in)
    slots = _slots(tmp_path)
    syscfg = _syscfg(tmp_path)
    writer = OrderedWriter(syscfg, slots, project_id="T", project_version="0",
                           slot_res_keys=["U"])
    written: list[ResultRow] = []

    def record(rows):
        written.extend(rows)
        if checkpoint is not None:
            checkpoint(rows)

    with ThreadPoolExecutor(max_workers=3) as ex:
        day_futs = {ex.submit(fluxit_run.process_day_task, [(slots[i], None) for i in idxs]): idxs
                    for idxs in DAYS}
        fluxit_run._collect_rows(ex, day_futs, slots, lambda s: None, writer, lambda r: r,
                                 record, syscfg.max_retries)
    writer.close()
    with open(syscfg.output_path, newline="", encoding="utf-8") as fh:
        rows = {r["ts_label"]: r for r in csv.DictReader(fh)}
    assert [r.timestamp for r in written] == [1800 * i for i in range(N)]
    return rows, calls.n


def test_a_skipped_slot_is_written_once_and_never_run_again(tmp_path, monkeypatch):
    def behave(i, attempt, slot):
        if i == 1:
            return _row(slot, "skip", "not_in_store")
        return _row(slot)

    rows, calls = _collect(tmp_path, monkeypatch, behave)

    assert calls == {i: 1 for i in range(N)}
    assert len(rows) == N
    assert (rows["t1"]["status"], rows["t1"]["reason"]) == ("skip", "not_in_store")
    assert all(rows[f"t{i}"]["status"] == "ok" for i in range(N) if i != 1)


def test_a_failed_slot_is_still_tried_max_retries_times(tmp_path, monkeypatch):
    def behave(i, attempt, slot):
        if i == 4:
            return _row(slot, "error", "boom")
        if i == 2 and attempt == 1:
            return _row(slot, "error", "flaky")
        return _row(slot)

    rows, calls = _collect(tmp_path, monkeypatch, behave)

    assert calls[4] == 3 and calls[2] == 2
    assert (rows["t4"]["status"], rows["t4"]["reason"]) == ("error", "boom")
    assert rows["t2"]["status"] == "ok"


def test_a_slot_that_raises_is_retried_and_written_as_a_crash(tmp_path, monkeypatch):
    def behave(i, attempt, slot):
        if i == 3:
            raise RuntimeError("poison")
        return _row(slot)

    rows, calls = _collect(tmp_path, monkeypatch, behave)

    assert calls[3] == 3
    assert (rows["t3"]["status"], rows["t3"]["reason"]) == ("error", "worker_crash")


def test_a_retried_slot_reaches_the_writer_before_the_later_days_end(tmp_path, monkeypatch):
    """Slot 1 fails once and is retried while day two is still running: its
    row, and the rest of day one behind it, are written without waiting for
    day two. Day two's slots hold until the writer is past slot 2, and give
    up after a few seconds; collecting the retries only after the last day
    made them give up, every time."""
    day_one_written = threading.Event()
    held: list[bool] = []

    def behave(i, attempt, slot):
        if i == 1 and attempt == 1:
            return _row(slot, "error", "flaky")
        if i >= 3:
            held.append(day_one_written.wait(5.0))
        return _row(slot)

    def checkpoint(rows):
        if any(r.timestamp == 1800 * 2 for r in rows):
            day_one_written.set()

    rows, calls = _collect(tmp_path, monkeypatch, behave, checkpoint)

    assert calls[1] == 2
    assert held == [True, True, True]
    assert all(rows[f"t{i}"]["status"] == "ok" for i in range(N))


@pytest.mark.parametrize("bad", [0, 5])
def test_every_slot_has_one_row_in_order(tmp_path, monkeypatch, bad):
    def behave(i, attempt, slot):
        return _row(slot, "skip", "not_in_store") if i == bad else _row(slot)

    rows, _ = _collect(tmp_path, monkeypatch, behave)

    assert list(rows) == [f"t{i}" for i in range(N)]

"""Day-batched process dispatch: one task per day, per-slot failure isolation.

The primary dispatch hands a worker a whole day of slots so it walks a single
daily parquet while other workers walk different ones (docs/evidence/2026-09-06-performance-notes.md
§2). The batching must not change failure semantics: a slot that raises comes
back as its usual ``worker_crash`` error row and the rest of its day is
unaffected.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fluxit import run as fluxit_run
from fluxit.writer import ResultRow


def _slot(ts):
    return SimpleNamespace(timestamp=ts, ts_label=f"label-{ts}",
                           file_path=f"file-{ts}.csv")


def test_day_task_returns_rows_aligned_with_items(monkeypatch):
    def fake_slot_task(slot, cfg):
        return ResultRow(timestamp=slot.timestamp, ts_label=slot.ts_label,
                         data={"x": slot.timestamp}, file_path=None,
                         file_hash=None, status="ok", reason=None)

    monkeypatch.setattr(fluxit_run, "slot_task", fake_slot_task)
    items = [(_slot(t), {}) for t in (100, 200, 300)]
    rows = fluxit_run.process_day_task(items)
    assert [r.timestamp for r in rows] == [100, 200, 300]
    assert all(r.status == "ok" for r in rows)


def test_a_raising_slot_becomes_an_error_row_and_spares_its_day(monkeypatch):
    def fake_slot_task(slot, cfg):
        if slot.timestamp == 200:
            raise RuntimeError("poison slot")
        return ResultRow(timestamp=slot.timestamp, ts_label=slot.ts_label,
                         data={}, file_path=None, file_hash=None,
                         status="ok", reason=None)

    monkeypatch.setattr(fluxit_run, "slot_task", fake_slot_task)
    items = [(_slot(t), {}) for t in (100, 200, 300)]
    rows = fluxit_run.process_day_task(items)
    assert [r.status for r in rows] == ["ok", "error", "ok"]
    assert rows[1].reason == "worker_crash"
    assert rows[1].timestamp == 200

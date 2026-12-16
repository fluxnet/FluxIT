"""A resumed run's output keeps the rows the earlier process wrote (fluxit-229).

The writer opened its CSV with "w" when it was made, before the checkpoint
was restored, so a run resumed after a stop truncated every row the earlier
process had written: on csi-week, killed a third of the way the way a UI
cancels and started again, the output came back with 222 of its 336 rows.
And the rows were not flushed before the checkpoint was saved, so a killed
process's checkpoint could name rows that never reached the file.

Now the output is opened at its first row, appended to on a resume, flushed
before every checkpoint, and the resume goes on after the last whole row
the file holds, whatever the checkpoint says.
"""
from __future__ import annotations

import csv
import logging

import pytest

from fluxit.config import SysCfg
from fluxit.timeline import Slot
from fluxit.writer import Checkpoint, OrderedWriter, ResultRow

N = 6
KEYS = ["U", "W"]


def _syscfg(tmp_path, name="out.csv", fmt="csv"):
    return SysCfg(input_dir=tmp_path, output_path=tmp_path / name, output_format=fmt,
                  glob_pattern="*", slot_seconds=1800, input_timezone="UTC",
                  num_workers=1, max_retries=1,
                  cfg={"project.id": "T", "project.version": "0"})


def _slots(tmp_path):
    return [Slot(timestamp=1800 * i, ts_label=f"t{i}", file_path=tmp_path / f"f{i}")
            for i in range(N)]


def _row(i: int) -> ResultRow:
    return ResultRow(timestamp=1800 * i, ts_label=f"t{i}",
                     data={"U": float(i) + 0.5, "W": -float(i)},
                     file_path=f"f{i}", file_hash=f"h{i}", status="ok")


def _writer(tmp_path, syscfg=None):
    return OrderedWriter(syscfg or _syscfg(tmp_path), _slots(tmp_path), project_id="T",
                         project_version="0", slot_res_keys=list(KEYS))


def _killed_after(tmp_path, k: int, syscfg=None) -> Checkpoint:
    """A process that wrote rows 0..k-1, saved its checkpoint and died: its
    file handle goes without the writer closing (no extra columns, no
    final flush of its own)."""
    w = _writer(tmp_path, syscfg)
    w.restore_progress(Checkpoint())
    for i in range(k):
        assert [r.timestamp for r in w.submit(_row(i))] == [1800 * i]
    cp = Checkpoint(last_written_ts=1800 * (k - 1))
    if w._csv_fh is not None:
        w._csv_fh.close()
    return cp


def _resume(tmp_path, cp: Checkpoint, syscfg=None) -> OrderedWriter:
    w = _writer(tmp_path, syscfg)
    w.restore_progress(cp)
    for i in range(w.next_idx, N):
        w.submit(_row(i))
    w.close()
    return w


def _rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def _complete(path):
    rows = _rows(path)
    assert rows[0] == [*OrderedWriter.BASE_COLS, *KEYS]
    assert [int(r[1]) for r in rows[1:]] == [1800 * i for i in range(N)]
    assert [r[7] for r in rows[1:]] == [str(float(i) + 0.5) for i in range(N)]
    return rows


def test_a_killed_run_resumed_keeps_the_earlier_rows(tmp_path):
    cp = _killed_after(tmp_path, 2)
    w = _resume(tmp_path, cp)
    assert w.next_idx == N
    _complete(tmp_path / "out.csv")


def test_the_rows_are_on_disk_when_the_checkpoint_is_saved(tmp_path):
    w = _writer(tmp_path)
    w.restore_progress(Checkpoint())
    for i in range(3):
        w.submit(_row(i))
    # Read while the writer still holds the file open, as a kill finds it.
    assert len(_rows(tmp_path / "out.csv")) == 1 + 3
    w.close()


def test_a_row_cut_short_is_dropped_and_written_again(tmp_path):
    cp = _killed_after(tmp_path, 3)
    with open(tmp_path / "out.csv", "ab") as fh:
        fh.write(b"T,5400,t3,ok,f3,h")             # the kill mid-row
    _resume(tmp_path, cp)
    _complete(tmp_path / "out.csv")


def test_the_file_ahead_of_its_checkpoint_is_not_doubled(tmp_path):
    _killed_after(tmp_path, 4)
    # Killed between the rows reaching the file and the checkpoint naming
    # them: the checkpoint still names row 1.
    _resume(tmp_path, Checkpoint(last_written_ts=1800))
    _complete(tmp_path / "out.csv")


def test_a_finished_run_rerun_leaves_its_output_whole(tmp_path):
    cp = _killed_after(tmp_path, N)
    before = (tmp_path / "out.csv").read_bytes()
    w = _resume(tmp_path, cp)
    assert w.next_idx == N
    assert (tmp_path / "out.csv").read_bytes() == before


def test_an_output_with_other_columns_is_written_again_whole(tmp_path, caplog):
    cp = _killed_after(tmp_path, 3)
    # Another run's file (or this one's with its extra columns added).
    rows = _rows(tmp_path / "out.csv")
    with open(tmp_path / "out.csv", "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow([*rows[0], "B_DIAG_NREX"])
        for r in rows[1:]:
            out.writerow([*r, "0"])
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        w = _resume(tmp_path, cp)
    assert w._resumed is False
    assert [m for m in caplog.messages if "written again from its first half hour" in m]
    _complete(tmp_path / "out.csv")


def test_a_checkpoint_beside_no_output_starts_over(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _resume(tmp_path, Checkpoint(last_written_ts=3600))
    assert [m for m in caplog.messages if "the file is not there" in m]
    _complete(tmp_path / "out.csv")


def test_a_run_that_writes_nothing_still_leaves_its_output(tmp_path):
    w = _writer(tmp_path)
    w.restore_progress(Checkpoint())
    w.close()
    assert (tmp_path / "out.csv").exists()


def test_a_resumed_parquet_output_keeps_the_earlier_rows(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    syscfg = _syscfg(tmp_path, "out.parquet", "parquet")
    w = _writer(tmp_path, syscfg)
    w.restore_progress(Checkpoint())
    for i in range(2):
        w.submit(_row(i))
    w.close()                                      # a stop that closed the file
    _resume(tmp_path, Checkpoint(last_written_ts=1800), syscfg)
    table = pq.read_table(str(tmp_path / "out.parquet"))
    assert table.column("timestamp").to_pylist() == [1800 * i for i in range(N)]
    assert table.column("U").to_pylist() == [float(i) + 0.5 for i in range(N)]


def test_an_unreadable_parquet_output_is_written_again(tmp_path, caplog):
    pq = pytest.importorskip("pyarrow.parquet")
    syscfg = _syscfg(tmp_path, "out.parquet", "parquet")
    (tmp_path / "out.parquet").write_bytes(b"PAR1 no footer: a killed process's file")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _resume(tmp_path, Checkpoint(last_written_ts=1800), syscfg)
    assert [m for m in caplog.messages if "cannot be read" in m]
    table = pq.read_table(str(tmp_path / "out.parquet"))
    assert table.column("timestamp").to_pylist() == [1800 * i for i in range(N)]

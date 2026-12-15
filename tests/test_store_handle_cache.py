"""The cached parquet handle must never outlive the file it was opened on.

A daily parquet holds one row group per averaging interval, and workers read a
day's intervals consecutively, so re-opening the file for each one costs about
twice the read itself. The handle is therefore cached per process.

That cache has exactly one dangerous failure mode: onboarding rewrites a daily
file in place when an interval changes, and a handle cached across that write
would keep serving the *old* contents — silently, with no error, which is the
same class of defect as the partial-day corruption in
``test_onboard_incremental.py``. These tests pin the invalidation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit import store as store_mod
from fluxit.store import _HANDLE_CACHE, FileEntry, Store, close_open_handles


@pytest.fixture(autouse=True)
def _clean_cache():
    close_open_handles()
    yield
    close_open_handles()


@pytest.fixture
def store(tmp_path) -> Store:
    return Store.create(tmp_path / "site.fluxit", tmp_path / "raw")


def _day(store: Store, date: str, frames):
    store.write_daily_parquet(date, frames)


def _frame(v: float, n: int = 4) -> pd.DataFrame:
    return pd.DataFrame({"U@A": np.full(n, v), "V@A": np.full(n, v * 2)})


# ---------------------------------------------------------------------------

def test_the_handle_is_reused_across_reads_of_one_day(store):
    _day(store, "2025-01-01", [_frame(1.0), _frame(2.0), _frame(3.0)])
    close_open_handles()

    store.read_row_group("2025-01-01", 0)
    assert len(_HANDLE_CACHE) == 1
    key = next(iter(_HANDLE_CACHE))

    store.read_row_group("2025-01-01", 1)
    store.read_row_group("2025-01-01", 2)
    assert len(_HANDLE_CACHE) == 1
    assert next(iter(_HANDLE_CACHE)) == key, "a second handle was opened"


def test_a_rewritten_day_is_not_served_from_the_stale_handle(store):
    """The defect the cache could introduce, pinned."""
    _day(store, "2025-01-01", [_frame(1.0), _frame(2.0)])
    assert store.read_row_group("2025-01-01", 0)["U@A"].tolist() == [1.0] * 4

    # Rewrite the same path, as a partial re-onboard does.
    close_open_handles()          # Windows will not replace a file held open
    _day(store, "2025-01-01", [_frame(9.0), _frame(2.0)])

    got = store.read_row_group("2025-01-01", 0)["U@A"].tolist()
    assert got == [9.0] * 4, f"stale handle served the pre-rewrite data: {got}"


def test_read_day_files_drops_handles_so_the_file_can_be_replaced(store):
    """``merge_day`` reads a day back and then overwrites it in the same process."""
    _day(store, "2025-01-01", [_frame(1.0), _frame(2.0)])
    store.read_row_group("2025-01-01", 0)          # populate the cache
    assert _HANDLE_CACHE

    entries = [FileEntry(timestamp=1800 * i, date_str="2025-01-01", row_group=i, n_rows=4,
                         source_file=f"f{i}", chunk_rows=[4]) for i in range(2)]
    frames = store.read_day_files(entries)
    assert len(frames) == 2
    assert not _HANDLE_CACHE, "read_day_files must release handles before a rewrite"

    # The rewrite must now succeed, and be visible.
    _day(store, "2025-01-01", [_frame(7.0), _frame(8.0)])
    assert store.read_row_group("2025-01-01", 1)["U@A"].tolist() == [8.0] * 4


def test_the_cache_is_bounded(store):
    for d in range(5):
        _day(store, f"2025-01-{d + 1:02d}", [_frame(float(d))])
    close_open_handles()
    for d in range(5):
        store.read_row_group(f"2025-01-{d + 1:02d}", 0)
    assert len(_HANDLE_CACHE) <= store_mod._HANDLE_CACHE_MAX


def test_the_least_recently_used_day_is_evicted_first(store):
    for d in range(3):
        _day(store, f"2025-01-{d + 1:02d}", [_frame(float(d))])
    close_open_handles()
    store.read_row_group("2025-01-01", 0)
    store.read_row_group("2025-01-02", 0)
    store.read_row_group("2025-01-01", 0)          # refreshes day 1
    store.read_row_group("2025-01-03", 0)          # evicts the LRU, day 2

    paths = {k[0] for k in _HANDLE_CACHE}
    assert any("2025-01-01" in p for p in paths)
    assert any("2025-01-03" in p for p in paths)
    assert not any("2025-01-02" in p for p in paths)


def test_a_missing_or_unreadable_file_returns_empty_not_an_exception(store):
    assert store.read_row_group("2099-12-31", 0).empty

    bad = store.data_dir / "2025-02-02.parquet"
    bad.write_bytes(b"not a parquet file")
    assert store.read_row_group("2025-02-02", 0).empty
    assert not any("2025-02-02" in k[0] for k in _HANDLE_CACHE), \
        "an unreadable file must not be cached"


def test_an_out_of_range_row_group_still_returns_empty(store):
    _day(store, "2025-01-01", [_frame(1.0)])
    assert store.read_row_group("2025-01-01", 5).empty


def test_values_match_a_fresh_uncached_read(store):
    """The cache must be transparent: same bytes, same frame."""
    import pyarrow.parquet as pq

    frames = [_frame(float(i), n=6) for i in range(4)]
    _day(store, "2025-01-01", frames)
    close_open_handles()

    path = store.daily_parquet_path("2025-01-01")
    for i in range(4):
        cached = store.read_row_group("2025-01-01", i)
        pf = pq.ParquetFile(str(path))
        try:
            direct = pf.read_row_group(i).to_pandas()
        finally:
            pf.close()
        pd.testing.assert_frame_equal(cached, direct)

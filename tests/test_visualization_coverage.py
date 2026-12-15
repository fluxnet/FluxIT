"""The coverage view answers from parquet statistics and decodes only what they leave open."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fluxit.store import FileEntry, Store
from fluxit.visualization_coverage import read_variable_coverage

START = 1704067200
NAN, INF = float("nan"), float("inf")
# Six five-minute chunks per half-hour, two samples per chunk. Each column's
# chunks, half-hour by half-hour: None is a null, NaN a stored (non-null) NaN.
FINITE = [[1., 2.]] * 6
NULLS = [[None, None]] * 6
DAY_ONE = {
    "U@A": FINITE + [[None, None]] * 5 + [[None, 4.]]          # decided by the last chunk's min/max
    + [[NAN, NAN]] * 6 + NULLS,                                 # stored NaN only: decoded, nothing
    "W@A": FINITE + NULLS
    + [[NAN, NAN]] * 5 + [[INF, NAN]] + NULLS,                  # min is the DBL_MAX bound: decoded
    "CO2_MIXING_RATIO@B": NULLS + NULLS
    + [[NAN, NAN]] * 5 + [[-INF, 2.]] + [[INF, INF]] * 6,       # -inf/2 decided; inf only decoded
    "DIAG@A": [[None, None]] * 5 + [[0, None]] + NULLS + NULLS + NULLS,
    "NOTE": [["1.5", None]] * 6 + [["a", "b"]] * 6 + NULLS + NULLS,
}
TYPES = {"U@A": pa.float64(), "W@A": pa.float64(), "CO2_MIXING_RATIO@B": pa.float64(),
         "DIAG@A": pa.int64(), "NOTE": pa.string()}
# The second day's parquet has two of the columns only.
DAY_TWO = {"U@A": FINITE, "W@A": [[NAN, None]] * 6}


def _write_day(store, day, columns):
    schema = pa.schema([(name, TYPES[name]) for name in columns])
    n_chunks = len(next(iter(columns.values())))
    with pq.ParquetWriter(store.daily_parquet_path(day), schema) as writer:
        for c in range(n_chunks):
            arrays = [pa.array(columns[name][c], type=TYPES[name], from_pandas=False)
                      for name in columns]
            writer.write_table(pa.Table.from_arrays(arrays, schema=schema), row_group_size=2)


@pytest.fixture
def coverage_store(tmp_path):
    store = Store.create(tmp_path / "station.fluxit", tmp_path)
    _write_day(store, "2024-01-01", DAY_ONE)
    _write_day(store, "2024-01-02", DAY_TWO)
    store.manifest.column_schema = list(DAY_ONE)
    store.manifest.column_sets = [list(DAY_ONE), list(DAY_TWO)]
    store.manifest.file_index = [
        FileEntry(START, "2024-01-01", 0, 24, "a", 0, [2] * 12),
        FileEntry(START + 3600, "2024-01-01", 12, 24, "b", 0, [2] * 12),
        FileEntry(START + 86400, "2024-01-02", 0, 12, "c", 1, [2] * 6)]
    store.save_manifest()
    return store.root


def _decoded(root):
    """Every half-hour decoded whole: what the view computed before it read statistics."""
    store = Store.open(root)
    from fluxit.visualization import available_periods
    hf = list(store.manifest.column_schema)
    out = {}
    for t in available_periods(root):
        data = store.read_slot_columns(t, 1800, hf)
        out[t] = [int(c in data and np.isfinite(pd.to_numeric(data[c], errors="coerce")).any())
                  for c in hf]
    return out


def _model_by_slot(model, slots):
    i = np.searchsorted(model.x_edges, slots, side="right") - 1
    return {t: [{0: 0, 100: 1}[v] for v in model.values[:, k]] for t, k in zip(slots, i)}


def test_coverage_equals_decoding_every_half_hour(coverage_store):
    model = read_variable_coverage(coverage_store)
    decoded = _decoded(coverage_store)
    assert model.rows == tuple("High frequency · " + c for c in DAY_ONE)
    assert _model_by_slot(model, list(decoded)) == decoded
    #                       U  W  CO2 DIAG NOTE
    assert decoded == {START:          [1, 1, 0, 1, 1],
                       START + 1800:   [1, 0, 0, 0, 0],
                       START + 3600:   [0, 0, 1, 0, 0],
                       START + 5400:   [0, 0, 0, 0, 0],
                       START + 86400:  [1, 0, 0, 0, 0]}


def test_coverage_decodes_only_the_chunks_statistics_leave_open(coverage_store, monkeypatch):
    reads = []
    original = pq.ParquetFile.read_row_groups

    def recording(self, row_groups, columns=None, **kwargs):
        reads.append((tuple(row_groups), tuple(columns or ())))
        return original(self, row_groups, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", recording)
    read_variable_coverage(coverage_store)
    assert sorted(reads) == [
        ((0, 1, 2, 3, 4, 5), ("NOTE",)),                     # strings have no numeric statistics
        ((0, 1, 2, 3, 4, 5), ("W@A",)),                      # day two: stored NaN only
        ((6, 7, 8, 9, 10, 11), ("NOTE",)),
        ((12, 13, 14, 15, 16, 17), ("U@A", "W@A")),          # NaN only; NaN and +inf
        ((18, 19, 20, 21, 22, 23), ("CO2_MIXING_RATIO@B",)),  # +inf only
    ]


def test_coverage_counts_half_hours_and_frees_the_lock_between_them(coverage_store):
    from test_visualization_progress import Hook, assert_counted

    from fluxit.visualization import _READ_LOCK, UNIT_HALF_HOURS

    free = []

    class LockProbe(Hook):
        def __call__(self, done, total, unit):
            super().__call__(done, total, unit)
            # Another reader could take the lock here: it is not held across half-hours.
            free.append(_READ_LOCK.acquire(blocking=False))
            if free[-1]:
                _READ_LOCK.release()

    hook = LockProbe()
    model = read_variable_coverage(coverage_store, progress=hook)
    assert assert_counted(hook.calls) == [UNIT_HALF_HOURS]
    assert hook.calls[0] == (0, 5, "half-hours") and hook.calls[-1] == (5, 5, "half-hours")
    assert all(free) and len(free) == 6
    np.testing.assert_array_equal(model.values, read_variable_coverage(coverage_store).values)
    assert not _READ_LOCK.locked()


def test_coverage_cancelled_between_half_hours_stops_and_frees_the_lock(coverage_store):
    from fluxit.visualization import _READ_LOCK

    hook = []
    assert read_variable_coverage(coverage_store, lambda: len(hook) > 2,
                                  progress=lambda *call: hook.append(call)) is None
    assert [done for done, _, _ in hook] == [0, 1, 2]
    assert not _READ_LOCK.locked()

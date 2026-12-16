import numpy as np
import pandas as pd
import pytest
from fluxit.store import Store, FileEntry
from fluxit.visualization_traces import adaptive_traces


@pytest.mark.parametrize("fs", [10, 20])
def test_consecutive_means_refine_to_raw_samples_on_zoom(tmp_path, fs):
    store = Store.create(tmp_path / "store", tmp_path)
    start, n = 1704067200, fs * 1800
    frames = [pd.DataFrame({"U@A": np.arange(n, dtype=float) + i * n}) for i in range(5)]
    store.write_daily_parquet("2024-01-01", frames, [[fs * 300] * 6] * 5)
    store.manifest.column_schema = ["U@A"]
    store.manifest.column_sets = [["U@A"]]
    periods = tuple(start + i * 1800 for i in range(5))
    store.manifest.file_index = [FileEntry(t, "2024-01-01", i * 6, n, str(i), 0, [fs * 300] * 6) for i, t in enumerate(periods)]
    store.save_manifest()
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start], "Site.sampling_frequency": [fs]}))
    trace, = adaptive_traces(store.root, ("U@A",), periods)
    np.testing.assert_allclose(trace.y, np.arange(5 * n).reshape(-1, 5).mean(axis=1))
    zoom, = adaptive_traces(store.root, ("U@A",), periods, window=(start + 120, start + 120 + 60))
    np.testing.assert_array_equal(zoom.y, np.arange(120 * fs, 180 * fs))
    assert len(zoom.y) == 60 * fs
    # Fractional reduction ratios still allocate exactly one half-hour's budget.
    partial, = adaptive_traces(store.root, ("U@A",), periods, window=(start, start + 6300))
    assert len(partial.y) == n
    gap, = adaptive_traces(store.root, ("U@A",), (periods[0], periods[2]))
    assert np.isfinite(gap.y).sum() == n and np.isnan(gap.y).sum() == 1
    np.testing.assert_allclose(gap.y[:n // 2], np.arange(n).reshape(-1, 2).mean(axis=1))
    sampled, = adaptive_traces(store.root, ("U@A",), periods, mode="samples")
    np.testing.assert_array_equal(sampled.y, np.arange(5 * n)[::5])
    assert adaptive_traces(store.root, ("U@A",), periods, cancelled=lambda: True) == ()

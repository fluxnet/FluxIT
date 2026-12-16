import numpy as np
import pandas as pd
import pytest
from fluxit.visualization import ViewRequest, read_view, with_time_gaps, Trace
from fluxit.onboard_progress import ReadProgress
from test_visualization import view_store as view_store
from fluxit.store import Store, FileEntry


def test_acf_is_positive_but_ccf_retains_both_sides(view_store):
    root, start = view_store
    acf = read_view(root, ViewRequest(("U@A",), (start,)))
    assert np.min(acf.correlation.x) == 0
    ccf = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start,)))
    assert np.min(ccf.correlation.x) < 0 < np.max(ccf.correlation.x)


def test_multiple_traces_have_one_slot_budget_and_explicit_gaps(view_store):
    root, start = view_store
    result = read_view(root, ViewRequest(("U@A",), (start, start + 1800), trace_mode="samples"))
    trace, = result.series
    np.testing.assert_array_equal(trace.y[np.isfinite(trace.y)], [1., 3., 2., 6.])
    assert np.isnan(trace.y).any()
    assert len(trace.y[np.isfinite(trace.y)]) == 4
    assert result.time_axis


def test_means_keep_a_gap_between_disjoint_periods():
    trace = with_time_gaps(Trace("U", np.array([0., 1800., 7200.]), np.array([1., 2., 3.])), 1800)
    assert np.isnan(trace.y[2]) and trace.y[3] == 3.


def test_per_file_read_progress_is_observable_before_day_completion(caplog):
    import logging
    with caplog.at_level(logging.INFO):
        progress = ReadProgress(3)
        for filename in ("one", "two", "three"):
            progress.queue.put(filename)
        progress.close()
    assert progress.done == 3
    assert "Progress: read 1 / 3 raw files" in caplog.text
    assert "Progress: read 2 / 3 raw files" in caplog.text


@pytest.mark.parametrize("fs", [10, 20])
def test_realistic_half_hour_point_budget_is_independent_of_period_count(tmp_path, fs):
    store = Store.create(tmp_path / "store", tmp_path)
    start = 1704067200
    n = fs * 1800
    frames = [pd.DataFrame({"U@A": np.arange(n, dtype=float) + i * n}) for i in range(3)]
    store.write_daily_parquet("2024-01-01", frames, [[fs * 300] * 6] * 3)
    store.manifest.column_schema = ["U@A"]
    store.manifest.column_sets = [["U@A"]]
    # Three selected slots, with a whole half-hour missing between the first two.
    periods = (start, start + 3600, start + 5400)
    store.manifest.file_index = [FileEntry(t, "2024-01-01", i * 6, n, str(i), 0, [fs * 300] * 6) for i, t in enumerate(periods)]
    store.save_manifest()
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start], "Site.sampling_frequency": [fs]}))
    result = read_view(store.root, ViewRequest(("U@A",), periods, trace_mode="samples", include_reduction=False))
    trace, = result.series
    np.testing.assert_array_equal(trace.y[np.isfinite(trace.y)], np.arange(3 * n)[::3])
    assert np.count_nonzero(np.isfinite(trace.y)) == n
    assert np.isnan(trace.y).any()

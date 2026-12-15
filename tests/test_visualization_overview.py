"""Overview values, provenance, missing cells and linked interval membership."""
import json

import numpy as np
import pandas as pd
import pytest

from fluxit.store import Store
from fluxit.visualization import ViewRequest
from fluxit.visualization_overview import (assessment_view, binned_ogive, diurnal_view,
                                           metadata_events, quality_view, read_overview,
                                           relationship_view, temporal_view)
from test_visualization import view_store as view_store


@pytest.mark.parametrize("columns", [("U@A",), ("U@A", "CO2_MIXING_RATIO@B")])
def test_same_spectrum_normalized_ogive_has_unit_low_endpoint(view_store, columns):
    root, start = view_store
    view = read_overview(root, ViewRequest(columns, (start, start + 1800),
                         normalize_ogive=True, ogive_normalization="integral"), "ogive")
    group = view.curves[0].ensemble
    for trace in group.traces:
        assert trace.y[0] == pytest.approx(1)
        assert trace.y[-1] == pytest.approx(0)
    assert "same displayed spectral estimate" in view.caption
    assert view.curves[0].y_label == "Fraction of integral"


def test_variable_availability_includes_hf_biomet_gaps_and_nan(view_store):
    from fluxit.visualization_coverage import read_variable_coverage
    from fluxit.store import BIOMET_TS_START, BIOMET_TS_END
    root, start = view_store
    store = Store.open(root)
    store.write_biomet_month("2024-01", pd.DataFrame({
        BIOMET_TS_START: [start, start + 1800, start + 5400],
        BIOMET_TS_END: [start + 1800, start + 3600, start + 7200],
        "TA": [280., np.nan, 282.]}))
    model = read_variable_coverage(root)
    np.testing.assert_array_equal(model.values[model.rows.index("Biomet · TA")], [100, 0, 0, 100])
    np.testing.assert_array_equal(model.values[model.rows.index("High frequency · U@A")], [100, 100, 0, 0])
    assert read_variable_coverage(root, lambda: True) is None


def test_integral_normalization_preserves_negative_covariance_and_omits_zero(view_store):
    root, start = view_store
    path = Store.open(root).reduction_dir_for(1800) / "spectra/2024-01.parquet"
    frame = pd.read_parquet(path)
    frame["Co_CO2_MIXING_RATIO@B_U@A"] = [[-1., -2., -4.], [1., -1., 1.]]
    frame.to_parquet(path, index=False)
    view = read_overview(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800),
                          normalize_ogive=True, ogive_normalization="integral"), "ogive")
    assert len(view.curves[0].ensemble.traces) == 1
    np.testing.assert_allclose(view.curves[0].traces[0].y, [1, 2/3, 0])
    assert "1 interval" in view.messages[0]


def test_normalized_ogive_ensemble_keeps_endpoints_when_frequency_support_differs(view_store):
    root, start = view_store
    path = Store.open(root).reduction_dir_for(1800) / "spectra/2024-01.parquet"
    frame = pd.read_parquet(path)
    frame["freq_bins"] = [[.1, .2, .4], [.2, .4, .8]]
    frame.to_parquet(path, index=False)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    view = read_overview(root, ViewRequest(("U@A",), (start, start + 1800),
                         normalize_ogive=True, ogive_normalization="integral"), "ogive")
    panel = view.curves[0]
    np.testing.assert_allclose(panel.ensemble.x, [.1, .2, .4, .8])
    np.testing.assert_allclose(panel.ensemble.median, [1., 5/6, 1/3, 0.])
    np.testing.assert_array_equal(panel.counts, [1, 2, 2, 1])
    assert "1 of 2 at the lowest frequency" in view.caption
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_coverage_defaults_to_hf_but_keeps_outside_biomet_and_hf_resolution(view_store):
    from fluxit.visualization_coverage import read_variable_coverage
    from fluxit.store import BIOMET_TS_START, BIOMET_TS_END
    root, start = view_store
    store = Store.open(root)
    store.write_biomet_month("2024-01", pd.DataFrame({
        BIOMET_TS_START: [start, start + 365 * 86400],
        BIOMET_TS_END: [start + 1800, start + 365 * 86400 + 1800], "TA": [280., 281.]}))
    model = read_variable_coverage(root)
    assert model.default_x_range == (start, start + 3600)
    assert model.x_edges[-1] > start + 365 * 86400
    assert {start, start + 1800, start + 3600} <= set(model.x_edges)
    assert len(model.x_edges) <= 1443


def test_quality_retains_unknown_results_and_distinguishes_coverage(view_store):
    root, start = view_store
    path = Store.open(root).reduction_dir_for(1800) / "summary.parquet"
    frame = pd.read_parquet(path)
    frame["n_valid_U@A"], frame["n_total_U@A"] = [3, 2], [4, 4]
    frame["qc_itc_w"] = [0.2, np.nan]
    frame.to_parquet(path)
    view = quality_view(root, (start, start + 1800, start + 3600), qc_metric="qc_itc_w")
    np.testing.assert_array_equal(view.maps[0].values, [[100, 100, 0]])
    np.testing.assert_allclose(view.maps[1].values, [[75, 50, np.nan]], equal_nan=True)
    assert view.maps[1].rows == ("U@A",)
    assert view.maps[1].levels == (0., 100.)
    assert view.maps[2].values[0, 0] == .2
    assert np.isnan(view.maps[2].values[0, 1])
    assert view.maps[1].members[1] == (start + 1800,)


def test_quality_avoids_products_while_reduction_is_being_written(view_store, monkeypatch):
    import fluxit.visualization_overview as module
    root, start = view_store
    monkeypatch.setattr(module, "_schema", lambda *_: pytest.fail("Reduction read during write"))
    result = quality_view(root, (start,), include_reduction=False)
    assert len(result.maps) == 1 and result.messages


def test_events_are_onboarded_changes_not_the_initial_state(view_store):
    root, start = view_store
    Store.open(root).write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start, start + 1800],
                       "instrument.A.height": [2., 3.], "site.latitude": [40., 40.]}))
    event, = metadata_events(root)
    assert event.timestamp == start + 1800
    assert event.changes == (("instrument.A.height", "2.0", "3.0"),)
    assert not metadata_events(root, end=start)


def _metadata_events_slot_by_slot(store_dir, start=None, end=None):
    """``metadata_events`` as it read before task 128: every slot's metadata
    against the slot before it, one slot at a time."""
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.visualization_overview import MetadataEvent
    md = SlotMetadata.from_store(Store.open(store_dir))
    result = []
    previous = None
    for timestamp in md.timestamps:
        current = md.flat_at(timestamp)
        if previous is not None and (start is None or timestamp >= start) and (end is None or timestamp <= end):
            keys = sorted(k for k in previous.keys() | current.keys()
                          if k.startswith(("site.", "station.", "instrument.", "vid.")))
            changes = tuple((k, str(previous.get(k, "")), str(current.get(k, "")))
                            for k in keys if previous.get(k) != current.get(k))
            if changes:
                result.append(MetadataEvent(timestamp, changes))
        previous = current
    return tuple(result)


def test_events_are_the_slot_by_slot_events(view_store):
    """The same events, in the same order, as comparing every slot with the
    one before it: states that come back (A, B, A), a change only in keys
    the events leave out, keys that appear and vanish, and every window."""
    root, start = view_store
    rng = np.random.default_rng(128)
    variants = [
        {"instrument.A.height": 2., "site.latitude": 40., "vid.U@A.unit": "m/s", "project.note": "a"},
        {"instrument.A.height": 3., "site.latitude": 40., "vid.U@A.unit": "m/s", "project.note": "a"},
        {"instrument.A.height": 3., "site.latitude": 40., "vid.U@A.unit": "m/s", "project.note": "b"},
        {"instrument.A.height": 3., "site.latitude": np.nan, "vid.U@A.unit": "cm/s", "project.note": "b"},
        {"instrument.A.height": np.nan, "site.latitude": 41., "vid.U@A.unit": None, "project.note": "c"},
    ]
    # Runs of a few slots each, so states repeat and come back.
    picks = np.repeat(rng.integers(0, len(variants), 120), rng.integers(1, 6, 120))
    times = start + 1800 * np.arange(len(picks))
    frame = pd.DataFrame([variants[i] for i in picks])
    frame.insert(0, "timestamp_utc", times)
    Store.open(root).write_metadata_timeline(frame)
    windows = [(None, None), (None, int(times[len(times) // 3])), (int(times[len(times) // 2]), None),
               (int(times[10]), int(times[-10])), (int(times[5]) + 1, int(times[5]) + 1),
               (int(times[-1]) + 1, None), (None, int(times[0]))]
    windows += [tuple(sorted(int(t) for t in rng.choice(times, 2))) for _ in range(20)]
    for lo, hi in windows:
        new = metadata_events(root, lo, hi)
        assert new == _metadata_events_slot_by_slot(root, lo, hi)
        assert all(type(e.timestamp) is int for e in new)
    assert len(metadata_events(root)) > 10
    # A change only in ``project.`` keys is not an event: some state changes
    # are not events, so the comparison above covers skipped pairs too.
    assert len(metadata_events(root)) < int((picks[1:] != picks[:-1]).sum())


def test_events_of_a_single_slot_or_one_state(view_store):
    root, start = view_store
    store = Store.open(root)
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start], "instrument.A.height": [2.]}))
    assert metadata_events(root) == ()
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": start + 1800 * np.arange(50),
                                                "instrument.A.height": 2.}))
    assert metadata_events(root) == _metadata_events_slot_by_slot(root) == ()


def _bin_rows_cell_by_cell(times, matrix, edges):
    """``_bin_rows`` as it read before task 128: one cell at a time."""
    matrix = np.asarray(matrix, float)
    values = np.full((matrix.shape[0], len(edges) - 1), np.nan)
    counts = np.zeros_like(values, dtype=int)
    bins = np.searchsorted(edges, times, side="right") - 1
    for i in np.unique(bins):
        if not 0 <= i < values.shape[1]:
            continue
        part = matrix[:, bins == i]
        finite = np.isfinite(part)
        n = finite.sum(axis=1)
        counts[:, i] = n
        np.divide(np.where(finite, part, 0).sum(axis=1), n, out=values[:, i], where=n > 0)
    return values, counts


def _same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))


@pytest.mark.parametrize("seed", range(12))
def test_bin_rows_are_the_cell_by_cell_bins_to_the_bit(seed):
    """Bit for bit: cells of 1 to several hundred members (numpy sums a long
    run pairwise, a short one in order), times out of order and outside the
    edges, empty cells, NaN, inf and signed zeros."""
    from fluxit.visualization_overview import _bin_rows
    rng = np.random.default_rng(seed)
    n_cells = int(rng.integers(1, 40))
    step = float(rng.choice([1800, 5400, 1800 * 300]))
    edges = 1_700_000_000 + step * np.arange(n_cells + 1)
    n = int(rng.integers(1, 4000))
    times = rng.uniform(edges[0] - 2 * step, edges[-1] + 2 * step, n)
    times[rng.random(n) < .2] = rng.choice(edges, int((rng.random(n) < .2).sum()) or 1)[0]
    if seed % 3 == 0:
        times = np.sort(times)
    rows = int(rng.integers(1, 6))
    matrix = rng.normal(0, 10 ** rng.uniform(-3, 6), (rows, n))
    for mask_value in (np.nan, np.inf, -np.inf, 0., -0.):
        matrix[rng.random((rows, n)) < .05] = mask_value
    if seed % 4 == 1:
        matrix[0] = np.nan            # a row with no finite value anywhere
    old_values, old_counts = _bin_rows_cell_by_cell(times, matrix, edges)
    new_values, new_counts = _bin_rows(times, matrix, edges)
    assert _same_bits(new_values, old_values)
    assert _same_bits(new_counts, old_counts)


def test_bin_rows_long_cells_to_the_bit():
    """Cells of thousands of members, past numpy's 128-value pairwise block."""
    from fluxit.visualization_overview import _bin_rows
    rng = np.random.default_rng(7)
    edges = np.array([0., 1., 2., 3.])
    times = np.concatenate([np.full(5000, .5), np.full(129, 1.5), np.full(4097, 2.5)])
    rng.shuffle(times)
    matrix = rng.lognormal(0, 3, (3, len(times))) * rng.choice([-1., 1.], (3, len(times)))
    matrix[rng.random(matrix.shape) < .1] = np.nan
    old, new = _bin_rows_cell_by_cell(times, matrix, edges), _bin_rows(times, matrix, edges)
    assert _same_bits(new[0], old[0]) and _same_bits(new[1], old[1])


@pytest.mark.parametrize("times", [[], [-1.], [10.**12], [5., 5., 5.]])
def test_bin_rows_with_nothing_inside_or_one_cell(times):
    from fluxit.visualization_overview import _bin_rows
    edges = np.array([0., 10., 20.])
    matrix = np.arange(2 * len(times), dtype=float).reshape(2, len(times))
    old, new = _bin_rows_cell_by_cell(times, matrix, edges), _bin_rows(times, matrix, edges)
    assert _same_bits(new[0], old[0]) and _same_bits(new[1], old[1])


def test_state_indices_at_reads_each_timestamp_as_state_index_at():
    from fluxit.slot_metadata import SlotMetadata
    md = SlotMetadata([100, 200, 200, 300], [{"a": 1}, {"a": 2}, {"a": 3}], [0, 1, 2, 0])
    probe = [0, 99, 100, 150, 200, 250, 300, 10**9]
    np.testing.assert_array_equal(md.state_indices_at(probe), [md.state_index_at(t) for t in probe])
    with pytest.raises(ValueError, match="Re-onboard"):
        SlotMetadata([], [], []).state_indices_at([1])


def test_temporal_maps_preserve_signed_power_and_reversed_lags(view_store):
    root, start = view_store
    view = temporal_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800)))
    assert len(view.maps) == 2
    np.testing.assert_array_equal(view.maps[0].values[:, 0], [-1., 2., 4.])
    np.testing.assert_array_equal(view.maps[1].values[:, 0], [0., .1, .2, .8, .1])
    assert view.maps[0].members == ((start,), (start + 1800,))
    assert view.maps[0].log_y


def test_temporal_lag_draws_a_fallback_as_a_fallback_not_a_candidate_peak(view_store):
    # The reduction's covmax records method `default` where the peak sat on the
    # window's edge or there was no covariance (fluxit-126, walk finding 074/29):
    # its timelag_actual is that edge or the fallback, not a peak.
    root, start = view_store
    path = Store.open(root).reduction_dir_for(1800) / "summary.parquet"
    frame = pd.read_parquet(path)
    col = "CO2_MIXING_RATIO@B"
    frame[f"timelag_actual_{col}"] = [1.5, 3.0]
    frame[f"timelag_applied_{col}"] = [1.5, 0.0]
    frame[f"timelag_method_{col}"] = ["covmax", "default"]
    frame.to_parquet(path, index=False)
    view = temporal_view(root, ViewRequest(("U@A", col), (start, start + 1800)))
    panel = next(c for c in view.curves if c.title.endswith(col))
    traces = {t.column: t.y for t in panel.traces}
    assert list(traces) == [f"actual · {col}", f"applied · {col}", f"fallback · {col}"]
    np.testing.assert_array_equal(traces[f"actual · {col}"], [1.5, np.nan])
    np.testing.assert_array_equal(traces[f"applied · {col}"], [1.5, 0.0])
    np.testing.assert_array_equal(traces[f"fallback · {col}"], [np.nan, 0.0])
    # No fallback in the selection: no fallback trace.
    frame[f"timelag_method_{col}"] = ["covmax", "covmax"]
    frame.to_parquet(path, index=False)
    view = temporal_view(root, ViewRequest(("U@A", col), (start, start + 1800)))
    panel = next(c for c in view.curves if c.title.endswith(col))
    assert [t.column for t in panel.traces] == [f"actual · {col}", f"applied · {col}"]
    np.testing.assert_array_equal(panel.traces[0].y, [1.5, 3.0])


def test_diurnal_uses_real_utc_times_and_reports_counts(view_store):
    root, start = view_store
    view = diurnal_view(root, ViewRequest(("U@A",), (start, start + 1800)))
    panel, = view.curves
    np.testing.assert_array_equal(panel.traces[0].y[:2], [2.5, 5.])
    np.testing.assert_array_equal(panel.counts[:3], [1, 1, 0])
    assert np.isnan(panel.traces[0].y[2])
    assert view.maps[0].values.shape == (48, 1)
    assert view.maps[0].cell_members[(0, 0)] == (start,)
    assert view.maps[0].cell_members[(1, 0)] == (start + 1800,)


def test_diurnal_is_on_the_station_local_standard_clock(view_store):
    # fluxit-126, walk finding 075/64: a local day binned on UTC days showed
    # an extra grey day. At UTC+01:00 the slots starting 00:00 and 00:30 UTC
    # are 01:00 and 01:30 local, in the local day that began at 23:00 UTC.
    root, start = view_store
    Store.open(root).write_metadata_timeline(pd.DataFrame({
        "timestamp_utc": [start, start + 1800], "Site.utc_offset": ["+01:00", "+01:00"]}))
    view = diurnal_view(root, ViewRequest(("U@A",), (start, start + 1800)))
    panel, = view.curves
    assert panel.x_label == "Hour (UTC+01:00)"
    np.testing.assert_array_equal(panel.counts[:4], [0, 0, 1, 1])
    np.testing.assert_array_equal(panel.traces[0].y[2:4], [2.5, 5.])
    day, = view.maps
    assert day.y_label == "Hour (UTC+01:00)" and day.clock_offset == 3600.
    assert day.values.shape == (48, 1)
    # edges are UTC instants: the station's local midnight
    assert day.x_edges[0] == start - 3600 and day.x_edges[1] == start - 3600 + 86400
    assert day.cell_members[(2, 0)] == (start,) and day.cell_members[(3, 0)] == (start + 1800,)
    assert view.caption.startswith("Station local standard time (UTC+01:00).")
    assert not view.messages


@pytest.mark.parametrize("offsets", [["+01:00", "+02:00"], ["-05:30", None]])
def test_diurnal_stays_on_utc_and_says_why_when_the_offset_is_not_one(view_store, offsets):
    root, start = view_store
    Store.open(root).write_metadata_timeline(pd.DataFrame({
        "timestamp_utc": [start, start + 1800], "Site.utc_offset": offsets}))
    view = diurnal_view(root, ViewRequest(("U@A",), (start, start + 1800)))
    assert view.curves[0].x_label == "Hour (UTC)" and view.maps[0].clock_offset is None
    np.testing.assert_array_equal(view.curves[0].counts[:3], [1, 1, 0])
    # The reason is in the caption, not a message: a client shows messages as
    # the station's information line.
    assert view.caption.startswith("UTC clock: ")
    assert not view.messages
    if offsets[1]:
        assert "changes within this selection (UTC+01:00, UTC+02:00)." in view.caption
    else:
        assert "gives no station UTC offset for this selection." in view.caption


def test_diurnal_infers_the_offset_from_the_position_as_the_output_does(view_store):
    # fluxit-235: a store declaring no Site.utc_offset (csi-week) had its
    # daily pattern in UTC while the output placed it at the offset inferred
    # from the station's position. 41 N 96 W is America/Chicago: UTC-06:00,
    # so the slots starting 00:00 and 00:30 UTC are 18:00 and 18:30 local.
    from fluxit.run import _site_utc_offset_s
    from fluxit.slot_metadata import SlotMetadata
    root, start = view_store
    Store.open(root).write_metadata_timeline(pd.DataFrame({
        "timestamp_utc": [start, start + 1800], "Site.latitude": [41., 41.], "Site.longitude": [-96., -96.]}))
    output = _site_utc_offset_s({}, SlotMetadata.from_store(Store.open(root)), [start])
    assert output == -21600
    view = diurnal_view(root, ViewRequest(("U@A",), (start, start + 1800)))
    panel, = view.curves
    assert panel.x_label == "Hour (UTC-06:00)" and view.maps[0].clock_offset == output
    np.testing.assert_array_equal(np.flatnonzero(panel.counts), [36, 37])
    np.testing.assert_array_equal(panel.traces[0].y[36:38], [2.5, 5.])
    assert view.caption.startswith("Station local standard time (UTC-06:00, inferred from the station's position).")
    biomet = diurnal_view(root, ViewRequest(("TA",), stream="biomet", months=("2024-01",)))
    assert biomet.curves[0].x_label == "Hour (UTC-06:00)"
    np.testing.assert_array_equal(np.flatnonzero(biomet.curves[0].counts), [36, 37])


def test_a_declared_offset_wins_over_the_position(view_store):
    root, start = view_store
    Store.open(root).write_metadata_timeline(pd.DataFrame({
        "timestamp_utc": [start, start + 1800], "Site.utc_offset": ["+01:00", "+01:00"],
        "Site.latitude": [41., 41.], "Site.longitude": [-96., -96.]}))
    view = diurnal_view(root, ViewRequest(("U@A",), (start, start + 1800)))
    assert view.curves[0].x_label == "Hour (UTC+01:00)" and view.maps[0].clock_offset == 3600.
    np.testing.assert_array_equal(np.flatnonzero(view.curves[0].counts), [2, 3])
    assert view.caption.startswith("Station local standard time (UTC+01:00).")


def test_diurnal_never_uses_raw_sample_numbers_as_dates(view_store):
    root, start = view_store
    view = diurnal_view(root, ViewRequest(("U@A",), (start,)))
    assert view.messages and not view.curves


def test_relationship_pairs_finite_observations_and_keeps_membership(view_store):
    root, start = view_store
    view = relationship_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start,)))
    assert view.scatter["density"].sum() == 4
    assert set(t for cell in view.scatter["members"] for t in cell) == {start}
    assert view.table_rows[0][0] == 4
    empty = relationship_view(root, ViewRequest(("U@A",), (start,)))
    assert not empty.scatter and empty.messages


@pytest.mark.parametrize("power", [2., -2.])
def test_ogive_integrates_signed_frequency_weighted_power_in_log_frequency(power):
    x, y = binned_ogive([.1, .2, .4, np.nan], [power, power, power, 1000])
    np.testing.assert_allclose(y, power * np.log(.4 / x), atol=1e-14)
    assert y[-1] == 0


def test_ogive_has_no_full_covariance_normalization(view_store):
    root, start = view_store
    result = read_overview(root, ViewRequest(("CO2_MIXING_RATIO@B", "U@A"), (start,)), "ogive")
    assert len(result.curves) == 1 and "not an exact" in result.caption
    expected = binned_ogive([.1, .2, .4], [-1., 2., 4.])[1]
    np.testing.assert_allclose(result.curves[0].traces[0].y, expected)


def test_biomet_diurnal_preserves_units_and_native_values(view_store):
    root, _ = view_store
    result = diurnal_view(root, ViewRequest(("TA",), stream="biomet", months=("2024-01",)))
    assert result.curves[0].y_label == "K"
    np.testing.assert_array_equal(result.curves[0].traces[0].y[:2], [280, 281])


def test_diurnal_is_of_the_half_hours_inside_the_bounds(view_store):
    # fluxit-235: a UI's page shows a period; months alone drew the cycle
    # of every day of the months read.
    root, start = view_store
    whole = read_overview(root, ViewRequest(("TA",), stream="biomet", months=("2024-01",)), "diurnal")
    np.testing.assert_array_equal(whole.curves[0].counts[:2], [1, 1])
    for request in (ViewRequest(("TA",), stream="biomet", months=("2024-01",), bounds=(start + 1800, start + 3600)),
                    # bounds alone read the months they span
                    ViewRequest(("TA",), stream="biomet", bounds=(start + 1800, start + 3600))):
        view = read_overview(root, request, "diurnal")
        panel, = view.curves
        np.testing.assert_array_equal(np.flatnonzero(panel.counts), [1])
        assert panel.traces[0].y[1] == 281.
        assert view.maps[0].counts.sum() == 1
    hf = read_overview(root, ViewRequest(("U@A",), (start, start + 1800), bounds=(start, start + 1800)), "diurnal")
    np.testing.assert_array_equal(np.flatnonzero(hf.curves[0].counts), [0])
    assert hf.maps[0].cell_members == {(0, 0): (start,)}
    outside = read_overview(root, ViewRequest(("TA",), stream="biomet", bounds=(start + 86400, start + 90000)), "diurnal")
    assert not outside.curves and outside.messages
    with pytest.raises(ValueError, match="start before end"):
        read_overview(root, ViewRequest(("TA",), stream="biomet", bounds=(start, start)), "diurnal")


def test_assessment_uses_saved_response_and_exposes_unresolved_classes(view_store):
    root, start = view_store
    # the station's, per period and name (fluxit-124); the default name is
    # the one a pipeline that names none uses
    path = root / "ec/assessment/1800/default/spectral_assessment.json"
    path.parent.mkdir(parents=True)
    # a file that names no tf_source is refused (fluxit-214), so this one says psa
    path.write_text(json.dumps({"config": {"tf_source": "psa"},
                                "tf_params": {"co2": {"1": {"fc": 1., "Fn": 2., "tf_model": "iir"},
                                                    "2": {"fc": 100., "Fn": 2., "tf_model": "iir", "unresolved": True}}}}))
    view = assessment_view(root, ViewRequest(("U@A",), (start,)))
    assert len(view.table_rows) == 2 and view.table_rows[1][5] == "Unresolved"
    trace, = view.curves[0].traces
    np.testing.assert_allclose(trace.y, 1 / (1 + trace.x**2))
    assert view.messages  # legacy assessment has no identity
    assert assessment_view(root, ViewRequest(("U@A",), (start,)), "default").table_rows \
        == view.table_rows
    # another name's overview does not show these fits
    other = read_overview(root, ViewRequest(("U@A",), (start,)), "assessment", assessment="OTHER")
    assert other.table_rows == () and "No saved spectral assessment" in other.messages[0]
    assert "'OTHER'" in other.messages[0]


def test_overviews_do_not_write_to_the_store(view_store):
    root, start = view_store
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    for kind in ("quality", "temporal", "diurnal", "relationship", "ogive", "assessment"):
        read_overview(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800)), kind)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before

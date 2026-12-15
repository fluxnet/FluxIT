"""Display products are engine-owned, exact where stored, and read-only."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, FileEntry, Store
from fluxit.visualization import (
    Trace,
    ViewRequest,
    acf_decay_time,
    available_periods,
    distribution,
    ensemble,
    read_measurements,
    read_meteo,
    read_products,
    read_view,
)


@pytest.fixture
def view_store(tmp_path):
    store = Store.create(tmp_path / "station.fluxit", tmp_path)
    start = 1704067200
    columns = ["U@A", "V@A", "W@A", "CO2_MIXING_RATIO@B"]
    raw = pd.DataFrame({"U@A": [1., 2., 3., 4.], "V@A": [0., 1., 0., -1.],
                        "W@A": [0.1, 0.2, -0.1, -0.2], "CO2_MIXING_RATIO@B": [0.0004, 0.0005, 0.0004, 0.0005]})
    store.write_daily_parquet("2024-01-01", [raw, raw * 2])
    store.manifest.column_schema = columns
    store.manifest.column_sets = [columns]
    store.manifest.file_index = [FileEntry(start, "2024-01-01", 0, 4, "first", 0, [4]),
                                 FileEntry(start + 1800, "2024-01-01", 1, 4, "second", 0, [4])]
    store.save_manifest()
    summary = pd.DataFrame({"timestamp": pd.to_datetime([start, start + 1800], unit="s"),
                            "mean_U@A": [2.5, 5.], "mean_W@A": [0., 0.],
                            "mean_CO2_MIXING_RATIO@B": [0.00045, 0.0009],
                            "wind_speed": [2., 3.], "wind_direction": [0., 90.],
                            "wind_u_unrot": [1., 0.], "wind_v_unrot": [0., 1.],
                            "wind_w_unrot": [0.1, 0.2], "std_W@A": [0.2, 0.3]})
    root = store.reduction_dir_for(1800)
    root.mkdir(parents=True, exist_ok=True)
    summary.to_parquet(root / "summary.parquet", index=False)
    f = [0.1, 0.2, 0.4]
    spectra = pd.DataFrame({"timestamp": summary.timestamp,
                           "freq_bins": [f, f], "S_U@A": [[2., 4., 8.], [4., 8., 16.]],
                           "S_CO2_MIXING_RATIO@B": [[2., 4., 8.], [4., 8., 16.]],
                           "Co_CO2_MIXING_RATIO@B_U@A": [[-1., 2., 4.], [-2., 4., 8.]],
                           "Q_CO2_MIXING_RATIO@B_U@A": [[0., 0., 0.], [0., 0., 0.]],
                           "fft_cov_CO2_MIXING_RATIO@B_U@A": [1., 2.],
                           "fft_var_U@A": [2., 4.], "fft_var_CO2_MIXING_RATIO@B": [2., 4.]})
    lags = [-2., -1., 0., 1., 2.]
    correlations = pd.DataFrame({"timestamp": summary.timestamp, "acf_lags": [lags, lags],
                                "ACF_U@A": [[0.2, 0.5, 1., 0.5, 0.2]] * 2,
                                "CCF_CO2_MIXING_RATIO@B_U@A": [[0.1, 0.8, 0.2, 0.1, 0.]] * 2})
    for kind, frame in (("spectra", spectra), ("correlations", correlations)):
        (root / kind).mkdir()
        frame.to_parquet(root / kind / "2024-01.parquet", index=False)
    store.write_biomet_month("2024-01", pd.DataFrame({BIOMET_TS_START: [start, start + 1800],
                            BIOMET_TS_END: [start + 1800, start + 3600], "TA": [280., 281.]}))
    store.manifest.biomet_months = ["2024-01"]
    store.manifest.biomet_column_schema = ["TA"]
    store.manifest.biomet_units = {"TA": "K"}
    store.save_manifest()
    return store.root, start


def test_native_values_units_and_full_source_periods(view_store):
    root, start = view_store
    trace = read_measurements(root, "U@A", start)
    np.testing.assert_array_equal(trace.y, [1., 2., 3., 4.])
    assert trace.unit == "m/s"
    trace = read_measurements(root, "TA", "2024-01", "biomet")
    np.testing.assert_array_equal(trace.x, [start, start + 1800])
    assert trace.unit == "K"
    assert available_periods(root) == (start, start + 1800)


def test_single_variable_coordinated_products(view_store):
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A",), (start,)))
    np.testing.assert_array_equal(view.series[0].y, [1., 2., 3., 4.])
    np.testing.assert_array_equal(view.spectrum.median, [2., 4., 8.])
    assert view.correlation is not None and view.decay_seconds is not None
    assert view.distributions[0].density.size and view.summary_rows
    assert view.preview_rows[0] == (0., 1.)


def test_range_uses_real_times_summary_means_and_median(view_store):
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A",), (start, start + 1800)))
    np.testing.assert_array_equal(view.series[0].x, [start, start + 1800])
    np.testing.assert_array_equal(view.series[0].y, [2.5, 5.])
    np.testing.assert_array_equal(view.spectrum.median, [3., 6., 12.])
    assert view.time_axis and "interval means" in view.distribution_label


def test_pair_order_preserves_ccf_direction_and_cospectral_signs(view_store):
    root, start = view_store
    forward = read_view(root, ViewRequest(("CO2_MIXING_RATIO@B", "U@A"), (start,)))
    backward = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start,)))
    assert forward.ccf_peak_summary["median"] == -1.
    assert backward.ccf_peak_summary["median"] == 1.
    # Not a pair of w and a gas: no lags the reduction found.
    assert forward.found_lags is None and forward.ccf_peaks_outside is None
    np.testing.assert_array_equal(forward.spectrum.median, [1., 2., 4.])
    np.testing.assert_array_equal(forward.spectrum.signs, [-1., 1., 1.])


def test_fft_normalization_is_not_applied_twice(view_store):
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A",), (start,), normalize_power=True))
    np.testing.assert_array_equal(view.spectrum.median, [1., 2., 4.])


def test_covariance_for_a_pair_is_the_stored_fft_product(view_store):
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800), covariance=True))
    np.testing.assert_array_equal(view.series[0].y, [1., 2.])
    assert view.series[0].unit == "m/s * mol/mol"
    assert view.summary_rows[0][2] == "Reference interval covariances (fast Fourier transform)"


@pytest.mark.parametrize("mode", ["coherence", "phase"])
def test_cross_spectral_helpers_use_ensemble_inputs(view_store, mode):
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800), spectral_mode=mode))
    expected = [0.25] * 3 if mode == "coherence" else [-np.pi, 0., 0.]
    np.testing.assert_allclose(view.spectrum.median, expected)


@pytest.mark.parametrize("mode", ["coherence", "phase"])
def test_cross_spectral_helpers_carry_each_intervals_spread(view_store, mode):
    """The line is the estimate from the mean cross-spectra,
    the percentile bands each interval's own estimate, as a cospectrum's."""
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800), spectral_mode=mode))
    group = view.spectrum
    assert len(group.traces) == 2 and group.bands
    assert [t.column for t in group.traces] == [str(start), str(start + 1800)]
    expected = [0.25] * 3 if mode == "coherence" else [-np.pi, 0., 0.]
    for _a, _b, lo, hi in group.bands:
        np.testing.assert_allclose(np.abs(lo), np.abs(expected))
        np.testing.assert_allclose(np.abs(hi), np.abs(expected))
    one = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start,), spectral_mode=mode))
    assert len(one.spectrum.traces) == 1


def test_actual_grids_are_used_and_extrapolation_is_not_invented():
    group = ensemble([Trace("a", np.array([1., 2., 4.]), np.array([1., 2., 4.])),
                      Trace("b", np.array([2., 3., 4.]), np.array([20., 30., 40.]))])
    np.testing.assert_array_equal(group.x, [2., 4.])
    np.testing.assert_array_equal(group.median, [11., 22.])
    assert ensemble([Trace("a", np.array([1.]), np.array([1.])),
                     Trace("b", np.array([2.]), np.array([2.]))]) is None


def test_acf_marker_is_positive_lag_decay_not_an_integral_or_window_end():
    assert acf_decay_time([-3, -1, 0, 1, 3], [0., 0.2, 1., 0.5, 0.]) == pytest.approx(1 + (0.5 - 1 / np.e) / 0.5 * 2)
    assert acf_decay_time([0, 1, 2], [1., 0.9, 0.8]) is None


def test_projected_reads_and_missing_products_do_not_change_store(view_store):
    root, start = view_store
    before = {p: p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}
    frame = read_products(root, "spectra", ("S_U@A",), (start,))
    assert len(frame) == 1 and set(frame) == {"timestamp", "S_U@A"}
    view = read_view(root, ViewRequest(("V@A",), (start,)))
    assert view.series and view.spectrum is None and view.messages
    assert before == {p: p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


def test_constant_and_missing_distributions_are_safe():
    assert not distribution("missing", [np.nan]).density.size
    constant = distribution("constant", np.ones(50))
    assert constant.density.size and not constant.kde_density.size
    np.testing.assert_array_equal(constant.centers, [1.])


def test_wind_scatter_aligns_jointly_valid_samples(view_store):
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A",), (start,), include_wind=True))
    assert view.wind["mode"] == "single"
    assert len(view.wind["u"]) == len(view.wind["v"]) == len(view.wind["w"]) == 4


def test_frequency_normalization_uses_the_engine_canopy_displacement(view_store):
    root, start = view_store
    store = Store.open(root)
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start],
        "Site.canopy_height": [1.], "instrument.A.type": ["anemometer"],
        "instrument.A.height": [4.]}))
    view = read_view(root, ViewRequest(("U@A",), (start,), normalize_frequency=True))
    np.testing.assert_allclose(view.spectrum.x, np.array([0.1, 0.2, 0.4]) * (4 - 0.67))


def test_missing_normalization_and_daynight_context_is_explained(view_store):
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A",), (start,), normalize_frequency=True))
    assert view.spectrum is None and any("height" in m for m in view.messages)
    view = read_view(root, ViewRequest(("U@A",), (start,), condition="day"))
    assert not view.series and any("coordinates" in m for m in view.messages)


def test_day_and_night_filter_all_panels_consistently(view_store):
    root, start = view_store
    store = Store.open(root)
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start],
        "Site.latitude": [0.], "Site.longitude": [0.]}))
    night = read_view(root, ViewRequest(("U@A",), (start, start + 1800), condition="night"))
    day = read_view(root, ViewRequest(("U@A",), (start, start + 1800), condition="day"))
    assert night.used_count == 2 and night.series and night.spectrum
    assert not day.series and not day.spectrum


@pytest.mark.parametrize("declination", [0.0, 11.0])
def test_wind_ensemble_uses_existing_planar_fit_selection(view_store, declination):
    root, start = view_store
    Store.open(root).write_metadata_timeline(pd.DataFrame({
        "timestamp_utc": [start], "Site.magnetic_offset": [declination]}))
    view = read_view(root, ViewRequest(("U@A",), (start, start + 1800), include_wind=True))
    assert view.wind["mode"] == "ensemble"
    assert sum(view.wind["sector_counts"]) == 2
    assert "not applied" in view.wind["text"]
    # The rose is in geographic north; the planar fit's sectors (magnetic)
    # are drawn turned by D (fluxit-240).
    assert view.wind["sector_edges"].tolist() == [30.0 * i for i in range(13)]
    assert view.wind["declination"] == declination
    np.testing.assert_allclose(view.wind["plane_sector_edges"],
                               np.mod(np.arange(12) * 30.0 + declination, 360.0))


def test_phase_shift_is_a_preview_and_does_not_mutate_the_stored_arrays(view_store):
    root, start = view_store
    original = read_products(root, "spectra", ("Co_CO2_MIXING_RATIO@B_U@A",), (start,))
    view = read_view(root, ViewRequest(("CO2_MIXING_RATIO@B", "U@A"), (start,), shift_seconds=1.))
    np.testing.assert_allclose(view.spectrum.median,
                               np.abs(np.array([-1., 2., 4.]) * np.cos(2 * np.pi * np.array([.1, .2, .4]))))
    reread = read_products(root, "spectra", ("Co_CO2_MIXING_RATIO@B_U@A",), (start,))
    np.testing.assert_array_equal(original.iloc[0, 1], reread.iloc[0, 1])


def test_meteo_small_multiples_preserve_native_values_and_timestamps(view_store):
    root, start = view_store
    view = read_meteo(root, ("2024-01",))
    assert len(view.series) == 1 and view.time_axis
    np.testing.assert_array_equal(view.series[0].x, [start, start + 1800])
    np.testing.assert_array_equal(view.series[0].y, [280., 281.])
    assert view.series[0].unit == "K"


def test_raw_view_during_preparation_does_not_read_products_being_replaced(view_store, monkeypatch):
    from fluxit import visualization

    def forbidden(*args, **kwargs):
        raise AssertionError("Reference products are being replaced")
    monkeypatch.setattr(visualization, "read_products", forbidden)
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A",), (start,), include_reduction=False))
    assert view.series and view.spectrum is None and not view.reduction_ready


def test_coherence_ignores_empty_frequency_bins_in_real_store_grids(view_store):
    root, start = view_store
    path = root / "ec/reduction/1800/spectra/2024-01.parquet"
    frame = pd.read_parquet(path)
    frame["freq_bins"] = [[np.nan, .2, .4]] * 2
    frame.to_parquet(path, index=False)
    view = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800), spectral_mode="coherence"))
    np.testing.assert_allclose(view.spectrum.x, [.2, .4])
    np.testing.assert_allclose(view.spectrum.median, [.25, .25])
    assert view.spectrum.contributors == 2


def test_cross_spectral_ensemble_uses_common_domain_of_different_grids(view_store):
    root, start = view_store
    path = root / "ec/reduction/1800/spectra/2024-01.parquet"
    frame = pd.read_parquet(path)
    frame["freq_bins"] = [[.1, .2, .4], [.2, .4, .8]]
    frame.to_parquet(path, index=False)
    view = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800), spectral_mode="coherence"))
    np.testing.assert_allclose(view.spectrum.x, [.2, .4])
    assert view.spectrum.contributors == 2


def test_two_distributions_have_explicit_independent_relative_density(view_store):
    root, start = view_store
    view = read_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start,)))
    assert all(d.relative and np.max(d.density) == 1 for d in view.distributions)


def test_primary_wind_interval_means_use_the_preserved_pre_rotation_vector(view_store):
    root, start = view_store
    Store.open(root).write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start],
        "instrument.A.type": ["anemometer"]}))
    view = read_view(root, ViewRequest(("U@A",), (start, start + 1800)))
    np.testing.assert_array_equal(view.series[0].y, [1., 0.])
    assert view.series[0].basis == "Pre-rotation reference means"
    assert view.summary_columns[:3] == ("Variable", "Unit", "Basis")

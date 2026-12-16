import numpy as np
import pandas as pd

from fluxit.visualization_gaps import covariance_gaps
from test_visualization import view_store as view_store


def test_missing_pairs_are_grouped_by_stored_reason_without_changing_values():
    periods = tuple(1704067200 + i * 1800 for i in range(5))
    summary = pd.DataFrame({'timestamp': pd.to_datetime(periods[:4], unit='s'),
                            'n_valid_W@A': [18000] * 4,
                            'n_valid_CO2@B': [0, 0, 18000, 18000]})
    products = pd.DataFrame({'timestamp': summary.timestamp, 'cov': [np.nan, np.nan, 1.5, np.nan]})
    before = products.copy(deep=True)
    gaps, count = covariance_gaps(('W@A', 'CO2@B'), periods, summary, products, 'cov')
    assert count == 1 and len(gaps) == 3
    assert (gaps[0].start, gaps[0].end, gaps[0].count) == (periods[0], periods[2], 2)
    assert 'CO2@B: zero valid samples' in gaps[0].reason
    assert 'No finite fast-Fourier-transform covariance' in gaps[1].reason
    assert 'No reference reduction' in gaps[2].reason
    pd.testing.assert_frame_equal(products, before)


def test_covariance_view_counts_finite_pairs_and_exposes_gap_evidence(view_store):
    from fluxit.visualization import read_view, ViewRequest
    root, start = view_store
    path = root / 'ec/reduction/1800/spectra/2024-01.parquet'
    spectra = pd.read_parquet(path)
    key = 'fft_cov_CO2_MIXING_RATIO@B_U@A'
    spectra.loc[0, key] = np.nan
    spectra.to_parquet(path, index=False)
    path = root / 'ec/reduction/1800/summary.parquet'
    summary = pd.read_parquet(path)
    summary['n_valid_CO2_MIXING_RATIO@B'] = [0, 18000]
    summary.to_parquet(path, index=False)
    view = read_view(root, ViewRequest(('U@A', 'CO2_MIXING_RATIO@B'), (start, start + 1800), covariance=True))
    assert view.used_count == 1 and view.selected_count == 2
    assert view.gaps[0].start == start and view.gaps[0].end == start + 1800
    assert 'zero valid samples' in view.gaps[0].reason
    np.testing.assert_equal(view.series[0].y, [np.nan, 2.])

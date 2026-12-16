"""The stored ACF/CCF: two-zone lag grid, float32, streamed by month.

The correlations are a display product read by a UI — they need to be
legible on a plot, not numerically exact — and at full resolution they were
89 % of the reduction's bytes (docs/evidence/2026-09-06-performance-notes.md §4). The *computation* is
untouched (same FFTs, pinned by test_onboard_spectra_parity); what changed is
what gets stored: every lag within ±CCF_DENSE_LAG_S, every
CCF_SPARSE_STRIDE-th beyond, as float32.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.onboard_products import (
    CCF_DENSE_LAG_S, CCF_MAX_LAG_S, CCF_SPARSE_STRIDE,
    SpectralSettings, _corr_lag_keep, compute_slot_spectra,
)


# ---------------------------------------------------------------------------
# _corr_lag_keep — the grid itself
# ---------------------------------------------------------------------------

def test_grid_is_symmetric_and_contains_zero_and_the_ends():
    fs = 20.0
    mlag = int(CCF_MAX_LAG_S * fs)          # 400
    keep = _corr_lag_keep(mlag, fs)
    lags = keep - mlag
    assert (lags == -lags[::-1]).all(), "grid must be symmetric"
    assert 0 in lags
    assert lags[0] == -mlag and lags[-1] == mlag


def test_grid_is_dense_inside_and_strided_outside():
    fs = 20.0
    mlag = int(CCF_MAX_LAG_S * fs)
    dense = int(CCF_DENSE_LAG_S * fs)       # 40
    lags = _corr_lag_keep(mlag, fs) - mlag
    inner = lags[np.abs(lags) <= dense]
    assert (np.diff(inner) == 1).all(), "full resolution inside the dense zone"
    outer = lags[lags > dense]
    assert (np.diff(outer) == CCF_SPARSE_STRIDE).all()
    # 2*40+1 dense + 2*45 sparse = 171 of the full 801
    assert len(lags) == 2 * dense + 1 + 2 * ((mlag - dense) // CCF_SPARSE_STRIDE)


def test_grid_degenerates_gracefully_at_low_rates():
    # Slow data (the 30-min-slot test sites): mlag can be 0.
    assert list(_corr_lag_keep(0, 0.001)) == [0]


# ---------------------------------------------------------------------------
# compute_slot_spectra — what lands in the row
# ---------------------------------------------------------------------------

def _slot_row(fs=20.0, n=36000, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    df = pd.DataFrame({
        "W@A": np.sin(2 * np.pi * 0.05 * t) + 0.3 * rng.standard_normal(n),
        "CO2_MIXING_RATIO@B": np.roll(
            np.sin(2 * np.pi * 0.05 * t), 6) + 0.3 * rng.standard_normal(n),
    })
    return compute_slot_spectra(df, list(df.columns), timestamp="2025-01-01 00:00:00",
                                file_id="x", fs=fs,
                                settings=SpectralSettings())


def test_correlations_are_float32_on_the_shared_grid():
    row = _slot_row()
    lags = row["acf_lags"]
    assert isinstance(lags, np.ndarray) and lags.dtype == np.float32
    for key in ("ACF_W@A", "ACF_CO2_MIXING_RATIO@B",
                "CCF_CO2_MIXING_RATIO@B_W@A"):
        arr = row[key]
        assert isinstance(arr, np.ndarray), f"{key} must be an ndarray"
        assert arr.dtype == np.float32
        assert len(arr) == len(lags)


def test_acf_is_one_at_lag_zero():
    row = _slot_row()
    lags = row["acf_lags"]
    i0 = int(np.argmin(np.abs(lags)))
    assert lags[i0] == 0.0
    assert row["ACF_W@A"][i0] == pytest.approx(1.0, abs=1e-6)


def test_kept_lags_equal_the_full_resolution_values():
    """Subsampling must not change a single kept value — only drop between."""
    fs, n = 20.0, 4096
    rng = np.random.default_rng(3)
    x = rng.standard_normal(n)
    df = pd.DataFrame({"W@A": x})
    row = compute_slot_spectra(df, ["W@A"], timestamp="2025-01-01 00:00:00",
                               file_id="x", fs=fs, settings=SpectralSettings())
    # Full-resolution reference, straight from numpy.
    from scipy.signal import detrend
    d = detrend(x, type="linear")
    mlag = min(int(CCF_MAX_LAG_S * fs), n - 1)
    full = np.correlate(d, d, "full") / np.sum(d * d)
    center = n - 1
    ref = full[center - mlag: center + mlag + 1]
    keep = _corr_lag_keep(mlag, fs)
    np.testing.assert_allclose(row["ACF_W@A"], ref[keep].astype(np.float32),
                               rtol=0, atol=2e-6)


def test_the_shrink_is_roughly_ninefold():
    fs = 20.0
    mlag = int(CCF_MAX_LAG_S * fs)
    kept = len(_corr_lag_keep(mlag, fs))
    full = 2 * mlag + 1
    shrink = (full * 8) / (kept * 4)        # float64 full → float32 kept
    assert shrink > 8.5, f"expected ~9×, got {shrink:.1f}×"

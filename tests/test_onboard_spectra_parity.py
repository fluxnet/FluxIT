"""Parity golden tests for the vectorised onboard spectral block (Part B).

B.2 (cached segment FFTs), B.3 (FFT correlations) and B.4 (searchsorted/bincount
log-binning) are pure performance refactors: their output MUST stay numerically
identical to the scipy-based reference implementations, because the EddyPro↔fluxit
comparison rests on these stored values. Each test asserts float-tolerance
equality against the reference on realistic data.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.signal import detrend as _sdetrend

from fluxit.onboard_products import (
    _welch_psd, _welch_csd, _compute_acf, _compute_ccf,
    _welch_segment_ffts, _fft_xcorr, _log_bin_fixed,
    spectral_columns, CCF_MAX_LAG_S,
)


def _slot(n=32768, ncol=5, seed=0):
    rng = np.random.default_rng(seed)
    cols = {c: rng.standard_normal(n) + 0.1 * np.cumsum(rng.standard_normal(n))
            for c in "wtcqp"[:ncol]}
    return {c: v - v.mean() for c, v in cols.items()}


def test_cached_fft_matches_scipy_welch_psd_csd():
    """B.2 — PSD and CSD from cached segment FFTs equal scipy welch/csd."""
    fs, window = 20.0, "hamming"
    cols = _slot()
    nperseg = next(len(v) for v in cols.values())
    ffts, freqs, scale_dbl, _ = _welch_segment_ffts(cols, nperseg, fs, window)
    fnodc = freqs[1:]
    for c, x in cols.items():
        psd_new = (np.mean(ffts[c].real**2 + ffts[c].imag**2, axis=0) * scale_dbl)[1:]
        f_ref, psd_ref = _welch_psd(x, fs, nperseg, window, False)
        assert np.allclose(f_ref, fnodc)
        assert np.allclose(psd_new, psd_ref, rtol=1e-9, atol=1e-12)
    for x, y in itertools.combinations(sorted(cols), 2):
        co_new = (np.real(np.mean(np.conj(ffts[x]) * ffts[y], axis=0)) * scale_dbl)[1:]
        _, co_ref = _welch_csd(cols[x], cols[y], fs, nperseg, window, False)
        assert np.allclose(co_new, co_ref, atol=1e-9)   # sign + magnitude


def test_fft_correlations_match_scipy_correlate():
    """B.3 — ACF/CCF from a single rfft per column equal correlate()-based refs."""
    fs = 20.0
    cols = _slot()
    n = next(len(v) for v in cols.values())
    mlag = min(int(CCF_MAX_LAG_S * fs), n - 1)
    nfft = 1
    while nfft < n + mlag:
        nfft <<= 1
    det = {c: _sdetrend(v, type="linear") for c, v in cols.items()}
    rf = {c: np.fft.rfft(det[c], nfft) for c in cols}
    ss = {c: float(np.sum(det[c] ** 2)) for c in cols}
    for c in cols:
        new = _fft_xcorr(rf[c], rf[c], ss[c], ss[c], mlag, fs)
        _, ref = _compute_acf(cols[c], fs, CCF_MAX_LAG_S)
        assert np.allclose(new, ref, atol=1e-12)
    for x, y in itertools.combinations(sorted(cols), 2):
        new = _fft_xcorr(rf[x], rf[y], ss[x], ss[y], mlag, fs)
        _, ref = _compute_ccf(cols[x], cols[y], fs, CCF_MAX_LAG_S)
        assert np.allclose(new, ref, atol=1e-12)


def test_log_binning_matches_reference_incl_nan():
    """B.4 — searchsorted/bincount binning matches the per-bin np.mean, including
    NaN placement (empty bin → NaN; a bin with a non-finite value → NaN)."""
    fs = 20.0
    f = np.arange(1, 16385) * fs / 32768
    fmin, fmax, nb = 1 / 1800, fs / 2, 100
    edges = np.array([fmin * math.exp(i * math.log(fmax / fmin) / nb)
                      for i in range(nb + 1)])
    centers = np.full(nb, np.nan)
    rng = np.random.default_rng(2)
    vals = rng.standard_normal(len(f))
    vals[5] = np.nan   # exercise NaN propagation into its bin

    def ref(fv, values):
        r = np.full(nb, np.nan)
        for i in range(nb):
            sel = (fv > edges[i]) & (fv <= edges[i + 1])
            if np.any(sel):
                r[i] = float(np.mean(values[sel]))
        return r

    new = _log_bin_fixed(f, vals, edges, centers)
    r = ref(f, vals)
    assert np.array_equal(np.isnan(new), np.isnan(r))
    both = ~(np.isnan(new) | np.isnan(r))
    assert np.allclose(new[both], r[both])


def test_spectral_columns_selects_science_roles_only():
    """B.1 — science roles get the full treatment; diagnostics are excluded."""
    cols = ["W@A", "U@A", "V@A", "T_SONIC@A",
            "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B",
            "GA_DIAG@B", "T_CELL@B", "PRESS_CELL@B", "SA_DIAG@A"]
    sel = spectral_columns(cols)
    assert set(sel) == {"W@A", "U@A", "V@A", "T_SONIC@A",
                        "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"}
    assert not any(d in sel for d in ("GA_DIAG@B", "T_CELL@B", "PRESS_CELL@B", "SA_DIAG@A"))

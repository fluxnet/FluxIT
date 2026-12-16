"""Vitale et al. (2024) pre-whitening time lag detection.

Implements the PW and PWB methods from:

    Vitale, Fratini et al. (2024) "A pre-whitening with block-bootstrap
    cross-correlation procedure for temporal alignment of data sampled by
    eddy covariance systems". Environmental and Ecological Statistics,
    31:219-244.

Two flavours of the same core algorithm:

1. **vitale_pw** — AR pre-whitening + CCF peak detection across 4
   variable combinations (scalar-W and scalar-T, filtered by each
   variable's AR model). Fast, effective for moderate-signal fluxes.
2. **vitale_pwb** — adds block-bootstrap resampling on top of PW,
   yielding a distribution of lag estimates. The mode (MAP) is the
   reference lag; the 95% HDI quantifies uncertainty. Designed for
   weak-signal fluxes (CH4, N2O).

Both methods always use W and T_sonic from the current sonic anemometer
as reference variables, evaluating all 4 combinations and selecting the
one with the strongest cross-correlation at the detected lag.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy.fft import irfft, next_fast_len, rfft
from scipy.stats import gaussian_kde

from fluxit.columns import resolve_column
from fluxit.kernels import PURE_PYTHON_ENV, fallback_warning, pure_python
from fluxit.metadata import resolve_sampling_frequency
from fluxit.steps.raw.compensate_timelag import (
    _apply_shift,
    _nominal_lag_samples,
    _select_timelag_columns,
)

logger = logging.getLogger("fluxit")

#: ``raw.compensate_timelag.vitale.max_lag`` unset: the search window, +/- s.
VITALE_MAX_LAG_S = 10.0
#: The bootstrap replicates of ``vitale_pw`` (none) and ``vitale_pwb`` when
#: ``raw.compensate_timelag.vitale.n_boot`` is unset; set, it serves both.
VITALE_PW_N_BOOT = 0
VITALE_PWB_N_BOOT = 99

# The Levinson-Durbin recursion of `_fit_ar` runs compiled
# (`_timelag_kernels.pyx`) when the extension is built; `_fit_ar_py` is the
# fallback and the parity reference (tests/test_fit_ar_parity.py).
try:
    if pure_python():
        raise ImportError(PURE_PYTHON_ENV)
    from fluxit.steps.raw._timelag_kernels import levinson_aic as _levinson_aic_c
    TIMELAG_KERNELS = "fluxit"
except ImportError:  # installed without a C compiler
    _levinson_aic_c = None
    TIMELAG_KERNELS = "python"
    logger.warning(fallback_warning(
        "fluxit.steps.raw._timelag_kernels",
        "the Vitale timelag's AR fit runs in pure Python (slower)"))


# ──────────────────────────────────────────────────────────────────────
# Stationarity test
# ──────────────────────────────────────────────────────────────────────

def _bvr_test(x: np.ndarray) -> float:
    """Breitung (2002) non-parametric variance ratio test for unit root.

    Computes the variance ratio statistic rho as described in Eq. (5) of
    Breitung (2002) "Nonparametric tests for unit roots and cointegration",
    Journal of Econometrics, 108, 343-363.

    Implementation follows the ``egcm`` R package (``bvr_rho``).

    Returns the p-value. Small p-values indicate stationarity (reject
    H0: unit root).
    """
    clean = x[np.isfinite(x)]
    n = len(clean)
    if n < 25:
        return 1.0  # cannot test, assume non-stationary

    y = clean - clean.mean()
    ys = np.cumsum(y)
    rho_num = np.sum(ys**2) / (n**2)
    rho_den = np.sum(y**2) / n
    if rho_den == 0:
        return 1.0
    rho = (rho_num / rho_den) / n

    return _bvr_p_value(rho, n)


# Breitung variance ratio quantile table (from egcm R package).
# Rows: quantile levels. Columns: sample sizes.
_BVR_QUANTILES = np.array([
    1e-04, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.975, 0.99, 0.999, 0.9999
])
_BVR_SAMPLE_SIZES = np.array([25, 50, 100, 250, 500, 750, 1000, 1250, 2500])
_BVR_TABLE = np.array([
    # n=25
    [0.00175316, 0.00372825, 0.00474477, 0.00605469, 0.00812845, 0.01158424,
     0.02365180, 0.05150552, 0.06791163, 0.07835686, 0.08496507, 0.09022553,
     0.09624903, 0.09858732],
    # n=50
    [0.00125879, 0.00348407, 0.00453078, 0.00582062, 0.00776086, 0.01125028,
     0.02306659, 0.05138834, 0.06765402, 0.07834218, 0.08528510, 0.09053027,
     0.09619296, 0.09854644],
    # n=100
    [0.00126647, 0.00341968, 0.00446998, 0.00573010, 0.00767811, 0.01118120,
     0.02300858, 0.05098426, 0.06741637, 0.07762987, 0.08457635, 0.08989563,
     0.09607840, 0.09813748],
    # n=250
    [0.00135395, 0.00336085, 0.00444188, 0.00572264, 0.00769140, 0.01127176,
     0.02325642, 0.05127423, 0.06740407, 0.07780595, 0.08456856, 0.09007893,
     0.09657287, 0.09859241],
    # n=500
    [0.00133279, 0.00337853, 0.00443291, 0.00566730, 0.00759119, 0.01110616,
     0.02292996, 0.05128045, 0.06773066, 0.07809134, 0.08472297, 0.08985072,
     0.09607160, 0.09797564],
    # n=750
    [0.00127272, 0.00334326, 0.00443761, 0.00567837, 0.00765416, 0.01108284,
     0.02330063, 0.05106446, 0.06724741, 0.07790291, 0.08475436, 0.09012961,
     0.09598939, 0.09829909],
    # n=1000
    [0.00142856, 0.00337983, 0.00448136, 0.00574443, 0.00770971, 0.01113694,
     0.02310064, 0.05129686, 0.06783212, 0.07824661, 0.08475272, 0.08995300,
     0.09619913, 0.09857026],
    # n=1250
    [0.00122163, 0.00335627, 0.00436452, 0.00562010, 0.00754792, 0.01106248,
     0.02303447, 0.05115548, 0.06758963, 0.07812339, 0.08495407, 0.09031622,
     0.09594185, 0.09802276],
    # n=2500
    [0.00139937, 0.00328278, 0.00431276, 0.00561089, 0.00756358, 0.01093044,
     0.02280602, 0.05107225, 0.06730529, 0.07801198, 0.08535374, 0.09046797,
     0.09637816, 0.09842520],
])


def _bvr_p_value(rho: float, n: int) -> float:
    """Interpolate p-value from the BVR quantile table.

    Mirrors ``quantile_table_interpolate`` from the egcm R package.
    """
    sizes = _BVR_SAMPLE_SIZES
    table = _BVR_TABLE
    quantiles = _BVR_QUANTILES

    if n < sizes[0]:
        return np.nan

    # Find bracketing sample sizes
    idx = np.searchsorted(sizes, n, side="right") - 1
    idx = max(0, min(idx, len(sizes) - 1))

    # Interpolate rho -> quantile for the lower bracket
    p1 = np.interp(rho, table[idx], quantiles, left=quantiles[0], right=quantiles[-1])

    if idx < len(sizes) - 1:
        # Interpolate for upper bracket and blend
        p2 = np.interp(rho, table[idx + 1], quantiles, left=quantiles[0], right=quantiles[-1])
        n1, n2 = sizes[idx], sizes[idx + 1]
        p = p1 * (n2 - n) / (n2 - n1) + p2 * (n - n1) / (n2 - n1)
    else:
        p = p1

    return float(p)


def _is_stationary(x: np.ndarray, significance: float = 0.01) -> bool:
    """Test stationarity using Breitung (2002) variance ratio test.

    Returns True if the series is stationary at the given significance
    level (i.e. p-value < significance: reject H0 of unit root).
    """
    p = _bvr_test(x)
    return p < significance


# ──────────────────────────────────────────────────────────────────────
# AR fitting and filtering
# ──────────────────────────────────────────────────────────────────────

def _ar_max_order(n: int) -> int:
    """R's ``ar()`` default order ceiling, capped at 500."""
    max_order = min(int(100 * np.log10(n)), n // 3)
    return max(1, min(max_order, 500))


def _autocov_biased(clean: np.ndarray, max_order: int) -> np.ndarray:
    """Biased autocovariances r[0..max_order] of a centred series, all at
    once by FFT — the sums `_fit_ar_py` forms with one dot product per lag,
    to floating-point rounding."""
    n = clean.size
    nfft = next_fast_len(n + max_order)
    spec = rfft(clean, nfft)
    return irfft(spec * np.conj(spec), nfft)[:max_order + 1] / n


def _fit_ar(x: np.ndarray) -> np.ndarray:
    """Fit AR(p) model to *x* with AIC-selected order via Levinson-Durbin.

    Mirrors R's ``ar(x, aic=TRUE, method="yule-walker")``: biased
    autocovariance estimator and Levinson-Durbin recursion, which yields
    coefficients and innovation variances for all orders 0..max_order in
    a single pass instead of refitting per order. The autocovariances come
    from one FFT and the recursion runs compiled; `_fit_ar_py` is the
    same algorithm in pure Python (the fallback without the extension).
    The two agree to rounding; the selected order and the detected lag
    were checked equal on real slots (docs/evidence/2026-09-11-fit-ar.md).

    Returns the AR coefficients of the AIC-best order, or an empty array
    if order 0 (white noise) wins or fitting fails.
    """
    if _levinson_aic_c is None:
        return _fit_ar_py(x)
    clean = x[np.isfinite(x)]
    n = len(clean)
    if n < 10:
        return np.array([])
    max_order = _ar_max_order(n)
    clean = clean - clean.mean()
    r = _autocov_biased(clean, max_order)
    if r[0] <= 0:
        return np.array([])
    return _levinson_aic_c(np.ascontiguousarray(r, dtype=np.float64), n)


def _fit_ar_py(x: np.ndarray) -> np.ndarray:
    """`_fit_ar` in pure Python: one dot product per autocovariance lag and
    the Levinson-Durbin recursion on numpy slices. The reference the
    compiled path is checked against, and the fallback without it."""
    clean = x[np.isfinite(x)]
    n = len(clean)
    if n < 10:
        return np.array([])

    max_order = min(int(100 * np.log10(n)), n // 3)
    max_order = max(1, min(max_order, 500))

    clean = clean - clean.mean()

    # Biased autocovariances r[0..max_order] (matches Yule-Walker MLE / R default)
    r = np.empty(max_order + 1)
    r[0] = np.dot(clean, clean) / n
    if r[0] <= 0:
        return np.array([])
    for k in range(1, max_order + 1):
        r[k] = np.dot(clean[:-k], clean[k:]) / n

    # AIC for order 0 (white noise) is the baseline to beat
    best_aic = n * np.log(r[0])
    best_coefs = np.array([])

    a = np.zeros(max_order)  # current coefficients a_1..a_p (in-place updated)
    sigma2 = r[0]
    for p in range(1, max_order + 1):
        # Reflection coefficient k_p = (r[p] - sum_{j=1..p-1} a_j r[p-j]) / sigma2_{p-1}
        if p == 1:
            num = r[1]
        else:
            num = r[p] - np.dot(a[:p-1], r[p-1:0:-1])
        kp = num / sigma2

        # Update coefs: a_new[j] = a_old[j] - k_p * a_old[p-j], a_new[p] = k_p
        if p == 1:
            a[0] = kp
        else:
            a[:p-1] = a[:p-1] - kp * a[:p-1][::-1]
            a[p-1] = kp

        sigma2 = sigma2 * (1.0 - kp * kp)
        if sigma2 <= 0:
            break

        aic = n * np.log(sigma2) + 2 * p
        if aic < best_aic:
            best_aic = aic
            best_coefs = a[:p].copy()

    return best_coefs


def _ar_filter(x: np.ndarray, ar_coefs: np.ndarray) -> np.ndarray:
    """Apply AR filter: x_filtered[t] = x[t] - sum(ar_i * x[t-i]).

    This is the convolution filter (1, -ar_1, -ar_2, ...) applied to x,
    equivalent to R's stats::filter(x, c(1, -ar), method="convolution", sides=1).
    """
    if len(ar_coefs) == 0:
        return x.copy()
    filt = np.concatenate([[1.0], -ar_coefs])
    # Convolve and take the valid portion aligned to the right (causal)
    n = len(x)
    p = len(ar_coefs)
    out = np.convolve(x, filt, mode="full")[:n]
    # First p values are incomplete — set to NaN
    out[:p] = np.nan
    return out


# ──────────────────────────────────────────────────────────────────────
# CCF computation
# ──────────────────────────────────────────────────────────────────────

def _ccf(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Cross-correlation function for lags in [-max_lag, +max_lag].

    Returns array of length 2*max_lag+1 with correlation (not covariance)
    values. Index max_lag corresponds to lag 0.
    """
    valid = np.isfinite(x) & np.isfinite(y)
    xc = x.copy()
    yc = y.copy()
    xc[~valid] = 0.0
    yc[~valid] = 0.0
    xc -= np.nanmean(x[valid])
    yc -= np.nanmean(y[valid])
    xc[~valid] = 0.0
    yc[~valid] = 0.0

    sx = np.sqrt(np.sum(xc**2))
    sy = np.sqrt(np.sum(yc**2))
    if sx == 0 or sy == 0:
        return np.zeros(2 * max_lag + 1)

    # Full cross-correlation via FFT
    n = len(xc)
    fft_size = 1
    while fft_size < 2 * n:
        fft_size *= 2
    fx = np.fft.rfft(xc, fft_size)
    fy = np.fft.rfft(yc, fft_size)
    cc_full = np.fft.irfft(fx * np.conj(fy), fft_size)[:n]
    # Negative lags
    cc_neg = np.fft.irfft(np.conj(fx) * fy, fft_size)[:n]

    # Assemble: [-max_lag, ..., -1, 0, 1, ..., max_lag]
    out = np.zeros(2 * max_lag + 1)
    for k in range(max_lag + 1):
        if k < n:
            out[max_lag + k] = cc_full[k]
        if k > 0 and k < n:
            out[max_lag - k] = cc_neg[k]

    out /= (sx * sy)
    return out


def _cross_covariance_full(x: np.ndarray, y: np.ndarray,
                           max_lag: int) -> np.ndarray:
    """Cross-covariance function for lags in [-max_lag, +max_lag].

    Used to retrieve the covariance at the lag detected by the
    pre-whitened CCF. Index max_lag corresponds to lag 0.
    """
    valid = np.isfinite(x) & np.isfinite(y)
    xc = x.copy()
    yc = y.copy()
    xc[~valid] = 0.0
    yc[~valid] = 0.0
    mx = np.nanmean(x[valid])
    my = np.nanmean(y[valid])
    xc -= mx
    yc -= my
    xc[~valid] = 0.0
    yc[~valid] = 0.0

    nv = valid.sum()
    if nv < 2:
        return np.zeros(2 * max_lag + 1)

    n = len(xc)
    fft_size = 1
    while fft_size < 2 * n:
        fft_size *= 2
    fx = np.fft.rfft(xc, fft_size)
    fy = np.fft.rfft(yc, fft_size)
    cc_full = np.fft.irfft(fx * np.conj(fy), fft_size)[:n]
    cc_neg = np.fft.irfft(np.conj(fx) * fy, fft_size)[:n]

    out = np.zeros(2 * max_lag + 1)
    for k in range(max_lag + 1):
        if k < n:
            out[max_lag + k] = cc_full[k]
        if k > 0 and k < n:
            out[max_lag - k] = cc_neg[k]

    out /= (nv - 1)
    return out


# ──────────────────────────────────────────────────────────────────────
# HDI and MAP
# ──────────────────────────────────────────────────────────────────────

def _hdi(samples: np.ndarray, cred_mass: float = 0.95) -> tuple[int, int]:
    """Highest Density Interval: shortest interval containing cred_mass
    fraction of the samples. Returns (lower, upper) as integer indices."""
    sorted_samples = np.sort(samples)
    n = len(sorted_samples)
    interval_size = max(1, int(np.ceil(cred_mass * n)))
    if interval_size >= n:
        return int(sorted_samples[0]), int(sorted_samples[-1])

    widths = sorted_samples[interval_size:] - sorted_samples[:n - interval_size]
    best = int(np.argmin(widths))
    return int(sorted_samples[best]), int(sorted_samples[best + interval_size])


def _map_estimate(samples: np.ndarray) -> int:
    """Mode of distribution via KDE (Maximum A Posteriori estimate).

    Returns the value rounded to nearest integer (sample index).
    """
    if len(samples) < 3:
        return int(np.median(samples))
    # Add tiny jitter to avoid singular KDE (as in R code)
    jittered = samples + np.random.normal(0, 0.001, len(samples))
    try:
        kde = gaussian_kde(jittered)
        grid = np.linspace(samples.min() - 1, samples.max() + 1,
                           min(1000, len(samples) * 10))
        density = kde(grid)
        return int(round(grid[np.argmax(density)]))
    except Exception:
        return int(np.median(samples))


# ──────────────────────────────────────────────────────────────────────
# Block bootstrap
# ──────────────────────────────────────────────────────────────────────

def _block_bootstrap_pair(x: np.ndarray, y: np.ndarray,
                          block_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate one block-bootstrap replicate of paired (x, y)."""
    n = len(x)
    n_blocks = max(1, int(np.ceil(n / block_length)))
    indices = np.empty(n_blocks * block_length, dtype=int)
    for b in range(n_blocks):
        start = np.random.randint(0, n - block_length + 1)
        indices[b * block_length:(b + 1) * block_length] = np.arange(start, start + block_length)
    indices = indices[:n]
    return x[indices], y[indices]


# ──────────────────────────────────────────────────────────────────────
# Core Vitale PW / PWB algorithm
# ──────────────────────────────────────────────────────────────────────

def _vitale_detect_lag(
    scalar: np.ndarray,
    w: np.ndarray,
    t_sonic: np.ndarray,
    fs: float,
    max_lag_s: float = VITALE_MAX_LAG_S,
    n_boot: int = VITALE_PW_N_BOOT,
    smoothing_width: int | None = None,
) -> dict:
    """Run the Vitale PW or PWB time lag detection.

    Parameters
    ----------
    scalar : array
        Gas concentration time series.
    w : array
        Vertical wind speed time series.
    t_sonic : array
        Sonic temperature time series.
    fs : float
        Sampling frequency (Hz).
    max_lag_s : float
        Maximum lag to search, in seconds (default ±10 s).
    n_boot : int
        Number of bootstrap replicates. 0 = PW only, >0 = PWB.
    smoothing_width : int or None
        Moving average width for smoothing bootstrap CCFs.
        Default: int(fs / 2 + 1).

    Returns
    -------
    dict with keys:
        lag_samples : int — detected lag in samples
        lag_seconds : float — detected lag in seconds
        method : str — "vitale_pw" or "vitale_pwb"
        combination : str — which of the 4 combos won
        correlation : float — CCF value at detected lag
        covariance : float — cross-covariance (scalar, w) at detected lag
        hdi_lower, hdi_upper : int — 95% HDI bounds (PWB only, else None)
    """
    max_lag = int(round(max_lag_s * fs))
    if smoothing_width is None:
        smoothing_width = int(fs / 2 + 1)

    # ── Interpolate NaN gaps ──
    def _interp(arr):
        s = pd.Series(arr)
        return s.interpolate(limit_direction="both").to_numpy()

    c = _interp(scalar)
    w_clean = _interp(w)
    t_clean = _interp(t_sonic)

    # ── Stationarity check → difference if needed ──
    all_stationary = (
        _is_stationary(c) and _is_stationary(w_clean) and _is_stationary(t_clean)
    )
    if not all_stationary:
        c = np.diff(c)
        w_clean = np.diff(w_clean)
        t_clean = np.diff(t_clean)

    # ── Fit AR models ──
    ar_c = _fit_ar(c)
    ar_w = _fit_ar(w_clean)
    ar_t = _fit_ar(t_clean)

    # ── Pre-whiten: 4 combinations ──
    # combo 1: AR(c) applied to (c, w)
    c1 = _ar_filter(c, ar_c)
    w1 = _ar_filter(w_clean, ar_c)
    # combo 2: AR(c) applied to (c, t)
    t2 = _ar_filter(t_clean, ar_c)
    # combo 3: AR(w) applied to (w, c)
    c3 = _ar_filter(c, ar_w)
    w3 = _ar_filter(w_clean, ar_w)
    # combo 4: AR(t) applied to (t, c)
    c4 = _ar_filter(c, ar_t)
    t4 = _ar_filter(t_clean, ar_t)

    combos = [
        ("scalar_ar_w", c1, w1),
        ("scalar_ar_t", c1, t2),   # c1 reused (same AR(c) filter)
        ("w_ar_scalar", c3, w3),
        ("t_ar_scalar", c4, t4),
    ]

    # ── Cross-covariance on original (detrended) data for final covariance ──
    ccov_cw = _cross_covariance_full(
        sp_signal.detrend(scalar[np.isfinite(scalar)]),
        sp_signal.detrend(w[np.isfinite(w)]),
        max_lag,
    )

    if n_boot <= 0:
        # ── PW: simple peak detection on pre-whitened CCF ──
        best_lag = 0
        best_corr = 0.0
        best_combo = ""

        for name, x_pw, y_pw in combos:
            ccf_vals = _ccf(x_pw, y_pw, max_lag)
            peak_idx = int(np.argmax(np.abs(ccf_vals)))
            peak_corr = ccf_vals[peak_idx]
            if abs(peak_corr) > abs(best_corr):
                best_corr = peak_corr
                best_lag = peak_idx - max_lag
                best_combo = name

        lag_samples = best_lag
        cov_at_lag = ccov_cw[lag_samples + max_lag] if 0 <= lag_samples + max_lag < len(ccov_cw) else 0.0

        return {
            "lag_samples": lag_samples,
            "lag_seconds": lag_samples / fs,
            "method": "vitale_pw",
            "combination": best_combo,
            "correlation": best_corr,
            "covariance": cov_at_lag,
            "hdi_lower": None,
            "hdi_upper": None,
        }

    # ── PWB: block bootstrap ──
    block_length = 2 * max_lag  # = 20s at max_lag_s=10, matching paper

    # For each combo, bootstrap and collect peak locations
    combo_peaks = []  # list of (name, peaks_array, mean_smoothed_ccf)
    for name, x_pw, y_pw in combos:
        peaks = np.empty(n_boot, dtype=int)
        ccf_sum = np.zeros(2 * max_lag + 1)

        for b in range(n_boot):
            xb, yb = _block_bootstrap_pair(x_pw, y_pw, block_length)
            ccf_b = _ccf(xb, yb, max_lag)
            ccf_sum += ccf_b
            # Smooth
            kernel = np.ones(smoothing_width) / smoothing_width
            smoothed = np.convolve(ccf_b, kernel, mode="same")
            peaks[b] = int(np.argmax(np.abs(smoothed)))

        mean_ccf = ccf_sum / n_boot
        # Smooth the mean CCF too
        kernel = np.ones(smoothing_width) / smoothing_width
        mean_smoothed = np.convolve(mean_ccf, kernel, mode="same")
        combo_peaks.append((name, peaks, mean_smoothed))

    # MAP estimate for each combo, pick the one with strongest correlation
    best_corr = 0.0
    best_map_idx = max_lag  # lag 0
    best_combo = ""
    best_peaks = None
    best_smoothed = None

    for name, peaks, mean_smoothed in combo_peaks:
        map_idx = _map_estimate(peaks)
        map_idx = np.clip(map_idx, 0, 2 * max_lag)
        corr_at_map = mean_smoothed[map_idx]
        if abs(corr_at_map) > abs(best_corr):
            best_corr = corr_at_map
            best_map_idx = map_idx
            best_combo = name
            best_peaks = peaks
            best_smoothed = mean_smoothed

    lag_samples = best_map_idx - max_lag

    # HDI on the winning combo's peak distribution
    hdi_lo, hdi_hi = _hdi(best_peaks, 0.95)
    hdi_lo_lag = hdi_lo - max_lag
    hdi_hi_lag = hdi_hi - max_lag

    cov_at_lag = ccov_cw[best_map_idx] if 0 <= best_map_idx < len(ccov_cw) else 0.0

    return {
        "lag_samples": lag_samples,
        "lag_seconds": lag_samples / fs,
        "method": "vitale_pwb",
        "combination": best_combo,
        "correlation": best_corr,
        "covariance": cov_at_lag,
        "hdi_lower": hdi_lo_lag,
        "hdi_upper": hdi_hi_lag,
    }


# ──────────────────────────────────────────────────────────────────────
# Pipeline method (driver-callable)
# ──────────────────────────────────────────────────────────────────────

def _vitale_decision(result: dict, max_lag: int) -> str:
    """How the Vitale lag was decided, as ``TIMELAG_DECISION_<col>`` records
    it (the covmax family's labels are in ``compensate_timelag._decision_label``).

    Vitale has no fallback lag: the CCF peak is applied wherever it falls.
    ``found``: a peak inside the +/- ``max_lag`` window. ``edge``: the peak
    on the window's bound, applied as it is, so the true peak may lie
    beyond it. ``nocov_zero``: no combination gave a non-zero correlation
    (every CCF zero or NaN), and the lag applied is the 0 the search
    starts from. It records what was decided and changes no lag.
    """
    if not result["combination"]:
        return "nocov_zero"
    if abs(int(result["lag_samples"])) >= max_lag:
        return "edge"
    return "found"


def compensate_timelag_vitale(cfg, md: dict, d: pd.DataFrame, res,
                              n_boot: int = VITALE_PW_N_BOOT):
    """Vitale PW/PWB time lag compensation.

    Called by the driver with n_boot=0 for PW, n_boot>0 for PWB.
    Always uses both W and T_SONIC from the current SA as references.
    """
    fs = resolve_sampling_frequency(md, d)
    if fs <= 0:
        logger.warning("compensate_timelag_vitale: sampling_frequency unavailable; skipping.")
        return cfg, md, d, res

    sa_id = d.attrs.get("sa_handle", "")

    w_col = resolve_column(d, "W", sa_id)
    t_col = resolve_column(d, "T_SONIC", sa_id)

    if w_col is None or w_col not in d.columns:
        logger.warning("compensate_timelag_vitale: W column not found; skipping.")
        return cfg, md, d, res
    if t_col is None or t_col not in d.columns:
        logger.warning("compensate_timelag_vitale: T_SONIC column not found; skipping.")
        return cfg, md, d, res

    w_arr = d[w_col].to_numpy(dtype=float)
    t_arr = d[t_col].to_numpy(dtype=float)

    # Config
    max_lag_s = VITALE_MAX_LAG_S
    val = cfg.get("raw.compensate_timelag.vitale.max_lag") if cfg is not None else None
    if val is not None:
        try:
            max_lag_s = float(val)
        except (ValueError, TypeError):
            pass

    boot_val = cfg.get("raw.compensate_timelag.vitale.n_boot") if cfg is not None else None
    if boot_val is not None:
        try:
            n_boot = int(boot_val)
        except (ValueError, TypeError):
            pass
    n_boot = max(0, n_boot)  # PW mode

    smoothing_width = None
    sw_val = cfg.get("raw.compensate_timelag.vitale.smoothing_width") if cfg is not None else None
    if sw_val is not None:
        try:
            smoothing_width = int(sw_val)
        except (ValueError, TypeError):
            pass

    columns = _select_timelag_columns(d)
    for col in columns:
        nominal = _nominal_lag_samples(md, cfg, col, fs)
        scalar_arr = d[col].to_numpy(dtype=float)

        result = _vitale_detect_lag(
            scalar=scalar_arr,
            w=w_arr,
            t_sonic=t_arr,
            fs=fs,
            max_lag_s=max_lag_s,
            n_boot=n_boot,
            smoothing_width=smoothing_width,
        )

        lag = int(result["lag_samples"])
        _apply_shift(d, col, lag)

        # Seconds, like every other timelag method (EddyPro's convention for
        # the reported lags); the HDI bounds too.
        res.raw[f"TIMELAG_APPLIED_{col}"] = lag / fs
        res.raw[f"TIMELAG_NOMINAL_{col}"] = nominal / fs
        res.raw[f"TIMELAG_METHOD_{col}"] = result["method"]
        res.raw[f"TIMELAG_DECISION_{col}"] = _vitale_decision(
            result, round(max_lag_s * fs))
        res.raw[f"TIMELAG_COMBINATION_{col}"] = result["combination"]
        res.raw[f"TIMELAG_CORRELATION_{col}"] = result["correlation"]
        res.raw[f"TIMELAG_COVARIANCE_{col}"] = result["covariance"]

        if result["hdi_lower"] is not None:
            res.raw[f"TIMELAG_HDI_LOWER_{col}"] = float(result["hdi_lower"]) / fs
            res.raw[f"TIMELAG_HDI_UPPER_{col}"] = float(result["hdi_upper"]) / fs

        logger.debug(
            "timelag %s: %s shifted by %d samples (nominal=%d, combo=%s, corr=%.4f)",
            result["method"], col, lag, nominal,
            result["combination"], result["correlation"],
        )

    return cfg, md, d, res

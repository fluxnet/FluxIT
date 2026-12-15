"""Detrending driver for raw EC data.

Removes low-frequency trends from time series before timelag compensation
and covariance computation.  Methods:

1. **block** — block averaging (subtract the mean).
2. **linear** — remove a linear trend via least squares.
3. **running_mean** — subtract a centered running mean with configurable
   time constant (seconds).
4. **running_median** — subtract a centered running median (robust to
   outlier bursts such as sporadic N2O/CH4 emissions).
5. **als** — Asymmetric Least Squares baseline estimation (Eilers &
   Boelens 2005). Fits a smooth baseline that ignores positive bursts.
   Suitable for sporadic-emission species.
6. **custom** — user-provided callable.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit.columns import expand_base_columns, select_science_columns
from fluxit.config import DEFAULT_FAILURE_POLICY
from fluxit.metadata import resolve_sampling_frequency
from fluxit.units import wrap_res_quantities
from fluxit.utils import _load_callable_from_str

logger = logging.getLogger("fluxit")


# ──────────────────────────────────────────────────────────────────────
# Column selection
# ──────────────────────────────────────────────────────────────────────

def _select_columns(cfg, d: pd.DataFrame) -> list[str]:
    """Return columns to detrend (user-specified or all numeric)."""
    columns_raw = cfg.get("raw.detrend_raw_data.columns")
    if columns_raw:
        columns = [c.strip() for c in str(columns_raw).split(",") if c.strip()]
        return expand_base_columns(d, columns)
    # Default: science columns only (sonic + species-form gas).
    # Auxiliary/diagnostic columns are never detrended implicitly;
    # use the .columns config key to opt anything else in.
    return select_science_columns(d)


# ──────────────────────────────────────────────────────────────────────
# Methods
# ──────────────────────────────────────────────────────────────────────

def _detrend_block(cfg, md: dict, d: pd.DataFrame, res):
    """Block averaging: no-op detrending.

    The Reynolds decomposition (mean removal) is implicit in the covariance
    calculation, so block "averaging" doesn't need to subtract the slot mean
    here — leaving the mean in place lets the statistics_driver report the
    true signal level.  Other detrending methods (linear, running_mean,
    running_median, als) remove only their respective trend / baseline and
    similarly preserve the mean.

    For the onboarding FFT path, mean removal happens explicitly inside
    ``compute_slot_spectra`` immediately before the FFT.
    """
    logger.debug("detrend block: no-op (Reynolds decomposition implicit in covariance)")
    return cfg, md, d, res


def _detrend_linear(cfg, md: dict, d: pd.DataFrame, res):
    """Remove only the linear slope, preserving the mean level.

    Fits y = slope * t + intercept, then subtracts slope * t only.
    The mean of the detrended series equals the original mean.
    """
    columns = _select_columns(cfg, d)
    for col in columns:
        # copy=True is required, not defensive: under pandas 3 a Series'
        # to_numpy() returns a READ-ONLY view (copy-on-write), so the in-place
        # subtraction below raised "ValueError: assignment destination is
        # read-only" for every run with detrend_raw_data = linear.
        arr = d[col].to_numpy(dtype=float, copy=True)
        valid = np.isfinite(arr)
        nv = valid.sum()
        if nv < 2:
            continue
        t = np.arange(len(arr), dtype=float)
        t_valid = t[valid]
        y_valid = arr[valid]
        coeffs = np.polyfit(t_valid, y_valid, 1)  # [slope, intercept]
        # Remove only the slope component, not the intercept
        slope_component = coeffs[0] * (t - np.mean(t_valid))
        arr[valid] -= slope_component[valid]
        d[col] = arr
        res.raw[f"DETREND_SLOPE_{col}"] = coeffs[0]
        logger.debug("detrend linear: %s slope=%.6g", col, coeffs[0])
    return cfg, md, d, res


def _detrend_running_mean(cfg, md: dict, d: pd.DataFrame, res):
    """Subtract a centered running mean, preserving the overall mean level.

    Removes time-varying trends at timescales longer than ``time_constant``
    while keeping the overall signal level intact.

    ``detrended = original - running_mean + mean(running_mean)``
    """
    fs = resolve_sampling_frequency(md, d)
    if fs <= 0:
        logger.warning("detrend_running_mean: sampling_frequency unavailable; skipping.")
        return cfg, md, d, res

    tc_val = cfg.get("raw.detrend_raw_data.running.time_constant") or cfg.get("raw.detrend_raw_data.time_constant")
    try:
        time_constant = (float(tc_val) if tc_val is not None
                         else DEFAULT_RUNNING_TIME_CONSTANT_S)
    except (ValueError, TypeError):
        time_constant = DEFAULT_RUNNING_TIME_CONSTANT_S

    window = max(1, int(round(time_constant * fs)))

    columns = _select_columns(cfg, d)
    for col in columns:
        series = d[col].astype(float)
        if series.isna().all():
            continue
        running = series.rolling(window, center=False, min_periods=1).mean()
        # Add back the running-mean's mean (not the series mean) so the
        # detrended series strictly preserves its slot mean:
        #   mean(series - running + mean(running))
        # = mean(series) - mean(running) + mean(running) = mean(series).
        running_mean_level = running.mean()
        d[col] = series - running + running_mean_level
        res.raw[f"DETREND_TIME_CONSTANT_{col}"] = time_constant
        logger.debug("detrend running_mean: %s window=%d samples (%.1fs)",
                     col, window, time_constant)
    return cfg, md, d, res


def _detrend_running_median(cfg, md: dict, d: pd.DataFrame, res):
    """Subtract a centered running median from each selected column.

    Robust alternative to running_mean: the median is insensitive to
    sporadic emission bursts (as long as they occupy < 50% of the window),
    so the estimated baseline tracks the slowly-varying floor rather than
    being pulled up by positive excursions.

    Uses the same ``detrending.running.time_constant`` parameter as running_mean.
    Unlike running_mean, this uses a centered window (appropriate for
    sporadic emissions where the baseline should track the floor).
    """
    fs = resolve_sampling_frequency(md, d)
    if fs <= 0:
        logger.warning("detrend_running_median: sampling_frequency unavailable; skipping.")
        return cfg, md, d, res

    tc_val = cfg.get("raw.detrend_raw_data.running.time_constant") or cfg.get("raw.detrend_raw_data.time_constant")
    try:
        time_constant = (float(tc_val) if tc_val is not None
                         else DEFAULT_RUNNING_TIME_CONSTANT_S)
    except (ValueError, TypeError):
        time_constant = DEFAULT_RUNNING_TIME_CONSTANT_S

    window = max(1, int(round(time_constant * fs)))
    # rolling().median() requires odd window for center alignment
    if window % 2 == 0:
        window += 1

    columns = _select_columns(cfg, d)
    for col in columns:
        series = d[col].astype(float)
        if series.isna().all():
            continue
        baseline = series.rolling(window, center=True, min_periods=1).median()
        overall_mean = baseline.mean()
        d[col] = series - baseline + overall_mean
        res.raw[f"DETREND_TIME_CONSTANT_{col}"] = time_constant
        logger.debug("detrend running_median: %s window=%d samples (%.1fs)",
                     col, window, time_constant)
    return cfg, md, d, res


def _als_baseline(y: np.ndarray, lam: float, p: float,
                  max_iter: int) -> np.ndarray:
    """Asymmetric Least Squares baseline estimation.

    Eilers & Boelens (2005) "Baseline estimation by asymmetric least
    squares smoothing". Fits a smooth curve that follows the baseline,
    ignoring positive excursions (bursts).

    Parameters
    ----------
    y : array
        Input signal (NaN values are interpolated internally).
    lam : float
        Smoothness penalty (larger = smoother baseline). Typical range
        1e4 – 1e9 for EC data at 10–20 Hz.
    p : float
        Asymmetry weight. Points above the baseline are weighted by *p*,
        points below by *(1 - p)*. Small *p* (e.g. 0.001–0.01) makes
        the baseline track below positive bursts.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    z : array
        Estimated baseline (same length as y).
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    n = len(y)
    # Handle NaN: interpolate for the fit, restore later
    nans = np.isnan(y)
    yc = y.copy()
    if nans.any():
        valid_idx = np.where(~nans)[0]
        if len(valid_idx) < 2:
            return np.full(n, np.nanmean(y))
        yc[nans] = np.interp(np.where(nans)[0], valid_idx, y[valid_idx])

    # Second-order difference matrix
    D = sparse.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n), format="csc")
    DTD = D.T @ D

    w = np.ones(n)
    z = yc.copy()
    for _ in range(max_iter):
        W = sparse.diags(w, 0, shape=(n, n), format="csc")
        z = spsolve(W + lam * DTD, w * yc)
        w_new = np.where(yc > z, p, 1 - p)
        if np.allclose(w, w_new, atol=1e-8):
            break
        w = w_new

    # Restore NaN positions
    z[nans] = np.nan
    return z


def _detrend_als(cfg, md: dict, d: pd.DataFrame, res):
    """Subtract an ALS-estimated baseline from each selected column.

    Config keys:
        raw.detrend_raw_data.als.lam        smoothness penalty (default 1e6)
        raw.detrend_raw_data.als.p          asymmetry weight (default 0.001)
        raw.detrend_raw_data.als.max_iter   max iterations (default 10)
    """
    lam_val = cfg.get("raw.detrend_raw_data.als.lam")
    try:
        lam = float(lam_val) if lam_val is not None else ALS_DEFAULTS["lam"]
    except (ValueError, TypeError):
        lam = ALS_DEFAULTS["lam"]

    p_val = cfg.get("raw.detrend_raw_data.als.p")
    try:
        p = float(p_val) if p_val is not None else ALS_DEFAULTS["p"]
    except (ValueError, TypeError):
        p = ALS_DEFAULTS["p"]

    iter_val = cfg.get("raw.detrend_raw_data.als.max_iter")
    try:
        max_iter = int(iter_val) if iter_val is not None else ALS_DEFAULTS["max_iter"]
    except (ValueError, TypeError):
        max_iter = ALS_DEFAULTS["max_iter"]

    columns = _select_columns(cfg, d)
    for col in columns:
        # copy=True: see the note in _detrend_linear — pandas 3 hands back a
        # read-only view and the in-place write below would raise.
        arr = d[col].to_numpy(dtype=float, copy=True)
        if np.all(np.isnan(arr)):
            continue
        baseline = _als_baseline(arr, lam=lam, p=p, max_iter=max_iter)
        valid = np.isfinite(arr) & np.isfinite(baseline)
        overall_mean = np.nanmean(baseline)
        arr[valid] = arr[valid] - baseline[valid] + overall_mean
        d[col] = arr
        res.raw[f"DETREND_ALS_LAM_{col}"] = lam
        res.raw[f"DETREND_ALS_P_{col}"] = p
        logger.debug("detrend als: %s lam=%.1e p=%.4f", col, lam, p)
    return cfg, md, d, res


def _detrend_custom(cfg, md: dict, d: pd.DataFrame, res):
    """Load and run a user-provided detrending callable."""
    dotted = cfg.get("raw.detrend_raw_data.custom_callable")
    if not dotted:
        raise ValueError("raw.detrend_raw_data.custom_callable is required for custom detrending.")
    extra = cfg.get("raw.detrend_raw_data.custom_extra_path")
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Custom detrending callable must return (cfg, md, d, res).")
    return out


# ──────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────

#: The method of a project that names none (fluxit-209, the default
#: pipeline): block averaging, the mean removed over the slot. The spectral
#: corrections' transfer functions and the output's DETRENDING_METHOD read
#: the same constant. On csi-week ``none`` and ``block`` gave identical
#: outputs, column by column (fluxit-209's report).
DEFAULT_METHOD = "block"

#: ``raw.detrend_raw_data.time_constant`` unset, for the running mean and
#: median (s). The spectral corrections' high-pass terms read the same.
DEFAULT_RUNNING_TIME_CONSTANT_S = 200.0
#: The asymmetric-least-squares baseline's settings when
#: ``raw.detrend_raw_data.als.*`` is unset.
ALS_DEFAULTS: dict[str, float | int] = {"lam": 1e6, "p": 0.001, "max_iter": 10}


def detrend_raw_data_driver(cfg: Dict[str, Any], md: Dict[str, Any],
                            d: pd.DataFrame, res) -> tuple:
    """Driver for raw data detrending.

    Config keys (under ``[raw]``):
        detrending = none | block | linear | running_mean | running_median
                   | als | custom
        detrending.failure_policy = fail | skip | warn
        detrending.columns = <comma-separated list>
        detrending.time_constant = 200       (seconds, for running_mean/running_median)
        detrending.als.lam = 1e6             (smoothness penalty)
        detrending.als.p = 0.001             (asymmetry weight; small = ignore positive bursts)
        detrending.als.max_iter = 10         (max iterations)
        detrending.custom_callable = module.func
        detrending.custom_extra_path = ...
    """
    if d.empty:
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    algo = str(cfg.get("raw.detrend_raw_data") or DEFAULT_METHOD).lower()
    failure = str(cfg.get("raw.detrend_raw_data.failure_policy") or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if algo in {"block", "block_average", "ba", "mean"}:
            cfg, md, d, res = _detrend_block(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if algo in {"linear", "ld"}:
            cfg, md, d, res = _detrend_linear(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if algo in {"running_mean", "rm"}:
            cfg, md, d, res = _detrend_running_mean(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if algo in {"running_median", "rmed"}:
            cfg, md, d, res = _detrend_running_median(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if algo == "als":
            cfg, md, d, res = _detrend_als(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if algo == "custom":
            cfg, md, d, res = _detrend_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        logger.warning("Unknown detrending method '%s'; skipping.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    except Exception as e:
        if failure == "skip":
            logger.error("Detrending step failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("Detrending step failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise

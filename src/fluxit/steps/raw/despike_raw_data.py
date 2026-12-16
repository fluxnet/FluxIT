"""Despiking algorithms and driver."""
from __future__ import annotations

import logging
import math
from typing import Dict, Any

import numpy as np
import pandas as pd

from fluxit.config import flag_on, DEFAULT_FAILURE_POLICY
from fluxit.utils import _load_callable_from_str
from fluxit.units import wrap_res_quantities
from fluxit.columns import (
    expand_base_columns,
    is_ambient_column,
    select_screened_columns,
)
from fluxit.kernels import PURE_PYTHON_ENV, fallback_warning, pure_python
from fluxit.metadata import resolve_sampling_frequency
from fluxit.store import DEFAULT_SLOT_SECONDS

logger = logging.getLogger("fluxit")

#: The Vickers & Mahrt (1997) despiker's parameters where a project sets none:
#: a window of a sixth of the slot (``avrg_len_minutes``, read from
#: ``time.slot_minutes``, is not here) advanced by ``step`` samples, a spike
#: beyond ``lim_default`` local standard deviations, the limit widened by
#: ``lim_step`` each pass, up to ``max_pass`` passes, runs of at most
#: ``num_spk`` samples. ``despike_vickers97`` falls back to these, and the
#: reduction's recipe pins these (``fluxit.recipe``), so the two despike
#: alike and cannot drift apart (fluxit-196). The values are typed as
#: ``config_types.ini`` types a project's.
VICKERS97_DEFAULTS: dict[str, Any] = {
    "step": 100,
    "max_pass": 10,
    "lim_default": 5.0,
    "lim_step": 0.1,
    "num_spk": 3,
    "filter_sr": True,
    "stdev_ddof": 0,
    "detect_only": False,
    "error_value": None,
}

#: Vitale et al. (2021)'s settings when ``raw.despike_raw_data.vitale21.*``
#: is unset (an unset seed draws an unseeded generator).
VITALE21_DEFAULTS: dict[str, Any] = {
    "wsignal": 21,
    "wscale": 21,
    "wby": 1,
    "zth": 5.0,
    "seed": None,
}

#: Mauder et al. (2013)'s settings when ``raw.despike_raw_data.mauder13.*``
#: is unset.
MAUDER13_DEFAULTS: dict[str, Any] = {
    "zlim": 7.0,
    "max_pass": 10,
    "detect_only": False,
    "error_value": None,
}

# The per-sample loops of the despikers run compiled (Cython,
# `_despike_kernels.pyx`) when the extension is built. The pure-Python
# versions below (`_mauder_pass_py`, `_vickers_pass_py`, `_local_stats_loop`,
# `_rm_filter_py`, `_rolling_qn_py`) are the fallback and the parity
# reference in tests/test_kernels_parity.py.
try:
    if pure_python():
        raise ImportError(PURE_PYTHON_ENV)
    from fluxit.steps.raw._despike_kernels import mauder_pass as _mauder_pass_c
    from fluxit.steps.raw._despike_kernels import rm_filter as _rm_filter_c
    from fluxit.steps.raw._despike_kernels import rolling_qn as _rolling_qn_c
    from fluxit.steps.raw._despike_kernels import vickers_pass as _vickers_pass_c
    DESPIKE_KERNELS = "fluxit"
except ImportError:  # installed without a C compiler
    _mauder_pass_c = None
    _vickers_pass_c = None
    _rm_filter_c = None
    _rolling_qn_c = None
    DESPIKE_KERNELS = "python"
    logger.warning(fallback_warning(
        "fluxit.steps.raw._despike_kernels",
        "despiking runs the pure-Python loops (much slower)"))


def _window_kernel_matches_numpy() -> bool:
    """The compiled window statistics reproduce np.nanmean / np.nanstd only
    if this platform's numpy sums float64 with the textbook pairwise
    algorithm. Checked once, on lengths that exercise every branch, with
    NaNs; on any mismatch the numpy loop is used instead. Never under
    ``FLUXIT_PURE_PYTHON``."""
    if DESPIKE_KERNELS != "fluxit":
        return False
    try:
        from fluxit.steps.raw._despike_kernels import pairwise_sum, window_nanstats
    except ImportError:
        return False
    rng = np.random.default_rng(20260912)
    for n in (1, 7, 8, 9, 127, 128, 129, 255, 1000, 6000, 6007):
        a = 400.0 + 3.0 * rng.standard_normal(n)
        if pairwise_sum(a) != np.sum(a):
            return False
    x = 400.0 + 0.1 * rng.standard_normal(3000)
    x[rng.random(3000) < 0.05] = np.nan
    for ddof in (0, 1):
        means, stds = window_nanstats(x, 600, 100, 25, ddof)
        for w in range(25):
            win = x[w * 100: w * 100 + 600]
            if means[w] != np.nanmean(win) or stds[w] != np.nanstd(win, ddof=ddof):
                return False
    return True


_WINDOW_KERNEL = _window_kernel_matches_numpy()
if DESPIKE_KERNELS == "fluxit" and not _WINDOW_KERNEL:
    logger.warning("vickers97 window statistics: this numpy does not sum like "
                   "the compiled kernel; using the numpy loop.")


# ────────────────────────── Vickers & Mahrt 1997 pieces ─────────────────────

def _local_stats(series: np.ndarray, window_len: int, step: int,
                 ddof: int) -> tuple[np.ndarray, np.ndarray]:
    """Windowed mean / std of `series`, one value per sample.

    The per-window np.nanmean / np.nanstd are the cost here (not Python):
    the windows overlap ~60-fold (length slot/6, step 100). When the
    compiled kernel reproduces numpy's summation on this platform
    (``_WINDOW_KERNEL``, checked at import) the statistics come from it,
    bit for bit; otherwise ``_local_stats_loop`` does it one numpy call per
    window. A sliding-window view (no faster: same arithmetic on 60× the
    elements) and cumulative sums (not bit-identical) were rejected.
    """
    if not _WINDOW_KERNEL:
        return _local_stats_loop(series, window_len, step, ddof)
    from fluxit.steps.raw._despike_kernels import window_nanstats
    n = len(series)
    loc_mean = np.full(n, np.nan, dtype=float)
    loc_std = np.full(n, np.nan, dtype=float)
    if n == 0:
        return loc_mean, loc_std
    window_len = max(int(window_len), 1)
    step = max(int(step), 1)
    if window_len > n:
        window_len = n
    wdw_num = int((n - window_len) / step) + 1
    if wdw_num < 1:
        wdw_num = 1
    means, stds = window_nanstats(np.ascontiguousarray(series, dtype=float),
                                  window_len, step, wdw_num, int(ddof))
    # The loop's fill pattern, verbatim.
    for wdw in range(wdw_num):
        if step * wdw + window_len > n:
            break
        mean, std = means[wdw], stds[wdw]
        center_start = step * wdw + (window_len // 2) - (step // 2) - 1
        center_end = step * wdw + (window_len // 2) + (step // 2) - 2
        center_start = max(center_start, 0)
        center_end = min(center_end, n - 1)
        loc_mean[center_start:center_end + 1] = mean
        loc_std[center_start:center_end + 1] = std
        if wdw == 0:
            loc_mean[:center_start + 1] = mean
            loc_std[:center_start + 1] = std
        if wdw == wdw_num - 1:
            loc_mean[center_end:] = mean
            loc_std[center_end:] = std
    return loc_mean, loc_std


def _local_stats_loop(series: np.ndarray, window_len: int, step: int,
                      ddof: int) -> tuple[np.ndarray, np.ndarray]:
    """Windowed mean / std, one np.nanmean / np.nanstd call per window --
    the reference for `_local_stats` and its fallback."""
    n = len(series)
    loc_mean = np.full(n, np.nan, dtype=float)
    loc_std = np.full(n, np.nan, dtype=float)
    if n == 0:
        return loc_mean, loc_std

    window_len = max(int(window_len), 1)
    step = max(int(step), 1)
    if window_len > n:
        window_len = n

    wdw_num = int((n - window_len) / step) + 1
    if wdw_num < 1:
        wdw_num = 1

    for wdw in range(wdw_num):
        start = step * wdw
        end = start + window_len
        if end > n:
            break
        window = series[start:end]
        if np.isnan(window).all():
            mean = np.nan
            std = np.nan
        else:
            mean = np.nanmean(window)
            std = np.nanstd(window, ddof=ddof)

        center_start = step * wdw + (window_len // 2) - (step // 2) - 1
        center_end = step * wdw + (window_len // 2) + (step // 2) - 2
        center_start = max(center_start, 0)
        center_end = min(center_end, n - 1)

        loc_mean[center_start:center_end + 1] = mean
        loc_std[center_start:center_end + 1] = std

        if wdw == 0:
            loc_mean[:center_start + 1] = mean
            loc_std[:center_start + 1] = std
        if wdw == wdw_num - 1:
            loc_mean[center_end:] = mean
            loc_std[center_end:] = std

    return loc_mean, loc_std


def _vickers_pass_py(series: np.ndarray,
                     loc_mean: np.ndarray,
                     loc_std: np.ndarray,
                     adv_lim: float,
                     num_spk: int,
                     is_spike: np.ndarray) -> tuple[np.ndarray, int, int]:
    """One Vickers pass, pure Python — the reference for the compiled kernel."""
    n = len(series)
    out = np.array(series, copy=True, dtype=float)
    nspikes = 0
    nspikes_sng = 0
    cnt = 0

    if n > 0 and not np.isnan(out[0]):
        upper = loc_mean[0] + adv_lim * loc_std[0]
        lower = loc_mean[0] - adv_lim * loc_std[0]
        if not np.isnan(upper) and out[0] > upper:
            out[0] = np.nan
            if not is_spike[0]:
                nspikes += 1
                nspikes_sng += 1
                is_spike[0] = True
        elif not np.isnan(lower) and out[0] < lower:
            out[0] = np.nan
            if not is_spike[0]:
                nspikes += 1
                nspikes_sng += 1
                is_spike[0] = True

    for i in range(1, n):
        val = out[i]
        if np.isnan(val):
            if cnt != 0:
                cnt += 1
            continue

        upper = loc_mean[i] + adv_lim * loc_std[i]
        lower = loc_mean[i] - adv_lim * loc_std[i]
        if not np.isnan(upper) and not np.isnan(lower) and (val > upper or val < lower):
            cnt += 1
            continue

        if cnt != 0 and cnt <= num_spk:
            new_spike = not is_spike[i - 1]
            if new_spike:
                nspikes += 1
                nspikes_sng += cnt
            start = i - cnt
            is_spike[start:i] = True
            out[start:i] = np.nan
            cnt = 0
        elif cnt > num_spk:
            cnt = 0

    return out, nspikes, nspikes_sng


def _vickers_pass(series: np.ndarray, loc_mean: np.ndarray, loc_std: np.ndarray,
                  adv_lim: float, num_spk: int,
                  is_spike: np.ndarray) -> tuple[np.ndarray, int, int]:
    """One Vickers pass: the compiled loop when built, else the Python one."""
    if _vickers_pass_c is None:
        return _vickers_pass_py(series, loc_mean, loc_std, adv_lim, num_spk, is_spike)
    out = np.array(series, copy=True, dtype=float)
    nspikes, nspikes_sng = _vickers_pass_c(
        out,
        np.ascontiguousarray(loc_mean, dtype=float),
        np.ascontiguousarray(loc_std, dtype=float),
        float(adv_lim), int(num_spk), is_spike.view(np.uint8))
    return out, int(nspikes), int(nspikes_sng)


# ───────────────────────────── Mauder et al. 2013 pieces ───────────────────────────

def _mauder_pass_py(series: np.ndarray,
                    medx: float,
                    mad: float,
                    zlim: float,
                    is_spike: np.ndarray) -> tuple[np.ndarray, int, int]:
    """One Mauder pass, pure Python — the reference for the compiled kernel."""
    n = len(series)
    out = np.array(series, copy=True, dtype=float)
    nspikes = 0
    nspikes_sng = 0
    cnt = 0

    if not np.isfinite(mad):
        return out, nspikes, nspikes_sng

    sigma = (zlim * mad) / 0.6745
    upper = medx + sigma
    lower = medx - sigma

    for i in range(1, n - 1):
        val = out[i]
        if np.isnan(val):
            continue
        if val > upper or val < lower:
            cnt += 1
            continue

        if cnt != 0:
            new_spike = not is_spike[i - 1]
            if new_spike:
                nspikes += 1
                nspikes_sng += cnt
            start = i - cnt
            if start < 0:
                start = 0
            is_spike[start:i] = True
            out[start:i] = np.nan
            cnt = 0

    return out, nspikes, nspikes_sng


def _mauder_pass(series: np.ndarray, medx: float, mad: float, zlim: float,
                 is_spike: np.ndarray) -> tuple[np.ndarray, int, int]:
    """One Mauder pass: the compiled loop when built, else the Python one.
    The bounds are formed here, in the same Python float arithmetic as the
    reference, so the kernel only compares."""
    if _mauder_pass_c is None:
        return _mauder_pass_py(series, medx, mad, zlim, is_spike)
    out = np.array(series, copy=True, dtype=float)
    if not np.isfinite(mad):
        return out, 0, 0
    sigma = (zlim * mad) / 0.6745
    upper = medx + sigma
    lower = medx - sigma
    nspikes, nspikes_sng = _mauder_pass_c(
        out, is_spike.view(np.uint8), float(upper), float(lower))
    return out, int(nspikes), int(nspikes_sng)


def _ambient_scale_floor(series: np.ndarray) -> float:
    """The resolution of a quantised slow channel: the smallest positive
    step between its distinct values.

    An LI-7500's air pressure at 10 Hz sits on a 10 Pa grid and barely
    moves in a window, so a running standard deviation or MAD of zero is
    noise about a flat signal, not evidence -- with it every quantum step
    would be a spike. Flooring the scale at the resolution keeps genuine
    outliers detectable and the steps alone. Science columns are never
    floored: their scale is real.
    """
    vals = np.unique(series[np.isfinite(series)])
    if vals.size < 2:
        return 0.0
    steps = np.diff(vals)
    steps = steps[steps > 0]
    return float(steps.min()) if steps.size else 0.0


# ─────────────────── vitale21 pieces, pure Python ───────────────────
#
# Line-for-line transliterations of `_select`, `_rmedian`, `rm_filter`,
# `_qn_small` and `rolling_qn` in `_despike_kernels.pyx`: copied, not
# reformulated (a numpy median would reach the same order statistics by
# another path, and every decision must stay bit-identical). Python lists
# stand in for the C buffers. They are the fallback when the extension is
# not built and are checked against it in tests/test_kernels_parity.py.

def _select_py(a: list, n: int, k: int) -> float:
    """The k-th smallest of a[0:n] (0-indexed); a is reordered so that
    a[:k] <= a[k] <= a[k+1:]. Quickselect, median-of-three pivot."""
    lo = 0
    hi = n - 1
    while hi > lo:
        mid = lo + (hi - lo) // 2
        if a[mid] < a[lo]:
            t = a[mid]; a[mid] = a[lo]; a[lo] = t
        if a[hi] < a[lo]:
            t = a[hi]; a[hi] = a[lo]; a[lo] = t
        if a[hi] < a[mid]:
            t = a[hi]; a[hi] = a[mid]; a[mid] = t
        v = a[mid]
        i = lo
        j = hi
        while i <= j:
            while a[i] < v:
                i += 1
            while a[j] > v:
                j -= 1
            if i <= j:
                t = a[i]; a[i] = a[j]; a[j] = t
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            break
    return a[k]


def _rmedian_py(a: list, n: int) -> float:
    """R's median of a[0:n] (reorders a): the middle value, or the mean of
    the two middle values for an even count."""
    h = n // 2
    if n % 2:
        return _select_py(a, n, h)
    lo_mid = _select_py(a, n, h - 1)
    hi_mid = a[h]
    for i in range(h + 1, n):          # smallest of the upper part
        if a[i] < hi_mid:  # noqa: PLR1730 -- the kernel's line, kept
            hi_mid = a[i]
    return 0.5 * (lo_mid + hi_mid)


def _rm_filter_py(y, width: int) -> tuple[np.ndarray, np.ndarray]:
    """``(level, slope)`` of robfilter::rm.filter(y, width) with its
    defaults (extrapolate = TRUE) for a series without missing values."""
    y = np.asarray(y, dtype=np.float64).tolist()
    n = len(y)
    k = width // 2
    if width < 5 or width % 2 == 0 or n < width:
        raise ValueError("rm_filter: width must be odd, >= 5 and <= len(y)")
    level = [math.nan] * n
    slope = [math.nan] * n
    inner = [0.0] * width
    s = [0.0] * width
    for t in range(k, n - k):
        for a in range(width):
            j = 0
            for b in range(width):
                if b != a:
                    s[j] = (y[t - k + b] - y[t - k + a]) / (b - a)
                    j += 1
            inner[a] = _rmedian_py(s, width - 1)
        beta = _rmedian_py(inner, width)
        for a in range(width):
            s[a] = y[t - k + a] - beta * (a - k)
        level[t] = _rmedian_py(s, width)
        slope[t] = beta
    for t in range(k):
        level[t] = level[k] + slope[k] * (t - k)
        slope[t] = slope[k]
    for t in range(n - k, n):
        level[t] = level[n - k - 1] + slope[n - k - 1] * (t - (n - k - 1))
        slope[t] = slope[n - k - 1]
    return np.array(level, dtype=np.float64), np.array(slope, dtype=np.float64)


# robustbase::Qn small-sample corrections for n = 2..12
_QN_SMALL_CORR = (0.399356, 0.99365, 0.51321, 0.84401, 0.6122,
                  0.85877, 0.66993, 0.87344, 0.72014, 0.88906, 0.75743)


def _qn_small_py(v: list, m: int, work: list) -> float:
    """robustbase::Qn with default arguments of v[0:m] (m >= 2): the
    choose(m//2 + 1, 2)-th smallest |v_i - v_j|, times 2.21914, with the
    finite-sample correction."""
    npair = 0
    for i in range(m):
        for j in range(i + 1, m):
            work[npair] = v[i] - v[j] if v[i] >= v[j] else v[j] - v[i]
            npair += 1
    h = m // 2 + 1
    kk = h * (h - 1) // 2
    r = 2.21914 * _select_py(work, npair, kk - 1)
    if m <= 12:
        return r * _QN_SMALL_CORR[m - 2]
    if m % 2:
        corr = (1.60188 + (-2.1284 - 5.172 / m) / m) / m + 1.0
    else:
        corr = (3.67561 + (1.9654 + (6.987 - 77.0 / m) / m) / m) / m + 1.0
    return r / corr


def _rolling_qn_py(x, width: int, by: int, omit_na: bool) -> np.ndarray:
    """zoo::rollapply(x, width, function(w) Qn(w'), by = by, fill = NA)
    with centre alignment: Qn at positions k, k + by, ... <= n - 1 - k
    (k = width // 2), NaN elsewhere. ``omit_na``: Qn(na.omit(w)) (a window
    with fewer than 2 finite values gives NaN); otherwise a window holding
    any NaN gives NaN, as robustbase's Qn does."""
    x = np.asarray(x, dtype=np.float64).tolist()
    n = len(x)
    k = width // 2
    if width < 2 or by < 1:
        raise ValueError("rolling_qn: width >= 2 and by >= 1")
    out = [math.nan] * n
    v = [0.0] * width
    work = [0.0] * (width * (width - 1) // 2 + 1)
    t = k
    while t <= n - 1 - k:
        m = 0
        bad = False
        for i in range(t - k, t - k + width):
            if math.isnan(x[i]):
                if not omit_na:
                    bad = True
                    break
            else:
                v[m] = x[i]
                m += 1
        if not bad and m >= 2:
            out[t] = _qn_small_py(v, m, work)
        t += by
    return np.array(out, dtype=np.float64)


def _rm_filter(y, width: int) -> tuple[np.ndarray, np.ndarray]:
    """robfilter::rm.filter: the compiled kernel when built, else the Python one."""
    if _rm_filter_c is None:
        return _rm_filter_py(y, int(width))
    return _rm_filter_c(np.ascontiguousarray(y, dtype=np.float64), int(width))


def _rolling_qn(x, width: int, by: int, omit_na: bool) -> np.ndarray:
    """The rolling Qn: the compiled kernel when built, else the Python one."""
    if _rolling_qn_c is None:
        return _rolling_qn_py(x, int(width), int(by), bool(omit_na))
    return _rolling_qn_c(np.ascontiguousarray(x, dtype=np.float64),
                         int(width), int(by), bool(omit_na))


def despiking_vitale21(x, wsignal, wscale, wby=1, zth=5, seed: int | None = None,
                       scale_floor: float = 0.0, floor: float = 0.01,
                       noise_rel: float = 1e-4):
    """RFlux ``despiking(variant = "v3")`` (Vitale et al. 2021), step by step.

    1. gaps filled forward then backward (``zoo::na.locf`` twice);
    2. a small Gaussian jitter, sd ``noise_rel * |x|``, so repeated values do
       not make the repeated-median slopes degenerate (RFlux's ``rnorm``;
       unseeded there, ``seed`` here);
    3. the signal: ``robfilter::rm.filter(width = wsignal)`` -- Siegel's
       repeated median per centred window, edges extrapolated
       (``_despike_kernels.rm_filter``, checked against robfilter to 1e-13);
    4. the local scale: ``rollapply(res, wscale, Qn, by = wby, fill = NA)``,
       interior gaps interpolated linearly, ends filled, floored at the Qn of
       the whole residual series and at ``floor``
       (``_despike_kernels.rolling_qn``, bit-identical to ``qn_rb``);
    5. spikes: ``|res| > zth * sigma``.

    ``floor`` is RFlux's 0.01 in *raw instrument units*; the driver passes
    the SI equivalent for the column (``qc_tests._common.qn_floor_for``), as
    the QC battery does, because in mol/mol a literal 0.01 would mask every
    CO2 spike. ``scale_floor`` is the ambient-column resolution floor.
    If the filter fails (more than one missing level), the scale is taken
    on the differenced series instead, as in RFlux.
    """
    from fluxit.steps.raw.qc_tests._common import qn_rb

    x = np.asarray(x, dtype=float)
    x_c = pd.Series(x).ffill().bfill().to_numpy()
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    x_raw = x_c + rng.normal(loc=0.0, scale=np.abs(noise_rel * x_c)) if noise_rel else x_c.copy()
    try:
        fit_rm, _slope = _rm_filter(x_raw, int(wsignal))
    except ValueError:
        fit_rm = np.full(x.size, np.nan)

    def _fill(base: np.ndarray) -> np.ndarray:
        # zoo::na.approx(na.rm = FALSE) then na.locf forwards and backwards
        return (pd.Series(base).interpolate(method="linear", limit_area="inside")
                .ffill().bfill().to_numpy())

    if np.sum(np.isnan(fit_rm)) > 1:
        res = np.empty_like(x_c)
        res[0] = np.nan
        res[1:] = np.diff(x_c)
        finite = res[np.isfinite(res)]
        lbound = max(qn_rb(finite) if finite.size >= 2 else 0.0, scale_floor)
        base = _fill(_rolling_qn(res, int(wscale), int(wby), False))
    else:
        res = x_c - fit_rm
        finite = res[np.isfinite(res)]
        lbound = max(qn_rb(finite) if finite.size >= 2 else 0.0, floor, scale_floor)
        base = _fill(_rolling_qn(res, int(wscale), int(wby), True))
    sigma_est = np.where(base < lbound, lbound, base)
    with np.errstate(invalid="ignore"):
        spike_index = np.where(np.abs(res) > zth * sigma_est)[0]
    ts_cleaned = np.copy(x)
    ts_cleaned[spike_index] = fit_rm[spike_index]
    return {"ts_cleaned": ts_cleaned, "spike_loc": spike_index.tolist(),
            "sigma": sigma_est, "signal": fit_rm}


def despiking_method_2(x, wsignal, wscale, wby=1, zth=5, seed: int | None = None):
    raise NotImplementedError("Despiking method 2 is not implemented yet.")



def despike_vickers97(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    """
    Vickers & Mahrt (1997)-style spike detection/removal, per-column passes.
    """
    if d.empty:
        return cfg, md, d, res

    def _cfg_pref(*items, default=None):
        for item in items:
            if isinstance(item, str):
                val = cfg.get(item)
            else:
                val = item
            if val is not None:
                return val
        return default

    def _cfg_float(*keys, default: float) -> float:
        val = _cfg_pref(*keys, default=default)
        return float(val) if val is not None else default

    def _cfg_int_local(*keys, default: int) -> int:
        val = _cfg_pref(*keys, default=default)
        return int(val) if val is not None else default

    def _cfg_bool_local(*keys, default: bool) -> bool:
        val = _cfg_pref(*keys, default=default)
        return flag_on(val, default)

    sample_hz = resolve_sampling_frequency(md, d)
    if sample_hz <= 0:
        md["despiking.vickers97.error"] = "sampling_frequency_missing"
        logger.warning("Vickers97 despiking skipped: sampling_frequency is missing.")
        return cfg, md, d, res

    # The slot length by its flat key, not ``cfg.time.slot_minutes``: a
    # project without a [time] section has no ``time`` node, and the
    # attribute chain raised on None in every slot. Absent, it is the 30
    # minutes config._slot_minutes gives the run.
    avrg_len_min = _cfg_float(
        cfg.raw.despike_raw_data.vickers97.avrg_len_minutes,
        "time.slot_minutes",
        default=DEFAULT_SLOT_SECONDS / 60.0,
    )
    win_len_min = avrg_len_min / 6.0
    nn = int(win_len_min * sample_hz * 60.0)
    if nn <= 0:
        nn = 1

    dflt = VICKERS97_DEFAULTS
    step = _cfg_int_local(cfg.raw.despike_raw_data.vickers97.step, default=dflt["step"])
    max_pass = _cfg_int_local(cfg.raw.despike_raw_data.vickers97.max_pass,
                              default=dflt["max_pass"])
    lim_step = _cfg_float(cfg.raw.despike_raw_data.vickers97.lim_step, default=dflt["lim_step"])
    num_spk = _cfg_int_local(cfg.raw.despike_raw_data.vickers97.num_spk, default=dflt["num_spk"])
    filter_sr = _cfg_bool_local(cfg.raw.despike_raw_data.vickers97.filter_sr,
                                default=dflt["filter_sr"])
    ddof = _cfg_int_local(cfg.raw.despike_raw_data.vickers97.stdev_ddof,
                          default=dflt["stdev_ddof"])
    error_value = _cfg_pref(cfg.raw.despike_raw_data.vickers97.error_value,
                            default=dflt["error_value"])
    detect_only = _cfg_bool_local(cfg.raw.despike_raw_data.vickers97.detect_only,
                                  default=dflt["detect_only"])

    if detect_only:
        max_pass = 1

    default_lim = _cfg_float(
        cfg.raw.despike_raw_data.vickers97.lim_default,
        cfg.raw.despike_raw_data.zth,
        default=dflt["lim_default"],
    )

    # Read the VALUES directly: _cfg_pref treats string arguments as
    # config KEY NAMES, which silently swallowed any actual column list
    # (the explicit .columns opt-in never worked through it).
    columns_raw = cfg.raw.despike_raw_data.columns
    if columns_raw is None:
        columns_raw = cfg.raw.despike_raw_data.vickers97.columns
    if columns_raw:
        columns = [c.strip() for c in str(columns_raw).split(",") if c.strip()]
        columns = expand_base_columns(d, columns)
    else:
        # Default: the screened columns -- science (sonic + species-form
        # gas) and ambient (TA, PA, RH), whose slot means feed the
        # thermodynamics. Auxiliary/diagnostic columns are never despiked
        # implicitly; use the .columns config key to opt anything else in.
        columns = select_screened_columns(d)

    spike_summary: dict[str, dict[str, int]] = {}

    for col in columns:
        series = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
        if error_value is not None:
            try:
                err_val = float(error_value)
                series = np.where(series == err_val, np.nan, series)
            except Exception:
                pass

        if np.isnan(series).all():
            continue

        col_base = col.split("@", 1)[0]
        col_key = f"raw.despike_raw_data.vickers97.lim.{col_base}"
        col_key_lower = f"raw.despike_raw_data.vickers97.lim.{col_base.lower()}"
        col_key_full = f"raw.despike_raw_data.vickers97.lim.{col}"
        adv_lim = _cfg_float(
            col_key_full,
            col_key,
            col_key_lower,
            default=default_lim,
        )

        is_spike = np.zeros(len(series), dtype=bool)
        total_spikes = 0
        total_spikes_sng = 0
        passes = 0
        current = series
        scale_floor = _ambient_scale_floor(series) if is_ambient_column(col) else 0.0
        while passes < max_pass:
            passes += 1
            loc_mean, loc_std = _local_stats(current, nn, step, ddof)
            if scale_floor > 0.0:
                loc_std = np.maximum(loc_std, scale_floor)
            current, nspikes, nspikes_sng = _vickers_pass(
                current, loc_mean, loc_std, adv_lim, num_spk, is_spike
            )
            total_spikes += nspikes
            total_spikes_sng += nspikes_sng
            if nspikes == 0:
                break
            adv_lim += lim_step

        d[col] = current
        spike_summary[col] = {
            "spike_events": int(total_spikes),
            "spike_samples": int(total_spikes_sng),
        }
        res.raw[f"{col}_spikes"] = int(total_spikes_sng)
        res.raw[f"{col}_spike_events"] = int(total_spikes)

    if spike_summary:
        md["despiking.vickers97.spikes"] = spike_summary

    return cfg, md, d, res


def despike_mauder13(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    """
    Mauder et al. (2013)-style spike detection. Spikes are set to NaN.
    """
    if d.empty:
        return cfg, md, d, res

    def _cfg_pref(*items, default=None):
        for item in items:
            if isinstance(item, str):
                val = cfg.get(item)
            else:
                val = item
            if val is not None:
                return val
        return default

    def _cfg_float(*keys, default: float) -> float:
        val = _cfg_pref(*keys, default=default)
        return float(val) if val is not None else default

    def _cfg_int_local(*keys, default: int) -> int:
        val = _cfg_pref(*keys, default=default)
        return int(val) if val is not None else default

    def _cfg_bool_local(*keys, default: bool) -> bool:
        val = _cfg_pref(*keys, default=None)
        if val is None:
            return default
        return flag_on(val, default)

    dflt = MAUDER13_DEFAULTS
    zlim = _cfg_float(cfg.raw.despike_raw_data.mauder13.zlim, default=dflt["zlim"])
    max_pass = _cfg_int_local(cfg.raw.despike_raw_data.mauder13.max_pass,
                              default=dflt["max_pass"])
    detect_only = _cfg_bool_local(
        "raw.despike_raw_data.mauder13.detect_only",
        cfg.raw.despike_raw_data.mauder13.detect_only,
        default=dflt["detect_only"])
    error_value = _cfg_pref(cfg.raw.despike_raw_data.mauder13.error_value,
                            default=dflt["error_value"])

    if detect_only:
        max_pass = 1

    # Read the VALUES directly: _cfg_pref treats string arguments as
    # config KEY NAMES, which silently swallowed any actual column list
    # (the explicit .columns opt-in never worked through it).
    columns_raw = cfg.raw.despike_raw_data.columns
    if columns_raw is None:
        columns_raw = cfg.raw.despike_raw_data.mauder13.columns
    if columns_raw:
        columns = [c.strip() for c in str(columns_raw).split(",") if c.strip()]
        columns = expand_base_columns(d, columns)
    else:
        # Default: the screened columns -- science (sonic + species-form
        # gas) and ambient (TA, PA, RH), whose slot means feed the
        # thermodynamics. Auxiliary/diagnostic columns are never despiked
        # implicitly; use the .columns config key to opt anything else in.
        columns = select_screened_columns(d)

    spike_summary: dict[str, dict[str, int]] = {}
    current_series: dict[str, np.ndarray] = {}
    is_spike: dict[str, np.ndarray] = {}
    total_spikes: dict[str, int] = {}
    total_spikes_sng: dict[str, int] = {}
    scale_floor: dict[str, float] = {}

    for col in columns:
        series = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
        if error_value is not None:
            try:
                err_val = float(error_value)
                series = np.where(series == err_val, np.nan, series)
            except Exception:
                pass
        if np.isnan(series).all():
            continue
        current_series[col] = series
        is_spike[col] = np.zeros(len(series), dtype=bool)
        total_spikes[col] = 0
        total_spikes_sng[col] = 0
        scale_floor[col] = _ambient_scale_floor(series) if is_ambient_column(col) else 0.0

    passes = 0
    while passes < max_pass and current_series:
        passes += 1
        any_spikes = False
        for col, current in current_series.items():
            medx = np.nanmedian(current)
            mad = max(np.nanmedian(np.abs(current - medx)), scale_floor.get(col, 0.0))
            updated, nspikes, nspikes_sng = _mauder_pass(current, medx, mad, zlim, is_spike[col])
            current_series[col] = updated
            total_spikes[col] += nspikes
            total_spikes_sng[col] += nspikes_sng
            if nspikes != 0:
                any_spikes = True
        if not any_spikes:
            break

    for col, current in current_series.items():
        if not detect_only:
            d[col] = current
        spike_summary[col] = {
            "spike_events": int(total_spikes.get(col, 0)),
            "spike_samples": int(total_spikes_sng.get(col, 0)),
        }
        res.raw[f"{col}_spikes"] = int(total_spikes_sng.get(col, 0))
        res.raw[f"{col}_spike_events"] = int(total_spikes.get(col, 0))

    if spike_summary:
        md["despiking.mauder13.spikes"] = spike_summary

    return cfg, md, d, res


def despike_vitale21(cfg: Dict[str, Any],
                     md: Dict[str, Any],
                     d: pd.DataFrame,
                     res: dict) -> tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame, dict]:
    """
    Apply Vitale 2021 per-series despiking to numeric columns, preserving existing NaNs.
    """
    if d.empty:
        return cfg, md, d, res

    dflt = VITALE21_DEFAULTS
    wsignal = int(cfg.raw.despike_raw_data.vitale21.wsignal or dflt["wsignal"])
    wscale = int(cfg.raw.despike_raw_data.vitale21.wscale or dflt["wscale"])
    wby = int(cfg.raw.despike_raw_data.vitale21.wby or dflt["wby"])
    zth = float(cfg.raw.despike_raw_data.vitale21.zth or dflt["zth"])
    seed_raw = cfg.raw.despike_raw_data.vitale21.seed
    if seed_raw is None:
        seed_raw = dflt["seed"]
    rng = np.random.default_rng(int(seed_raw)) if seed_raw is not None else None

    columns_raw = cfg.raw.despike_raw_data.columns
    if columns_raw:
        columns = [c.strip() for c in str(columns_raw).split(",") if c.strip()]
        columns = expand_base_columns(d, columns)
    else:
        # Default: the screened columns -- science (sonic + species-form
        # gas) and ambient (TA, PA, RH), whose slot means feed the
        # thermodynamics. Auxiliary/diagnostic columns are never despiked
        # implicitly; use the .columns config key to opt anything else in.
        columns = select_screened_columns(d)

    for col in columns:
        series = pd.to_numeric(d[col], errors="coerce")
        if series.isna().all():
            continue
        arr = series.to_numpy(dtype=float)
        orig_nan = np.isnan(arr)
        seed = None
        if rng is not None:
            seed = int(rng.integers(0, 2**32 - 1))
        from fluxit.steps.raw.qc_tests._common import (qn_floor_for,
                                                        warn_unscaled_once)
        col_floor = qn_floor_for(col)
        if col_floor is None:
            # No defined instrument resolution for this quantity: a floor
            # from another quantity would either mask every spike or clamp
            # the scale to nothing, so the column is left undespiked and
            # said so, rather than despiked against a borrowed number.
            warn_unscaled_once(col, "vitale21 despiking")
            continue
        try:
            result = despiking_vitale21(
                arr, wsignal=wsignal, wscale=wscale, wby=wby, zth=zth, seed=seed,
                scale_floor=_ambient_scale_floor(arr) if is_ambient_column(col) else 0.0,
                floor=col_floor)
        except Exception as e:
            logger.error("Despiking failed for column %s: %s", col, e)
            continue

        spike_idx = np.array(result.get("spike_loc", []), dtype=int)
        if spike_idx.size:
            spike_idx = spike_idx[(spike_idx >= 0) & (spike_idx < len(arr))]
            spike_idx = spike_idx[~orig_nan[spike_idx]]

        cleaned = np.array(arr, copy=True, dtype=float)
        if spike_idx.size:
            cleaned[spike_idx] = np.nan
        cleaned[orig_nan] = np.nan
        d[col] = cleaned
        res.raw[f"{col}_spikes"] = int(spike_idx.size)

    return cfg, md, d, res


def despike_method_2(cfg: Dict[str, Any],
                     md: Dict[str, Any],
                     d: pd.DataFrame,
                     res: dict) -> tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame, dict]:
    """Despiking method 2 (not yet implemented)."""
    raise NotImplementedError("Despiking method 2 is not implemented yet.")


def despike_custom(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    dotted = cfg.raw.despike_raw_data.custom_callable
    if not dotted:
        raise ValueError("raw.despike_raw_data.custom_callable is required for custom despiking.")
    extra = cfg.raw.despike_raw_data.custom_extra_path
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Custom despiking callable must return (cfg, md, d, res).")
    return out


#: The summary's name for a column's spike count, ``spikes_<col>``
#: (``spike_counts``; recipe 52).
SPIKES_PREFIX = "spikes_"


def spike_counts(raw: dict[str, Any], d: pd.DataFrame) -> dict[str, int]:
    """Each despiked column's spike count in ``raw``, as the summary keeps it:
    ``spikes_<col>``, the samples the despiker marked as spikes and replaced
    (vickers97) or set to NaN (mauder13, vitale21), as plain ints -- the
    ``<col>_spikes`` every method writes, 0 where it found none.

    Only the columns of ``d``. A column the despiker did not run on (an
    auxiliary channel, an all-NaN series, despiking off) has no key, so its
    summary value is empty rather than 0. The spike events (``<col>_spike_events``,
    vickers97 and mauder13 only) are not kept."""
    out: dict[str, int] = {}
    for col in d.columns:
        key = f"{col}_spikes"
        if key in raw:
            value = raw[key]
            out[f"{SPIKES_PREFIX}{col}"] = int(getattr(value, "magnitude", value))
    return out


#: The method of a project that names none (fluxit-209, the default
#: pipeline): Vickers and Mahrt (1997).
DEFAULT_METHOD = "vickers97"


def despike_raw_data_driver(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    """
    Driver for despiking.
    Options:
        raw.despike_raw_data = vickers97 (default) | vitale21 | mauder13 | custom | none
        raw.despike_raw_data.columns = optional comma-separated list of columns to despike
        raw.despike_raw_data.custom_callable = module.func
        raw.despike_raw_data.custom_extra_path = optional ; separated sys.path entries
        raw.despike_raw_data.failure_policy = fail|skip|warn
    """
    if d.empty:
        return cfg, md, d, res

    algo = str(cfg.raw.despike_raw_data or DEFAULT_METHOD).lower()
    failure = str(cfg.raw.despike_raw_data.failure_policy or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"method_1", "method1", "m1", "basic", "vitale21", "vitale_21"}:
            cfg, md, d, res = despike_vitale21(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"method_2", "method2", "m2"}:
            cfg, md, d, res = despike_method_2(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"vickers97", "vickers_97", "vickers", "vickers97_colwise", "vickers_97_colwise", "vickers_colwise", "vickers97_columnwise"}:
            cfg, md, d, res = despike_vickers97(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"mauder13", "mauder_13"}:
            cfg, md, d, res = despike_mauder13(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo == "custom":
            cfg, md, d, res = despike_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        logger.warning("Unknown despiking algorithm '%s'; skipping despiking.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("Despiking step failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("Despiking step failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise

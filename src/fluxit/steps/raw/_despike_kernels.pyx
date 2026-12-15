# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""The per-sample loops of the despikers, compiled.

Each function is a line-for-line transliteration of the Python original in
``despike_raw_data.py`` (``_mauder_pass_py``, ``_vickers_pass_py``), which
stays there as the fallback when this extension is not built and as the
parity reference in ``tests/test_kernels_parity.py``. The loops carry
quirks that a vectorised rewrite would not reproduce -- in mauder13 a NaN
inside a run neither ends nor counts toward it; in vickers97 it extends
it -- and every decision must stay bit-identical, so the arithmetic and
control flow are copied, not reformulated.

Both take the working copy ``out`` and the ``is_spike`` mask (a bool array
viewed as uint8) and modify them in place; they return
``(nspikes, nspikes_sng)`` -- spike events and spike samples.

Rebuild after editing:  uv sync --extra dev --reinstall-package fluxit
"""

from libc.math cimport NAN, isnan

import numpy as np


def mauder_pass(double[::1] out, unsigned char[::1] is_spike,
                double upper, double lower):
    """Mauder et al. 2013: NaN every run of out-of-bounds samples that is followed
    by an in-bounds sample; the first and last samples are never tested."""
    cdef Py_ssize_t n = out.shape[0]
    cdef Py_ssize_t i, j, start, cnt = 0
    cdef long long nspikes = 0, nspikes_sng = 0
    cdef double val
    for i in range(1, n - 1):
        val = out[i]
        if isnan(val):
            continue
        if val > upper or val < lower:
            cnt += 1
            continue
        if cnt != 0:
            if not is_spike[i - 1]:
                nspikes += 1
                nspikes_sng += cnt
            start = i - cnt
            if start < 0:
                start = 0
            for j in range(start, i):
                is_spike[j] = 1
                out[j] = NAN
            cnt = 0
    return nspikes, nspikes_sng


def vickers_pass(double[::1] out, const double[::1] loc_mean, const double[::1] loc_std,
                 double adv_lim, long long num_spk, unsigned char[::1] is_spike):
    """Vickers & Mahrt 1997: NaN every run of at most ``num_spk`` samples
    beyond ``adv_lim`` local standard deviations; longer runs are kept."""
    cdef Py_ssize_t n = out.shape[0]
    cdef Py_ssize_t i, j, start
    cdef long long cnt = 0, nspikes = 0, nspikes_sng = 0
    cdef double val, upper, lower

    if n > 0 and not isnan(out[0]):
        upper = loc_mean[0] + adv_lim * loc_std[0]
        lower = loc_mean[0] - adv_lim * loc_std[0]
        if not isnan(upper) and out[0] > upper:
            out[0] = NAN
            if not is_spike[0]:
                nspikes += 1
                nspikes_sng += 1
                is_spike[0] = 1
        elif not isnan(lower) and out[0] < lower:
            out[0] = NAN
            if not is_spike[0]:
                nspikes += 1
                nspikes_sng += 1
                is_spike[0] = 1

    for i in range(1, n):
        val = out[i]
        if isnan(val):
            if cnt != 0:
                cnt += 1
            continue

        upper = loc_mean[i] + adv_lim * loc_std[i]
        lower = loc_mean[i] - adv_lim * loc_std[i]
        if not isnan(upper) and not isnan(lower) and (val > upper or val < lower):
            cnt += 1
            continue

        if cnt != 0 and cnt <= num_spk:
            if not is_spike[i - 1]:
                nspikes += 1
                nspikes_sng += cnt
            start = i - cnt
            for j in range(start, i):
                is_spike[j] = 1
                out[j] = NAN
            cnt = 0
        elif cnt > num_spk:
            cnt = 0

    return nspikes, nspikes_sng


# ─────────────────────── vickers97 window statistics ───────────────────────
#
# np.nanmean / np.nanstd of each window, reproduced bit for bit: numpy sums a
# contiguous float64 array with its pairwise summation (8 accumulators for
# blocks of up to 128, recursive halving above, split at multiples of 8), and
# nanmean/nanstd sum the window with NaN replaced by 0 (an exact no-op in
# every partial sum). The deviations are formed and summed the same way.
# despike_raw_data checks this against numpy at import and falls back to the
# numpy loop if a platform's numpy sums differently.

from libc.math cimport sqrt, NAN as _NAN

cdef double _pairwise_sum(const double* a, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i, n2
    cdef double res, r0, r1, r2, r3, r4, r5, r6, r7
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[i]
        return res
    elif n <= 128:
        r0 = a[0]; r1 = a[1]; r2 = a[2]; r3 = a[3]
        r4 = a[4]; r5 = a[5]; r6 = a[6]; r7 = a[7]
        i = 8
        while i < n - (n % 8):
            r0 += a[i]; r1 += a[i + 1]; r2 += a[i + 2]; r3 += a[i + 3]
            r4 += a[i + 4]; r5 += a[i + 5]; r6 += a[i + 6]; r7 += a[i + 7]
            i += 8
        res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:
            res += a[i]
            i += 1
        return res
    else:
        n2 = n // 2
        n2 -= n2 % 8
        return _pairwise_sum(a, n2) + _pairwise_sum(a + n2, n - n2)


def pairwise_sum(const double[::1] a):
    """numpy's float64 summation, exposed for the import-time self-check."""
    return _pairwise_sum(&a[0], a.shape[0]) if a.shape[0] else 0.0


def window_nanstats(const double[::1] series, Py_ssize_t window_len, Py_ssize_t step,
                    Py_ssize_t wdw_num, int ddof):
    """``(means, stds)`` of the ``wdw_num`` windows ``series[w*step :
    w*step + window_len]``: np.nanmean and np.nanstd(ddof) of each window,
    NaN for an all-NaN window or when fewer than ddof + 1 values remain."""
    cdef Py_ssize_t n = series.shape[0], w, i, start, cnt
    cdef double[::1] buf = np.empty(window_len, dtype=np.float64)
    cdef double[::1] means = np.empty(wdw_num, dtype=np.float64)
    cdef double[::1] stds = np.empty(wdw_num, dtype=np.float64)
    cdef double tot, avg, dev, var, v
    with nogil:
        for w in range(wdw_num):
            start = step * w
            if start + window_len > n:
                means[w] = _NAN
                stds[w] = _NAN
                continue
            cnt = 0
            for i in range(window_len):
                v = series[start + i]
                if isnan(v):
                    buf[i] = 0.0
                else:
                    buf[i] = v
                    cnt += 1
            if cnt == 0:
                means[w] = _NAN
                stds[w] = _NAN
                continue
            tot = _pairwise_sum(&buf[0], window_len)
            avg = tot / cnt
            means[w] = avg
            for i in range(window_len):
                v = series[start + i]
                if isnan(v):
                    buf[i] = 0.0
                else:
                    dev = v - avg
                    buf[i] = dev * dev
            if cnt - ddof <= 0:
                stds[w] = _NAN
            else:
                var = _pairwise_sum(&buf[0], window_len) / (cnt - ddof)
                stds[w] = sqrt(var)
    return np.asarray(means), np.asarray(stds)


# ─────────────────────────── vitale21 (RFlux v3) ───────────────────────────
#
# The repeated-median filter of robfilter::rm.filter (Siegel's repeated
# median slope per centred window, level = median of y - slope * offset,
# the first and last (width-1)/2 points extrapolated with the first / last
# full window's line) and the rolling Qn of RFlux's despiking(variant="v3").
# Medians follow R: the mean of the two middle values for an even count.

cdef void _isort(double* a, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i, j
    cdef double v
    for i in range(1, n):
        v = a[i]
        j = i - 1
        while j >= 0 and a[j] > v:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = v


cdef double _select(double* a, Py_ssize_t n, Py_ssize_t k) noexcept nogil:
    """The k-th smallest of a[0:n] (0-indexed); a is reordered so that
    a[:k] <= a[k] <= a[k+1:]. Quickselect, median-of-three pivot."""
    cdef Py_ssize_t lo = 0, hi = n - 1, i, j, mid
    cdef double v, t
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


cdef double _rmedian(double* a, Py_ssize_t n) noexcept nogil:
    """R's median of a[0:n] (reorders a): the middle value, or the mean of
    the two middle values for an even count."""
    cdef Py_ssize_t i, h = n // 2
    cdef double lo_mid, hi_mid
    if n % 2:
        return _select(a, n, h)
    lo_mid = _select(a, n, h - 1)
    hi_mid = a[h]
    for i in range(h + 1, n):          # smallest of the upper part
        if a[i] < hi_mid:
            hi_mid = a[i]
    return 0.5 * (lo_mid + hi_mid)


def rm_filter(const double[::1] y, Py_ssize_t width):
    """``(level, slope)`` of robfilter::rm.filter(y, width) with its
    defaults (extrapolate = TRUE) for a series without missing values."""
    cdef Py_ssize_t n = y.shape[0], k = width // 2, t, a, b, j
    cdef double[::1] level = np.full(n, np.nan, dtype=np.float64)
    cdef double[::1] slope = np.full(n, np.nan, dtype=np.float64)
    cdef double[::1] inner = np.empty(width, dtype=np.float64)
    cdef double[::1] s = np.empty(width, dtype=np.float64)
    cdef double beta
    if width < 5 or width % 2 == 0 or n < width:
        raise ValueError("rm_filter: width must be odd, >= 5 and <= len(y)")
    with nogil:
        for t in range(k, n - k):
            for a in range(width):
                j = 0
                for b in range(width):
                    if b != a:
                        s[j] = (y[t - k + b] - y[t - k + a]) / (b - a)
                        j += 1
                inner[a] = _rmedian(&s[0], width - 1)
            beta = _rmedian(&inner[0], width)
            for a in range(width):
                s[a] = y[t - k + a] - beta * (a - k)
            level[t] = _rmedian(&s[0], width)
            slope[t] = beta
        for t in range(k):
            level[t] = level[k] + slope[k] * (t - k)
            slope[t] = slope[k]
        for t in range(n - k, n):
            level[t] = level[n - k - 1] + slope[n - k - 1] * (t - (n - k - 1))
            slope[t] = slope[n - k - 1]
    return np.asarray(level), np.asarray(slope)


# robustbase::Qn small-sample corrections for n = 2..12
cdef double _QN_SMALL_CORR[11]
_QN_SMALL_CORR[:] = [0.399356, 0.99365, 0.51321, 0.84401, 0.6122,
                     0.85877, 0.66993, 0.87344, 0.72014, 0.88906, 0.75743]


cdef double _qn_small(double* v, Py_ssize_t m, double* work) noexcept nogil:
    """robustbase::Qn with default arguments of v[0:m] (m >= 2): the
    choose(m//2 + 1, 2)-th smallest |v_i - v_j|, times 2.21914, with the
    finite-sample correction. Exact order statistic, like the O(n log n)
    kernel, found here by sorting the m(m-1)/2 differences (m is a window)."""
    cdef Py_ssize_t i, j, npair = 0, h
    cdef long long kk
    cdef double r, corr
    for i in range(m):
        for j in range(i + 1, m):
            work[npair] = v[i] - v[j] if v[i] >= v[j] else v[j] - v[i]
            npair += 1
    h = m // 2 + 1
    kk = (<long long>h) * (h - 1) // 2
    r = 2.21914 * _select(work, npair, <Py_ssize_t>(kk - 1))
    if m <= 12:
        return r * _QN_SMALL_CORR[m - 2]
    if m % 2:
        corr = (1.60188 + (-2.1284 - 5.172 / m) / m) / m + 1.0
    else:
        corr = (3.67561 + (1.9654 + (6.987 - 77.0 / m) / m) / m) / m + 1.0
    return r / corr


def rolling_qn(const double[::1] x, Py_ssize_t width, Py_ssize_t by, bint omit_na):
    """zoo::rollapply(x, width, function(w) Qn(w'), by = by, fill = NA)
    with centre alignment: Qn at positions k, k + by, ... <= n - 1 - k
    (k = width // 2), NaN elsewhere. ``omit_na``: Qn(na.omit(w)) (a window
    with fewer than 2 finite values gives NaN); otherwise a window holding
    any NaN gives NaN, as robustbase's Qn does."""
    cdef Py_ssize_t n = x.shape[0], k = width // 2, t, i, m
    cdef double[::1] out = np.full(n, np.nan, dtype=np.float64)
    cdef double[::1] v = np.empty(width, dtype=np.float64)
    cdef double[::1] work = np.empty(width * (width - 1) // 2 + 1, dtype=np.float64)
    cdef bint bad
    if width < 2 or by < 1:
        raise ValueError("rolling_qn: width >= 2 and by >= 1")
    with nogil:
        t = k
        while t <= n - 1 - k:
            m = 0
            bad = False
            for i in range(t - k, t - k + width):
                if isnan(x[i]):
                    if not omit_na:
                        bad = True
                        break
                else:
                    v[m] = x[i]
                    m += 1
            if not bad and m >= 2:
                out[t] = _qn_small(&v[0], m, &work[0])
            t += by
    return np.asarray(out)

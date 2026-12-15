# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Compiled pieces of the Vitale et al. (2024) pre-whitening timelag: the
Levinson-Durbin recursion with AIC order selection behind ``_fit_ar``.

A transliteration of the Python loop in ``compensate_timelag_vitale._fit_ar_py``
(kept there as the fallback and the parity reference). Not bit-identical to
it: the Python version's inner products go through BLAS, whose summation
order this plain loop does not reproduce; agreement is to rounding, and the
selected order and the detected lag were checked equal on real slots
(docs/evidence/2026-09-11-fit-ar.md).

Rebuild after editing:  uv sync --extra dev --reinstall-package fluxit
"""

from libc.math cimport log

import numpy as np


def levinson_aic(const double[::1] r, long long n):
    """AR coefficients of the AIC-best order from the biased autocovariances
    ``r[0..max_order]`` of a series of ``n`` finite samples.

    Mirrors R's ``ar(x, aic=TRUE, method="yule-walker")``: order 0 (white
    noise, AIC = n·log r[0]) is the baseline; each Levinson step yields the
    coefficients and innovation variance of order p; the recursion stops
    when the innovation variance is no longer positive. Returns the
    coefficients of the best order as a float64 array (empty for order 0).
    """
    cdef Py_ssize_t max_order = r.shape[0] - 1
    cdef Py_ssize_t p, j, best_p = 0
    cdef double sigma2 = r[0], best_aic, num, kp, aic
    cdef double[::1] a = np.zeros(max_order, dtype=np.float64)
    cdef double[::1] a_old = np.zeros(max_order, dtype=np.float64)
    cdef double[::1] best = np.zeros(max_order, dtype=np.float64)

    if max_order < 1 or sigma2 <= 0.0:
        return np.empty(0, dtype=np.float64)
    best_aic = n * log(sigma2)

    for p in range(1, max_order + 1):
        # reflection coefficient k_p = (r[p] - Σ_{j=1..p-1} a_j r[p-j]) / σ²_{p-1}
        num = r[p]
        for j in range(p - 1):
            num -= a[j] * r[p - 1 - j]
        kp = num / sigma2

        # a_new[j] = a_old[j] - k_p * a_old[p-1-j-1] for j < p-1;  a_new[p-1] = k_p
        for j in range(p - 1):
            a_old[j] = a[j]
        for j in range(p - 1):
            a[j] = a_old[j] - kp * a_old[p - 2 - j]
        a[p - 1] = kp

        sigma2 = sigma2 * (1.0 - kp * kp)
        if sigma2 <= 0.0:
            break

        aic = n * log(sigma2) + 2.0 * p
        if aic < best_aic:
            best_aic = aic
            best_p = p
            for j in range(p):
                best[j] = a[j]

    return np.asarray(best[:best_p]).copy()

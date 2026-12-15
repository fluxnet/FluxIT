# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Exact Rousseeuw–Croux Qn in O(n log n) — the compiled kernels behind ``qn_rb``.

Both kernels compute the raw statistic Q*_n = {|x_i − x_j| : i < j}_(k), the
k-th smallest pairwise difference with k = choose(n//2 + 1, 2), as the
doubles ``y[i] − y[j]`` (i > j) of the sorted series y. The consistency
constant and the finite-sample correction are applied by the caller
(``_common.qn_rb``), exactly as robustbase's R wrapper does around its C
``Qn0``. The k-th order statistic of one set of doubles is one double, so the
two kernels return the same value bit for bit; they differ in how they find
it.

``qn_raw`` (the kernel in use, fluxit-191) brackets the k-th difference from
a random sample of the candidate differences, counts every row of the sorted
difference matrix against the two bracket values with two pointers, keeps
the candidates between them, and repeats until a few n candidates are left,
which it lists and selects from. A round of 2048 draws cuts the candidates
about fifteen-fold, where a Croux–Rousseeuw weighted-median trial cuts them
by a quarter at least: on white noise at n = 36 000, 4.3 ms against 26 ms
(fluxit-191). The
sample only decides how fast the rounds converge, never the value returned:
a bracket that misses the target still cuts the candidates to one side of
it, and a round that cuts nothing is followed by a single-value split, which
always does. Floating-point subtraction is monotone in each argument, so a
row's differences stay ordered and the counts are exact. Input holding NaN
or ±inf goes to the reference kernel, whose result on it is FluxIT's.

``qn_raw_cr`` (the reference, kept for that input and for the tests that pin
``qn_raw`` to it) is the selection algorithm of Croux & Rousseeuw (1992),
"Time-efficient algorithms for two highly robust estimators of scale".

``qn_raw_cr`` is derived from statsmodels 0.14.6
``statsmodels/robust/_qn.pyx`` (BSD-3; notice below), which follows the
authors' Fortran line for line. Two changes, both invisible in the result:

1. the weighted high median selects **in place** with a quickselect on
   preallocated buffers, where the original called ``np.partition`` on a
   fresh copy at every iteration — 700–1 200 calls per Qn evaluation and
   76–84 % of its run time;
2. the pair counts n(n+1)/2, n², sump and sumq are **64-bit**; the 32-bit
   original segfaults at n = 46 341 and overflows at n = 72 000 (a 60-min
   slot at 20 Hz).

Returns the same double, bit for bit, as the statsmodels kernel wherever that
one runs (n ≤ 46 340) and as ``robustbase::Qn`` at every n tried
(docs/evidence/2026-09-11-qn-r-vs-python.md). Unlike robustbase it does not
truncate differences to ``float`` inside the search, so it reproduces what
FluxIT computed before this kernel existed rather than robustbase's search
path; the two were bit-identical on every series compared.

Rebuild after editing:  uv sync --extra dev --reinstall-package fluxit

---------------------------------------------------------------------------
statsmodels licence (BSD-3), retained as required for the derived code:

Copyright (C) 2006, Jonathan E. Taylor
All rights reserved.

Copyright (c) 2006-2008 Scipy Developers.
All rights reserved.

Copyright (c) 2009-2018 statsmodels Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

  a. Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.
  b. Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.
  c. Neither the name of statsmodels nor the names of its contributors
     may be used to endorse or promote products derived from this software
     without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL STATSMODELS OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.
---------------------------------------------------------------------------
"""

from libc.math cimport ceil, floor, sqrt
from libc.stdint cimport int64_t, uint64_t

import numpy as np


cdef void _psort(double* a, Py_ssize_t n, Py_ssize_t k) noexcept nogil:
    """Partial sort in place: a[k] becomes the k-th smallest (0-indexed),
    with a[:k] <= a[k] <= a[k+1:]. Quickselect, median-of-three pivot."""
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


cdef double _whimed(double* a, int* w, Py_ssize_t n,
                    double* a_cand, double* a_srt, int* w_cand) noexcept nogil:
    """Weighted high median in O(n): the smallest a[j] such that the total
    weight of all a[i] <= a[j] is strictly greater than half the total
    weight. ``a`` and ``w`` are consumed (shrunk in place); the three
    scratch buffers must each hold n elements."""
    cdef int64_t wleft, wmid, wright, w_tot = 0, wrest = 0
    cdef double trial
    cdef Py_ssize_t i, n2, kcand
    for i in range(n):
        w_tot += w[i]
    while True:
        n2 = n // 2
        for i in range(n):
            a_srt[i] = a[i]
        _psort(a_srt, n, n2)
        trial = a_srt[n2]
        wleft = 0; wmid = 0; wright = 0
        for i in range(n):
            if a[i] < trial:
                wleft += w[i]
            elif a[i] > trial:
                wright += w[i]
            else:
                wmid += w[i]
        kcand = 0
        if 2 * (wrest + wleft) > w_tot:
            for i in range(n):
                if a[i] < trial:
                    a_cand[kcand] = a[i]; w_cand[kcand] = w[i]; kcand += 1
        elif 2 * (wrest + wleft + wmid) <= w_tot:
            for i in range(n):
                if a[i] > trial:
                    a_cand[kcand] = a[i]; w_cand[kcand] = w[i]; kcand += 1
            wrest += wleft + wmid
        else:
            return trial
        n = kcand
        for i in range(n):
            a[i] = a_cand[i]; w[i] = w_cand[i]


def qn_raw_cr(const double[::1] a):
    """The raw Qn order statistic by Croux–Rousseeuw's algorithm (n >= 2).

    The reference ``qn_raw`` is pinned to, and the kernel for input holding
    NaN or ±inf. No consistency constant, no finite-sample correction — see
    the module docstring. The input is not modified.
    """
    cdef Py_ssize_t n = a.shape[0]
    if n < 2:
        raise ValueError("qn_raw needs at least 2 samples, got %d" % n)
    cdef Py_ssize_t h = n // 2 + 1
    cdef int64_t k = (<int64_t>h) * (h - 1) // 2
    cdef int64_t n_left = (<int64_t>n) * (n + 1) // 2
    cdef int64_t n_right = (<int64_t>n) * n
    cdef int64_t k_new = k + n_left
    cdef int64_t sump, sumq
    cdef Py_ssize_t i, j, jh, l
    cdef double trial = 0.0
    cdef int found = 0, overrun = 0

    cdef double[::1] y = np.sort(a)              # the one numpy call: sort once
    cdef double[::1] work = np.empty(n, dtype=np.float64)
    cdef double[::1] a_cand = np.empty(n, dtype=np.float64)
    cdef double[::1] a_srt = np.empty(n, dtype=np.float64)
    cdef int[::1] left = np.empty(n, dtype=np.intc)
    cdef int[::1] right = np.empty(n, dtype=np.intc)
    cdef int[::1] weight = np.empty(n, dtype=np.intc)
    cdef int[::1] p = np.empty(n, dtype=np.intc)
    cdef int[::1] q = np.empty(n, dtype=np.intc)

    with nogil:
        for i in range(n):
            left[i] = <int>(n - i + 1)
            right[i] = <int>(n if i <= h else n - (i - h))

        while n_right - n_left > n:
            j = 0
            for i in range(1, n):
                if left[i] <= right[i]:
                    weight[j] = right[i] - left[i] + 1
                    jh = left[i] + weight[j] // 2
                    work[j] = y[i] - y[n - jh]
                    j += 1
            # p is free scratch here; it is recomputed below
            trial = _whimed(&work[0], &weight[0], j, &a_cand[0], &a_srt[0], &p[0])
            j = 0
            for i in range(n - 1, -1, -1):
                while j < n and (y[i] - y[n - j - 1]) < trial:
                    j += 1
                p[i] = <int>j
            j = n + 1
            for i in range(n):
                while (y[i] - y[n - j + 1]) > trial:
                    j -= 1
                q[i] = <int>j
            sump = 0
            sumq = 0
            for i in range(n):
                sump += p[i]
                sumq += q[i]
            sumq -= n
            if k_new <= sump:
                for i in range(n):
                    right[i] = p[i]
                n_right = sump
            elif k_new > sumq:
                for i in range(n):
                    left[i] = q[i]
                n_left = sumq
            else:
                found = 1
                break

        if not found:
            j = 0
            for i in range(1, n):
                for l in range(left[i], right[i] + 1):
                    if j >= n:
                        overrun = 1
                        break
                    work[j] = y[i] - y[n - l]
                    j += 1
                if overrun:
                    break
            if not overrun:
                k_new = k_new - (n_left + 1)
                if k_new > j - 1:
                    k_new = j - 1
                elif k_new < 0:
                    k_new = 0
                _psort(&work[0], j, <Py_ssize_t>k_new)
                trial = work[k_new]

    if overrun:
        raise RuntimeError("qn_raw_cr: candidate set exceeded n; this should be impossible")
    return trial


cdef inline uint64_t _lcg(uint64_t* s) noexcept nogil:
    """Knuth's MMIX linear congruential step; the top 53 bits are the draw.
    Only the sampling uses it, so its quality decides speed, never the
    result."""
    s[0] = s[0] * <uint64_t>6364136223846793005ULL + <uint64_t>1442695040888963407ULL
    return s[0] >> 11


def qn_raw(const double[::1] a, Py_ssize_t sample=0):
    """The raw Qn order statistic of a contiguous float64 array (n >= 2).

    Equal, bit for bit, to ``qn_raw_cr`` — see the module docstring.
    ``sample`` is the bracket's sample size (0: 2048, fewer below that many
    candidates); it changes the speed only. No consistency constant, no
    finite-sample correction. The input is not modified.
    """
    cdef Py_ssize_t n = a.shape[0]
    if n < 2:
        raise ValueError("qn_raw needs at least 2 samples, got %d" % n)
    cdef Py_ssize_t t
    cdef double z
    for t in range(n):
        z = a[t] - a[t]
        if z != z:                       # NaN or ±inf: the reference kernel
            return qn_raw_cr(a)

    cdef Py_ssize_t h = n // 2 + 1
    cdef int64_t k = (<int64_t>h) * (h - 1) // 2
    # Below `cap` candidates, list them and select; a few n costs about one
    # round of counting.
    cdef Py_ssize_t cap = 2 * n if 2 * n > 65536 else 65536
    cdef Py_ssize_t ns = sample if sample > 0 else 2048
    cdef double[::1] y = np.sort(a)
    # Row i (1 <= i < n) of the difference matrix, in increasing order:
    # m -> y[i] - y[i - 1 - m], m = 0 .. i - 1. Its candidates are
    # lo[i] <= m < hi[i]; the r-th smallest candidate is the answer.
    cdef int64_t[::1] lo = np.zeros(n, dtype=np.int64)
    cdef int64_t[::1] hi = np.zeros(n, dtype=np.int64)
    cdef int64_t[::1] cl = np.zeros(n, dtype=np.int64)
    cdef int64_t[::1] cr = np.zeros(n, dtype=np.int64)
    cdef int64_t[::1] cum = np.zeros(n, dtype=np.int64)
    cdef double[::1] buf = np.empty(cap if cap > ns else ns, dtype=np.float64)
    cdef int64_t total = 0, r = k, nlt, nle, prev, acc, u, m, c1, c2
    cdef Py_ssize_t i, p, q, ilo, ihi, mid, lo_idx, hi_idx, c, s_n
    cdef uint64_t state = <uint64_t>0x853C49E6748FEA9BULL
    cdef double t_lo, t_hi, phi, delta, result = 0.0
    cdef int single = 0, found = 0

    with nogil:
        for i in range(1, n):
            # A difference spanning more than h samples has more than k
            # differences at or below it (every pair inside its span), so it
            # cannot be the k-th: Croux–Rousseeuw's own starting bound.
            hi[i] = i if i < h else h
            total += hi[i]
        while total > cap:
            # Sample candidates uniformly: a draw u in [0, total) is the
            # u-th candidate in row order.
            s_n = ns if ns < total else <Py_ssize_t>total
            acc = 0
            for i in range(n):
                acc += hi[i] - lo[i]
                cum[i] = acc
            for t in range(s_n):
                u = <int64_t>(_lcg(&state) % <uint64_t>total)
                ilo = 0
                ihi = n - 1
                while ilo < ihi:
                    mid = (ilo + ihi) >> 1
                    if cum[mid] > u:
                        ihi = mid
                    else:
                        ilo = mid + 1
                m = lo[ilo] + u - (cum[ilo - 1] if ilo > 0 else 0)
                buf[t] = y[ilo] - y[ilo - 1 - m]
            # The target's place in the sorted sample, give or take three
            # binomial standard deviations; one value after a round that
            # cut nothing.
            phi = (<double>r - 0.5) / <double>total
            if single:
                lo_idx = <Py_ssize_t>(phi * s_n)
                hi_idx = lo_idx
            else:
                delta = 3.0 * sqrt(s_n * phi * (1.0 - phi)) + 2.0
                lo_idx = <Py_ssize_t>floor(phi * s_n - delta)
                hi_idx = <Py_ssize_t>ceil(phi * s_n + delta)
            if lo_idx < 0:
                lo_idx = 0
            if lo_idx > s_n - 1:
                lo_idx = s_n - 1
            if hi_idx < lo_idx:
                hi_idx = lo_idx
            if hi_idx > s_n - 1:
                hi_idx = s_n - 1
            _psort(&buf[0], s_n, lo_idx)
            t_lo = buf[lo_idx]
            if hi_idx > lo_idx:
                _psort(&buf[lo_idx + 1], s_n - lo_idx - 1, hi_idx - lo_idx - 1)
                t_hi = buf[hi_idx]
            else:
                t_hi = t_lo
            # Per row: c1 differences below t_lo, c2 at or below t_hi (each
            # row ascends in m; both boundaries move right as i grows),
            # clipped to the row's candidates.
            p = 0
            q = 0
            nlt = 0
            nle = 0
            for i in range(1, n):
                while p < i and y[i] - y[p] >= t_lo:
                    p += 1
                while q < i and y[i] - y[q] > t_hi:
                    q += 1
                c1 = i - p
                c2 = i - q
                if c1 < lo[i]:
                    c1 = lo[i]
                elif c1 > hi[i]:
                    c1 = hi[i]
                if c2 < lo[i]:
                    c2 = lo[i]
                elif c2 > hi[i]:
                    c2 = hi[i]
                cl[i] = c1
                cr[i] = c2
                nlt += c1 - lo[i]
                nle += c2 - lo[i]
            prev = total
            if r <= nlt:                 # below t_lo
                for i in range(1, n):
                    hi[i] = cl[i]
                total = nlt
            elif r > nle:                # above t_hi
                for i in range(1, n):
                    lo[i] = cr[i]
                r -= nle
                total -= nle
            elif t_lo == t_hi:           # every remaining candidate is t_lo
                result = t_lo
                found = 1
                break
            else:                        # between: the usual case
                for i in range(1, n):
                    lo[i] = cl[i]
                    hi[i] = cr[i]
                r -= nlt
                total = nle - nlt
            single = 1 if total == prev else 0
        if not found:
            c = 0
            for i in range(1, n):
                for m in range(lo[i], hi[i]):
                    buf[c] = y[i] - y[i - 1 - m]
                    c += 1
            _psort(&buf[0], c, <Py_ssize_t>(r - 1))
            result = buf[r - 1]
    return result

"""Exact Rousseeuw–Croux Qn in vectorised NumPy — the kernel behind ``qn_rb``
when the compiled ``_qn`` extension is not built or ``FLUXIT_PURE_PYTHON``
is set.

``qn_raw_np`` computes the statistic the compiled ``_qn.qn_raw`` computes,
by the same algorithm: Q*_n, the k-th smallest of the pairwise differences
``y[i] − y[j]`` (i > j) of the sorted series y, k = choose(n//2 + 1, 2). The
consistency constant and the finite-sample correction stay with the caller
(``_common.qn_rb``).

Row i (1 <= i < n) of the difference matrix, m -> y[i] − y[i − 1 − m] for
m = 0 .. i − 1, ascends in m; its candidates are lo[i] <= m < hi[i], and the
r-th smallest candidate is the answer. A round draws candidates uniformly,
takes two bracket values around the target's expected place among the
draws, counts for every row at once how many of its candidates lie below the
lower bracket and how many at or below the upper one, and keeps the side or
the band between them that holds the target. Once a few n candidates are
left it lists them and selects. The draws come from a generator with a fixed
seed, and they decide only how fast the rounds converge, never the value
returned: a bracket that misses the target still cuts the candidates to one
side of it, and a round that cuts nothing is followed by a single-value
split, which always does.

The counts are exact. Where a row's threshold falls in the sorted series is
found with ``np.searchsorted`` from the shifted threshold ``y[i] − t``,
which can round differently from the difference ``y[i] − y[j]`` it stands
for; each row's boundary is then checked against the difference itself and
moved, one block of tied values at a time, until the two agree. Floating-
point subtraction is monotone in each argument, so a row's differences stay
ordered and the corrected boundary is the true one. The k-th smallest of one
set of doubles is one double, so the result is the compiled kernel's
(``tests/test_kernels_parity.py`` pins it at up to 200 000 samples).

Memory is O(n): no array of all n² differences is ever built, and no Python
loop runs over the samples — a round is a handful of whole-array operations,
and the number of rounds grows with log n.

Input holding NaN or ±inf returns NaN. The compiled kernel hands such input
to its Croux–Rousseeuw reference, whose comparisons with NaN make its result
an artefact of the search path rather than a statistic (NaN, +inf, an
unrelated finite value or a RuntimeError, depending on where the values
sit); FluxIT itself only ever passes finite samples.
"""
from __future__ import annotations

import math

import numpy as np

#: Candidates drawn per round to place the brackets; it changes the speed
#: only. Four times the compiled kernel's 2048: drawing is cheap here and a
#: round of counting is not, and at n = 72 000 this was the fastest of 2048,
#: 8192, 32 768 and 131 072.
SAMPLE = 8192

#: The draws' fixed seed, so every call takes the same path.
_SEED = 0x853C49E6748FEA9B


def _beyond(y: np.ndarray, rows: np.ndarray, t: float, strict: bool) -> np.ndarray:
    """Per row i, how many j < i have ``y[i] − y[j] >= t`` (``strict``: the
    row's count below ``t`` is then i minus it) or ``y[i] − y[j] > t`` (the
    count at or below ``t``). Those j form a prefix of the row, so the answer
    is the row's boundary."""
    # A first guess from the shifted threshold: y[i] − y[j] >= t is, up to
    # rounding, y[j] <= y[i] − t.
    b = np.searchsorted(y, y - t, side="right" if strict else "left")
    np.minimum(b, rows, out=b)

    def out(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        d = y[i] - y[j]
        return d >= t if strict else d > t

    # Too far left: y[b] is still beyond t. Step past its tied values.
    i = np.flatnonzero(b < rows)
    i = i[out(i, b[i])]
    while i.size:
        b[i] = np.minimum(np.searchsorted(y, y[b[i]], side="right"), i)
        i = i[b[i] < i]
        i = i[out(i, b[i])]
    # Too far right: y[b − 1] is not beyond t. Step back past its tied values.
    i = np.flatnonzero(b > 0)
    i = i[~out(i, b[i] - 1)]
    while i.size:
        b[i] = np.searchsorted(y, y[b[i] - 1], side="left")
        i = i[b[i] > 0]
        i = i[~out(i, b[i] - 1)]
    return b


def qn_raw_np(a, sample: int = 0) -> float:
    """The raw Qn order statistic of a 1-D float array (n >= 2).

    The compiled ``qn_raw``'s statistic by the same algorithm, in NumPy —
    see the module docstring. ``sample`` is the bracket's sample size per
    round (0: ``SAMPLE``); it changes the speed only. No consistency
    constant, no finite-sample correction. NaN for input holding NaN or
    ±inf. The input is not modified.
    """
    x = np.asarray(a, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"qn_raw needs a 1-D array, got {x.ndim} dimensions")
    n = int(x.size)
    if n < 2:
        raise ValueError(f"qn_raw needs at least 2 samples, got {n}")
    if not np.isfinite(x).all():
        return math.nan
    # Differences of finite doubles can overflow to inf, as in the compiled
    # kernel; they are counted and selected like any other value.
    with np.errstate(over="ignore"):
        return _select(np.sort(x), sample)


def _select(y: np.ndarray, sample: int) -> float:
    """The k-th smallest pairwise difference of the sorted finite ``y``."""
    n = int(y.size)
    h = n // 2 + 1
    r = h * (h - 1) // 2
    rows = np.arange(n, dtype=np.int64)
    lo = np.zeros(n, dtype=np.int64)
    # A difference spanning more than h samples has more than k differences
    # at or below it (every pair inside its span), so it cannot be the k-th:
    # Croux–Rousseeuw's own starting bound.
    hi = np.minimum(rows, h)
    total = int(hi.sum())
    # Below `cap` candidates, list them and select; a few n costs about one
    # round of counting.
    cap = max(2 * n, 65536)
    ns = sample if sample > 0 else SAMPLE
    rng = np.random.default_rng(_SEED)
    single = False
    while total > cap:
        # A uniform draw u in [0, total) is the u-th candidate in row order.
        cnt = hi - lo
        cum = np.cumsum(cnt)
        s_n = min(ns, total)
        u = rng.integers(0, total, size=s_n, dtype=np.int64)
        row = np.searchsorted(cum, u, side="right")
        m = lo[row] + (u - (cum[row] - cnt[row]))
        draws = np.sort(y[row] - y[row - 1 - m])
        # The target's place among the draws, give or take three binomial
        # standard deviations; one value after a round that cut nothing.
        phi = (r - 0.5) / total
        if single:
            lo_idx = hi_idx = int(phi * s_n)
        else:
            delta = 3.0 * math.sqrt(s_n * phi * (1.0 - phi)) + 2.0
            lo_idx = math.floor(phi * s_n - delta)
            hi_idx = math.ceil(phi * s_n + delta)
        lo_idx = min(max(lo_idx, 0), s_n - 1)
        hi_idx = min(max(hi_idx, lo_idx), s_n - 1)
        t_lo = float(draws[lo_idx])
        t_hi = float(draws[hi_idx])
        # Per row: c1 candidates below t_lo, c2 at or below t_hi, clipped to
        # the row's candidates.
        c1 = np.clip(rows - _beyond(y, rows, t_lo, True), lo, hi)
        c2 = np.clip(rows - _beyond(y, rows, t_hi, False), lo, hi)
        nlt = int((c1 - lo).sum())
        nle = int((c2 - lo).sum())
        prev = total
        if r <= nlt:                 # below t_lo
            hi = c1
            total = nlt
        elif r > nle:                # above t_hi
            lo = c2
            r -= nle
            total -= nle
        elif t_lo == t_hi:           # every remaining candidate is t_lo
            return t_lo
        else:                        # between: the usual case
            lo = c1
            hi = c2
            r -= nlt
            total = nle - nlt
        single = total == prev

    # List the candidates left, row by row, and select the r-th smallest.
    cnt = hi - lo
    nz = np.flatnonzero(cnt)
    c = cnt[nz]
    row = np.repeat(nz, c)
    m = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(c) - c - lo[nz], c)
    d = y[row] - y[row - 1 - m]
    return float(np.partition(d, r - 1)[r - 1])

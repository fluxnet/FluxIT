"""NA-tolerant STL decomposition — a NumPy port of R's `stlplus`.

FluxIT's flux-series QC (``clean_fluxes``) follows Vitale et al. (2020),
whose reference implementation (RFlux ``cleanFlux``/``despiking``) uses the
`stlplus` R package (Hafen) rather than classic STL: it tolerates missing
values natively and supports post-seasonal "frequency components" in place
of a single trend. This module ports the subset of `stlplus` that the
Vitale procedure exercises, faithfully to the R package (R code +
Rcpp `c_loess` / `c_ma` / `c_interp` kernels):

* local (tricube-weighted) regression of degree 0/1 with NA-aware
  nearest-neighbour windows,
* evaluation on a jump grid + cubic Hermite interpolation,
* the STL inner loop (cycle-subseries smoothing, low-pass, trend),
* the outer robustness-weight loop (bisquare),
* sequential post-seasonal frequency components.

Not ported (unused by the Vitale configuration): ``s.window="periodic"``,
``degree=2``, blending, sub.start, critfreq-derived trend windows.

Reference: R package `stlplus` v0.5.2 (GPL); algorithm per Cleveland et
al. (1990) STL and Hafen (2010).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["stlplus", "StlplusResult"]


def _nextodd(x: float) -> int:
    # R: round() uses banker's rounding; window args here are integers or
    # x.5-free, so python round() is equivalent for our inputs.
    xr = int(round(x))
    return xr + 1 if xr % 2 == 0 else xr


def _loess_windows_nona(m: np.ndarray, n: int, span: int
                        ) -> tuple[np.ndarray, np.ndarray]:
    """R `.loess_stlplus` noNA branch: left window index (1-based) and
    max distance per evaluation point."""
    s2 = (span + 1) // 2  # span is odd -> exact
    if n < span:
        l_idx = np.ones(m.size, dtype=np.int64)
        r_idx = np.full(m.size, n, dtype=np.int64)
    else:
        l_idx = np.where(m < s2, 1,
                         np.where(m > n - s2, n - span + 1, m - s2 + 1)
                         ).astype(np.int64)
        r_idx = l_idx + span - 1
    aa = np.abs(m - l_idx)
    bb = np.abs(r_idx - m)
    max_dist = np.maximum(aa, bb).astype(float)
    if span >= n:
        max_dist += (span - n) / 2.0
    return l_idx, max_dist


def _loess_windows_na(m: np.ndarray, x2: np.ndarray, span: int
                      ) -> tuple[np.ndarray, np.ndarray]:
    """R `.loess_stlplus` NA branch: nearest `span` non-NA positions.

    ``x2`` holds the (sorted, 1-based) positions of the finite samples.
    The k nearest neighbours of a point on a sorted 1-D grid form a
    contiguous window; slide a two-pointer window to find it. Returns the
    left index INTO x2 (1-based) and the max distance.
    """
    n2 = x2.size
    span3 = min(span, n2)
    l_idx = np.empty(m.size, dtype=np.int64)
    max_dist = np.empty(m.size, dtype=float)
    # two-pointer: for each m, the best window [j, j+span3-1] minimises
    # max(m - x2[j], x2[j+span3-1] - m).
    j = 0
    order = np.argsort(m, kind="stable")
    for oi in order:
        mi = float(m[oi])
        while (j + span3 < n2 and
               # moving right improves the window iff the new right end is
               # closer than the current left end
               abs(x2[j + span3] - mi) < abs(mi - x2[j])):
            j += 1
        l_idx[oi] = j + 1
        max_dist[oi] = max(abs(mi - x2[j]), abs(x2[j + span3 - 1] - mi))
    if span > n2:
        max_dist += (span - n2) / 2.0
    return l_idx, max_dist


def _c_loess(xx: np.ndarray, yy: np.ndarray, degree: int, span: int,
             ww: np.ndarray, m: np.ndarray, l_idx0: np.ndarray,
             max_dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Port of stlplus's Rcpp `c_loess`: tricube-weighted local regression
    of degree 0/1 evaluated at points `m` (values, not indices).

    `l_idx0` is the 0-based left window start into xx/yy; window length is
    `span` (clamped to n).
    """
    n = xx.size
    span = min(span, n)
    n_m = m.size
    result = np.zeros(n_m, dtype=float)
    slopes = np.zeros(n_m, dtype=float)
    # vectorised across evaluation points: build (n_m, span) index matrix
    idx = l_idx0[:, None] + np.arange(span)[None, :]
    x = xx[idx] - m[:, None].astype(float)
    r = np.abs(x)
    tmp1 = r / max_dist[:, None]
    tmp2 = 1.0 - tmp1 * tmp1 * tmp1
    w = tmp2 * tmp2 * tmp2
    w *= ww[idx]
    y = yy[idx]
    a = w.sum(axis=1)
    if degree == 0:
        result = (w * y).sum(axis=1) / a
        return result, slopes
    xw = x * w
    x2w = x * xw
    b = xw.sum(axis=1)
    c = x2w.sum(axis=1)
    det = 1.0 / (a * c - b * b)
    a1 = c * det
    b1 = -b * det
    c1 = a * det
    result = ((w * a1[:, None] + xw * b1[:, None]) * y).sum(axis=1)
    slopes = ((w * b1[:, None] + xw * c1[:, None]) * y).sum(axis=1)
    return result, slopes


def _c_interp(m: np.ndarray, fits: np.ndarray, slopes: np.ndarray,
              at: np.ndarray) -> np.ndarray:
    """Port of stlplus's `c_interp` (+ the R-level NaN vertex filter):
    cubic Hermite interpolation from (m, fits, slopes) onto `at`."""
    if np.isnan(fits).any():
        keep = ~np.isnan(fits)
        m, fits, slopes = m[keep], fits[keep], slopes[keep]
    n_at = at.size
    ans = np.empty(n_at, dtype=float)
    j = 0
    for i in range(n_at):
        if j + 1 < m.size - 1 and at[i] > m[j + 1]:
            j += 1
        # R's c_interp advances at most one vertex per point (at is dense);
        # replicate exactly, including no bounds guard beyond the above.
        h = m[j + 1] - m[j]
        u = (at[i] - m[j]) / h
        u2 = u * u
        u3 = u2 * u
        ans[i] = ((2 * u3 - 3 * u2 + 1) * fits[j]
                  + (3 * u2 - 2 * u3) * fits[j + 1]
                  + (u3 - 2 * u2 + u) * slopes[j] * h
                  + (u3 - u2) * slopes[j + 1] * h)
    return ans


def _loess_stlplus(y: np.ndarray, span: int, degree: int,
                   weights: np.ndarray | None, m: np.ndarray,
                   y_idx: np.ndarray | None = None,
                   jump: int = 1, at: np.ndarray | None = None
                   ) -> np.ndarray:
    """Port of R `.loess_stlplus` (blend=0 path).

    y : series (may contain NaN); x is implicitly 1..len(y).
    m : evaluation points (1-based positions; may include 0 / len+1).
    y_idx : finite mask of y (default: computed).
    at : dense output positions (default: m).
    """
    y = np.asarray(y, dtype=float)
    n_full = y.size
    if weights is None:
        weights = np.ones(n_full, dtype=float)
    if y_idx is None:
        y_idx = ~np.isnan(y)
    no_na = bool(y_idx.all())
    x_full = np.arange(1, n_full + 1, dtype=float)
    xx = x_full[y_idx]
    yy = y[y_idx]
    ww = weights[y_idx]
    n = xx.size
    if at is None:
        at = m
    m = np.asarray(m, dtype=np.int64)
    if span % 2 == 0:
        span += 1
    if no_na:
        l_idx, max_dist = _loess_windows_nona(m, n, span)
    else:
        l_idx, max_dist = _loess_windows_na(m.astype(float), xx, span)
    result, slopes = _c_loess(xx, yy, degree, span, ww, m, l_idx - 1,
                              max_dist)
    if jump > 1:
        return _c_interp(m.astype(float), result, slopes,
                         np.asarray(at, dtype=float))
    return result


def _c_ma(x: np.ndarray, n_p: int) -> np.ndarray:
    """Port of stlplus's `c_ma`: MA(n_p) twice then MA(3); output length
    len(x) - 2*n_p (the classic STL low-pass filter)."""
    n = x.size
    nn = n - n_p * 2
    ma = np.empty(nn + n_p + 1, dtype=float)
    csum = np.concatenate(([0.0], np.cumsum(x)))
    ma[:] = (csum[n_p: n_p + nn + n_p + 1] - csum[: nn + n_p + 1]) / n_p
    ma2 = (np.convolve(ma, np.ones(n_p), mode="valid")) / n_p  # len nn+2
    ans = (np.convolve(ma2, np.ones(3), mode="valid")) / 3.0   # len nn
    return ans


@dataclass
class StlplusResult:
    raw: np.ndarray
    seasonal: np.ndarray
    trend: np.ndarray
    remainder: np.ndarray = field(default=None)
    weights: np.ndarray = field(default=None)
    fc: list[np.ndarray] = field(default_factory=list)

    @property
    def fitted(self) -> np.ndarray:
        if self.fc:
            return self.seasonal + np.sum(self.fc, axis=0)
        return self.seasonal + self.trend


def stlplus(y, n_p: int, s_window: int, s_degree: int = 1,
            t_window: int | None = None, t_degree: int = 1,
            fc_window=None, fc_degree=None,
            l_window: int | None = None, l_degree: int | None = None,
            inner: int = 2, outer: int = 1,
            zero_weight: float = 1e-6) -> StlplusResult:
    """Seasonal-trend decomposition per R `stlplus` (subset; see module
    docstring). `y` may contain NaN. Windows/jumps follow the R defaults:
    ``s.jump = ceil(s.window/10)`` etc.

    ``t_window`` is required when no default is wanted (the critfreq
    formula is not ported; the Vitale call always passes it explicitly).
    """
    Y = np.asarray(y, dtype=float).copy()
    Y[np.isinf(Y)] = np.nan
    n = Y.size
    n_p = int(n_p)
    s_window = _nextodd(s_window)
    if t_window is None:
        raise NotImplementedError("t_window=None (critfreq default) is not ported; "
                                  "pass the window explicitly.")
    t_window = _nextodd(t_window)
    if l_window is None:
        l_window = _nextodd(n_p)
    else:
        l_window = _nextodd(l_window)
    if l_degree is None:
        l_degree = t_degree
    s_jump = int(np.ceil(s_window / 10.0))
    t_jump = int(np.ceil(t_window / 10.0))
    l_jump = int(np.ceil(l_window / 10.0))

    y_idx = ~np.isnan(Y)
    cycle_sub = np.resize(np.arange(1, n_p + 1), n)  # rep(1:n.p, ...)[1:n]
    for i in range(1, n_p + 1):
        if not y_idx[cycle_sub == i].any():
            raise ValueError("at least one subseries has all values missing")

    st = n_p          # 0-based start of the middle block of C
    trend = np.zeros(n, dtype=float)
    w = np.ones(n, dtype=float)
    C = np.full(n + 2 * n_p, np.nan, dtype=float)
    cs1 = cycle_sub[:n_p]
    cs2 = cycle_sub[-n_p:]
    c_labels = np.concatenate([cs1, cycle_sub, cs2])
    seasonal = np.zeros(n, dtype=float)

    for _o_iter in range(outer):
        for _iter in range(inner):
            Y_detr = Y - trend
            for i in range(1, n_p + 1):
                sub_mask = cycle_sub == i
                ysub = Y_detr[sub_mask]
                ln = ysub.size
                cs_ev = np.arange(1, ln + 1, s_jump)
                if cs_ev[-1] != ln:
                    cs_ev = np.append(cs_ev, ln)
                cs_ev = np.concatenate(([0], cs_ev, [ln + 1]))
                tmps = _loess_stlplus(ysub, span=s_window, degree=s_degree,
                                      weights=w[sub_mask], m=cs_ev,
                                      jump=s_jump,
                                      at=np.arange(0, ln + 2))
                C[c_labels == i] = tmps
            ma3 = _c_ma(C, n_p)
            l_ev = np.arange(1, n + 1, l_jump)
            if l_ev[-1] != n:
                l_ev = np.append(l_ev, n)
            L = _loess_stlplus(ma3, span=l_window, degree=l_degree,
                               weights=w, m=l_ev, y_idx=y_idx,
                               jump=l_jump, at=np.arange(1, n + 1))
            seasonal = C[st: st + n] - L
            D = Y - seasonal
            t_ev = np.arange(1, n + 1, t_jump)
            if t_ev[-1] != n:
                t_ev = np.append(t_ev, n)
            trend = _loess_stlplus(D, span=t_window, degree=t_degree,
                                   weights=w, m=t_ev, y_idx=y_idx,
                                   jump=t_jump, at=np.arange(1, n + 1))
        if outer > 1:
            mid1 = int(np.floor(n / 2 + 1))
            mid2 = n - mid1 + 1
            R = Y - seasonal - trend
            R_abs = np.abs(R)
            # R: sort() drops NA; take elements mid1..mid2 (1-based) of the
            # sorted vector — for even n these are two values, odd n one.
            srt = np.sort(R_abs[~np.isnan(R_abs)])
            lo, hi = min(mid1, mid2), max(mid1, mid2)
            h = 3.0 * srt[lo - 1: hi].sum()
            h9 = 0.999 * h
            h1 = 0.001 * h
            w = (1.0 - (R_abs / h) ** 2) ** 2
            w[R_abs <= h1] = 1.0
            w[R_abs >= h9] = 0.0
            w[w == 0.0] = zero_weight
            w[np.isnan(w)] = 1.0

    fc_list: list[np.ndarray] = []
    if fc_window is not None:
        fc_window = [(int(_nextodd(fw))) for fw in np.atleast_1d(fc_window)]
        if fc_degree is None:
            fc_degree = [1] * len(fc_window)
        fc_degree = list(np.atleast_1d(fc_degree))
        while len(fc_degree) < len(fc_window):
            fc_degree.append(fc_degree[-1])
        fc_cum = np.zeros(n, dtype=float)
        for fw, fd in zip(fc_window, fc_degree):
            fj = int(np.ceil(fw / 10.0))
            fc_ev = np.arange(1, n + 1, fj)
            if fc_ev[-1] != n:
                fc_ev = np.append(fc_ev, n)
            comp = _loess_stlplus(Y - seasonal - fc_cum, span=fw,
                                  degree=int(fd), weights=w, m=fc_ev,
                                  y_idx=y_idx, jump=fj,
                                  at=np.arange(1, n + 1))
            fc_cum = fc_cum + comp
            fc_list.append(comp)

    remainder = Y - seasonal - (np.sum(fc_list, axis=0) if fc_list else trend)
    return StlplusResult(raw=Y, seasonal=seasonal, trend=trend,
                         remainder=remainder, weights=w, fc=fc_list)

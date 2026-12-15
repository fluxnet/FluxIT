"""Pairwise-complete lagged sums of two series, for every lag at once.

Three places in the pipeline evaluate a covariance or correlation of two
high-frequency series at many lags — the covariance-maximisation timelag
search, the LSR test's cross-correlation function, and the
Finkelstein & Sims random-uncertainty integral — and each did it with a
Python loop over lags, every iteration a fresh pass over the whole slot.
All three need the same six sums over the pairs ``(x[i], y[i + k])`` in
which both samples are finite:

    n_k  = Σ 1,   sx_k = Σ x,   sy_k = Σ y,   sxx_k = Σ x²,   syy_k = Σ y²,
    sxy_k = Σ x·y

and from those any pairwise-complete moment follows. This module computes
them for a whole range of lags with FFT cross-correlations of the
zero-filled series and their finite masks, exactly the quantities the loops
formed one lag at a time — the same pairs, the same exclusions, so NaN
handling is identical to a per-lag joint mask. The results differ from the
direct sums only by floating-point rounding, at the level of 1e-13 relative
(the series are centred on their means first so that no sum suffers
cancellation). The pair counts are rounded back to integers, which they
are exactly.

A series summed against several partners at the same lags (the LSR test's
vertical wind, against every scalar) is prepared once as a ``LagSeries``:
its mask, centring and three spectra are computed on first use and reused,
and each pairing runs the same operations on the same arrays as a fresh
call, so the sums are equal to the bit.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

__all__ = [
    "LagSeries",
    "lag_nfft",
    "lagged_cov_centred",
    "lagged_cov_pairwise",
    "lagged_pair_sums",
    "lagged_pearson",
    "pair_sums",
    "pearson_from_sums",
]


def lag_nfft(n: int, lag_min: int, lag_max: int) -> int:
    """The transform length for series of length `n` at lags
    [lag_min, lag_max]: long enough that no genuine pair aliases with a
    padded zero."""
    lags = np.arange(int(lag_min), int(lag_max) + 1)
    reach = int(max(abs(lags.min()), abs(lags.max()))) if lags.size else 0
    return next_fast_len(n + reach)


class LagSeries:
    """One series prepared for pairwise-complete lagged sums.

    ``f`` is its finite mask as 0/1, ``x0`` the series centred on the mean
    of its finite samples with the others zeroed, ``x0x0`` its square; the
    spectra of the three (length ``nfft``) are computed on first use and
    kept. Pairing it with several series costs its preparation and its three
    transforms once.
    """

    __slots__ = ("_arrays", "_spectra", "mean", "n", "nfft")

    def __init__(self, x: np.ndarray, nfft: int):
        x = np.asarray(x, dtype=float)
        f = np.isfinite(x)
        self.n = x.size
        self.nfft = int(nfft)
        self.mean = float(np.mean(x[f])) if f.any() else 0.0
        x0 = np.where(f, x - self.mean, 0.0)
        self._arrays = {"f": f.astype(float), "x0": x0, "x0x0": x0 * x0}
        self._spectra: dict[str, np.ndarray] = {}

    def spectrum(self, key: str) -> np.ndarray:
        """rfft of ``f``, ``x0`` or ``x0x0`` at ``nfft``."""
        s = self._spectra.get(key)
        if s is None:
            s = self._spectra[key] = rfft(self._arrays[key], self.nfft)
        return s


def pair_sums(sx: LagSeries, sy: LagSeries, lag_min: int, lag_max: int
              ) -> dict[str, np.ndarray]:
    """``lagged_pair_sums`` of two prepared series (same length and
    ``nfft``); c[k] = Σ_i a[i]·b[i + k] for each of the six products, at
    `lags`, wrapped modulo ``nfft``."""
    if sy.n != sx.n or sy.nfft != sx.nfft:
        raise ValueError("pair_sums: the two series must share length and nfft")
    lags = np.arange(int(lag_min), int(lag_max) + 1)
    nfft = sx.nfft
    if nfft != lag_nfft(sx.n, lag_min, lag_max):
        raise ValueError("pair_sums: the series were prepared for other lags")
    idx = np.mod(lags, nfft)
    out = []
    for a, ka, b, kb in ((sx, "f", sy, "f"), (sx, "x0", sy, "f"), (sx, "f", sy, "x0"),
                         (sx, "x0x0", sy, "f"), (sx, "f", sy, "x0x0"),
                         (sx, "x0", sy, "x0")):
        c = irfft(np.conj(a.spectrum(ka)) * b.spectrum(kb), nfft)
        out.append(c[idx])
    cnt, s_x, s_y, sxx, syy, sxy = out
    cnt = np.rint(cnt)
    cnt[cnt < 0] = 0.0
    return {"lags": lags, "n": cnt, "sx": s_x, "sy": s_y, "sxx": sxx, "syy": syy,
            "sxy": sxy, "mx": sx.mean, "my": sy.mean}


def lagged_pair_sums(x: np.ndarray, y: np.ndarray, lag_min: int, lag_max: int
                     ) -> dict[str, np.ndarray]:
    """The six pairwise-complete sums at every lag in [lag_min, lag_max].

    Lag k pairs x[i] with y[i + k] (k > 0: y is "late"). Returns arrays of
    length lag_max − lag_min + 1 under the keys ``n``, ``sx``, ``sy``,
    ``sxx``, ``syy``, ``sxy``, plus ``mx`` / ``my`` — the means each series
    was centred on before summing. A caller wanting sums of the *raw*
    values shifts back with them; the pairwise moments below never need to.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if y.size != n:
        raise ValueError("lagged_pair_sums: x and y must have the same length")
    nfft = lag_nfft(n, lag_min, lag_max)
    return pair_sums(LagSeries(x, nfft), LagSeries(y, nfft), lag_min, lag_max)


def pearson_from_sums(s: dict[str, np.ndarray]) -> np.ndarray:
    """``lagged_pearson`` from the sums ``lagged_pair_sums`` or
    ``pair_sums`` returned."""
    n = s["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        cxy = s["sxy"] - s["sx"] * s["sy"] / n
        cxx = s["sxx"] - s["sx"] * s["sx"] / n
        cyy = s["syy"] - s["sy"] * s["sy"] / n
        denom = np.sqrt(cxx * cyy)
        r = cxy / denom
    bad = (n < 2) | ~(denom > 0)
    r[bad] = np.nan
    return r


def lagged_pearson(x: np.ndarray, y: np.ndarray, lag_min: int, lag_max: int
                   ) -> np.ndarray:
    """Pearson correlation of the pairwise-complete pairs at every lag —
    what a loop of ``corrcoef(x[..], y[..])`` over the finite pairs gives.
    NaN where fewer than two pairs remain or a variance is zero."""
    return pearson_from_sums(lagged_pair_sums(x, y, lag_min, lag_max))


def lagged_cov_pairwise(x: np.ndarray, y: np.ndarray, lag_min: int, lag_max: int
                        ) -> np.ndarray:
    """Population covariance of the pairwise-complete pairs at every lag,
    with the means taken over those same pairs:
    ``mean(x·y) − mean(x)·mean(y)``. NaN where fewer than two pairs remain."""
    s = lagged_pair_sums(x, y, lag_min, lag_max)
    n = s["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = s["sxy"] / n - (s["sx"] / n) * (s["sy"] / n)
    c[n < 2] = np.nan
    return c


def lagged_cov_centred(x: np.ndarray, y: np.ndarray, lag_min: int, lag_max: int
                       ) -> np.ndarray:
    """Σ x'·y' / (n_k − 1) over the finite pairs at every lag, where x' and
    y' are the series centred on their *whole-series* means — the
    covariance-maximisation search's definition. NaN where n_k ≤ 1."""
    s = lagged_pair_sums(x, y, lag_min, lag_max)
    n = s["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = s["sxy"] / (n - 1.0)
    c[n <= 1] = np.nan
    return c

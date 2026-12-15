"""Per-flux-pair QC tests — Vitale et al. 2020 Sources 1, 2, 5 + qcStat extras.

Mirrors RFlux's `qcStat()` body in
RFlux's `R/qcStat.R` — every test here reduces a
flux pair (W + scalar) to a single statistic. Each function is its own
registry entry (toggleable from `cfg`) and follows the standard
pipeline signature.

Flux symbols:
    H   = (W, T_SONIC)
    FC  = (W, CO2 mixing-ratio / mole-fraction)
    LE  = (W, H2O mixing-ratio / mole-fraction)
    TAU = (W, U) and (W, V)  — tests take max() over the two

Tests:
    Source 1 — EC system malfunction & disturbances
        fmr     Fraction of missing records, %
        lgd     Longest gap duration, s

    Source 2 — Low signal resolution
        lsr     R² of CCFs (original vs after replace_repeats)

    Source 5 — Non-stationary conditions
        m98     Mahrt 1998 stationarity ratio

    qcStat per-flux extras (informational; no thresholds in Vitale et al. 2020)
        n0      Frozen-signal count (D0 in R) — count of consecutive equals
        cov_ws  COV(W, scalar) recomputed in QC step (no TAU output)

LSR / M98 / N0 / COV are gated on FMR/LGD via `raw.run_qc_tests.<test>.fmr_skip`
and `raw.run_qc_tests.<test>.lgd_skip` (defaults 15 % / 180 s, matching
R's `if (fmr > 15 | lgd > 180)` in `qcStat`).
"""
from __future__ import annotations

import numpy as np

from fluxit.lagsums import (
    LagSeries,
    lag_nfft,
    lagged_pearson,
    pair_sums,
    pearson_from_sums,
)

from . import _common as C


# ────────────────────────── helpers (file-local) ─────────────────────────

def _flux_na_mask(d, pair_list, flux: str) -> np.ndarray:
    """Boolean mask of rows where any pair member is non-finite."""
    if flux == "TAU":
        cols = sorted({c for pair in pair_list for c in pair})
    else:
        cols = list(pair_list[0])
    mask = np.zeros(len(d), dtype=bool)
    for c in cols:
        mask |= ~np.isfinite(C.as_float_array(d[c]))
    return mask


#: The per-flux tests' skip thresholds when ``raw.run_qc_tests.<test>.fmr_skip``
#: / ``.lgd_skip`` are unset (FMR in %, LGD in s), and the LSR test's
#: maximum lag (samples) when ``raw.run_qc_tests.lsr.max_lag`` is.
DEFAULT_FMR_SKIP = 15.0
DEFAULT_LGD_SKIP = 180.0
DEFAULT_LSR_MAX_LAG = 25


def _fmr_lgd_skip(res, flux, fmr_thr=DEFAULT_FMR_SKIP, lgd_thr=DEFAULT_LGD_SKIP) -> bool:
    """True if FMR/LGD breached the skip thresholds (matches R)."""
    fmr = res.raw.get(f"qc.fmr.{flux}")
    lgd = res.raw.get(f"qc.lgd.{flux}")
    if fmr is not None and fmr > fmr_thr:
        return True
    if lgd is not None and lgd > lgd_thr:
        return True
    return False


def _ccf_pearson_direct(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample CCF at lags ±max_lag, NaN-aware (R's `na.action=na.pass`),
    one lag at a time — the reference `_ccf_pearson` is checked against."""
    lags = np.arange(-max_lag, max_lag + 1)
    out = np.full(lags.size, np.nan, dtype=float)
    for i, lag in enumerate(lags):
        if lag < 0:
            xs, ys = x[-lag:], y[: len(y) + lag]
        elif lag > 0:
            xs, ys = x[:-lag], y[lag:]
        else:
            xs, ys = x, y
        m = np.isfinite(xs) & np.isfinite(ys)
        if int(m.sum()) < 2:
            continue
        a = xs[m] - xs[m].mean()
        b = ys[m] - ys[m].mean()
        denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
        if denom <= 0:
            continue
        out[i] = float(np.dot(a, b) / denom)
    return out


def _ccf_pearson(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample CCF at lags ±max_lag, NaN-aware (R's `na.action=na.pass`).

    Every lag at once (`fluxit.lagsums`): the same pairwise-complete
    Pearson correlation `_ccf_pearson_direct` forms lag by lag, to
    floating-point rounding (tests/test_kernels_parity.py).
    """
    return lagged_pearson(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                          -int(max_lag), int(max_lag))


def _r2_origin(orig: np.ndarray, sub: np.ndarray) -> float:
    """R²: through-origin regression `lm(orig ~ sub - 1)`."""
    m = np.isfinite(orig) & np.isfinite(sub)
    if int(m.sum()) < 2:
        return float("nan")
    x = sub[m]; y = orig[m]
    sxx = float(np.dot(x, x)); sxy = float(np.dot(x, y)); syy = float(np.dot(y, y))
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return (sxy * sxy) / (sxx * syy)


class _LsrColumns:
    """The LSR test's per-column work, done once a slot.

    A column's values, the positions of its repeats (``diff == 0``) and its
    ``LagSeries`` as measured and with the repeats set to NaN. W is paired
    with every scalar, and was re-read, re-centred and re-transformed for
    each; every pairing still runs the same operations on the same arrays.
    A column without repeats is its own repeat-removed series.
    """

    def __init__(self, d, nfft: int):
        self.d = d
        self.nfft = nfft
        self._values: dict = {}
        self._repeats: dict = {}
        self._series: dict = {}

    def values(self, col) -> np.ndarray:
        v = self._values.get(col)
        if v is None:
            v = self._values[col] = C.as_float_array(self.d[col])
        return v

    def repeats(self, col) -> np.ndarray:
        r = self._repeats.get(col)
        if r is None:
            r = self._repeats[col] = np.where(np.diff(self.values(col)) == 0)[0] + 1
        return r

    def series(self, col, removed: bool) -> LagSeries:
        key = (col, bool(removed) and len(self.repeats(col)) > 0)
        s = self._series.get(key)
        if s is None:
            x = self.values(col)
            if key[1]:
                x = x.copy()
                x[self.repeats(col)] = np.nan
            s = self._series[key] = LagSeries(x, self.nfft)
        return s


def _pair_lsr(w_col, s_col, d, N: int, max_lag: int,
              cols: _LsrColumns | None = None) -> float:
    """RFlux's per-pair LSR: R² between original and post-repeat-removal CCFs.

    The CCFs are ``_ccf_pearson``'s, from the slot's ``_LsrColumns``."""
    if cols is None:
        cols = _LsrColumns(d, lag_nfft(len(d), -int(max_lag), int(max_lag)))
    ind_w = cols.repeats(w_col)
    ind_s = cols.repeats(s_col)
    d0 = max(len(ind_w), len(ind_s))
    if d0 >= 0.9 * N:
        return -1.0
    if d0 == 0:
        return 1.0
    lo, hi = -int(max_lag), int(max_lag)
    cor_ori = pearson_from_sums(pair_sums(cols.series(w_col, False),
                                          cols.series(s_col, False), lo, hi))
    cor_sub = pearson_from_sums(pair_sums(cols.series(w_col, True),
                                          cols.series(s_col, True), lo, hi))
    return _r2_origin(cor_ori, cor_sub)


def _rolling_cov(arr2d: np.ndarray, width: float) -> np.ndarray:
    """Non-overlapping windowed covariance — matches R's
    `zoo::rollapply(x, FUN=cov, width=W, by=W)` **including fractional W**
    (mahrt() passes WL/6 = 999.1667 / 499.1667).

    zoo evaluates at ``seq(1, n - W + 1, by = W)``; with fractional W the
    k-th window starts at ``trunc(1 + k*W)`` (R's fractional indexing
    truncates) and spans ``trunc(W)`` samples.
    """
    n = arr2d.shape[0]
    width = float(width)
    if n < width:
        return np.full(0, np.nan, dtype=float)
    wlen = int(width)
    # R: length(seq(from, to, by)) = floor((to - from)/by + 1e-10) + 1
    n_win = int((n - width) / width + 1e-10) + 1
    out = np.full(n_win, np.nan, dtype=float)
    for j in range(n_win):
        s = int(1.0 + j * width) - 1  # 0-based truncated start
        e = s + wlen
        x = arr2d[s:e, 0]; y = arr2d[s:e, 1]
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) < 2:
            continue
        a = x[m] - x[m].mean()
        b = y[m] - y[m].mean()
        out[j] = float(np.dot(a, b) / (m.sum() - 1))
    return out


def _within_record_spread(seg: np.ndarray, cov_record: float) -> float:
    """Mahrt (1998) Eq. 8 for one record: the spread of its segment fluxes,
    ``sqrt(sum((seg - cov_record)^2) / (n - 1))`` with ``n`` its own number
    of segments; NaN for a record of fewer than two segments, which has no
    spread."""
    n = int(seg.size)
    if n < 2:
        return float("nan")
    return float(np.sqrt(np.nansum((seg - cov_record) ** 2) / (n - 1)))


def _m98_pair(x: np.ndarray, y: np.ndarray) -> float:
    """Mahrt (1998) non-stationarity ratio σ_B / (σ_W / sqrt(N_valid)).

    The segmentation is RFlux `mahrt()`'s (the implementation behind Vitale
    et al. 2020): WL = 5995 if rows > 20000 else 2995; six 5-min records
    (width = WL) of six 50-s segments each (width = WL/6); NA rows dropped
    from the pair first. Every record's within-record spread divides by its
    own number of segments less one, as Mahrt's Eq. 8 does; RFlux divides
    the sixth record's by the slot's number of segments (36), which shrinks
    that record's spread by sqrt(5/36) (fluxit-243, DESIGN.md D37).
    """
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 12:
        return float("nan")
    xa = x[mask]; ya = y[mask]
    arr = np.column_stack([xa, ya])
    n = arr.shape[0]
    WL = 5995 if n > 20000 else 2995
    if WL // 6 < 1 or n < WL:
        return float("nan")
    cov_full = float(np.cov(xa, ya, ddof=1)[0, 1])
    covs = _rolling_cov(arr, float(WL))
    covw = _rolling_cov(arr, WL / 6.0)  # fractional, as in R's mahrt()
    Nw = covw.size
    if covs.size < 2:
        return float("nan")
    sigma_b = float(np.sqrt(np.nansum((covs - cov_full) ** 2) / (covs.size - 1)))
    sigma_wi: list[float] = []
    for i in range(5):  # records 1-5: their six segments
        if Nw >= 6 * (i + 1) and covs.size >= i + 1:
            sigma_wi.append(_within_record_spread(covw[6 * i: 6 * (i + 1)], covs[i]))
        else:
            sigma_wi.append(float("nan"))
    if 30 < Nw <= 36 and covs.size >= 6:  # record 6: segments 31..Nw
        sigma_wi.append(_within_record_spread(covw[30:Nw], covs[5]))
    else:
        sigma_wi.append(float("nan"))
    sw = np.asarray(sigma_wi, dtype=float)
    valid = np.isfinite(sw)
    if int(valid.sum()) < 1:
        return float("nan")
    sigma_w = float(np.nanmean(sw))
    if sigma_w <= 0:
        return float("nan")
    return float(sigma_b / (sigma_w / np.sqrt(int(valid.sum()))))


def _cov_complete(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 2:
        return float("nan")
    a = x[m] - x[m].mean(); b = y[m] - y[m].mean()
    return float(np.dot(a, b) / (n - 1))


# ────────────────────────────── Source 1 ─────────────────────────────────

def fmr(cfg, md, d, res):
    """Fraction of missing records (%) per flux pair.

    fmr = (n_NA(W + scalar) + delta) / N * 100
    with N = max(HZ*60*30, n) and delta = N - n. Matches RFlux qcStat.
    Vitale et al. 2020 Table 1: NoEr ≤5, ModEr ≤15, SevEr >15.
    """
    if d.empty:
        return cfg, md, d, res
    _hz, N, delta = C.expected_n(d, md, cfg)
    pairs = C.flux_pairs(cfg, d, md)
    for flux, pair_list in pairs.items():
        mask = _flux_na_mask(d, pair_list, flux)
        if mask.sum() == len(d):
            val = 100.0
        else:
            val = (int(mask.sum()) + delta) / float(N) * 100.0
        res.raw[f"qc.fmr.{flux}"] = float(val)
    return cfg, md, d, res


def lgd(cfg, md, d, res):
    """Longest gap duration (s) per flux pair.

    lgd = max(delta, longest_NA_run) / HZ, with delta = N - n. Matches
    RFlux qcStat. Vitale et al. 2020 Table 1: NoEr ≤90, ModEr ≤180, SevEr >180.
    """
    if d.empty:
        return cfg, md, d, res
    hz, _N, delta = C.expected_n(d, md, cfg)
    pairs = C.flux_pairs(cfg, d, md)
    for flux, pair_list in pairs.items():
        mask = _flux_na_mask(d, pair_list, flux)
        if mask.sum() == len(d):
            # R writes 1800 because its slots are half-hours; the slot's
            # own length is what 'the whole slot is a gap' means.
            val = float(_N) / float(hz)
        else:
            val = max(delta, C.longest_na_run(mask)) / float(hz)
        res.raw[f"qc.lgd.{flux}"] = float(val)
    return cfg, md, d, res


# ────────────────────────────── Source 2 ─────────────────────────────────

def lsr(cfg, md, d, res):
    """Low Signal Resolution — R² of CCFs before vs after repeat removal.

    Per flux pair; for TAU, max(R²(W,U), R²(W,V)). Skipped (NaN) when
    FMR/LGD breach the skip thresholds. Vitale et al. 2020 Table 1:
    NoEr >0.995, ModEr ≥0.990, SevEr <0.990.
    """
    if d.empty:
        return cfg, md, d, res
    _hz, N, _ = C.expected_n(d, md, cfg)
    max_lag = int(cfg.get("raw.run_qc_tests.lsr.max_lag") or DEFAULT_LSR_MAX_LAG)
    fmr_skip = float(cfg.get("raw.run_qc_tests.lsr.fmr_skip") or DEFAULT_FMR_SKIP)
    lgd_skip = float(cfg.get("raw.run_qc_tests.lsr.lgd_skip") or DEFAULT_LGD_SKIP)
    pairs = C.flux_pairs(cfg, d, md)
    cols = _LsrColumns(d, lag_nfft(len(d), -max_lag, max_lag))
    for flux, pair_list in pairs.items():
        if _fmr_lgd_skip(res, flux, fmr_skip, lgd_skip):
            res.raw[f"qc.lsr.{flux}"] = float("nan")
            continue
        if flux == "TAU":
            vals = [_pair_lsr(w_col, s_col, d, N, max_lag, cols)
                    for w_col, s_col in pair_list]
            r2 = float(np.nanmax(vals)) if vals else float("nan")
        else:
            w_col, s_col = pair_list[0]
            r2 = _pair_lsr(w_col, s_col, d, N, max_lag, cols)
        res.raw[f"qc.lsr.{flux}"] = float(r2)
    return cfg, md, d, res


# ────────────────────────────── Source 5 ─────────────────────────────────

#: Vitale et al. (2020) Table 1: a Mahrt (1998) ratio above this is a moderate
#: error; above ``M98_SEVERE`` a severe one. Read by ``clean_fluxes`` and by the
#: spectral assessment's quality gate.
M98_MODERATE = 2.0
M98_SEVERE = 3.0


def m98(cfg, md, d, res):
    """Mahrt 1998 non-stationary ratio per flux pair.

    For TAU, max(M98(W,U), M98(W,V)). Skipped (NaN) when FMR/LGD breach.
    Vitale et al. 2020 Table 1: NoEr ≤2, ModEr ≤3, SevEr >3
    (``M98_MODERATE``, ``M98_SEVERE``).
    """
    if d.empty:
        return cfg, md, d, res
    fmr_skip = float(cfg.get("raw.run_qc_tests.m98.fmr_skip") or DEFAULT_FMR_SKIP)
    lgd_skip = float(cfg.get("raw.run_qc_tests.m98.lgd_skip") or DEFAULT_LGD_SKIP)
    pairs = C.flux_pairs(cfg, d, md)
    for flux, pair_list in pairs.items():
        if _fmr_lgd_skip(res, flux, fmr_skip, lgd_skip):
            res.raw[f"qc.m98.{flux}"] = float("nan")
            continue
        if flux == "TAU":
            vals = []
            for w_col, s_col in pair_list:
                w = C.as_float_array(d[w_col])
                s = C.as_float_array(d[s_col])
                vals.append(_m98_pair(w, s))
            # All-NaN pairs give NaN either way; checking first keeps numpy's
            # "All-NaN axis" RuntimeWarning out of the run log.
            stat = (float(np.nanmax(vals)) if (~np.isnan(vals)).any()
                    else float("nan"))
        else:
            w_col, s_col = pair_list[0]
            stat = _m98_pair(C.as_float_array(d[w_col]), C.as_float_array(d[s_col]))
        res.raw[f"qc.m98.{flux}"] = stat
    return cfg, md, d, res


# ────────────────────────────── qcStat extras ────────────────────────────

def n0(cfg, md, d, res):
    """Frozen-signal count (R: D0). Per flux pair, max over members of the
    count of indices where `diff(x) == 0`. Skipped on FMR/LGD breach.
    """
    if d.empty:
        return cfg, md, d, res
    fmr_skip = float(cfg.get("raw.run_qc_tests.n0.fmr_skip") or DEFAULT_FMR_SKIP)
    lgd_skip = float(cfg.get("raw.run_qc_tests.n0.lgd_skip") or DEFAULT_LGD_SKIP)
    pairs = C.flux_pairs(cfg, d, md)
    for flux, pair_list in pairs.items():
        if _fmr_lgd_skip(res, flux, fmr_skip, lgd_skip):
            res.raw[f"qc.n0.{flux}"] = float("nan")
            continue
        cols = sorted({c for pair in pair_list for c in pair})
        counts = []
        for c in cols:
            arr = C.as_float_array(d[c])
            counts.append(0 if arr.size < 2 else int(np.sum(np.diff(arr) == 0)))
        res.raw[f"qc.n0.{flux}"] = float(max(counts) if counts else 0)
    return cfg, md, d, res


def cov_ws(cfg, md, d, res):
    """COV(W, scalar) per flux pair (R: `cov(use="complete.obs")`).

    FluxIT reports in SI units (m/s)·(mol/mol); R reports in raw input
    units (m/s)·(µmol/mol). Same physical quantity, different reporting
    unit — the comparison harness applies the unit factor.

    qcStat does not emit COV for TAU.
    """
    if d.empty:
        return cfg, md, d, res
    fmr_skip = float(cfg.get("raw.run_qc_tests.cov_ws.fmr_skip") or DEFAULT_FMR_SKIP)
    lgd_skip = float(cfg.get("raw.run_qc_tests.cov_ws.lgd_skip") or DEFAULT_LGD_SKIP)
    pairs = C.flux_pairs(cfg, d, md)
    for flux, pair_list in pairs.items():
        if flux == "TAU":
            continue
        if _fmr_lgd_skip(res, flux, fmr_skip, lgd_skip):
            res.raw[f"qc.cov_ws.{flux}"] = float("nan")
            continue
        w_col, s_col = pair_list[0]
        res.raw[f"qc.cov_ws.{flux}"] = _cov_complete(
            C.as_float_array(d[w_col]), C.as_float_array(d[s_col])
        )
    return cfg, md, d, res

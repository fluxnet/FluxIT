"""Per-variable QC tests — Vitale et al. 2020 Source 3 + qcStat IPT extras.

Mirrors RFlux's `inst_prob_test()` in
RFlux's `R/inst_prob_test.R`. Each function below
is independently registered (toggleable from `cfg`) and follows the
standard pipeline signature `(cfg, md, d, res) -> (cfg, md, d, res)`.

Tests grouped here all iterate over the IPT variable list
(`U, V, W, T_SONIC` plus one column per gas species) and emit
``res.raw["qc.<test>.<col>"]``:

    Source 3 — Aberrant structural changes
        hf      HF5 / HF10  (counts of |fluct|  > 5σ_f / 10σ_f)
        hd      HD5 / HD10  (counts of |Δ|      > 5σ_d / 10σ_d)
        kid     KID         (kurtosis of diff(x_repeats_removed))

    qcStat per-variable extras (informational; no thresholds in Vitale et al. 2020)
        skew    Vickers & Mahrt 1997 skewness on the (detrended) series
        kurt    Vickers & Mahrt 1997 kurtosis (= 3 + excess kurt)
        kid0    kurtosis of *raw* diffs (no repeat removal)
        al1     lag-1 autocorrelation, R's `acf(...)$acf[2]` semantics
        ddi     Discretization Density Index — max bin count of FD histogram
        dip     Hartigan dip-test p-value

For each test, σ_f and σ_d use the Qn estimator with an SI-scale floor
(``qn_floor_for(col)``); repeat detection uses an SI-scale tolerance
(``repeat_tol_for(col)``). See ``_common.py`` for the unit mapping.
"""
from __future__ import annotations

import numpy as np
from diptest import diptest
from scipy import stats

from fluxit.config import flag_on

#: ``raw.run_qc_tests.ipt.detrend`` unset: the per-variable tests read the
#: series as they are.
DEFAULT_IPT_DETREND = False

from . import _common as C


# ────────────────────────────── Source 3 ─────────────────────────────────

def hf(cfg, md, d, res):
    """HF5 / HF10 — counts of |fluct| beyond 5 σ_f / 10 σ_f.

    Vitale et al. 2020 Table 1 thresholds (counts / N expressed as %):
        HF5  NoEr ≤2 %   ModEr ≤4 %   SevEr >4 %
        HF10 NoEr ≤0.5 % ModEr ≤1 %   SevEr >1 %
    """
    if d.empty:
        return cfg, md, d, res
    detrend = flag_on(cfg.get("raw.run_qc_tests.ipt.detrend"), DEFAULT_IPT_DETREND)
    method = C.scale_method(cfg)
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        floor = C.qn_floor_for(col)
        if floor is None:
            C.warn_unscaled_once(col, "HF5/HF10")
            res.raw[f"qc.hf5.{col}"] = float("nan")
            res.raw[f"qc.hf10.{col}"] = float("nan")
            continue
        flucts = C.detrend_or_centre(x, do_detrend=detrend)
        sigma_f = C.scale_clamped(flucts, floor=floor, method=method)
        if not np.isfinite(sigma_f) or sigma_f <= 0:
            res.raw[f"qc.hf5.{col}"] = float("nan")
            res.raw[f"qc.hf10.{col}"] = float("nan")
            continue
        absf = np.abs(flucts)
        finite = np.isfinite(flucts)
        res.raw[f"qc.hf5.{col}"]  = float(int(np.sum((absf > 5.0  * sigma_f) & finite)))
        res.raw[f"qc.hf10.{col}"] = float(int(np.sum((absf > 10.0 * sigma_f) & finite)))
    return cfg, md, d, res


def hd(cfg, md, d, res):
    """HD5 / HD10 — counts of |Δx| beyond 5 σ_d / 10 σ_d.

    σ_d is Qn(diff(x_r)) with x_r = replace_repeats(x). R requires more
    than 1000 finite differenced points; otherwise NaN is emitted.
    """
    if d.empty:
        return cfg, md, d, res
    method = C.scale_method(cfg)
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        if x.size < 2:
            res.raw[f"qc.hd5.{col}"] = float("nan")
            res.raw[f"qc.hd10.{col}"] = float("nan")
            continue
        tol = C.repeat_tol_for(col)
        floor = C.qn_floor_for(col)
        if tol is None or floor is None:
            C.warn_unscaled_once(col, "HD5/HD10")
            res.raw[f"qc.hd5.{col}"] = float("nan")
            res.raw[f"qc.hd10.{col}"] = float("nan")
            continue
        d0 = np.diff(x)
        x_r = C.replace_repeats(x, tol=tol)
        d1 = np.diff(x_r)
        d1_finite = d1[np.isfinite(d1)]
        if d1_finite.size <= 1000:
            res.raw[f"qc.hd5.{col}"] = float("nan")
            res.raw[f"qc.hd10.{col}"] = float("nan")
            continue
        sigma_d = C.scale_clamped(d1_finite, floor=floor, method=method)
        if not np.isfinite(sigma_d) or sigma_d <= 0:
            res.raw[f"qc.hd5.{col}"] = float("nan")
            res.raw[f"qc.hd10.{col}"] = float("nan")
            continue
        absd = np.abs(d0)
        finite = np.isfinite(d0)
        # R uses the *raw* diffs d0 for the count, not d1.
        res.raw[f"qc.hd5.{col}"]  = float(int(np.sum((absd > 5.0  * sigma_d) & finite)))
        res.raw[f"qc.hd10.{col}"] = float(int(np.sum((absd > 10.0 * sigma_d) & finite)))
    return cfg, md, d, res


def kid(cfg, md, d, res):
    """KID — kurtosis of `diff(x_r)` after dropping NAs.

    `x_r = replace_repeats(x)` flags exact-zero (or near-zero) diffs as NA
    so the kurtosis isn't dominated by the zero-diff spike. Vitale et al. 2020
    Table 1: SevEr >50, ModEr >30, NoEr ≤30.
    """
    if d.empty:
        return cfg, md, d, res
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        if x.size < 4:
            res.raw[f"qc.kid.{col}"] = float("nan")
            continue
        tol = C.repeat_tol_for(col)
        if tol is None:
            C.warn_unscaled_once(col, "KID")
            res.raw[f"qc.kid.{col}"] = float("nan")
            continue
        x_r = C.replace_repeats(x, tol=tol)
        x_r = x_r[np.isfinite(x_r)]
        if x_r.size < 4:
            res.raw[f"qc.kid.{col}"] = float("nan")
            continue
        diffs = np.diff(x_r)
        if diffs.size < 4:
            res.raw[f"qc.kid.{col}"] = float("nan")
            continue
        # scipy fisher=False → regular kurtosis (R's 3 + excess).
        res.raw[f"qc.kid.{col}"] = float(
            stats.kurtosis(diffs, fisher=False, bias=True, nan_policy="omit")
        )
    return cfg, md, d, res


# ────────────────────────────── qcStat IPT extras ────────────────────────

def skew(cfg, md, d, res):
    """Vickers & Mahrt 1997 skewness on detrended series.

    R: `S_VM97 <- skewness(detrend(na.omit(x)), na.rm=TRUE)`
    (timeDate default = method="moment", == scipy bias=True). RFlux
    detrends here even when `inst_prob_test(detrend=FALSE)`.
    """
    if d.empty:
        return cfg, md, d, res
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        x = x[np.isfinite(x)]
        if x.size < 3:
            res.raw[f"qc.skew.{col}"] = float("nan")
            continue
        y = C.detrend_or_centre(x, do_detrend=True)
        res.raw[f"qc.skew.{col}"] = float(stats.skew(y, bias=True, nan_policy="omit"))
    return cfg, md, d, res


def kurt(cfg, md, d, res):
    """Vickers & Mahrt 1997 kurtosis (regular, not excess).

    R: `K_VM97 <- 3 + kurtosis(detrend(na.omit(x)), na.rm=TRUE)` where
    timeDate default returns excess; +3 yields regular. Equivalent to
    scipy `kurtosis(fisher=False, bias=True)`.
    """
    if d.empty:
        return cfg, md, d, res
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        x = x[np.isfinite(x)]
        if x.size < 4:
            res.raw[f"qc.kurt.{col}"] = float("nan")
            continue
        y = C.detrend_or_centre(x, do_detrend=True)
        res.raw[f"qc.kurt.{col}"] = float(
            stats.kurtosis(y, fisher=False, bias=True, nan_policy="omit")
        )
    return cfg, md, d, res


def kid0(cfg, md, d, res):
    """Kurtosis of *raw* diffs (no repeat removal).

    R: `KID0 <- 3 + kurtosis(diff(x), na.rm=TRUE)`. Contrast with `kid()`,
    which drops zero-diff repeats first.
    """
    if d.empty:
        return cfg, md, d, res
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        if x.size < 4:
            res.raw[f"qc.kid0.{col}"] = float("nan")
            continue
        d0 = np.diff(x)
        if np.isfinite(d0).sum() < 4:
            res.raw[f"qc.kid0.{col}"] = float("nan")
            continue
        res.raw[f"qc.kid0.{col}"] = float(
            stats.kurtosis(d0, fisher=False, bias=True, nan_policy="omit")
        )
    return cfg, md, d, res


def al1(cfg, md, d, res):
    """Lag-1 autocorrelation.

    R: `AL1 <- acf(x, na.action=na.pass, plot=FALSE)$acf[2]`.
    Replicates R's pairwise-complete numerator with N-style (not N-1)
    denominator over all finite deviations.
    """
    if d.empty:
        return cfg, md, d, res
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        finite = x[np.isfinite(x)]
        if finite.size < 3 or finite.min() == finite.max():
            res.raw[f"qc.al1.{col}"] = float("nan")
            continue
        mu = float(np.nanmean(x))
        dev = x - mu
        a, b = dev[:-1], dev[1:]
        m = np.isfinite(a) & np.isfinite(b)
        num = float(np.nansum(a[m] * b[m]))
        denom = float(np.nansum(dev[np.isfinite(dev)] ** 2))
        if denom <= 0:
            res.raw[f"qc.al1.{col}"] = float("nan")
            continue
        res.raw[f"qc.al1.{col}"] = float(num / denom)
    return cfg, md, d, res


def _r_pretty(lo: float, hi: float, n: int, min_n: int = 1,
              shrink_sml: float = 0.75, high_u_bias: float = 1.5) -> np.ndarray:
    """Faithful port of R's ``R_pretty`` (pretty.c) as called by
    ``hist(x, breaks="FD")`` → ``pretty(range(x), n=nclass, min.n=1)``.

    Unit candidates are 1, 2, 5, 10 × 10^k chosen with R's high-unit /
    unit-5 biases; edges snap outward to unit multiples with R's
    rounding epsilon. Fuzz-validated against R on 400 random ranges
    (exact step / first-edge / length agreement).
    """
    dbl_eps = np.finfo(float).eps
    dbl_min = np.finfo(float).tiny
    h = high_u_bias
    h5 = 0.5 + 1.5 * high_u_bias  # R's u5.bias default
    dx = hi - lo
    if dx == 0 and hi == 0:
        cell = 1.0
        i_small = True
    else:
        cell = max(abs(lo), abs(hi))
        u = 1 + (1.0 / (1 + h) if h5 >= 1.5 * h + 0.5 else 1.5 / (1 + h5))
        u *= max(1, n) * dbl_eps
        i_small = dx < cell * u * 3
    if i_small:
        if cell > 10:
            cell = 9.99 * cell / 10.0
        cell *= shrink_sml
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx
        if n > 1:
            cell /= n
    if cell < 20 * dbl_min:
        cell = 20 * dbl_min

    base = 10.0 ** np.floor(np.log10(cell))
    if base < dbl_min * 10:
        base = dbl_min * 10
    unit = base
    if (2 * base) - cell < h * (cell - unit):
        unit = 2.0 * base
        if (5 * base) - cell < h5 * (cell - unit):
            unit = 5.0 * base
            if (10 * base) - cell < h * (cell - unit):
                unit = 10.0 * base

    ns = np.floor(lo / unit + 1e-10)
    nu = np.ceil(hi / unit - 1e-10)
    while ns * unit > lo + 1e-10 * unit:
        ns -= 1
    while nu * unit < hi - 1e-10 * unit:
        nu += 1
    k = int(0.5 + nu - ns)
    if k < min_n:
        k = min_n - k
        if ns >= 0:
            nu += k // 2
            ns -= k // 2 + k % 2
        else:
            ns -= k // 2
            nu += k // 2 + k % 2
    return ns * unit + np.arange(int(nu - ns) + 1) * unit


def ddi(cfg, md, d, res):
    """Discretization / Density Index — max bin count of FD-binned histogram.

    R: `DDI <- max(hist(x, breaks="FD", plot=FALSE)$counts)`. R passes
    the FD bin width through `pretty()` to round edges to "nice" numbers
    and uses right-closed bins; both behaviours are reproduced here so
    the count matches R exactly on most ranges.
    """
    if d.empty:
        return cfg, md, d, res
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        finite = x[np.isfinite(x)]
        nl = 36000 if x.size > 20000 else 18000
        if finite.size < 2 or finite.min() == finite.max():
            res.raw[f"qc.ddi.{col}"] = float(nl)
            continue
        q25, q75 = np.percentile(finite, [25.0, 75.0])
        iqr = q75 - q25
        if iqr <= 0:
            res.raw[f"qc.ddi.{col}"] = float(nl)
            continue
        fd_width = 2.0 * iqr / finite.size ** (1.0 / 3.0)
        if fd_width <= 0:
            res.raw[f"qc.ddi.{col}"] = float(nl)
            continue
        n_bins_raw = int(np.ceil((finite.max() - finite.min()) / fd_width))
        edges = _r_pretty(finite.min(), finite.max(), n_bins_raw)
        # R's hist.default counts against *fuzzed* right-closed breaks
        # (C_BinCount with right=TRUE, include.lowest=TRUE):
        #   diddle = 1e-7 * median(diff(breaks))      (nB > 5)
        #   fuzzybreaks = breaks + c(-diddle, +diddle, +diddle, ...)
        # For instrument-discretized data many samples sit exactly on bin
        # edges, so the fuzz materially changes the max bin count — it must
        # be reproduced, not approximated.
        nB = edges.size
        h = np.diff(edges)
        if nB > 5:
            diddle = 1e-7 * float(np.median(h))
        elif nB <= 3:
            diddle = 1e-7 * float(finite.max() - finite.min())
        else:
            pos = h[h > 0]
            diddle = 1e-7 * float(pos.min()) if pos.size else 0.0
        fz = edges.astype(float).copy()
        fz[0] -= diddle
        fz[1:] += diddle
        # right-closed bins (fz[i-1], fz[i]]: searchsorted side="left" puts
        # x == fz[i] into bin i.
        idx = np.searchsorted(fz, finite, side="left")
        valid = (idx >= 1) & (idx <= nB - 1)
        counts = np.bincount(idx[valid], minlength=nB)[1:nB]
        res.raw[f"qc.ddi.{col}"] = float(int(counts.max()) if counts.size else 0)
    return cfg, md, d, res


def dip(cfg, md, d, res):
    """Hartigan dip-test p-value applied to the (detrended) series.

    R: `DIP <- dip.test(flucts)$p.val`. Uses the `diptest` Python
    package (C-implemented Hartigan statistic).
    """
    if d.empty:
        return cfg, md, d, res
    detrend = flag_on(cfg.get("raw.run_qc_tests.ipt.detrend"), DEFAULT_IPT_DETREND)
    for col in C.iter_ipt_columns(cfg, d, md):
        x = C.as_float_array(d[col])
        flucts = C.detrend_or_centre(x, do_detrend=detrend)
        flucts = flucts[np.isfinite(flucts)]
        if flucts.size < 4 or flucts.min() == flucts.max():
            res.raw[f"qc.dip.{col}"] = float("nan")
            continue
        try:
            _stat, pval = diptest(flucts)
        except Exception:
            res.raw[f"qc.dip.{col}"] = float("nan")
            continue
        res.raw[f"qc.dip.{col}"] = float(pval)
    return cfg, md, d, res

"""Foken & Wichura 1996 stationarity test (and SSITC bucketing).

Direct port of EddyPro's ``StationarityTest`` from
``src_rp/stationarity_test.f90``: split the slot into ``ndiv = 6``
non-overlapping subperiods, compute the covariance for each subperiod,
average them, and report the absolute percent deviation from the
covariance computed over the full slot.

Result is written to ``res.raw["qc.foken.<flux>"]`` as an integer
percentage. The companion ``ssitc`` mapper combines the Foken stat with
ITC into the Mauder-Foken 2004 0/1/2 quality flag emitted as
``*_SSITC_TEST`` in the FLUXNET output.

Note: FluxIT also runs the Mahrt 1998 stationarity test (``qc.m98.*``) — a
**different** statistic. Both metrics have value and are kept side by
side; only Foken's matches EP's SSITC bucketing.
"""
from __future__ import annotations

import logging

import numpy as np

from . import _common as C

logger = logging.getLogger("fluxit")


_NDIV = 6


def _cov_complete(x: np.ndarray, y: np.ndarray) -> float:
    """Same NaN-aware covariance as EP's ``CovarianceMatrixNoError``."""
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 2:
        return float("nan")
    a = x[m] - x[m].mean()
    b = y[m] - y[m].mean()
    return float(np.dot(a, b) / (n - 1))


def _foken_pct(x: np.ndarray, y: np.ndarray) -> float:
    """Absolute percent deviation between full-slot and 6-block-averaged cov."""
    n = len(x)
    if n < _NDIV * 2:
        return float("nan")
    glb = _cov_complete(x, y)
    if not np.isfinite(glb) or glb == 0.0:
        return float("nan")
    sub = n // _NDIV
    if sub < 2:
        return float("nan")
    avg = 0.0
    for k in range(_NDIV):
        s = k * sub
        e = s + sub
        c = _cov_complete(x[s:e], y[s:e])
        if not np.isfinite(c):
            return float("nan")
        avg += c
    avg /= _NDIV
    return float(abs((glb - avg) * 100.0 / glb))


def _foken_ustar_pct(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
    """Foken percent deviation on u* (matches EP's ``IntDiffUstar``).

    EddyPro (``stationarity_test.f90``) averages the sub-period covariances
    first and takes u* of the averages,
    ``SubUstar = (mean_k(c_uw_k)^2 + mean_k(c_vw_k)^2)^0.25``; it does not
    average the sub-period u* values. Until 2026-09-13 this averaged
    ``c_uw^2 + c_vw^2`` instead, which agrees only while every sub-period
    covariance has the same sign and diverges by tens of percent otherwise.
    """
    n = len(u)
    if n < _NDIV * 2:
        return float("nan")
    cov_uw = _cov_complete(u, w)
    cov_vw = _cov_complete(v, w)
    if not (np.isfinite(cov_uw) and np.isfinite(cov_vw)):
        return float("nan")
    glb_ustar = (cov_uw**2 + cov_vw**2) ** 0.25
    if glb_ustar == 0.0:
        return float("nan")
    sub = n // _NDIV
    avg_uw = 0.0
    avg_vw = 0.0
    for k in range(_NDIV):
        s = k * sub
        e = s + sub
        c_uw = _cov_complete(u[s:e], w[s:e])
        c_vw = _cov_complete(v[s:e], w[s:e])
        if not (np.isfinite(c_uw) and np.isfinite(c_vw)):
            return float("nan")
        avg_uw += c_uw
        avg_vw += c_vw
    avg_uw /= _NDIV
    avg_vw /= _NDIV
    sub_ustar = (avg_uw**2 + avg_vw**2) ** 0.25
    return float(abs((glb_ustar - sub_ustar) * 100.0 / glb_ustar))


def run(cfg, md, d, res):
    """Foken-Wichura 1996 stationarity per flux pair.

    Per-pair behaviour matches EP exactly; the output statistic is the
    integer percent deviation. SSITC bucketing happens separately at
    output-writer time so users can change the threshold scheme without
    re-running the pipeline.
    """
    if d.empty:
        return cfg, md, d, res

    pairs = C.flux_pairs(cfg, d, md)
    for flux, pair_list in pairs.items():
        if flux == "TAU":
            # u* stationarity needs U, V, W jointly.
            u_col = C.resolve_sonic_col(d, "U")
            v_col = C.resolve_sonic_col(d, "V")
            w_col = C.resolve_sonic_col(d, "W")
            if not (u_col and v_col and w_col):
                res.raw[f"qc.foken.{flux}"] = float("nan")
                continue
            res.raw[f"qc.foken.{flux}"] = _foken_ustar_pct(
                C.as_float_array(d[u_col]),
                C.as_float_array(d[v_col]),
                C.as_float_array(d[w_col]),
            )
            continue
        w_col, s_col = pair_list[0]
        res.raw[f"qc.foken.{flux}"] = _foken_pct(
            C.as_float_array(d[w_col]),
            C.as_float_array(d[s_col]),
        )
    return cfg, md, d, res


# ─────────────────── SSITC bucketing (Mauder-Foken 2004) ────────────────────

def _partial_flag(pct: float | int | None) -> int | None:
    """EP's ``PartialFlagLF``: integer percent → 1..9 partial flag."""
    if pct is None or not np.isfinite(pct):
        return None
    p = int(pct)
    if p <= 15:
        return 1
    if p <= 30:
        return 2
    if p <= 50:
        return 3
    if p <= 75:
        return 4
    if p <= 100:
        return 5
    if p <= 250:
        return 6
    if p <= 500:
        return 7
    if p <= 1000:
        return 8
    return 9


def _gtk2(stat: int | None, itc: int | None) -> int:
    """EP's ``GTK2Flag`` — Mauder-Foken 2004 final 0/1/2 flag."""
    if stat is None or itc is None:
        return 2
    if 1 <= stat <= 2 and 1 <= itc <= 2:
        return 0
    if 1 <= stat <= 5 and 1 <= itc <= 5:
        return 1
    return 2


def ssitc_flag(foken_pct: float | None, itc_pct: float | None) -> int:
    """Combine Foken stationarity and ITC percentages into the SSITC flag.

    Bucketing rule from ``qc_flags_subs.f90`` (PartialFlagLF + GTK2Flag).
    Returns 0 (good), 1 (intermediate), or 2 (poor).
    """
    return _gtk2(_partial_flag(foken_pct), _partial_flag(itc_pct))

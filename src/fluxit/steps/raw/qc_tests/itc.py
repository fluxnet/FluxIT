"""Source 4 / Vitale et al. 2020 — Integral Turbulence Characteristics (ITC).

Foken & Wichura 1996 form, parameterised on (z-d)/L. RFlux's qcStat does not
include ITC, so this implementation follows the existing fluxit logic. The
test belongs in the Vitale et al. 2020 battery (paper Section 2.2.2 + Table 1).

Threshold rule (Vitale et al. 2020 Table 1, after Mauder & Foken 2004):
    NoEr   ITC <= 30
    ModEr  30 < ITC <= 100
    SevEr  ITC > 100
The two numbers are ``ITC_MODERATE_PCT`` and ``ITC_SEVERE_PCT`` below, read by
``clean_fluxes`` and by the spectral assessment's quality gate.
"""
from __future__ import annotations

import logging

import numpy as np

from . import _common as C

logger = logging.getLogger("fluxit")

#: Vitale et al. (2020) Table 1: an ITC deviation above this, in percent, is a
#: moderate error; above ``ITC_SEVERE_PCT`` a severe one. Read on w (sigma_w/u*).
ITC_MODERATE_PCT = 30.0
ITC_SEVERE_PCT = 100.0


def _nan_cov(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 2:
        return float("nan")
    xm = x[mask] - x[mask].mean()
    ym = y[mask] - y[mask].mean()
    return float(np.dot(xm, ym) / (n - 1))


def _itc(w, u, t, zoL, u_star, lat) -> tuple[float, float, float]:
    omega = 2 * np.pi / (24 * 60 * 60)
    fcor = abs(2 * omega * np.sin(lat * np.pi / 180))
    zplus = 1.0
    if zoL < -0.2:
        sw_m = 1.3 * (1 - 2 * zoL) ** (1 / 3)
        su_m = 4.15 * abs(zoL) ** (1 / 8)
    else:
        sw_m = 0.21 * np.log(fcor * zplus / u_star) + 3.1
        su_m = 0.44 * np.log(fcor * zplus / u_star) + 6.3

    if zoL < -1:
        st_m = abs(zoL) ** (-1 / 3)
    elif -1 <= zoL < -0.0625:
        st_m = abs(zoL) ** (-1 / 4)
    elif -0.0625 <= zoL < 0.02:
        st_m = 0.5 * (abs(zoL) ** (-0.5))
    else:
        st_m = 1.4 * abs(zoL) ** (-1 / 4)

    t_star = -np.nanmean((w - np.nanmean(w)) * (t - np.nanmean(t))) / u_star
    sw_o = np.nanstd(w, ddof=1) / u_star
    su_o = np.nanstd(u, ddof=1) / u_star
    # EddyPro takes the magnitude (developed_turbulence_test.f90: dabs); the
    # sign of t_star flips under unstable stratification and without abs the
    # deviation read |(m + |o|)/m| instead of |(m - |o|)/m| — hundreds of percent.
    st_o = abs(np.nanstd(t, ddof=1) / t_star)

    itc_w = abs((sw_m - sw_o) / sw_m) * 100.0
    itc_u = abs((su_m - su_o) / su_m) * 100.0
    itc_t = abs((st_m - st_o) / st_m) * 100.0
    return float(itc_w), float(itc_u), float(itc_t)


def run(cfg, md, d, res):
    """ITC QC test (Foken-Wichura 1996).

    Inputs:
        - ``lat``: from ``md["_slot_ctx"].latitude`` (required metadata field
          ``[Site].latitude``).
        - ``z``: per-anemometer height from ``md["_slot_ctx"].z[sa_id]``
          (per-instrument ``height``, fallback ``[Site].measurement_height``).
        - ``u*``: computed inline from ``cov(w, u)`` and ``cov(w, v)`` of
          the current slot.
        - ``(z-d)/L``: computed inline from ``u*``, ``T_sonic`` mean, and
          ``cov(w, T_sonic)`` (kappa=0.4, g=9.81).

    The test runs in the ``post_timelag`` phase, so the wind is already
    rotated to streamwise and time-lag aligned (matches EP's
    DevelopedTurbulenceTest position).
    """
    if d.empty:
        return cfg, md, d, res

    u_col = C.resolve_sonic_col(d, "U")
    v_col = C.resolve_sonic_col(d, "V")
    w_col = C.resolve_sonic_col(d, "W")
    t_col = C.resolve_sonic_col(d, "T_SONIC")
    if not (u_col and v_col and w_col and t_col):
        logger.warning("ITC QC test skipped: U/V/W/T_SONIC not found.")
        return cfg, md, d, res

    slot_ctx = md.get("_slot_ctx")
    if slot_ctx is None:
        logger.warning("ITC QC test skipped: no _slot_ctx in metadata.")
        return cfg, md, d, res

    lat = slot_ctx.latitude
    if lat is None or not np.isfinite(lat):
        logger.warning("ITC QC test skipped: [Site].latitude is required but missing.")
        return cfg, md, d, res

    sa_id = d.attrs.get("sa_handle", "")
    z_val = slot_ctx.z.get(sa_id)
    if z_val is None or not np.isfinite(z_val):
        logger.warning("ITC QC test skipped: measurement height for sonic '%s' "
                       "not found in metadata (set instrument.<id>.height or "
                       "[Site].measurement_height).", sa_id)
        return cfg, md, d, res
    z = float(z_val)
    # The Foken & Wichura models are functions of (z - d)/L, as in EddyPro's
    # DevelopedTurbulenceTest (Stats%zL); the displacement height is the
    # slot's resolved one (0 when neither displacement_height nor
    # canopy_height is in the metadata).
    d_disp = getattr(slot_ctx, "d", 0.0)
    try:
        d_disp = float(d_disp) if d_disp is not None and np.isfinite(float(d_disp)) else 0.0
    except (TypeError, ValueError):
        d_disp = 0.0
    z_eff = z - d_disp
    if not z_eff > 0:
        logger.warning("ITC QC test skipped: z - d = %s m is not positive "
                       "(z=%s, d=%s).", z_eff, z, d_disp)
        return cfg, md, d, res

    u = C.as_float_array(d[u_col])
    v = C.as_float_array(d[v_col])
    w = C.as_float_array(d[w_col])
    t = C.as_float_array(d[t_col])

    cov_wu = _nan_cov(w, u)
    cov_wv = _nan_cov(w, v)
    cu = cov_wu if np.isfinite(cov_wu) else 0.0
    cv = cov_wv if np.isfinite(cov_wv) else 0.0
    u_star = float((cu * cu + cv * cv) ** 0.25) if (cu != 0.0 or cv != 0.0) else float("nan")
    if not np.isfinite(u_star) or u_star <= 0:
        logger.warning("ITC QC test skipped: cannot compute u* "
                       "(cov(w,u)=%s, cov(w,v)=%s).", cov_wu, cov_wv)
        return cfg, md, d, res

    t_mean = float(np.nanmean(t))
    wT = float(np.nanmean((w - np.nanmean(w)) * (t - np.nanmean(t))))
    if not (np.isfinite(t_mean) and np.isfinite(wT) and wT != 0):
        logger.warning("ITC QC test skipped: cannot compute z/L "
                       "(T_mean=%s, w'T'=%s).", t_mean, wT)
        return cfg, md, d, res
    L = -(u_star ** 3 * t_mean) / (0.4 * 9.81 * wT)
    if L == 0 or not np.isfinite(L):
        logger.warning("ITC QC test skipped: Obukhov length L is zero or non-finite.")
        return cfg, md, d, res
    zoL = z_eff / L

    itc_w, itc_u, itc_t = _itc(w, u, t, zoL, u_star, float(lat))
    res.raw["qc.itc.w"] = itc_w
    res.raw["qc.itc.u"] = itc_u
    res.raw["qc.itc.t"] = itc_t

    return cfg, md, d, res

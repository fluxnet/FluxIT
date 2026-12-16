"""Compute mean wind direction from raw wind components."""
from __future__ import annotations

import logging
from typing import Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger("fluxit")


def wrap360(deg: float) -> float:
    """Normalize an angle to [0, 360).

    ``x % 360.0`` is not enough: for a small negative x the true result is
    just under 360, which rounds *to* 360.0 in float64 -- so a direction of
    -1e-14 degrees comes back as 360.0, outside the range every consumer
    assumes and off the end of any sector binning.
    """
    out = float(deg) % 360.0
    return 0.0 if out >= 360.0 else out


def _angular_mean_wd(u: np.ndarray, v: np.ndarray) -> tuple[float | None, float | None]:
    """Angular average + Yamartino stdev of per-sample wind directions.

    WD per sample = 180 - atan2(v, u), in degrees, meteorological convention.
    Mean: arctan2 of sample-mean sin/cos components.
    Stdev: Yamartino 1984 approximation
        ε = sqrt(1 - (cos_mean² + sin_mean²))
        σ_WD = asin(ε) · (1 + (2/√3 − 1)·ε³)   [in degrees]
    matches EP's ``AngularStDevApproxNoError`` (stats_operator_no_error.f90).
    """
    valid = np.isfinite(u) & np.isfinite(v)
    if not valid.any():
        return None, None
    wd_rad = np.pi - np.arctan2(v[valid], u[valid])
    sin_mean = float(np.mean(np.sin(wd_rad)))
    cos_mean = float(np.mean(np.cos(wd_rad)))
    wd_deg = wrap360(np.degrees(np.arctan2(sin_mean, cos_mean)))
    eps_sq = 1.0 - (cos_mean**2 + sin_mean**2)
    if eps_sq <= 0.0:
        sigma_deg = 0.0
    else:
        eps = float(np.sqrt(eps_sq))
        # asin clamped to its valid domain for numerical safety.
        sigma_rad = np.arcsin(min(1.0, eps)) * (1.0 + (2.0 / np.sqrt(3.0) - 1.0) * eps**3)
        sigma_deg = float(np.degrees(sigma_rad))
    return wd_deg, sigma_deg


def _as_float(v, default: float = 0.0) -> float:
    """Unwrap a possibly Pint-wrapped scalar from ``res.raw``.

    ``wrap_res_quantities`` turns plain numbers in ``res.raw`` into dimensionless
    Pint quantities, so anything read back from there has to be unwrapped before
    arithmetic.
    """
    if v is None:
        return default
    v = getattr(v, "magnitude", v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def resolve_north_offset(md: Dict[str, Any], d: pd.DataFrame, res) -> float:
    """The anemometer's north offset actually in force, in degrees.

    ``adjust_anemometer_coordinates`` may add a model-specific correction
    (``north_offset_adj``, from the instrument database) to the metadata's
    ``north_offset`` and publishes the sum as ``res.raw["north_offset_effective"]``.
    Reading the metadata key directly would silently drop that correction, so
    the effective value wins whenever it is available.
    """
    raw = getattr(res, "raw", None)
    if raw is None and isinstance(res, dict):
        raw = res
    effective = (raw or {}).get("north_offset_effective")
    if effective is not None:
        return _as_float(effective)

    sa_id = d.attrs.get("sa_handle")
    inst_key = f"instrument.{sa_id}" if sa_id else None
    inst_block = md.get(inst_key, {}) if inst_key else {}
    return _as_float(inst_block.get("north_offset"))


def site_magnetic_offset(md: Dict[str, Any]) -> float:
    """``[Site] magnetic_offset`` in degrees, east of true north positive.

    The local magnetic declination. Every angle a user enters -- the
    anemometer's north offset, the wind-direction filter's ranges,
    ``clean_fluxes``' invalid sectors, an analyser's northward and eastward
    separation -- is relative to local magnetic north, and FluxIT compares
    them in that frame. The declination is added once, to the reported wind
    direction (``WD``), which is what geo-locates a slot (a footprint, a
    map); nothing else adds it (DESIGN.md, *Angles are magnetic*). A site
    whose angles were all taken against geographic north declares 0, and
    the two frames coincide. It is EddyPro's ``mag_dec``, which
    ``ep2fluxit`` copies into this key.
    """
    site = md.get("Site") if isinstance(md, dict) else None
    if not isinstance(site, dict):
        return 0.0
    return _as_float(site.get("magnetic_offset"), 0.0)


def resolve_wd_offset(md: Dict[str, Any], d: pd.DataFrame, res) -> float:
    """The full rotation from the sonic's own frame to geographic north.

    The anemometer's effective north offset plus the site's magnetic
    declination: what turns a sonic-frame direction into the *reported*
    ``WD``, and nothing else. The wind-direction filter, ``clean_fluxes``'
    invalid sectors and the HL09 separation compare the direction with
    angles the user entered against magnetic north, so they take
    ``resolve_north_offset`` alone (``res.tu["WD_MAG"]``); the axis rotation
    in ``adjust_anemometer_coordinates`` takes neither.
    """
    return resolve_north_offset(md, d, res) + site_magnetic_offset(md)


def compute_wind_direction(cfg: Dict[str, Any], md: Dict[str, Any],
                           d: pd.DataFrame, res) -> tuple:
    """Compute mean WD and store pre-rotation wind component means.

    Called by correct_anemometer_tilt_driver before any rotation is applied.
    Stores U_UNROT, V_UNROT, W_UNROT in res.raw, and in res.tu the slot's
    direction twice: ``WD_MAG``, against local magnetic north (sonic frame
    plus the effective north offset), the frame every user angle is entered
    in; and ``WD``, the reported direction against geographic north,
    ``WD_MAG`` plus ``[Site] magnetic_offset``.
    """
    sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
    u_col = sonic_cols.get("U", "U")
    v_col = sonic_cols.get("V", "V")
    w_col = sonic_cols.get("W", "W")
    if not all(c in d.columns for c in (u_col, v_col, w_col)):
        return cfg, md, d, res

    u, v, w = d[u_col].values, d[v_col].values, d[w_col].values

    # Pre-rotation means
    res.raw["U_UNROT"] = float(np.nanmean(u))
    res.raw["V_UNROT"] = float(np.nanmean(v))
    res.raw["W_UNROT"] = float(np.nanmean(w))

    # Sonic frame -> local magnetic north: the effective north offset
    # (metadata plus any instrument-database correction applied by
    # adjust_anemometer_coordinates). -> geographic north: plus the site's
    # magnetic declination, for the reported WD only. WD keeps its own
    # expression, wd + (offset + declination), so that with no declination
    # it is WD_MAG to the bit.
    magnetic_offset = resolve_north_offset(md, d, res)
    geographic_offset = resolve_wd_offset(md, d, res)

    # Angular-average WD + Yamartino stdev (per-sample)
    wd, sigma = _angular_mean_wd(u, v)
    if wd is not None:
        res.tu["WD_MAG"] = wrap360(wd + magnetic_offset)
        res.tu["WD"] = wrap360(wd + geographic_offset)
    if sigma is not None:
        res.tu["WD_SIGMA"] = sigma

    return cfg, md, d, res

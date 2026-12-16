"""Anemometer tilt correction (coordinate rotation) drivers and algorithms.

Two families:

* **per-slot** -- the double rotation derives the tilt from each slot's own
  mean wind (yaw into the mean wind, pitch to zero the mean w);
* **planar fit** -- the tilt comes from a plane fitted once to a
  collection of slot means (``fluxit assess planar-fit``, see
  :mod:`fluxit.steps.flux.planar_fit_assessment`), applied to every slot
  of that period and wind sector, followed by the per-slot yaw only.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

from fluxit.config import DEFAULT_FAILURE_POLICY
from fluxit.steps.raw.compute_wind_direction import compute_wind_direction
from fluxit.units import wrap_res_quantities
from fluxit.utils import _load_callable_from_str

logger = logging.getLogger("fluxit")


def rotate_double_rotation(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame, res: dict):
    if d.empty:
        return cfg, md, d, res
    try:
        sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
        u_col = sonic_cols.get("U", "U")
        v_col = sonic_cols.get("V", "V")
        w_col = sonic_cols.get("W", "W")
        if not all(c in d.columns for c in (u_col, v_col, w_col)):
            raise ValueError(
                f"double rotation needs {u_col}, {v_col} and {w_col}; "
                f"the frame has {sorted(d.columns)[:8]}")
        u, v, w = d[u_col].values, d[v_col].values, d[w_col].values
        vecs = np.stack((u, v, w), axis=1)
        U_mean, V_mean, W_mean = np.nanmean(vecs[:, 0]), np.nanmean(vecs[:, 1]), np.nanmean(vecs[:, 2])
        denom = np.sqrt(U_mean ** 2 + V_mean ** 2)
        if denom == 0:
            raise ValueError(
                "double rotation: the mean horizontal wind is exactly zero, "
                "so the rotation angle is undefined")
        sinTheta = V_mean / denom
        cosTheta = U_mean / denom
        Theta = 180 * np.arccos(cosTheta) / np.pi
        if sinTheta > 0:
            Theta = 360 - Theta
        r = R.from_euler('z', Theta, degrees=True)
        rVecs = r.apply(vecs)
        U_mean, V_mean, W_mean = np.nanmean(rVecs[:, 0]), np.nanmean(rVecs[:, 1]), np.nanmean(rVecs[:, 2])
        denom2 = np.sqrt(U_mean ** 2 + W_mean ** 2)
        if denom2 == 0:
            raise ValueError(
                "double rotation: the mean wind after the first rotation is "
                "exactly zero, so the tilt angle is undefined")
        sinPhi = W_mean / denom2
        Phi = 180 * np.arcsin(sinPhi) / np.pi
        r = R.from_euler('y', Phi, degrees=True)
        r2 = r.apply(rVecs)
        d[u_col], d[v_col], d[w_col] = r2[:, 0], r2[:, 1], r2[:, 2]
        res.raw["rotation.double.theta"] = float((360.0 - Theta) % 360.0)
        res.raw["rotation.double.phi"] = float(Phi)
    except Exception:
        # Deliberately NOT swallowed. Returning the unrotated wind here left
        # every downstream step treating it as rotated, with no marker to say
        # otherwise; the driver above implements fail|skip|warn and is where
        # that choice belongs.
        logger.error("rotate_double_rotation failed; the slot's wind is NOT "
                     "rotated. Raising to the driver's failure policy.")
        raise
    return cfg, md, d, res


# ── planar fit ────────────────────────────────────────────────────────

# The assessment, read once per process and re-read only if the file
# changes: every slot of one process applies the same planes.
_PLANAR_FIT_CACHE: dict[str, tuple[int, Any]] = {}

# What the tilt step did for a slot, as ROTATION_PLANAR_FIT_FALLBACK.
PF_OWN_SECTOR = 0        # the plane of the slot's own sector
PF_NEIGHBOUR = 1         # the closest resolved sector's plane
PF_DOUBLE = 2            # no plane for the period: double rotation instead
PF_UNROTATED = 3         # no plane and fallback = none: left as measured
PF_CONTINUOUS = 4        # the tangent plane of the period's continuous fit


def _planar_fit_path(cfg) -> Path:
    """The planar-fit assessment this project applies: the override if set,
    else the station's assessment the pipeline names, at its period
    (``ec/assessment/<seconds>/<name>/``)."""
    override = cfg.get("raw.correct_anemometer_tilt.planar_fit.assessment_path")
    if override:
        return Path(str(override))
    store_dir = cfg.get("io.store_dir") or cfg.get("_store_root")
    if not store_dir:
        raise FileNotFoundError(
            "The planar fit needs its assessment, which lives in the store: "
            "set io.store_dir (and run `fluxit assess planar-fit`), or point "
            "raw.correct_anemometer_tilt.planar_fit.assessment_path at one.")
    from fluxit.store import assessment_path_of
    return assessment_path_of(cfg, store_dir, "planar_fit")


def load_planar_fit(cfg):
    """The planar-fit assessment for this process, cached by file mtime."""
    from fluxit.steps.flux.planar_fit_io import read_planar_fit

    path = _planar_fit_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"Planar-fit assessment not found at {path}. Run `fluxit reduce` "
            "then `fluxit assess planar-fit` (or `fluxit run`, which does both).")
    stamp = path.stat().st_mtime_ns
    cached = _PLANAR_FIT_CACHE.get(str(path))
    if cached is not None and cached[0] == stamp:
        return cached[1]
    result = read_planar_fit(path)
    _PLANAR_FIT_CACHE[str(path)] = (stamp, result)
    return result


def _check_sector_frame(cfg, result) -> None:
    """Refuse an assessment whose sectors are measured from another north
    than the project's ``planar_fit.sector_frame``, as a w offset that does
    not match the method is refused: its planes belong to other slots. Only
    where the frame places a slot, i.e. some period has more than one
    sector; one plane for all directions (or the continuous fit, which works
    in the sonic frame) is the same in both."""
    from fluxit.steps.flux.planar_fit_io import CONFIG_PREFIX, project_sector_frame

    wanted = project_sector_frame(cfg)
    have = result.config.sector_frame
    if have == wanted or not any(len(p.sectors) > 1 for p in result.periods):
        return
    before = " (written before 2026-11-09, which binned by WD)" if have == "geographic" else ""
    raise ValueError(
        f"{CONFIG_PREFIX}sector_frame = {wanted} but the planar-fit assessment on disk"
        f" ({_planar_fit_path(cfg)}) placed its slots in sectors from {have} north{before}. Re-run "
        f"`fluxit assess planar-fit` with the project's setting, or set "
        f"sector_frame = {have} if its sector angles are {have}.")


def _sector_direction(tu: dict, md: dict, frame: str) -> float | None:
    """The slot's wind direction in the frame of the assessment's sectors.

    ``magnetic`` (the default ``planar_fit.sector_frame``): ``WD_MAG``, which
    ``compute_wind_direction`` wrote before any rotation -- the direction the
    assessment placed the slot by (the reported ``WD`` less the declination,
    ``planar_fit_io.magnetic_directions``). A ``res.tu`` without it (a custom
    raw step that wrote only ``WD``) gives ``WD`` less the declination.
    ``geographic`` (sector angles read off a map, and every assessment from
    before 2026-11-09): the reported ``WD``, as the assessment binned it.
    """
    wd = tu.get("WD")
    wd = None if wd is None else float(wd)
    if frame == "geographic":
        return wd
    wd_mag = tu.get("WD_MAG")
    if wd_mag is not None:
        return float(wd_mag)
    if wd is None:
        return None
    from fluxit.steps.raw.compute_wind_direction import site_magnetic_offset, wrap360
    return wrap360(wd - site_magnetic_offset(md))


def rotate_planar_fit(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame, res: dict):
    """Un-tilt the slot with the fitted plane for its period and sector,
    then yaw into the slot's mean wind.

    Selection: the period holding the slot's start time, and the sector of
    the slot's pre-rotation wind direction in the sector frame
    (``planar_fit.sector_frame``; by default magnetic, ``res.tu["WD_MAG"]``,
    computed by the driver before any rotation), as the assessment placed
    its slots (``_sector_direction``); an assessment in the other frame is
    refused (``_check_sector_frame``). When that sector has no
    resolved plane, ``raw.correct_anemometer_tilt.planar_fit.fallback``
    decides: ``neighbour`` (default) takes the angularly closest resolved
    sector of the same period, and the double rotation when the period has
    none; ``double`` goes straight to the double rotation; ``none`` leaves
    the slot unrotated. What happened is recorded in ``res.raw`` as
    ``rotation.planar_fit.fallback`` (the ``PF_*`` codes above).

    A plane zeroes the mean w of its collection, not of the slot, so every
    slot keeps a residual: ``rotation.planar_fit.w_residual`` is that mean
    w, in the plane's frame, and ``rotation.planar_fit.rmse`` is the scatter
    of the collection's slot means about the same plane -- the yardstick the
    residual is read against. Both are recorded only when a plane was
    applied (own sector or neighbour): the double rotation leaves no
    residual and an unrotated slot has no plane to be a residual of. It is a
    diagnostic and enters no flux; see ``docs/teaching/planar-fit-residual-w.md``.
    """
    if d.empty:
        return cfg, md, d, res
    from fluxit.steps.flux.planar_fit_assessment import (
        apply_plane,
        nearest_resolved_sector,
        sector_of,
        yaw_angle_deg,
    )
    from fluxit.steps.flux.planar_fit_io import NO_BIAS_METHODS

    sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
    u_col = sonic_cols.get("U", "U")
    v_col = sonic_cols.get("V", "V")
    w_col = sonic_cols.get("W", "W")
    if not all(c in d.columns for c in (u_col, v_col, w_col)):
        return cfg, md, d, res

    result = load_planar_fit(cfg)
    method = str(cfg.get("raw.correct_anemometer_tilt") or "").lower()
    if (method in NO_BIAS_METHODS) != (not result.config.intercept):
        raise ValueError(
            f"raw.correct_anemometer_tilt = {method} but the assessment on disk was "
            f"fitted {'with' if result.config.intercept else 'without'} a w offset. "
            "Re-run `fluxit assess planar-fit` with the matching setting.")
    _check_sector_frame(cfg, result)

    fallback = str(cfg.get("raw.correct_anemometer_tilt.planar_fit.fallback")
                   or DEFAULT_PLANAR_FIT_FALLBACK).lower()
    ts = int(md.get("_slot_epoch_utc") or 0)
    period = result.period_at(ts)
    wd = _sector_direction(res.tu, md, result.config.sector_frame)
    # The period knows its own sector boundaries: the config's equal ones,
    # or the unequal ones the assessment was given or detected.
    if wd is None:
        k = 0
    elif period is not None:
        k = period.sector_index(float(wd), result.config)
    else:
        k = sector_of(float(wd), result.config)

    if period is not None and period.harmonics is not None \
            and "unresolved_reason" not in period.harmonics:
        return _rotate_continuous(cfg, md, d, res, period.harmonics, u_col, v_col, w_col)

    sec = period.sector(k) if period is not None else None
    source = PF_OWN_SECTOR
    if sec is None or not sec.resolved:
        sec = None
        if period is not None and fallback == "neighbour":
            sec = nearest_resolved_sector(period, k)
            source = PF_NEIGHBOUR
    if sec is None:
        if fallback in {"neighbour", "double"}:
            cfg, md, d, res = rotate_double_rotation(cfg, md, d, res)
            res.raw["rotation.planar_fit.fallback"] = PF_DOUBLE
        else:
            res.raw["rotation.planar_fit.fallback"] = PF_UNROTATED
        return cfg, md, d, res

    fit = sec.fit
    u, v, w = d[u_col].values, d[v_col].values, d[w_col].values
    vecs = apply_plane(fit.P, fit.b0, u, v, w)
    theta = yaw_angle_deg(float(np.nanmean(vecs[:, 0])), float(np.nanmean(vecs[:, 1])))
    out = R.from_euler('z', theta, degrees=True).apply(vecs)
    d[u_col], d[v_col], d[w_col] = out[:, 0], out[:, 1], out[:, 2]

    res.raw["rotation.planar_fit.yaw"] = float((360.0 - theta) % 360.0)
    res.raw["rotation.planar_fit.pitch"] = float(fit.beta_deg)
    res.raw["rotation.planar_fit.roll"] = float(fit.alpha_deg)
    res.raw["rotation.planar_fit.w_offset"] = float(fit.b0)
    # The yaw turns about the plane's normal, so it leaves the mean w alone.
    res.raw["rotation.planar_fit.w_residual"] = float(np.nanmean(out[:, 2]))
    res.raw["rotation.planar_fit.rmse"] = float(fit.rmse)
    res.raw["rotation.planar_fit.sector"] = int(sec.sector + 1)
    res.raw["rotation.planar_fit.fallback"] = int(source)
    return cfg, md, d, res


def _rotate_continuous(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame, res: dict,
                       h: dict, u_col: str, v_col: str, w_col: str):
    """Un-tilt the slot with the tangent plane of the period's fitted surface
    at the slot's own mean wind direction (sonic frame), then yaw.

    Returns the pipeline 4-tuple like every method: the driver hands it on
    to the next step, which reads ``cfg``. It used to return ``None`` for
    ``cfg`` and ``md`` and every slot under a continuous fit failed at the
    next hook (REPORT-001, 2026-10-18)."""
    import math

    from fluxit.steps.flux.planar_fit_assessment import (
        apply_plane,
        plane_rotation,
        yaw_angle_deg,
    )
    from fluxit.steps.flux.planar_fit_detection import tangent_plane

    u, v, w = d[u_col].values, d[v_col].values, d[w_col].values
    psi = math.atan2(float(np.nanmean(v)), float(np.nanmean(u)))
    b1, b2 = tangent_plane(h, psi)
    alpha, beta, P = plane_rotation(b1, b2)
    vecs = apply_plane(P, h["b0"], u, v, w)
    theta = yaw_angle_deg(float(np.nanmean(vecs[:, 0])), float(np.nanmean(vecs[:, 1])))
    out = R.from_euler('z', theta, degrees=True).apply(vecs)
    d[u_col], d[v_col], d[w_col] = out[:, 0], out[:, 1], out[:, 2]

    res.raw["rotation.planar_fit.yaw"] = float((360.0 - theta) % 360.0)
    res.raw["rotation.planar_fit.pitch"] = float(math.degrees(beta))
    res.raw["rotation.planar_fit.roll"] = float(math.degrees(alpha))
    res.raw["rotation.planar_fit.w_offset"] = float(h["b0"])
    res.raw["rotation.planar_fit.w_residual"] = float(np.nanmean(out[:, 2]))
    res.raw["rotation.planar_fit.rmse"] = float(h["rmse"])
    res.raw["rotation.planar_fit.harmonics"] = int(h["k"])
    res.raw["rotation.planar_fit.fallback"] = PF_CONTINUOUS
    return cfg, md, d, res


def rotate_custom(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame, res: dict):
    dotted = cfg.raw.correct_anemometer_tilt.custom_callable
    if not dotted:
        raise ValueError("raw.correct_anemometer_tilt.custom_callable is required for custom rotation.")
    extra = cfg.raw.correct_anemometer_tilt.custom_extra_path
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Custom rotation callable must return (cfg, md, d, res).")
    return out


#: The method of a project that names none (``raw.correct_anemometer_tilt``
#: absent or empty) and processes a reduced record: the planar fit, on the
#: station's ``default`` planar-fit assessment when it serves (fluxit-209,
#: the default pipeline's tilt).
DEFAULT_METHOD = "planar_fit"

#: The method of a project that names none and has no reduced record to fit
#: planes to -- no store, or a store with no reduction over the run's
#: period: double rotation, what the planar fit itself falls back on for a
#: period with no resolved sector. It is also what this step does with a key
#: nobody resolved (a slot processed outside a run).
NO_RECORD_DEFAULT_METHOD = "double"

#: ``raw.correct_anemometer_tilt.planar_fit.fallback`` unset: a sector with
#: no plane takes the nearest sector's, then double rotation.
DEFAULT_PLANAR_FIT_FALLBACK = "neighbour"


def name_default_tilt(cfg, no_record: str | None, *, quiet: bool = False) -> str | None:
    """The tilt correction a run takes when the project names none, written
    into the run's settings and said once; None when the project names one.

    ``no_record`` is None where the run reads a store holding a reduction
    over its period (:data:`DEFAULT_METHOD`), otherwise the reason there is
    none (:data:`NO_RECORD_DEFAULT_METHOD`). Written into ``cfg``, so the
    store plan's later readers, the cache identity, the assessments and the
    output all read the method the run uses. Called beside
    ``compensate_timelag.name_default_timelag``."""
    named = cfg.get("raw.correct_anemometer_tilt")
    if named is not None and str(named).strip():
        return None
    if no_record is None:
        cfg["raw.correct_anemometer_tilt"] = DEFAULT_METHOD
        if not quiet:
            logger.info("No tilt correction is named: the wind is rotated by the planar fit.")
        return DEFAULT_METHOD
    cfg["raw.correct_anemometer_tilt"] = NO_RECORD_DEFAULT_METHOD
    if not quiet:
        logger.info("No tilt correction is named and %s to fit planes to: the wind is "
                    "rotated by double rotation.", no_record)
    return NO_RECORD_DEFAULT_METHOD


def correct_anemometer_tilt_driver(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame, res: dict):
    """
    Driver for coordinate rotations (Part A).
    Options:
        raw.correct_anemometer_tilt = planar_fit (default, resolved by the run:
                                      name_default_tilt) | double
                                      | planar_fit_no_bias | none | custom
        raw.correct_anemometer_tilt.planar_fit.* = the planar-fit knobs
                                      (see planar_fit_assessment.PlanarFitConfig)
        raw.correct_anemometer_tilt.custom_callable = module.func
        raw.correct_anemometer_tilt.custom_extra_path = optional ; separated sys.path entries
        raw.correct_anemometer_tilt.failure_policy = fail|skip|warn
    """
    if d.empty:
        return cfg, md, d, res

    # Always compute pre-rotation means and wind direction, even if
    # rotation itself is disabled.
    cfg, md, d, res = compute_wind_direction(cfg, md, d, res)

    algo = str(cfg.raw.correct_anemometer_tilt or NO_RECORD_DEFAULT_METHOD).lower()
    failure = str(cfg.raw.correct_anemometer_tilt.failure_policy or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"double", "double_rotation", "double_rotations"}:
            cfg, md, d, res = rotate_double_rotation(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"planar_fit", "planar", "planar_fit_no_bias", "planar_no_bias"}:
            cfg, md, d, res = rotate_planar_fit(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo == "custom":
            cfg, md, d, res = rotate_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        logger.warning("Unknown rotation algorithm '%s'; skipping rotation.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("Rotation step failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("Rotation step failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise

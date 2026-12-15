"""Interpolation driver for short gaps."""
from __future__ import annotations

import logging
from typing import Dict, Any

import numpy as np
import pandas as pd

from fluxit.utils import _load_callable_from_str
from fluxit.columns import expand_base_columns, select_science_columns
from fluxit.metadata import resolve_sampling_frequency
from fluxit.units import wrap_res_quantities
from fluxit.config import DEFAULT_FAILURE_POLICY

logger = logging.getLogger("fluxit")


def _long_gap_mask(arr: np.ndarray, max_gap: int) -> np.ndarray:
    if max_gap <= 0:
        return np.zeros_like(arr, dtype=bool)
    nan_idx = np.flatnonzero(np.isnan(arr))
    if nan_idx.size == 0:
        return np.zeros_like(arr, dtype=bool)
    mask = np.zeros_like(arr, dtype=bool)
    breaks = np.where(np.diff(nan_idx) > 1)[0]
    starts = np.r_[nan_idx[0], nan_idx[breaks + 1]]
    ends = np.r_[nan_idx[breaks], nan_idx[-1]]
    for start, end in zip(starts, ends):
        if (end - start + 1) > max_gap:
            mask[start:end + 1] = True
    return mask


def _resolve_max_gap(cfg: dict, md: dict = None, d: pd.DataFrame = None) -> int:
    max_gap = cfg.raw.interpolate_gaps.max_gap
    max_gap_seconds = cfg.raw.interpolate_gaps.max_gap_seconds
    if max_gap_seconds is not None:
        sample_hz = resolve_sampling_frequency(md or {}, d)
        if sample_hz > 0:
            try:
                return max(0, int(round(float(max_gap_seconds) * float(sample_hz))))
            except Exception:
                pass
    if max_gap is None:
        return DEFAULT_MAX_GAP
    try:
        return max(0, int(float(max_gap)))
    except Exception:
        return 0


def _interpolate_series(series: pd.Series, method: str, spline_order: int) -> pd.Series:
    if method in {"linear", "spline", "pchip", "akima", "nearest"}:
        kwargs = {}
        if method == "spline":
            kwargs["order"] = spline_order
        return series.interpolate(method=method, limit_direction="both", **kwargs)
    if method in {"ffill", "pad"}:
        return series.ffill()
    if method in {"bfill", "backfill"}:
        return series.bfill()
    return series


def _apply_interpolation(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict, method: str):
    columns_raw = cfg.raw.interpolate_gaps.columns
    if columns_raw:
        columns = [c.strip() for c in str(columns_raw).split(",") if c.strip()]
        columns = expand_base_columns(d, columns)
    else:
        # Default: science columns only (sonic + species-form gas).
        # Auxiliary/diagnostic columns are never interpolated implicitly;
        # use the .columns config key to opt anything else in.
        columns = select_science_columns(d)

    max_gap = _resolve_max_gap(cfg, md, d)
    _spline_cfg = cfg.raw.interpolate_gaps.spline
    spline_order = (int(_spline_cfg.order or DEFAULT_SPLINE_ORDER) if _spline_cfg is not None
                    else DEFAULT_SPLINE_ORDER)

    for col in columns:
        series = pd.to_numeric(d[col], errors="coerce")
        if series.isna().all():
            continue
        arr = series.to_numpy(dtype=float)
        block_mask = _long_gap_mask(arr, max_gap) if max_gap > 0 else None
        filled = _interpolate_series(series, method, spline_order).to_numpy(dtype=float)
        if block_mask is not None and block_mask.any():
            filled[block_mask] = np.nan
        d[col] = filled

    return cfg, md, d, res


def interpolate_custom(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    dotted = cfg.raw.interpolate_gaps.custom_callable
    if not dotted:
        raise ValueError("raw.interpolate_gaps.custom_callable is required for custom interpolation.")
    extra = cfg.raw.interpolate_gaps.custom_extra_path
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Custom interpolation callable must return (cfg, md, d, res).")
    return out


#: The method of a project that names none (``raw.interpolate_gaps`` absent
#: or empty): the default pipeline fills its gaps linearly (fluxit-209), as
#: the reduction does (``recipe.py``). ``none`` stays a method a project can
#: name.
DEFAULT_METHOD = "linear"

#: ``raw.interpolate_gaps.max_gap`` unset: gaps of any length are filled
#: (0 = no limit); ``max_gap_seconds``, when set, wins over it.
DEFAULT_MAX_GAP = 0
#: ``raw.interpolate_gaps.spline.order`` unset.
DEFAULT_SPLINE_ORDER = 3


def interpolate_gaps_driver(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    if d.empty:
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    algo = str(cfg.raw.interpolate_gaps or DEFAULT_METHOD).lower()
    failure = str(cfg.raw.interpolate_gaps.failure_policy or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"linear", "spline", "pchip", "akima", "nearest"}:
            cfg, md, d, res = _apply_interpolation(cfg, md, d, res, algo)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"ffill", "pad"}:
            cfg, md, d, res = _apply_interpolation(cfg, md, d, res, "ffill")
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"bfill", "backfill"}:
            cfg, md, d, res = _apply_interpolation(cfg, md, d, res, "bfill")
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo == "custom":
            cfg, md, d, res = interpolate_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        logger.warning("Unknown interpolation algorithm '%s'; skipping interpolation.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("Interpolation step failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("Interpolation step failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise

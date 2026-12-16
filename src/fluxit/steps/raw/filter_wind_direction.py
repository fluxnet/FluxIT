"""Filter for wind direction."""
from __future__ import annotations

import logging
import re
from typing import Dict, Any

import numpy as np
import pandas as pd

from fluxit.utils import _load_callable_from_str
from fluxit.units import wrap_res_quantities
from fluxit.config import DEFAULT_FAILURE_POLICY

logger = logging.getLogger("fluxit")


def _parse_wind_direction_ranges(raw_val) -> list[tuple[float, float]]:
    """
    Parse wind direction exclusion ranges.
    Accepts list/tuple of pairs or a string like "30-60; 120-150" (also supports comma/space separators).
    Returns list of (min, max) floats.
    """
    ranges: list[tuple[float, float]] = []
    if raw_val is None:
        return ranges
    if isinstance(raw_val, (list, tuple)):
        iterable = raw_val
    else:
        s = str(raw_val).strip()
        if not s:
            return ranges
        s = s.replace(",", ";")
        iterable = re.split(r"[;|]+", s)
    for seg in iterable:
        if seg is None:
            continue
        s = str(seg).strip()
        if not s:
            continue
        # Match two numbers (possibly negative/decimal) separated by
        # whitespace, "to", or a hyphen that isn't part of a negative sign.
        m = re.match(r"^\s*(-?\d+\.?\d*)\s*(?:to|\s+|-(?=\d))\s*(-?\d+\.?\d*)\s*$", s)
        if not m:
            continue
        try:
            lo, hi = float(m.group(1)), float(m.group(2))
            ranges.append((lo, hi))
        except Exception:
            continue
    return ranges


def _sector_text(ranges: list[tuple[float, float]]) -> str:
    """The excluded sectors as the user wrote them: ``170-190; 340-20``."""
    return "; ".join(f"{lo:g}-{hi:g}" for lo, hi in ranges)


def _log_exclusion(md: dict[str, Any], ranges: list[tuple[float, float]],
                   north_offset: float, n_excluded: int, n_records: int) -> None:
    """Say, once per slot, how many records the sector filter set missing.

    The filter NaNs whole records, so a slot it empties is later skipped for
    missing wind (the max-missing gate) and that reason alone does not name
    the cause (fluxit-050: a 170-190 sector emptied half of a synthetic week).
    INFO where something was excluded; a slot it left whole stays at DEBUG,
    or every half hour of a long run would carry a line. The line names the
    frame: the sectors are degrees from local magnetic north, and the site's
    declination does not enter (fluxit-059).
    """
    slot = md.get("_slot_label_local") or md.get("source_file") or "?"
    if n_excluded:
        share = 100.0 * n_excluded / n_records if n_records else 0.0
        logger.info(
            "Wind-direction filter, slot %s: excluded %d of %d records (%.1f%%) "
            "with wind from %s deg magnetic (north offset %.1f deg).",
            slot, n_excluded, n_records, share, _sector_text(ranges), north_offset)
    else:
        logger.debug("Wind-direction filter, slot %s: no record from %s deg "
                     "magnetic (north offset %.1f deg).", slot,
                     _sector_text(ranges), north_offset)


def _filter_wind_direction_basic(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    if d.empty:
        return cfg, md, d, res
    try:
        sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
        u_col = sonic_cols.get("U", "U")
        v_col = sonic_cols.get("V", "V")
        w_col = sonic_cols.get("W", "W")
        t_col = sonic_cols.get("T_SONIC", "T_SONIC")
        if u_col not in d.columns or v_col not in d.columns:
            return cfg, md, d, res
        wd_raw = (180 - np.degrees(np.arctan2(d[v_col].values, d[u_col].values))) % 360
        # The ranges are degrees from local magnetic north, as every angle a
        # user enters is (DESIGN.md, *Angles are magnetic*), so the per-record
        # direction is put in that frame: the sonic's own plus the *effective*
        # north offset (metadata plus any instrument-database correction
        # applied upstream by adjust_anemometer_coordinates; reading the
        # metadata key directly would drop that correction). The site's
        # magnetic declination is not added: it belongs to the reported WD
        # alone. The direction filtered here is the slot's WD_MAG.
        from fluxit.steps.raw.compute_wind_direction import resolve_north_offset
        north_offset = resolve_north_offset(md, d, res)
        wd = np.mod(wd_raw + north_offset, 360.0)
        wd[wd >= 360.0] = 0.0
        d["wind_direction"] = wd
        rng_raw = md.get("wind_direction_ranges") or cfg.raw.filter_wind_direction.ranges
        ranges = _parse_wind_direction_ranges(rng_raw)
        if ranges:
            exclude = np.zeros_like(wd, dtype=bool)
            for lo, hi in ranges:
                if lo < hi:
                    # Normal range (e.g., 30-60)
                    exclude |= (wd > lo) & (wd < hi)
                else:
                    # Wrapping range crossing north (e.g., 340-20)
                    exclude |= (wd > lo) | (wd < hi)
            _log_exclusion(md, ranges, north_offset, int(exclude.sum()), len(wd))
            # NaN the entire record (all numeric columns), matching EddyPro
            # which sets Set(i, :) = error for excluded wind directions.
            numeric_cols = list(d.select_dtypes(include=[np.number]).columns)
            if numeric_cols:
                d.loc[exclude, numeric_cols] = np.nan
            res.raw["nrex.wd_filter"] = int(exclude.sum())
        else:
            res.raw["nrex.wd_filter"] = 0
        d.drop(columns=["wind_direction"], inplace=True, errors="ignore")
    except Exception as e:
        logger.error("filter_wind_direction_driver failed: %s", e)
    return cfg, md, d, res


def filter_wind_direction_custom(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    dotted = cfg.raw.filter_wind_direction.custom_callable
    if not dotted:
        raise ValueError("raw.filter_wind_direction.custom_callable is required for custom wind filtering.")
    extra = cfg.raw.filter_wind_direction.custom_extra_path
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Custom wind filtering callable must return (cfg, md, d, res).")
    return out


#: The method of a project that names none (``raw.filter_wind_direction.method``
#: absent or empty): off, as the default pipeline has it (fluxit-209). A
#: project that wants the sectors it or its metadata declares excluded names
#: ``basic``.
DEFAULT_METHOD = "none"


def filter_wind_direction_driver(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    if d.empty:
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    # `is not None`, not truthiness: a CfgNode is truthy only when it carries
    # a bare value of its own, and the documented keys are all dotted
    # (`raw.filter_wind_direction.method = none`), so a truthiness test never
    # read `method` and every project ran `basic` (fluxit-062).
    wd_cfg = cfg.raw.filter_wind_direction
    algo = str((wd_cfg.method if wd_cfg is not None else None) or DEFAULT_METHOD).lower()
    failure = str((wd_cfg.failure_policy if wd_cfg is not None else None) or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"basic", "default"}:
            cfg, md, d, res = _filter_wind_direction_basic(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo == "custom":
            cfg, md, d, res = filter_wind_direction_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        logger.warning("Unknown wind-direction filter '%s'; skipping filter.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("Wind-direction filter failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("Wind-direction filter failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise

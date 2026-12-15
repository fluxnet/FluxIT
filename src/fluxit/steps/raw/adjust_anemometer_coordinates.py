"""Adjust anemometer coordinates.

Uses the instrument database (``instruments.ini``) to determine coordinate
corrections based on the ``model`` field.  User metadata overrides database
defaults.  See ``docs/CONFIG.md`` for the full model registry.

The step always runs, in processing as in the reduction (fluxit-063): what
it applies -- the sonic's output format, the user's offsets, the model's
axis convention -- are facts about the instrument, not processing choices.
``raw.adjust_anemometer_coordinates`` is read only to warn, once per run,
that a project setting it false has it ignored (:func:`warn_if_switched_off`).
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Any

import numpy as np
import pandas as pd

from fluxit.config import flag_on
from fluxit.instruments import resolve_sa_specs
from fluxit.units import wrap_res_quantities

logger = logging.getLogger("fluxit")


def _true(value: Any) -> bool:
    """A registry or metadata flag: true, 1 or yes, in any case."""
    return str(value if value is not None else "").strip().lower() in {"true", "1", "yes"}


def _get_anemometer_block(md: dict, d: pd.DataFrame) -> dict:
    """Look up the active SA's instrument block from metadata."""
    sa_id = d.attrs.get("sa_handle", "")
    block = md.get(f"instrument.{sa_id}")
    return dict(block) if isinstance(block, dict) else {}


def _get_sa_specs(md: dict, d: pd.DataFrame) -> dict:
    """Resolve full SA specs (database + user overrides)."""
    sa_id = d.attrs.get("sa_handle", "")
    if not sa_id:
        return {}
    try:
        return resolve_sa_specs(md, sa_id)
    except ValueError as e:
        logger.warning("%s", e)
        return _get_anemometer_block(md, d)


def warn_if_switched_off(cfg: Any) -> bool:
    """Warn once that ``raw.adjust_anemometer_coordinates = false`` is ignored.

    Called once per processing run, not per slot. Returns whether it warned.
    Unset or true says nothing: the step runs either way.
    """
    value = cfg.get("raw.adjust_anemometer_coordinates")
    if value is None or str(value).strip() == "" or flag_on(value):
        return False
    logger.warning(
        "raw.adjust_anemometer_coordinates = %s is ignored: the anemometer's "
        "coordinate adjustment (output format, offsets, the model's axis and "
        "north convention) is a fact about the instrument and is always "
        "applied, in processing as in the reduction.", value)
    return True


def adjust_anemometer_coordinates_driver(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    raw = res.raw
    if d.empty:
        res.raw = wrap_res_quantities(cfg, raw)
        return cfg, md, d, res
    try:
        anem = _get_sa_specs(md, d)
        if not anem:
            res.raw = wrap_res_quantities(cfg, raw)
            return cfg, md, d, res
        sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
        u_col = sonic_cols.get("U", "U")
        v_col = sonic_cols.get("V", "V")
        w_col = sonic_cols.get("W", "W")
        if not all(c in d.columns for c in (u_col, v_col, w_col)):
            res.raw = wrap_res_quantities(cfg, raw)
            return cfg, md, d, res

        bad_mask = d[[u_col, v_col, w_col]].isna().any(axis=1)

        wformat = str(anem.get("wformat", "")).lower()
        wref = str(anem.get("wref", "")).lower()
        if wformat == "polar_w":
            windir = d[u_col].values
            mag = d[v_col].values
            d[u_col] = mag * np.cos(np.deg2rad(windir))
            d[v_col] = - mag * np.sin(np.deg2rad(windir))
        elif wformat == "axis":
            wref = "axis"
            a1, a2, a3 = d[u_col].values, d[v_col].values, d[w_col].values
            d[u_col] = (2 * a1 - a2 - a3) / 2.1213
            d[v_col] = (a3 - a2) / 1.2247
            d[w_col] = (a1 + a2 + a3) / 2.1213

        offset_u = float(anem.get("offset_u", 0.0))
        offset_v = float(anem.get("offset_v", 0.0))
        offset_w = float(anem.get("offset_w", 0.0))
        d[u_col] = d[u_col] - offset_u
        d[v_col] = d[v_col] - offset_v
        d[w_col] = d[w_col] - offset_w

        model = str(anem.get("model", "")).lower().strip()
        north_offset = float(anem.get("north_offset", 0.0))

        # U negation from database, before the turn (the Gill R2, which is
        # left-handed: EddyPro's adjust_sonic_coordinates.f90 ~111-120)
        if _true(anem.get("negate_u")):
            d[u_col] = - d[u_col]

        # UV rotation from database: the Gills' AXIS output, and the R2
        # (uv_rotation_always) for every wref
        uv_rot = anem.get("uv_rotation")
        if uv_rot is not None:
            uv_rot = float(uv_rot)
            if uv_rot != 0 and (wref == "axis"
                                or _true(anem.get("uv_rotation_always"))):
                angle = math.radians(uv_rot)
                Uo = d[u_col].values
                Vo = d[v_col].values
                d[u_col] = Uo * math.cos(angle) - Vo * math.sin(angle)
                d[v_col] = Uo * math.sin(angle) + Vo * math.cos(angle)

        # V negation from database (METEK convention)
        if _true(anem.get("negate_v")):
            d[v_col] = - d[v_col]

        # North offset adjustment from database
        north_offset_adj = anem.get("north_offset_adj")
        if north_offset_adj is not None:
            north_offset += float(north_offset_adj)

        res.raw["north_offset_effective"] = float(north_offset)

        if bad_mask.any():
            d.loc[bad_mask, [u_col, v_col, w_col]] = np.nan
    except Exception as e:
        logger.error("adjust_anemometer_coordinates_driver failed: %s", e)
    res.raw = wrap_res_quantities(cfg, raw)
    return cfg, md, d, res

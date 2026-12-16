"""Planar-fit assessment: the reduction in, the assessment file out.

Mirrors :mod:`spectral_assessment_io`. The assessment is a JSON document
with a version, the configuration that produced it, the slot selection
counts, and the periods with their per-sector fits. The reader returns
the same :class:`PlanarFitResult` the fit produced, so the tilt step is
indifferent to whether the assessment was just computed or read back.

Also here: the configuration builder (the knobs live under
``raw.correct_anemometer_tilt.planar_fit.*`` and are read by both the
assessment and the tilt step) and the two bridges to the rest of the
engine: the slot means out of ``summary.parquet`` and the timeline splits
for the sonic.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fluxit import atomic
from fluxit.config import flag_on
from fluxit.steps.flux.planar_fit_assessment import (
    PeriodResult,
    PlanarFitConfig,
    PlanarFitResult,
    SectorResult,
    as_dict,
    fit_from_dict,
    parse_break,
)

logger = logging.getLogger("fluxit")

# 2: sectors carry their span, periods their edges, the evidence for them,
# their continuous fit and their wander. A version 1 file reads as before:
# equal sectors, no diagnostics. (A ``detection`` section, written for a few
# hours on 2026-09-22 before ``fluxit assess changes`` existed, is ignored.)
_PLANAR_FIT_VERSION = 2

CONFIG_PREFIX = "raw.correct_anemometer_tilt.planar_fit."

# Method names that select the planar fit at the tilt step. The no-bias
# spelling fixes the plane through the origin whatever the knob says.
PLANAR_FIT_METHODS = {"planar_fit", "planar", "planar_fit_no_bias", "planar_no_bias"}
NO_BIAS_METHODS = {"planar_fit_no_bias", "planar_no_bias"}

# Summary columns the assessment reads. The wind vector is the slot mean in
# the sonic frame before any rotation, written by the reduction from
# ``compute_wind_direction``; the direction is the reported, geographic WD,
# which ``sector_directions`` turns into the sector frame's.
RUN_COLUMNS = ("wind_u_unrot", "wind_v_unrot", "wind_w_unrot", "wind_direction")


# ─────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────

def _truthy(val: Any) -> bool:
    return flag_on(val)


#: The norths a sector angle may be measured from (``sector_frame``).
SECTOR_FRAMES = ("magnetic", "geographic")


def project_sector_frame(cfg) -> str:
    """The project's ``planar_fit.sector_frame``: ``magnetic`` (default) or
    ``geographic``, validated. The assessment bins its slots in this frame
    and the tilt step refuses an assessment fitted in the other one."""
    raw = cfg.get(CONFIG_PREFIX + "sector_frame")
    if raw is None or str(raw).strip() == "":
        return SECTOR_FRAMES[0]
    frame = str(raw).strip().lower()
    if frame not in SECTOR_FRAMES:
        raise ValueError(f"{CONFIG_PREFIX}sector_frame must be 'magnetic' or 'geographic', "
                         f"not {raw!r}")
    return frame


#: The ``raw.correct_anemometer_tilt.planar_fit.*`` keys read straight into
#: ``PlanarFitConfig``'s field of the same name; unset, the field's default.
PROJECT_KEYS = ("intercept", "n_sectors", "sector_offset_deg", "min_wind_speed",
                "max_wind_speed", "max_abs_w", "min_slots", "outlier_sigma",
                "periods", "window_days", "step_days", "start", "end",
                "sectors", "sector_bin_deg", "sector_min_width_deg", "harmonics_max",
                "robust", "robust_clip")


def build_planar_fit_config(cfg) -> PlanarFitConfig:
    """``PlanarFitConfig`` from the project config; defaults where unset."""
    pf = PlanarFitConfig()
    pf.sector_frame = project_sector_frame(cfg)
    if cfg.get(CONFIG_PREFIX + "min_runs") not in (None, ""):
        raise ValueError(f"{CONFIG_PREFIX}min_runs was renamed min_slots (2026-09-22): a slot is "
                         "the averaging period, and a run is the command")
    for key in PROJECT_KEYS:
        val = cfg.get(CONFIG_PREFIX + key)
        if val is None or str(val).strip() == "":
            continue
        current = getattr(pf, key)
        if isinstance(current, bool):
            setattr(pf, key, _truthy(val))
        elif isinstance(current, int):
            setattr(pf, key, int(float(val)))
        elif isinstance(current, float):
            setattr(pf, key, float(val))
        else:
            setattr(pf, key, str(val).strip())
    raw = cfg.get(CONFIG_PREFIX + "exclude_sectors")
    if raw:
        pf.exclude_sectors = [int(s) for s in str(raw).split(",") if s.strip()]
    raw = cfg.get(CONFIG_PREFIX + "sector_edges")
    if raw:
        pf.sector_edges = [float(x) for x in str(raw).split(",") if x.strip()]
    if pf.sectors not in {"equal", "edges", "detected", "continuous"}:
        raise ValueError(f"{CONFIG_PREFIX}sectors must be 'equal', 'edges', 'detected' or "
                         f"'continuous', not {pf.sectors!r}")
    if pf.sectors == "edges" and len(pf.sector_edges) == 1:
        raise ValueError(f"{CONFIG_PREFIX}sector_edges needs two or more boundaries")
    if pf.sectors != "equal" and pf.exclude_sectors:
        raise ValueError(f"{CONFIG_PREFIX}exclude_sectors numbers equal sectors; with "
                         f"sectors = {pf.sectors} there are none to number")
    raw = cfg.get(CONFIG_PREFIX + "period_breaks")
    if raw:
        pf.period_breaks = [s.strip() for s in str(raw).split(",") if s.strip()]
        for entry in pf.period_breaks:
            parse_break(entry, 0)                       # refuse what cannot be read, up front
    if pf.periods not in {"timeline", "whole"}:
        raise ValueError(f"{CONFIG_PREFIX}periods must be 'timeline' or 'whole', "
                         f"not {pf.periods!r}")
    method = str(cfg.get("raw.correct_anemometer_tilt") or "").lower()
    if method in NO_BIAS_METHODS:
        pf.intercept = False
    return pf


# ─────────────────────────────────────────────────────────────────────
# Bridges to the engine
# ─────────────────────────────────────────────────────────────────────

def first_sonic_handle(base_meta: dict) -> str | None:
    """The handle of the first sonic in the base metadata: the one whose
    slots the reduction summarises (``_run_reduction_pipeline`` keeps the
    first sonic's wind and QC)."""
    for section, block in (base_meta.get("instruments") or {}).items():
        if str(block.get("type", "")).strip().lower() in {"anemometer", "integrated"}:
            return section.split(".", 1)[1] if section.startswith("instrument.") else section
    return None


def sonic_splits(metadata, handle: str | None) -> list[int]:
    """Times at which the sonic's metadata changes: a new plane starts.

    ``metadata`` is the store's ``SlotMetadata`` (the first slot under the
    changed metadata) or, outside a store, the metadata index (the change
    row's own time).
    """
    if not handle:
        return []
    prefix = f"instrument.{handle}."
    from fluxit.slot_metadata import SlotMetadata
    if isinstance(metadata, SlotMetadata):
        return metadata.transitions(prefix)
    from fluxit.metadata import timeline_transitions
    return sorted({t.ts_utc for t in timeline_transitions(metadata)
                   if t.key.startswith(prefix)})


def load_slots(summary_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray,
                                                 np.ndarray, np.ndarray, np.ndarray]:
    """``(ts_utc, u, v, w, wd)`` per slot from the reduction summary.

    The reduction stamps rows in UTC; the timestamp is the slot's start.
    A summary from a reduction older than recipe version 4 has no
    pre-rotation wind vector, and says so.
    """
    missing = [c for c in RUN_COLUMNS if c not in summary_df.columns]
    if missing:
        raise KeyError(
            f"summary.parquet lacks {missing}: the reduction predates the "
            "planar-fit assessment. Run `fluxit reduce` again (the recipe "
            "version changed, so stale slots are redone).")
    ts = pd.to_datetime(summary_df["timestamp"])
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("UTC")
    # Seconds since the epoch whatever resolution pandas parsed the column
    # at (strings come back as microseconds in recent pandas, ns before).
    ts_utc = ((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    cols = [summary_df[c].to_numpy(dtype=float) for c in RUN_COLUMNS]
    return (ts_utc, *cols)


def magnetic_directions(ts_utc: np.ndarray, wd: np.ndarray, metadata) -> np.ndarray:
    """Each slot's wind direction against local magnetic north: the
    summary's reported ``wd`` less the ``[Site] magnetic_offset`` in force at
    the slot, read from the store's ``SlotMetadata``.

    The frame of the sectors (``PlanarFitConfig.sector_frame``) and of the
    direction the tilt step bins a slot by, ``res.tu["WD_MAG"]``. The two
    differ by float rounding only (``WD`` is ``wd + (offset + declination)``,
    ``WD_MAG`` is ``wd + offset``). Where the declination is 0 the result is
    ``wd`` to the bit: ``x - 0.0`` is ``x`` and ``x % 360`` leaves ``[0, 360)``
    alone.
    """
    wd = np.asarray(wd, dtype=float)
    finite = np.isfinite(wd)
    if not finite.any():
        return wd.copy()
    out = np.mod(wd - slot_declinations(ts_utc, metadata, finite), 360.0)
    # compute_wind_direction.wrap360: a small negative difference rounds to 360.
    out[out >= 360.0] = 0.0
    return out


def slot_declinations(ts_utc: np.ndarray, metadata, where=None) -> np.ndarray:
    """Each slot's ``[Site] magnetic_offset`` (the declination D, degrees,
    east positive: geographic = magnetic + D), the one in force at the slot
    in the store's ``SlotMetadata``; 0 where ``where`` (a mask over the
    slots, all of them by default) is False."""
    from fluxit.metadata import build_md_struct
    from fluxit.steps.raw.compute_wind_direction import site_magnetic_offset

    ts_utc = np.asarray(ts_utc)
    out = np.zeros(ts_utc.shape, dtype=float)
    pick = np.ones(ts_utc.shape, dtype=bool) if where is None else np.asarray(where, dtype=bool)
    declination: dict[int, float] = {}
    for i in np.flatnonzero(pick):
        k = metadata.state_index_at(int(ts_utc[i]))
        if k not in declination:
            declination[k] = site_magnetic_offset(build_md_struct(metadata.state(k)))
        out[i] = declination[k]
    return out


def sector_directions(ts_utc: np.ndarray, wd: np.ndarray, metadata, frame: str) -> np.ndarray:
    """Each slot's wind direction in the sector ``frame``: the summary's
    reported (geographic) ``wd`` as it is under ``geographic``, less the
    declination under ``magnetic`` (``magnetic_directions``). The tilt step
    takes the same direction (``correct_anemometer_tilt._sector_direction``)."""
    if frame == "geographic":
        return np.asarray(wd, dtype=float).copy()
    if frame != "magnetic":
        raise ValueError(f"unknown planar-fit sector frame {frame!r}")
    return magnetic_directions(ts_utc, wd, metadata)


# ─────────────────────────────────────────────────────────────────────
# JSON
# ─────────────────────────────────────────────────────────────────────

def write_planar_fit(result: PlanarFitResult, path: Path, *,
                     reduction: dict | None = None) -> None:
    """Write the assessment. ``reduction`` is the signature of the reduction
    it was fitted on (``Manifest.reduction_for(seconds).signature``): with
    it, ``run`` sees that a plane was fitted on a reduction the store no
    longer holds -- another recipe or another averaging period -- and fits
    it again, as for the spectral and time-lag assessments (fluxit-118)."""
    path = Path(path)
    doc = planar_fit_doc(result)
    if reduction:
        doc["reduction"] = reduction
    with atomic.written_beside(path) as tmp, open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    logger.info("Wrote planar-fit assessment to %s", path)


def planar_fit_doc(result: PlanarFitResult) -> dict:
    """The assessment as ``planar_fit_assessment.json`` holds it."""
    return {
        "version": _PLANAR_FIT_VERSION,
        "sonic": result.sonic,
        "config": asdict(result.config),
        "selection": result.selection,
        "periods": [
            {
                "start_utc": p.start_utc,
                "end_utc": p.end_utc,
                "reason": p.reason,
                "n_slots": p.n_slots,
                "edges": list(p.edges) if p.edges is not None else None,
                "sector_evidence": p.sector_evidence,
                "harmonics": p.harmonics,
                "wander": p.wander,
                "sectors": [
                    {
                        "sector": s.sector,
                        "from_deg": s.from_deg,
                        "to_deg": s.to_deg,
                        "n_candidates": s.n_candidates,
                        "unresolved_reason": s.unresolved_reason,
                        "fit": as_dict(s.fit) if s.fit is not None else None,
                    }
                    for s in p.sectors
                ],
            }
            for p in result.periods
        ],
    }


def read_planar_fit(path: Path) -> PlanarFitResult:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    version = int(doc.get("version", 1))
    if version > _PLANAR_FIT_VERSION:
        logger.warning("Planar-fit assessment version %d > expected %d; "
                       "some fields may be unrecognised.", version, _PLANAR_FIT_VERSION)
    cfg_doc = dict(doc.get("config") or {})
    # Written before 2026-11-09: the slots were binned by the geographic WD.
    cfg_doc.setdefault("sector_frame", "geographic")
    cfg = PlanarFitConfig(**{k: v for k, v in cfg_doc.items()
                             if k in PlanarFitConfig.__dataclass_fields__})
    periods = []
    for p in doc.get("periods") or []:
        sectors = tuple(
            SectorResult(
                sector=int(s["sector"]),
                fit=fit_from_dict(s["fit"]) if s.get("fit") is not None else None,
                n_candidates=int(s.get("n_candidates", 0)),
                unresolved_reason=s.get("unresolved_reason"),
                from_deg=s.get("from_deg"),
                to_deg=s.get("to_deg"),
            )
            for s in p.get("sectors") or []
        )
        periods.append(PeriodResult(
            start_utc=int(p["start_utc"]),
            end_utc=int(p["end_utc"]) if p.get("end_utc") is not None else None,
            reason=str(p.get("reason", "whole")),
            sectors=sectors,
            n_slots=int(p.get("n_slots", p.get("n_runs", 0))),   # n_runs: files before 2026-09-22
            edges=tuple(p["edges"]) if p.get("edges") is not None else None,
            sector_evidence=p.get("sector_evidence"),
            harmonics=p.get("harmonics"),
            wander=p.get("wander"),
        ))
    return PlanarFitResult(config=cfg, sonic=doc.get("sonic"),
                           periods=periods, selection=dict(doc.get("selection") or {}))

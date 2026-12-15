"""``fluxit assess changes``: the settings in, the assessment file out.

Mirrors :mod:`planar_fit_io`. The assessment is a JSON document with a
version, the configuration that produced it, and one section per quantity
searched; today the tilt (``planar_fit_detection.TiltModel``). Each section
holds the spans searched (the record cut at the timeline's splits and at
the breaks already confirmed) and, per span, the proposals with their
evidence, the refusals with their reasons, and every period's drift and
wander. Nothing in it is applied: the consumer of a confirmed change is the
assessment that fits per period (``planar_fit.period_breaks``).
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from fluxit import atomic
from fluxit.steps.flux.changes import ChangesConfig, search_spans, spans_from

logger = logging.getLogger("fluxit")

_CHANGES_VERSION = 1

CONFIG_PREFIX = "assess.changes."


def build_changes_config(cfg, *, utc_offset_s: int = 0) -> ChangesConfig:
    """``ChangesConfig`` from the project config; defaults where unset."""
    out = ChangesConfig(utc_offset_s=int(utc_offset_s))
    if cfg.get(CONFIG_PREFIX + "min_runs") not in (None, ""):
        raise ValueError(f"{CONFIG_PREFIX}min_runs was renamed min_slots (2026-09-22): a slot is "
                         "the averaging period, and a run is the command")
    for key in ("min_days", "min_slots", "max_periods", "clip", "k_sigma", "min_size",
                "penalty_scale", "max_passes"):
        val = cfg.get(CONFIG_PREFIX + key)
        if val is None or str(val).strip() == "":
            continue
        current = getattr(out, key)
        setattr(out, key, int(float(val)) if isinstance(current, int) else float(val))
    return out


def tilt_max_abs_w(cfg) -> float:
    """The search's own bound on |mean w| (``assess.changes.tilt_max_abs_w``,
    1 m/s): wide on purpose, since ``max_abs_w`` of the fit is a selection
    on the dependent variable that truncates a tilted sonic's strong winds."""
    val = cfg.get(CONFIG_PREFIX + "tilt_max_abs_w")
    return 1.0 if val is None or str(val).strip() == "" else float(val)


def tilt_changes(ts, u, v, w, *, pf_cfg, ch_cfg: ChangesConfig, cuts, max_abs_w: float) -> dict:
    """The tilt section: the search per span on the slots the planar fit's
    selection would use, but for ``|w|``, which takes the search's own
    bound."""
    from fluxit.steps.flux.planar_fit_assessment import _parse_utc
    from fluxit.steps.flux.planar_fit_detection import TiltModel

    ts = np.asarray(ts, np.int64)
    u = np.asarray(u, float); v = np.asarray(v, float); w = np.asarray(w, float)
    speed = np.hypot(u, v)
    use = (np.isfinite(u) & np.isfinite(v) & np.isfinite(w)
           & (speed >= pf_cfg.min_wind_speed) & (speed <= pf_cfg.max_wind_speed)
           & (np.abs(w) <= max_abs_w))
    lo, hi = _parse_utc(pf_cfg.start), _parse_utc(pf_cfg.end)
    if lo is not None:
        use &= ts >= lo
    if hi is not None:
        use &= ts < hi
    if use.sum() == 0:
        return {"model": "tilt", "unit": "deg", "n_slots": 0, "spans": [],
                "note": "no slots survive the selection"}
    ts_u, X, y = ts[use], np.column_stack((u[use], v[use])), w[use]
    spans = spans_from(int(ts_u.min()), int(ts_u.max()), cuts)
    return {"model": "tilt", "unit": "deg", "n_slots": int(use.sum()),
            "max_abs_w": float(max_abs_w),
            "spans": search_spans(ts_u, X, y, TiltModel(), ch_cfg, spans=spans)}


def timelag_changes(summary_df, *, tl_cfg, ch_cfg: ChangesConfig, cuts, open_paths=frozenset()) -> dict:
    """The time-lag section: per gas column of the reduction summary, the
    search on the slots that vote for the gas's window -- the time-lag
    assessment's own selection (``timelag_assessment.votes``: a peak found,
    when ``peaks_only``, and a flux above the gas's minimum) -- with the
    humidity model for a sorbing gas on a closed path."""
    from fluxit.columns import column_base, column_role_id
    from fluxit.species import is_sorbing, parse_species_form
    from fluxit.steps.flux.timelag_assessment import (
        COL_ACTUAL,
        dry_air_density,
        summary_epochs,
        timelag_columns,
        votes,
    )
    from fluxit.steps.flux.timelag_detection import detect_lag_changes, lag_step

    density = dry_air_density(summary_df)     # the whole reduction's, as the fit's
    df = summary_df
    if tl_cfg.start or tl_cfg.end:
        import pandas as pd
        t = pd.to_datetime(df["timestamp"])
        if tl_cfg.start:
            df = df[t >= pd.Timestamp(tl_cfg.start)]
        if tl_cfg.end:
            df = df[t < pd.Timestamp(tl_cfg.end)]
    ts = summary_epochs(df)
    rh = (np.asarray(df["rh"], float) if "rh" in df.columns else np.full(len(df), np.nan))
    columns = {}
    for col in timelag_columns(df):
        lag = np.asarray(df[COL_ACTUAL + col], float)
        ok = votes(df, col, tl_cfg, density)
        species, _form = parse_species_form(column_base(col))
        sorbing = is_sorbing(species) and column_role_id(col) not in open_paths
        with_rh = sorbing and np.isfinite(rh).any()
        if with_rh:
            ok &= np.isfinite(rh)
        entry = {"model": "timelag", "unit": "s", "humidity": bool(with_rh),
                 "n_slots": int(ok.sum()), "step_s": lag_step(lag[ok]) if ok.any() else 0.0}
        if ok.sum() == 0:
            entry.update({"spans": [], "note": "no peaks found"})
        else:
            spans = spans_from(int(ts[ok].min()), int(ts[ok].max()), cuts)
            out = []
            for start, end in spans:
                m = ok & (ts >= start) & ((ts < end) if end is not None else True)
                det = detect_lag_changes(ts[m], lag[m], rh[m] if with_rh else None, cfg=ch_cfg,
                                         sigma_floor=entry["step_s"])
                d = det.as_dict()
                d.update({"start_utc": int(start), "end_utc": None if end is None else int(end),
                          "n_slots": int(m.sum())})
                out.append(d)
            entry["spans"] = out
        columns[col] = entry
    return {"model": "timelag", "unit": "s", "columns": columns}


def write_changes(sections: dict[str, dict], ch_cfg: ChangesConfig, path: Path, *,
                  sonic: str | None, confirmed: dict[str, list] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"version": _CHANGES_VERSION, "sonic": sonic, "config": asdict(ch_cfg),
           "confirmed": confirmed or {}, "quantities": sections}
    with atomic.written_beside(path) as tmp, open(tmp, "w", encoding="utf-8") as f:
        json.dump(_plain(doc), f, indent=1, allow_nan=False)
    logger.info("Wrote the changes assessment to %s", path)


def _plain(x: Any):
    """Built-in types only, and ``null`` for a value the search could not
    compute (a direction-by-direction separation with no shared bin): a
    file with an unknown in it beats no file."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def read_changes(path: Path) -> dict:
    with open(Path(path), encoding="utf-8") as f:
        return json.load(f)


def describe(doc: dict) -> str:
    """A short human summary for the CLI."""

    def _fmt(t):
        return ("open" if t is None
                else datetime.fromtimestamp(int(t), tz=UTC).strftime("%Y-%m-%d %H:%M"))

    lines = [(f"Changes assessment (min_days {doc['config']['min_days']}, "
              f"k_sigma {doc['config']['k_sigma']:g})")]
    for name, q in doc["quantities"].items():
        if "columns" in q:
            for col, entry in q["columns"].items():
                _describe_quantity(f"{name} {col}", entry, lines)
        else:
            _describe_quantity(name, q, lines)
    return "\n".join(lines)


def _describe_quantity(name: str, q: dict, lines: list) -> None:

    def _fmt(t):
        return ("open" if t is None
                else datetime.fromtimestamp(int(t), tz=UTC).strftime("%Y-%m-%d %H:%M"))

    if True:
        lines.append(f"  {name}: {q['n_slots']} slot(s) searched" + (f"; {q['note']}" if q.get("note") else ""))
        for sp in q["spans"]:
            lines.append(f"    span {_fmt(sp['start_utc'])} -> {_fmt(sp['end_utc'])}: "
                         f"{len(sp['breaks'])} change(s) proposed, {len(sp['rejected'])} refused "
                         f"(tau {sp['tau']:.0f}, effective slots {sp['n_eff']:.0f})"
                         + (f"; {sp['note']}" if sp.get("note") else ""))
            for b in sp["breaks"]:
                lines.append(f"      proposed {b['date']}: {b.get('verdict', 'change')}, "
                             f"{b['size']:.2f} {b['unit']} apart (needs {b['threshold']:.2f})"
                             + (f", {b['sectorwise_size']:.2f} direction by direction"
                                if "sectorwise_size" in b else ""))
            for b in sp["rejected"]:
                lines.append(f"      refused {b['date']}: {b['reason']}")
            for seg in sp["segments"]:
                wd = seg.get("wander") or {}
                if wd.get("unstable") or (seg.get("drift") or {}).get("drifting"):
                    lines.append(f"      no stable value {_fmt(seg['start_utc'])} -> {_fmt(seg['end_utc'])}: "
                                 f"{wd.get('block_days', '')}-day blocks stray {wd.get('rms', float('nan')):.2f} "
                                 f"{q['unit']} rms")

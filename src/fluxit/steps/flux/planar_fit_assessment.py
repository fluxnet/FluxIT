"""Planar-fit assessment: the anemometer's tilt from a collection of slots.

Wilczak, Oncley & Stage (2001, Boundary-Layer Meteorol. 99:127-150) fit a
plane to the slot-mean wind vectors measured in the sonic's own frame,

    w_m = b0 + b1 * u_m + b2 * v_m                              (their eq. 39)

and take the plane's unit normal as the true vertical. Two angles then
describe the sonic's tilt for every slot in the collection, which is the
whole point: the double rotation re-derives a tilt from each slot's own
mean w, so its sampling error becomes a per-slot stress error, and it
cannot represent a non-zero lateral stress at all. The planar fit spends
that sampling error once, over hundreds of slots.

van Dijk, Moene & de Bruin (2004, ECPack report, section 3.6.4) add the
"no velocity bias" variant, a plane through the origin (b0 fixed at 0),
having found b0 an unreliable estimate of the sonic's w offset: it is an
extrapolation of the plane to u = v = 0, far from any data. They also warn
that a fixed plane over a long collection can be fooled by a setup that
drifts (fixtures, growing vegetation), and that the tilt may depend on
wind direction over heterogeneous terrain. Both warnings are knobs here:
the collection is split where the sonic's metadata changes and can be
bounded by a rolling window, and the fit can be done per wind sector.

This module is pure: arrays in, results out. Reading the reduction and
writing the assessment file live in :mod:`planar_fit_io`; applying the
rotation to a slot lives in ``steps.raw.correct_anemometer_tilt``.

Frame and conventions
---------------------
The slot means come from ``compute_wind_direction``: the sonic frame after
``adjust_anemometer_coordinates`` (axis conventions, north offset
resolved) and before any tilt correction. That is exactly the frame the
tilt step sees at process time, so a plane fitted here applies there.

The un-tilt matrix is Wilczak's P = R_y(beta) . R_x(alpha), whose third
row is the plane's unit normal (p31, p32, p33) = (-b1, -b2, 1) / D with
D = sqrt(1 + b1^2 + b2^2):

    sin(alpha) = -p32 / sqrt(p32^2 + p33^2)    rotation about the sonic x axis
    cos(alpha) =  p33 / sqrt(p32^2 + p33^2)
    sin(beta)  =  p31                          rotation about the new y axis
    cos(beta)  =  sqrt(p32^2 + p33^2)

The corrected wind is ``P . (u, v, w - b0)``: the offset comes off before
the rotation. A third, per-slot rotation about the new vertical then aligns
u with the slot's mean wind, as in the double rotation.
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

import numpy as np

logger = logging.getLogger("fluxit")


# ─────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────

@dataclass
class PlanarFitConfig:
    """The knobs, all under ``raw.correct_anemometer_tilt.planar_fit.*``.

    They are read by both ``fluxit assess planar-fit`` and the tilt step,
    so one setting drives the fit and its application.
    """

    # The plane. ``intercept = False`` is the "no velocity bias" variant
    # (van Dijk et al. 2004; EddyPro rot_meth = 4): the plane passes through
    # the origin because any w offset is assumed calibrated out.
    intercept: bool = True

    # Wind sectors, equal width, clockwise from north (``sector_frame``) plus
    # ``sector_offset_deg``. One sector means one plane for all directions.
    n_sectors: int = 1
    sector_offset_deg: float = 0.0
    # The north every sector angle is measured from: the offset, the edges
    # given or detected, the spans written. The project's
    # ``planar_fit.sector_frame`` (DESIGN.md D16): ``magnetic`` (default, like
    # every other angle a user enters), a slot placed by its magnetic
    # direction (``WD_MAG``, the reported ``WD`` less ``[Site]
    # magnetic_offset``); or ``geographic``, angles read off a map, a slot
    # placed by ``WD``. An assessment written before 2026-11-09 has no such
    # field: it binned the slots by ``WD`` and reads as ``geographic``.
    sector_frame: str = "magnetic"
    # 1-based sector numbers whose slots are ignored (EddyPro's unchecked
    # sectors): an obstructed direction should not shape the plane.
    exclude_sectors: list[int] = field(default_factory=list)

    # Slot selection. Slow winds have large, meaningless attack angles;
    # a large |mean w| is not a tilt but an event (or a bad slot); a very
    # fast slot is a bad one (EddyPro caps at 20 m/s, hard-coded).
    min_wind_speed: float = 0.5      # m/s, horizontal, sonic frame
    max_wind_speed: float = 20.0     # m/s, horizontal
    max_abs_w: float = 0.35          # m/s, |slot-mean w| in the sonic frame
    # Fewer slots than this in a (period, sector) leaves it unresolved.
    min_slots: int = 30
    # Optional one-pass outlier rejection: refit once without slots whose
    # residual exceeds this many residual standard deviations. 0 = off.
    outlier_sigma: float = 0.0

    # Periods. ``timeline`` splits the record wherever the sonic's metadata
    # changes (a moved or swapped sonic is a new plane); ``whole`` fits one
    # plane per sector for the entire record. A rolling window bounds the
    # collection on top of either: ``window_days`` per fit, advanced by
    # ``step_days``; 0 disables. Windows never straddle a timeline split.
    periods: str = "timeline"        # timeline | whole
    window_days: float = 0.0
    step_days: float = 0.0
    # Optional bounds (ISO 8601, UTC) on the slots that feed the fit.
    start: str | None = None
    end: str | None = None

    # Where the sector boundaries are. ``equal``: ``n_sectors`` of one width
    # (EddyPro's, and the default). ``edges``: the boundaries in
    # ``sector_edges``, degrees clockwise from magnetic north, unequal widths
    # allowed.
    # ``detected``: placed per period where the plane changes with direction
    # (``planar_fit_detection.detect_sectors``), by merging bins of
    # ``sector_bin_deg`` into sectors no narrower than ``sector_min_width_deg``
    # that each hold ``min_slots``. ``continuous``: no sectors; the tilt is a
    # function of wind direction (harmonics up to ``harmonics_max``, the
    # order chosen by the data; ``planar_fit_detection.fit_harmonics``) and
    # each slot is rotated with the tangent plane at its own mean wind.
    sectors: str = "equal"           # equal | edges | detected | continuous
    sector_edges: list[float] = field(default_factory=list)
    sector_bin_deg: float = 10.0
    sector_min_width_deg: float = 30.0
    harmonics_max: int = 3

    # The plane of each (period, sector). ``robust`` refits with iterative
    # trimming at ``robust_clip`` robust standard deviations: winter records
    # hold slots of spurious mean w that ``max_abs_w`` only partly removes.
    # Off by default: ordinary least squares is what EddyPro and ECPack fit.
    robust: bool = False
    robust_clip: float = 3.5

    # Days on which the user says the plane changed: what ``fluxit assess
    # changes`` proposed and the user confirmed, or what a field log says
    # and the metadata timeline cannot (a re-levelling changes no key). A
    # processing choice, not metadata: it cuts the periods here and touches
    # nothing in the store. ISO dates are local standard midnight; a full
    # timestamp is UTC.
    period_breaks: list[str] = field(default_factory=list)

    def sector_width(self) -> float:
        return 360.0 / max(1, int(self.n_sectors))


# ─────────────────────────────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PlaneFit:
    """One fitted plane, with the rotation it implies."""

    b0: float                    # w offset [m/s]; 0 when intercept is off
    b1: float
    b2: float
    n: int                       # slots used
    rmse: float                  # residual std of w about the plane [m/s]
    r2: float                    # fraction of var(w) explained by the plane
    alpha_deg: float             # rotation about the sonic x axis (roll)
    beta_deg: float              # rotation about the new y axis (pitch)
    tilt_deg: float              # angle between sonic w axis and the normal
    tilt_azimuth_deg: float      # direction of the normal in the sonic uv plane,
                                 # counter-clockwise from +u (NCAR convention)
    matrix: tuple                # P as three rows of three floats
    n_trimmed: int = 0           # slots the robust fit dropped; 0 for least squares

    @property
    def P(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=float)


@dataclass(frozen=True)
class SectorResult:
    sector: int                  # 0-based
    fit: PlaneFit | None
    n_candidates: int            # slots in the sector after selection
    unresolved_reason: str | None = None
    from_deg: float | None = None    # the sector's span, clockwise from north;
    to_deg: float | None = None      # None for equal sectors (the config says)

    @property
    def resolved(self) -> bool:
        return self.fit is not None


@dataclass(frozen=True)
class PeriodResult:
    start_utc: int               # inclusive
    end_utc: int | None          # exclusive; None = open-ended
    reason: str                  # timeline | window | whole
    sectors: tuple               # SectorResult, one per sector
    n_slots: int                 # slots in the period after selection
    # Sector boundaries of this period, ascending degrees clockwise from
    # north, when they are not the config's equal ones: () is one sector.
    edges: tuple | None = None
    sector_evidence: dict | None = None   # why the detected edges are there
    # The continuous fit of this period (``sectors = continuous``): the
    # harmonics, their evidence, and no sectors at all.
    harmonics: dict | None = None
    # How far the period's 14-day blocks stray from its all-direction plane
    # (``changes.wander``): a period whose blocks stray a degree or more has
    # no stable plane, and says so.
    wander: dict | None = None

    def sector_index(self, wd_deg: float, cfg: PlanarFitConfig) -> int:
        """The 0-based sector of a wind direction in this period."""
        if self.edges is None:
            return sector_of(wd_deg, cfg)
        from fluxit.steps.flux.planar_fit_detection import sector_index
        return sector_index(wd_deg, self.edges)

    def sector(self, k: int) -> SectorResult | None:
        for s in self.sectors:
            if s.sector == k:
                return s
        return None


@dataclass
class PlanarFitResult:
    config: PlanarFitConfig
    sonic: str | None            # instrument handle the slots came from
    periods: list
    selection: dict              # counts: total, used, and why slots dropped
    def period_at(self, ts_utc: int) -> PeriodResult | None:
        """The period whose half-open span holds ``ts_utc``."""
        for p in self.periods:
            if p.start_utc <= ts_utc and (p.end_utc is None or ts_utc < p.end_utc):
                return p
        return None


# ─────────────────────────────────────────────────────────────────────
# The fit
# ─────────────────────────────────────────────────────────────────────

def fit_plane(u: np.ndarray, v: np.ndarray, w: np.ndarray, *,
              intercept: bool = True) -> tuple[float, float, float]:
    """Least-squares plane ``w = b0 + b1 u + b2 v`` through the slot means.

    Solves Wilczak's normal equations (their eq. 40; van Dijk eq. 3.40 and,
    for the no-bias plane, 3.46). Returns ``(b0, b1, b2)``; ``b0`` is 0.0
    when ``intercept`` is off.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    w = np.asarray(w, dtype=float)
    if u.size < 3:
        raise ValueError("a plane needs at least three slot means")
    if intercept:
        A = np.column_stack((np.ones_like(u), u, v))
    else:
        A = np.column_stack((u, v))
    coef, *_ = np.linalg.lstsq(A, w, rcond=None)
    if intercept:
        b0, b1, b2 = (float(c) for c in coef)
    else:
        b0, (b1, b2) = 0.0, (float(c) for c in coef)
    return b0, b1, b2


def plane_rotation(b1: float, b2: float) -> tuple[float, float, np.ndarray]:
    """Tilt angles and the un-tilt matrix P for a plane with slopes b1, b2.

    Returns ``(alpha_rad, beta_rad, P)`` with P's third row the plane's unit
    normal, so that ``P @ (u, v, w - b0)`` has its third component along
    the true vertical.
    """
    D = math.sqrt(1.0 + b1 * b1 + b2 * b2)
    p31, p32, p33 = -b1 / D, -b2 / D, 1.0 / D
    h = math.sqrt(p32 * p32 + p33 * p33)
    sin_a, cos_a = -p32 / h, p33 / h
    sin_b, cos_b = p31, h
    R_x = np.array([[1.0, 0.0, 0.0],
                    [0.0, cos_a, sin_a],
                    [0.0, -sin_a, cos_a]])
    R_y = np.array([[cos_b, 0.0, -sin_b],
                    [0.0, 1.0, 0.0],
                    [sin_b, 0.0, cos_b]])
    P = R_y @ R_x
    return math.atan2(sin_a, cos_a), math.atan2(sin_b, cos_b), P


def apply_plane(P: np.ndarray, b0: float,
                u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``P . (u, v, w - b0)`` for arrays of samples; returns (n, 3)."""
    vecs = np.column_stack((np.asarray(u, float), np.asarray(v, float),
                            np.asarray(w, float) - b0))
    return vecs @ P.T


def yaw_angle_deg(u_mean: float, v_mean: float) -> float:
    """The per-slot third rotation, in the double rotation's convention.

    The angle by which ``R.from_euler('z', theta)`` turns the plane-corrected
    frame so its mean lateral wind vanishes; ``rotate_double_rotation`` uses
    the same construction, so ROT_YAW means one thing whichever method ran.
    """
    denom = math.hypot(u_mean, v_mean)
    if denom == 0.0:
        return 0.0
    theta = math.degrees(math.acos(max(-1.0, min(1.0, u_mean / denom))))
    if v_mean / denom > 0:
        theta = 360.0 - theta
    return theta


def _plane_fit(u, v, w, cfg: PlanarFitConfig) -> PlaneFit:
    return plane_fit_kept(u, v, w, cfg)[0]


def plane_fit_kept(u, v, w, cfg: PlanarFitConfig) -> tuple[PlaneFit, np.ndarray]:
    """The plane through a sector's slots, and which of them it was fitted
    to: the robust fit and the outlier test trim some, and the mask says
    which (``fluxit.assess_api`` draws them apart)."""
    u = np.asarray(u, float); v = np.asarray(v, float); w = np.asarray(w, float)
    n_in = u.size
    used = np.arange(n_in)
    n_trimmed = 0
    if cfg.robust and u.size > 3:
        from fluxit.steps.flux.planar_fit_detection import robust_plane
        keep = robust_plane(u, v, w, clip=cfg.robust_clip).keep
        n_trimmed = int((~keep).sum())
        u, v, w, used = u[keep], v[keep], w[keep], used[keep]
    b0, b1, b2 = fit_plane(u, v, w, intercept=cfg.intercept)
    if cfg.outlier_sigma > 0 and u.size > 3:
        resid = w - (b0 + b1 * u + b2 * v)
        sigma = float(np.std(resid, ddof=1))
        keep = np.abs(resid) <= cfg.outlier_sigma * sigma if sigma > 0 else np.ones_like(resid, bool)
        if keep.sum() >= 3 and keep.sum() < u.size:
            u, v, w, used = u[keep], v[keep], w[keep], used[keep]
            b0, b1, b2 = fit_plane(u, v, w, intercept=cfg.intercept)
    resid = w - (b0 + b1 * u + b2 * v)
    dof = max(1, u.size - (3 if cfg.intercept else 2))
    rmse = float(math.sqrt(float(np.sum(resid * resid)) / dof))
    ss_tot = float(np.sum((w - np.mean(w)) ** 2))
    r2 = 1.0 - float(np.sum(resid * resid)) / ss_tot if ss_tot > 0 else 0.0

    alpha, beta, P = plane_rotation(b1, b2)
    tilt = math.atan(math.hypot(b1, b2))
    tilt_az = math.atan2(-b2, -b1) if (b1 or b2) else 0.0
    fit = PlaneFit(
        b0=b0, b1=b1, b2=b2, n=int(u.size), rmse=rmse, r2=r2,
        alpha_deg=math.degrees(alpha), beta_deg=math.degrees(beta),
        tilt_deg=math.degrees(tilt), tilt_azimuth_deg=math.degrees(tilt_az) % 360.0,
        matrix=tuple(tuple(float(x) for x in row) for row in P),
        n_trimmed=n_trimmed,
    )
    kept = np.zeros(n_in, bool)
    kept[used] = True
    return fit, kept


# ─────────────────────────────────────────────────────────────────────
# Sectors and periods
# ─────────────────────────────────────────────────────────────────────

def sector_of(wd_deg: float, cfg: PlanarFitConfig) -> int:
    """0-based sector for a wind direction in the frame of ``cfg.sector_frame``
    (the magnetic one); 0 when one sector."""
    n = max(1, int(cfg.n_sectors))
    if n == 1:
        return 0
    rel = (float(wd_deg) - float(cfg.sector_offset_deg)) % 360.0
    return min(n - 1, int(rel // cfg.sector_width()))


def build_periods(t_first: int, t_last: int, *,
                  cfg: PlanarFitConfig,
                  splits: Iterable[int] = (),
                  confirmed: Iterable[int] = ()) -> list[tuple[int, int | None, str]]:
    """Half-open ``(start, end, reason)`` spans covering the record.

    ``splits`` are times at which the sonic's metadata changed (from
    ``timeline_transitions``), honoured under ``periods = timeline``;
    ``confirmed`` are the user's ``period_breaks``, honoured under either
    rule. A window never straddles a cut. With no window, each segment is
    one period, its reason ``timeline``, ``whole`` or ``confirmed``.
    """
    cuts = {int(s) for s in splits if t_first < int(s) <= t_last} \
        if cfg.periods == "timeline" else set()
    conf = {int(s) for s in confirmed if t_first < int(s) <= t_last}
    edges = [int(t_first), *sorted(cuts | conf), None]
    segments: list[tuple[int, int | None]] = [
        (edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    if cfg.window_days <= 0:
        # The reason names the rule, not the outcome: a timeline period
        # with no cut inside the record is still a timeline period.
        return [(a, b, "confirmed" if a in conf else cfg.periods) for a, b in segments]

    win = round(cfg.window_days * 86400)
    step = round((cfg.step_days or cfg.window_days) * 86400)
    out: list[tuple[int, int | None, str]] = []
    for a, b in segments:
        stop = b if b is not None else int(t_last) + 1
        t = a
        while t < stop:
            e = min(t + win, stop)
            out.append((t, e if (b is not None or e <= t_last) else None, "window"))
            t += step
    return out


# ─────────────────────────────────────────────────────────────────────
# The assessment
# ─────────────────────────────────────────────────────────────────────

def _parse_utc(s: str | None) -> int | None:
    if not s:
        return None
    import pandas as pd
    ts = pd.Timestamp(str(s).replace("T", " ").replace("Z", ""))
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp())


def planar_fit_assessment(ts_utc: np.ndarray, u: np.ndarray, v: np.ndarray,
                          w: np.ndarray, wd: np.ndarray, *,
                          cfg: PlanarFitConfig,
                          splits: Iterable[int] = (),
                          sonic: str | None = None,
                          utc_offset_s: int = 0) -> PlanarFitResult:
    """Fit the planes: one per (period, sector) that has enough slots.

    Inputs are per-slot arrays: UTC epoch, the slot-mean wind vector in the
    sonic frame, and the wind direction in the frame of ``cfg.sector_frame``
    (for the sector): ``planar_fit_io.sector_directions``.
    Slots with a missing component are dropped before anything else.
    ``utc_offset_s`` is the site's local standard time: a ``period_breaks``
    date is that day's local midnight.
    """
    ts = np.asarray(ts_utc, dtype=np.int64)
    u = np.asarray(u, float); v = np.asarray(v, float)
    w = np.asarray(w, float); wd = np.asarray(wd, float)
    n_total = int(ts.size)

    fixed_edges = _fixed_edges(cfg)
    by_sector = cfg.sectors == "detected" or (fixed_edges is not None and len(fixed_edges) > 1) \
        or (cfg.sectors == "equal" and cfg.n_sectors > 1)
    if cfg.sectors != "equal" and cfg.exclude_sectors:
        raise ValueError("exclude_sectors numbers equal sectors; with sectors = "
                         f"{cfg.sectors} there are none to number")
    finite = np.isfinite(u) & np.isfinite(v) & np.isfinite(w)
    if by_sector:
        finite &= np.isfinite(wd)
    counts: dict[str, int] = {"total": n_total, "missing": int((~finite).sum())}

    speed = np.hypot(u, v)
    slow = finite & (speed < cfg.min_wind_speed)
    fast = finite & ~slow & (speed > cfg.max_wind_speed)
    steep = finite & ~slow & ~fast & (np.abs(w) > cfg.max_abs_w)
    counts["low_wind"] = int(slow.sum())
    counts["high_wind"] = int(fast.sum())
    counts["large_w"] = int(steep.sum())
    keep = finite & ~slow & ~fast & ~steep

    lo, hi = _parse_utc(cfg.start), _parse_utc(cfg.end)
    outside = np.zeros_like(keep)
    if lo is not None:
        outside |= ts < lo
    if hi is not None:
        outside |= ts >= hi
    counts["outside_window"] = int((keep & outside).sum())
    keep &= ~outside

    sectors = np.array([sector_of(x, cfg) if np.isfinite(x) else -1 for x in wd]) \
        if cfg.sectors == "equal" else np.zeros(wd.size, dtype=int)
    excluded = np.zeros_like(keep)
    for k in cfg.exclude_sectors:
        excluded |= sectors == (int(k) - 1)
    counts["excluded_sector"] = int((keep & excluded).sum())
    keep &= ~excluded
    counts["used"] = int(keep.sum())

    if keep.sum() == 0:
        logger.warning("Planar fit: no slots survive selection (%s).", counts)
        return PlanarFitResult(config=cfg, sonic=sonic, periods=[], selection=counts)

    t_first, t_last = int(ts[keep].min()), int(ts[keep].max())
    confirmed = [parse_break(b, utc_offset_s) for b in cfg.period_breaks]
    periods: list[PeriodResult] = []
    for start, end, reason in build_periods(t_first, t_last, cfg=cfg, splits=splits,
                                            confirmed=confirmed):
        in_p = keep & (ts >= start) & ((ts < end) if end is not None else True)
        if cfg.sectors == "continuous":
            periods.append(_continuous_period(ts, u, v, w, in_p, start, end, reason, cfg,
                                              utc_offset_s))
            continue
        edges, evidence, spans = fixed_edges, None, None
        if cfg.sectors == "detected" and in_p.sum() >= 3:
            edges, evidence = _detected_edges(ts[in_p], u[in_p], v[in_p], w[in_p], wd[in_p], cfg)
        if edges is not None:
            from fluxit.steps.flux.planar_fit_detection import sector_index
            sectors = np.array([sector_index(x, edges) if np.isfinite(x) else -1 for x in wd])
            spans = [(edges[k], edges[(k + 1) % len(edges)]) for k in range(len(edges))] \
                or [(0.0, 360.0)]
        n_sec = len(spans) if spans is not None else max(1, int(cfg.n_sectors))
        sector_results = []
        for k in range(n_sec):
            m = in_p & (sectors == k) if n_sec > 1 else in_p
            n_k = int(m.sum())
            span = {"from_deg": spans[k][0], "to_deg": spans[k][1]} if spans else {}
            if (k + 1) in cfg.exclude_sectors:
                sector_results.append(SectorResult(k, None, n_k, "excluded", **span))
                continue
            if n_k < max(3, int(cfg.min_slots)):
                sector_results.append(SectorResult(
                    k, None, n_k, f"{n_k} slots, fewer than min_slots = {cfg.min_slots}", **span))
                continue
            try:
                fit = _plane_fit(u[m], v[m], w[m], cfg)
            except (ValueError, np.linalg.LinAlgError) as exc:
                sector_results.append(SectorResult(k, None, n_k, f"fit failed: {exc}", **span))
                continue
            sector_results.append(SectorResult(k, fit, n_k, **span))
        periods.append(PeriodResult(start_utc=start, end_utc=end, reason=reason,
                                    sectors=tuple(sector_results),
                                    n_slots=int(in_p.sum()),
                                    edges=tuple(edges) if edges is not None else None,
                                    sector_evidence=evidence,
                                    wander=_period_wander(ts, u, v, w, in_p, cfg, utc_offset_s)))

    n_res = sum(1 for p in periods for s in p.sectors if s.resolved)
    n_all = sum(len(p.sectors) for p in periods)
    logger.info("Planar fit: %d slot(s) used of %d; %d period(s); %d of %d "
                "(period, sector) planes resolved.",
                counts["used"], n_total, len(periods), n_res, n_all)
    return PlanarFitResult(config=cfg, sonic=sonic, periods=periods, selection=counts)


WANDER_BLOCK_DAYS = 14


def parse_break(value: str, utc_offset_s: int) -> int:
    """A ``period_breaks`` entry as a UTC epoch: a bare date is that day's
    local standard midnight, anything longer is parsed as UTC."""
    text = str(value).strip()
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2})?)Z?)?", text)
    if not m:
        raise ValueError(f"period_breaks: {value!r} is not an ISO date (2023-04-16) or "
                         "timestamp (2023-04-16T12:00:00)")
    d = date.fromisoformat(m.group(1))
    if m.group(2) is None:
        return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()) - int(utc_offset_s)
    hh, mm, *ss = (int(x) for x in m.group(2).split(":"))
    return int(datetime(d.year, d.month, d.day, hh, mm, ss[0] if ss else 0, tzinfo=UTC).timestamp())


def _period_wander(ts, u, v, w, in_p, cfg: PlanarFitConfig, utc_offset_s: int) -> dict | None:
    """The wander of a period's all-direction plane over its 14-day blocks
    (``changes.wander``), on the slots the fit uses; None when the period
    is too short to hold three blocks."""
    from fluxit.steps.flux.changes import DAY, ChangesConfig, wander, wander_verdict
    from fluxit.steps.flux.planar_fit_detection import TiltModel, robust_plane

    idx = np.flatnonzero(in_p)
    if idx.size < 3 * 150:
        return None
    uu, vv, ww = u[idx], v[idx], w[idx]
    keep = robust_plane(uu, vv, ww, clip=cfg.robust_clip).keep
    uu, vv, ww, tt = uu[keep], vv[keep], ww[keep], ts[idx][keep]
    model = TiltModel()
    X = np.column_stack((uu, vv))
    out = wander((tt + utc_offset_s) / DAY, model.design(X), X, ww, model,
                 block_days=WANDER_BLOCK_DAYS)
    return wander_verdict(out, model, ChangesConfig().k_sigma)


def _fixed_edges(cfg: PlanarFitConfig) -> list[float] | None:
    """The boundaries of ``sectors = edges``; None when the sectors are the
    equal ones or are detected per period."""
    if cfg.sectors != "edges":
        return None
    edges = sorted(float(x) % 360.0 for x in cfg.sector_edges)
    if len(edges) == 1 or len(set(edges)) != len(edges):
        raise ValueError("sector_edges needs two or more distinct boundaries "
                         "(none at all is one sector)")
    return edges


def _continuous_period(ts, u, v, w, in_p, start, end, reason, cfg: PlanarFitConfig,
                       utc_offset_s: int = 0) -> PeriodResult:
    """One period under ``sectors = continuous``: the harmonics of the
    period, or none with the reason, and no sectors."""
    from fluxit.steps.flux.changes import DAY
    from fluxit.steps.flux.planar_fit_detection import (
        fit_harmonics,
        robust_plane,
        score_inflation,
    )
    n = int(in_p.sum())
    harmonics = None
    if n >= max(3, int(cfg.min_slots)):
        fit = robust_plane(u[in_p], v[in_p], w[in_p], clip=cfg.robust_clip)
        resid = w[in_p] - (fit.b[0] + fit.b[1] * u[in_p] + fit.b[2] * v[in_p])
        tau = score_inflation(ts[in_p], u[in_p], v[in_p], resid, fit.keep,
                              bandwidth_s=WANDER_BLOCK_DAYS * DAY)
        try:
            harmonics = fit_harmonics(u[in_p], v[in_p], w[in_p], k_max=int(cfg.harmonics_max),
                                      tau=tau, intercept=cfg.intercept,
                                      clip=cfg.robust_clip if cfg.robust else None,
                                      min_slots=int(cfg.min_slots))
        except (ValueError, np.linalg.LinAlgError) as exc:
            harmonics = {"unresolved_reason": f"fit failed: {exc}"}
    else:
        harmonics = {"unresolved_reason": f"{n} slots, fewer than min_slots = {cfg.min_slots}"}
    return PeriodResult(start_utc=start, end_utc=end, reason=reason, sectors=(),
                        n_slots=n, edges=(), harmonics=harmonics,
                        wander=_period_wander(ts, u, v, w, in_p, cfg, utc_offset_s))


def _detected_edges(ts, u, v, w, wd, cfg: PlanarFitConfig):
    from fluxit.steps.flux.changes import DAY
    from fluxit.steps.flux.planar_fit_detection import (
        SectorDetectionConfig,
        detect_sectors,
        robust_plane,
        score_inflation,
    )
    fit = robust_plane(u, v, w, clip=cfg.robust_clip)
    resid = w - (fit.b[0] + fit.b[1] * u + fit.b[2] * v)
    tau = score_inflation(ts, u, v, resid, fit.keep, bandwidth_s=WANDER_BLOCK_DAYS * DAY)
    det = detect_sectors(wd, u, v, w, tau=tau, cfg=SectorDetectionConfig(
        bin_deg=cfg.sector_bin_deg, min_slots=int(cfg.min_slots),
        min_width_deg=cfg.sector_min_width_deg, clip=cfg.robust_clip))
    return list(det.edges), det.as_dict()


def nearest_resolved_sector(period: PeriodResult, k: int) -> SectorResult | None:
    """The resolved sector angularly closest to sector ``k`` (EddyPro's
    "use the neighbouring sector" fallback), or None if none resolved."""
    n = len(period.sectors)
    here = period.sector(k)

    def centre(s):
        return (s.from_deg + ((s.to_deg - s.from_deg) % 360.0 or 360.0) / 2.0) % 360.0

    best, best_d = None, None
    for s in period.sectors:
        if not s.resolved:
            continue
        if here is not None and here.from_deg is not None and s.from_deg is not None:
            d = abs(centre(s) - centre(here)) % 360.0       # unequal widths: by angle
            d = min(d, 360.0 - d)
        else:
            d = abs(s.sector - k)
            d = min(d, n - d)
        if best is None or d < best_d:
            best, best_d = s, d
    return best


def describe(result: PlanarFitResult) -> str:
    """A short human summary for the CLI."""
    lines = [(f"Planar fit ({'with' if result.config.intercept else 'no'} w offset), "
              f"{result.config.n_sectors} sector(s); slots used {result.selection.get('used', 0)} "
              f"of {result.selection.get('total', 0)}")]
    drop = {k: v for k, v in result.selection.items()
            if k not in {"total", "used"} and v}
    if drop:
        lines.append("  dropped: " + ", ".join(f"{k} {v}" for k, v in drop.items()))

    def _fmt(t):
        return ("open" if t is None
                else datetime.fromtimestamp(int(t), tz=UTC).strftime("%Y-%m-%d %H:%M"))

    for p in result.periods:
        lines.append(f"  period {_fmt(p.start_utc)} -> {_fmt(p.end_utc)} ({p.reason}), "
                     f"{p.n_slots} slot(s)")
        if p.wander and p.wander.get("unstable"):
            lines.append(f"    no stable plane: its {p.wander['block_days']}-day blocks stray "
                         f"{p.wander['rms']:.1f} deg rms from the period's plane; consider window_days")
        h = p.harmonics
        if h is not None:
            if "unresolved_reason" in h:
                lines.append(f"    continuous: unresolved ({h['unresolved_reason']})")
            else:
                terms = ", ".join(f"{e['term']} {e['amplitude_deg']:.2f} deg" for e in h["evidence"])
                lines.append(f"    continuous: n={h['n']} b0={h['b0']:+.4f} K={h['k']}"
                             f"{' + cone' if h['cone'] else ''} rmse={h['rmse']:.3f} m/s; {terms}"
                             + (f" trimmed={h['n_trimmed']}" if h["n_trimmed"] else ""))
        for s in p.sectors:
            if s.fit is None:
                lines.append(f"    sector {s.sector + 1}: unresolved ({s.unresolved_reason})")
            else:
                f = s.fit
                span = "" if s.from_deg is None else f" [{s.from_deg:g}-{s.to_deg:g} deg]"
                lines.append(f"    sector {s.sector + 1}{span}: n={f.n} b0={f.b0:+.4f} "
                             f"pitch={f.beta_deg:+.2f} deg roll={f.alpha_deg:+.2f} deg "
                             f"tilt={f.tilt_deg:.2f} deg rmse={f.rmse:.3f} m/s r2={f.r2:.2f}"
                             + (f" trimmed={f.n_trimmed}" if f.n_trimmed else ""))
    return "\n".join(lines)


def as_dict(fit: PlaneFit) -> dict[str, Any]:
    return {"b0": fit.b0, "b1": fit.b1, "b2": fit.b2, "n": fit.n,
            "rmse": fit.rmse, "r2": fit.r2,
            "alpha_deg": fit.alpha_deg, "beta_deg": fit.beta_deg,
            "tilt_deg": fit.tilt_deg, "tilt_azimuth_deg": fit.tilt_azimuth_deg,
            "matrix": [list(r) for r in fit.matrix], "n_trimmed": fit.n_trimmed}


def fit_from_dict(d: dict[str, Any]) -> PlaneFit:
    return PlaneFit(
        b0=float(d["b0"]), b1=float(d["b1"]), b2=float(d["b2"]), n=int(d["n"]),
        rmse=float(d["rmse"]), r2=float(d["r2"]),
        alpha_deg=float(d["alpha_deg"]), beta_deg=float(d["beta_deg"]),
        tilt_deg=float(d["tilt_deg"]), tilt_azimuth_deg=float(d["tilt_azimuth_deg"]),
        matrix=tuple(tuple(float(x) for x in row) for row in d["matrix"]),
        n_trimmed=int(d.get("n_trimmed", 0)),
    )

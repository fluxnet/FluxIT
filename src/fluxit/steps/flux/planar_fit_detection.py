"""The planar fit's own detections: where the plane changes with direction,
and the tilt model of ``fluxit assess changes``.

The planar fit presumes one mounting and one streamline plane per
collection. :mod:`planar_fit_assessment` cuts the record where the metadata
says the sonic changed and into equal wind sectors; this module supplies
what the data can add: the days on which the plane changed without anyone
writing it down (:class:`TiltModel`, searched by :mod:`changes`), the
directions at which it changes (:func:`detect_sectors`), and a tilt that is
a continuous function of direction (:func:`fit_harmonics`). Pure: arrays in,
results out.

The tilt model
--------------
``w = b0 + b1 u + b2 v`` per period; a separation of two planes is expressed
as pitch at the median wind speed; the verdict tells a change of the offset
(electronics, firmware, a swapped head) from a change of the tilt (a
re-levelling); and one test of its own: the change must hold direction by
direction. Over terrain that is not a plane the all-direction plane follows
the wind climatology, so a season of other winds looks like a new plane,
while a re-levelled sonic moves every direction's plane together.

Sectors
-------
Bottom-up merging of fine direction bins on the circle. Bins too thin to fit
(fewer than ``min_slots``, narrower than ``min_width_deg``) are merged into the
neighbour that costs least; then the cheapest adjacent pair is merged for as
long as that lowers the same effective-sample BIC. What is left are sectors
of unequal width, each with enough slots, with a boundary only where the data
pay for one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fluxit.steps.flux.changes import (
    ChangesConfig,
    _mad_sigma,
    _moments,
    _ols_rss,
    _rss,
    detect_changes,
    fit_separation,
    robust_lstsq,
)
from fluxit.steps.flux.changes import score_inflation as _score_inflation

# The search's configuration under its former name: the tilt was the first
# model, and its callers named the knobs after it.
PeriodDetectionConfig = ChangesConfig


# ─────────────────────────────────────────────────────────────────────
# The robust plane, and how far apart two planes are
# ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RobustFit:
    """A plane fitted with iterative trimming."""

    b: tuple                     # (b0, b1, b2)
    keep: np.ndarray             # the slots the final fit used
    sigma: float                 # robust residual scale of those slots [m/s]
    rss: float                   # their residual sum of squares
    n: int

    @property
    def rmse(self) -> float:
        return math.sqrt(self.rss / max(1, self.n - 3))


def _design(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones_like(u), u, v))


def robust_plane(u, v, w, *, clip: float = 3.5, max_iter: int = 8) -> RobustFit:
    """``w = b0 + b1 u + b2 v`` by least squares with iterative trimming
    (:func:`changes.robust_lstsq`)."""
    u = np.asarray(u, float); v = np.asarray(v, float); w = np.asarray(w, float)
    if u.size < 3:
        raise ValueError("a plane needs at least three slot means")
    b, keep, sigma, rss = robust_lstsq(_design(u, v), w, clip=clip, max_iter=max_iter)
    return RobustFit(b=tuple(float(x) for x in b), keep=keep, sigma=sigma, rss=rss,
                     n=int(keep.sum()))


def plane_separation(b_left, b_right, u, v) -> tuple[float, float]:
    """How far apart two planes are over the winds ``(u, v)``: the RMS of
    their difference, the offset included [m/s], and the pitch that amounts
    to at the median wind speed [degrees]."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    rms = fit_separation(b_left, b_right, _design(u, v))
    return rms, _as_pitch(rms, u, v)


def _as_pitch(rms: float, u, v) -> float:
    return math.degrees(math.atan2(rms, float(np.median(np.hypot(u, v)))))


def score_inflation(ts, u, v, resid, keep, *, bandwidth_s: float) -> float:
    """``tau`` of the plane's scores: :func:`changes.score_inflation` on the
    plane's design."""
    return _score_inflation(ts, _design(np.asarray(u, float), np.asarray(v, float)),
                            resid, keep, bandwidth_s=bandwidth_s)


# ─────────────────────────────────────────────────────────────────────
# The tilt model
# ─────────────────────────────────────────────────────────────────────

def sectorwise_separation(u_l, v_l, w_l, u_r, v_r, w_r, *, n_bins: int = 8,
                          min_slots: int = 60, clip: float = 3.5) -> tuple[float, float, int]:
    """The separation of two periods' planes measured direction by direction:
    a plane per direction bin on either side, their separation over the
    bin's own winds, combined over the bins by their slots, as ``(rms,
    degrees, bins)``. A bin's coefficients are poorly determined, its
    prediction over its own winds is not."""
    az_l = np.arctan2(v_l, u_l); az_r = np.arctan2(v_r, u_r)
    width = 2.0 * math.pi / n_bins
    k_l = np.floor((az_l + math.pi) / width).astype(int) % n_bins
    k_r = np.floor((az_r + math.pi) / width).astype(int) % n_bins
    num = den = 0.0
    used = 0
    speeds = []
    for k in range(n_bins):
        a, b = k_l == k, k_r == k
        if a.sum() < min_slots or b.sum() < min_slots:
            continue
        f_a = robust_plane(u_l[a], v_l[a], w_l[a], clip=clip)
        f_b = robust_plane(u_r[b], v_r[b], w_r[b], clip=clip)
        uu = np.concatenate((u_l[a], u_r[b])); vv = np.concatenate((v_l[a], v_r[b]))
        rms, _ = plane_separation(f_a.b, f_b.b, uu, vv)
        num += uu.size * rms * rms
        den += uu.size
        speeds.append(np.hypot(uu, vv))
        used += 1
    if used == 0:
        return float("nan"), float("nan"), 0
    rms = math.sqrt(num / den)
    speed = float(np.median(np.concatenate(speeds)))
    return rms, math.degrees(math.atan2(rms, speed)), used


class TiltModel:
    """``w = b0 + b1 u + b2 v``: the plane of the slot means (D10-D14)."""

    name = "tilt"
    unit = "deg"
    wander_size = 1.0            # one degree is about 7 % of the stress
    sigma_floor = 0.0            # a slot-mean w is not quantised
    min_size = 0.0               # and no change of the plane is too small in itself

    def design(self, X):
        return _design(X[:, 0], X[:, 1])

    def size(self, rms, X):
        return _as_pitch(rms, X[:, 0], X[:, 1])

    def submodels(self):
        return {"offset": [0], "tilt": [1, 2]}

    def describe_change(self, b_left, b_right, group_changes):
        """The offset's change with the tilt held common (what "the offset
        jumped by" means), and the angle between the two free planes'
        normals."""
        k_l = np.array([-b_left[1], -b_left[2], 1.0]); k_r = np.array([-b_right[1], -b_right[2], 1.0])
        cosang = float(k_l @ k_r / (np.linalg.norm(k_l) * np.linalg.norm(k_r)))
        offset = group_changes.get("offset", [float(b_right[0] - b_left[0])])[0]
        return {"offset_change": float(offset),
                "tilt_change_deg": math.degrees(math.acos(max(-1.0, min(1.0, cosang))))}

    def extra_tests(self, X_l, y_l, X_r, y_r, *, threshold, clip):
        _, deg, bins = sectorwise_separation(X_l[:, 0], X_l[:, 1], y_l, X_r[:, 0], X_r[:, 1], y_r,
                                             clip=clip)
        extra = {"sectorwise_size": deg, "sectorwise_bins": bins}
        if bins < 2:
            return [(False, ("the two periods share too few wind directions to compare them "
                            "direction by direction: a change of plane cannot be told from a "
                            "change of wind climatology"), extra)]
        if deg < threshold:
            return [(False, (f"direction by direction the planes are {deg:.2f} deg apart, under "
                            f"{threshold:.2f} deg: the all-direction plane moved with the wind "
                            "climatology, over terrain that is not a plane"), extra)]
        return [(True, "", extra)]


def detect_periods(ts_utc, u, v, w, *, cfg: ChangesConfig | None = None):
    """The days on which the plane of the slot means changed:
    :func:`changes.detect_changes` with the tilt model."""
    X = np.column_stack((np.asarray(u, float), np.asarray(v, float)))
    return detect_changes(ts_utc, X, w, TiltModel(), cfg=cfg)


# ─────────────────────────────────────────────────────────────────────
# The continuous planar fit: the tilt as harmonics of wind direction
# ─────────────────────────────────────────────────────────────────────
#
# A rigidly tilted sonic in a planar flow sees w = b0 + b1 u + b2 v, which
# against the wind's azimuth psi in the sonic frame is one harmonic scaled by
# the wind speed U:  w = b0 + U g(psi),  g = b1 cos psi + b2 sin psi.  The
# continuous fit lets g have more:
#
#     g(psi) = a0 + sum_k (a_k cos k psi + c_k sin k psi),   k = 1 .. K,
#
# linear in the coefficients (columns U cos k psi, U sin k psi), nested (K = 1
# without a0 IS the planar fit), K chosen by the same effective-sample BIC as
# the periods. a0 is a pitch that does not depend on direction, a cone: no
# rigid tilt makes one, a hill top or a self-distorting head does. The
# surface w = b0 + U g(psi) is homogeneous of degree one in (u, v), so the slot
# is rotated with the tangent plane at its own mean wind,
#
#     b1(psi) = g cos psi - g' sin psi,   b2(psi) = g sin psi + g' cos psi,
#
# the pitch from g and the roll from g'. Differentiation multiplies the k-th
# harmonic's noise by k: the roll is the fragile half, and the reason K is
# chosen by the data. Ross and Grant (2015, Atmos. Sci. Lett., 10.1002/asl.580)
# published a continuous planar fit with the tilt angle a continuous function
# of wind direction; only their abstract was available, and whether this is
# their formulation is not known.

def harmonic_design(u, v, k: int, cone: bool, intercept: bool = True) -> np.ndarray:
    """Columns: 1 (if ``intercept``), U (if ``cone``), then U cos j psi and
    U sin j psi for j = 1 .. k. The first harmonic's columns are u and v."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    U = np.hypot(u, v)
    psi = np.arctan2(v, u)
    cols = []
    if intercept:
        cols.append(np.ones_like(u))
    if cone:
        cols.append(U)
    for j in range(1, k + 1):
        cols.append(U * np.cos(j * psi))
        cols.append(U * np.sin(j * psi))
    return np.column_stack(cols)


def _unpack(coef, k, cone, intercept) -> dict:
    i = 0
    b0 = float(coef[i]) if intercept else 0.0
    i += int(intercept)
    a0 = float(coef[i]) if cone else 0.0
    i += int(cone)
    cos = [float(coef[i + 2 * j]) for j in range(k)]
    sin = [float(coef[i + 2 * j + 1]) for j in range(k)]
    return {"b0": b0, "a0": a0, "cos": cos, "sin": sin, "k": k, "cone": cone}


def fit_harmonics(u, v, w, *, k_max: int = 3, tau: float = 1.0, intercept: bool = True,
                  clip: float | None = None, min_slots: int = 30) -> dict:
    """The tilt as a function of wind direction, the order chosen by the data.

    Every candidate (``k`` = 1 .. ``k_max``, with and without the cone) is
    fitted on the same slots and compared by ``n_eff ln(RSS/n) + p ln(n_eff)``
    with ``n_eff = n / tau``. With ``clip`` the slots are screened once with the
    largest candidate (iterative trimming), so that a real dependence on
    direction is not taken for outliers. The result carries every candidate's
    BIC and, for the chosen model, what the BIC would lose without each
    harmonic and each harmonic's amplitude in degrees of pitch.
    """
    u = np.asarray(u, float); v = np.asarray(v, float); w = np.asarray(w, float)
    n_all = u.size
    if n_all < max(min_slots, 2 * k_max + 4):
        raise ValueError(f"{n_all} slots: too few for harmonics up to {k_max}")
    keep = np.ones(n_all, dtype=bool)
    if clip is not None:
        _, keep, _, _ = robust_lstsq(harmonic_design(u, v, k_max, True, intercept), w, clip=clip)
    n = int(keep.sum())
    n_eff = max(10.0, n / max(1.0, tau))
    cands = []
    for k in range(1, k_max + 1):
        for cone in (False, True):
            A = harmonic_design(u[keep], v[keep], k, cone, intercept)
            coef, *_ = np.linalg.lstsq(A, w[keep], rcond=None)
            rss = float(np.sum((w[keep] - A @ coef) ** 2))
            bic = n_eff * math.log(max(rss, 1e-300) / n) + A.shape[1] * math.log(n_eff)
            cands.append({"k": k, "cone": cone, "rss": rss, "bic": bic, "coef": coef})
    best = min(cands, key=lambda c: c["bic"])
    out = _unpack(best["coef"], best["k"], best["cone"], intercept)
    out.update({"n": n, "n_trimmed": int(n_all - n), "rss": best["rss"],
                "rmse": math.sqrt(best["rss"] / max(1, n - len(best["coef"]))),
                "tau": float(tau), "n_eff": float(n_eff), "intercept": intercept,
                "candidates": [{"k": c["k"], "cone": c["cone"], "bic": float(c["bic"] - best["bic"])}
                               for c in cands]})
    # what each term buys: the BIC of the chosen model against the same
    # model without that term (its columns dropped), and its size
    A = harmonic_design(u[keep], v[keep], best["k"], best["cone"], intercept)
    first = int(intercept) + int(best["cone"])
    terms = []
    if best["cone"]:
        terms.append(("cone", [int(intercept)], math.degrees(math.atan(abs(out["a0"])))))
    for j in range(best["k"]):
        amp = math.hypot(out["cos"][j], out["sin"][j])
        terms.append((f"harmonic {j + 1}", [first + 2 * j, first + 2 * j + 1],
                      math.degrees(math.atan(amp))))
    evidence = []
    for name, cols, amp_deg in terms:
        A_less = np.delete(A, cols, axis=1)
        rss_less = _ols_rss(A_less, w[keep]) if A_less.shape[1] else float(np.sum(w[keep] ** 2))
        d_bic = n_eff * math.log(max(rss_less, 1e-300) / max(best["rss"], 1e-300)) \
            - len(cols) * math.log(n_eff)
        evidence.append({"term": name, "amplitude_deg": amp_deg, "delta_bic_if_removed": float(d_bic)})
    out["evidence"] = evidence
    return out


def tangent_plane(h: dict, psi: float) -> tuple[float, float]:
    """The slopes ``(b1, b2)`` of the surface's tangent plane at the azimuth
    ``psi`` (radians, sonic frame): what the tilt step rotates a slot with.
    For ``k = 1`` without the cone they are the plane's own."""
    g = h["a0"]
    dg = 0.0
    for j, (a, c) in enumerate(zip(h["cos"], h["sin"]), start=1):
        g += a * math.cos(j * psi) + c * math.sin(j * psi)
        dg += j * (-a * math.sin(j * psi) + c * math.cos(j * psi))
    return g * math.cos(psi) - dg * math.sin(psi), g * math.sin(psi) + dg * math.cos(psi)


def surface_residual(h: dict, u, v, w) -> np.ndarray:
    """``w`` less the fitted surface at each slot's mean wind, along the
    tangent plane's normal: the mean w the continuous fit leaves in a slot."""
    u = np.asarray(u, float); v = np.asarray(v, float); w = np.asarray(w, float)
    out = np.empty(u.size)
    for i in range(u.size):
        b1, b2 = tangent_plane(h, math.atan2(v[i], u[i]))
        out[i] = (w[i] - h["b0"] - b1 * u[i] - b2 * v[i]) / math.sqrt(1.0 + b1 * b1 + b2 * b2)
    return out


# ─────────────────────────────────────────────────────────────────────
# Detected sectors
# ─────────────────────────────────────────────────────────────────────

@dataclass
class SectorDetectionConfig:
    bin_deg: float = 10.0
    min_slots: int = 30
    min_width_deg: float = 30.0
    clip: float = 3.5
    penalty_scale: float = 1.0
    spread_ratio: float = 2.0        # a bin this much noisier than the median is reported


@dataclass
class SectorDetection:
    edges: list = field(default_factory=list)        # degrees, ascending; [] = one sector
    boundaries: list = field(default_factory=list)   # the evidence on each edge
    obstruction_candidates: list = field(default_factory=list)
    series: dict = field(default_factory=dict)       # per fine bin, for a panel
    tau: float = 1.0
    n_eff: float = 0.0
    note: str = ""

    def as_dict(self) -> dict:
        return {"edges": self.edges, "boundaries": self.boundaries,
                "obstruction_candidates": self.obstruction_candidates,
                "series": self.series, "tau": self.tau, "n_eff": self.n_eff, "note": self.note}


def sector_index(wd_deg: float, edges) -> int:
    """The 0-based sector of a direction, for ascending ``edges`` in degrees:
    sector ``k`` runs from ``edges[k]`` to ``edges[k+1]``, the last one across
    north back to ``edges[0]``. No edges: one sector."""
    if not edges:
        return 0
    x = float(wd_deg) % 360.0
    k = int(np.searchsorted(np.asarray(edges, float), x, side="right")) - 1
    return k if k >= 0 else len(edges) - 1


def detect_sectors(wd_deg, u, v, w, *, tau: float = 1.0,
                   cfg: SectorDetectionConfig | None = None,
                   excluded: np.ndarray | None = None) -> SectorDetection:
    """Sector boundaries where the plane changes with direction.

    ``wd_deg`` is the direction the sectors are defined in (the slot's
    wind direction from the north of ``PlanarFitConfig.sector_frame``). ``excluded``
    marks slots of directions the user
    excluded: they shape nothing. ``tau`` is the variance inflation of the
    period (``score_inflation``), so that the BIC counts effective slots.
    """
    cfg = cfg or SectorDetectionConfig()
    out = SectorDetection(tau=float(tau))
    wd = np.asarray(wd_deg, float) % 360.0
    u = np.asarray(u, float); v = np.asarray(v, float); w = np.asarray(w, float)
    use = np.isfinite(wd) & np.isfinite(u) & np.isfinite(v) & np.isfinite(w)
    if excluded is not None:
        use &= ~np.asarray(excluded, bool)
    n_bins = max(2, round(360.0 / cfg.bin_deg))
    width = 360.0 / n_bins
    which = np.minimum(n_bins - 1, (wd // width).astype(int))

    # inliers against the most flexible model the data allow: the bin's own
    # robust plane where the bin can carry one, the all-direction one elsewhere
    whole = robust_plane(u[use], v[use], w[use], clip=cfg.clip)
    r0 = w - _design(u, v) @ np.asarray(whole.b)
    keep = np.zeros(u.size, dtype=bool)
    keep[np.flatnonzero(use)[whole.keep]] = True
    for k in range(n_bins):
        m = use & (which == k)
        if m.sum() >= max(cfg.min_slots, 30):
            f = robust_plane(u[m], v[m], r0[m], clip=cfg.clip)
            keep[m] = False
            keep[np.flatnonzero(m)[f.keep]] = True
    n_in = int(keep.sum())
    out.n_eff = n_eff = max(10.0, n_in / max(1.0, tau))
    if n_in < 2 * cfg.min_slots:
        out.note = f"{n_in} slots: too few for more than one sector"
        return out

    mom = _moments(_design(u, v), r0)
    sums = np.zeros((n_bins, 10))
    np.add.at(sums, which[keep], mom[keep])

    # groups of adjacent bins on the circle: (first bin, number of bins)
    groups = [(k, 1) for k in range(n_bins)]

    def g_sum(g):
        first, size = g
        return sums[[(first + i) % n_bins for i in range(size)]].sum(axis=0)

    def g_rss(m):
        return float(_rss(m, 3)) if m[0] >= 3 else 0.0

    def merge_cost(i):
        a, b = g_sum(groups[i]), g_sum(groups[(i + 1) % len(groups)])
        return g_rss(a + b) - g_rss(a) - g_rss(b)

    def thin(g):
        return g_sum(g)[0] < cfg.min_slots or g[1] * width < cfg.min_width_deg - 1e-9

    def merge(i):
        j = (i + 1) % len(groups)
        first, size = groups[i][0], groups[i][1] + groups[j][1]
        if j == 0:                                   # the pair that wraps across north
            groups[:] = [(first, size)] + groups[1:-1]
        else:
            groups[i:j + 1] = [(first, size)]

    # 1. what cannot stand alone joins the neighbour that costs least
    while len(groups) > 1:
        bad = [i for i, g in enumerate(groups) if thin(g)]
        if not bad:
            break
        i = min(bad, key=lambda k: g_sum(groups[k])[0])
        left = (i - 1) % len(groups)
        merge(left if merge_cost(left) <= merge_cost(i) else i)

    # 2. then the cheapest pair, for as long as the BIC falls
    pen = cfg.penalty_scale * 4.0 * math.log(n_eff)
    while len(groups) > 1:
        total = sum(g_rss(g_sum(g)) for g in groups)
        costs = [merge_cost(i) for i in range(len(groups))]
        i = int(np.argmin(costs))
        if n_eff * math.log((total + costs[i]) / max(total, 1e-300)) - pen >= 0.0:
            break
        merge(i)

    if len(groups) > 1:
        total = sum(g_rss(g_sum(g)) for g in groups)
        out.edges = sorted(((g[0] * width) % 360.0) for g in groups)
        for i, g in enumerate(groups):
            prev = groups[i - 1]
            a, b = g_sum(prev), g_sum(g)
            cost = g_rss(a + b) - g_rss(a) - g_rss(b)
            m_p = keep & np.isin(which, [(prev[0] + q) % n_bins for q in range(prev[1])])
            m_g = keep & np.isin(which, [(g[0] + q) % n_bins for q in range(g[1])])
            b_p, *_ = np.linalg.lstsq(_design(u[m_p], v[m_p]), r0[m_p], rcond=None)
            b_g, *_ = np.linalg.lstsq(_design(u[m_g], v[m_g]), r0[m_g], rcond=None)
            _, deg = plane_separation(b_p, b_g, np.concatenate((u[m_p], u[m_g])),
                                      np.concatenate((v[m_p], v[m_g])))
            out.boundaries.append({
                "edge_deg": float((g[0] * width) % 360.0),
                "delta_bic_if_removed": float(n_eff * math.log((total + cost) / max(total, 1e-300)) - pen),
                "rss_gain": float(cost / (total + cost)) if total + cost > 0 else 0.0,
                "separation_deg": deg, "n_before": int(a[0]), "n_after": int(b[0])})
        out.boundaries.sort(key=lambda row: row["edge_deg"])

    # per fine bin, for a panel and for the obstruction candidates: the pitch
    # the bin's slots show against the all-direction plane, and their spread
    # about their own sector's plane
    centre, n_k, pitch, spread = [], [], [], []
    sector_of_bin = np.zeros(n_bins, dtype=int)
    for s, g in enumerate(groups):
        for q in range(g[1]):
            sector_of_bin[(g[0] + q) % n_bins] = s
    resid = np.full(u.size, np.nan)
    for s, g in enumerate(groups):
        m = keep & (sector_of_bin[which] == s)
        if m.sum() >= 3:
            b, *_ = np.linalg.lstsq(_design(u[m], v[m]), r0[m], rcond=None)
            mm = use & (sector_of_bin[which] == s)
            resid[mm] = r0[mm] - _design(u[mm], v[mm]) @ b
    for k in range(n_bins):
        m = use & (which == k)
        centre.append((k + 0.5) * width)
        n_k.append(int(m.sum()))
        if m.sum() >= 10:
            sp = np.hypot(u[m], v[m])
            pitch.append(float(np.degrees(np.median(np.arctan2(r0[m], sp)))))
            spread.append(_mad_sigma(resid[m][np.isfinite(resid[m])]))
        else:
            pitch.append(None)
            spread.append(None)
    out.series = {"direction_deg": centre, "n": n_k, "pitch_departure_deg": pitch,
                  "residual_spread": spread}
    known = np.array([x for x in spread if x is not None])
    if known.size >= 6:
        ref = float(np.median(known))
        for k, x in enumerate(spread):
            if x is not None and ref > 0 and x / ref >= cfg.spread_ratio:
                out.obstruction_candidates.append({
                    "from_deg": k * width, "to_deg": (k + 1) * width, "n": n_k[k],
                    "spread_ratio": float(x / ref)})
    return out

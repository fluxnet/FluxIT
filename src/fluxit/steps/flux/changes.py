"""``fluxit assess changes``: the days on which a quantity of the record
changed, proposed with the evidence, applied to nothing.

Every assessment fits one model per period and presumes the periods are
known: the metadata timeline says where the sonic changed, and nothing says
where the plane it measures on changed without anyone writing it down, or
where a tube was shortened, or a filter clogged. This module finds such days
from the reduction's slot means alone, for any quantity that a model with a
design matrix describes, and writes what it found with the evidence. The
user confirms what is a change (``period_breaks`` of the assessment that
consumes it); the engine applies its own findings to nothing.

The search
----------
One model per period, the boundaries on a grid of local-standard days,
chosen to minimise

    n_eff . ln(RSS_K / n) + ((K + 1) p + K) . ln(n_eff)         (K boundaries)

over every partition, by dynamic programming on daily moment sums: a
Gaussian change-point BIC (Yao 1988) with ``p`` coefficients plus the
boundary itself per extra period. Three things make it fit for slot means:

* **Robust without presupposing a period.** Records hold weeks of spurious
  slots (a sonic's iced transducers). Each day's slots are screened once
  against a robust fit of the days around them (``local_inliers``); trimming
  inside each candidate period instead takes a short real period for
  outliers, and the search never sees it again.
* **An effective sample size.** Slot-mean residuals are strongly correlated
  (0.5-0.6 at half an hour, still 0.15-0.25 at a day), so ``n`` overstates
  the evidence by the variance inflation ``tau`` of the regression's
  scores, ``n_eff = n / tau``. The inflation does not plateau with the
  bandwidth (the flow has power at every low frequency), so the bandwidth
  is *defined* as the shortest period the search may return (``min_days``):
  what varies faster than a period can last is noise, by construction.
  ``tau`` is re-estimated from the residuals of the model in hand, so the
  search starts conservative and relaxes as changes are explained. A step
  must stand out against the record's own wandering; where the quantity
  wanders by more than a change over weeks, nothing is proposed and the
  period is reported as having no stable value (``wander``).
* **Physical criteria on every boundary.** The two fits must lie further
  apart, over the regressors actually observed, than the sampling noise of
  their own difference (``k_sigma``); the change must be a step, not a ramp
  (one fit drifting linearly in time against two); and the model may add
  its own tests (the tilt asks that the change hold direction by
  direction). A boundary that fails is forbidden and the partition is
  searched again without it; what was refused is kept, with the reason.

A model
-------
A :class:`ChangeModel` says what is fitted: the design matrix from the
regressors, how a difference of two fits is expressed in the quantity's own
unit, which coefficient groups may change alone (the verdict), and any test
of its own. ``planar_fit_detection.TiltModel`` is the first; a time-lag
model is the next.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import numpy as np

DAY = 86400


# ─────────────────────────────────────────────────────────────────────
# Robust least squares, and how far apart two fits are
# ─────────────────────────────────────────────────────────────────────

def _mad_sigma(r: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) if r.size else 0.0


def robust_lstsq(A: np.ndarray, y: np.ndarray, *, clip: float, max_iter: int = 8,
                 sigma_floor: float = 0.0):
    """Least squares with iterative trimming for any design: the
    coefficients, the slots kept, their robust scale and their RSS. Slots
    whose residual exceeds ``clip`` robust standard deviations (1.4826 MAD
    of the kept slots, never under ``sigma_floor``) are dropped and the fit
    repeated until the kept set repeats; with fewer than half the slots
    spurious the fit returns to the good ones, where plain least squares
    does not. The floor is for a quantised response: when more than half
    the slots sit on one value the MAD is zero, and without a floor every
    other slot would be an outlier."""
    p = A.shape[1]
    keep = np.ones(y.size, dtype=bool)
    b = np.zeros(p)
    for _ in range(max_iter):
        b, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = y - A @ b
        sigma = max(_mad_sigma(r[keep]), sigma_floor)
        new = np.abs(r) <= clip * max(sigma, 1e-9)
        if new.sum() < p or np.array_equal(new, keep):
            break
        keep = new
    r = y - A @ b
    return b, keep, max(_mad_sigma(r[keep]), sigma_floor), float(np.sum(r[keep] ** 2))


@dataclass(frozen=True)
class SegmentFit:
    b: np.ndarray
    keep: np.ndarray
    sigma: float
    rss: float
    n: int

    def rmse(self, p: int) -> float:
        return math.sqrt(self.rss / max(1, self.n - p))


def _ols_rss(A: np.ndarray, y: np.ndarray) -> float:
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ b
    return float(np.sum(r * r))


def fit_separation(b_left, b_right, A: np.ndarray) -> float:
    """RMS difference of two fits over the rows of ``A`` (response units):
    what the two models disagree by where the data are, every coefficient
    included. A criterion on some coefficients alone misses a change of
    the others."""
    d = A @ (np.asarray(b_left, float) - np.asarray(b_right, float))
    return float(np.sqrt(np.mean(d * d)))


def separation_noise(A_l: np.ndarray, s_l: float, A_r: np.ndarray, s_r: float, tau: float) -> float:
    """The RMS separation two fits of one population would show by chance:
    ``sqrt(tr(M cov(d)))`` with ``d`` the difference of the coefficient
    vectors, its covariance ``tau (s_l^2 (A_l'A_l)^-1 + s_r^2 (A_r'A_r)^-1)``,
    and ``M`` the mean outer product of the design over both sides."""
    cov = tau * (s_l ** 2 * np.linalg.pinv(A_l.T @ A_l) + s_r ** 2 * np.linalg.pinv(A_r.T @ A_r))
    A = np.vstack((A_l, A_r))
    M = A.T @ A / A.shape[0]
    return float(math.sqrt(max(0.0, float(np.trace(M @ cov)))))


# ─────────────────────────────────────────────────────────────────────
# The variance inflation of autocorrelated slot means
# ─────────────────────────────────────────────────────────────────────

def _bartlett(x: np.ndarray, L: int) -> float:
    ok = np.isfinite(x)
    if ok.sum() < 50:
        return 1.0
    x = np.where(ok, x - np.mean(x[ok]), 0.0)
    c0 = float(np.sum(x * x)) / ok.sum()
    if c0 <= 0:
        return 1.0
    tau = 1.0
    for k in range(1, L):
        pair = ok[k:] & ok[:-k]
        if pair.sum() < 30:
            continue
        tau += 2.0 * (1.0 - k / L) * (float(np.sum(x[k:] * x[:-k])) / pair.sum()) / c0
    return max(1.0, tau)


def score_inflation(ts: np.ndarray, A: np.ndarray, resid, keep, *, bandwidth_s: float) -> float:
    """``tau``: by how much autocorrelation inflates the variance of the
    coefficients, against independent slots. The Bartlett-kernel long-run
    variance of each score (a design column times the residual) over its
    plain variance, the largest over the columns, on the regular grid of
    slots (pairwise complete across gaps and screened slots)."""
    ts = np.asarray(ts, np.int64)
    if ts.size < 100:
        return 1.0
    step = int(np.median(np.diff(np.sort(ts)))) or 1800
    L = max(2, round(bandwidth_s / step))
    slot = ((ts - ts.min()) // step).astype(np.int64)
    n_grid = int(slot.max()) + 1
    r = np.where(keep, np.asarray(resid, float), np.nan)
    out = 1.0
    for j in range(A.shape[1]):
        grid = np.full(n_grid, np.nan)
        grid[slot] = A[:, j] * r
        out = max(out, _bartlett(grid, L))
    return out


# ─────────────────────────────────────────────────────────────────────
# The model
# ─────────────────────────────────────────────────────────────────────

class ChangeModel(Protocol):
    """What a change search is looking at."""

    name: str
    unit: str                       # of a size: "deg", "s", ...
    wander_size: float              # blocks straying this far: no stable value
    sigma_floor: float              # the least residual scale (a quantised response)
    min_size: float                 # the least change worth a period (one sampling step)

    def design(self, X: np.ndarray) -> np.ndarray:
        """The design matrix (n x p) from the regressors (n x k)."""

    def size(self, rms: float, X: np.ndarray) -> float:
        """A separation in response units, over the regressors ``X``, as a
        size in the quantity's own unit (a pitch in degrees, a lag in s)."""

    def submodels(self) -> dict[str, list[int]]:
        """Named groups of design columns that a change may move alone:
        the verdict is the cheapest of these and of all columns together.
        Empty: no verdict."""

    def describe_change(self, b_left: np.ndarray, b_right: np.ndarray, group_changes: dict) -> dict:
        """The change in the quantity's own words: from the two free fits,
        and from ``group_changes``, the change of each named group under
        the sub-model in which only that group differs."""

    def extra_tests(self, X_l, y_l, X_r, y_r, *, threshold: float, clip: float) -> list:
        """Further physical tests of one boundary: ``(passed, reason,
        evidence)`` each; ``reason`` is the refusal's wording."""


# ─────────────────────────────────────────────────────────────────────
# Optimal partitioning on daily moment sums
# ─────────────────────────────────────────────────────────────────────

def _moments(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-slot rows of the sums an RSS needs: the upper triangle of
    ``A'A``, ``A'y`` and ``y'y``."""
    p = A.shape[1]
    iu = np.triu_indices(p)
    return np.column_stack(((A[:, :, None] * A[:, None, :])[:, iu[0], iu[1]], A * y[:, None], y * y))


def _rss(m: np.ndarray, p: int) -> np.ndarray:
    """RSS of the least-squares fit from rows of moment sums (vectorised)."""
    iu = np.triu_indices(p)
    n_tri = iu[0].size
    S = np.zeros(m.shape[:-1] + (p, p))
    S[..., iu[0], iu[1]] = m[..., :n_tri]
    S[..., iu[1], iu[0]] = m[..., :n_tri]
    g = m[..., n_tri:n_tri + p]
    yy = m[..., n_tri + p]
    ridge = 1e-12 * (np.trace(S, axis1=-2, axis2=-1) / p + 1e-300)
    S = S + ridge[..., None, None] * np.eye(p)
    b = np.linalg.solve(S, g[..., None])[..., 0]
    return np.maximum(0.0, yy - np.sum(g * b, axis=-1))


def _cost_matrix(prefix: np.ndarray, p: int, *, min_days: int, min_slots: int) -> np.ndarray:
    """``C[i, j]``: RSS of one fit over days ``i .. j-1``; inf where the
    segment is shorter than allowed. The slot count is the first moment."""
    D = prefix.shape[0] - 1
    C = np.full((D + 1, D + 1), np.inf)
    for i in range(D):
        j = np.arange(i + max(1, min_days), D + 1)
        if j.size == 0:
            break
        m = prefix[j] - prefix[i]
        ok = m[:, 0] >= max(p, min_slots)
        if ok.any():
            C[i, j[ok]] = _rss(m[ok], p)
    return C


def _partitions(C: np.ndarray, k_max: int) -> list[tuple[float, list[int]]]:
    """For K = 0 .. k_max boundaries: the least total RSS and its boundaries
    (segment-neighbourhood dynamic programming)."""
    D = C.shape[0] - 1
    F = [C[0].copy()]
    back: list[np.ndarray] = []
    for _ in range(k_max):
        tot = F[-1][:, None] + C
        arg = np.argmin(tot, axis=0)
        F.append(tot[arg, np.arange(D + 1)])
        back.append(arg)
    out = []
    for k in range(k_max + 1):
        cost = float(F[k][D])
        if not np.isfinite(cost):
            break
        cuts, j = [], D
        for kk in range(k, 0, -1):
            j = int(back[kk - 1][j])
            cuts.append(j)
        out.append((cost, sorted(cuts)))
    return out


# ─────────────────────────────────────────────────────────────────────
# Tests on one boundary and on one period
# ─────────────────────────────────────────────────────────────────────

def classify_change(A_l, y_l, A_r, y_r, submodels: dict[str, list[int]], *, n_eff: float) -> dict:
    """Which coefficients changed: the BIC among "both sides share all but
    this group" for each named group, and "all differ"."""
    A = np.vstack((A_l, A_r)); y = np.concatenate((y_l, y_r))
    n, p = A.shape
    left = np.concatenate((np.ones(len(y_l)), np.zeros(len(y_r))))
    right = 1.0 - left
    designs, changes = {}, {}
    for name, cols in submodels.items():
        shared = [c for c in range(p) if c not in cols]
        designs[name] = np.column_stack([A[:, shared]] + [A[:, cols] * left[:, None], A[:, cols] * right[:, None]])
        coef, *_ = np.linalg.lstsq(designs[name], y, rcond=None)
        k = len(shared)
        changes[name] = [float(x) for x in coef[k + len(cols):k + 2 * len(cols)] - coef[k:k + len(cols)]]
    designs["both"] = np.column_stack((A * left[:, None], A * right[:, None]))
    bic = {name: n_eff * math.log(max(_ols_rss(D, y), 1e-300) / n) + D.shape[1] * math.log(n_eff)
           for name, D in designs.items()}
    return {"verdict": min(bic, key=bic.get), "bic": {k: float(x - bic["both"]) for k, x in bic.items()},
            "group_changes": changes}


def step_or_ramp(t_l, A_l, y_l, t_r, A_r, y_r, *, n_eff: float) -> float:
    """BIC of "one fit drifting linearly in time" minus BIC of "two fits",
    over the two periods either side of a boundary. Below zero the change is
    gradual: a ramp the search has cut into steps, and no day marks it."""
    t = np.concatenate((t_l, t_r)); A = np.vstack((A_l, A_r)); y = np.concatenate((y_l, y_r))
    x = (t - t.mean()) / (float(t.max() - t.min()) or 1.0)
    ramp = _ols_rss(np.column_stack((A, A * x[:, None])), y)
    step = _ols_rss(A_l, y_l) + _ols_rss(A_r, y_r)
    return float(n_eff * math.log(max(ramp, 1e-300) / max(step, 1e-300)) - math.log(n_eff))


def drift_test(t_days, A, X, y, model: ChangeModel, *, n_eff: float) -> dict:
    """Does a fit whose coefficients are linear in time beat a fixed one?
    ``size`` is the separation between the fit at the start and at the end
    of the span, over the span's regressors."""
    t = np.asarray(t_days, float)
    span = float(t.max() - t.min()) or 1.0
    x = (t - t.mean()) / span
    A1 = np.column_stack((A, A * x[:, None]))
    p = A.shape[1]
    rss0 = _ols_rss(A, y)
    b1, *_ = np.linalg.lstsq(A1, y, rcond=None)
    rss1 = float(np.sum((y - A1 @ b1) ** 2))
    d_bic = n_eff * math.log(max(rss1, 1e-300) / max(rss0, 1e-300)) + p * math.log(n_eff)
    start, end = b1[:p] + float(x.min()) * b1[p:], b1[:p] + float(x.max()) * b1[p:]
    rms = fit_separation(start, end, A)
    size = model.size(rms, X)
    return {"delta_bic": float(d_bic), "separation": rms, "size": size,
            "rate_per_30d": size * 30.0 / span, "span_days": span}


def wander(t_days, A, X, y, model: ChangeModel, *, block_days: int, min_block_slots: int = 150) -> dict:
    """How far the fit of a period strays from itself, block by block. Each
    block's fit is compared with the period's over the block's own slots
    (over the period's, a block that saw a narrow range of the regressors
    would be judged on an extrapolation); ``noise`` is what blocks of one
    stable fit would show (the two interleaved halves of every block). A
    drift need not be linear to show here."""
    t = np.asarray(t_days, float)
    whole, *_ = np.linalg.lstsq(A, y, rcond=None)
    k = np.floor((t - t.min()) / block_days).astype(int)
    seps, noise, starts = [], [], []
    for b in range(int(k.max()) + 1):
        m = np.flatnonzero(k == b)
        if m.size < min_block_slots:
            continue
        coef, *_ = np.linalg.lstsq(A[m], y[m], rcond=None)
        seps.append(model.size(fit_separation(coef, whole, A[m]), X[m]))
        odd, even = m[::2], m[1::2]
        c_o, *_ = np.linalg.lstsq(A[odd], y[odd], rcond=None)
        c_e, *_ = np.linalg.lstsq(A[even], y[even], rcond=None)
        noise.append(model.size(fit_separation(c_o, c_e, A[m]), X[m]) / 2.0)
        starts.append(float(t[m[0]]))
    if len(seps) < 3:
        return {"blocks": len(seps)}
    return {"blocks": len(seps), "block_days": block_days, "unit": model.unit,
            "rms": float(np.sqrt(np.mean(np.square(seps)))), "max": float(np.max(seps)),
            "noise": float(np.sqrt(np.mean(np.square(noise)))),
            "block_start_day": starts, "block": [float(x) for x in seps]}


def wander_verdict(w: dict, model: ChangeModel, k_sigma: float) -> dict:
    if "rms" in w:
        w["unstable"] = bool(w["rms"] >= max(model.wander_size, k_sigma * w["noise"]))
    return w


# ─────────────────────────────────────────────────────────────────────
# The search
# ─────────────────────────────────────────────────────────────────────

@dataclass
class ChangesConfig:
    """The knobs, under ``assess.changes.*``; shared by every model."""

    min_days: int = 14               # the shortest period, and the noise bandwidth
    min_slots: int = 600              # usable slots a period must hold
    max_periods: int = 8
    clip: float = 3.5                # screening, in robust standard deviations
    k_sigma: float = 3.0             # separation over its own sampling noise
    min_size: float = 0.0            # a floor in the model's unit; 0 = none
    penalty_scale: float = 1.0       # multiplies the BIC penalty; 1 = BIC
    max_passes: int = 6
    utc_offset_s: int = 0            # days are cut at local standard midnight


@dataclass
class ChangeDetection:
    breaks: list = field(default_factory=list)       # accepted, with evidence
    rejected: list = field(default_factory=list)     # found and refused, with the reason
    segments: list = field(default_factory=list)     # the periods, their drift and wander
    passes: list = field(default_factory=list)       # tau, n_eff and K pass by pass
    cost_curve: list = field(default_factory=list)   # RSS and BIC against K, last pass
    series: dict = field(default_factory=dict)       # daily residual medians, for a panel
    keep: np.ndarray | None = None                   # slots the screening kept, input order
    tau: float = 1.0
    n_eff: float = 0.0
    note: str = ""

    @property
    def break_times(self) -> list[int]:
        return [int(b["ts_utc"]) for b in self.breaks]

    def as_dict(self) -> dict:
        return {"breaks": self.breaks, "rejected": self.rejected, "segments": self.segments,
                "passes": self.passes, "cost_curve": self.cost_curve, "series": self.series,
                "tau": self.tau, "n_eff": self.n_eff, "note": self.note}


def _date(ts_utc: int, offset_s: int) -> str:
    return datetime.fromtimestamp(int(ts_utc) + offset_s, tz=UTC).strftime("%Y-%m-%d")


def local_inliers(day, n_days, A, y, *, half_days: int, clip: float,
                  min_window_slots: int = 200, sigma_floor: float = 0.0) -> np.ndarray:
    """The slots that are not spurious, judged without presupposing a period:
    each day's slots against a robust fit of the days around it
    (``half_days`` either side, widened until it holds enough slots). A
    short window cannot determine every coefficient, but only the scale of
    its residuals is asked of it, and within its own regressors that is
    well determined. A window that straddles a change of a few sigma holds
    two fits, its scale widens, and both sides survive; across a change of
    many sigma the robust fit takes one side and drops the other, so a day
    that loses more than half its slots is judged again against its past
    alone and its future alone, and keeps what fits either. A slot is
    spurious only if it fits neither."""
    keep = np.ones(y.size, dtype=bool)
    first = np.searchsorted(day, np.arange(n_days + 1), side="left")
    p = A.shape[1]

    def window(d, lo_h, hi_h):
        h, last = 1, None
        while True:
            lo, hi = max(0, d - lo_h * h), min(n_days, d + hi_h * h + 1)
            a, b = first[lo], first[hi]
            if b - a >= min_window_slots or (lo, hi) == last:      # enough, or cannot grow
                return a, b
            last, h = (lo, hi), 2 * h

    def inliers(i, j, a, b):
        if b - a < 3 * p + 1:
            return None
        coef, _, sigma, _ = robust_lstsq(A[a:b], y[a:b], clip=clip, sigma_floor=sigma_floor)
        r = y[i:j] - A[i:j] @ coef
        return np.abs(r) <= clip * max(sigma, 1e-9)

    for d in range(n_days):
        i, j = first[d], first[d + 1]
        if i == j:
            continue
        ok = inliers(i, j, *window(d, half_days, half_days))
        if ok is None:
            continue
        if ok.sum() * 2 < j - i:
            for lo_h, hi_h in ((2 * half_days, 0), (0, 2 * half_days)):
                side = inliers(i, j, *window(d, lo_h, hi_h))
                if side is not None:
                    ok |= side
        keep[i:j] = ok
    return keep


def _segment_fits(day, cuts, n_days, A, y, mask, sigma_floor: float = 0.0):
    edges = [0, *cuts, n_days]
    resid = np.zeros(y.size)
    fits = []
    for a, b in itertools.pairwise(edges):
        m = (day >= a) & (day < b)
        k = mask[m]
        coef, *_ = np.linalg.lstsq(A[m][k], y[m][k], rcond=None)
        r = y[m] - A[m] @ coef
        resid[m] = r
        fits.append((a, b, m, SegmentFit(b=coef, keep=k, sigma=max(_mad_sigma(r[k]), sigma_floor),
                                         rss=float(np.sum(r[k] ** 2)), n=int(k.sum()))))
    return fits, resid


def detect_changes(ts_utc, X, y, model: ChangeModel, *, cfg: ChangesConfig | None = None) -> ChangeDetection:
    """The days on which the model's fit to ``y`` changed.

    ``ts_utc`` is the slot's start, UTC epoch seconds; ``X`` the regressors
    (n x k) and ``y`` the response, already selected for what the model
    needs (not for ``|y|``: that is a selection on the dependent variable;
    the screening does its work). A slot on the day of a change belongs to
    the later period.
    """
    cfg = cfg or ChangesConfig()
    out = ChangeDetection()
    ts = np.asarray(ts_utc, np.int64)
    X = np.asarray(X, float)
    X = X.reshape(ts.size, -1)
    y = np.asarray(y, float)
    order = np.argsort(ts, kind="stable")
    ts, X, y = ts[order], X[order], y[order]
    n_all = ts.size
    if n_all < 2 * cfg.min_slots:
        out.note = f"{n_all} slots: fewer than two periods of {cfg.min_slots}"
        out.keep = np.ones(n_all, dtype=bool)[np.argsort(order)]
        return out

    local = ts + cfg.utc_offset_s
    day0 = int(local.min() // DAY)
    day = (local // DAY - day0).astype(np.int64)
    n_days = int(day.max()) + 1
    A = model.design(X)
    p = A.shape[1]
    floor = float(getattr(model, "sigma_floor", 0.0))

    # The search works on the residuals of one robust fit for the whole
    # record: the same problem, without summing y^2 to subtract most of it.
    b_whole, _, _, _ = robust_lstsq(A, y, clip=cfg.clip, sigma_floor=floor)
    r0 = y - A @ b_whole
    mom = _moments(A, r0)

    keep = local_inliers(day, n_days, A, r0, half_days=max(3, cfg.min_days // 2), clip=cfg.clip,
                         sigma_floor=floor)
    n_in = int(keep.sum())
    daily = np.zeros((n_days, mom.shape[1]))
    np.add.at(daily, day[keep], mom[keep])
    prefix = np.vstack((np.zeros((1, mom.shape[1])), np.cumsum(daily, axis=0)))
    C0 = _cost_matrix(prefix, p, min_days=cfg.min_days, min_slots=cfg.min_slots)

    def inflation(resid):
        return score_inflation(ts, A, resid, keep, bandwidth_s=cfg.min_days * DAY)

    _, resid = _segment_fits(day, [], n_days, A, r0, keep, floor)
    forbidden: set[int] = set()
    cuts: list[int] = []
    curve: list = []
    tau = inflation(resid)
    n_pass = refusals = 0
    while n_pass < cfg.max_passes + refusals:
        n_eff = max(10.0, n_in / tau)
        C = C0.copy()
        for d in forbidden:
            C[:, d] = np.inf
            C[d, :] = np.inf
        curve = []
        for k, (rss, c) in enumerate(_partitions(C, cfg.max_periods - 1)):
            bic = n_eff * math.log(max(rss, 1e-300) / n_in) \
                + cfg.penalty_scale * ((k + 1) * p + k) * math.log(n_eff)
            curve.append({"k": k, "rss": rss, "bic": bic, "days": c})
        new_cuts = list(min(curve, key=lambda row: row["bic"])["days"])
        fits, new_resid = _segment_fits(day, new_cuts, n_days, A, r0, keep, floor)
        new_tau = inflation(new_resid)
        out.passes.append({"pass": n_pass, "tau": float(tau), "n_eff": float(n_eff),
                           "k": len(new_cuts), "tau_after": float(new_tau),
                           "dates": [_date((day0 + c) * DAY - cfg.utc_offset_s, cfg.utc_offset_s)
                                     for c in new_cuts]})
        n_pass += 1

        evidence = _all_evidence(new_cuts, fits, day0, cfg, model, local / DAY, A, X, r0,
                                 new_tau, max(10.0, n_in / new_tau))
        failed = [ev for ev in evidence if not ev["survives"]]
        if failed and refusals < 2 * cfg.max_periods:
            ev = min(failed, key=lambda e: e["size"])
            c = int((ev["ts_utc"] + cfg.utc_offset_s) // DAY - day0)
            half = max(1, cfg.min_days // 2)
            forbidden.update(range(max(1, c - half), min(n_days, c + half + 1)))
            out.rejected.append(ev)
            refusals += 1
            continue
        stable = new_cuts == cuts
        cuts, resid, tau = new_cuts, new_resid, new_tau
        out.breaks = evidence
        if stable:
            break

    n_eff = max(10.0, n_in / tau)
    fits, resid = _segment_fits(day, cuts, n_days, A, r0, keep, floor)
    for a, b, m, f in fits:
        idx = np.flatnonzero(m)[f.keep]
        seg = {"start_utc": int((day0 + a) * DAY - cfg.utc_offset_s) if a > 0 else None,
               "end_utc": int((day0 + b) * DAY - cfg.utc_offset_s) if b < n_days else None,
               "n": int(f.n), "screened": int(m.sum() - f.n), "rmse": f.rmse(p),
               "coef": [float(x) for x in (f.b + b_whole)]}
        if idx.size >= 2 * cfg.min_slots:
            seg_n_eff = max(10.0, idx.size / tau)
            d = drift_test(local[idx] / DAY, A[idx], X[idx], r0[idx], model, n_eff=seg_n_eff)
            h = idx.size // 2
            noise = separation_noise(A[idx[:h]], f.sigma, A[idx[h:]], f.sigma, tau)
            d["threshold"] = max(cfg.min_size, float(getattr(model, "min_size", 0.0)),
                                 model.size(cfg.k_sigma * noise, X[idx]))
            d["drifting"] = bool(d["delta_bic"] < 0.0 and d["size"] >= d["threshold"])
            seg["drift"] = d
            seg["wander"] = wander_verdict(
                wander(local[idx] / DAY, A[idx], X[idx], r0[idx], model, block_days=cfg.min_days),
                model, cfg.k_sigma)
        out.segments.append(seg)

    out.cost_curve = [{k: row[k] for k in ("k", "rss", "bic")} for row in curve]
    out.tau, out.n_eff = float(tau), float(n_eff)
    out.series = _daily_series(day, day0, n_days, cfg, keep, r0, resid)
    out.keep = keep[np.argsort(order)]
    return out


def _all_evidence(cuts, fits, day0, cfg, model, t, A, X, r0, tau, n_eff) -> list:
    total = sum(f.rss for _, _, _, f in fits)
    out = []
    for idx, c in enumerate(cuts):
        (_, _, m_l, f_l), (_, _, m_r, f_r) = fits[idx], fits[idx + 1]
        in_l, in_r = np.flatnonzero(m_l)[f_l.keep], np.flatnonzero(m_r)[f_r.keep]
        out.append(_boundary_evidence(c, day0, cfg, model, t, A, X, r0, in_l, in_r, f_l, f_r,
                                      tau, n_eff, total))
    return out


def _boundary_evidence(c, day0, cfg, model, t, A, X, r0, in_l, in_r, f_l, f_r, tau, n_eff, total) -> dict:
    ts_cut = int((day0 + c) * DAY - cfg.utc_offset_s)
    both = np.concatenate((in_l, in_r))
    rms = fit_separation(f_l.b, f_r.b, A[both])
    noise = separation_noise(A[in_l], f_l.sigma, A[in_r], f_r.sigma, tau)
    size = model.size(rms, X[both])
    thr = max(cfg.min_size, float(getattr(model, "min_size", 0.0)),
              model.size(cfg.k_sigma * noise, X[both]))
    one = _ols_rss(A[both], r0[both])
    gain = 1.0 - (f_l.rss + f_r.rss) / one if one > 0 else 0.0
    p = A.shape[1]
    ev = {"ts_utc": ts_cut, "date": _date(ts_cut, cfg.utc_offset_s), "unit": model.unit,
          "separation": rms, "size": size, "threshold": thr,
          "rss_gain": float(gain), "n_left": int(in_l.size), "n_right": int(in_r.size),
          "rmse_left": f_l.rmse(p), "rmse_right": f_r.rmse(p)}
    sub = model.submodels()
    cls = classify_change(A[in_l], r0[in_l], A[in_r], r0[in_r], sub, n_eff=n_eff) if sub else {}
    ev.update(model.describe_change(f_l.b, f_r.b, cls.pop("group_changes", {})))
    ev.update(cls)
    merged = total + max(0.0, one - f_l.rss - f_r.rss)
    ev["delta_bic_if_removed"] = float(
        n_eff * math.log(merged / max(total, 1e-300)) - cfg.penalty_scale * (p + 1) * math.log(n_eff))
    ev["ramp_minus_step_bic"] = step_or_ramp(
        t[in_l], A[in_l], r0[in_l], t[in_r], A[in_r], r0[in_r],
        n_eff=max(10.0, (in_l.size + in_r.size) / tau))
    # every answer is recorded whatever the verdict, so that a refused
    # candidate's card is as complete as a proposed one's; the reasons are
    # in the order the questions are asked
    extras = model.extra_tests(X[in_l], r0[in_l], X[in_r], r0[in_r], threshold=thr, clip=cfg.clip)
    for _passed, _why, extra in extras:
        ev.update(extra)
    reason = None
    if ev["ramp_minus_step_bic"] < 0.0:
        ev["gradual"] = True
        reason = ("one fit drifting in time describes the two periods better than two: "
                  "a gradual change, which no day marks")
    elif size < thr:
        reason = (f"the two fits are {size:.2f} {model.unit} apart, under the {thr:.2f} "
                  f"{model.unit} their own sampling noise allows")
    else:
        reason = next((why for passed, why, _ in extras if not passed), None)
    ev["survives"] = reason is None
    if reason:
        ev["reason"] = reason
    return ev


def _daily_series(day, day0, n_days, cfg, keep, r0, resid) -> dict:
    """Daily medians of the residual about one fit and about the detected
    periods' fits: what a panel draws the boundaries over."""
    days, n, one, det = [], [], [], []
    for d in range(n_days):
        m = keep & (day == d)
        if not m.any():
            continue
        days.append(_date((day0 + d) * DAY - cfg.utc_offset_s, cfg.utc_offset_s))
        n.append(int(m.sum()))
        one.append(float(np.median(r0[m])))
        det.append(float(np.median(resid[m])))
    return {"date": days, "n": n, "residual_one_fit": one, "residual_detected": det}


# ─────────────────────────────────────────────────────────────────────
# One quantity over a record cut into spans
# ─────────────────────────────────────────────────────────────────────

def search_spans(ts, X, y, model: ChangeModel, cfg: ChangesConfig, *, spans) -> list[dict]:
    """The search inside each ``(start, end)`` span of a record: a known
    change (the timeline's, a confirmed one) needs no finding, and would be
    found first and mask the others."""
    ts = np.asarray(ts, np.int64)
    out = []
    for start, end in spans:
        m = (ts >= start) & ((ts < end) if end is not None else np.ones(ts.size, bool))
        det = detect_changes(ts[m], np.asarray(X, float)[m], np.asarray(y, float)[m], model, cfg=cfg)
        d = det.as_dict()
        d.update({"start_utc": int(start), "end_utc": None if end is None else int(end),
                  "n_slots": int(m.sum())})
        out.append(d)
    return out


def spans_from(t_first: int, t_last: int, cuts) -> list[tuple[int, int | None]]:
    """Half-open spans of a record cut at ``cuts`` (epochs inside it)."""
    edges = [int(t_first), *sorted({int(c) for c in cuts if t_first < int(c) <= t_last}), None]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

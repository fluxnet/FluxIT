"""The time-lag model of ``fluxit assess changes``: where the lag of a gas
changed.

The reduction records, per slot and gas, the lag at which the covariance
with the sonic's vertical wind peaked (``timelag_actual_<col>``, seconds;
``timelag_method_<col>`` says whether a peak was found). A closed-path
analyser's lag changes when its tube is shortened or replaced, its pump or
flow changed, a filter clogs (a ramp, not a step), and water vapour's lag
grows with the humidity in the line, steeply above 60 % RH (sorption on the
walls). ``assess timelag`` fits the lag per gas and, for a sorbing gas on a
closed path, per RH class; this model finds the days on which that fit
changed, so that the assessment can fit per period.

The model per period: ``lag ~ 1`` for a gas whose lag does not depend on
humidity (CO2, CH4, an open path), ``lag ~ 1 + h + h^2`` with ``h`` the RH as
a fraction for a sorbing gas on a closed path. A separation of two fits is
the RMS of their difference over the observed humidity, in seconds. The
verdict tells a change of *level* (every RH class shifted by the same lag: a
tube shortened, a flow changed) from a change of the *humidity* shape (the
line sorbs more: contamination, ageing). And one test of the model's own: a
change must hold humidity class by humidity class. The RH dependence is
convex and the fit is a quadratic, so a season of other humidities moves the
whole-record fit where the lag itself did not move, as a season of other
winds moves the plane over terrain that is not a plane.

Two things about lags that the tilt never met: the response is quantised at
the sampling interval (more than half the slots of a good closed path sit on
one value, and a robust scale of zero would make every other slot an
outlier), so the model carries a noise floor of one sampling step; and a
slot's lag is meaningful only where a peak was found, so the caller passes
peaks only. A period whose 14-day blocks stray more than the assessment's
minimum window half-width (0.3 s) has no stable lag: a smaller wander is
absorbed by the covariance search inside the window at process time, a
larger one puts the true peak outside it.
"""
from __future__ import annotations

import math

import numpy as np

from fluxit.steps.flux.changes import ChangesConfig, detect_changes

# A wander smaller than the assessment's minimum window half-width
# (TimelagConfig.min_half_width_s) is found again by the covariance search
# at process time; a larger one is not.
LAG_WANDER_S = 0.3
RH_CLASS_WIDTH = 10.0
MIN_CLASS_SLOTS = 40


def lag_step(lags) -> float:
    """The quantisation of the lags: the smallest gap between distinct
    values, which is the sampling interval when the lags are sample counts
    in seconds. Zero for fewer than two distinct values."""
    u = np.unique(np.round(np.asarray(lags, float)[np.isfinite(lags)], 6))
    return float(round(np.min(np.diff(u)), 6)) if u.size > 1 else 0.0


class LagModel:
    """``lag ~ 1`` or ``lag ~ 1 + h + h^2`` (``h`` = RH/100)."""

    name = "timelag"
    unit = "s"
    wander_size = LAG_WANDER_S

    def __init__(self, *, with_rh: bool, sigma_floor: float = 0.0):
        self.with_rh = bool(with_rh)
        # one sampling step: the least residual scale of a quantised lag,
        # and the least change of it that means anything to the flux
        self.sigma_floor = float(sigma_floor)
        self.min_size = float(sigma_floor)

    def design(self, X):
        n = X.shape[0]
        if not self.with_rh:
            return np.ones((n, 1))
        h = X[:, 0] / 100.0
        return np.column_stack((np.ones(n), h, h * h))

    def size(self, rms, X):
        return float(rms)

    def submodels(self):
        return {"level": [0], "humidity": [1, 2]} if self.with_rh else {}

    def describe_change(self, b_left, b_right, group_changes):
        out = {"level_change_s": float(group_changes.get("level", [b_right[0] - b_left[0]])[0])}
        if self.with_rh:
            d = np.asarray(b_right, float) - np.asarray(b_left, float)
            out["change_at_rh_s"] = {str(rh): float(d[0] + d[1] * rh / 100.0 + d[2] * (rh / 100.0) ** 2)
                                     for rh in (30, 50, 70)}
        return out

    def extra_tests(self, X_l, y_l, X_r, y_r, *, threshold, clip):
        if not self.with_rh:
            return []
        rms, bins = classwise_separation(X_l[:, 0], y_l, X_r[:, 0], y_r)
        extra = {"classwise_size": rms, "classwise_bins": bins}
        if bins < 2:
            return [(False, ("the two periods share too few humidity classes to compare them "
                            "class by class: a change of the lag cannot be told from a change "
                            "of the humidity climatology"), extra)]
        if rms < threshold:
            return [(False, (f"humidity class by class the lags are {rms:.2f} s apart, under "
                            f"{threshold:.2f} s: the whole-record fit moved with the humidity "
                            "climatology, not the lag"), extra)]
        return [(True, "", extra)]


def classwise_separation(rh_l, y_l, rh_r, y_r, *, width: float = RH_CLASS_WIDTH,
                         min_slots: int = MIN_CLASS_SLOTS) -> tuple[float, int]:
    """The two sides' median lag per RH class, over the classes both hold
    ``min_slots`` slots of: their RMS difference weighted by the slots, and
    the number of classes compared. A class median needs no model."""
    k_l = np.floor(np.asarray(rh_l, float) / width).astype(int)
    k_r = np.floor(np.asarray(rh_r, float) / width).astype(int)
    num = den = 0.0
    used = 0
    for k in np.union1d(k_l, k_r):
        a, b = k_l == k, k_r == k
        if a.sum() < min_slots or b.sum() < min_slots:
            continue
        d = float(np.median(y_l[a]) - np.median(y_r[b]))
        n = a.sum() + b.sum()
        num += n * d * d
        den += n
        used += 1
    return (math.sqrt(num / den) if used else float("nan")), used


def detect_lag_changes(ts_utc, lag, rh=None, *, cfg: ChangesConfig | None = None,
                       sigma_floor: float | None = None):
    """The days on which a gas's lag changed: :func:`changes.detect_changes`
    with the lag model. ``rh`` (percent) selects the humidity model; None
    or all-NaN, the constant one. ``sigma_floor`` defaults to the lags'
    quantisation step."""
    lag = np.asarray(lag, float)
    with_rh = rh is not None and np.isfinite(np.asarray(rh, float)).any()
    X = np.asarray(rh, float).reshape(-1, 1) if with_rh else np.zeros((lag.size, 1))
    floor = lag_step(lag) if sigma_floor is None else float(sigma_floor)
    model = LagModel(with_rh=with_rh, sigma_floor=floor)
    return detect_changes(ts_utc, X, lag, model, cfg=cfg)

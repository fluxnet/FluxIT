"""``fluxit assess changes``: the search, on the tilt model.

Synthetic collections only: a plane, a change of tilt and/or offset on a
known day, a ramp, a block of spurious mean w, a direction-dependent tilt
with a seasonal change of wind climatology. The real stations are one-off
evidence (``docs/evidence/2026-09-22-planar-fit-detection.md``), not a
test dependency.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from fluxit.steps.flux.changes import (
    DAY,
    ChangesConfig,
    _cost_matrix,
    _moments,
    _partitions,
    _rss,
    classify_change,
    detect_changes,
    drift_test,
    local_inliers,
    robust_lstsq,
    score_inflation,
    separation_noise,
    spans_from,
    wander,
)
from fluxit.steps.flux.planar_fit_detection import (
    TiltModel,
    _design,
    detect_periods,
    plane_separation,
    robust_plane,
)

T0 = 1_672_617_600            # 2023-01-02 00:00 UTC
PER_DAY = 48


def _tilt(deg: float, az_deg: float) -> tuple[float, float]:
    t, a = math.tan(math.radians(deg)), math.radians(az_deg)
    return t * math.cos(a), t * math.sin(a)


def _ar1(rng, n: int, rho: float) -> np.ndarray:
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + math.sqrt(1.0 - rho * rho) * e[i]
    return x


def _record(days: int, *, seed: int = 0, noise: float = 0.03, rho: float = 0.5,
            az=None, spread: float = 0.6):
    rng = np.random.default_rng(seed)
    n = days * PER_DAY
    ts = T0 + np.arange(n) * 1800
    day = np.arange(n) // PER_DAY
    if az is None:
        ang = rng.uniform(-math.pi, math.pi, n)
    else:
        ang = np.radians([az(d) for d in day]) + spread * rng.standard_normal(n)
    speed = rng.uniform(1.0, 7.0, n)
    u, v = speed * np.cos(ang), speed * np.sin(ang)
    return ts, day, u, v, noise * _ar1(rng, n, rho)


def _plane(b, u, v):
    return b[0] + b[1] * u + b[2] * v


# ── the pure functions ────────────────────────────────────────────────

def test_the_robust_fit_returns_to_the_good_slots():
    _ts, _day, u, v, e = _record(30, seed=1)
    b = (0.02, *_tilt(2.0, 30.0))
    w = _plane(b, u, v) + e
    bad = np.random.default_rng(2).random(u.size) < 0.25
    w[bad] = -0.7 + 0.05 * np.random.default_rng(3).standard_normal(bad.sum())
    ols, *_ = np.linalg.lstsq(_design(u, v), w, rcond=None)
    fit = robust_plane(u, v, w)
    assert abs(ols[0] - b[0]) > 0.1                       # least squares is dragged
    assert np.allclose(fit.b, b, atol=0.004)
    assert (fit.keep & bad).sum() < 0.02 * bad.sum()      # the spurious slots are out
    assert fit.sigma == pytest.approx(0.03, rel=0.2)
    coef, keep, _sigma, _rss_ = robust_lstsq(_design(u, v), w, clip=3.5)
    assert np.allclose(coef, fit.b) and np.array_equal(keep, fit.keep)


def test_separation_counts_the_offset_and_the_slopes_alike():
    _, _, u, v, _ = _record(20, seed=4)
    base = (0.0, *_tilt(1.0, 0.0))
    rms, deg = plane_separation(base, (0.10, base[1], base[2]), u, v)
    assert rms == pytest.approx(0.10)                     # a criterion on (b1, b2) would see 0
    assert deg == pytest.approx(math.degrees(math.atan2(0.10, np.median(np.hypot(u, v)))))
    rms2, _ = plane_separation(base, (0.0, *_tilt(3.0, 0.0)), u, v)
    expect = abs(math.tan(math.radians(3.0)) - math.tan(math.radians(1.0))) * math.sqrt(np.mean(u * u))
    assert rms2 == pytest.approx(expect)


def test_the_noise_of_a_separation_is_what_two_halves_of_one_fit_show():
    seen = []
    for seed in range(40):
        _, _, u, v, e = _record(40, seed=100 + seed, rho=0.0)
        w = _plane((0.01, 0.02, -0.01), u, v) + e
        h = u.size // 2
        a, b = robust_plane(u[:h], v[:h], w[:h]), robust_plane(u[h:], v[h:], w[h:])
        seen.append(plane_separation(a.b, b.b, u, v)[0])
    _, _, u, v, _ = _record(40, seed=100, rho=0.0)
    h = u.size // 2
    noise = separation_noise(_design(u[:h], v[:h]), 0.03, _design(u[h:], v[h:]), 0.03, tau=1.0)
    assert math.sqrt(np.mean(np.square(seen))) == pytest.approx(noise, rel=0.25)


def test_inflation_is_one_for_white_noise_and_the_textbook_value_for_ar1():
    rng = np.random.default_rng(5)
    n = 20000
    ts = T0 + np.arange(n) * 1800
    A = np.ones((n, 1))                                   # the score is the residual itself
    keep = np.ones(n, dtype=bool)
    white = score_inflation(ts, A, rng.standard_normal(n), keep, bandwidth_s=14 * DAY)
    assert white == pytest.approx(1.0, abs=0.35)
    red = score_inflation(ts, A, _ar1(rng, n, 0.8), keep, bandwidth_s=14 * DAY)
    assert red == pytest.approx((1 + 0.8) / (1 - 0.8), rel=0.3)


def test_the_partition_is_the_best_there_is():
    """Against brute force over every pair of boundaries."""
    _ts, day, u, v, e = _record(12, seed=6, rho=0.0)
    w = np.where(day < 4, 0.0, np.where(day < 9, 0.08, -0.05)) + e
    A = _design(u, v)
    mom = _moments(A, w)
    daily = np.zeros((12, mom.shape[1]))
    np.add.at(daily, day, mom)
    prefix = np.vstack((np.zeros((1, mom.shape[1])), np.cumsum(daily, axis=0)))
    C = _cost_matrix(prefix, 3, min_days=2, min_slots=3)
    parts = _partitions(C, 2)
    best = min(((float(_rss(prefix[i] - prefix[0], 3) + _rss(prefix[j] - prefix[i], 3)
                       + _rss(prefix[12] - prefix[j], 3)), [i, j])
                for i, j in itertools.combinations(range(2, 11), 2)
                if j - i >= 2 and 12 - j >= 2), key=lambda x: x[0])
    assert parts[2][1] == best[1] == [4, 9]
    assert parts[2][0] == pytest.approx(best[0])
    assert parts[0][0] > parts[1][0] > parts[2][0]
    # the moment sums give the same RSS as the fit itself
    m = day < 4
    b, *_ = np.linalg.lstsq(A[m], w[m], rcond=None)
    assert float(_rss(prefix[4] - prefix[0], 3)) == pytest.approx(float(np.sum((w[m] - A[m] @ b) ** 2)))


def test_screening_spares_a_short_period_and_removes_the_spurious_slots():
    _ts, day, u, v, e = _record(120, seed=7)
    w = _plane((0.0, *_tilt(1.0, 0.0)), u, v) + e
    short = (day >= 60) & (day < 80)                      # twenty days on another plane
    w[short] = _plane((0.10, *_tilt(3.0, 90.0)), u[short], v[short]) + e[short]
    bad = (day < 20) & (np.random.default_rng(8).random(u.size) < 0.25)
    w[bad] = -0.7
    keep = local_inliers(day, 120, _design(u, v), w, half_days=7, clip=3.5)
    assert keep[short].mean() > 0.95                      # a whole-record trim would drop them
    assert keep[bad].mean() < 0.02
    assert not robust_plane(u, v, w).keep[short].mean() > 0.5


# ── detected periods, the tilt model ─────────────────────────────────

def _detect(ts, u, v, w, **kw):
    return detect_periods(ts, u, v, w, cfg=ChangesConfig(**kw))


def test_a_steady_sonic_is_one_period():
    ts, _day, u, v, e = _record(200, seed=10)
    det = _detect(ts, u, v, _plane((0.02, *_tilt(2.0, 40.0)), u, v) + e)
    assert det.breaks == [] and len(det.segments) == 1
    assert not det.segments[0]["drift"]["drifting"]
    assert not det.segments[0]["wander"]["unstable"]
    assert det.segments[0]["wander"]["unit"] == "deg"


def test_a_relevelled_sonic_is_found_on_its_day_and_called_a_tilt():
    ts, day, u, v, e = _record(200, seed=11)
    a, b = (0.02, *_tilt(2.0, 40.0)), (0.02, *_tilt(2.5, 200.0))
    w = np.where(day < 83, _plane(a, u, v), _plane(b, u, v)) + e
    det = _detect(ts, u, v, w)
    assert [x["date"] for x in det.breaks] == ["2023-03-26"]      # day 83: the later period's
    ev = det.breaks[0]
    assert ev["verdict"] == "tilt" and ev["tilt_change_deg"] == pytest.approx(4.4, abs=0.2)
    assert ev["unit"] == "deg" and ev["size"] > 3 * ev["threshold"]
    assert ev["sectorwise_size"] == pytest.approx(ev["size"], rel=0.2)
    assert ev["delta_bic_if_removed"] > 0 and ev["ramp_minus_step_bic"] > 0
    assert np.allclose(det.segments[1]["coef"], b, atol=0.004)
    # the same through the generic entry point
    same = detect_changes(ts, np.column_stack((u, v)), w, TiltModel())
    assert [x["date"] for x in same.breaks] == ["2023-03-26"]


def test_a_change_of_the_offset_alone_is_found_and_called_an_offset():
    ts, day, u, v, e = _record(200, seed=12)
    tilt = _tilt(1.5, 120.0)
    w = _plane((0.0, *tilt), u, v) + np.where(day < 120, 0.13, 0.0) + e
    det = _detect(ts, u, v, w)
    assert [x["date"] for x in det.breaks] == ["2023-05-02"]
    assert det.breaks[0]["verdict"] == "offset"
    assert det.breaks[0]["offset_change"] == pytest.approx(-0.13, abs=0.01)
    assert det.breaks[0]["tilt_change_deg"] < 0.2


def test_two_changes_twenty_days_apart_are_both_found():
    ts, day, u, v, e = _record(200, seed=13)
    a, b = (0.0, *_tilt(1.0, 0.0)), (0.08, *_tilt(3.0, 90.0))
    w = np.where((day >= 100) & (day < 120), _plane(b, u, v), _plane(a, u, v)) + e
    det = _detect(ts, u, v, w)
    assert [x["date"] for x in det.breaks] == ["2023-04-12", "2023-05-02"]


def test_a_ramp_is_flagged_and_never_cut_into_steps():
    ts, day, u, v, e = _record(200, seed=14)
    grow = np.clip((day - 40) / 120.0, 0.0, 1.0)          # 4 degrees over four months
    b1 = math.tan(math.radians(1.0)) + grow * (math.tan(math.radians(5.0)) - math.tan(math.radians(1.0)))
    det = _detect(ts, u, v, 0.01 + b1 * u + e)
    assert det.breaks == []
    assert det.rejected and all(r.get("gradual") for r in det.rejected)
    seg = det.segments[0]
    assert seg["drift"]["drifting"] and seg["drift"]["size"] == pytest.approx(4.0, rel=0.35)
    assert seg["wander"]["unstable"]


def test_weeks_of_spurious_mean_w_are_not_a_period():
    ts, day, u, v, e = _record(200, seed=15)
    w = _plane((0.02, *_tilt(2.0, 40.0)), u, v) + e
    bad = (day >= 20) & (day < 41) & (np.random.default_rng(16).random(u.size) < 0.25)
    w[bad] = -0.7 + 0.05 * np.random.default_rng(17).standard_normal(bad.sum())
    det = _detect(ts, u, v, w)
    assert det.breaks == []
    assert (~det.keep[bad]).mean() > 0.98


def test_a_season_of_other_winds_over_a_bent_surface_is_not_a_period():
    """The streamline surface has two slopes (a ridge); the sonic never
    moves; the winds come from one side until day 100 and from the other
    after. The all-direction plane changes, no direction's plane does."""
    ts, day, u, v, e = _record(200, seed=18, az=lambda d: 60.0 if d < 100 else 240.0, spread=1.3)
    east, west = _tilt(1.0, 0.0), _tilt(4.0, 0.0)
    w = np.where(u > 0, east[0] * u, west[0] * u) + 0.01 + e
    det = _detect(ts, u, v, w)
    assert det.breaks == []
    assert any("direction by direction" in r["reason"] for r in det.rejected)
    # the same winds with a sonic that was re-levelled on that day do split
    w2 = w + np.where(day < 100, 0.0, math.tan(math.radians(2.0)) * v)
    assert [x["date"] for x in _detect(ts, u, v, w2).breaks] == ["2023-04-12"]


def test_days_are_cut_at_local_standard_midnight():
    ts, _day, u, v, e = _record(120, seed=19)
    w = _plane((0.0, *_tilt(1.0, 0.0)), u, v) + e
    shift = ts >= T0 + 60 * DAY + 18 * 3600               # 18:00 UTC = noon at UTC-6
    w[shift] += 0.15
    assert _detect(ts, u, v, w).breaks[0]["date"] == "2023-03-04"          # UTC days: the next
    local = _detect(ts, u, v, w, utc_offset_s=-6 * 3600).breaks[0]
    assert local["date"] == "2023-03-03"
    assert local["ts_utc"] == T0 + 60 * DAY + 6 * 3600     # local midnight, in UTC


def test_too_short_a_record_says_so():
    ts, _day, u, v, e = _record(10, seed=20)
    det = _detect(ts, u, v, e)
    assert det.breaks == [] and "fewer than two periods" in det.note


def test_the_verdict_the_drift_test_and_the_wander_as_functions():
    ts, _day, u, v, e = _record(100, seed=21, rho=0.0)
    h = u.size // 2
    A, X, model = _design(u, v), np.column_stack((u, v)), TiltModel()
    w = _plane((0.0, *_tilt(2.0, 10.0)), u, v) + e
    both = w.copy()
    both[h:] = _plane((0.1, *_tilt(4.0, 100.0)), u[h:], v[h:]) + e[h:]
    out = classify_change(A[:h], both[:h], A[h:], both[h:], model.submodels(), n_eff=500.0)
    assert out["verdict"] == "both"
    t = ts / DAY
    assert drift_test(t, A, X, w, model, n_eff=500.0)["delta_bic"] > 0
    ramp = w + np.linspace(0.0, math.tan(math.radians(3.0)), u.size) * u
    d = drift_test(t, A, X, ramp, model, n_eff=500.0)
    assert d["delta_bic"] < 0 and d["size"] == pytest.approx(3.0, rel=0.3)
    assert wander(t, A, X, ramp, model, block_days=14)["rms"] > \
        3 * wander(t, A, X, w, model, block_days=14)["rms"]


def test_spans_are_cut_at_the_known_changes_inside_the_record():
    assert spans_from(100, 200, [150, 50, 250, 150]) == [(100, 150), (150, None)]
    assert spans_from(100, 200, []) == [(100, None)]

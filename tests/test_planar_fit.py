"""Planar-fit assessment and tilt correction.

Synthetic geometry throughout: a sonic tilted by known angles sees a wind
field whose true mean vertical velocity is zero. The fit must recover the
angles and the offset; the un-tilt must bring the mean vertical wind back
to zero and the stress back to the true frame; and the bookkeeping
(sectors, periods, slot selection, fallback, the file) must do what the
configuration says.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux.planar_fit_assessment import (
    PlanarFitConfig,
    apply_plane,
    build_periods,
    fit_plane,
    nearest_resolved_sector,
    planar_fit_assessment,
    plane_rotation,
    sector_of,
    yaw_angle_deg,
)
from fluxit.steps.flux.planar_fit_io import (
    build_planar_fit_config,
    first_sonic_handle,
    load_slots,
    read_planar_fit,
    sonic_splits,
    write_planar_fit,
)

DAY = 86400


def _P(alpha_deg: float, beta_deg: float) -> np.ndarray:
    """Wilczak's P = R_y(beta) . R_x(alpha) for given angles."""
    a, b = math.radians(alpha_deg), math.radians(beta_deg)
    R_x = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    R_y = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]])
    return R_y @ R_x


def _to_sonic(P: np.ndarray, b0: float, true_vecs: np.ndarray) -> np.ndarray:
    """True-frame vectors as the tilted sonic measures them: P^T . v + (0, 0, b0)."""
    out = true_vecs @ P
    out[:, 2] += b0
    return out


def _slots(alpha_deg, beta_deg, b0, *, n=400, seed=0, w_sigma=0.0,
          speeds=(1.0, 8.0), directions=(0.0, 360.0), t0=1_600_000_000):
    """Run means of a true wind with zero mean w, seen by a tilted sonic."""
    rng = np.random.default_rng(seed)
    theta = np.radians(rng.uniform(*directions, n))     # geographic FROM
    speed = rng.uniform(*speeds, n)
    # fluxit's convention (compute_wind_direction): WD = 180 - atan2(v, u),
    # i.e. +u points north and +v west, so a wind FROM direction WD has
    # u = -speed cos(WD), v = speed sin(WD).
    u = -speed * np.cos(theta)
    v = speed * np.sin(theta)
    w = w_sigma * rng.standard_normal(n)
    sonic = _to_sonic(_P(alpha_deg, beta_deg), b0, np.column_stack((u, v, w)))
    wd = (180.0 - np.degrees(np.arctan2(sonic[:, 1], sonic[:, 0]))) % 360.0
    ts = t0 + np.arange(n) * 1800
    return ts, sonic[:, 0], sonic[:, 1], sonic[:, 2], wd


# ── the plane and its rotation ───────────────────────────────────────

def test_a_tilted_sonic_is_recovered_exactly_without_noise():
    _ts, u, v, w, _wd = _slots(2.0, -3.0, 0.05)
    b0, b1, b2 = fit_plane(u, v, w)
    alpha, beta, P = plane_rotation(b1, b2)
    assert b0 == pytest.approx(0.05, abs=1e-9)
    assert math.degrees(alpha) == pytest.approx(2.0, abs=1e-6)
    assert math.degrees(beta) == pytest.approx(-3.0, abs=1e-6)
    assert np.allclose(P, _P(2.0, -3.0), atol=1e-9)
    # the third row of P is the unit normal of the fitted plane
    D = math.sqrt(1 + b1 * b1 + b2 * b2)
    assert np.allclose(P[2], [-b1 / D, -b2 / D, 1 / D])


def test_noise_leaves_the_angles_within_a_tenth_of_a_degree():
    _ts, u, v, w, _wd = _slots(1.5, 0.8, 0.02, n=2000, w_sigma=0.05, seed=3)
    b0, b1, b2 = fit_plane(u, v, w)
    alpha, beta, _ = plane_rotation(b1, b2)
    assert math.degrees(alpha) == pytest.approx(1.5, abs=0.1)
    assert math.degrees(beta) == pytest.approx(0.8, abs=0.1)
    assert b0 == pytest.approx(0.02, abs=0.02)


def test_the_no_bias_plane_passes_through_the_origin():
    _ts, u, v, w, _wd = _slots(2.0, 1.0, 0.0)
    b0, b1, b2 = fit_plane(u, v, w, intercept=False)
    assert b0 == 0.0
    alpha, beta, _ = plane_rotation(b1, b2)
    assert (math.degrees(alpha), math.degrees(beta)) == pytest.approx((2.0, 1.0), abs=1e-6)


def test_untilting_samples_restores_the_true_frame():
    """Fluctuations, not just means: the stress comes back too."""
    rng = np.random.default_rng(7)
    n = 18000
    u = 5.0 + 0.8 * rng.standard_normal(n)
    w = 0.3 * rng.standard_normal(n) - 0.25 * (u - 5.0)   # u'w' < 0
    v = 0.6 * rng.standard_normal(n)
    true = np.column_stack((u, v, w))
    P, b0 = _P(3.0, -2.0), 0.1
    sonic = _to_sonic(P, b0, true)

    back = apply_plane(P, b0, sonic[:, 0], sonic[:, 1], sonic[:, 2])
    assert np.allclose(back, true, atol=1e-9)
    theta = yaw_angle_deg(float(back[:, 0].mean()), float(back[:, 1].mean()))
    assert abs(theta) < 1.0 or abs(theta - 360.0) < 1.0     # mean wind already along u


def test_yaw_angle_matches_the_double_rotation_convention():
    # wind along +u: nothing to turn; along +v: turn by 270 (i.e. -90)
    assert yaw_angle_deg(5.0, 0.0) == pytest.approx(0.0)
    assert yaw_angle_deg(0.0, 5.0) == pytest.approx(270.0)
    assert yaw_angle_deg(0.0, -5.0) == pytest.approx(90.0)
    assert yaw_angle_deg(0.0, 0.0) == 0.0


# ── sectors ───────────────────────────────────────────────────────────

def test_sector_binning_is_clockwise_from_north_plus_offset():
    cfg = PlanarFitConfig(n_sectors=4, sector_offset_deg=0.0)
    assert [sector_of(d, cfg) for d in (0, 89.9, 90, 180, 270, 359.9)] == [0, 0, 1, 2, 3, 3]
    cfg = PlanarFitConfig(n_sectors=4, sector_offset_deg=-45.0)
    assert sector_of(0.0, cfg) == 0 and sector_of(44.9, cfg) == 0 and sector_of(45.0, cfg) == 1
    assert sector_of(123.0, PlanarFitConfig(n_sectors=1)) == 0


def test_each_sector_gets_its_own_plane():
    # east half tilted one way, west half another; directions kept away
    # from the sector boundaries so the sonic-frame WD lands in the same bin
    ts1, u1, v1, w1, wd1 = _slots(2.0, 1.0, 0.0, n=300, directions=(20, 160), seed=1)
    ts2, u2, v2, w2, wd2 = _slots(-1.0, 3.0, 0.0, n=300, directions=(200, 340), seed=2)
    cat = lambda a, b: np.concatenate((a, b))
    cfg = PlanarFitConfig(n_sectors=2, min_slots=10)
    res = planar_fit_assessment(cat(ts1, ts2 + 300 * 1800), cat(u1, u2), cat(v1, v2),
                                cat(w1, w2), cat(wd1, wd2), cfg=cfg)
    (period,) = res.periods
    east, west = period.sector(0), period.sector(1)
    assert east.resolved and west.resolved
    assert (east.fit.alpha_deg, east.fit.beta_deg) == pytest.approx((2.0, 1.0), abs=1e-6)
    assert (west.fit.alpha_deg, west.fit.beta_deg) == pytest.approx((-1.0, 3.0), abs=1e-6)


def test_a_thin_sector_is_unresolved_and_its_neighbour_stands_in():
    ts, u, v, w, wd = _slots(2.0, 1.0, 0.0, n=200, directions=(20, 160))
    cfg = PlanarFitConfig(n_sectors=2, min_slots=10)
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=cfg)
    (period,) = res.periods
    assert period.sector(0).resolved
    assert not period.sector(1).resolved
    assert "min_slots" in period.sector(1).unresolved_reason
    assert nearest_resolved_sector(period, 1) is period.sector(0)


def test_excluded_sectors_shape_nothing():
    ts, u, v, w, wd = _slots(2.0, 1.0, 0.0, n=400)
    cfg = PlanarFitConfig(n_sectors=4, min_slots=10, exclude_sectors=[2])
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=cfg)
    (period,) = res.periods
    assert period.sector(1).unresolved_reason == "excluded"
    assert res.selection["excluded_sector"] > 0
    assert all(period.sector(k).resolved for k in (0, 2, 3))


# ── slot selection ─────────────────────────────────────────────────────

def test_slow_and_steep_runs_are_dropped_and_counted():
    ts, u, v, w, wd = _slots(2.0, 1.0, 0.0, n=100)
    u[:10] = 0.1; v[:10] = 0.0            # calm
    w[10:15] = 2.0                        # an event, not a tilt
    w[15] = np.nan                        # a missing slot
    u[16:18] = 25.0                       # a storm, or a bad slot (EddyPro's 20 m/s cap)
    cfg = PlanarFitConfig(min_slots=10)
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=cfg)
    sel = res.selection
    assert sel["low_wind"] == 10 and sel["large_w"] == 5 and sel["missing"] == 1
    assert sel["high_wind"] == 2
    assert sel["used"] == 100 - 18
    fit = res.periods[0].sector(0).fit
    assert fit.n == 82
    assert (fit.alpha_deg, fit.beta_deg) == pytest.approx((2.0, 1.0), abs=1e-6)


def test_a_date_window_bounds_the_runs_but_the_record_is_still_covered():
    ts, u, v, w, wd = _slots(2.0, 1.0, 0.0, n=96)     # two days
    cfg = PlanarFitConfig(min_slots=10, start="2020-09-13 12:00", end="2020-09-14 00:00")
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=cfg)
    assert res.selection["outside_window"] > 0
    assert res.selection["used"] == 24
    (period,) = res.periods
    assert period.start_utc >= 1_600_000_000


def test_an_outlier_can_be_rejected_once():
    ts, u, v, w, wd = _slots(2.0, 1.0, 0.0, n=200)
    w[0] += 0.3                           # under max_abs_w, but off the plane
    clean = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(min_slots=10))
    robust = planar_fit_assessment(ts, u, v, w, wd,
                                   cfg=PlanarFitConfig(min_slots=10, outlier_sigma=3.0))
    assert robust.periods[0].sector(0).fit.n == 199
    assert robust.periods[0].sector(0).fit.rmse < clean.periods[0].sector(0).fit.rmse


# ── periods ───────────────────────────────────────────────────────────

def test_the_record_splits_where_the_sonic_changed():
    t0 = 1_600_000_000
    spans = build_periods(t0, t0 + 10 * DAY, cfg=PlanarFitConfig(), splits=[t0 + 4 * DAY])
    assert spans == [(t0, t0 + 4 * DAY, "timeline"), (t0 + 4 * DAY, None, "timeline")]
    spans = build_periods(t0, t0 + 10 * DAY, cfg=PlanarFitConfig(periods="whole"),
                          splits=[t0 + 4 * DAY])
    assert spans == [(t0, None, "whole")]


def test_a_rolling_window_never_straddles_a_split():
    t0 = 1_600_000_000
    cfg = PlanarFitConfig(window_days=2, step_days=2)
    spans = build_periods(t0, t0 + 5 * DAY, cfg=cfg, splits=[t0 + 3 * DAY])
    assert [(s - t0) // DAY for s, _e, _r in spans] == [0, 2, 3, 5]
    assert spans[1][1] == t0 + 3 * DAY, "the window before the split ends at it"
    assert all(r == "window" for _s, _e, r in spans)


def test_two_planes_in_time_when_the_sonic_moved():
    ts1, u1, v1, w1, wd1 = _slots(2.0, 1.0, 0.0, n=200, seed=1)
    ts2, u2, v2, w2, wd2 = _slots(-2.0, 0.5, 0.0, n=200, seed=2, t0=1_600_000_000 + 200 * 1800)
    cat = lambda a, b: np.concatenate((a, b))
    res = planar_fit_assessment(cat(ts1, ts2), cat(u1, u2), cat(v1, v2), cat(w1, w2),
                                cat(wd1, wd2), cfg=PlanarFitConfig(min_slots=10),
                                splits=[int(ts2[0])])
    assert len(res.periods) == 2
    first, second = (p.sector(0).fit for p in res.periods)
    assert (first.alpha_deg, first.beta_deg) == pytest.approx((2.0, 1.0), abs=1e-6)
    assert (second.alpha_deg, second.beta_deg) == pytest.approx((-2.0, 0.5), abs=1e-6)
    assert res.period_at(int(ts1[5])) is res.periods[0]
    assert res.period_at(int(ts2[5])) is res.periods[1]


# ── the file and the bridges ──────────────────────────────────────────

def test_the_assessment_survives_the_round_trip(tmp_path):
    ts, u, v, w, wd = _slots(2.0, 1.0, 0.05, n=200)
    cfg = PlanarFitConfig(n_sectors=2, min_slots=10, exclude_sectors=[2], start="2020-09-01")
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=cfg, sonic="A")
    path = tmp_path / "planar_fit_assessment.json"
    write_planar_fit(res, path)
    back = read_planar_fit(path)
    assert back.sonic == "A"
    assert back.config == cfg
    assert back.selection == res.selection
    assert len(back.periods) == len(res.periods)
    for p, q in zip(res.periods, back.periods):
        assert (p.start_utc, p.end_utc, p.reason, p.n_slots) == (q.start_utc, q.end_utc, q.reason, q.n_slots)
        for s, t in zip(p.sectors, q.sectors):
            assert s.resolved == t.resolved
            if s.resolved:
                assert s.fit == t.fit


def test_the_config_is_read_from_the_tilt_namespace():
    class Cfg(dict):
        def get(self, k, d=None):
            return dict.get(self, k, d)
    cfg = Cfg({
        "raw.correct_anemometer_tilt": "planar_fit",
        "raw.correct_anemometer_tilt.planar_fit.n_sectors": "4",
        "raw.correct_anemometer_tilt.planar_fit.min_wind_speed": "1.0",
        "raw.correct_anemometer_tilt.planar_fit.intercept": "false",
        "raw.correct_anemometer_tilt.planar_fit.exclude_sectors": "1, 3",
        "raw.correct_anemometer_tilt.planar_fit.periods": "whole",
        "raw.correct_anemometer_tilt.planar_fit.window_days": "30",
    })
    pf = build_planar_fit_config(cfg)
    assert pf.n_sectors == 4 and pf.min_wind_speed == 1.0 and pf.intercept is False
    assert pf.exclude_sectors == [1, 3] and pf.periods == "whole" and pf.window_days == 30.0

    cfg["raw.correct_anemometer_tilt"] = "planar_fit_no_bias"
    cfg["raw.correct_anemometer_tilt.planar_fit.intercept"] = "true"
    assert build_planar_fit_config(cfg).intercept is False, "the method name wins"

    cfg["raw.correct_anemometer_tilt.planar_fit.periods"] = "weekly"
    with pytest.raises(ValueError):
        build_planar_fit_config(cfg)

    # the old name of min_slots is refused, not silently defaulted
    cfg["raw.correct_anemometer_tilt.planar_fit.periods"] = "whole"
    cfg["raw.correct_anemometer_tilt.planar_fit.min_runs"] = "30"
    with pytest.raises(ValueError, match="renamed min_slots"):
        build_planar_fit_config(cfg)


def test_runs_come_from_the_reduction_summary():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-09-13 12:00:00", "2020-09-13 12:30:00"]),
        "wind_u_unrot": [1.0, 2.0], "wind_v_unrot": [0.5, -0.5],
        "wind_w_unrot": [0.01, 0.02], "wind_direction": [200.0, 160.0],
    })
    ts, u, _v, _w, wd = load_slots(df)
    assert list(ts) == [1599998400, 1599998400 + 1800]      # 2020-09-13 12:00 UTC
    assert list(u) == [1.0, 2.0] and list(wd) == [200.0, 160.0]

    with pytest.raises(KeyError, match="recipe"):
        load_slots(df.drop(columns=["wind_w_unrot"]))


def test_the_first_sonic_and_its_splits():
    from fluxit.metadata import build_md_index
    base_meta = {"instruments": {"instrument.B": {"type": "gas_analyzer"},
                                 "instrument.A": {"type": "anemometer"}},
                 "flat": {"instrument.A.height": "2.0", "instrument.B.model": "li7200"}}
    assert first_sonic_handle(base_meta) == "A"
    idx = build_md_index(base_meta, [(1000, {"instrument.B.model": "li7500"}),
                                     (2000, {"instrument.A.height": "3.0"})])
    assert sonic_splits(idx, "A") == [2000]
    assert sonic_splits(idx, None) == []


# ── the tilt step ─────────────────────────────────────────────────────

class _Res:
    def __init__(self):
        self.raw: dict = {}
        self.tu: dict = {}


def _cfg(flat: dict):
    from fluxit.config import normalize_cfg
    return normalize_cfg(dict(flat), "")


def test_the_tilt_step_applies_the_plane_and_the_yaw(tmp_path):
    from fluxit.steps.raw.correct_anemometer_tilt import correct_anemometer_tilt_driver

    # the assessment, from tilted slot means
    ts, u, v, w, wd = _slots(3.0, -2.0, 0.1, n=300)
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(min_slots=10), sonic="A")
    path = tmp_path / "pf.json"
    write_planar_fit(res, path)

    # one slot of samples, true frame: mean wind from the south-west, u'w' < 0
    rng = np.random.default_rng(11)
    n = 6000
    u_t = 3.0 + 0.5 * rng.standard_normal(n)
    v_t = 3.0 + 0.5 * rng.standard_normal(n)
    w_t = 0.2 * rng.standard_normal(n) - 0.2 * (u_t - 3.0)
    true = np.column_stack((u_t, v_t, w_t))
    sonic = _to_sonic(_P(3.0, -2.0), 0.1, true)
    d = pd.DataFrame({"U": sonic[:, 0], "V": sonic[:, 1], "W": sonic[:, 2]})
    d.attrs["_sonic_cols"] = {"U": "U", "V": "V", "W": "W"}

    cfg = _cfg({"raw.correct_anemometer_tilt": "planar_fit",
                "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path),
                "units.enabled": "false"})
    r = _Res()
    cfg, _md, d, r = correct_anemometer_tilt_driver(cfg, {"_slot_epoch_utc": int(ts[10])}, d, r)

    # un-tilted and yawed: mean v vanishes, mean w is the TRUE mean w (the
    # planar fit does not zero it per slot: that is its point), and the
    # stress is the true one
    assert abs(d["V"].mean()) < 1e-9
    assert d["W"].mean() == pytest.approx(float(w_t.mean()), abs=1e-9)
    # the true along-wind component: the yaw aligns u with the SAMPLE mean
    # wind, which is not exactly at 45 degrees
    phi = math.atan2(float(v_t.mean()), float(u_t.mean()))
    along = u_t * math.cos(phi) + v_t * math.sin(phi)
    true_uw = float(np.cov(along, w_t)[0, 1])
    got_uw = float(np.cov(d["U"], d["W"])[0, 1])
    assert got_uw == pytest.approx(true_uw, rel=1e-6)
    raw = {k: getattr(v, "magnitude", v) for k, v in r.raw.items()}
    assert raw["rotation.planar_fit.pitch"] == pytest.approx(-2.0, abs=1e-6)
    assert raw["rotation.planar_fit.roll"] == pytest.approx(3.0, abs=1e-6)
    assert raw["rotation.planar_fit.w_offset"] == pytest.approx(0.1, abs=1e-9)
    assert raw["rotation.planar_fit.sector"] == 1
    assert raw["rotation.planar_fit.fallback"] == 0        # its own sector


def test_the_residual_is_the_mean_w_the_plane_left_with_its_yardstick(tmp_path):
    from fluxit.steps.raw.correct_anemometer_tilt import correct_anemometer_tilt_driver

    # slot means scattered about the plane by 2 cm/s: that scatter is the rmse
    ts, u, v, w, wd = _slots(3.0, -2.0, 0.1, n=400, w_sigma=0.02)
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(min_slots=10), sonic="A")
    fit = res.periods[0].sectors[0].fit
    assert fit.rmse == pytest.approx(0.02, rel=0.1)
    path = tmp_path / "pf.json"
    write_planar_fit(res, path)

    # one slot whose TRUE mean w is +3 cm/s, seen by the tilted sonic
    rng = np.random.default_rng(3)
    n = 6000
    true = np.column_stack((4.0 + 0.5 * rng.standard_normal(n),
                            1.0 + 0.5 * rng.standard_normal(n),
                            0.03 + 0.2 * rng.standard_normal(n)))
    sonic = _to_sonic(_P(3.0, -2.0), 0.1, true)
    d = pd.DataFrame({"U": sonic[:, 0], "V": sonic[:, 1], "W": sonic[:, 2]})
    d.attrs["_sonic_cols"] = {"U": "U", "V": "V", "W": "W"}
    cfg = _cfg({"raw.correct_anemometer_tilt": "planar_fit",
                "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path),
                "units.enabled": "false"})
    r = _Res()
    cfg, _md, d, r = correct_anemometer_tilt_driver(cfg, {"_slot_epoch_utc": int(ts[10])}, d, r)
    raw = {k: getattr(val, "magnitude", val) for k, val in r.raw.items()}

    # it is the mean w of the rotated slot, which the yaw does not touch ...
    assert raw["rotation.planar_fit.w_residual"] == pytest.approx(float(d["W"].mean()), abs=1e-12)
    # ... it is the slot's departure from the plane, seen along the normal:
    # (w - b0 - b1 u - b2 v) / sqrt(1 + b1^2 + b2^2), from sonic-frame means
    um, vm, wm = (float(sonic[:, i].mean()) for i in range(3))
    along_normal = (wm - fit.b0 - fit.b1 * um - fit.b2 * vm) / math.sqrt(
        1.0 + fit.b1 ** 2 + fit.b2 ** 2)
    assert raw["rotation.planar_fit.w_residual"] == pytest.approx(along_normal, abs=1e-12)
    # ... and here it is the true mean w, to the accuracy of the plane
    assert raw["rotation.planar_fit.w_residual"] == pytest.approx(float(true[:, 2].mean()), abs=0.01)
    # the yardstick is the plane's own, as the assessment file has it
    assert raw["rotation.planar_fit.rmse"] == pytest.approx(fit.rmse, abs=1e-12)


def test_the_tilt_step_falls_back_when_no_plane_covers_the_run(tmp_path):
    from fluxit.steps.raw.correct_anemometer_tilt import correct_anemometer_tilt_driver

    ts, u, v, w, wd = _slots(3.0, -2.0, 0.0, n=200, directions=(20, 160))
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(n_sectors=2, min_slots=10))
    path = tmp_path / "pf.json"
    write_planar_fit(res, path)

    def run(fallback, wd_deg):
        rng = np.random.default_rng(5)
        n = 3000
        theta = math.radians(wd_deg)
        d = pd.DataFrame({"U": -4 * math.cos(theta) + 0.3 * rng.standard_normal(n),
                          "V": 4 * math.sin(theta) + 0.3 * rng.standard_normal(n),
                          "W": 0.1 * rng.standard_normal(n)})
        d.attrs["_sonic_cols"] = {"U": "U", "V": "V", "W": "W"}
        cfg = _cfg({"raw.correct_anemometer_tilt": "planar_fit",
                    "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path),
                    "raw.correct_anemometer_tilt.planar_fit.fallback": fallback,
                    "units.enabled": "false"})
        r = _Res()
        correct_anemometer_tilt_driver(cfg, {"_slot_epoch_utc": int(ts[3])}, d, r)
        return {k: getattr(v, "magnitude", v) for k, v in r.raw.items()}

    from fluxit.steps.raw.correct_anemometer_tilt import (
        PF_DOUBLE,
        PF_NEIGHBOUR,
        PF_OWN_SECTOR,
        PF_UNROTATED,
    )

    # a slot from the east uses its own sector's plane
    raw = run("neighbour", 90.0)
    assert raw["rotation.planar_fit.fallback"] == PF_OWN_SECTOR
    # the west sector (270 deg) has no plane: neighbour borrows the east one
    raw = run("neighbour", 270.0)
    assert raw["rotation.planar_fit.fallback"] == PF_NEIGHBOUR
    assert raw["rotation.planar_fit.sector"] == 1
    # a borrowed plane still leaves a residual, read against that plane
    assert "rotation.planar_fit.w_residual" in raw and "rotation.planar_fit.rmse" in raw
    # double goes straight to the double rotation
    raw = run("double", 270.0)
    assert raw["rotation.planar_fit.fallback"] == PF_DOUBLE
    assert "rotation.double.theta" in raw
    # which zeroes the mean w itself: there is no plane and no residual
    assert "rotation.planar_fit.w_residual" not in raw
    assert "rotation.planar_fit.rmse" not in raw
    # none leaves the slot as it was
    raw = run("none", 270.0)
    assert raw["rotation.planar_fit.fallback"] == PF_UNROTATED
    assert "rotation.planar_fit.pitch" not in raw
    assert "rotation.planar_fit.w_residual" not in raw


def test_a_mismatched_no_bias_assessment_is_refused(tmp_path):
    from fluxit.steps.raw.correct_anemometer_tilt import correct_anemometer_tilt_driver

    ts, u, v, w, wd = _slots(1.0, 1.0, 0.0, n=100)
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(min_slots=10))
    path = tmp_path / "pf.json"
    write_planar_fit(res, path)
    d = pd.DataFrame({"U": u[:50], "V": v[:50], "W": w[:50]})
    d.attrs["_sonic_cols"] = {"U": "U", "V": "V", "W": "W"}
    cfg = _cfg({"raw.correct_anemometer_tilt": "planar_fit_no_bias",
                "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path),
                "units.enabled": "false"})
    with pytest.raises(ValueError, match="w offset"):
        correct_anemometer_tilt_driver(cfg, {"_slot_epoch_utc": int(ts[0])}, d, _Res())


# ── a sector across north ────────────────────────────────────────────

def test_a_sector_spanning_north_is_one_sector_on_both_sides_of_zero():
    """Test 5b of the EddyPro comparison keeps its sectors away from north
    because EddyPro has a bug there (TESTING_DESIGN.md, Pitfalls). FluxIT's
    own handling, unconstrained by it: directions on either side of 0 land
    in the same sector, whether the boundaries are given (``edges``, the
    last sector runs across north) or equal with an offset, and the plane is
    fitted from both sides together."""
    from fluxit.steps.flux.planar_fit_detection import sector_index

    # edges 30 and 330: sector 0 is 30..330, sector 1 is 330..30 across north
    for wd in (330.0, 345.0, 359.9, 0.0, 10.0, 29.9):
        assert sector_index(wd, [30.0, 330.0]) == 1, wd
    for wd in (30.0, 180.0, 329.9):
        assert sector_index(wd, [30.0, 330.0]) == 0, wd
    # four equal sectors from -45: sector 0 is 315..45 across north
    cfg_eq = PlanarFitConfig(n_sectors=4, sector_offset_deg=-45.0)
    assert {sector_of(wd, cfg_eq) for wd in (315.0, 350.0, 0.0, 44.9)} == {0}
    assert sector_of(45.0, cfg_eq) == 1 and sector_of(314.9, cfg_eq) == 3

    # the north sector's runs come from both sides of 0, one tilt; the rest
    # of the compass another, so a sector fitted from one side alone would
    # not recover its angles
    cat = lambda a, b: np.concatenate((a, b))
    ts_w, u_w, v_w, w_w, wd_w = _slots(2.0, 1.0, 0.0, n=150, directions=(335, 358), seed=3)
    ts_e, u_e, v_e, w_e, wd_e = _slots(2.0, 1.0, 0.0, n=150, directions=(2, 25), seed=4)
    # away from both north sectors tested below (330..30 and 315..45)
    ts_s, u_s, v_s, w_s, wd_s = _slots(-1.0, 3.0, 0.0, n=300, directions=(50, 310), seed=5)
    ts = np.concatenate((ts_w, ts_e + 150 * 1800, ts_s + 300 * 1800))
    u, v, w, wd = (cat(cat(a, b), c) for a, b, c in
                   ((u_w, u_e, u_s), (v_w, v_e, v_s), (w_w, w_e, w_s), (wd_w, wd_e, wd_s)))
    assert ((wd[:150] > 300) & (wd[:150] < 360)).all() and (wd[150:300] < 60).all()

    res = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(
        sectors="edges", sector_edges=[30.0, 330.0], min_slots=10))
    (period,) = res.periods
    assert period.edges == (30.0, 330.0)
    north, rest = period.sector(1), period.sector(0)
    assert north.resolved and rest.resolved
    assert north.fit.n == 300, "both sides of north fitted together"
    assert (north.fit.alpha_deg, north.fit.beta_deg) == pytest.approx((2.0, 1.0), abs=1e-6)
    assert (rest.fit.alpha_deg, rest.fit.beta_deg) == pytest.approx((-1.0, 3.0), abs=1e-6)

    res = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(
        n_sectors=4, sector_offset_deg=-45.0, min_slots=10))
    (period,) = res.periods
    north = period.sector(0)
    assert north.resolved and north.fit.n == 300
    assert (north.fit.alpha_deg, north.fit.beta_deg) == pytest.approx((2.0, 1.0), abs=1e-6)

"""The continuous planar fit: the tilt as harmonics of wind direction.

The planar fit is the first harmonic, so ``k = 1`` without the cone must
reproduce it exactly; a surface with a second harmonic must be found at
``k = 2`` with its amplitude; the tilt step rotates each slot with the
tangent plane at its own mean wind; the file carries the fit and the
fallback stands in where a period has none.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux.planar_fit_assessment import (
    PlanarFitConfig,
    describe,
    fit_plane,
    planar_fit_assessment,
)
from fluxit.steps.flux.planar_fit_detection import (
    fit_harmonics,
    harmonic_design,
    surface_residual,
    tangent_plane,
)
from fluxit.steps.flux.planar_fit_io import (
    build_planar_fit_config,
    read_planar_fit,
    write_planar_fit,
)
from fluxit.steps.raw.correct_anemometer_tilt import (
    PF_CONTINUOUS,
    PF_DOUBLE,
    rotate_planar_fit,
)

T0 = 1_672_617_600
DAY = 86400


def _slots(days=150, seed=0, noise=0.03):
    rng = np.random.default_rng(seed)
    n = days * 48
    ts = T0 + np.arange(n) * 1800
    ang = rng.uniform(-math.pi, math.pi, n)
    speed = rng.uniform(1.0, 7.0, n)
    u, v = speed * np.cos(ang), speed * np.sin(ang)
    wd = (180.0 - np.degrees(ang)) % 360.0
    return ts, u, v, wd, noise * rng.standard_normal(n)


def _surface(u, v, b0, a0, harmonics):
    """``w = b0 + U g(psi)`` with ``harmonics = [(a_k, c_k), ...]``."""
    U, psi = np.hypot(u, v), np.arctan2(v, u)
    g = a0 + sum(a * np.cos(k * psi) + c * np.sin(k * psi)
                 for k, (a, c) in enumerate(harmonics, start=1))
    return b0 + U * g


# ── the model ────────────────────────────────────────────────────────

def test_the_first_harmonic_is_the_planar_fit():
    _ts, u, v, _wd, e = _slots(seed=1)
    w = _surface(u, v, 0.02, 0.0, [(0.03, -0.02)]) + e
    A = harmonic_design(u, v, 1, cone=False)
    assert np.allclose(A[:, 1], u) and np.allclose(A[:, 2], v)
    h = fit_harmonics(u, v, w, k_max=1, tau=1.0)
    assert not h["cone"] and h["k"] == 1
    assert (h["b0"], h["cos"][0], h["sin"][0]) == pytest.approx(fit_plane(u, v, w), abs=1e-12)
    for psi in (0.0, 1.0, -2.5):
        assert tangent_plane(h, psi) == pytest.approx((h["cos"][0], h["sin"][0]), abs=1e-12)


def test_a_second_harmonic_is_found_with_its_amplitude_and_a_plane_is_left_alone():
    _ts, u, v, _wd, e = _slots(seed=2)
    a2 = math.tan(math.radians(1.5))
    w = _surface(u, v, 0.01, 0.0, [(0.03, -0.02), (a2, 0.0)]) + e
    h = fit_harmonics(u, v, w, k_max=4, tau=5.0)
    assert h["k"] == 2 and not h["cone"]
    assert h["cos"][1] == pytest.approx(a2, abs=0.002) and abs(h["sin"][1]) < 0.002
    assert h["evidence"][1]["amplitude_deg"] == pytest.approx(1.5, abs=0.1)
    assert all(ev["delta_bic_if_removed"] > 0 for ev in h["evidence"])
    assert [c["bic"] for c in h["candidates"] if c["k"] == 2 and not c["cone"]] == [0.0]
    plain = fit_harmonics(u, v, _surface(u, v, 0.01, 0.0, [(0.03, -0.02)]) + e, k_max=4, tau=5.0)
    assert plain["k"] == 1 and not plain["cone"]


def test_a_cone_is_a_pitch_that_does_not_depend_on_direction():
    _ts, u, v, _wd, e = _slots(seed=3)
    a0 = math.tan(math.radians(1.0))
    w = _surface(u, v, 0.0, a0, [(0.02, 0.01)]) + e
    h = fit_harmonics(u, v, w, k_max=3, tau=5.0)
    assert h["cone"] and h["k"] == 1 and h["a0"] == pytest.approx(a0, abs=0.002)
    assert h["evidence"][0]["term"] == "cone"


def test_the_tangent_plane_is_the_gradient_of_the_surface():
    h = {"b0": 0.0, "a0": 0.01, "cos": [0.03, 0.01, -0.005], "sin": [-0.02, 0.004, 0.002], "k": 3}
    for u0, v0 in ((3.0, 1.0), (-2.0, 4.0), (0.5, -0.3)):
        b1, b2 = tangent_plane(h, math.atan2(v0, u0))
        eps = 1e-6
        f = lambda uu, vv: float(_surface(np.array([uu]), np.array([vv]), 0.0, h["a0"],
                                          list(zip(h["cos"], h["sin"])))[0])
        assert b1 == pytest.approx((f(u0 + eps, v0) - f(u0 - eps, v0)) / (2 * eps), abs=1e-6)
        assert b2 == pytest.approx((f(u0, v0 + eps) - f(u0, v0 - eps)) / (2 * eps), abs=1e-6)
    # the surface is homogeneous of degree one: the tangent plane at the slot
    # mean passes through the slot mean itself
    u = np.array([3.0, -2.0]); v = np.array([1.0, 4.0])
    w = _surface(u, v, 0.0, h["a0"], list(zip(h["cos"], h["sin"])))
    assert np.allclose(surface_residual(h, u, v, w), 0.0, atol=1e-12)


def test_spurious_runs_are_trimmed_not_taken_for_a_harmonic():
    _ts, u, v, _wd, e = _slots(seed=4)
    w = _surface(u, v, 0.0, 0.0, [(0.03, -0.02), (0.01, 0.0)]) + e
    bad = np.random.default_rng(5).random(u.size) < 0.15
    w[bad] = -0.6
    h = fit_harmonics(u, v, w, k_max=4, tau=5.0, clip=3.5)
    assert h["k"] == 2 and h["n_trimmed"] == pytest.approx(bad.sum(), rel=0.05)
    assert h["cos"][1] == pytest.approx(0.01, abs=0.002)


# ── the assessment and the tilt step ─────────────────────────────────

def test_a_continuous_period_is_fitted_stored_and_applied(tmp_path):
    ts, u, v, wd, e = _slots(days=200, seed=6)
    harm = [(0.03, -0.02), (math.tan(math.radians(2.0)), 0.01)]
    w = _surface(u, v, 0.02, 0.0, harm) + e
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(sectors="continuous"))
    (period,) = res.periods
    assert period.sectors == () and period.harmonics["k"] == 2
    assert "continuous: n=" in describe(res) and "K=2" in describe(res)

    path = tmp_path / "planar_fit_assessment.json"
    write_planar_fit(res, path)
    back = read_planar_fit(path)
    assert back.periods[0].harmonics == period.harmonics

    # a slot from one direction: rotated with the tangent plane there, its
    # mean w goes to (nearly) zero, and the pitch is the surface's slope
    cfg = {"raw.correct_anemometer_tilt": "planar_fit",
           "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path)}
    for ang in (0.3, 2.0, -1.4):
        rng = np.random.default_rng(int(10 * ang) + 100)
        n = 6000
        speed = 4.0 + 0.5 * rng.standard_normal(n)
        psi = ang + 0.15 * rng.standard_normal(n)
        uu, vv = speed * np.cos(psi), speed * np.sin(psi)
        ww = _surface(uu, vv, 0.02, 0.0, harm) + 0.3 * rng.standard_normal(n)
        d = pd.DataFrame({"U": uu, "V": vv, "W": ww})
        out = SimpleNamespace(raw={}, tu={"WD": float((180.0 - math.degrees(ang)) % 360.0)})
        rotate_planar_fit(cfg, {"_slot_epoch_utc": int(ts[0])}, d, out)
        assert out.raw["rotation.planar_fit.fallback"] == PF_CONTINUOUS
        assert out.raw["rotation.planar_fit.harmonics"] == 2
        assert abs(out.raw["rotation.planar_fit.w_residual"]) < 0.01
        assert abs(d["V"].mean()) < 1e-9
        b1, b2 = tangent_plane(period.harmonics, ang)
        tilt = math.hypot(out.raw["rotation.planar_fit.pitch"], out.raw["rotation.planar_fit.roll"])
        assert tilt == pytest.approx(math.degrees(math.atan(math.hypot(b1, b2))), abs=0.05)


def test_k_equal_one_rotates_exactly_as_the_planar_fit(tmp_path):
    ts, u, v, wd, e = _slots(days=120, seed=7)
    w = _surface(u, v, 0.02, 0.0, [(0.03, -0.02)]) + e
    paths = {}
    for name, cfg in (("plane", PlanarFitConfig()), ("continuous", PlanarFitConfig(sectors="continuous"))):
        res = planar_fit_assessment(ts, u, v, w, wd, cfg=cfg)
        paths[name] = tmp_path / f"{name}.json"
        write_planar_fit(res, paths[name])
    assert res.periods[0].harmonics["k"] == 1 and not res.periods[0].harmonics["cone"]
    rng = np.random.default_rng(8)
    d0 = pd.DataFrame({"U": 3.0 + rng.standard_normal(500), "V": 1.0 + rng.standard_normal(500),
                       "W": 0.1 * rng.standard_normal(500)})
    got = {}
    for name, path in paths.items():
        d = d0.copy()
        out = SimpleNamespace(raw={}, tu={"WD": 150.0})
        rotate_planar_fit({"raw.correct_anemometer_tilt": "planar_fit",
                           "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path)},
                          {"_slot_epoch_utc": int(ts[0])}, d, out)
        got[name] = d.to_numpy()
    assert np.allclose(got["plane"], got["continuous"], atol=1e-12)


def test_a_period_too_thin_for_harmonics_takes_the_fallback(tmp_path):
    ts, u, v, wd, e = _slots(days=120, seed=9)
    w = _surface(u, v, 0.0, 0.0, [(0.03, -0.02)]) + e
    cfg = PlanarFitConfig(sectors="continuous", start="2023-04-01")
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=cfg)
    (period,) = res.periods
    assert period.harmonics["k"] == 1
    path = tmp_path / "planar_fit_assessment.json"
    write_planar_fit(res, path)
    d = pd.DataFrame({"U": np.full(100, 3.0), "V": np.zeros(100), "W": np.full(100, 0.05)})
    out = SimpleNamespace(raw={}, tu={"WD": 180.0})
    rotate_planar_fit({"raw.correct_anemometer_tilt": "planar_fit",
                       "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path)},
                      {"_slot_epoch_utc": int(ts[0])}, d, out)
    # the slot precedes the assessed span: no period holds it, the double rotation does
    assert out.raw["rotation.planar_fit.fallback"] == PF_DOUBLE


def test_the_knob_is_read():
    pre = "raw.correct_anemometer_tilt.planar_fit."
    pf = build_planar_fit_config({"raw.correct_anemometer_tilt": "planar_fit",
                                  pre + "sectors": "continuous", pre + "harmonics_max": "5"})
    assert pf.sectors == "continuous" and pf.harmonics_max == 5

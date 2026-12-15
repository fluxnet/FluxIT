"""The planar fit's detected sectors: boundaries where the plane changes
with direction, thin directions merged, a noisy direction reported.
"""
from __future__ import annotations

import math

import numpy as np

from fluxit.steps.flux.planar_fit_detection import (
    SectorDetectionConfig,
    detect_sectors,
    sector_index,
)

T0 = 1_672_617_600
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


def _record(days: int, *, seed: int = 0, noise: float = 0.03, rho: float = 0.5):
    rng = np.random.default_rng(seed)
    n = days * PER_DAY
    ts = T0 + np.arange(n) * 1800
    day = np.arange(n) // PER_DAY
    ang = rng.uniform(-math.pi, math.pi, n)
    speed = rng.uniform(1.0, 7.0, n)
    return ts, day, speed * np.cos(ang), speed * np.sin(ang), noise * _ar1(rng, n, rho)


def _plane(b, u, v):
    return b[0] + b[1] * u + b[2] * v


# ── detected sectors ─────────────────────────────────────────────────

def _wd(u, v):
    return (180.0 - np.degrees(np.arctan2(v, u))) % 360.0


def test_one_plane_is_one_sector():
    _ts, _day, u, v, e = _record(150, seed=30)
    det = detect_sectors(_wd(u, v), u, v, _plane((0.01, *_tilt(2.0, 40.0)), u, v) + e, tau=5.0)
    assert det.edges == [] and det.boundaries == []


def test_boundaries_go_where_the_tilt_changes_with_direction():
    _ts, _day, u, v, e = _record(300, seed=31)
    wd = _wd(u, v)
    inside = (wd >= 100.0) & (wd < 250.0)
    w = np.where(inside, _plane((0.0, *_tilt(4.0, 10.0)), u, v),
                 _plane((0.0, *_tilt(1.0, 10.0)), u, v)) + e
    det = detect_sectors(wd, u, v, w, tau=5.0)
    assert det.edges == [100.0, 250.0]
    assert all(b["separation_deg"] > 1.0 and b["delta_bic_if_removed"] > 0 for b in det.boundaries)
    assert sector_index(99.0, det.edges) == 1 and sector_index(100.0, det.edges) == 0
    assert sector_index(300.0, det.edges) == 1 and sector_index(5.0, det.edges) == 1


def test_thin_directions_join_a_neighbour_instead_of_going_unresolved():
    ts, _day, u, v, e = _record(300, seed=32)
    wd = _wd(u, v)
    rare = (wd >= 40.0) & (wd < 90.0)
    drop = rare & (np.random.default_rng(33).random(u.size) < 0.97)
    ts, u, v, e, wd = ts[~drop], u[~drop], v[~drop], e[~drop], wd[~drop]
    inside = (wd >= 100.0) & (wd < 250.0)
    w = np.where(inside, _plane((0.0, *_tilt(4.0, 10.0)), u, v),
                 _plane((0.0, *_tilt(1.0, 10.0)), u, v)) + e
    det = detect_sectors(wd, u, v, w, tau=5.0, cfg=SectorDetectionConfig(min_slots=200))
    assert det.edges == [100.0, 250.0]                    # no sector for the rare winds


def test_a_noisy_direction_is_reported_not_excluded():
    _ts, _day, u, v, e = _record(300, seed=34)
    wd = _wd(u, v)
    wake = (wd >= 180.0) & (wd < 200.0)
    w = _plane((0.0, *_tilt(2.0, 10.0)), u, v) + np.where(wake, 4.0, 1.0) * e
    det = detect_sectors(wd, u, v, w, tau=5.0)
    found = {(c["from_deg"], c["to_deg"]) for c in det.obstruction_candidates}
    assert found == {(180.0, 190.0), (190.0, 200.0)}
    assert det.edges == []

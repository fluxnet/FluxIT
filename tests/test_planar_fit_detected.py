"""The planar-fit assessment's sectors of unequal width, fitted, stored with
their edges and looked up by the tilt step; the robust fit; the file, and an
older file still reading.
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux.planar_fit_assessment import (
    PlanarFitConfig,
    nearest_resolved_sector,
    planar_fit_assessment,
)
from fluxit.steps.flux.planar_fit_io import (
    build_planar_fit_config,
    read_planar_fit,
    write_planar_fit,
)
from fluxit.steps.raw.correct_anemometer_tilt import rotate_planar_fit

T0 = 1_672_617_600            # 2023-01-02 00:00 UTC
DAY = 86400


def _tilt(deg, az_deg):
    t, a = math.tan(math.radians(deg)), math.radians(az_deg)
    return t * math.cos(a), t * math.sin(a)


def _slots(days=200, seed=0, noise=0.03):
    rng = np.random.default_rng(seed)
    n = days * 48
    ts = T0 + np.arange(n) * 1800
    ang = rng.uniform(-math.pi, math.pi, n)
    speed = rng.uniform(1.0, 7.0, n)
    u, v = speed * np.cos(ang), speed * np.sin(ang)
    wd = (180.0 - np.degrees(ang)) % 360.0
    return ts, u, v, wd, noise * rng.standard_normal(n)


def _two_slopes(u, v, wd, e):
    """A surface with one tilt for winds from 100-250 degrees, another elsewhere."""
    a, b = _tilt(4.0, 10.0), _tilt(1.0, 10.0)
    inside = (wd >= 100.0) & (wd < 250.0)
    return np.where(inside, a[0] * u + a[1] * v, b[0] * u + b[1] * v) + e


# ── sectors of unequal width ─────────────────────────────────────────

def test_detected_sectors_are_fitted_stored_and_looked_up(tmp_path):
    ts, u, v, wd, e = _slots(days=300, seed=4)
    w = _two_slopes(u, v, wd, e)
    res = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(sectors="detected"))
    (period,) = res.periods
    assert period.edges == (100.0, 250.0)
    assert [(s.from_deg, s.to_deg) for s in period.sectors] == [(100.0, 250.0), (250.0, 100.0)]
    assert [round(s.fit.tilt_deg) for s in period.sectors] == [4, 1]
    assert period.sector_index(180.0, res.config) == 0 and period.sector_index(10.0, res.config) == 1
    assert len(period.sector_evidence["boundaries"]) == 2

    path = tmp_path / "planar_fit_assessment.json"
    write_planar_fit(res, path)
    back = read_planar_fit(path)
    assert back.periods[0].edges == (100.0, 250.0) and back.periods[0].sectors[1].to_deg == 100.0
    assert back.periods[0].sector_evidence == period.sector_evidence
    assert json.loads(path.read_text())["version"] == 2

    # the tilt step takes the sector from the period's edges, not from n_sectors
    for wd_run, sector, tilt in ((180.0, 1, 4.0), (10.0, 2, 1.0)):
        ang = math.radians(180.0 - wd_run)
        d = pd.DataFrame({"U": 3.0 * math.cos(ang) + np.zeros(10), "V": 3.0 * math.sin(ang) + np.zeros(10),
                          "W": np.zeros(10)})
        out = SimpleNamespace(raw={}, tu={"WD": wd_run})
        cfg = {"raw.correct_anemometer_tilt": "planar_fit",
               "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path)}
        rotate_planar_fit(cfg, {"_slot_epoch_utc": int(ts[0])}, d, out)
        assert out.raw["rotation.planar_fit.sector"] == sector
        assert math.hypot(out.raw["rotation.planar_fit.pitch"],
                          out.raw["rotation.planar_fit.roll"]) == pytest.approx(tilt, abs=0.3)


def test_given_edges_are_unequal_sectors():
    ts, u, v, wd, e = _slots(days=300, seed=5)
    w = _two_slopes(u, v, wd, e)
    cfg = PlanarFitConfig(sectors="edges", sector_edges=[250.0, 100.0])
    (period,) = planar_fit_assessment(ts, u, v, w, wd, cfg=cfg).periods
    assert period.edges == (100.0, 250.0)
    assert [round(s.fit.tilt_deg) for s in period.sectors] == [4, 1]
    with pytest.raises(ValueError):
        planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(sectors="edges", sector_edges=[90.0]))
    with pytest.raises(ValueError):
        planar_fit_assessment(ts, u, v, w, wd,
                              cfg=PlanarFitConfig(sectors="detected", exclude_sectors=[1]))


def test_the_neighbour_of_an_unequal_sector_is_the_closest_by_angle():
    ts, u, v, wd, e = _slots(days=300, seed=6)
    thin = (wd >= 0.0) & (wd < 20.0)
    drop = thin & (np.random.default_rng(7).random(ts.size) < 0.99)
    ts, u, v, wd, e = ts[~drop], u[~drop], v[~drop], wd[~drop], e[~drop]
    cfg = PlanarFitConfig(sectors="edges", sector_edges=[0.0, 20.0, 60.0, 300.0], min_slots=30)
    (period,) = planar_fit_assessment(ts, u, v, _tilt(2.0, 0.0)[0] * u + e, wd, cfg=cfg).periods
    assert not period.sectors[0].resolved
    # by index the two neighbours tie; by angle 20-60 (centre 40) beats 300-360 (centre 330)
    assert nearest_resolved_sector(period, 0).sector == 1


def test_a_plane_per_sector_can_be_fitted_robustly():
    ts, u, v, wd, e = _slots(seed=8)
    b = _tilt(2.0, 30.0)
    w = b[0] * u + b[1] * v + e
    bad = np.random.default_rng(9).random(ts.size) < 0.2
    w[bad] = -0.3                                         # under max_abs_w: the selection keeps them
    plain = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig()).periods[0].sectors[0].fit
    robust = planar_fit_assessment(ts, u, v, w, wd,
                                   cfg=PlanarFitConfig(robust=True)).periods[0].sectors[0].fit
    assert abs(plain.b0) > 0.04 and abs(robust.b0) < 0.005
    assert robust.n_trimmed == pytest.approx(bad.sum(), rel=0.05) and plain.n_trimmed == 0


# ── the file and the configuration ───────────────────────────────────

def test_a_version_1_file_reads_as_equal_sectors(tmp_path):
    ts, u, v, wd, e = _slots(days=60, seed=10)
    res = planar_fit_assessment(ts, u, v, _tilt(2.0, 0.0)[0] * u + e, wd,
                                cfg=PlanarFitConfig(n_sectors=4))
    path = tmp_path / "v1.json"
    write_planar_fit(res, path)
    doc = json.loads(path.read_text())
    doc["version"] = 1
    doc["detection"] = []                                 # written for a few hours on 2026-09-22
    for key in ("sectors", "sector_edges", "robust", "period_breaks"):
        doc["config"].pop(key)
    for p in doc["periods"]:
        p.pop("edges"); p.pop("sector_evidence"); p.pop("wander"); p.pop("harmonics")
        for s in p["sectors"]:
            s.pop("from_deg"); s.pop("to_deg"); s["fit"].pop("n_trimmed")
    path.write_text(json.dumps(doc))
    back = read_planar_fit(path)
    assert back.periods[0].edges is None and back.periods[0].wander is None
    assert back.config.sectors == "equal" and back.config.n_sectors == 4
    assert back.periods[0].sector_index(100.0, back.config) == 1
    assert back.periods[0].sectors[0].fit.n_trimmed == 0


def test_the_new_knobs_are_read_and_checked():
    base = {"raw.correct_anemometer_tilt": "planar_fit"}
    pre = "raw.correct_anemometer_tilt.planar_fit."
    pf = build_planar_fit_config({**base, pre + "sectors": "edges", pre + "sector_edges": "0, 45, 130.5",
                                  pre + "robust": "true",
                                  pre + "period_breaks": "2023-04-16, 2023-06-01T12:00:00"})
    assert pf.sectors == "edges" and pf.sector_edges == [0.0, 45.0, 130.5] and pf.robust is True
    assert pf.period_breaks == ["2023-04-16", "2023-06-01T12:00:00"]
    for bad in ({pre + "sectors": "wide"}, {pre + "period_breaks": "April 16"},
                {pre + "sectors": "edges", pre + "sector_edges": "90"},
                {pre + "sectors": "detected", pre + "exclude_sectors": "2"}):
        with pytest.raises(ValueError):
            build_planar_fit_config({**base, **bad})

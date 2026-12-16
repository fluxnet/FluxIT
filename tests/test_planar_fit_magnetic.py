"""The planar fit's sector frame (DESIGN.md D16): magnetic by default, like
every user angle, or geographic when the project says so.

Under ``magnetic`` the assessment places a slot by the summary's reported
``WD`` less the declination in force at the slot
(``planar_fit_io.magnetic_directions``) and the tilt step by
``res.tu["WD_MAG"]``; under ``geographic`` both by ``WD``. With a
declination of 0 the two are the reported direction to the bit. An
assessment written before 2026-11-09 carries no ``sector_frame``: it binned
by ``WD`` and reads as ``geographic``. An assessment in another frame than
the project's is refused by the tilt step and refitted by ``run``.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from fluxit.slot_metadata import TIMESTAMP_COLUMN, SlotMetadata
from fluxit.steps.flux.planar_fit_assessment import (
    PlanarFitConfig,
    planar_fit_assessment,
    sector_of,
)
from fluxit.steps.flux.planar_fit_io import (
    build_planar_fit_config,
    magnetic_directions,
    read_planar_fit,
    sector_directions,
    write_planar_fit,
)

T0 = 1_735_689_600            # 2025-01-01T00:00:00Z


def _timeline(*states: tuple[int, float | None]) -> SlotMetadata:
    """A store timeline: one row per slot start, ``Site.magnetic_offset``
    as given (None: the key is absent)."""
    rows = []
    for ts, decl in states:
        row = {TIMESTAMP_COLUMN: ts, "Site.latitude": 55.0}
        if decl is not None:
            row["Site.magnetic_offset"] = decl
        rows.append(row)
    return SlotMetadata.from_frame(pd.DataFrame(rows))


# ── the assessment's direction ───────────────────────────────────────

def test_each_slot_loses_the_declination_in_force_at_it():
    md = _timeline((T0, 12.35), (T0 + 1800, 12.35), (T0 + 3600, -7.5))
    ts = np.array([T0, T0 + 1800, T0 + 3600, T0 + 5400, T0 + 900])
    wd = np.array([187.35, 5.0, 174.5, 355.0, np.nan])
    out = magnetic_directions(ts, wd, md)
    # 187.35 - 12.35 = 175; across north 5 - 12.35 = 352.65; -7.5 adds back
    assert out[0] == pytest.approx(175.0, abs=1e-12)
    assert out[1] == pytest.approx(352.65, abs=1e-12)
    assert out[2] == pytest.approx(182.0, abs=1e-12)
    # a slot after the last row reads the last state, as every reader does
    assert out[3] == pytest.approx(2.5, abs=1e-12)
    assert np.isnan(out[4])
    assert ((out[:4] >= 0.0) & (out[:4] < 360.0)).all()


def test_a_tiny_negative_difference_wraps_to_zero_not_to_360():
    md = _timeline((T0, 10.0))
    out = magnetic_directions(np.array([T0]), np.array([10.0 - 1e-14]), md)
    assert 0.0 <= out[0] < 360.0


@pytest.mark.parametrize("decl", [0.0, None])
def test_with_no_declination_the_directions_are_the_reported_ones_to_the_bit(decl):
    rng = np.random.default_rng(4)
    wd = np.concatenate(([0.0, 359.99999999999994, 180.0, np.nan],
                         rng.uniform(0.0, 360.0, 500)))
    ts = T0 + 1800 * np.arange(wd.size)
    md = _timeline((T0, decl))
    out = magnetic_directions(ts, wd, md)
    assert out.tobytes() == wd.tobytes()


# ── the tilt step ────────────────────────────────────────────────────

class _Res:
    def __init__(self):
        self.raw: dict = {}
        self.tu: dict = {}


def _cfg(flat: dict):
    from fluxit.config import normalize_cfg
    return normalize_cfg(dict(flat), "")


def _P(alpha_deg: float, beta_deg: float) -> np.ndarray:
    a, b = math.radians(alpha_deg), math.radians(beta_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]])
    return Ry @ Rx


# Two half-circle sectors, each with its own tilt: [0, 180) and [180, 360).
_TILTS = {0: (3.0, -2.0), 1: (-1.0, 4.0)}


def _two_sector_assessment(path, frame: str = "magnetic", declination: float = 0.0):
    """Slot means of a sonic tilted one way for winds from the east half and
    another way for the west half of ``frame``'s circle, fitted in two
    sectors in that frame. The slots go in as the summary holds them, the
    reported (geographic) ``WD``, through ``sector_directions`` as
    ``assess planar-fit`` sends them."""
    rng = np.random.default_rng(7)
    ts, u, v, w, wd = [], [], [], [], []
    shift = declination if frame == "geographic" else 0.0     # frame direction -> magnetic
    for i in range(120):
        theta = 10.0 + 340.0 * i / 119                          # in the frame
        if 170.0 < theta < 190.0 or theta > 350.0:
            continue                      # keep the slot means off the edges
        k = 0 if theta < 180.0 else 1
        speed = 2.0 + 3.0 * rng.random()
        mag = math.radians(theta - shift)                     # the sonic sees the magnetic one
        true = np.array([-speed * math.cos(mag), speed * math.sin(mag), 0.0])
        s = _P(*_TILTS[k]).T @ true
        ts.append(T0 + 1800 * len(ts)); u.append(s[0]); v.append(s[1]); w.append(s[2])
        wd.append((theta - shift + declination) % 360.0)       # the reported WD
    ts = np.array(ts)
    wd_frame = sector_directions(ts, np.array(wd), _timeline((T0, declination)), frame)
    cfg = PlanarFitConfig(n_sectors=2, min_slots=10, sector_frame=frame)
    res = planar_fit_assessment(ts, np.array(u), np.array(v), np.array(w),
                                wd_frame, cfg=cfg, sonic="A")
    assert all(s.resolved for s in res.periods[0].sectors)
    write_planar_fit(res, path)
    return int(ts[5])


def _rotate(path, ts, wd_mag_deg: float, declination: float, frame: str | None = None) -> dict:
    """One slot whose wind blows from ``wd_mag_deg`` against magnetic north
    (north offset 0, so the sonic frame), at a site with ``declination``,
    under the project's ``sector_frame`` (None: unset)."""
    from fluxit.steps.raw.correct_anemometer_tilt import correct_anemometer_tilt_driver

    rng = np.random.default_rng(11)
    n = 6000
    theta = math.radians(wd_mag_deg)
    d = pd.DataFrame({"U": -4 * math.cos(theta) + 0.05 * rng.standard_normal(n),
                      "V": 4 * math.sin(theta) + 0.05 * rng.standard_normal(n),
                      "W": 0.1 * rng.standard_normal(n)})
    d.attrs["_sonic_cols"] = {"U": "U", "V": "V", "W": "W"}
    flat = {"raw.correct_anemometer_tilt": "planar_fit",
            "raw.correct_anemometer_tilt.planar_fit.assessment_path": str(path),
            "units.enabled": "false"}
    if frame is not None:
        flat["raw.correct_anemometer_tilt.planar_fit.sector_frame"] = frame
    cfg = _cfg(flat)
    md = {"_slot_epoch_utc": ts, "Site": {"magnetic_offset": declination}}
    r = _Res()
    correct_anemometer_tilt_driver(cfg, md, d, r)
    out = {k: getattr(v, "magnitude", v) for k, v in r.raw.items()}
    out["WD"], out["WD_MAG"] = r.tu["WD"], r.tu["WD_MAG"]
    return out


@pytest.mark.parametrize("wd_mag, declination", [(175.0, 12.35), (182.0, -7.5),
                                                 (5.0, -12.35), (352.0, 15.0)])
def test_the_tilt_step_places_a_slot_by_its_magnetic_direction(tmp_path, wd_mag, declination):
    path = tmp_path / "pf.json"
    ts = _two_sector_assessment(path)
    assert read_planar_fit(path).config.sector_frame == "magnetic"

    raw = _rotate(path, ts, wd_mag, declination)
    cfg = PlanarFitConfig(n_sectors=2)
    own = sector_of(raw["WD_MAG"], cfg)
    # the case is an edge case: the geographic direction is in the other sector
    assert raw["WD_MAG"] == pytest.approx(wd_mag, abs=0.1)
    assert sector_of(raw["WD"], cfg) != own
    assert raw["rotation.planar_fit.sector"] == own + 1
    assert raw["rotation.planar_fit.fallback"] == 0
    alpha, beta = _TILTS[own]
    assert raw["rotation.planar_fit.roll"] == pytest.approx(alpha, abs=1e-6)
    assert raw["rotation.planar_fit.pitch"] == pytest.approx(beta, abs=1e-6)


def test_the_assessment_and_the_tilt_step_place_a_slot_alike():
    """The same slot through both doors: the summary's WD with the
    timeline's declination, and the tilt step's WD_MAG, land in one sector,
    for equal sectors and for edges given by hand."""
    from fluxit.steps.flux.planar_fit_detection import sector_index
    from fluxit.steps.raw.compute_wind_direction import wrap360
    from fluxit.steps.raw.correct_anemometer_tilt import _sector_direction

    cfg = PlanarFitConfig(n_sectors=4, sector_offset_deg=-45.0)
    edges = [30.0, 150.0, 270.0]
    rng = np.random.default_rng(2)
    for decl in (12.35, -7.5, 0.0):
        md_tl = _timeline((T0, decl))
        for wd_mag in np.concatenate(([44.99, 45.01, 134.9, 315.2, 29.9, 30.1, 269.95],
                                      rng.uniform(0, 360, 50))):
            wd = wrap360(wd_mag + decl)          # the reported WD the summary holds
            a = magnetic_directions(np.array([T0]), np.array([wd]), md_tl)[0]
            b = _sector_direction({"WD": wd, "WD_MAG": wrap360(wd_mag)},
                                  {"Site": {"magnetic_offset": decl}}, "magnetic")
            assert sector_of(a, cfg) == sector_of(b, cfg) == sector_of(wd_mag, cfg)
            assert sector_index(a, edges) == sector_index(b, edges) == sector_index(wd_mag, edges)


def test_without_wd_mag_the_tilt_step_takes_the_declination_off_wd():
    from fluxit.steps.raw.correct_anemometer_tilt import _sector_direction

    md = {"Site": {"magnetic_offset": 12.35}}
    assert _sector_direction({"WD": 5.0}, md, "magnetic") == pytest.approx(352.65)
    assert _sector_direction({}, md, "magnetic") is None


# ── an assessment from before ────────────────────────────────────────

def test_an_assessment_from_before_is_refused_under_magnetic_applied_under_geographic(tmp_path):
    path = tmp_path / "pf.json"
    ts = _two_sector_assessment(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["config"]["sector_frame"]                # as written before 2026-11-09
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert read_planar_fit(path).config.sector_frame == "geographic"

    # the project's frame (default magnetic) is not the file's: refused, as
    # a mismatched intercept is
    for frame in (None, "magnetic"):
        with pytest.raises(ValueError, match=r"sector_frame = magnetic.*geographic north"
                                             r".*fluxit assess planar-fit"):
            _rotate(path, ts, 175.0, 12.35, frame)
    # a project that declares its angles geographic applies it by WD: 187.35 is sector 2
    raw = _rotate(path, ts, 175.0, 12.35, "geographic")
    assert raw["rotation.planar_fit.sector"] == 2
    assert raw["rotation.planar_fit.roll"] == pytest.approx(_TILTS[1][0], abs=1e-6)


def test_a_single_sector_assessment_serves_either_frame(tmp_path):
    """One plane for all directions: the frame places nothing, nothing is refused."""
    path = tmp_path / "pf.json"
    rng = np.random.default_rng(3)
    theta = rng.uniform(0, 2 * math.pi, 60)
    u, v = -3 * np.cos(theta), 3 * np.sin(theta)
    w = 0.05 * u + 0.01 * rng.standard_normal(60)
    ts = T0 + 1800 * np.arange(60)
    res = planar_fit_assessment(ts, u, v, w, np.degrees(theta),
                                cfg=PlanarFitConfig(min_slots=10, sector_frame="geographic"),
                                sonic="A")
    write_planar_fit(res, path)
    a = _rotate(path, int(ts[3]), 175.0, 12.35, "magnetic")
    b = _rotate(path, int(ts[3]), 175.0, 12.35, "geographic")
    assert a["rotation.planar_fit.sector"] == b["rotation.planar_fit.sector"] == 1
    assert a["rotation.planar_fit.pitch"] == b["rotation.planar_fit.pitch"]


# ── the project's sector frame (fluxit-078) ──────────────────────────

def test_the_sector_frame_key_is_read_and_validated():
    key = "raw.correct_anemometer_tilt.planar_fit.sector_frame"
    assert build_planar_fit_config({}).sector_frame == "magnetic"
    assert build_planar_fit_config({key: ""}).sector_frame == "magnetic"
    assert build_planar_fit_config({key: "magnetic"}).sector_frame == "magnetic"
    assert build_planar_fit_config({key: " Geographic "}).sector_frame == "geographic"
    with pytest.raises(ValueError, match="sector_frame must be 'magnetic' or 'geographic'"):
        build_planar_fit_config({key: "true"})


def test_the_assessment_bins_a_slot_by_the_project_frame():
    """Slots blowing from 172-178 deg magnetic at a declination of 12.35 deg
    are reported at 184-190 deg: by the magnetic direction they are in the
    first of two sectors, by the geographic one in the second."""
    rng = np.random.default_rng(5)
    decl = 12.35
    mag = np.concatenate((rng.uniform(172.0, 178.0, 30), rng.uniform(20.0, 160.0, 30),
                          rng.uniform(200.0, 340.0, 30)))
    rad = np.radians(mag)
    u, v = -3 * np.cos(rad), 3 * np.sin(rad)
    w = 0.03 * u - 0.02 * v
    ts = T0 + 1800 * np.arange(mag.size)
    reported = (mag + decl) % 360.0
    md = _timeline((T0, decl))
    counts = {}
    for frame in ("magnetic", "geographic"):
        cfg = PlanarFitConfig(n_sectors=2, min_slots=10, sector_frame=frame)
        res = planar_fit_assessment(ts, u, v, w, sector_directions(ts, reported, md, frame),
                                    cfg=cfg, sonic="A")
        counts[frame] = [s.n_candidates for s in res.periods[0].sectors]
    assert counts["magnetic"] == [60, 30]
    assert counts["geographic"] == [30, 60]


@pytest.mark.parametrize("wd_mag, declination", [(175.0, 12.35), (182.0, -7.5),
                                                 (5.0, -12.35), (352.0, 15.0)])
def test_under_geographic_the_assessment_and_the_tilt_step_go_by_wd(tmp_path, wd_mag, declination):
    path = tmp_path / "pf.json"
    ts = _two_sector_assessment(path, "geographic", declination)
    assert read_planar_fit(path).config.sector_frame == "geographic"

    raw = _rotate(path, ts, wd_mag, declination, "geographic")
    cfg = PlanarFitConfig(n_sectors=2)
    own = sector_of(raw["WD"], cfg)
    # the edge case of the magnetic test, the other way round
    assert sector_of(raw["WD_MAG"], cfg) != own
    assert raw["rotation.planar_fit.sector"] == own + 1
    assert raw["rotation.planar_fit.fallback"] == 0
    alpha, beta = _TILTS[own]
    assert raw["rotation.planar_fit.roll"] == pytest.approx(alpha, abs=1e-6)
    assert raw["rotation.planar_fit.pitch"] == pytest.approx(beta, abs=1e-6)


@pytest.mark.parametrize("frame", [None, "magnetic"])
def test_under_magnetic_or_unset_the_assessment_and_the_tilt_step_go_by_wd_mag(tmp_path, frame):
    path = tmp_path / "pf.json"
    ts = _two_sector_assessment(path, "magnetic", 12.35)
    raw = _rotate(path, ts, 175.0, 12.35, frame)
    assert raw["rotation.planar_fit.sector"] == 1        # by WD_MAG 175, not WD 187.35
    assert raw["rotation.planar_fit.roll"] == pytest.approx(_TILTS[0][0], abs=1e-6)
    assert raw["rotation.planar_fit.pitch"] == pytest.approx(_TILTS[0][1], abs=1e-6)


def test_a_magnetic_assessment_is_refused_under_geographic(tmp_path):
    path = tmp_path / "pf.json"
    ts = _two_sector_assessment(path, "magnetic", 12.35)
    with pytest.raises(ValueError, match=r"sector_frame = geographic.*magnetic north"):
        _rotate(path, ts, 175.0, 12.35, "geographic")


def test_run_refits_its_own_assessment_when_the_frame_changes(tmp_path):
    from dataclasses import asdict

    from fluxit.run import _assessment_rerun

    key = "raw.correct_anemometer_tilt.planar_fit.sector_frame"
    mag = asdict(build_planar_fit_config({}))
    geo = asdict(build_planar_fit_config({key: "geographic"}))
    path = tmp_path / "pf.json"
    path.write_text(json.dumps({"config": mag}), encoding="utf-8")
    assert _assessment_rerun(path, mag) is None
    assert _assessment_rerun(path, geo) == "settings"


def test_run_refits_an_assessment_from_before(tmp_path):
    """``run`` / ``process`` compare the recorded settings with this run's:
    one without ``sector_frame`` differs, so the store's own is refitted."""
    from dataclasses import asdict

    from fluxit.run import _assessment_rerun

    settings = asdict(PlanarFitConfig(n_sectors=2))
    assert settings["sector_frame"] == "magnetic"
    old = {k: v for k, v in settings.items() if k != "sector_frame"}
    path = tmp_path / "pf.json"
    path.write_text(json.dumps({"config": old}), encoding="utf-8")
    assert _assessment_rerun(path, settings) == "settings"
    path.write_text(json.dumps({"config": settings}), encoding="utf-8")
    assert _assessment_rerun(path, settings) is None

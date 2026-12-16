"""Wind direction must be taken before the rotation, and be geographic.

Double rotation aligns *u* with the mean wind and drives mean *v* to zero. A
direction derived from rotated components is therefore
``atan2(-0, -U) = 180 degrees`` for **every slot**, carrying no information —
which is exactly what the reduction's ``wind_direction`` column used to be: on
DE-Soroe all 142 slots read 180.000000 while wind speed varied over
1.4–7.9 m/s.

The direction also has to be geographic, which means adding the north offset
actually in force. That is the metadata's ``north_offset`` **plus** any
model-specific correction from the instrument database (``north_offset_adj``;
-180 for the CSAT3 family), which ``adjust_anemometer_coordinates`` folds into
``res.raw["north_offset_effective"]``. That value existed but had no consumers
at all, so the CSAT3 correction was documented and never applied.

The reference is ``steps.raw.compute_wind_direction``, which runs before the
rotation and matches EddyPro's ``wind_dir`` to ~2e-4 degrees on the DE-Soroe
e2e site.
"""

from __future__ import annotations

import numpy as np
import pytest

from fluxit.aggregates import SonicResults
from fluxit.onboard_products import compute_slot_summary
from fluxit.steps.raw.compute_wind_direction import (
    _angular_mean_wd,
    compute_wind_direction,
    resolve_north_offset,
    resolve_wd_offset,
    site_magnetic_offset,
    wrap360,
)

import pandas as pd


# ---------------------------------------------------------------------------
# The reference implementation
# ---------------------------------------------------------------------------

def _wind_from(direction_deg: float, speed: float = 3.0, n: int = 600):
    """u, v for a steady wind blowing FROM ``direction_deg`` (sonic frame)."""
    # WD = 180 - atan2(v, u)  =>  atan2(v, u) = 180 - WD
    ang = np.radians(180.0 - direction_deg)
    return (np.full(n, speed * np.cos(ang)), np.full(n, speed * np.sin(ang)))


@pytest.mark.parametrize("deg,expected", [
    (0.0, 0.0), (359.9, 359.9), (360.0, 0.0), (720.0, 0.0),
    (-1e-14, 0.0),          # rounds *to* 360.0 under a bare `% 360`
    (-90.0, 270.0), (-180.0, 180.0),
])
def test_wrap360_stays_inside_the_range(deg, expected):
    """A direction of exactly 360 is out of range and breaks sector binning."""
    got = wrap360(deg)
    assert 0.0 <= got < 360.0
    assert got == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("wd_true", [0.0, 45.0, 90.0, 180.0, 270.0, 359.0])
def test_angular_mean_recovers_a_steady_direction(wd_true):
    u, v = _wind_from(wd_true)
    wd, sigma = _angular_mean_wd(u, v)
    assert wd == pytest.approx(wd_true, abs=1e-6)
    assert sigma == pytest.approx(0.0, abs=1e-6)


def test_angular_mean_is_not_the_direction_of_the_mean_vector():
    """The two conventions differ; we report the angular mean, as EddyPro does."""
    # Half the samples from 350 deg, half from 10 deg: both conventions give
    # 0 deg here. Weight the speeds unequally and they separate.
    u1, v1 = _wind_from(350.0, speed=1.0, n=300)
    u2, v2 = _wind_from(10.0, speed=9.0, n=300)
    u = np.concatenate([u1, u2]); v = np.concatenate([v1, v2])

    angular, _ = _angular_mean_wd(u, v)
    vector = np.degrees(np.arctan2(-v.mean(), -u.mean())) % 360.0
    assert angular == pytest.approx(0.0, abs=1e-6)
    assert not np.isclose(angular, vector, atol=1e-3), (angular, vector)


# ---------------------------------------------------------------------------
# The north offset actually in force
# ---------------------------------------------------------------------------

def _frame(u, v, w=None):
    n = len(u)
    d = pd.DataFrame({"U@A": u, "V@A": v,
                      "W@A": np.zeros(n) if w is None else w})
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    d.attrs["sa_handle"] = "A"
    return d


def test_effective_offset_wins_over_the_metadata_key():
    """north_offset_adj (e.g. -180 for a CSAT3) must not be dropped."""
    res = SonicResults(anemometer_id="A")
    res.raw["north_offset_effective"] = -150.0
    md = {"instrument.A": {"north_offset": 30.0}}
    assert resolve_north_offset(md, _frame([1.0], [0.0]), res) == -150.0


def test_metadata_offset_is_the_fallback():
    res = SonicResults(anemometer_id="A")
    md = {"instrument.A": {"north_offset": 30.0}}
    assert resolve_north_offset(md, _frame([1.0], [0.0]), res) == 30.0


def test_a_pint_wrapped_offset_is_unwrapped():
    """res.raw is wrapped into dimensionless quantities by wrap_res_quantities."""
    pint = pytest.importorskip("pint")
    res = SonicResults(anemometer_id="A")
    res.raw["north_offset_effective"] = pint.UnitRegistry().Quantity(-180.0,
                                                                    "dimensionless")
    assert resolve_north_offset({}, _frame([1.0], [0.0]), res) == -180.0


def test_compute_wind_direction_applies_the_effective_offset():
    u, v = _wind_from(100.0)
    d = _frame(u, v)
    res = SonicResults(anemometer_id="A")
    res.raw["north_offset_effective"] = -180.0
    _, _, _, res = compute_wind_direction({}, {"instrument.A": {}}, d, res)
    assert res.tu["WD"] == pytest.approx((100.0 - 180.0) % 360.0, abs=1e-6)


# ---------------------------------------------------------------------------
# The site's magnetic declination
# ---------------------------------------------------------------------------
# [Site] magnetic_offset was parsed, documented and applied nowhere until
# 2026-09-12: a site whose north offsets were measured against magnetic north
# reported wind directions off by the local declination, silently. From then
# to fluxit-059 it was added to the reported direction and to the
# wind-sector filter. Every angle a user enters is relative to local magnetic
# north (Grey, 2026-11-09), so the declination now reaches the reported WD
# alone; the filter compares in the magnetic frame, with WD_MAG.


def test_missing_or_unparsable_declination_is_zero():
    assert site_magnetic_offset({}) == 0.0
    assert site_magnetic_offset({"Site": {}}) == 0.0
    assert site_magnetic_offset({"Site": {"magnetic_offset": ""}}) == 0.0
    assert site_magnetic_offset({"Site": {"magnetic_offset": "4.5"}}) == 4.5


def test_declination_adds_to_the_effective_offset():
    res = SonicResults(anemometer_id="A")
    res.raw["north_offset_effective"] = -180.0
    md = {"Site": {"magnetic_offset": 3.0}, "instrument.A": {}}
    d = _frame([1.0], [0.0])
    assert resolve_north_offset(md, d, res) == -180.0
    assert resolve_wd_offset(md, d, res) == -177.0


def _directions(declination: float, north_offset: float = 0.0,
                wind_from: float = 100.0) -> dict:
    u, v = _wind_from(wind_from)
    res = SonicResults(anemometer_id="A")
    res.raw["north_offset_effective"] = north_offset
    md = {"Site": {"magnetic_offset": declination}, "instrument.A": {}}
    _, _, _, res = compute_wind_direction({}, md, _frame(u, v), res)
    return res.tu


def test_wind_direction_carries_the_declination():
    tu = _directions(-7.5)
    assert tu["WD"] == pytest.approx((100.0 - 7.5) % 360.0, abs=1e-6)


def test_the_magnetic_direction_carries_no_declination():
    """fluxit-059: WD_MAG is the sonic frame plus the effective north offset,
    the frame every user angle is entered in; WD = WD_MAG + declination."""
    tu = _directions(12.35, north_offset=-180.0)
    assert tu["WD_MAG"] == pytest.approx((100.0 - 180.0) % 360.0, abs=1e-9)
    assert tu["WD"] == pytest.approx((tu["WD_MAG"] + 12.35) % 360.0, abs=1e-9)
    # across north: magnetic 355, declination +12.35 -> geographic 7.35
    tu = _directions(12.35, wind_from=355.0)
    assert tu["WD_MAG"] == pytest.approx(355.0, abs=1e-9)
    assert tu["WD"] == pytest.approx(7.35, abs=1e-9)


@pytest.mark.parametrize("north_offset", [0.0, -180.0, 37.3])
def test_without_a_declination_the_two_directions_are_one(north_offset):
    """With no declination WD is what it was before fluxit-059, and WD_MAG is
    the same number to the bit."""
    tu = _directions(0.0, north_offset=north_offset, wind_from=123.456)
    assert tu["WD_MAG"] == tu["WD"]
    assert tu["WD"] == wrap360(_angular_mean_wd(*_wind_from(123.456))[0]
                               + (north_offset + 0.0))


def _excluded_fraction(sectors: str, declination: float,
                       north_offset: float = 0.0) -> float:
    """Run the basic wind-direction filter on a steady 100 deg wind (sonic
    frame) and report how much of the slot it NaN'd out."""
    from fluxit.steps.raw.filter_wind_direction import _filter_wind_direction_basic

    u, v = _wind_from(100.0)
    d = _frame(u, v)
    md = {"Site": {"magnetic_offset": declination},
          "instrument.A": {},
          "wind_direction_ranges": sectors}
    res = SonicResults(anemometer_id="A")
    res.raw["north_offset_effective"] = north_offset
    _, _, d_out, _ = _filter_wind_direction_basic({}, md, d, res)
    return float(d_out["U@A"].isna().mean())


def test_the_wind_direction_filter_compares_in_the_magnetic_frame():
    """fluxit-059: the ranges are degrees from magnetic north, so the filter
    compares them with WD_MAG, not with the reported WD. With a +12.35 deg
    declination a wind from 100 deg magnetic is reported as 112.35 deg."""
    tu = _directions(12.35)
    assert tu["WD_MAG"] == pytest.approx(100.0, abs=1e-9)
    assert tu["WD"] == pytest.approx(112.35, abs=1e-9)
    # magnetic inside, geographic outside: filtered
    assert _excluded_fraction("95-105", 12.35) == 1.0
    # geographic inside, magnetic outside: kept
    assert _excluded_fraction("110-115", 12.35) == 0.0
    # the same with a negative declination (reported 92.5 deg)
    assert _excluded_fraction("95-105", -7.5) == 1.0
    assert _excluded_fraction("90-95", -7.5) == 0.0
    # the effective north offset still applies: -180 -> magnetic 280 deg
    assert _excluded_fraction("275-285", 12.35, north_offset=-180.0) == 1.0
    assert _excluded_fraction("290-295", 12.35, north_offset=-180.0) == 0.0


def test_the_filter_and_wd_mag_agree_at_the_edge():
    """The filter and WD_MAG are one angle: a sector ending just below the
    slot's WD_MAG keeps it, one ending just above excludes it -- whatever
    the declination."""
    for declination in (0.0, 12.35, -7.5):
        wd_mag = _directions(declination, north_offset=37.3)["WD_MAG"]
        assert _excluded_fraction(f"{wd_mag - 5:.6f}-{wd_mag - 1e-3:.6f}",
                                  declination, north_offset=37.3) == 0.0
        assert _excluded_fraction(f"{wd_mag - 5:.6f}-{wd_mag + 1e-3:.6f}",
                                  declination, north_offset=37.3) == 1.0


def _filter_lines(caplog, sectors: str, label: str = "2024-06-01 12:30"):
    import logging

    from fluxit.steps.raw.filter_wind_direction import _filter_wind_direction_basic

    u, v = _wind_from(100.0)
    u[:150] = _wind_from(10.0, n=150)[0]       # a quarter from 10 deg
    v[:150] = _wind_from(10.0, n=150)[1]
    md = {"instrument.A": {}, "wind_direction_ranges": sectors,
          "_slot_label_local": label}
    res = SonicResults(anemometer_id="A")
    res.raw["north_offset_effective"] = 0.0
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="fluxit"):
        _filter_wind_direction_basic({}, md, _frame(u, v), res)
    return [(r.levelno, r.getMessage()) for r in caplog.records
            if "Wind-direction filter" in r.getMessage()]


def test_the_filter_says_what_it_excluded_and_why(caplog):
    """fluxit-050: a slot the sector filter empties is skipped later for
    missing wind, and that reason alone hid the sector. The filter now says,
    at INFO, the slot, the count, the share and the sector."""
    import logging

    lines = _filter_lines(caplog, "95-105; 340-20")
    assert len(lines) == 1
    level, msg = lines[0]
    assert level == logging.INFO
    assert msg == ("Wind-direction filter, slot 2024-06-01 12:30: excluded 600 of "
                   "600 records (100.0%) with wind from 95-105; 340-20 deg "
                   "magnetic (north offset 0.0 deg).")
    _, msg = _filter_lines(caplog, "95-105")[0]
    assert "excluded 450 of 600 records (75.0%)" in msg


def test_a_slot_the_filter_left_whole_has_no_info_line(caplog):
    import logging

    lines = _filter_lines(caplog, "200-220")
    assert [lvl for lvl, _ in lines] == [logging.DEBUG]


# ---------------------------------------------------------------------------
# The summary must not derive direction from rotated components
# ---------------------------------------------------------------------------

def _rotated_like_double_rotation(n=600, speed=3.0):
    """What the arrays look like after double rotation: v and w mean zero."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "U@A": speed + 0.2 * rng.standard_normal(n),
        "V@A": 0.2 * rng.standard_normal(n),          # mean ~0 by construction
        "W@A": 0.1 * rng.standard_normal(n),
        "T_SONIC@A": 290.0 + 0.2 * rng.standard_normal(n),
    })


_VID = {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}


def _summary(df, **kw):
    return compute_slot_summary(
        df, list(df.columns), timestamp="2025-01-01 00:00:00",
        filename="f.csv", file_id="f", vid_map=_VID, **kw)


def test_rotated_arrays_alone_would_give_the_degenerate_180():
    """Pins the failure mode, so the regression is recognisable if it returns."""
    df = _rotated_like_double_rotation()
    row = _summary(df)          # wind=None: caller asserts pre-rotation
    assert row["wind_direction"] == pytest.approx(180.0, abs=0.5)


def test_the_pipeline_result_is_used_when_given():
    df = _rotated_like_double_rotation()
    row = _summary(df, wind={"WD": 237.5, "WD_SIGMA": 11.25})
    assert row["wind_direction"] == pytest.approx(237.5)
    assert row["wind_direction_sigma"] == pytest.approx(11.25)


def test_a_missing_pipeline_result_is_reported_missing_not_fabricated():
    """Better a gap than 180 degrees invented from rotated components."""
    df = _rotated_like_double_rotation()
    row = _summary(df, wind={})
    assert np.isnan(row["wind_direction"])
    assert np.isnan(row["wind_direction_sigma"])


def test_the_other_wind_statistics_still_come_from_the_rotated_arrays(caplog):
    """u* and stability are correctly computed after rotation; only WD is not."""
    df = _rotated_like_double_rotation()
    with_wind = _summary(df, wind={"WD": 237.5, "WD_SIGMA": 11.25}, z=3.5, d=0.67)
    without = _summary(df, z=3.5, d=0.67)
    for col in ("wind_speed", "friction_velocity", "stability"):
        assert with_wind[col] == pytest.approx(without[col], rel=1e-12), col


def test_unrotated_arrays_get_the_north_offset_applied():
    u, v = _wind_from(100.0)
    df = pd.DataFrame({"U@A": u, "V@A": v, "W@A": np.zeros(len(u))})
    row = _summary(df, north_offset=-180.0)
    assert row["wind_direction"] == pytest.approx((100.0 - 180.0) % 360.0, abs=1e-6)

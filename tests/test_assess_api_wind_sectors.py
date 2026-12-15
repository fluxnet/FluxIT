"""The wind-direction step's sector statistics (``assess_api.wind_sectors``,
``sector_statistics``; fluxit-139).

Twelve 30-degree sectors from north: per sector the median wind speed and
sigma_w over the half-hours in it, counted, and the sectors suggested for
exclusion -- median sigma_w outside 1.5 IQR of the sector medians (either
side), or median wind speed below it -- with adjacent ones joined, across
north too. The store read takes the reduction's own columns.
``sector_statistics`` takes another count of sectors (fluxit-146).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_assess_api import site as site  # noqa: PLC0414 -- the module's store

from fluxit import assess_api
from fluxit.visualization import read_products


def _half_hours(per_sector, speed=4.0, sigma=0.4, special=None):
    """``per_sector`` half-hours in each sector, at its centre; ``special``
    maps a sector to its (count, speed, sigma)."""
    special = special or {}
    direction, u, s = [], [], []
    for i in range(12):
        n, v, sw = special.get(i, (per_sector, speed, sigma))
        # Spread across the sector, never on its edges; one value each, so
        # the medians are exact and the fences carry no rounding.
        direction += list(i * 30.0 + 15.0 + np.linspace(-14.0, 14.0, n))
        u += [v] * n
        s += [sw] * n
    return np.array(direction), np.array(u), np.array(s)


def test_a_slow_sector_and_a_turbulent_pair_across_north_are_suggested():
    d, u, s = _half_hours(20, special={3: (20, 1.0, 0.4), 11: (20, 4.0, 1.5),
                                       0: (20, 4.0, 1.5)})
    out = assess_api.sector_statistics(d, u, s)
    assert out.n == 240
    assert out.edges.tolist() == [30.0 * i for i in range(13)]
    assert out.speed.counts.tolist() == [20] * 12
    assert out.speed.minimum == 3 and out.sigma_w.minimum == 3
    assert out.speed.medians[3] == pytest.approx(1.0)
    assert out.sigma_w.medians[0] == pytest.approx(1.5)
    assert out.reasons[3] == ["speed_low"]
    assert out.reasons[0] == out.reasons[11] == ["sigma_w_high"]
    assert out.suggested == [(90.0, 120.0, "wind slow"), (330.0, 30.0, "σw high")]


def test_a_fast_sector_is_not_suggested_and_a_quiet_one_is():
    d, u, s = _half_hours(20, special={5: (20, 12.0, 0.4), 7: (20, 4.0, 0.05)})
    out = assess_api.sector_statistics(d, u, s)
    assert out.speed.high[5] and not out.speed.low[5]
    assert out.reasons[5] == []
    assert out.suggested == [(210.0, 240.0, "σw low")]


def test_adjacent_sectors_join_with_each_reason_once():
    d, u, s = _half_hours(20, special={4: (20, 1.0, 1.5), 5: (20, 1.0, 1.5),
                                       6: (20, 4.0, 1.5)})
    out = assess_api.sector_statistics(d, u, s)
    assert out.reasons[4] == ["sigma_w_high", "speed_low"]
    assert out.suggested == [(120.0, 210.0, "σw high, wind slow")]


def test_a_sector_needs_its_minimum_and_the_minimum_is_a_tenth_of_the_median():
    # Eleven sectors of 30 and one of 3: the median count is 30, so the
    # minimum is ceil(30 / 10) = 3, and the sector of three has a median.
    d, u, s = _half_hours(30, special={2: (3, 1.0, 0.4)})
    out = assess_api.sector_statistics(d, u, s)
    assert out.speed.minimum == 3
    assert np.isfinite(out.speed.medians[2]) and out.speed.low[2]
    # Of 50 a sector, ceil(5): the sector of three is left out.
    d, u, s = _half_hours(50, special={2: (3, 1.0, 0.4)})
    out = assess_api.sector_statistics(d, u, s)
    assert out.speed.minimum == 5
    assert out.speed.counts[2] == 3 and np.isnan(out.speed.medians[2])
    assert out.suggested == []


def test_the_fences_are_the_sector_medians_quartiles():
    d, u, s = _half_hours(20, special={3: (20, 1.0, 0.4)})
    out = assess_api.sector_statistics(d, u, s)
    held = out.speed.medians[np.isfinite(out.speed.medians)]
    q1, q3 = np.percentile(held, [25, 75])
    assert (out.speed.q1, out.speed.q3) == pytest.approx((q1, q3))
    assert out.speed.low_fence == pytest.approx(q1 - 1.5 * (q3 - q1))
    assert out.speed.high_fence == pytest.approx(q3 + 1.5 * (q3 - q1))


def test_fewer_than_three_sectors_suggest_nothing():
    d = np.array([10.0, 12.0, 14.0, 40.0, 42.0, 44.0])
    u = np.array([4.0, 4.0, 4.0, 0.5, 0.5, 0.5])
    out = assess_api.sector_statistics(d, u, u / 10)
    assert np.isnan(out.speed.low_fence)
    assert out.suggested == [] and all(r == [] for r in out.reasons)


def test_half_hours_without_a_direction_or_a_value_are_not_counted():
    d, u, s = _half_hours(20)
    d[:5] = np.nan
    s[20:25] = np.nan
    out = assess_api.sector_statistics(d, u, s)
    assert out.n == 235
    assert out.speed.counts[0] == 15 and out.sigma_w.counts[0] == 15
    assert out.sigma_w.counts[1] == 15 and out.speed.counts[1] == 20


def _sectors_of(n_sectors, per_sector, special):
    """``per_sector`` half-hours spread inside each of ``n_sectors`` sectors
    (never on an edge), speed 4 and sigma_w 0.4 unless ``special`` maps the
    sector to its (speed, sigma)."""
    width = 360.0 / n_sectors
    direction, u, s = [], [], []
    for i in range(n_sectors):
        v, sw = special.get(i, (4.0, 0.4))
        direction += list(i * width + width / 2 + np.linspace(-0.4, 0.4, per_sector) * width)
        u += [v] * per_sector
        s += [sw] * per_sector
    return np.array(direction), np.array(u), np.array(s)


def test_twelve_sectors_by_default_and_by_name_give_the_former_result():
    # fluxit-146: n_sectors=12 is the default and gives exactly what the
    # twelve fixed sectors gave: the former index, (d mod 360) // 30 mod 12,
    # on directions anywhere, edges included, and a hair below north.
    rng = np.random.default_rng(146)
    d = np.concatenate([rng.uniform(-720.0, 720.0, 2000),
                        np.arange(-360.0, 721.0, 30.0), [-1e-300, -1e-14, 359.99999999999994]])
    u = rng.uniform(0.5, 8.0, len(d))
    s = rng.uniform(0.1, 1.2, len(d))
    u[(np.mod(d, 360.0) // 30.0 % 12) == 4] *= 0.1
    former = (np.mod(d, 360.0) // 30.0).astype(np.int64) % 12
    default = assess_api.sector_statistics(d, u, s)
    named = assess_api.sector_statistics(d, u, s, n_sectors=12)
    for out in (default, named):
        assert out.edges.tolist() == [30.0 * i for i in range(13)]
        assert out.speed.counts.tolist() == np.bincount(former, minlength=12).tolist()
        for k in range(12):
            assert out.speed.medians[k] == float(np.median(u[former == k]))
            assert out.sigma_w.medians[k] == float(np.median(s[former == k]))
    assert default.reasons == named.reasons
    assert default.suggested == named.suggested
    assert default.reasons[4] == ["speed_low"]
    assert (120.0, 150.0, "wind slow") in default.suggested


def test_thirty_six_sectors_of_ten_degrees():
    d, u, s = _sectors_of(36, 10, {9: (1.0, 0.4), 35: (4.0, 1.5), 0: (4.0, 1.5)})
    out = assess_api.sector_statistics(d, u, s, n_sectors=36)
    assert out.edges.tolist() == pytest.approx([10.0 * i for i in range(37)])
    assert out.edges[-1] == 360.0
    assert out.n == 360
    assert out.speed.counts.tolist() == [10] * 36
    assert len(out.reasons) == 36
    assert out.reasons[9] == ["speed_low"]
    assert out.reasons[0] == out.reasons[35] == ["sigma_w_high"]
    assert out.suggested == [(90.0, 100.0, "wind slow"), (350.0, 10.0, "σw high")]


def test_a_count_that_does_not_divide_360():
    # Eleven sectors of 32.73 degrees: the edges are linspace(0, 360, 12), a
    # direction a hair below 360 is the last sector and one a hair below 0
    # the first, and the suggestions still join across north.
    d, u, s = _sectors_of(11, 10, {2: (1.0, 0.4), 10: (4.0, 1.5), 0: (4.0, 1.5)})
    d = np.concatenate([d, [359.99999999999994, -1e-300]])
    u = np.concatenate([u, [4.0, 4.0]])
    s = np.concatenate([s, [1.5, 1.5]])
    out = assess_api.sector_statistics(d, u, s, n_sectors=11)
    assert out.edges.tolist() == np.linspace(0.0, 360.0, 12).tolist()
    assert out.speed.counts.tolist() == [11] + [10] * 9 + [11]
    assert out.reasons[2] == ["speed_low"]
    assert out.reasons[0] == out.reasons[10] == ["sigma_w_high"]
    assert out.suggested == [(out.edges[2], out.edges[3], "wind slow"),
                             (out.edges[10], out.edges[1], "σw high")]


@pytest.mark.parametrize("bad", [0, -3, 2.5, True, "12"])
def test_the_sector_count_is_a_whole_number_of_at_least_one(bad):
    with pytest.raises(ValueError, match="n_sectors"):
        assess_api.sector_statistics([1.0], [1.0], [1.0], n_sectors=bad)


def test_the_arrays_must_be_one_per_half_hour():
    with pytest.raises(ValueError, match="one value per half-hour"):
        assess_api.sector_statistics([1.0, 2.0], [1.0], [1.0, 2.0])


def test_the_store_read_is_the_reductions_own_columns(site):
    out = assess_api.wind_sectors(site["store"])
    assert out.sigma_w_column == "W@A" and out.slot_seconds == 1800
    frame = read_products(site["store"], "summary",
                          ("wind_direction", "wind_speed", "std_W@A"))

    def col(name):
        return pd.to_numeric(frame[name], errors="coerce").to_numpy(float)

    again = assess_api.sector_statistics(col("wind_direction"), col("wind_speed"),
                                         col("std_W@A"))
    assert out.n == again.n == int(np.isfinite(col("wind_direction")).sum()) > 0
    np.testing.assert_array_equal(out.speed.counts, again.speed.counts)
    np.testing.assert_array_equal(out.sigma_w.counts, again.sigma_w.counts)
    np.testing.assert_array_equal(out.speed.medians, again.speed.medians)
    np.testing.assert_array_equal(out.sigma_w.medians, again.sigma_w.medians)
    assert out.suggested == again.suggested
    assert int(out.sigma_w.counts.sum()) == out.n


def test_a_period_the_store_has_not_reduced_is_refused(site):
    with pytest.raises(FileNotFoundError, match="no reduction over 60 minutes"):
        assess_api.wind_sectors(site["store"], 3600)


# -- the two norths (fluxit-240) --------------------------------------------

def test_a_magnetic_range_lands_on_the_rose_at_range_plus_d():
    turned = assess_api.ranges_in_geographic([(30.0, 60.0), (340.0, 10.0, "why")], 11.0)
    assert turned == [(41.0, 71.0), (351.0, 21.0, "why")]
    # west declination, and a range that comes to cross north
    assert assess_api.ranges_in_geographic([(5.0, 40.0)], -11.0) == [(354.0, 29.0)]


def test_geographic_and_magnetic_are_inverse_and_keep_an_end_on_north():
    ranges = [(0.0, 30.0, "a"), (330.0, 360.0, "b"), (300.0, 30.0, "c")]
    assert assess_api.ranges_in_magnetic(ranges, 0.0) == ranges
    magnetic = assess_api.ranges_in_magnetic(ranges, 30.0)
    assert magnetic == [(330.0, 360.0, "a"), (300.0, 330.0, "b"), (270.0, 360.0, "c")]
    assert assess_api.ranges_in_geographic(magnetic, 30.0) == [
        (0.0, 30.0, "a"), (330.0, 360.0, "b"), (300.0, 30.0, "c")]
    assert assess_api.ranges_in_geographic([(0.0, 360.0)], 11.0) == [(0.0, 360.0)]


def test_the_suggestion_is_given_in_both_norths():
    d, s, w = _half_hours(20, special={3: (20, 1.0, 0.4)})
    geo = assess_api.sector_statistics(d, s, w)
    assert geo.declination == 0.0 and geo.suggested_magnetic == geo.suggested
    out = assess_api.sector_statistics(d, s, w, declination=11.0)
    assert out.suggested == geo.suggested == [(90.0, 120.0, "wind slow")]
    assert out.declination == 11.0
    assert out.suggested_magnetic == [(79.0, 109.0, "wind slow")]
    with pytest.raises(ValueError, match="declination"):
        assess_api.sector_statistics(d, s, w, declination=float("nan"))


def test_the_store_read_gives_the_stores_declination(site):
    out = assess_api.wind_sectors(site["store"])
    assert out.declination == assess_api.store_declination(site["store"])
    assert out.suggested_magnetic == assess_api.ranges_in_magnetic(out.suggested,
                                                                   out.declination)

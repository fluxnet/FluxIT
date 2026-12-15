"""The vitale21 despiker follows RFlux ``despiking(variant = "v3")``.

Golden values from R 4.5.3: robfilter 4.1.6 (``rm.filter``), robustbase
0.99-7 (``Qn``), zoo 1.8-15, on the numpy-reproducible series below; the
v3 run is RFlux's code with the jitter switched off (its ``rnorm`` is
unseeded), docs/evidence/2026-09-12-overnight.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from fluxit.steps.raw.despike_raw_data import despiking_vitale21
from fluxit.steps.raw.qc_tests._common import qn_rb


def _kernels():
    """The compiled despike kernels; the test skips where they are not built
    (an install without a C compiler)."""
    return pytest.importorskip("fluxit.steps.raw._despike_kernels",
                               reason="the _despike_kernels extension is not built")


def rm_filter(*args):
    return _kernels().rm_filter(*args)


def rolling_qn(*args):
    return _kernels().rolling_qn(*args)


def _rm_series():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.standard_normal(400)) + 5 * np.sin(np.arange(400) / 20)
    x[[50, 51, 200, 300]] += [15, -12, 30, -25]
    return x


def _v3_series():
    rng = np.random.default_rng(11)
    n = 3000
    x = 400 + np.cumsum(0.05 * rng.standard_normal(n)) + 0.3 * rng.standard_normal(n)
    for i in rng.choice(n, 25, replace=False):
        x[i] += rng.choice([-1, 1]) * rng.uniform(3, 8)
    x[1500:1504] = np.nan
    return x


# robfilter::rm.filter(x, width = 21): (index, level, slope)
RM_W21 = [
    (0, -0.039926273483998, 0.0409000888402813),
    (5, 0.164574170717408, 0.0409000888402813),
    (10, 0.369074614918815, 0.0409000888402813),
    (50, 2.60073078966219, -0.0577701558870873),
    (51, 1.91333241806078, -0.185596952486015),
    (200, 7.27508353787431, -0.172291595996821),
    (300, 17.1663336229947, -0.615465274371722),
    (389, 15.3592542499453, 0.387430051672433),
    (399, 19.2335547666697, 0.387430051672433),
]

# RFlux v3 (wsignal = wscale = 21, zth = 5, 0.01 floor, jitter off): 0-based spikes
V3_SPIKES = [132, 182, 333, 780, 893, 976, 982, 1475, 1493, 1559, 1629, 1686,
             1718, 1834, 1937, 2054, 2066, 2270, 2278, 2287, 2794, 2799, 2852, 2884]


def test_rm_filter_matches_robfilter():
    level, slope = rm_filter(_rm_series(), 21)
    for i, lv, sl in RM_W21:
        assert level[i] == pytest.approx(lv, abs=1e-12)
        assert slope[i] == pytest.approx(sl, abs=1e-12)


def test_rm_filter_rejects_bad_widths():
    with pytest.raises(ValueError):
        rm_filter(np.arange(10.0), 4)
    with pytest.raises(ValueError):
        rm_filter(np.arange(10.0), 3)
    with pytest.raises(ValueError):
        rm_filter(np.arange(5.0), 7)


def test_rolling_qn_is_qn_rb_on_every_full_window():
    x = _rm_series()
    rq = rolling_qn(x, 21, 1, True)
    for t in range(len(x)):
        if 10 <= t <= len(x) - 11:
            assert rq[t] == qn_rb(x[t - 10:t + 11])
        else:
            assert np.isnan(rq[t])
    stepped = rolling_qn(x, 21, 3, True)
    assert np.isfinite(stepped[10]) and np.isnan(stepped[11]) and np.isfinite(stepped[13])


def test_rolling_qn_na_handling():
    x = _rm_series()
    x[100] = np.nan
    omit = rolling_qn(x, 21, 1, True)
    keep = rolling_qn(x, 21, 1, False)
    assert np.isfinite(omit[100]) and np.isnan(keep[100])     # R: Qn(x) is NA with NA


@pytest.mark.parametrize("by", [1, 3])
def test_vitale21_reproduces_rflux_v3(by):
    out = despiking_vitale21(_v3_series(), 21, 21, wby=by, zth=5,
                             noise_rel=0.0, floor=0.01)
    assert out["spike_loc"] == V3_SPIKES


def test_vitale21_floor_is_in_the_columns_units():
    """In mol/mol a literal 0.01 floor would hide every CO2 spike."""
    rng = np.random.default_rng(2)
    co2 = 400e-6 + 1e-7 * rng.standard_normal(3000)
    co2[[500, 1500]] += 5e-6
    raw_units_floor = despiking_vitale21(co2, 21, 21, noise_rel=0.0, floor=0.01)
    si_floor = despiking_vitale21(co2, 21, 21, noise_rel=0.0, floor=1e-8)
    assert raw_units_floor["spike_loc"] == []
    assert {500, 1500} <= set(si_floor["spike_loc"])

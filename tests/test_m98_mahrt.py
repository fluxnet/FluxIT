"""The Mahrt (1998) non-stationarity ratio counts every record alike.

Mahrt (1998), section 4c: the period is cut into I records of J segments;
each record's within-record spread of its segment fluxes divides by J - 1
(Eq. 8), and the spreads are averaged over the records; RE = s_wi / sqrt(J)
(Eq. 9); the between-record spread divides by I - 1 (Eq. 10); NR = s_btw / RE
(Eq. 11). RFlux's ``mahrt()`` divides the sixth record's spread by the
slot's number of segments (36) where records 1-5 divide by 5, which shrinks
that record's spread by sqrt(5/36) and raises the ratio by about 12 % when
the six records are alike. fluxit follows Mahrt (fluxit-243, DESIGN.md D37).

The reference below is written from the paper with fluxit's segmentation
(RFlux's: records of WL = 2995 or 5995 pairs, segments of WL/6 at R's
fractional starts, NA rows dropped first), and with the two departures from
Mahrt that fluxit keeps (DESIGN.md D37): segments compared with the record's
own covariance, and the between-record spread taken round the whole
period's covariance.
"""
from __future__ import annotations

import numpy as np
import pytest

from fluxit.steps.raw.qc_tests import per_flux as pf

#: Pairs in a slot of six whole records: 10 Hz (WL 2995) and 20 Hz (WL 5995).
SIX_RECORDS = {2995: 6 * 2995, 5995: 6 * 5995}


def _window_covs(w: np.ndarray, s: np.ndarray, width: float) -> np.ndarray:
    """Covariance in consecutive windows as R's zoo::rollapply(by = width)
    places them: the k-th starts at trunc(1 + k * width) and spans
    trunc(width) pairs."""
    n_win = int((w.size - width) / width + 1e-10) + 1
    span = int(width)
    out = []
    for k in range(n_win):
        a = int(1.0 + k * width) - 1
        out.append(np.cov(w[a:a + span], s[a:a + span], ddof=1)[0, 1])
    return np.asarray(out)


def _ratio(w: np.ndarray, s: np.ndarray, sixth: str = "mahrt") -> float:
    """Mahrt's Eqs. 8-11 on six records of six segments. ``sixth="rflux"``
    divides the sixth record's spread by the number of segments instead."""
    wl = 5995 if w.size > 20000 else 2995
    records = _window_covs(w, s, float(wl))
    segments = _window_covs(w, s, wl / 6.0)
    assert (records.size, segments.size) == (6, 36)
    whole = np.cov(w, s, ddof=1)[0, 1]
    s_btw = np.sqrt(np.sum((records - whole) ** 2) / (records.size - 1))
    spreads = []
    for i in range(records.size):
        seg = segments[6 * i: 6 * i + 6]
        div = segments.size if (sixth == "rflux" and i == 5) else seg.size - 1
        spreads.append(np.sqrt(np.sum((seg - records[i]) ** 2) / div))
    return float(s_btw / (np.mean(spreads) / np.sqrt(len(spreads))))


def _record(rng: np.random.Generator, wl: int, coupling: float) -> tuple[np.ndarray, np.ndarray]:
    """One record of w and a scalar whose flux drifts within the record, so
    its segments' fluxes spread by an amount ``coupling`` sets."""
    w = rng.standard_normal(wl)
    s = 0.5 * w + rng.standard_normal(wl)
    s += coupling * np.sin(np.linspace(0.0, 2.0 * np.pi, wl)) * w
    return w, s


@pytest.mark.parametrize("wl", sorted(SIX_RECORDS))
def test_the_ratio_is_mahrts_eqs_8_to_11(wl):
    rng = np.random.default_rng(243)
    w = rng.standard_normal(SIX_RECORDS[wl])
    s = 0.4 * w + rng.standard_normal(w.size)
    s += 0.8 * np.sin(np.linspace(0.0, 9.0 * np.pi, w.size)) * w
    got = pf._m98_pair(w, s)
    assert got == pytest.approx(_ratio(w, s), rel=1e-12)
    assert got != pytest.approx(_ratio(w, s, sixth="rflux"), rel=1e-3)


@pytest.mark.parametrize("wl", sorted(SIX_RECORDS))
def test_six_identical_records_count_alike(wl):
    """One record six times over, each copy with its own means: every
    record's spread is the one record's, so their mean is too, and the
    ratio is sqrt(6) s_btw / s_wi. RFlux's sixth divisor gives
    6 / (5 + sqrt(5/36)) = 1.117 times as much."""
    rng = np.random.default_rng(1998)
    w1, s1 = _record(rng, wl, coupling=1.0)
    shifts = [(0.0, 0.0), (0.3, -0.2), (-0.1, 0.4), (0.2, 0.1), (-0.3, -0.3), (0.1, 0.5)]
    w = np.concatenate([w1 + a for a, _ in shifts])
    s = np.concatenate([s1 + b for _, b in shifts])

    seg = _window_covs(w1, s1, wl / 6.0)
    one = np.cov(w1, s1, ddof=1)[0, 1]
    s_wi = np.sqrt(np.sum((seg - one) ** 2) / 5.0)
    records = _window_covs(w, s, float(wl))
    s_btw = np.sqrt(np.sum((records - np.cov(w, s, ddof=1)[0, 1]) ** 2) / 5.0)

    got = pf._m98_pair(w, s)
    assert got == pytest.approx(np.sqrt(6.0) * s_btw / s_wi, rel=1e-9)
    assert _ratio(w, s, sixth="rflux") / got == pytest.approx(
        6.0 / (5.0 + np.sqrt(5.0 / 36.0)), rel=1e-9)


@pytest.mark.parametrize("wl", sorted(SIX_RECORDS))
def test_the_ratio_does_not_depend_on_which_record_is_last(wl):
    """Six records whose fluxes drift by different amounts, put in every
    order that makes another one last: the ratio is the same. Under
    RFlux's sixth divisor it is not, so the test tells the two apart."""
    rng = np.random.default_rng(42)
    records = [_record(rng, wl, coupling=c) for c in (0.2, 1.6, 0.5, 2.0, 0.9, 1.2)]
    ours, rflux = [], []
    for k in range(6):
        order = records[k:] + records[:k]
        w = np.concatenate([r[0] for r in order])
        s = np.concatenate([r[1] for r in order])
        ours.append(pf._m98_pair(w, s))
        rflux.append(_ratio(w, s, sixth="rflux"))
    assert max(ours) == pytest.approx(min(ours), rel=1e-9)
    assert max(rflux) / min(rflux) > 1.05


def test_a_record_divides_by_its_own_segments_less_one():
    assert pf._within_record_spread(np.array([1.0, 2.0, 3.0]), 2.0) == pytest.approx(1.0)
    assert pf._within_record_spread(np.array([1.0, 3.0]), 2.0) == pytest.approx(np.sqrt(2.0))
    assert np.isnan(pf._within_record_spread(np.array([1.0]), 2.0))

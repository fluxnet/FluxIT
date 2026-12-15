"""Sonic sensible-heat humidity correction: the (1 + 0.51·q̄) denominator.

Kaimal & Gaynor (1991): Ts = T(1 + 0.51 q), so
    w'T' = [w'Ts' − 0.51 T̄ w'q'] / (1 + 0.51 q̄).
fluxit applied the numerator (each covariance with its own SCF) but was missing
the denominator, leaving H ~0.35 % too high.
"""
import pytest

from fluxit.steps.flux.fluxes import _apply_humidity_correction


def _run(q):
    """H after the humidity correction for a given mean specific humidity q."""
    td = {"RHO_CP": 1200.0, "TA": 293.0, "RHO_AIR": 1.2,
          "LAMBDA": 2.45e6, "Q": q}
    energy = {"H": {"raw": {"raw": 100.0}}}
    fx = {"matter": {"H2O_MIXING_RATIO@B": {"raw": {"raw": 2e-4}}}}
    _apply_humidity_correction(energy, fx, td)
    return energy["H"]["humidity"]["raw"]


def test_denominator_divides_by_one_plus_051q():
    # q=0 → denominator 1 (the old numerator-only result); q>0 → divided by
    # (1 + 0.51 q), the same numerator.
    no_q = _run(0.0)
    with_q = _run(0.01)
    assert with_q == pytest.approx(no_q / (1.0 + 0.51 * 0.01), rel=1e-12)
    assert with_q < no_q                       # H comes down


def test_humid_site_magnitude():
    # Campaign median q̄ ≈ 0.0068 → ~0.35 % reduction.
    base = _run(0.0)
    humid = _run(0.0068)
    drop = (base - humid) / base
    assert 0.003 < drop < 0.004

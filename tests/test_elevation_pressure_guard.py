"""Guard against the EP altitude=-9999 'missing' sentinel inflating fluxes.

Some EP .metadata files carry ``altitude=-9999`` (a missing sentinel). FluxIT's
barometric-pressure fallback, P = 101300·exp(-h/8200), turns -9999 m into
P ≈ 343 kPa → ρ ≈ 4.2 kg/m³ → every density-bearing flux (H/LE/FC/FH2O/TAU)
inflated ~3.4×. The fix rejects implausible elevations and falls back to the
sea-level default (101325 Pa). These pin:

  * the ``plausible_elevation`` guard (the robust backstop), and
  * the end-to-end thermodynamics fallback: an implausible site elevation
    yields sea-level pressure and ρ ≈ 1.2, not ~4.2.
"""
from __future__ import annotations

import math

import pytest

from fluxit.constants import RD, plausible_elevation
from fluxit.aggregates import Aggregates
from fluxit.steps.flux.thermodynamics import thermodynamics_driver, _mag


# ── The guard itself ────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", [-9999, -9999.0, "-9999", -1000.1, -5000,
                                   9000.1, 1e9, float("nan"), float("inf"),
                                   None, "", "N/A"])
def test_implausible_elevation_rejected(value):
    assert plausible_elevation(value) is None


@pytest.mark.parametrize("value,expected", [
    (-500.0, -500.0), (0, 0.0), ("103", 103.0), (40, 40.0),
    (1500.5, 1500.5), (9000, 9000.0)])
def test_plausible_elevation_passes_through(value, expected):
    assert plausible_elevation(value) == pytest.approx(expected)


# ── End-to-end: thermodynamics barometric fallback ─────────────────────────

_TA_K = 290.0


def _pressure_for_elevation(elevation) -> float:
    """Run the thermodynamics driver with only a sonic temperature in stats
    (so the pressure path takes the elevation barometric fallback) and return
    the resolved atmospheric pressure PA [Pa]. Density is ρ ∝ P at fixed T, so
    PA is the load-bearing quantity for the flux-inflation bug."""
    res = Aggregates()
    res.st = {"T_SONIC@A": _TA_K}          # 290 K mean → sonic_id auto-derives
    md = {"Site": {"elevation": elevation}}
    _, _, res = thermodynamics_driver({}, md, res)
    return _mag(res.td.get("PA"), "Pa")


def _dry_air_density(pa: float) -> float:
    """Implied dry-air density ρ = P / (RD·T) [kg/m³] at the test temperature."""
    return pa / (RD * _TA_K)


def test_sentinel_elevation_gives_sea_level_pressure():
    """altitude=-9999 → sea-level pressure (~101325 Pa) and ρ≈1.2, NOT the
    ~343 kPa / ρ≈4.2 that triggered the 3.4× flux inflation."""
    pa = _pressure_for_elevation(-9999)
    assert pa == pytest.approx(101325.0, rel=1e-6)
    assert 1.1 < _dry_air_density(pa) < 1.3, pa


def test_valid_elevation_still_used():
    """A real elevation still drives the barometric fallback (≈ ISA at 100 m)."""
    pa = _pressure_for_elevation(100.0)
    expected = 101325.0 * (1.0 - 0.0065 * 100.0 / 288.15) ** 5.2561
    assert pa == pytest.approx(expected, rel=1e-6)
    assert 1.1 < _dry_air_density(pa) < 1.3, pa


def test_sentinel_vs_valid_density_ratio_is_gone():
    """The buggy ρ-ratio (-9999 vs 100 m) was ~3.4×; the guard collapses it to ~1."""
    rho_bad = _dry_air_density(_pressure_for_elevation(-9999))
    rho_ok = _dry_air_density(_pressure_for_elevation(100.0))
    assert rho_bad / rho_ok == pytest.approx(1.0, abs=0.02)

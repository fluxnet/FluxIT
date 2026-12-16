"""HL09 projects the sensor separation on the wind in the magnetic frame.

The analyser's ``offset_north`` / ``offset_east`` are entered against local
magnetic north, like every angle a user gives (DESIGN.md D16, fluxit-059),
so Horst & Lenschow (2009)'s along- and cross-wind separations come from the
slot's magnetic direction ``WD_MAG``, not from the reported ``WD``, which
adds ``[Site] magnetic_offset``. With no declination the two are one number
and nothing changes.
"""
from __future__ import annotations

import math

import pytest

from fluxit.steps.flux.spectral_corrections import _hl09_addcf, _hl09_wind_direction

# A 20 cm northward separation, sonic at 3 m, neutral: the cross-wind term
# depends strongly on the angle between the wind and the separation.
_GEOMETRY = {"mode": "full", "z": 3.0, "d": 0.0, "zL": 0.0,
             "nsep": 0.20, "esep": 0.0, "vsep": 0.0}


def _addcf(wd: float) -> float:
    return _hl09_addcf(WD=wd, **_GEOMETRY)


def test_the_separation_is_projected_on_the_magnetic_direction():
    """Declination +12.35: a wind from 90 deg magnetic is reported as 102.35.
    The separation points to magnetic north, so the wind is exactly across
    it, and the factor is the one for WD_MAG = 90, not for WD = 102.35."""
    tu = {"WD_MAG": 90.0, "WD": 102.35}
    md = {"Site": {"magnetic_offset": 12.35}}
    wd = _hl09_wind_direction(tu, md)
    assert wd == 90.0
    assert _addcf(wd) == _addcf(90.0)
    assert not math.isclose(_addcf(90.0), _addcf(102.35), rel_tol=1e-6)


def test_wd_mag_wins_whatever_the_metadata_says():
    """WD_MAG is computed where WD is; the declination is not applied twice."""
    tu = {"WD_MAG": 45.0, "WD": 57.35}
    assert _hl09_wind_direction(tu, {"Site": {"magnetic_offset": 99.0}}) == 45.0


def test_without_wd_mag_the_declination_is_taken_off_wd():
    """A custom raw step may write only WD: the magnetic direction is then
    WD less the declination in force, across north as well."""
    md = {"Site": {"magnetic_offset": 12.35}}
    assert _hl09_wind_direction({"WD": 102.35}, md) == pytest.approx(90.0, abs=1e-9)
    assert _hl09_wind_direction({"WD": 5.0}, md) == pytest.approx(352.65, abs=1e-9)
    assert _hl09_wind_direction({}, md) is None


def test_with_no_declination_hl09_is_unchanged():
    """WD_MAG equals WD without a declination, so the factor is the one
    computed before fluxit-059 from WD."""
    tu = {"WD_MAG": 137.3, "WD": 137.3}
    wd = _hl09_wind_direction(tu, {"Site": {"magnetic_offset": 0.0}})
    assert _addcf(wd) == _addcf(tu["WD"])

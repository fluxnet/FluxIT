"""The spectral corrections' slot pressure is the EC pressure thermodynamics takes (fluxit-220).

The statistics name a pressure ``PA@<handle>``. ``_resolve_pressure`` looked
up a bare ``PA``, ``P`` or ``PRESS``, so the measured pressure was never
found and every slot took the estimate from the site elevation; ``P`` is
precipitation in biomet. It now reads ``thermodynamics.ec_pressures`` -- the
sonic's own, then any instrument's -- under the plausibility judgement
thermodynamics makes, and falls back to the elevation as before. The
pressure reaches the numbers through ``moncrieff97.diffusivity = fuller66``.
"""
from __future__ import annotations

import pint
import pytest

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.steps.flux.spectral_corrections import (
    _resolve_deployment,
    _resolve_pressure,
)
from fluxit.steps.flux.thermodynamics import thermodynamics_driver

ELEV = 1356.0                                                        # Logan
P_ELEV = 101325.0 * (1.0 - 0.0065 * ELEV / 288.15) ** 5.2561        # ~86.6 kPa
#: The spectral corrections' own elevation estimate, unchanged by fluxit-220.
P_SPECTRAL_ELEV = 101325.0 * (1.0 - 2.25577e-5 * ELEV) ** 5.25588


def _md(elevation=str(ELEV)):
    return {"Site": {"elevation": elevation}}


def test_the_measured_pressure_is_read_under_the_name_the_statistics_give_it():
    st = {"T_SONIC@A": 300.0, "PA@A": P_ELEV * 1.02, "PA@A_STD": 15.0}
    assert _resolve_pressure(_md(), st, "A") == pytest.approx(P_ELEV * 1.02)


def test_the_sonics_own_pressure_first_then_any_instruments():
    st = {"PA@B": P_ELEV * 0.98, "PA@A": P_ELEV * 1.02}
    assert _resolve_pressure(_md(), st, "A") == pytest.approx(P_ELEV * 1.02)
    assert _resolve_pressure(_md(), {"PA@B": P_ELEV * 0.98}, "A") == pytest.approx(P_ELEV * 0.98)


def test_a_missing_or_implausible_measured_pressure_gives_way_to_the_elevation():
    for st in ({"PA@A": float("nan"), "PA@A_STD": P_ELEV},     # a summary is not a pressure
               {"PA@A": P_ELEV / 1000.0},                     # kPa read as Pa
               {"PA@A": 101325.0}):                           # a sea-level default at 1356 m
        assert _resolve_pressure(_md(), st, "A") == pytest.approx(P_SPECTRAL_ELEV)
    assert _resolve_pressure(_md(None), {"PA@A": float("nan")}, "A") is None


@pytest.mark.parametrize("elevation", ["-9999", -9999.0, "-6999", -6999, float("nan"), "NaN"])
def test_a_missing_value_sentinel_elevation_is_a_missing_elevation(elevation):
    """fluxit-222: the fallback took -9999 m as an elevation, about 295 kPa."""
    assert _resolve_pressure(_md(elevation), {}, "A") is None
    assert _resolve_pressure(_md(elevation), {"PA@A": float("nan")}, "A") is None
    # A measured pressure is still judged, inside the bounds any site has.
    assert _resolve_pressure(_md(elevation), {"PA@A": P_ELEV}, "A") == pytest.approx(P_ELEV)


@pytest.mark.parametrize("key", ["P", "PRESS"])
def test_p_and_press_are_never_a_pressure(key):
    st = {key: P_ELEV * 1.02}
    assert _resolve_pressure(_md(), st, "A") == pytest.approx(P_SPECTRAL_ELEV)
    assert _resolve_pressure(_md(None), st, "A") is None


def _quantity_kpa(pa):
    return pint.UnitRegistry().Quantity(pa / 1000.0, "kPa")


@pytest.mark.parametrize("pa", [P_ELEV * 1.02, P_ELEV * 0.93, _quantity_kpa(P_ELEV * 1.05)])
def test_thermodynamics_and_the_spectral_corrections_take_the_same_pressure(pa):
    st = {"T_SONIC@A": 300.0, "H2O_MIXING_RATIO@A": 0.01, "PA@A": pa, "PA@A_STD": 20.0}
    cfg = normalize_cfg({}, "x.ini")
    res = SonicResults(anemometer_id="A", st=dict(st))
    _, _, res = thermodynamics_driver(cfg, _md(), res, bm=None, primary_h2o_ga="A")
    td_pa = float(getattr(res.td["PA"], "magnitude", res.td["PA"]))
    expected = pa.to("Pa").magnitude if hasattr(pa, "to") else pa
    assert td_pa == pytest.approx(expected, rel=1e-12)
    assert _resolve_deployment(_md(), "A", {}, st, cfg)["PA"] == pytest.approx(td_pa, rel=1e-12)

"""A pressure judged per slot against the site's elevation (task 086).

A PA (EC or biomet) further than ``flux_computation.pressure_tolerance``
(10 %) from the pressure at the site's elevation is taken as a missing one
by thermodynamics, the drift step and the classing RH; without a plausible
elevation, the drift step's bounds (30-115 kPa).
"""
from __future__ import annotations

import pytest

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.onboard_products import ec_classing_rh
from fluxit.plausibility import elevation_pressure, pressure_plausible
from fluxit.steps.flux.thermodynamics import thermodynamics_driver

ELEV = 1356.0                                      # Logan
P_ELEV = 101325.0 * (1.0 - 0.0065 * ELEV / 288.15) ** 5.2561   # ~86.6 kPa


def test_the_reference_is_thermodynamics_fallback():
    assert elevation_pressure(ELEV) == pytest.approx(P_ELEV)
    cfg = {"flux_computation.barometric_pressure_formula": "campbell_norman"}
    assert elevation_pressure("1356", cfg) == pytest.approx(101300.0 * 2.718281828 ** (-ELEV / 8200), rel=1e-6)
    assert elevation_pressure(-9999) is None and elevation_pressure(None) is None


@pytest.mark.parametrize("pa, ok", [(P_ELEV, True), (P_ELEV * 1.09, True),
                                    (P_ELEV * 0.91, True), (P_ELEV * 1.11, False),
                                    (P_ELEV * 0.89, False), (101325.0, False),
                                    (P_ELEV / 1000.0, False), (float("nan"), False)])
def test_ten_percent_of_the_elevation_pressure(pa, ok):
    assert pressure_plausible(pa, ELEV) is ok


def test_the_tolerance_is_a_project_key():
    cfg = {"flux_computation.pressure_tolerance": "0.2"}
    assert pressure_plausible(101325.0, ELEV, cfg)


def test_without_an_elevation_the_bounds_decide():
    assert pressure_plausible(101325.0, None) and pressure_plausible(30_000.0, -9999)
    assert not pressure_plausible(1013.25, None) and not pressure_plausible(120_000.0, None)


def _pa_used(st_pa=None, bm=None, elevation=str(ELEV)):
    st = {"T_SONIC@A": 300.0, "H2O_MIXING_RATIO@A": 0.01}
    if st_pa is not None:
        st["PA@A"] = st_pa
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": elevation}}
    _, _, res = thermodynamics_driver(normalize_cfg({}, "x.ini"), md, res, bm=bm,
                                      primary_h2o_ga="A")
    return getattr(res.td["PA"], "magnitude", res.td["PA"])


def test_thermodynamics_takes_an_implausible_pa_as_missing():
    assert _pa_used(P_ELEV * 1.02) == pytest.approx(P_ELEV * 1.02)
    assert _pa_used(P_ELEV / 1000.0) == pytest.approx(P_ELEV)      # kPa read as Pa
    assert _pa_used(101325.0) == pytest.approx(P_ELEV)              # a sea-level default
    # an implausible biomet PA gives way to the EC system's, as a NaN one does
    assert _pa_used(P_ELEV * 0.98, bm={"PA": 0.0}) == pytest.approx(P_ELEV * 0.98)
    assert _pa_used(P_ELEV * 0.98, bm={"PA": P_ELEV}) == pytest.approx(P_ELEV)
    # no plausible elevation: the bounds
    assert _pa_used(1013.25, elevation="-9999") == pytest.approx(101325.0)
    assert _pa_used(95_000.0, elevation="-9999") == pytest.approx(95_000.0)


def test_the_classing_rh_takes_it_as_missing_too():
    kw = {"h2o_mean": 0.01, "h2o_form": "MR", "t_sonic_k": 290.0, "elevation_m": ELEV}
    missing = ec_classing_rh(p_pa=None, **kw)
    assert ec_classing_rh(p_pa=P_ELEV / 1000.0, **kw) == pytest.approx(missing)
    assert ec_classing_rh(p_pa=P_ELEV * 1.05, **kw) != pytest.approx(missing)

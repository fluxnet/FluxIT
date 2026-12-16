"""An open path's vapour pressure at thermodynamics' air temperature (task 107).

A molar density relates to a partial pressure through the temperature of the
air in the path: ``e = MD R T``. Where the slot's air temperature is a TA
probe or a biomet TA, thermodynamics forms ``e`` at it. Where there is none,
the air temperature is the sonic corrected for humidity from this same ``e``
(``T = T_s / (1 + 0.51 q)``), and the two are solved together
(``plausibility.open_path_mole_fraction``). Until task 107 that ``e`` was
formed at the uncorrected sonic, a virtual-like temperature 1-2 K above the
air from humidity alone, so ``e``, RH, the dry-air density and the humidity
of the sonic correction were all a little off, and the H2O mole fraction the
output gives did not equal ``e / P``. The classing RH follows (D4882).
"""
from __future__ import annotations

import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.constants import MW, RD, RU, RV
from fluxit.onboard_products import ec_classing_rh
from fluxit.plausibility import humidity_corrected_sonic, open_path_mole_fraction
from fluxit.steps.flux.thermodynamics import (
    ec_humidity,
    slot_pressure,
    thermodynamics_driver,
)

_ELEV = 300.0
_MD = {"Site": {"elevation": _ELEV}}
_TS = 298.0          # K, the sonic mean
_H2O = 0.70          # mol/m^3, the open path's H2O molar density


def _td(st: dict, bm: dict | None = None) -> dict:
    res = SonicResults(anemometer_id="A", st=dict(st))
    _cfg, _md, res = thermodynamics_driver({}, dict(_MD), res, science_variables=slot_science(res.st), bm=bm or {})
    return res.td


def _mag(v, unit):
    return float(v.to(unit).magnitude if hasattr(v, "to") else v)


def _pressure() -> float:
    p, _source = slot_pressure({}, elevation=_ELEV)
    return float(p)


def _stats(**extra) -> dict:
    return {"T_SONIC@A": _TS, "H2O_MD@C": _H2O, **extra}


def test_at_a_ta_probe_e_is_formed_at_the_probe():
    td = _td(_stats(**{"TA@A": 296.4}))
    assert td["TA_SOURCE"] == "ec"
    assert _mag(td["E"], "Pa") == pytest.approx(_H2O * RU * 296.4, rel=1e-12)
    assert _mag(td["H2O_MOLE_FRACTION@C"], "mol/mol") == pytest.approx(
        _mag(td["E"], "Pa") / _pressure(), rel=1e-12)


def test_at_a_biomet_ta_e_is_formed_at_the_biomet_ta():
    td = _td(_stats(), bm={"TA": 296.1})
    assert td["TA_SOURCE"] == "biomet"
    assert _mag(td["E"], "Pa") == pytest.approx(_H2O * RU * 296.1, rel=1e-12)
    rh = ec_classing_rh(h2o_mean=_H2O, h2o_form="MD", t_sonic_k=_TS, p_pa=None,
                        elevation_m=_ELEV, cfg={}, bm={"TA": 296.1})
    assert rh == pytest.approx(_mag(td["RH"], "percent"), rel=1e-12)


def test_without_a_ta_e_and_the_corrected_sonic_are_solved_together():
    td = _td(_stats())
    assert td["TA_SOURCE"] == "sonic"
    p = _pressure()
    t = _mag(td["TA"], "K")
    e = _mag(td["E"], "Pa")
    # e is the molar density's at the air temperature taken ...
    assert e == pytest.approx(_H2O * RU * t, rel=1e-12)
    # ... and that air temperature is the sonic corrected with that e's q
    q = (e / RV) / ((p - e) / RD + e / RV)
    assert t * (1.0 + 0.51 * q) == pytest.approx(_TS, rel=1e-13)
    assert _mag(td["Q"], "dimensionless") == pytest.approx(q, rel=1e-12)
    # the TA checks' corrected sonic is the same temperature
    assert float(humidity_corrected_sonic(_TS, _H2O, "MD", p)) == pytest.approx(t, rel=1e-13)
    # the uncorrected sonic is 1-2 K warm, and e at it was 0.5 % high
    assert 1.0 < _TS - t < 2.0
    assert _H2O * RU * _TS / e - 1.0 == pytest.approx((_TS - t) / t, rel=1e-9)
    # the dry-air density and the output's mole fraction follow the same e
    assert _mag(td["RHO_D"], "kg/m^3") == pytest.approx((p - e) / (RD * t), rel=1e-12)
    assert _mag(td["H2O_MOLE_FRACTION@C"], "mol/mol") == pytest.approx(e / p, rel=1e-12)
    # the classing RH and ec_humidity are thermodynamics' (D4882)
    assert ec_humidity(_H2O, "MD", pa=p, t_sonic_k=_TS) == pytest.approx((e, t), rel=1e-12)
    rh = ec_classing_rh(h2o_mean=_H2O, h2o_form="MD", t_sonic_k=_TS, p_pa=None,
                        elevation_m=_ELEV, cfg={})
    assert rh == pytest.approx(_mag(td["RH"], "percent"), rel=1e-12)


def test_the_fixed_point_has_converged():
    """Eight steps leave the solve at its fixed point even in hot, wet air
    (40 mmol/mol at 313 K, the contraction largest)."""
    md, ts, p = 1.6, 315.0, 100000.0
    x = float(open_path_mole_fraction(md, ts, p))
    q = x * MW["H2O"] / (x * MW["H2O"] + (1 - x) * MW["AIR"])
    e = md * RU * ts / (1.0 + 0.51 * q)
    assert x == pytest.approx(e / p, rel=1e-15)

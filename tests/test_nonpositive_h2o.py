"""An H2O mean at or below zero is unknown humidity, as in EddyPro (task 082).

BE-Vie and DK-Sor (the e2e sets): in dry, cold air the analyser's H2O mean
reads -0.5 to -3 mmol/mol. Thermodynamics took it as a negative mole
fraction and a negative e, and computed moist air with it; EddyPro computes
rho_w only for chi(h2o) > 0 and leaves e, RH unknown otherwise
(src_rp/flux_params.f90:125-151), so it takes dry air, keeps the sonic
uncorrected where it has no TA (236-247) and leaves H without its humidity
correction (Ambient%Q >= 0, fluxes23_rp.f90:158-169).

A mean at or below zero is now taken exactly as a NaN mean: dry air, e, RH,
q and sigma unknown, the TA check not made. A biomet RH in use still comes
first; the raw file's RH is not a stand-in (it may be a cell's). The gas
columns stay as measured.
"""
from __future__ import annotations

import math

import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.constants import RD, RU, RV
from fluxit.steps.flux.fluxes import _apply_humidity_correction
from fluxit.steps.flux.thermodynamics import AIR_DENSITY_DRY_AIR, thermodynamics_driver

TS = 271.4            # K, the sonic mean: cold air
P = 100_100.0         # Pa

#: One unknown humidity per form: -1 mmol/mol, and an open path's molar
#: density of the same sign (mol m-3).
NEGATIVE = [("H2O_MIXING_RATIO@B", -1e-3), ("H2O_MOLE_FRACTION@B", -1e-3),
            ("H2O_MOLAR_DENSITY@B", -0.045)]
ZERO = [(key, 0.0) for key, _ in NEGATIVE]


def _mag(v):
    return getattr(v, "magnitude", v)


def _es(t: float) -> float:
    """Saturation vapour pressure (Pa) as thermodynamics computes it, with
    EddyPro's e = 2.718281828 (flux_params.f90:62)."""
    return 2.718281828 ** (77.345 + 0.0057 * t - 7235.0 / t) / t ** 8.2


def _td(st, bm=None):
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": "40"},
          "instrument.A": {"id": "sonic", "type": "anemometer", "model": "gill_hs"},
          "instrument.B": {"id": "irga", "type": "gas_analyzer", "model": "li7200"}}
    _, _, res = thermodynamics_driver(normalize_cfg({}, "x.ini"), md, res, science_variables=slot_science(res.st), bm=bm,
                                      primary_h2o_ga="B")
    return res.td


def _assert_dry_air(td: dict, t: float) -> None:
    """EddyPro's dry-air branch, by hand (flux_params.f90:294-301, 326)."""
    rho_d = P / (RD * t)
    cpd = 1005.0 + (t - 273.15 + 23.12) ** 2 / 3364.0
    assert _mag(td["TA"]) == pytest.approx(t, rel=1e-12)
    assert _mag(td["PD"]) == pytest.approx(P, rel=1e-12)
    assert _mag(td["RHO_D"]) == pytest.approx(rho_d, rel=1e-12)
    assert _mag(td["RHO_AIR"]) == pytest.approx(rho_d, rel=1e-12)
    assert _mag(td["RHO_CP"]) == pytest.approx(cpd * rho_d, rel=1e-12)
    assert _mag(td["VD"]) == pytest.approx(RU * t / P, rel=1e-12)
    assert td["AIR_DENSITY_ASSUMPTION"] == AIR_DENSITY_DRY_AIR
    for key in ("E", "RH", "RHO_W", "Q", "SIGMA"):
        v = td.get(key)
        assert v is None or not math.isfinite(_mag(v)), key


@pytest.mark.parametrize("key,value", NEGATIVE + ZERO)
def test_a_mean_at_or_below_zero_takes_dry_air_at_the_uncorrected_sonic(key, value):
    """No TA: EddyPro's Ambient%Ta is Mean(ts) where Q is not positive."""
    td = _td({"T_SONIC@A": TS, "PA@B": P, key: value})
    _assert_dry_air(td, TS)
    assert td["TA_SOURCE"] == "sonic"


@pytest.mark.parametrize("key,value", NEGATIVE + ZERO)
def test_the_gas_columns_stay_as_measured(key, value):
    td = _td({"T_SONIC@A": TS, "PA@B": P, key: value})
    form = key.split("@")[0]
    assert _mag(td[f"{form}@B"]) == value


def test_a_small_positive_mean_stays_moist():
    chi = 1e-5
    td = _td({"T_SONIC@A": TS, "PA@B": P, "H2O_MOLE_FRACTION@B": chi})
    assert "AIR_DENSITY_ASSUMPTION" not in td
    t = _mag(td["TA"])
    e = chi * P
    rho_w = e / (RV * t)
    rho_d = (P - e) / (RD * t)
    assert _mag(td["E"]) == pytest.approx(e, rel=1e-12)
    assert _mag(td["RHO_AIR"]) == pytest.approx(rho_d + rho_w, rel=1e-12)
    # The sonic is corrected for humidity, by its tiny q.
    q = rho_w / (rho_d + rho_w)
    assert t == pytest.approx(TS / (1.0 + 0.51 * q), rel=1e-12)
    assert t < TS


def test_a_biomet_rh_with_a_negative_mean_is_used_as_before():
    """The biomet RH comes first and the mean does not matter: the slot is
    the same with a negative mean as with a positive one."""
    bm = {"RH": 62.0}
    base = {"T_SONIC@A": TS, "PA@B": P, "TA@B": 271.0}
    neg = _td({**base, "H2O_MOLE_FRACTION@B": -1e-3}, bm=bm)
    pos = _td({**base, "H2O_MOLE_FRACTION@B": 4e-3}, bm=bm)
    assert "AIR_DENSITY_ASSUMPTION" not in neg
    assert _mag(neg["E"]) == pytest.approx(0.62 * _es(271.0), rel=1e-12)
    assert _mag(neg["RH"]) == pytest.approx(62.0, rel=1e-12)
    assert set(neg) == set(pos)
    for key in neg:
        a, b = _mag(neg[key]), _mag(pos[key])
        if isinstance(a, str):
            assert a == b, key
        else:
            assert a == pytest.approx(b, rel=1e-12), key


def test_a_raw_file_rh_with_a_negative_mean_is_not_used():
    """The raw file's RH may be a cell's: the slot is dry air, its RH
    unknown, not the 55 % of the file."""
    td = _td({"T_SONIC@A": TS, "PA@B": P, "RH@B": 55.0, "H2O_MOLE_FRACTION@B": -1e-3})
    _assert_dry_air(td, TS)


def test_a_raw_file_rh_is_still_read_where_there_is_no_h2o_mean():
    """Unchanged: a slot with no H2O mean at all reaches the raw file's RH."""
    td = _td({"T_SONIC@A": TS, "PA@B": P, "TA@B": 271.0, "RH@B": 55.0})
    assert "AIR_DENSITY_ASSUMPTION" not in td
    assert _mag(td["E"]) == pytest.approx(0.55 * _es(271.0), rel=1e-12)


def test_a_negative_mean_does_not_check_the_ta():
    """075's check needs a humidity to correct the sonic with: a TA 20 K
    from the sonic stays, as in a slot without humidity."""
    td = _td({"T_SONIC@A": TS, "PA@B": P, "TA@B": 251.0, "H2O_MOLE_FRACTION@B": -1e-3})
    _assert_dry_air(td, 251.0)
    assert td["TA_SOURCE"] == "ec"
    moist = _td({"T_SONIC@A": TS, "PA@B": P, "TA@B": 251.0, "H2O_MOLE_FRACTION@B": 1e-3})
    assert moist["TA_SOURCE"] == "sonic:ec_implausible"


def test_h_is_left_uncorrected_where_q_is_unknown():
    """The water flux is known (the covariance does not care about the
    mean's offset), q is not: EddyPro's Flux2%H = Flux1%H."""
    td = _td({"T_SONIC@A": TS, "PA@B": P, "H2O_MOLE_FRACTION@B": -1e-3})
    energy = {"H": {"raw": {"raw": -45.0}}}
    fx = {"matter": {"H2O_MOLE_FRACTION@B": {"raw": {"raw": 1e-4}}}}
    _apply_humidity_correction(energy, fx, td)
    out = energy["H"]["humidity"]
    assert out["raw"] == -45.0
    assert out["cov_wq"] is None and out["h2o_source"] is None

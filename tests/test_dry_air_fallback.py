"""Where the humidity is unknown, the air densities and rho*cp are dry air's (task 079).

csi-week (US-MBP, 2023-05-01 16:30 to 05-03 15:00 UTC): the LI-7500A writes
"NAN" for co2, h2o and press while the CSAT3 runs on. After task 074 the
slot has PA from the site elevation and TA from the sonic, but the vapour
pressure e is NaN, so p_d, rho_d, rho and rho*cp stayed NaN, and H and TAU
with them; a sonic with no humidity at all never got H.

EddyPro takes the air as dry in that case (src_rp/flux_params.f90:172-214
with a slow TA, 289-301 without, 323-326 for rho*cp):

    p_d   = p
    rho_d = p_d / (R_d T)
    rho   = rho_d
    c_pd  = 1005 + (T - 273.15 + 23.12)^2 / 3364
    rho*cp = c_pd rho_d

with T the air temperature in use: a slow TA where there is one, otherwise
the sonic mean uncorrected (q is unknown). e, RH, rho_w and q stay unknown,
and the output's AIR_DENSITY_ASSUMPTION reads ``dry_air``. Where e is known
nothing changes, and the column is not written.
"""
from __future__ import annotations

import math

import pytest
from slot_science import slot_science

from fluxit import run as fluxit_run
from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.constants import MW, RD, RU, RV
from fluxit.steps.flux.fluxes import _apply_humidity_correction
from fluxit.steps.flux.thermodynamics import AIR_DENSITY_DRY_AIR, thermodynamics_driver
from fluxit.writer import is_text_column

ELEV = 416.0          # m, US-MBP
ISA = 101325.0 * (1.0 - 0.0065 * ELEV / 288.15) ** 5.2561
TS = 288.4            # K, the sonic mean
P = 95_900.0          # Pa


def _mag(v):
    return getattr(v, "magnitude", v)


def _td(st, bm=None):
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": str(ELEV)},
          "instrument.A": {"id": "sonic", "type": "anemometer", "model": "csat3"},
          "instrument.B": {"id": "irga", "type": "gas_analyzer", "model": "li7500a",
                           "path_type": "open"}}
    _, _, res = thermodynamics_driver(normalize_cfg({}, "x.ini"), md, res, science_variables=slot_science(res.st), bm=bm,
                                      primary_h2o_ga="B")
    return res.td


def _eddypro_dry_air(p: float, t: float) -> dict:
    """EddyPro's dry-air branch, by hand (flux_params.f90:294-301, 326)."""
    rho_d = p / (RD * t)
    cpd = 1005.0 + (t - 273.15 + 23.12) ** 2 / 3364.0
    return {"PD": p, "RHO_D": rho_d, "RHO_AIR": rho_d, "RHO_CP": cpd * rho_d,
            "AIR_CP": cpd, "VA": RU * t / p, "VD": RU * t / p,
            "RHO_WET": p / (RU * t), "RHO_DRY": p / (RU * t)}


def _assert_dry_air(td: dict, p: float, t: float) -> None:
    assert _mag(td["TA"]) == pytest.approx(t, rel=1e-12)
    assert _mag(td["PA"]) == pytest.approx(p, rel=1e-12)
    for key, value in _eddypro_dry_air(p, t).items():
        assert _mag(td[key]) == pytest.approx(value, rel=1e-12), key
    assert td["AIR_DENSITY_ASSUMPTION"] == AIR_DENSITY_DRY_AIR == "dry_air"
    # e, rho_w, q and sigma stay unknown: absent or NaN, never a number.
    for key in ("E", "RHO_W", "Q", "SIGMA", "RH"):
        v = td.get(key)
        assert v is None or not math.isfinite(_mag(v)), key


def test_a_nan_humidity_takes_dry_air_at_the_sonic_temperature():
    """csi-week's outage slot: NaN H2O and NaN pressure on the open path."""
    td = _td({"T_SONIC@A": TS, "PA@B": math.nan, "H2O_MOLAR_DENSITY@B": math.nan})
    _assert_dry_air(td, ISA, TS)
    assert td["TA_SOURCE"] == "sonic"


def test_a_nan_humidity_with_a_measured_pressure():
    td = _td({"T_SONIC@A": TS, "PA@B": P, "H2O_MOLAR_DENSITY@B": math.nan})
    _assert_dry_air(td, P, TS)


def test_a_sonic_with_no_humidity_at_all():
    """No H2O, no RH: the densities had no value before task 079."""
    td = _td({"T_SONIC@A": TS, "PA@A": P})
    _assert_dry_air(td, P, TS)
    assert "E" not in td


def test_dry_air_takes_a_slow_air_temperature_where_there_is_one():
    """EddyPro's Stats%T: the slow TA when it exists, not the sonic."""
    td = _td({"T_SONIC@A": TS, "PA@B": P, "TA@B": 286.0,
              "H2O_MOLAR_DENSITY@B": math.nan})
    _assert_dry_air(td, P, 286.0)
    assert td["TA_SOURCE"] == "ec"


def test_a_known_humidity_is_unchanged():
    """With e known the moist-air relations hold and no assumption is written."""
    chi = 0.01
    td = _td({"T_SONIC@A": TS, "PA@B": P, "H2O_MOLE_FRACTION@B": chi})
    assert "AIR_DENSITY_ASSUMPTION" not in td
    t = _mag(td["TA"])
    e = chi * P
    rho_w = e / (RV * t)
    rho_d = (P - e) / (RD * t)
    assert _mag(td["E"]) == pytest.approx(e, rel=1e-12)
    assert _mag(td["PD"]) == pytest.approx(P - e, rel=1e-12)
    assert _mag(td["RHO_D"]) == pytest.approx(rho_d, rel=1e-12)
    assert _mag(td["RHO_W"]) == pytest.approx(rho_w, rel=1e-12)
    assert _mag(td["RHO_AIR"]) == pytest.approx(rho_d + rho_w, rel=1e-12)
    # The sonic corrected for humidity, as before task 079.
    q = rho_w / (rho_d + rho_w)
    assert t == pytest.approx(TS / (1.0 + 0.51 * q), rel=1e-12)
    rh = _mag(td["RH"])
    tc = t - 273.15
    cpv = (1859.0 + 0.13 * rh + (0.193 + 5.6e-3 * rh) * tc
           + (1e-3 + 5e-5 * rh) * tc ** 2)
    cpd = 1005.0 + (tc + 23.12) ** 2 / 3364.0
    assert _mag(td["RHO_CP"]) == pytest.approx(cpv * rho_w + cpd * rho_d, rel=1e-12)


def _h_after_humidity_correction(f_h2o, td):
    energy = {"H": {"raw": {"raw": 100.0}}}
    fx = {"matter": {"H2O_MOLAR_DENSITY@B": {"raw": {"raw": f_h2o}}}}
    _apply_humidity_correction(energy, fx, td)
    return energy["H"]["humidity"]


def test_an_unknown_water_flux_leaves_h_uncorrected():
    """EddyPro's Flux2%H = Flux1%H where its E is missing (fluxes23_rp.f90:
    158-169). A NaN water flux used to make H NaN beside a complete sonic."""
    td = _td({"T_SONIC@A": TS, "PA@B": P, "H2O_MOLAR_DENSITY@B": math.nan})
    out = _h_after_humidity_correction(math.nan, td)
    assert out["raw"] == 100.0
    assert out["cov_wq"] is None and out["h2o_source"] is None


def test_a_known_water_flux_still_corrects_h():
    td = {"RHO_CP": 1200.0, "TA": 293.0, "RHO_AIR": 1.2, "LAMBDA": 2.45e6, "Q": 0.008}
    out = _h_after_humidity_correction(2e-3, td)
    cov_wq = 2e-3 * MW["H2O"] / 1.2
    assert out["raw"] == pytest.approx((100.0 - 1200.0 * 0.51 * 293.0 * cov_wq)
                                       / (1.0 + 0.51 * 0.008), rel=1e-12)
    assert out["h2o_source"] == "H2O_MOLAR_DENSITY@B:raw"


def test_the_output_column_is_text_and_written_only_for_dry_air():
    assert is_text_column("AIR_DENSITY_ASSUMPTION")
    sa = SonicResults(anemometer_id="A",
                      td={"RHO_AIR": 1.15, "AIR_DENSITY_ASSUMPTION": "dry_air"})
    out: dict = {}
    fluxit_run._flatten_sa_results("A", sa, {}, out)
    assert out["AIR_DENSITY_ASSUMPTION"] == "dry_air"

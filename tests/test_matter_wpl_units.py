"""The WPL correction on open-path (molar density) fluxes, with the inputs
as the pipeline really hands them over.

Raw fluxes arrive as plain magnitudes; thermodynamics and the statistics
arrive as Pint quantities. The correction must add them up regardless
and return the textbook numbers. Closed-path sites skip WPL, so this path
had never been exercised: on US-Jo3 (LI-7500DS) every slot failed with
``DimensionalityError`` until the arithmetic was made unit-agnostic.

The textbook is Webb, Pearman and Leuning (1980). The pipeline hands the
dry-air density over as a MOLAR density (mol m-3, ``thermodynamics.RHO_DRY``);
until 2026-09-13 this file fixed it at 1.15 "kg m-3" and pinned a dilution
term that was mu (1 + mu sigma) times the paper's. ``test_matches_webb_1980``
now checks the correction against eq. 24 evaluated with the raw vapour
covariance, the form the paper states it in.
"""
from __future__ import annotations

import math

import pint
import pytest

from fluxit.steps.flux.fluxes import MU, MW, _matter_wpl

ureg = pint.UnitRegistry()

# A plausible half hour: warm, moist, upward heat and vapour fluxes. The
# mass quantities are derived from the molar ones so that the state is one
# consistent air parcel (rho_v / rho_d = mu * sigma exactly), which the
# Webb cross-check below relies on.
T = 293.15            # K
RHO_CP = 1200.0       # J m-3 K-1
RHO_DRY = 40.9        # mol m-3, dry air (what the pipeline hands over)
MEAN_H2O = 0.60       # mol m-3
MEAN_CO2 = 0.0165     # mol m-3
RHO_W = MEAN_H2O * MW["H2O"]          # kg m-3, water vapour
RHO_D_MASS = RHO_DRY * MU * MW["H2O"]  # kg m-3, dry air (M_d = mu * M_w)
SIGMA = RHO_W / RHO_D_MASS
H_RAW = 150.0         # W m-2
H_HUM = 145.0
COV_W_H2O = 0.004     # mol m-2 s-1  (open path: cov(w, rho_h2o))
COV_W_CO2 = -0.0002   # mol m-2 s-1


def _inputs(*, quantities: bool, h_hum: float = H_HUM):
    q = (lambda v, u: ureg.Quantity(v, u)) if quantities else (lambda v, u: v)
    td = {"TA": q(T, "K"), "RHO_CP": q(RHO_CP, "J/m^3/K"),
          "RHO_DRY": q(RHO_DRY, "mol/m^3"), "SIGMA": q(SIGMA, "dimensionless"),
          "RHO_W": q(RHO_W, "kg/m^3")}
    st = {"H2O_MOLAR_DENSITY@B": q(MEAN_H2O, "mol/m^3"),
          "CO2_MOLAR_DENSITY@B": q(MEAN_CO2, "mol/m^3")}
    energy = {"H": {"raw": {"raw": H_RAW}, "humidity": {"raw": h_hum}}}
    matter = {
        "H2O_MOLAR_DENSITY@B": {"raw": {"measure_type": "MD", "path_type": "open",
                                        "allow_openpath_mr": False, "raw": COV_W_H2O}},
        "CO2_MOLAR_DENSITY@B": {"raw": {"measure_type": "MD", "path_type": "open",
                                        "allow_openpath_mr": False, "raw": COV_W_CO2}},
    }
    return matter, td, st, energy


def _expected(h_hum: float = H_HUM):
    # H2O, eq. 25: E = (1 + mu sigma) [F_raw + rho_w / (MW_h2o T) * H / rho_cp]
    f_h2o = (1.0 + MU * SIGMA) * (COV_W_H2O + (RHO_W / (MW["H2O"] * T)) * (H_RAW / RHO_CP))
    # CO2, eq. 24 through the corrected E:
    # F = F_raw + (c / n_d) E / (1 + mu sigma) + (c / T) H / rho_cp
    f_co2 = (COV_W_CO2 + (MEAN_CO2 / RHO_DRY) * f_h2o / (1.0 + MU * SIGMA)
             + (MEAN_CO2 / T) * (h_hum / RHO_CP))
    return f_h2o, f_co2


@pytest.mark.parametrize("quantities", [False, True],
                         ids=["magnitudes", "pint quantities"])
def test_open_path_wpl_adds_up_whatever_the_inputs_wear(quantities):
    matter, td, st, energy = _inputs(quantities=quantities)
    _matter_wpl(matter, td, st, energy, "wpl_h2o")
    _matter_wpl(matter, td, st, energy, "wpl")

    f_h2o, f_co2 = _expected()
    got_h2o = matter["H2O_MOLAR_DENSITY@B"]["wpl"]
    got_co2 = matter["CO2_MOLAR_DENSITY@B"]["wpl"]
    assert not got_h2o["skipped"] and not got_co2["skipped"]
    assert isinstance(got_h2o["flux"], float) and isinstance(got_co2["flux"], float)
    assert math.isfinite(got_h2o["flux"]) and math.isfinite(got_co2["flux"])
    assert got_h2o["flux"] == pytest.approx(f_h2o, rel=1e-12)
    assert got_co2["flux"] == pytest.approx(f_co2, rel=1e-12)
    # the CO2 correction used the WPL-corrected H2O flux of the same analyser
    assert got_co2["h2o_source"] == "H2O_MOLAR_DENSITY@B"


def test_matches_webb_1980():
    """Eq. 24 with the raw vapour covariance, the form the paper states.

    F_c = cov + (c / n_d) cov_v + (1 + mu sigma) (c / T) w'T'  (molar form)

    The identity with the corrected-E form holds when the same sensible heat
    enters E and the CO2 term, so the humidity-corrected H is set equal to
    the raw one here.
    """
    matter, td, st, energy = _inputs(quantities=False, h_hum=H_RAW)
    _matter_wpl(matter, td, st, energy, "wpl_h2o")
    _matter_wpl(matter, td, st, energy, "wpl")
    w_t = H_RAW / RHO_CP
    webb = (COV_W_CO2 + (MEAN_CO2 / RHO_DRY) * COV_W_H2O
            + (1.0 + MU * SIGMA) * (MEAN_CO2 / T) * w_t)
    assert matter["CO2_MOLAR_DENSITY@B"]["wpl"]["flux"] == pytest.approx(webb, rel=1e-12)
    # and the water flux is the paper's eq. 25
    webb_e = (1.0 + MU * SIGMA) * (COV_W_H2O + (RHO_W / (MW["H2O"] * T)) * w_t)
    assert matter["H2O_MOLAR_DENSITY@B"]["wpl"]["flux"] == pytest.approx(webb_e, rel=1e-12)


def test_the_two_input_styles_agree_exactly():
    a = _inputs(quantities=False)
    b = _inputs(quantities=True)
    for stage in ("wpl_h2o", "wpl"):
        _matter_wpl(*a, stage)
        _matter_wpl(*b, stage)
    for var in ("H2O_MOLAR_DENSITY@B", "CO2_MOLAR_DENSITY@B"):
        assert a[0][var]["wpl"]["flux"] == pytest.approx(b[0][var]["wpl"]["flux"], rel=1e-14)

"""The open-path water flux and the sonic humidity correction are solved together.

The Webb correction of E needs H and the humidity correction of H needs E. One pass from
either end is not the answer (EP_DIFFERENCES.md section 15: EddyPro starts from the raw E,
FluxIT started from the raw H, 0.2 to 1.6 % of E apart across the 2026-09 campaign).
``fluxes.h2o_humidity_fixed_point`` iterates the two until neither moves; the published
pair then satisfies both equations at once, which is what this file checks.
"""
from __future__ import annotations

import math

import pytest

from fluxit.steps.flux.fluxes import (
    MU,
    MW,
    _apply_humidity_correction,
    _matter_wpl,
    h2o_humidity_fixed_point,
)

# One consistent, warm and humid air parcel with a large sensible heat flux, so the
# coupling is well above rounding (a dry-site afternoon: EILAT's 1.6 % class).
T = 305.15            # K
RHO_CP = 1170.0       # J m-3 K-1
RHO_DRY = 39.5        # mol m-3
MEAN_H2O = 0.90       # mol m-3
RHO_W = MEAN_H2O * MW["H2O"]
RHO_D_MASS = RHO_DRY * MU * MW["H2O"]
RHO_AIR = RHO_D_MASS + RHO_W
SIGMA = RHO_W / RHO_D_MASS
Q = RHO_W / RHO_AIR
H_RAW = 320.0         # W m-2
COV_W_H2O = 0.0012    # mol m-2 s-1, a small raw vapour covariance next to a big thermal term
LAMBDA = (3147.5 - 2.37 * T) * 1e3


def _state():
    td = {"TA": T, "RHO_CP": RHO_CP, "RHO_DRY": RHO_DRY, "SIGMA": SIGMA, "RHO_W": RHO_W,
          "RHO_AIR": RHO_AIR, "Q": Q, "LAMBDA": LAMBDA}
    st = {"H2O_MOLAR_DENSITY@B": MEAN_H2O}
    energy = {"H": {"raw": {"raw": H_RAW}}}
    matter = {"H2O_MOLAR_DENSITY@B": {"raw": {"measure_type": "MD", "path_type": "open",
                                              "allow_openpath_mr": False, "raw": COV_W_H2O}}}
    fx = {"matter": matter, "energy": energy}
    return fx, td, st


def _e_of(h: float) -> float:
    # Webb eq. 25 in molar form, the H2O branch of _matter_wpl
    return (1.0 + MU * SIGMA) * (COV_W_H2O + (RHO_W / (MW["H2O"] * T)) * (h / RHO_CP))


def _h_of(e: float) -> float:
    # Kaimal & Gaynor form of the sonic humidity correction, _apply_humidity_correction
    cov_wq = e * MW["H2O"] / RHO_AIR
    return (H_RAW - RHO_CP * 0.51 * T * cov_wq) / (1.0 + 0.51 * Q)


def _one_pass(fx, td, st):
    _matter_wpl(fx["matter"], td, st, fx["energy"], "wpl_h2o")
    _apply_humidity_correction(fx["energy"], fx, td)
    return fx["matter"]["H2O_MOLAR_DENSITY@B"]["wpl"]["flux"], fx["energy"]["H"]["humidity"]["raw"]


def test_one_pass_is_not_a_solution_and_the_loop_is():
    fx, td, st = _state()
    e1, h1 = _one_pass(fx, td, st)
    # after one pass E was computed with the RAW H, so it does not match the H it is published with
    assert e1 == pytest.approx(_e_of(H_RAW)) and e1 != pytest.approx(_e_of(h1), rel=1e-6)
    passes = h2o_humidity_fixed_point(fx, td, st)
    e, h = fx["matter"]["H2O_MOLAR_DENSITY@B"]["wpl"]["flux"], fx["energy"]["H"]["humidity"]["raw"]
    assert 1 <= passes <= 8            # about half the specific humidity per pass: 1e-9 in four to six
    assert e == pytest.approx(_e_of(h), rel=1e-9)       # E is Webb's with the published H
    assert h == pytest.approx(_h_of(e), rel=1e-9)       # H is corrected with the published E
    assert fx["energy"]["H"]["humidity"]["passes"] == passes
    # and the loop moved the water flux by a physically visible amount here
    assert abs(e / e1 - 1.0) > 1e-3


def test_the_fixed_point_is_the_analytic_one():
    fx, td, st = _state()
    _one_pass(fx, td, st)
    h2o_humidity_fixed_point(fx, td, st, tol=1e-12)
    e = fx["matter"]["H2O_MOLAR_DENSITY@B"]["wpl"]["flux"]
    # E = a + b H, H = (H_raw - c E) / d  =>  E = (a + b H_raw / d) / (1 + b c / d)
    a = (1.0 + MU * SIGMA) * COV_W_H2O
    b = (1.0 + MU * SIGMA) * RHO_W / (MW["H2O"] * T) / RHO_CP
    c = RHO_CP * 0.51 * T * MW["H2O"] / RHO_AIR
    d = 1.0 + 0.51 * Q
    assert e == pytest.approx((a + b * H_RAW / d) / (1.0 + b * c / d), rel=1e-10)
    assert math.isfinite(e)


def test_nothing_happens_without_a_corrected_pair():
    fx, td, st = _state()
    fx["energy"].pop("H")                       # no sensible heat at all
    assert h2o_humidity_fixed_point(fx, td, st) == 0

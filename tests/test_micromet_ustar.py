"""u*, L and z/L after the spectral correction use the corrected u*.

EddyPro multiplies u* by sqrt(BPCF(w,u)) at Level 1 (Fluxes1_rp) and uses
it in the final Obukhov length (Fluxes23_rp) and the output USTAR. FluxIT's
momentum flux already builds that u* from the SCF-corrected covariances;
the micrometeorology step's second pass now takes it, so USTAR, TAU and
USTAR_UNCORR = USTAR / sqrt(TAU_SCF) are consistent.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from fluxit.steps.flux.micrometeorology import compute_micromet


def _res(scf_momentum=1.04):
    cov_uw, cov_vw, cov_wt = -0.09, 0.02, 0.08
    ustar_raw = (cov_uw ** 2 + cov_vw ** 2) ** 0.25
    ustar_corr = ((cov_uw * scf_momentum) ** 2 + (cov_vw * scf_momentum) ** 2) ** 0.25
    res = SimpleNamespace(
        cv={"W@A": {"U@A": cov_uw, "V@A": cov_vw, "T_SONIC@A": cov_wt}},
        st={"U@A": 3.0, "V@A": 0.0, "T_SONIC@A": 290.0},
        td={"TA": 289.0, "PA": 100000.0, "RHO_CP": 1200.0},
        fx={"energy": {"H": {"humidity": {"raw": 96.0}}}},
        tu={"raw": {"ustar": ustar_corr}},
        scf={},
    )
    return res, ustar_raw, ustar_corr


def _md():
    return {"z": {"A": 10.0}, "d": 0.0}


def test_pass_one_uses_the_uncorrected_ustar():
    res, ustar_raw, _ = _res()
    tu = compute_micromet(_md(), res, "A", pass_num=1)
    assert tu["USTAR"] == pytest.approx(ustar_raw)


def test_pass_two_uses_the_corrected_ustar_in_ustar_l_and_zl():
    res, ustar_raw, ustar_corr = _res(scf_momentum=1.04)
    tu = compute_micromet(_md(), res, "A", pass_num=2)
    assert tu["USTAR"] == pytest.approx(ustar_corr)
    assert ustar_corr == pytest.approx(ustar_raw * math.sqrt(1.04))
    tp = 289.0 * (1e5 / 100000.0) ** 0.286
    L = -(ustar_corr ** 3 * tp) / (0.4 * 9.80665 * (96.0 / 1200.0))
    assert tu["L"] == pytest.approx(L, rel=1e-6)
    assert tu["ZL"] == pytest.approx(10.0 / L, rel=1e-6)


def test_pass_two_without_momentum_entry_keeps_the_raw_ustar():
    res, ustar_raw, _ = _res()
    res.tu = {}
    tu = compute_micromet(_md(), res, "A", pass_num=2)
    assert tu["USTAR"] == pytest.approx(ustar_raw)


def test_sigma_w_is_the_sonic_w_standard_deviation_the_statistics_write():
    # The statistics write W's standard deviation as W@<sa>_STD, beside the
    # other sonic's and beside summaries of other variables (fluxit-220).
    res, _, _ = _res()
    res.st.update({"W@A": 0.01, "W@A_STD": 0.42, "W@A_MIN": -2.0,
                   "W@B": 0.0, "W@B_STD": 0.9, "U@A_STD": 1.3})
    assert compute_micromet(_md(), res, "A", pass_num=1)["SIGMA_W"] == pytest.approx(0.42)
    md = {"z": {"A": 10.0, "B": 10.0}, "d": 0.0}
    assert compute_micromet(md, res, "B", pass_num=1)["SIGMA_W"] == pytest.approx(0.9)


def test_sigma_w_is_not_taken_from_a_key_the_statistics_never_write():
    res, _, _ = _res()
    res.st.update({"W_STD@A": 0.42, "W_STD": 0.42})
    assert "SIGMA_W" not in compute_micromet(_md(), res, "A", pass_num=1)

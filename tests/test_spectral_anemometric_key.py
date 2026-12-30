"""H and TAU by their own key, always analytic (fluxit-162, DESIGN.md D30).

``correct_spectral_attenuations.anemometric = moncrieff97 | massman00 | none``
corrects the sonic's fluxes. Grey, 17 Nov: "H and TAU don't need an in situ
method. They can always be corrected analytically, no matter the methods ...
they need to be corrected with either Moncrieff or Massman, no matter what is
chosen for the gases". Unset, it is moncrieff97 when the run-wide method is on
and none when it is off. The slot is ``test_spectral_golden``'s.
"""
from __future__ import annotations

import math

import pinned
import pytest
from test_spectral_golden import (
    CO2,
    CO2_OP,
    GOLDEN,
    H2O,
    METHOD,
    T,
    U,
    V,
    W,
    _cfg,
    _slot,
)

from fluxit.output_fluxnet import derive_uncorr_fluxes
from fluxit.run import _flatten_sa_results
from fluxit.steps.flux import fluxes
from fluxit.steps.flux.fluxes import fluxes_driver
from fluxit.steps.flux.spectral_corrections import (
    anemometric_method,
    correct_spectral_attenuations_driver,
    method_for,
    per_variable_keys_set,
    spectral_correction_on,
)

ANEM = f"{METHOD}.anemometric"


@pytest.fixture(autouse=True)
def _fresh_warnings():
    fluxes._UNCORRECTED_WARNED.clear()
    yield
    fluxes._UNCORRECTED_WARNED.clear()


def _run(method: str, *, no_ta: bool = False, lf: str = "none", **keys):
    md, res = _slot(no_ta=no_ta)
    cfg = _cfg(method, lf=lf)
    cfg.update(keys)
    correct_spectral_attenuations_driver(cfg, md, res)
    fluxes_driver(cfg, md, res)
    return res


def _massman00_by_hand(t_e: float) -> float:
    """EddyPro's BPCF_Massman00 for the golden slot (z 3.5, d 0.4, U 2.5,
    z/L -0.15, block averaging over 30 min), from bpcf_massman_00.f90:160-191
    rather than from fluxit's code."""
    z, d, u = 3.5, 0.4, 2.5
    fx, alpha = 0.085 * u / (z - d), 0.925  # z/L < 0: the unstable branch
    t_det, t_ba = 1e10, 1800.0 / 2.8
    a = (2 * math.pi * fx * t_det) ** alpha
    b = (2 * math.pi * fx * t_ba) ** alpha
    p = (2 * math.pi * fx * t_e) ** alpha
    c = ((a * b / ((a + 1) * (b + 1))) * (a * b / ((a + p) * (b + p)))
         * (1 / (p + 1)) * (1 + (p + 1) / (a + b)))
    return 1 / c


@pytest.mark.parametrize(("run_wide", "want"), [
    ("moncrieff97", "moncrieff97"), ("massman00", "moncrieff97"),
    ("in_situ", "moncrieff97"), ("none", "none")])
def test_unset_it_follows_the_run_wide_switch(run_wide, want):
    cfg = {METHOD: run_wide}
    assert anemometric_method(cfg) == want
    for var in (T, U, V):
        assert method_for(cfg, var) == want
    assert method_for(cfg, CO2) == run_wide
    assert not per_variable_keys_set(cfg)


def test_set_it_overrides_the_run_wide_method_for_h_and_tau_alone():
    cfg = {METHOD: "in_situ", ANEM: " MassMan00 "}
    assert anemometric_method(cfg) == "massman00"
    assert [method_for(cfg, v) for v in (T, U, V)] == ["massman00"] * 3
    assert method_for(cfg, CO2) == "in_situ"
    assert per_variable_keys_set(cfg)


def test_massman00_gives_h_and_tau_eddypros_momentum_time_constants():
    """sqrt((l_h/2.8U)^2 + (l_v/5.7U)^2) for both (bpcf_massman_00.f90:156-158),
    not Massman's Table 1 l_w/8.4U for H (D30)."""
    res = _run("moncrieff97", **{ANEM: "massman00"})
    t_e = math.hypot(0.058 / (2.8 * 2.5), 0.100 / (5.7 * 2.5))
    want = _massman00_by_hand(t_e)
    assert res.scf[W][T] == pytest.approx(want, rel=1e-12)
    assert res.scf[W][U] == res.scf[W][T]
    assert res.scf[W][T] != pytest.approx(_massman00_by_hand(0.100 / (8.4 * 2.5)), rel=1e-6)
    # The gases keep the run-wide moncrieff97 factors, as pinned.
    for var in (CO2, H2O, CO2_OP):
        assert res.scf[W][var] == pinned.approx(GOLDEN["moncrieff97"][f"scf {var}"])
    assert res.fx["energy"]["H"]["raw"]["scf"] == res.scf[W][T]
    # Each factor says the method that computed it (fluxit-241).
    assert res.scf_path[W][T] == res.scf_path[W][U] == "massman00"
    for var in (CO2, H2O, CO2_OP):
        assert res.scf_path[W][var] == "moncrieff97", var
    assert set(res.scf_reason[W].values()) == {"analytic"}


def test_massman00_for_h_and_tau_counts_the_high_pass_once_in_its_own_terms():
    """Massman's a and b terms are the high-pass, so low_frequency = analytic
    adds nothing to a massman00 factor (fluxit-163); the moncrieff97 gases
    beside it take the separate high-pass factor as before."""
    plain = _run("moncrieff97", **{ANEM: "massman00"})
    hp = _run("moncrieff97", lf="analytic", **{ANEM: "massman00"})
    assert hp.scf[W][T] == plain.scf[W][T]
    assert hp.scf[W][U] == plain.scf[W][U]
    for var in (CO2, H2O, CO2_OP):
        assert hp.scf[W][var] == pinned.approx(GOLDEN["moncrieff97 high-pass"][f"scf {var}"])


def test_h_and_tau_need_no_air_temperature():
    res = _run("none", no_ta=True, **{ANEM: "moncrieff97"})
    assert set(res.scf[W]) == {T, U}
    assert res.scf[W][T] == pinned.approx(GOLDEN["moncrieff97"][f"scf {T}"])
    assert res.scf[W][U] == pinned.approx(GOLDEN["moncrieff97"][f"scf {U}"])
    # The gases are off, so not marked; H and TAU say their method.
    assert res.scf_path[W] == {T: "moncrieff97", U: "moncrieff97"}
    assert res.scf_reason[W] == {T: "analytic", U: "analytic"}


def test_h_and_tau_switched_off_have_no_factor_and_are_not_marked():
    res = _run("moncrieff97", **{ANEM: "none"})
    assert T not in res.scf[W] and U not in res.scf[W]
    assert T not in res.scf_path[W] and U not in res.scf_path[W]
    h_raw = res.fx["energy"]["H"]["raw"]
    assert h_raw["scf"] == 1.0 and h_raw["cov_scf"] == h_raw["cov"]
    assert res.scf[W][CO2] == pinned.approx(GOLDEN["moncrieff97"][f"scf {CO2}"])
    for var in (T, U, V):
        assert not spectral_correction_on({METHOD: "moncrieff97", ANEM: "none"}, var)


def test_h_and_tau_say_their_method_when_the_key_is_set():
    res = _run("in_situ", **{ANEM: "none"})
    assert res.scf_method == {W: {CO2: "in_situ", H2O: "in_situ",
                                  "CH4_MIXING_RATIO@B": "in_situ", CO2_OP: "in_situ",
                                  T: "none", U: "none"}}
    out: dict = {}
    _flatten_sa_results("A", res, {}, out)
    assert out["H_SCF_METHOD"] == out["TAU_SCF_METHOD"] == "none"
    assert out["FC_SCF_METHOD"] == "in_situ"
    derived = derive_uncorr_fluxes({"TAU": 0.2, "USTAR": 0.4, "TAU_SCF_METHOD": "none"})
    assert derived["TAU_UNCORR"] == 0.2

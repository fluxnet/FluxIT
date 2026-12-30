"""Massman (2000) counts the high-pass once (fluxit-163).

Massman's closed form is a band-pass factor: its a and b terms are the
detrending and the block average, always applied. EddyPro's BPCF_Massman00
(bpcf_massman_00.f90:131-192) applies them whatever lf_meth says and runs no
separate high-pass (bpcf_bandpass_spectral_corrections.f90:135-139). FluxIT
multiplied its separate high-pass factor (``_apply_highpass``) into the
massman00 factors too under ``low_frequency = analytic``, so the high-pass
was counted twice. The slot is ``test_spectral_golden``'s.
"""
from __future__ import annotations

import math

import pinned
import pytest
from test_spectral_golden import (
    CH4,
    CO2,
    CO2_OP,
    GOLDEN,
    H2O,
    METHOD,
    T,
    U,
    W,
    _cfg,
    _slot,
)

from fluxit.run import _final_fx_value
from fluxit.steps.flux import fluxes, spectral_corrections
from fluxit.steps.flux.fluxes import fluxes_driver
from fluxit.steps.flux.spectral_corrections import (
    _massman00_factor,
    correct_spectral_attenuations_driver,
)

ANEM = f"{METHOD}.anemometric"
KEY = f"{METHOD}.method."
GASES = (CO2, H2O, CH4, CO2_OP)
#: The golden slot: z 3.5 m, d 0.4 m, U 2.5 m/s, z/L -0.15, 30 min.
Z, D, WS, ZL = 3.5, 0.4, 2.5, -0.15


@pytest.fixture(autouse=True)
def _fresh_warnings():
    fluxes._UNCORRECTED_WARNED.clear()
    yield
    fluxes._UNCORRECTED_WARNED.clear()


def _run(method: str, *, lf: str = "none", detrend: str | None = None,
         md_edit=None, **keys):
    md, res = _slot()
    if md_edit:
        md_edit(md)
    cfg = _cfg(method, lf=lf, detrend=detrend)
    cfg.update(keys)
    correct_spectral_attenuations_driver(cfg, md, res)
    fluxes_driver(cfg, md, res)
    return res


def _eddypro_massman00(t_e: float, t_det: float = 1e10) -> float:
    """EddyPro's BPCF_Massman00 at the golden slot (bpcf_massman_00.f90:
    160-191), written from the Fortran rather than from fluxit's code."""
    fx, alpha = 0.085 * WS / (Z - D), 0.925  # z/L < 0: the unstable branch
    t_ba = 1800.0 / 2.8
    a = (2 * math.pi * fx * t_det) ** alpha
    b = (2 * math.pi * fx * t_ba) ** alpha
    p = (2 * math.pi * fx * t_e) ** alpha
    c = ((a * b / ((a + 1) * (b + 1))) * (a * b / ((a + p) * (b + p)))
         * (1 / (p + 1)) * (1 + (p + 1) / (a + b)))
    return 1 / c


#: H's and TAU's massman00 time constant at the golden sonic (D30).
T_E_SONIC = math.hypot(0.058 / (2.8 * WS), 0.100 / (5.7 * WS))


@pytest.mark.parametrize("detrend", [None, "linear", "running_mean"])
def test_a_massman00_factor_is_the_same_whatever_low_frequency_says(detrend):
    plain = _run("massman00", detrend=detrend, **{ANEM: "massman00"})
    hp = _run("massman00", lf="analytic", detrend=detrend, **{ANEM: "massman00"})
    for var in (*GASES, T, U):
        assert hp.scf[W][var] == plain.scf[W][var], var
    for var in GASES:
        assert _flux(hp, var) == _flux(plain, var), var
    assert _final_fx_value(hp.fx["energy"]["H"]) == _final_fx_value(plain.fx["energy"]["H"])
    assert hp.tu["raw"]["tau"] == plain.tu["raw"]["tau"]


def _flux(res, var: str) -> float:
    return _final_fx_value(res.fx["matter"][var])


@pytest.mark.parametrize(("detrend", "t_det"), [(None, 1e10), ("linear", 1800.0 / 5.3)])
def test_under_lf_analytic_h_and_tau_are_eddypros_massman00(detrend, t_det):
    """EddyPro's lf_meth = analytic project with massman_00 gives H and TAU
    BPCF_Massman00's value and nothing on top."""
    res = _run("massman00", lf="analytic", detrend=detrend, **{ANEM: "massman00"})
    want = _eddypro_massman00(T_E_SONIC, t_det)
    assert res.scf[W][T] == pytest.approx(want, rel=1e-12)
    assert res.scf[W][U] == pytest.approx(want, rel=1e-12)


def test_the_other_methods_beside_massman00_keep_the_high_pass_factor():
    """A massman00 gas among moncrieff97 fluxes: each is what its own method's
    run gives it, the high-pass factor in moncrieff97's alone."""
    res = _run("moncrieff97", lf="analytic", **{KEY + "H2O@B": "massman00"})
    assert res.scf[W][H2O] == pinned.approx(GOLDEN["massman00"][f"scf {H2O}"])
    for var in (CO2, CH4, CO2_OP, T, U):
        assert res.scf[W][var] == pinned.approx(GOLDEN["moncrieff97 high-pass"][f"scf {var}"]), var


def test_a_moncrieff97_gas_among_massman00_ones_keeps_it():
    res = _run("massman00", lf="analytic", **{KEY + "CO2@B": "moncrieff97"})
    assert res.scf[W][CO2] == pinned.approx(GOLDEN["moncrieff97 high-pass"][f"scf {CO2}"])
    for var in (H2O, CH4, CO2_OP):
        assert res.scf[W][var] == pinned.approx(GOLDEN["massman00"][f"scf {var}"]), var
    for var in (T, U):  # moncrieff97, the anemometric key unset
        assert res.scf[W][var] == pinned.approx(GOLDEN["moncrieff97 high-pass"][f"scf {var}"]), var


def test_with_every_flux_massman00_the_separate_high_pass_is_not_computed(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("the separate high-pass was computed")

    monkeypatch.setattr(spectral_corrections, "_compute_highpass_correction", _refuse)
    res = _run("massman00", lf="analytic", **{ANEM: "massman00"})
    assert set(res.scf[W]) == {*GASES, T, U}


def test_massman00_with_no_low_pass_time_constant_keeps_its_high_pass():
    """No path, separation, tube or bandwidth: p = 0, and the factor is the
    block average's alone, as EddyPro's t_e = 0 gives -- not 1, which would
    count the high-pass no times now that massman00 is its only holder."""
    got = _massman00_factor(Z, D, WS, ZL, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            293.15, "CO2", detrend_tau=1e10, ba_tau=1800.0 / 2.8)
    assert got == pytest.approx(_eddypro_massman00(0.0), rel=1e-12)
    assert got > 1.0


def test_a_sonic_with_no_path_length_still_gets_massmans_high_pass():
    def _no_paths(md):
        md["instrument.A"].update(path_length=0, hpath_length=0)

    plain = _run("moncrieff97", md_edit=_no_paths, **{ANEM: "massman00"})
    hp = _run("moncrieff97", lf="analytic", md_edit=_no_paths, **{ANEM: "massman00"})
    want = _eddypro_massman00(0.0)
    for res in (plain, hp):
        assert res.scf[W][T] == pytest.approx(want, rel=1e-12)
        assert res.scf[W][U] == pytest.approx(want, rel=1e-12)


def test_a_zero_detrending_time_constant_is_no_correction_not_a_crash():
    got = _massman00_factor(Z, D, WS, ZL, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            293.15, "CO2", detrend_tau=0.0, ba_tau=1800.0 / 2.8)
    assert got == 1.0

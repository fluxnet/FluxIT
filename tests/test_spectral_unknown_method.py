"""An unknown spectral correction method is warned about and skipped (fluxit-162).

fluxit's rule for an unknown method value is warn and skip: detrend, tilt,
time lag, despiking, the filters, drift, the QC tests, random uncertainty and
the statistics each say "Unknown ... method '%s'; skipping", as the driver
template in docs/DEVELOPER.md does. For a flux correction, skipping means the
flux is published uncorrected and marked (D28): it is declined with the
reason ``unknown_method``, said once per variable and value. The off words
are every step's (``config.STEP_OFF``). DESIGN.md D31.
"""
from __future__ import annotations

import logging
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
    V,
    W,
    _cfg,
    _slot,
)

from fluxit import config, run
from fluxit.aggregates import SCF_PATH_UNCORRECTED
from fluxit.run import _final_fx_value
from fluxit.steps.flux import fluxes, spectral_corrections
from fluxit.steps.flux.fluxes import UNCORRECTED_REASONS, fluxes_driver
from fluxit.steps.flux.spectral_corrections import (
    correct_spectral_attenuations_driver,
    method_family,
    spectral_correction_on,
)

KEY = f"{METHOD}.method."
ANEM = f"{METHOD}.anemometric"


@pytest.fixture(autouse=True)
def _fresh_warnings():
    for said in (fluxes._UNCORRECTED_WARNED, spectral_corrections._UNKNOWN_METHOD_WARNED):
        said.clear()
    yield
    for said in (fluxes._UNCORRECTED_WARNED, spectral_corrections._UNKNOWN_METHOD_WARNED):
        said.clear()


def _run(method: str, *, tu: dict | None = None, **keys):
    md, res = _slot()
    if tu is not None:
        res.tu = tu
    cfg = _cfg(method)
    cfg.update(keys)
    correct_spectral_attenuations_driver(cfg, md, res)
    fluxes_driver(cfg, md, res)
    return res


def _declined(res, var: str) -> bool:
    return (math.isnan(res.scf[W][var])
            and res.scf_path[W][var] == SCF_PATH_UNCORRECTED
            and res.scf_reason[W][var] == "unknown_method")


def _said(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "is not a method" in r.getMessage()]


def test_an_unknown_run_wide_method_declines_every_gas_once_per_variable(caplog):
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        res = _run("moncrief97")
        _run("moncrief97")
    for var in (CO2, H2O, CH4, CO2_OP):
        assert _declined(res, var), var
        raw = res.fx["matter"][var]["raw"]
        assert raw["scf"] == 1.0 and raw["cov_scf"] == raw["cov"]  # published uncorrected
    assert _final_fx_value(res.fx["matter"][CO2]) == res.fx["matter"][CO2]["raw"]["raw"]
    said = _said(caplog)
    assert len(said) == 4  # once per variable and value, not per half-hour
    assert all(f"{METHOD} = 'moncrief97'" in m for m in said)
    # H and TAU: the run-wide method is not off, so moncrieff97 (D30).
    assert res.scf[W][T] == pinned.approx(GOLDEN["moncrieff97"][f"scf {T}"])
    assert res.scf[W][U] == pinned.approx(GOLDEN["moncrieff97"][f"scf {U}"])


def test_an_unknown_variable_method_declines_that_variable_alone(caplog):
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        res = _run("moncrieff97", **{KEY + "CO2@B": "fratini"})
    assert _declined(res, CO2)
    for var in (H2O, CH4, CO2_OP, T, U):
        assert res.scf[W][var] == pinned.approx(GOLDEN["moncrieff97"][f"scf {var}"]), var
    want = (f"spectral correction: {KEY}CO2@B = 'fratini' is not a method (it takes "
            "moncrieff97, massman00, in_situ or none), so the flux of "
            f"{CO2} is published uncorrected, reason unknown_method.")
    assert _said(caplog) == [want]


def test_two_keys_naming_one_variable_differently_are_an_unknown_method():
    res = _run("moncrieff97", **{KEY + "CO2@B": "in_situ",
                                 KEY + "CO2_MIXING_RATIO@B": "massman00"})
    assert _declined(res, CO2)
    assert res.scf[W][H2O] == pinned.approx(GOLDEN["moncrieff97"][f"scf {H2O}"])


@pytest.mark.parametrize("value", ["in_situ", "kaimal"])
def test_an_unknown_anemometric_method_declines_h_and_tau(caplog, value):
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        res = _run("moncrieff97", **{ANEM: value})
    assert _declined(res, T) and _declined(res, U)
    assert res.scf[W][CO2] == pinned.approx(GOLDEN["moncrieff97"][f"scf {CO2}"])
    assert res.fx["energy"]["H"]["raw"]["scf"] == 1.0
    said = _said(caplog)
    assert len(said) == 2
    assert all(f"{ANEM} = '{value}'" in m and "moncrieff97, massman00 or none" in m
               for m in said)
    assert spectral_correction_on({METHOD: "none", ANEM: value}, V)


def test_an_unknown_method_is_declined_even_in_a_half_hour_nothing_else_could_correct():
    res = _run("bogus", tu={"WS": 2.5})  # no z/L: nothing is computed
    for var in (CO2, H2O):
        assert res.scf_reason[W][var] == "unknown_method"
    assert res.scf_reason[W][T] == "not_computed"  # H is on and had no factor


def test_the_reason_has_words_for_the_log():
    assert "unknown_method" in UNCORRECTED_REASONS


@pytest.mark.parametrize("value", sorted(config.STEP_OFF))
def test_every_steps_off_words_switch_the_correction_off(value):
    assert run._STEP_OFF is config.STEP_OFF
    assert spectral_corrections._OFF_METHODS is config.STEP_OFF
    assert method_family(value) is None
    cfg = {METHOD: value}
    for var in (CO2, T, U, V):
        assert not spectral_correction_on(cfg, var), var


@pytest.mark.parametrize(("value", "family"), [
    ("moncrieff97", "analytic"), ("massman", "analytic"), ("in_situ", "in_situ"),
    ("fratini12", "unknown"), ("true", "unknown"), ("moncrieff97|in_situ", "unknown")])
def test_every_other_value_is_a_method_or_unknown(value, family):
    assert method_family(value) == family

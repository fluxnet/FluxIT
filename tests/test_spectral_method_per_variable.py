"""A spectral correction method per gas variable (fluxit-158).

``correct_spectral_attenuations.method.<GAS>@<instrument>`` gives one gas
variable its own method; every other gas keeps the run-wide one. Grey, 17 Nov:
"it's per variable, not per flux ... not per gas" -- two analysers of one gas
may differ. The slot is ``test_spectral_golden``'s: a mixed run must give each
flux exactly what the single-method run of its method gives it.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from test_spectral_golden import CH4, CO2, CO2_OP, H2O, METHOD, T, U, W, _cfg, _slot

from fluxit.aggregates import SCF_PATH_UNCORRECTED, SonicResults
from fluxit.output_fluxnet import derive_uncorr_fluxes
from fluxit.run import _final_fx_value, _flatten_sa_results, plan_store_use
from fluxit.steps.flux import fluxes, spectral_corrections
from fluxit.steps.flux.fluxes import fluxes_driver
from fluxit.steps.flux.spectral_corrections import (
    correct_spectral_attenuations_driver,
    method_for,
    per_variable_keys_set,
    uses_in_situ,
    variable_methods,
)

KEY = f"{METHOD}.method."


@pytest.fixture(autouse=True)
def _fresh_warnings():
    fluxes._UNCORRECTED_WARNED.clear()
    spectral_corrections._VARIABLE_KEY_WARNED.clear()
    yield
    fluxes._UNCORRECTED_WARNED.clear()
    spectral_corrections._VARIABLE_KEY_WARNED.clear()


def _run(method: str, **keys) -> SonicResults:
    md, res = _slot()
    cfg = _cfg(method)
    cfg.update({KEY + name: value for name, value in keys.items()})
    correct_spectral_attenuations_driver(cfg, md, res)
    fluxes_driver(cfg, md, res)
    return res


def _flux(res, var: str) -> float:
    return _final_fx_value(res.fx["matter"][var])


def test_a_gas_takes_its_own_method_and_every_other_flux_the_run_wide_one():
    mixed = _run("moncrieff97", **{"CO2@B": "in_situ"})
    fratini = _run("in_situ")
    moncrieff = _run("moncrieff97")
    scf = mixed.scf[W]
    assert scf[CO2] == fratini.scf[W][CO2]
    assert _flux(mixed, CO2) == _flux(fratini, CO2)
    for var in (H2O, CH4, CO2_OP):
        assert scf[var] == moncrieff.scf[W][var], var
        assert _flux(mixed, var) == _flux(moncrieff, var), var
    assert scf[T] == moncrieff.scf[W][T]
    assert scf[U] == moncrieff.scf[W][U]
    # The in_situ path labels only the gas in_situ corrected; every other
    # flux is labelled with the method that computed it (fluxit-241).
    assert mixed.scf_path[W][CO2] == fratini.scf_path[W][CO2]
    for var in (H2O, CH4, CO2_OP, T, U):
        assert mixed.scf_path[W][var] == "moncrieff97", var
        assert mixed.scf_reason[W][var] == "analytic", var


def test_two_analysers_of_one_gas_may_differ():
    res = _run("moncrieff97", **{"CO2_MOLAR_DENSITY@C": "massman00"})
    massman = _run("massman00")
    moncrieff = _run("moncrieff97")
    assert res.scf[W][CO2_OP] == massman.scf[W][CO2_OP]
    assert res.scf[W][CO2] == moncrieff.scf[W][CO2]


def test_the_key_names_the_gas_at_its_instrument_whatever_the_form():
    """The raw phase converts forms (MD to MF, MF to MR), so the metadata's
    VID, the converted column's name and the gas alone all name it."""
    cfg = {METHOD: "moncrieff97"}
    for name in ("CO2@B", "co2@b", "CO2_MOLE_FRACTION@B", "CO2_MR@B", "CO2_MIXING_RATIO@ga.B"):
        assert method_for({**cfg, KEY + name: "In_Situ"}, CO2) == "in_situ", name
        assert method_for({**cfg, KEY + name: "in_situ"}, CO2_OP) == "moncrieff97", name
    assert method_for({**cfg, KEY + "CO2@B": "in_situ"}, H2O) == "moncrieff97"
    assert method_for({**cfg, KEY + "CO2@B": ""}, CO2) == "moncrieff97"  # empty is absent


def test_a_key_that_names_no_gas_variable_is_said_and_not_read(caplog):
    cfg = {METHOD: "moncrieff97", KEY + "CO2": "in_situ", KEY + "XYZ@B": "in_situ"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert variable_methods(cfg) == {}
        variable_methods(cfg)
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 2  # once per key, not once per call
    assert any("'CO2' is not a gas variable at an instrument" in m for m in said)
    assert method_for(cfg, CO2) == "moncrieff97"


def test_a_gas_switched_off_has_no_factor_and_is_not_marked():
    res = _run("moncrieff97", **{"CH4@B": "none"})
    assert CH4 not in res.scf[W]
    assert CH4 not in res.scf_path.get(W, {})
    raw = res.fx["matter"][CH4]["raw"]
    assert _flux(res, CH4) == raw["raw"]
    assert res.scf[W][CO2] == _run("moncrieff97").scf[W][CO2]


def test_run_wide_off_with_one_gas_on_corrects_that_gas_alone():
    res = _run("none", **{"CO2@B": "moncrieff97"})
    assert set(res.scf[W]) == {CO2}
    assert res.scf[W][CO2] == _run("moncrieff97").scf[W][CO2]
    assert res.scf_path[W] == {CO2: "moncrieff97"}  # nothing went uncorrected


def test_a_gas_on_without_a_factor_is_marked_uncorrected():
    """in_situ for CH4 with an assessment that has no CH4 cut-off."""
    md, res = _slot()
    cfg = _cfg("moncrieff97")
    cfg[KEY + "CH4@B"] = "in_situ"
    cfg["_spectral_assessment_cache"].tf_params.pop(("ch4", 0))
    correct_spectral_attenuations_driver(cfg, md, res)
    fluxes_driver(cfg, md, res)
    assert res.scf_path[W][CH4] == SCF_PATH_UNCORRECTED
    assert res.scf_reason[W][CH4] == "no_fc"


def test_the_assessment_and_the_store_are_needed_when_any_variable_uses_in_situ(tmp_path):
    assert not uses_in_situ({METHOD: "moncrieff97"})
    assert uses_in_situ({METHOD: "in_situ"})
    assert uses_in_situ({METHOD: "none", KEY + "CH4@B": "in_situ"})
    assert not uses_in_situ({METHOD: "none", KEY + "CH4@B": "massman00"})
    syscfg = SimpleNamespace(input_dir=tmp_path)
    assert plan_store_use({METHOD: "moncrieff97", KEY + "CH4@B": "in_situ"},
                          syscfg, "run").needs_store
    assert not plan_store_use({METHOD: "moncrieff97"}, syscfg, "run").needs_store


def test_each_flux_says_its_method_only_when_a_per_variable_key_is_set():
    assert not per_variable_keys_set({METHOD: "in_situ"})
    assert not _run("in_situ").scf_method
    res = _run("moncrieff", **{"CO2@B": "in_situ", "CH4@B": "off"})
    assert res.scf_method == {W: {CO2: "in_situ", H2O: "moncrieff97", CH4: "none",
                                  CO2_OP: "moncrieff97", T: "moncrieff97", U: "moncrieff97"}}
    out: dict = {}
    _flatten_sa_results("A", res, {}, out)
    assert out["FC_SCF_METHOD"] in {"in_situ", "moncrieff97"}  # two CO2 analysers, one name
    assert out["FH2O_SCF_METHOD"] == out["LE_SCF_METHOD"] == "moncrieff97"
    assert out["FCH4_SCF_METHOD"] == "none"
    assert out["H_SCF_METHOD"] == out["TAU_SCF_METHOD"] == "moncrieff97"


def test_a_flux_whose_method_is_off_equals_its_uncorrected_flux_in_the_output():
    out = {"TAU": 0.2, "USTAR": 0.4, "TAU_SCF_METHOD": "none"}
    derived = derive_uncorr_fluxes(out)
    assert derived["TAU_UNCORR"] == 0.2
    assert derived["USTAR_UNCORR"] == 0.4
    assert "TAU_UNCORR" not in derive_uncorr_fluxes({"TAU": 0.2, "USTAR": 0.4})

"""A gas whose in-situ fit finds no roll-off takes the analytic factor (fluxit-254).

The rehearsals (bench-067, bench-068) found FC and LE corrected by exactly
1.0 wherever the in-situ fit found no roll-off, with nothing but the reason
column to say so. Grey, 25 Nov: CO2 switches to the analytic factor built
from the analyser's path, separation and response time; open-path water
vapour, fitted as CO2 is, does the same; a closed path's RH class with no
roll-off keeps 1.0. ``no_rolloff = analytic`` in ``species.ini`` says which
species switch: CH4 and N2O followed on Grey's word (fluxit-257); the others
(NH3, ...) keep 1.0. Every such factor says so: the path names the method
(``moncrieff97``) or stays the in-situ ``direct`` at 1.0, and the reason is
the fit's own.
"""
from __future__ import annotations

import logging

import pytest
from test_spectra_selection import _railed_inputs

from fluxit.aggregates import SonicResults
from fluxit.species import no_rolloff
from fluxit.steps.flux import spectral_corrections
from fluxit.steps.flux.spectral_assessment import (
    FcRhModel,
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
)
from fluxit.steps.flux.spectral_corrections import (
    _compute_in_situ_correction,
    _compute_spectral_corrections,
)

_OPEN = {"type": "gas_analyzer", "model": "li7500a", "path_type": "open",
         "path_length": "125", "path_width": "10", "response_time": "100",
         "offset_north": "10", "offset_east": "5", "offset_vertical": "0"}
_CLOSED = {**_OPEN, "model": "li7200", "path_type": "closed",
           "tube_length": "71", "tube_inner_diam": "5.3", "flow_rate": "12"}


def _slot(gas_col: str, ga: dict, tf_params: dict, fc_models=None):
    cfg, md, res, sa, co = _railed_inputs("optimal")
    md["instrument.B"] = dict(ga)
    res.cv = {"W@A": {gas_col: 5e-6, "T_SONIC@A": 0.05}}
    sa = SpectralAssessmentResult(
        tf_params=tf_params, h2o_fc_model=None, ibrom_stable=None, ibrom_unstable=None,
        config=sa.config, classification_mode="static", sorbing_fc_models=fc_models)
    return cfg, md, res, sa, co


def _in_situ(gas_col, ga, tf_params, fc_models=None):
    cfg, md, res, sa, co = _slot(gas_col, ga, tf_params, fc_models)
    _compute_in_situ_correction(cfg, md, res, sa, co, bm={"RH": 65.0})
    return (res.scf["W@A"].get(gas_col), res.scf_path["W@A"].get(gas_col),
            res.scf_reason["W@A"].get(gas_col))


def _analytic(gas_col, ga):
    """The same half-hour's factor under the run-wide moncrieff97."""
    cfg, md, res, _sa, _co = _slot(gas_col, ga, {})
    fresh = SonicResults(anemometer_id="A")
    fresh.cv, fresh.tu, fresh.st, fresh.td = res.cv, res.tu, res.st, res.td
    _compute_spectral_corrections(cfg, md, fresh, "moncrieff97",
                                  {gas_col: "moncrieff97", "T_SONIC@A": "moncrieff97"})
    return fresh.scf["W@A"][gas_col]


def _railed(diag="no_rolloff"):
    return TFParams(fc=77.0, Fn=1.0, tf_model="iir", unresolved=True, rolloff_diag=diag)


def test_the_species_say_which_switch():
    assert no_rolloff("co2") == no_rolloff("H2O") == "analytic"
    assert no_rolloff("ch4") == no_rolloff("n2o") == "analytic"
    assert no_rolloff("nh3") == no_rolloff("unknown") == "unity"
    with pytest.raises(ValueError, match="no_rolloff"):
        no_rolloff("co2", {"CO2": {"no_rolloff": "one"}})


@pytest.mark.parametrize("ga", [_OPEN, _CLOSED], ids=["open", "closed"])
def test_co2_with_no_roll_off_takes_the_analytic_factor(ga):
    col = "CO2_MIXING_RATIO@B"
    scf, path, reason = _in_situ(col, ga, {("co2", 0): _railed()})
    assert (path, reason) == ("moncrieff97", "no_rolloff")
    assert scf > 1.0
    assert scf == pytest.approx(_analytic(col, ga), rel=1e-12)


def test_the_fit_s_own_reason_is_kept():
    _scf, path, reason = _in_situ("CO2_MIXING_RATIO@B", _OPEN,
                                  {("co2", 0): _railed("unrepresentable")})
    assert (path, reason) == ("moncrieff97", "unrepresentable")


@pytest.mark.parametrize("missing", ["path_length", "response_time"])
def test_a_missing_figure_keeps_1_with_the_fit_s_reason(missing):
    # Declared 0: left out, the registry gives the LI-7500A's own figure.
    ga = {**_OPEN, missing: "0"}
    assert _in_situ("CO2_MIXING_RATIO@B", ga, {("co2", 0): _railed()}) == (
        1.0, "direct", "no_rolloff")


def test_a_closed_path_without_its_tube_keeps_1():
    ga = {**_CLOSED, "flow_rate": "0"}
    assert _in_situ("CO2_MIXING_RATIO@B", ga, {("co2", 0): _railed()}) == (
        1.0, "direct", "no_rolloff")


def test_methane_on_an_li7700_takes_the_analytic_factor():
    """The LI-7700's path, width and response time come from the registry."""
    col = "CH4_MIXING_RATIO@B"
    ga = {"type": "gas_analyzer", "model": "li7700", "path_type": "open",
          "offset_north": "40", "offset_east": "-20", "offset_vertical": "0"}
    scf, path, reason = _in_situ(col, ga, {("ch4", 0): _railed()})
    assert (path, reason) == ("moncrieff97", "no_rolloff")
    assert scf > 1.0
    assert scf == pytest.approx(_analytic(col, ga), rel=1e-12)


# A closed-path N2O analyser whose site declares its cell and tube: the
# registry's Aerodyne QCL leaves them blank (instruments.ini).
_QCL = {**_CLOSED, "model": "qcl"}


def test_nitrous_oxide_on_a_closed_path_takes_the_analytic_factor():
    col = "N2O_MIXING_RATIO@B"
    scf, path, reason = _in_situ(col, _QCL, {("n2o", 0): _railed("unrepresentable")})
    assert (path, reason) == ("moncrieff97", "unrepresentable")
    assert scf > 1.0
    assert scf == pytest.approx(_analytic(col, _QCL), rel=1e-12)


def test_nitrous_oxide_in_laminar_tube_flow_is_its_own():
    """At 12 L/min in a 5.3 mm tube the flow is turbulent and the tube term
    does not depend on the gas; at 1 L/min it is laminar and the attenuation
    takes N2O's diffusivity, not CO2's."""
    ga = {**_QCL, "flow_rate": "1"}
    n2o, path, _reason = _in_situ("N2O_MIXING_RATIO@B", ga, {("n2o", 0): _railed()})
    assert path == "moncrieff97"
    assert n2o == pytest.approx(_analytic("N2O_MIXING_RATIO@B", ga), rel=1e-12)
    co2, _path, _reason = _in_situ("CO2_MIXING_RATIO@B", ga, {("co2", 0): _railed()})
    # N2O diffuses faster than CO2 (1.436e-5 vs 1.381e-5 m2/s): less attenuation.
    assert 1.0 < n2o < co2


def test_nitrous_oxide_without_its_figures_keeps_1(monkeypatch, caplog):
    """The registry's QCL has no path length or response time: 1.0, with the
    fit's reason, until the metadata declares them; said once per instrument."""
    monkeypatch.setattr(spectral_corrections, "_warned_no_rolloff", set())
    ga = {k: v for k, v in _QCL.items() if k not in ("path_length", "response_time")}
    with caplog.at_level(logging.WARNING, logger=spectral_corrections.logger.name):
        for _ in range(2):
            assert _in_situ("N2O_MIXING_RATIO@B", ga, {("n2o", 0): _railed()}) == (
                1.0, "direct", "no_rolloff")
    said = [r.getMessage() for r in caplog.records if "no roll-off" in r.getMessage()]
    assert len(said) == 1 and "path_length, response_time" in said[0]


def test_ammonia_keeps_1():
    """NH3 is ``unity``; on an open path it is fitted in one class, so this is
    the species switch and nothing else."""
    assert _in_situ("NH3_MIXING_RATIO@B", _OPEN, {("nh3", 0): _railed()}) == (
        1.0, "direct", "no_rolloff")


def test_open_path_water_vapour_takes_the_analytic_factor():
    col = "H2O_MIXING_RATIO@B"
    ga = {**_OPEN, "allow_openpath_mr": "true"}
    scf, path, reason = _in_situ(col, ga, {("h2o", 0): _railed()})
    assert (path, reason) == ("moncrieff97", "no_rolloff")
    assert scf == pytest.approx(_analytic(col, ga), rel=1e-12)


def test_a_closed_path_rh_class_with_no_roll_off_keeps_1():
    """The fc(RH) model gives 1 Hz at the slot's RH, a cut-off the band-pass
    would correct by more than 1; the slot's own RH class found no roll-off,
    so its factor is 1.0 with that class's reason."""
    bins = SpectralAssessmentConfig().rh_bins
    model = FcRhModel(A=0.0, B=0.0, C=0.0, rh_scale="percent")
    railed = {("h2o", b): _railed() for b in bins}
    assert _in_situ("H2O_MIXING_RATIO@B", _CLOSED, railed, {"h2o": model}) == (
        1.0, "direct", "no_rolloff")
    # A resolved class is read from the fc(RH) model, as before: no 1.0.
    resolved = {("h2o", b): TFParams(fc=1.0, Fn=1.0, tf_model="iir") for b in bins}
    scf, _path, reason = _in_situ("H2O_MIXING_RATIO@B", _CLOSED, resolved, {"h2o": model})
    assert scf != 1.0 and reason != "no_rolloff"

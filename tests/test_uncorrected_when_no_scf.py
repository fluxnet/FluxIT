"""With no spectral correction factor the flux is the uncorrected one (fluxit-147).

Grey, 17 Nov: "if the SCF is not available the final flux is the uncorrected
one, with due warning." With a correction on, a flux whose factor is missing
-- NaN or never computed, for any reason -- takes a factor of 1, so a
closed-path mixing ratio's final flux is its ``<FLUX>_UNCORR``. Each such
half-hour reads ``uncorrected`` in ``<FLUX>_SCF_PATH`` with the reason in
``<FLUX>_SCF_PATH_REASON``, and the run log warns once per flux and reason. A
factor that exists is applied as before. DESIGN.md D28.

The slot is ``test_spectra_selection._railed_inputs``' synthetic one (a sonic
A and a closed-path analyser B logging CO2 and H2O mixing ratios); the
left-out gas comes from a real assessment of ``test_assess_api``'s site.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pytest
from test_assess_api import loaded as loaded  # noqa: PLC0414
from test_assess_api import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit.aggregates import SCF_PATH_UNCORRECTED, SonicResults
from fluxit.output_fluxnet import derive_stage_ss_nsr_corrdiff, derive_uncorr_fluxes
from fluxit.run import _final_fx_value
from fluxit.steps.flux import fluxes
from fluxit.steps.flux.fluxes import fluxes_driver
from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
)
from fluxit.steps.flux.spectral_corrections import (
    _compute_in_situ_correction,
    correct_spectral_attenuations_driver,
)

CO2, H2O = "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"
T, U = "T_SONIC@A", "U@A"
F12 = {"flux_computation.correct_spectral_attenuations": "in_situ"}


def _slot() -> tuple[dict, SonicResults, tuple]:
    res = SonicResults(anemometer_id="A")
    res.cv = {"W@A": {CO2: 5e-6, H2O: 2e-4, T: 0.05, U: -0.08, "V@A": 0.0},
              T: {"W@A": 0.05}, U: {"W@A": -0.08}, "V@A": {"W@A": 0.0}}
    res.tu = {"WS": 2.0, "ZL": -0.1}
    res.st = {T: 293.15, CO2: 4.1e-4, H2O: 0.012}
    res.td = {"RHO_CP": 1200.0, "RHO_DRY": 40.0, "RHO_WET": 41.0, "RHO_AIR": 1.2,
              "LAMBDA": 2.45e6, "TA": 293.15, "Q": 0.008, "SIGMA": 0.012,
              "RHO_W": 0.01}
    md = {"z": {"A": 3.5}, "d": 0.0, "Site": {"sampling_frequency": 10.0},
          "_slot_epoch_utc": 1_700_000_000}
    f = np.logspace(-2, np.log10(5), 60)
    co = 10.0 * f / (1 + 10 * f) ** 1.7
    return md, res, (f, co)


def _assessment(**tf) -> SpectralAssessmentResult:
    return SpectralAssessmentResult(
        tf_params={(gas, 0): tp for gas, tp in tf.items()}, h2o_fc_model=None,
        ibrom_stable=None, ibrom_unstable=None,
        config=SpectralAssessmentConfig(sampling_frequency=10.0),
        classification_mode="static")


def _corrected(sa, cfg=F12):
    md, res, co = _slot()
    _compute_in_situ_correction(cfg, md, res, sa, co)
    fluxes_driver(cfg, md, res)
    return res


def _matter(res, var):
    return res.fx["matter"][var]


@pytest.fixture(autouse=True)
def _fresh_warnings():
    fluxes._UNCORRECTED_WARNED.clear()
    yield
    fluxes._UNCORRECTED_WARNED.clear()


# -- a factor that exists ---------------------------------------------------

def test_a_normal_factor_is_applied_as_before():
    res = _corrected(_assessment(co2=TFParams(fc=1.5, Fn=1.0, tf_model="iir")))
    factor = res.scf["W@A"][CO2]
    assert math.isfinite(factor) and factor > 1.0
    raw = _matter(res, CO2)["raw"]
    assert raw["scf"] == factor
    assert raw["raw_scf"] == pytest.approx(raw["raw"] * factor, rel=1e-15)
    assert _final_fx_value(_matter(res, CO2)) == raw["raw_scf"]
    assert res.scf_path["W@A"][CO2] != SCF_PATH_UNCORRECTED
    # H and TAU keep their analytic factors (1 here: the synthetic sonic
    # declares no path length or response time), labelled with the method
    # that computed them, not an in-situ path (fluxit-162: they are the
    # anemometric key's moncrieff97; fluxit-241).
    assert res.scf_path["W@A"][T] == res.scf_path["W@A"][U] == "moncrieff97"
    assert res.fx["energy"]["H"]["raw"]["scf"] == res.scf["W@A"][T] >= 1.0
    assert res.scf_reason["W@A"][U] == "analytic"
    assert math.isfinite(res.scf["W@A"][U])
    assert res.tu["raw"]["tau"] is not None


# -- a no_fc decline ---------------------------------------------------------

def test_a_gas_with_no_cut_off_is_published_uncorrected(caplog):
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        res = _corrected(_assessment(co2=TFParams(fc=1.5, Fn=1.0, tf_model="iir")))
    # H2O has no model in the assessment: declined, factor NaN.
    assert math.isnan(res.scf["W@A"][H2O])
    assert res.scf_path["W@A"][H2O] == SCF_PATH_UNCORRECTED
    assert res.scf_reason["W@A"][H2O] == "no_fc"
    entry = _matter(res, H2O)
    # The final flux is the uncorrected one (closed-path MR: no WPL), where it
    # used to be NaN.
    assert entry["raw"]["scf"] == 1.0
    assert entry["raw"]["raw_scf"] == entry["raw"]["raw"] == pytest.approx(40.0 * 2e-4)
    assert _final_fx_value(entry) == entry["raw"]["raw"]
    warned = [r.getMessage() for r in caplog.records if "no spectral correction" in r.getMessage()]
    assert len(warned) == 1 and H2O in warned[0] and "no_fc" in warned[0]
    # Once per flux and reason: a second half-hour says nothing more.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _corrected(_assessment(co2=TFParams(fc=1.5, Fn=1.0, tf_model="iir")))
    assert not [r for r in caplog.records if "no spectral correction" in r.getMessage()]


def test_the_le_built_from_an_uncorrected_water_flux_is_finite():
    res = _corrected(_assessment(co2=TFParams(fc=1.5, Fn=1.0, tf_model="iir")))
    le = res.fx["energy"][H2O]["humidity"]["LE"]
    assert math.isfinite(le)
    assert math.isfinite(_final_fx_value(res.fx["energy"]["H"]))


# -- a gas the assessment leaves out -------------------------------------------

def test_a_gas_left_out_of_the_assessment_is_published_uncorrected(site, loaded):
    one = assess_api.spectral(
        loaded, {**site["settings"],
                 "flux_computation.correct_spectral_attenuations.in_situ.gases": "co2"})
    assert one.gases == ["co2"]
    res = _corrected(one.assessment)
    assert res.scf_path["W@A"][H2O] == SCF_PATH_UNCORRECTED
    assert res.scf_reason["W@A"][H2O] == "no_fc"
    entry = _matter(res, H2O)
    assert _final_fx_value(entry) == entry["raw"]["raw"]
    assert math.isfinite(_final_fx_value(entry))


# -- no assessment, no factor computed, the correction off -------------------

def test_with_no_assessment_every_gas_is_uncorrected_and_h_still_corrected():
    res = _corrected(None)
    for var in (CO2, H2O):
        assert res.scf_reason["W@A"][var] == "no_assessment"
        assert _final_fx_value(_matter(res, var)) == _matter(res, var)["raw"]["raw"]
    assert res.scf_path["W@A"][T] == "moncrieff97"
    assert math.isfinite(res.scf["W@A"][T])


def test_no_assessment_file_declines_rather_than_raises(tmp_path):
    md, res, _co = _slot()
    cfg = {**F12, "io.store_dir": str(tmp_path / "no_store")}
    correct_spectral_attenuations_driver(cfg, md, res)
    assert res.scf_reason["W@A"][CO2] == "no_assessment"
    assert math.isnan(res.scf["W@A"][CO2])


def test_a_factor_never_computed_is_marked_when_the_correction_is_on():
    md, res, _co = _slot()
    res.tu = {"WS": 2.0}               # no stability: moncrieff97 computes nothing
    cfg = {"flux_computation.correct_spectral_attenuations": "moncrieff97"}
    correct_spectral_attenuations_driver(cfg, md, res)
    assert not res.scf
    fluxes_driver(cfg, md, res)
    for var in (CO2, H2O, T, U):
        assert res.scf_path["W@A"][var] == SCF_PATH_UNCORRECTED
        assert res.scf_reason["W@A"][var] == "not_computed"
    assert "V@A" not in res.scf_path["W@A"]


def test_with_the_correction_off_nothing_is_marked(caplog):
    md, res, _co = _slot()
    cfg = {"flux_computation.correct_spectral_attenuations": "none"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        fluxes_driver(cfg, md, res)
    assert not res.scf_path and not res.scf_reason
    assert not [r for r in caplog.records if "no spectral correction" in r.getMessage()]
    entry = _matter(res, CO2)
    assert _final_fx_value(entry) == entry["raw"]["raw"]


# -- the output columns --------------------------------------------------------

def test_the_uncorrected_and_staged_columns_take_the_factor_as_one():
    out = {"TAU": -0.2, "USTAR": 0.4, "TAU_SCF": float("nan"),
           "TAU_SCF_PATH": SCF_PATH_UNCORRECTED, "TAU_SCF_PATH_REASON": "not_computed",
           "FC": 3.0, "FC_UNCORR": 3.0, "FC_SCF": float("nan"),
           "FC_SCF_PATH": SCF_PATH_UNCORRECTED}
    derived = derive_uncorr_fluxes(out)
    assert derived["TAU_UNCORR"] == -0.2
    assert derived["USTAR_UNCORR"] == 0.4
    staged = derive_stage_ss_nsr_corrdiff({**out, **derived})
    assert staged["FC_STAGE2"] == 3.0
    # A missing factor without the marker still gives nothing.
    assert "TAU_UNCORR" not in derive_uncorr_fluxes({"TAU": -0.2, "TAU_SCF": float("nan")})

"""The spectral assessment can leave a gas out (fluxit-145).

`flux_computation.correct_spectral_attenuations.in_situ.gases` names the
gases the assessment fits, by species name. Absent, every gas with a stored
spectrum is fitted, as before, and the assessment file is what it was. A gas
left out gets no fit and no factor, and the assessment's ``notes`` say so; the
gases it keeps fit exactly as they do in an assessment of every gas. A name
the species registry does not declare is refused.

The API cases run on ``test_assess_api.py``'s synthetic site (CO2 and H2O).
"""
from __future__ import annotations

import json

import pytest
from test_assess_api import loaded as loaded  # noqa: PLC0414
from test_assess_api import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit.run import _assessment_rerun, _build_sa_config
from fluxit.steps.flux.spectral_assessment import (
    GasEntry,
    SpectralAssessmentConfig,
    select_gases,
)
from fluxit.steps.flux.spectral_assessment_io import _config_to_dict, read_assessment
from fluxit.steps.flux.spectral_corrections import _get_fratini_fc

F12 = "flux_computation.correct_spectral_attenuations.in_situ."
KEY = F12 + "gases"
BOTH = [GasEntry("co2", False), GasEntry("h2o", True)]


# -- the key ----------------------------------------------------------------

def test_without_the_key_every_gas_is_fitted_and_nothing_is_recorded():
    sa = _build_sa_config({})
    assert sa.gases is None
    assert select_gases(BOTH, sa) == (BOTH, [])
    # An assessment written before the key existed records no `gases`, and
    # `run` compares the recorded config with this dict: no refit for it.
    assert "gases" not in _config_to_dict(sa)
    assert _build_sa_config({KEY: ""}).gases is None
    assert _build_sa_config({KEY: " , "}).gases is None


def test_the_key_reads_species_names_in_any_case():
    sa = _build_sa_config({KEY: " CO2, ch4,co2 "})
    assert sa.gases == ["co2", "ch4"]
    assert _config_to_dict(sa)["gases"] == ["co2", "ch4"]


def test_a_gas_left_out_is_not_fitted_and_a_note_says_so():
    kept, notes = select_gases(BOTH, SpectralAssessmentConfig(gases=["co2"]))
    assert kept == [GasEntry("co2", False)]
    assert len(notes) == 1
    assert notes[0].startswith("h2o: left out")
    assert "gases = co2" in notes[0]


def test_an_unknown_name_is_refused():
    with pytest.raises(ValueError, match=r"gases names c02, which the species registry"):
        _build_sa_config({KEY: "c02, h2o"})


def test_a_recorded_assessment_of_every_gas_is_refitted_once_the_key_is_set(tmp_path):
    path = tmp_path / "spectral_assessment.json"
    path.write_text(json.dumps({"config": _config_to_dict(_build_sa_config({}))}),
                    encoding="utf-8")
    assert _assessment_rerun(path, _config_to_dict(_build_sa_config({}))) is None
    assert _assessment_rerun(path, _config_to_dict(_build_sa_config({KEY: "co2"}))) \
        == "settings"


# -- the assessment ---------------------------------------------------------

def test_the_gas_kept_fits_as_in_an_assessment_of_every_gas(site, loaded):
    full = assess_api.spectral(loaded, site["settings"])
    assert set(full.gases) == {"co2", "h2o"}
    assert full.assessment.notes == []
    one = assess_api.spectral(loaded, {**site["settings"], KEY: "co2"})
    assert one.gases == ["co2"]
    assert set(one.per_gas) == {"co2"}
    co2 = {k: v for k, v in full.assessment.tf_params.items() if k[0] == "co2"}
    assert co2, "the synthetic classes should fit"
    assert one.assessment.tf_params == co2
    assert one.assessment.h2o_fc_model is None
    assert "h2o" not in (one.assessment.sorbing_fc_models or {})
    assert "h2o" not in one.assessment.selection_report["gases"]
    assert one.assessment.ibrom_stable == full.assessment.ibrom_stable
    assert one.assessment.ibrom_unstable == full.assessment.ibrom_unstable
    assert [n.split(":")[0] for n in one.assessment.notes] == ["h2o"]
    # The flux run finds no cut-off for it, and so declines its correction
    # (`no_fc`), as for any gas an assessment holds no model for.
    assert _get_fratini_fc("h2o", {}, {}, one.assessment) == (None, None)


def test_the_file_carries_the_notes_and_the_key_only_when_set(site, loaded):
    full = assess_api.spectral(loaded, site["settings"])
    path = assess_api.save(loaded, "every gas", assess_api.SPECTRAL, full)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert "notes" not in doc
    assert "gases" not in doc["config"]
    assert read_assessment(path).notes == []

    one = assess_api.spectral(loaded, {**site["settings"], KEY: "co2"})
    path = assess_api.save(loaded, "co2 only", assess_api.SPECTRAL, one)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["config"]["gases"] == ["co2"]
    back = read_assessment(path)
    assert back.notes == one.assessment.notes
    assert back.config.gases == ["co2"]


def test_leaving_out_every_stored_gas_is_refused(site, loaded):
    with pytest.raises(ValueError, match="leave out every gas"):
        assess_api.spectral(loaded, {**site["settings"], KEY: "ch4"})


def test_an_unknown_name_is_refused_by_the_api(site, loaded):
    with pytest.raises(ValueError, match="does not declare"):
        assess_api.spectral(loaded, {**site["settings"], KEY: "co2, methane"})

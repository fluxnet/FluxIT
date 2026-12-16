"""Every sorbing gas's fc(RH) model survives the assessment file (fluxit-150).

The static assessment fits an fc(RH) model for each sorbing gas the species
registry declares (H2O, NH3, SO2, HCHO, CH3OH), but the file kept only H2O's,
as ``h2o_fc_model``. After a reload the correction found no model for the
others and published them uncorrected (``no_fc``). The file now carries every
model under ``sorbing_fc_models``, and a reloaded assessment gives the cut-off
the one in memory gives, to the bit.
"""
from __future__ import annotations

import json

import pytest

from fluxit.species import load_species_registry
from fluxit.steps.flux.spectral_assessment import (
    FcRhModel,
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
)
from fluxit.steps.flux.spectral_assessment_io import read_assessment, write_assessment
from fluxit.steps.flux.spectral_corrections import _get_fratini_fc

_SORBING = sorted(
    name.lower() for name, rec in load_species_registry().items()
    if str(rec.get("sorbing", "false")).strip().lower() in {"true", "1", "yes"})

_H2O = FcRhModel(-1.234567890123e-4, 2.718281828e-3, -1.1, "percent", None)
_MD = {"Site": {"elevation": 300.0}}
_RHS = (12.5, 40.0, 63.3, 81.7, 97.9)


def _model_for(gas: str) -> FcRhModel:
    """A model of its own per gas, in each of the forms a fit can take: the
    EddyPro fraction scale and the endpoint guard's high-RH clamp."""
    k = _SORBING.index(gas) + 1
    return FcRhModel(-3.1e-5 * k, 1.7e-3 / k, -0.9 - 0.1 * k,
                     "fraction" if k % 2 else "percent",
                     70.0 + k if k % 3 == 0 else None)


def _result(models: dict) -> SpectralAssessmentResult:
    return SpectralAssessmentResult(
        tf_params={("co2", 6): TFParams(fc=0.88, Fn=1.01, tf_model="iir")},
        h2o_fc_model=models.get("h2o"),
        sorbing_fc_models=models or None,
        ibrom_stable=None, ibrom_unstable=None,
        config=SpectralAssessmentConfig(),
    )


def _fc(gas: str, result, rh: float):
    return _get_fratini_fc(gas, dict(_MD), {}, result, cfg={}, bm={"RH": rh})


def test_the_registry_declares_sorbing_gases_besides_h2o():
    assert "h2o" in _SORBING
    assert len(_SORBING) > 1


@pytest.mark.parametrize("gas", [g for g in _SORBING if g != "h2o"])
def test_a_sorbing_gas_model_round_trips_beside_h2o(tmp_path, gas):
    original = _result({"h2o": _H2O, gas: _model_for(gas)})
    path = tmp_path / "spectral_assessment.json"
    write_assessment(original, path)
    loaded = read_assessment(path)

    assert loaded.sorbing_fc_models == original.sorbing_fc_models
    for rh in _RHS:
        for g in ("h2o", gas):
            fc_mem, tp_mem = _fc(g, original, rh)
            assert fc_mem is not None and tp_mem is None
            assert _fc(g, loaded, rh) == (fc_mem, None)


def test_every_sorbing_gas_at_once(tmp_path):
    models = {g: (_H2O if g == "h2o" else _model_for(g)) for g in _SORBING}
    original = _result(models)
    path = tmp_path / "spectral_assessment.json"
    write_assessment(original, path)
    loaded = read_assessment(path)

    assert loaded.sorbing_fc_models == models
    for g in _SORBING:
        assert [_fc(g, loaded, rh) for rh in _RHS] == \
               [_fc(g, original, rh) for rh in _RHS]


def test_h2o_alone_keeps_its_own_key_and_cut_off(tmp_path):
    original = _result({"h2o": _H2O})
    path = tmp_path / "spectral_assessment.json"
    write_assessment(original, path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["h2o_fc_model"] == doc["sorbing_fc_models"]["h2o"]

    loaded = read_assessment(path)
    assert loaded.h2o_fc_model == _H2O
    assert [_fc("h2o", loaded, rh) for rh in _RHS] == \
           [_fc("h2o", original, rh) for rh in _RHS]


def test_a_file_written_before_the_key_still_corrects_h2o(tmp_path):
    """An assessment written before fluxit-150 holds only ``h2o_fc_model``:
    H2O is found through it as before; the other sorbing gases have no model
    until the assessment is fitted again."""
    path = tmp_path / "spectral_assessment.json"
    write_assessment(_result({"h2o": _H2O, "nh3": _model_for("nh3")}), path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["sorbing_fc_models"]
    path.write_text(json.dumps(doc), encoding="utf-8")

    loaded = read_assessment(path)
    assert loaded.sorbing_fc_models is None
    assert _fc("h2o", loaded, 63.3) == _fc("h2o", _result({"h2o": _H2O}), 63.3)
    assert _fc("nh3", loaded, 63.3) == (None, None)


def test_no_sorbing_model_writes_no_key(tmp_path):
    path = tmp_path / "spectral_assessment.json"
    write_assessment(_result({}), path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert "sorbing_fc_models" not in doc
    assert read_assessment(path).sorbing_fc_models is None

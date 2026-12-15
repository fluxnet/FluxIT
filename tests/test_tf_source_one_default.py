"""One default for the spectral assessment's transfer-function source (fluxit-214).

The run's default, the configuration dataclass's own and what an assessment
file is read as were three things: ``csa``, ``psa`` and ``psa``. Now there is
one constant, ``DEFAULT_TF_SOURCE`` (the cospectral fit, fluxit-189), and an
assessment file that does not record its source is refused in one line, to be
made again, rather than read as either.
"""
from __future__ import annotations

import json

import pytest

from fluxit import assess_api
from fluxit.steps.flux.spectral_assessment import (
    DEFAULT_TF_SOURCE,
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
    recorded_tf_source,
)
from fluxit.steps.flux.spectral_assessment_io import read_assessment, write_assessment
from fluxit.steps.flux.timelag_io import (
    cospectral_refusal,
    cospectral_setup_differences,
)


def _written(tmp_path, source: str | None):
    """A spectral assessment file whose config records ``source`` (None: no
    config at all; "": a config without the key)."""
    path = tmp_path / "spectral_assessment.json"
    write_assessment(SpectralAssessmentResult(
        tf_params={("co2", 1): TFParams(fc=1.0, Fn=1.0, tf_model="iir")},
        h2o_fc_model=None, ibrom_stable=None, ibrom_unstable=None,
        config=SpectralAssessmentConfig(tf_source=source or "psa")), path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if source is None:
        del doc["config"]
    elif source == "":
        del doc["config"]["tf_source"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_the_default_is_the_cospectral_fit_everywhere():
    assert DEFAULT_TF_SOURCE == "csa"
    assert SpectralAssessmentConfig().tf_source == DEFAULT_TF_SOURCE
    assert assess_api.default_spectral_settings(1800)[
        "flux_computation.correct_spectral_attenuations.in_situ.tf_source"] == DEFAULT_TF_SOURCE


@pytest.mark.parametrize("source", ["psa", "csa"])
def test_a_file_that_records_its_source_reads_as_it(tmp_path, source):
    assert read_assessment(_written(tmp_path, source)).config.tf_source == source


@pytest.mark.parametrize("source", [None, ""])
def test_a_file_without_its_source_is_refused_in_one_line(tmp_path, source):
    path = _written(tmp_path, source)
    with pytest.raises(ValueError) as err:
        read_assessment(path)
    message = str(err.value)
    assert "\n" not in message
    assert str(path) in message
    assert "make it again" in message


@pytest.mark.parametrize("config", [{}, None, {"tf_source": ""}, {"fc_rh_fit": "x"}])
def test_the_recorded_source_is_never_guessed(config):
    with pytest.raises(ValueError, match="no tf_source"):
        recorded_tf_source(config, "The spectral assessment 'x'")


def test_the_cospectral_check_refuses_a_config_without_its_source():
    with pytest.raises(ValueError, match="'x'.*no tf_source"):
        cospectral_refusal({}, {}, "The spectral assessment 'x'")
    with pytest.raises(ValueError, match="no tf_source"):
        cospectral_setup_differences({"min_ustar": 0.1}, {})
    # A power-spectral fit still goes with any time-lag setup.
    assert cospectral_setup_differences({"tf_source": "psa"}, {}) is None

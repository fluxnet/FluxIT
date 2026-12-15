"""A half-hour whose RH class the fc(RH) endpoint guard pooled reads the
pooled class's fit (fluxit-169).

The guard (``fc_rh_fit = log_lnis``) pools the top RH classes into the class
below them until the top holds enough half-hours; a pooled class then has no
fit of its own. The assessment records the pooling
(``SpectralAssessmentResult.pooled_classes``), the JSON keeps it, and the
correction's ``t_lpf`` lookup follows it, where it used to find nothing and
fall back to the plain cut-off (station long under csa: 1,192 H2O half-hours).
"""
from __future__ import annotations

import numpy as np
import pytest
from test_assess_api import _fine_rh_bins
from test_assess_api import loaded as loaded  # noqa: PLC0414
from test_assess_api import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit.steps.flux import spectral_corrections
from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
    _merge_top_rh_class,
)
from fluxit.steps.flux.spectral_assessment_io import read_assessment, write_assessment
from fluxit.steps.flux.spectral_corrections import _fitted_t_lpf

SLOT = {"_slot_epoch_utc": 1751328000}      # 2025-07-01 00:00 UTC


def _acc(n):
    return {'gas_sum': np.ones(5), 'ref_sum': np.ones(5) * 2,
            'count': np.full(5, n, dtype=int), 'n_intervals': n}


def test_the_guard_returns_the_class_each_pooled_class_ended_in():
    """Long's H2O: RH90, RH80 and RH70 each too small in turn, all end in RH60."""
    ens = {50: _acc(300), 60: _acc(25), 70: _acc(6), 80: _acc(9), 90: _acc(4)}
    assert _merge_top_rh_class(ens, n_min_top=30, gas='h2o') == {90: 60, 80: 60, 70: 60}
    assert sorted(ens) == [50, 60] and ens[60]['n_intervals'] == 44
    # A top class large enough pools nothing.
    assert _merge_top_rh_class({10: _acc(40), 20: _acc(30)}, n_min_top=30, gas='h2o') == {}


def _assessment(pooled: dict | None, tf_model: str = 'iir_phase') -> SpectralAssessmentResult:
    """RH classes 10, 30 and 60 fitted; 50 too small to fit and not pooled;
    70, 80 and 90 pooled into 60 when ``pooled`` says so."""
    tps = {10: 0.2, 30: 0.5, 60: 1.32}
    return SpectralAssessmentResult(
        tf_params={('h2o', c): TFParams(fc=0.3, Fn=1.0, tf_model=tf_model, t_lpf=t)
                   for c, t in tps.items()},
        h2o_fc_model=None, ibrom_stable=None, ibrom_unstable=None,
        config=SpectralAssessmentConfig(), pooled_classes=pooled)


def _t_lpf(result, rh, monkeypatch):
    monkeypatch.setattr(spectral_corrections, "_resolve_slot_rh",
                        lambda *a, **k: (rh, "ec_means"))
    return _fitted_t_lpf('h2o', None, result, SLOT, {})


@pytest.mark.parametrize("reloaded", [False, True], ids=["in memory", "from the JSON"])
def test_a_pooled_class_reads_the_class_it_was_pooled_into(reloaded, monkeypatch, tmp_path):
    result = _assessment({'h2o': {90: 60, 80: 60, 70: 60}})
    if reloaded:
        write_assessment(result, tmp_path / "spectral_assessment.json")
        result = read_assessment(tmp_path / "spectral_assessment.json")
        assert result.pooled_classes == {'h2o': {90: 60, 80: 60, 70: 60}}
    # RH 92 -> class 90, 84 -> 80, 72 -> 70: all pooled into 60.
    for rh in (92.0, 84.0, 72.0, 62.0):
        assert _t_lpf(result, rh, monkeypatch) == 1.32, rh
    assert _t_lpf(result, 12.0, monkeypatch) == 0.2
    assert _t_lpf(result, 33.0, monkeypatch) == 0.5
    # A class too small to fit that was not pooled has no fit: the plain cut-off.
    assert _t_lpf(result, 52.0, monkeypatch) is None


def test_without_the_record_a_pooled_class_finds_nothing(monkeypatch):
    """The fault fixed: looked up by its own class, a pooled class has no fit."""
    assert _t_lpf(_assessment(None), 84.0, monkeypatch) is None
    assert _t_lpf(_assessment(None), 62.0, monkeypatch) == 1.32


def test_a_power_spectral_fit_has_no_t_lpf_pooled_or_not(monkeypatch):
    result = _assessment({'h2o': {90: 60, 80: 60, 70: 60}}, tf_model='iir')
    assert _t_lpf(result, 84.0, monkeypatch) is None
    assert _t_lpf(result, 62.0, monkeypatch) is None


def test_the_assessment_records_the_pooling_and_the_json_keeps_it(site, loaded, monkeypatch,
                                                                 tmp_path):
    """The synthetic site with RH classes 0.2 % wide: the guard pools the top
    class (3 half-hours < 4) into the one below, and the assessment says so;
    its half-hours' verdicts name the class they went into."""
    fit = assess_api.spectral(loaded, _fine_rh_bins(site, monkeypatch))
    assert fit.assessment.pooled_classes == {'h2o': {55.5: 55.3}}
    assert {v for v in fit.slot_verdicts['h2o'].values() if isinstance(v, tuple)} \
        == {("class", 55.1), ("class", 55.3)}
    path = tmp_path / "spectral_assessment.json"
    write_assessment(fit.assessment, path)
    back = read_assessment(path)
    assert back.pooled_classes == {'h2o': {55.5: 55.3}}
    assert set(back.tf_params) == set(fit.assessment.tf_params)


def test_an_assessment_that_pools_nothing_records_nothing(site, loaded, tmp_path):
    """The site's own classes (one per gas) pool nothing; the file holds no record."""
    fit = assess_api.spectral(loaded, site["settings"])
    assert fit.assessment.pooled_classes is None
    path = tmp_path / "spectral_assessment.json"
    write_assessment(fit.assessment, path)
    assert read_assessment(path).pooled_classes is None

"""The spectral assessment's quality gate is Vitale et al. (2020)'s.

Until fluxit-149 the gate graded the reduction's Mahrt (1998) ratios (about 1-3)
and ITC percentages on Mauder & Foken's percent classes, where a ratio of 3 is
class 1, so stationarity never failed a computed half-hour. It now flags each
test no error / moderate / severe on Vitale et al. (2020)'s own thresholds, the
ones ``clean_fluxes`` applies: stationarity on H and on the gas's own flux, ITC
on w only. ``quality_gate`` is off (default), no_error or no_or_moderate_error.
"""
from __future__ import annotations

import json
import logging
import math

import pandas as pd
import pytest

from fluxit import clean_fluxes
from fluxit.run import _SPECTRAL_ASSESSMENT_DERIVED, _assessment_rerun, _build_sa_config
from fluxit.steps.flux import spectral_assessment as sa
from fluxit.steps.flux.spectral_assessment_io import (
    _config_to_dict,
    _dict_to_config,
    _json_default,
)
from fluxit.steps.raw.qc_tests import itc, per_flux

F12 = "flux_computation.correct_spectral_attenuations.in_situ."
NAN = float("nan")


def _row(**stats) -> pd.Series:
    """A reduction summary row: clean on every test unless ``stats`` says otherwise."""
    base = {"qc_m98_H": 1.0, "qc_m98_FC": 1.0, "qc_m98_LE": 1.0, "qc_m98_FCH4": 1.0,
            "qc_itc_w": 10.0, "qc_itc_u": 10.0, "qc_itc_t": 10.0}
    base.update(stats)
    return pd.Series(base)


def _passes(row, gas: str, gate: str) -> bool:
    return sa._quality_gate_passes(row, gas, sa.SpectralAssessmentConfig(quality_gate=gate))


def test_the_thresholds_are_clean_fluxes_own():
    # One definition each, beside its test; clean_fluxes and the gate import it.
    assert (per_flux.M98_MODERATE, per_flux.M98_SEVERE) == (2.0, 3.0)
    assert (itc.ITC_MODERATE_PCT, itc.ITC_SEVERE_PCT) == (30.0, 100.0)
    for name in ("M98_MODERATE", "M98_SEVERE", "ITC_MODERATE_PCT", "ITC_SEVERE_PCT"):
        assert getattr(sa, name) is getattr(clean_fluxes, name)


@pytest.mark.parametrize(("stat", "moderate", "severe", "expected"), [
    (2.0, 2.0, 3.0, 0), (2.01, 2.0, 3.0, 1), (3.0, 2.0, 3.0, 1), (3.01, 2.0, 3.0, 2),
    (30.0, 30.0, 100.0, 0), (30.5, 30.0, 100.0, 1), (100.0, 30.0, 100.0, 1),
    (100.5, 30.0, 100.0, 2), (NAN, 2.0, 3.0, 2), (math.inf, 2.0, 3.0, 2),
])
def test_each_test_is_flagged_as_clean_fluxes_flags_it(stat, moderate, severe, expected):
    assert sa._vitale_class(stat, moderate, severe) == expected


def test_off_by_default_and_off_keeps_everything():
    assert sa.SpectralAssessmentConfig().quality_gate == "off"
    awful = _row(qc_m98_H=50.0, qc_m98_FC=NAN, qc_itc_w=900.0)
    assert sa._quality_gate_passes(awful, "co2", sa.SpectralAssessmentConfig())


def test_the_two_choices():
    clean = _row(qc_m98_H=2.0, qc_m98_FC=2.0, qc_itc_w=30.0)
    moderate = _row(qc_m98_FC=2.5)
    severe = _row(qc_m98_H=3.5)
    assert _passes(clean, "co2", "no_error")
    assert not _passes(moderate, "co2", "no_error")
    assert _passes(moderate, "co2", "no_or_moderate_error")
    assert not _passes(severe, "co2", "no_or_moderate_error")
    assert not _passes(_row(qc_itc_w=150.0), "co2", "no_or_moderate_error")
    assert _passes(_row(qc_itc_w=60.0), "co2", "no_or_moderate_error")
    assert not _passes(_row(qc_itc_w=60.0), "co2", "no_error")


def test_stationarity_on_the_gas_own_flux():
    # Each gas reads its own flux's ratio, named by the QC battery: CO2 -> FC,
    # H2O -> LE, any other species X -> FX. No map in the settings.
    bad_fc = _row(qc_m98_FC=5.0)
    assert not _passes(bad_fc, "co2", "no_or_moderate_error")
    assert _passes(bad_fc, "h2o", "no_error")
    assert _passes(bad_fc, "ch4", "no_error")
    assert not _passes(_row(qc_m98_LE=5.0), "h2o", "no_or_moderate_error")
    assert not _passes(_row(qc_m98_FCH4=5.0), "ch4", "no_or_moderate_error")
    # H's ratio holds for every gas.
    assert not _passes(_row(qc_m98_H=5.0), "ch4", "no_or_moderate_error")


def test_itc_on_w_only():
    assert _passes(_row(qc_itc_u=900.0, qc_itc_t=900.0), "co2", "no_error")


def test_a_test_not_assessed_fails_one_not_carried_is_not_tested():
    # NaN: the slot could not assess it (FMR/LGD over their limits, no u*).
    assert not _passes(_row(qc_m98_FC=NAN), "co2", "no_or_moderate_error")
    assert not _passes(_row(qc_itc_w=NAN), "co2", "no_or_moderate_error")
    # A column the reduction does not carry at all is not tested ...
    no_fc = _row().drop("qc_m98_FC")
    assert _passes(no_fc, "co2", "no_error")
    no_fc["qc_m98_H"] = 2.5   # the others still decide
    assert not _passes(no_fc, "co2", "no_error")
    # ... and a reduction that carries none of the three gates nothing.
    assert _passes(pd.Series({"cov_w_T": 0.1}), "co2", "no_error")


def test_the_selection_names_the_gate_stationarity():
    cfg = sa.SpectralAssessmentConfig(quality_gate="no_error", min_cov_w_Ts=0.0,
                                      min_cov_w_gas=0.0, min_ustar=0.0)
    row = _row(qc_m98_H=2.5)
    reason = sa._selection_reason(0.1, 1e-5, 0.3, row, None, None, None, cfg, 0.0, gas="co2")
    assert reason == "stationarity"
    assert sa._selection_reason(0.1, 1e-5, 0.3, _row(), None, None, None, cfg, 0.0,
                                gas="co2") is None


def test_the_setting_is_read_and_a_wrong_one_refused():
    assert _build_sa_config({}).quality_gate == "off"
    assert _build_sa_config({F12 + "quality_gate": "no_error"}).quality_gate == "no_error"
    assert _build_sa_config({F12 + "quality_gate": " No_Or_Moderate_Error "}
                            ).quality_gate == "no_or_moderate_error"
    assert _build_sa_config({F12 + "quality_gate": ""}).quality_gate == "off"
    with pytest.raises(ValueError, match="no_or_moderate_error"):
        _build_sa_config({F12 + "quality_gate": "moderate"})
    with pytest.raises(ValueError):
        sa._quality_gate_passes(_row(), "co2", sa.SpectralAssessmentConfig(quality_gate="0"))


def test_the_old_keys_are_not_read_and_the_log_says_so(caplog):
    old = {F12 + "mauder_foken_max_class": "0", F12 + "mauder_foken_axis": "u",
           F12 + "mauder_foken_m98_flux.co2": "FC"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        built = _build_sa_config(old)
    assert built.quality_gate == "off"
    assert not hasattr(built, "mauder_foken_max_class")
    text = caplog.text
    assert "mauder_foken_axis, mauder_foken_m98_flux.co2, mauder_foken_max_class" in text
    assert "quality_gate" in text


def test_the_assessment_records_the_gate_only_when_on():
    assert "quality_gate" not in _config_to_dict(sa.SpectralAssessmentConfig())
    on = _config_to_dict(sa.SpectralAssessmentConfig(quality_gate="no_error"))
    assert on["quality_gate"] == "no_error"
    assert _dict_to_config(on).quality_gate == "no_error"


def _old_assessment(tmp_path, max_class: int):
    """An assessment file written before fluxit-149, with the Mauder-Foken keys."""
    recorded = _config_to_dict(_build_sa_config({}))
    recorded.update(mauder_foken_max_class=max_class, mauder_foken_axis="w",
                    mauder_foken_m98_flux_map={"co2": "FC", "h2o": "LE"})
    path = tmp_path / f"spectral_assessment_{max_class}.json"
    path.write_text(json.dumps({"config": recorded}, default=_json_default), encoding="utf-8")
    return path, recorded


def test_an_assessment_written_before_still_loads(tmp_path):
    _, recorded = _old_assessment(tmp_path, 0)
    assert _dict_to_config(dict(recorded)).quality_gate == "off"


@pytest.mark.parametrize(("max_class", "rerun"), [(-1, None), (2, None), (0, "settings"),
                                                   (1, "settings")])
def test_an_old_gate_off_serves_an_old_gate_on_is_fitted_again(tmp_path, max_class, rerun):
    path, _ = _old_assessment(tmp_path, max_class)
    now = _config_to_dict(_build_sa_config({}))
    assert _assessment_rerun(path, now, _SPECTRAL_ASSESSMENT_DERIVED) == rerun
    # The gate on now differs from every old assessment.
    gated = _config_to_dict(_build_sa_config({F12 + "quality_gate": "no_error"}))
    assert _assessment_rerun(path, gated, _SPECTRAL_ASSESSMENT_DERIVED) == "settings"

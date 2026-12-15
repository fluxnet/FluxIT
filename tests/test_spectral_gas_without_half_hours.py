"""A gas with no accepted half-hour: a controlled failure, never a crash (fluxit-205).

On a station of one half-hour the in situ spectral assessment can lose a
gas's only interval to the selection (``csa_sign`` on the AIU station). The
assessment raised, and a run died with "Fatal error during run", a traceback
and no output. Grey (21 Nov): "A controlled failure and a crash are two
different things."

- An assessment asked for on its own (``fluxit assess spectral-attenuations``,
  a UI's Fit through ``assess_api.spectral``) still fails, in one line
  naming the gas, the selection's counts and the hint, with exit status
  ``EXIT_NOT_ASSESSED`` and nothing written.
- A run that fits its own goes on: the object is saved with the gas not
  fitted (its reasons in the selection report), one warning names the gas
  and the counts, and its flux is published uncorrected, ``no_fc`` (Grey,
  fluxit-147). Onboarding's default is saved holding no transfer function.
"""
from __future__ import annotations

import csv
import json
import logging
import sys

import pytest
from test_planar_fit_e2e import _MD, _slot_csv  # tests/ is on sys.path
from test_spectra_selection import _CMAP, _tiny_dataset

from fluxit import assess_api
from fluxit import run as fluxit_run
from fluxit.steps.flux.spectral_assessment import (
    GasEntry,
    NoAcceptedHalfHour,
    SpectralAssessmentConfig,
    _assess_static,
    gases_without_half_hours,
    refuse_gases_without_half_hours,
)
from fluxit.steps.flux.spectral_assessment_io import read_assessment
from fluxit.store import MADE_BY_RUN, Store, saved_assessments


def _empty_co2():
    summary, spectra = _tiny_dataset(cov_gas=1e-12)     # every slot low_flux
    cfg = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5)
    cfg.fitting_method = 'h'
    return _assess_static(spectra, summary, cfg, _CMAP,
                          [GasEntry(species='co2', sorbing=False)])


def test_the_gas_gets_no_fit_and_its_reasons_are_recorded():
    result = _empty_co2()
    assert not any(g == 'co2' for g, _ in result.tf_params)
    assert gases_without_half_hours(result) == {'co2': {'low_flux': 40}}


def test_asked_for_on_its_own_it_refuses_in_one_line():
    with pytest.raises(NoAcceptedHalfHour) as caught:
        refuse_gases_without_half_hours(_empty_co2())
    said = str(caught.value)
    assert "\n" not in said
    assert said == ("Spectral assessment not made: no accepted half-hour for CO2: the "
                    "selection left out all 40 (low_flux 40). Check the selection "
                    "thresholds for this gas (crossed or mis-scaled bounds?).")
    assert isinstance(caught.value, ValueError)     # a UI's Fit shows a ValueError's words


@pytest.fixture
def one_half_hour(request, tmp_path, monkeypatch):
    """One half-hour of noise under in situ. ``own_fit``: another setting,
    so the run fits its own assessment instead of reading onboarding's
    default (fluxit-170) -- the AIU case."""
    own_fit = getattr(request, "param", "default") == "own_fit"
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store = tmp_path / "store"
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = ONE\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[flux_computation]\ncorrect_spectral_attenuations = in_situ\n"
        + ("\n[flux_computation.correct_spectral_attenuations.in_situ]\n"
           "min_samples_per_class = 1\n" if own_fit else ""),
        encoding="utf-8")
    _slot_csv(raw / "20250101_0000_test.csv", seed=1, speed=2.0, direction_deg=90.0)

    def cli(*argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    return {"out": out, "store": store, "cli": cli}


@pytest.mark.parametrize("one_half_hour", ["default", "own_fit"], indirect=True)
def test_a_station_of_one_half_hour_runs_to_the_end_under_in_situ(
        one_half_hour, caplog, request):
    with caplog.at_level(logging.INFO):
        one_half_hour["cli"]("run")
    outputs = sorted(one_half_hour["out"].rglob("*output*.csv"))
    assert outputs, "the run must write its output"
    with outputs[0].open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("status") == "ok"]
    (row,) = rows
    assert row["FC_SCF_PATH"] == "uncorrected"
    assert row["FC_SCF_PATH_REASON"] == "no_fc"
    words = [r.getMessage() for r in caplog.records]
    assert not any("Fatal error" in w or "Spectral assessment not made" in w
                   or "spectral assessment: not made" in w for w in words)
    store = Store.open(one_half_hour["store"])
    # Onboarding's default is saved, holding no transfer function.
    assert not read_assessment(store.spectral_assessment_path(1800)).tf_params
    if request.node.callspec.params["one_half_hour"] == "own_fit":
        warned = [w for w in words if w.startswith("Spectral assessment: no accepted")]
        assert ("Spectral assessment: no accepted half-hour for CO2: the selection left "
                "out all 1 (low_H 1). It gets no fit, and its flux is published "
                "uncorrected (no_fc).") in warned
        (mine,) = [s for s in saved_assessments(store, 1800) if s.made_by == MADE_BY_RUN]
        doc = json.loads(mine.kinds["spectral"]["file"].read_text(encoding="utf-8"))
        co2 = doc["selection_report"]["gases"]["co2"]
        assert co2["n_accepted"] == 0 and co2["reasons"] == {"low_H": 1}
    else:
        assert any("saved with no transfer function: co2: no accepted half-hour, the "
                   "selection left out all 1 (low_H 1)" in w for w in words)


@pytest.mark.parametrize("one_half_hour", ["own_fit"], indirect=True)
def test_the_assess_command_refuses_with_its_own_status_and_writes_nothing(
        one_half_hour, caplog):
    one_half_hour["cli"]("onboard", "ec")
    one_half_hour["cli"]("reduce")
    caplog.clear()
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        one_half_hour["cli"]("assess", "spectral-attenuations", "--name", "mine")
    assert stopped.value.code == fluxit_run.EXIT_NOT_ASSESSED
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    (error,) = errors
    assert error.exc_info is None, "a controlled failure carries no traceback"
    assert error.getMessage().startswith(
        "Spectral assessment not made: no accepted half-hour for CO2: the selection "
        "left out all 1 (low_H 1)")
    assert error.getMessage().endswith(f"Exit status {fluxit_run.EXIT_NOT_ASSESSED}.")
    store = Store.open(one_half_hour["store"])
    assert not store.assessment_file(1800, "mine", "spectral").exists()


@pytest.mark.parametrize("one_half_hour", ["default"], indirect=True)
def test_the_fit_refuses_and_the_default_does_not(one_half_hour):
    one_half_hour["cli"]("onboard", "ec")
    one_half_hour["cli"]("reduce")
    loaded = assess_api.load(one_half_hour["store"], 1800)
    with pytest.raises(NoAcceptedHalfHour, match="no accepted half-hour for CO2"):
        assess_api.spectral(loaded, None)
    fit = assess_api.spectral(loaded, assess_api.default_spectral_settings(1800),
                              stored_lags=True, on_its_own=False)
    assert "co2" in gases_without_half_hours(fit.assessment)

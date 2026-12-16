"""Onboarding's default spectral assessment is cospectral (fluxit-189).

The reduction stores every gas's w'gas' cospectrum at the default pipeline's
own time lag (fluxit-182), so the station's ``default`` spectral assessment
is fitted to the cospectra (``tf_source = csa``) as stored, turning none,
and records so: its settings name the source, its configuration the
time-lag setup it holds under, its notes that nothing was turned. A project
that names no source fits the cospectra; one that names ``psa`` still gets
power spectra.

Runs on the synthetic site of ``test_assess_api`` (noise: its H2O keeps no
cospectral sign, so the fits here are CO2's).
"""
from __future__ import annotations

import json
import logging

import pytest
from test_assess_api import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit import reduce as R
from fluxit import run as fluxit_run
from fluxit.steps.flux.timelag_io import pipeline_timelag_signature
from fluxit.store import Store, read_assessment_record

F12 = assess_api.F12
#: What the noise site can carry a cospectral fit with: CO2 alone, every
#: finite slot, a class of three.
CO2_ONLY = {F12 + "gases": "co2", F12 + "skip_qc": "true", F12 + "min_samples_per_class": "3"}


@pytest.fixture(scope="module")
def default(site):
    """The station's default spectral assessment as onboarding makes it,
    fitted to CO2 alone (the noise site's H2O keeps no cospectral sign)."""
    real = assess_api.default_spectral_settings
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(assess_api, "default_spectral_settings",
                   lambda seconds: {**real(seconds), **CO2_ONLY})
        R._default_assessments(Store.open(site["store"]), 1800, refit=True)
    path = Store.open(site["store"]).assessment_file(1800, "default", "spectral")
    return {"path": path, "doc": json.loads(path.read_text(encoding="utf-8"))}


def _default_cfg(store):
    cfg = assess_api.project_cfg(assess_api.default_spectral_settings(1800), store)
    cfg["_store_root"] = str(store)
    return cfg


def test_the_default_is_a_cospectral_fit_and_its_record_says_so(site, default):
    config = default["doc"]["config"]
    assert config["tf_source"] == "csa" and config["fitting_method"] == "h_hp"
    record = read_assessment_record(default["path"].parent)["kinds"]["spectral"]
    assert record["settings"][F12 + "tf_source"] == "csa"
    saved = assess_api.load_saved(site["store"], 1800, "default", assess_api.SPECTRAL)
    assert saved.made_by == "onboarding"
    assert saved.settings[F12 + "tf_source"] == "csa"
    assert saved.document["config"]["tf_source"] == "csa"


def test_the_default_turns_nothing_and_holds_under_the_default_time_lag_setup(site, default):
    doc = default["doc"]
    assert "relag" not in doc, "no half-hour is turned"
    assert assess_api.STORED_LAGS_NOTE in doc["notes"]
    store = site["store"]
    signature = json.loads(doc["config"]["pipeline_timelag"])
    assert signature["method"] == "optimized"
    assert doc["config"]["pipeline_timelag"] == pipeline_timelag_signature(_default_cfg(store))
    timelag = Store.open(store).assessment_file(1800, "default", "timelag")
    assert timelag.is_file() and signature["assessment"] is not None
    assert assess_api.default_spectral_unpaired(store, 1800) is None


def test_the_default_is_the_fit_at_the_stored_lags(site, default):
    """The same fit the API makes at the stored lags: the cospectra as the
    reduction stored them, through the same io."""
    loaded = assess_api.load(site["store"], 1800)
    fit = assess_api.spectral(loaded, {**assess_api.default_spectral_settings(1800), **CO2_ONLY},
                              stored_lags=True)
    assert fit.stored_lags and fit.assessment.relag is None
    copy = assess_api.save(loaded, "stored lags copy", assess_api.SPECTRAL, fit)
    assert copy.read_bytes() == default["path"].read_bytes()


def test_a_project_naming_no_source_fits_the_cospectra_and_one_naming_psa_power_spectra(
        site):
    assert fluxit_run._build_sa_config({}).tf_source == "csa"
    built = fluxit_run._build_sa_config({F12 + "tf_source": "psa"})
    assert built.tf_source == "psa" and built.pipeline_timelag is None
    loaded = assess_api.load(site["store"], 1800)
    psa = assess_api.spectral(loaded, {**site["settings"], F12 + "tf_source": "psa"})
    assert psa.assessment.config.tf_source == "psa"
    assert psa.assessment.config.fitting_method == "h"


def test_a_default_time_lag_assessment_refitted_under_it_refits_the_default(site, default):
    """The default spectral assessment holds under the default time-lag
    assessment's content; when that changes and the reduction does not, a
    reduce fits the spectral one again, at the new content."""
    store = Store.open(site["store"])
    timelag = store.assessment_file(1800, "default", "timelag")
    original = timelag.read_bytes()
    real = assess_api.default_spectral_settings
    try:
        timelag.write_bytes(original + b"\n")
        why = assess_api.default_spectral_unpaired(site["store"], 1800)
        assert why and "the time-lag assessment the lags come from" in why
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(assess_api, "default_spectral_settings",
                       lambda seconds: {**real(seconds), **CO2_ONLY})
            R._default_assessments(store, 1800, refit=False)
        assert assess_api.default_spectral_unpaired(site["store"], 1800) is None
        refitted = json.loads(default["path"].read_text(encoding="utf-8"))
        assert refitted["config"]["pipeline_timelag"] != default["doc"]["config"][
            "pipeline_timelag"]
    finally:
        timelag.write_bytes(original)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(assess_api, "default_spectral_settings",
                       lambda seconds: {**real(seconds), **CO2_ONLY})
            R._default_assessments(store, 1800, refit=False)
    restored = json.loads(default["path"].read_text(encoding="utf-8"))
    assert restored["config"] == default["doc"]["config"]


def _choose(site, extra: dict, *, dry: bool = False):
    """The spectral object a run of the site's pipeline (naming no source,
    fitted to CO2 as the default is, plus ``extra``) chooses, with what its
    fit was asked for and the log."""
    from types import SimpleNamespace

    from fluxit.steps.flux.spectral_assessment_io import _config_to_dict
    store = site["store"]
    settings = {k: v for k, v in site["settings"].items() if k != F12 + "tf_source"}
    cfg = assess_api.project_cfg({**settings, **CO2_ONLY, **extra}, store)
    cfg["_store_root"] = str(store)
    asked: list[str] = []
    lines: list[str] = []

    class Lines(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    def fit(c, _s):
        # Stands in for the fit: records the name it was asked for and
        # writes a file there, as a fit that had something to fit does --
        # a fit that writes nothing is a run that keeps nothing (fluxit-240).
        name = c[F12 + "assessment"]
        asked.append(name)
        path = Store.open(store).assessment_file(1800, name, "spectral")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    handler = Lines(logging.INFO)
    log = logging.getLogger("fluxit")
    log.addHandler(handler)
    try:
        entry = fluxit_run._pipeline_assessment(
            cfg, SimpleNamespace(store_dir=store), "spectral",
            lambda: _config_to_dict(fluxit_run._build_sa_config(cfg)),
            fit, ignore=fluxit_run._SPECTRAL_ASSESSMENT_DERIVED, dry=dry)
    finally:
        log.removeHandler(handler)
        for name in asked:  # the stand-in's files leave the shared store
            path = Store.open(store).assessment_file(1800, name, "spectral")
            path.unlink(missing_ok=True)
            if path.parent.is_dir() and not any(path.parent.iterdir()):
                path.parent.rmdir()
    return entry, asked, lines


def test_a_run_under_the_default_time_lag_setup_uses_the_default_as_it_is(site, default):
    entry, asked, lines = _choose(site, {})
    assert entry["name"] == "default" and entry["path"] == default["path"] and not asked
    assert "Using the station's default spectral assessment (30 min)." in lines


def test_a_run_under_another_time_lag_setup_is_refused_the_default_and_fits_its_own(
        site, default):
    before = default["path"].read_bytes()
    entry, asked, lines = _choose(site, {"raw.compensate_timelag": "covmax"})
    assert asked and entry["name"] == asked[0] and asked[0].startswith("run-")
    said = next(x for x in lines if x.startswith("The station's default spectral assessment"))
    assert "is a cospectral (csa) fit" in said
    assert "the method (optimized there, covmax here)" in said
    assert "so this run cannot use it" in said
    assert (f"The spectral step fits its own assessment: "
            f"{fluxit_run._RERUN_WORDS['timelag']}; keeping it as {asked[0]!r}...") in lines
    assert default["path"].read_bytes() == before
    # A dry choice (reuse_status) says nothing and fits nothing.
    entry, asked, lines = _choose(site, {"raw.compensate_timelag": "covmax"}, dry=True)
    assert entry is None and not asked
    assert not any(x.startswith(("The station's default", "The spectral step")) for x in lines)


def test_a_power_spectral_run_differs_from_the_default_by_its_source(site, default):
    _entry, asked, lines = _choose(site, {F12 + "tf_source": "psa",
                                          "raw.compensate_timelag": "covmax"})
    assert asked and not any(x.startswith("The station's default spectral") for x in lines)
    assert any(fluxit_run._RERUN_WORDS["settings"] in x for x in lines)


def test_a_power_spectral_default_is_not_refitted_for_the_time_lag(site, tmp_path):
    """A psa fit reads no lag: no time-lag change leaves it unpaired."""
    store = Store.open(site["store"])
    path = store.assessment_file(1800, "default", "spectral")
    kept = path.read_bytes()
    try:
        doc = json.loads(kept)
        doc["config"]["tf_source"] = "psa"
        doc["config"].pop("pipeline_timelag", None)
        path.write_text(json.dumps(doc), encoding="utf-8")
        assert assess_api.default_spectral_unpaired(site["store"], 1800) is None
    finally:
        path.write_bytes(kept)

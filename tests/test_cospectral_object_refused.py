"""A cospectral (csa) spectral assessment holds only under the time-lag
setup it was fitted under: a pipeline whose setup differs is refused, in
words; a power-spectral (psa) one goes with any setup (fluxit-170,
DESIGN.md D33)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_assess_api import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit import run as fluxit_run
from fluxit.steps.flux.timelag_io import cospectral_refusal, timelag_setup_differences

_SA = "flux_computation.correct_spectral_attenuations.in_situ."


def _sig(**parts) -> str:
    return json.dumps(parts, sort_keys=True)


@pytest.mark.parametrize(("fitted", "now", "words"), [
    (_sig(method="constant"), _sig(method="covmax"), "the method (constant there, covmax here)"),
    (_sig(method="constant", nominal={"raw.compensate_timelag.nominal.CO2": "300"}),
     _sig(method="constant", nominal={"raw.compensate_timelag.nominal.CO2": "450"}),
     "the nominal lags (CO2 = 300 there, CO2 = 450 here)"),
    (_sig(method="optimized", assessment="aaaa"), _sig(method="optimized", assessment="bbbb"),
     "the time-lag assessment the lags come from"),
    (_sig(method="covmax", inherit_from="H2O", inherit_refine_s=0.2), _sig(method="covmax"),
     "the inherited lags (from H2O within 0.2 s there, none here)"),
    (None, _sig(method="covmax"), "the fit records no time-lag setup"),
])
def test_the_difference_between_two_time_lag_setups_is_said_in_words(fitted, now, words):
    assert any(words in d for d in timelag_setup_differences(fitted, now))


def test_a_psa_fit_goes_with_any_time_lag_setup_and_a_csa_one_only_with_its_own():
    cfg = {"raw.compensate_timelag": "covmax"}
    assert cospectral_refusal({"tf_source": "psa"}, cfg, "It") is None
    with pytest.raises(ValueError, match="no tf_source"):
        cospectral_refusal({}, cfg, "It")  # a fit that names no source is not guessed at
    own = {"tf_source": "csa", "pipeline_timelag": _sig(method="covmax")}
    assert cospectral_refusal(own, cfg, "It") is None
    other = {"tf_source": "csa", "pipeline_timelag": _sig(method="constant")}
    why = cospectral_refusal(other, cfg, "The spectral assessment 'x'")
    assert why.startswith("The spectral assessment 'x' is a cospectral (csa) fit")
    assert "the method (constant there, covmax here)" in why
    assert "a power-spectral, psa, one goes with any" in why


def _constant_lag_settings(site, loaded) -> dict:
    """The site's settings under a constant lag 0.35 s past each gas's
    median stored lag, as ``test_spectral_relag_pipeline`` sets them."""
    settings = {**site["settings"], "raw.compensate_timelag": "constant",
                _SA + "gases": "co2"}
    for col in (c[len("timelag_applied_"):] for c in loaded.summary.columns
                if c.startswith("timelag_applied_")):
        stored = pd.to_numeric(loaded.summary["timelag_applied_" + col]).to_numpy(float)
        settings[f"raw.compensate_timelag.nominal.{col}"] = str(
            (float(np.nanmedian(stored)) + 0.35) * 1000.0)
    return settings


@pytest.fixture(scope="module")
def saved(site):
    """A csa and a psa spectral assessment saved under constant lags, once
    on the module's store (a saved assessment is never written over)."""
    loaded = assess_api.load(site["store"], 1800)
    settings = _constant_lag_settings(site, loaded)
    for name, source in (("csa constant", "csa"), ("psa constant", "psa")):
        fit = assess_api.spectral(loaded, {**settings, _SA + "tf_source": source})
        assess_api.save(loaded, name, assess_api.SPECTRAL, fit)
    return settings


def test_the_api_says_why_a_pipeline_cannot_use_a_csa_object(site, saved):
    store = site["store"]
    assert assess_api.refusal(store, 1800, "csa constant", saved) is None
    other = {**saved, "raw.compensate_timelag": "covmax"}
    why = assess_api.refusal(store, 1800, "csa constant", other)
    assert why.startswith("The spectral assessment 'csa constant' (30 min) is a cospectral (csa)")
    assert "the method (constant there, covmax here)" in why
    assert assess_api.refusal(store, 1800, "psa constant", other) is None
    with pytest.raises(FileNotFoundError):
        assess_api.refusal(store, 1800, "no such", other)


def test_a_run_naming_a_csa_object_fitted_under_other_lags_stops_in_words(site, saved):
    store = site["store"]
    syscfg = SimpleNamespace(store_dir=store)

    def cfg_of(settings):
        cfg = assess_api.project_cfg(settings, store)
        cfg[_SA + "assessment"] = "csa constant"
        return cfg

    path = fluxit_run._use_named_assessment(cfg_of(saved), syscfg, "spectral", "csa constant")
    assert path.is_file(), "the setup it was fitted under passes"
    before = path.read_bytes()
    with pytest.raises(ValueError, match=r"is a cospectral \(csa\) fit.*the method "
                                         r"\(constant there, covmax here\)"):
        fluxit_run._use_named_assessment(
            cfg_of({**saved, "raw.compensate_timelag": "covmax"}), syscfg, "spectral",
            "csa constant")
    assert path.read_bytes() == before, "a refusal changes nothing"
    psa = fluxit_run._use_named_assessment(
        cfg_of({**saved, "raw.compensate_timelag": "covmax"}), syscfg, "spectral",
        "psa constant")
    assert psa.is_file()

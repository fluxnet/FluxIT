"""`run` recomputes an assessment when its recorded settings differ from the run's.

An assessment is computed once from the reduction and read by every later
run. It used to be computed only when missing, so a changed knob -- a planar
fit's wind-speed bound, a time-lag window's percentiles, a Fratini et al. 2012
selection threshold -- never reached the fluxes of a store that already held
one. Each assessment records the settings it was computed with, and that
record decides.
"""
from __future__ import annotations

import json
from dataclasses import asdict

from fluxit.run import _SPECTRAL_ASSESSMENT_DERIVED, _assessment_rerun, _build_sa_config
from fluxit.steps.flux.planar_fit_assessment import PlanarFitResult
from fluxit.steps.flux.planar_fit_io import build_planar_fit_config, write_planar_fit
from fluxit.steps.flux.spectral_assessment_io import _config_to_dict, _json_default
from fluxit.steps.flux.timelag_assessment import (
    TIMELAG_ASSESSMENT_VERSION,
    TimelagAssessmentResult,
)
from fluxit.steps.flux.timelag_io import build_timelag_config, write_timelag


def test_missing_unreadable_and_a_file_of_its_own(tmp_path):
    path = tmp_path / "assessment.json"
    assert _assessment_rerun(path, {"a": 1}) == "missing"
    assert _assessment_rerun(path, None) == "missing"
    path.write_text("not json", encoding="utf-8")
    assert _assessment_rerun(path, {"a": 1}) == "settings"
    # a run that reads its assessment from a file of its own only needs one
    assert _assessment_rerun(path, None) is None


def test_the_spectral_assessment_follows_its_settings(tmp_path):
    f12 = "flux_computation.correct_spectral_attenuations.in_situ."
    cfg = {f12 + "tf_source": "csa", f12 + "min_ustar": "0.2",
           f12 + "month_class.7": "1", f12 + "fit_range.co2": "0.005,1.5"}
    recorded = _build_sa_config(cfg)
    recorded.sampling_frequency = 10.0   # filled in from the metadata
    recorded.fitting_method = "h_hp"     # derived from tf_source while assessing
    path = tmp_path / "spectral_assessment.json"
    path.write_text(json.dumps({"config": _config_to_dict(recorded)},
                               default=_json_default, allow_nan=False), encoding="utf-8")

    def settings(c):
        return _config_to_dict(_build_sa_config(c))

    assert _assessment_rerun(path, settings(cfg), _SPECTRAL_ASSESSMENT_DERIVED) is None
    assert _assessment_rerun(path, settings({**cfg, f12 + "min_ustar": "0.3"}),
                             _SPECTRAL_ASSESSMENT_DERIVED) == "settings"
    assert _assessment_rerun(path, settings({**cfg, "compatibility.mode": "eddypro"}),
                             _SPECTRAL_ASSESSMENT_DERIVED) == "settings"


def test_the_planar_fit_follows_its_settings(tmp_path):
    pf = "raw.correct_anemometer_tilt.planar_fit."
    cfg = {"raw.correct_anemometer_tilt": "planar_fit_no_bias",
           pf + "n_sectors": "4", pf + "exclude_sectors": "2,3", pf + "start": "2021-06-01"}
    path = tmp_path / "planar_fit_assessment.json"
    write_planar_fit(PlanarFitResult(config=build_planar_fit_config(cfg), sonic="A",
                                     periods=[], selection={}), path)
    assert _assessment_rerun(path, asdict(build_planar_fit_config(cfg))) is None
    # the method sets the intercept
    changed = {**cfg, "raw.correct_anemometer_tilt": "planar_fit"}
    assert _assessment_rerun(path, asdict(build_planar_fit_config(changed))) == "settings"


def test_the_planar_fit_follows_the_reduction_it_was_fitted_on(tmp_path):
    """The planes record the reduction they were fitted on (fluxit-118);
    another period or recipe refits them, and a file that recorded none
    (written before) is refitted once."""
    cfg = {"raw.correct_anemometer_tilt": "planar_fit"}
    settings = asdict(build_planar_fit_config(cfg))
    recorded = {"recipe": 30, "recipe_hash": "abc", "slot_seconds": 1800}
    path = tmp_path / "planar_fit_assessment.json"
    result = PlanarFitResult(config=build_planar_fit_config(cfg), sonic="A",
                             periods=[], selection={})
    write_planar_fit(result, path, reduction=recorded)
    assert json.loads(path.read_text(encoding="utf-8"))["reduction"] == recorded
    assert _assessment_rerun(path, settings, reduction=recorded) is None
    assert _assessment_rerun(path, settings,
                             reduction={**recorded, "slot_seconds": 3600}) == "reduction"
    assert _assessment_rerun(path, settings,
                             reduction={**recorded, "recipe": 31}) == "reduction"
    write_planar_fit(result, path)
    assert _assessment_rerun(path, settings, reduction=recorded) == "reduction"


def test_the_time_lag_windows_follow_their_settings(tmp_path):
    opt = "raw.compensate_timelag.optimized."
    cfg = {opt + "low_pct": "5", opt + "high_pct": "95", opt + "end": "2021-07-01"}
    path = tmp_path / "timelag_assessment.json"
    write_timelag(TimelagAssessmentResult(TIMELAG_ASSESSMENT_VERSION,
                                          build_timelag_config(cfg), 0, {}), path)
    assert _assessment_rerun(path, asdict(build_timelag_config(cfg))) is None
    changed = {**cfg, opt + "peaks_only": "false"}
    assert _assessment_rerun(path, asdict(build_timelag_config(changed))) == "settings"


def test_the_time_lag_windows_follow_the_reduction_they_read(tmp_path):
    """The time-lag statistics are over the project's averaging period
    (fluxit-116): the file records the reduction it read, and another
    period or recipe remakes it, as for the spectral assessment."""
    cfg = {"raw.compensate_timelag.optimized.low_pct": "5"}
    settings = asdict(build_timelag_config(cfg))
    recorded = {"recipe": 28, "recipe_hash": "abc", "slot_seconds": 1800}
    path = tmp_path / "timelag_assessment.json"
    write_timelag(TimelagAssessmentResult(TIMELAG_ASSESSMENT_VERSION,
                                          build_timelag_config(cfg), 0, {}), path,
                  reduction=recorded)
    assert _assessment_rerun(path, settings, reduction=recorded) is None
    assert _assessment_rerun(path, settings,
                             reduction={**recorded, "slot_seconds": 3600}) == "reduction"
    assert _assessment_rerun(path, settings,
                             reduction={**recorded, "recipe": 29}) == "reduction"


def test_the_spectral_assessment_follows_the_reduction_it_read(tmp_path):
    """An assessment records the store's reduction signature (recipe and slot
    length); a store whose signature moved -- a re-reduction under another
    recipe or slot length -- gets a new one (DESIGN.md, D2)."""
    path = tmp_path / "spectral_assessment.json"
    settings = _config_to_dict(_build_sa_config({}))
    recorded = {"recipe": 10, "recipe_hash": "abc", "slot_seconds": 1800}
    path.write_text(json.dumps({"config": settings, "reduction": recorded},
                               default=_json_default, allow_nan=False), encoding="utf-8")
    assert _assessment_rerun(path, settings, _SPECTRAL_ASSESSMENT_DERIVED,
                             reduction=recorded) is None
    reslotted = {**recorded, "slot_seconds": 3600}
    assert _assessment_rerun(path, settings, _SPECTRAL_ASSESSMENT_DERIVED,
                             reduction=reslotted) == "reduction"
    recipe = {**recorded, "recipe": 11}
    assert _assessment_rerun(path, settings, _SPECTRAL_ASSESSMENT_DERIVED,
                             reduction=recipe) == "reduction"
    # The reduction check comes before the settings one.
    assert _assessment_rerun(path, {**settings, "min_ustar": 0.9},
                             _SPECTRAL_ASSESSMENT_DERIVED, reduction=reslotted) == "reduction"
    # An assessment from before the signature existed is recomputed once ...
    path.write_text(json.dumps({"config": settings}, default=_json_default,
                               allow_nan=False), encoding="utf-8")
    assert _assessment_rerun(path, settings, _SPECTRAL_ASSESSMENT_DERIVED,
                             reduction=recorded) == "reduction"
    # ... while a store whose manifest has no signature yet checks settings only.
    assert _assessment_rerun(path, settings, _SPECTRAL_ASSESSMENT_DERIVED,
                             reduction=None) is None

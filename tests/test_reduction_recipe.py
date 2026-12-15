"""The reduction's configuration is the recipe, closed; the raw pipeline is
one sequence that both ``process`` and ``reduce`` consume.

Until 2026-10-07 the reduction copied the user's project configuration and
overrode a list of method keys: the methods were pinned, their parameters
were not, and every other key a driver read came from the project -- the
time-lag reference variable, the lag inheritance, the plausibility bounds of
every column, the despiking and interpolation parameters, the QC sub-tests'
knobs, each step's failure policy. Two users with different settings got
different reductions of the same store under identical fingerprints. And the
reduction called the drivers in its own hand-written list, so a step added
to ``_run_raw_pipeline`` (``correct_concentration_drift``) was never added
to the reduction, and nothing said so.

These tests pin the three properties that replace that (``fluxit.recipe``,
``fluxit.steps.raw.pipeline``):

* one sequence: every step of ``RAW_PIPELINE`` is run by the reduction or
  marked omitted with a reason, and ``_run_raw_pipeline`` dispatches exactly
  the sequence with its hooks;
* a closed recipe: every step has its method key pinned, every pinned key
  is one the configuration reference documents, a read of an unpinned key
  raises, and the recipe's content is in the fingerprint;
* isolation: two projects differing in every raw setting the drivers read
  give one and the same reduction, and nothing the reduction reads comes
  from the project except the allow-listed keys.

Evidence: docs/evidence/2026-10-07-reduction-recipe-isolation.md.
"""

from __future__ import annotations

import configparser
import fnmatch
import pathlib
import pickle
import re
import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import recipe as recipe_mod
from fluxit import run as fluxit_run
from fluxit.config import normalize_cfg
from fluxit.recipe import (
    REDUCTION_ALLOW,
    REDUCTION_RECIPE,
    RecipeKeyError,
    ReductionCfg,
    build_reduction_cfg,
    project_signature,
    recipe_signature,
)
from fluxit.reduce import reduction_signature
from fluxit.steps.raw import pipeline as pipeline_mod
from fluxit.steps.raw.pipeline import (
    RAW_PIPELINE,
    REDUCTION_STOP,
    RawStep,
    reduction_steps,
)
from fluxit.store import Store

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _project(**flat):
    return normalize_cfg(dict(flat), str(ROOT / "nonexistent-project.ini"))


# ---------------------------------------------------------------------------
# One sequence

def test_every_step_is_run_by_the_reduction_or_says_why():
    run = reduction_steps()
    stop_seen = False
    for step in RAW_PIPELINE:
        if step.omitted is None:
            assert step in run, f"{step.name} is not omitted and the reduction does not run it"
        else:
            assert step.omitted.strip(), f"{step.name} is omitted without a reason"
            assert step not in run
        if (step.label or step.name) == REDUCTION_STOP:
            stop_seen = True
        elif stop_seen:
            assert step.omitted is not None, (
                f"{step.name} comes after the reduction's stop point and is not marked omitted")
    assert stop_seen
    # The reduction's order is the sequence's.
    assert [s.name for s in run] == [s.name for s in RAW_PIPELINE if s in run]


def test_the_reduction_runs_these_steps_in_this_order():
    """The recipe's order, pinned: changing it is a recipe change. The sonic
    temperature's derivation is first (2026-10-19, D14), then the cell part
    of the plausibility screen (fluxit-098: ahead of the two steps that read
    the cell), then the drift correction (its mean shift, before the rest of
    the screen); everything after it is what the reduction ran before
    2026-10-07."""
    assert [(s.name, dict(s.kwargs)) for s in reduction_steps()] == [
        ("derive_sonic_temperature", {}),
        ("filter_physical_thresholds", {"part": "cell"}),
        ("correct_concentration_drift", {}),
        ("convert_gas_mf_to_mr", {}),
        ("filter_diagnostic_flags", {}),
        ("adjust_anemometer_coordinates", {}),
        ("filter_physical_thresholds", {"part": "rest"}),
        ("despike_raw_data", {}),
        ("run_qc_tests", {"phase": "pre_interp"}),
        ("interpolate_gaps", {}),
        ("correct_anemometer_tilt", {}),
        ("detrend_raw_data", {}),
        ("compensate_timelag", {}),
        ("run_qc_tests", {"phase": "post_timelag"}),
    ]


def test_the_omissions_and_the_one_override_are_the_decided_ones():
    omitted = {s.name: s.omitted for s in RAW_PIPELINE if s.omitted is not None}
    assert set(omitted) == {"meas_statistics", "filter_wind_direction",
                            "check_max_missing", "random_uncertainty", "statistics"}
    # The drift correction runs in both phases, not with the same method:
    # the reduction's is the mean shift (decided 2026-10-07).
    overrides = {s.name: s.reduction_method for s in RAW_PIPELINE
                 if s.reduction_method is not None}
    assert overrides == {"correct_concentration_drift": "offset"}


def test_run_raw_pipeline_dispatches_the_sequence_with_its_hooks(monkeypatch):
    calls: list[tuple] = []

    def driver(name):
        def _d(cfg, md, d, res, **kw):
            calls.append(("step", name, dict(kw)))
            return cfg, md, d, res
        return _d

    def gate(cfg, md, d, res):
        calls.append(("step", "gate", {}))
        if cfg.get("_empty_at_gate"):
            d.drop(d.index, inplace=True)
        return cfg, md, d, res

    def terminal(cfg, md, d, res):
        calls.append(("step", "terminal", {}))
        return cfg, md, res

    seq = (
        RawStep("a", driver("a")),
        RawStep("b", driver("b"), kwargs={"phase": "x"}, label="b_x"),
        RawStep("gate", gate, hooks=False, gate=True, omitted="test"),
        RawStep("c", driver("c"), hooks=False),
        RawStep("stats", terminal, terminal=True, omitted="test"),
    )
    monkeypatch.setattr(pipeline_mod, "RAW_PIPELINE", seq)
    monkeypatch.setattr(fluxit_run, "dump_intermediate",
                        lambda label, cfg, md, d: calls.append(("dump", label)))
    monkeypatch.setattr(fluxit_run, "run_python_plugins",
                        lambda label, cfg, md, d, res: (calls.append(("py", label)), (cfg, md, d, res))[1])
    monkeypatch.setattr(fluxit_run, "run_r_plugins",
                        lambda label, cfg, md, d, res: (calls.append(("r", label)), (cfg, md, d, res))[1])
    monkeypatch.setattr(fluxit_run, "run_python_plugins_simple",
                        lambda label, cfg, md, res: (calls.append(("py_simple", label)), (cfg, md, res))[1])

    d = pd.DataFrame({"U@A": [1.0, 2.0]})
    fluxit_run._run_raw_pipeline({}, {}, d, {})
    assert calls == [
        ("step", "a", {}), ("dump", "after_a"), ("py", "after_a"), ("r", "after_a"),
        ("step", "b", {"phase": "x"}), ("dump", "after_b_x"), ("py", "after_b_x"), ("r", "after_b_x"),
        ("step", "gate", {}),
        ("step", "c", {}),
        ("step", "terminal", {}), ("py_simple", "after_stats"),
    ]

    calls.clear()
    d = pd.DataFrame({"U@A": [1.0, 2.0]})
    fluxit_run._run_raw_pipeline({"_empty_at_gate": True}, {}, d, {})
    assert [c for c in calls if c[0] == "step"] == [
        ("step", "a", {}), ("step", "b", {"phase": "x"}), ("step", "gate", {})]
    assert d.empty


# ---------------------------------------------------------------------------
# A closed recipe

def test_every_step_has_its_method_key_in_the_recipe():
    for step in RAW_PIPELINE:
        if not step.switch:
            # Always runs: no key to pin, and none may be pinned.
            assert step.method_key not in REDUCTION_RECIPE, step.name
            continue
        assert step.method_key in REDUCTION_RECIPE, (
            f"{step.name}: {step.method_key} is not pinned in REDUCTION_RECIPE")


def _documented_keys() -> set[str]:
    """Every configuration key the reference documents: the typed ones in
    config_types.ini and the ones CONFIG.md names, as patterns where the
    reference writes ``<VAR>`` or ``<test>``."""
    keys: set[str] = set()
    cp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    cp.optionxform = str
    cp.read(ROOT / "src" / "fluxit" / "config_types.ini", encoding="utf-8")
    for sec in cp.sections():
        for k in cp[sec]:
            keys.add(f"{sec}.{k}")
    section = None
    last_full = None
    for line in (ROOT / "docs" / "CONFIG.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## \[([a-z_.]+)\]", line)
        if m:
            section = m.group(1)
            continue
        for tok in re.findall(r"`([A-Za-z0-9_.<>@*-]+)`", line):
            if re.match(r"^[a-z_]+\.", tok):
                keys.add(tok)
                last_full = tok
            elif tok.startswith(".") and last_full:
                # "`raw.x.min.<VAR>` / `.max.<VAR>`": the tail replaces as
                # many components of the previous key as it has.
                keys.add(last_full.rsplit(".", tok.count("."))[0] + tok)
            elif section and line.lstrip().startswith("- `"):
                keys.add(f"{section}.{tok}")
    return {re.sub(r"<[^>]+>", "*", k) for k in keys}


def test_every_recipe_key_is_a_documented_configuration_key():
    patterns = _documented_keys()
    wild = [p for p in patterns if "*" in p]
    unknown = [k for k in REDUCTION_RECIPE
               if k not in patterns and not any(fnmatch.fnmatchcase(k, p) for p in wild)]
    assert not unknown, f"pinned but documented nowhere (misspelled, or undocumented): {unknown}"


def test_the_recipe_is_hashed_into_the_signatures(monkeypatch):
    before = recipe_signature()
    assert reduction_signature({})["recipe_hash"] == before
    changed = dict(REDUCTION_RECIPE)
    changed["raw.despike_raw_data.vickers97.lim_default"] = 5.5
    monkeypatch.setattr(recipe_mod, "REDUCTION_RECIPE", changed)
    assert recipe_signature() != before
    assert reduction_signature({})["recipe_hash"] == recipe_signature()


# ---------------------------------------------------------------------------
# The view

def test_an_unpinned_raw_key_raises_on_every_access_path():
    v = build_reduction_cfg(_project())
    with pytest.raises(RecipeKeyError):
        v.get("raw.despike_raw_data.mauder13.zlim")
    with pytest.raises(RecipeKeyError):
        v["raw.compensate_timelag.covmax.window"]
    with pytest.raises(RecipeKeyError):
        _ = v.raw.despike_raw_data.mauder13
    with pytest.raises(RecipeKeyError):
        _ = v.raw.compensate_timelag.covmax
    with pytest.raises(RecipeKeyError):
        v.get("flux_computation.correct_spectral_attenuations")
    with pytest.raises(RecipeKeyError):
        v.get("plugins.python.after_despike_raw_data")


def test_pinned_keys_read_as_pinned_including_none():
    v = build_reduction_cfg(_project())
    assert v.get("raw.despike_raw_data") == "vickers97"
    assert str(v.raw.despike_raw_data) == "vickers97"
    assert v.get("raw.despike_raw_data.vickers97.lim_default") == 5.0
    assert v.raw.despike_raw_data.vickers97.lim_default == 5.0
    assert v.raw.despike_raw_data.vickers97.step == 100
    assert v.raw.despike_raw_data.vickers97.detect_only is False
    assert v.get("raw.despike_raw_data.vickers97.detect_only") is False
    assert v.raw.despike_raw_data.vickers97.avrg_len_minutes is None
    assert v.get("raw.despike_raw_data.vickers97.lim.H2O_MIXING_RATIO") is None
    assert v.raw.interpolate_gaps.spline is None
    assert v.raw.interpolate_gaps.max_gap == 0
    assert v.get("raw.run_qc_tests.tests") is None
    assert v.get("raw.run_qc_tests.tests", "all") == "all"
    assert v["raw.run_qc_tests.scale_estimator"] == "qn"
    assert v.raw.adjust_anemometer_coordinates == "true"
    assert str(v.raw.correct_anemometer_tilt) == "double"
    assert v.raw.correct_anemometer_tilt.failure_policy == "fail"


def test_a_family_pins_every_variable_and_a_specific_pin_wins():
    v = build_reduction_cfg(_project())
    assert v.get("raw.filter_physical_thresholds.min.U") == -50.0
    assert v.get("raw.filter_physical_thresholds.max.T_SONIC@A") is None
    assert v.get("raw.filter_physical_thresholds.min.T_CELL@B") is None
    assert v.get("raw.filter_physical_thresholds.max.WS") is None
    assert v.get("raw.compensate_timelag.nominal.CO2_MIXING_RATIO@B") is None
    assert v.get("raw.compensate_timelag.nominal.CO2_MIXING_RATIO@B", 5) == 5
    assert v["raw.filter_physical_thresholds.max.PRESS_CELL"] is None
    assert v.raw.filter_physical_thresholds.min.H2O_MIXING_RATIO is None


def test_the_recipe_despikes_and_bounds_from_the_drivers_defaults():
    """fluxit-196: the despiker's parameters and the sonic's bounds are the
    drivers' own defaults, taken from them, not copies that can drift."""
    from fluxit.steps.raw.despike_raw_data import VICKERS97_DEFAULTS
    from fluxit.steps.raw.filter_physical_thresholds import DEFAULT_THRESHOLDS

    assert REDUCTION_RECIPE["raw.despike_raw_data"] == "vickers97"
    for key, value in VICKERS97_DEFAULTS.items():
        assert REDUCTION_RECIPE[f"raw.despike_raw_data.vickers97.{key}"] == value
    for base in ("U", "V", "W", "T_SONIC"):
        lo, hi = DEFAULT_THRESHOLDS[base]
        assert REDUCTION_RECIPE[f"raw.filter_physical_thresholds.min.{base}"] == lo
        assert REDUCTION_RECIPE[f"raw.filter_physical_thresholds.max.{base}"] == hi
    assert DEFAULT_THRESHOLDS["W"] == (-10.0, 10.0)      # not the old +-5


def test_the_reduction_screens_and_despikes_as_a_default_run():
    """One half-hour through the bounds and the despiker under the
    reduction's view and under a project that sets nothing: the same
    samples survive, with the same counts. The frame holds what the old
    recipe treated differently: a W of 7 m/s and a T_SONIC of 330 K (inside
    the default bounds, outside the old recipe's), and spikes."""
    from fluxit.aggregates import SonicResults
    from fluxit.steps.raw.despike_raw_data import despike_raw_data_driver
    from fluxit.steps.raw.filter_physical_thresholds import (
        _filter_physical_thresholds_default,
    )

    n = 18000                                        # 30 minutes at 10 Hz
    rng = np.random.default_rng(196)
    frame = pd.DataFrame({
        "U@A": rng.normal(2.0, 0.4, n),
        "V@A": rng.normal(0.0, 0.3, n),
        "W@A": rng.normal(0.0, 0.2, n),
        "T_SONIC@A": rng.normal(293.0, 0.3, n),
        "CO2_MIXING_RATIO@B": rng.normal(410e-6, 2e-6, n),
        "H2O_MIXING_RATIO@B": rng.normal(12e-3, 2e-4, n),
    })
    frame.loc[4000, "W@A"] = 7.0                     # inside the default bounds
    frame.loc[4500, "W@A"] = 12.0                    # outside every bound
    frame.loc[6000, "T_SONIC@A"] = 330.0             # inside the default bounds
    frame.loc[[8000, 12000], "CO2_MIXING_RATIO@B"] = 480e-6
    frame.loc[9000:9001, "H2O_MIXING_RATIO@B"] = 20e-3
    md = {"Site": {"sampling_frequency": 10.0}}

    def screen(cfg):
        d, res = frame.copy(), SonicResults(anemometer_id="A")
        _, _, d, res = _filter_physical_thresholds_default(cfg, md, d, res)
        _, _, d, res = despike_raw_data_driver(cfg, md, d, res)
        return d, dict(res.raw)

    project = _project(**{"time.slot_minutes": "30"})
    d_red, raw_red = screen(build_reduction_cfg(project))
    d_run, raw_run = screen(project)

    pd.testing.assert_frame_equal(d_red, d_run)
    assert raw_red == raw_run
    assert np.isnan(d_run.loc[4500, "W@A"])
    assert np.isnan(d_run.loc[[8000, 12000], "CO2_MIXING_RATIO@B"]).all()
    assert raw_run["W@A_spikes"] >= 1 and raw_run["CO2_MIXING_RATIO@B_spikes"] >= 2


def test_the_project_does_not_cross():
    project = _project(**{
        "raw.despike_raw_data": "mauder13",
        "raw.despike_raw_data.mauder13.zlim": "2",
        "raw.despike_raw_data.vickers97.step": "50",
        "raw.despike_raw_data.vickers97.lim.W": "3",
        "raw.compensate_timelag.reference_variable": "T_SONIC",
        "raw.compensate_timelag.inherit_from": "CO2",
        "raw.filter_physical_thresholds.max.W": "1",
        "raw.filter_physical_thresholds.max.WS": "30",
        "raw.filter_physical_thresholds.min.WS": "0",
        "raw.run_qc_tests.lsr.max_lag": "3",
        "raw.run_qc_tests.scale_estimator": "qn_dec8",
        "raw.interpolate_gaps.max_gap": "9",
        "raw.correct_anemometer_tilt": "none",
        "raw.max_missing_percent": "10",
        "output.primary_h2o_gas_analyzer": "B",
        "flux_computation.correct_spectral_attenuations": "in_situ",
        "plugins.python.after_despike_raw_data.callable": "x.y",
        "units.enabled": "false",
        "units.definitions_file": "u.txt",
        "io.store_dir": "store",
        "metadata.base_file": "m.ini",
        "runtime.num_workers": "3",
        "time.slot_minutes": "15",
        "onboarding.spectral.n_bins": "50",
        "biomet.enabled": "true",
        "biomet.use_for_td.RH": "false",
        "raw.sample_hz": "10",
        "compatibility.mode": "eddypro",
    })
    project["__ini_path__"] = "p.ini"
    project["_slot_seconds"] = 900
    project["_run_ctx"] = object()
    v = build_reduction_cfg(project)

    # The recipe's values, not the project's.
    assert v.get("raw.despike_raw_data") == "vickers97"
    assert v.get("raw.despike_raw_data.vickers97.step") == 100
    assert v.get("raw.despike_raw_data.vickers97.lim.W") is None
    assert v.get("raw.compensate_timelag.reference_variable") is None
    assert v.get("raw.compensate_timelag.inherit_from") is None
    assert v.get("raw.filter_physical_thresholds.max.W") == 10.0
    assert v.get("raw.filter_physical_thresholds.max.WS") is None
    assert v.get("raw.filter_physical_thresholds.min.WS") is None
    assert v.get("raw.run_qc_tests.lsr.max_lag") == 25
    assert v.get("raw.run_qc_tests.scale_estimator") == "qn"
    assert v.get("raw.interpolate_gaps.max_gap") == 0
    assert v.get("raw.correct_anemometer_tilt") == "double"
    assert v.get("raw.max_missing_percent") is None
    assert v.get("output.primary_h2o_gas_analyzer") is None
    # Denied: not in the flat dict, and a read raises.
    for key in ("raw.despike_raw_data.mauder13.zlim",
                "flux_computation.correct_spectral_attenuations",
                "plugins.python.after_despike_raw_data.callable", "units.enabled",
                "onboarding.spectral.n_bins"):     # the recipe's since fluxit-111
        assert key not in v.flat
        with pytest.raises(RecipeKeyError):
            v.get(key)
    assert "_run_ctx" not in v.flat
    assert v.get("_run_ctx") is None
    # Allowed: the project's values.
    assert v.get("units.definitions_file") == "u.txt"
    assert v.get("io.store_dir") == "store"
    assert v.get("metadata.base_file") == "m.ini"
    assert v.get("runtime.num_workers") == 3
    assert v.get("time.slot_minutes") == 15
    assert v.get("biomet.enabled") is None      # the recipe's: wherever the store holds biomet
    # The biomet use is the recipe's fixed rule (fluxit-120): the project's
    # use_for_td does not cross.
    assert "biomet.use_for_td.RH" not in v.flat
    assert v.get("biomet.use_for_td.RH") is None and v.get("biomet.use_for_td") == "true"
    assert v.get("raw.sample_hz") == 10
    assert "compatibility.mode" not in v.flat      # a processing choice (fluxit-120)
    assert v.get("__ini_path__") == "p.ini"
    assert v.get("_slot_seconds") == 900
    # And nothing of the project is in the view's flat dict but the allowed.
    for key in v.flat:
        assert (key in REDUCTION_RECIPE or key in recipe_mod.REDUCTION_INTERNAL
                or recipe_mod.allowed_from_project(key)), key


def test_an_allowed_key_absent_reads_as_default_and_the_allow_list_is_short():
    v = build_reduction_cfg(_project())
    assert v.get("biomet.enabled") is None
    assert v.get("io.store_dir", "d") == "d"
    assert v.raw.sample_hz is None
    # The compatibility mode is a processing choice the reduction never reads
    # (fluxit-120: it stores both degraded-covariance variants).
    with pytest.raises(RecipeKeyError):
        v.get("compatibility.mode")
    with pytest.raises(RecipeKeyError):
        v.get("flux_computation.correct_spectral_attenuations.in_situ.degraded_cov")
    assert v.get("_anything_internal") is None
    # The allow-list is what the evidence report says it is.
    assert REDUCTION_ALLOW == (
        "io.", "metadata.", "runtime.", "time.slot_minutes",
        "biomet.", "units.definitions_file", "raw.sample_hz",
        "onboarding.air_temperature_tolerance",
        "flux_computation.air_temperature_sonic_fallback",
        "onboarding.noise_fit")


def test_the_noise_fit_form_crosses_and_is_in_the_fingerprint_off_its_default():
    """fluxit-264: the white-noise fit is a straight line unless the project
    asks for tau^(2/3); only the request changes the fingerprint, and a word
    that is no form stops before any slot is reduced."""
    from fluxit.reduce import _build_spectral_settings
    assert _build_spectral_settings(build_reduction_cfg(_project())).noise_fit == "linear"
    two = _project(**{"onboarding.noise_fit": "two_thirds"})
    assert _build_spectral_settings(build_reduction_cfg(two)).noise_fit == "two_thirds"
    assert project_signature(_project(**{"onboarding.noise_fit": "linear"})) == ""
    assert project_signature(two) == "noise_fit=two_thirds"
    with pytest.raises(ValueError, match="noise fit"):
        project_signature(_project(**{"onboarding.noise_fit": "cubic"}))


def test_the_drift_ta_check_settings_are_in_the_fingerprint_when_drift_is_on(tmp_path):
    """The drift step's ambient TA check reads the tolerance and the switch
    (task 081): with drift on they enter the fingerprint, with it off the
    fingerprint stays as it was."""
    on = {"raw.correct_concentration_drift": "fratini14"}
    base = project_signature(on)
    assert "ta_tolerance=5.0;ta_sonic_fallback=True" in base
    assert project_signature({**on, "onboarding.air_temperature_tolerance": "8"}) != base
    assert project_signature(
        {**on, "flux_computation.air_temperature_sonic_fallback": "false"}) != base
    assert project_signature({"onboarding.air_temperature_tolerance": "8"}) == ""


def test_a_drift_store_re_reduces_once_for_the_state_unit_fix(tmp_path):
    """Task 085: the drift step reads its ambient state in the frame's unit,
    so a store reduced with drift on carries a token for it; drift off, the
    fingerprint stays empty and nothing re-reduces."""
    on = {"raw.correct_concentration_drift": "offset"}
    assert "drift_state_units=frame" in project_signature(on).split("|")
    assert project_signature({}) == ""


def test_the_view_copies_and_pickles_closed():
    v = build_reduction_cfg(_project())
    for other in (v.copy(), pickle.loads(pickle.dumps(v)), v.copy_with(_x=1)):
        assert isinstance(other, ReductionCfg)
        assert other.get("raw.despike_raw_data") == "vickers97"
        with pytest.raises(RecipeKeyError):
            other.get("raw.not_pinned")
    dup = v.copy()
    dup["_set_on_the_copy"] = 1
    assert v.get("_set_on_the_copy") is None
    assert build_reduction_cfg(v) is v


def test_project_signature_names_only_what_is_off_its_default():
    assert project_signature(_project()) == ""
    assert project_signature(_project(**{"raw.sample_hz": "10"})) == "sample_hz=10.0"   # typed float
    # The compatibility mode no longer reaches the reduction (fluxit-120): an
    # eddypro project's store is reduced as a native one's.
    assert project_signature(_project(**{"compatibility.mode": "eddypro"})) == ""
    assert project_signature(_project(**{
        "flux_computation.correct_spectral_attenuations.in_situ.degraded_cov": "eddypro",
    })) == ""


# ---------------------------------------------------------------------------
# Isolation, end to end

_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
canopy_height = 1.0
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = LI-7200
path_type = closed

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B
expected_cols = 6

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[vid.CO2_MIXING_RATIO@B]
source_units = mol/mol

[vid.H2O_MIXING_RATIO@B]
source_units = mol/mol

[metadata.defaults]
profile_id = v1
"""

#: Every raw setting the reduction's drivers read, set to something other
#: than the recipe, plus a few outside [raw] -- the project the recipe must
#: ignore.
_OTHER_PROJECT = {
    "raw.despike_raw_data": "none",
    "raw.despike_raw_data.mauder13.zlim": "1.5",
    "raw.despike_raw_data.mauder13.max_pass": "1",
    "raw.despike_raw_data.zth": "1",
    "raw.despike_raw_data.vickers97.lim_default": "1.5",
    "raw.despike_raw_data.vickers97.lim.W": "1",
    "raw.despike_raw_data.vickers97.step": "7",
    "raw.despike_raw_data.vickers97.max_pass": "1",
    "raw.despike_raw_data.vickers97.avrg_len_minutes": "3",
    "raw.compensate_timelag": "none",
    "raw.compensate_timelag.reference_variable": "T_SONIC",
    "raw.compensate_timelag.inherit_from": "CO2",
    "raw.filter_physical_thresholds.max.W": "0.1",
    "raw.filter_physical_thresholds.min.W": "-0.1",
    "raw.filter_physical_thresholds.min.WS": "0",
    "raw.filter_physical_thresholds.max.WS": "0.5",
    "raw.filter_physical_thresholds.max.CO2_MIXING_RATIO": "0.0001",
    "raw.run_qc_tests": "none",
    "raw.run_qc_tests.lsr.max_lag": "2",
    "raw.run_qc_tests.scale_estimator": "qn_dec8",
    "raw.run_qc_tests.ipt.detrend": "true",
    "raw.interpolate_gaps": "none",
    "raw.interpolate_gaps.max_gap": "1",
    "raw.correct_anemometer_tilt": "none",
    "raw.detrend_raw_data": "linear",
    "raw.adjust_anemometer_coordinates": "false",
    "raw.filter_physical_thresholds": "none",
    "raw.max_missing_percent": "0",
    "raw.filter_wind_direction": "default",
    "raw.filter_wind_direction.ranges": "0-360",
    "output.primary_h2o_gas_analyzer": "B",
    "units.enabled": "false",
}


STAMPS = ("20250101_0000", "20250101_0030", "20250101_0100", "20250101_0130")


def _slot_csv(path, seed=0, n_rows=600, co2_ppm=400.0):
    rng = np.random.default_rng(seed)
    cols = [
        2.0 + 0.4 * rng.standard_normal(n_rows),
        0.1 * rng.standard_normal(n_rows),
        0.2 * rng.standard_normal(n_rows),
        290.0 + 0.3 * rng.standard_normal(n_rows),
        co2_ppm * 1e-6 + 5e-6 * rng.standard_normal(n_rows),
        10e-3 + 0.5e-3 * rng.standard_normal(n_rows),
    ]
    # A few spikes, so despiking and the bounds have something to do.
    cols[0][::97] += 20.0
    cols[4][::89] += 300e-6
    path.write_text("\n".join(
        ",".join(f"{c[i]:.6g}" for c in cols) for i in range(n_rows)
    ) + "\n", encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    for i, stamp in enumerate(STAMPS):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1)

    def project(name: str, extra: dict | None = None) -> pathlib.Path:
        out = tmp_path / f"out_{name}"
        out.mkdir(exist_ok=True)
        ini = tmp_path / f"project_{name}.ini"
        raw_lines = "".join(f"{k.split('.', 1)[1]} = {v}\n" for k, v in (extra or {}).items()
                            if k.startswith("raw."))
        other = {k: v for k, v in (extra or {}).items() if not k.startswith("raw.")}
        ini.write_text(
            "[project]\nid = ISO\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
            f"store_dir = {tmp_path / ('store_' + name)}\n\n"
            "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n"
            f"[units]\nenabled = {other.get('units.enabled', 'true')}\n\n"
            f"[output]\ndynamic_filename_pattern = fluxit__${{id}}__output.csv\n"
            + (f"primary_h2o_gas_analyzer = {other['output.primary_h2o_gas_analyzer']}\n"
               if "output.primary_h2o_gas_analyzer" in other else "")
            + f"\n[raw]\n{raw_lines}",
            encoding="utf-8")
        return ini

    def cli(ini: pathlib.Path, *argv):
        monkeypatch.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    return {"tmp": tmp_path, "raw": raw, "project": project, "cli": cli}


def _products(store_dir) -> dict[str, pd.DataFrame]:
    store = Store(store_dir)
    reduction_dir = store.reduction_dir_for(1800)
    out = {"summary": pd.read_parquet(reduction_dir / "summary.parquet")
           .sort_values("timestamp").reset_index(drop=True)}
    for sub in ("spectra", "correlations"):
        for p in sorted((reduction_dir / sub).glob("*.parquet")):
            out[f"{sub}/{p.name}"] = pd.read_parquet(p).sort_values("timestamp").reset_index(drop=True)
    return out


def _assert_same_products(a: dict, b: dict) -> None:
    assert set(a) == set(b), (set(a) ^ set(b))
    for name, x in a.items():
        y = b[name]
        assert list(x.columns) == list(y.columns), name
        for col in x.columns:
            xs, ys = x[col], y[col]
            if xs.dtype == object:
                for i, (p, q) in enumerate(zip(xs, ys)):
                    if isinstance(p, np.ndarray):
                        assert np.array_equal(p, q, equal_nan=True), (name, col, i)
                    else:
                        assert p == q or (pd.isna(p) and pd.isna(q)), (name, col, i)
            else:
                pd.testing.assert_series_equal(xs, ys, check_names=False, obj=f"{name}:{col}")


def _log(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records)


def test_two_projects_differing_in_every_raw_setting_give_one_reduction(site, caplog):
    """The property itself: the same files reduced under the recipe's
    defaults and under a project that sets every raw key the drivers read
    (and switches most steps off) give bit-identical products -- and the
    reduction read nothing it could not account for."""
    base = site["project"]("base")
    other = site["project"]("other", _OTHER_PROJECT)
    with caplog.at_level("INFO"):
        site["cli"](base, "onboard", "ec")
        site["cli"](base, "reduce")
        site["cli"](other, "onboard", "ec")
        site["cli"](other, "reduce")
    assert "Failed to reduce" not in _log(caplog), _log(caplog)
    assert "RecipeKeyError" not in _log(caplog)

    a = _products(site["tmp"] / "store_base")
    b = _products(site["tmp"] / "store_other")
    assert len(a["summary"]) == 4
    _assert_same_products(a, b)
    # Not a trivial reduction: the recipe's steps left their marks.
    assert (a["summary"]["timelag_actual_CO2_MIXING_RATIO@B"].notna()).any() \
        if "timelag_actual_CO2_MIXING_RATIO@B" in a["summary"].columns else True


def test_the_fingerprints_ignore_the_project(site, caplog):
    """A store reduced under one project is up to date under the other."""
    base = site["project"]("base")
    site["cli"](base, "onboard", "ec")
    site["cli"](base, "reduce")
    store_dir = site["tmp"] / "store_base"

    other = site["project"]("other", _OTHER_PROJECT)
    # The same store, the other project.
    text = other.read_text(encoding="utf-8").replace(
        f"store_dir = {site['tmp'] / 'store_other'}", f"store_dir = {store_dir}")
    other.write_text(text, encoding="utf-8")
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"](other, "reduce")
    assert "nothing to do" in _log(caplog), _log(caplog)


def test_a_changed_pin_re_reduces_everything_without_a_version_bump(site, caplog, monkeypatch):
    base = site["project"]("base")
    site["cli"](base, "onboard", "ec")
    site["cli"](base, "reduce")

    changed = dict(REDUCTION_RECIPE)
    changed["raw.despike_raw_data.vickers97.lim_default"] = 5.5
    monkeypatch.setattr(recipe_mod, "REDUCTION_RECIPE", changed)
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"](base, "reduce")
    assert "Reducing 4 slots" in _log(caplog), _log(caplog)
    record = Store(site["tmp"] / "store_base").manifest.reduction_for(1800)
    assert record.signature["recipe_hash"] == recipe_signature()


# ---------------------------------------------------------------------------
# The drift correction: the mean shift in the reduction (decided 2026-10-07)

def _biased_site(site, ppm: float) -> None:
    """The analyser reads ``ppm`` of CO2 all record long; the truth is 400."""
    for i, stamp in enumerate(STAMPS):
        _slot_csv(site["raw"] / f"{stamp}_test.csv", seed=i + 1, co2_ppm=ppm)


def _anchors(tmp_path, measured: float, reference: float = 400.0) -> pathlib.Path:
    """Two calibration checks around the record, the same bias at both."""
    p = tmp_path / "calibration_checks.csv"
    p.write_text("timestamp,gas,measured,reference,units,cleaning\n"
                 f"2024-12-31 12:00,CO2,{measured},{reference},umol/mol,0\n"
                 f"2025-01-02 12:00,CO2,{measured},{reference},umol/mol,0\n",
                 encoding="utf-8")
    return p


def _declare_anchors(site, anchors) -> None:
    """The analyser's anchors in the station metadata ([calibration.B]
    drift_anchors, fluxit-121), which every project of the site reads."""
    md = site["tmp"] / "metadata.ini"
    text = md.read_text(encoding="utf-8")
    if "[calibration.B]" not in text:
        md.write_text(text + f"\n[calibration.B]\ndrift_anchors = {anchors}\n",
                      encoding="utf-8")


def _drift_project(site, name, anchors, method="fratini14", extra=None):
    _declare_anchors(site, anchors)
    return site["project"](name, {"raw.correct_concentration_drift": method,
                                  **(extra or {})})


def test_the_reduction_applies_the_mean_shift_and_the_screen_keeps_the_slots(site, caplog):
    """A dirty analyser reads 1500 ppm; every CO2 sample is outside the
    plausible range and the screen rejects the whole record. With the anchors
    declared -- whatever method the project chose -- the reduction moves the
    means to the anchored truth before the screen, keeps the slots, and
    touches nothing else: the water vapour, the sonic and their spectra are
    those of the uncorrected reduction."""
    _biased_site(site, ppm=1500.0)
    anchors = _anchors(site["tmp"], measured=1500.0)
    plain = site["project"]("plain")
    drift = _drift_project(site, "drift", anchors)
    with caplog.at_level("INFO"):
        for ini in (plain, drift):
            site["cli"](ini, "onboard", "ec")
            site["cli"](ini, "reduce")
    assert "Failed to reduce" not in _log(caplog), _log(caplog)

    a = _products(site["tmp"] / "store_plain")
    b = _products(site["tmp"] / "store_drift")
    co2 = "mean_CO2_MIXING_RATIO@B"
    assert a["summary"][co2].isna().all(), a["summary"][co2].tolist()
    assert np.allclose(b["summary"][co2], 400e-6, atol=2e-6), b["summary"][co2].tolist()
    assert len(b["summary"]) == 4
    # Untouched: H2O, and every product column that is not CO2's.
    h2o = "mean_H2O_MIXING_RATIO@B"
    pd.testing.assert_series_equal(a["summary"][h2o], b["summary"][h2o])
    for name, x in a.items():
        y = b[name]
        shared = [c for c in x.columns if "CO2" not in c and c in y.columns]
        assert shared, name
        _assert_same_products({name: x[shared]}, {name: y[shared]})


def test_a_revised_anchor_file_re_reduces_the_store_and_drift_off_leaves_the_fingerprints(
        site, caplog):
    _biased_site(site, ppm=450.0)
    anchors = _anchors(site["tmp"], measured=450.0)
    drift = _drift_project(site, "drift", anchors)
    site["cli"](drift, "onboard", "ec")
    site["cli"](drift, "reduce")
    store = Store(site["tmp"] / "store_drift")
    stamped = dict(store.manifest.reduction_for(1800).reduced)
    assert len(stamped) == 4

    # The same project, the anchors revised: everything re-reduces.
    _anchors(site["tmp"], measured=460.0)
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"](drift, "reduce")
    assert "Reducing 4 slots" in _log(caplog), _log(caplog)
    assert Store(site["tmp"] / "store_drift").manifest.reduction_for(1800).reduced != stamped

    # Drift off: the anchors are declared in the metadata, nothing of the
    # files enters the fingerprint -- and the view says "none".
    from fluxit.reduce import _slot_fingerprints
    off = site["project"]("off", {"raw.correct_concentration_drift": "none"})
    bare = site["project"]("bare")
    for ini in (off, bare):
        text = ini.read_text(encoding="utf-8")
        ini.write_text(re.sub(r"store_dir = .*", lambda _m: f"store_dir = {store.root}", text),
                       encoding="utf-8")
    from fluxit.config import load_project_settings
    cfg_off = normalize_cfg(load_project_settings(str(off)), str(off))
    cfg_bare = normalize_cfg(load_project_settings(str(bare)), str(bare))
    assert build_reduction_cfg(cfg_off).get("raw.correct_concentration_drift") == "none"
    assert project_signature(cfg_off) == "" == project_signature(cfg_bare)
    assert _slot_fingerprints(store, build_reduction_cfg(cfg_off)) \
        == _slot_fingerprints(store, build_reduction_cfg(cfg_bare))


def test_process_keeps_the_projects_method_and_the_reduction_pins_offset():
    """The split: the project's method (`fratini14` here) is what `process`
    runs; the reduction's view says `offset`, and the project is untouched."""
    project = _project(**{"raw.correct_concentration_drift": "fratini14",
                          "raw.correct_concentration_drift.failure_policy": "skip"})
    view = build_reduction_cfg(project)
    assert view.get("raw.correct_concentration_drift") == "offset"
    assert view.get("raw.correct_concentration_drift.failure_policy") == "fail"
    # what describes the drift is the slot's metadata (fluxit-121): no
    # project key of it crosses any more
    with pytest.raises(RecipeKeyError):
        view.get("raw.correct_concentration_drift.anchors")
    assert project.get("raw.correct_concentration_drift") == "fratini14"
    assert build_reduction_cfg(_project(**{"raw.correct_concentration_drift": "offset"})) \
        .get("raw.correct_concentration_drift") == "offset"
    assert build_reduction_cfg(_project(**{"raw.correct_concentration_drift": "off"})) \
        .get("raw.correct_concentration_drift") == "none"
    assert build_reduction_cfg(_project()).get("raw.correct_concentration_drift") == "none"
    assert project_signature(project).split("|")[0] == "drift=offset"

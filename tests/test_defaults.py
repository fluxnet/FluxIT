"""fluxit's defaults are the default pipeline (fluxit-209).

A project that names the station and nothing else about methods runs what
the host's default run sent on 21 Nov. ``fluxit.defaults`` says so in the
project INI's vocabulary, and ``fluxit defaults`` writes it as JSON for a
UI; these tests fail when a step falls back on anything else.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fluxit import defaults
from fluxit.config import load_project_settings, normalize_cfg

SRC = Path(__file__).resolve().parents[1] / "src" / "fluxit"

#: What the default run sends (the host, 21 Nov: 283's tables, the
#: default run's project INI) for the keys whose default this file pins.
DEFAULT_RUN = {
    "units.enabled": "true",
    "raw.correct_concentration_drift": "none",
    "raw.filter_diagnostic_flags": "basic",
    "raw.filter_wind_direction.method": "none",
    "raw.filter_physical_thresholds": "default",
    "raw.despike_raw_data": "vickers97",
    "raw.run_qc_tests": "vitale20",
    "raw.interpolate_gaps": "linear",
    "raw.correct_anemometer_tilt": "planar_fit",
    "raw.detrend_raw_data": "block",   # the default run sends none: the same numbers
    "raw.compensate_timelag": "optimized",
    "flux_computation.compensate_density_fluctuations": "true",
    "flux_computation.correct_spectral_attenuations": "in_situ",
    "flux_computation.correct_spectral_attenuations.anemometric": "moncrieff97",
    "flux_computation.random_uncertainty": "none",
}


def _cfg(tmp_path, text: str = ""):
    ini = tmp_path / "project.ini"
    ini.write_text(text, encoding="utf-8")
    return normalize_cfg(load_project_settings(str(ini)), str(ini))


def test_the_defaults_on_a_reduced_record_are_the_default_run():
    got = defaults.default_settings(None)
    assert {k: got[k] for k in DEFAULT_RUN} == DEFAULT_RUN
    assert got["flux_computation.correct_spectral_attenuations.in_situ.fit_range"] == "0.005,2"
    assert got["time.slot_minutes"] == "30"


def test_without_a_record_the_three_assessed_methods_fall_back():
    got = defaults.default_settings("there is no store")
    assert got["raw.correct_anemometer_tilt"] == "double"
    assert got["raw.compensate_timelag"] == "covmax"
    assert got["flux_computation.correct_spectral_attenuations"] == "none"
    assert got["flux_computation.correct_spectral_attenuations.anemometric"] == "moncrieff97"
    same = {k: v for k, v in got.items() if k not in {
        "raw.correct_anemometer_tilt", "raw.compensate_timelag",
        "flux_computation.correct_spectral_attenuations"}}
    assert same == {k: v for k, v in defaults.default_settings(None).items() if k in same}


def test_every_step_key_has_a_default():
    settings = defaults.default_settings(None)
    for _step, key in defaults.STEP_KEYS:
        assert key in settings


# ── The steps fall back on the defaults the file says ──

#: Keys whose readers may keep a fallback of their own: none. (Detrending's
#: step read ``none`` while its spectral transfer function and the output
#: read ``block``; on csi-week the two gave identical outputs, so all read
#: ``block`` now, fluxit-209.)
_OWN_FALLBACK: set[str] = set()


#: A literal a reader could fall back on: a non-empty string, a number, a
#: boolean. (An empty string is no default: it reads what the project named.)
_LITERAL = r'(?:"[^"]|-?\.?\d|True\b|False\b)'
#: A fallback inside the statement that reads the key.
_FALLBACK = re.compile(rf'(?:\bor\s+|default\s*=\s*){_LITERAL}')
#: A fallback on the read value in the next lines
#: (``x = cfg.get(key)`` then ``float(x) if x is not None else 200.0``).
_THEN = re.compile(rf'(?:is not None|\bif\s+\w+)\s+else\s+{_LITERAL}')
#: The key, then a literal that is not another key (``f(cfg, "key", "x")``).
_ARG_LITERAL = r'(?:"[^".]+"|-?\.?\d|True\b|False\b)'

#: Literals the readers keep on purpose, with why: (file, text).
_KEPT = {
    # The run writes the resolved method into its settings before any output
    # (spectral_corrections.name_default_spectral); absent here is a caller
    # outside a run, which corrected nothing.
    ("output_fluxnet.py", 'if cfg is not None else None) or "none").strip().lower()'),
}


def _statement(lines: list[str], n: int) -> str:
    """Line ``n`` and its continuation lines, until its brackets close."""
    out, depth = [], 0
    for line in lines[n:n + 6]:
        out.append(line)
        depth += line.count("(") - line.count(")")
        if depth <= 0:
            break
    return "\n".join(out)


def _sources() -> list[tuple[Path, list[str]]]:
    # The reduction's own pinned recipe, and this file's subject itself.
    return [(p, p.read_text(encoding="utf-8").splitlines()) for p in SRC.rglob("*.py")
            if p.name not in {"recipe.py", "defaults.py"}]


_SOURCES = _sources()


def _literal_fallbacks(key: str) -> list[str]:
    """Every place in the source that reads ``key`` with a literal of its
    own for an absent key: ``cfg.get("key") or "x"``, ``cfg.get("key", 5)``,
    ``cfg.raw.key or 3``, ``f(cfg, "key", "x")``, ``default=30.0`` beside it,
    or a literal ``else`` / ``or`` within three lines of the read."""
    read = re.compile(re.escape(f'"{key}"') + r'(?![\w.])|'
                      + re.escape("cfg." + key) + r'(?![\w.])')
    arg = re.compile(re.escape(f'"{key}"') + rf',\s*{_ARG_LITERAL}')
    hits = []
    for path, lines in _SOURCES:
        for n, line in enumerate(lines):
            if not read.search(line):
                continue
            statement = _statement(lines, n)
            if any(path.name == f and text in statement for f, text in _KEPT):
                continue
            if (arg.search(line) or _FALLBACK.search(statement)
                    or _THEN.search("\n".join(lines[n:n + 4]))):
                hits.append(f"{path.relative_to(SRC)}:{n + 1}: {line.strip()}")
    return hits


@pytest.mark.parametrize("key", list(defaults.default_settings(None)))
def test_no_reader_keeps_a_default_of_its_own(key):
    if key in _OWN_FALLBACK:
        pytest.skip("this key keeps its readers' fallbacks (see _OWN_FALLBACK)")
    assert _literal_fallbacks(key) == []


# ── Every setting the host's pipeline editor writes has a default (fluxit-213) ──

#: The keys the host's pipeline editor writes (its options table and its
#: step pages, 22 Nov), beside the step methods: each is in the file's
#: ``settings``, its ``per_name`` or its ``computed``. Paths, the processing
#: period, the output taps and frames, the plugins and the run's housekeeping
#: (``io.onboard``) are not methods and are left out (D10882). ``reuse.enabled`` is in since it is on by default (fluxit-216):
#: the host shows fluxit's default rather than its own.
_IS = "flux_computation.correct_spectral_attenuations.in_situ."
APP_KEYS = (
    "reuse.enabled", "variables.leave_out",
    "raw.stats.method", "raw.stats_exclude", "biomet.use_for_td",
    "raw.despike_raw_data.vickers97.lim_default", "raw.despike_raw_data.vickers97.max_pass",
    "raw.despike_raw_data.vickers97.num_spk", "raw.despike_raw_data.vickers97.step",
    "raw.despike_raw_data.vickers97.lim_step", "raw.despike_raw_data.vickers97.stdev_ddof",
    "raw.despike_raw_data.vickers97.error_value", "raw.despike_raw_data.vickers97.detect_only",
    "raw.despike_raw_data.vickers97.avrg_len_minutes",
    "raw.despike_raw_data.vickers97.lim.<COLUMN>",
    "raw.despike_raw_data.vitale21.wsignal", "raw.despike_raw_data.vitale21.wscale",
    "raw.despike_raw_data.vitale21.wby", "raw.despike_raw_data.vitale21.zth",
    "raw.despike_raw_data.vitale21.seed",
    "raw.despike_raw_data.mauder13.zlim", "raw.despike_raw_data.mauder13.max_pass",
    "raw.despike_raw_data.mauder13.error_value", "raw.despike_raw_data.mauder13.detect_only",
    "raw.despike_raw_data.columns",
    "raw.filter_wind_direction.ranges",
    "raw.filter_physical_thresholds.columns", "raw.filter_physical_thresholds.min.<COLUMN>",
    "raw.filter_physical_thresholds.max.<COLUMN>",
    "raw.run_qc_tests.scale_estimator", "raw.run_qc_tests.ipt.columns",
    "raw.run_qc_tests.custom_phase", "raw.run_qc_tests.ipt.detrend",
    "raw.run_qc_tests.lsr.max_lag",
    *(f"raw.run_qc_tests.{t}.{k}" for t in ("lsr", "m98", "n0", "cov_ws")
      for k in ("fmr_skip", "lgd_skip")),
    "raw.interpolate_gaps.max_gap", "raw.interpolate_gaps.max_gap_seconds",
    "raw.interpolate_gaps.spline.order", "raw.interpolate_gaps.columns",
    *(f"raw.correct_anemometer_tilt.planar_fit.{k}" for k in (
        "n_sectors", "min_slots", "sectors", "sector_frame", "sector_offset_deg",
        "sector_edges", "sector_bin_deg", "sector_min_width_deg", "harmonics_max",
        "exclude_sectors", "min_wind_speed", "max_wind_speed", "max_abs_w", "outlier_sigma",
        "robust", "robust_clip", "period_breaks", "periods", "window_days", "step_days",
        "start", "end", "fallback")),
    "raw.detrend_raw_data.time_constant", "raw.detrend_raw_data.columns",
    "raw.detrend_raw_data.als.lam", "raw.detrend_raw_data.als.p",
    "raw.detrend_raw_data.als.max_iter",
    *(f"raw.compensate_timelag.optimized.{k}" for k in (
        "min_slots", "low_pct", "high_pct", "min_half_width_s", "rh_class_width",
        "peaks_only", "start", "end", "period_breaks", "reach_s")),
    "raw.compensate_timelag.optimized.min_flux_<species>",
    "raw.compensate_timelag.inherit_from", "raw.compensate_timelag.inherit_refine_s",
    "raw.compensate_timelag.nominal.<COLUMN>", "raw.compensate_timelag.reference_variable",
    "raw.compensate_timelag.vitale.max_lag", "raw.compensate_timelag.vitale.n_boot",
    "raw.compensate_timelag.vitale.smoothing_width",
    "raw.meas_statistics", "raw.max_missing_percent",
    "flux_computation.barometric_pressure_formula",
    "biomet.thermodynamics.TA", "biomet.thermodynamics.PA", "biomet.thermodynamics.RH",
    "flux_computation.correct_spectral_attenuations.low_frequency",
    "flux_computation.correct_spectral_attenuations.moncrieff97.diffusivity",
    "flux_computation.correct_spectral_attenuations.moncrieff97.grid_nfreq",
    "flux_computation.correct_spectral_attenuations.moncrieff97.grid_fmin",
    "flux_computation.correct_spectral_attenuations.moncrieff97.grid_fmax",
    "compatibility.mode",
    *(_IS + k for k in (
        "deconvolve_w_ts", "horst_lenschow09", "selection", "railed_bandpass", "degraded_cov",
        "tf_source", "hf_noise_method", "hfn_fmin", "ensemble_method", "unbin",
        "adaptive_fmax", "min_samples_per_class", "min_samples_per_bin",
        "classification_mode", "window_days", "step_days", "fc_rh_fit", "fc_rh_n_min_top",
        "min_ustar", "max_ustar", "min_cov_w_Ts", "max_cov_w_Ts", "min_cov_w_gas",
        "max_cov_w_gas", "max_hf5_pct", "skip_qc", "quality_gate", "snr_gate", "snr_min",
        "snr_noise_octave", "min_un_H", "min_un_LE", "fit_range.<GAS>", "gases",
        "month_class.<MONTH>", "min_un_gas_flux.<GAS>", "min_cov_w_gas.<GAS>",
        "max_cov_w_gas.<GAS>", "segment_boundaries")),
    "flux_computation.random_uncertainty.its_method",
    "flux_computation.random_uncertainty.tlag_max_sec",
    "output.primary_h2o_gas_analyzer", "metadata.validation", "metadata.preflight",
    *(k + ".failure_policy" for k in defaults.FAILURE_POLICY_KEYS),
    "flux_computation.random_uncertainty.failure_policy",
)


def test_every_setting_the_app_offers_has_a_default():
    known = {**defaults.default_settings(None), **defaults.per_name(), **defaults.computed()}
    assert [k for k in APP_KEYS if k not in known] == []


def test_a_key_is_in_one_list_only():
    settings, named, made = (set(defaults.default_settings(None)), set(defaults.per_name()),
                             set(defaults.computed()))
    assert not (settings & named) and not (settings & made) and not (named & made)


def test_the_assessment_settings_are_what_their_readers_build_unset():
    """The time-lag, planar-fit and spectral-assessment settings are the
    fields their readers build from an empty project, value for value."""
    from fluxit.run import _build_sa_config
    from fluxit.steps.flux import planar_fit_io, timelag_io
    from fluxit.steps.flux import spectral_assessment as sa_mod

    settings = defaults.default_settings(None)
    for prefix, built, keys in (
            (timelag_io.CONFIG_PREFIX, timelag_io.build_timelag_config({}),
             (*timelag_io.PROJECT_KEYS, "period_breaks", "reach_s")),
            (planar_fit_io.CONFIG_PREFIX, planar_fit_io.build_planar_fit_config({}),
             (*planar_fit_io.PROJECT_KEYS, "sector_frame", "exclude_sectors",
              "sector_edges", "period_breaks")),
            (_IS, _build_sa_config({}),
             (*sa_mod.IN_SITU_PROJECT_KEYS, *sa_mod.IN_SITU_UPPER_BOUND_KEYS,
              "quality_gate", "gases", "segment_boundaries"))):
        for key in keys:
            assert settings[prefix + key] == defaults.ini_value(getattr(built, key)), key
    sa = _build_sa_config({})
    for gas, value in sa.min_cov_w_gas_overrides.items():
        assert settings[f"{_IS}min_cov_w_gas.{gas}"] == defaults.ini_value(value)


def test_the_steps_read_the_constants_the_file_names(tmp_path, monkeypatch):
    """A changed constant moves its reader: the file and the step cannot
    disagree (a sample of the literal-free readers fluxit-213 made)."""
    from fluxit.steps.raw import compensate_timelag, interpolate_gaps
    from fluxit.steps.raw.qc_tests import _common

    cfg = _cfg(tmp_path)
    monkeypatch.setattr(_common, "DEFAULT_SCALE_ESTIMATOR", "mad")
    assert _common.scale_method(cfg) == "mad"
    monkeypatch.setattr(interpolate_gaps, "DEFAULT_MAX_GAP", 7)
    assert interpolate_gaps._resolve_max_gap(cfg) == 7
    monkeypatch.setattr(compensate_timelag, "DEFAULT_INHERIT_REFINE_S", 0.5)
    assert compensate_timelag._inherit_settings(cfg) == (None, 0.5)


def test_the_step_drivers_take_the_defaults(tmp_path, monkeypatch):
    """With an empty project, each driver takes the branch of the default
    the file names."""
    from fluxit.aggregates import SonicResults
    from fluxit.steps.raw import correct_anemometer_tilt as tilt
    from fluxit.steps.raw import interpolate_gaps as ig

    cfg = _cfg(tmp_path)
    seen = []
    monkeypatch.setattr(ig, "_apply_interpolation",
                        lambda cfg, md, d, res, algo: seen.append(algo) or (cfg, md, d, res))
    d = pd.DataFrame({"W@A": np.arange(10.0)})
    ig.interpolate_gaps_driver(cfg, {}, d, SonicResults(anemometer_id="A"))
    assert seen == [defaults.default_settings()["raw.interpolate_gaps"]]

    # A key nobody resolved is the no-record default: a run resolves it first.
    monkeypatch.setattr(tilt, "compute_wind_direction", lambda cfg, md, d, res: (cfg, md, d, res))
    monkeypatch.setattr(tilt, "rotate_double_rotation",
                        lambda cfg, md, d, res: seen.append("double") or (cfg, md, d, res))
    tilt.correct_anemometer_tilt_driver(cfg, {}, d, SonicResults(anemometer_id="A"))
    assert seen[-1] == defaults.default_settings("no store")["raw.correct_anemometer_tilt"]


# ── The run resolves the three assessed methods once ──

def test_the_run_names_the_planar_fit_or_double_rotation():
    from fluxit.steps.raw.correct_anemometer_tilt import name_default_tilt

    cfg = {}
    assert name_default_tilt(cfg, None) == "planar_fit"
    assert cfg["raw.correct_anemometer_tilt"] == "planar_fit"
    cfg = {}
    assert name_default_tilt(cfg, "there is no store") == "double"
    assert cfg["raw.correct_anemometer_tilt"] == "double"
    cfg = {"raw.correct_anemometer_tilt": "none"}
    assert name_default_tilt(cfg, None) is None
    assert cfg["raw.correct_anemometer_tilt"] == "none"


def test_the_run_names_in_situ_or_moncrieff_for_h_and_tau():
    from fluxit.steps.flux.spectral_corrections import (
        anemometric_method,
        name_default_spectral,
        run_wide_method,
    )

    cfg = {}
    assert name_default_spectral(cfg, None) == "in_situ"
    assert run_wide_method(cfg) == "in_situ"
    assert anemometric_method(cfg) == "moncrieff97"
    # Written, as the host's default run writes it: the output then says each
    # flux's method (<FLUX>_SCF_METHOD).
    assert cfg["flux_computation.correct_spectral_attenuations.anemometric"] == "moncrieff97"
    cfg = {}
    assert name_default_spectral(cfg, "there is no store") == "none"
    assert run_wide_method(cfg) == "none"
    assert anemometric_method(cfg) == "moncrieff97"
    cfg = {"flux_computation.correct_spectral_attenuations.anemometric": "massman00"}
    name_default_spectral(cfg, "there is no store")
    assert anemometric_method(cfg) == "massman00"
    cfg = {"flux_computation.correct_spectral_attenuations": "none"}
    assert name_default_spectral(cfg, None) is None
    assert anemometric_method(cfg) == "none"


# ── The command ──

def test_fluxit_defaults_writes_the_station_defaults(tmp_path, monkeypatch):
    from fluxit import run as fluxit_run

    ini = tmp_path / "project.ini"
    ini.write_text(f"[project]\nid = P\n\n[io]\nstore_dir = {tmp_path / 'store'}\n",
                   encoding="utf-8")
    out = tmp_path / "defaults.json"
    monkeypatch.setattr(sys, "argv", ["fluxit", "defaults", "--project-settings", str(ini),
                                      "--report", str(out)])
    fluxit_run.main()
    got = json.loads(out.read_text(encoding="utf-8"))
    assert got["version"] == defaults.DEFAULTS_FILE_VERSION
    assert got["record"] is False and got["no_record"] == "there is no store"
    assert got["settings"] == defaults.default_settings("there is no store")
    assert got["per_name"] == defaults.per_name()
    assert got["computed"] == defaults.computed()
    assert got["settings"]["raw.despike_raw_data.vitale21.wsignal"] == "21"
    assert got["settings"]["raw.despike_raw_data.vitale21.seed"] is None
    steps = {s["step"]: s for s in got["steps"]}
    assert [s["step"] for s in got["steps"]] == [s for s, _k in defaults.STEP_KEYS]
    assert steps["interpolate_gaps"] == {"step": "interpolate_gaps",
                                         "key": "raw.interpolate_gaps",
                                         "method": "linear", "on": True}
    assert steps["filter_wind_direction"]["on"] is False
    assert steps["correct_anemometer_tilt"]["method"] == "double"
    assert steps["correct_anemometer_tilt"]["assessment"] is None


def test_a_reduced_store_gets_the_default_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(defaults, "no_record_reason", lambda cfg: None)
    got = defaults.station_defaults({})
    assert got["record"] is True
    steps = {s["step"]: s for s in got["steps"]}
    for step, method in (("correct_anemometer_tilt", "planar_fit"),
                         ("compensate_timelag", "optimized"),
                         ("correct_spectral_attenuations", "in_situ")):
        assert steps[step]["method"] == method
        assert steps[step]["assessment"] == "default"
        assert steps[step]["assessment_key"] == defaults.ASSESSMENT_KEYS[step]

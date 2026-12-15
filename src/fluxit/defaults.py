"""fluxit's defaults: what a project that names no method runs (fluxit-209).

A project that names the station and nothing else about methods runs the
default pipeline. This module says what that pipeline is, in the project
INI's vocabulary, so a caller (a UI) can show fluxit's defaults instead of
keeping its own. Every value is read from the constant the step itself falls
back on, so the two cannot disagree; ``tests/test_defaults.py`` checks that
the steps fall back on them.

Three methods depend on the station: the tilt correction, the time lag and
the spectral corrections each fit an assessment to the reduced record, so a
run with no reduction over its period (no store, or a store not reduced at
the project's averaging period) takes another default
(``name_default_tilt``, ``name_default_timelag``, ``name_default_spectral``).
:func:`station_defaults` resolves them as ``run`` would.

``fluxit defaults --project-settings <ini> [--report <file.json>]`` writes
:func:`station_defaults` as JSON (``python -m fluxit.run defaults ...``).
"""

from __future__ import annotations

import pathlib
from typing import Any

from fluxit.config import STEP_OFF
from fluxit.store import slot_seconds_of

#: The version of the file :func:`station_defaults` describes. Raised when a
#: field is renamed or removed, not when a value changes. 2: the
#: ``extra_metrics`` field went (fluxit-226), every column it listed being
#: written whenever the run has it.
DEFAULTS_FILE_VERSION = 2

#: The steps, in the order the pipeline runs them, each with the key that
#: names its method. A UI lists these as the pipeline's steps.
STEP_KEYS: tuple[tuple[str, str], ...] = (
    ("correct_concentration_drift", "raw.correct_concentration_drift"),
    ("filter_diagnostic_flags", "raw.filter_diagnostic_flags"),
    ("filter_wind_direction", "raw.filter_wind_direction.method"),
    ("filter_physical_thresholds", "raw.filter_physical_thresholds"),
    ("despike_raw_data", "raw.despike_raw_data"),
    ("run_qc_tests", "raw.run_qc_tests"),
    ("interpolate_gaps", "raw.interpolate_gaps"),
    ("correct_anemometer_tilt", "raw.correct_anemometer_tilt"),
    ("detrend_raw_data", "raw.detrend_raw_data"),
    ("compensate_timelag", "raw.compensate_timelag"),
    ("compensate_density_fluctuations", "flux_computation.compensate_density_fluctuations"),
    ("correct_spectral_attenuations", "flux_computation.correct_spectral_attenuations"),
    ("random_uncertainty", "flux_computation.random_uncertainty"),
)

#: The assessment keys of the three steps that read one. Unset, a run uses
#: the station's ``default`` when it was made with the pipeline's settings on
#: the store's reduction, and otherwise fits its own (docs/CONFIG.md).
ASSESSMENT_KEYS: dict[str, str] = {
    "correct_anemometer_tilt": "raw.correct_anemometer_tilt.planar_fit.assessment",
    "compensate_timelag": "raw.compensate_timelag.optimized.assessment",
    "correct_spectral_attenuations":
        "flux_computation.correct_spectral_attenuations.in_situ.assessment",
}


def default_settings(no_record: str | None = None) -> dict[str, str | None]:
    """The settings a run takes for every key below that the project leaves
    out, as INI values (None: the key's absence is its default). ``no_record``
    is None for a run on a reduced record, else the reason there is none (as
    ``run.main`` words it); it changes the tilt, the time lag and the spectral
    corrections only. The steps' own settings are :func:`sub_settings`'."""
    from fluxit.steps.flux import fluxes, random_uncertainty, spectral_assessment
    from fluxit.steps.flux import spectral_corrections as sc
    from fluxit.steps.raw import (
        compensate_timelag,
        correct_anemometer_tilt,
        correct_concentration_drift,
        despike_raw_data,
        detrend_raw_data,
        filter_diagnostic_flags,
        filter_physical_thresholds,
        filter_wind_direction,
        interpolate_gaps,
        run_qc_tests,
    )
    from fluxit.steps.raw.qc_tests import DEFAULT_TESTS
    from fluxit.units import DEFAULT_ENABLED, DEFAULT_OUTPUT_PROFILE

    record = no_record is None
    lo, hi = spectral_assessment.SpectralAssessmentConfig().default_fit_range
    return {
        "time.slot_minutes": str(slot_seconds_of({}) // 60),
        "units.enabled": DEFAULT_ENABLED,
        "units.output_profile": DEFAULT_OUTPUT_PROFILE,
        "raw.correct_concentration_drift": correct_concentration_drift.DEFAULT_METHOD,
        "raw.filter_diagnostic_flags": filter_diagnostic_flags.DEFAULT_METHOD,
        "raw.filter_wind_direction.method": filter_wind_direction.DEFAULT_METHOD,
        "raw.filter_physical_thresholds": filter_physical_thresholds.DEFAULT_METHOD,
        "raw.despike_raw_data": despike_raw_data.DEFAULT_METHOD,
        "raw.run_qc_tests": run_qc_tests.DEFAULT_METHOD,
        "raw.run_qc_tests.tests": ",".join(DEFAULT_TESTS),
        "raw.interpolate_gaps": interpolate_gaps.DEFAULT_METHOD,
        "raw.correct_anemometer_tilt": (correct_anemometer_tilt.DEFAULT_METHOD if record
                                        else correct_anemometer_tilt.NO_RECORD_DEFAULT_METHOD),
        "raw.detrend_raw_data": detrend_raw_data.DEFAULT_METHOD,
        "raw.compensate_timelag": (compensate_timelag.DEFAULT_METHOD if record
                                   else compensate_timelag.NO_RECORD_DEFAULT_METHOD),
        "flux_computation.compensate_density_fluctuations": fluxes.DEFAULT_DENSITY_CORRECTION,
        "flux_computation.correct_spectral_attenuations": (
            sc.DEFAULT_METHOD if record else sc.NO_RECORD_DEFAULT_METHOD),
        "flux_computation.correct_spectral_attenuations.anemometric":
            sc.DEFAULT_ANEMOMETRIC_METHOD,
        "flux_computation.correct_spectral_attenuations.in_situ.fit_range": f"{lo:g},{hi:g}",
        "flux_computation.random_uncertainty": random_uncertainty.DEFAULT_METHOD,
        **sub_settings(),
    }


def ini_value(value: Any) -> str | None:
    """A default as the project INI writes it; None for a key whose absence
    is its default (no value: no bound, no seed, the whole record)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return ",".join(str(ini_value(v)) for v in value)
    return str(value)


#: The steps whose ``<key>.failure_policy`` falls back on
#: ``config.DEFAULT_FAILURE_POLICY`` (random uncertainty has its own).
FAILURE_POLICY_KEYS: tuple[str, ...] = (
    "raw.correct_concentration_drift", "raw.convert_gas_mf_to_mr",
    "raw.filter_diagnostic_flags", "raw.filter_wind_direction",
    "raw.filter_physical_thresholds", "raw.despike_raw_data", "raw.run_qc_tests",
    "raw.interpolate_gaps", "raw.correct_anemometer_tilt", "raw.detrend_raw_data",
    "raw.compensate_timelag", "raw.meas_statistics", "raw.stats",
    "flux_computation.correct_spectral_attenuations",
)

_IN_SITU = "flux_computation.correct_spectral_attenuations.in_situ."


def sub_settings() -> dict[str, str | None]:
    """The steps' own settings beside their methods (fluxit-213): every
    key a UI's pipeline editor can write that has one value whatever the
    station, each read from the constant or the config field its reader
    falls back on. A key whose default depends on the station, on another
    key or on a name it carries is in :func:`computed` or :func:`per_name`
    instead."""
    from fluxit import compatibility, leave_out, plausibility, preflight, reuse
    from fluxit.config import (
        DEFAULT_FAILURE_POLICY,
        DEFAULT_METADATA_VALIDATION,
        DEFAULT_USE_BIOMET_FOR_TD,
    )
    from fluxit.steps.flux import planar_fit_io, random_uncertainty, timelag_io
    from fluxit.steps.flux import spectral_assessment as sa_mod
    from fluxit.steps.flux import spectral_corrections as sc
    from fluxit.steps.flux.planar_fit_assessment import PlanarFitConfig
    from fluxit.steps.flux.timelag_assessment import TimelagConfig
    from fluxit.steps.raw import (
        compensate_timelag,
        compensate_timelag_vitale,
        correct_anemometer_tilt,
        despike_raw_data,
        detrend_raw_data,
        interpolate_gaps,
        meas_statistics,
        pipeline,
        run_qc_tests,
    )
    from fluxit.steps.raw.qc_tests import _common, per_flux, per_variable
    from fluxit.steps.stats import statistics

    v = ini_value
    s: dict[str, str | None] = {
        "raw.stats.method": statistics.DEFAULT_METHOD,
        "raw.stats_exclude": statistics.DEFAULT_EXCLUDE,
        "biomet.use_for_td": v(DEFAULT_USE_BIOMET_FOR_TD),
        "raw.max_missing_percent": v(pipeline.DEFAULT_MAX_MISSING_PERCENT),
        "raw.meas_statistics": meas_statistics.DEFAULT_METHOD,
        "metadata.validation": DEFAULT_METADATA_VALIDATION,
        "metadata.preflight": preflight.DEFAULT_POLICY,
        "flux_computation.barometric_pressure_formula": plausibility.DEFAULT_BAROMETRIC_FORMULA,
        "reuse.enabled": v(reuse.DEFAULT_ENABLED),
        "variables.leave_out": leave_out.DEFAULT_LEAVE_OUT,
    }
    for method, table in (("vickers97", despike_raw_data.VICKERS97_DEFAULTS),
                          ("vitale21", despike_raw_data.VITALE21_DEFAULTS),
                          ("mauder13", despike_raw_data.MAUDER13_DEFAULTS)):
        for key, value in table.items():
            s[f"raw.despike_raw_data.{method}.{key}"] = v(value)

    s["raw.run_qc_tests.scale_estimator"] = _common.DEFAULT_SCALE_ESTIMATOR
    s["raw.run_qc_tests.custom_phase"] = run_qc_tests.DEFAULT_CUSTOM_PHASE
    s["raw.run_qc_tests.ipt.detrend"] = v(per_variable.DEFAULT_IPT_DETREND)
    s["raw.run_qc_tests.lsr.max_lag"] = v(per_flux.DEFAULT_LSR_MAX_LAG)
    for test in ("lsr", "m98", "n0", "cov_ws"):
        s[f"raw.run_qc_tests.{test}.fmr_skip"] = v(per_flux.DEFAULT_FMR_SKIP)
        s[f"raw.run_qc_tests.{test}.lgd_skip"] = v(per_flux.DEFAULT_LGD_SKIP)

    s["raw.interpolate_gaps.max_gap"] = v(interpolate_gaps.DEFAULT_MAX_GAP)
    s["raw.interpolate_gaps.max_gap_seconds"] = None
    s["raw.interpolate_gaps.spline.order"] = v(interpolate_gaps.DEFAULT_SPLINE_ORDER)

    pf = PlanarFitConfig()
    pf_prefix = planar_fit_io.CONFIG_PREFIX
    for key in planar_fit_io.PROJECT_KEYS:
        s[pf_prefix + key] = v(getattr(pf, key))
    s[pf_prefix + "sector_frame"] = planar_fit_io.SECTOR_FRAMES[0]
    for key in ("exclude_sectors", "sector_edges", "period_breaks"):
        s[pf_prefix + key] = v(getattr(pf, key))
    s[pf_prefix + "fallback"] = correct_anemometer_tilt.DEFAULT_PLANAR_FIT_FALLBACK

    s["raw.detrend_raw_data.time_constant"] = v(detrend_raw_data.DEFAULT_RUNNING_TIME_CONSTANT_S)
    for key, value in detrend_raw_data.ALS_DEFAULTS.items():
        s[f"raw.detrend_raw_data.als.{key}"] = v(value)

    tc = TimelagConfig()
    tl_prefix = timelag_io.CONFIG_PREFIX
    for key in (*timelag_io.PROJECT_KEYS, "period_breaks", "reach_s"):
        s[tl_prefix + key] = v(getattr(tc, key))
    s["raw.compensate_timelag.reference_variable"] = compensate_timelag.DEFAULT_REFERENCE_VARIABLE
    s["raw.compensate_timelag.inherit_from"] = None
    s["raw.compensate_timelag.inherit_refine_s"] = v(compensate_timelag.DEFAULT_INHERIT_REFINE_S)
    s["raw.compensate_timelag.vitale.max_lag"] = v(compensate_timelag_vitale.VITALE_MAX_LAG_S)

    s["compatibility.mode"] = compatibility.DEFAULT_MODE
    spectral = "flux_computation.correct_spectral_attenuations."
    s[spectral + "low_frequency"] = sc.DEFAULT_LOW_FREQUENCY
    s[spectral + "moncrieff97.diffusivity"] = sc.DEFAULT_DIFFUSIVITY
    s[spectral + "moncrieff97.grid_nfreq"] = v(sc._GRID_NFREQ_DEFAULT)
    s[spectral + "moncrieff97.grid_fmin"] = v(sc._GRID_FMIN_DEFAULT)
    s[spectral + "moncrieff97.grid_fmax"] = v(sc._GRID_FMAX_DEFAULT)
    s[_IN_SITU + "horst_lenschow09"] = sc.DEFAULT_HORST_LENSCHOW09
    s[_IN_SITU + "deconvolve_w_ts"] = v(sc.DEFAULT_DECONVOLVE_W_TS)
    sa = sa_mod.SpectralAssessmentConfig(tf_source=sa_mod.DEFAULT_TF_SOURCE)
    for key in (*sa_mod.IN_SITU_PROJECT_KEYS, *sa_mod.IN_SITU_UPPER_BOUND_KEYS,
                "quality_gate", "gases", "segment_boundaries"):
        s[_IN_SITU + key] = v(getattr(sa, key))
    for gas, value in sa.min_cov_w_gas_overrides.items():
        s[f"{_IN_SITU}min_cov_w_gas.{gas}"] = v(value)
    for gas, value in sa.min_un_gas_flux.items():
        s[f"{_IN_SITU}min_un_gas_flux.{gas}"] = v(value)

    ru = "flux_computation.random_uncertainty."
    s[ru + "its_method"] = random_uncertainty.DEFAULT_ITS_METHOD
    s[ru + "tlag_max_sec"] = v(random_uncertainty.DEFAULT_TLAG_MAX_S)
    for key in FAILURE_POLICY_KEYS:
        s[key + ".failure_policy"] = DEFAULT_FAILURE_POLICY
    s[ru + "failure_policy"] = random_uncertainty.DEFAULT_FAILURE_POLICY
    return s


def per_name() -> dict[str, str | None]:
    """Keys that carry a name (a column, a gas, a month, a variable), as
    ``<NAME>`` templates, each with the default of every name not listed in
    :func:`sub_settings`."""
    from fluxit.config import DEFAULT_USE_BIOMET_FOR_TD
    from fluxit.steps.flux import spectral_assessment as sa_mod
    from fluxit.steps.raw import despike_raw_data

    sa = sa_mod.SpectralAssessmentConfig()
    lo, hi = sa.default_fit_range
    return {
        "raw.despike_raw_data.vickers97.lim.<COLUMN>":
            ini_value(despike_raw_data.VICKERS97_DEFAULTS["lim_default"]),
        "biomet.use_for_td.<VARIABLE>": ini_value(DEFAULT_USE_BIOMET_FOR_TD),
        _IN_SITU + "fit_range.<GAS>": f"{lo:g},{hi:g}",
        _IN_SITU + "min_cov_w_gas.<GAS>": ini_value(sa.min_cov_w_gas),
        _IN_SITU + "max_cov_w_gas.<GAS>": ini_value(sa.max_cov_w_gas),
        _IN_SITU + "min_un_gas_flux.<GAS>": ini_value(sa.min_un_gas_flux_default),
        _IN_SITU + "month_class.<MONTH>": "0",
    }


def computed() -> dict[str, str]:
    """Keys whose default fluxit computes from the station, the run or
    another key, each with what it is computed from."""
    from fluxit.compatibility import _BEHAVIOURS
    from fluxit.steps.raw import compensate_timelag_vitale as vt

    out = {
        "raw.despike_raw_data.vickers97.avrg_len_minutes": "the averaging period, time.slot_minutes",
        "raw.despike_raw_data.columns": "the screened columns: the science columns and TA, PA, RH",
        "raw.filter_physical_thresholds.columns": "every numeric column",
        "raw.filter_physical_thresholds.min.<COLUMN>":
            "the built-in lower bound of the column's variable; a gas's from species.ini",
        "raw.filter_physical_thresholds.max.<COLUMN>":
            "the built-in upper bound of the column's variable; a gas's from species.ini",
        "raw.filter_wind_direction.ranges": "the metadata's wind_direction_ranges, else none",
        "raw.run_qc_tests.ipt.columns": "the sonic's variables and one column per gas",
        "raw.interpolate_gaps.columns": "the science columns",
        "raw.detrend_raw_data.columns": "the science columns",
        "raw.compensate_timelag.nominal.<COLUMN>":
            "the instrument's delays in the metadata; for a closed path without them, "
            "the tube's volume over its flow",
        "raw.compensate_timelag.optimized.min_flux_<species>":
            "the gas's minimum covariance of the spectral assessment, built in "
            "(not the project's in_situ.min_cov_w_gas), times the dry-air density "
            "for a molar-density column",
        "raw.compensate_timelag.vitale.n_boot":
            f"{vt.VITALE_PW_N_BOOT} under vitale_pw, {vt.VITALE_PWB_N_BOOT} under vitale_pwb",
        "raw.compensate_timelag.vitale.smoothing_width":
            "half the sampling frequency plus one, in samples",
        "biomet.thermodynamics.TA": "the biomet TA, else the first TA at any position",
        "biomet.thermodynamics.PA": "the biomet PA, else the first PA at any position",
        "biomet.thermodynamics.RH": "the biomet RH, else the first RH at any position",
        "output.primary_h2o_gas_analyzer":
            "auto: the closed path that measures H2O, else the first analyser that does",
    }
    for spec in _BEHAVIOURS.values():
        out[spec["key"]] = (f"set by compatibility.mode: native gives {spec['native']}, "
                            f"eddypro gives {spec['eddypro']}")
    return out


def no_record_reason(cfg: dict[str, Any]) -> str | None:
    """Why a run of this project has no reduced record to fit assessments
    to, in ``run.main``'s words, or None when it has one: the store
    configured (``io.store_dir``) holds a reduction at the project's
    averaging period."""
    from fluxit.store import Store

    store_dir = cfg.get("io.store_dir")
    if not store_dir or not (pathlib.Path(str(store_dir)) / "manifest.json").exists():
        return "there is no store"
    seconds = slot_seconds_of(cfg)
    if not (Store.open(pathlib.Path(str(store_dir))).reduction_dir_for(seconds)
            / "summary.parquet").exists():
        return f"the store holds no reduction over {seconds / 60:g} minutes"
    return None


def station_defaults(cfg: dict[str, Any]) -> dict[str, Any]:
    """fluxit's defaults for the station a project names, as the JSON
    ``fluxit defaults`` writes:

    - ``version``: :data:`DEFAULTS_FILE_VERSION`;
    - ``record``: whether the run has a reduced record (``no_record``: why
      not, else null);
    - ``settings``: key -> value, every key of :func:`default_settings`
      (null: the key's absence is its default);
    - ``per_name``: :func:`per_name`, keys that carry a name as templates;
    - ``computed``: :func:`computed`, key -> what fluxit computes it from;
    - ``steps``: one entry per step in pipeline order: ``step``, ``key``,
      ``method`` (the default), ``on`` (the method is not off) and, for the
      three steps that read an assessment, ``assessment_key`` and
      ``assessment``: ``"default"`` (the station's own, when it serves) or
      null where the method reads none.

    The defaults are fluxit's: a key the project sets is not read here."""
    reason = no_record_reason(cfg)
    settings = default_settings(reason)
    steps = []
    for step, key in STEP_KEYS:
        method = settings[key]
        entry: dict[str, Any] = {"step": step, "key": key, "method": method,
                                 "on": method.strip().lower() not in STEP_OFF}
        if step in ASSESSMENT_KEYS:
            reads = reason is None and method in {"planar_fit", "optimized", "in_situ"}
            entry["assessment_key"] = ASSESSMENT_KEYS[step]
            entry["assessment"] = "default" if reads else None
        steps.append(entry)
    return {"version": DEFAULTS_FILE_VERSION, "record": reason is None,
            "no_record": reason, "settings": settings, "per_name": per_name(),
            "computed": computed(), "steps": steps}

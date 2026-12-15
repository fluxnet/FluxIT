"""Configuration bugs found checking a UI's settings against fluxit.

Each was a setting that did the opposite of what it said, or nothing: a
Fratini et al. 2012 flag read with bool(), an R plugin that could not start, a
high-pass correction describing a different running mean than the data
went through, and a despiking flag whose value was never typed.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np


def test_a_string_false_is_off():
    from fluxit.steps.flux.spectral_corrections import _flag_on

    assert not _flag_on("false") and not _flag_on(None) and not _flag_on("0")
    assert _flag_on("true") and _flag_on(True) and _flag_on("Yes")


def test_the_deconvolution_flag_is_read_as_a_flag():
    import inspect

    from fluxit.config import flag_on
    from fluxit.steps.flux import spectral_corrections as sc

    # Read through config.flag_on with the module's default (fluxit-213,
    # ec56181): a string "false" is off whatever the default.
    source = inspect.getsource(sc)
    assert "deconvolve_w_ts = flag_on(cfg.get(" in source
    assert "deconvolve_w_ts = bool(" not in source
    assert sc.flag_on is flag_on
    assert not flag_on("false", True) and not flag_on("no", True)
    assert flag_on(None, True) and not flag_on(None, sc.DEFAULT_DECONVOLVE_W_TS)


def test_the_running_filter_time_constant_matches_the_detrending():
    from fluxit.steps.flux.spectral_corrections import (
        _compute_highpass_correction,
        _running_time_constant,
    )

    assert _running_time_constant({}) == 200.0
    assert _running_time_constant({"raw.detrend_raw_data.time_constant": "300"}) == 300.0
    assert _running_time_constant({"raw.detrend_raw_data.time_constant": "300",
                                   "raw.detrend_raw_data.running.time_constant": "100"}) == 100.0

    f = np.logspace(-4, 1, 400)
    base = {"raw.detrend_raw_data": "running_mean", "raw.sample_hz": "10",
            "_slot_seconds": 1800}

    def hpcf(extra):
        return _compute_highpass_correction({**base, **extra}, {}, f, 3.0, 0.5, 3.0,
                                            0.05, {}, "W")

    unset = hpcf({})
    assert unset == hpcf({"raw.detrend_raw_data.time_constant": "200"})
    assert unset != hpcf({"raw.detrend_raw_data.time_constant": "1800"})


def test_an_r_step_writes_metadata_that_holds_objects(tmp_path, monkeypatch):
    from fluxit import r

    @dataclasses.dataclass
    class Context:
        z: float = 3.0

    calls = []
    monkeypatch.setattr(r.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    md = {"_slot_ctx": Context(), "Site.latitude": 55.0}
    r._run_single_r_step("step", {"plugins.r.step.step.script": "step.R"}, md,
                         tmp_path / "in.feather", tmp_path / "out.feather",
                         tmp_path / "stderr.txt", 5)
    assert calls and calls[0][:2] == ["Rscript", "step.R"]
    written = json.loads((tmp_path / "in.json").read_text(encoding="utf-8"))
    assert written["Site.latitude"] == 55.0 and "Context" in written["_slot_ctx"]


def test_the_despikers_detect_only_is_typed(tmp_path):
    from fluxit.config import load_project_settings, normalize_cfg

    ini = tmp_path / "project.ini"
    ini.write_text("[raw.despike_raw_data.vickers97]\ndetect_only = true\n\n"
                   "[raw.despike_raw_data.mauder13]\ndetect_only = false\n",
                   encoding="utf-8")
    cfg = normalize_cfg(load_project_settings(str(ini)), str(ini))
    assert cfg.raw.despike_raw_data.vickers97.detect_only is True
    assert cfg.raw.despike_raw_data.mauder13.detect_only is False

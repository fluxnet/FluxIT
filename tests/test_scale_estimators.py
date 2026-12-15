"""The pluggable HF/HD scale estimator and the τ-scale implementation.

``qn`` (Rousseeuw–Croux, via robustbase's exact corrections) is the Vitale
2020 / RFlux behaviour and stays the default everywhere; ``tau`` and
``qn_dec8`` exist for the estimator study (docs/evidence/2026-09-06-qn-study.md). The reduction pins
``qn`` regardless of project config — the recipe must not be config-dependent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.raw.qc_tests import _common as C


# ---------------------------------------------------------------------------
# tau_scale — robustbase::scaleTau2 semantics
# ---------------------------------------------------------------------------

def test_tau_is_gaussian_consistent():
    rng = np.random.default_rng(1)
    vals = [C.tau_scale(rng.standard_normal(200_000)) for _ in range(5)]
    assert np.mean(vals) == pytest.approx(1.0, abs=0.01)


def test_tau_consistency_constant_matches_the_closed_form():
    assert C._TAU_ES2_C3 == pytest.approx(
        C._erho_gauss(3.0 * C._QNORM34), abs=1e-12)


def test_tau_resists_contamination_where_sd_explodes():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(20_000)
    x[:2_000] = 50.0                     # 10 % gross outliers
    assert np.std(x) > 10.0
    assert C.tau_scale(x) < 1.5          # stays near the clean sigma of 1
    assert C.qn_rb(x) < 1.5              # same league as Qn


def test_tau_efficiency_beats_mad_and_rivals_qn():
    """Var of the estimate across Gaussian draws: tau ~ Qn-level, MAD worse."""
    rng = np.random.default_rng(3)
    draws = [rng.standard_normal(2_000) for _ in range(300)]
    v_tau = np.var([C.tau_scale(x) for x in draws])
    v_mad = np.var([C.mad_scale(x) for x in draws])
    v_qn = np.var([C.qn_rb(x) for x in draws])
    assert v_tau < 0.6 * v_mad, "tau should be far more efficient than MAD"
    assert v_tau < 1.5 * v_qn, "tau should be in Qn's efficiency league"


def test_tau_of_constant_data_is_zero():
    assert C.tau_scale(np.full(100, 3.7)) == 0.0


def test_tau_matches_robustbase_scaleTau2_exactly():
    """Golden value from R: robustbase 0.99-4-1, scaleTau2 with defaults, on
    this exact (numpy-reproducible) input — mixed Gaussian, 4 % gross
    outliers at 30, and an asymmetric exponential tail. The four-distribution
    cross-check at implementation time agreed to <6e-16 relative."""
    rng = np.random.default_rng(20260906)
    x = np.concatenate([rng.standard_normal(4000), np.full(200, 30.0),
                        rng.exponential(2.0, 800)])
    assert C.tau_scale(x) == pytest.approx(1.225972390161016, rel=1e-12)


# ---------------------------------------------------------------------------
# qn_dec8 / mad
# ---------------------------------------------------------------------------

def test_decimated_qn_is_exact_qn_on_short_arrays():
    x = np.arange(6, dtype=float)
    assert C.qn_decimated(x, stride=8) == C.qn_rb(x)


def test_decimated_qn_tracks_full_qn_on_noise():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(36_000)
    full, dec = C.qn_rb(x), C.qn_decimated(x, stride=8)
    assert dec == pytest.approx(full, rel=0.05)


def test_mad_matches_the_analytic_value():
    x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    # median 3, |dev| = [2,1,0,1,97] -> MAD = 1
    assert C.mad_scale(x) == pytest.approx(1.482602218505602)


# ---------------------------------------------------------------------------
# scale_clamped / scale_method — the dispatch
# ---------------------------------------------------------------------------

def test_qn_clamped_is_scale_clamped_with_qn():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(5_000)
    assert C.qn_clamped(x, floor=0.01) == C.scale_clamped(x, floor=0.01,
                                                          method="qn")


def test_the_floor_applies_to_every_method():
    x = np.full(2_000, 1.0) + np.random.default_rng(6).normal(0, 1e-6, 2_000)
    for m in C.SCALE_ESTIMATORS:
        assert C.scale_clamped(x, floor=0.5, method=m) == 0.5


def test_scale_method_defaults_to_qn_and_rejects_unknowns(caplog):
    assert C.scale_method({}) == "qn"
    assert C.scale_method({"raw.run_qc_tests.scale_estimator": "TAU"}) == "tau"
    with caplog.at_level("WARNING", logger="fluxit"):
        assert C.scale_method(
            {"raw.run_qc_tests.scale_estimator": "banana"}) == "qn"
    assert "Unknown scale_estimator" in caplog.text


# ---------------------------------------------------------------------------
# hf under a switched estimator: counts change with sigma, default unchanged
# ---------------------------------------------------------------------------

def _run_hf(cfg):
    from types import SimpleNamespace
    from fluxit.steps.raw.qc_tests import per_variable

    rng = np.random.default_rng(7)
    x = rng.standard_normal(20_000)
    x[::997] += 8.0                       # sprinkle spikes
    d = pd.DataFrame({"W@A": x})
    res = SimpleNamespace(raw={})
    per_variable.hf(cfg, {}, d, res)
    return res.raw["qc.hf5.W@A"]


def test_hf_default_equals_explicit_qn():
    assert _run_hf({}) == _run_hf(
        {"raw.run_qc_tests.scale_estimator": "qn"})


def test_hf_accepts_the_alternatives():
    for m in ("tau", "qn_dec8", "mad"):
        v = _run_hf({"raw.run_qc_tests.scale_estimator": m})
        assert np.isfinite(v) and v > 0


def test_the_reduction_pins_its_estimator_regardless_of_project_config():
    """The recipe must not become config-dependent through the new knob.

    The pinned value is part of the recipe (exact qn since recipe v6;
    qn_dec8 in v3-v5 on the docs/evidence/2026-09-06-qn-study.md evidence,
    while exact Qn was half the reduce cost); what this test guards is that
    a pin EXISTS in the reduction's hardcoded overrides — changing which
    estimator is pinned is a deliberate recipe change, not a config leak.
    """
    from fluxit.recipe import REDUCTION_RECIPE, build_reduction_cfg
    from fluxit.config import normalize_cfg
    assert REDUCTION_RECIPE["raw.run_qc_tests.scale_estimator"] == "qn"
    # And the project's choice does not reach the reduction's view.
    project = normalize_cfg({"raw.run_qc_tests.scale_estimator": "qn_dec8"}, "")
    assert build_reduction_cfg(project).get("raw.run_qc_tests.scale_estimator") == "qn"

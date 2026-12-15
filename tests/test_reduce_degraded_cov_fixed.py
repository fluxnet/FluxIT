"""The reduction computes the degraded covariances its own way, whatever the
project's compatibility mode says (fluxit-120): both variants are stored,
fluxit's own as ``degH_*`` and EddyPro's as ``degH_ep_*``, and the spectral
assessment's Ibrom fit takes one by the project's ``degraded_cov``, a
processing choice."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.onboard_products import DEGRADED_H_FCO, compute_degraded_covariances
from fluxit.reduce import DEGRADED_COV_EDDYPRO_PREFIX, _degraded_covariance_columns
from fluxit.run import _build_sa_config
from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    fit_ibrom_model,
)


def _series(n=2 ** 12 + 37, seed=3):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n) * 0.3 + 0.05
    ts = 0.4 * w + rng.standard_normal(n) * 0.2 + 293.0
    w[100:110] = np.nan            # a gap the function fills in place
    return pd.DataFrame({"W@A": w, "T_SONIC@A": ts})


def test_the_reduction_stores_both_variants_and_reads_no_setting():
    frame = _series()
    before = frame.copy()
    out = _degraded_covariance_columns(frame, "W@A", "T_SONIC@A", 10.0)
    native = compute_degraded_covariances(before["W@A"].to_numpy(float).copy(),
                                          before["T_SONIC@A"].to_numpy(float).copy(), 10.0)
    ep = compute_degraded_covariances(before["W@A"].to_numpy(float).copy(),
                                      before["T_SONIC@A"].to_numpy(float).copy(), 10.0,
                                      eddypro_dc=True)
    assert set(native) == {"degH_undeg", *(f"degH_{i}" for i in range(len(DEGRADED_H_FCO)))}
    for k, v in native.items():
        assert out[k] == v
        assert out[DEGRADED_COV_EDDYPRO_PREFIX + k[len("degH_"):]] == ep[k]
    # The two variants differ (EddyPro's DC term and one-bin-high IIR).
    assert out["degH_8"] != out["degH_ep_8"]
    # The slot's frame is left as it was: the gap is not filled in it.
    pd.testing.assert_frame_equal(frame, before)
    # No covariance where a column is missing.
    assert _degraded_covariance_columns(frame, "W@A", None, 10.0) == {}


def _ibrom_summary(prefix_true: str, prefix_noise: str, n=80, seed=1):
    """A summary whose ``prefix_true`` columns follow a known Ibrom model and
    whose ``prefix_noise`` columns do not (degraded above the undegraded,
    which the monotonicity filter drops)."""
    rng = np.random.default_rng(seed)
    fco = np.array(DEGRADED_H_FCO)
    rows = []
    for i, t in enumerate(pd.date_range("2025-01-01", periods=n, freq="30min")):
        u = 1.0 + 4.0 * rng.random()
        cov = 0.10 + 0.02 * abs(rng.standard_normal())
        fl = 0.005 * u / (0.002 + fco) + 1.0
        row = {"timestamp": t, "wind_speed": u, "stability": -0.3 if i % 2 else 0.3,
               f"{prefix_true}undeg": cov, f"{prefix_noise}undeg": cov}
        for j in range(len(fco)):
            row[f"{prefix_true}{j}"] = cov / fl[j]
            row[f"{prefix_noise}{j}"] = cov * 2.0
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame({"timestamp": [r["timestamp"] for r in rows]})


@pytest.mark.parametrize("choice, prefix_true, prefix_noise", [
    ("native", "degH_", "degH_ep_"),
    ("eddypro", "degH_ep_", "degH_"),
])
def test_the_ibrom_fit_takes_the_variant_the_project_chooses(choice, prefix_true, prefix_noise):
    s, sp = _ibrom_summary(prefix_true, prefix_noise)
    cmap = {"Co_w_Ts": "Co_W@A_T_SONIC@A"}
    unstable, stable = fit_ibrom_model(sp, s, SpectralAssessmentConfig(degraded_cov=choice), cmap)
    assert unstable is not None and stable is not None
    for m in (unstable, stable):
        assert m.c1 == pytest.approx(0.005, rel=0.05)
        assert m.c2 == pytest.approx(0.002, rel=0.05)


def test_a_store_without_the_eddypro_variant_gives_no_fit_in_eddypro_mode():
    s, sp = _ibrom_summary("degH_", "x_")
    s = s.drop(columns=[c for c in s.columns if c.startswith("x_")])
    cmap = {"Co_w_Ts": "Co_W@A_T_SONIC@A"}
    assert fit_ibrom_model(sp, s, SpectralAssessmentConfig(degraded_cov="eddypro"),
                           cmap) == (None, None)


@pytest.mark.parametrize("cfg, expected", [
    ({}, "native"),
    ({"compatibility.mode": "eddypro"}, "eddypro"),
    ({"compatibility.mode": "eddypro",
      "flux_computation.correct_spectral_attenuations.in_situ.degraded_cov": "native"},
     "native"),
    ({"flux_computation.correct_spectral_attenuations.in_situ.degraded_cov": "eddypro"},
     "eddypro"),
])
def test_the_choice_is_the_projects_compatibility(cfg, expected):
    assert _build_sa_config(cfg).degraded_cov == expected

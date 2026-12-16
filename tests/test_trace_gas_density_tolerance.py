"""A trace gas's molar density gets a repeat tolerance on its own scale (fluxit-270).

csi-week's LI-7700 CH4 moves about 1e-4 mmol/m3 from one 10 Hz sample to the
next. Under CO2's 1e-3 mmol/m3 tolerance nearly every sample read as a repeat,
HD5/HD10 had too few differences to run and were NaN in every half-hour.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.raw.qc_tests._common import qn_floor_for, repeat_tol_for
from fluxit.steps.raw.qc_tests.per_variable import hd, hf, kid


@pytest.mark.parametrize("col, tol", [
    ("CO2_MOLAR_DENSITY@B", 1e-6),   # unchanged: 1e-3 mmol/m3
    ("H2O_MOLAR_DENSITY@B", 1e-6),   # unchanged
    ("CH4_MOLAR_DENSITY@B", 1e-9),   # 1e-3 umol/m3
    ("N2O_MOLAR_DENSITY@B", 1e-9),
    ("CO2_MIXING_RATIO@B", 1e-9),    # mixing ratios unchanged
    ("H2O_MIXING_RATIO@B", 1e-6),
    ("CH4_MIXING_RATIO@B", 1e-12),
])
def test_repeat_tolerance_by_species(col, tol):
    assert repeat_tol_for(col) == tol
    assert qn_floor_for(col) == pytest.approx(10.0 * tol)


def _ch4_density(n: int = 18000, seed: int = 270) -> np.ndarray:
    """An open-path CH4 density at 10 Hz: 0.08 mmol/m3, steps ~1e-4 mmol/m3."""
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0.0, 1e-7, n))
    return 8e-5 + walk - walk.mean()


def test_open_path_ch4_gets_hd_statistics():
    x = _ch4_density()
    sigma_d = np.std(np.diff(x))
    assert sigma_d < 1e-6, "the series must sit below CO2's tolerance"
    x[9000] += 50 * sigma_d          # one spike: two differences beyond 10 sigma_d
    d = pd.DataFrame({"CH4_MOLAR_DENSITY@B": x})
    cfg = {"raw.run_qc_tests.ipt.columns": "CH4_MOLAR_DENSITY"}
    res = SimpleNamespace(raw={})
    for test in (hd, hf, kid):
        test(cfg, {}, d, res)
    col = "CH4_MOLAR_DENSITY@B"
    assert np.isfinite(res.raw[f"qc.hd5.{col}"])
    assert res.raw[f"qc.hd10.{col}"] >= 2
    assert np.isfinite(res.raw[f"qc.kid.{col}"])

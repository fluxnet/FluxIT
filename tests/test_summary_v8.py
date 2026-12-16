"""Reduction summary, recipe v8: wind variances, every registry gas paired
with W, and RH for an open-path (molar density) analyser."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.constants import MW, RU
from fluxit.onboard_products import compute_slot_summary
from fluxit.steps.flux.thermodynamics import (
    ec_humidity,
    saturation_vapour_pressure,
    slot_pressure,
)


def _frame(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    w = 0.3 * rng.standard_normal(n)
    return pd.DataFrame({
        "U@A": 3 + rng.standard_normal(n), "V@A": rng.standard_normal(n), "W@A": w,
        "T_SONIC@A": 295 + 0.2 * rng.standard_normal(n),
        "N2O_MIXING_RATIO@B": 330e-9 + 1e-10 * rng.standard_normal(n) + 1e-10 * w,
        "H2O_MOLAR_DENSITY@C": 0.6 + 0.01 * rng.standard_normal(n),
    })


def _summary(d):
    vid_map = {c.split("@")[0]: c for c in d.columns}
    return compute_slot_summary(d, list(d.columns), timestamp="2024-06-01 10:00:00",
                                filename="f", file_id="x", vid_map=vid_map,
                                T_col="T_SONIC@A", h2o_col="H2O_MOLAR_DENSITY@C",
                                elevation_m=0.0)


def test_wind_variances_and_registry_gases():
    d = _frame()
    row = _summary(d)
    for c in ("U@A", "V@A", "W@A"):
        assert row[f"var_{c}"] == pytest.approx(np.var(d[c], ddof=1))
    assert "cov_w_N2O_MIXING_RATIO@B" in row and "var_N2O_MIXING_RATIO@B" in row


def test_open_path_humidity_is_thermodynamics():
    """Tasks 105 and 107: at the sonic, an open path's e is its molar
    density's at the air temperature the sonic gives once corrected with the
    specific humidity of that same e -- as thermodynamics forms them (105
    had it at the sonic as it is)."""
    ts, p = 300.0, 100000.0
    e, t = ec_humidity(0.6, "MD", pa=p, t_sonic_k=ts)
    assert e == pytest.approx(0.6 * RU * t, rel=1e-12)
    x = e / p
    q = x * MW["H2O"] / (x * MW["H2O"] + (1 - x) * MW["AIR"])
    assert t == pytest.approx(ts / (1 + 0.51 * q), rel=1e-12)
    assert ts - t > 1.0


def test_open_path_rh_is_estimated():
    d = _frame()
    row = _summary(d)
    assert np.isfinite(row["rh"]) and 0 < row["rh"] < 100
    assert row["rh_ec_ta_source"] == "sonic" and row["rh_ec_ta_col"] == ""   # task 107
    p, _source = slot_pressure({}, elevation=0.0)
    e, t = ec_humidity(float(d["H2O_MOLAR_DENSITY@C"].mean()), "MD", pa=p,
                       t_sonic_k=float(d["T_SONIC@A"].mean()))
    assert row["rh"] == pytest.approx(100.0 * e / saturation_vapour_pressure(t), rel=1e-9)

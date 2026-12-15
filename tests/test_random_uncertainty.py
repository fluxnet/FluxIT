"""Tests for Finkelstein & Sims 2001 random-uncertainty estimator.

Covers the F&S 2001 formula, the ITS estimator, the Wyngaard fallback,
and the writer-side scaling that turns cov-units RU into flux-unit RU.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fluxit.constants import MW, RHO_WATER, RU

from fluxit.aggregates import SonicResults
from fluxit.output_fluxnet import (
    _ideal_gas_dry_molar_density,
    derive_random_uncertainty,
)
from fluxit.steps.flux.random_uncertainty import (
    _finkelstein_sims,
    _integral_turbulence_scale,
    _lagged_cov,
    _wyngaard_fallback,
    random_uncertainty_driver,
)


# ---------------------------------------------------------------------------
# Lagged covariance primitive
# ---------------------------------------------------------------------------

def test_lagged_cov_lag_zero_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    y = rng.normal(0, 1, 5000) + 0.3 * x
    expected = float(np.cov(x, y, ddof=0)[0, 1])
    # Match the population covariance (ddof=0) used in the implementation.
    assert _lagged_cov(x, y, 0) == pytest.approx(expected, rel=1e-6)


def test_lagged_cov_symmetry_for_autocov():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 2000)
    # γ(x,x,k) is symmetric in k for an auto-covariance.
    assert _lagged_cov(x, x, 5) == pytest.approx(_lagged_cov(x, x, -5), rel=1e-9)


def test_lagged_cov_handles_nan():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    y = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    out = _lagged_cov(x, y, 0)
    # Drop the NaN pair; remaining is exactly 2*x relationship.
    assert math.isfinite(out)
    assert out > 0


def test_lagged_cov_too_small_returns_nan():
    x = np.array([1.0])
    y = np.array([2.0])
    assert math.isnan(_lagged_cov(x, y, 0))


# ---------------------------------------------------------------------------
# ITS
# ---------------------------------------------------------------------------

def test_its_zero_signal_returns_nan():
    w = np.zeros(2000)
    s = np.ones(2000)
    assert math.isnan(_integral_turbulence_scale(w, s, 100, 0.1, "cross_e"))


def test_its_white_noise_short():
    """For nearly white correlated noise, ITS should be small but finite."""
    rng = np.random.default_rng(42)
    n = 4000
    w = rng.normal(0, 1, n)
    s = 0.3 * w + rng.normal(0, 1, n)
    its = _integral_turbulence_scale(w, s, 100, 0.1, "cross_e")
    assert math.isfinite(its)
    assert 0 < its < 5.0  # seconds


def test_its_method_full_integral_larger_than_cross_e():
    """``full_integral`` accumulates more lags → can only be ≥ ``cross_e``."""
    rng = np.random.default_rng(43)
    n = 4000
    s = rng.normal(0, 1, n)
    w = 0.5 * s + rng.normal(0, 1, n)
    its_e = _integral_turbulence_scale(w, s, 200, 0.1, "cross_e")
    its_full = _integral_turbulence_scale(w, s, 200, 0.1, "full_integral")
    assert math.isfinite(its_e) and math.isfinite(its_full)
    assert its_full >= its_e - 1e-9


# ---------------------------------------------------------------------------
# F&S 2001
# ---------------------------------------------------------------------------

def test_finkelstein_sims_invalid_inputs_return_nan():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, 200)
    s = rng.normal(0, 1, 200)
    assert math.isnan(_finkelstein_sims(w, s, float("nan"), 10.0))
    assert math.isnan(_finkelstein_sims(w, s, -1.0, 10.0))
    assert math.isnan(_finkelstein_sims(w, s, 1.0, 0.0))


def test_finkelstein_sims_uncorrelated_signal_yields_finite_ru():
    rng = np.random.default_rng(7)
    n = 6000
    w = rng.normal(0, 1, n)
    s = rng.normal(0, 1, n)
    ru = _finkelstein_sims(w, s, its_sec=2.0, freq_hz=10.0)
    assert math.isfinite(ru)
    assert ru > 0  # uncertainty is non-negative; non-zero on noisy data


def test_finkelstein_sims_increases_with_signal_variance():
    """All else equal, doubling the scalar variance should ~double ru on cov."""
    rng = np.random.default_rng(11)
    n = 6000
    w = rng.normal(0, 1, n)
    s_lo = rng.normal(0, 1, n)
    rng2 = np.random.default_rng(11)
    rng2.standard_normal(n)  # advance state to match
    s_hi = 2.0 * s_lo
    ru_lo = _finkelstein_sims(w, s_lo, its_sec=2.0, freq_hz=10.0)
    ru_hi = _finkelstein_sims(w, s_hi, its_sec=2.0, freq_hz=10.0)
    assert ru_hi > ru_lo
    # Coarse ratio check: doubling σ_s should roughly double σ_RE on cov(w,s).
    assert ru_hi / ru_lo == pytest.approx(2.0, abs=0.5)


# ---------------------------------------------------------------------------
# Wyngaard fallback
# ---------------------------------------------------------------------------

def test_wyngaard_fallback_basic():
    n = 2000
    df = pd.DataFrame({"U@A": np.full(n, 3.0)})
    md = {"z": {"A": 6.0}, "d": 0.0}
    its_fb = _wyngaard_fallback(df, "A", md, "U@A")
    assert its_fb == pytest.approx(2.0, abs=1e-6)  # 6 m / 3 m/s = 2 s


def test_wyngaard_fallback_zero_wind_returns_none():
    n = 1000
    df = pd.DataFrame({"U@A": np.zeros(n)})
    md = {"z": {"A": 6.0}, "d": 0.0}
    assert _wyngaard_fallback(df, "A", md, "U@A") is None


# ---------------------------------------------------------------------------
# Driver — end-to-end with a synthetic slot
# ---------------------------------------------------------------------------

def _synthetic_slot(n=6000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    u = 3.0 + rng.normal(0, 0.5, n)
    v = rng.normal(0, 0.3, n)
    w = rng.normal(0, 0.2, n)
    t = 293.0 + rng.normal(0, 0.5, n) + 0.1 * w
    co2 = 400e-6 + rng.normal(0, 1e-6, n) - 0.5e-6 * w
    h2o = 10e-3 + rng.normal(0, 5e-5, n) + 1e-5 * w
    df = pd.DataFrame({
        "U@A": u, "V@A": v, "W@A": w, "T_SONIC@A": t,
        "CO2_MIXING_RATIO@B": co2, "H2O_MIXING_RATIO@B": h2o,
    })
    df.attrs["sa_handle"] = "A"
    df.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}
    df.attrs["vid_inst_map"] = {c: c.split("@", 1)[1] for c in df.columns}
    df.attrs["vid_type_map"] = {
        "U@A": "anemometer", "V@A": "anemometer", "W@A": "anemometer",
        "T_SONIC@A": "anemometer",
        "CO2_MIXING_RATIO@B": "gas_analyzer",
        "H2O_MIXING_RATIO@B": "gas_analyzer",
    }
    return df


def test_driver_none_is_noop():
    df = _synthetic_slot()
    res = SonicResults(anemometer_id="A")
    md = {"Site": {"sampling_frequency": 10}, "z": {"A": 3.0}, "d": 0.0}
    cfg = {"flux_computation.random_uncertainty": "none"}
    cfg, md, df, res = random_uncertainty_driver(cfg, md, df, res)
    assert all(not str(k).startswith("rand_uncer.") for k in res.raw)


def test_driver_emits_expected_keys():
    df = _synthetic_slot()
    res = SonicResults(anemometer_id="A")
    md = {"Site": {"sampling_frequency": 10}, "z": {"A": 3.0}, "d": 0.0}
    cfg = {
        "flux_computation.random_uncertainty": "finkelstein_sims_01",
        "flux_computation.random_uncertainty.tlag_max_sec": 5.0,
    }
    cfg, md, df, res = random_uncertainty_driver(cfg, md, df, res)
    # Expect cov-RU keys for each flux in the synthetic slot.
    for flux in ("TAU", "H", "FC", "FH2O"):
        cov_key = f"rand_uncer.cov.{flux}"
        its_key = f"rand_uncer.its.{flux}"
        assert cov_key in res.raw, f"missing {cov_key}"
        v = res.raw[cov_key]
        v_mag = getattr(v, "magnitude", v)
        assert math.isfinite(float(v_mag))
        assert float(v_mag) > 0
        assert its_key in res.raw


def test_driver_handles_unknown_method_gracefully():
    df = _synthetic_slot()
    res = SonicResults(anemometer_id="A")
    md = {"Site": {"sampling_frequency": 10}, "z": {"A": 3.0}, "d": 0.0}
    cfg = {"flux_computation.random_uncertainty": "garbage_method"}
    cfg, md, df, res = random_uncertainty_driver(cfg, md, df, res)
    assert all(not str(k).startswith("rand_uncer.") for k in res.raw)


# ---------------------------------------------------------------------------
# Output-side scaling — derive_random_uncertainty
# ---------------------------------------------------------------------------

def test_ideal_gas_dry_molar_density_uses_PA_minus_e():
    out = {"PA_USED": 101325.0, "TA_USED": 293.15,
           "VAPOR_PARTIAL_PRESSURE": 1500.0}
    rho = _ideal_gas_dry_molar_density(out)
    expected = (101325.0 - 1500.0) / (RU * 293.15)
    assert rho == pytest.approx(expected)


def test_derive_random_uncertainty_scaling():
    """ru_TAU scales by AIR_DENSITY; ru_H by AIR_RHO_CP; gas RU by ρ_d."""
    out = {
        "AIR_DENSITY": 1.2,
        "AIR_RHO_CP": 1200.0,
        "PA_USED": 101325.0,
        "TA_USED": 293.15,
        "VAPOR_PARTIAL_PRESSURE": 1500.0,
        "SPECIFIC_HEAT_EVAP": 2.45e6,
        "rand_uncer.cov.TAU": 0.01,           # m²/s²
        "rand_uncer.cov.H": 0.005,            # (m/s)·K
        "rand_uncer.cov.FC": 1e-9,            # (m/s)·(mol/mol)
        "rand_uncer.cov.FH2O": 1e-7,          # (m/s)·(mol/mol)
    }
    derived = derive_random_uncertainty(out)
    assert derived["TAU_RANDUNC_HF"] == pytest.approx(0.01 * 1.2)
    assert derived["H_RANDUNC_HF"] == pytest.approx(0.005 * 1200.0)
    rho_d = (101325.0 - 1500.0) / (RU * 293.15)
    assert derived["FC_RANDUNC_HF"] == pytest.approx(1e-9 * rho_d)
    assert derived["FH2O_RANDUNC_HF"] == pytest.approx(1e-7 * rho_d)
    fh2o_ru_si = 1e-7 * rho_d
    assert derived["LE_RANDUNC_HF"] == pytest.approx(fh2o_ru_si * MW["H2O"] * 2.45e6)
    expected_et = fh2o_ru_si * MW["H2O"] / RHO_WATER * 3600.0 * 1000.0
    assert derived["ET_RANDUNC_HF"] == pytest.approx(expected_et)


def test_derive_random_uncertainty_missing_inputs_skip_gracefully():
    out = {"rand_uncer.cov.TAU": 0.01}  # no AIR_DENSITY → skipped
    derived = derive_random_uncertainty(out)
    assert "TAU_RANDUNC_HF" not in derived

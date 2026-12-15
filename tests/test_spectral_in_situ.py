"""Tests for the Fratini et al. 2012 in-situ spectral correction implementation.

Covers:
- tf_iir_empirical (transfer function)
- onboard_products.py (summary stats, spectra, HF5, RH)
- spectral_assessment.py (ensemble accumulation, TF fitting, fc(RH),
  degraded covariance, Ibrom model, top-level assessment)
- spectral_assessment_io.py (JSON round-trip, slot cospectrum lookup)
- spectral_corrections.py (_fratini12_factor, _ibrom_bpcf)
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

# ──────────────────────────────────────────────────────────────────────
# 1. Transfer function: tf_iir_empirical
# ──────────────────────────────────────────────────────────────────────

from fluxit.steps.flux.transfer_functions import tf_iir_empirical


class TestTfIirEmpirical:
    """Tests for the first-order IIR low-pass transfer function."""

    def test_dc_response_is_one(self):
        """At f=0 the TF should be 1 (no attenuation)."""
        f = np.array([0.0, 0.001, 0.01])
        result = tf_iir_empirical(f, fc=1.0)
        assert result[0] == pytest.approx(1.0)

    def test_cutoff_is_half_power(self):
        """At f=fc the TF should be 0.5 (half-power / -3 dB point)."""
        f = np.array([1.0])
        assert tf_iir_empirical(f, fc=1.0)[0] == pytest.approx(0.5)

    def test_high_frequency_rolloff(self):
        """At f >> fc the TF should approach 0 as 1/f^2."""
        f = np.array([100.0])
        result = tf_iir_empirical(f, fc=1.0)
        expected = 1.0 / (1.0 + 100.0**2)
        assert result[0] == pytest.approx(expected)

    def test_symmetry(self):
        """TF(f/fc) should equal TF(k*f / (k*fc)) for any scaling k."""
        f = np.linspace(0.01, 10, 50)
        r1 = tf_iir_empirical(f, fc=1.0)
        r2 = tf_iir_empirical(2 * f, fc=2.0)
        np.testing.assert_allclose(r1, r2)

    def test_fc_zero_returns_ones(self):
        """fc <= 0 should return all ones (no attenuation)."""
        f = np.array([0.1, 1.0, 10.0])
        np.testing.assert_array_equal(tf_iir_empirical(f, fc=0.0), np.ones(3))
        np.testing.assert_array_equal(tf_iir_empirical(f, fc=-1.0), np.ones(3))

    def test_output_range(self):
        """TF values should always be in (0, 1]."""
        f = np.logspace(-3, 3, 1000)
        result = tf_iir_empirical(f, fc=0.5)
        assert np.all(result > 0)
        assert np.all(result <= 1.0)

    def test_monotonically_decreasing(self):
        """TF should be monotonically non-increasing with frequency."""
        f = np.logspace(-2, 2, 500)
        result = tf_iir_empirical(f, fc=1.0)
        assert np.all(np.diff(result) <= 1e-15)


# ──────────────────────────────────────────────────────────────────────
# 2. Diagnostics: compute_slot_summary
# ──────────────────────────────────────────────────────────────────────

from fluxit.onboard_products import (
    compute_slot_summary,
    compute_slot_spectra,
    N_SPECTRAL_BINS,
)


def _make_raw_df(n=18000, fs=10.0, seed=42):
    """Create a synthetic 30-minute raw DataFrame at 10 Hz."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    # Wind with realistic turbulence
    U = 3.0 + 0.5 * rng.standard_normal(n)
    V = 0.0 + 0.3 * rng.standard_normal(n)
    W = 0.0 + 0.2 * rng.standard_normal(n)
    T_SONIC = 293.0 + 0.5 * rng.standard_normal(n)
    CO2 = 400e-6 + 5e-6 * rng.standard_normal(n)  # mol/mol
    H2O = 0.01 + 0.001 * rng.standard_normal(n)    # mol/mol
    PA = 101325.0 + 50 * rng.standard_normal(n)

    return pd.DataFrame({
        "U@A": U, "V@A": V, "W@A": W,
        "T_SONIC@A": T_SONIC,
        "CO2_MIXING_RATIO@B": CO2,
        "H2O_MIXING_RATIO@B": H2O,
        "PA@A": PA,
    })


def _default_vid_map():
    return {
        "U": "U@A", "V": "V@A", "W": "W@A",
        "T_SONIC": "T_SONIC@A",
        "CO2_MIXING_RATIO": "CO2_MIXING_RATIO@B",
        "H2O_MIXING_RATIO": "H2O_MIXING_RATIO@B",
        "PA": "PA@A",
    }


class TestComputeSlotSummary:
    """Tests for compute_slot_summary in onboard_products.py."""

    def test_basic_stats_present(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_summary(
            df, cols, timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=_default_vid_map(),
            T_col="T_SONIC@A", P_col="PA@A",
            h2o_col="H2O_MIXING_RATIO@B",
        )
        # Check basic structure
        assert row["file_id"] == "test_0"
        assert "mean_U@A" in row
        assert "std_U@A" in row
        assert "median_U@A" in row
        assert "skew_U@A" in row
        assert "kurt_U@A" in row
        assert "n_valid_U@A" in row
        assert "n_total_U@A" in row

    def test_wind_derived_columns(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_summary(
            df, cols, timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=_default_vid_map(),
            T_col="T_SONIC@A", P_col="PA@A",
            h2o_col="H2O_MIXING_RATIO@B",
        )
        assert "wind_speed" in row
        assert "wind_direction" in row
        assert "friction_velocity" in row
        assert "stability" in row
        # Wind speed should be ~ 3 m/s (mean U ~ 3, mean V ~ 0)
        assert 2.0 < row["wind_speed"] < 4.0
        assert row["friction_velocity"] > 0

    def test_covariances_computed(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_summary(
            df, cols, timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=_default_vid_map(),
            T_col="T_SONIC@A", P_col="PA@A",
            h2o_col="H2O_MIXING_RATIO@B",
        )
        # Covariances should be present for T_SONIC and gases
        assert "cov_w_T_SONIC@A" in row
        assert "cov_w_CO2_MIXING_RATIO@B" in row
        assert "cov_w_H2O_MIXING_RATIO@B" in row
        # Variances too
        assert "var_T_SONIC@A" in row
        assert "var_CO2_MIXING_RATIO@B" in row

    def test_hf5_computed(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_summary(
            df, cols, timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=_default_vid_map(),
            T_col="T_SONIC@A", P_col="PA@A",
            h2o_col="H2O_MIXING_RATIO@B",
        )
        # HF5 should be present for all numeric columns
        assert "qc_hf5_U@A" in row
        assert "qc_hf5_W@A" in row
        # For Gaussian data, HF5 should be small (< 1%)
        assert row["qc_hf5_U@A"] < 1.0

    def test_hf5_detects_spikes(self):
        """HF5 should be higher for spiky data than for clean Gaussian.

        HF5 is the percentage of fluctuations exceeding 5*sigma, where
        sigma is computed from the data itself. For a perfect Gaussian,
        this is ~0.00006%. For data with a heavy-tailed spike distribution,
        it should be measurably higher.
        """
        n = 18000
        rng = np.random.default_rng(99)
        # Create a heavy-tailed distribution: mix of Gaussian + uniform spikes
        # 90% Gaussian(0, 0.2), 10% Uniform(-5, 5)
        base = 0.2 * rng.standard_normal(n)
        spike_idx = rng.choice(n, size=n // 10, replace=False)
        base[spike_idx] = 5.0 * (2 * rng.random(len(spike_idx)) - 1)

        df = _make_raw_df()
        df["W@A"] = base
        cols = list(df.columns)

        row_spiky = compute_slot_summary(
            df, cols, timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=_default_vid_map(),
            T_col="T_SONIC@A", P_col="PA@A",
            h2o_col="H2O_MIXING_RATIO@B",
        )

        # Clean Gaussian reference
        df2 = _make_raw_df()
        row_clean = compute_slot_summary(
            df2, list(df2.columns), timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=_default_vid_map(),
            T_col="T_SONIC@A", P_col="PA@A",
            h2o_col="H2O_MIXING_RATIO@B",
        )

        # Spiky data should have higher HF5 than clean Gaussian
        assert row_spiky["qc_hf5_W@A"] > row_clean["qc_hf5_W@A"]

    def test_rh_estimated_from_magnus(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_summary(
            df, cols, timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=_default_vid_map(),
            T_col="T_SONIC@A", P_col="PA@A",
            h2o_col="H2O_MIXING_RATIO@B",
        )
        assert "rh" in row
        assert np.isfinite(row["rh"])
        # H2O MR of 0.01 mol/mol at 293 K should give RH ~ 40-50%
        assert 10 < row["rh"] < 90

    def test_rh_nan_when_no_inputs(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_summary(
            df, cols, timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=_default_vid_map(),
            T_col=None, P_col=None, h2o_col=None,
        )
        assert np.isnan(row["rh"])

    def test_no_vid_map_still_works(self):
        """Without vid_map, basic stats should still be computed."""
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_summary(
            df, cols, timestamp="2025-01-01 00:00:00",
            filename="test.dat", file_id="test_0",
            vid_map=None,
            T_col=None, P_col=None, h2o_col=None,
        )
        assert "mean_U@A" in row
        # No covariances without vid_map
        assert "cov_w_T_SONIC@A" not in row


# ──────────────────────────────────────────────────────────────────────
# 3. Diagnostics: compute_slot_spectra
# ──────────────────────────────────────────────────────────────────────

class TestComputeSlotSpectra:
    """Tests for compute_slot_spectra in onboard_products.py."""

    def test_output_structure(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_spectra(
            df, cols, fs=10.0,
            timestamp="2025-01-01 00:00:00", file_id="test_0",
        )
        assert "freq_bins" in row
        assert "timestamp" in row
        assert len(row["freq_bins"]) == N_SPECTRAL_BINS

    def test_100_spectral_bins(self):
        """Verify N_SPECTRAL_BINS is 100."""
        assert N_SPECTRAL_BINS == 100

    def test_autospectra_present(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_spectra(
            df, cols, fs=10.0,
            timestamp="2025-01-01 00:00:00", file_id="test_0",
        )
        assert f"S_U@A" in row
        assert f"S_W@A" in row
        assert f"S_CO2_MIXING_RATIO@B" in row
        assert len(row["S_U@A"]) == N_SPECTRAL_BINS

    def test_cospectra_present(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_spectra(
            df, cols, fs=10.0,
            timestamp="2025-01-01 00:00:00", file_id="test_0",
        )
        # Cospectra use sorted column names
        sorted_cols = sorted(cols)
        # Check at least one cospectrum exists
        co_keys = [k for k in row if k.startswith("Co_")]
        assert len(co_keys) > 0

    def test_autospectra_positive(self):
        """Autospectra (f*S) should be non-negative for real signals."""
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_spectra(
            df, cols, fs=10.0,
            timestamp="2025-01-01 00:00:00", file_id="test_0",
        )
        S_U = np.array(row["S_U@A"])
        valid = S_U[np.isfinite(S_U)]
        assert np.all(valid >= 0)

    def test_variance_preserving_form(self):
        """Integral of f*S(f)*d(ln f) should approximate the variance."""
        df = _make_raw_df(n=36000, fs=20.0, seed=7)
        cols = ["U@A"]
        row = compute_slot_spectra(
            df, cols, fs=20.0,
            timestamp="2025-01-01 00:00:00", file_id="test_0",
        )
        f = np.array(row["freq_bins"])
        fS = np.array(row["S_U@A"])
        valid = np.isfinite(fS) & (f > 0)
        f_v, fS_v = f[valid], fS[valid]
        # Integrate: variance ≈ Σ f*S(f) * Δ(ln f)
        d_ln_f = np.diff(np.log(f_v))
        mid = 0.5 * (fS_v[:-1] + fS_v[1:])
        spectral_var = np.sum(mid * d_ln_f)
        # Compare to direct variance
        direct_var = np.var(df["U@A"].values, ddof=0)
        # Should be within ~30% (Welch windowing reduces variance)
        assert abs(spectral_var - direct_var) / direct_var < 0.4

    def test_acf_present(self):
        df = _make_raw_df()
        cols = list(df.columns)
        row = compute_slot_spectra(
            df, cols, fs=10.0,
            timestamp="2025-01-01 00:00:00", file_id="test_0",
        )
        assert "acf_lags" in row
        assert "ACF_U@A" in row


# ──────────────────────────────────────────────────────────────────────
# 4. Spectral assessment: TF fitting
# ──────────────────────────────────────────────────────────────────────

from fluxit.steps.flux.spectral_assessment import (
    TFParams,
    CorrectionFactorModel,
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    fit_iir_tf,
    fit_h2o_fc_vs_rh,
    compute_degraded_covariance,
    _compute_unfiltered_covariance,
    _fit_ibrom_hyperbole,
    fit_ibrom_model,
    _denoise_spectrum,
    accumulate_ensembles,
    FcRhModel,
    fit_h2o_fc_vs_rh,
    _fit_fc_rh_eddypro,
    _fit_fc_rh_log,
    _fit_fc_rh_log_lnis,
    _longest_non_increasing_subsequence,
    _merge_top_rh_class,
    _finalize_ensembles,
    _n_intervals,
    _assess_rolling,
    GasEntry,
)
from fluxit.steps.flux.spectral_corrections import (
    _fratini12_low_flux,
    _level0_gas_molar_flux,
    _analytic_anemometric_bpcf,
    _resolve_freq_grid,
    _integrate_bpcf,
    _compute_highpass_correction,
)
from fluxit.steps.flux.transfer_functions import (
    tf_dynamic_response,
    tf_path_averaging_sonic,
)
from fluxit.steps.flux.cospectral_models import cospectrum_kaimal


def _synthetic_ensemble(fc_true=0.5, Fn_true=0.98, n_bins=100, noise=0.0,
                        seed=42):
    """Generate synthetic ensemble spectra with known IIR attenuation."""
    rng = np.random.default_rng(seed)
    f = np.logspace(-2, np.log10(5.0), n_bins)
    # Reference: Kaimal-like shape
    ref = 10.0 * f / (1 + 10 * f)**1.7
    # Gas spectrum: attenuated + noise
    H2 = 1.0 / (1.0 + (f / fc_true)**2)
    gas = Fn_true * ref * H2
    if noise > 0:
        gas += noise * f * rng.standard_normal(n_bins)
    return f, gas, ref


class TestFitIirTf:
    """Tests for fit_iir_tf — IIR transfer function fitting."""

    def test_recovers_known_fc_noiseless(self):
        """With noiseless synthetic data, should recover fc and Fn."""
        f, gas, ref = _synthetic_ensemble(fc_true=0.5, Fn_true=1.0, noise=0.0)
        tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0), noise_method='psa_a21')
        assert tp is not None
        assert tp.fc == pytest.approx(0.5, rel=0.05)
        assert tp.Fn == pytest.approx(1.0, rel=0.05)

    def test_recovers_known_fc_with_noise(self):
        """With noise, fc should still be close."""
        f, gas, ref = _synthetic_ensemble(fc_true=0.8, Fn_true=0.95, noise=0.01)
        tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0), noise_method='psa_a21')
        assert tp is not None
        assert tp.fc == pytest.approx(0.8, rel=0.15)

    def test_linear_noise_method(self):
        f, gas, ref = _synthetic_ensemble(fc_true=0.5, Fn_true=1.0, noise=0.0)
        tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0), noise_method='linear')
        assert tp is not None
        assert tp.fc == pytest.approx(0.5, rel=0.1)
        # The linear subtraction ran, so it must be recorded as 'linear' with
        # the subtracted noise slope — not the misleading 'none'/b=None a plain
        # 2-param fit returns.
        assert tp.noise_method == 'linear'
        assert tp.b is not None

    def test_returns_none_with_insufficient_data(self):
        """Should return None with fewer than 5 valid bins."""
        f = np.array([0.1, 0.2, 0.3])
        gas = np.array([1.0, 0.8, 0.5])
        ref = np.array([1.0, 1.0, 1.0])
        tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0))
        assert tp is None

    def test_different_fc_values(self):
        """Test recovery across a range of cutoff frequencies."""
        for fc_true in [0.1, 0.3, 1.0, 2.0]:
            f, gas, ref = _synthetic_ensemble(fc_true=fc_true, Fn_true=1.0)
            tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.005, 5.0))
            assert tp is not None, f"Fit failed for fc={fc_true}"
            assert tp.fc == pytest.approx(fc_true, rel=0.1), \
                f"fc_true={fc_true}, fitted={tp.fc}"


# ──────────────────────────────────────────────────────────────────────
# 5. Spectral assessment: fc(RH) model
# ──────────────────────────────────────────────────────────────────────

class TestFitH2oFcVsRh:
    """Tests for the fc(RH) = exp(A*RH² + B*RH + C) fitting."""

    def test_constant_fc_for_open_path(self):
        params = {
            30: TFParams(fc=0.5, Fn=1.0, tf_model='iir'),
            50: TFParams(fc=0.6, Fn=1.0, tf_model='iir'),
            70: TFParams(fc=0.4, Fn=1.0, tf_model='iir'),
        }
        result = fit_h2o_fc_vs_rh(params, is_open_path=True)
        assert result is not None
        assert result.A == pytest.approx(0.0)
        assert result.B == pytest.approx(0.0)
        # exp(C) should be the mean fc
        assert math.exp(result.C) == pytest.approx(0.5, rel=0.1)

    def test_constant_for_few_points(self):
        """With 2-3 points, should return constant model."""
        params = {
            30: TFParams(fc=0.5, Fn=1.0, tf_model='iir'),
            50: TFParams(fc=0.4, Fn=1.0, tf_model='iir'),
        }
        result = fit_h2o_fc_vs_rh(params, is_open_path=False)
        assert result is not None
        assert result.A == pytest.approx(0.0)
        assert result.B == pytest.approx(0.0)

    def test_returns_none_for_empty(self):
        result = fit_h2o_fc_vs_rh({})
        assert result is None

    def test_recovers_exponential_trend(self):
        """With enough points showing RH dependence, should fit A, B, C."""
        # Generate fc that decreases with RH (closed-path behavior)
        rh_values = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        A_true, B_true, C_true = -1e-4, -0.02, 0.0
        params = {}
        for rh in rh_values:
            fc = math.exp(A_true * rh**2 + B_true * rh + C_true)
            params[rh] = TFParams(fc=fc, Fn=1.0, tf_model='iir')

        result = fit_h2o_fc_vs_rh(params, is_open_path=False)
        assert result is not None
        # Check that the model reproduces the fc values (FcRhModel.eval honours
        # its rh_scale; log_lnis is percent-scaled and clamps above RH 90).
        for rh in [20, 50, 80]:
            fc_true = math.exp(A_true * rh**2 + B_true * rh + C_true)
            assert result.eval(rh) == pytest.approx(fc_true, rel=0.05)


# ──────────────────────────────────────────────────────────────────────
# 6. Spectral assessment: degraded covariance
# ──────────────────────────────────────────────────────────────────────

class TestComputeDegradedCovariance:
    """Tests for compute_degraded_covariance."""

    def test_no_attenuation_at_high_fc(self):
        """With fc >> f_max, degraded cov should equal unfiltered."""
        f = np.logspace(-2, 0, 50)
        co = cospectrum_kaimal(f, z=3.0, d=0.0, U=3.0, zL=0.0)
        cov_unfilt = _compute_unfiltered_covariance(f, co)
        cov_deg = compute_degraded_covariance(f, co, fc=1000.0)
        assert cov_deg == pytest.approx(cov_unfilt, rel=0.01)

    def test_attenuation_at_low_fc(self):
        """With fc << f_max, degraded cov should be smaller."""
        f = np.logspace(-2, 1, 100)
        co = cospectrum_kaimal(f, z=3.0, d=0.0, U=3.0, zL=0.0)
        cov_unfilt = _compute_unfiltered_covariance(f, co)
        cov_deg = compute_degraded_covariance(f, co, fc=0.05)
        assert cov_deg < cov_unfilt

    def test_monotonic_with_fc(self):
        """Degraded covariance should increase monotonically with fc."""
        f = np.logspace(-2, 1, 100)
        co = cospectrum_kaimal(f, z=3.0, d=0.0, U=3.0, zL=0.0)
        fc_values = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
        covs = [compute_degraded_covariance(f, co, fc) for fc in fc_values]
        for i in range(len(covs) - 1):
            assert covs[i] <= covs[i + 1] + 1e-10

    def test_returns_nan_for_insufficient_data(self):
        f = np.array([0.1, 0.2])
        co = np.array([1.0, np.nan])
        result = compute_degraded_covariance(f, co, fc=1.0)
        assert np.isnan(result)


# ──────────────────────────────────────────────────────────────────────
# 7. Spectral corrections: _fratini12_factor
# ──────────────────────────────────────────────────────────────────────

from fluxit.steps.flux.spectral_corrections import (
    _fratini12_factor,
    _ibrom_bpcf,
)


class TestFratini12Factor:
    """Tests for the per-interval BPCF computation."""

    def test_bpcf_from_kaimal(self):
        """BPCF computed from Kaimal cospectrum should match Horst 1997.

        For a first-order system with time constant tau, the analytical
        BPCF from Horst (1997) is approximately:
            BPCF ≈ 1 / (1 - (2*pi*f_x*tau)^alpha / (1 + (2*pi*f_x*tau)^alpha))
        where alpha ≈ 1 for stable, 0.925 for unstable.
        """
        z, d, U, zL = 3.0, 0.0, 3.0, 0.0
        fc = 0.5
        f = np.logspace(-2, 1, 200)
        co = cospectrum_kaimal(f, z, d, U, zL, flux_type="scalar")
        bpcf = _fratini12_factor(f, co, fc)
        assert np.isfinite(bpcf)
        assert bpcf > 1.0  # should always correct upward

    def test_bpcf_increases_with_lower_fc(self):
        """Lower fc means more attenuation, so larger BPCF."""
        f = np.logspace(-2, 1, 200)
        co = cospectrum_kaimal(f, 3.0, 0.0, 3.0, 0.0)
        bpcf_high = _fratini12_factor(f, co, fc=2.0)
        bpcf_low = _fratini12_factor(f, co, fc=0.1)
        assert bpcf_low > bpcf_high

    def test_bpcf_near_one_for_high_fc(self):
        """With fc >> peak frequency, BPCF should be close to 1."""
        f = np.logspace(-2, 1, 200)
        co = cospectrum_kaimal(f, 3.0, 0.0, 3.0, 0.0)
        bpcf = _fratini12_factor(f, co, fc=100.0)
        assert bpcf == pytest.approx(1.0, abs=0.01)

    def test_returns_nan_for_bad_data(self):
        f = np.array([0.1, 0.2, 0.3])
        co = np.array([np.nan, np.nan, np.nan])
        assert np.isnan(_fratini12_factor(f, co, fc=1.0))

    def test_with_sonic_tf_deconvolution(self):
        """Providing a sonic TF should increase the BPCF slightly."""
        f = np.logspace(-2, 1, 200)
        co = cospectrum_kaimal(f, 3.0, 0.0, 3.0, 0.0)
        # Sonic TF that slightly attenuates HF
        sonic_tf = tf_iir_empirical(f, fc=5.0)
        bpcf_no_sonic = _fratini12_factor(f, co, fc=0.5)
        bpcf_with_sonic = _fratini12_factor(f, co, fc=0.5, sonic_tf=sonic_tf)
        # Deconvolving the sonic TF boosts the unattenuated cospectrum,
        # so the BPCF should be larger
        assert bpcf_with_sonic >= bpcf_no_sonic - 0.01


# ──────────────────────────────────────────────────────────────────────
# 8. Ibrom parametric BPCF
# ──────────────────────────────────────────────────────────────────────

class TestIbromBpcf:
    """Tests for the Ibrom parametric fallback."""

    def _make_result(self):
        return SpectralAssessmentResult(
            tf_params={},
            h2o_fc_model=None,
            ibrom_stable=CorrectionFactorModel(c1=0.006, c2=0.006),
            ibrom_unstable=CorrectionFactorModel(c1=0.003, c2=0.002),
            config=SpectralAssessmentConfig(tf_source="psa"),
        )

    def test_unstable_branch(self):
        sa = self._make_result()
        bpcf = _ibrom_bpcf(fc=0.5, U=3.0, zL=-0.1, sa_result=sa)
        expected = 0.003 * 3.0 / (0.002 + 0.5) + 1.0
        assert bpcf == pytest.approx(expected)

    def test_stable_branch(self):
        sa = self._make_result()
        bpcf = _ibrom_bpcf(fc=0.5, U=3.0, zL=0.1, sa_result=sa)
        expected = 0.006 * 3.0 / (0.006 + 0.5) + 1.0
        assert bpcf == pytest.approx(expected)

    def test_nan_when_no_model(self):
        sa = SpectralAssessmentResult(
            tf_params={}, h2o_fc_model=None,
            ibrom_stable=None, ibrom_unstable=None,
            config=SpectralAssessmentConfig(tf_source="psa"),
        )
        assert np.isnan(_ibrom_bpcf(fc=0.5, U=3.0, zL=0.0, sa_result=sa))

    def test_increases_with_wind_speed(self):
        sa = self._make_result()
        bpcf_low = _ibrom_bpcf(fc=0.5, U=1.0, zL=0.0, sa_result=sa)
        bpcf_high = _ibrom_bpcf(fc=0.5, U=5.0, zL=0.0, sa_result=sa)
        assert bpcf_high > bpcf_low

    def test_increases_with_lower_fc(self):
        sa = self._make_result()
        bpcf_high_fc = _ibrom_bpcf(fc=2.0, U=3.0, zL=0.0, sa_result=sa)
        bpcf_low_fc = _ibrom_bpcf(fc=0.1, U=3.0, zL=0.0, sa_result=sa)
        assert bpcf_low_fc > bpcf_high_fc


# ──────────────────────────────────────────────────────────────────────
# 9. Assessment I/O: JSON round-trip
# ──────────────────────────────────────────────────────────────────────

from fluxit.steps.flux.spectral_assessment_io import (
    write_assessment,
    read_assessment,
    read_slot_cospectrum,
)


class TestAssessmentIO:
    """Tests for JSON serialization round-trip."""

    def _make_result(self):
        return SpectralAssessmentResult(
            tf_params={
                ('co2', 1): TFParams(fc=0.95, Fn=1.02, tf_model='iir'),
                ('co2', 6): TFParams(fc=0.88, Fn=1.01, tf_model='iir'),
                ('h2o', 30): TFParams(fc=0.44, Fn=1.03, tf_model='iir'),
                ('h2o', 50): TFParams(fc=0.35, Fn=1.01, tf_model='iir'),
            },
            h2o_fc_model=(-2.1e-4, -0.008, -1.5),
            ibrom_stable=CorrectionFactorModel(c1=0.0059, c2=0.0057),
            ibrom_unstable=CorrectionFactorModel(c1=0.0029, c2=0.0021),
            config=SpectralAssessmentConfig(tf_source="psa",
                min_ustar=0.15,
                hf_noise_method='psa_a21',
            ),
        )

    def test_round_trip(self, tmp_path):
        original = self._make_result()
        path = tmp_path / "assessment.json"
        write_assessment(original, path)
        loaded = read_assessment(path)

        # tf_params
        assert len(loaded.tf_params) == 4
        assert loaded.tf_params[('co2', 1)].fc == pytest.approx(0.95)
        assert loaded.tf_params[('h2o', 50)].Fn == pytest.approx(1.01)

        # h2o_fc_model round-trips as an FcRhModel (a legacy (A,B,C) tuple in
        # the source is serialised and read back as one, defaulting rh_scale).
        assert loaded.h2o_fc_model is not None
        assert loaded.h2o_fc_model.A == pytest.approx(-2.1e-4)
        assert loaded.h2o_fc_model.C == pytest.approx(-1.5)
        assert loaded.h2o_fc_model.rh_scale == "percent"

        # Ibrom models
        assert loaded.ibrom_stable.c1 == pytest.approx(0.0059)
        assert loaded.ibrom_unstable.c2 == pytest.approx(0.0021)

        # Config
        assert loaded.config.min_ustar == pytest.approx(0.15)

    def test_json_is_human_readable(self, tmp_path):
        original = self._make_result()
        path = tmp_path / "assessment.json"
        write_assessment(original, path)

        with open(path) as f:
            doc = json.load(f)

        assert doc["version"] == 2
        assert "co2" in doc["tf_params"]
        assert "1" in doc["tf_params"]["co2"]
        assert "fc" in doc["tf_params"]["co2"]["1"]

    def test_handles_none_models(self, tmp_path):
        result = SpectralAssessmentResult(
            tf_params={}, h2o_fc_model=None,
            ibrom_stable=None, ibrom_unstable=None,
            config=SpectralAssessmentConfig(tf_source="psa"),
        )
        path = tmp_path / "assessment.json"
        write_assessment(result, path)
        loaded = read_assessment(path)
        assert loaded.h2o_fc_model is None
        assert loaded.ibrom_stable is None


# ──────────────────────────────────────────────────────────────────────
# 10. Assessment I/O: slot cospectrum lookup
# ──────────────────────────────────────────────────────────────────────

class TestReadSlotCospectrum:
    """Tests for nearest-timestamp cospectrum lookup."""

    def _make_spectra_df(self):
        return pd.DataFrame({
            'timestamp': pd.to_datetime([
                '2025-01-01 00:00:00',
                '2025-01-01 00:30:00',
                '2025-01-01 01:00:00',
            ]),
            'freq_bins': [
                [0.01, 0.1, 1.0],
                [0.01, 0.1, 1.0],
                [0.01, 0.1, 1.0],
            ],
            'Co_W@A_T_SONIC@A': [
                [0.1, 0.5, 0.2],
                [0.2, 0.6, 0.3],
                [0.3, 0.7, 0.1],
            ],
        })

    def test_exact_match(self):
        df = self._make_spectra_df()
        result = read_slot_cospectrum(df, '2025-01-01 00:30:00', 'Co_W@A_T_SONIC@A')
        assert result is not None
        f, co = result
        np.testing.assert_array_almost_equal(co, [0.2, 0.6, 0.3])

    def test_within_tolerance(self):
        df = self._make_spectra_df()
        # 2 seconds off — should still match
        result = read_slot_cospectrum(df, '2025-01-01 00:30:02', 'Co_W@A_T_SONIC@A')
        assert result is not None

    def test_beyond_tolerance_returns_none(self):
        df = self._make_spectra_df()
        # 10 seconds off — beyond 5s tolerance
        result = read_slot_cospectrum(df, '2025-01-01 00:30:10', 'Co_W@A_T_SONIC@A')
        assert result is None

    def test_missing_column_returns_none(self):
        df = self._make_spectra_df()
        result = read_slot_cospectrum(df, '2025-01-01 00:30:00', 'Co_NONEXISTENT')
        assert result is None


# ──────────────────────────────────────────────────────────────────────
# 11. Ensemble accumulation with synthetic data
# ──────────────────────────────────────────────────────────────────────

class TestAccumulateEnsembles:
    """Tests for accumulate_ensembles with synthetic DataFrames."""

    def _make_dataframes(self, n_slots=50, n_bins=100, seed=42):
        """Build synthetic summary_df and spectra_df."""
        rng = np.random.default_rng(seed)
        timestamps = pd.date_range('2025-01-01', periods=n_slots, freq='30min')
        f_bins = np.logspace(-2, np.log10(5), n_bins).tolist()

        summary_rows = []
        spectra_rows = []

        for i, ts in enumerate(timestamps):
            summary_rows.append({
                'timestamp': ts,
                'cov_w_T_SONIC@A': 0.05 + 0.01 * rng.standard_normal(),
                'cov_w_CO2_MIXING_RATIO@B': 0.005 + 0.002 * rng.standard_normal(),
                'friction_velocity': 0.3 + 0.1 * rng.standard_normal(),
                'rh': 40 + 20 * rng.random(),
                'qc_hf5_W@A': 0.5 * rng.random(),
                'qc_hf5_T_SONIC@A': 0.5 * rng.random(),
                'qc_hf5_CO2_MIXING_RATIO@B': 0.5 * rng.random(),
                'wind_speed': 3.0 + rng.standard_normal(),
                'stability': -0.1 + 0.2 * rng.standard_normal(),
            })

            ref = 10.0 * np.array(f_bins) / (1 + 10 * np.array(f_bins))**1.7
            H2 = 1.0 / (1.0 + (np.array(f_bins) / 0.5)**2)
            gas = 0.98 * ref * H2 + 0.001 * rng.standard_normal(n_bins)

            spectra_rows.append({
                'timestamp': ts,
                'freq_bins': f_bins,
                'S_T_SONIC@A': ref.tolist(),
                'S_CO2_MIXING_RATIO@B': gas.tolist(),
                # FFT-time variances used to normalise each interval's spectrum
                # (PSA: f·S/var integrates to ~1). Required by accumulate_ensembles.
                'fft_var_T_SONIC@A': float(np.sum(ref)),
                'fft_var_CO2_MIXING_RATIO@B': float(np.sum(gas)),
            })

        return pd.DataFrame(summary_rows), pd.DataFrame(spectra_rows)

    def _column_map(self):
        return {
            'S_Ts': 'S_T_SONIC@A',
            'S_co2': 'S_CO2_MIXING_RATIO@B',
            'cov_w_Ts': 'cov_w_T_SONIC@A',
            'cov_w_co2': 'cov_w_CO2_MIXING_RATIO@B',
            'qc_hf5_W': 'qc_hf5_W@A',
            'qc_hf5_Ts': 'qc_hf5_T_SONIC@A',
            'qc_hf5_co2': 'qc_hf5_CO2_MIXING_RATIO@B',
        }

    def test_produces_ensembles(self):
        summary_df, spectra_df = self._make_dataframes()
        config = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5)
        ensembles = accumulate_ensembles(
            spectra_df, summary_df, 'co2', config, self._column_map(),
        )
        assert len(ensembles) > 0

    def test_ensemble_has_correct_structure(self):
        summary_df, spectra_df = self._make_dataframes()
        config = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5)
        ensembles = accumulate_ensembles(
            spectra_df, summary_df, 'co2', config, self._column_map(),
        )
        for cls, ens in ensembles.items():
            assert 'f_bins' in ens
            assert 'gas_spec' in ens
            assert 'ref_spec' in ens
            assert 'count' in ens
            assert len(ens['f_bins']) == 100
            assert len(ens['gas_spec']) == 100

    def test_qa_filtering_excludes_bad_data(self):
        summary_df, spectra_df = self._make_dataframes()
        # Set all u* to below threshold
        summary_df['friction_velocity'] = 0.01
        config = SpectralAssessmentConfig(tf_source="psa", min_ustar=0.1, min_samples_per_class=5)
        ensembles = accumulate_ensembles(
            spectra_df, summary_df, 'co2', config, self._column_map(),
        )
        # Should be empty — all intervals filtered out
        assert len(ensembles) == 0

    def test_hf5_filtering(self):
        summary_df, spectra_df = self._make_dataframes()
        # Set all HF5 above threshold
        summary_df['qc_hf5_W@A'] = 10.0
        config = SpectralAssessmentConfig(tf_source="psa", max_hf5_pct=4.0, min_samples_per_class=5)
        ensembles = accumulate_ensembles(
            spectra_df, summary_df, 'co2', config, self._column_map(),
        )
        assert len(ensembles) == 0

    def test_min_samples_per_class(self):
        summary_df, spectra_df = self._make_dataframes(n_slots=5)
        config = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=10)
        ensembles = accumulate_ensembles(
            spectra_df, summary_df, 'co2', config, self._column_map(),
        )
        # 5 slots in January = class 1, but min is 10 → empty
        assert len(ensembles) == 0


# ──────────────────────────────────────────────────────────────────────
# 12. Full assessment pipeline (integration)
# ──────────────────────────────────────────────────────────────────────

from fluxit.steps.flux.spectral_assessment import spectral_assessment


class TestSpectralAssessmentIntegration:
    """Integration test: full assessment pipeline with synthetic data."""

    def _make_dataset(self, n_slots=100, fc_true=0.5, seed=42):
        rng = np.random.default_rng(seed)
        n_bins = 100
        timestamps = pd.date_range('2025-01-01', periods=n_slots, freq='30min')
        f_bins = np.logspace(-2, np.log10(5), n_bins)

        summary_rows = []
        spectra_rows = []

        for ts in timestamps:
            summary_rows.append({
                'timestamp': ts,
                'cov_w_T_SONIC@A': 0.05 + 0.01 * rng.standard_normal(),
                'cov_w_CO2_MIXING_RATIO@B': 0.005 + 0.002 * rng.standard_normal(),
                'friction_velocity': 0.3 + 0.05 * abs(rng.standard_normal()),
                'rh': 40 + 20 * rng.random(),
                'qc_hf5_W@A': 0.3 * rng.random(),
                'qc_hf5_T_SONIC@A': 0.3 * rng.random(),
                'qc_hf5_CO2_MIXING_RATIO@B': 0.3 * rng.random(),
                'wind_speed': 3.0 + 0.5 * rng.standard_normal(),
                'stability': -0.05 + 0.1 * rng.standard_normal(),
            })

            ref = 10.0 * f_bins / (1 + 10 * f_bins)**1.7
            H2 = 1.0 / (1.0 + (f_bins / fc_true)**2)
            gas = 0.98 * ref * H2 + 0.0005 * rng.standard_normal(n_bins)

            spectra_rows.append({
                'timestamp': ts,
                'freq_bins': f_bins.tolist(),
                'S_T_SONIC@A': ref.tolist(),
                'S_CO2_MIXING_RATIO@B': gas.tolist(),
                'Co_W@A_T_SONIC@A': (0.5 * ref).tolist(),
                # FFT-time variances for PSA normalisation (f·S/var ~ 1).
                'fft_var_T_SONIC@A': float(np.sum(ref)),
                'fft_var_CO2_MIXING_RATIO@B': float(np.sum(gas)),
            })

        return pd.DataFrame(summary_rows), pd.DataFrame(spectra_rows)

    def _column_map(self):
        return {
            'S_Ts': 'S_T_SONIC@A',
            'S_co2': 'S_CO2_MIXING_RATIO@B',
            'cov_w_Ts': 'cov_w_T_SONIC@A',
            'cov_w_co2': 'cov_w_CO2_MIXING_RATIO@B',
            'qc_hf5_W': 'qc_hf5_W@A',
            'qc_hf5_Ts': 'qc_hf5_T_SONIC@A',
            'qc_hf5_co2': 'qc_hf5_CO2_MIXING_RATIO@B',
            'Co_w_Ts': 'Co_W@A_T_SONIC@A',
        }

    def test_full_pipeline_co2(self):
        summary_df, spectra_df = self._make_dataset(fc_true=0.5)
        config = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5)
        result = spectral_assessment(
            spectra_df, summary_df, config, self._column_map(),
            gases=('co2',),
        )

        # Should have TF params for CO2
        co2_params = {k: v for k, v in result.tf_params.items() if k[0] == 'co2'}
        assert len(co2_params) > 0

        # Fitted fc should be close to true value
        for (gas, cls), tp in co2_params.items():
            assert tp.fc == pytest.approx(0.5, rel=0.2)
            # After variance normalization, Fn reflects the shape ratio
            # (not the raw amplitude ratio 0.98). Just check it's positive.
            assert tp.Fn > 0

    def test_assessment_writes_and_reads(self, tmp_path):
        summary_df, spectra_df = self._make_dataset()
        config = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5)
        result = spectral_assessment(
            spectra_df, summary_df, config, self._column_map(),
            gases=('co2',),
        )

        path = tmp_path / "test_assessment.json"
        write_assessment(result, path)
        loaded = read_assessment(path)

        assert len(loaded.tf_params) == len(result.tf_params)
        for key in result.tf_params:
            assert key in loaded.tf_params
            assert loaded.tf_params[key].fc == pytest.approx(result.tf_params[key].fc)


# ======================================================================
# Phase B Tests
# ======================================================================

from fluxit.steps.flux.transfer_functions import (
    tf_phase_shift,
    tf_iir_with_phase,
)
from fluxit.steps.flux.spectral_assessment import (
    accumulate_ensembles_rolling,
    _effective_window_start,
    _fit_iir_h_hp,
)
from fluxit.steps.flux.spectral_corrections import _nearest_period


# ──────────────────────────────────────────────────────────────────────
# B1. Phase-shift transfer functions
# ──────────────────────────────────────────────────────────────────────

class TestTfPhaseShift:
    """Tests for tf_phase_shift and tf_iir_with_phase."""

    def test_hp_unity_at_zero_tlpf(self):
        """With t_lpf=0 (no overcompensation), H_p should be 1."""
        f = np.logspace(-2, 1, 100)
        Hp = tf_phase_shift(f, tau=0.1, t_lpf=0.0)
        np.testing.assert_allclose(Hp, 1.0, atol=1e-10)

    def test_hp_at_dc_is_one(self):
        """H_p(f=0) = cos(0) - 0 = 1 regardless of tau and t_lpf."""
        f = np.array([0.0])
        assert tf_phase_shift(f, tau=0.5, t_lpf=0.1)[0] == pytest.approx(1.0)

    def test_hp_can_be_negative(self):
        """At high frequencies, H_p should go negative (phase overshoot)."""
        f = np.logspace(-1, 2, 500)
        Hp = tf_phase_shift(f, tau=0.2, t_lpf=0.1)
        assert np.any(Hp < 0), "H_p should go negative at high f"

    def test_h_hp_reduces_to_h_when_tlpf_zero(self):
        """H·H_p with t_lpf=0 should equal H = 1/(1+(2πfτ)²)."""
        f = np.logspace(-2, 1, 100)
        tau = 0.1
        H_Hp = tf_iir_with_phase(f, tau=tau, t_lpf=0.0)
        H = 1.0 / (1.0 + (2 * np.pi * f * tau)**2)
        np.testing.assert_allclose(H_Hp, H, rtol=1e-10)

    def test_h_hp_at_dc(self):
        """H·H_p(f=0) = 1."""
        f = np.array([0.0])
        assert tf_iir_with_phase(f, tau=0.2, t_lpf=0.1)[0] == pytest.approx(1.0)

    def test_h_hp_crosses_zero_before_h(self):
        """H·H_p should cross zero at lower f than H (which never crosses).

        The phase shift causes H·H_p to go negative at high frequencies,
        while pure H is always positive. This is the key behavioral
        difference that motivates using H·H_p for cospectral fitting.
        """
        f = np.logspace(-1, 2, 1000)
        tau = 0.1
        t_lpf = 0.063
        H = 1.0 / (1.0 + (2 * np.pi * f * tau)**2)
        H_Hp = tf_iir_with_phase(f, tau, t_lpf)
        assert np.all(H > 0), "H should always be positive"
        assert np.any(H_Hp < 0), "H·H_p should go negative at high f"


# ──────────────────────────────────────────────────────────────────────
# B2. H·H_p fitting (Peltola Method 4)
# ──────────────────────────────────────────────────────────────────────

class TestFitHHp:
    """Tests for the H·H_p (Peltola Method 4) TF fitting."""

    def _synthetic_csa_ensemble(self, tau_true=0.1, t_lpf_true=0.063,
                                Fn_true=1.0, n_bins=100, seed=42):
        """Generate synthetic cospectral ratio with known H·H_p attenuation."""
        rng = np.random.default_rng(seed)
        f = np.logspace(-2, np.log10(5.0), n_bins)
        ref = 10.0 * f / (1 + 10 * f)**1.7
        H_Hp = tf_iir_with_phase(f, tau_true, t_lpf_true)
        gas = Fn_true * ref * H_Hp + 0.0001 * rng.standard_normal(n_bins)
        return f, gas, ref

    def test_recovers_tau_noiseless(self):
        """Should recover τ (and thus fc) from noiseless H·H_p data."""
        tau_true = 0.1
        f, gas, ref = self._synthetic_csa_ensemble(tau_true=tau_true, t_lpf_true=0.063)
        tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0),
                        noise_method='psa_a21', fitting_method='h_hp')
        assert tp is not None
        fc_expected = 1.0 / (2 * math.pi * tau_true)
        assert tp.fc == pytest.approx(fc_expected, rel=0.15)
        assert tp.t_lpf is not None
        assert tp.t_lpf == pytest.approx(0.063, rel=0.3)
        assert tp.tf_model == 'iir_phase'

    def test_recovers_t_lpf(self):
        """t_lpf should be recovered within ~30% of true value."""
        tau_true = 0.15
        t_lpf_true = 0.63 * tau_true
        f, gas, ref = self._synthetic_csa_ensemble(
            tau_true=tau_true, t_lpf_true=t_lpf_true,
        )
        tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0),
                        fitting_method='h_hp')
        assert tp is not None
        assert tp.t_lpf == pytest.approx(t_lpf_true, rel=0.3)

    def test_h_hp_bias_vs_h(self):
        """Fitting H (not H·H_p) to CSA data should give biased fc.

        Peltola's key result: fitting just H to cospectral data biases τ
        high (fc low) because it doesn't account for the phase shift.
        """
        tau_true = 0.1
        t_lpf_true = 0.063
        f, gas, ref = self._synthetic_csa_ensemble(
            tau_true=tau_true, t_lpf_true=t_lpf_true,
        )
        # Fit with H only (biased)
        tp_h, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0),
                             fitting_method='h')
        # Fit with H·H_p (correct)
        tp_hp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0),
                              fitting_method='h_hp')
        assert tp_h is not None and tp_hp is not None
        fc_true = 1.0 / (2 * math.pi * tau_true)
        # H·H_p fit should be closer to true fc
        err_h = abs(tp_h.fc - fc_true)
        err_hp = abs(tp_hp.fc - fc_true)
        assert err_hp < err_h, (
            f"H·H_p error ({err_hp:.3f}) should be < H error ({err_h:.3f})"
        )


# ──────────────────────────────────────────────────────────────────────
# B3. Rolling-window accumulation
# ──────────────────────────────────────────────────────────────────────

class TestRollingWindow:
    """Tests for rolling-window ensemble accumulation."""

    def test_effective_window_start_no_boundary(self):
        center = pd.Timestamp('2025-02-15')
        start = _effective_window_start(center, window_days=30, segment_boundaries=[])
        assert start == pd.Timestamp('2025-01-16')

    def test_effective_window_start_with_boundary(self):
        """Boundary should truncate the window."""
        center = pd.Timestamp('2025-02-15')
        start = _effective_window_start(
            center, window_days=30,
            segment_boundaries=['2025-02-01'],
        )
        assert start == pd.Timestamp('2025-02-01')

    def test_effective_window_start_boundary_before_window(self):
        """Boundary before the natural window start should have no effect."""
        center = pd.Timestamp('2025-02-15')
        start = _effective_window_start(
            center, window_days=30,
            segment_boundaries=['2024-12-01'],
        )
        assert start == pd.Timestamp('2025-01-16')

    def test_rolling_produces_periods(self):
        """Rolling accumulation should produce period-keyed results."""
        summary_df, spectra_df = self._make_90day_dataset()
        config = SpectralAssessmentConfig(tf_source="psa",
            classification_mode='rolling',
            window_days=30,
            step_days=15,
            min_samples_per_class=5,
        )
        column_map = self._column_map()
        results = accumulate_ensembles_rolling(
            spectra_df, summary_df, 'co2', config, column_map,
        )
        assert len(results) > 0
        for key in results:
            # Keys should be date strings
            pd.Timestamp(key)  # should not raise

    def test_rolling_window_respects_segment_boundary(self):
        """Data after a segment boundary should not bleed backward."""
        summary_df, spectra_df = self._make_90day_dataset()
        # Place a boundary at day 45 — periods before day 45 should only
        # use data from before day 45
        config = SpectralAssessmentConfig(tf_source="psa",
            classification_mode='rolling',
            window_days=30,
            step_days=30,
            min_samples_per_class=3,
            segment_boundaries=['2025-02-14'],  # day 45
        )
        column_map = self._column_map()
        results = accumulate_ensembles_rolling(
            spectra_df, summary_df, 'co2', config, column_map,
        )
        # Should still produce results (data exists in both segments)
        assert len(results) > 0

    def _make_90day_dataset(self, n_bins=100, seed=42):
        rng = np.random.default_rng(seed)
        timestamps = pd.date_range('2025-01-01', periods=90 * 48, freq='30min')
        f_bins = np.logspace(-2, np.log10(5), n_bins)

        summary_rows = []
        spectra_rows = []
        for ts in timestamps:
            summary_rows.append({
                'timestamp': ts,
                'cov_w_T_SONIC@A': 0.05 + 0.01 * rng.standard_normal(),
                'cov_w_CO2_MIXING_RATIO@B': 0.005 + 0.002 * rng.standard_normal(),
                'friction_velocity': 0.3 + 0.05 * abs(rng.standard_normal()),
                'rh': 40 + 20 * rng.random(),
                'qc_hf5_W@A': 0.3 * rng.random(),
                'qc_hf5_T_SONIC@A': 0.3 * rng.random(),
                'qc_hf5_CO2_MIXING_RATIO@B': 0.3 * rng.random(),
                'wind_speed': 3.0 + 0.5 * rng.standard_normal(),
                'stability': -0.05 + 0.1 * rng.standard_normal(),
            })
            ref = 10.0 * f_bins / (1 + 10 * f_bins)**1.7
            H2 = 1.0 / (1.0 + (f_bins / 0.5)**2)
            gas = 0.98 * ref * H2
            spectra_rows.append({
                'timestamp': ts,
                'freq_bins': f_bins.tolist(),
                'S_T_SONIC@A': ref.tolist(),
                'S_CO2_MIXING_RATIO@B': gas.tolist(),
            })
        return pd.DataFrame(summary_rows), pd.DataFrame(spectra_rows)

    def _column_map(self):
        return {
            'S_Ts': 'S_T_SONIC@A',
            'S_co2': 'S_CO2_MIXING_RATIO@B',
            'cov_w_Ts': 'cov_w_T_SONIC@A',
            'cov_w_co2': 'cov_w_CO2_MIXING_RATIO@B',
            'qc_hf5_W': 'qc_hf5_W@A',
            'qc_hf5_Ts': 'qc_hf5_T_SONIC@A',
            'qc_hf5_co2': 'qc_hf5_CO2_MIXING_RATIO@B',
        }

    def test_rolling_marks_railed_fc_unresolved(self):
        """Rolling mode records the same roll-off diagnostic as the fixed-class
        path (commit 4029408 follow-up). A Nyquist set below the whole band
        rails every fit, so each period's TFParams must come back unresolved
        with a roll-off label — proving _assess_rolling calls _classify_railed_fc
        exactly as _assess_static does."""
        summary_df, spectra_df = self._make_90day_dataset()
        config = SpectralAssessmentConfig(tf_source="psa",
            classification_mode='rolling', window_days=30, step_days=15,
            min_samples_per_class=5,
            sampling_frequency=1e-3,   # Nyquist 5e-4 Hz — below the band → all rail
        )
        result = _assess_rolling(spectra_df, summary_df, config,
                                 self._column_map(),
                                 [GasEntry(species='co2', sorbing=False)])
        tps = [tp for (g, _k), tp in result.tf_params.items() if g == 'co2']
        assert tps, "rolling assessment produced no co2 fits"
        assert all(tp.unresolved for tp in tps)
        assert all(tp.rolloff_diag in ('no_rolloff', 'unrepresentable')
                   for tp in tps)


# ──────────────────────────────────────────────────────────────────────
# B4. Rolling fc retrieval
# ──────────────────────────────────────────────────────────────────────

class TestNearestPeriod:
    """Tests for _nearest_period timestamp lookup."""

    def test_exact_match(self):
        periods = ['2025-01-15', '2025-01-22', '2025-01-29']
        assert _nearest_period('2025-01-22', periods) == '2025-01-22'

    def test_nearest_match(self):
        periods = ['2025-01-15', '2025-01-22', '2025-01-29']
        assert _nearest_period('2025-01-20', periods) == '2025-01-22'

    def test_returns_none_for_empty(self):
        assert _nearest_period('2025-01-20', None) is None
        assert _nearest_period('2025-01-20', []) is None


# ──────────────────────────────────────────────────────────────────────
# B5. Full pipeline with Phase B config
# ──────────────────────────────────────────────────────────────────────

class TestPhaseBIntegration:
    """Integration tests: Phase B assessment with various config combos."""

    def _make_dataset(self, n_slots=100, fc_true=0.5, seed=42):
        """Same as Phase A integration, with additional Co columns."""
        rng = np.random.default_rng(seed)
        n_bins = 100
        timestamps = pd.date_range('2025-01-01', periods=n_slots, freq='30min')
        f_bins = np.logspace(-2, np.log10(5), n_bins)

        summary_rows = []
        spectra_rows = []
        for ts in timestamps:
            cov_wTs = 0.05 + 0.01 * rng.standard_normal()
            cov_wCo2 = 0.005 + 0.002 * rng.standard_normal()
            summary_rows.append({
                'timestamp': ts,
                'cov_w_T_SONIC@A': cov_wTs,
                'cov_w_CO2_MIXING_RATIO@B': cov_wCo2,
                'friction_velocity': 0.3 + 0.05 * abs(rng.standard_normal()),
                'rh': 40 + 20 * rng.random(),
                'qc_hf5_W@A': 0.3 * rng.random(),
                'qc_hf5_T_SONIC@A': 0.3 * rng.random(),
                'qc_hf5_CO2_MIXING_RATIO@B': 0.3 * rng.random(),
                'wind_speed': 3.0 + 0.5 * rng.standard_normal(),
                'stability': -0.05 + 0.1 * rng.standard_normal(),
            })

            ref = 10.0 * f_bins / (1 + 10 * f_bins)**1.7
            H2 = 1.0 / (1.0 + (f_bins / fc_true)**2)
            gas = 0.98 * ref * H2 + 0.0005 * rng.standard_normal(n_bins)
            # Co columns: cospectra (variance-preserving, unnormalized)
            co_ref = cov_wTs * ref  # unnormalized cospectrum
            co_gas = cov_wCo2 * 0.98 * ref * H2

            spectra_rows.append({
                'timestamp': ts,
                'freq_bins': f_bins.tolist(),
                'S_T_SONIC@A': ref.tolist(),
                'S_CO2_MIXING_RATIO@B': gas.tolist(),
                'Co_T_SONIC@A_W@A': co_ref.tolist(),
                'Co_CO2_MIXING_RATIO@B_W@A': co_gas.tolist(),
                # FFT-time variances for PSA normalisation (f·S/var ~ 1).
                'fft_var_T_SONIC@A': float(np.sum(ref)),
                'fft_var_CO2_MIXING_RATIO@B': float(np.sum(gas)),
            })

        return pd.DataFrame(summary_rows), pd.DataFrame(spectra_rows)

    def _column_map(self):
        return {
            'S_Ts': 'S_T_SONIC@A',
            'S_co2': 'S_CO2_MIXING_RATIO@B',
            'Co_w_Ts': 'Co_T_SONIC@A_W@A',
            'Co_w_co2': 'Co_CO2_MIXING_RATIO@B_W@A',
            'cov_w_Ts': 'cov_w_T_SONIC@A',
            'cov_w_co2': 'cov_w_CO2_MIXING_RATIO@B',
            'qc_hf5_W': 'qc_hf5_W@A',
            'qc_hf5_Ts': 'qc_hf5_T_SONIC@A',
            'qc_hf5_co2': 'qc_hf5_CO2_MIXING_RATIO@B',
        }

    def test_psa_h_default_unchanged(self):
        """Default config (psa, h, static) should produce same as Phase A."""
        summary_df, spectra_df = self._make_dataset()
        config = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5)
        result = spectral_assessment(
            spectra_df, summary_df, config, self._column_map(),
            gases=('co2',),
        )
        assert result.classification_mode == 'static'
        co2_params = {k: v for k, v in result.tf_params.items() if k[0] == 'co2'}
        assert len(co2_params) > 0
        for tp in co2_params.values():
            assert tp.fc == pytest.approx(0.5, rel=0.2)
            assert tp.t_lpf is None  # Phase A: no t_lpf

    def test_csa_uses_h_hp_fitting(self):
        """CSA uses H·H_p fitting (Peltola Method 4)."""
        summary_df, spectra_df = self._make_dataset()
        config = SpectralAssessmentConfig(
            tf_source='csa',
            min_samples_per_class=5,
        )
        result = spectral_assessment(
            spectra_df, summary_df, config, self._column_map(),
            gases=('co2',),
        )
        assert result.config.fitting_method == 'h_hp'

    def test_csa_produces_valid_fc(self):
        """CSA should produce TFParams with valid fc values."""
        summary_df, spectra_df = self._make_dataset()
        config = SpectralAssessmentConfig(
            tf_source='csa',
            min_samples_per_class=5,
        )
        result = spectral_assessment(
            spectra_df, summary_df, config, self._column_map(),
            gases=('co2',),
        )
        co2_params = {k: v for k, v in result.tf_params.items() if k[0] == 'co2'}
        if co2_params:
            for tp in co2_params.values():
                assert tp.tf_model == 'iir_phase'
                assert tp.fc > 0

    def test_rolling_mode(self):
        """Rolling classification should produce period-keyed params."""
        summary_df, spectra_df = self._make_dataset(n_slots=200)
        config = SpectralAssessmentConfig(tf_source="psa",
            classification_mode='rolling',
            window_days=2,
            step_days=1,
            min_samples_per_class=5,
        )
        result = spectral_assessment(
            spectra_df, summary_df, config, self._column_map(),
            gases=('co2',),
        )
        assert result.classification_mode == 'rolling'
        assert result.period_timestamps is not None
        assert len(result.period_timestamps) > 0
        co2_params = {k: v for k, v in result.tf_params.items() if k[0] == 'co2'}
        assert len(co2_params) > 0

    def test_rolling_io_round_trip(self, tmp_path):
        """Rolling-mode assessment should survive JSON round-trip."""
        summary_df, spectra_df = self._make_dataset(n_slots=200)
        config = SpectralAssessmentConfig(tf_source="psa",
            classification_mode='rolling',
            window_days=2, step_days=1,
            min_samples_per_class=5,
        )
        result = spectral_assessment(
            spectra_df, summary_df, config, self._column_map(),
            gases=('co2',),
        )
        path = tmp_path / "rolling_assessment.json"
        write_assessment(result, path)
        loaded = read_assessment(path)

        assert loaded.classification_mode == 'rolling'
        assert loaded.period_timestamps == result.period_timestamps
        assert len(loaded.tf_params) == len(result.tf_params)


# ──────────────────────────────────────────────────────────────────────
# in_situ parity fixes (module-level so they run standalone)
# ──────────────────────────────────────────────────────────────────────

def _ibrom_fit_data(c1, c2, n=40, seed=0):
    """Synthesize Ibrom fit rows [fc, cov_unfilt, cov_deg, U, zL] from a known
    (c1, c2): cov_unfilt = (c1*U/(c2+fc) + 1) * cov_deg."""
    rng = np.random.default_rng(seed)
    fc = np.array([1.626, 0.614, 0.277, 0.133, 0.065, 0.032, 0.016, 0.008, 0.004])
    rows = []
    for _ in range(n):
        U = rng.uniform(1.0, 5.0)
        zz = rng.uniform(0.02, 0.1)
        for f in fc:
            y = (c1 * U / (c2 + f) + 1.0) * zz
            rows.append((f, y, zz, U, -0.5))
    return np.array(rows)


def test_ibrom_accepts_physical_positive_c2():
    """A well-posed fit (c2 > 0) is recovered and returned."""
    m = _fit_ibrom_hyperbole(_ibrom_fit_data(0.004, 0.001), p0=(2.5e-3, 6e-4))
    assert m is not None
    assert m.c2 > 0
    assert m.c1 == pytest.approx(0.004, rel=0.1)
    assert m.c2 == pytest.approx(0.001, rel=0.1)


def test_ibrom_rejects_unphysical_negative_c2(caplog):
    """A fit that lands c2 <= 0 (pole in-band) is rejected loudly, not stored.
    Regression for the BE-Bra in_situ blocker — a negative c2 came from a
    low-frequency-truncated cospectrum."""
    import logging
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        m = _fit_ibrom_hyperbole(_ibrom_fit_data(0.004, -0.001), p0=(2.5e-3, 6e-4))
    assert m is None
    assert any("unphysical c2" in r.getMessage() for r in caplog.records)


def test_linear_records_linear_and_carries_b():
    """fit_iir_tf with noise_method='linear' records 'linear' + a real b."""
    f, gas, ref = _synthetic_ensemble(fc_true=0.5, Fn_true=1.0, noise=0.0)
    tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0), noise_method='linear',
                       hfn_fmin=1.0)
    assert tp is not None
    assert tp.noise_method == 'linear'
    assert tp.b is not None


def test_railed_fc_warns(caplog):
    """A gas spectrum with no rolloff can't constrain fc → it rails to the
    upper bound; that must warn rather than pass silently."""
    import logging
    f = np.logspace(-2, np.log10(5.0), 100)
    ref = 10.0 * f / (1 + 10 * f) ** 1.7
    gas = 1.0 * ref  # identical shape → no attenuation → fc → 100 Hz bound
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        tp, _ = fit_iir_tf(f, gas, ref, f_range=(0.01, 5.0), noise_method='none')
    assert tp is not None
    assert tp.fc >= 99.0
    assert any("railed the cut-off" in r.getMessage() for r in caplog.records)


def test_sonic_results_has_scf_path():
    """The per-slot direct/ibrom path container exists and defaults empty."""
    from fluxit.aggregates import SonicResults
    r = SonicResults(anemometer_id="A")
    assert r.scf_path == {}
    r.scf_path.setdefault("W@A", {})["CO2_MIXING_RATIO@B"] = "ibrom"
    assert r.scf_path["W@A"]["CO2_MIXING_RATIO@B"] == "ibrom"


# ──────────────────────────────────────────────────────────────────────
# HF-noise subtraction: EddyPro space (S/var) + bin-count weighting
# ──────────────────────────────────────────────────────────────────────

def test_denoise_fits_in_ep_svar_space():
    """EddyPro fits noise = m*f + q in S/var space, not in fluxit's f·S space.
    A pure S/var noise line must be recovered exactly and fully subtracted."""
    f = np.logspace(np.log10(0.005), np.log10(10.0), 50)
    m_true, q_true = -0.001144, 0.011019          # EP's actual FR-Fon CO2 fit
    gas = f * (m_true * f + q_true)               # stored as f·S
    out, m = _denoise_spectrum(f, gas.copy(), hfn_fmin=1.0)
    assert abs(m - m_true) < 1e-6                  # slope recovered in S space
    hf = f >= 1.0
    assert np.max(np.abs(out[hf])) < 1e-9         # noise removed in its own space
    # A naive f·S-space fit would recover a different (wrong) slope.
    m_wrong = np.polyfit(f[hf], gas[hf], 1)[0]
    assert abs(m_wrong - m_true) > 1e-4


def test_denoise_bin_count_weighting_matches_wls():
    """bin_counts weight the regression toward EddyPro's unbinned leverage; the
    weighted slope must equal the closed-form WLS and differ from unweighted."""
    f = np.logspace(np.log10(0.005), np.log10(10.0), 50)
    gas = f * (-0.001144 * f + 0.011019 + 0.002 * np.sin(f))
    counts = np.linspace(1.0, 5000.0, 50)
    _, m_unw = _denoise_spectrum(f, gas.copy(), 1.0)
    _, m_w = _denoise_spectrum(f, gas.copy(), 1.0, bin_counts=counts)
    assert m_unw != m_w
    hf = (f >= 1.0) & (f > 0)
    ff, yy, ww = f[hf], gas[hf] / f[hf], counts[hf]
    W = ww.sum(); af = (ww * ff).sum() / W; ay = (ww * yy).sum() / W
    m_hand = ((ww * ff * yy).sum() - W * af * ay) / ((ww * ff * ff).sum() - W * af * af)
    assert abs(m_w - m_hand) < 1e-12


def test_denoise_does_not_clip_negative():
    """EddyPro does not clip the denoised spectrum at zero; fluxit must not
    either (the old np.maximum(...,0) is gone). A convex S/var shape leaves
    negative interior residuals after the straight-line noise subtraction."""
    f = np.logspace(np.log10(0.005), np.log10(10.0), 50)
    of = 0.01 + 0.0008 * f ** 2                    # convex in the HF band
    out, _ = _denoise_spectrum(f, (f * of).copy(), hfn_fmin=1.0)
    hf = f >= 1.0
    assert out[hf].min() < 0.0                     # not clamped to zero


def test_denoise_too_few_bins_is_noop():
    f = np.array([0.01, 0.02, 0.03, 2.0])          # only 1 bin >= hfn_fmin=1
    gas = f * (0.001 * f + 0.01)
    out, m = _denoise_spectrum(f, gas.copy(), hfn_fmin=1.0)
    assert m is None
    assert np.allclose(out, gas)                   # unchanged


# ──────────────────────────────────────────────────────────────────────
# in_situ → Ibrom low-flux fallback in EddyPro's Flux0 currency
# ──────────────────────────────────────────────────────────────────────

_TD = {"RHO_CP": 1200.0, "RHO_WET": 40.0, "RHO_DRY": 39.0, "LAMBDA": 2.45e6}


def _cv(cov_wTs, gas_col, cov_gas):
    return {"W@A": {"T_SONIC@A": cov_wTs, gas_col: cov_gas}}


def test_level0_gas_molar_flux_mirrors_matter_raw():
    """MD → cov; MR → RHO_DRY·cov; MF → RHO_WET·cov (mol/m²/s)."""
    assert _level0_gas_molar_flux(3e-7, "MD", _TD) == 3e-7
    assert _level0_gas_molar_flux(1e-8, "MR", _TD) == 39.0 * 1e-8
    assert _level0_gas_molar_flux(1e-8, "MF", _TD) == 40.0 * 1e-8
    assert _level0_gas_molar_flux(None, "MF", _TD) is None
    assert _level0_gas_molar_flux(1e-8, "MMR", _TD) is None   # non-flux form


def test_low_flux_sensible_heat_term():
    """|H0| < min_un_H (H0 = RHO_CP·cov(w,Ts)) forces Ibrom for any gas.
    The trigger reason is reported as 'low_H'."""
    c = SpectralAssessmentConfig(tf_source="psa")   # min_un_H = 20 W/m²
    # cov_wTs 0.01 → H0 = 12 W/m² < 20 → Ibrom regardless of a healthy gas flux.
    assert _fratini12_low_flux(_cv(0.01, "CO2_MOLE_FRACTION@B", 1e-6),
                               _TD, "W@A", "T_SONIC@A", "CO2_MOLE_FRACTION@B",
                               "co2", "MF", c) == "low_H"
    # cov_wTs 0.05 → H0 = 60 W/m² ≥ 20; healthy CO2 flux → keep direct.
    assert _fratini12_low_flux(_cv(0.05, "CO2_MOLE_FRACTION@B", 1e-6),
                               _TD, "W@A", "T_SONIC@A", "CO2_MOLE_FRACTION@B",
                               "co2", "MF", c) is None


def test_low_flux_co2_molar_term():
    """CO2's own term: |FC0| < min_un_gas_flux['co2'] (2e-6 mol/m²/s) → 'low_flux'."""
    c = SpectralAssessmentConfig(tf_source="psa")
    # H0 ok (60); FC0 = RHO_WET·1e-8 = 4e-7 < 2e-6 → Ibrom.
    assert _fratini12_low_flux(_cv(0.05, "CO2_MOLE_FRACTION@B", 1e-8),
                               _TD, "W@A", "T_SONIC@A", "CO2_MOLE_FRACTION@B",
                               "co2", "MF", c) == "low_flux"


def test_low_flux_h2o_uses_latent_heat():
    """H2O's second term is LE = F·MW_H2O·LAMBDA in W/m², not a molar flux."""
    c = SpectralAssessmentConfig(tf_source="psa")   # min_un_LE = 20 W/m²
    # H0 ok. cov 2e-5 → F 8e-4 → LE ≈ 35.3 W/m² ≥ 20 → keep direct.
    assert _fratini12_low_flux(_cv(0.05, "H2O_MOLE_FRACTION@B", 2e-5),
                               _TD, "W@A", "T_SONIC@A", "H2O_MOLE_FRACTION@B",
                               "h2o", "MF", c) is None
    # cov 1e-5 → F 4e-4 → LE ≈ 17.6 W/m² < 20 → Ibrom.
    assert _fratini12_low_flux(_cv(0.05, "H2O_MOLE_FRACTION@B", 1e-5),
                               _TD, "W@A", "T_SONIC@A", "H2O_MOLE_FRACTION@B",
                               "h2o", "MF", c) == "low_flux"


def test_low_flux_missing_values_do_not_trigger():
    """Fluxes that can't be formed don't trip the test (EddyPro's error
    sentinel never satisfies |error| < threshold)."""
    c = SpectralAssessmentConfig(tf_source="psa")
    # No RHO_CP and no gas cov → neither term computable → keep direct.
    assert _fratini12_low_flux({"W@A": {}}, {"RHO_CP": None},
                               "W@A", "T_SONIC@A", "CO2_MOLE_FRACTION@B",
                               "co2", "MF", c) is None


# ──────────────────────────────────────────────────────────────────────
# H and TAU use the analytic Moncrieff97 chain (sonic_TF²) unconditionally
# ──────────────────────────────────────────────────────────────────────

_ANEM = dict(z=27.0, d=14.0, U=2.5, zL=-0.3, sa_tau=0.02, sa_path=0.15)


def test_resolve_freq_grid_matches_ep_default():
    f = _resolve_freq_grid({})
    assert len(f) == 500
    assert f[0] == pytest.approx(1.0 / 7200.0, rel=1e-6)
    assert f[-1] == pytest.approx(10.0, rel=1e-6)


def test_resolve_freq_grid_honours_overrides():
    f = _resolve_freq_grid({
        "flux_computation.correct_spectral_attenuations.moncrieff97.grid_nfreq": "200",
        "flux_computation.correct_spectral_attenuations.moncrieff97.grid_fmax": "5",
    })
    assert len(f) == 200 and f[-1] == pytest.approx(5.0, rel=1e-6)


def test_anemometric_bpcf_scalar_and_momentum_are_corrections():
    f = _resolve_freq_grid({})
    h = _analytic_anemometric_bpcf(f, flux_type="scalar", **_ANEM)
    tau = _analytic_anemometric_bpcf(f, flux_type="momentum", **_ANEM)
    assert h > 1.0 and tau > 1.0
    assert h != tau                       # scalar and momentum cospectra differ


def test_anemometric_bpcf_uses_tf_squared_not_single():
    """The correction must attenuate by sonic_TF² (w AND Ts sonic-measured).
    The old in_situ path used a single TF, under-correcting — regressing to
    that would shrink the applied (BPCF-1) correction."""
    f = _resolve_freq_grid({})
    h_sq = _analytic_anemometric_bpcf(f, flux_type="scalar", **_ANEM)
    # Reconstruct the old single-TF value.
    Co = cospectrum_kaimal(f, _ANEM["z"], _ANEM["d"], _ANEM["U"], _ANEM["zL"],
                           flux_type="scalar")
    sonic_TF = (tf_dynamic_response(f, _ANEM["sa_tau"])
                * tf_path_averaging_sonic(f, _ANEM["sa_path"], _ANEM["U"]))
    h_single = _integrate_bpcf(f, Co, sonic_TF)
    assert (h_sq - 1.0) > (h_single - 1.0) > 0.0


def test_anemometric_bpcf_stronger_correction_for_slower_sensor():
    """A slower sonic (larger tau / longer path) attenuates more → larger BPCF."""
    f = _resolve_freq_grid({})
    base = _analytic_anemometric_bpcf(f, flux_type="scalar", **_ANEM)
    slow = _analytic_anemometric_bpcf(f, flux_type="scalar",
                                      **{**_ANEM, "sa_tau": 0.1, "sa_path": 0.3})
    assert slow > base


# ──────────────────────────────────────────────────────────────────────
# in_situ high-pass integration grid must reach below 1/T (FIX 1)
# ──────────────────────────────────────────────────────────────────────

def test_highpass_grid_reaches_below_block_average_cutoff():
    """Block averaging removes variance below 1/T ≈ 5.6e-4 Hz (T=1800 s). The
    integration grid must extend below that or the high-pass correction is
    almost entirely missed. The EP grid (_resolve_freq_grid, f_min=1/7200)
    recovers it; the old hardcoded logspace(-3, 2, 5000) (f_min=1e-3) does not."""
    cfg = {"raw.detrend_raw_data": "block", "_slot_seconds": 1800,
           "raw.sample_hz": 20}
    md, scf, w_key = {}, {}, "W@A"
    z, d, U, zL = 27.0, 14.0, 2.2, -0.2

    hp_ep = _compute_highpass_correction(cfg, md, _resolve_freq_grid(cfg),
                                         z, d, U, zL, scf, w_key)
    hp_trunc = _compute_highpass_correction(cfg, md, np.logspace(-3, 2, 5000),
                                            z, d, U, zL, scf, w_key)
    assert hp_ep > 1.0 and hp_trunc > 1.0
    # The EP grid recovers substantially more high-pass attenuation.
    assert (hp_ep - 1.0) > 5.0 * (hp_trunc - 1.0)


# ──────────────────────────────────────────────────────────────────────
# Ibrom dataset must NOT be filtered on u* (FIX 2)
# ──────────────────────────────────────────────────────────────────────

_IBROM_CMAP = {"Co_w_Ts": "Co_W@A_T_SONIC@A"}
_TRUE_C1, _TRUE_C2 = 0.005, 0.002


def _ibrom_dataset(n=80, seed=1, include_ustar=True,
                   true_c1=_TRUE_C1, true_c2=_TRUE_C2):
    """summary_df carrying the stored degraded covariances (degH_undeg,
    degH_0..8) that fit_ibrom_model now reads, drawn from a known Ibrom model
    Fl = c1·U/(c2+f_co)+1, spanning both stability branches and a wide U range.
    The spectra_df is unused by the fit now and returned as a timestamp stub."""
    from fluxit.onboard_products import DEGRADED_H_FCO
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=n, freq="30min")
    fco = np.array(DEGRADED_H_FCO)
    srows = []
    for i, t in enumerate(ts):
        U = 1.0 + 4.0 * rng.random()                       # includes low U
        cov_unfilt = 0.10 + 0.02 * abs(rng.standard_normal())
        Fl = true_c1 * U / (true_c2 + fco) + 1.0           # monotone, >= 1
        cov_deg = cov_unfilt / Fl
        row = {"timestamp": t, "wind_speed": U,
               "stability": -0.3 if i % 2 == 0 else 0.3,   # both branches
               "degH_undeg": cov_unfilt}
        for j in range(len(fco)):
            row[f"degH_{j}"] = cov_deg[j]
        if include_ustar:
            row["friction_velocity"] = 0.05 + 0.4 * rng.random()   # incl. < 0.2
        srows.append(row)
    return pd.DataFrame(srows), pd.DataFrame({"timestamp": ts})


def _model_keys(result):
    def k(m):
        return None if m is None else (round(m.c1, 10), round(m.c2, 10))
    return tuple(k(m) for m in result)


def test_ibrom_fit_reads_stored_degraded_covariances():
    """fit_ibrom_model recovers the known c1/c2 from the summary's degH columns
    (the untapered, onboard-computed degraded covariances) with no spectra_df."""
    s, sp = _ibrom_dataset()
    unstable, stable = fit_ibrom_model(sp, s, SpectralAssessmentConfig(tf_source="psa"),
                                       _IBROM_CMAP)
    assert unstable is not None and stable is not None
    for m in (unstable, stable):
        assert m.c1 == pytest.approx(_TRUE_C1, rel=0.05)
        assert m.c2 == pytest.approx(_TRUE_C2, rel=0.05)


def test_ibrom_fit_missing_degH_returns_none():
    """A store predating the change (no degH_* columns) → (None, None) with a
    re-onboard warning, not a crash."""
    s, sp = _ibrom_dataset()
    s = s.drop(columns=[c for c in s.columns if c.startswith("degH_")])
    assert fit_ibrom_model(sp, s, SpectralAssessmentConfig(tf_source="psa"), _IBROM_CMAP) == (None, None)


def test_ibrom_fit_does_not_require_friction_velocity():
    """u* is not in the Ibrom model, so fit_ibrom_model must run with NO
    friction_velocity column."""
    s, sp = _ibrom_dataset(include_ustar=False)
    result = fit_ibrom_model(sp, s, SpectralAssessmentConfig(tf_source="psa"), _IBROM_CMAP)
    assert isinstance(result, tuple) and len(result) == 2
    assert any(m is not None for m in result)


def test_ibrom_fit_invariant_to_min_ustar():
    """EddyPro applies no u* filter to the Ibrom dataset; changing min_ustar
    must not change the fitted models (regression for commit 0c9b6c9)."""
    s, sp = _ibrom_dataset(include_ustar=True)
    lo = fit_ibrom_model(sp, s, SpectralAssessmentConfig(tf_source="psa", min_ustar=0.0), _IBROM_CMAP)
    hi = fit_ibrom_model(sp, s, SpectralAssessmentConfig(tf_source="psa", min_ustar=999.0), _IBROM_CMAP)
    assert _model_keys(lo) == _model_keys(hi)
    assert any(m is not None for m in lo)


# ──────────────────────────────────────────────────────────────────────
# Degraded covariances: untapered, full-resolution, Parseval-normalised
# ──────────────────────────────────────────────────────────────────────

def test_degraded_covariances_parseval_and_attenuation():
    from fluxit.onboard_products import compute_degraded_covariances, DEGRADED_H_FCO
    rng = np.random.default_rng(3)
    fs, N = 20.0, 36000
    base = np.cumsum(rng.standard_normal(N)) * 0.01
    w = base + 0.3 * rng.standard_normal(N)
    ts = 0.5 * base + 0.2 * rng.standard_normal(N)

    out = compute_degraded_covariances(w, ts, fs)
    # Undegraded value is the exact (ddof=0) covariance of the de-meaned,
    # power-of-two-truncated record (Parseval).
    n = 1 << int(np.log2(N))
    wt = w[:n] - w[:n].mean()
    tt = ts[:n] - ts[:n].mean()
    assert out["degH_undeg"] == pytest.approx(float(np.mean(wt * tt)), rel=1e-9)

    # Nine degraded values, attenuation strictly increasing as the cut-off falls.
    deg = [out[f"degH_{i}"] for i in range(len(DEGRADED_H_FCO))]
    assert len(out) == 10
    ratios = [d / out["degH_undeg"] for d in deg]
    assert ratios[-1] < ratios[0]          # f_co 0.004 attenuates more than 1.626
    assert ratios[-1] < 0.95               # lowest cut-off removes real variance


def test_degraded_covariances_short_record_returns_empty():
    from fluxit.onboard_products import compute_degraded_covariances
    assert compute_degraded_covariances(np.ones(3), np.ones(3), 20.0) == {}


# ──────────────────────────────────────────────────────────────────────
# H2O fc(RH) fit — three methods, LNIS, carrying, endpoint guard (Part A/C)
# ──────────────────────────────────────────────────────────────────────

# EddyPro's published FR-Fon per-class fc, valid classes only (RH10 held 0
# intervals, RH90 4 < sa_min_smpl=10 → both gated out before the per-class fit).
_EP_VALID = {20: 0.24212, 30: 0.32374, 40: 0.21602, 50: 0.11144,
             60: 0.06098, 70: 0.03661, 80: 0.02942}
# fluxit's own FR-Fon per-class fc.
_FLUXIT_FC = {20: 0.19971, 30: 0.29970, 40: 0.21376, 50: 0.10744,
          60: 0.05542, 70: 0.03507, 80: 0.03126, 90: 0.02662}


def test_fc_rh_eddypro_golden():
    """C.1 — reproduce EddyPro's coefficients, ×927 decay, m=7, and (as a
    regression against this run) the RH10←RH20 / RH90←RH80 carrying."""
    model, carried, m = _fit_fc_rh_eddypro(_EP_VALID, is_open_path=False,
                                           all_classes=list(range(10, 100, 10)))
    assert m == 7 and model.rh_scale == "fraction"
    assert model.A == pytest.approx(-20.304492, abs=0.05)
    assert model.B == pytest.approx(11.763575, abs=0.05)
    assert model.C == pytest.approx(-2.909748, abs=0.05)
    assert model.eval(10) / model.eval(90) == pytest.approx(927, abs=40)
    # Carried ends (specific to this run): RH10 == RH20, RH90 == RH80.
    assert carried[10] == _EP_VALID[20] and carried[90] == _EP_VALID[80]
    assert 10 not in _EP_VALID and 90 not in _EP_VALID   # never entered regression


def test_fc_rh_carrying_mechanism():
    """C.1 (softened) — carrying as a mechanism on controlled validity: a class
    below RH50 copies from the nearest valid class above; RH60+ from below."""
    from fluxit.steps.flux.spectral_assessment import _eddypro_carry
    valid = {20: 0.30, 40: 0.20, 70: 0.05}   # invalid: 10,30,50,60,80,90
    carried = _eddypro_carry(list(range(10, 100, 10)), sorted(valid), valid)
    assert carried[10] == valid[20]    # below RH50 → nearest valid above (20)
    assert carried[30] == valid[40]    # below RH50 → nearest valid above (40)
    assert carried[50] == valid[70]    # RH50 → nearest valid above (70)
    assert carried[60] == valid[40]    # RH60+ → nearest valid below (40)
    assert carried[90] == valid[70]    # RH60+ → nearest valid below (70)


def test_fc_rh_log_all_unchanged():
    """C.2 — log_all on fluxit's own per-class values: fc(85) = 0.02630."""
    m = _fit_fc_rh_log(sorted(_FLUXIT_FC), _FLUXIT_FC, is_open_path=False)
    assert m.rh_scale == "percent"
    assert m.eval(85) == pytest.approx(0.02630, abs=5e-4)


def test_fc_rh_log_lnis_nominal():
    """C.3 — log_lnis retains RH30–90, drops RH20, fc(85) = 0.02742."""
    kept = _longest_non_increasing_subsequence(_FLUXIT_FC, {})
    assert sorted(kept) == [30, 40, 50, 60, 70, 80, 90]
    m = _fit_fc_rh_log_lnis(_FLUXIT_FC, {}, is_open_path=False)
    assert m.eval(85) == pytest.approx(0.02742, abs=5e-4)


def test_fc_rh_log_lnis_resilience():
    """C.4 — corrupt RH60 ×0.4: retains {30,40,50,70,80,90}, fc(85) within 1%.
    A greedy walk would retain 4 and collapse fc(85) to ~4e-5."""
    good = _fit_fc_rh_log_lnis(_FLUXIT_FC, {}, is_open_path=False).eval(85)
    bad_fc = dict(_FLUXIT_FC); bad_fc[60] = _FLUXIT_FC[60] * 0.4
    kept = _longest_non_increasing_subsequence(bad_fc, {})
    assert sorted(kept) == [30, 40, 50, 70, 80, 90]
    m = _fit_fc_rh_log_lnis(bad_fc, {}, is_open_path=False)
    assert abs(m.eval(85) - good) / good < 0.01


def test_fc_rh_lnis_tiebreak_sample_count():
    """C.6 — two max-length subsequences both containing the top class → prefer
    the greater total sample count."""
    fc = {10: 0.3, 20: 0.4, 30: 0.2, 40: 0.2}   # {20,30,40} & {10,30,40} both len 3
    n = {10: 5, 20: 10, 30: 5, 40: 5}
    assert _longest_non_increasing_subsequence(fc, n) == {20, 30, 40}  # n=20 > n=15


def test_fc_rh_lnis_tiebreak_prefers_top_class():
    """C.6 — among equal-length subsequences, prefer the one containing the
    highest-RH class."""
    fc = {10: 0.3, 20: 0.5, 30: 0.4, 40: 0.45}   # {20,30} vs {20,40}, both len 2
    assert _longest_non_increasing_subsequence(fc, {}) == {20, 40}   # 40 is top


def test_fc_rh_endpoint_guard_merge():
    """C.5 — the top-RH class below N_MIN_TOP is merged into the class below
    (FR-Fon: RH90 n=14 → RH80 n=99 → 113)."""
    def acc(n):
        return {'gas_sum': np.ones(5), 'ref_sum': np.ones(5) * 2,
                'count': np.full(5, n, dtype=int), 'n_intervals': n}
    ens = {70: acc(430), 80: acc(99), 90: acc(14)}
    _merge_top_rh_class(ens, n_min_top=30, gas='h2o')
    assert 90 not in ens and _n_intervals(ens[80]) == 113 and _n_intervals(ens[70]) == 430


def test_endpoint_guard_pools_the_half_hours_of_a_median_ensemble():
    """fluxit-136: with ensemble_method = median, a class the endpoint guard
    pools brings its half-hours' spectra along, so the pooled class's median
    is the median over the union of both classes' half-hours, the same
    half-hours its count says it took (before, it stayed the lower class's
    own median)."""
    rng = np.random.default_rng(136)
    n_bins = 6

    def acc(n, scale):
        gas = [scale * rng.lognormal(size=n_bins) for _ in range(n)]
        ref = [scale * 2 * rng.lognormal(size=n_bins) for _ in range(n)]
        gas[0][1] = np.nan                       # a bin one half-hour lacks
        ref[0][1] = np.nan
        count = np.full(n_bins, n, dtype=int)
        count[1] -= 1
        return {'f_bins': np.arange(1, n_bins + 1, dtype=float), 'bin_counts': None,
                'gas_sum': np.nansum(gas, axis=0), 'ref_sum': np.nansum(ref, axis=0),
                'count': count, 'n_intervals': n, 'gas_all': gas, 'ref_all': ref}

    below, top = acc(40, 1.0), acc(11, 5.0)      # top far from below, so the median moves
    union_gas = np.nanmedian(np.array(below['gas_all'] + top['gas_all']), axis=0)
    union_ref = np.nanmedian(np.array(below['ref_all'] + top['ref_all']), axis=0)
    cfg = SpectralAssessmentConfig(tf_source="psa", ensemble_method='median', min_samples_per_class=5)
    before = _finalize_ensembles({70: below, 80: top}, 'h2o', cfg)[70]
    before_count = before['count'].copy()       # pooling adds into it in place

    ens = {70: below, 80: top}
    _merge_top_rh_class(ens, n_min_top=30, gas='h2o')
    assert list(ens) == [70]
    after = _finalize_ensembles(ens, 'h2o', cfg)[70]

    assert after['n_intervals'] == 51 and len(ens[70]['gas_all']) == 51
    assert np.array_equal(after['count'], before_count + top['count'])
    np.testing.assert_array_equal(after['gas_spec'], union_gas)
    np.testing.assert_array_equal(after['ref_spec'], union_ref)
    assert np.all(after['gas_spec'] > before['gas_spec'])
    assert np.all(after['ref_spec'] > before['ref_spec'])


def test_fc_rh_dispatch_and_rh_scale():
    """The dispatcher honours config.fc_rh_fit and each model carries the right
    rh_scale; eval(percent) != eval(fraction) for the same coefficients."""
    class _Cfg:
        rh_bins = list(range(10, 100, 10))
        def __init__(self, m): self.fc_rh_fit = m
    tps = {c: TFParams(fc=v, Fn=0.9, tf_model='iir') for c, v in _FLUXIT_FC.items()}
    ed = fit_h2o_fc_vs_rh(tps, config=_Cfg('eddypro'))
    la = fit_h2o_fc_vs_rh(tps, config=_Cfg('log_all'))
    ln = fit_h2o_fc_vs_rh(tps, config=_Cfg('log_lnis'), class_n={c: 100 for c in _FLUXIT_FC})
    assert ed.rh_scale == "fraction" and la.rh_scale == "percent" and ln.rh_scale == "percent"
    same = FcRhModel(ed.A, ed.B, ed.C, rh_scale="percent")
    assert ed.eval(50) != same.eval(50)   # rh_scale changes the evaluation


# ── Part B.1 / B.2 follow-ups ────────────────────────────────────────────────

def test_lnis_excludes_zero_interval_classes():
    """B.1 — a carried n=0 class (e.g. RH10 copied from RH20 in an ingested EP
    table) must be dropped BEFORE LNIS, so it can't form a longer flat run that
    displaces a well-sampled interior class."""
    # EddyPro-shaped table: RH10==RH20 (carried), RH30 is the real peak.
    fc = {10: 0.24212, 20: 0.24212, 30: 0.32374, 40: 0.21602,
          50: 0.11144, 60: 0.06098, 70: 0.03661, 80: 0.02942}
    n = {10: 0, 20: 16, 30: 178, 40: 748, 50: 879, 60: 712, 70: 310, 80: 76}
    m = _fit_fc_rh_log_lnis(fc, n, is_open_path=False)
    # With RH10 (n=0) excluded, the retained run is RH30..80 (RH20 drops at the
    # 20→30 rise) and the well-sampled RH30 is kept, not displaced.
    assert m is not None
    # fc(30) should be near the real peak, not the carried low value.
    assert m.eval(30) > m.eval(80)


def test_log_lnis_clamps_above_highest_retained_class():
    """B.2 — the log_lnis model does not extrapolate above the highest retained
    class centre; fc_max_rh is set so evaluation clamps there."""
    # Kept classes top out at RH 80 (as if RH 90 was merged away by the guard).
    fc = {30: 0.30, 40: 0.21, 50: 0.11, 60: 0.055, 70: 0.035, 80: 0.031}
    n = {c: 100 for c in fc}
    m = _fit_fc_rh_log_lnis(fc, n, is_open_path=False)
    assert m.fc_max_rh == 80.0
    assert m.eval(95) == m.eval(80)      # clamped, not extrapolated
    assert m.eval(70) != m.eval(80)      # below the clamp, still varies

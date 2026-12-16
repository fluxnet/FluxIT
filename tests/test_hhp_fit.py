"""The cospectral H·H_p fit (Peltola et al. 2021, Method 4) converges.

``_fit_iir_h_hp`` used to start τ at 0.1 s, carry a power-spectral f·b noise
term and bound t_lpf to [0, 10]; noiseless, with τ ≥ 0.3 s and t > 0 it
returned t_lpf = 0 in 11 of 12 cases (0.046 s for 0.189 s in the twelfth),
τ 19-41 % low. These tests pin what replaced it: a (log τ, t) grid
with Fn profiled out, τ seeded from the class's power-spectral fit, several
starts in t, no noise term, t free in sign, and the rule that decides among
minima the ensemble cannot tell apart (held τ first, then the smallest |t|).

The synthetic ensembles mimic the store's: log-spaced bins over a 30-min,
10 Hz record with their FFT-line counts as weights, a Kaimal-like w'T'
cospectrum as the reference, the default 0.005-2 Hz fit band. Noise is per
FFT line, so a bin's standard deviation is s·|ref|/sqrt(bin_counts).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux import spectral_assessment as sa
from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    _fit_iir_h_hp,
    _hhp_profile_cost,
    _rolling_psa_seeds,
    _seed_for,
    fit_iir_tf,
    spectral_assessment,
)
from fluxit.steps.flux.transfer_functions import tf_iir_with_phase

# RH-like time constants: CO2 and dry-air H2O near 0.1 s, H2O in a tube at
# high RH 1-3 s (BE-Dor's H2O τ is 1-2 s).
TAUS = (0.1, 0.3, 0.7, 1.0, 1.5, 2.0, 3.0)


def _ts(tau: float) -> tuple[float, ...]:
    """Residual lags: short of the delay, none, Peltola's 0.63τ, τ."""
    return (-0.3 * tau - 0.05, 0.0, 0.63 * tau, tau)


def _bins(fs=10.0, T=1800.0, n=60):
    edges = np.logspace(math.log10(1.0 / T), math.log10(fs / 2), n + 1)
    lines = np.arange(1, int(T * fs / 2) + 1) / T
    counts = np.histogram(lines, edges)[0]
    keep = counts > 0
    return np.sqrt(edges[:-1] * edges[1:])[keep], counts[keep]


F, BC = _bins()
REF = (F / 0.05) / (1 + 1.5 * F / 0.05) ** (7 / 3)
BAND = (F >= 0.005) & (F <= 2.0)


def _gas(tau, t, s=0.0, seed=0):
    noise = s * np.abs(REF) / np.sqrt(BC) * np.random.default_rng(seed).standard_normal(len(F))
    return REF * tf_iir_with_phase(F, tau, t) + noise


def _fit(gas, tau_seed, band=BAND):
    return _fit_iir_h_hp(F[band], gas[band], REF[band], BC[band], tau_seed=tau_seed)


def _tau(tp):
    return 1.0 / (2.0 * math.pi * tp.fc)


def _cost(gas, tau, t, band=BAND):
    w = BC[band].astype(float)
    return float(_hhp_profile_cost(F[band], gas[band], REF[band], w, tau, np.array([t]),
                                   1e-6, 1e6)[0])


@pytest.mark.parametrize("seed_factor", [1.0, 1.2, None])
@pytest.mark.parametrize("tau", TAUS)
def test_noiseless_recovery_exact(tau, seed_factor):
    """τ to 0.1 %, t to 1 ms, both signs of t, with the right seed, a seed
    20 % off (which the cospectrum rejects) and none."""
    for t in _ts(tau):
        tp = _fit(_gas(tau, t), None if seed_factor is None else tau * seed_factor)
        assert tp is not None and tp.tf_model == 'iir_phase' and tp.b is None
        assert _tau(tp) == pytest.approx(tau, rel=1e-3), (tau, t)
        assert tp.t_lpf == pytest.approx(t, abs=1e-3), (tau, t)


def test_positive_t_is_not_railed_to_zero():
    """The symptom on DE-Sor, DE-Geb and BE-Dor: H₂O τ = 1.5 s with
    Peltola's t = 0.63τ came back with t_lpf = 0 from the old fit."""
    tp = _fit(_gas(1.5, 0.945), 1.5)
    assert tp.t_lpf == pytest.approx(0.945, abs=1e-3)


@pytest.mark.parametrize("tau", TAUS)
def test_noisy_recovery_within_tolerance(tau):
    """10 % per FFT line, three draws, the power-spectral seed right: τ within
    15 %, t within 0.08 s, and the fit never costs more than the true
    parameters, so it reached the global minimum."""
    for draw in range(3):
        for t in _ts(tau):
            gas = _gas(tau, t, s=0.10, seed=draw)
            tp = _fit(gas, tau)
            assert _tau(tp) == pytest.approx(tau, rel=0.15), (tau, t, draw)
            assert tp.t_lpf == pytest.approx(t, abs=0.08), (tau, t, draw)
            assert _cost(gas, _tau(tp), tp.t_lpf) <= _cost(gas, tau, t) * (1 + 1e-9)


def test_mirror_minimum_takes_the_smaller_lag():
    """Below the cut-off H·H_p ≈ cos(2πf(t − τ)): t and 2τ − t fit alike.
    At τ = 0.1 s (cut-off 1.6 Hz, at the band's top) the noise picks the
    mirror of t = −0.08 s, near +0.28 s, in some draws; the fit keeps the
    smaller correction to the pipeline's lag in every one."""
    tau, t = 0.1, -0.08
    ts = np.arange(-1.0, 1.0001, 0.02)
    w = BC[BAND].astype(float)
    mirror_wins = 0
    for draw in range(10):
        gas = _gas(tau, t, s=0.25, seed=draw)
        prof = _hhp_profile_cost(F[BAND], gas[BAND], REF[BAND], w, tau, ts, 1e-6, 1e6)
        mirror_wins += ts[int(np.argmin(prof))] > 0.15
        assert _fit(gas, tau).t_lpf == pytest.approx(t, abs=0.1), draw
    assert mirror_wins >= 1, "no draw puts the lowest cost at the mirror"


def test_valley_keeps_the_power_spectral_tau():
    """A band that ends below the cut-off (τ = 1 s, fit to 0.06 Hz) sees only
    τ² − τt + t²/2: τ slides along the valley. Held at the seed, τ is the
    power spectrum's."""
    band = (F >= 0.005) & (F <= 0.06)
    for draw in range(3):
        rng = np.random.default_rng(draw)
        gas = REF * tf_iir_with_phase(F, 1.0, 0.63) + 0.01 * np.abs(REF) * rng.standard_normal(len(F))
        assert _tau(_fit(gas, 1.0, band)) == pytest.approx(1.0, rel=1e-6), draw


def test_no_noise_term_or_denoising_for_cospectra():
    """A cospectrum carries no white-noise floor: psa_a21 adds no f·b term and
    linear denoises nothing, so every noise method gives the same fit."""
    gas = _gas(0.7, 0.441, s=0.1)
    fits = [fit_iir_tf(F, gas, REF, (0.005, 2.0), noise_method=m, fitting_method='h_hp',
                       hfn_fmin=1.0, bin_counts=BC, tau_seed=0.7)[0]
            for m in ('psa_a21', 'linear', 'none')]
    assert all(tp.b is None and tp.noise_method == 'h_hp' for tp in fits)
    assert {(tp.fc, tp.Fn, tp.t_lpf) for tp in fits} == {(fits[0].fc, fits[0].Fn, fits[0].t_lpf)}


def test_seed_for_and_rolling_seeds():
    assert _seed_for({30: 0.2, 70: 1.1}, 70) == 1.1
    assert _seed_for({30: 0.2, 70: 1.1}, 60) == 1.1
    assert _seed_for({30: 0.2, 70: 1.1}, 50) == 0.2  # a tie goes to the lower class
    assert _seed_for({}, 50) is None
    cfg = SpectralAssessmentConfig(tf_source="psa")
    ens = {'f_bins': F, 'gas_spec': REF / (1 + (F / 0.5) ** 2), 'ref_spec': REF,
           'bin_counts': BC}
    pooled = _rolling_psa_seeds(ens, (0.005, 2.0), cfg)
    assert pooled[None] == pytest.approx(1 / (2 * math.pi * 0.5), rel=0.02)
    per_rh = _rolling_psa_seeds({'rh_ensembles': {40: ens, 80: ens}}, (0.005, 2.0), cfg)
    assert set(per_rh) == {40, 80}
    assert _rolling_psa_seeds(None, (0.005, 2.0), cfg) == {}


def _dataset(n_slots=60, fc_psa=0.5, tau_co=0.5, t_co=0.3, seed=7):
    """Power spectra attenuated at fc_psa; cospectra by H·H_p(tau_co, t_co)."""
    rng = np.random.default_rng(seed)
    f = np.logspace(-2, np.log10(5), 100)
    ref = 10.0 * f / (1 + 10 * f) ** 1.7
    summary, spectra = [], []
    for ts in pd.date_range('2025-06-01', periods=n_slots, freq='30min'):
        cov_t = 0.05 + 0.005 * rng.standard_normal()
        cov_c = 0.005 + 0.0005 * rng.standard_normal()
        summary.append({'timestamp': ts, 'cov_w_T_SONIC@A': cov_t,
                        'cov_w_CO2_MIXING_RATIO@B': cov_c, 'friction_velocity': 0.35,
                        'rh': 50.0, 'qc_hf5_W@A': 0.1, 'qc_hf5_T_SONIC@A': 0.1,
                        'qc_hf5_CO2_MIXING_RATIO@B': 0.1, 'wind_speed': 3.0,
                        'stability': -0.05})
        s_gas = 0.98 * ref / (1 + (f / fc_psa) ** 2)
        spectra.append({'timestamp': ts, 'freq_bins': f.tolist(),
                        'S_T_SONIC@A': ref.tolist(), 'S_CO2_MIXING_RATIO@B': s_gas.tolist(),
                        'Co_T_SONIC@A_W@A': (cov_t * ref).tolist(),
                        'Co_CO2_MIXING_RATIO@B_W@A':
                            (cov_c * ref * tf_iir_with_phase(f, tau_co, t_co)).tolist(),
                        'fft_var_T_SONIC@A': float(np.sum(ref)),
                        'fft_var_CO2_MIXING_RATIO@B': float(np.sum(s_gas))})
    cmap = {'cov_w_Ts': 'cov_w_T_SONIC@A', 'cov_w_co2': 'cov_w_CO2_MIXING_RATIO@B',
            'S_Ts': 'S_T_SONIC@A', 'S_co2': 'S_CO2_MIXING_RATIO@B',
            'Co_w_Ts': 'Co_T_SONIC@A_W@A', 'Co_w_co2': 'Co_CO2_MIXING_RATIO@B_W@A',
            'qc_hf5_W': 'qc_hf5_W@A', 'qc_hf5_Ts': 'qc_hf5_T_SONIC@A',
            'qc_hf5_co2': 'qc_hf5_CO2_MIXING_RATIO@B'}
    return pd.DataFrame(summary), pd.DataFrame(spectra), cmap


def test_cospectral_assessment_is_seeded_by_the_power_fit(monkeypatch):
    """Under tf_source = csa every class's H·H_p fit receives τ of the power
    fit of the same gas and class; the fit recovers the cospectrum's own τ
    and t (here the power spectra say 0.32 s, the cospectra 0.5 s: the
    cospectrum rejects the seed)."""
    seeds = []
    real = sa._fit_iir_h_hp

    def spy(*args, tau_seed=None, **kw):
        seeds.append(tau_seed)
        return real(*args, tau_seed=tau_seed, **kw)

    monkeypatch.setattr(sa, '_fit_iir_h_hp', spy)
    summary, spectra, cmap = _dataset()
    cfg = SpectralAssessmentConfig(tf_source='csa', min_samples_per_class=5,
                                   snr_gate=False, default_fit_range=(0.01, 5.0))
    result = spectral_assessment(spectra, summary, cfg, cmap, gases=('co2',))
    assert seeds and all(s == pytest.approx(1 / (2 * math.pi * 0.5), rel=0.05) for s in seeds)
    (tp,) = [tp for (g, _c), tp in result.tf_params.items() if g == 'co2']
    assert _tau(tp) == pytest.approx(0.5, rel=1e-3)
    assert tp.t_lpf == pytest.approx(0.3, abs=1e-3)


def test_power_assessment_runs_no_seed_pass(monkeypatch):
    """The default power-spectral assessment fits no H·H_p and makes no
    second pass."""
    calls = []
    monkeypatch.setattr(sa, '_psa_tau_seeds', lambda *a, **k: calls.append(1) or {})
    summary, spectra, cmap = _dataset()
    cfg = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5, snr_gate=False)
    result = spectral_assessment(spectra, summary, cfg, cmap, gases=('co2',))
    assert not calls
    assert all(tp.t_lpf is None for tp in result.tf_params.values())

"""Spectra-selection modes: eddypro parity + SNR-based optimal.

Unit-tests the selection mechanics (scalar gate + reasons, upper bounds,
mode-aware RH intervals, SNR gate, per-bin floor, flagged back-fill, the
selection report). The emergent per-site parity and the snr_min value are
validated on the cluster (scripts/sweep_snr_min.py), not here.
"""
import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    TFParams,
    _selection_reason,
    _classify_interval,
    _spectrum_snr_at,
    _finalize_ensembles,
    _backfill_sparse_classes,
    accumulate_ensembles,
    gas_cov_bounds,
)
from fluxit.steps.flux.spectral_assessment_io import _config_to_dict, _dict_to_config


# ── Scalar gate + rejection reasons ───────────────────────────────────────
class TestSelectionReason:
    def _args(self, cov_Ts=0.05, cov_gas=1e-6, ustar=0.3, row=None):
        return dict(cov_w_Ts=cov_Ts, cov_w_gas=cov_gas, ustar=ustar,
                    row=row or {}, hf5_w_col=None, hf5_Ts_col=None,
                    hf5_gas_col=None)

    def _call(self, config, gas="co2", cov_threshold=None, **over):
        a = self._args()
        a.update(over)
        # The bounds the accumulation passes: a mixing ratio's, kinematic.
        lo, hi = gas_cov_bounds(gas, config, "cov_w_CO2_MIXING_RATIO@B", None)
        thr = cov_threshold if cov_threshold is not None else lo
        return _selection_reason(a['cov_w_Ts'], a['cov_w_gas'], a['ustar'],
                                 a['row'], a['hf5_w_col'], a['hf5_Ts_col'],
                                 a['hf5_gas_col'], config, thr, gas=gas, cov_upper=hi)

    def test_pass(self):
        assert self._call(SpectralAssessmentConfig(tf_source="psa")) is None

    def test_low_H(self):
        assert self._call(SpectralAssessmentConfig(tf_source="psa"), cov_w_Ts=1e-4) == "low_H"

    def test_high_H(self):
        c = SpectralAssessmentConfig(tf_source="psa", max_cov_w_Ts=0.1)
        assert self._call(c, cov_w_Ts=0.2) == "high_H"

    def test_low_flux(self):
        assert self._call(SpectralAssessmentConfig(tf_source="psa"), cov_w_gas=1e-12) == "low_flux"

    def test_high_flux(self):
        c = SpectralAssessmentConfig(tf_source="psa", max_cov_w_gas=1e-5)
        assert self._call(c, cov_w_gas=2e-5) == "high_flux"

    def test_low_ustar(self):
        assert self._call(SpectralAssessmentConfig(tf_source="psa"), ustar=0.01) == "low_ustar"

    def test_high_ustar(self):
        c = SpectralAssessmentConfig(tf_source="psa", max_ustar=1.0)
        assert self._call(c, ustar=2.0) == "high_ustar"

    def test_hf5_optimal(self):
        c = SpectralAssessmentConfig(tf_source="psa", max_hf5_pct=4.0)  # optimal default
        r = _selection_reason(0.05, 1e-6, 0.3, {'hf5w': 10.0},
                              'hf5w', None, None, c, c.min_cov_w_gas, gas="co2")
        assert r == "hf5"

    def test_hf5_disabled_in_eddypro(self):
        c = SpectralAssessmentConfig(tf_source="psa", selection='eddypro', max_hf5_pct=4.0)
        r = _selection_reason(0.05, 1e-6, 0.3, {'hf5w': 10.0},
                              'hf5w', None, None, c, c.min_cov_w_gas, gas="co2")
        assert r is None   # hf5 has no EddyPro equivalent → not applied

    def test_skip_qc_passes_finite(self):
        c = SpectralAssessmentConfig(tf_source="psa", skip_qc=True)
        assert self._call(c, cov_w_Ts=1e-9) is None


# ── Mode-aware RH intervals ────────────────────────────────────────────────
class TestRhIntervals:
    def _cls(self, rh, selection):
        c = SpectralAssessmentConfig(tf_source="psa", selection=selection)
        return _classify_interval(pd.Timestamp('2025-06-01'), rh, True, c)

    def test_eddypro_drops_boundary(self):
        assert self._cls(15.0, 'eddypro') is None      # exact boundary → dropped
        assert self._cls(3.0, 'eddypro') is None        # RH <= 5 → dropped
        assert self._cls(97.0, 'eddypro') is None       # RH >= 95 → dropped
        assert self._cls(12.0, 'eddypro') == 10         # interior → classed

    def test_optimal_covers_full_range(self):
        assert self._cls(3.0, 'optimal') == 10          # RH <= 5 → first class
        assert self._cls(97.0, 'optimal') == 90         # RH >= 95 → last class
        assert self._cls(15.0, 'optimal') == 20         # boundary → upper class
        assert self._cls(52.0, 'optimal') == 50


# ── SNR gate ───────────────────────────────────────────────────────────────
class TestSpectrumSnr:
    def test_none_when_too_few_hf_bins(self):
        f = np.array([0.1, 0.2, 0.3])
        assert _spectrum_snr_at(f, np.ones(3), hfn_fmin=1.0, f_top=2.0) is None

    def test_high_when_signal_dominates(self):
        f = np.logspace(np.log10(0.5), np.log10(5.0), 40)
        spec = 0.1 * f                              # flat noise floor (of = 0.1)
        idx = int(np.argmin(np.abs(f - 2.0)))
        spec[idx] = 10.0                            # big signal at f_top
        snr = _spectrum_snr_at(f, spec, hfn_fmin=1.0, f_top=2.0)
        assert snr is not None and snr > 5.0

    def test_low_when_noise_dominates(self):
        f = np.logspace(np.log10(0.5), np.log10(5.0), 40)
        spec = 0.1 * f                              # pure noise floor, no signal
        snr = _spectrum_snr_at(f, spec, hfn_fmin=1.0, f_top=2.0)
        assert snr is not None and abs(snr) < 0.5


# ── Per-bin sample floor ───────────────────────────────────────────────────
class TestPerBinFloor:
    def test_sparse_bins_dropped_to_nan(self):
        n = 4
        ens = {'c0': {
            'f_bins': np.array([0.1, 1.0, 3.0, 5.0]),
            'bin_counts': None,
            'gas_sum': np.array([10.0, 10.0, 10.0, 10.0]),
            'ref_sum': np.array([10.0, 10.0, 10.0, 10.0]),
            'count': np.array([10, 10, 2, 10]),   # bin 2 under-populated
            'n_intervals': 30,
        }}
        c = SpectralAssessmentConfig(tf_source="psa", min_samples_per_bin=5, min_samples_per_class=1)
        out = _finalize_ensembles(ens, 'co2', c)['c0']
        assert np.isnan(out['gas_spec'][2]) and np.isnan(out['ref_spec'][2])
        assert np.isfinite(out['gas_spec'][0]) and np.isfinite(out['gas_spec'][3])

    def test_floor_zero_keeps_all(self):
        ens = {'c0': {
            'f_bins': np.array([0.1, 1.0]), 'bin_counts': None,
            'gas_sum': np.array([10.0, 10.0]), 'ref_sum': np.array([10.0, 10.0]),
            'count': np.array([1, 1]), 'n_intervals': 5,
        }}
        c = SpectralAssessmentConfig(tf_source="psa", min_samples_per_bin=0, min_samples_per_class=1)
        out = _finalize_ensembles(ens, 'co2', c)['c0']
        assert np.isfinite(out['gas_spec']).all()


# ── Flagged back-fill ──────────────────────────────────────────────────────
class TestBackfill:
    def _tp(self, fc):
        return TFParams(fc=fc, Fn=1.0, tf_model='iir')

    def test_fills_missing_class_flagged_carried(self):
        tf = {('h2o', 10): self._tp(2.0), ('h2o', 30): self._tp(1.0),
              ('h2o', 40): self._tp(0.8)}
        n = _backfill_sparse_classes(tf, 'h2o', [10, 20, 30, 40])
        assert n == 1
        assert ('h2o', 20) in tf
        assert tf[('h2o', 20)].carried is True
        # fitted classes untouched
        assert tf[('h2o', 10)].carried is False

    def test_no_fill_below_three_fitted(self):
        tf = {('h2o', 10): self._tp(2.0), ('h2o', 30): self._tp(1.0)}
        n = _backfill_sparse_classes(tf, 'h2o', [10, 20, 30, 40])
        assert n == 0 and ('h2o', 20) not in tf


# ── Config round-trip ──────────────────────────────────────────────────────
def test_selection_config_round_trip():
    c = SpectralAssessmentConfig(tf_source="psa", selection='eddypro', snr_gate=True, snr_min=5.0,
                                 min_samples_per_bin=7, max_ustar=2.0,
                                 max_cov_w_Ts=0.5, max_cov_w_gas=1e-4)
    c2 = _dict_to_config(_config_to_dict(c))
    assert c2.selection == 'eddypro'
    assert c2.snr_gate is True and c2.snr_min == 5.0
    assert c2.min_samples_per_bin == 7 and c2.max_ustar == 2.0
    assert c2.max_cov_w_Ts == 0.5 and c2.max_cov_w_gas == 1e-4


# ── Selection report (end-to-end through accumulate_ensembles) ─────────────
def _tiny_dataset(n=40, cov_gas=5e-3, seed=1):
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2025-01-01', periods=n, freq='30min')
    f = np.logspace(-2, np.log10(5), 60)
    ref = 10.0 * f / (1 + 10 * f) ** 1.7
    gas = 0.98 * ref / (1 + (f / 0.5) ** 2)
    srows, prows = [], []
    for t in ts:
        srows.append({'timestamp': t,
                      'cov_w_T_SONIC@A': 0.05, 'cov_w_CO2_MIXING_RATIO@B': cov_gas,
                      'friction_velocity': 0.3, 'rh': 50.0,
                      'fft_var_CO2_MIXING_RATIO@B': 1.0, 'fft_var_T_SONIC@A': 1.0})
        prows.append({'timestamp': t, 'freq_bins': f.tolist(),
                      'S_T_SONIC@A': ref.tolist(),
                      'S_CO2_MIXING_RATIO@B': gas.tolist()})
    return pd.DataFrame(srows), pd.DataFrame(prows)


_CMAP = {'S_Ts': 'S_T_SONIC@A', 'S_co2': 'S_CO2_MIXING_RATIO@B',
         'cov_w_Ts': 'cov_w_T_SONIC@A', 'cov_w_co2': 'cov_w_CO2_MIXING_RATIO@B'}


def test_selection_report_populated():
    summary, spectra = _tiny_dataset()
    cfg = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5)
    sel: dict = {}
    ens = accumulate_ensembles(spectra, summary, 'co2', cfg, _CMAP,
                               sorbing=False, selection_out=sel)
    assert ens                                  # a class was built
    assert sel['n_accepted'] == 40              # all slots pass the gate
    assert 'reasons' in sel and 'per_class' in sel
    assert sel['per_class']['0']['n_slots'] == 40


def test_selection_report_records_low_flux():
    # cov_gas below the CO2 threshold → every slot rejected 'low_flux'.
    summary, spectra = _tiny_dataset(cov_gas=1e-12)
    cfg = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5)
    sel: dict = {}
    accumulate_ensembles(spectra, summary, 'co2', cfg, _CMAP,
                         sorbing=False, selection_out=sel)
    assert sel['n_accepted'] == 0
    assert sel['reasons'].get('low_flux', 0) == 40


# ── Bug 2: the SNR gate actually fires ─────────────────────────────────────
def _realistic(noise_psd, fc=0.5, n=60):
    f = np.logspace(-2, np.log10(5), n)
    ref = 10.0 * f / (1 + 10 * f) ** 1.7
    sig = 0.98 * ref / (1 + (f / fc) ** 2)
    return f, ref, sig + noise_psd * f          # white noise = flat PSD → +psd·f


class TestSnrFires:
    def test_clean_high_noise_low(self):
        f, _ref, clean = _realistic(1e-4)
        _f, _r, inflated = _realistic(5e-3)
        assert _spectrum_snr_at(f, clean, 1.0, 2.0) > 3.0        # kept
        assert _spectrum_snr_at(f, inflated, 1.0, 2.0) < 1.0     # rejected

    def test_gate_rejects_noise_dominated_gas(self):
        f, ref, gas = _realistic(5e-3)          # gas noise-inflated at f_top
        srows, prows = [], []
        for t in pd.date_range('2025-01-01', periods=30, freq='30min'):
            srows.append({'timestamp': t, 'cov_w_T_SONIC@A': 0.05,
                          'cov_w_CO2_MIXING_RATIO@B': 5e-3, 'friction_velocity': 0.3,
                          'rh': 50.0, 'fft_var_CO2_MIXING_RATIO@B': 1.0,
                          'fft_var_T_SONIC@A': 1.0})
            prows.append({'timestamp': t, 'freq_bins': f.tolist(),
                          'S_T_SONIC@A': ref.tolist(),
                          'S_CO2_MIXING_RATIO@B': gas.tolist()})
        cfg = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5, snr_gate=True,
                                       snr_min=3.0, sampling_frequency=10.0)
        sel: dict = {}
        accumulate_ensembles(pd.DataFrame(srows), pd.DataFrame(prows), 'co2',
                             cfg, _CMAP, sorbing=False, selection_out=sel)
        assert sel['snr_gate'] == 'on'
        assert sel['reasons'].get('snr', 0) > 0     # the gate fired (Bug 2)

    def test_gate_off_records_no_snr(self):
        summary, spectra = _tiny_dataset()
        cfg = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5, snr_gate=False)
        sel: dict = {}
        accumulate_ensembles(spectra, summary, 'co2', cfg, _CMAP,
                             sorbing=False, selection_out=sel)
        assert 'snr' not in sel['reasons']


# ── Bug 1 guardrails ────────────────────────────────────────────────────────
def test_crossed_bounds_raise():
    from fluxit.run import _validate_selection_bounds
    # h2o min override (default 1.1e-5) exceeds a too-low max → crossed window.
    c = SpectralAssessmentConfig(tf_source="psa", max_cov_w_gas_overrides={'h2o': 1e-6})
    with pytest.raises(ValueError, match="crossed"):
        _validate_selection_bounds(c)


def test_valid_bounds_do_not_raise():
    from fluxit.run import _validate_selection_bounds
    c = SpectralAssessmentConfig(tf_source="psa", max_cov_w_gas_overrides={'h2o': 5.46e-4})
    _validate_selection_bounds(c)   # 1.1e-5 < 5.46e-4 → fine


# A species with no accepted slot gets no fit and the run goes on (fluxit-205):
# tests/test_spectral_gas_without_half_hours.py.


# ── Railed-fc band-pass: mode-dependent, no short-circuit ──────────────────
def _railed_inputs(mode, railed_fc=5.0, fs=10.0):
    from fluxit.aggregates import SonicResults
    from fluxit.steps.flux.spectral_assessment import (
        TFParams, SpectralAssessmentResult)
    tp = TFParams(fc=railed_fc, Fn=1.0, tf_model='iir',
                  unresolved=True, rolloff_diag='unrepresentable')
    # The railed-fc band-pass reads railed_bandpass (independently settable).
    sacfg = SpectralAssessmentConfig(tf_source="psa", railed_bandpass=mode, sampling_frequency=fs)
    sa = SpectralAssessmentResult(
        tf_params={('co2', 0): tp}, h2o_fc_model=None, ibrom_stable=None,
        ibrom_unstable=None, config=sacfg, classification_mode='static')
    res = SonicResults(anemometer_id='A')
    res.cv = {'W@A': {'CO2_MIXING_RATIO@B': 5e-6, 'T_SONIC@A': 0.05}}
    res.tu = {'WS': 2.0, 'ZL': -0.1}
    res.st = {'T_SONIC@A': 293.15}
    res.td = {'RHO_CP': 1200.0, 'RHO_DRY': 40.0, 'RHO_WET': 41.0, 'LAMBDA': 2.45e6}
    md = {'z': {'A': 3.5}, 'd': 0.0, 'Site': {'sampling_frequency': fs},
          '_slot_epoch_utc': 1_700_000_000}
    f = np.logspace(-2, np.log10(5), 60)
    co = 10.0 * f / (1 + 10 * f) ** 1.7          # variance-preserving f·Co_wTs
    return {}, md, res, sa, (f, co)


class TestRailedBandPassModes:
    def _run(self, selection):
        from fluxit.steps.flux.spectral_corrections import (
            _compute_in_situ_correction)
        cfg, md, res, sa, co = _railed_inputs(selection)
        _compute_in_situ_correction(cfg, md, res, sa, co)
        col = 'CO2_MIXING_RATIO@B'
        return (res.scf['W@A'][col], res.scf_path['W@A'][col],
                res.scf_reason['W@A'][col])

    def test_eddypro_railed_runs_full_bandpass(self):
        # A railed fc is an ordinary cut-off: its IIR attenuates the HF end, so
        # the band-pass integration yields BPCF > 1 (not collapsed to 1/ADDCF).
        # It stays 'direct' in the PATH; the diagnostic lives in the reason.
        scf, path, reason = self._run('eddypro')
        assert scf > 1.02
        assert path == 'direct' and reason == 'unrepresentable'

    def test_optimal_railed_neutralizes_lowpass(self):
        # Experimental low-pass term forced to 1; high-pass/ADDCF (none here)
        # would still apply. Path 'direct', reason carries the diagnostic.
        scf, path, reason = self._run('optimal')
        assert scf == 1.0
        assert path == 'direct' and reason == 'unrepresentable'

    def test_eddypro_exceeds_optimal(self):
        # The parity fix: eddypro no longer collapses a railed slot to optimal's
        # baseline.
        scf_ep, _, _ = self._run('eddypro')
        scf_opt, _, _ = self._run('optimal')
        assert scf_ep > scf_opt

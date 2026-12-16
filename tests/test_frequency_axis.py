"""Frequency-axis parity fixes (found during the five-site EddyPro comparison).

Part A — the sampling frequency must come from the metadata (a property of the
acquisition system), never a silent ``or 20`` default, and is cross-checked
against the data's own row count.
Part C — advisory Nyquist checks: warn when the HF-noise floor or a fitted
cut-off sits at/above Nyquist; a railed fit is marked unresolved.

(The former Part B ``band`` switch was removed — see EP_DIFFERENCES.md,
"Resolved non-difference: EddyPro's ensemble output is one bin short of its
fit". EddyPro fits the full band and only prints one bin fewer.)
"""
import logging

import numpy as np
import pytest

from fluxit.onboard import (
    resolve_onboard_sampling_frequency,
    _warn_if_sampling_frequency_mismatches_data,
)
from fluxit.aggregates import Aggregates, SonicResults
from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    TFParams,
    _hfn_at_nyquist_warning,
    _fc_above_nyquist_warning,
    _ratio_lowfreq_logslope,
    _classify_railed_fc,
)
from fluxit.steps.flux.spectral_assessment_io import (
    _config_to_dict,
    _dict_to_config,
)
from fluxit.run import _flatten_downstream


def _md(fs=None):
    site = {}
    if fs is not None:
        site["sampling_frequency"] = fs
    return {"Site": site}


# ── Part A ────────────────────────────────────────────────────────────────
class TestOnboardSamplingFrequency:
    def test_metadata_is_used(self):
        assert resolve_onboard_sampling_frequency(_md(10), {}) == 10.0

    def test_metadata_wins_over_cfg(self, caplog):
        with caplog.at_level(logging.WARNING):
            fs = resolve_onboard_sampling_frequency(_md(10), {"raw.sample_hz": 20})
        assert fs == 10.0
        assert any("metadata wins" in r.message for r in caplog.records)

    def test_cfg_fallback_when_metadata_absent(self, caplog):
        with caplog.at_level(logging.WARNING):
            fs = resolve_onboard_sampling_frequency(_md(None), {"raw.sample_hz": 10})
        assert fs == 10.0
        assert any("absent from metadata" in r.message for r in caplog.records)

    def test_both_absent_is_fatal(self):
        # This is the whole point: no silent default to 20.
        with pytest.raises(ValueError, match="Sampling frequency is undefined"):
            resolve_onboard_sampling_frequency(_md(None), {})

    def test_no_silent_20(self):
        # A 10 Hz site with no raw.sample_hz must resolve to 10, never 20.
        assert resolve_onboard_sampling_frequency(_md(10), {}) == 10.0


class TestSamplingFrequencyCrossCheck:
    def test_factor_two_warns(self, caplog):
        # declared 10 Hz, but 36000 rows over 1800 s implies 20 Hz.
        with caplog.at_level(logging.WARNING):
            _warn_if_sampling_frequency_mismatches_data(10.0, 36000, 1800.0)
        assert any("disagrees with the data" in r.message for r in caplog.records)

    def test_consistent_is_quiet(self, caplog):
        with caplog.at_level(logging.WARNING):
            _warn_if_sampling_frequency_mismatches_data(10.0, 18000, 1800.0)
        assert not any("disagrees" in r.message for r in caplog.records)

    def test_small_gap_tolerated(self, caplog):
        # ~7% short from record gaps must not trip the 15% tolerance.
        with caplog.at_level(logging.WARNING):
            _warn_if_sampling_frequency_mismatches_data(10.0, 16800, 1800.0)
        assert not any("disagrees" in r.message for r in caplog.records)


# ── Assessment config round-trip ──────────────────────────────────────────
class TestAssessmentConfigRoundTrip:
    def test_sampling_frequency_round_trips(self):
        c = SpectralAssessmentConfig(sampling_frequency=10.0)
        c2 = _dict_to_config(_config_to_dict(c))
        assert c2.sampling_frequency == 10.0


# ── Part C ────────────────────────────────────────────────────────────────
class TestNyquistWarnings:
    def test_hfn_at_nyquist_warns(self):
        # 10 Hz site, hfn_fmin=5.0 == Nyquist.
        assert _hfn_at_nyquist_warning(5.0, 10.0) is not None

    def test_hfn_below_nyquist_silent(self):
        assert _hfn_at_nyquist_warning(1.0, 10.0) is None

    def test_hfn_no_fs_silent(self):
        assert _hfn_at_nyquist_warning(5.0, None) is None

    def test_fc_above_nyquist_warns(self):
        # EddyPro's FI-Sii CO2: fc=95.86 Hz against a 5 Hz Nyquist.
        assert _fc_above_nyquist_warning(95.86, 10.0) is not None

    def test_fc_below_nyquist_silent(self):
        assert _fc_above_nyquist_warning(1.7, 10.0) is None

    def test_fc_none_silent(self):
        assert _fc_above_nyquist_warning(None, 10.0) is None


# ── Part C-revised: unresolved (railed) fc ────────────────────────────────
class TestRolloffSlope:
    def test_flat_ratio_slope_near_zero(self):
        f = np.logspace(-3, 0, 60)
        one = np.ones_like(f)
        assert abs(_ratio_lowfreq_logslope(f, one, one, f_min=1e-3)) < 1e-6

    def test_declining_ratio_negative_slope(self):
        f = np.logspace(-3, 0, 60)
        ref = np.ones_like(f)
        gas = ref * (f[0] / f)   # ratio ∝ 1/f → slope ≈ -1 per decade
        assert _ratio_lowfreq_logslope(f, gas, ref, f_min=1e-3) < -0.5

    def test_too_few_bins_returns_none(self):
        f = np.array([1e-3, 2e-3])
        assert _ratio_lowfreq_logslope(f, np.ones(2), np.ones(2), 1e-3) is None


class TestClassifyRailedFc:
    def _declining(self):
        f = np.logspace(-3, np.log10(5.0), 60)
        ref = np.ones_like(f)
        gas = ref * (f[0] / f)   # monotonic decline from f_min
        return f, gas, ref

    def test_railed_above_nyquist_is_unrepresentable(self):
        # FI-Sii CO2: fc=95.86 Hz vs a 5 Hz Nyquist, ratio declining from f_min.
        f, gas, ref = self._declining()
        tp = TFParams(fc=95.86, Fn=1.0, tf_model='iir')
        _classify_railed_fc(tp, f, gas, ref, (1e-3, 2.0), fs=10.0)
        assert tp.unresolved and tp.rolloff_diag == 'unrepresentable'

    def test_railed_with_flat_ratio_is_no_rolloff(self):
        f = np.logspace(-3, np.log10(5.0), 60)
        one = np.ones_like(f)
        tp = TFParams(fc=95.86, Fn=1.0, tf_model='iir')
        _classify_railed_fc(tp, f, one, one, (1e-3, 2.0), fs=10.0)
        assert tp.unresolved and tp.rolloff_diag == 'no_rolloff'

    def test_resolved_fc_left_untouched(self):
        f, gas, ref = self._declining()
        tp = TFParams(fc=1.5, Fn=1.0, tf_model='iir')   # below Nyquist, not railed
        _classify_railed_fc(tp, f, gas, ref, (1e-3, 2.0), fs=10.0)
        assert not tp.unresolved and tp.rolloff_diag is None

    def test_railed_to_upper_bound_without_fs(self):
        # No fs (external assessment): the ~100 Hz optimiser bound still trips it.
        f, gas, ref = self._declining()
        tp = TFParams(fc=100.0, Fn=1.0, tf_model='iir')
        _classify_railed_fc(tp, f, gas, ref, (1e-3, 2.0), fs=None)
        assert tp.unresolved

    def test_fc_kept_not_nulled(self):
        f, gas, ref = self._declining()
        tp = TFParams(fc=95.86, Fn=1.0, tf_model='iir')
        _classify_railed_fc(tp, f, gas, ref, (1e-3, 2.0), fs=10.0)
        assert tp.fc == 95.86   # kept for diagnostics, flag carries the meaning


class TestScfPathReasonOutput:
    def test_flatten_emits_path_and_reason(self):
        sub = SonicResults(anemometer_id="A")
        sub.scf = {"W@A": {"CO2_MIXING_RATIO@B": 1.0}}
        sub.scf_path = {"W@A": {"CO2_MIXING_RATIO@B": "unresolved"}}
        sub.scf_reason = {"W@A": {"CO2_MIXING_RATIO@B": "unrepresentable"}}
        res = Aggregates()
        res.sa = {"A": sub}
        out = _flatten_downstream(res)
        assert out["FC_SCF_PATH"] == "unresolved"
        assert out["FC_SCF_PATH_REASON"] == "unrepresentable"

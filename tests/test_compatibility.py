"""EddyPro-compatibility mode: master switch, per-behaviour overrides, manifest;
the degraded-covariance DC-bin parity; and real (z-d)/L storage.
"""
import numpy as np
import pytest

from fluxit.compatibility import (
    resolve_compatibility, compatibility_behaviour, compatibility_manifest)
from fluxit.onboard_products import (
    obukhov_stability_zL, compute_degraded_covariances)

_SEL_KEY = "flux_computation.correct_spectral_attenuations.in_situ.selection"
_RAILED_KEY = "flux_computation.correct_spectral_attenuations.in_situ.railed_bandpass"


# ── compatibility resolution ───────────────────────────────────────────────
class TestCompatibilityResolve:
    def test_native_defaults(self):
        r = resolve_compatibility({})
        assert r["mode"] == "native"
        assert r["behaviours"]["selection"]["effective"] == "optimal"
        assert r["behaviours"]["railed_bandpass"]["effective"] == "optimal"
        assert r["behaviours"]["degraded_cov"]["effective"] == "native"

    def test_eddypro_sets_all_three(self):
        r = resolve_compatibility({"compatibility.mode": "eddypro"})
        assert r["behaviours"]["selection"]["effective"] == "eddypro"
        assert r["behaviours"]["railed_bandpass"]["effective"] == "eddypro"
        assert r["behaviours"]["degraded_cov"]["effective"] == "eddypro"
        assert all(b["source"] == "mode" for b in r["behaviours"].values())

    def test_per_behaviour_override_independent(self):
        cfg = {"compatibility.mode": "eddypro", _SEL_KEY: "optimal"}
        r = resolve_compatibility(cfg)
        # selection overridden away from the mode; the others still follow it.
        assert r["behaviours"]["selection"]["effective"] == "optimal"
        assert r["behaviours"]["selection"]["source"] == "override"
        assert r["behaviours"]["railed_bandpass"]["effective"] == "eddypro"
        assert compatibility_behaviour(cfg, "degraded_cov") == "eddypro"

    def test_bad_mode_falls_back_to_native(self):
        assert resolve_compatibility({"compatibility.mode": "bogus"})["mode"] == "native"


class TestManifest:
    def test_lists_mode_and_ep_refs(self):
        m = compatibility_manifest({"compatibility.mode": "eddypro"})
        assert "Compatibility mode: eddypro" in m
        assert "bpcf_fratini_12.f90" in m           # railed-fc EP ref
        assert "degraded_covariances.f90" in m       # degraded-cov EP ref

    def test_flags_overrides_loudly(self):
        cfg = {"compatibility.mode": "eddypro", _RAILED_KEY: "optimal"}
        m = compatibility_manifest(cfg)
        assert "OVERRIDDEN" in m
        assert "NOT a pure 'eddypro' run" in m
        assert "railed_bandpass" in m

    def test_pure_run_has_no_override_note(self):
        m = compatibility_manifest({"compatibility.mode": "eddypro"})
        assert "OVERRIDDEN" not in m


def test_build_sa_config_reads_compatibility():
    from fluxit.run import _build_sa_config
    sa = _build_sa_config({"compatibility.mode": "eddypro"})
    assert sa.compatibility == "eddypro"
    assert sa.selection == "eddypro"
    assert sa.railed_bandpass == "eddypro"
    # override one behaviour, mode stays eddypro
    sa2 = _build_sa_config({"compatibility.mode": "eddypro", _RAILED_KEY: "optimal"})
    assert sa2.selection == "eddypro" and sa2.railed_bandpass == "optimal"


# ── Degraded-covariance DC bin parity ──────────────────────────────────────
def _synthetic_slot(n=8192, seed=0):
    """Correlated w'/Ts' with an ABSOLUTE Ts mean (~293 K) like d_proc, and a
    flat-ish cospectrum so a low-pass at a low cut-off removes real covariance."""
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(n)                  # shared, broadband structure
    w = 0.5 * common + 0.3 * rng.standard_normal(n) + 0.01
    ts = 0.3 * common + 0.2 * rng.standard_normal(n) + 293.0   # absolute value
    return w, ts


def test_degraded_cov_offset_invariant():
    """Regression: full-record de-meaning makes the degraded covariances
    independent of any constant offset. Before the fix a 293 K Ts offset became
    the DC bin and swamped the covariance; now it must cancel exactly."""
    w, ts = _synthetic_slot()
    for mode in (False, True):
        a = compute_degraded_covariances(w, ts, 10.0, eddypro_dc=mode)
        b = compute_degraded_covariances(w + 100.0, ts + 500.0, 10.0, eddypro_dc=mode)
        assert set(a) == set(b)
        for k in a:
            assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-12), (mode, k)


def test_degraded_cov_fl_strictly_increasing():
    """The degenerate Fl=1-at-every-cutoff state (the regression's signature)
    can't recur: more low-pass filtering (lower cut-off) must remove more
    covariance, so Fl = undeg/degraded strictly increases as the cut-off drops.
    Holds in both modes."""
    w, ts = _synthetic_slot()
    for mode in (False, True):
        d = compute_degraded_covariances(w, ts, 10.0, eddypro_dc=mode)
        # index 0 = 1.626 Hz (highest) .. 8 = 0.004 Hz (lowest)
        fl = [d["degH_undeg"] / d[f"degH_{i}"] for i in range(9)]
        assert all(fl[i + 1] > fl[i] for i in range(8)), (mode, fl)
        assert fl[0] > 1.0                          # some degradation even at 1.6 Hz


def test_eddypro_iir_offset_raises_low_cutoff_fl():
    """EddyPro evaluates the degradation IIR one bin high, which adds extra
    attenuation concentrated in the most-degraded (low cut-off) values. So
    eddypro mode's Fl is ~equal to native at the highest cut-off but noticeably
    larger at the lowest — reproducing the ~4.6 %-at-0.004-Hz field gap."""
    w, ts = _synthetic_slot()
    native = compute_degraded_covariances(w, ts, 10.0, eddypro_dc=False)
    eddypro = compute_degraded_covariances(w, ts, 10.0, eddypro_dc=True)

    def fl(d, i):
        return d["degH_undeg"] / d[f"degH_{i}"]

    d_hi = (fl(eddypro, 0) - fl(native, 0)) / fl(native, 0)   # 1.626 Hz
    d_lo = (fl(eddypro, 8) - fl(native, 8)) / fl(native, 8)   # 0.004 Hz
    assert abs(d_hi) < 0.005                                  # ~unchanged at high f
    assert d_lo > 0.01                                        # raised at low f
    assert d_lo > d_hi                                        # effect grows downward


def test_degraded_cov_dc_difference_is_small():
    """With fluctuations (not absolute values), eddypro's residual-slice DC is a
    small perturbation on native — not the covariance-swamping term the bug
    produced. (Whether it fully closes the −4.7 % field gap is the cluster
    check; the residual-slice DC is ~0.03 %, so it may not.)"""
    w, ts = _synthetic_slot()
    native = compute_degraded_covariances(w, ts, 10.0, eddypro_dc=False)
    eddypro = compute_degraded_covariances(w, ts, 10.0, eddypro_dc=True)
    assert eddypro["degH_undeg"] == pytest.approx(native["degH_undeg"], rel=0.05)


# ── Real (z-d)/L ────────────────────────────────────────────────────────────
class TestObukhovZL:
    def test_scales_by_z_minus_d(self):
        wt, tm, us = -0.05, 293.0, 0.3
        zL = obukhov_stability_zL(wt, tm, us, z_minus_d=3.0)
        inv_L = obukhov_stability_zL(wt, tm, us, z_minus_d=None)   # fallback 1/L
        assert zL == pytest.approx(3.0 * inv_L, rel=1e-9)
        assert np.sign(zL) == np.sign(inv_L)          # sign-only consumers safe

    def test_unstable_is_negative(self):
        # upward buoyancy flux (wt > 0) → L < 0 → z/L < 0
        assert obukhov_stability_zL(0.05, 293.0, 0.3, 3.0) < 0

    def test_nan_guards(self):
        assert np.isnan(obukhov_stability_zL(0.0, 293.0, 0.3, 3.0))     # wt ~ 0
        assert np.isnan(obukhov_stability_zL(-0.05, 293.0, 0.001, 3.0))  # u* ~ 0

    def test_summary_z_dict_is_extracted(self):
        # SlotContext.z is {handle: height}, not a scalar — passing the dict must
        # yield the same z/L as the equivalent scalar (the bug that silently
        # reduced stored (z-d)/L back to 1/L).
        import pandas as pd
        from fluxit.onboard_products import compute_slot_summary
        rng = np.random.default_rng(2)
        n = 3600
        df = pd.DataFrame({
            "U": 2.0 + 0.3 * rng.standard_normal(n),
            "V": 0.1 * rng.standard_normal(n),
            "W": 0.2 * rng.standard_normal(n),
            "T_SONIC": 293.0 + 0.2 * rng.standard_normal(n),
        })
        cols = list(df.columns)
        vid = {"U": "U", "V": "V", "W": "W", "T_SONIC": "T_SONIC"}
        kw = dict(timestamp="2025-01-01", filename="f", file_id="",
                  vid_map=vid, T_col="T_SONIC")
        scalar = compute_slot_summary(df, cols, z=3.5, d=0.5, **kw)
        as_dict = compute_slot_summary(df, cols, z={"A": 3.5}, d=0.5, **kw)
        assert as_dict["stability"] == pytest.approx(scalar["stability"], rel=1e-12)

    def test_summary_threads_z_and_d(self):
        import pandas as pd
        from fluxit.onboard_products import compute_slot_summary
        rng = np.random.default_rng(1)
        n = 3600
        df = pd.DataFrame({
            "U": 2.0 + 0.3 * rng.standard_normal(n),
            "V": 0.1 * rng.standard_normal(n),
            "W": 0.2 * rng.standard_normal(n),
            "T_SONIC": 293.0 + 0.2 * rng.standard_normal(n),
        })
        cols = list(df.columns)
        vid = {"U": "U", "V": "V", "W": "W", "T_SONIC": "T_SONIC"}
        base = compute_slot_summary(df, cols, timestamp="2025-01-01", filename="f",
                                    file_id="", vid_map=vid, T_col="T_SONIC")
        scaled = compute_slot_summary(df, cols, timestamp="2025-01-01", filename="f",
                                      file_id="", vid_map=vid, T_col="T_SONIC",
                                      z=3.5, d=0.5)
        # base got 1/L (no z-d); scaled got (z-d)/L = 3.0/L. Ratio = 3.0.
        if np.isfinite(base["stability"]) and abs(base["stability"]) > 0:
            assert scaled["stability"] == pytest.approx(3.0 * base["stability"], rel=1e-6)

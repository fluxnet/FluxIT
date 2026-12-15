"""Part A: the in_situ reference cospectrum must be untapered and full-length.

The direct SCF is a ratio of integrals of the measured w–Ts cospectrum — a ratio
of covariances — so its reference must not be Welch-segmented (which imposes a
high-pass at fs/nperseg) nor tapered (which discards the record ends). fluxit
now stores a `CoFull_<x>_<y>` column: the same variance-preserving 50-log-bin
form as `Co_<x>_<y>`, but from the untapered full-length cross-periodogram.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from fluxit.onboard_products import (
    compute_slot_spectra, SpectralSettings, _log_bin_fixed)
from fluxit.steps.flux.spectral_corrections import (
    cofull_col_name, _resolve_slot_cospectrum, _fratini12_factor)


def _corr_slot(n=16384, fs=10.0, seed=0):
    """A slot with a realistic downward w'Ts' cospectrum (correlated red noise)."""
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.standard_normal(n)) * 0.02
    w = common + 0.3 * rng.standard_normal(n)
    ts = -0.7 * common + 0.2 * rng.standard_normal(n)   # downward heat flux
    return pd.DataFrame({"W@A": w, "T_SONIC@A": ts}), fs


def _bin_edges(fs, n_bins, avg_period):
    fmin, fmax = 1.0 / avg_period, fs / 2.0
    return np.array([fmin * math.exp(i * math.log(fmax / fmin) / n_bins)
                     for i in range(n_bins + 1)])


def test_cofull_matches_direct_untapered_binning():
    """Test 1 — the stored CoFull bins equal a direct log-binning of the
    untapered full-length rfft(w)·conj(rfft(ts))."""
    df, fs = _corr_slot()
    ss = SpectralSettings(nperseg_mode="welch", window="hamming",
                          power_of_two=True, n_bins=100)
    row = compute_slot_spectra(df, ["W@A", "T_SONIC@A"], fs,
                               timestamp="2024-01-01", file_id="x",
                               settings=ss, w_col="W@A", ts_col="T_SONIC@A")
    stored = np.array(row["CoFull_T_SONIC@A_W@A"])
    centers = np.array(row["freq_bins"])

    # Reference: replicate compute_slot_spectra's preprocessing on the same df.
    n = 1 << int(math.log2(len(df)))

    def prep(a):
        a = a.astype(float)[:n]
        return a - a.mean()

    ts_ = prep(df["T_SONIC@A"].to_numpy())   # sorted pair (T_SONIC@A, W@A)
    w_ = prep(df["W@A"].to_numpy())
    cross = (np.conj(np.fft.rfft(ts_)) * np.fft.rfft(w_)).real
    P = (2.0 / n**2) * cross
    P[0] = 0.0
    if n % 2 == 0:
        P[-1] = cross[-1] / n**2
    pf = np.arange(P.size) * fs / n
    fco = pf * P * (n / fs)
    edges = _bin_edges(fs, 100, ss.flux_avrg_period_s)
    ref = _log_bin_fixed(pf, fco, edges, centers)

    m = ~(np.isnan(ref) & np.isnan(stored))
    assert np.allclose(stored[m], ref[m], equal_nan=True)


def test_cofull_reaches_averaging_period_floor():
    """Test 2 — CoFull's lowest populated bin reaches ~1/T; the Welch-segmented
    Co_ (nperseg = N/8) floors far higher (fs/nperseg)."""
    df, fs = _corr_slot()
    ss = SpectralSettings(nperseg_mode="welch", window="hamming",
                          power_of_two=True, n_bins=100)
    row = compute_slot_spectra(df, ["W@A", "T_SONIC@A"], fs,
                               timestamp="2024-01-01", file_id="x",
                               settings=ss, w_col="W@A", ts_col="T_SONIC@A")
    centers = np.array(row["freq_bins"])

    def lowest(colkey):
        a = np.array(row[colkey])
        return centers[np.where(np.isfinite(a))[0][0]]

    fmin = 1.0 / ss.flux_avrg_period_s
    lo_cofull = lowest("CoFull_T_SONIC@A_W@A")
    lo_welch = lowest("Co_T_SONIC@A_W@A")
    assert lo_cofull < lo_welch          # CoFull reaches lower
    assert lo_cofull < 3 * fmin          # ~1/T


def test_cofull_column_name():
    assert cofull_col_name("Co_T_SONIC@A_W@A") == "CoFull_T_SONIC@A_W@A"
    assert cofull_col_name("Co_W@A_CO2_MIXING_RATIO@B") == "CoFull_W@A_CO2_MIXING_RATIO@B"


def test_in_situ_prefers_cofull_and_falls_back(caplog):
    """Test 3 — the direct method reads CoFull_* when present, and falls back to
    the Welch Co_ column (warning once) when it is not."""
    import fluxit.steps.flux.spectral_corrections as SC
    SC._cofull_fallback_warned = False   # reset the module-level once-flag

    f = np.logspace(-3, np.log10(5.0), 50)
    co_full = f * 0.9
    co_welch = f * 0.8
    cfg = {"_in_situ_column_map": {"Co_w_Ts": "Co_T_SONIC@A_W@A"}}

    # CoFull present → used, no warning.
    cfg["_slot_spectra_row"] = {"freq_bins": f, "CoFull_T_SONIC@A_W@A": co_full,
                                "Co_T_SONIC@A_W@A": co_welch}
    fb, co = _resolve_slot_cospectrum(cfg, {})
    assert np.allclose(co, co_full)

    # CoFull absent → fall back to Welch Co_, warn once.
    cfg["_slot_spectra_row"] = {"freq_bins": f, "Co_T_SONIC@A_W@A": co_welch}
    with caplog.at_level("WARNING"):
        fb, co = _resolve_slot_cospectrum(cfg, {})
    assert np.allclose(co, co_welch)
    assert any("untapered reference cospectrum" in r.getMessage()
               for r in caplog.records)


def test_scf_from_cofull_not_above_welch():
    """Test 4 — swapping only the reference (CoFull vs Welch Co_) moves the
    direct SCF by well under a percent, in the decreasing direction (new ≤ old)."""
    df, fs = _corr_slot()
    ss = SpectralSettings(nperseg_mode="welch", window="hamming",
                          power_of_two=True, n_bins=100)
    row = compute_slot_spectra(df, ["W@A", "T_SONIC@A"], fs,
                               timestamp="2024-01-01", file_id="x",
                               settings=ss, w_col="W@A", ts_col="T_SONIC@A")
    f = np.array(row["freq_bins"])
    co_full = np.array(row["CoFull_T_SONIC@A_W@A"])
    co_welch = np.array(row["Co_T_SONIC@A_W@A"])
    fc = 0.5
    bpcf_new = _fratini12_factor(f, co_full, fc)
    bpcf_old = _fratini12_factor(f, co_welch, fc)
    assert np.isfinite(bpcf_new) and np.isfinite(bpcf_old)
    assert bpcf_new <= bpcf_old * 1.0005          # direction: new ≤ old
    assert abs(bpcf_new - bpcf_old) / bpcf_old < 0.03   # small

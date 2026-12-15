"""Narrow spectral peaks found by the reduction at full resolution
(``fluxit.spectral_peaks``, fluxit-114, DESIGN.md D26).

The detector must claim nothing in a clean spectrum, white or -5/3, and
must find a sine at its frequency with the variance it carries -- also a
sine above Nyquist, at its alias. The reduction stores what it finds per
spectral column beside the binned spectra.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.onboard_products import (
    PEAK_COLUMNS,
    SpectralSettings,
    compute_slot_spectra,
    full_resolution_spectra,
)
from fluxit.reduce import SPECTRAL_REPRESENTATION
from fluxit.spectral_peaks import welch_dof
from fluxit.steps.flux.spectral_assessment_io import read_spectra, write_diagnostics

FS = 10.0
N = 18000                      # a 30-minute slot at 10 Hz
SETTINGS = SpectralSettings(flux_avrg_period_s=1800.0, **SPECTRAL_REPRESENTATION)
DF = FS / (N // 8)             # the Welch bin width, Hz


def _white(rng, n=N):
    return rng.standard_normal(n)


def _minus_five_thirds(rng, n=N):
    """Gaussian noise with S(f) ~ f^-5/3, unit variance."""
    x = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / FS)
    x[1:] *= f[1:] ** (-5.0 / 6.0)
    x[0] = 0.0
    y = np.fft.irfft(x, n)
    return y / np.std(y)


def _sine(freq, amplitude, n=N, phase=0.3):
    t = np.arange(n) / FS
    return amplitude * np.sin(2 * np.pi * freq * t + phase)


def _search(series):
    out = full_resolution_spectra(pd.DataFrame({"X": series}), ["X"], FS, SETTINGS)
    return out["X"]


def test_welch_dof_of_a_hann_taper_is_percival_and_waldens():
    for k in (3, 8, 15):
        nperseg = 2250
        assert welch_dof("hann", nperseg, k) == pytest.approx(36 * k * k / (19 * k - 1),
                                                              rel=2e-3)
    assert welch_dof("hann", 2250, 1) == 2.0


@pytest.mark.parametrize("background", [_white, _minus_five_thirds])
def test_no_peak_is_claimed_in_a_clean_spectrum(background):
    rng = np.random.default_rng(114)
    claimed = []
    for _ in range(40):
        s = _search(background(rng))
        claimed += list(s["peaks"]["f"])
    assert claimed == []


@pytest.mark.parametrize("freq", [0.5, 1.2345, 2.5, 4.4321])
def test_a_sine_on_white_noise_is_found_at_its_frequency(freq):
    rng = np.random.default_rng(int(freq * 1000))
    amplitude = np.sqrt(2 * 0.01)                  # 1 % of the noise's variance
    s = _search(_white(rng) + _sine(freq, amplitude))
    p = s["peaks"]
    assert p["f"].size == 1
    assert p["f"][0] == pytest.approx(freq, abs=DF / 4)
    assert DF * 0.8 < p["width"][0] < 2.5 * DF
    assert p["height"][0] > s["threshold"]


@pytest.mark.parametrize("freq", [0.5, 1.2345, 2.5, 4.4321])
def test_a_sines_variance_share_is_what_it_carries(freq):
    # The excess at a peak only ~7 times its background (a 1 % line) is
    # spread about +/-20 % by the sine-noise cross term over 15 segments
    # (2 / sqrt(ratio * segments)); at 5 % the spread is about +/-8 %.
    rng = np.random.default_rng(int(freq * 1000))
    p = _search(_white(rng) + _sine(freq, np.sqrt(2 * 0.05)))["peaks"]
    assert p["variance_share"] == pytest.approx([0.05 / 1.05], rel=0.2)


def test_a_sine_on_a_minus_five_thirds_spectrum_is_found():
    rng = np.random.default_rng(53)
    s = _search(_minus_five_thirds(rng) + _sine(2.5, np.sqrt(2 * 1e-3)))
    p = s["peaks"]
    assert p["f"].size == 1
    assert p["f"][0] == pytest.approx(2.5, abs=DF / 4)
    assert p["variance_share"][0] == pytest.approx(1e-3, rel=0.25)


def test_a_sine_above_nyquist_is_found_at_its_alias():
    rng = np.random.default_rng(7)
    s = _search(_white(rng) + _sine(13.7, np.sqrt(2 * 0.01)))   # Nyquist is 5 Hz
    assert s["peaks"]["f"] == pytest.approx([3.7], abs=DF / 4)


def test_two_lines_are_two_peaks_and_a_strong_one_leaves_no_ghosts():
    rng = np.random.default_rng(3)
    x = _white(rng) + _sine(1.0, np.sqrt(2 * 0.5)) + _sine(3.0, np.sqrt(2 * 0.005))
    p = _search(x)["peaks"]
    assert p["f"] == pytest.approx([1.0, 3.0], abs=DF / 4)
    assert p["height"][0] > p["height"][1]


def test_a_line_too_weak_to_tell_from_the_noise_is_not_claimed():
    rng = np.random.default_rng(11)
    # A sine whose peak density is about the noise's own: no claim.
    amplitude = np.sqrt(2 * 1.5 * DF / (FS / 2))
    assert _search(_white(rng) + _sine(2.0, amplitude))["peaks"]["f"].size == 0


def test_a_mostly_filled_series_is_not_searched():
    rng = np.random.default_rng(5)
    x = _white(rng) + _sine(2.0, np.sqrt(2 * 0.05))
    gappy = x.copy()
    gappy[rng.random(N) < 0.2] = np.nan               # 80 % measured
    s = _search(gappy)
    assert not s["searched"] and s["peaks"]["f"].size == 0
    assert s["measured_share"] == pytest.approx(0.8, abs=0.02)
    # The reduction's own counts from before its gap filling decide, where it
    # left them: a series it filled looks whole.
    frame = pd.DataFrame({"X": x})
    frame.attrs["n_measured"] = {"X": int(0.85 * N)}
    out = full_resolution_spectra(frame, ["X"], FS, SETTINGS)["X"]
    assert not out["searched"] and np.isnan(out["background"]).all()
    row = compute_slot_spectra(frame, ["X"], FS, timestamp="2025-01-01 00:00:00",
                               file_id="x", settings=SETTINGS)
    assert row["PKS_X"] is False and row["PKF_X"].size == 0
    frame.attrs["n_measured"] = {"X": int(0.95 * N)}
    row = compute_slot_spectra(frame, ["X"], FS, timestamp="2025-01-01 00:00:00",
                               file_id="x", settings=SETTINGS)
    assert row["PKS_X"] is True and row["PKF_X"] == pytest.approx([2.0], abs=DF / 4)


def test_the_reduction_stores_the_peaks_beside_the_binned_spectra(tmp_path):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"W@A": _white(rng),
                       "CO2@B": _white(rng) + _sine(2.5, np.sqrt(2 * 0.01))})
    rows = []
    for stamp, frame in (("2025-01-31 23:30:00", df.assign(**{"CO2@B": _white(rng)})),
                         ("2025-02-01 00:00:00", df)):
        rows.append(compute_slot_spectra(frame, ["W@A", "CO2@B"], FS, timestamp=stamp,
                                         file_id="x", settings=SETTINGS))
    late = rows[1]
    assert late["psd_df"] == pytest.approx(DF)
    assert late["PKF_CO2@B"] == pytest.approx([2.5], abs=DF / 4)
    for prefix in PEAK_COLUMNS:
        assert rows[0][f"{prefix}CO2@B"].size == 0
        assert late[f"{prefix}W@A"].size == 0
        assert late[f"{prefix}CO2@B"].size == 1
    # One month with no peak at all beside one with: the months still concatenate.
    write_diagnostics([], rows, tmp_path)
    back = read_spectra(tmp_path)
    assert list(back["PKF_CO2@B"].map(len)) == [0, 1]
    assert back["PKF_CO2@B"].iloc[1][0] == pytest.approx(2.5, abs=DF / 4)

"""The instrument's white noise per half-hour (Lenschow, Wulfmeyer & Senff
2000; fluxit-247, fluxit-264): the autocovariance at lags 1-5 samples fitted
with a straight line R0 - C tau (``linear``, the default) or R0 - C tau^(2/3)
(``two_thirds``), extrapolated to lag 0; the noise variance is what the
measured R(0) has above R_fit(0).

Each form is tested on a signal whose small-lag autocovariance is its own
model. For ``two_thirds``, the von Karman autocovariance, whose small-lag
form is the inertial subrange's R(0) - C tau^(2/3), sampled exactly by
circulant embedding (Dietrich & Newsam 1997): every sampled lag carries the
model's covariance, so what the fit finds above it is the noise added. For
``linear``, a first-order autoregression, whose autocovariance
exp(-tau / T) is a straight line at lags much shorter than T.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import gamma, kv

from fluxit.lenschow_noise import (
    DEFAULT_FORM,
    FIT_ABOVE_VARIANCE,
    FORMS,
    LAGS,
    LINEAR,
    NO_SERIES,
    TOO_FEW_LAGS,
    TOO_FEW_MEASURED,
    TWO_THIRDS,
    form_from,
    lenschow_fit,
    noise_se,
)
from fluxit.onboard_products import (
    ACV_PREFIX,
    NOISE_COLUMNS,
    SpectralSettings,
    compute_slot_spectra,
)
from fluxit.steps.flux.spectral_assessment_io import _is_correlation_key

FS, N, SCALE = 10.0, 18000, 20.0


def _von_karman(n, fs, scale):
    """The von Karman autocovariance (unit variance) at lags 0..n-1."""
    nu = 1.0 / 3.0
    x = np.arange(n) / fs / scale
    r = np.empty(n)
    r[0] = 1.0
    r[1:] = 2 ** (1 - nu) / gamma(nu) * x[1:] ** nu * kv(nu, x[1:])
    return r


def _signals(count, seed=1, n=N, fs=FS, scale=SCALE):
    """``count`` independent half-hours of unit variance."""
    r = _von_karman(n + 1, fs, scale)
    c = np.concatenate([r, r[-2:0:-1]])
    lam = np.fft.fft(c).real
    assert lam.min() > -1e-9 * lam.max()
    root = np.sqrt(np.clip(lam, 0.0, None) / c.size)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        y = np.fft.fft(root * (rng.standard_normal(c.size) + 1j * rng.standard_normal(c.size)))
        out += [y.real[:n], y.imag[:n]]
    return out[:count], rng


def _acv(x):
    d = x - x.mean()
    n = d.size
    return np.array([np.dot(d[:n - k], d[k:]) / (n - k) for k in range(LAGS + 1)])


def _fit(x, form=TWO_THIRDS):
    return lenschow_fit(_acv(x), FS, form=form, se=noise_se(x - x.mean(), FS, form=form))


def test_known_white_noise_is_found_within_its_scatter():
    # two_thirds, on the inertial subrange's own autocovariance.
    signals, rng = _signals(16)
    noise_var = 0.05
    fits = [_fit(s + rng.standard_normal(N) * math.sqrt(noise_var)) for s in signals]
    assert all(f.reason == "" for f in fits)
    est = np.array([f.noise_variance for f in fits])
    se = np.array([f.se for f in fits])
    # Each half-hour within its own standard error's reach of the truth ...
    assert np.all(np.abs(est - noise_var) < 4 * se)
    # ... the standard error is the scatter's (not the fit residuals', which
    # understate it several-fold) ...
    assert 0.6 < np.std(est, ddof=1) / np.median(se) < 1.6
    # ... and the mean of the sixteen within three of its standard errors.
    assert abs(est.mean() - noise_var) < 3 * np.median(se) / math.sqrt(len(est))
    for f in fits:
        assert f.noise_std == pytest.approx(math.sqrt(f.noise_variance))
        assert f.lags == LAGS and f.c > 0
        assert f.variance - f.r0 == pytest.approx(f.noise_variance)
        assert f.form == TWO_THIRDS


def _ar1(count, seed=2, n=N, fs=FS, scale=SCALE):
    """``count`` independent half-hours of a first-order autoregression of
    unit variance and integral scale ``scale`` s, started stationary: its
    autocovariance is exp(-tau / scale), 1 - tau / scale at small lags."""
    from scipy.signal import lfilter
    phi = math.exp(-1.0 / (fs * scale))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        e = rng.standard_normal(n) * math.sqrt(1.0 - phi * phi)
        x0 = rng.standard_normal()
        out.append(lfilter([1.0], [1.0, -phi], e, zi=[phi * x0])[0])
    return out, rng


def test_linear_finds_known_white_noise_on_a_straight_autocovariance():
    signals, rng = _ar1(16)
    noise_var = 0.05
    fits = [_fit(s + rng.standard_normal(N) * math.sqrt(noise_var), LINEAR) for s in signals]
    assert all(f.reason == "" and f.form == LINEAR for f in fits)
    est = np.array([f.noise_variance for f in fits])
    se = np.array([f.se for f in fits])
    assert np.all(np.abs(est - noise_var) < 4 * se)
    assert 0.6 < np.std(est, ddof=1) / np.median(se) < 1.6
    assert abs(est.mean() - noise_var) < 3 * np.median(se) / math.sqrt(len(est))
    for f in fits:
        assert f.lags == LAGS and f.c > 0
        assert f.variance - f.r0 == pytest.approx(f.noise_variance)


@pytest.mark.parametrize("form, power", [(LINEAR, 1.0), (TWO_THIRDS, 2.0 / 3.0)])
def test_each_form_against_a_hand_computation(form, power):
    # R(k) = 3 - 0.8 tau^p at lags 1..5 exactly, 0.25 of noise at lag 0: the
    # form's own model gives back R0 = 3, C = 0.8 and the noise exactly ...
    tau = np.arange(LAGS + 1) / FS
    acv = 3.0 - 0.8 * tau ** power
    acv[0] += 0.25
    fit = lenschow_fit(acv, FS, form=form, se=1e-3)
    assert fit.reason == "" and fit.form == form
    assert fit.r0 == pytest.approx(3.0, rel=1e-12)
    assert fit.c == pytest.approx(0.8, rel=1e-10)
    assert fit.noise_variance == pytest.approx(0.25, rel=1e-10)
    # ... and is the ordinary least-squares line of R(k) on tau_k^p, by hand.
    x, y = tau[1:] ** power, acv[1:].copy()
    y[[1, 3]] += [0.004, -0.003]
    b = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    a = y.mean() - b * x.mean()
    acv[1:] = y
    fit = lenschow_fit(acv, FS, form=form, se=1.0)
    assert (fit.r0, fit.c) == (pytest.approx(a, rel=1e-12), pytest.approx(-b, rel=1e-10))
    assert fit.noise_variance == pytest.approx(acv[0] - a, rel=1e-10)


def test_the_two_forms_differ_on_one_curve():
    # A curve straight in tau: linear finds its noise, two_thirds lands its
    # intercept above the line's (tau^(2/3) is steeper at the first lags).
    tau = np.arange(LAGS + 1) / FS
    acv = 1.0 - 0.5 * tau
    acv[0] += 0.01
    lin = lenschow_fit(acv, FS, form=LINEAR, se=1e-3)
    two = lenschow_fit(acv, FS, form=TWO_THIRDS, se=1e-3)
    assert lin.noise_variance == pytest.approx(0.01, rel=1e-9)
    assert two.r0 > lin.r0


def test_the_default_form_is_linear_and_is_read_from_the_project():
    assert DEFAULT_FORM == LINEAR and FORMS == (LINEAR, TWO_THIRDS)
    tau = np.arange(LAGS + 1) / FS
    assert lenschow_fit(1.0 - 0.5 * tau, FS).form == LINEAR
    assert form_from({}) == LINEAR
    assert form_from({"onboarding.noise_fit": ""}) == LINEAR
    assert form_from({"onboarding.noise_fit": " Two_Thirds "}) == TWO_THIRDS
    with pytest.raises(ValueError, match="linear, two_thirds"):
        form_from({"onboarding.noise_fit": "2/3"})
    with pytest.raises(ValueError):
        lenschow_fit(1.0 - 0.5 * tau, FS, form="quadratic")


def test_no_noise_reads_near_zero():
    signals, _ = _signals(16)
    fits = [_fit(s) for s in signals]
    found = [f for f in fits if not f.reason]
    # A fit a little above R(0) by chance reads 0; beyond two standard errors
    # it is withheld, which an unbiased estimate does in about 2 % of cases.
    assert len(found) >= 15
    assert all(f.reason == FIT_ABOVE_VARIANCE for f in fits if f.reason)
    for f in found:
        assert 0.0 <= f.noise_variance < 4 * f.se
        assert f.noise_variance < 0.005 * f.variance


def test_a_fit_above_the_variance_is_withheld_with_its_reason():
    # A smooth, low-passed autocovariance (curved as tau^2 at small lags):
    # the tau^(2/3) fit through lags 1-5 lands above R(0).
    acv = 1.0 - 0.002 * np.arange(LAGS + 1) ** 2
    fit = lenschow_fit(acv, FS, se=1e-5)
    assert fit.reason == FIT_ABOVE_VARIANCE
    assert math.isnan(fit.noise_variance) and math.isnan(fit.noise_std)
    assert fit.r0 > 1.0 and math.isfinite(fit.c)


def test_too_few_lags_and_no_series():
    fit = lenschow_fit([1.0, 0.9, 0.85, np.nan, np.nan, np.nan], FS)
    assert fit.reason == TOO_FEW_LAGS and fit.lags == 2 and math.isnan(fit.noise_variance)
    fit = lenschow_fit([np.nan] * (LAGS + 1), FS)
    assert fit.reason == NO_SERIES and math.isnan(fit.noise_variance)
    # Three lags are enough.
    fit = lenschow_fit([1.0, 0.9, 0.85, 0.81, np.nan, np.nan], FS)
    assert fit.reason == "" and fit.lags == 3


def test_a_constant_series_has_no_noise():
    fit = _fit(np.full(N, 3.0))
    assert fit.reason == "" and fit.noise_variance == 0.0 and fit.c == 0.0


def _slot(columns: dict[str, np.ndarray], **settings):
    df = pd.DataFrame(columns)
    return compute_slot_spectra(df, list(df.columns), FS, timestamp="2025-01-01 00:00:00",
                                file_id="x", settings=SpectralSettings(**settings))


def test_the_reduction_keeps_the_autocovariance_and_the_noise_beside_the_acf():
    (s,), rng = _signals(1)
    w = 0.4 * s + rng.standard_normal(N) * 0.4 * math.sqrt(0.05)  # m/s
    row = _slot({"W@A": w}, noise_fit=TWO_THIRDS)
    lags = np.asarray(row["acf_lags"], float)
    acv = np.asarray(row[f"{ACV_PREFIX}W@A"], float)
    acf = np.asarray(row["ACF_W@A"], float)
    assert row[f"{ACV_PREFIX}W@A"].dtype == np.float32
    zero = int(np.flatnonzero(lags == 0)[0])
    # The autocovariance is the ACF's own series, unnormalised: per lag
    # ACV(k) * (n - |k|) = ACF(k) * sum(d^2).
    from scipy.signal import detrend
    d = detrend(w - w.mean(), type="linear")
    k = np.rint(np.abs(lags) * FS)
    assert np.allclose(acv * (N - k), acf * np.sum(d * d), rtol=2e-6, atol=1e-6 * np.sum(d * d))
    assert acv[zero] == pytest.approx(np.sum(d * d) / N, rel=1e-6)
    # The noise is the module's fit of that series, in m^2/s^2 and m/s.
    expected = lenschow_fit([np.dot(d[:N - j], d[j:]) / (N - j) for j in range(LAGS + 1)],
                            FS, form=TWO_THIRDS, se=noise_se(d, FS, form=TWO_THIRDS))
    for prefix, attr in NOISE_COLUMNS.items():
        got, want = row[f"{prefix}W@A"], getattr(expected, attr)
        if isinstance(want, str):
            assert got == want
        else:
            assert got == pytest.approx(want, rel=1e-9)
    assert row["NOISE_VAR_W@A"] == pytest.approx(0.16 * 0.05, rel=0.15)
    assert row["NOISE_FORM_W@A"] == TWO_THIRDS
    # Stored with the correlations, not the spectra.
    for key in (f"{ACV_PREFIX}W@A", *(f"{p}W@A" for p in NOISE_COLUMNS)):
        assert _is_correlation_key(key)


def test_the_reduction_fits_a_straight_line_by_default_and_says_so():
    signals, rng = _ar1(1)
    w = 0.4 * signals[0] + rng.standard_normal(N) * 0.4 * math.sqrt(0.05)
    row = _slot({"W@A": w})
    assert SpectralSettings().noise_fit == LINEAR
    assert row["NOISE_FORM_W@A"] == LINEAR
    from scipy.signal import detrend
    d = detrend(w - w.mean(), type="linear")
    expected = lenschow_fit([np.dot(d[:N - j], d[j:]) / (N - j) for j in range(LAGS + 1)],
                            FS, se=noise_se(d, FS))
    assert row["NOISE_VAR_W@A"] == pytest.approx(expected.noise_variance, rel=1e-9)
    assert row["NOISE_C_W@A"] == pytest.approx(expected.c, rel=1e-9)
    assert row["NOISE_VAR_W@A"] == pytest.approx(0.16 * 0.05, rel=0.15)
    # A column with no series says which form it would have been fitted with.
    row = _slot({"W@A": w, "CO2@B": np.full(N, np.nan)}, noise_fit=TWO_THIRDS)
    assert row["NOISE_FORM_CO2@B"] == TWO_THIRDS == row["NOISE_FORM_W@A"]


def test_a_mostly_filled_column_keeps_its_fit_but_no_estimate():
    (s,), _ = _signals(1)
    gappy = s.copy()
    gappy[1000:4000] = np.nan  # a sixth of the half-hour filled
    row = _slot({"CO2@B": gappy, "W@A": s})
    assert row["NOISE_WHY_CO2@B"] == TOO_FEW_MEASURED
    assert math.isnan(row["NOISE_VAR_CO2@B"]) and math.isfinite(row["NOISE_R0_CO2@B"])
    assert row["NOISE_WHY_W@A"] == ""


def test_a_column_with_no_series_says_so():
    (s,), _ = _signals(1)
    row = _slot({"CO2@B": np.full(N, np.nan), "W@A": s})
    assert row["NOISE_WHY_CO2@B"] == NO_SERIES
    assert np.isnan(np.asarray(row[f"{ACV_PREFIX}CO2@B"], float)).all()
    assert row["NOISE_WHY_W@A"] == ""

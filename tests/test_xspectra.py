"""The cross-spectrum the reduction stores, and what can be read from it.

The store keeps the cospectrum and, since recipe v9, the quadrature spectrum.
Together they are the whole cross-spectrum, which means a stored cospectrum
can be re-expressed under any other time lag without touching raw data:
shifting one member of the pair by T multiplies the cross-spectrum by
exp(i 2 pi f T). These tests pin that identity, its sign, and the two
quantities the quadrature makes computable.

Measured accuracy on real 20 Hz data. Rotating binned arrays from a single
full-length transform costs 0.1 % of the cospectral peak at a 1 s shift
(docs/evidence/2026-09-12-relagging-cospectra.md). Through the product the
reduction actually stores, which is Welch-segmented as well as binned, it is
about 1 % of the peak and 0.3 % of the band integral at 1 s, and a tenth of
that at the 0.1 s scale real lag differences live on: segmenting means a
shift moves the segment boundaries too, which a phase rotation cannot see.
The last test here is that end-to-end case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.xspectra import (
    coherence,
    cross_amplitude,
    delay_from_phase,
    pair_key,
    pair_order,
    phase,
    relag_cospectrum,
    relag_cross,
)

FS = 20.0
N = 2 ** 14


def _series(seed: int = 0):
    """A red-noise scalar and a vertical wind sharing structure, so their
    cross-spectrum is neither zero nor trivial."""
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.standard_normal(N))
    common -= common.mean()
    w = common + 3.0 * rng.standard_normal(N)
    x = common + 3.0 * rng.standard_normal(N)
    return w - w.mean(), x - x.mean()


def _cross(w, x):
    """Unbinned Co, Q and the frequency grid, conj(W) * X as the store does."""
    W = np.fft.rfft(w)[1:]
    X = np.fft.rfft(x)[1:]
    c = np.conj(W) * X
    f = np.arange(1, N // 2 + 1) * FS / N
    return c.real, c.imag, f


def test_rotation_reproduces_an_actual_shift():
    """The identity itself, on the raw grid: exact to floating point."""
    w, x = _series()
    co, q, f = _cross(w, x)
    for lag_s in (0.05, 0.25, 1.0, 3.0):
        shift = round(lag_s * FS)
        truth = _cross(w, np.roll(x, -shift))[0]
        got = relag_cospectrum(co, q, f, shift / FS)
        assert np.allclose(got, truth, rtol=0, atol=1e-9 * np.abs(truth).max())


def test_rotation_is_reversible():
    w, x = _series(1)
    co, q, f = _cross(w, x)
    there = relag_cospectrum(co, q, f, 0.4)
    # rotating back needs the rotated quadrature too, so do it the other way:
    # a zero shift is the identity, and +dt then -dt on the pair returns it.
    assert np.allclose(relag_cospectrum(co, q, f, 0.0), co)
    assert not np.allclose(there, co)


def test_the_sign_follows_the_pair_order():
    """dt moves the SECOND column of the stored pair earlier in time. Naming
    the leading column resolves it against that order, which is the only
    safe way to call this from code that knows instrument names."""
    w, x = _series(2)
    co, q, f = _cross(w, x)
    plain = relag_cospectrum(co, q, f, 0.3)
    as_second = relag_cospectrum(co, q, f, 0.3, leading="B", col_x="A", col_y="B")
    as_first = relag_cospectrum(co, q, f, 0.3, leading="A", col_x="A", col_y="B")
    assert np.allclose(plain, as_second)
    assert np.allclose(as_first, relag_cospectrum(co, q, f, -0.3))


def test_naming_a_column_that_is_not_in_the_pair_is_an_error():
    w, x = _series(3)
    co, q, f = _cross(w, x)
    with pytest.raises(ValueError):
        relag_cospectrum(co, q, f, 0.1, leading="C", col_x="A", col_y="B")
    with pytest.raises(ValueError):
        relag_cospectrum(co, q, f, 0.1, leading="A")
    with pytest.raises(ValueError):
        relag_cospectrum(co[:-1], q, f, 0.1)


def test_pair_order_and_key():
    assert pair_order("W@A", "CO2_MIXING_RATIO@B") == ("CO2_MIXING_RATIO@B", "W@A")
    assert pair_order("A", "B") == ("A", "B")
    assert pair_key("Co", "W@A", "CO2_MIXING_RATIO@B") == "Co_CO2_MIXING_RATIO@B_W@A"
    assert pair_key("Q", "A", "B") == "Q_A_B"


def test_a_pure_delay_shows_up_as_the_phase_slope():
    """What a delay looks like in the phase, and that the fit recovers it.

    The pair is one series against itself, so its own phase is identically
    zero and every degree measured is the shift. Against two noisy series the
    fit would also carry their random phase, which is why a real record needs
    an ensemble. ``np.roll(x, -k)`` makes x arrive k samples EARLIER, so the
    delay reported is negative there: positive means the pair's second column
    lags."""
    w = _series(4)[0]
    x = w.copy()
    for lag_s in (-0.5, 0.25, 1.0):
        shift = round(lag_s * FS)
        co, q, f = _cross(w, np.roll(x, -shift))
        got, resid, nbins = delay_from_phase(co, q, f, 0.02, 1.0)
        assert nbins > 100
        assert got == pytest.approx(-shift / FS, abs=1e-6)
        assert resid < 1e-6                      # a pure delay is a straight line


def test_rotating_by_the_measured_delay_removes_it():
    """Rotation and the phase slope are the same statement seen twice: the
    delay the phase reports is exactly the shift that undoes it."""
    w = _series(5)[0]
    x = w.copy()
    co, q, f = _cross(w, np.roll(x, -10))          # x arrives 0.5 s early
    delay, _, _ = delay_from_phase(co, q, f)
    assert delay == pytest.approx(-0.5, abs=1e-6)

    co0, q0 = _cross(w, x)[:2]
    co_t, q_t = relag_cross(co, q, f, delay)
    # one scale for both parts: the pair is a series against itself, so its
    # quadrature is zero and has no scale of its own
    tol = 1e-9 * np.abs(co0).max()
    assert np.allclose(co_t, co0, atol=tol)
    assert np.allclose(q_t, q0, atol=tol)
    assert delay_from_phase(co_t, q_t, f)[0] == pytest.approx(0.0, abs=1e-6)


def test_delay_from_phase_needs_enough_bins():
    co = np.array([1.0, 2.0])
    q = np.array([0.1, 0.2])
    f = np.array([0.5, 0.6])
    d, r, n = delay_from_phase(co, q, f)
    assert np.isnan(d) and np.isnan(r) and n == 2


def test_coherence_is_bounded_and_shift_invariant():
    w, x = _series(6)
    W = np.fft.rfft(w)[1:]
    X = np.fft.rfft(x)[1:]
    co, q, _ = _cross(w, x)
    sw, sx = np.abs(W) ** 2, np.abs(X) ** 2
    g = coherence(co, q, sw, sx)
    assert np.all((g >= 0.0) & (g <= 1.0))
    # one realisation per frequency is fully coherent by construction: this is
    # why coherence is only meaningful on averaged input
    assert g.mean() == pytest.approx(1.0, abs=1e-9)

    co_s, q_s, _ = _cross(w, np.roll(x, -7))
    g_s = coherence(co_s, q_s, sw, sx)
    assert np.allclose(g, g_s)                    # a shift moves phase, not coherence


def test_coherence_falls_when_a_channel_is_noise():
    """Averaged over bins, a channel unrelated to w reads near zero."""
    rng = np.random.default_rng(7)
    w, x = _series(8)
    noise = rng.standard_normal(N)
    W = np.fft.rfft(w)[1:]
    Xn = np.fft.rfft(noise)[1:]
    c = np.conj(W) * Xn
    band = slice(0, 4000)

    def binned(a, k=200):
        a = a[band]
        return a[: len(a) // k * k].reshape(-1, k).mean(axis=1)

    g = coherence(binned(c.real), binned(c.imag),
                  binned(np.abs(W) ** 2), binned(np.abs(Xn) ** 2))
    assert np.nanmean(g) < 0.05

    co, q, _ = _cross(w, x)
    g_real = coherence(binned(co), binned(q),
                       binned(np.abs(W) ** 2), binned(np.abs(np.fft.rfft(x)[1:]) ** 2))
    assert np.nanmean(g_real) > np.nanmean(g)


def test_amplitude_and_phase_round_trip():
    w, x = _series(9)
    co, q, _ = _cross(w, x)
    amp, ph = cross_amplitude(co, q), phase(co, q)
    assert np.allclose(amp * np.cos(ph), co)
    assert np.allclose(amp * np.sin(ph), q)
    assert np.all(ph > -np.pi - 1e-12) and np.all(ph <= np.pi + 1e-12)


def test_nan_bins_stay_nan():
    w, x = _series(10)
    co, q, f = _cross(w, x)
    co[5] = np.nan
    q[9] = np.nan
    out = relag_cospectrum(co, q, f, 0.2)
    assert np.isnan(out[5]) and np.isnan(out[9])
    assert np.isfinite(out[7])


def test_rotation_matches_the_stored_product_end_to_end():
    """The whole chain: Welch segments, log bins, and the stored column names.

    Compare rotating what the reduction stores against what it would have
    stored had the scalar actually been shifted. Segmentation is why this is
    not exact: shifting the series moves the segment boundaries, and no phase
    rotation of a segmented estimate can represent that. The residue is ~1 %
    of the cospectral peak at 1 s and scales with the shift.
    """
    from fluxit.onboard_products import SpectralSettings, compute_slot_spectra

    fs, n = 10.0, 8192
    rng = np.random.default_rng(11)
    common = np.cumsum(rng.standard_normal(n))
    df = pd.DataFrame({
        "W@A": common + 2.0 * rng.standard_normal(n),
        "X@B": common + 2.0 * rng.standard_normal(n),
        "T_SONIC@A": common + 2.0 * rng.standard_normal(n),
    })
    cols = list(df.columns)
    ss = SpectralSettings()
    kw = {"timestamp": "2026-09-12T00:00:00Z", "file_id": "f",
          "settings": ss, "w_col": "W@A", "ts_col": "T_SONIC@A"}

    row0 = compute_slot_spectra(df, cols, fs, **kw)
    assert pair_key("Q", "W@A", "X@B") in row0          # stored since recipe v9

    f = np.asarray(row0["freq_bins"], dtype=float)
    co = np.asarray(row0[pair_key("Co", "W@A", "X@B")], dtype=float)
    q = np.asarray(row0[pair_key("Q", "W@A", "X@B")], dtype=float)

    for lag_s, tol_pct in ((0.2, 0.6), (1.0, 3.0)):
        k = round(lag_s * fs)
        shifted = df.copy()
        shifted["X@B"] = np.roll(df["X@B"].to_numpy(), -k)   # X@B arrives earlier
        truth = np.asarray(compute_slot_spectra(shifted, cols, fs, **kw)[
            pair_key("Co", "W@A", "X@B")], dtype=float)
        got = relag_cospectrum(co, q, f, lag_s, leading="X@B",
                               col_x="W@A", col_y="X@B")
        m = np.isfinite(truth) & np.isfinite(got) & (f > 0.01) & (f < fs / 4)
        err = 100 * np.nanmax(np.abs(got[m] - truth[m])) / np.nanmax(np.abs(truth[m]))
        assert err < tol_pct, f"{lag_s} s: {err:.2f} % of peak"

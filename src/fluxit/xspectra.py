"""Cross-spectral quantities built from the reduction's stored arrays.

The reduction stores, per slot and per column pair, the binned cospectrum
``Co_<x>_<y>`` and quadrature spectrum ``Q_<x>_<y>`` in variance-preserving
form (:math:`f\\,\\mathrm{Co}`, :math:`f\\,Q`), plus the power spectra
``S_<col>`` in the same form and the bin centre frequencies ``freq_bins``.
Together they are the cross-spectrum, and this module is what reads it.

**Sign convention.** Pairs are named with their columns in sorted order and
the cross-spectrum is formed as :math:`\\overline{F_x}\\,F_y`, so ``Q`` is the
imaginary part of that product and the phase :math:`\\arctan(Q/\\mathrm{Co})`
is the phase of *y relative to x*, not the other way round. Every function
here takes the arrays as stored and follows that convention;
:func:`pair_order` is the one place that decides it.

Nothing in this module reads the store or the raw data: it is arithmetic on
arrays the caller has already loaded.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "coherence",
    "cross_amplitude",
    "delay_from_phase",
    "pair_key",
    "pair_order",
    "phase",
    "relag_cospectrum",
    "relag_cross",
]


def pair_order(col_x: str, col_y: str) -> tuple[str, str]:
    """The order a pair is stored in: sorted, as ``compute_slot_spectra`` does."""
    return (col_x, col_y) if col_x <= col_y else (col_y, col_x)


def pair_key(prefix: str, col_x: str, col_y: str) -> str:
    """Column name for a stored pair product, e.g. ``Co_A_B`` or ``Q_A_B``."""
    a, b = pair_order(col_x, col_y)
    return f"{prefix}_{a}_{b}"


def relag_cospectrum(co, q, freqs, dt: float, *, leading: str | None = None,
                     col_x: str | None = None, col_y: str | None = None):
    """The cospectrum this pair would have had under a different time lag.

    Shifting one member of the pair in time by :math:`T` multiplies the
    cross-spectrum by :math:`e^{\\,i2\\pi fT}`, so

    .. math:: \\mathrm{Co}_T(f) = \\mathrm{Co}(f)\\cos(2\\pi fT)
                                - Q(f)\\sin(2\\pi fT)

    with no reference to the raw data. Exact frequency by frequency; applied
    to binned arrays it inherits the bin width, which on the store's 100 log
    bins costs about 0.1 % of the cospectral peak at a one-second shift
    (``docs/evidence/2026-09-12-relagging-cospectra.md``).

    Parameters
    ----------
    co, q : array_like
        Stored ``Co_<x>_<y>`` and ``Q_<x>_<y>``, same length as ``freqs``.
        Both may be in variance-preserving form; the rotation is linear in
        each, so any common scaling passes through.
    freqs : array_like
        Bin centre frequencies in Hz (``freq_bins``).
    dt : float
        Shift in seconds applied to the SECOND column of the pair as stored,
        **positive meaning that column is moved earlier in time**, which is
        what compensating a transport delay does. So rotating by the delay
        :func:`delay_from_phase` reports is what removes that delay, and
        ``dt = 0`` is the identity. To shift the first column instead,
        negate it, or name the columns with ``leading``/``col_x``/``col_y``
        and let this function do it.
    leading : str, optional
        Name of the column ``dt`` refers to. When given with ``col_x`` and
        ``col_y``, the sign is resolved against the stored pair order, which
        is the only safe way to use this from calling code that knows
        instrument names rather than array positions.

    Returns
    -------
    ndarray
        The re-lagged cospectrum, NaN wherever an input is NaN.
    """
    co = np.asarray(co, dtype=float)
    q = np.asarray(q, dtype=float)
    f = np.asarray(freqs, dtype=float)
    if co.shape != q.shape or co.shape != f.shape:
        raise ValueError("co, q and freqs must have the same shape")
    if leading is not None:
        if col_x is None or col_y is None:
            raise ValueError("leading needs col_x and col_y")
        first, second = pair_order(col_x, col_y)
        if leading == first:
            dt = -dt
        elif leading != second:
            raise ValueError(f"{leading!r} is not one of {first!r}, {second!r}")
    ang = 2.0 * np.pi * f * float(dt)
    return co * np.cos(ang) - q * np.sin(ang)


def relag_cross(co, q, freqs, dt: float, **kwargs):
    """Both parts of the rotated cross-spectrum, ``(Co_T, Q_T)``.

    :func:`relag_cospectrum` is the real part of this and is what a flux
    correction needs; the imaginary part is needed to look at the phase
    *after* a shift, which is how a compensation is checked. Takes the same
    ``leading``/``col_x``/``col_y`` arguments.
    """
    co_t = relag_cospectrum(co, q, freqs, dt, **kwargs)
    q_t = relag_cospectrum(q, -np.asarray(co, dtype=float), freqs, dt, **kwargs)
    return co_t, q_t


def cross_amplitude(co, q):
    """:math:`\\lvert S_{xy}\\rvert`, how much the two share at each scale."""
    return np.hypot(np.asarray(co, dtype=float), np.asarray(q, dtype=float))


def coherence(co, q, s_x, s_y):
    """Squared coherence, the flux-related share of a channel's variance.

    :math:`\\gamma^2 = (\\mathrm{Co}^2 + Q^2) / (S_x S_y)`, between 0 and 1,
    and **invariant under any time shift** since a shift changes only the
    phase. That is what makes it the diagnostic half of the cross-spectrum:
    it answers whether there is a signal, independently of where it sits in
    time.

    It is only meaningful on averaged input. A single slot carries two
    degrees of freedom per raw frequency, so a thinly populated bin returns
    something close to 1 whatever the truth; average the cross-spectrum and
    both power spectra over an ensemble first, and condition that ensemble,
    because a CO2 ensemble spanning day and night cancels itself
    (``docs/evidence/2026-09-12-cross-spectral-products.md``).

    Values are clipped into [0, 1]: rounding can push a fully coherent bin a
    hair above 1, and a negative power spectrum is not representable.
    """
    num = np.asarray(co, dtype=float) ** 2 + np.asarray(q, dtype=float) ** 2
    den = np.asarray(s_x, dtype=float) * np.asarray(s_y, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, np.nan)
    return np.clip(out, 0.0, 1.0)


def phase(co, q):
    """Phase of the cross-spectrum in radians, of ``y`` relative to ``x``.

    Wrapped to (-pi, pi]; unwrap before fitting a slope to it.
    """
    return np.arctan2(np.asarray(q, dtype=float), np.asarray(co, dtype=float))


def delay_from_phase(co, q, freqs, f_lo: float = 0.02, f_hi: float = 1.0):
    """Least-squares delay in seconds from the phase slope over a band.

    A pure delay gives a straight line, so the slope is the delay and the
    residual says whether "a delay" describes the pair at all. A first-order
    channel does not give a straight line: its group delay falls with
    frequency, and so does an apparent delay fitted over different bands.

    The sign is that of a lagging second column: a positive delay means the
    pair's second column arrives later than its first, and
    ``relag_cospectrum(co, q, freqs, delay)`` removes it.

    Returns ``(delay_s, residual_rms_rad, n_bins)``, with NaN when fewer than
    three bins are usable.
    """
    co = np.asarray(co, dtype=float)
    q = np.asarray(q, dtype=float)
    f = np.asarray(freqs, dtype=float)
    ph = phase(co, q)
    m = np.isfinite(ph) & np.isfinite(f) & (f > f_lo) & (f < f_hi)
    if m.sum() < 3:
        return float("nan"), float("nan"), int(m.sum())
    un = np.unwrap(ph[m])
    A = np.vstack([f[m], np.ones(m.sum())]).T
    (slope, intercept), *_ = np.linalg.lstsq(A, un, rcond=None)
    resid = un - (A @ np.array([slope, intercept]))
    return -slope / (2.0 * np.pi), float(np.sqrt(np.mean(resid ** 2))), int(m.sum())

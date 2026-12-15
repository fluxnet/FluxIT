"""Narrow peaks in a full-resolution autospectrum (fluxit-114, DESIGN.md D26).

A power line, an aliased vibration or a periodic glitch in a logger puts a
line into a variable's spectrum that the stored 100 log-spaced bins smear
into the turbulence around it. The reduction therefore searches each
science variable's Welch spectrum *before* binning, per slot, and stores
what it finds beside the binned spectra (``onboard_products.
compute_slot_spectra``: ``PKF_``, ``PKH_``, ``PKW_``, ``PKV_`` per column).

The detector is conservative by construction: in a spectrum with no line
in it, the chance that it claims a peak anywhere is at most
:data:`FALSE_ALARM_PER_SPECTRUM`.

- **Background.** The local smooth spectrum at bin *k* is the median of
  the bins within :data:`BACKGROUND_HALF_WIDTH` of it, leaving out the
  :data:`PEAK_HALF_WIDTH` bins either side (a line's own Hann lobe), divided
  by the median of chi-square(nu)/nu so it estimates the mean. A median
  over a window symmetric in bin count is exact for any monotone spectrum
  and errs high (conservatively) where the spectrum is convex, as a
  -5/3 power law is. Bins whose window would reach below the first
  frequency are not tested (the background there would be one-sided on the
  steepest part of the spectrum, where it errs low); near Nyquist the
  window may be one-sided (on a falling spectrum it errs high). The lowest
  tested frequency is ``(BACKGROUND_HALF_WIDTH + 1)`` bin widths: 0.093 Hz
  for a 30-minute slot's N/8 Welch segments.
- **Threshold.** A Welch estimate at a bin is the true spectrum times a
  chi-square(nu)/nu variable, nu the equivalent degrees of freedom of the
  overlapped, tapered segments (:func:`welch_dof`). A bin is a candidate
  where its ratio to the background exceeds the chi-square quantile at
  ``FALSE_ALARM_PER_SPECTRUM / bins tested`` (Bonferroni over the bins),
  raised by :data:`BACKGROUND_MARGIN_SE` standard errors of the background's
  own median.
- **Peak.** A candidate is a local maximum. Its excess over the background
  must fall to half within :data:`MAX_FWHM_BINS` bins (full width at half
  maximum): a broad bump is not a narrow peak. A candidate lying under a
  stronger accepted peak's Hann sidelobe envelope (with a 10 dB margin) is
  that peak's leakage, not another line.
- **Measured.** A column is searched only where at least
  :data:`MIN_MEASURED_SHARE` of its samples were measured rather than
  filled; ``PKS_<col>`` says whether it was.

Each peak is reported by its frequency (the excess-weighted centroid of its
lobe, Hz), its height (the spectrum at its maximum over the background,
dimensionless), its width (full width at half the excess, Hz) and its
variance share (the excess integrated over its lobe, as a fraction of the
variable's variance; a sine of amplitude A carries A^2/2).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import get_window
from scipy.stats import chi2

#: Bins either side of a tested bin from which its background is taken.
BACKGROUND_HALF_WIDTH = 20
#: Bins either side of a tested bin left out of its background: the
#: lobe a line occupies under a Hann taper is +/-2 bins.
PEAK_HALF_WIDTH = 3
#: Widest full width at half the excess, in bins, that is still a narrow
#: peak. A sine under a Hann taper has about 1.5.
MAX_FWHM_BINS = 4.0
#: The chance, per spectrum with no line in it, that noise alone passes the
#: threshold at some bin.
FALSE_ALARM_PER_SPECTRUM = 1e-3
#: Standard errors of the background's median added to the threshold.
#: The effective count of the median's bins is taken as half the window's
#: (adjacent Hann bins are correlated).
BACKGROUND_MARGIN_SE = 3.0
#: Margin over a stronger peak's Hann sidelobe envelope within which a
#: candidate is that peak's leakage (10 dB).
SIDELOBE_MARGIN = 10.0
#: At most this many peaks are kept per spectrum, the highest.
MAX_PEAKS = 20
#: A column is searched only where at least this share of its samples was
#: measured (the rest filled by the reduction's gap interpolation): the
#: spectrum of a mostly-filled series is the interpolation's as much as the
#: signal's, and on the bench such slots gave most of the spurious peaks.
MIN_MEASURED_SHARE = 0.9


@dataclass
class PeakSearch:
    """What :func:`find_narrow_peaks` found and what it compared against."""

    background: np.ndarray          # local mean spectrum, NaN where untested
    threshold: float                # ratio to the background a bin must exceed
    dof: float                      # equivalent degrees of freedom used
    f: list[float] = field(default_factory=list)          # Hz
    height: list[float] = field(default_factory=list)     # peak / background
    width: list[float] = field(default_factory=list)      # FWHM of the excess, Hz
    variance_share: list[float] = field(default_factory=list)


def welch_dof(window: str, nperseg: int, n_segments: int) -> float:
    """Equivalent degrees of freedom of a Welch estimate over ``n_segments``
    segments of ``nperseg`` samples overlapped by half (Welch 1967; Percival
    & Walden 1993, eq. 292b): nu = 2K / (1 + 2 sum_{m=1}^{K-1} (1 - m/K)
    rho(m)^2), rho(m) the taper's overlap correlation m steps apart
    (sum h_t h_{t+mS} / sum h_t^2). For a Hann taper rho(1) = 1/6 and nu =
    36K^2 / (19K - 1)."""
    k = int(n_segments)
    if k <= 1:
        return 2.0
    w = get_window(window, nperseg).astype(float)
    step = nperseg - nperseg // 2
    w2 = float(np.sum(w * w))
    s = 0.0
    for m in range(1, k):
        lag = m * step
        if lag >= nperseg:
            break
        rho = float(np.sum(w[:nperseg - lag] * w[lag:])) / w2
        s += (1.0 - m / k) * rho * rho
    return 2.0 * k / (1.0 + 2.0 * s)


def threshold_for(dof: float, n_tested: int) -> float:
    """The ratio to the background a bin must exceed (module docstring)."""
    if n_tested <= 0:
        return math.inf
    q = float(chi2.isf(FALSE_ALARM_PER_SPECTRUM / n_tested, dof)) / dof
    n_eff = BACKGROUND_HALF_WIDTH - PEAK_HALF_WIDTH
    se_median = math.sqrt(math.pi / 2.0) * math.sqrt(2.0 / dof) / math.sqrt(n_eff)
    return q * (1.0 + BACKGROUND_MARGIN_SE * se_median)


def local_background(psd: np.ndarray, dof: float) -> np.ndarray:
    """The local mean spectrum at each bin (NaN where it is not tested)."""
    psd = np.asarray(psd, float)
    n = psd.size
    hw, gap = BACKGROUND_HALF_WIDTH, PEAK_HALF_WIDTH
    out = np.full(n, np.nan)
    if n <= hw:
        return out
    padded = np.concatenate([psd, np.full(hw, np.nan)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * hw + 1)
    # window r is centred on bin r + hw
    keep = np.r_[0:hw - gap, hw + gap + 1:2 * hw + 1]
    sides = windows[:, keep]
    counts = np.isfinite(sides).sum(axis=1)
    ok = counts >= hw - gap
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN windows
        med = np.nanmedian(sides, axis=1)
    centres = np.arange(windows.shape[0]) + hw
    valid = ok & (centres < n)
    median_of_mean = float(chi2.ppf(0.5, dof)) / dof
    out[centres[valid]] = med[valid] / median_of_mean
    out[~np.isfinite(out) | (out <= 0)] = np.nan
    return out


def _hann_sidelobe(d: int) -> float:
    """Envelope of a Hann taper's power spectral window ``d`` bins from its
    centre, relative to the centre: 1 / (pi d (d^2 - 1))^2 for d >= 2."""
    if d < 2:
        return 1.0
    return 1.0 / (math.pi * d * (d * d - 1)) ** 2


def find_narrow_peaks(f: np.ndarray, psd: np.ndarray, *, dof: float,
                      variance: float | None) -> PeakSearch:
    """The narrow peaks of a one-sided PSD (density, DC and Nyquist bins
    left out) on an evenly spaced frequency axis ``f``."""
    f = np.asarray(f, float)
    psd = np.asarray(psd, float)
    n = psd.size
    background = local_background(psd, dof)
    tested = np.isfinite(background) & np.isfinite(psd)
    threshold = threshold_for(dof, int(tested.sum()))
    out = PeakSearch(background=background, threshold=threshold, dof=dof)
    if n < 3 or not tested.any():
        return out
    df = float(f[1] - f[0])
    with np.errstate(all="ignore"):
        ratio = np.where(tested, psd / background, np.nan)
    gap = PEAK_HALF_WIDTH
    cand = [i for i in np.flatnonzero(tested & (ratio > threshold))
            if 0 < i < n - 1 and psd[i] >= psd[i - 1] and psd[i] > psd[i + 1]]
    cand.sort(key=lambda i: -ratio[i])
    accepted: list[int] = []
    found = []
    for i in cand:
        if any(abs(i - a) <= gap
               or psd[i] <= SIDELOBE_MARGIN * psd[a] * _hann_sidelobe(abs(i - a))
               for a in accepted):
            continue
        b0 = background[i]
        lo, hi = max(i - gap, 0), min(i + gap, n - 1)
        e = psd[lo:hi + 1] - b0
        c = i - lo
        half = e[c] / 2.0
        left = c
        while left > 0 and e[left - 1] > half:
            left -= 1
        right = c
        while right < e.size - 1 and e[right + 1] > half:
            right += 1
        if left == 0 or right == e.size - 1:
            accepted.append(i)      # still a line's lobe: never re-found
            continue                # wider than the lobe window: not narrow
        xl = (left - 1) + (half - e[left - 1]) / (e[left] - e[left - 1])
        xr = right + (e[right] - half) / (e[right] - e[right + 1])
        width_bins = xr - xl
        accepted.append(i)
        if width_bins > MAX_FWHM_BINS:
            continue
        lobe = slice(max(c - 2, 0), min(c + 2, e.size - 1) + 1)
        pos = np.clip(e[lobe], 0.0, None)
        fc = float(np.sum(f[lo:hi + 1][lobe] * pos) / np.sum(pos))
        excess = max(float(np.sum(e)) * df, 0.0)
        share = (excess / variance if variance and np.isfinite(variance)
                 and variance > 0 else float("nan"))
        found.append((fc, float(ratio[i]), float(width_bins * df), share))
    found.sort(key=lambda p: -p[1])
    found = sorted(found[:MAX_PEAKS])
    out.f = [p[0] for p in found]
    out.height = [p[1] for p in found]
    out.width = [p[2] for p in found]
    out.variance_share = [p[3] for p in found]
    return out

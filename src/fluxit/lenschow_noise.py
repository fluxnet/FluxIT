"""The white noise of a high-frequency series, from its autocovariance at the
first lags (Lenschow, Wulfmeyer & Senff 2000).

Instrument noise that is white is uncorrelated from one sample to the next,
so it adds to the autocovariance at lag 0 only: R(0) = sigma^2_signal +
sigma^2_noise, while R(tau) for tau > 0 is the signal's alone. The signal's
autocovariance at lags 1..``LAGS`` samples is fitted with one of two forms
(``FORMS``) and extrapolated to tau = 0, which gives the signal's variance
R_fit(0) = R0; what the measured R(0) has above it is the noise:

    sigma^2_noise = R(0) - R_fit(0)

* ``linear``, the default: a straight line, R(tau) = R0 - C * tau. Langford
  et al. (2015, Sect. 2.1) extrapolate linearly over lags 1-5 and report that
  Lenschow et al. (2000) and Mauder et al. (2013) did too, the departure from
  the 2/3 law at these lags likely being the analyser's own averaging; Rannik
  et al. (2016, Sect. 2.2) fit a line over lags 1...5 (0.1-0.5 s at 10 Hz).
* ``two_thirds``: R(tau) = R0 - C * tau^(2/3), the inertial subrange's
  structure function, which grows as tau^(2/3) (Lenschow et al. 2000). An
  instrument whose own response flattens the autocovariance at the first
  lags puts this curve's intercept above R(0) more often than the line's.

Both forms take the same lags, ``MIN_LAGS``, standard error (``noise_se``,
with the form's intercept weights) and ``fit_above_variance`` rule; the form
a fit was made with is ``LenschowFit.form``, stored beside the reduction's
``NOISE_*`` keys (``NOISE_FORM_<column>``) so that a reader draws its line.

Lenschow, D. H., Wulfmeyer, V. and Senff, C. (2000): Measuring second-
through fourth-order moments in noisy data. J. Atmos. Oceanic Technol. 17,
1330-1347. Mauder et al. (2013, Agric. For. Meteorol. 169, 122-135) apply it
per half-hour, as the reduction does (``onboard_products.compute_slot_spectra``,
the ``NOISE_*`` keys beside each ``ACV_<column>``). Langford, B., Acton, W.,
Ammann, C., Valach, A. and Nemitz, E. (2015): Eddy-covariance data with low
signal-to-noise ratio: time-lag determination, uncertainties and limit of
detection. Atmos. Meas. Tech. 8, 4197-4213. Rannik, U., Peltola, O. and
Mammarella, I. (2016): Random uncertainties of flux measurements by the
eddy covariance technique. Atmos. Meas. Tech. 9, 5163-5181.

The fit is made on the autocovariance, in the variable's units squared,
never on the normalised autocorrelation. tau is in seconds, so ``C`` is in
the variable's units squared per s under ``linear`` and per s^(2/3) under
``two_thirds``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: The two forms of the fit (module docstring) and the power of tau each
#: fits R(tau) against.
LINEAR = "linear"
TWO_THIRDS = "two_thirds"
EXPONENTS = {LINEAR: 1.0, TWO_THIRDS: 2.0 / 3.0}
FORMS = tuple(EXPONENTS)
#: The form the reduction fits when the project names none
#: (``onboarding.noise_fit``; Grey, fluxit-264).
DEFAULT_FORM = LINEAR
#: The project key that chooses the form.
FORM_KEY = "onboarding.noise_fit"
#: The lags fitted, in samples: 1..LAGS (Grey, fluxit-247).
LAGS = 5
#: The fewest finite lags a fit takes: its two parameters and one degree of
#: freedom left to judge it by.
MIN_LAGS = 3
#: An R_fit(0) above the measured R(0) by more than this many standard errors
#: of the estimate is no noise estimate: the autocovariance is not the
#: inertial subrange's at these lags (an instrument's low-pass filter flattens
#: it at small lags). Within it the noise is too small to see, and reads 0.
BEYOND_SE = 2.0
#: Below this share of R(0), a deficit is the arithmetic's, not the fit's.
_ROUNDING = 1e-9
#: The blocks a half-hour is cut into for the estimate's standard error
#: (``noise_se``): one minute each over a half-hour.
SE_BLOCKS = 30

#: Why a half-hour has no noise estimate (``LenschowFit.reason``; "" when it
#: has one).
NO_SERIES = "no_series"                    # no finite autocovariance at lag 0
TOO_FEW_MEASURED = "too_few_measured"      # mostly filled by gap interpolation
TOO_FEW_LAGS = "too_few_lags"              # fewer than MIN_LAGS finite lags
FIT_ABOVE_VARIANCE = "fit_above_variance"  # R_fit(0) > R(0) beyond BEYOND_SE


@dataclass(frozen=True)
class LenschowFit:
    """One autocovariance's Lenschow fit and the noise it gives.

    ``noise_variance`` and ``noise_std`` are in the variable's units squared
    and its units; NaN wherever ``reason`` is set. ``r0`` is R_fit(0) and
    ``c`` the fit's C, finite wherever a fit was made (so also under
    ``fit_above_variance`` and ``too_few_measured``). ``lags`` is how many of
    the lags 1..LAGS entered the fit. ``variance`` is the measured R(0).
    ``se`` is the standard error of R(0) - R_fit(0) the deficit was judged
    by, in the variable's units squared. ``form`` is the form fitted
    (``FORMS``): C is in units squared per s under ``linear``, per s^(2/3)
    under ``two_thirds``.
    """
    noise_variance: float
    noise_std: float
    r0: float
    c: float
    lags: int
    variance: float
    se: float = math.nan
    reason: str = ""
    form: str = DEFAULT_FORM

    def without_estimate(self, reason: str) -> LenschowFit:
        """The same fit, its noise withheld for ``reason``."""
        return LenschowFit(math.nan, math.nan, self.r0, self.c, self.lags,
                           self.variance, self.se, reason, self.form)


def check_form(form: str) -> str:
    """``form`` if it is one of ``FORMS``; a ValueError naming them if not."""
    if form not in EXPONENTS:
        raise ValueError(f"Unknown noise fit form {form!r}: use one of "
                         f"{', '.join(FORMS)}.")
    return form


def form_from(cfg) -> str:
    """The form ``cfg`` asks for under ``FORM_KEY`` (``onboarding.noise_fit``):
    ``DEFAULT_FORM`` when unset or empty, a ValueError for a word that is
    not one of ``FORMS``, so that a typo stops the reduction rather than
    fitting the other form."""
    value = cfg.get(FORM_KEY) if cfg is not None else None
    text = str(value).strip().lower() if value is not None else ""
    return check_form(text) if text else DEFAULT_FORM


def _abscissa(k: np.ndarray, fs: float, form: str) -> np.ndarray:
    """The abscissa ``form`` fits R(k) against: (k / fs)^p, tau in s."""
    return (k / fs) ** EXPONENTS[form]


def _intercept_weights(k: np.ndarray, fs: float, form: str = DEFAULT_FORM) -> np.ndarray:
    """``w`` with R_fit(0) = sum(w * R(k)): the least-squares intercept of
    R(k) on ``form``'s abscissa (tau, or tau^(2/3)), as weights on the lags
    ``k`` (they sum to 1)."""
    x = _abscissa(k, fs, form)
    xm = x.mean()
    return 1.0 / k.size - xm * (x - xm) / float(np.sum((x - xm) ** 2))


def noise_se(d, fs: float, *, form: str = DEFAULT_FORM, lags: int = LAGS,
             blocks: int = SE_BLOCKS) -> float:
    """The standard error of R(0) - R_fit(0) for the series ``d`` (mean
    removed, finite), from the data: the estimate is the mean over t of
    ``g_t = sum_k w_k d_t (d_t - d_{t+k})`` (``w`` the intercept weights), a
    product of the series with its own small-lag increments, which
    decorrelates within a few samples; the standard error is that of its
    block means. The fit's own residuals cannot give it: the autocovariance's
    errors at neighbouring lags are nearly the same error. NaN for fewer than
    two blocks."""
    d = np.asarray(d, dtype=float)
    m = d.size - lags
    nb = min(blocks, m // (lags + 1)) if m > 0 else 0
    if nb < 2:
        return math.nan
    w = _intercept_weights(np.arange(1, lags + 1), fs, check_form(form))
    head = d[:m]
    g = head * head
    for k, wk in enumerate(w, start=1):
        g -= wk * head * d[k:k + m]
    means = np.array([b.mean() for b in np.array_split(g, nb)])
    return float(np.std(means, ddof=1) / math.sqrt(nb))


def lenschow_fit(acv, fs: float, *, form: str = DEFAULT_FORM,
                 se: float | None = None, lags: int = LAGS) -> LenschowFit:
    """The Lenschow fit of ``acv``, the autocovariance at lags 0, 1, 2, ...
    samples (at least ``lags + 1`` values are read; NaN where missing), of a
    series sampled at ``fs`` Hz, with ``form`` (``FORMS``).

    ``se`` is the standard error of R(0) - R_fit(0) (``noise_se`` under the
    same form) that a negative deficit is judged by; without one, the
    standard error of the fit's intercept from its residuals, which
    understates it."""
    check_form(form)
    r = np.full(lags + 1, np.nan)
    given = np.asarray(acv, dtype=float)[:lags + 1]
    r[:given.size] = given
    variance = float(r[0])
    if not math.isfinite(variance) or not (fs > 0):
        return LenschowFit(math.nan, math.nan, math.nan, math.nan, 0, variance,
                           reason=NO_SERIES, form=form)
    k = np.arange(1, lags + 1)
    y = r[1:]
    ok = np.isfinite(y)
    n = int(ok.sum())
    if n < MIN_LAGS:
        return LenschowFit(math.nan, math.nan, math.nan, math.nan, n, variance,
                           reason=TOO_FEW_LAGS, form=form)
    k, y = k[ok], y[ok]
    x = _abscissa(k, fs, form)
    r0 = float(np.sum(_intercept_weights(k, fs, form) * y))
    xm = x.mean()
    sxx = float(np.sum((x - xm) ** 2))
    slope = float(np.sum((x - xm) * (y - y.mean()))) / sxx
    if se is None or not math.isfinite(se):
        s2 = float(np.sum((y - (r0 + slope * x)) ** 2)) / (n - 2)
        se = math.sqrt(s2 * (1.0 / n + xm * xm / sxx))
    noise = variance - r0
    if noise < 0.0:
        if -noise > max(BEYOND_SE * se, _ROUNDING * abs(variance)):
            return LenschowFit(math.nan, math.nan, r0, -slope, n, variance, se,
                               FIT_ABOVE_VARIANCE, form)
        noise = 0.0
    return LenschowFit(noise, math.sqrt(noise), r0, -slope, n, variance, se, "", form)

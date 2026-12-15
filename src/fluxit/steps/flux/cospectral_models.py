"""Cospectral models for spectral correction methods.

Provides theoretical cospectral shapes as functions of frequency, stability,
measurement height, and wind speed.  Used by spectral correction methods
(Moncrieff et al. 1997, Massman 2000) to estimate the ideal cospectral energy
distribution.

Currently implemented:
    - Kaimal / Moncrieff et al. (1997) model (stability-dependent)

Future:
    - Additional models (e.g., measured ensemble cospectra)
"""
from __future__ import annotations

import numpy as np


def cospectrum_kaimal(f: np.ndarray, z: float, d: float,
                      U: float, zL: float,
                      flux_type: str = "scalar") -> np.ndarray:
    """Kaimal cospectral model (Moncrieff et al. 1997, Eqs. 13-16).

    Parameters
    ----------
    f : array
        Frequencies [Hz] (must be > 0).
    z : float
        Measurement height [m].
    d : float
        Displacement height [m].
    U : float
        Mean horizontal wind speed [m/s].
    zL : float
        Stability parameter z/L [dimensionless].
    flux_type : str
        ``"scalar"`` for scalar fluxes (wT, wCO2, wH2O, ...),
        ``"momentum"`` for Reynolds stress (uw).

    Returns
    -------
    Co : array
        Normalised cospectral density f·Co(f) / cov at each frequency.
        Integrates to ~1 over log(f).
    """
    z_eff = max(z - d, 0.1)
    # Normalised frequency (wavenumber)
    k = f * z_eff / U

    Co = np.zeros_like(f)

    if zL >= 0:
        # ── Stable ──  (Moncrieff et al. 1997)
        # Scalar and momentum use different coefficients.
        if flux_type == "momentum":
            A = 0.124 * (1.0 + 7.9 * zL) ** 0.75
        else:
            A = 0.284 * (1.0 + 6.4 * zL) ** 0.75
        B = 2.34 * A ** (-1.1)
        Co = k / (A + B * k ** 2.1)
    else:
        # ── Unstable ──
        if flux_type == "momentum":
            # Reynolds stress (uw) — two regimes
            low = k < 0.24
            high = ~low
            Co[low] = 20.78 * k[low] / (1.0 + 31.0 * k[low]) ** 1.575
            Co[high] = 12.66 * k[high] / (1.0 + 9.6 * k[high]) ** 2.4
        else:
            # Scalar fluxes (wT, wCO2, wH2O, ...) — two regimes
            low = k < 0.54
            high = ~low
            Co[low] = 12.92 * k[low] / (1.0 + 26.7 * k[low]) ** 1.375
            Co[high] = 4.378 * k[high] / (1.0 + 3.8 * k[high]) ** 2.4

    return Co


def peak_frequency(z: float, d: float, U: float, zL: float) -> float:
    """Cospectral peak frequency [Hz] as a function of stability.

    Used by Massman (2000/2001) for the closed-form correction.

    Parameters
    ----------
    z, d, U, zL : float
        Measurement height, displacement height, wind speed, stability.

    Returns
    -------
    f_x : float
        Peak frequency [Hz].
    """
    z_eff = max(z - d, 0.1)
    if zL >= 0:
        # Stable: Massman 2000, Eq. 12
        n_x = 2.0 - 1.915 / (1.0 + 0.5 * zL)
    else:
        # Unstable: constant
        n_x = 0.085
    return n_x * U / z_eff

"""Transfer function building blocks for spectral corrections.

Each function returns an array of attenuation values in [0, 1] at the given
frequencies.  Spectral correction methods combine these multiplicatively to
form the total system transfer function.

All frequencies in Hz.  All lengths in metres unless noted.  Temperature in K.
Pressure in Pa.
"""
from __future__ import annotations

import math

import numpy as np

from fluxit.refusal import Refusal


# ──────────────────────────────────────────────────────────────────────
# Sensor dynamic response
# ──────────────────────────────────────────────────────────────────────

def tf_dynamic_response(f: np.ndarray, tau: float) -> np.ndarray:
    """First-order low-pass: sensor time constant.

    TF(f) = 1 / sqrt(1 + (2πfτ)²)

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    tau : float
        Time constant [s].
    """
    if tau <= 0:
        return np.ones_like(f)
    return 1.0 / np.sqrt(1.0 + (2.0 * np.pi * f * tau) ** 2)


# ──────────────────────────────────────────────────────────────────────
# Path / volume averaging
# ──────────────────────────────────────────────────────────────────────

def tf_path_averaging(f: np.ndarray, path_length: float,
                      U: float) -> np.ndarray:
    """Spatial averaging along the sensing path.

    Sinc approximation for a line sensor of length L in a flow of speed U:

        TF(f) = sin(πfL/U) / (πfL/U)    (sinc function)

    Appropriate for open-path IRGA line averaging. For sonic anemometers
    use :func:`tf_path_averaging_sonic` instead — the transducer geometry
    yields a different closed form.
    """
    if path_length <= 0 or U <= 0:
        return np.ones_like(f)
    x = np.pi * f * path_length / U
    tf = np.ones_like(f)
    nonzero = x > 1e-10
    tf[nonzero] = np.sin(x[nonzero]) / x[nonzero]
    return np.abs(tf)


def tf_path_averaging_sonic(f: np.ndarray, path_length: float,
                             U: float) -> np.ndarray:
    """Sonic anemometer line-averaging transfer function (Moore 1986).

    Closed form that accounts for the effective sonic line-averaging
    geometry along the measurement axis:

        TF(f) = (2/x) · [1 + exp(-2x)/2 − 3·(1 − exp(-2x))/(4x)]

    where ``x = π·f·L/U``.  Matches EddyPro's
    ``AnalyticLowPassTransferFunction`` ``wsonic`` component for u, v, w,
    and Ts.
    """
    if path_length <= 0 or U <= 0:
        return np.ones_like(f)
    x = np.pi * f * path_length / U
    tf = np.ones_like(f)
    nonzero = x > 1e-10
    xn = x[nonzero]
    tf[nonzero] = (2.0 / xn) * (
        1.0 + np.exp(-2.0 * xn) / 2.0
        - 3.0 * (1.0 - np.exp(-2.0 * xn)) / (4.0 * xn)
    )
    return np.abs(tf)


def tf_path_averaging_irga(f: np.ndarray, path_length: float,
                            U: float) -> np.ndarray:
    """IRGA line-averaging transfer function (Moore 1986).

    For an IRGA whose optical / sample path is crossed by a (predominantly
    horizontal) wind:

        TF(f) = sqrt[ (3 + e^(-2x) - 4·(1 - e^(-2x))/(2x)) / (2x) ]

    where ``x = π·f·L/U``.

    Matches EddyPro's ``AnalyticLowPassTransferFunction`` ``wirga`` component
    (used for CO2, H2O, CH4, gas4).
    """
    if path_length <= 0 or U <= 0:
        return np.ones_like(f)
    x = np.pi * f * path_length / U
    tf = np.ones_like(f)
    nonzero = x > 1e-10
    xn = x[nonzero]
    e2x = np.exp(-2.0 * xn)
    inside = (3.0 + e2x - 4.0 * (1.0 - e2x) / (2.0 * xn)) / (2.0 * xn)
    inside = np.where(inside < 0, 0.0, inside)
    tf[nonzero] = np.sqrt(inside)
    return tf


def cell_flow_speed(flow_rate: float, cell_diam: float, p_ambient: float,
                    p_cell: float) -> float:
    """Mean speed of the gas along a closed cell held at ``p_cell`` [m/s].

    The sample flow ``Q`` is declared at ambient pressure. In a cell held at
    ``p_cell`` the same molar flow fills ``p_ambient / p_cell`` times that
    volume (isothermal), and crosses the bore's area:

        U_cell = Q · (p_ambient / p_cell) / (π d² / 4)

    It replaces the wind speed in the analyser's averaging term for a cell
    the flow drives (``x = π f L / U_cell``, ``tf_path_averaging_irga``;
    ``τ = L / (4 U_cell)``, ``equivalent_time_constant``).

    Parameters
    ----------
    flow_rate : float
        Sample flow at ambient pressure [m³/s].
    cell_diam : float
        The cell's inner diameter [m].
    p_ambient, p_cell : float
        Ambient and cell pressure, in one unit (the ratio is what is read).

    Returns 0.0 when an input is not a positive number: the caller then
    applies no cell term.
    """
    try:
        q, d, pa, pc = (float(flow_rate), float(cell_diam), float(p_ambient),
                        float(p_cell))
    except (TypeError, ValueError):
        return 0.0
    if not all(np.isfinite(v) and v > 0 for v in (q, d, pa, pc)):
        return 0.0
    return q * (pa / pc) / (np.pi * d ** 2 / 4.0)


def tf_volume_averaging(f: np.ndarray, path_length: float,
                        path_width: float, U: float) -> np.ndarray:
    """Volume averaging for a finite-width sensing volume.

    Approximation from Massman (2000, Table 1): combines line averaging
    along the path with a transverse correction.

    Note
    ----
    Superseded by :func:`tf_path_averaging_irga` for IRGA line averaging in
    the Moncrieff97 chain — EP uses Moore (1986) wirga, not the sinc form.
    Kept for backward compatibility / other potential callers.

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    path_length : float
        Sensing volume length [m] (along flow).
    path_width : float
        Sensing volume width [m] (transverse).
    U : float
        Mean wind speed [m/s].
    """
    tf_line = tf_path_averaging(f, path_length, U)
    if path_width <= 0 or U <= 0:
        return tf_line
    # Transverse averaging (Gaussian approximation)
    tf_transverse = np.exp(-0.5 * (2.0 * np.pi * f * path_width / (4.0 * U)) ** 2)
    return tf_line * tf_transverse


# ──────────────────────────────────────────────────────────────────────
# Sensor separation
# ──────────────────────────────────────────────────────────────────────

def tf_sensor_separation(f: np.ndarray, separation: float,
                         U: float) -> np.ndarray:
    """Exponential decay for sensor separation.

    TF(f) = exp(-9.9 * (f * sep / U)^1.5)

    From Moncrieff et al. (1997) / Moore (1986).

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    separation : float
        Distance between sensors [m].
    U : float
        Mean wind speed [m/s].
    """
    if separation <= 0 or U <= 0:
        return np.ones_like(f)
    x = f * separation / U
    return np.exp(-9.9 * x ** 1.5)


# ──────────────────────────────────────────────────────────────────────
# Tube attenuation (closed-path systems)
# ──────────────────────────────────────────────────────────────────────

# ── Diffusivity models ────────────────────────────────────────────────
#
# Two modes for the molecular diffusivity D of gases in air used by the
# tube-attenuation transfer function:
#
#   ``massman98``  (default)
#       Fixed table at STP (0 °C, 1 atm) from Massman (1998, Atm. Env.,
#       Table 2).  Temperature- and pressure-independent.  Matches
#       EddyPro's ``Dc(co2:gas4)`` array exactly.
#
#   ``fuller66``
#       Same STP base values, scaled with temperature and pressure
#       following the Fuller–Schettler–Giddings (1966) correlation:
#
#           D(T, P) = D_STP × (T / T_STP)^1.75 × (P_STP / P)
#
#       where T_STP = 273.15 K, P_STP = 101 325 Pa.  This is the
#       standard semi-empirical result from kinetic theory for binary
#       gas diffusion.  At 25 °C the scaling gives D about 17 % above
#       the STP value; the difference grows with temperature and
#       decreases with altitude (lower P → higher D).
#
# References
# ----------
# Massman, W.J. (1998). A review of the molecular diffusivities of
#     H₂O, CO₂, CH₄, CO, O₃, SO₂, NH₃, N₂O, NO, and NO₂ in air,
#     O₂ and N₂ near STP. Atmos. Environ. 32(6), 1111–1127.
# Fuller, E.N., Schettler, P.D., Giddings, J.C. (1966). New method
#     for prediction of binary gas-phase diffusion coefficients.
#     Ind. Eng. Chem. 58(5), 18–27.
#
# Configurable via:
#     flux_computation.correct_spectral_attenuations.moncrieff97.diffusivity = massman98 | fuller66

_T_STP = 273.15    # K
_P_STP = 101325.0  # Pa


class UndeclaredSpeciesData(Refusal, LookupError):
    """A species-specific constant needed for a correction is not declared.

    Raised instead of substituting another gas's value: a diffusivity or a
    tube-attenuation curve borrowed from a different molecule produces a
    plausible number that is wrong by tens of per cent, and nothing
    downstream can tell it from a computed one.
    """


def diffusivity_stp(species: str) -> float | None:
    """Molecular diffusivity in air at STP [m² s⁻¹], or None if undeclared.

    Declared per species in ``species.ini`` as ``diffusivity_stp``, sourced
    from Massman (1998) Table 2. EddyPro carries the same four values for
    CO2, H2O, CH4 and N2O (`m_common_global_var.f90`, `data (Dc(mmm) ...`)
    and asks the user for a fourth gas's; FluxIT asks the registry.
    """
    from fluxit.species import load_species_registry

    rec = load_species_registry().get((species or "").upper())
    if not rec:
        return None
    d = rec.get("diffusivity_stp")
    try:
        return float(d) if d not in (None, "") else None
    except (TypeError, ValueError):
        return None


def diffusivity_massman98(species: str) -> float:
    """Molecular diffusivity D [m² s⁻¹] — Massman (1998) fixed at STP."""
    d = diffusivity_stp(species)
    if d is None:
        raise UndeclaredSpeciesData(
            f"no diffusivity_stp declared for {species!r} in species.ini; "
            "Massman (1998) Table 2 lists H2O, CO2, CH4, CO, O3, SO2, NH3, "
            "N2O, NO and NO2")
    return d


def diffusivity_fuller66(species: str, T: float, P: float) -> float:
    """Molecular diffusivity D [m² s⁻¹] — Fuller et al. (1966) T,P-scaled.

    D(T, P) = D_STP × (T / 273.15)^1.75 × (101325 / P)
    """
    D0 = diffusivity_massman98(species)
    return D0 * (T / _T_STP) ** 1.75 * (_P_STP / P)


# ── Kinematic viscosity ──────────────────────────────────────────────
# EP uses a T-only polynomial (pressure-independent).  The polynomial
# is a fit to tabulated kinematic viscosity of dry air; it agrees with
# Sutherland's law to < 1 % over −20 to +50 °C at sea level.

def _kinematic_viscosity_ep(T: float) -> float:
    """Kinematic viscosity of air [m² s⁻¹] — EddyPro polynomial.

    Matches EP ``bpcf_analytic_transfer_functions.f90:99``.
    """
    return (-1.1555e-14 * T ** 3
            + 9.5728e-11 * T ** 2
            + 3.7604e-8 * T
            - 3.4484e-6)


# ── Backward-compat shims used by tf_tube_attenuation ────────────────
# The default diffusivity_mode is "massman98" (EP-matching).  Callers
# that want fuller66 pass diffusivity_mode="fuller66" to
# tf_tube_attenuation.

def _air_kinematic_viscosity(T: float, P: float) -> float:
    """Kinematic viscosity — EP polynomial (T only, P ignored)."""
    return _kinematic_viscosity_ep(T)


def _diffusivity(species: str, T: float, P: float,
                 mode: str = "massman98") -> float:
    """Molecular diffusivity dispatch."""
    if mode == "fuller66":
        return diffusivity_fuller66(species, T, P)
    return diffusivity_massman98(species)


def tf_tube_attenuation(f: np.ndarray, tube_length: float,
                        tube_diam: float, flow_rate: float,
                        T: float = 293.15, P: float = 101325.0,
                        species: str = "CO2",
                        diffusivity_mode: str = "massman98") -> np.ndarray:
    """Transfer function for tube attenuation (closed-path systems).

    Laminar or turbulent regime based on Reynolds number.

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    tube_length : float
        Tube length [m].
    tube_diam : float
        Tube inner diameter [m].
    flow_rate : float
        Volume flow rate [m³/s].
    T : float
        Air temperature [K].
    P : float
        Air pressure [Pa].
    species : str
        Gas species for diffusivity lookup.
    diffusivity_mode : str
        ``"massman98"`` (fixed at STP, matches EP) or ``"fuller66"``
        (T,P-scaled via Fuller et al. 1966).
    """
    if tube_length <= 0 or tube_diam <= 0 or flow_rate <= 0:
        return np.ones_like(f)

    radius = tube_diam / 2.0
    area = math.pi * radius ** 2
    U_tube = flow_rate / area  # mean flow speed in tube [m/s]

    nu = _air_kinematic_viscosity(T, P)
    Re = U_tube * tube_diam / nu

    if Re < 2300:
        # Laminar: Lenschow & Raupach (1991)
        D_c = _diffusivity(species, T, P, mode=diffusivity_mode)
        tau_tube = math.pi * radius**2 * tube_length / flow_rate
        x = tau_tube * (math.pi * radius * f) ** 2 / (6.0 * D_c)
        return np.exp(-x)
    else:
        # Turbulent: Massman & Ibrom (2008) approximation
        x = 80.0 * radius * f**2 * Re**(-0.125) * tube_length / U_tube**2
        return np.exp(-x)


# ──────────────────────────────────────────────────────────────────────
# High-pass transfer functions (detrending effects)
# ──────────────────────────────────────────────────────────────────────
# References:
#   Moncrieff et al. (2004), Handbook of Micrometeorology
#   Kristensen (1998)
#   Aubinet et al. (2000), EuroFlux methodology
#   Geissler & Ibrom (2008)

def tf_highpass_block_average(f: np.ndarray, T: float) -> np.ndarray:
    """High-pass TF for block averaging (Reynolds decomposition).

    TF(f) = 1 - sinc²(πfT)

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    T : float
        Averaging period [s].
    """
    if T <= 0:
        return np.ones_like(f)
    phase = np.pi * f * T
    tf = np.ones_like(f)
    nonzero = phase > 1e-10
    tf[nonzero] = 1.0 - (np.sin(phase[nonzero]) / phase[nonzero]) ** 2
    return tf


def tf_highpass_linear_detrend(f: np.ndarray, T: float,
                                tau: float) -> np.ndarray:
    """High-pass TF for linear detrending.

    TF(f) = 1 - sinc²(πfT) - 3·[sinc(πfτ) - cos(πfτ)]² / (πfτ)²

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    T : float
        Averaging period [s].
    tau : float
        Detrending time constant [s].  If 0 or equal to T, falls back to
        block averaging.
    """
    if T <= 0:
        return np.ones_like(f)
    if tau <= 0:
        return tf_highpass_block_average(f, T)

    tf_ba = tf_highpass_block_average(f, T)
    phase_ld = np.pi * f * tau
    correction = np.zeros_like(f)
    nonzero = phase_ld > 1e-10
    sinc_ld = np.sin(phase_ld[nonzero]) / phase_ld[nonzero]
    cos_ld = np.cos(phase_ld[nonzero])
    correction[nonzero] = 3.0 * (sinc_ld - cos_ld) ** 2 / phase_ld[nonzero] ** 2
    return tf_ba - correction


def tf_highpass_running_mean(f: np.ndarray, fs: float,
                              tau_c: float) -> np.ndarray:
    """High-pass TF for running mean / exponential weighted average.

    TF(f) = φ² / (1 + φ²/η)

    where η = exp(-Δt/τ_c), φ = 2πf·η / [fs·(1-η)]

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    fs : float
        Sampling frequency [Hz].
    tau_c : float
        Time constant of the running mean [s].
    """
    if fs <= 0 or tau_c <= 0:
        return np.ones_like(f)
    dt = 1.0 / fs
    eta = math.exp(-dt / tau_c)
    if eta >= 1.0 or eta <= 0.0:
        return np.ones_like(f)
    tau_eff = eta / (fs * (1.0 - eta))
    phi = 2.0 * np.pi * f * tau_eff
    phi2 = phi ** 2
    return phi2 / (1.0 + phi2 / eta)


# ──────────────────────────────────────────────────────────────────────
# Massman 1991 tube attenuation LUT (Λ as a function of Re)
# ──────────────────────────────────────────────────────────────────────
# Λ(Re) lookup tables from EP bpcf_massman_00.f90:225-240.
# Massman, W.J. (1991). The attenuation of concentration fluctuations
#   in turbulent flow through a tube. J. Geophys. Res. 96, 15269-15273.

_LUT_RE = [
    2300, 2500, 2600, 2800, 3000, 3400, 4000, 5000, 6000, 7000,
    8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000,
    17000, 18000, 19000, 20000, 30000, 40000, 60000, 80000, 100000,
]

_LUT_LAMBDA = {
    "CO2": [
        24.39, 12.21, 10.33, 8.13, 6.83, 5.3, 4.05, 2.97, 2.37, 1.99,
        1.71, 1.51, 1.36, 1.23, 1.13, 1.04, 0.97, 0.91, 0.86, 0.81,
        0.77, 0.73, 0.7, 0.49, 0.39, 0.3, 0.25, 0.22,
    ],
    "H2O": [
        14.03, 8.22, 7.17, 5.89, 5.09, 4.1, 3.25, 2.47, 2.02, 1.72,
        1.5, 1.34, 1.21, 1.11, 1.02, 0.95, 0.89, 0.83, 0.79, 0.75,
        0.71, 0.68, 0.65, 0.47, 0.38, 0.29, 0.24, 0.21,
    ],
    "CH4": [
        14.73, 8.52, 7.42, 6.07, 5.23, 4.2, 3.32, 2.52, 2.05, 1.74,
        1.52, 1.35, 1.22, 1.12, 1.03, 0.96, 0.9, 0.84, 0.79, 0.75,
        0.72, 0.68, 0.65, 0.47, 0.38, 0.29, 0.24, 0.22,
    ],
}


def _lut_lambda(Re: float, species: str) -> float | None:
    """Look up Λ(Re) for tube attenuation (Massman 1991).

    Linear interpolation on the EP lookup table.  Returns None for
    Re < 2300 (laminar regime — Massman's turbulent-flow formula
    does not apply), and raises :class:`UndeclaredSpeciesData` for a species
    with no table, which is a different thing and must not be silently
    treated as the laminar case.
    """
    if Re < 2300:
        return None
    table = _LUT_LAMBDA.get(species)
    if table is None:
        raise UndeclaredSpeciesData(
            f"no Massman (1991) Lambda(Re) table for {species!r}; the tube "
            "attenuation of that gas cannot be computed, and CO2's curve is "
            "not a substitute for it")
    # Find bracketing index
    idx = 0
    for i in range(1, len(_LUT_RE)):
        if _LUT_RE[i] > Re:
            idx = i - 1
            break
    else:
        idx = len(_LUT_RE) - 2  # clamp to last interval
    # Linear interpolation
    frac = (Re - _LUT_RE[idx]) / (_LUT_RE[idx + 1] - _LUT_RE[idx])
    return table[idx] + frac * (table[idx + 1] - table[idx])


# ──────────────────────────────────────────────────────────────────────
# Equivalent time constant (Massman 2000, Table 1 & Eq. 9)
# ──────────────────────────────────────────────────────────────────────

def equivalent_time_constant(
    sa_vpath: float,
    sa_hpath: float,
    ga_path_length: float,
    ga_path_width: float,
    separation_h: float,
    U: float,
    tube_length: float = 0.0,
    tube_diam: float = 0.0,
    flow_rate: float = 0.0,
    T: float = 293.15,
    species: str = "CO2",
    flux_type: str = "scalar",
    ga_bandwidth: float = 0.0,
    ga_speed: float | None = None,
) -> float:
    """Combined effective time constant τ_e (Massman 2000, Eq. 9).

    τ_e = sqrt(Σ τ_i²)

    Time constants follow Massman (2000), Table 1 exactly:

    =========================================  ================  =======
    Cause                                      τ                 Ref
    =========================================  ================  =======
    SA line avg (momentum, horizontal)         l_u / (2.8·U)     [1]
    SA line avg (momentum, vertical)           l_w / (5.7·U)     [1]
    SA line avg (scalar)                       l_w / (8.4·U)     [2]
    Lateral separation                         l_lat / (1.1·U)   [3]
    GA line averaging                          l_scalar / (4·U)  [4]
    GA volume averaging (cylinder)             (0.2+0.4d/l)l/U   [5]
    Tube attenuation (turbulent, Λ(Re) LUT)    √(Λ·a·Lt)/(0.83Ut) [6]
    GA bandwidth limitation                    t_bw              [7]
    =========================================  ================  =======

    [1] Kaimal et al. 1968  [2] Kristensen & Fitzjarrald 1984
    [3] Kristensen & Jensen 1979  [4] Gurvich 1962; Silverman 1968
    [5] Andreas 1981  [6] Massman 1991  [7] EP-specific (0.016 s for LI-7500)

    Note: no vertical separation (Massman 2000, p. 189), no sensor
    dynamic response τ (not in Table 1).

    Parameters
    ----------
    sa_vpath, sa_hpath : float
        Sonic vertical and horizontal path lengths [m].
    ga_path_length, ga_path_width : float
        GA sensing path length and width [m].
    separation_h : float
        Horizontal (lateral) sensor separation [m].
    U : float
        Mean horizontal wind speed [m/s].
    tube_length, tube_diam, flow_rate : float
        Tube geometry: length [m], inner diameter [m], flow [m³/s].
    T : float
        Air temperature [K] (for Re calculation via viscosity).
    species : str
        Gas species for Λ(Re) lookup.
    flux_type : str
        ``"scalar"`` or ``"momentum"`` — controls sonic time constants.
    ga_bandwidth : float
        GA bandwidth limitation time constant [s] (EP: 0.016 for LI-7500).
    ga_speed : float, optional
        The speed the GA's path is averaged at in its line term [m/s]. None
        (a sensor in the wind): ``U``. A closed cell the flow drives passes
        ``cell_flow_speed`` and no path width, so it has no volume term.
    """
    if U <= 0:
        return 0.0

    taus: list[float] = []

    # ── Sonic anemometer line averaging ──
    if flux_type == "momentum":
        # Horizontal: l_u / (2.8·U)
        if sa_hpath > 0:
            taus.append(sa_hpath / (2.8 * U))
        # Vertical: l_w / (5.7·U)
        if sa_vpath > 0:
            taus.append(sa_vpath / (5.7 * U))
    else:
        # Scalar: l_w / (8.4·U)
        if sa_vpath > 0:
            taus.append(sa_vpath / (8.4 * U))

    # ── Lateral (horizontal) separation ──
    if separation_h > 0:
        taus.append(separation_h / (1.1 * U))

    # ── GA line averaging: along a cell at the gas speed in it, else in the wind ──
    u_ga = U if ga_speed is None else ga_speed
    if ga_path_length > 0 and u_ga > 0:
        taus.append(ga_path_length / (4.0 * u_ga))

    # ── GA volume averaging (right circular cylinder) ──
    if ga_path_length > 0 and ga_path_width > 0:
        ratio = ga_path_width / ga_path_length
        taus.append((0.2 + 0.4 * ratio) * ga_path_length / U)

    # ── GA bandwidth limitation ──
    if ga_bandwidth > 0:
        taus.append(ga_bandwidth)

    # ── Tube attenuation (turbulent flow, Massman 1991 Λ(Re) LUT) ──
    if tube_length > 0 and tube_diam > 0 and flow_rate > 0:
        radius = tube_diam / 2.0
        area = math.pi * radius ** 2
        U_tube = flow_rate / area
        nu = _air_kinematic_viscosity(T, 101325.0)
        Re = U_tube * tube_diam / nu
        lam = _lut_lambda(Re, species)
        if lam is not None:
            # τ_tube = sqrt(Λ · a · L_t) / (0.83 · U_t)
            taus.append(math.sqrt(lam * radius * tube_length) / (0.83 * U_tube))
        # else: laminar (Re<2300) — EP sets τ_tube ≈ 0 (no contribution)

    return math.sqrt(sum(t ** 2 for t in taus))


# ──────────────────────────────────────────────────────────────────────
# Empirical IIR transfer function (Fratini et al. 2012)
# ──────────────────────────────────────────────────────────────────────

def tf_iir_empirical(f: np.ndarray, fc: float) -> np.ndarray:
    """First-order IIR low-pass transfer function (Lorentzian).

    |H(f)|² = 1 / (1 + (f/fc)²)

    This is the magnitude-squared response of a first-order low-pass
    filter.  It applies identically to both power spectra and cospectra
    (when the quadrature spectrum Q ≈ 0).

    Used in the Fratini (2012) in-situ spectral correction method to
    model the combined high-frequency attenuation from all instrument
    and setup effects as a single empirical cutoff frequency.

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    fc : float
        Cutoff frequency [Hz] — the frequency at which spectral power
        is halved (−3 dB point).

    Returns
    -------
    np.ndarray
        Transfer function values |H|², same shape as *f*.
    """
    if fc <= 0:
        return np.ones_like(f)
    return 1.0 / (1.0 + (f / fc) ** 2)


# ──────────────────────────────────────────────────────────────────────
# Peltola phase-shift transfer functions (Peltola et al. 2021)
# ──────────────────────────────────────────────────────────────────────

def tf_phase_shift(f: np.ndarray, tau: float, t_lpf: float) -> np.ndarray:
    """Phase-shift transfer function H_p (Peltola et al. 2021, Eq. 6).

    H_p(f) = cos(φ) − 2πfτ · sin(φ)    where φ = −2πf · t_lpf

    When cross-covariance maximization is used for time-lag correction,
    the low-pass filter induces an additional lag t_lpf ≈ 0.63τ that
    gets removed alongside the physical transport delay.  This over-
    compensation distorts the measured cospectrum.  H_p captures this
    distortion.

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    tau : float
        System time constant [s].
    t_lpf : float
        Low-pass-filter-induced time lag [s].

    Returns
    -------
    np.ndarray
        H_p values, same shape as *f*.  Can be negative at high
        frequencies (physically meaningful — the phase shift genuinely
        reduces the cospectral contribution at those frequencies).
    """
    omega = 2.0 * np.pi * f
    phi = -omega * t_lpf
    return np.cos(phi) - omega * tau * np.sin(phi)


def tf_iir_with_phase(f: np.ndarray, tau: float,
                      t_lpf: float) -> np.ndarray:
    """Combined H·H_p transfer function (Peltola Method 4).

    H(f) · H_p(f) where:
        H   = 1 / (1 + (2πfτ)²)
        H_p = cos(φ) − 2πfτ · sin(φ),  φ = −2πf · t_lpf

    This is the effective cospectral transfer function after time-lag
    correction.  Used to fit τ and t_lpf jointly to the empirical
    cospectral ratio (Co_wGas / Co_wTs).

    Note: the product H·H_p can be negative at high frequencies.  This
    is physically correct and should not be clamped.

    Parameters
    ----------
    f : array
        Frequencies [Hz].
    tau : float
        System time constant [s].
    t_lpf : float
        Low-pass-filter-induced time lag [s].

    Returns
    -------
    np.ndarray
        H · H_p values, same shape as *f*.
    """
    omega = 2.0 * np.pi * f
    H = 1.0 / (1.0 + (omega * tau) ** 2)
    phi = -omega * t_lpf
    Hp = np.cos(phi) - omega * tau * np.sin(phi)
    return H * Hp

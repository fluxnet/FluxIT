"""Spectral correction factors for high-frequency flux losses.

Computes multiplicative correction factors (BPCF) that account for
high-frequency attenuation of turbulent fluxes due to:
- Sensor dynamic response (finite time constant)
- Path / volume averaging (finite sensing path)
- Sensor separation (physical distance between SA and GA)
- Tube attenuation (closed-path gas analysers)

Methods:
1. **moncrieff97** — Numerical integration using Kaimal cospectral model
   and individual transfer functions (Moncrieff et al. 1997).
2. **massman00** — Closed-form using combined effective time constant
   (Massman 2000, 2001).
3. **in_situ** — In-situ spectral correction using empirical transfer
   functions fitted from ensemble-averaged spectra. Named for none of its
   parts, which keep their papers: the direct factor on the measured w'T'
   cospectrum and its low-flux fallback (Fratini et al. 2012), the fitted
   transfer function and RH-dependent cut-off (Ibrom et al. 2007), the
   white-noise term (Aslan et al. 2021); DESIGN.md, *In-situ spectral
   corrections*. Requires a pre-computed spectral assessment
   (spectral_assessment.json).

Correction factors are stored in ``res.scf`` and applied to fluxes by
the flux computation driver.

Each flux -- every gas, H, TAU -- is corrected by its own method,
``method_for``'s answer: a gas variable's own key
(``correct_spectral_attenuations.method.<GAS>@<instrument>``), else the
run-wide one (DESIGN.md D29); H and TAU by the anemometric key
(``correct_spectral_attenuations.anemometric``: moncrieff97 or massman00,
always analytic; D30). The driver runs, per half-hour: the setup and
preconditions of each method family the gases use (analytic: moncrieff97,
massman00; in situ: in_situ) and H's and TAU's own, each gas through its own
method's body, H and TAU once, and the high-pass factor once, into every
factor.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit.aggregates import SCF_PATH_UNCORRECTED
from fluxit.columns import column_base, column_role_id, role_id_from_role
from fluxit.config import STEP_OFF, flag_on, resolve_cfg_path, DEFAULT_FAILURE_POLICY
from fluxit.constants import MW
from fluxit.instruments import resolve_sa_specs, resolve_ga_specs
from fluxit.metadata import resolve_sampling_frequency
from fluxit.species import is_sorbing, no_rolloff, parse_species_form
from fluxit.steps.flux.cospectral_models import cospectrum_kaimal, peak_frequency
from fluxit.steps.flux.transfer_functions import (
    tf_dynamic_response,
    tf_iir_empirical,
    tf_iir_with_phase,
    tf_path_averaging,
    tf_path_averaging_sonic,
    tf_path_averaging_irga,
    tf_volume_averaging,
    tf_sensor_separation,
    tf_tube_attenuation,
    tf_highpass_block_average,
    tf_highpass_linear_detrend,
    tf_highpass_running_mean,
    UndeclaredSpeciesData,
    cell_flow_speed,
    equivalent_time_constant,
)

from fluxit.steps.raw.detrend_raw_data import DEFAULT_METHOD as DETREND_DEFAULT
from fluxit.steps.raw.detrend_raw_data import DEFAULT_RUNNING_TIME_CONSTANT_S
from fluxit.store import DEFAULT_SLOT_SECONDS

logger = logging.getLogger("fluxit")


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _slot_utc_timestamp(md: dict) -> pd.Timestamp | None:
    """Return slot timestamp as a pd.Timestamp (UTC) for diagnostics lookup."""
    epoch = md.get("_slot_epoch_utc")
    if epoch is not None:
        return pd.Timestamp(epoch, unit="s", tz="UTC").tz_localize(None)
    # Fallback for legacy callers
    label = md.get("_slot_label_local")
    if label is not None:
        return pd.Timestamp(label)
    return None


def _mag(val) -> float | None:
    if val is None:
        return None
    if hasattr(val, "magnitude"):
        return float(val.magnitude)
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


#: Plausibility band for an analytic correction factor. A correction below 1
#: means the measurement gained variance, which no attenuation model can
#: produce; the ceiling is a guard against a degenerate integral, not a
#: physical limit. Long closed-path lines at low wind genuinely need large
#: water corrections -- the in-situ path allows 20 for a sorbing gas -- so
#: this is deliberately wide, and binding it is reported rather than silent.
BPCF_MIN = 1.0
BPCF_MAX = 20.0

_CLAMP_WARNED: set[str] = set()
_NO_ASSESSMENT_WARNED: set[bool] = set()


def _clamped_bpcf(value: float, what: str,
                  lo: float = BPCF_MIN, hi: float = BPCF_MAX) -> float:
    """Hold a correction factor inside its plausibility band, and say so.

    Three different uncited ceilings (10, 5, 5) used to bind in silence, so a
    correction that ran away was published as a merely large one.
    """
    if not np.isfinite(value):
        return float("nan")
    if lo <= value <= hi:
        return float(value)
    if what not in _CLAMP_WARNED:
        _CLAMP_WARNED.add(what)
        logger.warning(
            "spectral correction for %s came out at %.3g, outside the "
            "plausible band %.3g-%.3g, and has been clamped. A factor below 1 "
            "means the model produced a gain; one above the ceiling usually "
            "means a degenerate cospectral integral.", what, value, lo, hi)
    return float(min(max(value, lo), hi))


_MISSING_SPEC_WARNED: set[tuple[str, str]] = set()


def _warn_missing_spec_once(instrument: str, spec: str, term: str) -> None:
    """Report an instrument spec of zero, and the term it silently drops."""
    key = (str(instrument), spec)
    if key in _MISSING_SPEC_WARNED:
        return
    _MISSING_SPEC_WARNED.add(key)
    logger.warning(
        "instrument %s declares %s = 0, so %s contributes nothing to its "
        "spectral correction. If the value is genuinely unknown the "
        "correction is too small; declare it in the metadata or in "
        "instruments.ini.", instrument, spec, term)


def _resolve_deployment(md: dict, sa_id: str, tu: dict, st: dict, cfg=None) -> dict:
    """Gather deployment parameters needed for spectral corrections.

    Notes
    -----
    Spectral corrections run *before* thermodynamics, so ``td["TA"]``
    isn't available yet. We use the slot-mean sonic temperature as the
    air-temperature surrogate for the tube TF (EP also feeds a
    sonic-derived ``t_air`` here; the small humidity-correction offset
    is negligible for ν(T) and Dc(T) in the relevant range).

    Pressure matters only for ``diffusivity = fuller66``, which scales D by
    101325/P; EP's default table (Massman 1998) is pressure-independent. It
    used to be pinned at sea level here regardless, so the fuller66 option
    computed the sea-level answer at every altitude.
    """
    z_map = md.get("z", {})
    z = z_map.get(sa_id) if isinstance(z_map, dict) else None
    # md["d"] is None when the site declares neither displacement nor
    # canopy height; the run has already warned. Zero is the working
    # assumption from there, which is right for short vegetation and
    # wrong for a forest -- hence the warning rather than silence.
    d = _mag(md.get("d")) or 0.0
    # None, not 0.0: zero is the stable side of the cospectral model's
    # branch, so an unresolvable stability used to be given a definite
    # (and, for an unstable slot, wrong) cospectral shape.
    zL = _mag(tu.get("ZL"))
    U = _mag(tu.get("WS"))

    # TA: the slot-mean sonic temperature [K]. None when there is none:
    # it drives the kinematic viscosity and the diffusivity in the tube
    # transfer function, so 20 degC is a specific wrong tube attenuation
    # rather than a neutral placeholder.
    TA = None
    if st:
        TA = _mag(st.get(f"T_SONIC@{sa_id}") or st.get("T_SONIC"))

    return {"z": z, "d": d, "zL": zL, "U": U, "TA": TA,
            "PA": _resolve_pressure(md, st, sa_id, cfg)}


def _resolve_pressure(md: dict, st: dict, sa_id: str | None = None,
                      cfg=None) -> float | None:
    """Ambient pressure [Pa] for the slot, or None if it cannot be resolved.

    In order: the measured slot mean thermodynamics takes from the EC
    statistics (``thermodynamics.ec_pressures``: the sonic's own
    ``PA@<handle>``, then any instrument's), where it is plausible by the
    judgement thermodynamics makes (``plausibility.pressure_plausible`` at
    ``pressure_check_elevation``); then the barometric estimate from the
    declared site elevation where it is plausible
    (``constants.plausible_elevation``: a sentinel or NaN is missing); then
    nothing. Callers that need it must refuse
    rather than assume a standard atmosphere; callers that do not (the
    Massman-table diffusivity) never ask.

    The statistics name a pressure ``PA@<handle>``. A bare ``PA``, ``P`` or
    ``PRESS`` was looked up here, so the measured pressure was never found
    and every slot took the elevation's (fluxit-220). ``P`` is precipitation
    in biomet, never a pressure.
    """
    from fluxit.constants import plausible_elevation
    from fluxit.plausibility import (
        pressure_check_elevation,
        pressure_plausible,
        site_elevation,
    )
    from fluxit.steps.flux.thermodynamics import _mag as _mag_in
    from fluxit.steps.flux.thermodynamics import ec_pressures

    elevation = site_elevation(md)
    check_elevation = pressure_check_elevation(elevation, cfg)
    for value in ec_pressures(st, sa_id or None):
        pa = _mag_in(value, "Pa")
        if pa is not None and pressure_plausible(pa, check_elevation, cfg):
            return float(pa)
    # A missing elevation is missing: the sentinels (-9999, -6999), NaN and
    # an elevation no site has are screened as elevation_pressure screens
    # them, or a -9999 m elevation became about 295 kPa (fluxit-222).
    elev = plausible_elevation(_mag(elevation))
    if elev is None:
        return None
    # ISA barometric formula to the troposphere, as thermodynamics uses for
    # its own pressure fallback: p = p0 (1 - 2.25577e-5 h)^5.25588.
    return 101325.0 * (1.0 - 2.25577e-5 * float(elev)) ** 5.25588


def _resolve_separations(ga_specs: dict) -> tuple[float, float]:
    """Resolve horizontal and vertical sensor separation [m].

    Metadata stores offsets in cm (matching EP's convention); convert to m.
    """
    east = float(ga_specs.get("offset_east", 0) or 0) / 100.0
    north = float(ga_specs.get("offset_north", 0) or 0) / 100.0
    vert = float(ga_specs.get("offset_vertical", 0) or 0) / 100.0
    h_sep = math.sqrt(east**2 + north**2)
    return h_sep, abs(vert)


def _resolve_signed_separations(ga_specs: dict) -> tuple[float, float, float]:
    """Resolve signed (north, east, vertical) GA-relative-to-SA offsets [m].

    Metadata stores offsets in cm; we convert to m and preserve sign so the
    Horst-Lenschow (2009) correction can project onto the wind direction.
    """
    nsep = float(ga_specs.get("offset_north", 0) or 0) / 100.0
    esep = float(ga_specs.get("offset_east", 0) or 0) / 100.0
    vsep = float(ga_specs.get("offset_vertical", 0) or 0) / 100.0
    return nsep, esep, vsep


def _resolve_tube_params(ga_specs: dict) -> tuple[float, float, float]:
    """Resolve tube geometry: (length_m, diam_m, flow_m3s)."""
    tube_length_cm = float(ga_specs.get("tube_length", 0) or 0)
    tube_diam_mm = float(ga_specs.get("tube_inner_diam", 0) or 0)
    flow_lpm = float(ga_specs.get("flow_rate", 0) or 0)
    return (
        tube_length_cm / 100.0,       # cm -> m
        tube_diam_mm / 1000.0,        # mm -> m
        flow_lpm / 1000.0 / 60.0,     # L/min -> m³/s
    )


def _is_flow_cell(ga_specs: dict) -> bool:
    """Whether the analyser is a closed cell the sample flow drives: a closed
    path that declares ``cell_pressure`` (the registry gives one to the TGAs).
    A closed path without it -- the LI-COR cells, the EC155 -- is averaged as
    a sensor in the wind, as before (DECISIONS 16941-16942)."""
    if str(ga_specs.get("path_type", "")).strip().lower() != "closed":
        return False
    value = ga_specs.get("cell_pressure")
    return value is not None and str(value).strip() != ""


def _warn_cell_term_once(instrument: str, missing: str) -> None:
    """Say, once per analyser and missing figure, that a flow-driven cell
    contributes no averaging term."""
    key = (str(instrument), f"cell:{missing}")
    if key in _MISSING_SPEC_WARNED:
        return
    _MISSING_SPEC_WARNED.add(key)
    logger.warning(
        "instrument %s is a closed cell the sample flow drives (it declares "
        "cell_pressure), but %s is missing, so the cell contributes no "
        "averaging term to its spectral correction (never the term of a sensor "
        "in the wind). Declare it in the metadata.", instrument, missing)


def _analyser_averaging(ga_id: str, ga_specs: dict,
                        PA: float | None) -> tuple[float, float, float | None]:
    """The analyser's path-averaging term: ``(length [m], width [m], speed)``.

    ``speed`` None means the wind speed: an open path, or a closed path with
    no ``cell_pressure``, is a sensor in the wind, crossed at ``U`` over its
    declared path length and width (the terms are as they were).

    A closed cell the flow drives (``_is_flow_cell``; Grey, 26 Nov 2026) is
    averaged along the cell, ``path_length`` long, at the gas speed in it,
    ``cell_flow_speed(Q, d, p_ambient, p_cell)`` with ``Q`` the tube's
    ``flow_rate`` at ambient pressure, ``d`` the cell's ``path_width`` and
    ``p_ambient`` the slot's pressure ``PA`` [Pa]; its width is 0, so there is
    no transverse term of a sensor in the wind. Where ``Q``, ``p_cell``,
    ``p_ambient`` or ``d`` is missing the result is ``(0, 0, None)`` -- no
    averaging term at all, never the wind-driven one -- and the run says so
    once per analyser.
    """
    length = float(ga_specs.get("path_length", 0) or 0) / 1000.0
    width = float(ga_specs.get("path_width", 0) or 0) / 1000.0
    if not _is_flow_cell(ga_specs):
        return length, width, None
    try:
        p_cell = float(ga_specs.get("cell_pressure")) * 1000.0   # kPa -> Pa
    except (TypeError, ValueError):
        p_cell = 0.0
    flow_rate = _resolve_tube_params(ga_specs)[2]
    missing = [name for name, ok in (
        ("flow_rate (the sample flow)", flow_rate > 0),
        ("cell_pressure", p_cell > 0),
        ("the ambient pressure (no plausible measured PA, no site elevation)",
         PA is not None and PA > 0),
        ("path_width (the cell's inner diameter)", width > 0),
    ) if not ok]
    if length <= 0:
        return 0.0, 0.0, None            # the caller already names path_length
    if missing:
        for name in missing:
            _warn_cell_term_once(ga_id, name)
        return 0.0, 0.0, None
    return length, 0.0, cell_flow_speed(flow_rate, width, PA, p_cell)


def _find_gas_covariance_keys(cv: dict, sa_id: str) -> list[tuple[str, str, str]]:
    """Find all gas-related covariance entries involving W.

    cv is a nested dict: cv[row_key][col_key] = value.
    Returns list of (gas_col, ga_id).
    """
    w_key = f"W@{sa_id}" if sa_id else "W"
    results = []

    w_row = cv.get(w_key, {})
    if not isinstance(w_row, dict):
        return results

    for col, val in w_row.items():
        base = column_base(col)
        species, form = parse_species_form(base)
        if species:
            ga_id = column_role_id(col) or ""
            results.append((col, ga_id))

    return results


# ──────────────────────────────────────────────────────────────────────
# Frequency grid and numerical integration for BPCF
# ──────────────────────────────────────────────────────────────────────
#
# The BPCF integral  ∫Co(f)df / ∫TF(f)·Co(f)df  is evaluated
# numerically on a log-spaced frequency grid.  Both the grid density
# (number of points), the frequency range, and the integration bounds
# affect the result:
#
#   Grid range (f_min, f_max)
#   -------------------------
#   The Kaimal cospectrum peaks near 0.05–0.5 Hz (depending on z/L)
#   and decays as ~f^(-7/3) at high frequencies.  Transfer functions
#   (path averaging, tube attenuation, …) further reduce energy above
#   ~1 Hz.  Extending f_max beyond the grid captures additional
#   attenuation in the TF tail, increasing the BPCF.
#
#   Testing on DE-Geb (HS-50 + LI-7200, 20 Hz, closed-path):
#     f_max = 10 Hz  (EP default)   → scalar SCF ≈ 1.079
#     f_max = 100 Hz (wider range)  → scalar SCF ≈ 1.087  (+0.8 %)
#
#   The +0.8 % is real high-frequency attenuation that EP ignores by
#   truncating at 10 Hz.  Whether it matters depends on the instrument:
#   fast open-path systems (LI-7500, short path, no tube) will see
#   almost no difference; slow closed-path systems with long tubes
#   may see a larger effect.
#
#   Grid density (nfreq)
#   --------------------
#   At 500 points, the left-Riemann sum is well-converged for the
#   smooth Kaimal × TF integrand.  Doubling to 1000 changes the BPCF
#   by < 0.01 %.  The density has negligible practical impact.
#
#   Defaults match EddyPro (nfreq=500, f_min=1/7200, f_max=10 Hz) so
#   that users can reproduce EP results exactly.  The parameters are
#   exposed via config keys for users who want higher fidelity:
#
#     flux_computation.correct_spectral_attenuations.moncrieff97.grid_nfreq = 500
#     flux_computation.correct_spectral_attenuations.moncrieff97.grid_fmin  = 1.389e-4
#     flux_computation.correct_spectral_attenuations.moncrieff97.grid_fmax  = 10
#

# EP defaults
_GRID_NFREQ_DEFAULT = 500
_GRID_FMIN_DEFAULT = 1.0 / 7200.0   # ≈ 1.389e-4 Hz
_GRID_FMAX_DEFAULT = 10.0            # Hz


def _build_freq_grid(nfreq: int = _GRID_NFREQ_DEFAULT,
                     f_min: float = _GRID_FMIN_DEFAULT,
                     f_max: float = _GRID_FMAX_DEFAULT) -> np.ndarray:
    """Build a log-spaced frequency grid for BPCF integration.

    The default parameters replicate EddyPro's grid exactly
    (``bpcf_moncrieff_97.f90:72-78``).

    Parameters
    ----------
    nfreq : int
        Number of grid points (EP default: 500).
    f_min : float
        Lowest frequency [Hz] (EP default: 1/7200 ≈ 1.389e-4).
    f_max : float
        Highest frequency [Hz] (EP default: 10).
    """
    log_fmin = math.log(f_min)
    log_step = (math.log(f_max) - log_fmin) / nfreq
    f = np.empty(nfreq)
    f[0] = f_min
    # Replicate EP's Fortran loop: nf(i) = exp(log(nf(1)) + step * i)
    # for i = 2..nfreq (1-based), so Python i = 1..nfreq-1 → step * (i+1).
    idx = np.arange(2, nfreq + 1, dtype=np.float64)
    f[1:] = np.exp(log_fmin + log_step * idx)
    return f


def _integrate_bpcf(f: np.ndarray, Co_vp: np.ndarray,
                    TF: np.ndarray) -> float:
    """Integrate BPCF using left-Riemann sums in linear df.

    Matches ``SpectralCorrectionFactors`` in ``bpcf_aux_subs.f90:148-158``.

    The integration window ``[nf_min, nf_max]`` is set to
    ``[1/5000, 100]`` Hz (EP's hard-coded bounds); on the default
    500-pt grid (max 10 Hz) the upper bound is never reached, so
    effectively the entire grid is integrated (minus the first point
    which falls below 1/5000).

    Parameters
    ----------
    f : array
        Natural-frequency grid [Hz].
    Co_vp : array
        Variance-preserving cospectrum ``f·Co(f)/cov`` at each freq.
    TF : array
        Combined system transfer function at each freq.
    """
    nf_min = 1.0 / 5000.0   # EP nf_min
    nf_max = 100.0           # EP nf_max

    # Co in spectral-density form: Co(f)/cov = (f·Co/cov) / f
    Co = Co_vp / f

    IntCO = 0.0
    IntTFCO = 0.0
    for k in range(len(f) - 1):
        if f[k] > nf_min and f[k + 1] < nf_max:
            df = f[k + 1] - f[k]
            IntCO += Co[k] * df
            IntTFCO += TF[k] * Co[k] * df

    if IntTFCO <= 0 or IntCO <= 0:
        return 1.0
    return IntCO / IntTFCO


def _resolve_freq_grid(cfg) -> np.ndarray:
    """EP-matching Moncrieff97 frequency grid (defaults: 500 pts, 1/7200..10
    Hz), honouring the optional ``moncrieff97.grid_*`` overrides. Shared by the
    gas-method path and the anemometric (H/TAU) path so both integrate on the
    same grid."""
    p = "flux_computation.correct_spectral_attenuations.moncrieff97."
    nfreq = int(cfg.get(p + "grid_nfreq") or _GRID_NFREQ_DEFAULT)
    fmin = float(cfg.get(p + "grid_fmin") or _GRID_FMIN_DEFAULT)
    fmax = float(cfg.get(p + "grid_fmax") or _GRID_FMAX_DEFAULT)
    return _build_freq_grid(nfreq, fmin, fmax)


def _analytic_anemometric_bpcf(f, z, d, U, zL, sa_tau, sa_path,
                               flux_type: str) -> float:
    """Fully-analytic Moncrieff97 low-pass BPCF for an anemometric flux.

    ``flux_type='scalar'`` gives H (w'Ts'); ``'momentum'`` gives TAU (w'u').
    EddyPro computes H and TAU in ``bpcf_anemometric_fluxes.f90``, *before*
    the hf_meth block; of its gas methods only massman_00 overwrites them
    (``BPCF_Massman00`` loops from w_u; ``BPCF_Fratini12`` calls
    ``SpectralCorrectionFactors`` only for co2/h2o/ch4/gas4, never ts/u).
    This is the anemometric key's ``moncrieff97`` (D30).

    Both variables are sonic-measured, so w and its partner each carry the
    sonic transfer function and the cross-cospectrum is attenuated by
    ``sonic_TF²`` — not a single TF. Integration matches EddyPro's linear-df
    Riemann sum (``_integrate_bpcf``).
    """
    Co = cospectrum_kaimal(f, z, d, U, zL, flux_type=flux_type)
    sonic_TF = tf_dynamic_response(f, sa_tau) * tf_path_averaging_sonic(f, sa_path, U)
    return _integrate_bpcf(f, Co, sonic_TF ** 2)


# ──────────────────────────────────────────────────────────────────────
# Moncrieff et al. 1997
# ──────────────────────────────────────────────────────────────────────

def _moncrieff97_factor(
    f: np.ndarray,
    z: float, d: float, U: float, zL: float,
    sa_tau: float, sa_path: float,
    ga_tau: float, ga_path: float, ga_width: float,
    h_sep: float, v_sep: float,
    tube_length: float, tube_diam: float, flow_rate: float,
    T: float, P: float, species: str,
    diffusivity_mode: str = "massman98",
    ga_speed: float | None = None,
) -> float:
    """Compute Moncrieff97 correction factor for one flux.

    BPCF = ∫Co(f)df / ∫TF(f)·Co(f)df

    ``ga_speed`` is the speed the analyser's path is averaged at: None for a
    sensor in the wind (``U``), the gas speed in the cell for a closed cell
    the flow drives (``_analyser_averaging``).
    """
    # Theoretical cospectrum (variance-preserving form: f·Co/cov)
    Co_vp = cospectrum_kaimal(f, z, d, U, zL, flux_type="scalar")

    # Combined transfer function
    TF = np.ones_like(f)

    # SA dynamic response
    TF *= tf_dynamic_response(f, sa_tau)

    # SA path averaging (sonic line-averaging, Moore 1986)
    TF *= tf_path_averaging_sonic(f, sa_path, U)

    # GA dynamic response
    TF *= tf_dynamic_response(f, ga_tau)

    # GA path averaging (IRGA line-averaging, Moore 1986 — matches EP wirga),
    # x = π f L / U in the wind, π f L / U_cell along a flow-driven cell
    TF *= tf_path_averaging_irga(f, ga_path, U if ga_speed is None else ga_speed)

    # Sensor separation — independent vertical and horizontal TFs
    # (matches EP: product of sver and shor, NOT combined-distance)
    TF *= tf_sensor_separation(f, h_sep, U)
    TF *= tf_sensor_separation(f, v_sep, U)

    # Tube attenuation (closed-path)
    if tube_length > 0:
        TF *= tf_tube_attenuation(f, tube_length, tube_diam, flow_rate,
                                   T, P, species, diffusivity_mode)

    # Integration — EP-style left-Riemann in linear df with bounds.
    # Co_vp is f·Co/cov; divide by f to get Co(f)/cov (spectral density).
    bpcf = _integrate_bpcf(f, Co_vp, TF)

    # Sanity bounds
    return _clamped_bpcf(bpcf, "a gas flux")


# ──────────────────────────────────────────────────────────────────────
# Massman 2000/2001
# ──────────────────────────────────────────────────────────────────────

def _massman00_factor(
    z: float, d: float, U: float, zL: float,
    sa_vpath: float, sa_hpath: float,
    ga_path: float, ga_width: float,
    h_sep: float,
    tube_length: float, tube_diam: float, flow_rate: float,
    T: float, species: str,
    flux_type: str = "scalar",
    ga_bandwidth: float = 0.0,
    detrend_tau: float = 1e10,
    ba_tau: float = 0.0,
    avrg_length_min: float = 30.0,
    what: str = "a gas flux",
    ga_speed: float | None = None,
) -> float:
    """Compute Massman 2000/2001 closed-form correction factor.

    Uses the effective time constant approach (Massman 2000, Table 1 & Eq. 9)
    and the analytical formula (Massman 2000, Table 2 / Eq. 11).

    Parameters
    ----------
    sa_vpath, sa_hpath : float
        Sonic vertical / horizontal path lengths [m].
    ga_path, ga_width : float
        GA path length / width [m].
    h_sep : float
        Horizontal (lateral) sensor separation [m].
    tube_length, tube_diam, flow_rate : float
        Tube geometry [m, m, m³/s].
    T : float
        Air temperature [K].
    species : str
        Gas species (for Λ(Re) LUT).
    flux_type : str
        ``"scalar"`` or ``"momentum"`` — controls sonic τ.
    ga_bandwidth : float
        GA bandwidth time constant [s] (EP: 0.016 for LI-7500).
    detrend_tau : float
        Equivalent HP detrending time constant [s].
        EP: ld → avrg*60/5.3; ba → 1e10; rm/ew → time_constant [s].
    ba_tau : float
        Block-averaging time constant [s].  If 0, computed as
        ``avrg_length_min * 60 / 2.8`` (Massman 2000, Table 1).
    avrg_length_min : float
        Averaging period [min] (default 30).
    what : str
        The flux, as the clamp's warning names it.
    ga_speed : float, optional
        The speed the GA's line term is averaged at: None for the wind
        speed, the gas speed in the cell for a flow-driven cell
        (``_analyser_averaging``, which passes no width for one).
    """
    f_x = peak_frequency(z, d, U, zL)
    if f_x <= 0:
        return 1.0

    tau_e = equivalent_time_constant(
        sa_vpath=sa_vpath,
        sa_hpath=sa_hpath,
        ga_path_length=ga_path,
        ga_path_width=ga_width,
        separation_h=h_sep,
        U=U,
        tube_length=tube_length,
        tube_diam=tube_diam,
        flow_rate=flow_rate,
        T=T,
        species=species,
        flux_type=flux_type,
        ga_bandwidth=ga_bandwidth,
        ga_speed=ga_speed,
    )
    # No low-pass time constant (no path, separation, tube or bandwidth
    # declared) leaves p = 0 and the high-pass terms alone, as EddyPro's
    # t_e = 0 for H and TAU with no sonic path does (bpcf_massman_00.f90:
    # 156-158, 173). Returning 1 here dropped the high-pass, which this
    # factor is the only holder of (``_apply_highpass``; fluxit-163).
    tau_e = max(tau_e, 0.0)

    # ── HP time constants (Massman 2000, Table 1) ──
    # Block averaging — always applied: τ_b = T_b / 2.8
    t_ba = ba_tau if ba_tau > 0 else (avrg_length_min * 60.0 / 2.8)
    # Detrending — depends on method (caller computes from config)
    t_det = detrend_tau

    # ── Massman 2000, Table 2 / Eq. 11 ──
    alpha = 1.0 if zL >= 0 else 0.925
    a = (2.0 * math.pi * f_x * t_det) ** alpha
    b = (2.0 * math.pi * f_x * t_ba) ** alpha
    p = (2.0 * math.pi * f_x * tau_e) ** alpha

    num = a * b
    den = (a + 1.0) * (b + 1.0)
    if num <= 0 or den <= 0:  # a zero time constant: the correction is 0
        return 1.0

    correction = (num / den) * (num / ((a + p) * (b + p))) * (1.0 / (p + 1.0))
    if a + b > 0:
        correction *= (1.0 + (p + 1.0) / (a + b))

    if correction <= 0:
        return 1.0

    bpcf = 1.0 / correction
    return _clamped_bpcf(bpcf, what)


# ──────────────────────────────────────────────────────────────────────
# High-pass correction factor (detrending effect)
# ──────────────────────────────────────────────────────────────────────

_DETREND_METHOD_MAP = {
    # ``none`` and ``block`` are the SAME high-pass. Block averaging is always
    # present — the flux is a covariance over the averaging period, which is a
    # Reynolds decomposition, i.e. a block average — so ``_detrend_block`` is a
    # documented no-op and ``raw.detrend_raw_data = none`` leaves the series
    # exactly as ``block`` does. The two therefore must not resolve to different
    # transfer functions. The Massman00 path already had this right (``ba_tau``
    # is commented "block averaging (always)" and its else-branch sets the
    # detrend time constant to "no effect", i.e. block only); this map is what
    # made the Moncrieff97 path disagree, silently dropping the block-average
    # high-pass for an explicit ``none``. Note the absent-key default a few
    # lines below is likewise ``"block"``, not ``"none"``.
    "none": "block",
    "off": "block",
    "skip": "block",
    "block": "block",
    "ba": "block",
    "linear": "linear",
    "ld": "linear",
    "running_mean": "running_mean",
    "rm": "running_mean",
    "running_median": "running_mean",   # approximate as running_mean
    "ew": "running_mean",               # exponential weighted
    # Deliberately absent: "als" (no closed-form HP transfer function — see
    # docs/DESIGN.md) and "custom" (unknown). Both fall through to "no
    # analytical TF", which is the correct, conservative answer for them.
}


def _flag_on(value) -> bool:
    """A config flag as fluxit's INI reader leaves it: a string, so ``"false"``
    is off (``bool("false")`` is True). The reader is ``config.flag_on``."""
    return flag_on(value)


def _running_time_constant(cfg) -> float:
    """The running mean or median's time constant, in seconds, resolved as
    the detrending step resolves it (``detrend_raw_data.py``): the
    ``running.`` alias, then ``time_constant``, then 200 s. Its high-pass
    transfer function must describe the filter the data went through."""
    raw = (cfg.get("raw.detrend_raw_data.running.time_constant")
           or cfg.get("raw.detrend_raw_data.time_constant"))
    try:
        return float(raw) if raw is not None else DEFAULT_RUNNING_TIME_CONSTANT_S
    except (TypeError, ValueError):
        return DEFAULT_RUNNING_TIME_CONSTANT_S


def _compute_highpass_correction(cfg, md, f, z, d, U, zL, scf, w_key) -> float | None:
    """Compute a single HPCF from the detrending method.

    Returns None if the method has no analytical TF or is not configured.
    The HPCF is the same for all covariances (it depends on the detrending
    applied to the raw data, not on the variable pair).
    """
    detrend_method = str(cfg.get("raw.detrend_raw_data") or DETREND_DEFAULT).strip().lower()
    canonical = _DETREND_METHOD_MAP.get(detrend_method)

    if canonical is None:
        # ALS or unknown — no analytical TF available
        return None

    slot_ctx = md.get("_slot_ctx")
    fs = None
    if slot_ctx is not None:
        fs = slot_ctx.sampling_frequency
    if fs is None:
        fs = float(cfg.get("raw.sample_hz") or 20)

    slot_seconds = float(cfg.get("_slot_seconds") or DEFAULT_SLOT_SECONDS)
    time_constant_raw = cfg.get("raw.detrend_raw_data.time_constant")
    time_constant = float(time_constant_raw) if time_constant_raw else slot_seconds

    # Build the high-pass TF
    if canonical == "block":
        TF_HP = tf_highpass_block_average(f, slot_seconds)
    elif canonical == "linear":
        TF_HP = tf_highpass_linear_detrend(f, slot_seconds, time_constant)
    elif canonical == "running_mean":
        TF_HP = tf_highpass_running_mean(f, fs, _running_time_constant(cfg))
    else:
        return None

    # Integrate against Kaimal cospectrum
    Co = cospectrum_kaimal(f, z, d, U, zL, flux_type="scalar")
    dlnf = np.diff(np.log(f))
    Co_mid = 0.5 * (Co[:-1] + Co[1:])
    TF_mid = 0.5 * (TF_HP[:-1] + TF_HP[1:])

    ideal = np.sum(Co_mid * dlnf)
    attenuated = np.sum(TF_mid * Co_mid * dlnf)

    if attenuated <= 0 or ideal <= 0:
        return None

    hpcf = ideal / attenuated
    # Clamp to reasonable range
    hpcf = _clamped_bpcf(hpcf, "the high-pass (detrending) factor")

    logger.debug("highpass correction: method=%s, HPCF=%.4f", detrend_method, hpcf)
    return hpcf


# ──────────────────────────────────────────────────────────────────────
# w-Ts deconvolution for in_situ (optional, off by default)
# ──────────────────────────────────────────────────────────────────────

def _build_w_ts_deconvolution_tf(f, sa_specs, U, cfg, md):
    """Build the band-pass TF for the w-Ts cross-spectrum, used to
    deconvolve the measured Co_wTs before in_situ BPCF integration.

    Mirrors EP's hBPTF(w_ts) under ``add_sonic_lptf=true`` and
    ``lf_meth=analytic``.  Components:

      LP_w(f)   = sonic dynamic response × vertical path averaging
      LP_ts(f)  = sonic dynamic response × horizontal path averaging
      HP(f)     = block / linear / running-mean from current detrending

    Combined band-pass for the cross-spectrum: ``LP_w · LP_ts · HP²``
    (HP is the same for both channels since both come from the same
    sonic and the same averaging window).  Components for which the
    relevant instrument spec is missing default to 1.

    NOT included (deliberate v1 omissions, can be added later):
      - LI-7550 BA/ZOH analog filters (analyser-specific)
      - Gas-side experimental low-pass (relevant to gas channels only)

    Returns
    -------
    1-D array on the same ``f`` grid, suitable for passing as the
    ``sonic_tf`` argument to ``_fratini12_factor`` (which clips at 0.01
    to avoid division-by-zero blow-up at very low or very high freq).
    """
    sa_tau = float(sa_specs.get("response_time", 0) or 0) / 1000.0   # ms -> s
    sa_path_v = float(sa_specs.get("path_length", 0) or 0) / 1000.0  # mm -> m
    sa_path_h = float(sa_specs.get("hpath_length", 0) or 0) / 1000.0

    LP_w = np.ones_like(f)
    LP_ts = np.ones_like(f)
    if sa_tau > 0:
        tf_dyn = tf_dynamic_response(f, sa_tau)
        LP_w = LP_w * tf_dyn
        LP_ts = LP_ts * tf_dyn
    if sa_path_v > 0 and U > 0:
        LP_w = LP_w * tf_path_averaging_sonic(f, sa_path_v, U)
    if sa_path_h > 0 and U > 0:
        LP_ts = LP_ts * tf_path_averaging_sonic(f, sa_path_h, U)

    # HP component (same for w and ts)
    detrend_method = str(cfg.get("raw.detrend_raw_data") or DETREND_DEFAULT).strip().lower()
    canonical = _DETREND_METHOD_MAP.get(detrend_method)
    slot_seconds = float(cfg.get("_slot_seconds") or DEFAULT_SLOT_SECONDS)

    if canonical == "block":
        HP = tf_highpass_block_average(f, slot_seconds)
    elif canonical == "linear":
        time_constant_raw = cfg.get("raw.detrend_raw_data.time_constant")
        time_constant = float(time_constant_raw) if time_constant_raw else slot_seconds
        HP = tf_highpass_linear_detrend(f, slot_seconds, time_constant)
    elif canonical == "running_mean":
        slot_ctx = md.get("_slot_ctx")
        fs = slot_ctx.sampling_frequency if slot_ctx is not None else None
        if fs is None:
            fs = float(cfg.get("raw.sample_hz") or 20)
        HP = tf_highpass_running_mean(f, fs, _running_time_constant(cfg))
    else:
        HP = np.ones_like(f)

    return LP_w * LP_ts * HP * HP


# ──────────────────────────────────────────────────────────────────────
# Horst & Lenschow (2009) — additional correction for sensor separation
# ──────────────────────────────────────────────────────────────────────
#
# This is an *additional* multiplicative factor (ADDCF) applied on top of
# in_situ BPCF for gas fluxes only.  It accounts for the spectral
# attenuation caused by the physical separation between the sonic and
# the gas analyser inlet.  Two modes match EddyPro:
#
#   "full"               — applies streamwise (x), cross-stream (y), and
#                          vertical (z) corrections.
#   "cross_and_vertical" — applies y and z only (no streamwise).  This is
#                          the lighter form recommended for closed-path
#                          systems where the streamwise effect is small.
#
# Reference: Horst, T.W., & Lenschow, D.H. (2009). Boundary-Layer Met.
# 130 (2): 275-300.  Cross-stream coefficient updated to Eq. 16 (1.2-power
# law) per Aubinet (Nov. 2020) — same as EP's revision.
#
# Code mirrors src_common/bpcf_additional_horst_lenschow_09.f90 in EP.

def _hl09_direction(rx: float, ry: float) -> float:
    """Bearing FROM the gas inlet TO the sonic, in meteorological degrees
    (0=N, 90=E, 180=S, 270=W): the reverse of the inlet's bearing from the
    sonic. An inlet 14 cm north and 26 cm east of the sonic (61.7 degrees
    from it) gives 241.7.

    Direct port of EP's ``direction`` subroutine.  Inputs follow EP's
    convention: caller passes ``(nsep, -esep)``. The caller's projection
    (``WD - direc - 180``, then absolute values) uses only the line through
    sonic and inlet, so which end the bearing starts from does not change
    the correction (``tests/test_sonic_orientation_conventions.py``).
    """
    if rx > 0.0:
        direc = 180.0
    elif ry < 0.0:
        direc = 360.0
    else:
        direc = 0.0
    if rx == 0.0:
        if ry > 0.0:
            direc = 90.0
        if ry < 0.0:
            direc = 270.0
    else:
        direc = direc - math.degrees(math.atan(ry / rx))
    return direc


def _hl09_wind_direction(tu: dict, md: dict) -> float | None:
    """The slot's wind direction in the frame of the separations: magnetic.

    ``offset_north`` / ``offset_east`` are entered against local magnetic
    north, like every angle a user gives (DESIGN.md D16), so the separation
    is projected on ``WD_MAG``, not on the reported ``WD``, which adds
    ``[Site] magnetic_offset``. A ``res.tu`` without ``WD_MAG`` (a custom
    raw step that wrote only ``WD``) gives ``WD`` less the declination.
    """
    wd_mag = _mag(tu.get("WD_MAG"))
    if wd_mag is not None:
        return wd_mag
    wd = _mag(tu.get("WD"))
    if wd is None:
        return None
    from fluxit.steps.raw.compute_wind_direction import site_magnetic_offset, wrap360
    return wrap360(wd - site_magnetic_offset(md))


def _hl09_addcf(
    mode: str,
    z: float,
    d: float,
    zL: float,
    WD: float,
    nsep: float,
    esep: float,
    vsep: float,
) -> float | None:
    """Compute the Horst & Lenschow (2009) additional correction factor.

    Parameters
    ----------
    mode : "full" | "cross_and_vertical"
    z : sonic measurement height [m AGL]
    d : displacement height [m]
    zL : stability parameter z'/L (dimensionless)
    WD : wind direction [deg, meteorological — where wind comes FROM]
    nsep, esep, vsep : signed gas-inlet offsets relative to sonic [m]
                       (north positive, east positive, up positive)

    Returns the multiplicative ADDCF (>= 1 in normal cases), or ``None`` if
    the correction cannot be computed (typically because the gas inlet is
    below the sonic and L cannot be derived from zL).
    """
    z_minus_d = z - d
    if z_minus_d <= 0:
        return None

    # ── Step 1: peak normalised wavenumbers per direction ──
    # Streamwise (Eq. 15)
    if zL <= -0.1:
        n_mx = 0.07
    else:
        n_mx = 2.31 - 2.24 / (1.015 + 0.15 * zL) ** 2

    # Cross-stream (Eq. 18)
    if zL <= -0.05:
        n_my = 0.15
    else:
        n_my = 2.43 - 2.28 / (1.01 + 0.20 * zL) ** 2

    # Vertical (Eqs. 29 / 30) — depends on whether GA inlet is at/above (vsep>=0)
    # or below (vsep<0) the sonic.  When below, EP uses an effective stability
    # at the inlet height, computed via L = z' / zL.
    z_eff = z_minus_d
    n_mz: float | None
    if vsep >= 0:
        if zL <= 0.03:
            n_mz = 0.10
        else:
            n_mz = 0.43 - 0.33 / (0.964 + 1.2 * zL) ** 2
    else:
        # Need L to compute effective zL at gas inlet height.
        if zL == 0 or not np.isfinite(zL):
            n_mz = None
        else:
            L = z_minus_d / zL
            zL_eff = (z + vsep - d) / L
            if zL_eff <= -0.03:
                n_mz = 0.013
            else:
                n_mz = 0.30 - 0.287 / (1.051 + 1.7 * zL_eff) ** 2
            z_eff = z + vsep - d
            if z_eff <= 0:
                n_mz = None

    # ── Step 2: peak wavenumbers (m^-1) ──
    twopi = 2 * math.pi
    k_mx = twopi * n_mx / 1.1 / z_minus_d
    k_my = twopi * n_my / z_minus_d
    k_mz = (twopi * n_mz / z_eff) if (n_mz is not None and z_eff > 0) else None

    # ── Step 3: project separation vector onto wind ──
    if not np.isfinite(WD):
        return None
    direc = _hl09_direction(nsep, -esep)
    r = math.sqrt(nsep * nsep + esep * esep)
    alpha = math.radians(WD - direc - 180.0)
    r_x = abs(r * math.cos(alpha))
    r_y = abs(r * math.sin(alpha))
    r_z = abs(vsep)

    # ── Step 4: combine per mode (mirrors EP) ──
    if mode == "full":
        Ax = math.exp(-k_mx * r_x)
        # Aubinet Nov-2020 revision: Eq. 16 (1.2-power)
        Ay = math.exp(-((k_my * r_y) ** 1.2)) if r_y > 0 else 1.0
        # Combined horizontal in log-quadrature (≥ 1)
        if Ax > 0 and Ay > 0:
            addcf = math.exp(math.sqrt(math.log(Ax) ** 2 + math.log(Ay) ** 2))
        else:
            addcf = 1.0
        if k_mz is not None:
            addcf *= math.exp(k_mz * r_z)
        return addcf

    if mode == "cross_and_vertical":
        if k_mz is None:
            return None
        return math.exp(k_my * r_y) * math.exp(k_mz * r_z)

    return None


# ──────────────────────────────────────────────────────────────────────
# Fratini et al. 2012 — in-situ spectral correction
# ──────────────────────────────────────────────────────────────────────

def _fratini12_factor(
    f_bins: np.ndarray,
    co_wTs: np.ndarray,
    fc: float,
    sonic_tf: np.ndarray | None = None,
    t_lpf: float | None = None,
) -> float:
    """Compute Fratini et al. 2012 direct BPCF for one gas, one interval.

    BPCF = ∫Co_theo·df / ∫(TF·Co_theo)·df

    Steps:
    1. If sonic_tf provided: Co_theo = Co_wTs / sonic_tf
    2. Build TF = 1/(1 + (f/fc)²); with ``t_lpf`` (a cospectral fit's), the
       fitted cospectral TF H·H_p(τ = 1/(2π·fc), t_lpf) instead
       (``tf_iir_with_phase``, Peltola et al. 2021 Method 4): the shape the
       w'gas' cospectra carried under the pipeline's lag.
    3. Integrate in log-space
    4. Return ratio (or NaN if integration fails)

    Parameters
    ----------
    f_bins : frequency bin centers [Hz]
    co_wTs : variance-preserving cospectrum f·Co_wTs for this interval
    fc : cutoff frequency [Hz] for the target gas
    sonic_tf : optional sonic anemometer TF to deconvolve from Co_wTs
    t_lpf : the cospectral fit's residual lag [s], or None (power-spectral fit)

    Returns
    -------
    BPCF (>= 1.0), or NaN if computation fails.
    """
    valid = np.isfinite(co_wTs) & np.isfinite(f_bins) & (f_bins > 0)
    if valid.sum() < 5:
        return np.nan

    f = f_bins[valid]
    co = co_wTs[valid]

    # Reconstruct unattenuated cospectrum if sonic TF available
    if sonic_tf is not None:
        stf = sonic_tf[valid]
        stf = np.maximum(stf, 0.01)  # avoid division by zero
        co = co / stf

    # Gas transfer function
    if t_lpf is not None and math.isfinite(t_lpf):
        H2 = tf_iir_with_phase(f, 1.0 / (2.0 * math.pi * fc), t_lpf)
    else:
        H2 = tf_iir_empirical(f, fc)

    # Log-space integration
    ln_f = np.log(f)
    d_ln_f = np.diff(ln_f)

    co_mid = 0.5 * (co[:-1] + co[1:])
    H2_mid = 0.5 * (H2[:-1] + H2[1:])

    integral_ideal = float(np.sum(co_mid * d_ln_f))
    integral_attenuated = float(np.sum(H2_mid * co_mid * d_ln_f))

    # Both integrals have the same sign (positive for upward flux,
    # negative for downward).  The ratio is always >= 1.
    if abs(integral_attenuated) < 1e-15 or abs(integral_ideal) < 1e-15:
        return np.nan

    bpcf = integral_ideal / integral_attenuated
    return bpcf if bpcf >= 1.0 else np.nan


def _resolve_assessment_path(cfg) -> str | None:
    """Resolve path to spectral_assessment.json."""
    # Explicit override
    explicit = resolve_cfg_path(cfg, "flux_computation.correct_spectral_attenuations.in_situ.assessment_file")
    if explicit is not None:
        return str(explicit)
    # Default: the station's assessment the pipeline names, at its period,
    # <store>/ec/assessment/<seconds>/<name>/spectral_assessment.json.
    store_dir = cfg.get("io.store_dir") or cfg.get("_store_root")
    if store_dir:
        from fluxit.store import assessment_path_of
        p = assessment_path_of(cfg, store_dir, "spectral")
        if p.exists():
            return str(p)
    return None


def _resolve_reduction_dir(cfg) -> str | None:
    """Resolve the reduction directory of the run's averaging period
    (<store>/ec/reduction/<slot seconds>)."""
    store_dir = cfg.get("io.store_dir") or cfg.get("_store_root")
    if store_dir:
        from pathlib import Path
        from fluxit.store import Store, slot_seconds_of
        return str(Store(Path(store_dir)).reduction_dir_for(slot_seconds_of(cfg)))
    return None


def _species_key(species: str) -> str:
    """Normalize species name to lowercase key used in assessment results."""
    return species.lower()


def _level0_gas_molar_flux(cov_gas, form, td):
    """Uncorrected Level-0 gas molar flux [mol/m²/s].

    Mirrors ``fluxes._matter_raw`` with SCF=1: molar density (MD) → cov;
    mixing ratio (MR) → RHO_DRY·cov; mole fraction (MF) → RHO_WET·cov
    (RHO_* are in mol/m³, cov in (mol/mol)·(m/s) or (mol/m³)·(m/s) for MD).
    Returns None when the flux can't be formed (matching EddyPro, where an
    ``error`` Flux0 never trips the low-flux test).
    """
    if cov_gas is None:
        return None
    if form == "MD":
        return cov_gas
    rho = None
    if form == "MR":
        rho = _mag(td.get("RHO_DRY"))
    elif form == "MF":
        rho = _mag(td.get("RHO_WET"))
    if rho is None:
        return None
    return rho * cov_gas


def _fratini12_low_flux(cv, td, w_key, ts_key, gas_col, gas_key, form,
                        sa_config):
    """EddyPro's low-flux Ibrom-fallback test (bpcf_fratini_12.f90:205-223).

    For each gas EddyPro falls back to Ibrom when the *Level-0* (uncorrected,
    pre-WPL) sensible heat OR the gas's own uncorrected flux is below its
    threshold::

        |H| < min_un_H  OR  |gas flux| < min_un_<gas>

    H2O's own term is latent heat LE (W/m²); every other gas uses its molar
    flux (mol/m²/s). Fluxes that can't be formed (missing inputs) do not trip
    the test, matching EddyPro's ``error`` sentinel.

    Returns the trigger reason — ``"low_H"`` (first term) or ``"low_flux"``
    (gas term) — or ``None`` when neither trips (use the direct method).
    """
    w_row = cv.get(w_key, {})
    if not isinstance(w_row, dict):
        w_row = {}

    # First term (all gases): |H0| = |RHO_CP · cov(w,Ts)| in W/m².
    rho_cp = _mag(td.get("RHO_CP"))
    cov_wTs = _mag(w_row.get(ts_key))
    if rho_cp is not None and cov_wTs is not None:
        if abs(rho_cp * cov_wTs) < sa_config.min_un_H:
            return "low_H"

    # Second term (gas-specific).
    f_gas0 = _level0_gas_molar_flux(_mag(w_row.get(gas_col)), form, td)
    if f_gas0 is None:
        return None
    if gas_key == "h2o":
        lam = _mag(td.get("LAMBDA"))
        if lam is None:
            return None
        le0 = f_gas0 * MW["H2O"] * lam          # W/m²
        return "low_flux" if abs(le0) < sa_config.min_un_LE else None
    thresh = sa_config.min_un_gas_flux.get(gas_key,
                                           sa_config.min_un_gas_flux_default)
    return "low_flux" if abs(f_gas0) < thresh else None   # mol/m²/s


def _decline_scf(scf, scf_path, scf_reason, w_key, gas_col, reason: str):
    """Record that no correction could be computed, rather than nothing.

    The factor is NaN, the path ``uncorrected`` and the reason says why. The
    flux step then publishes the flux uncorrected -- factor 1, as Grey ruled
    on 17 Nov (fluxit-147) -- warns once per flux and reason, and the output
    carries the path and reason per half-hour (``<FLUX>_SCF_PATH``,
    ``<FLUX>_SCF_PATH_REASON``) with ``<FLUX>_SCF`` left empty.
    """
    scf.setdefault(w_key, {})[gas_col] = float("nan")
    scf_path.setdefault(w_key, {})[gas_col] = SCF_PATH_UNCORRECTED
    scf_reason.setdefault(w_key, {})[gas_col] = reason


#: ``<FLUX>_SCF_PATH_REASON`` of an analytic factor: the method's model,
#: computed from the half-hour's wind, stability and the sensors' specs, with
#: no choice between paths to explain.
SCF_REASON_ANALYTIC = "analytic"


def _keep_analytic(slot, var: str, method: str, bpcf: float) -> None:
    """An analytic factor, with its path -- the method that computed it,
    ``moncrieff97`` or ``massman00`` -- and the reason ``analytic``, as an
    in-situ factor has its own (fluxit-241). A factor that turns out not
    finite is relabelled ``uncorrected`` by the flux step."""
    slot.scf.setdefault(slot.w_key, {})[var] = bpcf
    slot.scf_path.setdefault(slot.w_key, {})[var] = method_name(method)
    slot.scf_reason.setdefault(slot.w_key, {})[var] = SCF_REASON_ANALYTIC


#: The analytic method a gas falls back to when its in-situ fit finds no
#: roll-off and its species says ``no_rolloff = analytic`` (fluxit-254): the
#: transfer functions of the analyser's path, separation, response time and
#: tube, multiplied (Moncrieff et al. 1997). The high-pass factor is applied
#: to it as to every in-situ factor (``_apply_highpass``).
NO_ROLLOFF_METHOD = "moncrieff97"

_warned_no_rolloff: set = set()


def _no_rolloff_missing(ga_specs: dict) -> list[str]:
    """The analyser figures the no-roll-off analytic factor needs and the
    metadata and registry leave out: the path length and the response time,
    and on a closed path the tube's length, inner diameter and flow rate.
    A missing one would drop its transfer function and give a factor that
    looks computed and is too small."""
    missing = [k for k in ("path_length", "response_time")
               if not float(ga_specs.get(k, 0) or 0) > 0]
    if str(ga_specs.get("path_type", "")).lower() == "closed":
        names = ("tube_length", "tube_inner_diam", "flow_rate")
        missing += [n for n, v in zip(names, _resolve_tube_params(ga_specs)) if not v > 0]
    return missing


def _no_rolloff_analytic(slot: _Slot, gas_col: str, ga_id: str, fit_reason: str) -> bool:
    """The analytic factor for a gas whose in-situ fit found no roll-off,
    kept with the path ``moncrieff97`` and the fit's own reason
    (``no_rolloff``, ``unrepresentable``, ``unresolved``). False, with
    nothing kept, when it cannot be computed -- no air temperature, an
    analyser figure missing, a species constant undeclared -- and the caller
    keeps 1.0 with the fit's reason and its in-situ path."""
    if slot.TA is None or not ga_id:
        return False
    try:
        ga_specs = resolve_ga_specs(slot.md, ga_id)
    except ValueError:
        ga_specs = {}
    missing = _no_rolloff_missing(ga_specs)
    if missing:
        if (ga_id, tuple(missing)) not in _warned_no_rolloff:
            _warned_no_rolloff.add((ga_id, tuple(missing)))
            logger.warning(
                "in_situ: the fit found no roll-off for %s and its analytic factor needs "
                "instrument '%s''s %s, which the metadata and the registry leave out: its "
                "factor stays 1.0.", gas_col, ga_id, ", ".join(missing))
        return False
    _analytic_gas_factor(slot, _analytic_context(slot), NO_ROLLOFF_METHOD, gas_col, ga_id)
    if slot.scf_path.get(slot.w_key, {}).get(gas_col) != method_name(NO_ROLLOFF_METHOD):
        return False    # declined (undeclared species): 1.0 with the fit's reason
    slot.scf_reason[slot.w_key][gas_col] = fit_reason
    return True


@dataclass
class _InSituContext:
    """What in_situ resolves once per half-hour, before any of its gases."""
    sa_result: Any
    sa_config: Any
    co_wTs_data: tuple | None
    sonic_tf: np.ndarray | None
    hl09_mode: str
    WD: float | None


def _in_situ_context(slot: _Slot, sa_result, co_wTs_data) -> _InSituContext:
    """The half-hour's in_situ setup, shared by every gas it corrects.

    Parameters
    ----------
    co_wTs_data : (f_bins, co_wTs) tuple or None
        Pre-extracted slot cospectrum.  Resolution is the caller's
        responsibility (parent-process pre-load vs in-worker reload).
    """
    cfg, md = slot.cfg, slot.md
    # Horst-Lenschow09 additional correction (off by default, mirrors EP).
    hl09_mode = str(
        cfg.get("flux_computation.correct_spectral_attenuations.in_situ.horst_lenschow09")
        or DEFAULT_HORST_LENSCHOW09
    ).strip().lower()
    if hl09_mode not in {"none", "full", "cross_and_vertical"}:
        logger.warning("in_situ: unknown horst_lenschow09='%s' (use none|full|"
                       "cross_and_vertical); ignoring.", hl09_mode)
        hl09_mode = DEFAULT_HORST_LENSCHOW09
    WD = _hl09_wind_direction(slot.tu, md) if hl09_mode != "none" else None

    # Optional w-Ts cospectrum deconvolution before in_situ integration
    # (mirrors EP's add_sonic_lptf + lf_meth=analytic path).  Off by default.
    deconvolve_w_ts = flag_on(cfg.get(
        "flux_computation.correct_spectral_attenuations.in_situ.deconvolve_w_ts"),
        DEFAULT_DECONVOLVE_W_TS)
    sonic_tf = None
    if deconvolve_w_ts and co_wTs_data is not None:
        f_bins_for_tf, _ = co_wTs_data
        sonic_tf = _build_w_ts_deconvolution_tf(f_bins_for_tf, slot.sa_specs,
                                                 slot.U, cfg, md)
        logger.debug("in_situ: w-Ts deconvolution TF built (n=%d, "
                     "min=%.4f, max=%.4f)", len(sonic_tf),
                     float(np.nanmin(sonic_tf)), float(np.nanmax(sonic_tf)))

    # No assessment at all: no gas has a cut-off, so each is declined and
    # published uncorrected; H and TAU need no assessment and are corrected
    # as usual.
    sa_config = sa_result.config if sa_result is not None else None
    return _InSituContext(sa_result=sa_result, sa_config=sa_config,
                             co_wTs_data=co_wTs_data, sonic_tf=sonic_tf,
                             hl09_mode=hl09_mode, WD=WD)


def _in_situ_gas_factor(slot: _Slot, ctx: _InSituContext,
                          gas_col: str, ga_id: str) -> None:
    """One gas's in_situ BPCF, written to the slot's ``scf`` with its path
    and reason.

    1. Retrieve fc from assessment (H2O: fc(RH) at the slot's classing RH,
       which reads the slot's biomet means ``bm``; others: month class)
    2. Use the slot cospectrum (already extracted by the caller)
    3. Compute direct BPCF via _fratini12_factor()
    4. Check bounds; if OOB or low flux, fall back to Ibrom model
    5. Store in the slot's scf
    """
    cfg, md, st = slot.cfg, slot.md, slot.st
    scf, scf_path, scf_reason, w_key = (slot.scf, slot.scf_path,
                                        slot.scf_reason, slot.w_key)
    z, d, zL, U = slot.z, slot.d, slot.zL, slot.U
    sa_result, sa_config = ctx.sa_result, ctx.sa_config
    sa_id = slot.sa_id

    if sa_result is None:
        _decline_scf(scf, scf_path, scf_reason, w_key, gas_col,
                     "no_assessment")
        return
    base = column_base(gas_col)
    species, form = parse_species_form(base)
    if not species:
        logger.warning("in_situ: column '%s' has no resolvable species; "
                       "no correction is computed for it.", gas_col)
        _decline_scf(scf, scf_path, scf_reason, w_key, gas_col,
                     "no_species")
        return

    gas_key = _species_key(species)
    # A sorbing gas on a closed path was fitted in RH classes with an fc(RH)
    # model; every other gas, open-path water vapour included, in one class
    # (``spectral_assessment.rh_classed``, as the assessment decided it).
    from fluxit.instruments import gas_path_type
    from fluxit.steps.flux.spectral_assessment import rh_classed
    classed = rh_classed(species, gas_path_type(md, ga_id) if ga_id else "")

    # 1. Retrieve fc (and its fitted params, when available, for the
    #    unresolved / roll-off flags).
    fc, fc_tp = _get_fratini_fc(gas_key, md, st, sa_result, cfg=cfg, bm=slot.bm,
                                sa_id=sa_id, rh_classes=classed)
    if fc is None or fc <= 0:
        # No cut-off for this gas: either the assessment holds no model
        # for it, or (since 2026-09-12) the slot has no humidity and its
        # fc(RH) cannot be evaluated. Leaving no entry meant the flux
        # step's `scf.get(..., 1.0)` published it uncorrected in the
        # corrected column.
        logger.debug("in_situ: no valid fc for %s; declining.", gas_col)
        _decline_scf(scf, scf_path, scf_reason, w_key, gas_col, "no_fc")
        return

    path = "direct"
    reason = "in_bounds"

    # 1b. Unresolved (railed) fit — fc was never constrained. Flagged at
    #     fit time (fc_tp.unresolved); also caught here from the slot's own
    #     Nyquist so an ingested/external assessment with no flag is handled
    #     identically. How the arithmetic responds is MODE-DEPENDENT:
    #
    #   'eddypro' — reproduce EddyPro exactly: a railed fc is an ordinary
    #     cut-off. Its experimental IIR is ≈1, but the reference-cospectrum
    #     deconvolution and the block-average high-pass (neither depends on
    #     fc) still make the direct BPCF come out slightly > 1 — EddyPro's
    #     BPCF%of, not 1.0. So run the FULL band-pass path, no short-circuit.
    #   'optimal' — the fit is meaningless, so set the experimental low-pass
    #     term to 1 explicitly, but keep the high-pass (hpcf, below) and the
    #     geometric ADDCF, which don't depend on the cut-off. (Not the old
    #     blunt bpcf=1.0-discards-everything.)
    #
    #   Either way the 'unresolved' label + roll-off diagnostic are kept in
    #   the OUTPUT so the condition stays visible; only the arithmetic moves.
    fs_slot = resolve_sampling_frequency(md)
    fc_unresolved = bool(fc_tp is not None and fc_tp.unresolved) or (
        bool(fs_slot) and fs_slot > 0 and fc >= fs_slot / 2.0)
    railed_mode = str(getattr(sa_config, 'railed_bandpass', 'optimal')).lower()
    railed_optimal = fc_unresolved and railed_mode != 'eddypro'
    fit_reason = (fc_tp.rolloff_diag if (fc_tp is not None and fc_tp.rolloff_diag)
                  else "unresolved")

    if (railed_optimal and not classed and no_rolloff(species) == "analytic"
            and _no_rolloff_analytic(slot, gas_col, ga_id, fit_reason)):
        # No roll-off to fit: the analytic factor from the analyser's own
        # figures, its path the method and its reason the fit's (fluxit-254).
        return
    if railed_optimal:
        # Experimental low-pass term = 1; high-pass/ADDCF still apply below.
        bpcf = 1.0
        logger.debug("in_situ: %s fc unresolved [optimal] (fc=%.4g); "
                     "experimental low-pass=1, high-pass/ADDCF still applied.",
                     gas_col, fc)
    else:
        # Resolved fc, OR 'eddypro' parity for a railed fc: full band-pass.
        # 2. Direct BPCF from Co_wTs.
        bpcf = np.nan
        if ctx.co_wTs_data is not None:
            f_bins, co_wTs = ctx.co_wTs_data
            t_lpf = _fitted_t_lpf(gas_key, fc_tp, sa_result, md, st, cfg=cfg,
                                  bm=slot.bm, sa_id=sa_id, rh_classes=classed)
            bpcf = _fratini12_factor(f_bins, co_wTs, fc, sonic_tf=ctx.sonic_tf,
                                     t_lpf=t_lpf)
            logger.debug("in_situ: %s direct BPCF=%.4f from Co_wTs (%d "
                         "bins, deconv=%s)", gas_col, bpcf, len(f_bins),
                         "on" if ctx.sonic_tf is not None else "off")
        else:
            logger.debug("in_situ: %s no Co_wTs data (slot=%s)",
                         gas_col, _slot_utc_timestamp(md))

        # 3. Out-of-range BPCF → Ibrom fallback (EddyPro's min/max_bpcf).
        from fluxit.steps.flux.spectral_assessment import _gas_bpcf_bounds
        bounds = _gas_bpcf_bounds(gas_key, classed, sa_config)
        use_ibrom = False
        if not np.isfinite(bpcf) or bpcf < bounds[0] or bpcf > bounds[1]:
            if np.isfinite(bpcf):
                logger.debug("in_situ: BPCF=%.3f for %s out of bounds %s; "
                             "falling back to Ibrom.", bpcf, gas_col, bounds)
            use_ibrom = True
            reason = "bpcf_range"

        # 4. Low Level-0 flux → Ibrom fallback, in EddyPro's Flux0 currency
        #    (|H| in W/m², gas flux in W/m² for H2O / mol/m²/s otherwise).
        if not use_ibrom:
            ts_key = f"T_SONIC@{sa_id}" if sa_id else "T_SONIC"
            low_reason = _fratini12_low_flux(slot.cv, slot.td, w_key, ts_key,
                                             gas_col, gas_key, form, sa_config)
            if low_reason:
                logger.debug("in_situ: %s low Level-0 flux (%s); using "
                             "Ibrom.", gas_col, low_reason)
                use_ibrom = True
                reason = low_reason

        if use_ibrom:
            bpcf = _ibrom_bpcf(fc, U, zL, sa_result)
            path = "ibrom"

    # A railed cut-off is applied as a valid one (see above): the correction
    # factor agrees with EddyPro to 0.1-0.2 % on these slots, so this is not a
    # third treatment. Keep *_SCF_PATH as the in-situ 'direct' (or 'ibrom'
    # fallback) it was actually computed as — do NOT split the diagnostic
    # plots into a spurious third population — and surface WHY only in the
    # reason column (*_SCF_PATH_REASON).
    if fc_unresolved:
        reason = fit_reason

    if np.isfinite(bpcf):
        bpcf = max(1.0, bpcf)

        # Horst-Lenschow09 additional sensor-separation correction.
        # Multiplies into BPCF; same logic as EP's ADDCF for fratini_12.
        # Applied on every path, 'unresolved' included — the geometric term
        # is legitimate even when no band-pass factor could be fitted.
        if ctx.hl09_mode != "none" and ga_id and ctx.WD is not None:
            try:
                ga_specs_for_hl = resolve_ga_specs(md, ga_id)
            except ValueError:
                ga_specs_for_hl = {}
            nsep, esep, vsep = _resolve_signed_separations(ga_specs_for_hl)
            addcf = _hl09_addcf(ctx.hl09_mode, z, d, zL, ctx.WD, nsep, esep, vsep)
            if addcf is not None and np.isfinite(addcf):
                bpcf *= addcf
                logger.debug("in_situ: %s HL09 mode=%s ADDCF=%.4f",
                             gas_col, ctx.hl09_mode, addcf)

        # A back-filled ('eddypro' selection) fc is carried from a neighbour
        # class, not fitted here — flag it so it never reads as measured.
        if fc_tp is not None and getattr(fc_tp, 'carried', False):
            reason = "carried"

        scf.setdefault(w_key, {})[gas_col] = bpcf
        scf_path.setdefault(w_key, {})[gas_col] = path
        scf_reason.setdefault(w_key, {})[gas_col] = reason
        logger.debug("in_situ: %s BPCF=%.4f (fc=%.4f, path=%s, reason=%s)",
                     gas_col, bpcf, fc, path, reason)


#: The H2O forms the classing RH is estimated from, in the order the
#: reduction takes the H2O column (``reduce._find_special_cols``), with the
#: unit each mean is read in.
_CLASSING_H2O_FORMS = (("MR", "mol/mol"), ("MF", "mol/mol"), ("MD", "mol/m^3"))


def _classing_h2o_mean(st: dict) -> tuple[float | None, str | None]:
    """The slot statistics' H2O mean and its form, the first finite one in
    ``_CLASSING_H2O_FORMS``' order. Found by species and form
    (``parse_species_form``), as thermodynamics finds it: the statistics
    name a column by its alias (``H2O_MR@B``, ``H2O_MD@A``), not by its
    long name. A key that is another key's summary statistic
    (``H2O_MR@B_STD``) is not a mean."""
    from fluxit.steps.flux.thermodynamics import _is_summary_of_another
    from fluxit.steps.flux.thermodynamics import _mag as _mag_in

    units = dict(_CLASSING_H2O_FORMS)
    found: dict[str, float] = {}
    for key, val in st.items():
        if _is_summary_of_another(st, key):
            continue
        species, form = parse_species_form(str(key))
        if species != "H2O" or form not in units or form in found:
            continue
        mag = _mag_in(val, units[form])
        if mag is not None and math.isfinite(mag):
            found[form] = float(mag)
    for form, _unit in _CLASSING_H2O_FORMS:
        if form in found:
            return found[form], form
    return None, None


def _resolve_slot_rh(cfg: dict | None, md: dict, bm: dict | None, st: dict,
                     sa_id: str = "") -> tuple[float | None, str]:
    """The slot's RH for a sorbing gas's fc(RH) lookup: its classing RH,
    ``onboard_products.classing_rh`` -- the RH the reduction stored as
    ``rh`` and the spectral assessment classed the slot by.

    Biomet RH where thermodynamics uses it (``bm``, the slot's biomet
    means), else the estimate from the slot statistics: the H2O mean
    (mixing ratio, mole fraction, molar density, in the reduction's order),
    the sonic temperature, thermodynamics' pressure
    (``thermodynamics.slot_pressure``) and thermodynamics' air temperature
    (``thermodynamics.slot_air_temperature``: a probe's where the site has
    one and its day keeps it; task 101) -- the RH thermodynamics computes
    (``RH_USED``) where there is no biomet RH, and the one the reduction
    and the time lag class the slot at.

    Returns ``(rh_pct, source)``, the source one of ``onboard_products``'
    ``CLASSING_RH_*``. ``rh_pct`` is None where the slot has no humidity:
    the caller declines the gas, for the midpoint of the model is not a
    neutral choice but a specific wrong correction that looks computed.
    """
    from fluxit.onboard_products import classing_rh
    from fluxit.steps.flux.thermodynamics import _find_stat_value, ec_pressures
    from fluxit.steps.flux.thermodynamics import _mag as _mag_in

    st = st or {}
    h2o_mean, h2o_form = _classing_h2o_mean(st)
    t_sonic_k = _mag_in(_find_stat_value(st, ["T_SONIC"], sa_id or None, finite=True), "K")
    site = md.get("Site") if isinstance(md, dict) else None
    # The EC pressures thermodynamics tries, in its order (task 097).
    # ... and thermodynamics' air temperature, from the same statistics (task 101).
    return classing_rh(cfg, bm, h2o_mean=h2o_mean, h2o_form=h2o_form,
                       t_sonic_k=t_sonic_k, p_pa=ec_pressures(st, sa_id or None),
                       elevation_m=site.get("elevation") if isinstance(site, dict) else None,
                       ec_ta=st, sonic_id=sa_id or None)


# Module-level cache so we log the SCF-RH source ONCE per process.
_FC_RH_LOG_DONE: set[str] = set()


def _log_fc_rh_source_once(gas_key: str, rh: float | None, source: str) -> None:
    from fluxit.onboard_products import CLASSING_RH_BIOMET, CLASSING_RH_UNAVAILABLE
    key = f"{gas_key}:{source}"
    if key in _FC_RH_LOG_DONE:
        return
    _FC_RH_LOG_DONE.add(key)
    if source == CLASSING_RH_UNAVAILABLE:
        logger.warning(
            "in_situ: gas=%s has no classing RH (no biomet RH in use, and "
            "no H2O mean that is a humidity or no sonic temperature), so its "
            "humidity-dependent cut-off cannot be evaluated and no "
            "correction is applied.", gas_key,
        )
    elif source == CLASSING_RH_BIOMET:
        logger.info(
            "in_situ: gas=%s looks fc(RH) up at the classing RH, here "
            "biomet RH=%.1f%% (used for thermodynamics).", gas_key, rh,
        )
    else:
        logger.info(
            "in_situ: gas=%s looks fc(RH) up at the classing RH, here "
            "RH=%.1f%% from the slot's H2O, sonic temperature and pressure "
            "means, as the reduction classed it.", gas_key, rh,
        )


def _get_fratini_fc(
    gas_key: str,
    md: dict,
    st: dict,
    sa_result,
    *,
    cfg: dict | None = None,
    bm: dict | None = None,
    sa_id: str = "",
    rh_classes: bool | None = None,
):
    """Retrieve the cutoff frequency for a gas from the assessment result.

    Returns ``(fc, tp)`` where ``tp`` is the fitted ``TFParams`` when the fc
    came from a per-class fit (so the caller can read its ``unresolved`` /
    ``rolloff_diag`` flags), or ``None`` for a sorbing fc(RH) model (which has
    no single tp). ``fc`` is ``None`` when no cut-off is available.

    ``rh_classes`` says whether the gas was fitted in RH classes with an
    fc(RH) model (``spectral_assessment.rh_classed``: a sorbing gas on a
    closed path); None takes the species' sorbing flag, a closed path.

    Static mode:
        H2O: fc = exp(A*RH² + B*RH + C) from h2o_fc_model.
        Others: fc from tf_params[(gas, month_class)].

    Rolling mode:
        Find nearest period center.
        Sorbing gases: the gas's own sorbing_fc_periods[gas][period] fc(RH)
        model (H2O: h2o_fc_periods for a file written before that map).
        Others: fc from tf_params[(gas, period_key)].

    A sorbing gas's RH is the slot's classing RH (``_resolve_slot_rh``),
    from ``cfg``, the slot's biomet means ``bm`` and its statistics ``st``
    for the anemometer ``sa_id``.
    """
    if rh_classes is None:
        rh_classes = is_sorbing(gas_key)
    if sa_result.classification_mode == 'rolling':
        return _get_fc_rolling(gas_key, md, st, sa_result, cfg=cfg, bm=bm, sa_id=sa_id,
                               rh_classes=rh_classes)

    # Static mode (Phase A)
    if rh_classes:
        # Sorbing species: use fc(RH) model
        fc_model = None
        if sa_result.sorbing_fc_models:
            fc_model = sa_result.sorbing_fc_models.get(gas_key)
        if fc_model is None and gas_key == 'h2o':
            fc_model = sa_result.h2o_fc_model  # backward compat
        if fc_model is None:
            return None, None
        rh, source = _resolve_slot_rh(cfg, md, bm, st, sa_id)
        _log_fc_rh_source_once(gas_key, rh, source)
        if rh is None:
            return None, None      # no humidity: no fc(RH), no correction
        # FcRhModel honours its own rh_scale (percent vs fraction) and optional
        # high-RH clamp; tuple kept for backward-compatible stored assessments.
        if hasattr(fc_model, "eval"):
            fc = fc_model.eval(rh)
        else:
            A, B, C = fc_model
            fc = math.exp(A * rh**2 + B * rh + C)
        # A half-hour in an RH class whose own fit found no roll-off takes
        # that class's verdict, so its factor stays 1.0 with the class's
        # reason (Grey, 25 Nov, fluxit-254); fitting the cut-off against RH
        # across such classes is a question tabled, and the fc(RH) model is
        # left as it is fitted.
        tp = _rh_class_params(gas_key, sa_result, md, st, cfg=cfg, bm=bm, sa_id=sa_id)
        return fc, (tp if tp is not None and tp.unresolved else None)
    else:
        slot_ts = _slot_utc_timestamp(md)
        if slot_ts is None:
            return None, None
        ts = pd.Timestamp(slot_ts)
        month = ts.month
        cls = sa_result.config.month_class_map.get(month, month)
        tp = sa_result.tf_params.get((gas_key, cls))
        if tp is None:
            for key, val in sa_result.tf_params.items():
                if key[0] == gas_key:
                    return val.fc, val
            return None, None
        return tp.fc, tp


def _fitted_t_lpf(gas_key: str, fc_tp, sa_result, md: dict, st: dict, *,
                  cfg: dict | None = None, bm: dict | None = None,
                  sa_id: str = "", rh_classes: bool | None = None) -> float | None:
    """The cospectral fit's ``t_lpf`` for this slot, which the correction
    integral reads with the cut-off (``_fratini12_factor``); None for a
    power-spectral fit (``tf_model != 'iir_phase'``).

    A gas with a per-class fit reads it from its ``fc_tp``. A sorbing gas's
    cut-off comes from its fc(RH) model, which keeps no ``t_lpf``: in static
    mode it is the fit of the RH class holding the slot's classing RH, or,
    when the fc(RH) endpoint guard pooled that class, of the class it was
    pooled into (``SpectralAssessmentResult.pooled_classes``), whose ensemble
    holds the class's half-hours; in rolling mode there is none (the
    per-period fc(RH) models are fitted without per-class residual lags
    kept), and the plain cut-off applies. ``rh_classes`` as for
    ``_get_fratini_fc``.
    """
    tp = fc_tp
    if rh_classes is None:
        rh_classes = is_sorbing(gas_key)
    if tp is None and rh_classes:
        tp = _rh_class_params(gas_key, sa_result, md, st, cfg=cfg, bm=bm, sa_id=sa_id)
    if (tp is None or getattr(tp, "tf_model", None) != 'iir_phase'
            or tp.t_lpf is None or not math.isfinite(tp.t_lpf)):
        return None
    return float(tp.t_lpf)


def _rh_class_params(gas_key: str, sa_result, md: dict, st: dict, *,
                     cfg: dict | None = None, bm: dict | None = None,
                     sa_id: str = ""):
    """The fitted ``TFParams`` of the static RH class holding the slot's
    classing RH, or of the class the fc(RH) endpoint guard pooled it into
    (``SpectralAssessmentResult.pooled_classes``). None in rolling mode,
    without a classing RH or a timestamp, or for a class with no fit."""
    if sa_result.classification_mode == 'rolling':
        return None
    from fluxit.steps.flux.spectral_assessment import _classify_interval
    rh, _source = _resolve_slot_rh(cfg, md, bm, st, sa_id)
    slot_ts = _slot_utc_timestamp(md)
    if rh is None or slot_ts is None:
        return None
    cls = _classify_interval(pd.Timestamp(slot_ts), rh, True, sa_result.config)
    cls = (getattr(sa_result, 'pooled_classes', None) or {}).get(gas_key, {}).get(cls, cls)
    return sa_result.tf_params.get((gas_key, cls)) if cls is not None else None


def _get_fc_rolling(
    gas_key: str,
    md: dict,
    st: dict,
    sa_result,
    *,
    cfg: dict | None = None,
    bm: dict | None = None,
    sa_id: str = "",
    rh_classes: bool | None = None,
):
    """Retrieve ``(fc, tp)`` from a rolling-window assessment (Phase B).

    ``tp`` is the fitted ``TFParams`` when available, else ``None`` (sorbing
    fc(RH) model or no match). ``rh_classes`` as for ``_get_fratini_fc``."""
    if rh_classes is None:
        rh_classes = is_sorbing(gas_key)
    slot_ts = _slot_utc_timestamp(md)
    if slot_ts is None:
        return None, None

    # Find nearest period
    period_key = _nearest_period(slot_ts, sa_result.period_timestamps)
    if period_key is None:
        return None, None

    if rh_classes:
        # Sorbing species: its own per-period fc(RH) model, never another
        # gas's. H2O falls back to ``h2o_fc_periods`` for a file written
        # before the per-gas map.
        periods = (sa_result.sorbing_fc_periods or {}).get(gas_key)
        if not periods and gas_key == 'h2o':
            periods = sa_result.h2o_fc_periods
        if periods and period_key in periods:
            fc_model = periods[period_key]
            rh, source = _resolve_slot_rh(cfg, md, bm, st, sa_id)
            _log_fc_rh_source_once(gas_key, rh, source)
            if rh is None:
                return None, None  # no humidity: no fc(RH), no correction
            if hasattr(fc_model, "eval"):
                return fc_model.eval(rh), None
            A, B, C = fc_model
            return math.exp(A * rh**2 + B * rh + C), None
        # Fallback: look for a direct fc in tf_params
        tp = sa_result.tf_params.get((gas_key, period_key))
        if tp is not None:
            return tp.fc, tp
        return None, None
    else:
        tp = sa_result.tf_params.get((gas_key, period_key))
        if tp is not None:
            return tp.fc, tp
        # Try nearest available period for this gas
        for key, val in sa_result.tf_params.items():
            if key[0] == gas_key:
                return val.fc, val
        return None, None


def _nearest_period(
    slot_ts: str,
    period_timestamps: list[str] | None,
) -> str | None:
    """Find the nearest period center to a slot timestamp."""
    if not period_timestamps:
        return None
    ts = pd.Timestamp(slot_ts)
    periods = pd.to_datetime(period_timestamps)
    deltas = (periods - ts).to_series().abs()
    idx = deltas.values.argmin()
    return period_timestamps[idx]


def _ibrom_bpcf(fc: float, U: float, zL: float, sa_result) -> float:
    """Compute Ibrom parametric BPCF: c1*U/(c2+fc) + 1."""
    if zL < 0 and sa_result.ibrom_unstable is not None:
        m = sa_result.ibrom_unstable
    elif sa_result.ibrom_stable is not None:
        m = sa_result.ibrom_stable
    elif sa_result.ibrom_unstable is not None:
        m = sa_result.ibrom_unstable
    else:
        return np.nan

    if fc <= 0:
        return np.nan
    return m.c1 * U / (m.c2 + fc) + 1.0


# ──────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────

def cofull_col_name(co_col: str) -> str:
    """Name of the untapered full-length reference cospectrum column that
    parallels a Welch ``Co_<x>_<y>`` column."""
    return "CoFull_" + (co_col[3:] if co_col.startswith("Co_") else co_col)


_cofull_fallback_warned = False


def _warn_cofull_fallback_once(cofull_col: str) -> None:
    global _cofull_fallback_warned
    if not _cofull_fallback_warned:
        _cofull_fallback_warned = True
        logger.warning(
            "in_situ: untapered reference cospectrum '%s' not in the store; "
            "falling back to the Welch/hamming Co_ column. Integrating a "
            "tapered, segment-truncated cospectrum to a covariance ratio is "
            "slightly wrong (~0.5%% high). Re-onboard to add CoFull_*.",
            cofull_col)


def _resolve_slot_cospectrum(cfg, md):
    """Return (f_bins, co_wTs) for this slot, or None.

    Fast path: the orchestrator pre-loaded spectra.parquet and attached
    just this slot's row as ``cfg["_slot_spectra_row"]`` (a dict with
    ``freq_bins`` + the configured Co_w_Ts column).  We just unpack it.

    Fallback: read the full spectra.parquet inside the worker and look up
    by timestamp.  Used when the orchestrator didn't pre-load (e.g. legacy
    callers, or single-process runs where the lookup wasn't built).
    """
    column_map = cfg.get("_in_situ_column_map", {})
    co_wTs_col = column_map.get("Co_w_Ts")
    if not co_wTs_col:
        return None
    # Prefer the untapered, full-length reference cospectrum (CoFull_*) written
    # at onboard; fall back to the Welch/hamming Co_ column (with a one-time
    # warning) for stores built before that column existed.
    cofull_col = cofull_col_name(co_wTs_col)

    # Fast path: pre-extracted row injected by the orchestrator
    row = cfg.get("_slot_spectra_row")
    if row is not None:
        f_bins = row.get("freq_bins")
        co = row.get(cofull_col)
        if co is None:
            co = row.get(co_wTs_col)
            if co is not None:
                _warn_cofull_fallback_once(cofull_col)
        if f_bins is None or co is None:
            return None
        f_arr = np.asarray(f_bins, dtype=float)
        co_arr = np.asarray(co, dtype=float)
        if len(f_arr) == 0 or len(co_arr) == 0:
            return None
        return f_arr, co_arr

    # Fallback: read parquet from disk inside the worker (legacy path)
    from fluxit.steps.flux.spectral_assessment_io import (
        read_diagnostics,
        read_slot_cospectrum,
    )
    spectra_df = cfg.get("_spectra_df_cache")
    if spectra_df is None:
        diag_dir = _resolve_reduction_dir(cfg)
        if diag_dir is None:
            return None
        try:
            _, spectra_df = read_diagnostics(diag_dir)
            cfg["_spectra_df_cache"] = spectra_df
        except FileNotFoundError:
            logger.warning("Diagnostics not found at %s; "
                           "in_situ will use Ibrom fallback only.", diag_dir)
            return None

    slot_ts = _slot_utc_timestamp(md)
    if slot_ts is None:
        return None
    if cofull_col in spectra_df.columns:
        return read_slot_cospectrum(spectra_df, slot_ts, cofull_col)
    _warn_cofull_fallback_once(cofull_col)
    return read_slot_cospectrum(spectra_df, slot_ts, co_wTs_col)


def _in_situ_inputs(cfg, md) -> tuple:
    """What in_situ reads besides the slot's statistics: the spectral
    assessment (loaded once and cached in ``cfg``) and this slot's reference
    cospectrum. ``(sa_result, co_wTs_data)``; the assessment is None when
    there is no file."""
    from fluxit.steps.flux.spectral_assessment_io import read_assessment

    # Cache assessment result
    sa_result = cfg.get("_spectral_assessment_cache")
    if sa_result is None:
        sa_path = _resolve_assessment_path(cfg)
        if sa_path is None:
            # Not an error since fluxit-147 (Grey, 17 Nov): with no factor
            # the gas fluxes are published uncorrected, and the flux step
            # warns once per flux. Said once here too, with the remedy.
            if not _NO_ASSESSMENT_WARNED:
                _NO_ASSESSMENT_WARNED.add(True)
                logger.warning(
                    "in_situ: no spectral assessment file was found, so no "
                    "gas has a spectral correction factor and every gas flux "
                    "is published uncorrected. Run 'fluxit assess spectral' "
                    "or set flux_computation.correct_spectral_attenuations."
                    "in_situ.assessment_file.")
        else:
            sa_result = read_assessment(sa_path)
            cfg["_spectral_assessment_cache"] = sa_result

    return sa_result, _resolve_slot_cospectrum(cfg, md)


# ── Which method corrects which flux ──────────────────────────────────

_METHOD_KEY = "flux_computation.correct_spectral_attenuations"
#: The method values that switch a flux's correction off: every step's off
#: words (``config.STEP_OFF``), which the output schema and ``output_fluxnet``
#: read too (fluxit-162).
_OFF_METHODS = STEP_OFF
_IN_SITU_METHODS = frozenset({"in_situ"})
_MONCRIEFF97_METHODS = frozenset({"moncrieff97", "moncrieff"})
_MASSMAN00_METHODS = frozenset({"massman00", "massman"})
#: The methods H and TAU can take (the anemometric key, D30).
_ANEMOMETRIC_METHODS = _MONCRIEFF97_METHODS | _MASSMAN00_METHODS
#: The gases' method families, in the order their preconditions and setup run.
_FAMILIES = ("analytic", "in_situ")


#: The per-variable keys: ``<prefix><GAS>@<instrument> = <method>``.
_VARIABLE_PREFIX = _METHOD_KEY + ".method."
_VARIABLE_KEY_WARNED: set[str] = set()
#: H's and TAU's own key (DESIGN.md D30).
_ANEMOMETRIC_KEY = _METHOD_KEY + ".anemometric"
#: The sonic's columns whose flux with W the anemometric key corrects: the
#: sonic temperature (H), and U and V (TAU, which the output schema reaches
#: through either).
_ANEMOMETRIC_BASES = frozenset({"T_SONIC", "U", "V"})


#: The run-wide method of a project that names none
#: (``flux_computation.correct_spectral_attenuations`` absent or empty) and
#: processes a reduced record: in situ, on the station's ``default`` spectral
#: assessment when it serves, with H and TAU by Moncrieff et al. 1997 (the
#: anemometric key's own default while the run-wide method is on). The
#: default pipeline's spectral corrections (fluxit-209).
DEFAULT_METHOD = "in_situ"

#: The run-wide method of a project that names none and has no reduced record
#: to assess transfer functions in: off for the gases -- what in situ does for
#: a gas with no transfer function -- while H and TAU keep
#: :data:`DEFAULT_ANEMOMETRIC_METHOD`. Also what a reader returns for a key
#: nobody resolved (outside a run).
NO_RECORD_DEFAULT_METHOD = "none"

#: H's and TAU's method under the default pipeline.
DEFAULT_ANEMOMETRIC_METHOD = "moncrieff97"

#: ``...correct_spectral_attenuations.low_frequency`` unset: no analytic
#: low-frequency correction.
DEFAULT_LOW_FREQUENCY = "none"
#: ``...moncrieff97.diffusivity`` unset: the gas diffusivities of Massman
#: (1998), the pressure-independent table.
DEFAULT_DIFFUSIVITY = "massman98"
#: ``...in_situ.horst_lenschow09`` unset: no Horst and Lenschow (2009)
#: separation correction.
DEFAULT_HORST_LENSCHOW09 = "none"
#: ``...in_situ.deconvolve_w_ts`` unset: the w-Ts cospectrum is not
#: deconvolved before the in-situ integration.
DEFAULT_DECONVOLVE_W_TS = False


def run_wide_method(cfg) -> str:
    """The run-wide method, ``flux_computation.correct_spectral_attenuations``,
    lower-cased and stripped. It is the method of every gas variable that
    names none of its own. A run resolves an absent key first
    (:func:`name_default_spectral`)."""
    return str(cfg.get(_METHOD_KEY) or NO_RECORD_DEFAULT_METHOD).strip().lower()


def name_default_spectral(cfg, no_record: str | None, *, quiet: bool = False) -> str | None:
    """The run-wide spectral method a run takes when the project names none,
    written into the run's settings and said once; None when the project
    names one.

    ``no_record`` is None where the run reads a store holding a reduction
    over its period: :data:`DEFAULT_METHOD`. Otherwise it says why there is
    none: the gases are left uncorrected (:data:`NO_RECORD_DEFAULT_METHOD`).
    Either way H and TAU, unless the project names their method, are
    corrected by :data:`DEFAULT_ANEMOMETRIC_METHOD`, written into the
    settings as the default pipeline names it. Called beside
    ``compensate_timelag.name_default_timelag``, before the store's
    assessments are chosen."""
    named = cfg.get(_METHOD_KEY)
    if named is not None and str(named).strip():
        return None
    # H's and TAU's own method is written too, as the gases' differs from
    # it: the output then says each flux's method (``per_variable_keys_set``).
    if not str(cfg.get(_ANEMOMETRIC_KEY) or "").strip():
        cfg[_ANEMOMETRIC_KEY] = DEFAULT_ANEMOMETRIC_METHOD
    if no_record is None:
        cfg[_METHOD_KEY] = DEFAULT_METHOD
        if not quiet:
            logger.info("No spectral correction is named: the gases are corrected in situ, "
                    "H and TAU after Moncrieff et al. (1997).")
        return DEFAULT_METHOD
    cfg[_METHOD_KEY] = NO_RECORD_DEFAULT_METHOD
    if not quiet:
        logger.info("No spectral correction is named and %s to assess transfer functions "
                    "in: the gases are left uncorrected, H and TAU are corrected after "
                    "Moncrieff et al. (1997).", no_record)
    return NO_RECORD_DEFAULT_METHOD


def anemometric_method(cfg, run_wide: str | None = None) -> str:
    """H's and TAU's method, ``correct_spectral_attenuations.anemometric``,
    lower-cased and stripped: ``moncrieff97`` or ``massman00``, the sonic's
    two analytic chains, or ``none``. H and TAU need no in-situ method; they
    can always be corrected analytically, whatever the gases' methods (Grey,
    17 Nov).

    Unset or empty, it follows the run-wide method's switch: moncrieff97
    when the run-wide method is on, whichever it is (in_situ's H and TAU have
    always been Moncrieff's), and none when it is off. ``run_wide`` stands
    in for the run-wide method when given.
    """
    own = str(cfg.get(_ANEMOMETRIC_KEY) or "").strip().lower()
    if own:
        return own
    run_wide = run_wide_method(cfg) if run_wide is None else run_wide
    return DEFAULT_ANEMOMETRIC_METHOD if method_family(run_wide) is not None else "none"


def _is_anemometric(var: str) -> bool:
    """Whether ``var``'s flux with W is H or TAU: a sonic column the
    anemometric key corrects."""
    return str(column_base(var) or "").upper() in _ANEMOMETRIC_BASES


def _variable_identity(name: str) -> tuple[str, str] | None:
    """``(SPECIES, INSTRUMENT)`` of a per-variable key's name, or None.

    The name is a gas variable as the metadata names it, ``CO2_MIXING_RATIO@B``,
    or its gas alone at the instrument, ``CO2@B``. The form is not part of the
    identity: the raw phase converts a molar density to a mole fraction and a
    mole fraction to a mixing ratio, so the column that reaches the flux may
    carry another form than the one the metadata declares.
    """
    from fluxit.species import load_species_registry

    base, _, role = str(name).strip().partition("@")
    instrument = (role_id_from_role(role.strip()) or "").upper()
    if not base or not instrument:
        return None
    species, _form = parse_species_form(base)
    if species is None:
        species = base.strip().upper()
    return (species, instrument) if species in load_species_registry() else None


def variable_methods(cfg) -> dict[tuple[str, str], str]:
    """The per-variable keys that are set: ``(SPECIES, INSTRUMENT)`` -> method,
    lower-cased and stripped. An empty value is absent.

    A key whose name is no gas variable at an instrument is said once and
    left out. Two keys that name one variable with different methods give it
    both, joined by ``|``, which is no method: the variable is then treated
    as having an unknown one.
    """
    out: dict[tuple[str, str], str] = {}
    for key, value in cfg.items():
        if not str(key).startswith(_VARIABLE_PREFIX):
            continue
        method = str(value if value is not None else "").strip().lower()
        if not method:
            continue
        name = str(key)[len(_VARIABLE_PREFIX):]
        ident = _variable_identity(name)
        if ident is None:
            if name not in _VARIABLE_KEY_WARNED:
                _VARIABLE_KEY_WARNED.add(name)
                logger.warning(
                    "%s%s: '%s' is not a gas variable at an instrument (for "
                    "example CO2@B or CO2_MIXING_RATIO@B, with a species the "
                    "registry declares), so the key is not read.",
                    _VARIABLE_PREFIX, name, name)
            continue
        if ident in out and out[ident] != method:
            method = "|".join(sorted({*out[ident].split("|"), method}))
        out[ident] = method
    return out


def method_for(cfg, var: str) -> str:
    """The spectral correction method of the flux of ``var``: a column whose
    covariance with the anemometer's W is a flux -- a gas VID, the sonic
    temperature (H) or U (TAU).

    A gas variable takes its own key, ``correct_spectral_attenuations.method.
    <GAS>@<instrument>``, when one is set, and the run-wide method otherwise.
    The sonic temperature, U and V take the anemometric key
    (``anemometric_method``). This is the one place the driver learns a
    flux's method.
    """
    species, _form = parse_species_form(column_base(var))
    if species:
        own = variable_methods(cfg).get(
            (species, (column_role_id(var) or "").upper()))
        if own:
            return own
    elif _is_anemometric(var):
        return anemometric_method(cfg)
    return run_wide_method(cfg)


def per_variable_keys_set(cfg) -> bool:
    """Whether any per-variable method key, or the anemometric key, is set:
    the output then says each flux's method in ``<FLUX>_SCF_METHOD``."""
    return bool(variable_methods(cfg)) or bool(
        str(cfg.get(_ANEMOMETRIC_KEY) or "").strip())


def uses_in_situ(cfg) -> bool:
    """Whether in_situ corrects any flux: the run-wide method or a
    variable's own. What the store plan, the assessment and the slot
    cospectrum are gated on."""
    methods = [run_wide_method(cfg), *variable_methods(cfg).values()]
    return any(method_family(m) == "in_situ" for m in methods)


def spectral_correction_on(cfg, var: str) -> bool:
    """Whether the flux of ``var`` is to be spectrally corrected: its method
    is not off. A flux that is, and has no factor, is published uncorrected
    and marked so (fluxit-147)."""
    return method_family(method_for(cfg, var)) is not None


def method_name(method: str) -> str:
    """A method value as ``<FLUX>_SCF_METHOD`` says it: ``none`` when off, the
    method's own name for an alias, any other value as written."""
    family = method_family(method)
    if family is None:
        return "none"
    for names, canonical in ((_IN_SITU_METHODS, "in_situ"),
                             (_MONCRIEFF97_METHODS, "moncrieff97"),
                             (_MASSMAN00_METHODS, "massman00")):
        if method in names:
            return canonical
    return method


def method_family(method: str) -> str | None:
    """The body that computes a method's factors: None (the correction off,
    ``config.STEP_OFF``), ``"in_situ"``, ``"analytic"`` (moncrieff97,
    massman00) or ``"unknown"``.

    An unknown value is handled as fluxit handles every unknown method:
    warned about and its work skipped (D31). Its flux is still to be
    corrected, so it is declined (``unknown_method``) and published
    uncorrected, marked, as any flux whose factor is missing (D28).
    """
    if method in _OFF_METHODS:
        return None
    if method in _IN_SITU_METHODS:
        return "in_situ"
    if method in _MONCRIEFF97_METHODS or method in _MASSMAN00_METHODS:
        return "analytic"
    return "unknown"


def _flux_family(var: str, method: str) -> str | None:
    """``method_family`` for a gas; for H and TAU (``_is_anemometric``) None,
    ``"anemometric"`` (moncrieff97, massman00) or ``"unknown"`` -- in_situ
    included, which corrects no sonic flux."""
    if not _is_anemometric(var):
        return method_family(method)
    if method in _OFF_METHODS:
        return None
    return "anemometric" if method in _ANEMOMETRIC_METHODS else "unknown"


_UNKNOWN_METHOD_WARNED: set[tuple[str, str]] = set()


def _decline_unknown_method(slot: _Slot, var: str, method: str) -> None:
    """A flux whose method is no method: declined, ``unknown_method``, and
    said once per variable and value (per process)."""
    if (var, method) not in _UNKNOWN_METHOD_WARNED:
        _UNKNOWN_METHOD_WARNED.add((var, method))
        species, _form = parse_species_form(column_base(var))
        instrument = (column_role_id(var) or "").upper()
        if _is_anemometric(var):
            key, known = _ANEMOMETRIC_KEY, "moncrieff97, massman00 or none"
        else:
            own = variable_methods(slot.cfg).get((species, instrument))
            key = f"{_VARIABLE_PREFIX}{species}@{instrument}" if own else _METHOD_KEY
            known = "moncrieff97, massman00, in_situ or none"
        logger.warning(
            "spectral correction: %s = '%s' is not a method (it takes %s), so "
            "the flux of %s is published uncorrected, reason unknown_method.",
            key, method, known, var)
    _decline_scf(slot.scf, slot.scf_path, slot.scf_reason, slot.w_key, var,
                 "unknown_method")


def _sonic_fluxes(sa_id: str) -> tuple[tuple[str, str, str], ...]:
    """``(variable, cospectrum kind, clamp warning's name)`` of H and TAU."""
    t_key = f"T_SONIC@{sa_id}" if sa_id else "T_SONIC"
    u_key = f"U@{sa_id}" if sa_id else "U"
    return ((t_key, "scalar", "sensible heat"), (u_key, "momentum", "momentum"))


def flux_variables(res) -> list[str]:
    """The variables whose flux with W the correction corrects, in the order
    their factors are computed: every gas column of W's covariance row, then
    the sonic temperature and U where the row has them."""
    sa_id = getattr(res, "anemometer_id", "")
    cv = res.cv or {}
    w_key = f"W@{sa_id}" if sa_id else "W"
    out = [gas_col for gas_col, _ in _find_gas_covariance_keys(cv, sa_id)]
    w_row = cv.get(w_key, {})
    if isinstance(w_row, dict):
        out += [var for var, _kind, _what in _sonic_fluxes(sa_id) if var in w_row]
    return out


def _flux_methods(cfg, res) -> dict[str, str]:
    """Each flux variable's method, ``method_for``'s answer."""
    return {var: method_for(cfg, var) for var in flux_variables(res)}


# ── One half-hour ─────────────────────────────────────────────────────

@dataclass
class _Slot:
    """One half-hour's inputs, and the factors being built for it.

    The factors go into dictionaries of the slot's own and reach ``res`` only
    when every one of them has been computed: an exception anywhere leaves
    the half-hour with no factor at all, as it always has.
    """
    cfg: Any
    md: dict
    bm: dict | None
    sa_id: str
    w_key: str
    cv: dict
    tu: dict
    td: dict
    st: dict
    z: float
    d: float
    zL: float
    U: float
    TA: float | None
    PA: float | None
    sa_specs: dict
    scf: dict
    scf_path: dict
    scf_reason: dict
    _grid: np.ndarray | None = field(default=None, repr=False)

    def grid(self) -> np.ndarray:
        """The analytic frequency grid, resolved when first needed."""
        if self._grid is None:
            self._grid = _resolve_freq_grid(self.cfg)
        return self._grid

    @property
    def sa_path(self) -> float:
        """The sonic's (vertical) path length [m]."""
        return float(self.sa_specs.get("path_length", 0) or 0) / 1000.0  # mm -> m

    @property
    def sa_hpath(self) -> float:
        """The sonic's horizontal path length [m]."""
        return float(self.sa_specs.get("hpath_length", 0) or 0) / 1000.0  # mm -> m

    @property
    def sa_tau(self) -> float:
        """The sonic's response time [s]."""
        return float(self.sa_specs.get("response_time", 0) or 0) / 1000.0  # ms -> s


def _family_ready(family: str, deploy: dict) -> bool:
    """Whether a method family can compute anything for this half-hour, each
    refusal with the message it has always logged."""
    z, zL, U, TA = deploy["z"], deploy["zL"], deploy["U"], deploy["TA"]
    if family == "in_situ":
        if z is None or U is None or U <= 0:
            logger.debug("in_situ: missing z or U; skipping.")
            return False
        if zL is None:
            logger.warning("in_situ: no stability (z/L) for this slot; the "
                           "model cospectrum cannot be chosen, so no correction.")
            return False
        return True
    if z is None or U is None or U <= 0:
        logger.debug("spectral_corrections: missing z or U; skipping.")
        return False
    if zL is None:
        # Every model cospectrum below branches on stability. Without one
        # there is no shape to integrate, and zero is not a safe stand-in:
        # it is the stable side of that branch.
        logger.warning("spectral_corrections: no stability (z/L) for this "
                       "slot; no analytic correction computed.")
        return False
    if TA is None:
        logger.warning("spectral_corrections: no air temperature for this "
                       "slot, so the tube transfer function cannot be "
                       "evaluated; no analytic correction computed.")
        return False
    return True


def _anemometric_ready(deploy: dict, *, quiet: bool) -> bool:
    """Whether H and TAU can be corrected this half-hour: z, U and z/L. No
    air temperature is needed -- that gate is the tube's, and the sonic has
    none. ``quiet`` when a gas family's gate has just checked, and said, the
    same three."""
    z, zL, U = deploy["z"], deploy["zL"], deploy["U"]
    if z is None or U is None or U <= 0:
        if not quiet:
            logger.debug("spectral_corrections: missing z or U; H and TAU "
                         "not corrected.")
        return False
    if zL is None:
        if not quiet:
            logger.warning("spectral_corrections: no stability (z/L) for this "
                           "slot; H and TAU not corrected.")
        return False
    return True


# ── The analytic methods: moncrieff97, massman00 ───────────────────────

@dataclass
class _AnalyticContext:
    """What the analytic methods resolve once per half-hour."""
    f: np.ndarray
    diff_mode: str
    avrg_length_min: float
    ba_tau: float
    detrend_tau: float


def _analytic_context(slot: _Slot) -> _AnalyticContext:
    """The half-hour's analytic setup, shared by every gas it corrects."""
    cfg = slot.cfg
    # Frequency grid — defaults match EP (500 pts, 1/7200..10 Hz).
    # Configurable: see module-level docstring for effects of wider range.
    f = slot.grid()

    # Diffusivity model for tube TF (closed-path only, Moncrieff97 path)
    diff_mode = str(cfg.get("flux_computation.correct_spectral_attenuations.moncrieff97.diffusivity")
                    or DEFAULT_DIFFUSIVITY).strip().lower()
    if slot.PA is None and diff_mode == "fuller66":
        logger.warning(
            "spectral_corrections: moncrieff97.diffusivity = fuller66 scales "
            "the diffusivity by pressure, and no pressure is resolvable for "
            "this slot (no measured PA, no [Site] elevation). Falling back to "
            "the pressure-independent Massman (1998) table for this slot.")
        diff_mode = DEFAULT_DIFFUSIVITY

    avrg_length_min, ba_tau, detrend_tau = _massman00_highpass_constants(cfg)
    return _AnalyticContext(f=f, diff_mode=diff_mode,
                            avrg_length_min=avrg_length_min, ba_tau=ba_tau,
                            detrend_tau=detrend_tau)


def _massman00_highpass_constants(cfg) -> tuple[float, float, float]:
    """Massman00's high-pass time constants from the detrending config:
    ``(averaging period [min], block-averaging tau [s], detrending tau [s])``,
    for the gases and for H and TAU alike."""
    slot_seconds = float(cfg.get("_slot_seconds") or DEFAULT_SLOT_SECONDS)
    avrg_length_min = slot_seconds / 60.0
    ba_tau = avrg_length_min * 60.0 / 2.8  # block averaging (always)

    detrend_method = str(cfg.get("raw.detrend_raw_data") or DETREND_DEFAULT).strip().lower()
    if detrend_method in {"linear", "ld"}:
        detrend_tau = avrg_length_min * 60.0 / 5.3
    elif detrend_method in {"running_mean", "running_median", "rm", "ew"}:
        tc_raw = cfg.get("raw.detrend_raw_data.running.time_constant") or cfg.get("raw.detrend_raw_data.time_constant")
        detrend_tau = float(tc_raw) if tc_raw else DEFAULT_RUNNING_TIME_CONSTANT_S
    else:
        # block averaging or unknown — detrend tau = very large (no effect)
        detrend_tau = 1e10
    return avrg_length_min, ba_tau, detrend_tau


def _analytic_gas_factor(slot: _Slot, ctx: _AnalyticContext, method: str,
                         gas_col: str, ga_id: str) -> None:
    """One gas's moncrieff97 or massman00 BPCF, written to the slot's ``scf``.

    Only a declined gas has a path here (``uncorrected``): the analytic
    methods have one path, so a computed factor records none.
    """
    md = slot.md
    z, d, zL, U, TA, PA = slot.z, slot.d, slot.zL, slot.U, slot.TA, slot.PA
    base = column_base(gas_col)
    species, _ = parse_species_form(base)

    # GA specs
    try:
        ga_specs = resolve_ga_specs(md, ga_id) if ga_id else {}
    except ValueError:
        ga_specs = {}

    ga_path = float(ga_specs.get("path_length", 0) or 0) / 1000.0
    ga_width = float(ga_specs.get("path_width", 0) or 0) / 1000.0
    ga_tau = float(ga_specs.get("response_time", 0) or 0) / 1000.0
    path_type = str(ga_specs.get("path_type", "")).lower()

    h_sep, v_sep = _resolve_separations(ga_specs)

    # A zero path length or width is guarded downstream, which means the
    # line- and volume-averaging terms are simply dropped: the correction
    # comes out too small and looks computed. Say so once per instrument.
    if ga_path <= 0:
        _warn_missing_spec_once(ga_id, "path_length",
                                "line and volume averaging")
    elif ga_width <= 0 and not _is_flow_cell(ga_specs):
        _warn_missing_spec_once(ga_id, "path_width", "volume averaging")
    if ga_tau <= 0:
        _warn_missing_spec_once(ga_id, "response_time",
                                "the first-order response")

    # Tube params (closed-path only)
    tube_length, tube_diam, flow_rate = (0.0, 0.0, 0.0)
    if path_type == "closed":
        tube_length, tube_diam, flow_rate = _resolve_tube_params(ga_specs)

    # The path term: in the wind, or along a cell the flow drives at the gas
    # speed in it with no width term (or none at all where a figure is missing).
    ga_path, ga_width, ga_speed = _analyser_averaging(ga_id, ga_specs, PA)

    # The gas being corrected must be known: every species-dependent
    # term below (diffusivity, tube attenuation) belongs to a molecule,
    # and computing CO2's correction for an unidentified column is a
    # plausible wrong number rather than a missing one.
    if not species:
        logger.warning(
            "spectral correction: column '%s' has no resolvable species, "
            "so no analytic correction is computed for it.", gas_col)
        _decline_scf(slot.scf, slot.scf_path, slot.scf_reason, slot.w_key,
                     gas_col, "no_species")
        return

    # Electronic bandwidth of the analyser, a declared instrument spec.
    # It used to be `0.016 if "7500" in model`, a substring test on a
    # free-text field.
    ga_bw = float(ga_specs.get("bandwidth", 0) or 0)

    try:
        if method in _MONCRIEFF97_METHODS:
            bpcf = _moncrieff97_factor(
                ctx.f, z, d, U, zL,
                slot.sa_tau, slot.sa_path, ga_tau, ga_path, ga_width,
                h_sep, v_sep,
                tube_length, tube_diam, flow_rate,
                TA, PA, species,
                diffusivity_mode=ctx.diff_mode,
                ga_speed=ga_speed,
            )
        else:  # massman00: method_family is "analytic" for no other value
            bpcf = _massman00_factor(
                z, d, U, zL,
                slot.sa_path, slot.sa_hpath, ga_path, ga_width,
                h_sep,
                tube_length, tube_diam, flow_rate,
                TA, species,
                flux_type="scalar",
                ga_bandwidth=ga_bw,
                detrend_tau=ctx.detrend_tau,
                ba_tau=ctx.ba_tau,
                avrg_length_min=ctx.avrg_length_min,
                ga_speed=ga_speed,
            )
    except UndeclaredSpeciesData as e:
        # A constant this molecule needs is not declared. Refusing leaves
        # the flux uncorrected and visibly so; the alternative was another
        # gas's value, which is invisible.
        logger.warning("spectral correction: %s (column '%s')", e, gas_col)
        _decline_scf(slot.scf, slot.scf_path, slot.scf_reason, slot.w_key,
                     gas_col, "undeclared_species")
        return

    _keep_analytic(slot, gas_col, method, bpcf)
    logger.debug("spectral correction %s: %s BPCF=%.4f (z/L=%.3f, U=%.1f)",
                 method, gas_col, bpcf, zL, U)


# ── H and TAU, and the high-pass factor ───────────────────────────────

def _sonic_factors(slot: _Slot, methods: dict[str, str], ready: bool) -> None:
    """H's and TAU's factors, by the anemometric key's method (D30).

    Both are sonic-measured, so both chains are analytic and need no
    assessment and no air temperature; ``ready`` is the caller's check of z,
    U and z/L.

    - ``moncrieff97``: the fully-analytic Moncrieff97 chain EddyPro runs in
      bpcf_anemometric_fluxes.f90 -- the Kaimal cospectrum attenuated by
      sonic_TF² (w and its partner each carry the sonic's transfer
      function), integrated with EP's linear-df Riemann sum. EddyPro keeps it
      for H and TAU under every gas method but Massman's.
    - ``massman00``: Massman (2000)'s closed form with the momentum time
      constants for both, sqrt((l_h/2.8U)² + (l_v/5.7U)²), as EddyPro's
      BPCF_Massman00 overwrites H and TAU (bpcf_massman_00.f90:156-158). For
      H that is EddyPro's choice, not Massman's Table 1 (l_w/8.4U; D30).

    A computed factor records its method as its path and ``analytic`` as
    its reason, as every analytic flux does (fluxit-241). Any other
    value but off is declined, ``unknown_method``, whether or not the
    half-hour is ``ready`` (z, U and z/L).
    """
    w_row = slot.cv.get(slot.w_key, {})
    if not isinstance(w_row, dict):
        return
    for var, kind, what in _sonic_fluxes(slot.sa_id):
        if var not in w_row:
            continue
        method = methods[var]
        family = _flux_family(var, method)
        if family == "unknown":
            _decline_unknown_method(slot, var, method)
            continue
        if family is None or not ready:
            continue
        if method in _MONCRIEFF97_METHODS:
            bpcf = _clamped_bpcf(_analytic_anemometric_bpcf(
                slot.grid(), slot.z, slot.d, slot.U, slot.zL, slot.sa_tau,
                slot.sa_path, kind), what)
        else:  # massman00
            avrg_length_min, ba_tau, detrend_tau = _massman00_highpass_constants(slot.cfg)
            # No analyser, no separation and no tube: the air temperature
            # and the species feed only the tube's term, so neither is read.
            bpcf = _massman00_factor(
                slot.z, slot.d, slot.U, slot.zL,
                slot.sa_path, slot.sa_hpath, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                math.nan, "", flux_type="momentum",
                detrend_tau=detrend_tau, ba_tau=ba_tau,
                avrg_length_min=avrg_length_min, what=what)
        _keep_analytic(slot, var, method, bpcf)
        logger.debug("spectral correction %s: %s BPCF=%.4f", method, var, bpcf)


def _apply_highpass(slot: _Slot, methods: dict[str, str]) -> None:
    """The high-pass (block-averaging / detrending) factor, multiplied once
    into every factor of the half-hour that does not already hold it.

    Applied only when low_frequency = analytic (EP lf_meth=1). FluxIT's
    fallback is 'none' when the key is unset, but EP's *operational* (e.g.
    ICOS) configs run with lf_meth=1 — ep2fluxit translates that to
    low_frequency=analytic, so converted bundles get the correction. It is
    integrated on the shared EP-matching grid (_resolve_freq_grid): the old
    hardcoded logspace(-3, 2, 5000) truncated at f_min = 1e-3 Hz — ABOVE block
    averaging's 1/T ≈ 5.6e-4 Hz cutoff — so it captured almost none of the
    high-pass attenuation, leaving every SCF short by ~0.8%. One factor for
    every covariance: it depends on the detrending applied to the raw data,
    not on the variable pair.

    A massman00 factor already holds it: Massman (2000)'s closed form is a
    band-pass factor whose a and b terms are the detrending and the block
    average (``_massman00_factor``), always applied, as EddyPro's
    BPCF_Massman00 applies them whatever lf_meth says and runs no separate
    high-pass (bpcf_bandpass_spectral_corrections.f90:135-139). So the flux of
    every variable whose method (``methods``) is massman00 is left alone,
    and the high-pass is counted once (fluxit-163). A variable not in
    ``methods`` takes the factor, as every factor did before.
    """
    lf_method = str(slot.cfg.get("flux_computation.correct_spectral_attenuations.low_frequency") or DEFAULT_LOW_FREQUENCY).lower()
    if lf_method not in {"analytic", "moncrieff04"}:
        return
    w_scf = slot.scf.get(slot.w_key, {})
    targets = [var for var in w_scf if methods.get(var) not in _MASSMAN00_METHODS]
    if not targets:
        return
    hpcf = _compute_highpass_correction(slot.cfg, slot.md, slot.grid(),
                                        slot.z, slot.d, slot.U, slot.zL,
                                        slot.scf, slot.w_key)
    if hpcf is None:
        return
    # Multiply HPCF into each LPCF: SCF = LPCF * HPCF
    for var_key in targets:
        w_scf[var_key] = w_scf[var_key] * hpcf
        logger.debug("spectral correction HPCF=%.4f applied to %s (total SCF=%.4f)",
                     hpcf, var_key, w_scf[var_key])


# ── The driver ────────────────────────────────────────────────────────

def correct_spectral_attenuations_driver(cfg: Dict[str, Any], md: Dict[str, Any],
                                         res, bm: dict | None = None) -> tuple:
    """Compute spectral correction factors and store in res.scf.

    Every flux -- each gas, H, TAU -- is corrected by its own method,
    ``method_for``'s answer. With a per-variable key set, each flux's method
    is also recorded in ``res.scf_method`` for ``<FLUX>_SCF_METHOD``.

    ``bm`` is the slot's biomet means (``Aggregates.bm``), as
    ``thermodynamics_driver`` takes them: in_situ reads a biomet RH from
    them for the classing RH a sorbing gas's fc(RH) is looked up at.

    Config keys:
        flux_computation.correct_spectral_attenuations = none | moncrieff97 | massman00 | in_situ
        flux_computation.correct_spectral_attenuations.method.<GAS>@<instrument> = (the same)
        flux_computation.correct_spectral_attenuations.anemometric = moncrieff97 | massman00 | none
        flux_computation.correct_spectral_attenuations.failure_policy = fail | skip | warn
    """
    default = run_wide_method(cfg)
    methods = _flux_methods(cfg, res)
    if per_variable_keys_set(cfg):
        sa_id = getattr(res, "anemometer_id", "")
        res.scf_method = {f"W@{sa_id}" if sa_id else "W":
                          {var: method_name(m) for var, m in methods.items()}}
    if method_family(default) is None and not any(
            method_family(m) for m in methods.values()):
        return cfg, md, res

    failure = str(cfg.get("flux_computation.correct_spectral_attenuations.failure_policy") or DEFAULT_FAILURE_POLICY).lower()

    try:
        return _compute_spectral_corrections(cfg, md, res, default, methods, bm=bm)
    except Exception as e:
        if failure == "skip":
            logger.error("Spectral corrections failed (skip): %s", e)
            return cfg, md, res
        if failure == "warn":
            logger.warning("Spectral corrections failed (warn): %s", e)
            return cfg, md, res
        raise


def _compute_spectral_corrections(cfg, md, res, default: str,
                                  methods: dict[str, str], bm=None,
                                  in_situ_inputs: tuple | None = None):
    """Every flux's factor for one half-hour, each by its own method.

    1. The setup of each method family the gases use (the run-wide method's
       always counts): in_situ's assessment and slot cospectrum first, then
       each family's preconditions, and H's and TAU's own (z, U, z/L). A
       half-hour none of them can serve, with no flux of an unknown method
       to decline, is left as it was.
    2. Each gas through the body of its own method, in W's covariance-row
       order; a gas of an unknown method is declined (D31).
    3. H and TAU, once, by the anemometric key's method.
    4. The high-pass factor, once, into every factor but massman00's, whose
       closed form holds it already.

    ``in_situ_inputs`` is ``(sa_result, co_wTs_data)`` when the caller
    already holds them; otherwise they are loaded (``_in_situ_inputs``).
    """
    sa_id = getattr(res, "anemometer_id", "")
    fams = {var: _flux_family(var, m) for var, m in methods.items()}
    families = {method_family(default), *fams.values()}
    in_use = [fam for fam in _FAMILIES if fam in families]
    sonic_on = "anemometric" in families
    unknown = "unknown" in fams.values()

    sa_result = co_wTs_data = None
    if "in_situ" in in_use:
        sa_result, co_wTs_data = (in_situ_inputs if in_situ_inputs is not None
                                  else _in_situ_inputs(cfg, md))

    tu = res.tu or {}
    st = res.st or {}
    deploy = _resolve_deployment(md, sa_id, tu, st, cfg)
    ready = [fam for fam in in_use if _family_ready(fam, deploy)]
    sonic_ready = sonic_on and _anemometric_ready(deploy, quiet=bool(in_use))
    if not ready and not sonic_ready and not unknown:
        return cfg, md, res

    try:
        sa_specs = resolve_sa_specs(md, sa_id)
    except ValueError:
        sa_specs = {}
    slot = _Slot(
        cfg=cfg, md=md, bm=bm, sa_id=sa_id,
        w_key=f"W@{sa_id}" if sa_id else "W",
        cv=res.cv or {}, tu=tu, td=res.td or {}, st=st,
        z=deploy["z"], d=deploy["d"], zL=deploy["zL"], U=deploy["U"],
        TA=deploy["TA"], PA=deploy["PA"], sa_specs=sa_specs,
        scf=res.scf or {},
        scf_path=getattr(res, "scf_path", None) or {},
        scf_reason=getattr(res, "scf_reason", None) or {},
    )
    analytic = _analytic_context(slot) if "analytic" in ready else None
    in_situ = (_in_situ_context(slot, sa_result, co_wTs_data)
               if "in_situ" in ready else None)

    for gas_col, ga_id in _find_gas_covariance_keys(slot.cv, sa_id):
        method = methods[gas_col]
        family = fams[gas_col]
        if family == "analytic" and analytic is not None:
            _analytic_gas_factor(slot, analytic, method, gas_col, ga_id)
        elif family == "in_situ" and in_situ is not None:
            _in_situ_gas_factor(slot, in_situ, gas_col, ga_id)
        elif family == "unknown":
            _decline_unknown_method(slot, gas_col, method)

    _sonic_factors(slot, methods, sonic_ready)
    if ready or sonic_ready:  # z, U and z/L resolved
        _apply_highpass(slot, methods)

    res.scf = slot.scf
    res.scf_path = slot.scf_path
    res.scf_reason = slot.scf_reason
    return cfg, md, res


def _compute_in_situ_correction(cfg, md, res, sa_result, co_wTs_data, bm=None):
    """in_situ for every gas flux of the half-hour, with an assessment and a
    slot cospectrum the caller already holds, whatever ``cfg`` names; H and
    TAU by the anemometric key, as under a run-wide in_situ."""
    methods = {var: (anemometric_method(cfg, "in_situ") if _is_anemometric(var)
                     else "in_situ")
               for var in flux_variables(res)}
    return _compute_spectral_corrections(
        cfg, md, res, "in_situ", methods, bm=bm,
        in_situ_inputs=(sa_result, co_wTs_data))

"""EP-FLUXNET output alignment.

Apply EP-compatible column renames and add EP-style derived columns to a
flat metric dict produced by ``_flatten_aggregates``.

Activated when ``units.output_profile = FLUXNET`` (the default). Pure
post-processing: nothing in this module touches the science pipeline —
internal computations keep their FluxIT-native names, the FLUXNET writer
translates only at the boundary.

See ``docs/FLUXNET_ALIGNMENT_DEFERRED.md`` for the alignment plan and the
items intentionally not implemented here.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from fluxit.aggregates import SCF_PATH_UNCORRECTED
from fluxit.config import STEP_OFF
from fluxit.constants import G, KAPPA, MW, RHO_WATER, RU
from fluxit.species import species_names
from fluxit.variables_taxonomy import flux_name_for

logger = logging.getLogger("fluxit")


# ---------------------------------------------------------------------------
# Rename map: FluxIT-native name → EP-FLUXNET name.
#
# Pure renames only. Anything that requires re-computation lives in the
# derive_*  helpers below.
# ---------------------------------------------------------------------------
_RENAME_MAP: Dict[str, str] = {
    # Tier 1.2 — pressure mean
    "P": "PA",
    # Tier 2.1 — thermodynamic intermediates
    "RHO_AIR": "AIR_DENSITY",
    "RHO_CP": "AIR_RHO_CP",
    "RHO_D": "DRYAIR_DENSITY",
    "RHO_W": "VAPOR_DENSITY",
    "LAMBDA": "SPECIFIC_HEAT_EVAP",
    "Q": "SPECIFIC_HUMIDITY",
    "E": "VAPOR_PARTIAL_PRESSURE",
    "ES": "VAPOR_PARTIAL_PRESSURE_SAT",
    # EP wind/thermo extras (EP write_out_fluxnet_fcc.f90:165-188).
    # Note: EP ``AIR_MV`` is *molar volume* of moist air (m³/mol), not
    # molecular weight — confused naming on EP's side.
    "VA":    "AIR_MV",
    "PD":    "DRYAIR_PARTIAL_PRESSURE",
    "VD":    "DRYAIR_MV",
    "SIGMA": "VAPOR_DRYAIR_RATIO",
    # TA_USED / PA_USED / RH_USED need no alias: the flatteners write the
    # thermodynamic values under those names (run._TD_USED_NAMES) -- the values
    # that entered the flux equations, biomet when used and EC-derived
    # otherwise (EP src_rp/flux_params.f90:68-71). VPD_USED is derived below,
    # from ES and E.
    # Tier 2.3 — rotation angles
    "ROTATION_DOUBLE_THETA": "ROT_YAW",
    "ROTATION_DOUBLE_PHI": "ROT_PITCH",
    "ROTATION_PLANAR_FIT_YAW": "ROT_YAW",
    "ROTATION_PLANAR_FIT_PITCH": "ROT_PITCH",
    "ROTATION_PLANAR_FIT_ROLL": "ROT_ROLL",
    # Tier 2.4 — cell pressure
    "PRESS_CELL": "PA_CELL",
}


# ---------------------------------------------------------------------------
# Tier 1.1 — timestamp columns
# ---------------------------------------------------------------------------

def _format_timestamp_yymmddhhmm(dt: datetime) -> str:
    """Format a naive local-standard datetime as ``yyyymmddHHMM``."""
    return dt.strftime("%Y%m%d%H%M")


def _doy_fractional(dt: datetime) -> float:
    """Day-of-year (1-based) including fractional part of the day."""
    start_of_year = datetime(dt.year, 1, 1)
    delta = dt - start_of_year
    return 1.0 + delta.total_seconds() / 86400.0


def derive_timestamps(timestamp_utc: int, slot_seconds: int,
                      utc_offset: timedelta) -> Dict[str, Any]:
    """EP-style TIMESTAMP_START / TIMESTAMP_END / DOY_START / DOY_END.

    All four are reported in **local standard time** (no DST), matching
    EP's convention. The slot's ``timestamp`` (UTC epoch) is the start
    of the period; end is start + ``slot_seconds``.
    """
    start_local = (datetime.fromtimestamp(timestamp_utc, tz=timezone.utc)
                   .replace(tzinfo=None) + utc_offset)
    end_local = start_local + timedelta(seconds=int(slot_seconds))
    return {
        "TIMESTAMP_START": _format_timestamp_yymmddhhmm(start_local),
        "TIMESTAMP_END":   _format_timestamp_yymmddhhmm(end_local),
        "DOY_START": round(_doy_fractional(start_local), 4),
        "DOY_END":   round(_doy_fractional(end_local),   4),
    }


# ---------------------------------------------------------------------------
# Tier 3.1 — NIGHT and SW_IN_POT
# ---------------------------------------------------------------------------

def derive_night_swin(timestamp_utc: int, slot_seconds: int,
                      utc_offset: timedelta,
                      latitude: float | None,
                      longitude: float | None) -> Dict[str, Any]:
    """``NIGHT`` (0/1) and ``SW_IN_POT`` (W/m²) at slot midpoint.

    ``NIGHT`` uses ``fluxit.solar.is_daytime`` with the default 0° solar-
    elevation threshold. ``SW_IN_POT`` is a clear-sky top-of-atmosphere
    estimate ``S0 · cos(θ_z)`` (no atmospheric attenuation), which is the
    same quantity EP exposes — atmospheric corrections are downstream.
    """
    out: Dict[str, Any] = {}
    if latitude is None or longitude is None:
        return out

    from fluxit.solar import is_daytime, solar_elevation

    midpoint_utc = datetime.fromtimestamp(
        timestamp_utc + int(slot_seconds) / 2, tz=timezone.utc
    )

    try:
        night = 0 if is_daytime(midpoint_utc, float(latitude), float(longitude)) else 1
        out["NIGHT"] = night
    except Exception as e:
        logger.debug("NIGHT derivation failed: %s", e)

    try:
        elev_deg = solar_elevation(midpoint_utc, float(latitude), float(longitude))
        if elev_deg > 0:
            S0 = 1361.0  # W/m², solar constant (CODATA 2017)
            sw_in_pot = S0 * math.sin(math.radians(elev_deg))
        else:
            sw_in_pot = 0.0
        out["SW_IN_POT"] = round(sw_in_pot, 2)
    except Exception as e:
        logger.debug("SW_IN_POT derivation failed: %s", e)

    return out


# ---------------------------------------------------------------------------
# Tier 3.2 — derived turbulence and thermodynamics
# ---------------------------------------------------------------------------

def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    # Unwrap a Pint Quantity. Values that reach the FLUXNET derivations straight
    # from res.st (the sigmas TKE needs) are still Quantities at this point,
    # while float(Quantity) raises for anything with a dimension — so without
    # this, derive_turbulence silently produced no TKE on any normal run. It
    # appeared only on the reuse path, whose values had been round-tripped
    # through the output CSV into plain floats.
    if hasattr(v, "magnitude"):
        v = v.magnitude
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def derive_turbulence(out: Dict[str, Any]) -> Dict[str, Any]:
    """Compute TKE, TSTAR, BOWEN, TDEW from values already in ``out``.

    All formulas verified against EP source 2026-05-06:
      * TKE — ``basic_stats.f90:155``: ``0.5 * (σ_u² + σ_v² + σ_w²)``.
      * TSTAR — ``fluxes23.f90:881``: ``H / (ρ_cp · u*)``.
        EP uses *no negative sign*; the standard MOST convention is
        ``T* = -⟨w'T'⟩/u*``. Output here matches EP for compatibility.
      * BOWEN — ``fluxes23.f90:885``: ``H / LE`` (post-spectral-correction).
      * TDEW — ``flux_params.f90:166``: Magnus inverse
        ``Td = 240.97·ln(e/611) / (17.502 − ln(e/611)) + 273.15`` (K),
        EP outputs in °C. Note: EP's ``ES`` formula is Buck-style; ``TDEW``
        is Magnus inverse — the two are not exact inverses (EP quirk).
    """
    derived: Dict[str, Any] = {}

    # TKE
    u_sigma = _safe_float(out.get("U_SIGMA"))
    v_sigma = _safe_float(out.get("V_SIGMA"))
    w_sigma = _safe_float(out.get("W_SIGMA"))
    if None not in (u_sigma, v_sigma, w_sigma):
        derived["TKE"] = round(0.5 * (u_sigma**2 + v_sigma**2 + w_sigma**2), 6)

    # TSTAR (EP sign convention: positive when H > 0)
    H = _safe_float(out.get("H"))
    rho_cp = _first_not_none(_safe_float(out.get("RHO_CP")),
                             _safe_float(out.get("AIR_RHO_CP")))
    ustar = _safe_float(out.get("USTAR"))
    if None not in (H, rho_cp, ustar) and ustar != 0.0 and rho_cp != 0.0:
        derived["TSTAR"] = round(H / (rho_cp * ustar), 6)

    # BOWEN
    LE = _safe_float(out.get("LE"))
    if H is not None and LE is not None and LE != 0.0:
        derived["BOWEN"] = round(H / LE, 6)

    # VPD_USED = ES - E (the value EP exposes as VPD_EP). EP source:
    # flux_params.f90:80,141. Both ``E`` and ``ES`` are EC-derived in FluxIT;
    # EP also uses biomet RH-corrected ``E`` when biomet is present.
    # Written in hPa, the FLUXNET unit and what EP's writer applies
    # (write_out_fluxnet.f90: gain 1d-2 on Ambient%VPD); E and ES are Pa.
    es = _first_not_none(_safe_float(out.get("VAPOR_PARTIAL_PRESSURE_SAT")),
                         _safe_float(out.get("ES")))
    e = _first_not_none(_safe_float(out.get("VAPOR_PARTIAL_PRESSURE")),
                        _safe_float(out.get("E")))
    if e is not None and es is not None:
        derived["VPD_USED"] = round(max(0.0, es - e) / 100.0, 4)

    # TDEW (output in °C to match EP FLUXNET writer)
    if e is not None and e > 0.0:
        try:
            ln_e_over_611 = math.log(e * 1e-3 / 0.611)  # e in Pa → kPa
            denom = 17.502 - ln_e_over_611
            if denom != 0.0:
                td_K = 240.97 * ln_e_over_611 / denom + 273.15
                derived["TDEW"] = round(td_K - 273.15, 4)
        except (ValueError, ZeroDivisionError):
            pass

    return derived


# ---------------------------------------------------------------------------
# Tier 2.5 — sample-count bookkeeping
# ---------------------------------------------------------------------------

_LONG_FORM = {"MR": "MIXING_RATIO", "MF": "MOLE_FRACTION", "MD": "MOLAR_DENSITY"}
_DEFAULT_NR_FORMS = ("MIXING_RATIO", "MOLE_FRACTION", "MOLAR_DENSITY")


def _nr_form_order(md: Dict[str, Any] | None, gas: str) -> tuple[str, ...]:
    """Output form names to take a gas's record count from, best first: the
    form its flux is computed from (``instruments.flux_form_order``), so an
    open path counts the molar density, not a mixing ratio it also logs."""
    if not md:
        return _DEFAULT_NR_FORMS
    from fluxit.instruments import flux_form_order
    from fluxit.species import parse_species_form
    for key, block in md.items():
        if not (isinstance(key, str) and key.startswith("profile.")
                and isinstance(block, dict)):
            continue
        for tok in str(block.get("columns") or "").split(","):
            base, _, handle = tok.strip().partition("@")
            species, _form = parse_species_form(base)
            if species == gas and handle:
                return tuple(_LONG_FORM[f] for f in flux_form_order(md, handle)
                             if f in _LONG_FORM)
    return _DEFAULT_NR_FORMS


def derive_sample_counts(out: Dict[str, Any], slot_seconds: int,
                         sampling_hz: float | None,
                         md: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """EP-style ``EXPECT_NR``, ``FILE_NR``, ``SONIC_NR``, per-gas ``*_NR``.

    Derives the EP record-count semantics from FluxIT's per-variable
    ``*_COUNT`` and ``*_MISSING``. ``EXPECT_NR`` comes from slot duration
    × sampling frequency.
    """
    derived: Dict[str, Any] = {}

    if sampling_hz and sampling_hz > 0:
        derived["EXPECT_NR"] = int(round(int(slot_seconds) * float(sampling_hz)))

    def _nr(var: str) -> int | None:
        cnt = _safe_float(out.get(f"{var}_COUNT"))
        miss = _safe_float(out.get(f"{var}_MISSING"))
        if cnt is None:
            return None
        miss = miss or 0.0
        return int(max(0.0, cnt - miss))

    # FILE_NR: total samples loaded (count of any var, e.g. U if present)
    for ref in ("U", "T_SONIC", "W"):
        cnt = _safe_float(out.get(f"{ref}_COUNT"))
        if cnt is not None:
            derived["FILE_NR"] = int(cnt)
            break

    # SONIC_NR: minimum valid count across U, V, W (record-level wind validity)
    sonic_nrs = [_nr(v) for v in ("U", "V", "W")]
    sonic_nrs = [n for n in sonic_nrs if n is not None]
    if sonic_nrs:
        derived["SONIC_NR"] = min(sonic_nrs)

    # T_SONIC_NR
    t_nr = _nr("T_SONIC")
    if t_nr is not None:
        derived["T_SONIC_NR"] = t_nr

    # Per-gas *_NR (CO2, H2O, CH4, N2O) from whichever form the analyser
    # measures: a closed path reports a mixing ratio or mole fraction, an
    # open path a molar density.
    for gas in species_names():
        for form in _nr_form_order(md, gas):
            gas_nr = _nr(f"{gas}_{form}")
            if gas_nr is not None:
                derived[f"{gas}_NR"] = gas_nr
                break

    # WD_FILTER_NR = FILE_NR - WD_FILTER_NREX
    file_nr = derived.get("FILE_NR")
    wd_nrex = _safe_float(out.get("WD_FILTER_NREX"))
    if file_nr is not None and wd_nrex is not None:
        derived["WD_FILTER_NR"] = int(max(0.0, file_nr - wd_nrex))

    # Per-flux NR (matches EP: TAU_NR, H_NR, LE_NR, FC_NR, FCH4_NR, FN2O_NR).
    # EP does NOT emit FH2O_NR — it folds the H2O record count into
    # LE_NR. The semantic is the count of records that contributed to
    # the flux: min(SONIC_NR, scalar_NR).
    sonic_nr = derived.get("SONIC_NR")
    t_nr_d = derived.get("T_SONIC_NR")
    if sonic_nr is not None:
        derived["TAU_NR"] = sonic_nr
        if t_nr_d is not None:
            derived["H_NR"] = min(sonic_nr, t_nr_d)
        # Gas-flux NRs (excluding H2O — that becomes LE_NR below).
        for gas in (sp for sp in species_names() if sp != "H2O"):
            flux_name = flux_name_for(gas)
            gas_nr = derived.get(f"{gas}_NR")
            if gas_nr is None:
                continue
            derived[f"{flux_name}_NR"] = min(sonic_nr, gas_nr)
        # LE_NR = min(SONIC_NR, H2O_NR) (EP convention: LE_NR is the H2O
        # flux record count expressed under LE's name).
        h2o_nr = derived.get("H2O_NR")
        if h2o_nr is not None:
            derived["LE_NR"] = min(sonic_nr, h2o_nr)

    # CUSTOM_FILTER_NR / CUSTOM_FILTER_NREX from per-instrument diag NREX.
    # Per-instrument values are stored in ``out`` as ``<HANDLE>_DIAG_NREX``;
    # the per-record union (EP's convention) is approximated by the max
    # across instruments, since per-instrument bad-mask sizes overlap.
    # Which prefixes are instrument handles is a question the metadata
    # answers. It used to be guessed from the string's shape -- no
    # underscore, alphanumeric, at most three characters -- which CO2, H2O,
    # U, V and W all satisfy, so this was a maximum over per-VARIABLE counts
    # and CUSTOM_FILTER_NR was wrong by the difference.
    from fluxit.output_badm import _instrument_handles
    handles = set(_instrument_handles(md)) if md else set()
    inst_diag_nrex = []
    for k, v in out.items():
        if not isinstance(k, str) or not k.endswith("_DIAG_NREX"):
            continue
        prefix = k[: -len("_DIAG_NREX")]
        if prefix not in handles:
            continue
        n = _safe_float(v)
        if n is not None:
            inst_diag_nrex.append(int(n))
    if inst_diag_nrex:
        custom_nrex = max(inst_diag_nrex)
        derived["CUSTOM_FILTER_NREX"] = custom_nrex
        if file_nr is not None:
            derived["CUSTOM_FILTER_NR"] = int(max(0, file_nr - custom_nrex))

    return derived


# ---------------------------------------------------------------------------
# Method-echo / processing-config columns (EP write_out_fluxnet.f90:673-774)
# ---------------------------------------------------------------------------
#
# EP echoes the processing settings into every output row as integer
# codes. We derive them from FluxIT's config and metadata. FluxIT doesn't run
# AOA or Burba corrections, and doesn't compute footprints — emit 0
# (none) for those, matching EP's behaviour when the user asked for
# none. ``TIMELAG_DETECTION_METHOD`` is already populated by FluxIT's
# timelag driver and therefore not duplicated here.

_AXES_ROTATION_CODES = {
    "none":              0,
    "double":            1,
    "triple":            2,
    "planar":            3,
    "planar_fit":        3,
    "planar_no_bias":    4,
    "planar_fit_no_bias": 4,
}
_DETRENDING_CODES = {
    "block":           0,
    "linear":          1,
    "running_mean":    2,
    "running_median":  3,   # closest FluxIT analogue to EP's "exp weight" (3)
    "als":             3,
}
_SPECTRAL_CORRECTION_CODES = {
    "none":         0,
    "moncrieff97":  1,
    "moncrieff_97": 1,
    "horst97":      2,
    "horst_97":     2,
    "ibrom07":      3,
    "ibrom_07":     3,
    "in_situ":      4,
    "massman00":    5,
    "massman_00":   5,
}


def derive_method_echo(cfg: Any) -> Dict[str, Any]:
    """EP-aligned per-row processing-config echoes.

    All values are integer codes matching EP's convention (see
    write_out_fluxnet.f90:680-774). Unknown FluxIT methods are mapped to the
    nearest EP code and a debug log is emitted.
    """
    derived: Dict[str, Any] = {}

    # WBOOST_APPLIED — EddyPro's flag for the Gill w-boost bug fix. FluxIT
    # applies no w-boost correction, so it is 0 on every row; the column stays
    # so the output schema keeps EddyPro's echo (fluxit-063). It used to mirror
    # raw.adjust_anemometer_coordinates, which is a different step and now
    # always runs.
    derived["WBOOST_APPLIED"] = 0

    # AOA_METHOD — FluxIT doesn't run angle-of-attack correction → 0 (none).
    derived["AOA_METHOD"] = 0

    # AXES_ROTATION_METHOD
    # A run has resolved an absent method (name_default_tilt); a key nobody
    # resolved is the step's own fallback.
    from fluxit.steps.raw import correct_anemometer_tilt as _tilt
    rot = str(cfg.get("raw.correct_anemometer_tilt") or _tilt.NO_RECORD_DEFAULT_METHOD).lower()
    derived["AXES_ROTATION_METHOD"] = _AXES_ROTATION_CODES.get(rot, 0)

    # DETRENDING_METHOD + DENTRENDING_TIME_CONSTANT (sic — EP typo)
    from fluxit.steps.raw.detrend_raw_data import DEFAULT_METHOD as _D_DETREND
    detr = str(cfg.get("raw.detrend_raw_data") or _D_DETREND).lower()
    derived["DETRENDING_METHOD"] = _DETRENDING_CODES.get(detr, 0)
    tc = cfg.get("raw.detrend_raw_data.time_constant")
    if tc is not None:
        try:
            derived["DENTRENDING_TIME_CONSTANT"] = float(tc)
        except (TypeError, ValueError):
            pass

    # WPL_APPLIED
    # Absent means on, as fluxes.py reads it.
    from fluxit.steps.flux.fluxes import DEFAULT_DENSITY_CORRECTION as _D_WPL
    wpl = str(cfg.get("flux_computation.compensate_density_fluctuations", _D_WPL)).lower()
    derived["WPL_APPLIED"] = 0 if wpl in {"none", "off", "false", "0"} else 1

    # BURBA_METHOD — FluxIT doesn't apply Burba surface-heating correction.
    derived["BURBA_METHOD"] = 0

    # SPECTRAL_CORRECTION_METHOD
    from fluxit.steps.flux.spectral_corrections import run_wide_method
    sc = run_wide_method(cfg)
    derived["SPECTRAL_CORRECTION_METHOD"] = _SPECTRAL_CORRECTION_CODES.get(sc, 0)

    # FOOTPRINT_MODEL — FluxIT doesn't compute footprints. Leave unset so the
    # writer emits the configured err_label (matches EP behaviour for
    # ``foot_model_used = 'none'`` at write_out_fluxnet.f90:766-767).
    # No key set → CSV writer fills in err_label automatically.

    return derived


# ---------------------------------------------------------------------------
# Tier 4.4 — Finkelstein & Sims 2001 random uncertainty.
# ---------------------------------------------------------------------------
#
# The raw-pipeline driver writes ``rand_uncer.cov.<flux>`` (cov-units RU)
# and ``rand_uncer.its.<flux>`` (ITS in seconds) into ``out``. Here we
# scale cov-RU to flux units using the same conversions that turn
# cov(w, s) into the reported flux. Output names follow EP's convention:
# ``<FLUX>_RANDUNC_HF`` (random-uncertainty, high-frequency / per-slot).
#
# Conversions (all in SI on entry; the writer's unit pipeline converts
# to FLUXNET units afterwards because each ``*_RANDUNC_HF`` column has a
# matching var-type entry in the taxonomy):
#   TAU_RANDUNC_HF  = ru_cov(w,U)        * AIR_DENSITY  (kg / (m·s²))
#   H_RANDUNC_HF    = ru_cov(w,T_SONIC)  * AIR_RHO_CP   (W/m²)
#   F<gas>_RANDUNC_HF, with cov-units = (m/s)·(mol/mol):
#                   = ru_cov                * ρ_d (mol/m³)   → mol/m²/s
#   LE_RANDUNC_HF   = FH2O_RANDUNC_HF (mol/m²/s) · MW_H2O · λ  (W/m²)
#   ET_RANDUNC_HF   = FH2O_RANDUNC_HF · MW_H2O / ρ_water · 3.6e6 (mm/h)


def _ideal_gas_dry_molar_density(out: Dict[str, Any]) -> float | None:
    """ρ_d = (P − e)/(R·T) [mol/m³], from the TA and PA the fluxes used."""
    pa = _safe_float(out.get("PA_USED"))
    ta = _safe_float(out.get("TA_USED"))
    e = _first_not_none(_safe_float(out.get("VAPOR_PARTIAL_PRESSURE")),
                        _safe_float(out.get("E")))
    if e is None:
        e = 0.0                    # dry air: the term simply drops out
    if pa is None or ta is None or ta <= 0:
        return None
    pd_pa = max(0.0, pa - e)
    return pd_pa / (RU * ta)


def _ideal_gas_moist_molar_density(out: Dict[str, Any]) -> float | None:
    """ρ_a = P/(R·T) [mol/m³], moist air, from the TA and PA the fluxes used."""
    pa = _safe_float(out.get("PA_USED"))
    ta = _safe_float(out.get("TA_USED"))
    if pa is None or ta is None or ta <= 0:
        return None
    return pa / (RU * ta)


def derive_random_uncertainty(out: Dict[str, Any]) -> Dict[str, Any]:
    """Scale cov-RU values to flux-RU. Returns columns to add to ``out``.

    Reads ``rand_uncer.cov.<flux>`` from ``out`` and emits
    ``<FLUX>_RANDUNC_HF`` plus, when an H2O flux RU is available,
    ``LE_RANDUNC_HF`` and ``ET_RANDUNC_HF``.
    """
    derived: Dict[str, Any] = {}

    rho_air = _first_not_none(_safe_float(out.get("AIR_DENSITY")),
                              _safe_float(out.get("RHO_AIR")))
    rho_cp = _first_not_none(_safe_float(out.get("AIR_RHO_CP")),
                             _safe_float(out.get("RHO_CP")))
    rho_d_mol = _ideal_gas_dry_molar_density(out)
    lam = _first_not_none(_safe_float(out.get("SPECIFIC_HEAT_EVAP")),
                          _safe_float(out.get("LAMBDA")))

    # TAU
    ru_tau = _safe_float(out.get("rand_uncer.cov.TAU"))
    if ru_tau is not None and rho_air is not None:
        derived["TAU_RANDUNC_HF"] = ru_tau * rho_air

    # H
    ru_h = _safe_float(out.get("rand_uncer.cov.H"))
    if ru_h is not None and rho_cp is not None:
        derived["H_RANDUNC_HF"] = ru_h * rho_cp

    # Gas fluxes. The cov-RU is in the covariance's units, which follow the
    # form the flux was computed from: (m/s)(mol/mol) for a mixing ratio or
    # mole fraction, (m/s)(mol/m3) for a molar density. The flux takes the
    # dry-air density, the moist-air density or nothing, and so does its
    # uncertainty. Multiplying every gas by the dry-air density made an
    # open path's density uncertainty ~40 times too large. A cache without
    # the form is a mixing ratio, as every target was before.
    rho_wet_mol = _ideal_gas_moist_molar_density(out)
    fh2o_ru = None
    for flux in gas_flux_names():
        ru_cov = _safe_float(out.get(f"rand_uncer.cov.{flux}"))
        if ru_cov is None:
            continue
        form = str(out.get(f"rand_uncer.form.{flux}") or "MR").upper()
        factor = {"MR": rho_d_mol, "MF": rho_wet_mol, "MD": 1.0}.get(form)
        if factor is None:
            continue
        ru_flux = ru_cov * factor
        derived[f"{flux}_RANDUNC_HF"] = ru_flux
        if flux == "FH2O":
            fh2o_ru = ru_flux

    # LE / ET from H2O flux RU.
    if fh2o_ru is not None:
        if lam is not None:
            # FH2O_RANDUNC_HF [mol/m²/s] × MW_H2O [kg/mol] = kg/m²/s; × λ [J/kg] = W/m²
            derived["LE_RANDUNC_HF"] = fh2o_ru * MW["H2O"] * lam
        # ET in mm/hour: kg/m²/s = mm/s → ×3600.
        derived["ET_RANDUNC_HF"] = fh2o_ru * MW["H2O"] / RHO_WATER * 3600.0 * 1000.0

    return derived


# ---------------------------------------------------------------------------
# Tier 4.1 — pre-spectral-correction (UNCORR) flux variants
# ---------------------------------------------------------------------------
#
# EP emits an _UNCORR sibling for every spectrally-corrected flux. Since
# FluxIT keeps the flux × SCF product as the final value, the un-corrected
# version is just ``flux / scf``. For TAU and USTAR the relationship goes
# through ``ustar^2``; for MO_LENGTH / ZL it propagates through both.

def _applied_scf(out: dict[str, Any], flux: str, no_spectral_correction: bool) -> float | None:
    """The spectral correction factor applied to ``flux``: its ``<FLUX>_SCF``,
    or 1 where no spectral correction ran (method none) and so no factor was
    applied -- the uncorrected and staged fluxes then equal the flux
    (fluxit-089) rather than being left empty. The same holds for a flux
    whose factor was missing and which was published uncorrected, path
    ``uncorrected`` (fluxit-147), and for a flux whose own method is off,
    ``<FLUX>_SCF_METHOD`` none (fluxit-158)."""
    scf = _safe_float(out.get(f"{flux}_SCF"))
    if scf is None and (no_spectral_correction
                        or out.get(f"{flux}_SCF_METHOD") == "none"
                        or out.get(f"{flux}_SCF_PATH") == SCF_PATH_UNCORRECTED):
        return 1.0
    return scf


def derive_uncorr_fluxes(out: Dict[str, Any], *,
                         no_spectral_correction: bool = False) -> Dict[str, Any]:
    """Add pre-correction (``*_UNCORR``) flux columns.

    EP's ``*_UNCORR`` are Flux0 — totally uncorrected (no SCF, no WPL,
    no humidity correction). For H this means ``ρ_cp · cov(w,T_sonic)``;
    for matter fluxes it means ``ρ · cov(w, gas)`` pre-WPL.

    FluxIT's flatten step now emits ``H_UNCORR`` and ``F<gas>_UNCORR``
    directly from the pre-correction flux entries (run.py
    ``_flatten_sa_results``); we only need to handle:

    * ``LE_UNCORR`` / ``ET_UNCORR`` derived from ``FH2O_UNCORR`` × λ.
    * ``TAU_UNCORR`` / ``USTAR_UNCORR`` from final ÷ SCF (no humidity
      correction in momentum, so ``flux/SCF`` is exact).
    * ``MO_LENGTH_UNCORR`` / ``ZL_UNCORR`` recomputed from the
      uncorrected ustar / H.
    """
    derived: Dict[str, Any] = {}

    # ── LE_UNCORR / ET_UNCORR from H2O Flux0 (already in out) ──
    fh2o_unc = _safe_float(out.get("FH2O_UNCORR"))
    lam = _first_not_none(_safe_float(out.get("SPECIFIC_HEAT_EVAP")),
                          _safe_float(out.get("LAMBDA")))
    if fh2o_unc is not None:
        # FH2O is in mol/m²/s; LE = FH2O · MW_H2O · λ (W/m²);
        # ET (mm/h) = FH2O · MW_H2O × 3600 × 1000 / ρ_w.
        if lam is not None and lam > 0:
            derived["LE_UNCORR"] = fh2o_unc * MW["H2O"] * lam
        derived["ET_UNCORR"] = fh2o_unc * MW["H2O"] / RHO_WATER * 3600.0 * 1000.0

    # ── TAU and USTAR — momentum has no humidity / WPL, so flux/SCF is exact ──
    tau = _safe_float(out.get("TAU"))
    tau_scf = _applied_scf(out, "TAU", no_spectral_correction)
    ustar = _safe_float(out.get("USTAR"))
    if tau is not None and tau_scf is not None and tau_scf > 0:
        derived["TAU_UNCORR"] = tau / tau_scf
    if ustar is not None and tau_scf is not None and tau_scf > 0:
        derived["USTAR_UNCORR"] = ustar / math.sqrt(tau_scf)

    # ── MO_LENGTH and ZL recomputed from uncorrected H + USTAR ──
    # L = -u*³ · T · ρ_cp / (κ · g · cov(w, T_sonic_v)), where the
    # denominator is the *humidity-corrected* virtual potential
    # temperature flux divided by ρ_cp. We don't have the un-humid /
    # un-SCF cov(w,T_v) directly, so recompute from H_UNCORR (= ρ_cp ·
    # cov(w,T_sonic), pre-humidity, pre-SCF). This matches EP's Flux0 L.
    h_uncorr = _safe_float(out.get("H_UNCORR"))
    rho_cp = _first_not_none(_safe_float(out.get("AIR_RHO_CP")),
                             _safe_float(out.get("RHO_CP")))
    ta = _safe_float(out.get("TA_USED"))
    ustar_unc = derived.get("USTAR_UNCORR")
    if all(v is not None for v in (h_uncorr, rho_cp, ta, ustar_unc)) \
            and h_uncorr != 0 and ustar_unc > 0:
        # Karman and g from fluxit.constants.
        L_unc = -(ustar_unc ** 3) * ta * rho_cp / (KAPPA * G * h_uncorr)
        derived["MO_LENGTH_UNCORR"] = L_unc
        # ZL_UNCORR uses the same z as ZL — pull from the existing ZL/MO_LENGTH ratio.
        z_over = None
        mo_length = _safe_float(out.get("MO_LENGTH"))
        zl = _safe_float(out.get("ZL"))
        if mo_length is not None and zl is not None and mo_length != 0:
            z_over = zl * mo_length  # z = ZL · L
        if z_over is not None and L_unc != 0:
            derived["ZL_UNCORR"] = z_over / L_unc

    return derived


# ---------------------------------------------------------------------------
# Tier 4.2 — STAGE1 / STAGE2 / SS / SS_TEST / NSR / CORRDIFF
# ---------------------------------------------------------------------------
#
# All EP-aligned. SS / STAGE1 come from the Foken & Wichura 1996
# stationarity test (FluxIT's ``qc.foken.<flux>`` → ``<FLUX>_FOKEN_STAT``).
# STAGE2 comes from the ITC test (FluxIT's ``qc.itc.<axis>`` →
# ``<AXIS>_ITC_STAT``). NSR comes from Mahrt 1998 (``qc.m98.<flux>`` →
# ``<FLUX>_M98_STAT``). CORRDIFF needs the ``*_UNCORR`` columns so it
# runs after :func:`derive_uncorr_fluxes`.

_NON_GAS_FLUXES_FOR_STAGE = ("TAU", "H", "LE", "ET")
# EP skips LE / ET for SS / SS_TEST / NSR because they share H2O's
# stationarity and noise (see the EP-only column list).
_NON_GAS_FLUXES_FOR_SS_NSR = ("TAU", "H")


def _first_not_none(*values):
    """First value that is not None, treating 0.0 as a value.

    `a or b` is wrong for every quantity whose zero is meaningful, which in
    this file includes stationarity, noise-to-signal, pressure and vapour
    pressure.
    """
    for v in values:
        if v is not None:
            return v
    return None


def gas_flux_names() -> tuple[str, ...]:
    """Flux column names for every declared species, e.g. FC, FH2O, FNH3."""
    return tuple(flux_name_for(sp) for sp in species_names())


def _fluxes_for_stage() -> tuple[str, ...]:
    return _NON_GAS_FLUXES_FOR_STAGE + gas_flux_names()


def _fluxes_for_ss_nsr() -> tuple[str, ...]:
    return _NON_GAS_FLUXES_FOR_SS_NSR + gas_flux_names()


def derive_stage_ss_nsr_corrdiff(out: Dict[str, Any], *,
                                 no_spectral_correction: bool = False) -> Dict[str, Any]:
    """Per-flux STAGE1 / STAGE2 / SS / SS_TEST / NSR / CORRDIFF.

    EP convention (verified against ``write_out_fluxnet.f90:343-365``):
      * STAGE1 = Flux1 = post-Burba flux. FluxIT doesn't run Burba, so
        STAGE1 == UNCORR for every flux.
      * STAGE2 = Flux2 = post-WPL / post-humidity-correction flux,
        pre-spectral-correction. For H this means the humidity-corrected
        sensible heat ÷ SCF. For matter fluxes this means the WPL-
        corrected flux ÷ SCF; with WPL off, STAGE2 == STAGE1 == UNCORR.
        For TAU/USTAR neither WPL nor humidity applies, so STAGE2 ==
        STAGE1 == UNCORR.
      * SS = raw Foken stationarity % (integer cast).
      * SS_TEST = partial flag derived from SS (Mauder-Foken
        ``PartialFlagLF``, 1..9).
      * NSR = Mahrt 1998 non-stationarity ratio (FluxIT's ``qc.m98``).
      * CORRDIFF = ``(final − UNCORR) / final``.

    CORRDIFF requires ``derive_uncorr_fluxes`` (and the upstream
    ``_flatten_sa_results`` UNCORR emission) to have run first so
    ``<FLUX>_UNCORR`` is in ``out``.
    """
    from fluxit.steps.raw.qc_tests.foken import _partial_flag

    derived: Dict[str, Any] = {}

    # STAGE1 = UNCORR (FluxIT has no Burba correction).
    for flux in _fluxes_for_stage():
        unc = _safe_float(out.get(f"{flux}_UNCORR"))
        if unc is not None:
            derived[f"{flux}_STAGE1"] = unc

    # STAGE2 = pre-SCF flux value:
    #   H_STAGE2  = H / H_SCF  (humidity-corrected, pre-SCF)
    #   matter_STAGE2 = flux / SCF  (post-WPL if WPL on, pre-SCF)
    #   TAU/LE_STAGE2 — for momentum / latent heat, FluxIT final / SCF.
    #     EP often shows STAGE2 = UNCORR for these (no WPL on momentum;
    #     LE follows H2O); treat the /SCF value as FluxIT's best estimate.
    for flux in _fluxes_for_stage():
        v = _safe_float(out.get(flux))
        scf = _applied_scf(out, flux, no_spectral_correction)
        if v is not None and scf is not None and scf != 0.0:
            derived[f"{flux}_STAGE2"] = v / scf

    # SS / SS_TEST / NSR — EP convention skips LE / ET (they share H2O).
    # FluxIT's QC framework uses "LE" as the H2O-flux symbol (not "FH2O"), so
    # FH2O qc data lives under ``qc.foken.LE`` etc.
    _FLUXIT_QC_FLUX_ALIASES = {"FH2O": "LE"}
    for flux in _fluxes_for_ss_nsr():
        fluxit_flux = _FLUXIT_QC_FLUX_ALIASES.get(flux, flux)
        # `a or b` dropped a stationarity of exactly 0.0 -- the cleanest
        # possible slot -- because zero is falsy, so SS and SS_TEST were
        # never emitted for the best half-hours.
        foken_pct = _first_not_none(
            _safe_float(out.get(f"qc.foken.{fluxit_flux}")),
            _safe_float(out.get(f"{fluxit_flux}_FOKEN_STAT")))
        if foken_pct is not None and math.isfinite(foken_pct):
            derived[f"{flux}_SS"] = int(foken_pct)
            stage1_flag = _partial_flag(foken_pct)
            if stage1_flag is not None:
                derived[f"{flux}_SS_TEST"] = stage1_flag

        m98 = _first_not_none(
            _safe_float(out.get(f"qc.m98.{fluxit_flux}")),
            _safe_float(out.get(f"{fluxit_flux}_M98_STAT")))
        if m98 is not None and math.isfinite(m98):
            derived[f"{flux}_NSR"] = m98

    # CORRDIFF = (final - UNCORR) / final.
    for flux in _fluxes_for_stage():
        v = _safe_float(out.get(flux))
        v_unc = _safe_float(out.get(f"{flux}_UNCORR"))
        if v is None or v_unc is None or v == 0.0:
            continue
        derived[f"{flux}_CORRDIFF"] = (v - v_unc) / v

    return derived


# ---------------------------------------------------------------------------
# Tier 3.3 — SSITC test (Mauder-Foken 2004 0/1/2 from Foken% + ITC%)
# ---------------------------------------------------------------------------

# FluxIT qc.foken.<flux> is keyed by the flux symbol, and the H2O flux's is
# LE's: FluxIT's QC framework names that flux LE.
_SSITC_FOKEN_ALIASES = {"FH2O": "LE"}


def _ssitc_itc_axis() -> dict:
    """Per-flux ITC axes: momentum on the worse of U and W, the rest on W.

    EP's ``QualityFlags`` (qc_flags_subs.f90:63-92) sets
    ``DTFlg(u) = max(DTFlg(u), DTFlg(w))`` for tau and gives H and every
    scalar ``DTFlg(w)``; the T ITC it computes flags none of them. H was on
    T here, whose ITC runs to hundreds of percent near neutral, so H came
    out 2 in 95 of 96 half-hours at US-Jo3.

    Built from the registry so a declared gas gets an SSITC flag; it was a
    seven-entry dict, and anything outside it silently had none. ET is not
    an entry: its flag is FH2O's, copied below, and the entry it had read a
    ``qc.foken.ET`` that nothing writes.
    """
    axis = {"TAU": ("U", "W"), "H": ("W",), "LE": ("W",)}
    axis.update({name: ("W",) for name in gas_flux_names()})
    return axis


def derive_ssitc(out: Dict[str, Any]) -> Dict[str, Any]:
    """Combine ``qc.foken.*`` and ``qc.itc.*`` into ``*_SSITC_TEST`` (0/1/2).

    Mirrors EP's Mauder-Foken 2004 mapping
    (``qc_flags_subs.f90: PartialFlagLF`` + ``GTK2Flag``). When either
    input is missing, the output flag is 2 (poor) — matches EP's
    ``GTK2Flag`` default.
    """
    from fluxit.steps.raw.qc_tests.foken import ssitc_flag

    derived: Dict[str, Any] = {}
    for flux, axes in _ssitc_itc_axis().items():
        # EP's default of 2 is for a flux whose QC inputs are missing, not for
        # a flux nothing calculated: a CH4 flag on a site without CH4 was an
        # invented value in a column that should not exist.
        if _safe_float(out.get(flux)) is None:
            continue
        # FluxIT stores qc.foken.* under the flat metric prefix; after
        # ``_map_qc_label`` it becomes e.g. ``H_FOKEN_STAT``. Read both
        # forms — _map_qc_label may not have a mapping for "foken" yet.
        qc_flux = _SSITC_FOKEN_ALIASES.get(flux, flux)
        foken_pct = _safe_float(out.get(f"qc.foken.{qc_flux}"))
        if foken_pct is None:
            foken_pct = _safe_float(out.get(f"{qc_flux}_FOKEN_STAT"))
        # The flag grows with the percentage, so the larger percentage gives
        # EP's max of the two flags; an axis with no value is left out, as
        # EP's error code (-9999) loses that max.
        itc = [v for v in (_safe_float(out.get(f"{a}_ITC_STAT")) for a in axes)
               if v is not None and math.isfinite(v)]
        itc_pct = max(itc) if itc else None
        derived[f"{flux}_SSITC_TEST"] = ssitc_flag(foken_pct, itc_pct)

    # ET_SSITC_TEST mirrors FH2O_SSITC_TEST in EP (single source of truth).
    if "FH2O_SSITC_TEST" in derived:
        derived["ET_SSITC_TEST"] = derived["FH2O_SSITC_TEST"]

    return derived


# ---------------------------------------------------------------------------
# Tier 2.3 — rotation angles: emit ROT_ROLL = 0 for double rotation
# ---------------------------------------------------------------------------

def derive_rotation_roll(out: Dict[str, Any], rotation_method: str | None) -> Dict[str, Any]:
    """``ROT_ROLL = 0`` when FluxIT ran double rotation (no roll computed).

    The planar fit produces a roll (its rotation about the sonic x axis),
    which arrives as ``ROT_ROLL`` through the rename map and is kept; the
    double rotation has none, so emit 0 to keep the column present.
    """
    if "ROT_ROLL" in out:
        return {}
    if "ROT_YAW" in out or "ROT_PITCH" in out:
        # Double rotation computes no roll. 0.0 is a legitimate roll
        # angle, so emitting it would be indistinguishable from a
        # measured one; leaving the key unset writes the missing
        # sentinel, which is what is true.
        return {}
    return {}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def apply_fluxnet_aliases(out: Dict[str, Any], *,
                          timestamp_utc: int,
                          slot_seconds: int,
                          utc_offset: timedelta,
                          latitude: float | None = None,
                          longitude: float | None = None,
                          sampling_hz: float | None = None,
                          rotation_method: str | None = None,
                          cfg: Any = None,
                          md: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Apply all EP-FLUXNET alignments to a flat metric dict.

    Returns a new dict with the renames applied and the derived columns
    added. The input dict is not modified.
    """
    new = dict(out)

    # 1. Apply 1:1 renames (do not stomp existing EP-named columns).
    for src, dst in _RENAME_MAP.items():
        if src in new and dst not in new:
            new[dst] = new.pop(src)
        elif src in new:
            new.pop(src, None)

    # 2. Add timestamp columns.
    new.update(derive_timestamps(timestamp_utc, slot_seconds, utc_offset))

    # 3. Sample-count bookkeeping (uses _COUNT / _MISSING already in new).
    new.update(derive_sample_counts(new, slot_seconds, sampling_hz, md))

    # 4. NIGHT / SW_IN_POT.
    new.update(derive_night_swin(timestamp_utc, slot_seconds, utc_offset,
                                  latitude, longitude))

    # 5. Derived turbulence / TDEW (depends on AIR_RHO_CP after rename).
    new.update(derive_turbulence(new))

    # 6. Rotation roll placeholder.
    new.update(derive_rotation_roll(new, rotation_method))

    # 7. SSITC test flag from Foken stationarity + ITC.
    new.update(derive_ssitc(new))

    # 8. Method-echo / processing-config integers (per-row constants).
    if cfg is not None:
        new.update(derive_method_echo(cfg))

    # 8b. BADM site/instrument descriptors (gas-agnostic; uses dynamic
    # metadata effective at slot.timestamp via the md passed in).
    if md is not None:
        from fluxit.output_badm import derive_badm
        new.update(derive_badm(md, cfg, slot_seconds=slot_seconds,
                                sampling_hz=sampling_hz,
                                out_for_species_discovery=new))

    # 9. Random uncertainty: scale per-flux cov-RU (Finkelstein & Sims 2001)
    # to flux units, emit ``*_RANDUNC_HF``, drop the cov-RU intermediates.
    new.update(derive_random_uncertainty(new))
    for k in list(new):
        if isinstance(k, str) and k.startswith("rand_uncer."):
            new.pop(k, None)

    # 10. Pre-spectral-correction (UNCORR) flux variants (Tier 4.1). With
    # the spectral correction off no factor was applied: they equal the flux.
    # A flux whose own method is off (``<FLUX>_SCF_METHOD`` none, written
    # when a per-variable method key is set) took no factor either.
    sc_method = str((cfg.get("flux_computation.correct_spectral_attenuations")
                     if cfg is not None else None) or "none").strip().lower()
    no_sc = cfg is not None and sc_method in STEP_OFF
    new.update(derive_uncorr_fluxes(new, no_spectral_correction=no_sc))

    # 11. STAGE1 / STAGE2 / SS / SS_TEST / NSR / CORRDIFF (Tier 4.2).
    # Runs after UNCORR so CORRDIFF can reference *_UNCORR values.
    new.update(derive_stage_ss_nsr_corrdiff(new, no_spectral_correction=no_sc))

    return new

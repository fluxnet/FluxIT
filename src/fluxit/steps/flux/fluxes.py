"""Flux computation steps (uncorrected, WPL density correction, humidity correction)."""
from __future__ import annotations

import logging
import math
from typing import Dict, Any

from fluxit.aggregates import SCF_PATH_UNCORRECTED
from fluxit.config import flag_on
from fluxit.species import molar_mass as species_molar_mass
from fluxit.constants import MU, MW
from fluxit.species import parse_species_form

logger = logging.getLogger("fluxit")


# ---------------------------------------------------------------------------
# Spectral correction factors: applied where they exist, 1 where they do not
# ---------------------------------------------------------------------------

#: Why a flux's spectral correction factor is missing, in words for the log.
#: The codes are what ``<FLUX>_SCF_PATH_REASON`` carries.
UNCORRECTED_REASONS = {
    "no_fc": "the spectral assessment gives no cut-off frequency for it "
             "(a gas the assessment leaves out, a failed fit, or no humidity "
             "to evaluate fc(RH) at)",
    "no_assessment": "there is no spectral assessment",
    "no_species": "its column names no species",
    "undeclared_species": "a constant its species needs is not declared",
    "not_finite": "the factor computed for it is not a number",
    "unknown_method": "its spectral correction method is not one fluxit knows "
                      "(the run log names the key and the value)",
    "not_computed": "the correction computed no factor for this half-hour",
}

_UNCORRECTED_WARNED: set[tuple[str, str]] = set()

#: ``flux_computation.compensate_density_fluctuations`` when the project does
#: not set it: on (Webb et al. 1980), as the default pipeline has it
#: (fluxit-209).
DEFAULT_DENSITY_CORRECTION = "true"


def _spectral_correction_on(cfg, var: str) -> bool:
    """Whether ``var``'s flux is to be spectrally corrected: its own method,
    as the correction step resolves it, is not off."""
    from fluxit.steps.flux.spectral_corrections import spectral_correction_on
    return bool(cfg) and spectral_correction_on(cfg, var)


def _applied_scf(scf: dict, w_key: str, var: str, missing: list | None = None) -> float:
    """The spectral correction factor ``var``'s flux is multiplied by.

    A finite factor is applied as it is. A missing one -- NaN, or never
    computed -- is 1: the flux is published uncorrected (Grey, 17 Nov,
    fluxit-147), where until then a NaN factor gave no flux at all. ``var`` is
    appended to ``missing`` when given, for ``_mark_uncorrected``.
    """
    val = _mag((scf.get(w_key) or {}).get(var))
    if val is not None and math.isfinite(val):
        return val
    if missing is not None:
        missing.append(var)
    return 1.0


def _mark_uncorrected(res, w_key: str, missing: list) -> None:
    """Say, per half-hour and once in the log, which fluxes went uncorrected.

    Each flux in ``missing`` gets the path ``uncorrected`` (the output's
    ``<FLUX>_SCF_PATH``) and keeps the reason the correction step gave
    (``<FLUX>_SCF_PATH_REASON``), or ``not_finite`` / ``not_computed`` when
    it gave none. The warning is once per flux and reason, per process.
    """
    if not missing:
        return
    scf_row = (getattr(res, "scf", None) or {}).get(w_key) or {}
    paths = getattr(res, "scf_path", None) or {}
    reasons = getattr(res, "scf_reason", None) or {}
    for var in missing:
        reason = (reasons.get(w_key) or {}).get(var)
        if not reason or (paths.get(w_key) or {}).get(var) != SCF_PATH_UNCORRECTED:
            reason = "not_finite" if var in scf_row else "not_computed"
        paths.setdefault(w_key, {})[var] = SCF_PATH_UNCORRECTED
        reasons.setdefault(w_key, {})[var] = reason
        key = (str(var).split("@", 1)[0], reason)
        if key not in _UNCORRECTED_WARNED:
            _UNCORRECTED_WARNED.add(key)
            logger.warning(
                "%s: no spectral correction factor (%s: %s). Its flux is "
                "published uncorrected, and every such half-hour reads "
                "'%s' in the flux's _SCF_PATH column.", var, reason,
                UNCORRECTED_REASONS.get(reason, reason), SCF_PATH_UNCORRECTED)
    res.scf_path = paths
    res.scf_reason = reasons


def _mag(val):
    """Extract magnitude from a Pint Quantity or return plain number."""
    if val is None:
        return None
    if hasattr(val, "magnitude"):
        return float(val.magnitude)
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _strip_pint(d: dict) -> dict:
    """Recursively strip Pint Quantities from a dict, keeping plain floats."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _strip_pint(v)
        else:
            m = _mag(v)
            out[k] = m if m is not None else v
    return out


def _parse_measure_type(alias: str) -> tuple[str | None, str | None]:
    return parse_species_form(alias)


def _instrument_path_type(md: dict, inst_handle: str) -> str:
    from fluxit.instruments import gas_path_type
    return gas_path_type(md, inst_handle)


def _allow_openpath_mr(md: dict, inst_handle: str) -> bool:
    from fluxit.instruments import allow_openpath_mr
    return allow_openpath_mr(md, inst_handle)


def _find_w_key(cv: dict, inst_handle: str) -> str | None:
    preferred = f"W@{inst_handle}" if inst_handle else "W"
    if preferred in cv:
        return preferred
    for k in cv.keys():
        if k.startswith("W@") and (not inst_handle or k.endswith(f"@{inst_handle}")):
            return k
    return None


def _cfg_flag(cfg: dict, key: str, default: bool = True) -> bool:
    val = cfg.get(key)
    return flag_on(val, default)


def _find_h2o_entry(matter: dict, preferred_inst_handle: str | None):
    """Find the H2O matter flux entry of ``preferred_inst_handle`` -- the
    station's primary H2O analyser (``RunContext.primary_h2o_ga``) where the
    WPL dilution term and the humidity correction of H ask -- else the first
    H2O entry, which is also the answer when no analyser is preferred.

    Returns (h2o_var_key, h2o_entry_dict) or (None, None).
    """
    best_key, best_entry = None, None
    for var, entry in matter.items():
        gas, _mtype = _parse_measure_type(str(var))
        if gas != "H2O":
            continue
        if not isinstance(entry, dict):
            continue
        inst_handle = var.split("@", 1)[1] if "@" in var else ""
        if preferred_inst_handle and inst_handle == preferred_inst_handle:
            return var, entry
        if best_key is None:
            best_key, best_entry = var, entry
    return best_key, best_entry


def _needs_wpl(measure_type: str, path_type: str, allow_openpath_mr: bool) -> bool:
    """Determine if WPL correction is needed for a given variable."""
    if measure_type == "MD":
        return True
    if measure_type == "MR":
        if path_type == "open" and allow_openpath_mr:
            return False
        if path_type == "open" and not allow_openpath_mr:
            # Open-path MR without explicit opt-in shouldn't reach here
            # (MD should have been preferred), but if it does, no WPL for MR.
            return False
        return False  # closed-path MR never needs WPL
    if measure_type == "MF":
        return False  # MF already used rho_wet as multiplier in raw stage
    return False


# ---------------------------------------------------------------------------
# Energy fluxes
# ---------------------------------------------------------------------------

def energy_fluxes_driver(cfg: Dict[str, Any], md: Dict[str, Any], res, stage: str = "raw",
                         primary_h2o_ga: str | None = None):
    """Compute sensible/latent heat fluxes (stage-aware). The humidity
    correction of H takes the water-vapour flux of ``primary_h2o_ga``, the
    analyser thermodynamics takes its water from, else the first one."""
    if stage not in {"raw", "humidity"}:
        return cfg, md, res

    cv = getattr(res, "cv", None)
    if not cv:
        return cfg, md, res

    sonic_id = getattr(res, "anemometer_id", "")
    if not sonic_id:
        return cfg, md, res

    w_key = _find_w_key(cv, sonic_id)
    if not w_key:
        return cfg, md, res
    t_key = f"T_SONIC@{sonic_id}"
    if t_key not in cv:
        return cfg, md, res

    fx = res.fx or {}
    scf = res.scf or {}
    td = res.td or {}

    energy = fx.setdefault("energy", {})
    rho_cp = td.get("RHO_CP")
    lam = td.get("LAMBDA")

    if stage == "raw":
        cov_wt = cv.get(w_key, {}).get(t_key)
        logger.debug("energy_flux cov_wt: w_key=%s t_key=%s cov_wt=%s (type=%s) rho_cp=%s",
                     w_key, t_key, _mag(cov_wt), type(cov_wt).__name__ if cov_wt is not None else 'None', _mag(rho_cp))
        if cov_wt is not None and rho_cp is not None:
            missing = [] if _spectral_correction_on(cfg, t_key) else None
            scf_val = _applied_scf(scf, w_key, t_key, missing)
            _mark_uncorrected(res, w_key, missing)
            cov_wt_mag = _mag(cov_wt)
            cov_wt_scf = cov_wt_mag * scf_val if cov_wt_mag is not None else None
            rho_cp_mag = _mag(rho_cp)
            H = rho_cp_mag * cov_wt_scf if (rho_cp_mag is not None and cov_wt_scf is not None) else None
            energy.setdefault("H", {})["raw"] = {
                "w": w_key,
                "t": t_key,
                "cov": cov_wt,
                "cov_scf": cov_wt_scf,
                "scf": scf_val,
                "raw": H,
            }

        matter = fx.get("matter", {})
        for var, entry in matter.items():
            gas, _mtype = _parse_measure_type(str(var))
            if gas != "H2O":
                continue
            raw_entry = entry.get("raw") if isinstance(entry, dict) else None
            if not raw_entry:
                continue
            f_h2o = raw_entry.get("raw_scf") or raw_entry.get("raw")
            if f_h2o is None:
                continue

            mw_h2o = MW.get("H2O")
            if mw_h2o is None:
                continue

            E = f_h2o * mw_h2o
            if lam is not None:
                LE = E * lam
            else:
                LE = None

            energy.setdefault(var, {})["raw"] = {
                "f_h2o": f_h2o,
                "E": E,
                "LE": LE,
                "ET": E,
            }

    elif stage == "humidity":
        _apply_humidity_correction(energy, fx, td, primary_h2o_ga)

    res.fx = fx
    return cfg, md, res


def _apply_humidity_correction(energy: dict, sonic_fx: dict, td_sonic: dict,
                               primary_h2o_ga: str | None = None):
    """Apply van Dijk et al. (2004) humidity correction to H, recompute LE from WPL-corrected H2O.

    The water-vapour flux is the primary H2O analyser's (``primary_h2o_ga``),
    else the first H2O entry: the analyser thermodynamics took q from.
    """
    H_entry = energy.get("H", {})
    H_raw_data = H_entry.get("raw")
    if not H_raw_data:
        return

    H_raw = H_raw_data.get("raw")
    if H_raw is None:
        return

    rho_cp = td_sonic.get("RHO_CP")
    T = td_sonic.get("TA")
    rho_air = td_sonic.get("RHO_AIR")
    lam = td_sonic.get("LAMBDA")

    # Find WPL-corrected H2O flux for the humidity correction term
    matter = sonic_fx.get("matter", {})
    h2o_var, h2o_entry = _find_h2o_entry(matter, primary_h2o_ga)

    H_corrected = H_raw
    cov_wq = None
    h2o_source = None

    if h2o_var and h2o_entry:
        # Use WPL-corrected H2O if available, otherwise raw
        wpl_data = h2o_entry.get("wpl")
        raw_data = h2o_entry.get("raw")
        if wpl_data and wpl_data.get("flux") is not None:
            f_h2o = wpl_data["flux"]
            # ":wpl" only where the density correction was applied. A
            # mixing-ratio (closed-path) water flux passes through this entry
            # uncorrected ("skipped"), and then the raw flux is what forms
            # w'q'; the output's H_HUMCORR_H2O_SOURCE says which.
            h2o_source = f"{h2o_var}:{'raw' if wpl_data.get('skipped') else 'wpl'}"
        elif raw_data:
            f_h2o = raw_data.get("raw_scf") or raw_data.get("raw")
            h2o_source = f"{h2o_var}:raw"
        else:
            f_h2o = None
        f_h2o_mag = _mag(f_h2o)
        if f_h2o_mag is not None and not math.isfinite(f_h2o_mag):
            # An unknown water-vapour flux (the analyser's NaN outage) is a
            # missing one: H keeps its uncorrected value, as EddyPro's does
            # when its E is missing (fluxes23_rp.f90:158-169), rather than
            # turn NaN beside a complete sonic record (task 079).
            f_h2o, h2o_source = None, None
        q_known = _mag(td_sonic.get("Q"))
        if f_h2o is not None and q_known is not None and not (
                math.isfinite(q_known) and q_known >= 0.0):
            # An unknown specific humidity -- the slot's H2O mean was NaN or
            # at or below zero, so thermodynamics took dry air -- leaves H
            # uncorrected beside a known water flux, as EddyPro's condition
            # Ambient%Q >= 0 does (fluxes23_rp.f90:158-169), rather than turn
            # it NaN through (1 + 0.51 q) (task 082).
            f_h2o, h2o_source = None, None

        if f_h2o is not None and rho_air is not None:
            # cov(w, q) = E / rho_air where E = f_h2o * MW_h2o [kg m-2 s-1]
            E_mass = f_h2o * MW["H2O"]
            cov_wq = E_mass / rho_air

    if cov_wq is not None and rho_cp is not None and T is not None:
        # Kaimal & Gaynor (1991): the sonic reports Ts = T(1 + 0.51 q), so
        #   w'Ts' = (1 + 0.51 q̄) w'T' + 0.51 T̄ w'q'
        #   ⇒ w'T' = [ w'Ts' − 0.51 T̄ w'q' ] / (1 + 0.51 q̄).
        # Each covariance already carries its OWN spectral correction (the sonic
        # factor on H_raw, the water factor on cov_wq) — that is the numerator,
        # kept as-is. What was missing is the (1 + 0.51 q̄) denominator, without
        # which H is systematically ~0.35 % too high (up to ~1 % at humid sites).
        # T̄ is AMBIENT temperature (TA), from differentiating T(1+0.51q) w.r.t.
        # q. EddyPro's extra −ρcp·0.51·Q̄·cov(w,ts) term is just the first-order
        # expansion of this denominator, so the division supersedes it.
        q_bar = _mag(td_sonic.get("Q"))
        denom = (1.0 + 0.51 * q_bar) if (q_bar is not None) else 1.0
        H_corrected = (H_raw - rho_cp * 0.51 * T * cov_wq) / denom

    energy.setdefault("H", {})["humidity"] = {
        "raw": H_corrected,
        "cov_wq": cov_wq,
        "h2o_source": h2o_source,
    }

    # Recompute LE from WPL-corrected H2O
    for var, entry in matter.items():
        gas, _mtype = _parse_measure_type(str(var))
        if gas != "H2O":
            continue
        if not isinstance(entry, dict):
            continue

        wpl_data = entry.get("wpl")
        raw_data = entry.get("raw")

        if wpl_data and wpl_data.get("flux") is not None:
            f_h2o = wpl_data["flux"]
            source = "wpl"
        elif raw_data:
            f_h2o = raw_data.get("raw_scf") or raw_data.get("raw")
            source = "raw"
        else:
            continue

        if f_h2o is None:
            continue

        mw_h2o = MW["H2O"]
        E = f_h2o * mw_h2o
        LE = E * lam if lam is not None else None

        energy.setdefault(var, {})["humidity"] = {
            "f_h2o": f_h2o,
            "E": E,
            "LE": LE,
            "ET": E,
            "source": source,
        }


# ---------------------------------------------------------------------------
# Momentum fluxes
# ---------------------------------------------------------------------------

def momentum_fluxes_driver(cfg: Dict[str, Any], md: Dict[str, Any], res):
    """Compute momentum fluxes."""
    cv = getattr(res, "cv", None)
    if not cv:
        return cfg, md, res

    sonic_id = getattr(res, "anemometer_id", "")
    if not sonic_id:
        return cfg, md, res

    w_key = _find_w_key(cv, sonic_id)
    if not w_key:
        return cfg, md, res

    u_key = f"U@{sonic_id}"
    v_key = f"V@{sonic_id}"
    if w_key not in cv or u_key not in cv or v_key not in cv:
        return cfg, md, res

    cov_wu = cv.get(w_key, {}).get(u_key)
    cov_wv = cv.get(w_key, {}).get(v_key)
    if cov_wu is None or cov_wv is None:
        return cfg, md, res

    scf = res.scf or {}
    td = res.td or {}

    # TAU's factor is the one computed for w'u'; no method computes one for
    # w'v' (zero after a double rotation), which takes 1 without a mark.
    missing = [] if _spectral_correction_on(cfg, u_key) else None
    scf_wu = _applied_scf(scf, w_key, u_key, missing)
    scf_wv = _applied_scf(scf, w_key, v_key)
    _mark_uncorrected(res, w_key, missing)
    cov_wu_mag = _mag(cov_wu)
    cov_wv_mag = _mag(cov_wv)
    cov_wu_scf = cov_wu_mag * scf_wu if cov_wu_mag is not None else None
    cov_wv_scf = cov_wv_mag * scf_wv if cov_wv_mag is not None else None

    ustar = (cov_wu_scf ** 2 + cov_wv_scf ** 2) ** 0.25 if (cov_wu_scf is not None and cov_wv_scf is not None) else None
    rho_air = _mag(td.get("RHO_AIR"))
    tau = None
    if rho_air is not None and ustar is not None:
        sign = -1 if cov_wu_scf < 0 else 1
        tau = sign * rho_air * (ustar ** 2)

    tu = res.tu or {}
    tu["raw"] = {
        "w": w_key,
        "u": u_key,
        "v": v_key,
        "cov_wu": cov_wu,
        "cov_wv": cov_wv,
        "cov_wu_scf": cov_wu_scf,
        "cov_wv_scf": cov_wv_scf,
        "ustar": ustar,
        "tau": tau,
    }

    res.tu = tu
    return cfg, md, res


# ---------------------------------------------------------------------------
# Matter fluxes (raw + WPL)
# ---------------------------------------------------------------------------

def matter_fluxes_driver(cfg: Dict[str, Any], md: Dict[str, Any], res, stage: str = "raw",
                         primary_h2o_ga: str | None = None):
    """
    Compute gas fluxes.

    Stages:
      "raw"      – uncorrected fluxes from covariances + spectral correction factors
      "wpl_h2o"  – WPL density correction for H2O only (uses raw H)
      "wpl"      – WPL density correction for all other gases (uses corrected H & LE)

    ``primary_h2o_ga`` is the station's primary H2O analyser: the "wpl"
    stage's dilution term takes its water-vapour flux where a gas's own
    analyser has none.
    """
    cv = getattr(res, "cv", None)
    if not cv:
        return cfg, md, res

    sonic_id = getattr(res, "anemometer_id", "")
    if not sonic_id:
        return cfg, md, res

    w_key = _find_w_key(cv, sonic_id)
    if not w_key:
        return cfg, md, res
    w_row = cv.get(w_key, {})
    if not isinstance(w_row, dict):
        return cfg, md, res

    fx = res.fx or {}
    scf = res.scf or {}
    td = res.td or {}
    st = res.st or {}

    wpl_enabled = _cfg_flag(cfg, "flux_computation.compensate_density_fluctuations",
                            default=flag_on(DEFAULT_DENSITY_CORRECTION))

    matter = fx.setdefault("matter", {})

    if stage == "raw":
        missing: list = []
        _matter_raw(matter, w_row, w_key, scf, td, md, missing,
                    corrected=lambda var: _spectral_correction_on(cfg, var))
        _mark_uncorrected(res, w_key, missing)

    elif stage in {"wpl_h2o", "wpl_h2o_iter", "wpl"} and wpl_enabled:
        energy = fx.get("energy", {})
        _matter_wpl(matter, td, st, energy, stage, primary_h2o_ga)

    res.fx = fx
    return cfg, md, res


_LEFT_OUT_WARNED: set[tuple[str, str]] = set()


def closed_path_left_out(gases, md: dict) -> dict[str, str]:
    """The gas columns among ``gases`` whose flux is not computed because a
    closed-path analyser gives them only as a molar density: ``{column:
    reason}``, the reason in words.

    The first raw step turns such a gas into a mixing ratio with the
    analyser's cell temperature and pressure (``convert_gas_mf_to_mr``); one
    that reaches the fluxes still a molar density is one it could not
    convert (the cell units are undeclared, or the cell columns are not in
    the data). Its flux is not computed: the open-path treatment, ambient
    WPL, is wrong for a closed path, whose cell damps the temperature
    fluctuations those terms correct for (task fluxit-246; metadata
    validation's ``closed-path-cell-units-missing``). A molar density beside
    a mixing ratio or mole fraction of the same gas on the same analyser is
    not the one its flux is computed from, and is not listed.
    """
    from fluxit.steps.raw.convert_gas_mf_to_mr import (
        cell_units_undeclared,
        molar_density_only_species,
    )
    forms: dict[str, dict[str, dict[str, str]]] = {}   # handle -> species -> form -> col
    for var in gases:
        gas, mtype = _parse_measure_type(str(var))
        if not gas or not mtype or "@" not in str(var):
            continue
        forms.setdefault(str(var).split("@", 1)[1], {}).setdefault(gas, {})[mtype] = str(var)
    out: dict[str, str] = {}
    for handle, by_species in forms.items():
        if _instrument_path_type(md, handle) != "closed":
            continue
        species = molar_density_only_species(by_species)
        if not species:
            continue
        undeclared = cell_units_undeclared(md, handle)
        why = (f"{' and '.join(undeclared)} declare{'s' if len(undeclared) == 1 else ''} "
               "no source_units" if undeclared else
               f"T_CELL@{handle} and PRESS_CELL@{handle} are not both in the data")
        for sp in species:
            out[by_species[sp]["MD"]] = (
                f"{sp} is logged only as a molar density on the closed-path analyser "
                f"{handle}, and {why}: it cannot be made a mixing ratio, and the "
                "open-path treatment does not apply to a closed path")
    return out


def _leave_out(matter: dict, var: str, reason: str) -> None:
    """Record that ``var``'s flux is not computed, and why
    (:func:`closed_path_left_out`); warned once per gas and reason."""
    matter[var] = {"left_out": {"reason": reason}}
    key = (str(var).split("@", 1)[0], reason)
    if key not in _LEFT_OUT_WARNED:
        _LEFT_OUT_WARNED.add(key)
        logger.warning("%s: no flux. %s.", var, reason[0].upper() + reason[1:])


def _matter_raw(matter: dict, w_row: dict, w_key: str, scf: dict, td_sonic: dict, md: dict,
                missing: list | None = None, corrected=None):
    """Compute raw (uncorrected) matter fluxes from covariances.

    ``missing`` collects the gases whose spectral correction factor is
    missing (``_applied_scf``); they take 1. Only a gas ``corrected(var)``
    says is to be corrected is collected (every gas without ``corrected``):
    a gas whose method is off has no factor and is not marked. A gas
    :func:`closed_path_left_out` lists gets no flux, only its reason.
    """
    left_out = closed_path_left_out(w_row, md)
    for var, cov_val in w_row.items():
        gas, mtype = _parse_measure_type(str(var))
        if not gas or not mtype:
            continue
        if var in left_out:
            _leave_out(matter, var, left_out[var])
            continue
        inst_handle = var.split("@", 1)[1] if "@" in var else ""
        path_type = _instrument_path_type(md, inst_handle)
        allow_op_mr = _allow_openpath_mr(md, inst_handle)

        on = corrected is None or corrected(var)
        scf_val = _applied_scf(scf, w_key, var, missing if on else None)

        cov_scf = cov_val * scf_val

        # Mass forms convert to their molar counterpart through the molar
        # mass, exactly. Without these branches rho_key stayed None for a
        # mass-reporting analyser and the flux came out None: the gas
        # vanished from the output with nothing said.
        mass_factor = 1.0
        mtype_eff = mtype
        if mtype in ("MMR", "MMF", "MMD"):
            mm = species_molar_mass(gas) if gas else None
            if mm is None:
                logger.warning(
                    "%s is reported as a mass form (%s) and %r has no "
                    "molar_mass in species.ini, so its flux cannot be "
                    "computed.", var, mtype, gas)
                continue
            mm_kg = float(mm) * 1e-3            # registry is g/mol
            if mtype == "MMD":                  # kg/m3 -> mol/m3
                mass_factor = 1.0 / mm_kg
                mtype_eff = "MD"
            elif mtype == "MMR":                # kg/kg of DRY air -> mol/mol
                mass_factor = MW["AIR"] / mm_kg
                mtype_eff = "MR"
            else:                               # MMF: per unit MOIST air
                # The moist-air molar mass depends on humidity, so this is
                # not a constant factor. Refusing is the honest answer until
                # the slot's water content is threaded in here.
                logger.warning(
                    "%s is reported as a mass fraction (per moist air). "
                    "Converting it needs the slot's moist-air molar mass, "
                    "which this step does not have, so no flux is computed "
                    "for it.", var)
                continue

        rho_key = None
        if mtype_eff == "MR":
            rho_key = "RHO_DRY"
        elif mtype_eff == "MF":
            rho_key = "RHO_WET"

        rho_val = td_sonic.get(rho_key) if rho_key else None
        # Use magnitudes to avoid Pint registry clashes
        rho_mag = _mag(rho_val) if rho_val is not None else None
        cov_mag = _mag(cov_val) if cov_val is not None else None
        cov_scf_mag = _mag(cov_scf) if cov_scf is not None else None
        raw = (cov_val if mtype_eff == "MD" else
               (rho_mag * cov_mag if rho_mag is not None and cov_mag is not None else None))
        raw_scf = (cov_scf if mtype_eff == "MD" else
                   (rho_mag * cov_scf_mag if rho_mag is not None and cov_scf_mag is not None else None))
        if mass_factor != 1.0:
            raw = None if raw is None else _mag(raw) * mass_factor
            raw_scf = None if raw_scf is None else _mag(raw_scf) * mass_factor

        entry = matter.setdefault(var, {})
        entry["raw"] = {
            "w": w_key,
            # The type the later stages reason about is the one the flux is
            # now expressed in. Storing the reported type here made the WPL
            # stage skip a converted mass density entirely.
            "measure_type": mtype_eff,
            "reported_measure_type": mtype,
            "mass_factor": mass_factor,
            "path_type": path_type,
            "allow_openpath_mr": allow_op_mr,
            "cov": cov_val,
            "cov_scf": cov_scf,
            "scf": scf_val,
            "raw": raw,
            "raw_scf": raw_scf,
        }


_WPL_REFUSALS_WARNED: set[tuple[str, str]] = set()


def _refuse_wpl(entry: dict, var: str, reason: str) -> None:
    """Record that a flux needing WPL could not be corrected.

    The uncorrected molar-density flux is not the flux. When a WPL input was
    missing this stage used to skip the gas, and ``run._final_fx_value`` fell
    back to the raw value and published it as FC (FH2O, ...), silently. The
    uncorrected flux stays available as ``<FLUX>_UNCORR``.
    """
    entry["wpl"] = {"flux": None, "skipped": True, "refused": True,
                    "reason": reason}
    key = (str(var).split("@", 1)[0], reason)
    if key not in _WPL_REFUSALS_WARNED:
        _WPL_REFUSALS_WARNED.add(key)
        logger.warning(
            "%s: no flux. It is measured as a molar density and needs the WPL "
            "correction, but %s; the uncorrected flux is written as *_UNCORR "
            "only.", var, reason)


# The stages that correct the water flux: the first pass with the raw H, the
# iterating pass with the humidity-corrected H (fluxes_driver).
_H2O_STAGES = {"wpl_h2o", "wpl_h2o_iter"}

#: Which WPL terms a corrected flux carries: ``entry["wpl"]["terms"]`` and the
#: output's ``<FLUX>_WPL_TERMS``. Both terms is the textbook correction; the
#: thermal term alone is EddyPro's open-path branch for a gas whose dilution
#: term cannot be formed (fluxes23_rp.f90, Level 2 co2, ch4 and gas4).
WPL_TERMS_FULL = "dilution+thermal"
WPL_TERMS_THERMAL = "thermal"


def _known(value) -> bool:
    return value is not None and math.isfinite(value)


def _refuse_if_wpl_needed(entry: dict, var: str, stage: str, reason: str) -> None:
    raw_data = entry.get("raw") if isinstance(entry, dict) else None
    if not raw_data:
        return
    gas, _mtype = _parse_measure_type(str(var))
    if not gas or (stage in _H2O_STAGES) != (gas == "H2O"):
        return
    if _needs_wpl(raw_data.get("measure_type", ""), raw_data.get("path_type", ""),
                  raw_data.get("allow_openpath_mr", False)):
        _refuse_wpl(entry, var, reason)


def _matter_wpl(matter: dict, td_sonic: dict, st: dict, energy: dict, stage: str,
                primary_h2o_ga: str | None = None):
    """Apply WPL density correction to matter fluxes.

    stage == "wpl_h2o":      correct H2O only, with the raw H (the first pass)
    stage == "wpl_h2o_iter": correct H2O again, with the humidity-corrected H (the loop)
    stage == "wpl":          correct all other gases (using humidity-corrected H and WPL-corrected H2O)

    All arithmetic is in SI magnitudes, the convention of this module: the
    raw fluxes are stored as magnitudes (see ``matter_fluxes_driver``) while
    thermodynamics and the statistics hand over Pint quantities. Mixing the
    two raised ``DimensionalityError`` on every open-path slot (US-Jo3,
    2026-09-10); closed-path sites never reach this code, which is why no
    test had caught it.
    """
    T = _mag(td_sonic.get("TA"))
    rho_cp = _mag(td_sonic.get("RHO_CP"))
    rho_dry = _mag(td_sonic.get("RHO_DRY"))
    sigma = _mag(td_sonic.get("SIGMA"))
    rho_w = _mag(td_sonic.get("RHO_W"))

    if T is None or rho_cp is None or rho_dry is None:
        for var, entry in matter.items():
            _refuse_if_wpl_needed(entry, var, stage,
                                  "the air temperature, volumetric heat capacity "
                                  "or dry-air density is missing")
        return

    # Determine which H to use: the raw sonic heat flux on the first pass, the
    # humidity-corrected one afterwards (the two corrections need each other;
    # fluxes_driver iterates them to their joint solution).
    if stage == "wpl_h2o":
        H = _mag(_get_H_value(energy, "raw"))
    else:
        H = _mag(_get_H_value(energy, "humidity") or _get_H_value(energy, "raw"))

    # For non-H2O gases, we need the H2O flux (E in kg m-2 s-1): the
    # station's primary H2O analyser's where a gas's own has none, else the
    # first water entry (fluxit-222; it took the first one always).
    E_h2o = None
    h2o_source_var = None
    if stage == "wpl":
        h2o_var, h2o_entry = _find_h2o_entry(matter, primary_h2o_ga)
        if h2o_var and h2o_entry:
            wpl_data = h2o_entry.get("wpl")
            if wpl_data and wpl_data.get("flux") is not None:
                E_h2o = _mag(wpl_data["flux"]) * MW["H2O"]
                h2o_source_var = h2o_var

    for var, entry in matter.items():
        if not isinstance(entry, dict):
            continue
        raw_data = entry.get("raw")
        if not raw_data:
            continue

        gas, _mtype = _parse_measure_type(str(var))
        if not gas:
            continue

        measure_type = raw_data.get("measure_type", "")
        path_type = raw_data.get("path_type", "")
        allow_op_mr = raw_data.get("allow_openpath_mr", False)

        # Filter by stage
        is_h2o = (gas == "H2O")
        if stage in _H2O_STAGES and not is_h2o:
            continue
        if stage == "wpl" and is_h2o:
            continue

        if not _needs_wpl(measure_type, path_type, allow_op_mr):
            entry["wpl"] = {
                "flux": raw_data.get("raw_scf") or raw_data.get("raw"),
                "skipped": True,
                "reason": f"no_wpl_{measure_type}",
            }
            continue

        # WPL applies only to MD
        F_raw = _mag(raw_data.get("raw_scf") or raw_data.get("raw"))
        if F_raw is None or H is None:
            _refuse_wpl(entry, var, "the sensible heat flux is missing"
                        if H is None else "its raw flux is missing")
            continue

        # Mean molar density of the gas [mol m-3]. A column reported in a
        # mass form carries a mass density here, and both WPL terms below
        # are molar, so it takes the same conversion the flux took.
        mean_c = _mag(st.get(var))
        if mean_c is None:
            _refuse_wpl(entry, var, "its mean molar density is missing")
            continue
        mean_c *= float(raw_data.get("mass_factor") or 1.0)

        # Thermal expansion term: (mean_c / T) * (H / rho_cp)
        thermal_term = (mean_c / T) * (H / rho_cp)

        if is_h2o:
            # H2O self-referencing WPL, Webb et al. (1980) eq. 25 in molar form:
            # E = (1 + mu * sigma) * [F_raw + (rho_w / (M_w T)) * (H / rho_cp)]
            # F_raw is the molar covariance flux [mol m-2 s-1]; the thermal
            # term uses the mean water-vapour mass density. The factor
            # multiplies both terms (EddyPro fluxes23_rp.f90, Level 2 E);
            # until 2026-09-13 it multiplied only the first.
            if sigma is None:
                _refuse_wpl(entry, var, "the water-vapour to dry-air density "
                            "ratio is missing")
                continue
            dilution_factor = 1.0 + MU * sigma
            # Thermal term uses mean water vapor mass density [kg m-3]
            if rho_w is not None:
                thermal_h2o = (rho_w / (MW["H2O"] * T)) * (H / rho_cp)
            else:
                thermal_h2o = thermal_term
            F_wpl = dilution_factor * (F_raw + thermal_h2o)
            entry["wpl"] = {
                "flux": F_wpl,
                "F_raw": F_raw,
                "dilution_factor": dilution_factor,
                "thermal_term": thermal_h2o,
                "H_used": H,
                "skipped": False,
                "terms": WPL_TERMS_FULL,
            }
        else:
            # Generic gas WPL, Webb et al. (1980) eq. 24 written with the
            # corrected water flux. In mass units eq. 24 reads
            #   F_c = cov + mu (rho_c/rho_d) cov_v + (1 + mu sigma) (rho_c/T) w'T'
            # with cov_v the RAW vapour covariance. Substituting cov_v from
            # eq. 25, E = (1 + mu sigma) [cov_v + (rho_v/T) w'T'], and going
            # to molar quantities (mu cancels, rho_v/rho_d = mu sigma) gives
            #   F_c = F_raw + (c / n_d) * E_mol / (1 + mu sigma) + (c / T) (H / rho_cp)
            # which is EddyPro's open-path form (fluxes23_rp.f90, Level 2
            # co2). Until 2026-09-13 the dilution term carried an extra mu and
            # no 1/(1 + mu sigma): 1.6x too large.
            inst_handle = var.split("@", 1)[1] if "@" in var else ""

            # Try analyzer-local H2O first, then fall back to generic
            local_E, local_source = _get_local_E(matter, inst_handle)
            if local_E is not None:
                E_used = _mag(local_E)
                e_source = local_source
            elif E_h2o is not None:
                E_used = E_h2o
                e_source = h2o_source_var
            else:
                E_used, e_source = None, None

            if path_type == "open" and not (_known(sigma) and _known(E_used)):
                # EddyPro's open-path cascade (fluxes23_rp.f90:419-439 for
                # co2, 620-636 for ch4, 795-813 for gas4): without sigma or
                # the water-vapour flux the dilution term cannot be formed,
                # and the gas keeps the thermal term alone,
                #   F = F_raw + (c / T) (H / rho_cp),
                # where H2O, E and LE are lost. EddyPro's Burba terms join H
                # there; fluxit has none (BURBA_METHOD 0), as in both terms.
                # A slot of unknown humidity -- computed with dry air since
                # tasks 079 and 082, sigma NaN, the water flux missing -- gave
                # every open-path gas NaN until task 084.
                entry["wpl"] = {
                    "flux": F_raw + thermal_term,
                    "F_raw": F_raw,
                    "dilution_term": None,
                    "thermal_term": thermal_term,
                    "H_used": H,
                    "E_h2o_used": None,
                    "h2o_source": None,
                    "skipped": False,
                    "terms": WPL_TERMS_THERMAL,
                    "reason": ("the water-vapour to dry-air density ratio is "
                               "unknown" if not _known(sigma) else
                               "no water-vapour flux is available for its "
                               "dilution term"),
                }
                continue
            if sigma is None:
                _refuse_wpl(entry, var, "the water-vapour to dry-air density "
                            "ratio is missing")
                continue
            if E_used is None:
                _refuse_wpl(entry, var, "no water-vapour flux is available "
                            "for its dilution term")
                continue

            # Dilution term in molar form: (mean_c / n_dry) * E_mol / (1 + mu sigma).
            # E_used is the WPL-corrected mass flux [kg m-2 s-1]; rho_dry is
            # the dry-air MOLAR density [mol m-3] (thermodynamics RHO_DRY).
            F_h2o_molar = E_used / MW["H2O"]
            dilution_term = (mean_c / rho_dry) * F_h2o_molar / (1.0 + MU * sigma)

            F_wpl = F_raw + dilution_term + thermal_term
            entry["wpl"] = {
                "flux": F_wpl,
                "F_raw": F_raw,
                "dilution_term": dilution_term,
                "thermal_term": thermal_term,
                "H_used": H,
                "E_h2o_used": E_used,
                "h2o_source": e_source,
                "skipped": False,
                "terms": WPL_TERMS_FULL,
            }


def _get_H_value(energy: dict, stage: str):
    """Extract H value from the energy dict for a given stage."""
    H_entry = energy.get("H", {})
    stage_data = H_entry.get(stage)
    if isinstance(stage_data, dict):
        return stage_data.get("raw")
    return None


def _get_local_E(matter: dict, inst_handle: str):
    """Get WPL-corrected H2O mass flux from the same analyzer, if available.

    Returns (E_mass [kg m-2 s-1], source_var) or (None, None).
    """
    for var, entry in matter.items():
        gas, _mtype = _parse_measure_type(str(var))
        if gas != "H2O":
            continue
        if not isinstance(entry, dict):
            continue
        var_inst = var.split("@", 1)[1] if "@" in var else ""
        if inst_handle and var_inst != inst_handle:
            continue
        wpl_data = entry.get("wpl")
        if wpl_data and wpl_data.get("flux") is not None:
            return wpl_data["flux"] * MW["H2O"], var
        raw_data = entry.get("raw")
        if raw_data:
            f = raw_data.get("raw_scf") or raw_data.get("raw")
            if f is not None:
                return f * MW["H2O"], var
    return None, None


def _published_e_and_h(fx: dict, primary_h2o_ga: str | None = None
                       ) -> tuple[float | None, float | None]:
    matter = fx.get("matter", {})
    energy = fx.get("energy", {})
    _var, entry = _find_h2o_entry(matter, primary_h2o_ga)
    wpl = entry.get("wpl") if isinstance(entry, dict) else None
    e = _mag(wpl.get("flux")) if isinstance(wpl, dict) else None
    h = _mag(_get_H_value(energy, "humidity"))
    return e, h


def h2o_humidity_fixed_point(fx: dict, td: dict, st: dict, *,
                             max_iter: int = 8, tol: float = 1e-9,
                             primary_h2o_ga: str | None = None) -> int:
    """Iterate the water flux and the sonic humidity correction to their joint solution.

    Open path: the Webb correction of the water flux E needs the sensible heat
    flux H, and the humidity correction of H (van Dijk et al. 2004) needs E. One pass
    from either end is not the answer: EddyPro takes it from the raw E, FluxIT
    took it from the raw H (EP_DIFFERENCES.md section 15, 0.2 to 1.6 % of E
    across the 2026-09 campaign). Each pass shrinks the residual by about half
    the specific humidity, so 1e-9 takes four to six. Returns the number of
    extra passes made; nothing is done when either flux is missing (no WPL,
    closed path). E is the primary H2O analyser's (``primary_h2o_ga``), the
    one the humidity correction takes.
    """
    matter = fx.get("matter", {})
    energy = fx.get("energy", {})
    e_prev, h_prev = _published_e_and_h(fx, primary_h2o_ga)
    if e_prev is None or h_prev is None:
        return 0
    passes = 0
    for _ in range(max_iter):
        _matter_wpl(matter, td, st, energy, "wpl_h2o_iter", primary_h2o_ga)
        _apply_humidity_correction(energy, fx, td, primary_h2o_ga)
        passes += 1
        e_new, h_new = _published_e_and_h(fx, primary_h2o_ga)
        if e_new is None or h_new is None:
            break
        de = abs(e_new - e_prev) / max(abs(e_new), 1e-12)
        dh = abs(h_new - h_prev) / max(abs(h_new), 1e-12)
        e_prev, h_prev = e_new, h_new
        if de < tol and dh < tol:
            break
    h_entry = energy.get("H", {}).get("humidity")
    if isinstance(h_entry, dict):
        h_entry["passes"] = passes
    return passes


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

def fluxes_driver(cfg: Dict[str, Any], md: Dict[str, Any], res,
                  primary_h2o_ga: str | None = None):
    """Wrapper driver for all flux categories.

    ``primary_h2o_ga`` is the station's primary H2O analyser
    (``RunContext.primary_h2o_ga``: ``output.primary_h2o_gas_analyzer``,
    else a closed path, else the first), the one thermodynamics takes its
    water from. The humidity correction of H and the WPL dilution term of a
    gas whose own analyser has no water take its water-vapour flux; without
    one, the first water entry.

    Ordering ensures CO2/CH4/etc. WPL uses fully-corrected H and LE:
      1. raw matter fluxes
      2. raw energy fluxes (H, LE from raw H2O)
      3. WPL for H2O only (uses raw H)
      4. humidity correction on H + recompute LE from WPL-corrected H2O
      4b. 3 and 4 again, with the corrected H, until E and H stop moving
          (h2o_humidity_fixed_point, a handful of passes): the two corrections
          need each other
      5. WPL for other gases (uses corrected H and WPL-corrected H2O)
      6. momentum fluxes
    """
    # Strip Pint Quantities to avoid cross-registry clashes.
    # All downstream flux math uses plain floats.
    res.cv = _strip_pint(res.cv or {})
    res.td = _strip_pint(res.td or {})

    cfg, md, res = matter_fluxes_driver(cfg, md, res, stage="raw")
    cfg, md, res = energy_fluxes_driver(cfg, md, res, stage="raw")
    cfg, md, res = matter_fluxes_driver(cfg, md, res, stage="wpl_h2o")
    cfg, md, res = energy_fluxes_driver(cfg, md, res, stage="humidity",
                                        primary_h2o_ga=primary_h2o_ga)
    h2o_humidity_fixed_point(res.fx or {}, res.td or {}, res.st or {},
                             primary_h2o_ga=primary_h2o_ga)
    cfg, md, res = matter_fluxes_driver(cfg, md, res, stage="wpl",
                                        primary_h2o_ga=primary_h2o_ga)
    cfg, md, res = momentum_fluxes_driver(cfg, md, res)

    # Transport by the mean flow, separated from transport by turbulence
    # (Kowalski et al. 2021). Computed from the fluxes just published, so the
    # two parts sum to them exactly and nothing above changes; omitted for a
    # slot whose evaporation or air density does not resolve.
    from fluxit.steps.flux.stefan_partition import partition_fluxes
    parts = partition_fluxes(md, res, cfg)
    if parts:
        (res.fx or {}).setdefault("partition", {}).update(parts)
    return cfg, md, res

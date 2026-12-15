"""Micrometeorology parameters derived from statistics and thermodynamics.

Computes turbulence and stability parameters needed by spectral corrections
and flux quality assessment.  Called twice in the pipeline:

1. **Pass 1** (before spectral corrections): preliminary estimates from
   uncorrected covariances.
2. **Pass 2** (after fluxes): final estimates from corrected fluxes.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict

from fluxit.constants import RD

logger = logging.getLogger("fluxit")

# von Kármán constant
VK = 0.4

# Gravitational acceleration [m/s²]
G = 9.80665


def _mag(val) -> float | None:
    """Extract magnitude from a Pint Quantity or plain number."""
    if val is None:
        return None
    if hasattr(val, "magnitude"):
        return float(val.magnitude)
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _get_z(md: dict, sa_id: str) -> float | None:
    """Read measurement height for a sonic from pre-resolved ``md["z"]``."""
    z_map = md.get("z")
    if isinstance(z_map, dict):
        return z_map.get(sa_id)
    return None


def _get_d(md: dict) -> float:
    """Read displacement height from pre-resolved ``md["d"]``."""
    d = md.get("d")
    if d is not None:
        try:
            return float(d)
        except (ValueError, TypeError):
            pass
    return 0.0


def compute_micromet(md: dict, res, sa_id: str, pass_num: int = 1) -> dict[str, Any]:
    """Compute micrometeorological parameters.

    Uses covariances from ``res.cv`` and thermodynamic quantities from
    ``res.td``.  Returns a dict to be stored in ``res.tu`` (turbulence).

    Parameters computed:
        USTAR       friction velocity [m/s]
        L           Obukhov length [m]
        ZL          stability parameter z/L [dimensionless]
        WS          mean horizontal wind speed [m/s]
        SIGMA_W     standard deviation of vertical wind [m/s]
    """
    tu: dict[str, Any] = {}
    cv = res.cv or {}
    st = res.st or {}
    td = res.td or {}

    # ── Measurement geometry ──
    z = _get_z(md, sa_id)
    d = _get_d(md)
    if z is None or z <= d:
        logger.debug("micromet: invalid z=%s d=%s; skipping.", z, d)
        return tu
    z_eff = z - d  # effective height above displacement plane

    tu["Z_EFF"] = z_eff

    # ── Find W covariances ──
    # cv is a nested dict: cv[row_key][col_key] = value
    w_key = f"W@{sa_id}" if sa_id else "W"
    u_key = f"U@{sa_id}" if sa_id else "U"
    v_key = f"V@{sa_id}" if sa_id else "V"

    w_row = cv.get(w_key, {})
    if not isinstance(w_row, dict):
        w_row = {}

    # Friction velocity: u* = (cov(u,w)^2 + cov(v,w)^2)^0.25
    cov_uw = _mag(w_row.get(u_key))
    cov_vw = _mag(w_row.get(v_key))

    if cov_uw is not None:
        uw2 = cov_uw**2
        vw2 = cov_vw**2 if cov_vw is not None else 0.0
        ustar = (uw2 + vw2) ** 0.25
        tu["USTAR"] = ustar
    else:
        ustar = None

    # Pass 2 runs after the momentum flux, whose u* is built from the
    # spectrally corrected covariances (fluxes.momentum_fluxes: res.tu["raw"]
    # ["ustar"]). That is the friction velocity of the corrected run --
    # EddyPro's Fluxes1 multiplies u* by sqrt(BPCF(w,u)) and carries it into
    # the final L (Fluxes23) and the output USTAR -- and it keeps USTAR,
    # TAU = rho u*^2 and USTAR_UNCORR = USTAR / sqrt(TAU_SCF) consistent.
    # Pass 1 (before any correction) keeps the uncorrected u*, as EddyPro's
    # Fluxes0 does. Gated on the pass, not on presence: a reused slot's
    # cached tu still holds the previous run's momentum entry.
    if pass_num >= 2:
        mom = (res.tu or {}).get("raw")
        ustar_corr = _mag(mom.get("ustar")) if isinstance(mom, dict) else None
        if ustar_corr is not None and math.isfinite(ustar_corr) and ustar_corr > 0:
            ustar = ustar_corr
            tu["USTAR"] = ustar

    # ── Sensible heat flux covariance: cov(w, T_sonic) ──
    t_key = f"T_SONIC@{sa_id}" if sa_id else "T_SONIC"
    cov_wt = _mag(w_row.get(t_key))

    # ── Mean wind speed ──
    u_mean = _mag(st.get(f"U@{sa_id}") or st.get("U"))
    v_mean = _mag(st.get(f"V@{sa_id}") or st.get("V"))
    if u_mean is not None and v_mean is not None:
        ws = math.sqrt(u_mean**2 + v_mean**2)
        tu["WS"] = ws
    elif u_mean is not None:
        tu["WS"] = abs(u_mean)

    # ── Wind direction ──
    # WD is computed by the dedicated compute_wind_direction driver
    # in the raw phase (angular average of per-sample directions + north_offset).
    # It is already in res.tu["WD"] — nothing to do here.

    # ── Sigma_w ──
    # The statistics write a science variable's standard deviation as
    # ``<mean's key>_STD`` (``steps/stats/statistics.py``), so the sonic's is
    # ``W@<sa>_STD``. It was looked up as ``W_STD@<sa>``, then ``W_STD``,
    # which nothing writes, and SIGMA_W was never set (fluxit-220).
    sigma_w = _mag(st.get(f"{w_key}_STD"))
    if sigma_w is not None:
        tu["SIGMA_W"] = sigma_w

    # ── Air temperature [K] ──
    # Preferred: humidity-corrected TA from thermodynamics (pass 2).
    # Fallback (pass 1, before thermo): mean sonic temperature. Slight
    # systematic offset (≈0.5%) vs the humidity-corrected TA, negligible
    # for the preliminary stability estimate used by spectral corrections.
    TA = _mag(td.get("TA"))
    if TA is None:
        TA = _mag(st.get(f"T_SONIC@{sa_id}") or st.get("T_SONIC"))

    # ── Potential temperature [K] ──
    # Monin-Obukhov similarity is formally defined in terms of potential
    # temperature.  Tp = TA * (P0 / P)^(Rd/cp) ≈ TA * (1e5 / P)^0.286.
    # At surface pressure the correction is ~0.2%; it grows with altitude.
    PA = _mag(td.get("PA"))
    Tp = None
    if TA is not None and PA is not None and PA > 0:
        Tp = TA * (1e5 / PA) ** 0.286

    # ── Obukhov length ──
    # Preferred: H / rho_cp (humidity-corrected, matches EddyPro's Fluxes23).
    # Fallback (pass 1, before fluxes are computed): raw cov(w, Ts). Without
    # this fallback zL would be left undefined on pass 1, forcing the
    # spectral-correction step into the zL=0 branch of the Kaimal model.
    fx = res.fx or {}
    energy = fx.get("energy", {})
    rho_cp = _mag(td.get("RHO_CP"))
    cov_wt_eff = None
    H_entry = energy.get("H")
    if isinstance(H_entry, dict) and rho_cp and rho_cp > 0:
        for stage in ("humidity", "wpl", "raw"):
            payload = H_entry.get(stage)
            if isinstance(payload, dict):
                candidate = payload.get(stage) or payload.get("raw_scf") or payload.get("raw")
                if candidate is not None:
                    H_val = _mag(candidate)
                    if H_val is not None:
                        cov_wt_eff = H_val / rho_cp
                        break
    if cov_wt_eff is None and cov_wt is not None:
        cov_wt_eff = cov_wt  # pass-1 fallback: uncorrected sonic temperature flux

    T_for_L = Tp if Tp is not None else TA
    if ustar is not None and ustar > 0.001 and cov_wt_eff is not None and T_for_L is not None:
        if abs(cov_wt_eff) > 1e-10:
            L = -(ustar**3 * T_for_L) / (VK * G * cov_wt_eff)
            tu["L"] = L
            tu["ZL"] = z_eff / L
        else:
            tu["L"] = float("inf")
            tu["ZL"] = 0.0

    return tu


def micrometeorology_driver(cfg: Dict[str, Any], md: Dict[str, Any],
                            res, pass_num: int = 1):
    """Driver for micrometeorological parameter computation.

    Parameters
    ----------
    pass_num : int
        1 = preliminary (before spectral corrections), 2 = final (after fluxes).
    """
    sa_id = getattr(res, "anemometer_id", "")
    if not sa_id:
        return cfg, md, res

    tu = compute_micromet(md, res, sa_id, pass_num=pass_num)

    if tu:
        if pass_num == 1:
            # Store preliminary values; don't overwrite existing tu
            existing = res.tu or {}
            existing.update(tu)
            res.tu = existing
        else:
            # Final pass: update with corrected values, preserving
            # keys written by other drivers (e.g., momentum flux "raw")
            existing = res.tu or {}
            existing.update(tu)
            res.tu = existing

    logger.debug("micromet pass %d: u*=%.4f, z/L=%.4f",
                 pass_num,
                 tu.get("USTAR", float("nan")),
                 tu.get("ZL", float("nan")))

    return cfg, md, res

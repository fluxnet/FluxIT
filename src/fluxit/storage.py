"""Single-point storage flux estimates.

Direct port of EddyPro's 1-point storage formulas (``src_rp/storage.f90``).

For sites without a vertical scalar profile, EP estimates the storage
flux below the EC sensor as the local rate of change of the scalar
concentration over the slot, multiplied by the measurement height ``z``:

    SC   = (chi_co2_now − chi_co2_prev) · ρ_mol · z / Δt    [mol/m²/s]
    SH2O = (chi_h2o_now − chi_h2o_prev) · ρ_mol · z / Δt    [mol/m²/s]
    SCH4 = (chi_ch4_now − chi_ch4_prev) · ρ_mol · z / Δt    [mol/m²/s]
    SH   = ρ_cp · (TA_now − TA_prev) · z / Δt               [W/m²]
    SLE  = SH2O · M_w · λ                                   [W/m²]
    SET  = SH2O · M_w / ρ_water · 3600                      [mm/hour]

Storage is computed at the orchestrator level (``OrderedWriter``) where
slot ordering is enforced; workers cannot easily access the previous
slot's mean concentration in FluxIT's parallel-by-slot architecture.

Skipped (returns ``{}``) when:
  * no previous slot is available (first slot of run);
  * the previous slot's timestamp is not exactly ``slot_seconds`` before
    the current one (gap, restart);
  * any required input is missing or non-finite.

Those are the ``*_SINGLE`` columns. Beside each the output carries the
storage term under FLUXNET's own name (``SC``, ``SH2O``, ``SH``, ``SLE``,
``SET`` ...): the storage from a vertical profile where there is one, the
single-point value where there is not (``fill_storage_columns``), and
``<term>_SOURCE`` saying which. No profile source exists yet, so today each
term equals its ``_SINGLE`` twin.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any, Dict

logger = logging.getLogger("fluxit")


# Universal gas constant [J/(mol·K)]
from fluxit.constants import MW, RHO_WATER, RU
from fluxit.species import species_names
from fluxit.variables_taxonomy import (
    single_point_storage_name_for,
    storage_name_for,
)

_R_GAS = RU
# Molar mass of water [kg/mol]
_MW_H2O = MW["H2O"]
# Density of liquid water at 25 °C [kg/m³]
_RHO_WATER = RHO_WATER
# 1 kg/m² of water = 1 mm depth → mm/s = mass-flux [kg/m²/s]; × 3600 → mm/hour.


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def _molar_density(PA: float | None, TA: float | None) -> float | None:
    """Molar density of moist air from ideal gas: ρ_mol = P/(R·T) [mol/m³]."""
    if PA is None or TA is None or TA <= 0:
        return None
    return PA / (_R_GAS * TA)


def compute_single_point_storage(
    current: Dict[str, Any],
    previous: Dict[str, Any],
    *,
    z: float | None,
    slot_seconds: int,
) -> Dict[str, float]:
    """Compute EP-style single-point storage fluxes.

    Both ``current`` and ``previous`` are expected in **SI** units
    (mol/mol for mixing ratios, K for TA, Pa for PA, J/m³/K for ρ_cp,
    J/kg for λ). The output is also SI for the gas storages
    (mol/m²/s) and W/m² for SH/SLE; SET is mm/hour to match EP.

    Returns ``{}`` if any precondition fails — never raises.
    """
    if z is None or z <= 0 or slot_seconds <= 0:
        return {}

    dt = float(slot_seconds)
    out: Dict[str, float] = {}

    # ── Sensible-heat storage ──
    # TA_USED is the air temperature the flux equations used (biomet when
    # used); the bare TA is only the EC system's own measurement.
    rho_cp = _safe_float(current.get("AIR_RHO_CP")) \
        or _safe_float(current.get("RHO_CP"))
    ta_now = _safe_float(current.get("TA_USED"))
    ta_prev = _safe_float(previous.get("TA_USED"))
    if rho_cp is not None and ta_now is not None and ta_prev is not None:
        out["SH_SINGLE"] = rho_cp * (ta_now - ta_prev) * z / dt

    # ── Molar density of moist air at the current slot ──
    pa_now = _safe_float(current.get("PA_USED"))
    rho_mol = _molar_density(pa_now, ta_now)

    # ── Gas storages (mol/m²/s) ──
    # EP uses ``Stats%chi`` — the **wet** mole fraction (mol of gas per
    # mol of moist air) — paired with the total molar density (1/Va).
    # The column-integrated H2O quantity is z · χ_wet · ρ_total_mol,
    # so the rate of change is (Δχ_wet) · ρ_total · z / Δt.
    # Using FluxIT's mixing-ratio columns (``*_DRY`` = dry mole fraction)
    # against ρ_total over-counts by 1/(1−χ_h2o), giving a ~3 % bias for
    # H2O at typical conditions. We pull the wet mole fraction columns
    # (bare species names: ``CO2``, ``H2O``, ``CH4``, ``N2O``).
    if rho_mol is not None:
        # Every declared species, not four of them: a gas with a flux and no
        # storage term is a hole in the budget that nothing reports.
        for species, chi_key in ((single_point_storage_name_for(sp), sp)
                                 for sp in species_names()):
            chi_now = _safe_float(current.get(chi_key))
            chi_prev = _safe_float(previous.get(chi_key))
            # Fall back to ``_DRY`` (mixing ratio) if the wet mole fraction
            # is missing — keeps the test against EP closer than nothing
            # but introduces the 1/(1−χ) bias.
            if chi_now is None:
                chi_now = _safe_float(current.get(f"{chi_key}_DRY"))
            if chi_prev is None:
                chi_prev = _safe_float(previous.get(f"{chi_key}_DRY"))
            if chi_now is None or chi_prev is None:
                continue
            out[species] = (chi_now - chi_prev) * rho_mol * z / dt

    # ── Latent-heat and ET storage from H2O storage ──
    sh2o = out.get("SH2O_SINGLE")
    lam = _safe_float(current.get("SPECIFIC_HEAT_EVAP")) \
        or _safe_float(current.get("LAMBDA"))
    if sh2o is not None and lam is not None:
        # SH2O [mol/m²/s] × MW_H2O [kg/mol] × λ [J/kg] = W/m²
        out["SLE_SINGLE"] = sh2o * _MW_H2O * lam
        # ET in mm/hour: mol/m²/s × kg/mol / (kg/m³) × 3600 → m/h, then ×1000 → mm/h.
        out["SET_SINGLE"] = sh2o * _MW_H2O / _RHO_WATER * 3600.0 * 1000.0

    return out


#: The values of ``<term>_SOURCE``: where a slot's storage term came from.
SOURCE_PROFILE = "profile"
SOURCE_SINGLE_POINT = "single_point"


def fill_storage(profile: Any, single_point: Any) -> tuple[float | None, str | None]:
    """One storage term of one slot: the profile's value where there is one,
    the single-point value where there is not.

    Returns the value and where it came from (``SOURCE_PROFILE`` or
    ``SOURCE_SINGLE_POINT``); ``(None, None)`` when both are missing, and
    then so is every flux the term is added to (``clean_fluxes``). Both
    inputs are in the same units, SI here as everywhere before the output
    scaling. A non-finite value counts as missing.
    """
    p = _safe_float(profile)
    if p is not None:
        return p, SOURCE_PROFILE
    s = _safe_float(single_point)
    if s is not None:
        return s, SOURCE_SINGLE_POINT
    return None, None


def storage_terms() -> list[str]:
    """The storage terms, unsuffixed: the energy terms, fixed, and one per
    declared species, from the registry."""
    return ["SH", "SLE", "SET"] + [storage_name_for(sp) for sp in species_names()]


def fill_storage_columns(single_point: dict[str, Any],
                         profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """The unsuffixed storage columns of one slot, and their provenance.

    Every term ``T`` (``storage_terms``) is ``fill_storage`` of the profile's
    ``T`` and the single point's ``T_SINGLE``; ``T_SOURCE`` says which it
    was. A term with neither is left out, as a single-point term whose
    inputs are missing is.

    ``profile`` is the slot's storage from a vertical profile, by unsuffixed
    name, in SI. There is no profile source yet, so the writer passes
    ``None`` and every term is its single-point value.
    """
    profile = profile or {}
    out: dict[str, Any] = {}
    for term in storage_terms():
        value, source = fill_storage(profile.get(term),
                                     single_point.get(f"{term}_SINGLE"))
        if value is not None:
            out[term] = value
            out[f"{term}_SOURCE"] = source
    return out


def storage_source_keys() -> list[str]:
    """The provenance columns, one per storage term. They hold text."""
    return [f"{term}_SOURCE" for term in storage_terms()]


def storage_keys(species: Iterable[str] | None = None) -> list[str]:
    """Schema column order for storage outputs (matches EP's FLUXNET layout).

    The energy terms are fixed; the gas terms follow the registry, so a
    declared species keeps its storage column beside its flux. Each term is
    written as its single-point estimate, then the term itself beside it,
    then where the term came from.

    ``species``: the gases the run measures. Given, only their terms are
    listed, and the water terms (SLE, SET) only with H2O: a storage term of
    a gas the site does not measure has nothing to be computed from, so it
    is not an output column (fluxit-089). ``None`` lists every term.
    """
    terms = storage_terms()
    if species is not None:
        wanted = {str(s).upper() for s in species}
        own = {storage_name_for(sp) for sp in species_names() if sp.upper() in wanted}
        water = "H2O" in wanted
        terms = [t for t in terms
                 if t == "SH" or (t in {"SLE", "SET"} and water) or t in own]
    return [col for term in terms
            for col in (f"{term}_SINGLE", term, f"{term}_SOURCE")]

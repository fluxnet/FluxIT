"""FluxIT variables taxonomy.

Maps variable names to semantic types (velocity, temperature, concentration,
radiation, ...) and provides time-aggregation rules per semantic class.

This module has two surfaces:

- ``get_var_type(name)`` — EC-context lookup used by the unit pipeline and
  the flux output code. Knows about wind, sonic temperature, gas species,
  fluxes, covariances, EP-aligned ``_MEAS`` stats, stage-specific flux
  variants, etc. Preserved unchanged.

- ``get_biomet_var_type(name)`` and ``get_biomet_aggregation_rule(name)``
  — biomet-context lookup for ICOS L2 Meteo column names (TA, PA, RH,
  G_<n>, TS_<n>, SWC_<n>, SW_IN, NETRAD, ...). Strips replicate suffixes
  (``_<n>``) and the ``_SD`` / ``_N`` companion suffixes before classifying,
  and applies biomet-context overrides (e.g. ``P`` → precipitation, not
  pressure) before falling back to the global map.

The aggregation rule (``mean`` / ``sum`` / ``angular_mean``) is keyed off
the semantic class, not the variable name — most state quantities average,
precipitation/snowfall sum, wind direction needs angular averaging.
"""

import re

from fluxit.biomet_catalogue import VARIABLES
from fluxit.species import classify_species_form, load_species_registry


# ──────────────────────────────────────────────────────────────────────
# EC-context map (unchanged from the legacy module)
# ──────────────────────────────────────────────────────────────────────
VAR_TYPE_MAP = {
    # Velocities and temperature
    "U": "velocity",
    "V": "velocity",
    "W": "velocity",
    "T_SONIC": "temperature",
    # The speed of sound a sonic logs instead of (or beside) its temperature;
    # steps/raw/derive_sonic_temperature.py derives T_SONIC from it.
    "SOS": "velocity",
    "TA": "temperature",
    "T_AIR": "temperature",
    "PA": "pressure",
    "P": "pressure",
    "RH": "relative_humidity",
    # The values that entered the flux equations (biomet when used, else
    # EC-derived), labelled as ICOS labels them.
    "TA_USED": "temperature",
    "PA_USED": "pressure",
    "RH_USED": "relative_humidity",
    # The EC system's own thermistor, barometer and hygrometer, written
    # beside the biomet station's TA, PA and RH (run._merge_biomet_into_output).
    "TA_EC": "temperature",
    "PA_EC": "pressure",
    "RH_EC": "relative_humidity",
    # A biomet anemometer beside the sonic's WS and WD.
    "WS_BIOMET": "wind_speed",
    "WD_BIOMET": "wind_direction",
    "TS": "temperature",
    # Evapotranspiration in mm/hour. No output profile converts it, as for
    # ET_UNCORR and SET_SINGLE.
    "ET": "et_flux",

    # Radiation / biomet
    # Stefan-flow velocity, the mean vertical motion evaporation forces.
    "W_STEFAN": "velocity",
    "SW_IN": "radiation",
    # Derived by output_fluxnet (potential incoming shortwave). It was
    # classified by the startswith("SW_") rule; now declared, like
    # every other variable this taxonomy knows.
    "SW_IN_POT": "radiation",
    "SW_DIF_POT": "radiation",
    "PPFD_IN": "ppfd",
    "PPFD_OUT": "ppfd",
    "PPFD_DIF": "ppfd",
    "SW_OUT": "radiation",
    "SW_DIF": "radiation",
    "LW_IN": "radiation",
    "LW_OUT": "radiation",
    "RN": "radiation",
    "NET_RAD": "radiation",
    "NETRAD": "radiation",
    "SHF": "radiation",
    "PPFD": "ppfd",
    "PAR": "ppfd",
}

def _species_registry():
    """The declared species, read through the loader's own cache.

    Not bound at import: a module-level snapshot made the registry
    unreloadable, so a process that had imported this module could not see a
    gas added to species.ini -- which is the one thing declaring a gas is
    supposed to be sufficient for.
    """
    return load_species_registry()


#: FLUXNET names a species' flux "F" + the species, except CO2's, which is
#: FC. That is the only exception, and it lives here rather than in each
#: caller's own tuple.
_FLUX_NAME_OVERRIDES = {"CO2": "FC"}


def storage_name_for(species: str) -> str:
    """The storage column for a species, e.g. CH4 -> SCH4.

    FLUXNET names it "S" + the species, with CO2's shortened to SC exactly as
    its flux is shortened to FC. It holds the profile storage where there is
    one and the single-point estimate elsewhere (``storage.fill_storage``).
    """
    sp = (species or "").upper()
    return "SC" if sp == "CO2" else f"S{sp}"


def single_point_storage_name_for(species: str) -> str:
    """The single-point storage column for a species, e.g. CH4 -> SCH4_SINGLE."""
    return f"{storage_name_for(species)}_SINGLE"


#: The energy storage terms and their flux types. SET is mm/hour, like ET.
_ENERGY_STORAGE_TYPES = {"SH": "energy_flux", "SLE": "energy_flux",
                         "SET": "et_flux"}


def _STORAGE_TYPES() -> dict:
    """Storage column -> its flux's type: the energy terms and one per
    declared species, each unsuffixed and single-point."""
    from fluxit.species import species_names
    terms = dict(_ENERGY_STORAGE_TYPES)
    terms.update({storage_name_for(sp): flux_type_for(flux_name_for(sp))
                  for sp in species_names()})
    return {**terms, **{f"{t}_SINGLE": vt for t, vt in terms.items()}}


def flux_name_for(species: str) -> str:
    """The output column name for a species' flux, e.g. CH4 -> FCH4."""
    sp = (species or "").upper()
    return _FLUX_NAME_OVERRIDES.get(sp, f"F{sp}")


def flux_type_for(base: str) -> str | None:
    """The flux type of ``base`` when it names a flux of a registry species.

    ``FC`` is FLUXNET's name for the CO2 flux; every other flux label is
    ``F`` + a species declared in ``species.ini``. A name that is not in the
    registry is not a gas flux, which is the taxonomy's rule everywhere else:
    a variable is either explicitly described or it is unknown. ``FETCH_10``,
    ``FLOW_RATE`` and ``FC_SCF`` are therefore not fluxes by construction,
    where the old ``startswith("F")`` fallback made each of them an exception
    to be remembered.

    Returns ``None`` when ``base`` names no flux.
    """
    if base == "FC":
        return "co2_flux"
    if len(base) < 2 or not base.startswith("F"):
        return None
    species = base[1:]
    if species not in _species_registry():
        return None
    if species == "CO2":
        return "co2_flux"
    if species == "H2O":
        return "h2o_flux"
    return "gas_flux"


def get_var_type(var_name: str) -> str:
    """Return the semantic type for a given variable name."""
    if not var_name:
        return "unknown"
    base = var_name.upper()
    if "@" in base:
        base = base.split("@", 1)[0]
    # As-measured EP-aligned stats: ``<SPECIES>_MEAS_<stat>``. Strip the
    # ``_MEAS_<stat>`` tail and let species lookup classify them with the
    # same concentration type as the bare gas mean. Skewness / kurtosis /
    # type are dimensionless integer or pure-number fields, so they
    # short-circuit to ``unknown`` (no unit scaling).
    for tail in ("_MEAS_SKW", "_MEAS_KUR", "_MEAS_TYPE"):
        if base.endswith(tail):
            return "unknown"
    for tail in ("_MEAS_MEDIAN", "_MEAS_P25", "_MEAS_P75", "_MEAS_SIGMA"):
        if base.endswith(tail):
            base = base[: -len(tail)]
            break
    # Bare ``<SPECIES>_MEAS`` arrives here when the unit pipeline strips
    # a recognised stat suffix (e.g. ``_SIGMA`` → "std") via
    # ``_parse_metric_key`` before consulting the taxonomy. Strip the
    # ``_MEAS`` tag so the species lookup below still classifies it.
    if base.endswith("_MEAS"):
        base = base[: -len("_MEAS")]
    vtype = classify_species_form(base, _species_registry())
    if vtype:
        return vtype
    # FLUXNET short names: CO2 (=MF), CO2_DRY (=MR), CO2_MD (=molar density)
    candidate = base
    if candidate.endswith("_DRY"):
        candidate = candidate[:-4]
    elif candidate.endswith("_MD"):
        candidate = candidate[:-3]
        if candidate in _species_registry():
            return "gas_density"
    if candidate in _species_registry():
        rec = _species_registry()[candidate]
        conc_type = rec.get("concentration_type")
        if conc_type in {"co2_concentration", "h2o_concentration", "gas_concentration"}:
            return conc_type
        return "gas_concentration"
    # No prefix rules here. `startswith("SW_")` classified SW_USED and
    # LW_MODEL as radiation and unit-scaled them; the declared names in
    # VAR_TYPE_MAP are the whole list, as the taxonomy's own rule requires.
    # Storage flux columns, unsuffixed and single-point, share types with
    # their fluxes (so the unit pipeline scales them with the same factors).
    # The names are built from the registry rather than by stripping a
    # leading "S" from whatever arrived: that was the prefix rule this file
    # lost, reworded. SET and SET_SINGLE are mm/hour; no SI conversion.
    storage = _STORAGE_TYPES().get(base)
    if storage:
        return storage
    # Random-uncertainty per flux (Finkelstein & Sims 2001) — same units
    # as the underlying flux, so reuse the flux type for unit scaling.
    if base.endswith("_RANDUNC_HF"):
        base_flux = base[: -len("_RANDUNC_HF")]
        gas = flux_type_for(base_flux)
        if gas:
            return gas
        if base_flux in {"H", "LE"}:
            return "energy_flux"
        if base_flux == "TAU":
            return "momentum_flux"
        if base_flux == "ET":
            return "et_flux"
    # Pre-spectral-correction flux variants + intermediate flux stages —
    # same vtype as their final flux so the unit pipeline scales them
    # consistently (mol/m²/s -> µmol/m²/s for FC, etc.).
    # _NDIFF / _DIFF are the two transport mechanisms a flux is split into
    # (Kowalski et al. 2021); each carries its flux's units.
    for stage_sfx in ("_UNCORR", "_STAGE1", "_STAGE2", "_NDIFF", "_DIFF"):
        if base.endswith(stage_sfx):
            base_flux = base[: -len(stage_sfx)]
            gas = flux_type_for(base_flux)
            if gas:
                return gas
            if base_flux in {"H", "LE"}:
                return "energy_flux"
            if base_flux == "TAU":
                return "momentum_flux"
            if base_flux == "ET":
                return "et_flux"
    # EP-aligned dry-air partial pressure: scaled SI Pa -> FLUXNET kPa.
    if base == "DRYAIR_PARTIAL_PRESSURE":
        return "pressure"
    # Direct mapping
    if base in VAR_TYPE_MAP:
        return VAR_TYPE_MAP[base]
    # Covariances like cov_W_CO2
    if re.match(r"^COV_", base):
        return "covariance"
    # Fluxes — from the species registry, so a new species needs no code
    # change and a name that is not a species is not a flux. The derived
    # columns that carry a flux's name (``FC_SCF``, ``FC_NR``, ``FC_STAT``,
    # ``FETCH_10``) fall through to "unknown" because they are not it.
    gas = flux_type_for(base)
    if gas:
        return gas
    if base == "H":
        return "energy_flux"
    if base == "LE":
        return "energy_flux"
    if base == "TAU":
        return "momentum_flux"
    return "unknown"


# ──────────────────────────────────────────────────────────────────────
# Biomet-context map (ICOS L2 Meteo column names)
# ──────────────────────────────────────────────────────────────────────
# Overrides for collisions with the EC-context map (notably ``P`` which
# means precipitation in biomet but pressure in EC output) plus biomet-only
# variable names. Queried by ``get_biomet_var_type``, with the global map
# as fallback.
BIOMET_VAR_TYPE_MAP = {
    # Atmosphere
    "TA": "temperature",
    "PA": "pressure",
    "RH": "relative_humidity",
    "VPD": "vpd",
    "WS": "wind_speed",
    "WD": "wind_direction",

    # Precipitation / snow
    "P": "precipitation",          # overrides EC's "P": "pressure"
    "P_SNOW": "snowfall",
    "D_SNOW": "snow_depth",

    # Radiation (broadband)
    "SW_IN": "radiation",
    "SW_OUT": "radiation",
    "LW_IN": "radiation",
    "LW_OUT": "radiation",
    "NETRAD": "radiation",
    "ALB": "albedo",

    # PPFD
    "PPFD_IN": "ppfd",
    "PPFD_OUT": "ppfd",
    "PPFD_DIF": "ppfd",
    "PPFD_BC_IN": "ppfd",

    # Soil
    "TS": "temperature",
    "SWC": "soil_water_content",
    "G": "soil_heat_flux",
}
BIOMET_VAR_TYPE_MAP.update({name: item.kind for name, item in VARIABLES.items()})


def _strip_biomet_suffix(name: str) -> str:
    """Strip ``_<n>``, ``_<n>_SD``, ``_<n>_N`` suffixes to get the bare class name.

    Examples
    --------
    >>> _strip_biomet_suffix("TA_1")
    'TA'
    >>> _strip_biomet_suffix("G_2_SD")
    'G'
    >>> _strip_biomet_suffix("SWC_3_N")
    'SWC'
    >>> _strip_biomet_suffix("PPFD_BC_IN")
    'PPFD_BC_IN'
    """
    m = re.match(r"^(.+?)(?:_\d+){1,3}(?:_(?:SD|N))?$", name)
    if m:
        return m.group(1)
    return name


def get_biomet_var_type(var_name: str) -> str:
    """Resolve a biomet (ICOS L2) column to a semantic class.

    Strips replicate suffixes (``_<n>``, ``_<n>_SD``, ``_<n>_N``) and
    consults the biomet-context overrides before falling back to the
    EC-context ``get_var_type``.
    """
    if not var_name:
        return "unknown"
    base = _strip_biomet_suffix(var_name.upper())
    if base in BIOMET_VAR_TYPE_MAP:
        return BIOMET_VAR_TYPE_MAP[base]
    return get_var_type(base)


# ──────────────────────────────────────────────────────────────────────
# Time-aggregation rules per semantic class
# ──────────────────────────────────────────────────────────────────────
# Used when aggregating sub-slot biomet records into the flux window.
# Anything not listed defaults to ``mean``.
CLASS_AGGREGATION = {
    "wind_direction": "angular_mean",
    "precipitation": "sum",
    "snowfall": "sum",
}


def get_biomet_aggregation_rule(var_name: str) -> str:
    """Return the time-aggregation rule for a biomet column.

    One of ``"mean"`` (default), ``"sum"``, or ``"angular_mean"``.
    """
    vtype = get_biomet_var_type(var_name)
    return CLASS_AGGREGATION.get(vtype, "mean")


def is_biomet_statistic_companion(var_name: str) -> bool:
    """``True`` if the column is a ``_SD`` / ``_N`` companion of a replicate.

    These columns are ignored by the runtime biomet reader; they are
    diagnostic metadata in artifact B, not values to consume.
    """
    return bool(re.match(r"^.+_\d+_(SD|N)$", var_name.upper()))


def is_biomet_replicate(var_name: str) -> bool:
    """``True`` if the column is a replicate (``<var>_<n>``) of a primary.

    Replicates are ignored by ``process ec``; they exist in artifact B for
    biomet-side analysis and ICOS publication.
    """
    return bool(re.match(r"^.+_\d+$", var_name.upper()))


if __name__ == "__main__":
    tests = ["U", "V", "W", "TS", "CO2_MIXING_RATIO", "H2O_MOLE_FRACTION",
             "cov_W_CO2", "FC", "LE", "TEMP"]
    for t in tests:
        print(f"{t:12s} -> {get_var_type(t)}")

    biomet_tests = ["TA", "PA", "RH", "VPD", "WD", "P", "P_SNOW", "G_1",
                    "TS_3", "SWC_2_SD", "SW_IN", "NETRAD", "PPFD_BC_IN"]
    for t in biomet_tests:
        vt = get_biomet_var_type(t)
        agg = get_biomet_aggregation_rule(t)
        print(f"{t:12s} -> class={vt:25s} agg={agg}")

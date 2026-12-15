from __future__ import annotations

import configparser
import pathlib
from functools import lru_cache
from typing import Dict, Any


_FORM_LONG_TO_SHORT = {
    "MIXING_RATIO": "MR",
    "MOLE_FRACTION": "MF",
    "MOLAR_DENSITY": "MD",
    "MASS_MIXING_RATIO": "MMR",
    "MASS_FRACTION": "MMF",
    "MASS_DENSITY": "MMD",
}

_FORM_SHORT_TO_TYPE = {
    "MR": "gas_concentration",
    "MF": "gas_concentration",
    "MD": "gas_density",
    "MMR": "gas_mass_ratio",
    "MMF": "gas_mass_ratio",
    "MMD": "gas_mass_density",
}


def _default_species_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent / "species.ini"


@lru_cache(maxsize=2)
def load_species_registry(path: str | None = None) -> Dict[str, Dict[str, Any]]:
    cfgp = configparser.ConfigParser(interpolation=None)
    cfgp.optionxform = str
    p = pathlib.Path(path) if path else _default_species_path()
    read = cfgp.read(p, encoding="utf-8")
    if not read:
        return {}

    out: Dict[str, Dict[str, Any]] = {}
    for sec in cfgp.sections():
        if not sec.startswith("species."):
            continue
        name = sec.split(".", 1)[1].strip().upper()
        if not name:
            continue
        block: Dict[str, Any] = dict(cfgp.items(sec))
        if "molar_mass" in block:
            try:
                block["molar_mass"] = float(block["molar_mass"])
            except Exception:
                pass
        if "role" in block and block["role"] is not None:
            block["role"] = str(block["role"]).strip()
        # Defaults, so that declaring a gas is a label and a molar mass. A
        # species carries its own concentration type only when it also carries
        # its own output unit, which is true of CO2 and H2O and of nothing
        # else; everything else is presented in nmol/mol.
        ct = block.get("concentration_type")
        block["concentration_type"] = (str(ct).strip() if ct else "gas_concentration")
        block["sorbing"] = str(block.get("sorbing", "false")).strip().lower() in {
            "true", "1", "yes"}
        for bound in ("plausible_min", "plausible_max"):
            if block.get(bound) not in (None, ""):
                try:
                    block[bound] = float(block[bound])
                except (TypeError, ValueError):
                    block.pop(bound)
            else:
                block.pop(bound, None)
        out[name] = block
    return out


def species_names(registry: Dict[str, Dict[str, Any]] | None = None) -> list[str]:
    """Every declared species, sorted. The one enumeration the engine uses.

    Code that needs "the gases" asks here rather than writing them out: a
    hand-written list silently omits whatever was declared after it, which is
    how NH3, NO2, O3 and H2 came to have no QC battery, no plausibility screen
    and a covariance scaled by 1 instead of 1e9.
    """
    reg = registry if registry is not None else load_species_registry()
    return sorted(reg)


def molar_mass(species_name: str,
               registry: Dict[str, Dict[str, Any]] | None = None) -> float | None:
    """g/mol for a declared species, or None if it is not declared.

    Grams, as declared in species.ini. Callers that need SI convert;
    the header used to claim kg/mol while every value was grams.
    """
    reg = registry if registry is not None else load_species_registry()
    rec = reg.get((species_name or "").upper())
    if not rec:
        return None
    mm = rec.get("molar_mass")
    return float(mm) if isinstance(mm, (int, float)) else None


def plausible_bounds(species_name: str,
                     registry: Dict[str, Dict[str, Any]] | None = None
                     ) -> tuple[float, float] | None:
    """Declared plausibility bounds as a dry mixing ratio [mol/mol].

    Returns None when the species declares none, which callers must treat as
    "not screened, and say so" rather than as "screened and passed".
    """
    reg = registry if registry is not None else load_species_registry()
    rec = reg.get((species_name or "").upper())
    if not rec:
        return None
    lo, hi = rec.get("plausible_min"), rec.get("plausible_max")
    if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
        return None
    return float(lo), float(hi)


def parse_species_form(var_name: str) -> tuple[str | None, str | None]:
    if not var_name:
        return None, None
    base = var_name.upper()
    if "@" in base:
        base = base.split("@", 1)[0]

    # Longest suffix first: MASS_MIXING_RATIO ends with MIXING_RATIO, so
    # iterating in declaration order parsed CO2_MASS_MIXING_RATIO as the
    # mixing ratio of a species called "CO2_MASS" -- a mass form treated as
    # a molar one, wrong by the ratio of molar masses.
    for long_form in sorted(_FORM_LONG_TO_SHORT, key=len, reverse=True):
        suffix = f"_{long_form}"
        if base.endswith(suffix):
            species = base[: -len(suffix)]
            return (species if species else None), _FORM_LONG_TO_SHORT[long_form]

    for short_form in ("MMR", "MMF", "MMD", "MR", "MF", "MD"):
        suffix = f"_{short_form}"
        if base.endswith(suffix):
            species = base[: -len(suffix)]
            return (species if species else None), short_form

    return None, None


def is_sorbing(species_name: str, registry: Dict[str, Dict[str, Any]] | None = None) -> bool:
    """Return True if the species adsorbs/desorbs on tube walls.

    Sorbing species (H2O, NH3) get RH-dependent spectral correction
    classification.  Non-sorbing species (CO2, CH4, N2O, ...) get
    month/time-based classification.
    """
    reg = registry or load_species_registry()
    rec = reg.get(species_name.upper(), {})
    val = rec.get("sorbing", "false")
    return str(val).strip().lower() in {"true", "1", "yes"}


#: ``no_rolloff`` in species.ini: what the in-situ spectral correction does
#: when a gas's fit finds no roll-off. ``unity`` (the default) keeps 1.0;
#: ``analytic`` takes the analytic factor from the analyser's figures.
NO_ROLLOFF_CHOICES = ("unity", "analytic")


def no_rolloff(species_name: str,
               registry: dict[str, dict[str, Any]] | None = None) -> str:
    """The species' ``no_rolloff``: ``unity`` or ``analytic`` (fluxit-254).

    ``unity`` for an undeclared species or one that declares none; any other
    value is refused, as a typo would otherwise read as ``unity``.
    """
    reg = registry or load_species_registry()
    rec = reg.get((species_name or "").upper(), {})
    val = str(rec.get("no_rolloff") or "unity").strip().lower()
    if val not in NO_ROLLOFF_CHOICES:
        raise ValueError(f"species.ini: [species.{species_name.upper()}] no_rolloff = "
                         f"{val!r}; it is one of {', '.join(NO_ROLLOFF_CHOICES)}.")
    return val


def classify_species_form(var_name: str, species_registry: Dict[str, Dict[str, Any]] | None = None) -> str | None:
    species, form = parse_species_form(var_name)
    if not species or not form:
        return None
    base_type = _FORM_SHORT_TO_TYPE.get(form)
    if not base_type:
        return None
    if base_type != "gas_concentration":
        return base_type
    reg = species_registry or {}
    rec = reg.get(species, {})
    conc_type = rec.get("concentration_type")
    if conc_type in {"co2_concentration", "h2o_concentration", "gas_concentration"}:
        return conc_type
    return "gas_concentration"

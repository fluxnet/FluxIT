"""Alias helpers for gas measurement shorthand."""
from __future__ import annotations

from typing import Iterable

from fluxit.columns import column_base, column_role_id

_SUFFIX_TO_ALIAS = {
    "MIXING_RATIO": "MR",
    "MOLE_FRACTION": "MF",
    "MOLAR_DENSITY": "MD",
    "MASS_MIXING_RATIO": "MMR",
    "MASS_FRACTION": "MMF",
    "MASS_DENSITY": "MMD",
}


#: The suffixes longest first: MASS_MIXING_RATIO ends with MIXING_RATIO, so
#: the declaration order aliased CO2_MASS_MIXING_RATIO@B as CO2_MASS_MR@B,
#: which ``species.parse_species_form`` reads as the molar mixing ratio of a
#: gas "CO2_MASS" (fluxit-220; the order that function already keeps).
_SUFFIXES_LONGEST_FIRST = sorted(_SUFFIX_TO_ALIAS.items(), key=lambda item: len(item[0]),
                                 reverse=True)


def physical_to_alias(col: str) -> str | None:
    base = column_base(col)
    role_id = column_role_id(col)
    for suffix, short in _SUFFIXES_LONGEST_FIRST:
        token = f"_{suffix}"
        if base.endswith(token):
            gas = base[: -len(token)]
            alias_base = f"{gas}_{short}"
            return f"{alias_base}@{role_id}" if role_id else alias_base
    return None


def build_alias_map(columns: Iterable[str]) -> dict[str, str]:
    """Return alias -> physical column name."""
    out: dict[str, str] = {}
    for col in columns:
        alias = physical_to_alias(col)
        if alias and alias not in out:
            out[alias] = col
    return out


def build_alias_reverse(columns: Iterable[str]) -> dict[str, str]:
    """Return physical column name -> alias."""
    out: dict[str, str] = {}
    for col in columns:
        alias = physical_to_alias(col)
        if alias:
            out[col] = alias
    return out

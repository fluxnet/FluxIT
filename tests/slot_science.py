"""The run's science variables for a test's synthetic slot statistics.

A run hands ``thermodynamics_driver`` its science variables, the store's
columns (``leave_out.science_variables``, fluxit-219); a test that builds a
slot's ``st`` by hand has no store, so this names the gas columns its means
stand for, as the store would: ``H2O_MR@B`` (the statistics' alias) is the
store's ``H2O_MIXING_RATIO@B``. A summary beside a mean (``H2O_MR@B_STD``)
stands for no column.
"""
from __future__ import annotations

from fluxit.species import parse_species_form

_LONG = {"MR": "MIXING_RATIO", "MF": "MOLE_FRACTION", "MD": "MOLAR_DENSITY"}
_SUMMARIES = ("_STD", "_MIN", "_MAX", "_COUNT", "_MISSING")


def slot_science(st: dict) -> tuple[str, ...]:
    out: list[str] = []
    for key in st:
        if "@" not in key or any(key.endswith(s) and key[: -len(s)] in st for s in _SUMMARIES):
            continue
        species, form = parse_species_form(key)
        if species and form in _LONG:
            name = f"{species}_{_LONG[form]}@{key.split('@', 1)[1]}"
            if name not in out:
                out.append(name)
    return tuple(out)

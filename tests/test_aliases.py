"""A gas column's alias keeps its measurement form (fluxit-220).

``physical_to_alias`` tried the suffixes in declaration order, so
``CO2_MASS_MIXING_RATIO@B`` (ending in ``MIXING_RATIO``) became
``CO2_MASS_MR@B``: to ``species.parse_species_form`` the molar mixing ratio
of a gas ``CO2_MASS``. Longest suffix first, as ``parse_species_form``.
"""
from __future__ import annotations

import pytest

from fluxit.aliases import build_alias_map, build_alias_reverse, physical_to_alias
from fluxit.species import parse_species_form


@pytest.mark.parametrize("col, alias, gas, form", [
    ("CO2_MASS_MIXING_RATIO@B", "CO2_MMR@B", "CO2", "MMR"),
    ("CO2_MASS_FRACTION@B", "CO2_MMF@B", "CO2", "MMF"),
    ("CO2_MASS_DENSITY@B", "CO2_MMD@B", "CO2", "MMD"),
    ("CO2_MIXING_RATIO@B", "CO2_MR@B", "CO2", "MR"),
    ("H2O_MOLE_FRACTION@A", "H2O_MF@A", "H2O", "MF"),
    ("CH4_MOLAR_DENSITY@C", "CH4_MD@C", "CH4", "MD"),
    ("CO2_MASS_MIXING_RATIO", "CO2_MMR", "CO2", "MMR"),
])
def test_the_alias_keeps_the_gas_and_its_form(col, alias, gas, form):
    assert physical_to_alias(col) == alias
    assert parse_species_form(alias) == (gas, form) == parse_species_form(col)


def test_a_mass_and_a_molar_mixing_ratio_of_one_gas_keep_two_aliases():
    cols = ["CO2_MASS_MIXING_RATIO@B", "CO2_MIXING_RATIO@B", "W@A"]
    assert build_alias_map(cols) == {"CO2_MMR@B": "CO2_MASS_MIXING_RATIO@B",
                                     "CO2_MR@B": "CO2_MIXING_RATIO@B"}
    assert build_alias_reverse(cols) == {"CO2_MASS_MIXING_RATIO@B": "CO2_MMR@B",
                                         "CO2_MIXING_RATIO@B": "CO2_MR@B"}


def test_a_column_of_no_gas_form_has_no_alias():
    assert physical_to_alias("W@A") is None
    assert physical_to_alias("PA@B") is None

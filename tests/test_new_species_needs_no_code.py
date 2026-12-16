"""Declaring a gas must be a registry edit, not a code edit.

This is the test `species.ini` points at. It adds a species that exists
nowhere in the source and asserts that every place which used to carry its
own list of gases picks it up: flux classification and naming, output units
and scale, the plausibility screen in every measurement form, the QC flux
pairing, the sorbing rule, and the instrument-resolution floor.

Before 2026-09-12 the answer was eleven separate edits, and the four species
added after the original four (NH3, NO2, O3, H2) silently had no QC battery,
no plausibility screen and a covariance scaled by 1 instead of 1e9.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit import species as species_mod

#: A gas nothing in the source knows about. Sulfuryl fluoride: a real trace
#: gas, deliberately not one FluxIT ships.
NEW = "SO2F2"
MOLAR_MASS = 102.062        # g/mol, IUPAC 2021 atomic weights


@pytest.fixture()
def registry_with_new_gas(tmp_path, monkeypatch):
    """species.ini plus one more gas, installed as the live registry."""
    src = species_mod._default_species_path().read_text(encoding="utf-8")
    extra = (f"\n[species.{NEW}]\n"
             f"molar_mass = {MOLAR_MASS}\n"
             "plausible_min = 0\n"
             "plausible_max = 5e-9\n")
    path = tmp_path / "species.ini"
    path.write_text(src + extra, encoding="utf-8")

    species_mod.load_species_registry.cache_clear()
    monkeypatch.setattr(species_mod, "_default_species_path", lambda: path)
    yield
    species_mod.load_species_registry.cache_clear()


def test_the_registry_sees_it(registry_with_new_gas):
    assert NEW in species_mod.species_names()
    assert species_mod.molar_mass(NEW) == pytest.approx(MOLAR_MASS)
    assert species_mod.plausible_bounds(NEW) == (0.0, 5e-9)
    assert species_mod.is_sorbing(NEW) is False       # defaulted, not declared


def test_it_has_a_flux_type_and_a_flux_name(registry_with_new_gas):
    from fluxit.variables_taxonomy import flux_name_for, flux_type_for, get_var_type

    assert flux_name_for(NEW) == f"F{NEW}"
    assert flux_type_for(f"F{NEW}") == "gas_flux"
    assert get_var_type(f"F{NEW}") == "gas_flux"
    # and its derived variants, which used to be a hardcoded four-name list
    for suffix in ("_UNCORR", "_STAGE1", "_STAGE2", "_RANDUNC_HF"):
        assert get_var_type(f"F{NEW}{suffix}") == "gas_flux"


def test_its_concentrations_classify_in_every_form(registry_with_new_gas):
    from fluxit.variables_taxonomy import get_var_type

    assert get_var_type(f"{NEW}_MIXING_RATIO") == "gas_concentration"
    assert get_var_type(f"{NEW}_MOLE_FRACTION") == "gas_concentration"
    assert get_var_type(f"{NEW}_MOLAR_DENSITY") == "gas_density"


def test_it_is_screened_for_plausibility_in_every_form(registry_with_new_gas):
    from fluxit.steps.raw.filter_physical_thresholds import _gas_thresholds

    # the registry's bounds, in the canonical unit of a ratio: mol/mol for
    # every species since 2026-10-19 (a trace gas used to be stored in
    # nmol/mol and screened against these, a billion times too small)
    assert _gas_thresholds(f"{NEW}_MIXING_RATIO") == (0.0, pytest.approx(5e-9))
    md_lo, md_hi = _gas_thresholds(f"{NEW}_MOLAR_DENSITY")
    assert md_lo == 0.0 and 0 < md_hi < 1e-6      # bounds x air-density envelope
    assert _gas_thresholds(f"{NEW}_MASS_DENSITY") is not None


def test_it_gets_the_qc_battery_on_its_flux(registry_with_new_gas):
    from fluxit.steps.raw.qc_tests._common import (flux_pairs, flux_symbol_for,
                                                   qn_floor_for, repeat_tol_for)

    d = pd.DataFrame({c: np.zeros(10) for c in
                      ("U@A", "V@A", "W@A", "T_SONIC@A", f"{NEW}_MIXING_RATIO@B")})
    pairs = flux_pairs({}, d)
    assert flux_symbol_for(NEW) == f"F{NEW}"
    assert f"F{NEW}" in pairs, "the new gas gets no flux-level QC"
    assert pairs[f"F{NEW}"] == [("W@A", f"{NEW}_MIXING_RATIO@B")]

    # and a scale floor in the column's own units, not a borrowed one
    assert repeat_tol_for(f"{NEW}_MIXING_RATIO@B") == 1e-12
    # a trace gas's density: 1e-3 umol/m3, as its mixing ratio's 1e-3 nmol/mol
    assert qn_floor_for(f"{NEW}_MOLAR_DENSITY@B") == pytest.approx(1e-8)


def test_it_reaches_the_output_columns(registry_with_new_gas):
    from fluxit.output_fluxnet import gas_flux_names

    assert f"F{NEW}" in gas_flux_names()


def test_its_flux_gets_a_quality_class(registry_with_new_gas):
    from fluxit.clean_fluxes import build_regular_grid, compute_severity

    n = 4
    ts = pd.date_range("2023-04-01 00:30", periods=n, freq="30min")
    df = build_regular_grid(pd.DataFrame({
        "ts_label": ts.strftime("%Y%m%d_%H%M"), f"F{NEW}": np.ones(n),
        f"F{NEW}_FMR_STAT": [0.0, 20.0, 0.0, 0.0],
        f"{NEW}_MIXING_RATIO_KID_STAT": [0.0, 0.0, 40.0, 0.0]}))
    sev = compute_severity(df, hz=10)
    assert sev["_gases"] == {f"F{NEW}": NEW}
    assert sev[f"F{NEW}"]["sev"].tolist() == [False, True, False, False]
    assert sev[f"F{NEW}"]["mod"].tolist() == [False, False, True, False]


def test_a_gas_that_is_not_declared_gets_nothing(registry_with_new_gas):
    """The other half of the rule: undeclared is unknown, not guessed."""
    from fluxit.steps.raw.filter_physical_thresholds import _gas_thresholds
    from fluxit.variables_taxonomy import get_var_type

    assert get_var_type("FSF6") == "unknown"
    assert _gas_thresholds("SF6_MIXING_RATIO") is None
    assert species_mod.molar_mass("SF6") is None

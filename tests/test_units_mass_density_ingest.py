"""A mass density declared for a molar-density variable is divided by the species' molar mass
on ingest (units.harmonize_units_on_ingest_from_metadata).

A LI-7500 logged through a Campbell datalogger reports CO2 in mg m-3 and H2O in g m-3;
EddyPro metadata calls both ``molar_density`` and a converted profile declares those units
for ``CO2_MOLAR_DENSITY`` / ``H2O_MOLAR_DENSITY``. Pint cannot cross [mass] and [substance];
the species registry can. US-MBP, US-JO1 and CEH of the 2026-09 campaign failed to onboard
on exactly this ("Cannot convert from 'milligram / meter ** 3' to 'mole / meter ** 3'").
"""
from __future__ import annotations

import pandas as pd
import pytest

from fluxit.units import harmonize_units_on_ingest_from_metadata


def _ingest(tmp_path, df, units):
    cfg = {"units.enabled": "true"}
    vids_dict = {f"vid.{k}": {"source_units": u} for k, u in units.items()}
    harmonize_units_on_ingest_from_metadata(cfg, df, vids_dict, list(units), str(tmp_path / "p.ini"))
    return df


def test_mass_density_is_divided_by_the_molar_mass(tmp_path):
    df = pd.DataFrame({"CO2_MOLAR_DENSITY": [440.095, 880.19], "H2O_MOLAR_DENSITY": [18.01528, 9.00764]})
    _ingest(tmp_path, df, {"CO2_MOLAR_DENSITY": "mg/m^3", "H2O_MOLAR_DENSITY": "g/m^3"})
    # 440.095 mg/m3 of CO2 (44.0095 g/mol) is 10 mmol/m3; 18.01528 g/m3 of water is 1 mol/m3
    assert df["CO2_MOLAR_DENSITY"].tolist() == pytest.approx([0.010, 0.020])
    assert df["H2O_MOLAR_DENSITY"].tolist() == pytest.approx([1.0, 0.5])
    assert df.attrs["_units_current"]["CO2_MOLAR_DENSITY"] == "mol/m^3"


def test_a_molar_density_still_converts_by_pint_alone(tmp_path):
    df = pd.DataFrame({"CO2_MOLAR_DENSITY": [10.0]})
    _ingest(tmp_path, df, {"CO2_MOLAR_DENSITY": "mmol/m^3"})
    assert df["CO2_MOLAR_DENSITY"].tolist() == pytest.approx([0.010])


def test_micrograms_per_cubic_metre_of_n2o(tmp_path):
    # CEH's HT8500 reports N2O in ug/m3; 44.013 ug/m3 is 1 umol/m3
    df = pd.DataFrame({"N2O_MOLAR_DENSITY": [44.013]})
    _ingest(tmp_path, df, {"N2O_MOLAR_DENSITY": "ug/m^3"})
    assert df["N2O_MOLAR_DENSITY"].tolist() == pytest.approx([1e-6])


def test_a_species_without_a_molar_mass_is_refused(tmp_path):
    df = pd.DataFrame({"XYZ_MOLAR_DENSITY": [1.0]})
    with pytest.raises(ValueError, match="molar_mass"):
        _ingest(tmp_path, df, {"XYZ_MOLAR_DENSITY": "mg/m^3"})


def test_a_trace_gas_ratio_is_stored_in_mol_per_mol(tmp_path):
    """A TGA's methane logged in nmol/mol is 1.96e-6 mol/mol inside the
    engine, like CO2 and H2O: the flux, the bounds and the QC floors assume
    it. The SI profile said nmol/mol for every gas but those two until
    2026-10-19 (REPORT-002, finding 3)."""
    df = pd.DataFrame({"CH4_MIXING_RATIO": [1962.0], "N2O_MOLE_FRACTION": [330.0]})
    _ingest(tmp_path, df, {"CH4_MIXING_RATIO": "nmol/mol", "N2O_MOLE_FRACTION": "nmol/mol"})
    assert df["CH4_MIXING_RATIO"].tolist() == pytest.approx([1.962e-6])
    assert df["N2O_MOLE_FRACTION"].tolist() == pytest.approx([3.3e-7])
    assert df.attrs["_units_current"]["CH4_MIXING_RATIO"] == "mol/mol"

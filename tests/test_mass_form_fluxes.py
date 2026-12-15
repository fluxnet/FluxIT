"""An analyser reporting a mass form must still produce a flux.

Statistics will select MMR, MMF or MMD for the covariance, and the flux step
had no branch for any of them: the density key stayed None, the flux came out
None, and the gas disappeared from the output with nothing logged. The
conversions are exact through the molar mass, so they are done rather than
the selection narrowed.
"""

from __future__ import annotations

import pytest

from fluxit.constants import MW
from fluxit.species import molar_mass
from fluxit.steps.flux.fluxes import _matter_raw

RHO_DRY = 41.0        # mol/m3
RHO_WET = 41.6        # mol/m3
COV = 2.0e-8          # (m/s) * (mol/mol) or (m/s) * (kg/kg)


def _run(var: str, cov: float, path_type: str = "closed"):
    md = {"instrument.B": {"path_type": path_type, "type": "gas_analyzer"}}
    td = {"RHO_DRY": RHO_DRY, "RHO_WET": RHO_WET}
    matter: dict = {}
    _matter_raw(matter, {var: cov}, "W@A", {}, td, md)
    return matter


def _flux(matter: dict) -> float:
    """The raw flux the call produced, from its one entry."""
    assert len(matter) == 1, f"expected one gas, got {sorted(matter)}"
    raw = next(iter(matter.values()))["raw"]
    val = raw.get("flux")
    if val is None:
        val = raw.get("raw")
    assert val is not None, f"no flux in {sorted(raw)}"
    return float(getattr(val, "magnitude", val))


def test_mass_mixing_ratio_matches_its_molar_equivalent():
    """kg of gas per kg of air, converted by MW_air / MW_gas."""
    mm_kg = molar_mass("CO2") * 1e-3
    equivalent_mr_cov = COV * MW["AIR"] / mm_kg

    mass = _flux(_run("CO2_MASS_MIXING_RATIO@B", COV))
    molar = _flux(_run("CO2_MIXING_RATIO@B", equivalent_mr_cov))
    assert mass == pytest.approx(molar, rel=1e-12)


def test_mass_density_matches_its_molar_equivalent():
    """kg/m3, converted by 1 / MW_gas."""
    mm_kg = molar_mass("CH4") * 1e-3
    equivalent_md_cov = COV / mm_kg

    mass = _flux(_run("CH4_MASS_DENSITY@B", COV, path_type="open"))
    molar = _flux(_run("CH4_MOLAR_DENSITY@B", equivalent_md_cov, path_type="open"))
    assert mass == pytest.approx(molar, rel=1e-12)


def test_an_undeclared_species_in_a_mass_form_is_refused_not_silent(caplog):
    """No molar mass means no conversion; it must say so rather than vanish."""
    with caplog.at_level("WARNING"):
        matter = _run("SF6_MASS_DENSITY@B", COV, path_type="open")
    assert not matter
    assert any("molar_mass" in r.message or "molar_mass" in str(r.msg)
               for r in caplog.records)

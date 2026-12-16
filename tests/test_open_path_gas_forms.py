"""Open-path gas means: an analyser that measures molar densities still
yields the mole fraction and the dry mixing ratio, from the ambient
molar volume, the way EddyPro's molefractions_and_mixingratios.f90 does:
chi = d * Va and r = chi / (1 - chi_h2o), the H2O of the same analyser.
Before this, an open-path site left the FLUXNET CO2, CO2_DRY, H2O,
H2O_DRY and the per-gas record counts empty (US-Jo3, LI-7500DS).
"""
from __future__ import annotations

import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.constants import RU
from fluxit.output_fluxnet import derive_sample_counts
from fluxit.steps.flux.thermodynamics import thermodynamics_driver

TA = 280.0          # K, the analyser's own air temperature
PA = 87500.0        # Pa, the analyser's own pressure (1300 m a.s.l.)
CO2_MD = 0.0144     # mol/m^3
H2O_MD = 0.143      # mol/m^3


def _mag(v):
    return getattr(v, "magnitude", v)


def _run(st):
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": "1322.8"},
          "instrument.A": {"id": "sonic", "type": "anemometer", "model": "csat3b"},
          "instrument.B": {"id": "irga", "type": "gas_analyzer", "model": "li7500ds",
                           "path_type": "open"}}
    _, _, res = thermodynamics_driver(normalize_cfg({}, "x.ini"), md, res, science_variables=slot_science(res.st), primary_h2o_ga="B")
    return res.td


def test_molar_densities_yield_mole_fraction_and_mixing_ratio():
    td = _run({"T_SONIC@A": 281.0, "TA@B": TA, "PA@B": PA,
               "CO2_MOLAR_DENSITY@B": CO2_MD, "H2O_MOLAR_DENSITY@B": H2O_MD})

    va = RU * TA / PA
    chi_h2o = H2O_MD * va
    chi_co2 = CO2_MD * va
    assert _mag(td["VA"]) == pytest.approx(va)
    assert _mag(td["H2O_MOLE_FRACTION@B"]) == pytest.approx(chi_h2o)
    assert _mag(td["H2O_MIXING_RATIO@B"]) == pytest.approx(chi_h2o / (1.0 - chi_h2o))
    assert _mag(td["CO2_MOLE_FRACTION@B"]) == pytest.approx(chi_co2)
    assert _mag(td["CO2_MIXING_RATIO@B"]) == pytest.approx(chi_co2 / (1.0 - chi_h2o))
    # the measured form is kept, and the vapour pressure agrees with the
    # mole fraction it was derived from
    assert _mag(td["CO2_MOLAR_DENSITY@B"]) == pytest.approx(CO2_MD)
    assert _mag(td["E"]) == pytest.approx(chi_h2o * PA)
    # plausible for the site: ~380 umol/mol wet, dry desert air in November
    assert 300e-6 < chi_co2 < 500e-6 and 0.002 < chi_h2o < 0.02


def test_a_closed_path_mixing_ratio_is_left_as_measured():
    td = _run({"T_SONIC@A": 281.0, "TA@B": TA, "PA@B": PA,
               "CO2_MIXING_RATIO@B": 400e-6, "H2O_MIXING_RATIO@B": 0.012})
    assert _mag(td["CO2_MIXING_RATIO@B"]) == pytest.approx(400e-6)
    assert _mag(td["H2O_MOLE_FRACTION@B"]) == pytest.approx(0.012 / 1.012)
    assert _mag(td["CO2_MOLE_FRACTION@B"]) == pytest.approx(400e-6 * (1.0 - 0.012 / 1.012))
    assert "CO2_MOLAR_DENSITY@B" not in td


def test_record_counts_come_from_the_measured_form():
    out = {"U_COUNT": 36000, "U_MISSING": 0, "T_SONIC_COUNT": 36000, "T_SONIC_MISSING": 10,
           "CO2_MOLAR_DENSITY_COUNT": 36000, "CO2_MOLAR_DENSITY_MISSING": 120,
           "H2O_MOLE_FRACTION_COUNT": 36000, "H2O_MOLE_FRACTION_MISSING": 5,
           "CH4_MIXING_RATIO_COUNT": 36000, "CH4_MIXING_RATIO_MISSING": 0}
    d = derive_sample_counts(out, 1800, 20.0)
    assert d["CO2_NR"] == 35880 and d["H2O_NR"] == 35995 and d["CH4_NR"] == 36000
    assert d["FC_NR"] == 35880 and d["LE_NR"] == 35995 and d["FCH4_NR"] == 36000
    assert "N2O_NR" not in d

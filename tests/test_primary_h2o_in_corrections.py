"""The WPL dilution term and the humidity correction of H take the station's
primary H2O analyser's water (fluxit-222).

``fluxes._find_h2o_entry`` was always asked with no preference, so both
corrections took the first water entry in the slot's matter, whatever
``output.primary_h2o_gas_analyzer`` (or the closed-path-first rule that
resolves ``RunContext.primary_h2o_ga``) named -- against run.py's comment
on ``<FLUX>_WPL_H2O_SOURCE`` and against thermodynamics, which takes its
water from the primary. Now ``fluxes_driver(..., primary_h2o_ga=)`` carries
the primary to both; without one, the first entry still answers.
"""
from __future__ import annotations

import pytest

from fluxit.aggregates import SonicResults
from fluxit.steps.flux.fluxes import (
    _apply_humidity_correction,
    _find_h2o_entry,
    _matter_wpl,
    fluxes_driver,
    h2o_humidity_fixed_point,
)

TD = {"TA": 293.15, "RHO_CP": 1200.0, "RHO_DRY": 41.0, "SIGMA": 0.01,
      "RHO_W": 0.01, "RHO_AIR": 1.2, "LAMBDA": 2.45e6, "Q": 0.008}
#: Two water analysers with clearly different water fluxes [mol m-2 s-1].
E_RAW = {"A": 1.0e-3, "B": 3.0e-3}


def _raw(flux, measure_type="MD", path_type="open"):
    return {"raw": flux, "raw_scf": flux, "scf": 1.0, "measure_type": measure_type,
            "path_type": path_type, "allow_openpath_mr": False, "mass_factor": 1.0}


def _matter():
    """Water on A (first) and on B; CO2 on C, which has no water of its own."""
    matter = {f"H2O_MOLAR_DENSITY@{h}": {"raw": _raw(e)} for h, e in E_RAW.items()}
    matter["CO2_MOLAR_DENSITY@C"] = {"raw": _raw(-8e-6)}
    st = {"H2O_MOLAR_DENSITY@A": 0.5, "H2O_MOLAR_DENSITY@B": 0.5,
          "CO2_MOLAR_DENSITY@C": 0.016}
    return matter, st


def _corrections(primary):
    """fluxes_driver's order from the water WPL on."""
    matter, st = _matter()
    energy = {"H": {"raw": {"raw": 80.0, "scf": 1.0}}}
    fx = {"matter": matter, "energy": energy}
    _matter_wpl(matter, TD, st, energy, "wpl_h2o", primary)
    _apply_humidity_correction(energy, fx, TD, primary)
    h2o_humidity_fixed_point(fx, TD, st, primary_h2o_ga=primary)
    _matter_wpl(matter, TD, st, energy, "wpl", primary)
    return fx


def test_the_primary_analysers_water_is_found_before_the_first():
    matter, _ = _matter()
    assert _find_h2o_entry(matter, "B")[0] == "H2O_MOLAR_DENSITY@B"
    assert _find_h2o_entry(matter, None)[0] == "H2O_MOLAR_DENSITY@A"
    # A primary with no water entry in the slot: the first one answers.
    assert _find_h2o_entry(matter, "Z")[0] == "H2O_MOLAR_DENSITY@A"


@pytest.mark.parametrize(("primary", "expected"), [("B", "B"), ("A", "A"), (None, "A")])
def test_both_corrections_take_the_primary_analysers_water(primary, expected):
    fx = _corrections(primary)
    water = fx["matter"][f"H2O_MOLAR_DENSITY@{expected}"]["wpl"]["flux"]
    humidity = fx["energy"]["H"]["humidity"]
    assert humidity["h2o_source"] == f"H2O_MOLAR_DENSITY@{expected}:wpl"
    wpl = fx["matter"]["CO2_MOLAR_DENSITY@C"]["wpl"]
    assert wpl["h2o_source"] == f"H2O_MOLAR_DENSITY@{expected}"
    assert wpl["E_h2o_used"] == pytest.approx(water * 0.01801528, rel=1e-4)


def test_the_primary_moves_the_numbers():
    """B's water flux is three times A's: H and the CO2 flux of C differ."""
    on_a, on_b = _corrections("A"), _corrections("B")
    h_a = on_a["energy"]["H"]["humidity"]["raw"]
    h_b = on_b["energy"]["H"]["humidity"]["raw"]
    assert h_a != pytest.approx(h_b, rel=1e-6)
    fc_a = on_a["matter"]["CO2_MOLAR_DENSITY@C"]["wpl"]["flux"]
    fc_b = on_b["matter"]["CO2_MOLAR_DENSITY@C"]["wpl"]["flux"]
    assert fc_a != pytest.approx(fc_b, rel=1e-6)


def test_an_analysers_own_water_still_comes_first():
    """The primary is the fallback of the dilution term, not a replacement:
    a gas whose analyser measures water keeps its own."""
    matter, st = _matter()
    matter["CO2_MOLAR_DENSITY@A"] = {"raw": _raw(-8e-6)}
    st["CO2_MOLAR_DENSITY@A"] = 0.016
    energy = {"H": {"raw": {"raw": 80.0, "scf": 1.0}}}
    _matter_wpl(matter, TD, st, energy, "wpl_h2o", "B")
    _matter_wpl(matter, TD, st, energy, "wpl", "B")
    assert matter["CO2_MOLAR_DENSITY@A"]["wpl"]["h2o_source"] == "H2O_MOLAR_DENSITY@A"
    assert matter["CO2_MOLAR_DENSITY@C"]["wpl"]["h2o_source"] == "H2O_MOLAR_DENSITY@B"


def _driver_res():
    """A sonic A, open-path water on B and C (B first), CO2 on D alone."""
    res = SonicResults(anemometer_id="A")
    res.cv = {
        "W@A": {"W@A": 0.09, "U@A": -0.05, "V@A": 0.002, "T_SONIC@A": 0.03,
                "H2O_MD@B": 0.001, "H2O_MD@C": 0.004, "CO2_MD@D": -0.0004},
        "U@A": {"W@A": -0.05, "U@A": 0.25, "V@A": 0.01, "T_SONIC@A": 0.01},
        "V@A": {"W@A": 0.002, "U@A": 0.01, "V@A": 0.09, "T_SONIC@A": 0.005},
        "T_SONIC@A": {"W@A": 0.03, "U@A": 0.01, "V@A": 0.005, "T_SONIC@A": 0.25},
    }
    res.td = {"TA": 293.0, "PA": 101325.0, "RHO_CP": 1210.0, "LAMBDA": 2.45e6,
              "RHO_AIR": 1.2, "RHO_DRY": 40.0, "RHO_WET": 41.5, "RHO_W": 0.008,
              "RHO_D": 1.19, "SIGMA": 0.007, "Q": 0.0066}
    res.st = {"H2O_MD@B": 0.5, "H2O_MD@C": 0.5, "CO2_MD@D": 0.015}
    res.scf = {f"W@A_{k}": 1.0 for k in ("T_SONIC@A", "U@A", "V@A", "H2O_MD@B",
                                          "H2O_MD@C", "CO2_MD@D")}
    return res


_DRIVER_MD = {f"instrument.{h}": {"type": "gas_analyzer", "path_type": "open"}
              for h in "BCD"}


@pytest.mark.parametrize(("primary", "expected"), [("C", "C"), (None, "B")])
def test_fluxes_driver_hands_the_primary_to_both_corrections(primary, expected):
    _, _, res = fluxes_driver({}, _DRIVER_MD, _driver_res(), primary_h2o_ga=primary)
    assert res.fx["energy"]["H"]["humidity"]["h2o_source"] == f"H2O_MD@{expected}:wpl"
    assert res.fx["matter"]["CO2_MD@D"]["wpl"]["h2o_source"] == f"H2O_MD@{expected}"

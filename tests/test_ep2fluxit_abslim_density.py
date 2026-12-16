"""EddyPro's absolute limits for a gas measured as a MOLAR DENSITY are mole-fraction bounds.

``test_absolute_limits.f90`` compares a density (mmol m-3) times StdVair (0.02245 m3/mol,
times 1e3 for the umol/mol gases) with ``al_co2_min/max``; the equivalent bound on a
density in mol m-3 is therefore the mole fraction divided by StdVair. Until 2026-09-14 the
converter multiplied the bound by 1e-3 as if it were entered in mmol m-3, which put every
CO2 sample (about 0.017 mol m-3) outside 0.2-0.9 and emptied CEH and US-JO1 in the
campaign of 2026-09.
"""
from __future__ import annotations

import pytest

from fluxit.ep2fluxit._eddypro import _absolute_limit_settings
from fluxit.ep2fluxit._units import EP_STD_VAIR


def _bounds(measure_type: str) -> dict[str, float]:
    ep_proj = {"test_al": "1", "filter_al": "1", "al_co2_min": "200", "al_co2_max": "900",
               "al_h2o_min": "0", "al_h2o_max": "40"}
    lines: list[str] = []
    _absolute_limit_settings(ep_proj, {"co2": measure_type, "h2o": measure_type}, {"co2", "h2o"}, lines)
    out = {}
    for line in lines:
        if line.startswith("filter_physical_thresholds.") and ("MOLAR" in line or "MIXING" in line):
            key, _, val = line.partition("=")
            out[key.strip().replace("filter_physical_thresholds.", "")] = float(val)
    return out


def test_density_bounds_are_mole_fractions_over_the_standard_molar_volume():
    b = _bounds("molar_density")
    assert b["min.CO2_MOLAR_DENSITY"] == pytest.approx(200e-6 / EP_STD_VAIR, rel=1e-5)   # 0.0089 mol/m3, written with six significant digits
    assert b["max.CO2_MOLAR_DENSITY"] == pytest.approx(900e-6 / EP_STD_VAIR, rel=1e-5)
    assert b["max.H2O_MOLAR_DENSITY"] == pytest.approx(40e-3 / EP_STD_VAIR, rel=1e-5)     # 1.78 mol/m3
    # a real CO2 density lies inside the converted range
    assert b["min.CO2_MOLAR_DENSITY"] < 0.017 < b["max.CO2_MOLAR_DENSITY"]


def test_mixing_ratio_bounds_stay_mole_fractions():
    b = _bounds("mixing_ratio")
    assert b["min.CO2_MIXING_RATIO"] == pytest.approx(200e-6)
    assert b["max.H2O_MIXING_RATIO"] == pytest.approx(40e-3)

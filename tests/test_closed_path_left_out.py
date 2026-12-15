"""A closed path's gas the first raw step could not make a mixing ratio has
no flux, and says why (task fluxit-246).

A closed-path analyser that gives a gas only as a molar density needs its
cell temperature and pressure, with their units, for the conversion
(``convert_gas_mf_to_mr``). Without them the gas used to reach the fluxes as
a molar density and get the open-path treatment, ambient WPL, which is wrong
for a closed path. Now its flux is left out, with the reason beside it as
``<FLUX>_NO_FLUX_REASON``.
"""
from __future__ import annotations

from fluxit.aggregates import SonicResults
from fluxit.run import _final_fx_value, _flatten_sa_results
from fluxit.steps.flux.fluxes import (
    _apply_humidity_correction,
    _matter_raw,
    _matter_wpl,
    closed_path_left_out,
)
from fluxit.writer import is_text_column

TD = {"TA": 293.15, "RHO_CP": 1200.0, "RHO_DRY": 41.0, "RHO_WET": 41.5,
      "SIGMA": 0.01, "RHO_W": 0.4, "RHO_AIR": 1.2, "LAMBDA": 2.45e6, "Q": 0.01}
COV = {"W@A": 1.0, "T_SONIC@A": 0.1}


def _md(path="closed", units=(None, None), model="li7200"):
    md = {"instrument.A": {"type": "anemometer", "model": "csat3b"},
          "instrument.B": {"type": "gas_analyzer", "model": model, "path_type": path}}
    for base, unit in zip(("T_CELL", "PRESS_CELL"), units):
        if unit:
            md[f"vid.{base}@B"] = {"source_units": unit}
    return md


def _fluxes(w_row, md):
    matter: dict = {}
    _matter_raw(matter, {**COV, **w_row}, "W@A", {}, TD, md)
    energy = {"H": {"raw": {"raw": 100.0, "scf": 1.0}}}
    fx = {"matter": matter, "energy": energy}
    st = {k: 0.016 for k in w_row}
    _matter_wpl(matter, TD, st, energy, "wpl_h2o")
    _matter_wpl(matter, TD, st, energy, "wpl")
    _apply_humidity_correction(energy, fx, TD)
    sa = SonicResults(anemometer_id="A")
    sa.fx, sa.td = fx, {}
    out: dict = {}
    _flatten_sa_results("A", sa, {}, out)
    return matter, out


MD_ONLY = {"CO2_MOLAR_DENSITY@B": 1e-4, "H2O_MOLAR_DENSITY@B": 2e-3}


def test_an_unconverted_closed_path_gas_has_no_flux_and_says_why():
    matter, out = _fluxes(MD_ONLY, _md())
    for var in MD_ONLY:
        assert "raw" not in matter[var] and "wpl" not in matter[var]
        assert _final_fx_value(matter[var]) is None
    for name in ("FC@B", "FH2O@B", "FC@B_UNCORR", "FC_UNCORR@B", "LE"):
        assert name not in out
    reason = out["FC_NO_FLUX_REASON@B"]
    assert "CO2 is logged only as a molar density on the closed-path analyser B" in reason
    assert "T_CELL@B and PRESS_CELL@B declare no source_units" in reason
    assert "FH2O_NO_FLUX_REASON@B" in out
    # H keeps its value, uncorrected for humidity: there is no water flux.
    assert out["H"] == 100.0


def test_the_reason_names_only_the_undeclared_key():
    left = closed_path_left_out(MD_ONLY, _md(units=("degC", None)))
    assert "PRESS_CELL@B declares no source_units" in left["CO2_MOLAR_DENSITY@B"]
    assert "T_CELL@B declare" not in left["CO2_MOLAR_DENSITY@B"]


def test_declared_units_without_the_cell_columns_say_the_data_lacks_them():
    left = closed_path_left_out(MD_ONLY, _md(units=("degC", "kPa")))
    assert "T_CELL@B and PRESS_CELL@B are not both in the data" in left["CO2_MOLAR_DENSITY@B"]


def test_an_open_path_molar_density_keeps_its_flux():
    md = _md(path="open", model="li7500ds")
    assert closed_path_left_out(MD_ONLY, md) == {}
    matter, out = _fluxes(MD_ONLY, md)
    assert "raw" in matter["CO2_MOLAR_DENSITY@B"]
    assert not any(k.endswith("_NO_FLUX_REASON@B") for k in out)


def test_a_closed_path_mixing_ratio_and_its_density_echo_are_untouched():
    rows = {"CO2_MIXING_RATIO@B": 1e-7, "CO2_MOLAR_DENSITY@B": 1e-4,
            "H2O_MIXING_RATIO@B": 1e-5}
    assert closed_path_left_out(rows, _md()) == {}
    matter, out = _fluxes(rows, _md())
    assert _final_fx_value(matter["CO2_MIXING_RATIO@B"]) is not None
    assert not any(k.endswith("_NO_FLUX_REASON@B") for k in out)


def test_the_reason_is_a_text_column():
    assert is_text_column("FC_NO_FLUX_REASON")
    assert is_text_column("FH2O_NO_FLUX_REASON")

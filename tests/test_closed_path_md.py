"""Closed-path molar density -> mixing ratio, point by point with cell T/P.

A closed-path analyzer reporting a gas only as molar density used to get
the open-path treatment (flux = cov(w, rho) + WPL with ambient terms). The
first raw step now converts it: chi = rho R T_cell / P_cell, then dries it
with the analyzer's H2O like any mole fraction.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit.constants import RU
from fluxit.steps.raw import convert_gas_mf_to_mr as C

N = 500


def _frame(with_cell=True, extra_mr=False):
    rng = np.random.default_rng(0)
    t_cell_c = 30.0 + 0.2 * rng.standard_normal(N)          # degC
    p_cell_kpa = 98.0 + 0.1 * rng.standard_normal(N)        # kPa
    t_k, p_pa = t_cell_c + 273.15, p_cell_kpa * 1000.0
    chi_w = 0.012 + 1e-4 * rng.standard_normal(N)
    chi_c = 410e-6 + 1e-6 * rng.standard_normal(N)
    rho_w = chi_w * p_pa / (RU * t_k)                       # mol/m^3
    rho_c = chi_c * p_pa / (RU * t_k)
    cols = {"W@A": rng.standard_normal(N),
            "CO2_MOLAR_DENSITY@B": rho_c, "H2O_MOLAR_DENSITY@B": rho_w}
    if with_cell:
        cols["T_CELL@B"] = t_cell_c
        cols["PRESS_CELL@B"] = p_cell_kpa
    if extra_mr:
        cols["CO2_MIXING_RATIO@B"] = chi_c / (1 - chi_w)
    d = pd.DataFrame(cols)
    d.attrs["vid_type_map"] = {c: "gas_analyzer" for c in cols if c.endswith("@B")}
    d.attrs["_units_current"] = {"CO2_MOLAR_DENSITY@B": "mol/m^3",
                                 "H2O_MOLAR_DENSITY@B": "mol/m^3"}
    return d, chi_c, chi_w


def _md(path="closed", declare=True):
    md = {"instrument.B": {"type": "gas_analyzer", "path_type": path}}
    if declare:
        md["vid.T_CELL@B"] = {"source_units": "degC"}
        md["vid.PRESS_CELL@B"] = {"source_units": "kPa"}
    return md


def _run(d, md):
    res = SimpleNamespace(raw={})
    C.convert_gas_mf_to_mr_driver({}, md, d, res)
    return res


def test_closed_path_md_only_becomes_dry_mixing_ratio():
    d, chi_c, chi_w = _frame()
    res = _run(d, _md())
    assert "CO2_MIXING_RATIO@B" in d.columns and "H2O_MIXING_RATIO@B" in d.columns
    assert "CO2_MOLAR_DENSITY@B" not in d.columns
    np.testing.assert_allclose(d["CO2_MIXING_RATIO@B"], chi_c / (1 - chi_w), rtol=1e-12)
    np.testing.assert_allclose(d["H2O_MIXING_RATIO@B"], chi_w / (1 - chi_w), rtol=1e-12)
    assert set(res.raw["md_to_mf_converted"]) == {"CO2_MOLAR_DENSITY@B", "H2O_MOLAR_DENSITY@B"}
    assert d.attrs["vid_type_map"]["CO2_MIXING_RATIO@B"] == "gas_analyzer"


def test_without_declared_cell_units_nothing_is_converted_and_it_says_so(caplog):
    d, *_ = _frame()
    with caplog.at_level("WARNING", logger="fluxit"):
        res = _run(d, _md(declare=False))
    assert "CO2_MOLAR_DENSITY@B" in d.columns
    assert "no flux is computed" in caplog.text
    assert set(res.raw["md_closed_path_unconverted"]) == {"CO2_MOLAR_DENSITY@B",
                                                          "H2O_MOLAR_DENSITY@B"}


def test_without_cell_columns_nothing_is_converted():
    d, *_ = _frame(with_cell=False)
    res = _run(d, _md())
    assert "CO2_MOLAR_DENSITY@B" in d.columns and "md_to_mf_converted" not in res.raw


def test_open_path_molar_density_is_left_alone():
    d, *_ = _frame()
    res = _run(d, _md(path="open"))
    assert "CO2_MOLAR_DENSITY@B" in d.columns and "H2O_MOLAR_DENSITY@B" in d.columns
    assert "md_to_mf_converted" not in res.raw and "md_closed_path_unconverted" not in res.raw


def test_md_alongside_mr_of_the_same_species_is_not_converted():
    d, *_ = _frame(extra_mr=True)
    _run(d, _md())
    # CO2 has an MR: its MD stays an echo; H2O is MD-only and is converted
    assert "CO2_MOLAR_DENSITY@B" in d.columns
    assert "H2O_MIXING_RATIO@B" in d.columns


@pytest.mark.parametrize("path, declare, bases, expected", [
    ("closed", True, ["CO2_MOLAR_DENSITY", "H2O_MOLAR_DENSITY"],
     {"CO2_MOLAR_DENSITY": "CO2_MIXING_RATIO", "H2O_MOLAR_DENSITY": "H2O_MIXING_RATIO"}),
    ("closed", False, ["CO2_MOLAR_DENSITY", "H2O_MOLAR_DENSITY"],
     {"CO2_MOLAR_DENSITY": "CO2_MOLAR_DENSITY", "H2O_MOLAR_DENSITY": "H2O_MOLAR_DENSITY"}),
    ("open", True, ["CO2_MOLAR_DENSITY", "H2O_MOLAR_DENSITY"],
     {"CO2_MOLAR_DENSITY": "CO2_MOLAR_DENSITY", "H2O_MOLAR_DENSITY": "H2O_MOLAR_DENSITY"}),
    ("closed", False, ["CO2_MOLE_FRACTION", "H2O_MOLE_FRACTION"],
     {"CO2_MOLE_FRACTION": "CO2_MIXING_RATIO", "H2O_MOLE_FRACTION": "H2O_MIXING_RATIO"}),
    ("closed", False, ["CO2_MOLE_FRACTION"], {"CO2_MOLE_FRACTION": "CO2_MOLE_FRACTION"}),
])
def test_converted_gas_bases_predicts_the_step(path, declare, bases, expected):
    vids = {}
    if declare:
        vids = {"vid.T_CELL@B": {"source_units": "degC"},
                "vid.PRESS_CELL@B": {"source_units": "kPa"}}
    assert C.converted_gas_bases("B", bases + ["T_CELL", "PRESS_CELL"], path, vids) \
        == {**expected}


def test_prediction_agrees_with_the_driver_on_the_md_frame():
    d, *_ = _frame()
    before = [c.split("@")[0] for c in d.columns if c.endswith("@B")]
    pred = C.converted_gas_bases("B", before, "closed",
                                 {"vid.T_CELL@B": {"source_units": "degC"},
                                  "vid.PRESS_CELL@B": {"source_units": "kPa"}})
    _run(d, _md())
    after = {c.split("@")[0] for c in d.columns if c.endswith("@B")}
    assert {pred[b] for b in pred} <= after


# ── The finding (fluxit-246): a closed path it cannot convert is a To do ──

_VAL_COLS = ["U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MOLAR_DENSITY@B",
             "H2O_MOLAR_DENSITY@B", "T_CELL@B", "PRESS_CELL@B"]


def _val_md(path="closed", units=("degC", "kPa"), columns=_VAL_COLS, model="li7200"):
    md = {"instrument.A": {"type": "anemometer", "model": "csat3b"},
          "instrument.B": {"type": "gas_analyzer", "model": model, "path_type": path},
          "profile.p": {"columns": ", ".join(columns)}}
    for base, unit in zip(("T_CELL", "PRESS_CELL"), units):
        if unit:
            md[f"vid.{base}@B"] = {"source_units": unit}
    return md


def _cell_findings(md):
    from fluxit.metadata_validation import validate_metadata
    return [f for f in validate_metadata(md).findings
            if f.code == "closed-path-cell-units-missing"]


def test_a_closed_path_without_cell_units_is_a_finding_naming_the_gases_and_keys():
    found = _cell_findings(_val_md(units=(None, None)))
    assert len(found) == 1
    f = found[0]
    assert f.level == "warning" and f.subject == "instrument.B"
    assert "CO2, H2O" in f.message
    assert "vid.T_CELL@B.source_units" in f.message
    assert "vid.PRESS_CELL@B.source_units" in f.message
    assert "no CO2, H2O flux is computed" in f.message


def test_one_cell_unit_missing_names_only_that_key():
    (f,) = _cell_findings(_val_md(units=("degC", None)))
    assert "vid.PRESS_CELL@B.source_units" in f.message
    assert "T_CELL@B.source_units" not in f.message


def test_a_cell_variable_not_logged_is_said():
    cols = [c for c in _VAL_COLS if c != "PRESS_CELL@B"]
    (f,) = _cell_findings(_val_md(units=(None, None), columns=cols))
    assert "PRESS_CELL@B is not among the profile's columns" in f.message


@pytest.mark.parametrize("kwargs", [
    {},                                                   # units declared
    {"path": "open", "model": "li7500ds", "units": (None, None)},
    {"units": (None, None),                               # MR beside the MD
     "columns": _VAL_COLS + ["CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"]},
])
def test_no_finding_where_nothing_is_left_out(kwargs):
    assert _cell_findings(_val_md(**kwargs)) == []


def test_the_finding_agrees_with_the_step():
    md = _val_md(units=(None, None))
    assert C.cell_units_undeclared(md, "B") == ["T_CELL@B", "PRESS_CELL@B"]
    assert C.cell_units_undeclared(_val_md(), "B") == []
    assert C.molar_density_only_species({"CO2": {"MD"}, "H2O": {"MD", "MR"}}) == ["CO2"]


# ── No switch (fluxit-155): a mole fraction is always converted when water is there ──

def _mf_frame(with_h2o=True):
    rng = np.random.default_rng(1)
    chi_w = 0.012 + 1e-4 * rng.standard_normal(N)
    chi_c = 410e-6 + 1e-6 * rng.standard_normal(N)
    cols = {"W@A": rng.standard_normal(N), "CO2_MOLE_FRACTION@B": chi_c}
    if with_h2o:
        cols["H2O_MOLE_FRACTION@B"] = chi_w
    d = pd.DataFrame(cols)
    d.attrs["vid_type_map"] = {c: "gas_analyzer" for c in cols if c.endswith("@B")}
    return d, chi_c, chi_w


@pytest.mark.parametrize("cfg", [
    {}, {"raw.convert_gas_mf_to_mr": "none"}, {"raw.convert_gas_mf_to_mr": "off"}])
def test_a_mole_fraction_is_converted_whatever_the_project_says(cfg):
    # The key is gone: a leftover "none" is read by nothing.
    d, chi_c, chi_w = _mf_frame()
    res = SimpleNamespace(raw={})
    C.convert_gas_mf_to_mr_driver(cfg, _md(declare=False), d, res)
    assert "CO2_MOLE_FRACTION@B" not in d.columns
    np.testing.assert_allclose(d["CO2_MIXING_RATIO@B"], chi_c / (1 - chi_w), rtol=1e-12)
    np.testing.assert_allclose(d["H2O_MIXING_RATIO@B"], chi_w / (1 - chi_w), rtol=1e-12)
    assert set(res.raw["mf_to_mr_converted"]) == {"CO2_MOLE_FRACTION@B", "H2O_MOLE_FRACTION@B"}


def test_a_closed_path_molar_density_is_converted_whatever_the_project_says():
    d, chi_c, chi_w = _frame()
    res = SimpleNamespace(raw={})
    C.convert_gas_mf_to_mr_driver({"raw.convert_gas_mf_to_mr": "none"}, _md(), d, res)
    np.testing.assert_allclose(d["CO2_MIXING_RATIO@B"], chi_c / (1 - chi_w), rtol=1e-12)


def test_without_water_on_the_analyser_the_mole_fraction_stays():
    d, chi_c, _ = _mf_frame(with_h2o=False)
    res = SimpleNamespace(raw={})
    C.convert_gas_mf_to_mr_driver({}, _md(declare=False), d, res)
    np.testing.assert_array_equal(d["CO2_MOLE_FRACTION@B"], chi_c)
    assert "CO2_MIXING_RATIO@B" not in d.columns and "mf_to_mr_converted" not in res.raw


def test_the_step_has_no_switch_and_no_pinned_key():
    from fluxit.recipe import REDUCTION_RECIPE
    from fluxit.steps.raw.pipeline import RAW_PIPELINE

    step = next(s for s in RAW_PIPELINE if s.name == "convert_gas_mf_to_mr")
    assert step.switch is False
    assert "raw.convert_gas_mf_to_mr" not in REDUCTION_RECIPE
    assert "raw.convert_gas_mf_to_mr.failure_policy" in REDUCTION_RECIPE

"""Biomet means are output columns, under their FLUXNET names.

The owner's rule (2026-09-13): the per-slot biomet means go to the flux
output. The FLUXNET name belongs to the instrument that measures the
quantity -- the biomet station's for TA, PA, RH, radiation, soil and
precipitation, the sonic's for WS and WD -- and the other measurement is
written with a suffix naming its source. An EC column is never overwritten.
"""
from __future__ import annotations

import math

from fluxit.biomet import biomet_output_names
from fluxit.run import _biomet_output_columns, _merge_biomet_into_output, _output_schema
from fluxit.units import _scale_metrics_for_output
from fluxit.variables_taxonomy import get_var_type


def test_smartflux_labels_become_fluxnet_names_and_never_share_one():
    names = biomet_output_names(["ALB", "RG", "SWIN", "RN", "SHF", "P_RAIN", "PPFD",
                                 "SWC", "TS", "TC", "VIN"])
    assert names["SWIN"] == "SW_IN" and names["RN"] == "NETRAD" and names["SHF"] == "G"
    assert names["P_RAIN"] == "P" and names["PPFD"] == "PPFD_IN" and names["TC"] == "T_CANOPY"
    # RG is global radiation too, but SWIN has the FLUXNET name.
    assert names["RG"] == "RG"
    assert biomet_output_names(["RG", "TA"])["RG"] == "SW_IN"
    # A label with no FLUXNET name is written as it is.
    assert names["VIN"] == "VIN" and names["ALB"] == "ALB"
    assert len(set(names.values())) == len(names)


def test_the_merge_gives_the_fluxnet_name_to_the_measuring_instrument():
    out = {"TA": 280.0, "PA": 87000.0, "WS": 2.0, "WD": 100.0, "TA_USED": 282.5, "H": 10.0}
    units = {"TA": "K", "PA": "Pa", "WS": "m/s"}
    bm = {"TA": 282.5, "PA": 102000.0, "RH": 41.0, "SWIN": 350.0, "WS": 3.0, "WD": 120.0,
          "P_RAIN": 0.2}
    bm_units = {"TA": "K", "PA": "Pa", "RH": "percent", "SWIN": "W/m^2", "WS": "m/s",
                "WD": "deg", "P_RAIN": "mm"}
    merged = _merge_biomet_into_output(dict(out), bm, bm_units, units)
    # Air temperature and pressure: biomet under the FLUXNET name, EC beside it.
    assert merged["TA"] == 282.5 and merged["TA_EC"] == 280.0
    assert merged["PA"] == 102000.0 and merged["PA_EC"] == 87000.0
    assert merged["RH"] == 41.0 and "RH_EC" not in merged   # the EC system has no RH
    # Wind: the sonic keeps the FLUXNET name, the biomet anemometer is suffixed.
    assert merged["WS"] == 2.0 and merged["WS_BIOMET"] == 3.0
    assert merged["WD"] == 100.0 and merged["WD_BIOMET"] == 120.0
    assert merged["SW_IN"] == 350.0 and merged["P"] == 0.2
    assert merged["TA_USED"] == 282.5 and merged["H"] == 10.0
    assert units["TA_EC"] == "K" and units["TA"] == "K" and units["P"] == "mm"


def test_the_merge_never_overwrites_an_ec_column():
    # Under the SI profile the EC pressure is still "P" when the merge runs.
    merged = _merge_biomet_into_output({"P": 87000.0}, {"P_RAIN": 0.2}, {"P_RAIN": "mm"}, {})
    assert merged["P"] == 87000.0 and merged["P_BIOMET"] == 0.2
    assert _merge_biomet_into_output({"H": 1.0}, None, None, {}) == {"H": 1.0}


def test_a_positioned_column_takes_the_fluxnet_name_when_it_is_the_only_one():
    """The GHG week's CNR4 is wired at _1_1_2, so the store keeps SWIN_1_1_2
    and the output had no SW_IN for gap filling (fluxit-187)."""
    names = biomet_output_names(["TA", "RH", "SWIN_1_1_2", "SWOUT_1_1_2", "LWIN_1_1_2",
                                 "LWOUT_1_1_2", "RN_1_1_2", "ALB_1_1_2", "TCNR_C_1_1_2",
                                 "SHF", "SHF_2_1_1", "TS", "TS_2_1_1", "TS_3_1_1", "ADC_7_1_1"])
    assert names["SWIN_1_1_2"] == "SW_IN" and names["SWOUT_1_1_2"] == "SW_OUT"
    assert names["LWIN_1_1_2"] == "LW_IN" and names["LWOUT_1_1_2"] == "LW_OUT"
    assert names["RN_1_1_2"] == "NETRAD" and names["ALB_1_1_2"] == "ALB"
    # A primary claims the name: the positioned sensor keeps its own.
    assert names["SHF"] == "G" and names["SHF_2_1_1"] == "SHF_2_1_1"
    assert names["TS"] == "TS" and names["TS_2_1_1"] == "TS_2_1_1"
    # A label with no FLUXNET name, or a logger channel, keeps its own.
    assert names["TCNR_C_1_1_2"] == "TCNR_C_1_1_2" and names["ADC_7_1_1"] == "ADC_7_1_1"
    assert list(names) == ["TA", "RH", "SWIN_1_1_2", "SWOUT_1_1_2", "LWIN_1_1_2",
                           "LWOUT_1_1_2", "RN_1_1_2", "ALB_1_1_2", "TCNR_C_1_1_2",
                           "SHF", "SHF_2_1_1", "TS", "TS_2_1_1", "TS_3_1_1", "ADC_7_1_1"]
    # Two positioned sensors of one variable and no primary: neither is chosen.
    two = biomet_output_names(["TS_2_1_1", "TS_3_1_1"])
    assert two == {"TS_2_1_1": "TS_2_1_1", "TS_3_1_1": "TS_3_1_1"}
    # A positioned SW_IN loses to a bare RG, which is global radiation too.
    assert biomet_output_names(["RG", "SWIN_1_1_2"]) == {"RG": "SW_IN", "SWIN_1_1_2": "SWIN_1_1_2"}
    assert biomet_output_names(["SWIN", "SWIN_1_1_2"])["SWIN_1_1_2"] == "SWIN_1_1_2"


def test_the_schema_reserves_a_suffixed_form_only_where_an_ec_column_can_clash():
    """The writer writes every schema column, so a suffixed form reserved for
    every biomet variable was an always-empty column per variable (fluxit-187)."""
    class Bundle:
        enabled = True
        vars = ("TA", "SWIN", "WS")
    assert _biomet_output_columns(Bundle()) == ["TA", "SW_IN", "WS"]
    assert _biomet_output_columns(Bundle(), {"TA", "WS", "H"}) == [
        "TA", "TA_EC", "SW_IN", "WS", "WS_BIOMET"]
    view = {"flat": {}, "profiles": {"profile.p": {"columns": "U@A, V@A, W@A, T_SONIC@A",
                                                    "expected_cols": "4"}}}
    ec = _output_schema({}, [view])
    keys = _output_schema({}, [view], Bundle())
    assert keys[:len(ec)] == ec and "SW_IN" in keys and "SW_IN_BIOMET" not in keys
    assert ("WS_BIOMET" in keys) == ("WS" in ec) and ("TA_EC" in keys) == ("TA" in ec)
    assert not _biomet_output_columns(None)


def test_biomet_columns_are_typed_and_written_in_fluxnet_units():
    assert get_var_type("TA_EC") == "temperature" and get_var_type("WS_BIOMET") == "wind_speed"
    cfg = {"units.enabled": "true", "units.output_profile": "FLUXNET"}
    flat = {"TA": 282.5, "TA_EC": 280.0, "P": 0.2, "SWC": 0.25, "SW_IN": 350.0, "PA_EC": 87000.0}
    units = {"TA": "K", "TA_EC": "K", "P": "mm", "SWC": "1", "SW_IN": "W/m^2", "PA_EC": "Pa"}
    out = _scale_metrics_for_output(cfg, flat, units, "")
    assert math.isclose(out["TA"], 9.35) and math.isclose(out["TA_EC"], 6.85)
    assert out["P"] == 0.2                 # precipitation stays mm, not "pressure"
    assert math.isclose(out["SWC"], 25.0)  # percent in FLUXNET
    assert out["SW_IN"] == 350.0 and math.isclose(out["PA_EC"], 87.0)

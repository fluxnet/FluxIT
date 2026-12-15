"""A pipeline leaves a science variable out: ``[variables] leave_out`` (fluxit-217).

A high-frequency variable left out is dropped where the half-hour's frame is
read, so no flux is made from it and the output has no column for it; a
biomet variable left out is not used and the thermodynamics fall to the next
source; the sonic's components and temperature, and a name the station does
not have, are refused with one line. The setting is part of the cache's
identity and the defaults file names it.
"""
from __future__ import annotations

import logging

import pandas as pd
import pytest
from test_reuse_cache_identity import T0, T1, T2, T3, _rows
from test_reuse_cache_identity import site as site  # noqa: PLC0414

from fluxit import defaults, leave_out, reuse
from fluxit.biomet import BiometBundle

HF = ["CO2_MIXING_RATIO@B", "GA_DIAG@B", "H2O_MIXING_RATIO@B", "PA@B",
      "SA_DIAG@A", "T_SONIC@A", "U@A", "V@A", "W@A"]


# ── The setting ───────────────────────────────────────────────────────

def test_the_names_are_read_in_order_each_once():
    cfg = {"variables.leave_out": " CH4_MOLAR_DENSITY@C, TA ,\nCH4_MOLAR_DENSITY@C,"}
    assert leave_out.names(cfg) == ["CH4_MOLAR_DENSITY@C", "TA"]
    assert leave_out.hf_names(cfg) == {"CH4_MOLAR_DENSITY@C"}
    assert leave_out.biomet_names(cfg) == {"TA"}
    assert leave_out.names({}) == []


def test_everything_is_in_by_default_and_the_defaults_file_says_so():
    assert leave_out.DEFAULT_LEAVE_OUT == ""
    assert defaults.sub_settings()["variables.leave_out"] == ""
    assert not leave_out.resolve({}, HF, ["TA", "RH"])


def test_the_setting_is_part_of_the_cache_identity():
    plain = reuse.cache_identity({}).hex
    assert reuse.cache_identity({"variables.leave_out": ""}).hex == plain
    assert reuse.cache_identity({"variables.leave_out": "CO2_MIXING_RATIO@B"}).hex != plain


@pytest.mark.parametrize("name", ["U@A", "V@A", "W@A", "T_SONIC@A"])
def test_the_sonic_cannot_be_left_out(name):
    with pytest.raises(leave_out.LeaveOutError, match="sonic") as e:
        leave_out.resolve({"variables.leave_out": name}, HF, [])
    assert "\n" not in str(e.value)


@pytest.mark.parametrize("name", ["CH4_MOLAR_DENSITY@C", "SA_DIAG@A", "SW_IN"])
def test_a_name_the_station_does_not_have_is_refused(name):
    with pytest.raises(leave_out.LeaveOutError, match="does not have") as e:
        leave_out.resolve({"variables.leave_out": name}, HF, ["TA", "RH"])
    assert "\n" not in str(e.value)
    assert name in str(e.value)


def test_without_a_store_a_high_frequency_name_is_not_checked():
    got = leave_out.resolve({"variables.leave_out": "CH4_MOLAR_DENSITY@C, TA"}, None, ["TA"])
    assert got.hf == {"CH4_MOLAR_DENSITY@C"} and got.biomet == {"TA"}
    with pytest.raises(leave_out.LeaveOutError, match="sonic"):
        leave_out.resolve({"variables.leave_out": "W@A"}, None, [])


# ── The frame and the biomet ──────────────────────────────────────────

def test_the_runs_science_variables_are_the_columns_less_those_left_out():
    """What the run hands thermodynamics (fluxit-219): the science columns,
    as ``fluxit variables`` lists them, less the left-out ones, each once."""
    cols = ["U@A", "V@A", "W@A", "T_SONIC@A", "DIAG@A", "CO2_MIXING_RATIO@B",
            "H2O_MIXING_RATIO@B", "T_CELL@B", "CH4_MOLAR_DENSITY@C", "PA@B",
            "CO2_MIXING_RATIO@B"]
    assert leave_out.science_variables(cols, {"CH4_MOLAR_DENSITY@C"}) == tuple(
        c for c in dict.fromkeys(cols)
        if leave_out.is_hf_science(c) and c != "CH4_MOLAR_DENSITY@C")
    assert "DIAG@A" not in leave_out.science_variables(cols)
    assert "CH4_MOLAR_DENSITY@C" in leave_out.science_variables(cols)


def test_a_left_out_column_leaves_the_frame_and_its_attrs():
    d = pd.DataFrame({c: [1.0, 2.0] for c in ("U@A", "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B")})
    d.attrs = {"vid_type_map": {"U@A": "anemometer", "CO2_MIXING_RATIO@B": "gas_analyzer"},
               "_stat_cols": ["U@A", "CO2_MIXING_RATIO@B"],
               "_orig_cols": {"co2": "CO2_MIXING_RATIO@B", "u": "U@A"},
               "_slot_timestamp": 7}
    out = leave_out.drop_columns(d, {"CO2_MIXING_RATIO@B"})
    assert list(out.columns) == ["U@A", "H2O_MIXING_RATIO@B"]
    assert out.attrs == {"vid_type_map": {"U@A": "anemometer"}, "_stat_cols": ["U@A"],
                         "_orig_cols": {"u": "U@A"}, "_slot_timestamp": 7}
    assert list(d.columns) == ["U@A", "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"]
    assert leave_out.drop_columns(d, set()) is d


def test_a_left_out_biomet_variable_is_in_no_slot():
    b = BiometBundle(True, {1: {"TA": 290.0, "RH": 50.0}}, ["TA", "RH"],
                     {"TA": "K", "RH": "percent"}, True, extremes={1: {"TA": (1, 2, 3)}})
    out = leave_out.without_biomet(b, {"TA"})
    assert out.by_slot == {1: {"RH": 50.0}} and out.vars == ["RH"]
    assert out.units == {"RH": "percent"} and out.extremes == {1: {}}
    assert b.vars == ["TA", "RH"]


@pytest.mark.parametrize(("cfg", "name", "biomet", "hf", "says"), [
    ({}, "TA", ["TA", "RH"], HF, "TA comes from the sonic temperature"),
    ({}, "TA", ["TA", "TA_1_2_1"], HF, "TA comes from biomet TA_1_2_1"),
    ({}, "TA", ["TA"], [*HF, "TA@B"], "TA comes from the high-frequency TA@B"),
    ({"biomet.thermodynamics.TA": "TA_X"}, "TA_X", ["TA_X", "TA"], HF, "TA comes from biomet TA"),
    ({}, "PA", ["PA"], HF, "PA comes from the high-frequency PA@B"),
    ({}, "PA", ["PA"], ["U@A"], "PA comes from the pressure at the station's elevation"),
    ({}, "RH", ["RH"], HF, "no other source"),
    ({}, "SW_IN", ["SW_IN"], HF, "reads it nowhere else"),
])
def test_what_takes_a_biomet_variables_place(cfg, name, biomet, hf, says):
    assert says in leave_out.what_takes_its_place(cfg, name, biomet, hf)


def test_the_log_says_it_once_per_variable(caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    cfg = {"variables.leave_out": "TA, CO2_MIXING_RATIO@B"}
    left = leave_out.resolve(cfg, HF, ["TA", "RH"])
    leave_out.log_biomet(cfg, left, ["TA", "RH"], HF)
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [
        "[variables] leave_out: biomet TA is not used; TA comes from the sonic temperature.",
        "[variables] leave_out: CO2_MIXING_RATIO@B left out of every half-hour."]


# ── A run ─────────────────────────────────────────────────────────────

def _project(site, out, names=""):
    lines = f"[variables]\nleave_out = {names}\n" if names else ""
    return site["write_project"](out, raw_lines=lines)


def test_a_gas_left_out_has_no_flux_and_no_column_and_the_rest_is_the_same(site):
    out1 = _project(site, "out1")
    site["cli"]("run")
    full = _rows(out1)
    out2 = _project(site, "out2", "CO2_MIXING_RATIO@B")
    site["cli"]("run")
    less = _rows(out2)
    # Another cache identity: nothing reused from the run that had CO2.
    assert (less["reason"] == "processed").all(), less["reason"]
    gone = [c for c in full.columns if c not in less.columns]
    assert gone and not [c for c in less.columns if c not in full.columns]
    # Every column that went is CO2's: its statistics, flux (FC) and storage (SC).
    assert not [c for c in gone if "CO2" not in c and not c.startswith(("FC", "SC"))], gone
    assert not [c for c in less.columns if "CO2" in c], list(less.columns)
    common = [c for c in less.columns if c != "reason"]
    pd.testing.assert_frame_equal(full.loc[[T0, T1, T2, T3], common],
                                  less.loc[[T0, T1, T2, T3], common], check_exact=True)


@pytest.mark.parametrize(("names", "says"), [("W@A", "sonic"),
                                             ("CH4_MOLAR_DENSITY@C", "does not have")])
def test_a_run_refuses_what_it_cannot_leave_out(site, names, says):
    _project(site, "out1", names)
    with pytest.raises(leave_out.LeaveOutError, match=says):
        site["cli"]("run")

"""The bounds the physical screen would apply, per column, without a run
(fluxit-142): ``filter_physical_thresholds.screen_plan`` and the station-level
``fluxit.threshold_bounds.threshold_bounds`` a UI calls.

The plan is the screen's own path from settings to bounds, so every test of
what it lists is checked against what the screen records when it runs.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.steps.raw import filter_physical_thresholds as fpt
from fluxit.steps.raw.filter_physical_thresholds import (
    DEFAULT_THRESHOLDS,
    KIND_BY_JOINT,
    KIND_COLUMN,
    KIND_JOINT,
    SOURCE_DEFAULT,
    SOURCE_NONE,
    SOURCE_OVERRIDE,
    SOURCE_SPECIES,
    _gas_thresholds,
    filter_physical_thresholds_driver,
    screen_plan,
)
from fluxit.threshold_bounds import threshold_bounds

N = 200


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    d = pd.DataFrame({
        "U@A": rng.normal(2.0, 0.5, N),
        "V@A": rng.normal(0.5, 0.5, N),
        "W@A": rng.normal(0.0, 0.2, N),
        "T_SONIC@A": rng.normal(290.0, 0.3, N),
        "CO2_MIXING_RATIO@B": rng.normal(420e-6, 1e-6, N),
        "CO2_MOLAR_DENSITY@C": rng.normal(0.016, 1e-4, N),
        "T_CELL@B": rng.normal(24.0, 0.05, N),          # degC, as the logger wrote it
        "PRESS_CELL@C": rng.normal(98.0, 0.1, N),       # no source_units: unknown unit
        "MYSTERY@A": rng.normal(1.0, 0.1, N),           # nothing bounds it
    })
    d.attrs["_units_current"] = {"U@A": "m/s", "V@A": "m/s", "W@A": "m/s",
                                 "T_SONIC@A": "K", "CO2_MIXING_RATIO@B": "mol/mol",
                                 "CO2_MOLAR_DENSITY@C": "mol/m^3"}
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}
    return d


_MD = {"vid.T_CELL@B": {"source_units": "degC"}}


def _cfg(extra=None):
    return normalize_cfg({"raw.filter_physical_thresholds": "default", **(extra or {})}, "x.ini")


def _plan(extra=None, part="all"):
    return {p.column: p for p in screen_plan(_cfg(extra), _MD, _frame(), part, warn=False)}


def _recorded(extra=None, part="all") -> dict[str, float]:
    res = SonicResults(anemometer_id="A")
    _, _, _, res = filter_physical_thresholds_driver(_cfg(extra), _MD, _frame(), res, part=part)
    return {k[len(fpt.BOUND_PREFIX):]: float(getattr(v, "magnitude", v))
            for k, v in res.raw.items() if str(k).startswith(fpt.BOUND_PREFIX)}


def _applied(plan: dict) -> dict[str, float]:
    out = {}
    for p in plan.values():
        if p.screened and p.kind != KIND_BY_JOINT:
            out[f"min.{p.column}"], out[f"max.{p.column}"] = p.min, p.max
    return out


def test_a_default_comes_from_the_table_in_the_columns_unit():
    w = _plan()["W@A"]
    assert (w.kind, w.part, w.screened) == (KIND_COLUMN, "rest", True)
    assert (w.min, w.max) == DEFAULT_THRESHOLDS["W"]
    assert (w.source_min, w.source_max) == (SOURCE_DEFAULT, SOURCE_DEFAULT)
    assert w.unit == w.override_unit == "m/s"


def test_an_override_names_its_bound_and_leaves_the_other_to_the_default():
    plan = _plan({"raw.filter_physical_thresholds.max.W@A": "4",
                  "raw.filter_physical_thresholds.min.T_CELL": "270"})
    w = plan["W@A"]
    assert (w.min, w.max) == (DEFAULT_THRESHOLDS["W"][0], 4.0)
    assert (w.source_min, w.source_max) == (SOURCE_DEFAULT, SOURCE_OVERRIDE)
    # a cell column's override is read in SI and shown in the column's unit
    t = plan["T_CELL@B"]
    assert t.override_unit == "K" and t.unit == "degC" and t.part == "cell"
    assert t.min == pytest.approx(270.0 - 273.15)
    assert t.max == pytest.approx(DEFAULT_THRESHOLDS["T_CELL"][1] - 273.15)
    assert (t.source_min, t.source_max) == (SOURCE_OVERRIDE, SOURCE_DEFAULT)


def test_a_gas_in_two_forms_takes_the_species_registry_in_each_form():
    plan = _plan()
    mr, md = plan["CO2_MIXING_RATIO@B"], plan["CO2_MOLAR_DENSITY@C"]
    for p, base in ((mr, "CO2_MIXING_RATIO"), (md, "CO2_MOLAR_DENSITY")):
        assert p.screened and (p.source_min, p.source_max) == (SOURCE_SPECIES, SOURCE_SPECIES)
        assert (p.min, p.max) == _gas_thresholds(base)
    lo_air, hi_air = fpt._AIR_MOLAR_DENSITY_ENVELOPE
    assert md.min == pytest.approx(mr.min * lo_air) and md.max == pytest.approx(mr.max * hi_air)
    assert (mr.unit, md.unit) == ("mol/mol", "mol/m^3")


def test_an_unscreened_column_says_why():
    plan = _plan()
    for col, words in (("MYSTERY@A", "no bounds for 'MYSTERY'"),
                       ("PRESS_CELL@C", "declares no source_units")):
        p = plan[col]
        assert not p.screened and p.min is None and p.max is None
        assert (p.source_min, p.source_max) == (SOURCE_NONE, SOURCE_NONE)
        assert words in p.reason


def test_without_bounds_the_joint_wind_speed_is_listed_and_u_v_keep_their_own():
    plan = _plan()
    ws = plan["WS"]
    assert (ws.kind, ws.screened, ws.min, ws.max) == (KIND_JOINT, False, None, None)
    assert "min.WS" in ws.reason
    for col in ("U@A", "V@A"):
        assert plan[col].kind == KIND_COLUMN and plan[col].screened
        assert (plan[col].min, plan[col].max) == DEFAULT_THRESHOLDS[col[0]]


def test_the_joint_wind_speed_screens_u_and_v_in_their_place():
    plan = _plan({"raw.filter_physical_thresholds.min.WS": "0",
                  "raw.filter_physical_thresholds.max.WS": "25"})
    ws = plan["WS"]
    assert (ws.kind, ws.screened, ws.min, ws.max) == (KIND_JOINT, True, 0.0, 25.0)
    assert ws.columns == ("U@A", "V@A") and ws.unit == "m/s"
    assert (ws.source_min, ws.source_max) == (SOURCE_OVERRIDE, SOURCE_OVERRIDE)
    for col in ("U@A", "V@A"):
        p = plan[col]
        assert (p.kind, p.screened, p.min, p.max) == (KIND_BY_JOINT, True, 0.0, 25.0)


@pytest.mark.parametrize("extra", [
    None,
    {"raw.filter_physical_thresholds.min.WS": "0", "raw.filter_physical_thresholds.max.WS": "25"},
    {"raw.filter_physical_thresholds.max.CO2_MIXING_RATIO": "0.002",
     "raw.filter_physical_thresholds.min.T_CELL@B": "280",
     "raw.filter_physical_thresholds.columns": "W, CO2_MIXING_RATIO, T_CELL"},
])
@pytest.mark.parametrize("part", ["all", "cell", "rest"])
def test_the_plan_is_what_the_screen_applies(extra, part):
    plan = _plan(extra, part)
    assert _applied(plan) == pytest.approx(_recorded(extra, part))


def test_the_plan_leaves_the_runs_warnings_alone(caplog):
    fpt._UNBOUNDED_WARNED.discard("MYSTERY@A")
    fpt._UNITLESS_WARNED.discard("PRESS_CELL@C")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _plan()
    assert not caplog.records
    assert "MYSTERY@A" not in fpt._UNBOUNDED_WARNED
    assert "PRESS_CELL@C" not in fpt._UNITLESS_WARNED


# ── the station: metadata files, no store, no data ──────────────────────

_METADATA = """\
[Site]
name = bench
latitude = 41.766
longitude = -111.855
elevation = 1356
canopy_height = 0.5
sampling_frequency = 10
utc_offset = -07:00
input_timestamp = local_standard
input_timestamp_reference = start

[instrument.A]
model = csat3
type = anemometer
height = 3.0
north_offset = 0.0
wformat = uvw

[instrument.B]
model = li7200
type = gas_analyzer
path_type = closed
height = 3.0

[instrument.C]
model = li7500
type = gas_analyzer
path_type = open
height = 3.0

[profile.p]
separator = comma
header_rows = 1
columns = U@A, V@A, W@A, SOS@A, CO2_MOLE_FRACTION@B, H2O_MOLE_FRACTION@B, T_CELL@B, PRESS_CELL@B, CO2_MOLAR_DENSITY@C

[vid.U@A]
source_units = m/s
[vid.V@A]
source_units = m/s
[vid.W@A]
source_units = m/s
[vid.SOS@A]
source_units = m/s
[vid.CO2_MOLE_FRACTION@B]
source_units = umol/mol
[vid.H2O_MOLE_FRACTION@B]
source_units = mmol/mol
[vid.T_CELL@B]
source_units = degC
[vid.PRESS_CELL@B]
source_units = kPa
[vid.CO2_MOLAR_DENSITY@C]
source_units = mmol/m^3

[metadata.defaults]
profile_id = p
"""


@pytest.fixture
def project(tmp_path):
    (tmp_path / "metadata.ini").write_text(_METADATA, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = T142\nversion = 0.0.1\n\n"
        f"[metadata]\nbase_file = {tmp_path / 'metadata.ini'}\n\n"
        f"[io]\noutput_dir = {tmp_path / 'out'}\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[raw]\nfilter_physical_thresholds = default\n"
        "filter_physical_thresholds.max.CO2_MIXING_RATIO@B = 0.002\n",
        encoding="utf-8")
    return ini


def test_a_station_lists_the_columns_the_screen_sees_after_the_conversions(project):
    out = threshold_bounds(project)
    assert out["method"] == "default" and out["applied"] is True
    rows = {r["column"]: r for r in out["bounds"]}
    assert {r["anemometer"] for r in out["bounds"]} == {"A"}
    # the closed path's mole fractions are screened as the mixing ratios
    # they are converted to, and the derived sonic temperature is screened
    assert "CO2_MOLE_FRACTION@B" not in rows and "SOS@A" in rows
    co2 = rows["CO2_MIXING_RATIO@B"]
    assert (co2["source_min"], co2["source_max"]) == (SOURCE_SPECIES, SOURCE_OVERRIDE)
    assert co2["max"] == 0.002 and co2["unit"] == "mol/mol"
    assert rows["H2O_MIXING_RATIO@B"]["min"] == _gas_thresholds("H2O_MIXING_RATIO")[0]
    assert rows["T_SONIC@A"]["min"] == DEFAULT_THRESHOLDS["T_SONIC"][0]
    # the open path's density keeps its form
    assert rows["CO2_MOLAR_DENSITY@C"]["max"] == _gas_thresholds("CO2_MOLAR_DENSITY")[1]
    # the cell columns in the unit the logger wrote them
    t = rows["T_CELL@B"]
    assert (t["unit"], t["override_unit"], t["part"]) == ("degC", "K", "cell")
    assert t["min"] == pytest.approx(DEFAULT_THRESHOLDS["T_CELL"][0] - 273.15)
    assert rows["PRESS_CELL@B"]["max"] == pytest.approx(DEFAULT_THRESHOLDS["PRESS_CELL"][1] / 1e3)
    assert rows["SOS@A"]["screened"] is False
    assert rows["WS"]["kind"] == KIND_JOINT and rows["WS"]["screened"] is False


def test_a_station_whose_screen_is_off_says_the_bounds_are_not_applied(project):
    out = threshold_bounds({"metadata.base_file": str(project.parent / "metadata.ini"),
                            "raw.filter_physical_thresholds": "none"},
                           store_dir=None)
    assert out["method"] == "none" and out["applied"] is False
    assert any(r["column"] == "W@A" and r["screened"] for r in out["bounds"])


# ── each bound also in the unit an override is written in (fluxit-152) ──

@pytest.fixture
def project_with_overrides(project):
    project.write_text(
        project.read_text(encoding="utf-8")
        + "filter_physical_thresholds.min.T_CELL@B = 275\n"
        "filter_physical_thresholds.max.PRESS_CELL = 110000\n"
        "filter_physical_thresholds.min.WS = 0\n"
        "filter_physical_thresholds.max.WS = 30\n"
        "filter_physical_thresholds.min.SOS@A = 300\n",
        encoding="utf-8")
    return project


def _rows(ini) -> dict[str, dict]:
    return {r["column"]: r for r in threshold_bounds(ini)["bounds"]}


def test_a_degc_cell_column_gives_its_bounds_in_kelvin_as_well(project_with_overrides):
    t = _rows(project_with_overrides)["T_CELL@B"]
    assert (t["unit"], t["override_unit"]) == ("degC", "K")
    # the override as written, and the default in K, beside the degC bounds
    assert t["min_override"] == 275.0 and t["source_min"] == SOURCE_OVERRIDE
    assert t["max_override"] == DEFAULT_THRESHOLDS["T_CELL"][1]
    assert t["min"] == pytest.approx(275.0 - 273.15)
    assert t["max"] == pytest.approx(t["max_override"] - 273.15)


def test_a_kpa_cell_column_gives_its_bounds_in_pascal_as_well(project_with_overrides):
    p = _rows(project_with_overrides)["PRESS_CELL@B"]
    assert (p["unit"], p["override_unit"]) == ("kPa", "Pa")
    assert p["max_override"] == 110000.0 and p["source_max"] == SOURCE_OVERRIDE
    assert p["min_override"] == DEFAULT_THRESHOLDS["PRESS_CELL"][0]
    assert (p["min"], p["max"]) == pytest.approx((p["min_override"] / 1e3, 110.0))


def test_a_gas_and_the_wind_speed_give_the_same_bounds_twice(project_with_overrides):
    rows = _rows(project_with_overrides)
    for col in ("CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B", "WS", "U@A", "V@A", "W@A"):
        r = rows[col]
        assert r["screened"] and r["unit"] == r["override_unit"]
        assert (r["min_override"], r["max_override"]) == (r["min"], r["max"])
    assert (rows["WS"]["min_override"], rows["WS"]["max_override"]) == (0.0, 30.0)
    assert rows["CO2_MIXING_RATIO@B"]["max_override"] == 0.002


def test_an_open_side_is_infinite(project_with_overrides):
    sos = _rows(project_with_overrides)["SOS@A"]
    assert sos["screened"] and sos["min_override"] == 300.0
    assert sos["max_override"] == float("inf") == sos["max"]


def test_an_unscreened_column_has_no_override_bounds(project):
    rows = _rows(project)
    for col in ("SOS@A", "WS"):
        assert rows[col]["screened"] is False
        assert rows[col]["min_override"] is None and rows[col]["max_override"] is None

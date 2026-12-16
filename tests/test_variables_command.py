"""``fluxit variables --project-settings <ini>`` (fluxit-217): a station's
science variables as JSON -- high-frequency (the sonic first) and biomet, each
with its name, its instrument, its unit, whether it can be left out and
whether the project leaves it out."""
from __future__ import annotations

import json
from types import SimpleNamespace

from test_reuse_cache_identity import site as site  # noqa: PLC0414

from fluxit import leave_out


def _variables(site, capsys, names=""):
    lines = f"[variables]\nleave_out = {names}\n" if names else ""
    site["write_project"]("out_v", raw_lines=lines)
    capsys.readouterr()
    site["cli"]("variables")
    return json.loads(capsys.readouterr().out)


def test_the_command_lists_the_stations_science_variables(site, capsys):
    site["write_project"]("out1")
    site["cli"]("onboard")
    got = _variables(site, capsys, "CO2_MIXING_RATIO@B")
    assert got["key"] == "variables.leave_out" and got["refused"] is None
    hf = got["high_frequency"]
    assert [v["name"] for v in hf] == ["U@A", "V@A", "W@A", "T_SONIC@A",
                                       "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"]
    by = {v["name"]: v for v in hf}
    assert by["U@A"] == {"name": "U@A", "kind": "sonic", "instrument": "A",
                         "instrument_name": "sonic", "unit": by["U@A"]["unit"],
                         "can_leave_out": False, "left_out": False}
    assert by["U@A"]["unit"] and by["CO2_MIXING_RATIO@B"]["unit"]
    assert by["CO2_MIXING_RATIO@B"]["kind"] == "gas"
    assert by["CO2_MIXING_RATIO@B"]["instrument_name"] == "irga"
    assert by["CO2_MIXING_RATIO@B"]["can_leave_out"] and by["CO2_MIXING_RATIO@B"]["left_out"]
    assert not by["H2O_MIXING_RATIO@B"]["left_out"]
    assert got["biomet"] == []


def test_the_command_says_what_the_station_refuses(site, capsys):
    site["write_project"]("out1")
    site["cli"]("onboard")
    got = _variables(site, capsys, "W@A")
    assert "sonic" in got["refused"]
    assert {v["name"]: v["left_out"] for v in got["high_frequency"]}["W@A"] is True


def test_biomet_variables_are_listed_with_their_units(tmp_path):
    manifest = SimpleNamespace(
        column_schema=["SA_DIAG@A", "PA@B", "U@A", "W@A", "V@A", "T_SONIC@A",
                       "CH4_MOLAR_DENSITY@C"],
        biomet_column_schema=["TA", "RH"], biomet_units={"TA": "K", "RH": "percent"})
    store = SimpleNamespace(manifest=manifest, metadata_timeline_path=tmp_path / "none")
    got = leave_out.station_variables({"variables.leave_out": "TA"}, store)
    assert [v["name"] for v in got["high_frequency"]] == [
        "U@A", "V@A", "W@A", "T_SONIC@A", "CH4_MOLAR_DENSITY@C", "PA@B"]
    assert [v["kind"] for v in got["high_frequency"]][-2:] == ["gas", "ambient"]
    assert got["biomet"] == [
        {"name": "TA", "instrument": None, "instrument_name": None, "unit": "K",
         "can_leave_out": True, "left_out": True},
        {"name": "RH", "instrument": None, "instrument_name": None, "unit": "percent",
         "can_leave_out": True, "left_out": False}]

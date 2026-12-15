"""The sidecar beside a Campbell station configuration
(``fluxit.campbell_station.with_sidecar``, DESIGN.md D43): FluxIT's own keys
for what the logger's table has no column for, added to the mapping, never
base metadata, never replacing the configuration."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from test_campbell_station import _toa5
from test_dl_bundle import _bundle, _tob1_bytes

from fluxit import campbell_station
from fluxit.identify import identify, identify_file

#: Farm Eagle's TGA tube, the placeholders bench-070 set out (Ben Conrad,
#: CSI, asked 26 Nov 2026).
TUBE = """\
; FluxIT keys Farm Eagle's stn_confg_array has no column for
[instrument.ch4_analyser]
tube_length = 500      ; cm, placeholder, to be validated
tube_inner_diam = 6    ; mm, placeholder, to be validated
flow_rate = 15         ; L/min, placeholder, to be validated
"""

TUBE_KEYS = {"instrument.<ch4_analyser>.tube_length": (500.0, "cm"),
             "instrument.<ch4_analyser>.tube_inner_diam": (6.0, "mm"),
             "instrument.<ch4_analyser>.flow_rate": (15.0, "L/min")}


def _sidecar(folder: Path, text: str, stem: str = "stn_confg_array_TOA5") -> Path:
    p = folder / f"{stem}.fluxit.ini"
    p.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    return p


def _values(m) -> dict[str, tuple[float, str]]:
    return {v.key: (v.value, v.unit) for v in m.values}


def _bare(path: Path) -> dict:
    """The mapping of the configuration alone, as it was before sidecars."""
    rec = campbell_station.read(path)
    return campbell_station.map_record(
        rec.values, rec.units, source=rec.source, table=rec.table, fmt=rec.format,
        record_time=rec.record_time, n_records=rec.n_records).to_dict()


# ── without a sidecar: nothing changes ──────────────────────────────────

def test_a_configuration_without_a_sidecar_maps_exactly_as_before(tmp_path):
    cfg = _toa5(tmp_path / "stn_confg_array_TOA5.dat")
    got = campbell_station.map_file(cfg).to_dict()
    assert "sidecar" not in got
    assert json.dumps(got, sort_keys=True) == json.dumps(_bare(cfg), sort_keys=True)
    assert not any(k.endswith(("tube_length", "tube_inner_diam", "flow_rate"))
                   for k in _values(campbell_station.map_file(cfg)))


def test_a_sidecar_of_another_stem_is_not_read(tmp_path):
    cfg = _toa5(tmp_path / "stn_confg_array_TOA5.dat")
    _sidecar(tmp_path, TUBE, stem="other")
    assert campbell_station.map_file(cfg).to_dict() == _bare(cfg)


# ── with a sidecar: the tube reaches the mapping ────────────────────────

def test_the_three_tube_keys_reach_the_mapping_in_fluxit_s_units(tmp_path):
    cfg = _toa5(tmp_path / "stn_confg_array_TOA5.dat")
    side = _sidecar(tmp_path, TUBE)
    m = campbell_station.map_file(cfg)
    got = _values(m)
    for key, want in TUBE_KEYS.items():
        assert got[key] == want
    tube = [v for v in m.values if v.key in TUBE_KEYS]
    assert all(not v.assumed and v.columns == () and v.frame == "" for v in tube)
    assert all(v.how.endswith(f"from {side.name}") for v in tube)
    assert m.sidecar == {"path": str(side), "keys": list(TUBE_KEYS),
                         "conflicts": [], "refused": []}
    # everything the table gives is as it was
    bare = _bare(cfg)
    assert m.to_dict()["values"][:len(bare["values"])] == bare["values"]
    assert m.to_dict()["undeclared"] == bare["undeclared"]


def test_the_handles_replace_the_role_as_for_the_configuration_s_own_keys(tmp_path):
    cfg = _toa5(tmp_path / "c.dat")
    _sidecar(tmp_path, TUBE, stem="c")
    keys = campbell_station.map_file(cfg).ini_keys(
        {"sonic": "A", "co2_h2o_analyser": "B", "ch4_analyser": "C"})
    assert keys["instrument.C.tube_length"] == 500.0
    assert keys["instrument.C.tube_inner_diam"] == 6.0
    assert keys["instrument.C.flow_rate"] == 15.0
    assert "instrument.C.angle_frame" in keys       # from the table's _tga separation
    # a role without a handle is left out, like the table's own keys
    assert not any("tube" in k for k in campbell_station.map_file(cfg).ini_keys({"sonic": "A"}))


def test_a_bracketed_role_names_the_same_instrument(tmp_path):
    cfg = _toa5(tmp_path / "c.dat")
    _sidecar(tmp_path, TUBE.replace("[instrument.ch4_analyser]",
                                    "[instrument.<ch4_analyser>]"), stem="c")
    assert _values(campbell_station.map_file(cfg))[
        "instrument.<ch4_analyser>.tube_length"] == (500.0, "cm")


def test_a_key_the_configuration_gives_keeps_the_configuration_s_value(tmp_path, caplog):
    cfg = _toa5(tmp_path / "c.dat")
    _sidecar(tmp_path, "[instrument.sonic]\nheight = 3.1\n[Site]\nelevation = 1400\n",
             stem="c")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        m = campbell_station.map_file(cfg)
    got = _values(m)
    assert got["instrument.<sonic>.height"] == (2.5, "m")
    assert got["Site.elevation"] == (1356.3, "m")
    assert m.sidecar["keys"] == []
    assert m.sidecar["conflicts"] == [
        {"key": "instrument.<sonic>.height", "configuration": 2.5, "sidecar": 3.1, "unit": "m"},
        {"key": "Site.elevation", "configuration": 1356.3, "sidecar": 1400.0, "unit": "m"}]
    assert "the configuration wins" in caplog.text
    assert m.to_dict()["values"] == _bare(cfg)["values"]


def test_a_key_the_configuration_leaves_undeclared_is_filled(tmp_path):
    cfg = _toa5(tmp_path / "c.dat")          # displacement_user 0: not given
    _sidecar(tmp_path, "[Site]\ndisplacement_height = 0.05\n", stem="c")
    m = campbell_station.map_file(cfg)
    assert _values(m)["Site.displacement_height"] == (0.05, "m")
    assert "Site.displacement_height" not in {u.key for u in m.undeclared}
    how = next(v.how for v in m.values if v.key == "Site.displacement_height")
    assert "displacement_user is 0" in how


def test_what_a_sidecar_cannot_give_is_refused_with_the_reason(tmp_path, caplog):
    cfg = _toa5(tmp_path / "c.dat")
    _sidecar(tmp_path, """\
[instrument.ch4_analyser]
tube_length = 500
; no such key
tube_colour = 3
; an angle
offset_north = 12
; not a number
model = tga200
flow_rate = fast
; a handle, not a role
[instrument.B]
tube_length = 400
[project]
site_id = X
""", stem="c")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        m = campbell_station.map_file(cfg)
    assert m.sidecar["keys"] == ["instrument.<ch4_analyser>.tube_length"]
    refused = {x["key"]: x["reason"] for x in m.sidecar["refused"]}
    assert set(refused) == {"instrument.<ch4_analyser>.tube_colour",
                            "instrument.<ch4_analyser>.offset_north",
                            "instrument.<ch4_analyser>.model",
                            "instrument.<ch4_analyser>.flow_rate",
                            "instrument.B.tube_length", "project.site_id"}
    assert "not a key" in refused["instrument.<ch4_analyser>.tube_colour"]
    assert "angle" in refused["instrument.<ch4_analyser>.offset_north"]
    assert "numbers only" in refused["instrument.<ch4_analyser>.model"]
    assert "not a number" in refused["instrument.<ch4_analyser>.flow_rate"]
    assert "neither [Site] nor" in refused["instrument.B.tube_length"]
    assert _values(m)["instrument.<ch4_analyser>.offset_north"] != (12.0, "cm")
    assert "sidecar c.fluxit.ini" in caplog.text


def test_a_sidecar_that_is_no_ini_is_refused_whole(tmp_path):
    cfg = _toa5(tmp_path / "c.dat")
    _sidecar(tmp_path, "tube_length = 500\n", stem="c")      # no section
    m = campbell_station.map_file(cfg)
    assert m.sidecar["keys"] == []
    assert m.sidecar["refused"][0]["key"] is None
    assert m.to_dict()["values"] == _bare(cfg)["values"]


# ── identify: the sidecar is never base metadata ───────────────────────

def test_identify_reads_the_sidecar_with_the_configuration_and_never_as_metadata(tmp_path):
    _toa5(tmp_path / "stn_confg_array_TOA5.dat")
    # [Site] beside an [instrument.*] section is what makes an INI base metadata
    side = _sidecar(tmp_path, "[Site]\ndisplacement_height = 0.05\n" + TUBE)
    f = identify_file(side)
    assert f.kind == "campbell-station-config-sidecar"
    assert f.roles == []
    r = identify([tmp_path])
    kinds = {Path(x.path).name: x.kind for x in r.files}
    assert kinds == {"stn_confg_array_TOA5.dat": "campbell-station-config",
                     side.name: "campbell-station-config-sidecar"}
    assert not any(c.kind == "fluxit-metadata" for cands in r.groups.values()
                   for c in cands)
    (entry,) = r.station_configuration
    got = {v["key"]: v["value"] for v in entry["values"]}
    assert got["instrument.<ch4_analyser>.tube_length"] == 500.0
    assert got["Site.displacement_height"] == 0.05
    assert entry["sidecar"]["path"] == str(side)


def test_an_ini_of_that_name_beside_nothing_is_read_as_before(tmp_path):
    side = _sidecar(tmp_path, "[Site]\nlatitude = 41\n[instrument.A]\nheight = 2\n",
                    stem="alone")
    assert identify_file(side).kind == "fluxit-metadata"


def test_a_bundle_takes_the_sidecar_of_its_own_name(tmp_path):
    p = _bundle(tmp_path / "b.tar", {
        "ts.dat": _tob1_bytes("Time_Series", 1785787200, 10),
        "stn.dat": _toa5(tmp_path / "cfg.dat").read_bytes()})
    (tmp_path / "cfg.dat").unlink()
    _sidecar(tmp_path, TUBE, stem="b")
    m = identify_file(p).details["station_configuration"]
    got = {v["key"]: (v["value"], v["unit"]) for v in m["values"]}
    for key, want in TUBE_KEYS.items():
        assert got[key] == want


def test_the_text_report_names_what_the_sidecar_could_not_give(tmp_path):
    from fluxit.identify import render_table
    _toa5(tmp_path / "c.dat")
    _sidecar(tmp_path, TUBE + "[instrument.sonic]\nheight = 3\n", stem="c")
    text = render_table(identify([tmp_path]))
    assert "instrument.<ch4_analyser>.tube_length = 500 cm: 500 cm from c.fluxit.ini" in text
    assert "c.fluxit.ini also gives instrument.<sonic>.height = 3: not taken" in text

"""Campbell's station-configuration table: recognised by its columns
whatever its table is named (``fluxit.campbell_station``), loose or inside a
bundle, and told apart from a table that only echoes some of them."""
from __future__ import annotations

from pathlib import Path

import pytest
from test_dl_bundle import _bundle, _tob1_bytes, _tob3_bytes

from fluxit import campbell_station, dl_bundle
from fluxit.identify import identify_file

#: Farm Eagle's stn_confg_array record (meta\stn_confg_array_TOA5.dat).
EAGLE_COLUMNS = (
    "sonic_azimuth", "latitude", "hemisphere_NS", "longitude", "hemisphere_EW",
    "elevation", "height_measurement", "surface_type", "height_canopy",
    "displacement_user", "roughness_user", "separatn_x_tga", "separatn_y_tga",
    "separatn_x_irga", "separatn_y_irga", "fetch_intrst_60_300",
    "fetch_intrst_60_170", "fetch_intrst_170_190", "fetch_intrst_190_300",
    "fetch_wd_thrshold_low", "fetch_wd_thrshold_top", "height_GPS_antenna")
EAGLE_UNITS = (
    "decimal degrees", "decimal degrees", "adimensional", "decimal degrees",
    "adimensional", "m", "m", "adimensional", "m", "m", "m", "m", "m", "m", "m",
    "m", "m", "m", "m", "decimal degrees", "decimal degrees", "m")
EAGLE_VALUES = (180, 41.76499, 1, -111.87, -1, 1356.3, 2.5, 2, 0.1, 0, 0, 0.19,
                0.03, 0, 0, 242.6379, 242.6379, 242.6379, 242.6379, 0, 360, 2)


def _toa5(path: Path, table: str = "stn_confg_array",
          columns=EAGLE_COLUMNS, units=EAGLE_UNITS, rows=(EAGLE_VALUES,)) -> Path:
    q = lambda xs: ",".join(f'"{x}"' for x in xs)
    lines = [f'"TOA5","1218","GRANITE9","1218","GRANITE9.4.0.0","CPU:p.CRB","","{table}"',
             q(("TIMESTAMP", "RECORD") + tuple(columns)), q(("TS", "RN") + tuple(units)),
             q(("", "") + ("Smp",) * len(columns))]
    for i, row in enumerate(rows):
        lines.append(f'"2026-10-14 09:{13 + i:02d}:04",{i},' + ",".join(str(v) for v in row))
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))
    return path


def _line(*xs) -> bytes:
    return (",".join(f'"{x}"' for x in xs) + "\r\n").encode()


# ── the rule ───────────────────────────────────────────────────────────

def test_the_rule_is_the_columns_and_a_few_records():
    assert campbell_station.is_station_configuration(EAGLE_COLUMNS, 1)
    assert campbell_station.is_station_configuration(EAGLE_COLUMNS, campbell_station.MAX_RECORDS)
    assert not campbell_station.is_station_configuration(
        EAGLE_COLUMNS, campbell_station.MAX_RECORDS + 1)
    assert not campbell_station.is_station_configuration(EAGLE_COLUMNS, 0)
    # EasyFlux DL's flux table echoes four of them, never the hemisphere codes
    flux = ("FC_mass", "LE", "H", "latitude", "longitude", "height_measurement",
            "sonic_azimuth", "elevation")
    assert not campbell_station.is_station_configuration(flux, 1)


# ── inside a bundle ────────────────────────────────────────────────────

_ENV_TOA5 = b'"TOA5","1218","GRANITE9","1218","os","p","1",'
_ENV_TOB1 = b'"TOB1","1","CR1000X","1","os","p","1",'


@pytest.mark.parametrize(("first", "second", "third", "kind"), [
    (_ENV_TOA5 + b'"stn_confg_array"', _line("TIMESTAMP", "RECORD", *EAGLE_COLUMNS), b"",
     "metadata"),
    (_ENV_TOA5 + b'"MetaData"', _line("TIMESTAMP", "RECORD", "latitude"), b"", "metadata"),
    (_ENV_TOA5 + b'"Flux_CSFormat"', _line("TIMESTAMP", "latitude", "longitude",
                                           "height_measurement", "sonic_azimuth"), b"", None),
    (_ENV_TOB1 + b'"site_config"', _line("SECONDS", "NANOSECONDS", "RECORD", *EAGLE_COLUMNS),
     b"", "metadata"),
    (_ENV_TOB1 + b'"Biomet"', _line("SECONDS", *EAGLE_COLUMNS), b"", "biomet"),
    (b'"TOB3","1","CR1000X","1","os","p","1","t"', _line("cfg", "30 MIN"),
     _line(*EAGLE_COLUMNS), "metadata"),
    (b'"TOB3","1","CR1000X","1","os","p","1","t"', _line("cfg", "30 MIN"),
     _line("Ux", "Uy"), None),
])
def test_a_member_is_the_metadata_by_its_columns_whatever_its_name(first, second, third, kind):
    assert dl_bundle.classify(first + b"\r\n", second, third) == kind


def test_a_bundle_s_configuration_named_otherwise_is_its_metadata(tmp_path):
    cfg = _toa5(tmp_path / "cfg.dat").read_bytes()
    p = _bundle(tmp_path / "b.tar", {
        "ts.dat": _tob1_bytes("Time_Series", 1785787200, 10),
        "stn.dat": cfg})
    assert dl_bundle.tables(p) == {"time_series": ["ts.dat"], "metadata": ["stn.dat"]}
    assert dl_bundle.read_metadata(p)["sonic_azimuth"] == 180.0


# ── a loose file ───────────────────────────────────────────────────────

def test_a_loose_toa5_configuration_is_the_station_configuration(tmp_path):
    f = identify_file(_toa5(tmp_path / "stn_confg_array_TOA5.dat"))
    assert f.kind == "campbell-station-config" and f.ignored
    assert f.what == ("Campbell station configuration (TOA5), table "
                      "'stn_confg_array', 1 record")
    assert "station metadata" in f.reason
    assert f.details["format"] == "TOA5" and f.details["records"] == 1


def test_a_few_records_are_a_configuration_written_again(tmp_path):
    f = identify_file(_toa5(tmp_path / "c.dat", rows=(EAGLE_VALUES,) * 3))
    assert f.kind == "campbell-station-config" and f.details["records"] == 3


def test_a_table_of_many_records_with_the_columns_is_not_taken(tmp_path):
    n = campbell_station.MAX_RECORDS + 1
    f = identify_file(_toa5(tmp_path / "c.dat", rows=(EAGLE_VALUES,) * n))
    assert f.kind != "campbell-station-config"


def test_a_one_record_table_without_the_columns_is_not_taken(tmp_path):
    f = identify_file(_toa5(tmp_path / "x.dat", table="Status",
                            columns=("latitude", "longitude", "batt_volt"),
                            units=("deg", "deg", "V"), rows=((41.7, -111.8, 12.6),)))
    assert f.kind == "campbell-record"


def test_a_loose_tob1_configuration_is_taken(tmp_path):
    p = tmp_path / "cfg.dat"
    p.write_bytes(_tob1_bytes("site_config", 1785787200, 1, cols=EAGLE_COLUMNS))
    f = identify_file(p)
    assert f.kind == "campbell-station-config" and f.details["format"] == "TOB1"


def test_a_loose_tob3_configuration_is_taken(tmp_path):
    p = tmp_path / "TOB3_72779.Metadata_x.dat"
    p.write_bytes(_tob3_bytes("Metadata", "30 MIN", 1800.0, 1785787200, 1, EAGLE_COLUMNS,
                              per_frame=1))
    f = identify_file(p)
    assert f.kind == "campbell-station-config" and f.details["format"] == "TOB3"
    assert f.details["records"] == 1


# ── the mapping ────────────────────────────────────────────────────────

def _values(m) -> dict[str, float]:
    return {v.key: v.value for v in m.values}


def test_farm_eagle_s_record_maps_to_these_keys(tmp_path):
    m = campbell_station.map_file(_toa5(tmp_path / "stn_confg_array_TOA5.dat"))
    assert _values(m) == {
        "Site.latitude": 41.76499, "Site.longitude": -111.87,
        "Site.elevation": 1356.3, "instrument.<sonic>.height": 2.5,
        "Site.canopy_height": 0.1,
        # head to 180 (south): north_offset = 180 + 180 - (-180) = 540 -> 180
        "instrument.<sonic>.north_offset": 180.0,
        "instrument.<co2_h2o_analyser>.offset_north": 0.0,
        "instrument.<co2_h2o_analyser>.offset_east": 0.0,
        # +x to 0 (north), +y to the west: x 0.19 m north, y 0.03 m west
        "instrument.<ch4_analyser>.offset_north": 19.0,
        "instrument.<ch4_analyser>.offset_east": -3.0}
    assumed = {v.key for v in m.values if v.assumed}
    assert assumed == {"Site.latitude", "Site.longitude",
                       "instrument.<sonic>.north_offset",
                       "instrument.<co2_h2o_analyser>.offset_north",
                       "instrument.<co2_h2o_analyser>.offset_east",
                       "instrument.<ch4_analyser>.offset_north",
                       "instrument.<ch4_analyser>.offset_east"}
    undeclared = {u.key: u.reason for u in m.undeclared}
    assert set(undeclared) == {"Site.displacement_height", "Site.roughness_length"}
    assert "0, which means not given" in undeclared["Site.displacement_height"]
    reported = {r.column: r for r in m.reported}
    assert reported["surface_type"].meaning == "grass (code 2)"
    assert reported["height_GPS_antenna"].value == 2.0
    assert {"fetch_intrst_60_300", "fetch_wd_thrshold_top"} <= set(reported)
    listed = {a["column"] for a in m.assumptions}
    # sonic_azimuth's meaning is CSI's (Table 4-1); the north offset is still
    # assumed here because the table names no sonic: "(sonic model)"
    assert listed == {"hemisphere_NS", "hemisphere_EW", "surface_type",
                      "displacement_user", "roughness_user", "separatn_x_tga",
                      "separatn_y_tga", "separatn_x_irga", "separatn_y_irga",
                      "fetch_intrst_60_300", "fetch_intrst_60_170", "fetch_intrst_170_190",
                      "fetch_intrst_190_300", "fetch_wd_thrshold_low",
                      "fetch_wd_thrshold_top", "(sonic model)"}
    assert m.units_declared and m.sonic_model == "csat3"
    assert m.source.endswith("stn_confg_array_TOA5.dat") and m.table == "stn_confg_array"


def test_the_handles_replace_the_roles(tmp_path):
    m = campbell_station.map_file(_toa5(tmp_path / "c.dat"))
    keys = m.ini_keys({"sonic": "A", "<ch4_analyser>": "C"})
    assert keys["instrument.A.north_offset"] == 180.0
    assert keys["instrument.C.offset_east"] == -3.0
    assert keys["Site.latitude"] == 41.76499
    assert not any("co2_h2o" in k or "<" in k for k in keys)
    # the angles are against true north, and their blocks say so
    assert keys["instrument.A.angle_frame"] == keys["instrument.C.angle_frame"] == "geographic"
    assert "Site.angle_frame" not in keys


def test_the_azimuth_is_a_bearing_from_true_north():
    m = campbell_station.map_record(_record(sonic_azimuth=30.0),
                                    dict(zip(EAGLE_COLUMNS, EAGLE_UNITS)))
    angles = {v.key: v for v in m.values if "offset" in v.key}
    assert set(angles) == {"instrument.<sonic>.north_offset",
                           "instrument.<co2_h2o_analyser>.offset_north",
                           "instrument.<co2_h2o_analyser>.offset_east",
                           "instrument.<ch4_analyser>.offset_north",
                           "instrument.<ch4_analyser>.offset_east"}
    for v in angles.values():
        assert v.frame == "geographic" and "true north" in v.how
        assert v.to_dict()["frame"] == "geographic"
    # the numbers do not depend on any declination: the slot resolves it
    assert angles["instrument.<sonic>.north_offset"].value == 30.0
    assert all(v.frame == "" for v in m.values if "offset" not in v.key)
    assert "true north" in campbell_station.column_for("sonic_azimuth").meaning


def test_a_named_sonic_with_declared_units_gives_a_documented_north_offset():
    units = dict(zip(EAGLE_COLUMNS, EAGLE_UNITS))
    m = campbell_station.map_record(_record(instr_1_model="CSAT3A"), units)
    v = next(v for v in m.values if v.key == "instrument.<sonic>.north_offset")
    assert not v.assumed
    # without units, or without a sonic the registry knows, it is assumed
    assert next(v for v in campbell_station.map_record(_record(instr_1_model="CSAT3A")).values
                if v.key == "instrument.<sonic>.north_offset").assumed
    assert next(v for v in campbell_station.map_record(_record(), units).values
                if v.key == "instrument.<sonic>.north_offset").assumed


def _record(**changes) -> dict[str, object]:
    rec = dict(zip(EAGLE_COLUMNS, (float(v) for v in EAGLE_VALUES)))
    rec.update(changes)
    return rec


def test_a_plausible_displacement_and_roughness_are_taken_as_written():
    m = campbell_station.map_record(_record(height_canopy=3.0, displacement_user=2.0,
                                            roughness_user=0.3),
                                    dict(zip(EAGLE_COLUMNS, EAGLE_UNITS)))
    v = {x.key: x.value for x in m.values}
    assert (v["Site.displacement_height"], v["Site.roughness_length"]) == (2.0, 0.3)
    assert not {u.key for u in m.undeclared} & {"Site.displacement_height",
                                                 "Site.roughness_length"}


def test_bench_066_s_displacement_and_roughness_over_its_canopy_are_not_taken(caplog):
    """The TAR's test signal: every column 1.04224, over a canopy the table
    gives as 1.04224 too (the host's user typed 0.3)."""
    s = 1.04224
    m = campbell_station.map_record(_record(height_canopy=s, displacement_user=s,
                                            roughness_user=s),
                                    dict(zip(EAGLE_COLUMNS, EAGLE_UNITS)))
    v = {x.key: x.value for x in m.values}
    assert "Site.displacement_height" not in v and "Site.roughness_length" not in v
    assert v["Site.canopy_height"] == s
    why = {u.key: u.reason for u in m.undeclared}
    assert why["Site.displacement_height"] == (
        "displacement_user 1.04224 m is not below the canopy height 1.04224 m: not taken, "
        "fluxit derives the displacement from the canopy height")
    assert why["Site.roughness_length"] == (
        "roughness_user 1.04224 m is more than 0.5 of the canopy height 1.04224 m: not "
        "taken, ROUGHNESS_LENGTH stays missing in the output")
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("displacement_user 1.04224 m" in w for w in warned)
    assert any("roughness_user 1.04224 m" in w for w in warned)


@pytest.mark.parametrize(("changes", "key", "words"), [
    ({"height_canopy": 0.0, "displacement_user": 0.2}, "Site.displacement_height",
     "not below the canopy height 0 m"),
    ({"height_canopy": 3.0, "displacement_user": 2.6, "height_measurement": 2.5},
     "Site.displacement_height", "not below the measurement height 2.5 m"),
    ({"displacement_user": -0.1}, "Site.displacement_height", "is negative"),
    ({"height_canopy": 1.0, "roughness_user": 0.6}, "Site.roughness_length",
     "more than 0.5 of the canopy height 1 m"),
    ({"height_canopy": 0.0, "roughness_user": 3.0}, "Site.roughness_length",
     "not below the measurement height 2.5 m"),
])
def test_each_implausible_value_says_which_bound_it_passes(changes, key, words):
    m = campbell_station.map_record(_record(**changes), dict(zip(EAGLE_COLUMNS, EAGLE_UNITS)))
    why = {u.key: u.reason for u in m.undeclared}
    assert words in why[key] and "not taken" in why[key]
    assert key not in {x.key for x in m.values}


def test_a_roughness_over_bare_land_is_bounded_by_the_measurement_height_only():
    m = campbell_station.map_record(_record(height_canopy=0.0, roughness_user=0.001),
                                    dict(zip(EAGLE_COLUMNS, EAGLE_UNITS)))
    assert {x.key: x.value for x in m.values}["Site.roughness_length"] == 0.001


def test_a_code_outside_its_list_leaves_the_key_undeclared_with_the_reason():
    m = campbell_station.map_record(_record(surface_type=9.0, hemisphere_NS=0.0),
                                    dict(zip(EAGLE_COLUMNS, EAGLE_UNITS)))
    undeclared = {u.key or u.columns[0]: u.reason for u in m.undeclared}
    assert "not one of the codes" in undeclared["surface_type"]
    assert "not 1 (north) or -1 (south)" in undeclared["Site.latitude"]
    assert "Site.latitude" not in _values(m) and "Site.longitude" in _values(m)


def test_the_hemisphere_code_signs_the_coordinate():
    m = campbell_station.map_record(_record(latitude=-33.5, hemisphere_NS=-1.0,
                                            longitude=150.2, hemisphere_EW=1.0))
    assert (_values(m)["Site.latitude"], _values(m)["Site.longitude"]) == (-33.5, 150.2)
    m = campbell_station.map_record(_record(latitude=33.5, hemisphere_NS=-1.0))
    v = next(v for v in m.values if v.key == "Site.latitude")
    assert v.value == -33.5 and "disagrees" in v.how


def test_a_table_without_units_is_read_in_the_toa5_s_and_assumed():
    m = campbell_station.map_record(_record())
    assert not m.units_declared
    assert all(v.assumed for v in m.values)
    assert m.assumptions[0]["column"] == "(units)"


def test_a_unit_other_than_the_toa5_s_is_not_converted_but_left_out():
    units = dict(zip(EAGLE_COLUMNS, EAGLE_UNITS), height_measurement="cm")
    m = campbell_station.map_record(_record(height_measurement=250.0), units)
    assert "instrument.<sonic>.height" not in _values(m)
    assert any("'cm'" in u.reason for u in m.undeclared)


def test_a_named_sonic_gives_its_registry_convention_and_the_separation_turns():
    # csi-tob1's MetaData_0: head to 0 (north), +x to 180; the CSAT3A named
    rec = _record(sonic_azimuth=0.0, separatn_x_irga=0.04066, separatn_y_irga=0.02905,
                  instr_1_manufacturer="Campbell Scientific", instr_1_model="CSAT3A",
                  instr_2_manufacturer="Campbell Scientific", instr_2_model="EC150")
    m = campbell_station.map_record(rec)
    assert m.sonic_model == "CSAT3A"
    assert "(sonic model)" not in {a["column"] for a in m.assumptions}
    v = _values(m)
    assert v["instrument.<sonic>.north_offset"] == 0.0
    # +x to the south, +y to the east: x 4.066 cm south, y 2.905 cm east
    assert v["instrument.<co2_h2o_analyser>.offset_north"] == -4.066
    assert v["instrument.<co2_h2o_analyser>.offset_east"] == 2.905


@pytest.mark.parametrize(("azimuth", "north", "east"), [
    (90.0, -3.0, -19.0),   # head east: +x west, +y (its left) south
    (270.0, 3.0, 19.0),    # head west: +x east, +y north
])
def test_the_separation_turns_with_the_azimuth(azimuth, north, east):
    v = _values(campbell_station.map_record(_record(sonic_azimuth=azimuth)))
    assert v["instrument.<sonic>.north_offset"] == azimuth
    assert v["instrument.<ch4_analyser>.offset_north"] == pytest.approx(north)
    assert v["instrument.<ch4_analyser>.offset_east"] == pytest.approx(east)


def _without_irga(**changes) -> dict[str, object]:
    rec = _record(**changes)
    del rec["separatn_x_irga"], rec["separatn_y_irga"]
    return rec


_IRGA = ("instrument.<co2_h2o_analyser>.offset_north",
         "instrument.<co2_h2o_analyser>.offset_east")


_BEN = "Ben Conrad, CSI, 24 Nov 2026"


@pytest.mark.parametrize(("models", "azimuth", "north", "east", "who", "sources"), [
    # the IRGASON's analyser is in the sonic's volume
    ({"instr_1_model": "IRGASON"}, 0.0, 0.0, 0.0, "an IRGASON", ("Table 4-1", _BEN)),
    # an EC150 by a CSAT3A: x 0.04066 m, y 0.02905 m; head north, +x south, +y east
    ({"instr_1_model": "CSAT3A", "instr_2_model": "EC150"}, 0.0, -4.066, 2.905,
     "an EC150 with a CSAT3A", ("Table 4-1", _BEN)),
    # head east: +x west, +y south
    ({"instr_1_model": "CSAT3A", "instr_2_model": "ec-150"}, 90.0, -2.905, -4.066,
     "an EC150 with a CSAT3A", ("Table 4-1", _BEN)),
    # a CPEC: the EC155's intake at x 0.15020 m, y -0.03218 m (to the right);
    # head north: 15.02 cm south, 3.218 cm west
    ({"instr_1_model": "CSAT3A", "instr_2_model": "EC155"}, 0.0, -15.02, -3.218,
     "a CPEC", (_BEN,)),
])
def test_a_table_without_the_irga_separation_takes_csi_s_default(models, azimuth, north,
                                                                 east, who, sources):
    m = campbell_station.map_record(_without_irga(sonic_azimuth=azimuth, **models),
                                    dict(zip(EAGLE_COLUMNS, EAGLE_UNITS)))
    got = {v.key: v for v in m.values if v.key in _IRGA}
    assert got[_IRGA[0]].value == pytest.approx(north, abs=1e-9)
    assert got[_IRGA[1]].value == pytest.approx(east, abs=1e-9)
    for v in got.values():
        assert v.assumed and v.frame == "geographic"
        assert "CSI's default" in v.how
        assert all(s in v.how for s in sources)
        assert set(v.columns) == set(models)
    (note,) = [a for a in m.assumptions if "IRGA" in a["column"]]
    assert note["column"] == "separation_x_IRGA, separation_y_IRGA"
    assert who in note["meaning"] and all(s in note["meaning"] for s in sources)
    # the CH4 analyser's own separation is the table's, untouched
    assert _values(m)["instrument.<ch4_analyser>.offset_north"] == pytest.approx(
        _values(campbell_station.map_record(_record(sonic_azimuth=azimuth)))[
            "instrument.<ch4_analyser>.offset_north"])


@pytest.mark.parametrize(("models", "x", "y"), [
    ({"instr_1_model": "CSAT3A", "instr_2_model": "EC150"}, 0.04066, 0.02905),
    ({"instr_1_model": "CSAT3A", "instr_2_model": "EC155"}, 0.15020, -0.03218),
])
@pytest.mark.parametrize("azimuth", [0.0, 37.5, 90.0, 200.0, 315.0])
def test_the_ec150_and_the_cpec_land_where_ben_conrad_puts_them(models, x, y, azimuth):
    """Ben Conrad (CSI, 24 Nov 2026): the sonic's own right-handed frame, x
    positive behind the array toward the block (+x to sonic_azimuth + 180),
    y positive to the left when facing the block (+y to +x - 90 deg). The
    north and east fluxit keeps, turned back into that frame, are his x, y."""
    import math
    v = _values(campbell_station.map_record(_without_irga(sonic_azimuth=azimuth, **models)))
    north_m, east_m = v[_IRGA[0]] / 100.0, v[_IRGA[1]] / 100.0
    bx = math.radians(azimuth + 180.0)           # bearing of +x
    by = math.radians(azimuth + 90.0)            # bearing of +y: +x - 90 deg
    # to a tenth of a micrometre: the kept centimetres are rounded (_clean)
    assert north_m * math.cos(bx) + east_m * math.sin(bx) == pytest.approx(x, abs=1e-7)
    assert north_m * math.cos(by) + east_m * math.sin(by) == pytest.approx(y, abs=1e-7)


def test_a_table_that_gives_the_irga_separation_keeps_its_own():
    rec = _record(sonic_azimuth=0.0, separatn_x_irga=0.1, separatn_y_irga=0.0,
                  instr_1_model="CSAT3A", instr_2_model="EC150")
    m = campbell_station.map_record(rec)
    v = _values(m)
    assert (v[_IRGA[0]], v[_IRGA[1]]) == (-10.0, 0.0)
    assert not any("IRGA" in a["column"] for a in m.assumptions)
    assert not any("default" in x.how for x in m.values)
    rec = _record(separatn_x_irga=0.0, separatn_y_irga=0.0, instr_1_model="IRGASON")
    assert (_values(campbell_station.map_record(rec))[_IRGA[0]]) == 0.0


@pytest.mark.parametrize("models", [
    {"instr_1_model": "CSAT3B", "instr_2_model": "EC150"},   # not the CSAT3A's mounting
    {"instr_2_model": "EC150"},                               # no sonic named
    {"instr_1_model": "CSAT3B", "instr_2_model": "EC155"},
    {"instr_1_model": "CSAT3A", "instr_2_model": "LI7500A"},
    {},
])
def test_no_default_for_other_instruments(models):
    m = campbell_station.map_record(_without_irga(**models))
    assert not set(_IRGA) & set(_values(m))
    assert not any("IRGA" in a["column"] for a in m.assumptions)


def test_every_column_has_one_meaning_and_every_key_is_a_metadata_key():
    from fluxit import metadata_keys
    names = [n.lower() for c in campbell_station.COLUMNS for n in c.names]
    assert len(names) == len(set(names))
    assert {c.status for c in campbell_station.COLUMNS} == {"documented", "assumed"}
    known = {(k["section"], k["name"]) for k in metadata_keys.load()}
    for c in campbell_station.COLUMNS:
        for key in c.maps_to:
            section, _, name = key.rpartition(".")
            section = "instrument.<HANDLE>" if section.startswith("instrument.") else section
            assert (section, name) in known, key
    assert all(campbell_station.column_for(n) is not None for n in EAGLE_COLUMNS)


def test_identify_lists_each_configuration_once_with_its_files(tmp_path):
    from fluxit.identify import identify
    _toa5(tmp_path / "a.dat")
    _toa5(tmp_path / "b.dat")
    _toa5(tmp_path / "c.dat", rows=(EAGLE_VALUES[:2] + (0.0,) + EAGLE_VALUES[3:],))
    r = identify([tmp_path])
    assert len(r.station_configuration) == 2
    first = r.station_configuration[0]
    assert [Path(p).name for p in first["files"]] == ["a.dat", "b.dat"]
    assert {f.details["station_configuration"] for f in r.files} == {0, 1}
    d = r.to_dict()
    assert d["station_configuration"][1]["undeclared"][0]["key"] == "Site.latitude"
    assert any(v["key"] == "Site.latitude" and v["assumed"]
               for v in d["station_configuration"][0]["values"])


def test_a_bundle_s_configuration_is_mapped_in_identify(tmp_path):
    p = _bundle(tmp_path / "b.tar", {
        "ts.dat": _tob1_bytes("Time_Series", 1785787200, 10),
        "stn.dat": _toa5(tmp_path / "cfg.dat").read_bytes()})
    (tmp_path / "cfg.dat").unlink()
    f = identify_file(p)
    assert f.kind == "dl-bundle"
    assert f.details["metadata_table"]["sonic_azimuth"] == 180.0
    assert f.details["station_configuration"]["source"].endswith("b.tar!stn.dat")


def test_the_command_line_prints_the_mapping(tmp_path, capsys):
    assert campbell_station.main([str(_toa5(tmp_path / "c.dat"))]) == 0
    assert '"Site.latitude"' in capsys.readouterr().out
    other = _toa5(tmp_path / "x.dat", table="Status", columns=("latitude",),
                  units=("deg",), rows=((41.7,),))
    assert campbell_station.main([str(other)]) == 2
    assert "Refused:" in capsys.readouterr().err

"""The station configurations of the bench, read in place: Farm Eagle's
loose stn_confg_array table, the Metadata table of every csi-tar archive (a
test logger's signal, every column one slowly varying number), csi-tob1's
loose EasyFlux DL MetaData tables, and its flux table, which echoes some of
the columns and is not taken. Skipped where the bench is absent."""
from __future__ import annotations

import pytest
import testdata

from fluxit import campbell_station
from fluxit.identify import identify, identify_file

_BENCH = testdata.bench()
_EAGLE = _BENCH / "farm-eagle-tob3" / "meta" / "stn_confg_array_TOA5.dat"
_CSI_TAR = _BENCH / "csi-tar" / "data"
_CSI_TOB1 = _BENCH / "csi-tob1" / "meta"


def _values(m: dict) -> dict[str, float]:
    return {v["key"]: v["value"] for v in m["values"]}


@pytest.mark.skipif(not _EAGLE.is_file(), reason=f"the test bench is absent: {_EAGLE}")
def test_farm_eagle_s_configuration_is_mapped():
    f = identify_file(_EAGLE)
    assert f.kind == "campbell-station-config"
    assert f.what == ("Campbell station configuration (TOA5), table "
                      "'stn_confg_array', 1 record")
    m = f.details["station_configuration"]
    assert m["record_time"] == "2026-10-14 09:13:04" and m["units_declared"]
    assert _values(m) == {
        "Site.latitude": 41.76499, "Site.longitude": -111.87,
        "Site.elevation": 1356.3, "instrument.<sonic>.height": 2.5,
        "Site.canopy_height": 0.1, "instrument.<sonic>.north_offset": 180.0,
        "instrument.<co2_h2o_analyser>.offset_north": 0.0,
        "instrument.<co2_h2o_analyser>.offset_east": 0.0,
        "instrument.<ch4_analyser>.offset_north": 19.0,
        "instrument.<ch4_analyser>.offset_east": -3.0}
    assert {u["key"] for u in m["undeclared"]} == {"Site.displacement_height",
                                                    "Site.roughness_length"}
    reported = {r["column"]: r for r in m["reported"]}
    assert reported["surface_type"]["meaning"] == "grass (code 2)"
    assert reported["height_GPS_antenna"]["value"] == 2.0
    assert reported["fetch_intrst_60_300"]["value"] == 242.6379


@pytest.mark.skipif(not _CSI_TAR.is_dir(), reason=f"the test bench is absent: {_CSI_TAR}")
@pytest.mark.parametrize("scenario", ["normal-operation", "power-failure", "card-swap"])
def test_each_csi_tar_archive_s_metadata_maps_its_test_signal(scenario):
    r = identify([_CSI_TAR / scenario])
    assert [f.kind for f in r.files] == ["dl-bundle"] * 6
    files = [p for m in r.station_configuration for p in m["files"]]
    assert sorted(files) == sorted(f.path for f in r.files)
    for m in r.station_configuration:
        assert m["format"] == "TOB3" and m["table"] == "Metadata"
        assert not m["units_declared"] and m["sonic_model"] == "csat3"
        s = m["reported"][0]["value"]          # the signal: every column holds it
        v = _values(m)
        assert v["Site.elevation"] == v["instrument.<sonic>.height"] == s
        assert v["Site.canopy_height"] == s
        assert v["instrument.<sonic>.north_offset"] == pytest.approx(s % 360.0)
        assert {"instrument.<co2_h2o_analyser>.offset_north",
                "instrument.<co2_h2o_analyser>.offset_east"} <= set(v)
        assert all(x["assumed"] for x in m["values"])
        undeclared = {u["key"] or u["columns"][0]: u["reason"] for u in m["undeclared"]}
        # displacement and roughness equal to the canopy height are not taken
        # (fluxit-250): bench-066 had them reach the station's metadata
        assert set(undeclared) == {"Site.latitude", "Site.longitude", "surface_type",
                                   "Site.displacement_height", "Site.roughness_length"}
        assert "not below the canopy height" in undeclared["Site.displacement_height"]
        assert "of the canopy height" in undeclared["Site.roughness_length"]
        assert "not 1 (north) or -1 (south)" in undeclared["Site.latitude"]
        assert m["assumptions"][0]["column"] == "(units)"


@pytest.mark.skipif(not _CSI_TOB1.is_dir(), reason=f"the test bench is absent: {_CSI_TOB1}")
def test_csi_tob1_s_metadata_files_map_and_its_flux_table_is_not_taken():
    m = campbell_station.map_file(_CSI_TOB1 / "70306.MetaData_0.dat")
    assert m.sonic_model == "CSAT3A"
    v = {x.key: x.value for x in m.values}
    assert (v["Site.latitude"], v["Site.longitude"]) == (41.766, -111.855)
    assert v["instrument.<sonic>.north_offset"] == 0.0
    assert v["instrument.<co2_h2o_analyser>.offset_north"] == -4.066
    assert v["instrument.<co2_h2o_analyser>.offset_east"] == 2.905
    flux = identify_file(_CSI_TOB1 / "CR1000Xe_EasyFlux100_Flux_CSFormat.dat")
    assert flux.kind == "campbell-record"
    with pytest.raises(campbell_station.StationConfigError, match="not a station configuration"):
        campbell_station.read(_CSI_TOB1 / "CR1000Xe_EasyFlux100_Flux_CSFormat.dat")

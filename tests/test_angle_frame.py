"""Angles a file gives against true north (fluxit-234).

A Campbell station configuration's ``sonic_azimuth`` A is the bearing of the
sonic's head (its negative x axis) from true north. The mapping keeps the
north offset and the separations against true north and marks their blocks
``angle_frame = geographic``; every slot's metadata turns them to magnetic
north by the declination D in force (``metadata.resolve_angle_frames``), so
the result stays right when D is declared after the import or changes.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fluxit import campbell_station
from fluxit.aggregates import SonicResults
from fluxit.metadata import ANGLE_FRAMES, build_md_struct, resolve_angle_frames
from fluxit.steps.raw.adjust_anemometer_coordinates import (
    adjust_anemometer_coordinates_driver,
)
from fluxit.steps.raw.compute_wind_direction import compute_wind_direction


def _flat(declination=None, frame="geographic", north_offset=30.0,
          north=5.0, east=3.0) -> dict:
    flat = {"Site.latitude": 41.7,
            "instrument.A.model": "csat3", "instrument.A.type": "anemometer",
            "instrument.A.north_offset": north_offset,
            "instrument.B.model": "ec150", "instrument.B.type": "gas_analyzer",
            "instrument.B.offset_north": north, "instrument.B.offset_east": east,
            "instrument.B.offset_vertical": -2.0}
    if frame is not None:
        flat["instrument.A.angle_frame"] = frame
        flat["instrument.B.angle_frame"] = frame
    if declination is not None:
        flat["Site.magnetic_offset"] = declination
    return flat


def _plain(md: dict) -> dict:
    """``md`` without the frame key, to compare the numbers alone."""
    return {s: ({k: v for k, v in b.items() if k != "angle_frame"}
                if isinstance(b, dict) else b) for s, b in md.items()}


@pytest.mark.parametrize("declination", [None, 0.0, "0"])
def test_without_a_declination_nothing_changes(declination):
    md = build_md_struct(_flat(declination))
    assert _plain(md) == _plain(build_md_struct(_flat(declination, frame=None)))
    assert md["instrument.A"]["north_offset"] == 30.0
    assert (md["instrument.B"]["offset_north"], md["instrument.B"]["offset_east"]) == (5.0, 3.0)


def test_a_geographic_block_is_turned_to_magnetic_north_by_the_declination():
    md = build_md_struct(_flat(10.0))
    sonic, irga = md["instrument.A"], md["instrument.B"]
    assert sonic["north_offset"] == pytest.approx(20.0)
    # the separation keeps its length and turns by -D: 10 deg less of a bearing
    true_bearing = math.degrees(math.atan2(3.0, 5.0))
    bearing = math.degrees(math.atan2(irga["offset_east"], irga["offset_north"]))
    assert bearing == pytest.approx(true_bearing - 10.0)
    assert math.hypot(irga["offset_north"], irga["offset_east"]) == pytest.approx(math.hypot(5, 3))
    assert irga["offset_vertical"] == -2.0
    assert sonic["angle_frame"] == irga["angle_frame"] == "magnetic"
    # resolving again changes nothing
    again = resolve_angle_frames({k: dict(v) if isinstance(v, dict) else v
                                  for k, v in md.items()})
    assert again == md


def test_the_north_offset_wraps_and_a_magnetic_block_is_left_alone():
    md = build_md_struct(_flat(10.0, north_offset=4.0))
    assert md["instrument.A"]["north_offset"] == pytest.approx(354.0)
    md = build_md_struct(_flat(10.0, frame="magnetic"))
    assert md["instrument.A"]["north_offset"] == 30.0
    assert md["instrument.B"]["offset_north"] == 5.0
    md = build_md_struct(_flat(10.0, frame=None))
    assert md["instrument.A"]["north_offset"] == 30.0


def test_an_unreadable_value_is_left_for_the_check():
    flat = _flat(10.0)
    flat["instrument.B.offset_north"] = "five"
    md = build_md_struct(flat)
    assert md["instrument.B"]["offset_north"] == "five"
    assert md["instrument.B"]["offset_east"] == 3.0
    assert md["instrument.A"]["north_offset"] == pytest.approx(20.0)


def test_the_mapping_s_frame_is_the_metadata_s():
    assert campbell_station.GEOGRAPHIC in ANGLE_FRAMES


# ── the whole way: table -> metadata -> the slot's wind direction ─────

def _record(azimuth: float) -> dict:
    return {"latitude": 41.7, "hemisphere_NS": 1.0, "longitude": 111.8,
            "hemisphere_EW": -1.0, "height_measurement": 2.5,
            "sonic_azimuth": azimuth, "separation_x_irga": 0.04066,
            "separation_y_irga": 0.02905, "instr_1_model": "CSAT3A",
            "instr_2_model": "EC150"}


def _wind(md: dict, *, from_head: bool = True) -> tuple[float, float]:
    """``(WD, WD_MAG)`` of a steady wind coming from the sonic's head: along
    its negative x axis into the array, u > 0 in the sonic's frame."""
    n = 600
    d = pd.DataFrame({"U@A": np.full(n, 3.0 if from_head else -3.0),
                      "V@A": np.zeros(n), "W@A": np.zeros(n)})
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    d.attrs["sa_handle"] = "A"
    res = SonicResults(anemometer_id="A")
    cfg, md, d, res = adjust_anemometer_coordinates_driver({}, md, d, res)
    _, _, _, res = compute_wind_direction(cfg, md, d, res)
    return float(res.tu["WD"]), float(res.tu["WD_MAG"])


def _station_md(azimuth: float, declination: float | None) -> dict:
    keys = campbell_station.map_record(_record(azimuth)).ini_keys(
        {"sonic": "A", "co2_h2o_analyser": "B"})
    flat = {**keys, "instrument.A.model": "csat3a", "instrument.A.type": "anemometer",
            "instrument.B.model": "ec150", "instrument.B.type": "gas_analyzer"}
    if declination is not None:
        flat["Site.magnetic_offset"] = declination
    return build_md_struct(flat)


@pytest.mark.parametrize("azimuth", [0.0, 30.0, 200.0, 355.0])
def test_a_wind_from_the_sonic_s_head_is_reported_from_the_azimuth(azimuth):
    wd, wd_mag = _wind(_station_md(azimuth, 10.0))
    assert wd == pytest.approx(azimuth, abs=1e-9)
    assert wd_mag == pytest.approx((azimuth - 10.0) % 360.0, abs=1e-9)
    # and with no declination WD is the azimuth too, magnetic and true alike
    wd, wd_mag = _wind(_station_md(azimuth, None))
    assert wd == wd_mag == pytest.approx(azimuth, abs=1e-9)


def test_the_separation_keeps_its_place_against_the_wind():
    """In-situ's Horst & Lenschow term projects the separation on WD_MAG:
    the angle between them is the sonic frame's, whatever D."""
    def relative(declination):
        md = _station_md(30.0, declination)
        wd_mag = _wind(md)[1]
        irga = md["instrument.B"]
        bearing = math.degrees(math.atan2(irga["offset_east"], irga["offset_north"]))
        return (bearing - wd_mag) % 360.0
    assert relative(10.0) == pytest.approx(relative(None))
    assert relative(-14.5) == pytest.approx(relative(None))

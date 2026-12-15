"""The sonic's north, its u and v, and the analyser's separation, pinned to
outside references (fluxit-261).

LI-COR's EddyPro help, "Adjusting the anemometer coordinate system" (its text
and Figure 6-2), says where +u and +v point for each sonic, in degrees
clockwise from the anemometer's north (the direction a north offset is
measured to), seen from above:

    Gill HS (also R3, WindMaster), SPAR   +u   0   +v 270
    the same Gills, AXIS                  +u 330   +v 240
    Campbell CSAT3                        +u 180   +v  90

The analyser's separation is its position from the sonic, north and east
positive: EddyPro's ``northward_separation`` / ``eastward_separation`` (cm),
and ICOS BADM's ``ECSYS_SEP_NORTHWARD`` / ``ECSYS_SEP_EASTWARD`` ("SA
reference, negative values: SA is North [East] of GA", m). FluxIT keeps them
as ``offset_north`` / ``offset_east`` in cm.

A wind blowing toward bearing ``b`` has, on an axis pointing at bearing
``a``, the component ``speed * cos(b - a)``. The tests build each model's raw
u and v that way, run FluxIT's own raw steps, and check that the wind comes
from ``b + 180``. The north offsets are the bench stations' own: DK-Sor's
HS-50 (239), BE-Dor's HS-50 (149) and csi-week's CSAT3 (304).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit.aggregates import SonicResults
from fluxit.config import load_project_settings, normalize_cfg
from fluxit.steps.flux.spectral_corrections import (
    _hl09_addcf,
    _hl09_direction,
    _resolve_signed_separations,
)
from fluxit.steps.raw.adjust_anemometer_coordinates import (
    adjust_anemometer_coordinates_driver,
)
from fluxit.steps.raw.compute_wind_direction import compute_wind_direction, wrap360

_BENCH = testdata.bench()

# (model, wref, +u and +v in degrees clockwise from the anemometer's north)
_TABLE = [
    ("hs_50", "spar", 0.0, 270.0),
    ("hs_50", "axis", 330.0, 240.0),
    ("csat3", "", 180.0, 90.0),
]


def _cfg(tmp_path):
    ini = tmp_path / "project.ini"
    ini.write_text("[raw]\n", encoding="utf-8")
    return normalize_cfg(load_project_settings(str(ini)), str(ini))


def _wind_directions(cfg, block: dict, u_deg: float, v_deg: float,
                     toward: float) -> tuple[float, float]:
    """WD and WD_MAG FluxIT gives a steady wind blowing toward ``toward``
    (degrees from north), seen by a sonic whose +u and +v point at
    ``u_deg`` and ``v_deg`` (degrees from north)."""
    n, speed = 600, 3.0
    u = speed * math.cos(math.radians(toward - u_deg))
    v = speed * math.cos(math.radians(toward - v_deg))
    d = pd.DataFrame({"U@A": np.full(n, u), "V@A": np.full(n, v), "W@A": np.zeros(n)})
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    d.attrs["sa_handle"] = "A"
    res = SonicResults(anemometer_id="A")
    md = {"instrument.A": dict(block)}
    cfg, md, d, res = adjust_anemometer_coordinates_driver(cfg, md, d, res)
    _, _, _, res = compute_wind_direction(cfg, md, d, res)
    return float(res.tu["WD"]), float(res.tu["WD_MAG"])


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


@pytest.mark.parametrize("north_offset", [239.0, 149.0, 304.0, 0.0])
@pytest.mark.parametrize("model,wref,u_from_north,v_from_north", _TABLE)
def test_the_wind_comes_from_where_eddypros_axes_say(
        tmp_path, model, wref, u_from_north, v_from_north, north_offset):
    """For every model, wref and bench north offset, a wind blowing toward
    each of eight bearings is reported as coming from the opposite one."""
    cfg = _cfg(tmp_path)
    block = {"type": "anemometer", "model": model, "north_offset": str(north_offset),
             "wformat": "uvw"}
    if wref:
        block["wref"] = wref
    for toward in np.arange(0.0, 360.0, 45.0):
        wd, wd_mag = _wind_directions(cfg, block, north_offset + u_from_north,
                                      north_offset + v_from_north, toward)
        assert _angle_diff(wd, wrap360(toward + 180.0)) < 1e-6, (toward, wd)
        assert _angle_diff(wd_mag, wd) < 1e-9


@pytest.mark.parametrize("u,v,wd", [(3.0, 0.0, 59.0), (-3.0, 0.0, 239.0),
                                    (0.0, 3.0, 329.0), (0.0, -3.0, 149.0)])
def test_dk_sor_hs50_u_points_along_the_arm_to_239(tmp_path, u, v, wd):
    """DK-Sor's HS-50 (SPAR, north offset 239): +u points along the arm,
    away from the mast, to 239 degrees, +v to 149. A positive u alone is
    air that crossed the mast first, from 59 degrees, where the LI-7200RS
    inlet sits (61.7 degrees from the sonic)."""
    block = {"type": "anemometer", "model": "hs-50", "north_offset": "239",
             "wformat": "uvw", "wref": "spar"}
    n = 600
    d = pd.DataFrame({"U@A": np.full(n, u), "V@A": np.full(n, v), "W@A": np.zeros(n)})
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    d.attrs["sa_handle"] = "A"
    res = SonicResults(anemometer_id="A")
    cfg, md, d, res = adjust_anemometer_coordinates_driver(
        _cfg(tmp_path), {"instrument.A": block}, d, res)
    _, _, _, res = compute_wind_direction(cfg, md, d, res)
    assert float(res.raw["north_offset_effective"]) == 239.0
    assert _angle_diff(float(res.tu["WD"]), wd) < 1e-6


def test_the_hl09_bearing_is_from_the_inlet_to_the_sonic():
    """``_hl09_direction(nsep, -esep)`` is the bearing from the gas inlet
    to the sonic: DK-Sor's inlet, 14 cm north and 26 cm east of the sonic,
    lies at 61.7 degrees from it, so the helper returns 241.7."""
    to_inlet = math.degrees(math.atan2(26.0, 14.0))
    assert _hl09_direction(0.14, -0.26) == pytest.approx(to_inlet + 180.0, abs=1e-9)
    # one inlet in each quadrant: always the reverse of the sonic-to-inlet bearing
    for north, east in ((10, 10), (10, -10), (-10, 10), (-10, -10), (0, 10), (10, 0),
                        (0, -10), (-10, 0)):
        expected = wrap360(math.degrees(math.atan2(east, north)) + 180.0)
        assert _angle_diff(_hl09_direction(north, -east), expected) < 1e-9, (north, east)


def test_dk_sor_separation_is_29_5_cm_projected_on_the_wind():
    """DK-Sor's LI-7200RS inlet, 14 cm north and 26 cm east of the HS-50
    (EddyPro .metadata in cm, ICOS BADM INSTPAIR in m): 29.5 cm from the
    sonic at 61.7 degrees. Horst & Lenschow's cross-wind factor is 1 when the
    wind blows along that line, from either end, and largest across it."""
    nsep, esep, vsep = _resolve_signed_separations(
        {"offset_north": "14", "offset_east": "26", "offset_vertical": "0"})
    assert (nsep, esep, vsep) == pytest.approx((0.14, 0.26, 0.0))
    r = math.hypot(nsep, esep)
    assert r == pytest.approx(0.2953, abs=1e-4)
    to_inlet = math.degrees(math.atan2(esep, nsep))
    z, d, zL = 43.6, 20.0, -0.2

    def cross(wd):
        return _hl09_addcf("cross_and_vertical", z, d, zL, wd, nsep, esep, vsep)

    # along the line sonic-inlet, from the inlet's side and from the sonic's
    assert cross(to_inlet) == pytest.approx(1.0, abs=1e-12)
    assert cross(to_inlet + 180.0) == pytest.approx(1.0, abs=1e-12)
    # across it: the whole 29.5 cm is cross-wind, the same as an inlet
    # 29.5 cm north of the sonic under an east wind
    across = cross(to_inlet + 90.0)
    assert across > 1.0
    assert across == pytest.approx(
        _hl09_addcf("cross_and_vertical", z, d, zL, 90.0, r, 0.0, 0.0), rel=1e-12)
    assert cross(to_inlet - 90.0) == pytest.approx(across, rel=1e-12)


_STATIONS = [
    # set, .metadata, sonic model, wref, north offset, then each analyser's
    # (north, east, vertical) in cm as the file gives them
    ("icos-dk-sor", "meta/DK-Sor.metadata", "hs_50", "spar", 239.0,
     [(14.0, 26.0, 0.0)]),
    ("icos-ascii", "meta/BE-Dor.metadata", "hs_50", "spar", 149.0,
     [(16.0, -11.0, -4.0)]),
    ("csi-week", "meta/MBP.metadata", "csat3", "", 304.0,
     [(8.0, 16.0, -1.0), (-30.0, 18.0, 3.0)]),
]


def _blocks(text: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    section = ""
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1]
            out.setdefault(section, {})
            continue
        if "=" in s and section:
            k, v = s.split("=", 1)
            out[section][k.strip()] = v.strip()
    return out


@pytest.mark.parametrize("folder,name,model,wref,north_offset,analysers", _STATIONS)
def test_the_converter_keeps_the_benchs_orientation_and_separations(
        folder, name, model, wref, north_offset, analysers):
    """EddyPro's .metadata of three bench stations: the north offset and
    wref are copied, the separations stay in cm, signs and all."""
    from fluxit.ep2fluxit._metadata import convert_metadata

    path = _BENCH / folder / name
    if not path.is_file():
        pytest.skip(testdata.skip_reason(path))
    blocks = _blocks(convert_metadata(path).text)
    sonic = next(b for b in blocks.values() if b.get("type") == "anemometer")
    assert sonic["model"].replace("-", "_").lower() == model
    assert float(sonic["north_offset"]) == north_offset
    assert sonic.get("wref", "") == wref
    got = sorted(
        (float(b["offset_north"]), float(b["offset_east"]), float(b["offset_vertical"]))
        for b in blocks.values() if b.get("type") in {"gas_analyzer", "integrated"})
    assert got == sorted(analysers)

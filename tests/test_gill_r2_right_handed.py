"""The Gill R2 is made right-handed (fluxit-266).

The R2 is left-handed: +u at 150 and +v at 240 degrees clockwise from the
anemometer's north, seen from above (LI-COR's EddyPro help, "Adjusting the
anemometer coordinate system"). EddyPro's
``src/src_rp/adjust_sonic_coordinates.f90`` lines 111-120 turn it, for every
wref, into

    u' = -u cos30 - v sin30
    v' = -u sin30 + v cos30

which is u inverted and then the other Gills' 30 degree turn (lines 98-110,
there only when wref = axis). FluxIT's registry says the same with
``negate_u = true``, ``uv_rotation = 30`` and ``uv_rotation_always = true``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.config import load_project_settings, normalize_cfg
from fluxit.instruments import _coordinate_convention, registry_entries
from fluxit.steps.raw.adjust_anemometer_coordinates import (
    adjust_anemometer_coordinates_driver,
)
from fluxit.steps.raw.compute_wind_direction import compute_wind_direction, wrap360

_C30 = math.cos(math.radians(30.0))
_S30 = math.sin(math.radians(30.0))
_WREFS = ["spar", "axis", "na", ""]


def _cfg(tmp_path):
    ini = tmp_path / "project.ini"
    ini.write_text("[raw]\n", encoding="utf-8")
    return normalize_cfg(load_project_settings(str(ini)), str(ini))


def _block(model: str, wref: str, north_offset: float = 0.0) -> dict:
    block = {"type": "anemometer", "model": model, "wformat": "uvw",
             "north_offset": str(north_offset)}
    if wref:
        block["wref"] = wref
    return block


def _run(cfg, block: dict, u, v, w):
    d = pd.DataFrame({"U@A": np.asarray(u, float), "V@A": np.asarray(v, float),
                      "W@A": np.asarray(w, float)})
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    d.attrs["sa_handle"] = "A"
    res = SonicResults(anemometer_id="A")
    md = {"instrument.A": dict(block)}
    cfg, md, d, res = adjust_anemometer_coordinates_driver(cfg, md, d, res)
    return cfg, md, d, res


def _record(n: int = 2000, seed: int = 266):
    rng = np.random.default_rng(seed)
    return (rng.normal(2.0, 1.5, n), rng.normal(-1.0, 1.5, n), rng.normal(0.0, 0.3, n))


@pytest.mark.parametrize("wref", _WREFS)
def test_an_r2_record_is_eddypros_u_prime_v_prime(tmp_path, wref):
    """A synthetic R2 record against EddyPro's two formulas, to 1e-12, for
    every wref; w is untouched."""
    u, v, w = _record()
    _, _, d, _ = _run(_cfg(tmp_path), _block("r2", wref), u, v, w)
    np.testing.assert_allclose(d["U@A"].to_numpy(), -u * _C30 - v * _S30,
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(d["V@A"].to_numpy(), -u * _S30 + v * _C30,
                               rtol=0, atol=1e-12)
    np.testing.assert_array_equal(d["W@A"].to_numpy(), w)


# (where the wind comes from, u' and v' of a 3 m/s wind after the step)
_FROM = [
    ("north", 0.0, -3.0, 0.0),
    ("east", 90.0, 0.0, 3.0),
    ("south", 180.0, 3.0, 0.0),
    ("west", 270.0, 0.0, -3.0),
]


@pytest.mark.parametrize("wref", _WREFS)
@pytest.mark.parametrize("name,from_deg,u_after,v_after", _FROM)
def test_wind_from_each_quarter_gives_its_direction(
        tmp_path, wref, name, from_deg, u_after, v_after):
    """An R2 with its north to true north (north offset 0) sees a wind from
    north, east, south and west on its own axes, +u at 150 and +v at 240;
    after the step u points north and v west, and the wind direction is the
    one the wind comes from."""
    speed, n = 3.0, 600
    toward = from_deg + 180.0
    u = np.full(n, speed * math.cos(math.radians(toward - 150.0)))
    v = np.full(n, speed * math.cos(math.radians(toward - 240.0)))
    cfg, md, d, res = _run(_cfg(tmp_path), _block("r2", wref), u, v, np.zeros(n))
    assert d["U@A"].iloc[0] == pytest.approx(u_after, abs=1e-12), name
    assert d["V@A"].iloc[0] == pytest.approx(v_after, abs=1e-12), name
    _, _, _, res = compute_wind_direction(cfg, md, d, res)
    wd = float(res.tu["WD"])
    assert abs((wd - wrap360(from_deg) + 180.0) % 360.0 - 180.0) < 1e-6, (name, wd)


@pytest.mark.parametrize("north_offset", [0.0, 239.0, 149.0, 304.0])
@pytest.mark.parametrize("wref", _WREFS)
def test_eight_bearings_through_a_north_offset(tmp_path, wref, north_offset):
    """The R2's +u and +v at 150 and 240 degrees from its own north, with the
    bench stations' north offsets: every bearing comes back as itself."""
    cfg = _cfg(tmp_path)
    block = _block("r2", wref, north_offset)
    speed, n = 3.0, 300
    for toward in np.arange(0.0, 360.0, 45.0):
        u = np.full(n, speed * math.cos(math.radians(toward - north_offset - 150.0)))
        v = np.full(n, speed * math.cos(math.radians(toward - north_offset - 240.0)))
        cfg, md, d, res = _run(cfg, block, u, v, np.zeros(n))
        _, _, _, res = compute_wind_direction(cfg, md, d, res)
        wd = float(res.tu["WD"])
        assert abs((wd - wrap360(toward + 180.0) + 180.0) % 360.0 - 180.0) < 1e-6, (
            toward, wd)


def _old_step(entry: dict, wref: str, u, v, w):
    """What the step did to a uvw record before fluxit-266, written out:
    the registry's uv_rotation only when wref = axis, then negate_v."""
    u, v, w = u.copy(), v.copy(), w.copy()
    rot = entry.get("uv_rotation")
    if rot is not None and float(rot) != 0 and wref == "axis":
        a = math.radians(float(rot))
        u, v = u * math.cos(a) - v * math.sin(a), u * math.sin(a) + v * math.cos(a)
    if str(entry.get("negate_v", "")).lower() in {"true", "1", "yes"}:
        v = -v
    return u, v, w


def _other_sonics() -> list[str]:
    return sorted(e.model for e in registry_entries()
                  if e.kind == "sa" and e.model != "r2"
                  and not e.model.startswith("generic"))


@pytest.mark.parametrize("wref", _WREFS)
@pytest.mark.parametrize("model", _other_sonics())
def test_every_other_sonic_is_unchanged_to_the_bit(tmp_path, model, wref):
    """No sonic but the R2 carries negate_u or uv_rotation_always, and each
    one's u, v, w come out bit for bit as before."""
    entry = next(e.entry for e in registry_entries()
                 if e.kind == "sa" and e.model == model)
    assert "negate_u" not in entry and "uv_rotation_always" not in entry
    u, v, w = _record(seed=sum(map(ord, model)))
    _, _, d, _ = _run(_cfg(tmp_path), _block(model, wref), u, v, w)
    eu, ev, ew = _old_step(entry, wref, u, v, w)
    np.testing.assert_array_equal(d["U@A"].to_numpy(), eu)
    np.testing.assert_array_equal(d["V@A"].to_numpy(), ev)
    np.testing.assert_array_equal(d["W@A"].to_numpy(), ew)


def test_the_registry_table_says_what_the_r2_gets():
    """CONFIG.md's model table is rendered from the registry: the R2's row
    names the inversion and the turn for every wref."""
    entry = next(e.entry for e in registry_entries()
                 if e.kind == "sa" and e.model == "r2")
    assert _coordinate_convention(entry) == "negate U; 30° UV rotation for every `wref`"
    hs = next(e.entry for e in registry_entries()
              if e.kind == "sa" and e.model == "hs_50")
    assert _coordinate_convention(hs) == "30° UV rotation when `wref = axis`"

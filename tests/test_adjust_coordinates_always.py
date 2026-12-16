"""The anemometer's coordinate adjustment always runs (fluxit-063).

The reduction recipe pinned the step on, while processing ran it only when the
project set ``raw.adjust_anemometer_coordinates``. With it off a polar-format
sonic gave no wind components, a uSonic-3 or a CSAT3 a wind direction off by
90 or 180 degrees, and the planar fit applied planes fitted in one frame to
slots placed in another. What the step applies is a fact about the
instrument, so processing now runs it whatever the key says, and a project
that sets it false is told once that the key is ignored.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.config import load_project_settings, normalize_cfg
from fluxit.output_fluxnet import derive_method_echo
from fluxit.steps.raw.adjust_anemometer_coordinates import (
    adjust_anemometer_coordinates_driver,
    warn_if_switched_off,
)
from fluxit.steps.raw.compute_wind_direction import compute_wind_direction


def _cfg(tmp_path, value: str | None):
    ini = tmp_path / "project.ini"
    line = "" if value is None else f"adjust_anemometer_coordinates = {value}\n"
    ini.write_text("[raw]\n" + line, encoding="utf-8")
    return normalize_cfg(load_project_settings(str(ini)), str(ini))


def _slot(u, v, w=None):
    n = len(u)
    d = pd.DataFrame({"U@A": np.asarray(u, float), "V@A": np.asarray(v, float),
                      "W@A": np.zeros(n) if w is None else np.asarray(w, float)})
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    d.attrs["sa_handle"] = "A"
    return d, SonicResults(anemometer_id="A")


def _wd(cfg, block: dict) -> float:
    """The slot's WD after the adjustment, for a steady sonic-frame wind."""
    ang = np.radians(180.0 - 100.0)            # blowing from 100 deg, sonic frame
    d, res = _slot(np.full(600, 3.0 * np.cos(ang)), np.full(600, 3.0 * np.sin(ang)))
    md = {"instrument.A": dict(block)}
    cfg, md, d, res = adjust_anemometer_coordinates_driver(cfg, md, d, res)
    _, _, _, res = compute_wind_direction(cfg, md, d, res)
    return float(res.tu["WD"])


@pytest.mark.parametrize("model,adj", [("usonic3_classa", 90.0), ("csat3", -180.0)])
def test_the_key_does_not_change_the_wind_direction(tmp_path, model, adj):
    block = {"type": "anemometer", "model": model, "north_offset": "0"}
    by_key = {}
    for value in ("false", "true", None):
        sub = tmp_path / str(value)
        sub.mkdir()
        by_key[value] = _wd(_cfg(sub, value), block)
    assert by_key["false"] == by_key["true"] == by_key[None]
    # ...and it is the model's convention applied, not the raw sonic angle.
    assert by_key["true"] == pytest.approx((100.0 + adj) % 360.0, abs=1e-6)


def test_a_polar_sonic_gives_wind_components_with_the_key_false(tmp_path):
    cfg = _cfg(tmp_path, "false")
    direction = np.array([0.0, 90.0, 180.0, 270.0])
    speed = np.array([2.0, 3.0, 4.0, 5.0])
    d, res = _slot(direction, speed, np.full(4, 0.1))
    md = {"instrument.A": {"model": "custom", "wformat": "polar_w"}}
    _, _, d, _ = adjust_anemometer_coordinates_driver(cfg, md, d, res)
    np.testing.assert_allclose(d["U@A"], speed * np.cos(np.deg2rad(direction)), atol=1e-12)
    np.testing.assert_allclose(d["V@A"], -speed * np.sin(np.deg2rad(direction)), atol=1e-12)
    np.testing.assert_allclose(np.hypot(d["U@A"], d["V@A"]), speed)


def test_the_effective_north_offset_is_published_with_the_key_false(tmp_path):
    d, res = _slot([1.0], [0.0])
    md = {"instrument.A": {"type": "anemometer", "model": "csat3", "north_offset": "10"}}
    _, _, _, res = adjust_anemometer_coordinates_driver(_cfg(tmp_path, "false"), md, d, res)
    assert float(getattr(res.raw["north_offset_effective"], "magnitude",
                         res.raw["north_offset_effective"])) == -170.0


@pytest.mark.parametrize("value", ["false", "no", "0"])
def test_a_project_that_sets_it_false_is_warned_once(tmp_path, caplog, value):
    cfg = _cfg(tmp_path, value)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert warn_if_switched_off(cfg) is True
    hits = [r for r in caplog.records
            if "adjust_anemometer_coordinates" in r.getMessage()]
    assert len(hits) == 1
    assert "ignored" in hits[0].getMessage()


@pytest.mark.parametrize("value", ["true", None])
def test_unset_or_true_says_nothing(tmp_path, caplog, value):
    cfg = _cfg(tmp_path, value)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert warn_if_switched_off(cfg) is False
    assert not caplog.records


def test_the_driver_itself_does_not_warn_per_slot(tmp_path, caplog):
    cfg = _cfg(tmp_path, "false")
    d, res = _slot([1.0, 2.0], [0.0, 0.0])
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        adjust_anemometer_coordinates_driver(
            cfg, {"instrument.A": {"type": "anemometer", "model": "csat3"}}, d, res)
    assert not caplog.records


@pytest.mark.parametrize("value", ["true", "false"])
def test_wboost_applied_is_zero_whatever_the_key(value):
    assert derive_method_echo({"raw.adjust_anemometer_coordinates": value})["WBOOST_APPLIED"] == 0

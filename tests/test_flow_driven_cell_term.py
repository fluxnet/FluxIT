"""A closed cell's averaging term driven by the flow through it (fluxit-263).

Grey, 26 Nov 2026: "let's use a cell term driven by flow instead of wind".
A closed path that declares ``cell_pressure`` (the TGAs, from the registry)
is averaged along its cell, ``path_length`` long, at the gas speed in it,
U_cell = Q (p_ambient / p_cell) / (pi d^2 / 4), with no path-width term; where
a figure is missing it has no averaging term, never the wind-driven one. An
open path and a closed path without a cell pressure (the LI-7200) are as they
were. DECISIONS 16941-16942.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pytest
from test_spectral_golden import CO2, W, _cfg, _slot

from fluxit.steps.flux import spectral_corrections as sc
from fluxit.steps.flux.spectral_corrections import correct_spectral_attenuations_driver
from fluxit.steps.flux.transfer_functions import (
    cell_flow_speed,
    equivalent_time_constant,
    tf_path_averaging_irga,
)

# The hand computation (reports/fluxit-269-...): a TGA200A, L = 1464 mm (Ben
# Conrad, CSI) and d = 12.7 mm, p_cell = 3.1 kPa (Campbell's note on its
# low-power TGA200A system), at Q = 15 L/min with p_ambient = 100 kPa.
# Area pi d^2 / 4 = 1.2667687e-4 m^2, Q = 2.5e-4 m^3/s,
# U_cell = 2.5e-4 x (100 / 3.1) / 1.2667687e-4 = 63.6621046 m/s.
U_CELL_HAND = 63.6621045610
# Moore (1986)'s line term, (3 + e^-2x - 4 (1 - e^-2x) / 2x) / 2x, falls to
# half power at x = 2.0619014 (root finding), so f = x U_cell / (pi L):
F_HALF_MONCRIEFF_HAND = 28.5402605380     # Hz
# Massman (2000)'s tau = L / (4 U_cell) = 5.7491031 ms, f = 1 / (2 pi tau):
TAU_MASSMAN_HAND = 5.7491030578e-3        # s
F_HALF_MASSMAN_HAND = 27.6834388757       # Hz


@pytest.fixture(autouse=True)
def _fresh_warnings():
    sc._MISSING_SPEC_WARNED.clear()
    yield
    sc._MISSING_SPEC_WARNED.clear()


def _tga200a(**overrides) -> dict:
    specs = {"model": "tga200a", "type": "gas_analyzer", "path_type": "closed",
             "path_length": "1464", "path_width": "12.7", "response_time": "55",
             "cell_pressure": "3.1", "tube_length": "500", "tube_inner_diam": "9.5",
             "flow_rate": "15"}
    specs.update(overrides)
    return {k: v for k, v in specs.items() if v is not None}


def test_the_gas_speed_in_a_tga200a_cell_at_15_lpm_and_3_1_kpa():
    assert cell_flow_speed(15 / 60000, 0.0127, 100e3, 3.1e3) == pytest.approx(
        U_CELL_HAND, rel=1e-10)
    length, width, speed = sc._analyser_averaging("B", _tga200a(), 100e3)
    assert length == 1.464
    assert width == 0.0          # no path-width term as a sensor in the wind
    assert speed == pytest.approx(U_CELL_HAND, rel=1e-10)


def test_the_cell_term_s_half_power_frequency_matches_the_hand_computation():
    _, _, speed = sc._analyser_averaging("B", _tga200a(), 100e3)
    tf = tf_path_averaging_irga(np.array([F_HALF_MONCRIEFF_HAND]), 1.464, speed)
    assert tf[0] ** 2 == pytest.approx(0.5, rel=1e-9)
    # Massman00: the analyser's line term alone, at the gas speed, no volume term
    tau = equivalent_time_constant(0.0, 0.0, 1.464, 0.0, 0.0, U=2.5, ga_speed=speed)
    assert tau == pytest.approx(TAU_MASSMAN_HAND, rel=1e-9)
    assert 1.0 / (2 * math.pi * tau) == pytest.approx(F_HALF_MASSMAN_HAND, rel=1e-9)
    # the wind-driven term the same cell had at 2.5 m/s cut at 1.12 Hz
    wind = tf_path_averaging_irga(np.array([1.120771]), 1.464, 2.5)
    assert wind[0] ** 2 == pytest.approx(0.5, rel=1e-5)


@pytest.mark.parametrize(("drop", "named"), [
    ({"flow_rate": None}, "flow_rate"),
    ({"cell_pressure": "0"}, "cell_pressure"),
    ({"path_width": None}, "path_width"),
])
def test_a_missing_figure_gives_no_cell_term_and_says_so(drop, named, caplog):
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert sc._analyser_averaging("B", _tga200a(**drop), 100e3) == (0.0, 0.0, None)
    (rec,) = [r for r in caplog.records if "closed cell" in r.getMessage()]
    assert named in rec.getMessage() and "no averaging term" in rec.getMessage()


def test_no_ambient_pressure_gives_no_cell_term_and_says_so(caplog):
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert sc._analyser_averaging("B", _tga200a(), None) == (0.0, 0.0, None)
    assert any("ambient pressure" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("specs", [
    {"path_type": "open", "path_length": "125", "path_width": "9"},
    # an open path that names a cell pressure is still a sensor in the wind
    {"path_type": "open", "path_length": "125", "path_width": "9", "cell_pressure": "2"},
    # a closed path with no cell pressure: the LI-COR cells, the EC155
    {"path_type": "closed", "path_length": "127", "path_width": "12.7",
     "flow_rate": "15"},
])
def test_a_sensor_in_the_wind_keeps_its_figures(specs):
    assert sc._analyser_averaging("C", specs, 100e3) == (
        float(specs["path_length"]) / 1000, float(specs["path_width"]) / 1000, None)


def test_the_li7200_is_read_as_before():
    """The registry gives the LI-7200 no cell pressure."""
    md = {"instrument.B": {"model": "li7200", "type": "gas_analyzer",
                           "path_type": "closed", "flow_rate": "15"}}
    specs = sc.resolve_ga_specs(md, "B")
    assert "cell_pressure" not in specs
    assert sc._analyser_averaging("B", specs, 100e3) == (0.127, 0.0127, None)


# ── through the correction driver: the slot of test_spectral_golden ──

def _scf(method: str, instrument_b: dict, *, no_pressure: bool = False) -> float:
    md, res = _slot()
    md["instrument.B"] = instrument_b
    if no_pressure:
        md["Site"].pop("elevation")
        res.st.pop("PA")
    correct_spectral_attenuations_driver(_cfg(method), md, res)
    return res.scf[W][CO2]


def _custom(**figures) -> dict:
    """instrument.B of test_spectral_golden with other path figures."""
    md, _ = _slot()
    block = dict(md["instrument.B"])
    block.update(figures)
    return {k: v for k, v in block.items() if v is not None}


@pytest.mark.parametrize("method", ["moncrieff97", "massman00"])
def test_the_correction_averages_a_tga_cell_at_the_gas_speed(method):
    """A TGA's factor is that of a sensor in the wind whose path is shortened
    by U / U_cell and has no width: x = pi f L / U_cell either way."""
    tga = _custom(model="tga200a", path_length=None, path_width=None,
                  response_time=None, flow_rate=15)
    got = _scf(method, tga)
    md, res = _slot()
    pa = sc._resolve_pressure(md, res.st, "A")      # the slot's own
    u_cell = cell_flow_speed(15 / 60000, 0.0127, pa, 3.1e3)
    same = _custom(model="custom", path_length=1464 * 2.5 / u_cell, path_width=0,
                   response_time=55, flow_rate=15)
    assert got == pytest.approx(_scf(method, same), rel=1e-12)
    wind = _custom(model="custom", path_length=1464, path_width=12.7,
                   response_time=55, flow_rate=15)
    assert got < _scf(method, wind)


@pytest.mark.parametrize("method", ["moncrieff97", "massman00"])
def test_with_no_ambient_pressure_a_tga_cell_has_no_averaging_term(method, caplog):
    tga = _custom(model="tga200a", path_length=None, path_width=None,
                  response_time=None, flow_rate=15)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        got = _scf(method, tga, no_pressure=True)
    none = _custom(model="custom", path_length=0, path_width=0, response_time=55,
                   flow_rate=15)
    assert got == pytest.approx(_scf(method, none, no_pressure=True), rel=1e-12)
    wind = _custom(model="custom", path_length=1464, path_width=12.7,
                   response_time=55, flow_rate=15)
    assert got !=pytest.approx(_scf(method, wind, no_pressure=True), rel=1e-6)
    assert any("closed cell" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("method", ["moncrieff97", "massman00"])
def test_a_metadata_cell_pressure_makes_any_closed_path_a_flow_cell(method):
    """The key, not the model: a custom closed path that declares one."""
    flow = _custom(cell_pressure=2)
    wind = _custom()
    assert _scf(method, flow) != pytest.approx(_scf(method, wind), rel=1e-6)

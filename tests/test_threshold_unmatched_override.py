"""An override key that matches no column the screen sees is reported (fluxit-144).

``raw.filter_physical_thresholds.min|max.<name>`` is read for a column and for
its base; a name that is neither, e.g. ``max.CO2_MOLE_FRACTION@B`` on a closed
path whose screen sees the converted ``CO2_MIXING_RATIO@B``, was ignored
without a word. The screen now warns once per key, naming the key that would
work where there is one. A warning only: what is screened does not change.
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
    filter_physical_thresholds_driver,
    screen_plan,
    unmatched_overrides,
)

N = 200
KEY = "raw.filter_physical_thresholds"
P = KEY + "."


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    d = pd.DataFrame({
        "U@A": rng.normal(3.0, 2.0, N),
        "V@A": rng.normal(1.0, 2.0, N),
        "W@A": rng.normal(0.0, 0.2, N),
        "T_SONIC@A": rng.normal(290.0, 1.0, N),
        "CO2_MIXING_RATIO@B": rng.normal(420e-6, 5e-6, N),
        "H2O_MIXING_RATIO@B": rng.normal(10e-3, 1e-3, N),
        "T_CELL@B": rng.normal(35.0, 0.5, N),
    })
    d.attrs["_units_current"] = {"U@A": "m/s", "V@A": "m/s", "W@A": "m/s",
                                 "T_SONIC@A": "K", "CO2_MIXING_RATIO@B": "mol/mol",
                                 "H2O_MIXING_RATIO@B": "mol/mol"}
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    return d


def _cfg(extra=None):
    return normalize_cfg({KEY: "default", **(extra or {})}, "x.ini")


@pytest.fixture(autouse=True)
def _fresh():
    fpt._UNMATCHED_WARNED.clear()
    yield
    fpt._UNMATCHED_WARNED.clear()


def _cols():
    return list(_frame().columns)


def test_keys_that_match_a_column_a_base_or_ws_are_not_reported():
    cfg = _cfg({P + "max.CO2_MIXING_RATIO@B": "1e-3", P + "min.T_SONIC": "250",
                P + "max.WS": "30", P + "max.T_CELL@B": "330",
                P + "columns": "", P + "failure_policy": "warn"})
    assert unmatched_overrides(cfg, _cols()) == []


def test_a_gas_in_another_form_points_at_the_form_the_screen_sees():
    cfg = _cfg({P + "max.CO2_MOLE_FRACTION@B": "1e-3", P + "min.H2O_MF": "0",
                P + "max.CO2": "1e-3"})
    got = {m.key: m.suggested for m in unmatched_overrides(cfg, _cols())}
    assert got == {P + "max.CO2_MOLE_FRACTION@B": (P + "max.CO2_MIXING_RATIO@B",),
                   P + "min.H2O_MF": (P + "min.H2O_MIXING_RATIO",),
                   P + "max.CO2": (P + "max.CO2_MIXING_RATIO",)}


def test_another_instrument_or_case_points_at_the_column_there_is():
    cfg = _cfg({P + "max.T_SONIC@C": "330", P + "max.t_cell@b": "330"})
    got = {m.key: m.suggested for m in unmatched_overrides(cfg, _cols())}
    assert got == {P + "max.T_SONIC@C": (P + "max.T_SONIC@A",),
                   P + "max.t_cell@b": (P + "max.T_CELL@B",)}


def test_nothing_close_is_reported_without_a_suggestion():
    cfg = _cfg({P + "max.CH4_MIXING_RATIO@B": "1e-5", P + "min.NOTHING": "0"})
    got = {m.key: m.suggested for m in unmatched_overrides(cfg, _cols())}
    assert got == {P + "max.CH4_MIXING_RATIO@B": (), P + "min.NOTHING": ()}


def test_the_screen_warns_once_per_key_and_screens_as_before(caplog):
    extra = {P + "max.CO2_MOLE_FRACTION@B": "1e-9"}
    d = _frame()
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        for _ in range(3):   # three slots
            res = SonicResults(anemometer_id="A")
            _, _, out, res = filter_physical_thresholds_driver(_cfg(extra), {}, d.copy(), res,
                                                               part="rest")
    msgs = [r.getMessage() for r in caplog.records if "matches no column" in r.getMessage()]
    assert len(msgs) == 1
    assert "'raw.filter_physical_thresholds.max.CO2_MOLE_FRACTION@B'" in msgs[0]
    assert "'raw.filter_physical_thresholds.max.CO2_MIXING_RATIO@B' would set" in msgs[0]
    # the ignored key changes nothing: CO2 keeps its species bounds
    pd.testing.assert_frame_equal(out, filter_physical_thresholds_driver(
        _cfg(), {}, d.copy(), SonicResults(anemometer_id="A"), part="rest")[2])


def test_the_cell_pass_and_the_plan_for_the_app_do_not_warn(caplog):
    extra = {P + "max.CO2_MOLE_FRACTION@B": "1e-9"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        filter_physical_thresholds_driver(_cfg(extra), {}, _frame(),
                                          SonicResults(anemometer_id="A"), part="cell")
        screen_plan(_cfg(extra), {}, _frame(), "all", warn=False)
    assert not [r for r in caplog.records if "matches no column" in r.getMessage()]
    assert not fpt._UNMATCHED_WARNED

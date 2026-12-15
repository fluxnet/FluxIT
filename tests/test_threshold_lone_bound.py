"""A threshold bound set alone applies on its own (fluxit-143).

Before, a variable with no default and only one of ``min.<VAR>`` /
``max.<VAR>`` set resolved to "no bounds": the setting was ignored with a
warning. Thirteen e2e configs set ``max.WS = 30`` alone, so the joint wind
speed check never ran and U and V were screened at +-50 m/s each.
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
    DEFAULT_THRESHOLDS,
    KIND_BY_JOINT,
    KIND_COLUMN,
    KIND_JOINT,
    SOURCE_DEFAULT,
    SOURCE_NONE,
    SOURCE_OPEN,
    SOURCE_OVERRIDE,
    filter_physical_thresholds_driver,
    screen_plan,
)

N = 400
KEY = "raw.filter_physical_thresholds"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    d = pd.DataFrame({
        "U@A": rng.normal(3.0, 2.0, N),
        "V@A": rng.normal(1.0, 2.0, N),
        "W@A": rng.normal(0.0, 0.2, N),
        "MYSTERY@A": rng.normal(1.0, 0.1, N),   # no default bounds it
    })
    d.attrs["_units_current"] = {"U@A": "m/s", "V@A": "m/s", "W@A": "m/s"}
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    return d


def _cfg(extra=None):
    return normalize_cfg({KEY: "default", **(extra or {})}, "x.ini")


def _plan(extra=None):
    return {p.column: p for p in screen_plan(_cfg(extra), {}, _frame(), "all", warn=False)}


def _run(extra=None):
    d = _frame()
    res = SonicResults(anemometer_id="A")
    _, _, out, res = filter_physical_thresholds_driver(_cfg(extra), {}, d.copy(), res)
    return d, out, res


def _mag(v):
    return float(getattr(v, "magnitude", v))


def test_a_lone_max_screens_above_it_and_leaves_the_bottom_open():
    p = _plan({f"{KEY}.max.MYSTERY": "1.1"})["MYSTERY@A"]
    assert (p.kind, p.screened) == (KIND_COLUMN, True)
    assert (p.min, p.max) == (-np.inf, 1.1)
    assert (p.source_min, p.source_max) == (SOURCE_OPEN, SOURCE_OVERRIDE)
    before, after, res = _run({f"{KEY}.max.MYSTERY": "1.1"})
    x = before["MYSTERY@A"].to_numpy()
    expect_nan = x > 1.1
    assert 0 < expect_nan.sum() < N
    assert np.array_equal(np.isnan(after["MYSTERY@A"].to_numpy()), expect_nan)
    assert _mag(res.raw["nrex.abslim.MYSTERY@A"]) == expect_nan.sum()
    assert _mag(res.raw["abslim.min.MYSTERY@A"]) == -np.inf
    assert _mag(res.raw["abslim.max.MYSTERY@A"]) == 1.1


def test_a_lone_min_screens_below_it_and_leaves_the_top_open():
    p = _plan({f"{KEY}.min.MYSTERY@A": "0.9"})["MYSTERY@A"]
    assert (p.min, p.max) == (0.9, np.inf)
    assert (p.source_min, p.source_max) == (SOURCE_OVERRIDE, SOURCE_OPEN)
    before, after, _res = _run({f"{KEY}.min.MYSTERY@A": "0.9"})
    x = before["MYSTERY@A"].to_numpy()
    assert np.array_equal(np.isnan(after["MYSTERY@A"].to_numpy()), x < 0.9)


def test_a_lone_max_ws_runs_the_joint_check_from_zero():
    extra = {f"{KEY}.max.WS": "4.0"}
    plan = _plan(extra)
    ws = plan["WS"]
    assert (ws.kind, ws.screened, ws.min, ws.max) == (KIND_JOINT, True, 0.0, 4.0)
    assert (ws.source_min, ws.source_max) == (SOURCE_DEFAULT, SOURCE_OVERRIDE)
    for col in ("U@A", "V@A"):
        assert (plan[col].kind, plan[col].min, plan[col].max) == (KIND_BY_JOINT, 0.0, 4.0)
    before, after, res = _run(extra)
    speed = np.hypot(before["U@A"].to_numpy(), before["V@A"].to_numpy())
    out = speed > 4.0
    assert 0 < out.sum() < N
    for col in ("U@A", "V@A"):
        assert np.array_equal(np.isnan(after[col].to_numpy()), out)
        assert _mag(res.raw[f"nrex.abslim.{col}"]) == out.sum()
    assert (_mag(res.raw["abslim.min.WS"]), _mag(res.raw["abslim.max.WS"])) == (0.0, 4.0)
    assert "abslim.min.U@A" not in res.raw


def test_a_lone_min_ws_leaves_the_top_open():
    ws = _plan({f"{KEY}.min.WS": "0.5"})["WS"]
    assert (ws.screened, ws.min, ws.max) == (True, 0.5, np.inf)
    assert (ws.source_min, ws.source_max) == (SOURCE_OVERRIDE, SOURCE_OPEN)


def test_a_lone_bound_with_a_default_still_takes_the_default_for_the_other_side():
    w = _plan({f"{KEY}.max.W": "4"})["W@A"]
    assert (w.min, w.max) == (DEFAULT_THRESHOLDS["W"][0], 4.0)
    assert (w.source_min, w.source_max) == (SOURCE_DEFAULT, SOURCE_OVERRIDE)


def test_neither_bound_leaves_the_column_unscreened_and_says_so(caplog):
    plan = _plan()
    assert not plan["MYSTERY@A"].screened and not plan["WS"].screened
    assert (plan["MYSTERY@A"].source_min, plan["MYSTERY@A"].source_max) == (
        SOURCE_NONE, SOURCE_NONE)
    # U and V keep their own bounds while the wind speed has none
    assert (plan["U@A"].kind, plan["U@A"].max) == (KIND_COLUMN, DEFAULT_THRESHOLDS["U"][1])
    fpt._UNBOUNDED_WARNED.discard("MYSTERY@A")
    fpt._UNBOUNDED_WARNED.discard("WS")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _run({f"{KEY}.max.WS": "30"})
    text = caplog.text
    assert "no bounds for 'MYSTERY'" in text
    assert "no bounds for 'WS'" not in text


@pytest.mark.parametrize("extra", [
    {f"{KEY}.max.WS": "4.0"},
    {f"{KEY}.min.WS": "0.5"},
    {f"{KEY}.max.MYSTERY": "1.1", f"{KEY}.min.W@A": "-0.1"},
])
def test_the_plan_is_what_the_screen_records(extra):
    plan = _plan(extra)
    _, _, res = _run(extra)
    recorded = {k[len(fpt.BOUND_PREFIX):]: _mag(v) for k, v in res.raw.items()
                if str(k).startswith(fpt.BOUND_PREFIX)}
    applied = {}
    for p in plan.values():
        if p.screened and p.kind != KIND_BY_JOINT:
            applied[f"min.{p.column}"], applied[f"max.{p.column}"] = p.min, p.max
    assert applied == recorded

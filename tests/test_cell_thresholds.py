"""The default physical thresholds bound an analyser's cell temperature and
pressure (task 093).

The cell columns are housekeeping the variables taxonomy does not type, so
the frame holds them in the unit the logger wrote; the bounds are SI and are
converted to that unit before the comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.steps.raw.filter_physical_thresholds import (
    DEFAULT_THRESHOLDS,
    _filter_physical_thresholds_default,
)

N = 600
CELLS = ("T_CELL", "T_CELL_IN", "T_CELL_OUT", "PRESS_CELL")


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame({
        "T_CELL@B": rng.normal(24.0, 0.05, N),        # degC
        "T_CELL_IN@B": rng.normal(23.5, 0.05, N),     # degC
        "T_CELL_OUT@B": rng.normal(24.5, 0.05, N),    # degC
        "PRESS_CELL@B": rng.normal(97.0, 0.02, N),    # kPa
    })


def _md() -> dict:
    return {"vid.T_CELL@B": {"source_units": "degC"},
            "vid.T_CELL_IN@B": {"source_units": "degC"},
            "vid.T_CELL_OUT@B": {"source_units": "degC"},
            "vid.PRESS_CELL@B": {"source_units": "kPa"}}


def _run(d, md=None, cfg=None):
    cfg = normalize_cfg(cfg or {}, "x.ini")
    res = SonicResults(anemometer_id="A")
    _, _, d, res = _filter_physical_thresholds_default(cfg, _md() if md is None else md, d, res)
    return d, res


def test_every_cell_column_has_si_defaults():
    for base in CELLS:
        lo, hi = DEFAULT_THRESHOLDS[base]
        assert 0 < lo < hi
    # K for the temperatures, Pa for the pressure: wider than any working cell
    for base in ("T_CELL", "T_CELL_IN", "T_CELL_OUT"):
        lo, hi = DEFAULT_THRESHOLDS[base]
        assert lo < 233.15 and hi > 333.15          # -40 degC .. 60 degC inside
    lo, hi = DEFAULT_THRESHOLDS["PRESS_CELL"]
    assert lo < 1.0e3 and hi > 110e3                # a laser cell's 1 kPa .. ambient inside


def test_inside_the_bounds_is_kept():
    d0 = _frame()
    d, res = _run(d0.copy())
    for col in d0.columns:
        np.testing.assert_array_equal(d[col].to_numpy(), d0[col].to_numpy())
        assert res.raw[f"nrex.abslim.{col}"] == 0


@pytest.mark.parametrize("col, bad", [
    ("T_CELL@B", 120.0),         # degC: above any cell
    ("T_CELL@B", -150.0),        # degC: below any air
    ("T_CELL_IN@B", 200.0),
    ("T_CELL_OUT@B", -100.0),
    ("PRESS_CELL@B", 0.0),       # kPa: a dead transducer
    ("PRESS_CELL@B", 500.0),     # kPa
])
def test_outside_the_bounds_is_screened_and_counted(col, bad):
    d = _frame()
    d.loc[[10, 20, 30], col] = bad
    d, res = _run(d)
    assert np.isnan(d.loc[[10, 20, 30], col]).all()
    assert np.isfinite(d[col]).sum() == N - 3
    assert res.raw[f"nrex.abslim.{col}"] == 3
    assert res.raw["physical_threshold_filtered_total"] == 3


def test_the_frame_unit_wins_over_the_declared_one():
    """Where ingest recorded the column's unit, that is the unit it is in."""
    d = _frame()
    d["PRESS_CELL@B"] = d["PRESS_CELL@B"] * 1e3       # now Pa
    d.attrs["_units_current"] = {"PRESS_CELL@B": "Pa"}
    d.loc[5, "PRESS_CELL@B"] = 0.0
    d, res = _run(d)
    assert res.raw["nrex.abslim.PRESS_CELL@B"] == 1
    assert np.isfinite(d["PRESS_CELL@B"]).sum() == N - 1


def test_a_cell_column_with_no_unit_is_left_alone(caplog):
    """No unit: bounds in K against a column in degC would screen it all."""
    d0 = _frame()
    with caplog.at_level("WARNING", logger="fluxit"):
        d, res = _run(d0.copy(), md={})
    for col in d0.columns:
        np.testing.assert_array_equal(d[col].to_numpy(), d0[col].to_numpy())
        assert f"nrex.abslim.{col}" not in res.raw
    assert "NOT screened" in caplog.text


@pytest.mark.parametrize("key", ["T_CELL", "T_CELL@B"])
def test_a_project_override_wins(key):
    """Overrides are SI, as the defaults are; by column or by base name."""
    d = _frame()
    d.loc[7, "T_CELL@B"] = 40.0                       # degC: inside the default
    cfg = {f"raw.filter_physical_thresholds.max.{key}": 308.15}   # 35 degC
    d, res = _run(d, cfg=cfg)
    assert np.isnan(d.loc[7, "T_CELL@B"])
    assert res.raw["nrex.abslim.T_CELL@B"] == 1
    # the override is for T_CELL only; T_CELL_IN keeps the default
    assert res.raw["nrex.abslim.T_CELL_IN@B"] == 0


def test_a_project_override_can_widen():
    d = _frame()
    d.loc[7, "PRESS_CELL@B"] = 0.05                   # kPa: below the default
    cfg = {"raw.filter_physical_thresholds.min.PRESS_CELL": 10.0}  # Pa
    d, res = _run(d, cfg=cfg)
    assert d.loc[7, "PRESS_CELL@B"] == 0.05
    assert res.raw["nrex.abslim.PRESS_CELL@B"] == 0

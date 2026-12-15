"""The physical screen records the bounds it applied, per column, in the
column's unit, and they stay out of the output row (fluxit-141).

The step plots of the slot trace draw them; before, the step recorded only
its counts (``nrex.abslim.<col>``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.run import _map_output_labels
from fluxit.steps.raw.filter_physical_thresholds import (
    DEFAULT_THRESHOLDS,
    _gas_thresholds,
    filter_physical_thresholds_driver,
)

N = 400


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    d = pd.DataFrame({
        "U@A": rng.normal(2.0, 0.5, N),
        "V@A": rng.normal(0.5, 0.5, N),
        "W@A": rng.normal(0.0, 0.2, N),
        "T_SONIC@A": rng.normal(290.0, 0.3, N),
        "CO2_MIXING_RATIO@B": rng.normal(420e-6, 1e-6, N),
        "T_CELL@B": rng.normal(24.0, 0.05, N),        # degC, as the logger wrote it
    })
    d.attrs["_units_current"] = {"U@A": "m/s", "V@A": "m/s", "W@A": "m/s",
                                 "T_SONIC@A": "K", "CO2_MIXING_RATIO@B": "mol/mol"}
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}
    return d


_MD = {"vid.T_CELL@B": {"source_units": "degC"}}


def _run(cfg=None, part="all", d=None):
    cfg = normalize_cfg({"raw.filter_physical_thresholds": "default", **(cfg or {})}, "x.ini")
    res = SonicResults(anemometer_id="A")
    _, _, d, res = filter_physical_thresholds_driver(cfg, _MD, _frame() if d is None else d,
                                                     res, part=part)
    return d, res


def _bound(res, which, col):
    q = res.raw[f"abslim.{which}.{col}"]
    return float(q.magnitude), q.units


def test_every_screened_column_has_its_bounds_in_its_unit():
    _, res = _run()
    for col in ("U@A", "V@A", "W@A", "T_SONIC@A"):
        base = col.split("@")[0]
        lo, hi = DEFAULT_THRESHOLDS[base]
        (got_lo, u_lo), (got_hi, u_hi) = _bound(res, "min", col), _bound(res, "max", col)
        assert (got_lo, got_hi) == (lo, hi)
        assert str(u_lo) == str(u_hi) == ("kelvin" if base == "T_SONIC" else "meter / second")
    lo, hi = _gas_thresholds("CO2_MIXING_RATIO")
    assert _bound(res, "min", "CO2_MIXING_RATIO@B")[0] == lo
    assert _bound(res, "max", "CO2_MIXING_RATIO@B")[0] == hi
    # Pint reduces mol/mol to a dimensionless ratio
    assert str(_bound(res, "min", "CO2_MIXING_RATIO@B")[1]) in ("dimensionless", "mole / mole")
    # every column with a count has its two bounds, and no other has any
    counted = {k[len("nrex.abslim."):] for k in res.raw if k.startswith("nrex.abslim.")}
    bounded = {k.split(".", 2)[2] for k in res.raw if k.startswith("abslim.min.")}
    assert counted == bounded == {"U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MIXING_RATIO@B",
                                  "T_CELL@B"}


def test_a_cell_column_bound_is_in_the_unit_it_was_compared_in():
    _, res = _run()
    lo, u = _bound(res, "min", "T_CELL@B")
    hi, _ = _bound(res, "max", "T_CELL@B")
    assert lo == pytest.approx(DEFAULT_THRESHOLDS["T_CELL"][0] - 273.15)
    assert hi == pytest.approx(DEFAULT_THRESHOLDS["T_CELL"][1] - 273.15)
    assert str(u) == "degree_Celsius"


def test_the_two_passes_record_their_own_columns():
    _, cell = _run(part="cell")
    assert {k for k in cell.raw if k.startswith("abslim.")} == {"abslim.min.T_CELL@B",
                                                                "abslim.max.T_CELL@B"}
    _, rest = _run(part="rest")
    assert "abslim.min.T_CELL@B" not in rest.raw and "abslim.min.W@A" in rest.raw


def test_an_override_is_the_bound_recorded():
    d = _frame()
    d.loc[[3, 4], "W@A"] = 1.5
    d, res = _run({"raw.filter_physical_thresholds.min.W": "-1.0",
                   "raw.filter_physical_thresholds.max.W": "1.0"}, d=d)
    assert (_bound(res, "min", "W@A")[0], _bound(res, "max", "W@A")[0]) == (-1.0, 1.0)
    assert float(res.raw["nrex.abslim.W@A"].magnitude) == 2


def test_the_wind_speed_check_records_its_bounds_not_the_components():
    d = _frame()
    d.loc[[10, 11], "U@A"] = 9.0
    d, res = _run({"raw.filter_physical_thresholds.min.WS": "0",
                   "raw.filter_physical_thresholds.max.WS": "8"}, d=d)
    lo, u = _bound(res, "min", "WS")
    assert (lo, _bound(res, "max", "WS")[0]) == (0.0, 8.0)
    assert str(u) == "meter / second"
    # U and V were screened by the speed only, so they carry no bounds of their own
    assert not any(k.startswith(("abslim.min.U@", "abslim.min.V@")) for k in res.raw)
    assert float(res.raw["nrex.abslim.U@A"].magnitude) == 2
    assert np.isnan(d.loc[[10, 11], "U@A"]).all()


def test_the_bounds_change_no_screened_value():
    """Recording the bounds is all the change: the frame and counts are as before."""
    d = _frame()
    d.loc[[1, 2], "T_SONIC@A"] = 500.0
    out, res = _run(d=d.copy())
    assert np.isnan(out.loc[[1, 2], "T_SONIC@A"]).all()
    assert float(res.raw["nrex.abslim.T_SONIC@A"].magnitude) == 2
    keep = ~d.index.isin([1, 2])
    np.testing.assert_array_equal(out.loc[keep, "T_SONIC@A"], d.loc[keep, "T_SONIC@A"])


def test_the_bounds_are_not_output_columns():
    row = _map_output_labels({"abslim.min.T_SONIC": 200.0, "abslim.max.WS": 30.0,
                              "nrex.abslim.T_SONIC": 3})
    assert row == {"T_SONIC_ABSLIM_NREX": 3}

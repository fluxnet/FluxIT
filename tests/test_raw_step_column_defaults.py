"""Default column selection of the raw-phase mutating steps.

Despiking, gap interpolation and detrending must default to SCIENCE
columns only (sonic wind/temperature + species-form gas): auxiliary
variables (declared in the profile but bound to no instrument science)
and diagnostic columns are carried, summarized and stored — never
transformed implicitly. Anything wider requires the explicit
``.columns`` config key.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fluxit.columns import is_science_column, select_science_columns
from fluxit.config import normalize_cfg
from fluxit.steps.raw.detrend_raw_data import _select_columns


def _frame():
    n = 100
    rng = np.random.default_rng(3)
    return pd.DataFrame({
        "U@A": rng.normal(1, 0.2, n),
        "W@A": rng.normal(0, 0.1, n),
        "T_SONIC@A": rng.normal(290, 0.5, n),
        "CO2_MIXING_RATIO@B": rng.normal(400, 1, n),
        "SA_DIAG@A": np.ones(n),
        "GA_DIAG@B": np.full(n, 8190.0),
        "T_CELL@B": rng.normal(285, 0.1, n),
        "FRATTINI_K": rng.normal(5, 1, n),   # declared, unbound auxiliary
    })


def test_is_science_column():
    assert is_science_column("U@A")
    assert is_science_column("T_SONIC@A")
    assert is_science_column("CO2_MIXING_RATIO@B")
    assert is_science_column("H2O_MOLAR_DENSITY@B")
    assert not is_science_column("SA_DIAG@A")
    assert not is_science_column("GA_DIAG@B")
    assert not is_science_column("T_CELL@B")
    assert not is_science_column("FRATTINI_K")


def test_select_science_columns_order_and_content():
    cols = select_science_columns(_frame())
    assert cols == ["U@A", "W@A", "T_SONIC@A", "CO2_MIXING_RATIO@B"]


def test_detrend_default_targets_science_only():
    assert _select_columns(normalize_cfg({}, "x.ini"), _frame()) == [
        "U@A", "W@A", "T_SONIC@A", "CO2_MIXING_RATIO@B"]


def test_detrend_explicit_columns_still_widen():
    cfg = normalize_cfg({"raw.detrend_raw_data.columns": "T_CELL@B, FRATTINI_K"}, "x.ini")
    assert _select_columns(cfg, _frame()) == ["T_CELL@B", "FRATTINI_K"]

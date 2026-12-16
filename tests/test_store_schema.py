"""Tests for the daily-parquet dtype pinning in fluxit.store.

A raw measurement column is inferred int64 when all values are whole numbers,
but float64 the moment the -9999 missing sentinel becomes NaN. Two slots of the
same variable then disagree on dtype and the single-schema ParquetWriter
rejects the second — the schema conflict that forced the Apr-Sep FR-Fon window.
``write_daily_parquet`` pins numeric columns to float64 to remove the ambiguity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fluxit.store import Store, _stabilize_numeric_dtypes


def test_stabilize_casts_int_columns_to_float():
    df = pd.DataFrame({
        "CO2": np.array([400.1, 400.2], dtype="float64"),
        "GA_DIAG": np.array([8190, 8191], dtype="int64"),
        "TIMESTAMP": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "NAME": ["a", "b"],
    })
    out = _stabilize_numeric_dtypes(df)
    assert out["GA_DIAG"].dtype == np.float64      # int -> float64
    assert out["CO2"].dtype == np.float64          # already float, unchanged
    assert out["GA_DIAG"].tolist() == [8190.0, 8191.0]
    # Non-numeric columns are untouched.
    assert str(out["TIMESTAMP"].dtype).startswith("datetime64")
    assert out["NAME"].tolist() == ["a", "b"]


def test_stabilize_is_noop_without_int_columns():
    df = pd.DataFrame({"CO2": [1.0, 2.0], "W": [0.1, 0.2]})
    out = _stabilize_numeric_dtypes(df)
    assert out is df  # no copy when nothing to cast


def test_write_daily_parquet_survives_int_float_dtype_flip(tmp_path):
    """One slot's GA_DIAG is all-int (int64), the next is all -9999→NaN
    (float64). Before the fix the writer rejected the second frame; now both
    slots write and read back, with GA_DIAG stored as float64 throughout."""
    store = Store(tmp_path)
    store.data_dir.mkdir(parents=True, exist_ok=True)

    slot_int = pd.DataFrame({
        "CO2": [400.1, 400.2],
        "GA_DIAG": np.array([8190, 8191], dtype="int64"),
    })
    slot_nan = pd.DataFrame({
        "CO2": [401.0, 401.1],
        "GA_DIAG": np.array([np.nan, np.nan], dtype="float64"),
    })

    store.write_daily_parquet("2024-03-28", [slot_int, slot_nan])

    r0 = store.read_row_group("2024-03-28", 0)
    r1 = store.read_row_group("2024-03-28", 1)
    assert r0["GA_DIAG"].tolist() == [8190.0, 8191.0]
    assert r1["GA_DIAG"].isna().all()
    assert r0["GA_DIAG"].dtype == np.float64
    assert r1["GA_DIAG"].dtype == np.float64

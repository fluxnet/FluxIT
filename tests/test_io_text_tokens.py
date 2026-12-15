"""A datalogger's textual missing tokens (Campbell's NAN, INF) are sentinels whatever
io.missing_values says, and every raw column comes back numeric.

CEH's HT8500 table (2026-09 campaign) had a whole transmittance column of "NAN" with
``missing_values = -9999.0`` configured; the column stayed text and the daily parquet
write failed ("Expected bytes, got a 'float' object").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fluxit.io import load_raw_file_with_profile


def _profile(n: int, vids: list[str], ignore_positions: set[int] | None = None) -> dict:
    return {"separator": ",", "header_rows": 1, "decimal": ".", "encoding": "utf-8",
            "expected_cols": n, "vids": vids, "ignore_positions": ignore_positions or set()}


def test_campbell_nan_and_inf_are_missing_even_with_a_configured_sentinel(tmp_path):
    raw = tmp_path / "raw.dat"
    raw.write_text("h1,h2,h3\n1.0,NAN,0.5\n2.0,NAN,INF\n-9999.0,NAN,-INF\n", encoding="utf-8")
    cfg = {"io.missing_values": "-9999.0"}
    _md, df, _cols = load_raw_file_with_profile(raw, cfg, {"vids": {}}, _profile(3, ["U", "GA_DIAG", "W"]))
    assert df["GA_DIAG"].isna().all()
    assert df["GA_DIAG"].dtype != object
    assert np.isnan(df["U"].iloc[2])
    assert df["W"].isna().tolist() == [False, True, True]


def test_a_stray_text_token_is_coerced_and_reported(tmp_path, caplog):
    raw = tmp_path / "raw.dat"
    raw.write_text("h1,h2\n1.0,3.5\n2.0,oops\n3.0,4.5\n", encoding="utf-8")
    _md, df, _cols = load_raw_file_with_profile(raw, {}, {"vids": {}}, _profile(2, ["U", "W"]))
    assert df["W"].dtype != object
    assert df["W"].isna().tolist() == [False, True, False]
    assert any("non-numeric" in rec.message and "'oops'" in rec.message for rec in caplog.records)


def test_an_ignored_text_column_is_silent(tmp_path, caplog):
    raw = tmp_path / "raw.dat"
    raw.write_text("ts,h2\n2026-01-01 00:00:00.1,3.5\n2026-01-01 00:00:00.2,4.5\n", encoding="utf-8")
    prof = _profile(2, ["W"], ignore_positions={0})
    _md, df, _cols = load_raw_file_with_profile(raw, {}, {"vids": {}}, prof)
    assert pd.api.types.is_numeric_dtype(df["W"])
    assert not any("non-numeric" in rec.message for rec in caplog.records)


def test_a_numeric_sentinel_matches_every_spelling(tmp_path):
    # the configuration says -9999.0; a SmartFlux .data member writes -9999
    raw = tmp_path / "raw.dat"
    raw.write_text("h1,h2\n1.0,-9999\n-9999.0,4.5\n-9999.00,5.5\n", encoding="utf-8")
    _md, df, _cols = load_raw_file_with_profile(raw, {"io.missing_values": "-9999.0"}, {"vids": {}}, _profile(2, ["U", "W"]))
    assert df["W"].isna().tolist() == [True, False, False]
    assert df["U"].isna().tolist() == [False, True, True]

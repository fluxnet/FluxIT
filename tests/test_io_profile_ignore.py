"""Profile `ignore` columns and load-time form preference in raw ingestion.

The profile grammar's reserved token for irrelevant raw-file columns is
``ignore`` (case-insensitive). `load_raw_file_with_profile` drops those
columns positionally BEFORE assigning VID names, so any number of them may
appear (no duplicate-name hazard) and they never reach the pipeline, the
store or the outputs. The same block also skips a MOLE_FRACTION column at
load when the same instrument provides the MIXING_RATIO — MR is the
preferred form for flux computation.

These tests pin behaviour that existed without coverage.
"""
from __future__ import annotations

import pandas as pd
import pytest

from fluxit.io import load_raw_file_with_profile
from fluxit.metadata import parse_profile

BASE_META = {
    "vids": {},
    "instruments": {
        "instrument.A": {"type": "anemometer"},
        "instrument.B": {"type": "gas_analyzer"},
    },
}


def _write_raw(tmp_path, header, rows):
    p = tmp_path / "SITE_EC_202301010000.csv"
    p.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")
    return p


def test_multiple_ignore_columns_dropped_positionally(tmp_path):
    """Five relevant + two irrelevant columns, interspersed, mixed-case
    tokens: ignored columns vanish before naming — no duplicates, correct
    values survive by position."""
    p = _write_raw(
        tmp_path,
        "u,v,w,ts,junk1,co2,junk2",
        ["1.0,2.0,3.0,280.0,999,400.0,888",
         "1.1,2.1,3.1,280.1,999,400.1,888"],
    )
    prof = parse_profile({
        "separator": "comma",
        "header_rows": "1",
        "columns": ("U@A, V@A, W@A, T_SONIC@A, ignore, "
                    "CO2_MIXING_RATIO@B, IGNORE"),
        "expected_cols": "7",
    })
    _md, df, orig_cols = load_raw_file_with_profile(p, {}, BASE_META, prof)
    assert list(df.columns) == ["U@A", "V@A", "W@A", "T_SONIC@A",
                                "CO2_MIXING_RATIO@B"]
    assert len(set(df.columns)) == len(df.columns)  # no duplicate labels
    # the right columns survived (999/888 junk values are gone)
    assert df["CO2_MIXING_RATIO@B"].iloc[0] == 400.0
    assert not df.isin([999, 888]).any().any()
    assert orig_cols == list(df.columns)


def test_ignored_columns_never_reach_the_store_format(tmp_path):
    """A frame loaded through the profile writes cleanly to Parquet (the
    store format) — the historical hazard was duplicate 'ignore' names."""
    p = _write_raw(tmp_path, "a,b,c,d",
                   ["1,9,9,2", "1,9,9,2"])
    prof = parse_profile({
        "separator": "comma",
        "header_rows": "1",
        "columns": "U@A, ignore, ignore, W@A",
        "expected_cols": "4",
    })
    _md, df, _oc = load_raw_file_with_profile(p, {}, BASE_META, prof)
    out = tmp_path / "day.parquet"
    df.to_parquet(out)  # must not raise
    assert list(pd.read_parquet(out).columns) == ["U@A", "W@A"]


def test_mf_skipped_at_load_when_mr_present_same_instrument(tmp_path):
    """MR is the preferred concentration form: when one instrument
    provides both, the MOLE_FRACTION column is skipped at load."""
    p = _write_raw(
        tmp_path,
        "u,v,w,ts,co2mr,co2mf",
        ["1,2,3,280,400.0,398.0"],
    )
    prof = parse_profile({
        "separator": "comma",
        "header_rows": "1",
        "columns": ("U@A, V@A, W@A, T_SONIC@A, "
                    "CO2_MIXING_RATIO@B, CO2_MOLE_FRACTION@B"),
        "expected_cols": "6",
    })
    _md, df, _oc = load_raw_file_with_profile(p, {}, BASE_META, prof)
    assert "CO2_MIXING_RATIO@B" in df.columns
    assert "CO2_MOLE_FRACTION@B" not in df.columns
    assert df["CO2_MIXING_RATIO@B"].iloc[0] == 400.0


def test_parse_profile_owns_the_ignore_token():
    """The profile parser strips `ignore` tokens from ``vids`` (consumers
    see real variables only) and reports their positions separately;
    ``expected_cols`` still counts every physical column."""
    from fluxit.metadata import parse_profile as pp
    prof = pp({
        "separator": "comma",
        "header_rows": "1",
        "columns": "U@A, ignore, V@A, IGNORE, Ignore, W@A",
    })
    assert prof["vids"] == ["U@A", "V@A", "W@A"]
    assert prof["ignore_positions"] == [1, 3, 4]
    assert prof["expected_cols"] == 6
    assert prof["columns_raw"][1] == "ignore"

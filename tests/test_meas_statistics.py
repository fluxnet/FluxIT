"""Tests for the as-measured EP-aligned `_MEAS_*` statistics driver."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fluxit.aggregates import SonicResults
from fluxit.steps.raw.meas_statistics import meas_statistics_driver


def _make_md() -> dict:
    return {
        "instrument.A": {"id": "CSAT3", "type": "anemometer"},
        "instrument.B": {"id": "LI7200", "type": "gas_analyzer",
                         "path_type": "closed"},
        "instrument.C": {"id": "LI7700", "type": "gas_analyzer",
                         "path_type": "open"},
    }


def _make_df(n: int = 200,
             *,
             second_analyser: bool = False,
             form: str = "MIXING_RATIO") -> pd.DataFrame:
    rng = np.random.default_rng(42)
    suffix = form
    data = {
        "U@A": rng.normal(3.0, 0.5, n),
        "V@A": rng.normal(0.0, 0.3, n),
        "W@A": rng.normal(0.0, 0.1, n),
        "T_SONIC@A": rng.normal(293.0, 0.5, n),
        f"CO2_{suffix}@B": rng.normal(400e-6, 2e-6, n),
        f"H2O_{suffix}@B": rng.normal(10e-3, 0.5e-3, n),
    }
    if second_analyser:
        data[f"CH4_{suffix}@C"] = rng.normal(2e-6, 0.05e-6, n)
    df = pd.DataFrame(data)
    df.attrs["vid_inst_map"] = {col: col.split("@", 1)[1] for col in df.columns}
    df.attrs["vid_type_map"] = {
        "U@A": "anemometer",
        "V@A": "anemometer",
        "W@A": "anemometer",
        "T_SONIC@A": "anemometer",
        f"CO2_{suffix}@B": "gas_analyzer",
        f"H2O_{suffix}@B": "gas_analyzer",
    }
    if second_analyser:
        df.attrs["vid_type_map"][f"CH4_{suffix}@C"] = "gas_analyzer"
    return df


def _empty_res() -> SonicResults:
    return SonicResults(anemometer_id="A")


def _f(res: SonicResults, key: str):
    val = res.raw.get(key)
    if val is None:
        return None
    mag = getattr(val, "magnitude", val)
    try:
        return float(mag)
    except (TypeError, ValueError):
        return mag


def test_emits_per_species_univariate_stats():
    df = _make_df()
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.meas_statistics": "default"}
    cfg, md, df_out, res = meas_statistics_driver(cfg, md, df, res)

    # CO2 species block (matches EP — no bare ``_MEAS`` mean).
    expected_keys = {"CO2_MEAS_MEDIAN", "CO2_MEAS_P25", "CO2_MEAS_P75",
                     "CO2_MEAS_SIGMA", "CO2_MEAS_SKW", "CO2_MEAS_KUR",
                     "CO2_MEAS_TYPE"}
    assert expected_keys.issubset(set(res.raw.keys()))
    # H2O species block.
    for sfx in ("MEDIAN", "P25", "P75", "SIGMA", "SKW", "KUR", "TYPE"):
        assert f"H2O_MEAS_{sfx}" in res.raw

    # Bare ``<SPECIES>_MEAS`` must NOT be emitted (EP doesn't have it).
    assert "CO2_MEAS" not in res.raw
    assert "H2O_MEAS" not in res.raw

    # Type code reflects the as-measured form (EP integer encoding:
    # 0=mixing_ratio, 1=mole_fraction, 2=molar_density).
    assert res.raw["CO2_MEAS_TYPE"] == 0
    assert res.raw["H2O_MEAS_TYPE"] == 0


def test_stats_match_numpy():
    df = _make_df(n=500)
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.meas_statistics": "default"}
    cfg, md, _df_out, res = meas_statistics_driver(cfg, md, df, res)

    arr = df["CO2_MIXING_RATIO@B"].to_numpy(dtype=float)
    np.testing.assert_allclose(_f(res, "CO2_MEAS_MEDIAN"),
                               float(np.median(arr)), rtol=1e-12)
    np.testing.assert_allclose(_f(res, "CO2_MEAS_SIGMA"),
                               float(np.std(arr, ddof=1)), rtol=1e-12)
    np.testing.assert_allclose(_f(res, "CO2_MEAS_P25"),
                               float(np.percentile(arr, 25)), rtol=1e-12)
    np.testing.assert_allclose(_f(res, "CO2_MEAS_P75"),
                               float(np.percentile(arr, 75)), rtol=1e-12)


def test_meas_does_not_emit_cross_gas_cov():
    """The lag-0 cross-gas cov column ``<sp_a>_MEAS_<sp_b>_MEAS_COV`` is
    owned by the post-pipeline cov matrix (statistics_driver), not by
    meas_statistics — avoids collision and aligns with EP's flux-relevant
    semantics for that name."""
    df = _make_df()
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.meas_statistics": "default"}
    cfg, md, _df_out, res = meas_statistics_driver(cfg, md, df, res)
    assert "CO2_MEAS_H2O_MEAS_COV" not in res.raw


def test_multi_analyser_univariate_only():
    """CH4 on analyser C, CO2/H2O on B: each gas gets its own univariate
    stats; no cov columns from this driver."""
    df = _make_df(second_analyser=True)
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.meas_statistics": "default"}
    cfg, md, _df_out, res = meas_statistics_driver(cfg, md, df, res)

    for sp in ("CO2", "H2O", "CH4"):
        assert f"{sp}_MEAS_MEDIAN" in res.raw
        # Integer code 0 == mixing_ratio (EP convention).
        assert _f(res, f"{sp}_MEAS_TYPE") == 0
    assert not any(k.endswith("_COV") for k in res.raw)


def test_type_code_reflects_form():
    """``_TYPE`` is the EP integer code for the as-measured form."""
    df = _make_df(form="MOLE_FRACTION")
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.meas_statistics": "default"}
    cfg, md, _df_out, res = meas_statistics_driver(cfg, md, df, res)

    # 1 == mole_fraction (EP integer encoding).
    assert res.raw["CO2_MEAS_TYPE"] == 1
    assert res.raw["H2O_MEAS_TYPE"] == 1


def test_skip_method_is_noop():
    df = _make_df()
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.meas_statistics": "skip"}
    cfg, md, _df_out, res = meas_statistics_driver(cfg, md, df, res)
    assert "CO2_MEAS_MEDIAN" not in res.raw


# --- records the analyser flagged (fluxit-080) -------------------------------

_DIAG_C = "LI7700_DIAG@C"


def _flagged_ch4(n: int = 200, n_bad: int = 50, marker: float = -2147483648.0):
    """CH4 on analyser C, its first ``n_bad`` records frozen at 8 and flagged.

    The flagged records carry the logger's long-integer missing marker in
    the LI-7700 status word, which ``bitmask 61216 0`` now rejects.
    """
    df = _make_df(n, second_analyser=True)
    ch4 = df["CH4_MIXING_RATIO@C"].to_numpy(copy=True)
    ch4[:n_bad] = 8.0
    df["CH4_MIXING_RATIO@C"] = ch4
    diag = np.zeros(n)
    diag[:n_bad] = marker
    df[_DIAG_C] = diag
    df.attrs["vid_inst_map"][_DIAG_C] = "C"
    md = _make_md()
    md[f"vid.{_DIAG_C}"] = {"diag_rule": "bitmask 61216 0"}
    return df, md


def test_flagged_records_are_left_out():
    df, md = _flagged_ch4()
    cfg = {"raw.meas_statistics": "default"}  # filter_diagnostic_flags unset = basic
    _, _, df_out, res = meas_statistics_driver(cfg, md, df.copy(), _empty_res())
    good = df["CH4_MIXING_RATIO@C"].to_numpy()[50:]
    assert _f(res, "CH4_MEAS_MEDIAN") == np.median(good)
    assert abs(_f(res, "CH4_MEAS_SIGMA") - np.std(good, ddof=1)) < 1e-15
    # Nothing is NaN'd in the frame here; the screening is the filter's.
    assert df_out["CH4_MIXING_RATIO@C"].iloc[0] == 8.0
    # Analyser B has no diagnostic rule: all its records count.
    assert _f(res, "CO2_MEAS_MEDIAN") == np.median(df["CO2_MIXING_RATIO@B"])


def test_none_setting_takes_every_record():
    df, md = _flagged_ch4()
    for mode in ("none", "custom"):
        cfg = {"raw.meas_statistics": "default", "raw.filter_diagnostic_flags": mode}
        _, _, _, res = meas_statistics_driver(cfg, md, df.copy(), _empty_res())
        assert _f(res, "CH4_MEAS_MEDIAN") == np.median(df["CH4_MIXING_RATIO@C"]), mode


def test_every_record_flagged_is_as_no_gas_data():
    df, md = _flagged_ch4(n_bad=200, marker=-2147484000.0)
    cfg = {"raw.meas_statistics": "default"}
    _, _, _, res = meas_statistics_driver(cfg, md, df.copy(), _empty_res())

    nodata = _make_df(200, second_analyser=True)
    nodata["CH4_MIXING_RATIO@C"] = np.nan
    _, _, _, res_nodata = meas_statistics_driver(cfg, _make_md(), nodata, _empty_res())

    ch4 = {k for k in res.raw if k.startswith("CH4_MEAS_")}
    assert ch4 == {k for k in res_nodata.raw if k.startswith("CH4_MEAS_")} == set()
    assert "CO2_MEAS_MEDIAN" in res.raw


def test_filter_and_meas_share_one_mask():
    """filter_diagnostic_flags NaNs exactly the records meas_statistics skips."""
    from fluxit.steps.raw.filter_diagnostic_flags import (
        filter_diagnostic_flags_driver,
        instrument_diag_masks,
    )
    df, md = _flagged_ch4()
    masks, diag_cols = instrument_diag_masks(md, df)
    assert set(masks) == {"C"} and diag_cols == {_DIAG_C}
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    _, _, df_out, _ = filter_diagnostic_flags_driver(cfg, md, df.copy(), _empty_res())
    np.testing.assert_array_equal(
        df_out["CH4_MIXING_RATIO@C"].isna().to_numpy(), masks["C"])


def test_empty_dataframe_short_circuits():
    df = pd.DataFrame()
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.meas_statistics": "default"}
    cfg, md, df_out, res = meas_statistics_driver(cfg, md, df, res)
    assert df_out.empty
    assert res.raw == {}

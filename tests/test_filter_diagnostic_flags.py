"""Tests for per-instrument diagnostic-flag screening.

See ``docs/design/diagnostic-filtering.md`` for the design.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.metadata import DiagRule, parse_diag_rule
from fluxit.steps.raw.filter_diagnostic_flags import filter_diagnostic_flags_driver


# ---------------------------------------------------------------------------
# Rule parser / evaluator unit tests
# ---------------------------------------------------------------------------

def _mask(rule: DiagRule, values):
    return rule.evaluate(np.asarray(values, dtype=float))


def test_rule_nonzero():
    rule = parse_diag_rule("nonzero")
    out = _mask(rule, [0.0, 1.0, -1.0, np.nan])
    assert list(out) == [False, True, True, True]


def test_rule_below():
    rule = parse_diag_rule("below 5")
    out = _mask(rule, [0.0, 4.999, 5.0, 10.0, np.nan])
    assert list(out) == [True, True, False, False, True]


def test_rule_above():
    rule = parse_diag_rule("above 5")
    out = _mask(rule, [0.0, 5.0, 5.001, 10.0, np.nan])
    assert list(out) == [False, False, True, True, True]


def test_rule_outside():
    rule = parse_diag_rule("outside -1 1")
    out = _mask(rule, [-2.0, -1.0, 0.0, 1.0, 1.5, np.nan])
    assert list(out) == [True, False, False, False, True, True]


def test_rule_default_none_is_nonzero():
    assert parse_diag_rule(None) == DiagRule("nonzero")
    assert parse_diag_rule("") == DiagRule("nonzero")


def test_rule_bitmask_li7200():
    """LI-7200 bit field: 8190/8191 are healthy; a cleared bit is bad."""
    rule = parse_diag_rule("bitmask 4576 4576")
    assert rule.kind == "bitmask"
    out = _mask(rule, [8190, 8191, 8159, 4095, np.nan])
    #                   OK    OK    bit5  bit12 NaN
    assert list(out) == [False, False, True, True, True]


def test_rule_bitmask_hex_equals_decimal():
    assert parse_diag_rule("bitmask 0x11E0 0x11E0") == parse_diag_rule("bitmask 4576 4576")


def test_rule_bitmask_li7700_expected_zero():
    """LI-7700 is healthy when the flagged bits are all zero."""
    rule = parse_diag_rule("bitmask 61216 0")
    out = _mask(rule, [0, 32, 256, 1, np.nan])
    assert list(out) == [False, True, True, False, True]


def test_rule_bitmask_negative_status_is_bad():
    """A negative status word is a logger's missing marker, never a status.

    -2147483648 (0x80000000, the TOB1 long-integer marker) has its low 16
    bits clear, so ``bitmask 61216 0`` alone would accept it; -2147484000 is
    the same marker as TOA5 writes it.
    """
    rule = parse_diag_rule("bitmask 61216 0")
    out = _mask(rule, [-2147483648, -2147484000, -1, 0, 1, 16 + 128])
    #                   TOB1 NA     TOA5 NA      neg  OK OK OK (bits 0,4,7)
    assert list(out) == [True, True, True, False, False, False]


def test_rule_bitmask_li7200_unchanged_by_sign_test():
    rule = parse_diag_rule("bitmask 4576 4576")
    out = _mask(rule, [8190, 8191, -2147483648])
    assert list(out) == [False, False, True]


def test_threshold_rules_ignore_sign():
    """The sign test belongs to ``bitmask``; threshold kinds test the value."""
    assert list(_mask(parse_diag_rule("above 100"), [-5.0, 50.0, 150.0])) == [
        False, False, True]
    assert list(_mask(parse_diag_rule("outside -10 10"), [-5.0, -20.0])) == [
        False, True]


def test_rule_bitmask_rejects_bad():
    with pytest.raises(ValueError):
        parse_diag_rule("bitmask 4576")        # one arg
    with pytest.raises(ValueError):
        parse_diag_rule("bitmask 1 2 3")       # three args
    with pytest.raises(ValueError):
        parse_diag_rule("bitmask 32 96")       # expected has bits outside mask


def test_rule_parser_rejects_bad():
    with pytest.raises(ValueError):
        parse_diag_rule("below")            # missing arg
    with pytest.raises(ValueError):
        parse_diag_rule("below 1 2")        # too many args
    with pytest.raises(ValueError):
        parse_diag_rule("outside 1")        # too few args
    with pytest.raises(ValueError):
        parse_diag_rule("outside 5 1")      # LO > HI
    with pytest.raises(ValueError):
        parse_diag_rule("nonzero 1")        # nonzero takes no args
    with pytest.raises(ValueError):
        parse_diag_rule("garbage")          # unknown kind
    with pytest.raises(ValueError):
        parse_diag_rule("below abc")        # non-numeric


# ---------------------------------------------------------------------------
# Driver-level integration tests
# ---------------------------------------------------------------------------

def _make_df(n: int = 20, *, with_extra_diag: bool = False,
             with_sa_diag: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {
        "U@A": rng.normal(3.0, 0.5, n),
        "V@A": rng.normal(0.0, 0.3, n),
        "W@A": rng.normal(0.0, 0.1, n),
        "T_SONIC@A": rng.normal(293.0, 0.5, n),
        "CO2_MIXING_RATIO@B": rng.normal(400e-6, 2e-6, n),
        "H2O_MIXING_RATIO@B": rng.normal(10e-3, 0.5e-3, n),
        # Default GA_DIAG: zero everywhere = clean.
        "GA_DIAG@B": np.zeros(n),
    }
    if with_extra_diag:
        # Transmittance: 100 = perfect, 0 = blocked. ``below 50`` is bad.
        data["TRANSMITTANCE@B"] = np.full(n, 100.0)
    if with_sa_diag:
        data["SA_DIAG@A"] = np.zeros(n)
    df = pd.DataFrame(data)
    df.attrs["vid_inst_map"] = {col: col.split("@", 1)[1] for col in df.columns}
    return df


def _make_md() -> dict:
    # The legacy "*_DIAG ⇒ implicit nonzero" catch-all is retired: policy must
    # be declared, either per-VID (as here) or via the instrument model in
    # instruments.ini. These VIDs use an explicit ``nonzero`` so the driver
    # mechanics (scope, NREX, OR-combination) are tested against a known rule.
    return {
        "instrument.A": {"id": "CSAT3", "type": "anemometer"},
        "instrument.B": {"id": "LI7200", "type": "gas_analyzer", "path_type": "closed"},
        "vid.SA_DIAG@A": {"diag_rule": "nonzero"},
        "vid.GA_DIAG@B": {"diag_rule": "nonzero"},
    }


def _empty_res() -> SonicResults:
    return SonicResults(anemometer_id="A")


def _nrex(res: SonicResults, key: str) -> int:
    val = res.raw.get(key)
    if val is None:
        return 0
    # ``wrap_res_quantities`` may have converted the int into a pint Quantity.
    mag = getattr(val, "magnitude", val)
    return int(mag)


def test_backcompat_sa_diag_nonzero_clean_slot_is_noop():
    """Default rule on an all-zero SA_DIAG column must be a no-op."""
    df = _make_df(with_sa_diag=True)
    df_before = df.copy(deep=True)
    md = _make_md()
    res = _empty_res()

    cfg = {"raw.filter_diagnostic_flags": "basic"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)

    # Data unchanged on a clean slot.
    for col in df_before.columns:
        np.testing.assert_array_equal(df_out[col].to_numpy(), df_before[col].to_numpy())
    # Both instruments were screened and flagged nothing: their counts are 0,
    # written, not absent (fluxit-229: an absent count is a column no rule
    # screened, as csi-week's CSAT3).
    for key in ("nrex.diag.A", "nrex.diag.U@A", "nrex.diag.W@A", "nrex.diag.T_SONIC@A",
                "nrex.diag.B", "nrex.diag.CO2_MIXING_RATIO@B"):
        assert key in res.raw and _nrex(res, key) == 0, key
    # The diagnostic columns themselves are never counted.
    assert "nrex.diag.SA_DIAG@A" not in res.raw and "nrex.diag.GA_DIAG@B" not in res.raw


def test_per_instrument_scope():
    """Diag on B fires; A's columns must be untouched at the flagged rows."""
    df = _make_df()
    # Flag rows 3, 7, 11 on the GA via GA_DIAG.
    bad_rows = [3, 7, 11]
    df.loc[bad_rows, "GA_DIAG@B"] = 1.0

    a_before = df["U@A"].to_numpy().copy()
    co2_before = df["CO2_MIXING_RATIO@B"].to_numpy().copy()

    md = _make_md()
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)

    # A's data column untouched everywhere.
    np.testing.assert_array_equal(df_out["U@A"].to_numpy(), a_before)
    # B's CO2 NaN'd on bad rows, original elsewhere.
    co2_out = df_out["CO2_MIXING_RATIO@B"].to_numpy()
    assert np.all(np.isnan(co2_out[bad_rows]))
    keep_rows = [i for i in range(len(df_out)) if i not in bad_rows]
    np.testing.assert_array_equal(co2_out[keep_rows], co2_before[keep_rows])
    # GA_DIAG itself is auxiliary and must not be NaN'd.
    assert not np.any(np.isnan(df_out["GA_DIAG@B"].to_numpy()))


def test_multi_diag_one_instrument_or_semantics():
    """Two diag VIDs on B with different rules: bad-mask is the OR of both."""
    df = _make_df(with_extra_diag=True)
    md = _make_md()
    md["vid.TRANSMITTANCE@B"] = {"source_units": "percent", "diag_rule": "below 50"}
    md["vid.GA_DIAG@B"] = {"source_units": "dimensionless", "diag_rule": "nonzero"}

    df.loc[2, "GA_DIAG@B"] = 1.0           # row 2 bad via GA_DIAG
    df.loc[5, "TRANSMITTANCE@B"] = 30.0    # row 5 bad via TRANSMITTANCE
    df.loc[9, "GA_DIAG@B"] = 1.0
    df.loc[9, "TRANSMITTANCE@B"] = 20.0    # row 9 bad via both
    expected_bad = sorted({2, 5, 9})

    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)

    co2 = df_out["CO2_MIXING_RATIO@B"].to_numpy()
    # All three union rows are NaN'd; nothing else.
    assert sorted(np.flatnonzero(np.isnan(co2)).tolist()) == expected_bad
    # Both diag columns coexist as distinct DataFrame columns.
    assert "TRANSMITTANCE@B" in df_out.columns
    assert "GA_DIAG@B" in df_out.columns
    # NREX bookkeeping reflects the union count (3 records).
    assert _nrex(res, "nrex.diag.B") == 3
    assert _nrex(res, "nrex.diag.CO2_MIXING_RATIO@B") == 3
    assert _nrex(res, "nrex.diag.H2O_MIXING_RATIO@B") == 3


def test_nrex_columns_per_variable_and_per_instrument():
    df = _make_df()
    df.loc[[1, 4], "GA_DIAG@B"] = 1.0
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)

    # Per-variable: one entry per affected B-data column, all with the same count.
    assert _nrex(res, "nrex.diag.CO2_MIXING_RATIO@B") == 2
    assert _nrex(res, "nrex.diag.H2O_MIXING_RATIO@B") == 2
    # Per-instrument: one entry keyed by handle.
    assert _nrex(res, "nrex.diag.B") == 2
    # No spurious entries for A.
    assert "nrex.diag.A" not in res.raw
    # Diagnostic column itself never gets a per-variable NREX entry.
    assert "nrex.diag.GA_DIAG@B" not in res.raw


def test_no_diagnostic_columns_is_noop():
    """No legacy *_DIAG and no diag_rule in metadata → strict no-op."""
    n = 10
    df = pd.DataFrame({
        "U@A": np.ones(n),
        "CO2_MIXING_RATIO@B": np.full(n, 400e-6),
    })
    df.attrs["vid_inst_map"] = {c: c.split("@", 1)[1] for c in df.columns}
    df_before = df.copy(deep=True)
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)
    pd.testing.assert_frame_equal(df_out, df_before)
    assert all(not k.startswith("nrex.diag.") for k in res.raw)


def test_mode_none_skips_filtering():
    df = _make_df()
    df.loc[[3, 4], "GA_DIAG@B"] = 1.0
    df_before = df.copy(deep=True)
    md = _make_md()
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "none"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)
    pd.testing.assert_frame_equal(df_out, df_before)
    assert all(not k.startswith("nrex.diag.") for k in res.raw)


def test_default_mode_is_basic():
    """No ``raw.filter_diagnostic_flags`` set → default basic kicks in."""
    df = _make_df()
    df.loc[[3, 4], "GA_DIAG@B"] = 1.0
    md = _make_md()
    res = _empty_res()
    cfg = {}  # no override
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)
    co2 = df_out["CO2_MIXING_RATIO@B"].to_numpy()
    assert np.isnan(co2[3]) and np.isnan(co2[4])


def test_malformed_diag_rule_raises_under_fail_policy():
    df = _make_df(with_extra_diag=True)
    md = _make_md()
    md["vid.TRANSMITTANCE@B"] = {"diag_rule": "garbage rule"}
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic",
           "raw.filter_diagnostic_flags.failure_policy": "fail"}
    with pytest.raises(ValueError):
        filter_diagnostic_flags_driver(cfg, md, df, res)


def test_failure_policy_warn_swallows_errors():
    df = _make_df(with_extra_diag=True)
    md = _make_md()
    md["vid.TRANSMITTANCE@B"] = {"diag_rule": "garbage rule"}
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic",
           "raw.filter_diagnostic_flags.failure_policy": "warn"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)
    # Frame unchanged; no NREX recorded because the rule never evaluated.
    assert "CO2_MIXING_RATIO@B" in df_out.columns
    assert all(not k.startswith("nrex.diag.") for k in res.raw)


# ---------------------------------------------------------------------------
# Registry resolution + fail-safe (in_situ blocker regression tests)
# ---------------------------------------------------------------------------

def test_registry_resolves_li7200_bitmask_by_model():
    """No per-VID rule: the LI-7200 model supplies ``bitmask 4576 4576`` from
    instruments.ini. Healthy 8190/8191 are kept; a cleared bit is screened."""
    df = _make_df(n=6)
    df["GA_DIAG@B"] = [8190, 8191, 0, 8159, 4095, 8190]
    co2_before = df["CO2_MIXING_RATIO@B"].to_numpy().copy()
    md = {
        "instrument.A": {"id": "CSAT3", "type": "anemometer"},
        "instrument.B": {"model": "LI-7200", "type": "gas_analyzer"},
        # No vid.GA_DIAG@B block → policy comes from the registry.
    }
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)
    co2 = df_out["CO2_MIXING_RATIO@B"].to_numpy()
    # Rows 0,1,5 (8190/8191/8190) healthy → kept; rows 2,3,4 → NaN.
    assert not np.isnan(co2[0]) and not np.isnan(co2[1]) and not np.isnan(co2[5])
    assert np.isnan(co2[2]) and np.isnan(co2[3]) and np.isnan(co2[4])
    np.testing.assert_array_equal(
        co2[[0, 1, 5]], co2_before[[0, 1, 5]])
    assert _nrex(res, "nrex.diag.B") == 3


def test_all_healthy_li7200_diag_is_noop():
    """The exact BE-Bra case: GA_DIAG ∈ {8190, 8191} must retain every gas
    sample (no covariance columns silently lost downstream)."""
    df = _make_df(n=8)
    df["GA_DIAG@B"] = [8190, 8191] * 4
    co2_before = df["CO2_MIXING_RATIO@B"].to_numpy().copy()
    md = {
        "instrument.B": {"model": "LI-7200", "type": "gas_analyzer"},
    }
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)
    np.testing.assert_array_equal(df_out["CO2_MIXING_RATIO@B"].to_numpy(), co2_before)
    # Screened, nothing flagged: a 0, not an absent count (fluxit-229).
    assert "nrex.diag.B" in res.raw and _nrex(res, "nrex.diag.B") == 0
    assert "nrex.diag.CO2_MIXING_RATIO@B" in res.raw


def test_unknown_model_diag_not_filtered_and_warns(caplog):
    """An unrecognised/``custom`` analyser with no declared policy must be
    fail-safe: NOT filtered, and a prominent warning names the column."""
    df = _make_df(n=6)
    df.loc[[1, 2, 3], "GA_DIAG@B"] = 1.0
    co2_before = df["CO2_MIXING_RATIO@B"].to_numpy().copy()
    md = {
        "instrument.B": {"model": "custom", "type": "gas_analyzer"},
    }
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)
    # Nothing filtered (fail-safe): every gas sample retained.
    np.testing.assert_array_equal(df_out["CO2_MIXING_RATIO@B"].to_numpy(), co2_before)
    assert all(not k.startswith("nrex.diag.") for k in res.raw)
    assert any("no diagnostic policy" in m and "GA_DIAG@B" in m
               for m in caplog.messages)


def test_high_loss_fraction_warns(caplog):
    """Regression guard: screening away >90% of a species must warn loudly."""
    df = _make_df(n=100)
    diag = np.zeros(100)
    diag[:96] = 1.0                      # 96% flagged under an explicit nonzero
    df["GA_DIAG@B"] = diag
    md = _make_md()                      # vid.GA_DIAG@B → nonzero
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)
    assert _nrex(res, "nrex.diag.B") == 96
    assert any("removed" in m and "%" in m for m in caplog.messages)


def test_opposite_conventions_adjacent_columns(caplog):
    """Two adjacent diagnostic columns with OPPOSITE conventions in one file:
    an LI-7200 GA_DIAG bit field (1=OK per bit; 8190/8191 healthy) and a Gill
    HS SA_DIAG cycling counter (1..10 healthy, 0 = error). ``nonzero`` would
    fail both ways — discard 100% of the gas (bit field) and keep only the
    counter's error rows (wind). Registry resolution + fail-safe must instead
    screen the gas correctly and leave the un-declared sonic counter alone.

    Regression witness for the in_situ blocker. See docs/design/diagnostic-filtering.md.
    """
    n = 20
    sa = np.array([(i % 10) + 1 for i in range(n)], dtype=float)
    sa[[4, 13]] = 0.0                              # counter error rows
    ga = np.array([8190, 8191] * (n // 2), dtype=float)  # bit field, all healthy
    df = pd.DataFrame({
        "W@A": np.full(n, 0.1),
        "CO2_MIXING_RATIO@B": np.full(n, 400.0),
        "SA_DIAG@A": sa,
        "GA_DIAG@B": ga,
    })
    df.attrs["vid_inst_map"] = {c: c.split("@", 1)[1] for c in df.columns}
    md = {
        "instrument.A": {"model": "hs_50", "type": "anemometer"},   # Gill HS
        "instrument.B": {"model": "LI-7200", "type": "gas_analyzer"},
    }
    res = _empty_res()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        cfg, md, df_out, res = filter_diagnostic_flags_driver(cfg, md, df, res)

    # GA_DIAG resolves to the LI-7200 bitmask: all healthy → no gas discarded
    # (the crash we hit came from discarding 100% of the gas here).
    assert df_out["CO2_MIXING_RATIO@B"].notna().all()
    # SA_DIAG (Gill counter) has no declared policy → fail-safe: wind untouched.
    # (Its -9999 error rows are NaN'd upstream by the io sentinel, not here.)
    assert df_out["W@A"].notna().all()
    assert "nrex.diag.A" not in res.raw
    assert any("no diagnostic policy" in m and "SA_DIAG@A" in m
               for m in caplog.messages)


def test_an_integrated_instrument_with_two_healthy_words_keeps_every_sample():
    """An IRGASON carries two diagnostic words on one handle, the EC100
    sonic word (registry ``sa_diag_rule = bitmask 63 0``) and the gas word
    (``ga_diag_rule = bitmask 1 0``); both 0 means nothing is flagged, and
    one set bit in either word flags that sample alone. A host's
    REPORT-002 reported 100 % screened with both words 0 at San Joaquin;
    not reproduced with the host's own pair and pipeline (task 005), so the
    engine's behaviour is pinned here."""
    n = 6
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "U@A": rng.normal(3.0, 0.5, n), "V@A": rng.normal(0.0, 0.3, n),
        "W@A": rng.normal(0.0, 0.1, n), "T_SONIC@A": rng.normal(293.0, 0.5, n),
        "CO2_MOLAR_DENSITY@A": rng.normal(0.017, 1e-4, n),
        "H2O_MOLAR_DENSITY@A": rng.normal(0.3, 1e-3, n),
        "SA_DIAG@A": np.zeros(n), "GA_DIAG@A": np.zeros(n),
    })
    df.attrs["vid_inst_map"] = {col: "A" for col in df.columns}
    md = {"instrument.A": {"id": "IRGASON", "type": "integrated", "model": "irgason"}}
    before = df["CO2_MOLAR_DENSITY@A"].to_numpy().copy()
    cfg = {"raw.filter_diagnostic_flags": "basic"}
    _cfg, _md, out, res = filter_diagnostic_flags_driver(cfg, md, df.copy(), _empty_res())
    np.testing.assert_array_equal(out["CO2_MOLAR_DENSITY@A"].to_numpy(), before)
    assert _nrex(res, "nrex.diag.A") == 0

    df["SA_DIAG@A"] = [0, 2, 0, 0, 0, 0]        # bit 1 of the sonic word
    df["GA_DIAG@A"] = [0, 0, 0, 0, 1, 0]        # bit 0 of the gas word
    _cfg, _md, out, res = filter_diagnostic_flags_driver(cfg, md, df.copy(), _empty_res())
    co2 = out["CO2_MOLAR_DENSITY@A"].to_numpy()
    assert np.isnan(co2[1]) and np.isnan(co2[4])
    assert not np.isnan(co2[[0, 2, 3, 5]]).any()
    assert _nrex(res, "nrex.diag.A") == 2


@pytest.mark.parametrize(("block", "said"), [
    ({"model": "LI-7200", "type": "gas_analyzer"}, "the LI-7200 (B)"),
    ({"id": "LI7200", "type": "gas_analyzer"}, "instrument B"),
])
def test_the_screening_line_names_the_instrument_in_plain_words(caplog, block, said):
    """The per-half-hour line says which instrument, by the registry's name
    for its model when it has one, and what happened, without "NaN'd"
    (fluxit-205)."""
    df = _make_df(n=6)
    df["GA_DIAG@B"] = [8190, 8191, 0, 8159, 4095, 8190] if "model" in block else [0, 1, 1, 1, 0, 0]
    md = {"instrument.A": {"id": "CSAT3", "type": "anemometer"}, "instrument.B": block}
    if "model" not in block:
        md["vid.GA_DIAG@B"] = {"diag_rule": "nonzero"}
    with caplog.at_level(logging.INFO, logger="fluxit"):
        filter_diagnostic_flags_driver({"raw.filter_diagnostic_flags": "basic"}, md, df,
                                       _empty_res())
    (line,) = [m for m in caplog.messages if m.startswith("Diagnostic flags:")]
    assert line == (f"Diagnostic flags: {said} flagged 3 of 6 records (50.0 %); its data "
                    "are left out on those records.")
    assert not any("NaN'd" in m for m in caplog.messages)


# ---------------------------------------------------------------------------
# The counts the reduction's summary keeps (fluxit-233, recipe 47)
# ---------------------------------------------------------------------------

def test_diag_counts_are_the_instruments_alone():
    """``diag_counts`` takes ``nrex.diag.<handle>`` for each instrument the
    screening ran on, as plain ints, and never a per-column copy."""
    from fluxit.steps.raw.filter_diagnostic_flags import diag_counts
    df = _make_df(with_sa_diag=True)
    df.loc[[1, 4, 9], "GA_DIAG@B"] = 1.0
    res = _empty_res()
    filter_diagnostic_flags_driver({"raw.filter_diagnostic_flags": "basic"}, _make_md(), df, res)
    counts = diag_counts(res.raw, df)
    assert counts == {"nrex.diag.A": 0, "nrex.diag.B": 3}
    assert all(type(v) is int for v in counts.values())


def test_diag_counts_absent_for_an_instrument_no_rule_screens():
    from fluxit.steps.raw.filter_diagnostic_flags import diag_counts
    df = _make_df(with_sa_diag=True)
    md = _make_md()
    del md["vid.SA_DIAG@A"]          # A's model, CSAT3, has no registry rule
    md["instrument.A"] = {"id": "CSAT3", "type": "anemometer", "model": "csat3"}
    res = _empty_res()
    filter_diagnostic_flags_driver({"raw.filter_diagnostic_flags": "basic"}, md, df, res)
    assert diag_counts(res.raw, df) == {"nrex.diag.B": 0}


def test_the_summary_row_keeps_each_instruments_drops():
    from fluxit.onboard_products import compute_slot_summary
    df = _make_df()
    row = compute_slot_summary(df, list(df.columns), timestamp="2025-04-05 00:00:00",
                               filename="f", file_id="",
                               qc_raw={"nrex.diag.B": 7, "nrex.diag.A": 0,
                                       "TIMELAG_ACTUAL_CO2_MIXING_RATIO@B": 0.1})
    assert row["nrex.diag.B"] == 7 and row["nrex.diag.A"] == 0
    assert row["n_total_GA_DIAG@B"] == len(df)
    assert not any(k.startswith("nrex.") and k not in ("nrex.diag.A", "nrex.diag.B")
                   for k in row)

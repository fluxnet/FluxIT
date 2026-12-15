"""Instrumental/diagnostic column classification and its consumers.

Covers the single-definition classification in ``fluxit.columns``, the
policy-driven ``sa_diag`` QC count (declared ``diag_rule`` wins; the
RFlux/Gill-HS ``== 0`` convention is only a warned fallback), and the
rule that diagnostics get no output summary (statistics skip).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fluxit.aggregates import SonicResults
from fluxit.columns import (
    DIAGNOSTIC_BASES,
    INSTRUMENTAL_BASES,
    is_diagnostic_column,
    is_instrumental_column,
)
from fluxit.steps.raw.qc_tests import sa_diag
from fluxit.config import normalize_cfg
from fluxit.steps.stats.statistics import _statistics_default


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def test_diagnostic_classification():
    assert is_diagnostic_column("SA_DIAG@A")
    assert is_diagnostic_column("GA_DIAG@B")
    assert is_diagnostic_column("DIAG@B")
    # Suffix rule: any *_DIAG base is a diagnostic (same identification
    # as filter_diagnostic_flags) — the *policy* is still never inferred.
    assert is_diagnostic_column("LI7700_DIAG@C")
    assert not is_diagnostic_column("T_CELL@B")
    assert not is_diagnostic_column("CO2_MIXING_RATIO@B")
    assert not is_diagnostic_column("FRATTINI_K@B")


def test_instrumental_classification():
    # Diagnostics are a subset of instrumental.
    assert DIAGNOSTIC_BASES <= INSTRUMENTAL_BASES
    for col in ("SA_DIAG@A", "T_CELL@B", "PRESS_CELL@B", "FLOW_RATE@B",
                "AGC@B", "LI7700_DIAG@C"):
        assert is_instrumental_column(col)
    for col in ("W@A", "T_SONIC@A", "H2O_MOLE_FRACTION@B", "FRATTINI_K@B"):
        assert not is_instrumental_column(col)


# ---------------------------------------------------------------------------
# sa_diag QC count uses the declared diag_rule policy
# ---------------------------------------------------------------------------

def _diag_df(vals) -> pd.DataFrame:
    n = len(vals)
    df = pd.DataFrame({
        "U@A": np.full(n, 3.0),
        "W@A": np.zeros(n),
        "SA_DIAG@A": np.array(vals, dtype=float),
    })
    df.attrs["vid_inst_map"] = {c: c.split("@", 1)[1] for c in df.columns}
    return df


def _md(rule: str | None = None) -> dict:
    md = {"instrument.A": {"id": "CSAT3", "type": "anemometer"}}
    if rule is not None:
        md["vid.SA_DIAG@A"] = {"diag_rule": rule}
    return md


def _count(res: SonicResults) -> int:
    val = res.raw["qc.sa_diag.zero_count"]
    return int(getattr(val, "magnitude", val))


def test_sa_diag_uses_declared_rule():
    # Gill-style convention inverted: with ``nonzero`` declared, the
    # error state is any nonzero value — the zeros must NOT be counted.
    df = _diag_df([0.0, 0.0, 1.0, 7.0, np.nan])
    res = SonicResults(anemometer_id="A")
    _, _, _, res = sa_diag.run({}, _md("nonzero"), df, res)
    assert _count(res) == 2  # the 1 and the 7; NaN excluded


def test_sa_diag_bitmask_rule():
    # bad iff (value & 1) != 0
    df = _diag_df([0.0, 1.0, 2.0, 3.0])
    res = SonicResults(anemometer_id="A")
    _, _, _, res = sa_diag.run({}, _md("bitmask 1 0"), df, res)
    assert _count(res) == 2


def test_sa_diag_zero_rule_matches_rflux_convention():
    # `diag_rule = zero` declared: counts the zeros — RFlux parity.
    df = _diag_df([0.0, 0.0, 1.0, 7.0, np.nan])
    res = SonicResults(anemometer_id="A")
    _, _, _, res = sa_diag.run({}, _md("zero"), df, res)
    assert _count(res) == 2  # the two zeros; NaN excluded


def test_sa_diag_without_rule_skips_and_warns(caplog):
    # No declared policy: not assessable — no count, one warning.
    # (Metadata validation rejects such metadata up front; this is the
    # defensive behavior when validation is off.)
    df = _diag_df([0.0, 0.0, 1.0, 7.0, np.nan])
    res = SonicResults(anemometer_id="A")
    with caplog.at_level("WARNING", logger="fluxit"):
        _, _, _, res = sa_diag.run({}, _md(None), df, res)
    assert "qc.sa_diag.zero_count" not in res.raw
    assert any("no diag_rule declared" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Diagnostics get no summary statistic
# ---------------------------------------------------------------------------

def test_statistics_skips_diagnostics_keeps_aux_median():
    n = 60
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "U@A": rng.normal(3.0, 0.5, n),
        "V@A": rng.normal(0.0, 0.3, n),
        "W@A": rng.normal(0.0, 0.1, n),
        "T_SONIC@A": rng.normal(293.0, 0.5, n),
        "SA_DIAG@A": np.zeros(n),
        "T_CELL@B": np.full(n, 300.0),
        "FRATTINI_K@B": np.full(n, 42.0),
    })
    df.attrs["vid_inst_map"] = {c: c.split("@", 1)[1] for c in df.columns}
    md = _md(None)
    md["instrument.B"] = {"id": "LI7200", "type": "gas_analyzer",
                          "path_type": "closed"}
    res = SonicResults(anemometer_id="A")
    cfg = normalize_cfg({}, "project.ini")
    _, _, res = _statistics_default(cfg, md, df, res)

    # Diagnostic: no summary at all.
    assert not any("SA_DIAG" in k for k in res.raw)
    # Instrumental state and unknown auxiliary: median only.
    assert "T_CELL@B_MEDIAN" in res.raw
    assert "FRATTINI_K@B_MEDIAN" in res.raw

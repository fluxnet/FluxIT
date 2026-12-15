"""What a run cannot calculate is not written; what it can is, even empty.

The schema once listed every species of the registry and every step's
columns, and the writer filled the rest with -9999: on a US-Jo3 week 65 of
435 columns never held a value. An end-of-run drop then cut every column no
half hour filled, a dead sensor's included. Since fluxit-089 the schema is
built from the metadata's variables and the steps switched on, and every
column of it is written; the ones no half hour filled are named in the run
summary (``test_output_columns_by_rule.py``).
"""
from __future__ import annotations

import pandas as pd

# The site and CLI harness of the store column-type tests: a CSAT3B and an
# open-path LI-7500DS logging CO2 and H2O molar density, TA and PA.
from test_store_column_types import _cli, _project, _site

_BASE = {"project_id", "timestamp", "ts_label", "status", "reason",
         "file_path", "file_hash"}


def _run(tmp_path, monkeypatch, method="none") -> pd.DataFrame:
    raw, md = _site(tmp_path, "separate")
    out = tmp_path / "out"
    out.mkdir()
    ini = tmp_path / "project.ini"
    _project(ini, md, raw, out, None, method)
    _cli(monkeypatch, "--project-settings", str(ini))
    df = pd.read_csv(out / "fluxit__TYPES__output.csv")
    assert (df["status"] == "ok").all()
    return df


def _never_filled(df: pd.DataFrame) -> list[str]:
    empty = []
    for c in df.columns:
        if c in _BASE:
            continue
        num = pd.to_numeric(df[c], errors="coerce")
        if (df[c].isna() | num.isin([-9999.0, -6999.0])).all():
            empty.append(c)
    return empty


def test_every_written_column_holds_a_value_but_the_reasons_nothing_needed(tmp_path, monkeypatch):
    # Every slot computed and the density correction found what it needed,
    # so the two reason columns are the only empty ones (D4225).
    assert _never_filled(_run(tmp_path, monkeypatch)) == ["AIR_DENSITY_ASSUMPTION",
                                                          "NO_FLUX_REASON"]


def test_h_and_tau_say_the_correction_they_took(tmp_path, monkeypatch):
    # The gases are off; H and TAU keep the default pipeline's Moncrieff et
    # al. (1997), and their path and reason say so in every half hour
    # (fluxit-241: the two columns used to be declared and never filled).
    df = _run(tmp_path, monkeypatch)
    for flux in ("H", "TAU"):
        assert (df[f"{flux}_SCF_PATH"] == "moncrieff97").all(), flux
        assert (df[f"{flux}_SCF_PATH_REASON"] == "analytic").all(), flux


def test_what_is_not_calculated_is_not_written(tmp_path, monkeypatch):
    cols = set(_run(tmp_path, monkeypatch).columns)
    # Species the site does not measure, and a step that did not run.
    assert not {c for c in cols if c.startswith(("FCH4", "FN2O", "CH4_", "N2O_"))}
    assert not {c for c in cols if "_TLAG_" in c}
    # The output contract's timestamps stay whatever happens.
    assert {"TIMESTAMP_START", "TIMESTAMP_END", "DOY_START", "DOY_END"} <= cols
    # Molar density is measured here, so its mean is written.
    assert {"CO2_MD", "H2O_MD"} <= cols


def test_used_values_and_measured_means_are_separate_columns(tmp_path, monkeypatch):
    df = _run(tmp_path, monkeypatch)
    assert {"TA", "PA", "TA_USED", "PA_USED", "RH_USED"} <= set(df.columns)
    # Without biomet the fluxes use the analyser's own TA and PA, so here the
    # two agree; with biomet they need not.
    assert (df["TA"] - df["TA_USED"]).abs().max() < 1e-9
    assert (df["PA"] - df["PA_USED"]).abs().max() < 1e-9

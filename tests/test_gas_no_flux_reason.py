"""A gas flux missing beside H says why in ``<FLUX>_NO_FLUX_REASON``.

On csi-week (US-MBP, 1-3 May 2023) the LI-7500A logged NAN for CO2 and H2O
for two days and the LI-7700's status word flagged every record: the
max-missing gate blanked every gas while the slot kept its wind, so the rows
had H and no FC, FH2O or FCH4 -- and nothing said why, because the slot's
``NO_FLUX_REASON`` is for a half-hour with no flux at all (fluxit-249). The
raw phase now tallies each gas as it does the wind (``raw_pipeline.GasLoss``),
records which step took it on the anemometer's results (``gas_lost``, held in
the reuse cache), and the row says it beside the missing flux.
"""

from __future__ import annotations

import pandas as pd
from test_reuse_cache_identity import STAMPS, T1, T2
from test_reuse_cache_identity import _rows as _rows_as_written
from test_reuse_cache_identity import site as site  # noqa: PLC0414

from fluxit import run as fluxit_run
from fluxit.steps.raw import pipeline as raw_pipeline


def _rows(out_dir) -> pd.DataFrame:
    """The output's rows, its -9999 read as missing."""
    return _rows_as_written(out_dir).replace([-9999.0, "-9999"], float("nan"))

#: The CO2 mixing ratio's place in the fixture's rows.
CO2 = 4


def _blank(site, ts: int, col: int, n: int) -> None:
    """Make ``n`` of the slot's 600 records of column ``col`` NaN."""
    path = site["tmp"] / "raw" / f"{STAMPS[ts]}_test.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    for i in range(n):
        cells = lines[i].split(",")
        cells[col] = "nan"
        lines[i] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_gas_with_no_data_says_why_its_flux_is_missing(site):
    """T1's analyser logged no CO2 (the csi-week outage); T2's lost two thirds
    of it, more than raw.max_missing_percent (30) lets through. Both rows keep
    H, have no FC and say why in FC_NO_FLUX_REASON; the slot's NO_FLUX_REASON
    stays empty (it has a flux), and a run that reuses the cache says the
    same."""
    from fluxit.writer import NO_FLUX_REASON_COLUMN

    _blank(site, T1, CO2, 600)
    _blank(site, T2, CO2, 400)
    out1 = site["write_project"]("out1")
    site["cli"]("run")
    first = _rows(out1)
    assert (first["reason"] == "processed").all(), first["reason"]

    for ts in (T1, T2):
        assert pd.notna(first.loc[ts, "H"]), first["H"]
        assert pd.isna(first.loc[ts, "FC"]), first["FC"]
        assert pd.notna(first.loc[ts, "FH2O"]), first["FH2O"]
    assert first[NO_FLUX_REASON_COLUMN].isna().all(), first[NO_FLUX_REASON_COLUMN]

    reasons = first["FC_NO_FLUX_REASON"]
    assert reasons[T1] == "CO2 missing in the raw data (100.0% of records)", reasons
    assert reasons[T2] == ("CO2 excluded by raw.max_missing_percent; most missing in "
                           "the raw data (66.7% of records)"), reasons
    # Only beside a missing flux.
    assert reasons.drop([T1, T2]).isna().all(), reasons
    assert first["FC"].drop([T1, T2]).notna().all(), first["FC"]
    assert "FH2O_NO_FLUX_REASON" not in first.columns, list(first.columns)

    out2 = site["write_project"]("out2", reuse_from=out1)
    site["cli"]("run")
    second = _rows(out2)
    assert (second["reason"] == "reused").all(), second["reason"]
    pd.testing.assert_series_equal(second["FC_NO_FLUX_REASON"], reasons)


def test_the_gas_tally_names_the_step_and_follows_a_rename():
    """``GasLoss`` counts the records each step took from a gas, and keeps
    following the gas when a step renames its column (MF -> MR)."""
    d = pd.DataFrame({"W@A": [0.1] * 10, "CO2_MOLE_FRACTION@B": [400e-6] * 10,
                      "T_CELL@B": [300.0] * 10})
    (g,) = raw_pipeline.gas_losses(d)
    assert g.key == ("CO2", "B")
    d = d.rename(columns={"CO2_MOLE_FRACTION@B": "CO2_MIXING_RATIO@B"})
    g.after("convert_gas_mf_to_mr", d)
    d.loc[:7, "CO2_MIXING_RATIO@B"] = float("nan")
    g.after("raw.filter_diagnostic_flags", d)
    assert g.column == "CO2_MIXING_RATIO@B"
    assert not g.emptied(d)
    assert g.reason(False, "CO2 excluded by raw.max_missing_percent") == (
        "CO2 excluded by raw.max_missing_percent; most removed by "
        "raw.filter_diagnostic_flags (80.0% of records)")
    d.loc[:, "CO2_MIXING_RATIO@B"] = float("nan")
    g.after("raw.despike_raw_data", d)
    assert g.emptied(d)
    assert raw_pipeline.gas_key("T_CELL@B") is None
    assert raw_pipeline.gas_key("CO2_MD") is None


def test_a_missing_gas_flux_always_has_a_reason():
    """Whatever the flux step left: the closed-path refusal, the raw phase's
    loss, a refused WPL, a covariance that is not finite, else the flux
    computation. A finite flux has none."""
    reason = fluxit_run._gas_no_flux_reason
    assert reason({"left_out": {"reason": "cannot convert"}}, None, None) == "cannot convert"
    assert reason({"raw": {"cov": 1.0, "raw": 2.0}}, 2.0, "lost") is None
    assert reason({"raw": {"cov": float("nan")}}, None, "CO2 lost") == "CO2 lost"
    refused = {"raw": {"cov": 1.0, "raw": 2.0},
               "wpl": {"flux": None, "refused": True, "reason": "the sensible heat flux is missing"}}
    assert reason(refused, None, None) == (
        "the WPL correction it needs could not be made: the sensible heat flux is missing")
    assert reason({"raw": {"cov": float("nan")}}, None, None) == fluxit_run.GAS_NO_FLUX_NO_COVARIANCE
    assert reason({"raw": {"cov": 1.0, "raw": None}}, None, None) == fluxit_run.GAS_NO_FLUX_NOT_FINITE
    assert fluxit_run._gas_reason_column("FCH4@C") == "FCH4_NO_FLUX_REASON@C"
    assert fluxit_run._gas_reason_column("FC") == "FC_NO_FLUX_REASON"

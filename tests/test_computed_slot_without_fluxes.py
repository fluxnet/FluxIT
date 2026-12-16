"""A slot counted as computed has a flux; one that kept its wind and still
has none says why, and its output row says it too (aqueduct task
fluxit-070). On the first day of the October 2024 GHG week (the bench's
``ghg-week`` until bench-049 made it April 2025) the wind-direction filter
took 30.0 % of slot 20241009_0630's records and the sonic temperature lost 30.1 %: the
max-missing gate excluded the temperature and kept the wind, so the slot had
no air temperature and no flux, yet was counted "computed a flux".
Nothing computed changes: the reason is read off what the slot already has."""
from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import pytest
from test_emptied_slot_reason import GATE, N, _frame, _nan_rows, _project, _step
from test_planar_fit_e2e import _slot_csv  # tests/ is on sys.path, the repo root is not

from fluxit import run as fluxit_run
from fluxit.aggregates import Aggregates, SonicResults
from fluxit.extra_metrics import matching
from fluxit.steps.raw import pipeline as raw_pipeline
from fluxit.steps.raw.compensate_timelag import DECISION_NOT_RUN, record_timelag_not_run
from fluxit.writer import NO_FLUX_REASON_COLUMN, is_text_column

T_ONLY = ("T_SONIC@A",)


def _run(monkeypatch, steps, max_missing, d=None, cfg=None):
    monkeypatch.setattr(raw_pipeline, "RAW_PIPELINE", tuple(steps) + (GATE,))
    d = _frame() if d is None else d
    cfg = {"raw.max_missing_percent": max_missing, **(cfg or {})}
    _cfg, _md, d, res = fluxit_run._run_raw_pipeline(
        cfg, {"_slot_label_local": "20250101_0030"}, d, SonicResults(anemometer_id="A"))
    return d, res


# ── the raw phase records the sonic temperature's loss ──

def test_a_temperature_the_gate_excludes_names_the_filter(monkeypatch):
    d, _ = _run(monkeypatch, [_step("filter_wind_direction", _nan_rows(0, 299)),
                              _step("despike_raw_data", _nan_rows(299, 302, cols=T_ONLY))],
                max_missing=30)
    assert len(d) == N and d["T_SONIC@A"].isna().all() and d["U@A"].notna().any()
    assert fluxit_run._slot_no_flux_reason(d, ["A"]) is None   # the wind stayed
    assert d.attrs["_temperature_lost"]["A"] == (
        "sonic temperature excluded by raw.max_missing_percent; "
        "most removed by raw.filter_wind_direction (29.9% of records)")


def test_a_temperature_the_filters_empty_is_removed_by_them(monkeypatch):
    d, _ = _run(monkeypatch, [_step("filter_physical_thresholds", _nan_rows(0, N, cols=T_ONLY))],
                max_missing=30)
    assert d.attrs["_temperature_lost"]["A"] == \
        "sonic temperature removed by raw.filter_physical_thresholds (100.0% of records)"


def test_a_temperature_that_stays_records_nothing(monkeypatch):
    d, _ = _run(monkeypatch, [_step("despike_raw_data", _nan_rows(0, 200, cols=T_ONLY))],
                max_missing=30)
    assert "_temperature_lost" not in d.attrs


def test_a_derived_temperature_is_tallied_once_it_exists(monkeypatch):
    """T_SONIC from the speed of sound appears after the first step: the
    tally starts there, its missing records counted as the raw data's."""
    d = _frame().drop(columns="T_SONIC@A")
    del d.attrs["_sonic_cols"]["T_SONIC"]

    def derive(cfg, md, d, res):
        t = 290 + np.zeros(N)
        t[:100] = np.nan
        d["T_SONIC@A"] = t
        d.attrs["_sonic_cols"]["T_SONIC"] = "T_SONIC@A"
        return cfg, md, d, res

    d, _ = _run(monkeypatch, [_step("derive_sonic_temperature", derive),
                              _step("despike_raw_data", _nan_rows(100, 350, cols=T_ONLY))],
                max_missing=30, d=d)
    assert d.attrs["_temperature_lost"]["A"] == (
        "sonic temperature excluded by raw.max_missing_percent; "
        "most removed by raw.despike_raw_data (25.0% of records)")


# ── the time lag that did not run ──

def _gas_frame():
    d = _frame()
    d.attrs["vid_type_map"] = {"CO2@B": "gas_analyzer"}
    return d


def test_a_slot_the_gate_ends_records_its_time_lag_as_not_run(monkeypatch):
    d, res = _run(monkeypatch, [_step("filter_wind_direction", _nan_rows(0, N))],
                  max_missing=30, d=_gas_frame(), cfg={"raw.compensate_timelag": "covmax"})
    assert d.empty
    assert res.raw["TIMELAG_DECISION_CO2@B"] == DECISION_NOT_RUN


@pytest.mark.parametrize("method", ["none", "off"])
def test_with_the_time_lag_switched_off_nothing_is_recorded(method):
    res = SonicResults(anemometer_id="A")
    record_timelag_not_run({"raw.compensate_timelag": method}, _gas_frame(), res)
    assert not any(k.startswith("TIMELAG_DECISION_") for k in res.raw)


@pytest.mark.parametrize("method", [None, ""])
def test_with_no_method_named_the_default_records_not_run(method):
    """No method named is ``optimized`` (fluxit-176), which would have
    decided a lag."""
    res = SonicResults(anemometer_id="A")
    record_timelag_not_run({"raw.compensate_timelag": method}, _gas_frame(), res)
    assert res.raw["TIMELAG_DECISION_CO2@B"] == DECISION_NOT_RUN


# ── after the downstream: has the slot a flux, and if not why ──

def _agg(cv=None, td=None, fx=None, tu=None):
    res = SonicResults(anemometer_id="A")
    res.cv, res.td, res.fx, res.tu = cv or {}, td or {}, fx or {}, tu or {}
    agg = Aggregates()
    agg.sa["A"] = res
    return agg


def test_a_slot_with_one_finite_flux_has_a_flux():
    assert fluxit_run._slot_has_flux(_agg(tu={"raw": {"tau": -0.1}}))
    assert fluxit_run._slot_has_flux(_agg(fx={"energy": {"H": {"raw": {"raw": 12.0}}}}))
    assert fluxit_run._slot_has_flux(
        _agg(fx={"matter": {"CO2@B": {"raw": {"raw": float("nan")}, "wpl": {"flux": 2.0}}}}))


def test_a_slot_whose_fluxes_are_all_nan_has_none():
    assert not fluxit_run._slot_has_flux(_agg())
    assert not fluxit_run._slot_has_flux(_agg(
        fx={"energy": {"H": {"raw": {"raw": float("nan")}}},
            "matter": {"CO2@B": {"raw": {"raw": None}}}},
        tu={"raw": {"tau": float("nan")}}))


_COV = {"W@A": {"W@A": 0.04, "U@A": -0.05, "T_SONIC@A": float("nan")}}


def test_no_covariance_with_w_is_the_wind():
    assert fluxit_run._downstream_no_flux_reason(_agg(), None) == "wind covariances missing"
    nan_cov = {"W@A": {"W@A": 0.04, "U@A": float("nan")}}
    assert fluxit_run._downstream_no_flux_reason(_agg(cv=nan_cov), "x") == \
        "wind covariances missing"


def test_no_air_temperature_is_worded_by_the_raw_phase_where_it_can():
    lost = ("sonic temperature excluded by raw.max_missing_percent; "
            "most removed by raw.filter_wind_direction (30.0% of records)")
    assert fluxit_run._downstream_no_flux_reason(_agg(cv=_COV), lost) == lost
    assert fluxit_run._downstream_no_flux_reason(_agg(cv=_COV, td={"TA": float("nan")}), None) \
        == "air temperature missing"


def test_otherwise_the_flux_computation_left_nothing_finite():
    assert fluxit_run._downstream_no_flux_reason(_agg(cv=_COV, td={"TA": 290.0}), None) == \
        "no flux finite after the flux computation"


def test_the_reasons_count_without_their_share_and_read_as_one_line():
    for reason in (fluxit_run.NO_FLUX_NO_WIND_COVARIANCE, fluxit_run.NO_FLUX_NO_AIR_TEMPERATURE,
                   fluxit_run.NO_FLUX_NOT_FINITE):
        assert raw_pipeline.no_flux_reason_key(reason) == reason
        assert ", " not in reason and ": " not in reason
    assert is_text_column(NO_FLUX_REASON_COLUMN)


# ── the whole run ──

def _main(tmp_path, monkeypatch, caplog, raw_section, bad_t_rows=0):
    """Two slots from 210 deg; the first's sonic temperature reads 999 K in
    its first ``bad_t_rows`` records, which the plausibility screen removes."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    ini = _project(tmp_path, raw, out, raw_section)
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, direction_deg=210.0)
    if bad_t_rows:
        path = raw / "20250101_0000_test.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        lines = [",".join([*ln.split(",")[:3], "999", *ln.split(",")[4:]])
                 if k < bad_t_rows else ln for k, ln in enumerate(lines)]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    caplog.set_level(logging.INFO, logger="fluxit")
    monkeypatch.setattr(sys, "argv", ["python", "run", "--project-settings", str(ini)])
    fluxit_run.main()
    (path,) = out.glob("fluxit__EX__output.csv")
    return caplog.text, pd.read_csv(path)


def test_a_slot_without_its_sonic_temperature_is_counted_skipped(tmp_path, monkeypatch, caplog):
    text, df = _main(tmp_path, monkeypatch, caplog,
                     "filter_physical_thresholds = default\n", bad_t_rows=240)
    reason = ("sonic temperature excluded by raw.max_missing_percent; "
              "most removed by raw.filter_physical_thresholds")
    assert f"Slots: 1 computed a flux, 1 skipped ({reason}: 1), 0 failed (none)" in text
    assert (df["status"] == "ok").all() and (df["reason"] == "processed").all()
    # The schema's last column; only the extra columns follow it (fluxit-226).
    after = list(df.columns[df.columns.get_loc(NO_FLUX_REASON_COLUMN) + 1:])
    assert after and all(matching(c) is not None for c in after), after
    assert df[NO_FLUX_REASON_COLUMN].iloc[0] == f"{reason} (40.0% of records)"
    assert pd.isna(df[NO_FLUX_REASON_COLUMN].iloc[1])
    for col in ("H", "FC", "TAU"):
        assert df[col].iloc[0] in (-9999,) or pd.isna(df[col].iloc[0])
        assert np.isfinite(df[col].iloc[1]) and df[col].iloc[1] != -9999


def test_a_run_where_every_slot_computed_keeps_the_reason_column_empty(tmp_path, monkeypatch, caplog):
    # The output columns follow the configuration, not what the data filled
    # (fluxit-089, D4225): the reason column is written, empty in every row,
    # and the run summary names it.
    text, df = _main(tmp_path, monkeypatch, caplog, "filter_physical_thresholds = default\n")
    assert "Slots: 2 computed a flux, 0 skipped (none)" in text
    assert NO_FLUX_REASON_COLUMN in df.columns
    assert df[NO_FLUX_REASON_COLUMN].isna().all()
    (line,) = [ln for ln in text.splitlines()
               if "Columns with no value in any half hour (" in ln]
    assert NO_FLUX_REASON_COLUMN in line.split("): ", 1)[1].split(", ")


def test_a_gated_slot_says_why_and_that_no_lag_was_looked_for(tmp_path, monkeypatch, caplog):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    ini = _project(tmp_path, raw, out,
                   "filter_wind_direction.method = basic\nfilter_wind_direction.ranges = 0-120\n"
                   "compensate_timelag = covmax\n")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, direction_deg=30.0 + 180.0 * i)
    caplog.set_level(logging.INFO, logger="fluxit")
    monkeypatch.setattr(sys, "argv", ["python", "run", "--project-settings", str(ini)])
    fluxit_run.main()
    (path,) = out.glob("fluxit__EX__output.csv")
    df = pd.read_csv(path)
    gated = df[NO_FLUX_REASON_COLUMN].notna()
    assert gated.sum() == 1    # the sector takes one of the two whole
    assert df.loc[gated, NO_FLUX_REASON_COLUMN].item() == \
        "wind removed by raw.filter_wind_direction (100.0% of records)"
    assert df.loc[gated, "CO2_TLAG_DECISION"].item() == DECISION_NOT_RUN
    assert df.loc[~gated, "CO2_TLAG_DECISION"].item() != DECISION_NOT_RUN

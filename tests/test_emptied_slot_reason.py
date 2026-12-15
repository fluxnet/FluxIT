"""A slot the raw filters empty of wind says which filter did it, and how
much it removed (aqueduct task fluxit-067). The filters set what they
exclude to NaN; before, only the max-missing gate named a reason -- its own,
not the filter's -- and with ``raw.max_missing_percent`` at 100 the slot was
written "ok" with no flux and no reason at all (fluxit-062, ghg-week).
Nothing computed changes: the tally reads the frame."""
from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import pytest
from test_planar_fit_e2e import (  # tests/ is on sys.path, the repo root is not
    _MD,
    _slot_csv,
)

from fluxit import run as fluxit_run
from fluxit.aggregates import SonicResults
from fluxit.steps.raw import pipeline as raw_pipeline

FILTERS = ("filter_diagnostic_flags", "filter_wind_direction",
           "filter_physical_thresholds", "despike_raw_data")
GATE = next(s for s in raw_pipeline.RAW_PIPELINE if s.gate)
N = 1000


def _frame(missing_at_load=0):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({
        "U@A": 2.0 + rng.standard_normal(N), "V@A": rng.standard_normal(N),
        "W@A": 0.2 * rng.standard_normal(N), "T_SONIC@A": 290 + rng.standard_normal(N),
        "CO2@B": 400 + rng.standard_normal(N)})
    d.loc[: missing_at_load - 1, "U@A"] = np.nan
    d.attrs["sa_handle"] = "A"
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}
    return d


def _nan_rows(start, stop, cols=("U@A", "V@A", "W@A", "T_SONIC@A", "CO2@B")):
    """A stub filter: NaNs records ``start:stop`` of ``cols``, as the real
    filters do (the wind-direction filter the whole record, despiking one
    column)."""
    def driver(cfg, md, d, res):
        d.iloc[start:stop, [d.columns.get_loc(c) for c in cols]] = np.nan
        return cfg, md, d, res
    return driver


def _run(monkeypatch, steps, max_missing, d=None):
    monkeypatch.setattr(raw_pipeline, "RAW_PIPELINE", tuple(steps) + (GATE,))
    d = _frame() if d is None else d
    cfg = {"raw.max_missing_percent": max_missing}
    _cfg, _md, d, _res = fluxit_run._run_raw_pipeline(
        cfg, {"_slot_label_local": "20250101_0030"}, d, SonicResults(anemometer_id="A"))
    return d


def _step(name, driver):
    return raw_pipeline.RawStep(name, driver, hooks=False)


@pytest.mark.parametrize("name", FILTERS)
def test_a_filter_that_removes_every_record_is_named_by_the_gate(monkeypatch, name):
    d = _run(monkeypatch, [_step(name, _nan_rows(0, N))], max_missing=30)
    assert d.empty
    assert fluxit_run._slot_no_flux_reason(d, ["A"]) == \
        f"wind removed by raw.{name} (100.0% of records)"


@pytest.mark.parametrize("name", FILTERS)
def test_without_the_gate_the_emptied_slot_still_says_so(monkeypatch, name):
    """raw.max_missing_percent = 100: the gate lets an empty slot through;
    the frame is left as the filter made it, and the reason is recorded."""
    d = _run(monkeypatch, [_step(name, _nan_rows(0, N))], max_missing=100)
    assert len(d) == N and d["U@A"].isna().all()
    assert "_no_flux_reason" not in d.attrs
    assert fluxit_run._slot_no_flux_reason(d, ["A"]) == \
        f"wind removed by raw.{name} (100.0% of records)"


@pytest.mark.parametrize("name", FILTERS)
def test_a_filter_that_leaves_some_wind_is_named_beside_the_gate(monkeypatch, name):
    d = _run(monkeypatch, [_step(name, _nan_rows(0, 400))], max_missing=30)
    assert d.empty
    assert fluxit_run._slot_no_flux_reason(d, ["A"]) == (
        "wind component excluded by raw.max_missing_percent; "
        f"most removed by raw.{name} (40.0% of records)")


@pytest.mark.parametrize("name", FILTERS)
def test_a_slot_that_keeps_its_wind_has_no_reason(monkeypatch, name):
    d = _run(monkeypatch, [_step(name, _nan_rows(0, 400))], max_missing=100)
    assert len(d) == N
    assert fluxit_run._slot_no_flux_reason(d, ["A"]) is None


def test_the_filter_that_removed_the_most_is_named(monkeypatch):
    steps = [_step("filter_wind_direction", _nan_rows(0, 600)),
             _step("despike_raw_data", _nan_rows(600, N, cols=("W@A",)))]
    for max_missing in (30, 100):
        d = _run(monkeypatch, steps, max_missing)
        assert fluxit_run._slot_no_flux_reason(d, ["A"]) == \
            "wind removed by raw.filter_wind_direction (60.0% of records)"


def test_records_with_no_wind_in_the_file_are_the_raw_data(monkeypatch):
    d = _run(monkeypatch, [_step("despike_raw_data", _nan_rows(700, N))],
             max_missing=30, d=_frame(missing_at_load=700))
    assert fluxit_run._slot_no_flux_reason(d, ["A"]) == \
        "wind missing in the raw data (70.0% of records)"


def test_one_anemometer_that_keeps_its_wind_computes_a_flux():
    d = _frame()
    d.attrs["_wind_lost"] = {"A": "wind removed by raw.filter_wind_direction (100.0% of records)"}
    assert fluxit_run._slot_no_flux_reason(d, ["A", "C"]) is None
    assert fluxit_run._slot_no_flux_reason(d, ["A"]).startswith("wind removed by")


def test_the_summary_counts_by_the_reason_without_its_share():
    key = raw_pipeline.no_flux_reason_key
    assert key("wind removed by raw.filter_wind_direction (98.0% of records)") == \
        "wind removed by raw.filter_wind_direction"
    assert key("wind component excluded by raw.max_missing_percent; most removed by "
               "raw.despike_raw_data (7% of records)") == \
        "wind component excluded by raw.max_missing_percent; most removed by raw.despike_raw_data"
    assert key("wind component excluded by raw.max_missing_percent") == \
        "wind component excluded by raw.max_missing_percent"


# ── the whole run, with the real filters ──

def _project(tmp_path, raw, out, raw_section):
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = EX\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {tmp_path / 'store'}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        f"[raw]\n{raw_section}\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    return ini


def _main(tmp_path, monkeypatch, caplog, raw_section, bad_w=False):
    """Two slots: the first from 30 deg, which the sector 0-120 removes
    whole; the second from 210 deg, which it keeps."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    ini = _project(tmp_path, raw, out, raw_section)
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, direction_deg=30.0 + 180.0 * i)
    if bad_w:
        path = raw / "20250101_0000_test.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        lines = [",".join([*ln.split(",")[:2], "99", *ln.split(",")[3:]]) for ln in lines]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    caplog.set_level(logging.INFO, logger="fluxit")
    monkeypatch.setattr(sys, "argv", ["python", "run", "--project-settings", str(ini)])
    fluxit_run.main()
    (path,) = out.glob("fluxit__EX__output.csv")
    return caplog.text, pd.read_csv(path)


@pytest.mark.parametrize("max_missing", ["", "max_missing_percent = 100\n"])
def test_a_run_names_the_wind_direction_filter(tmp_path, monkeypatch, caplog, max_missing):
    text, df = _main(tmp_path, monkeypatch, caplog,
                     "filter_physical_thresholds = default\n"
                     "filter_wind_direction.method = basic\n"
                     f"filter_wind_direction.ranges = 0-120\n{max_missing}")
    assert ("Slots: 1 computed a flux, 1 skipped "
            "(wind removed by raw.filter_wind_direction: 1), 0 failed (none)") in text
    rows = df[df["status"] == "ok"]
    assert len(rows) == 2


def test_a_run_names_the_plausibility_screen(tmp_path, monkeypatch, caplog):
    text, _df = _main(tmp_path, monkeypatch, caplog,
                      "filter_physical_thresholds = default\n", bad_w=True)
    assert ("Slots: 1 computed a flux, 1 skipped "
            "(wind removed by raw.filter_physical_thresholds: 1), 0 failed (none)") in text

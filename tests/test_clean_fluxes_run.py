"""clean_run: Vitale steps 2 and 3 on a finished run, from its output CSV.

A UI's call: the output CSV in, the flag frame and the summary written
beside it under names tied to the output, the summary returned.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fluxit.clean_fluxes import (
    StorageMissingError,
    build_regular_grid,
    clean_fluxes,
    clean_run,
    flags_paths,
    write_flags,
)

N = 48 * 12


def _output(n=N, hz=20.0):
    """A FluxIT output's columns as clean_fluxes reads them: slot-end
    labels, status, the fluxes, u*, SC and the per-row frequency."""
    ts = pd.date_range("2024-09-01 00:30", periods=n, freq="30min")
    rng = np.random.default_rng(11)
    df = pd.DataFrame({"ts_label": ts.strftime("%Y%m%d_%H%M"), "status": "ok"})
    for f in ("FC", "LE", "H"):
        df[f] = rng.normal(0, 3, n)
    df["TAU"] = rng.normal(-0.2, 0.05, n)
    df["USTAR"] = np.sqrt(np.abs(df["TAU"]) / 1.2)
    df["SC"] = 0.25
    df["SLE"] = 3.0
    df["SH"] = 2.0
    df["BADM_INST_SAMPLING_INT"] = hz
    return df


def _write(tmp_path, df, name="fluxit__ST__output.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def test_flags_are_written_beside_the_output_under_its_name(tmp_path):
    src = _write(tmp_path, _output())
    s = clean_run(src)
    flags_csv = tmp_path / "fluxit__ST__output.flags.csv"
    summary_json = tmp_path / "fluxit__ST__output.flags.json"
    assert flags_paths(src) == (flags_csv, summary_json)
    assert s["flags"] == str(flags_csv) and s["summary"] == str(summary_json)
    assert json.loads(summary_json.read_text(encoding="utf-8")) == s
    # The frame written is clean_fluxes' on the output's grid at its own hz,
    # written as the CLI writes it.
    expected = clean_fluxes(build_regular_grid(pd.read_csv(src)), hz=20)
    ref = tmp_path / "ref.csv"
    write_flags(expected, ref)
    assert flags_csv.read_bytes() == ref.read_bytes()
    assert s["hz"] == 20 and s["hz_from"] == "BADM_INST_SAMPLING_INT"
    assert s["rows"] == N and s["slots"] == N and s["slot_minutes"] == 30
    assert s["seconds"] >= 0


def test_quality_control_says_its_start_and_end(tmp_path, caplog):
    """The phase in the run log's one form (fluxit-208)."""
    import logging
    with caplog.at_level(logging.INFO, logger="fluxit"):
        clean_run(_write(tmp_path, _output()))
    lines = [r.getMessage() for r in caplog.records]
    start = lines.index("Quality control...")
    (end,) = [i for i, line in enumerate(lines)
              if line.startswith("Quality control: done in ") and line.endswith(" s.")]
    assert start < end == len(lines) - 1


def test_storage_on_nee_only_and_the_names_the_app_reads(tmp_path):
    s = clean_run(_write(tmp_path, _output()))
    assert set(s["fluxes"]) == {"NEE", "LE", "H", "TAU", "USTAR"}
    assert set(s["storage"]) == {"NEE"}
    assert s["storage"]["NEE"]["column"] == "SC"
    assert s["ustar_flags_from"] == "TAU"
    flags = pd.read_csv(s["flags"])
    assert np.allclose(flags["LE"], pd.read_csv(s["input"])["LE"])
    assert "LE_PLUS_SLE" not in flags.columns


def test_the_tally_per_flux(tmp_path):
    df = _output()
    df.loc[3, "FC"] = 100.0            # out of range: SevErr
    df.loc[4, "FC_M98_STAT"] = 2.5     # ModErr: kept, step 3 being off
    df.loc[5, ["FC", "LE", "H", "TAU", "USTAR"]] = np.nan
    df.loc[5, "status"] = "skip"
    df.loc[6, "SC"] = np.nan           # NEE a gap for want of storage
    df.loc[7, "USTAR"] = np.nan        # u* missing, TAU there
    df = df.drop(index=[20, 21])       # rows the run never wrote
    s = clean_run(_write(tmp_path, df), despike=False)
    assert s["rows"] == N - 2 and s["slots"] == N
    nee = s["fluxes"]["NEE"]
    assert nee["missing"] == 3 and nee["sev_err"] == 1 and nee["mod_err"] == 1
    assert nee["no_err"] == N - 3 - 2
    assert nee["no_storage"] == 1 and nee["discarded"] == 1
    assert nee["kept"] == N - 3 - 1 - 1
    assert s["storage"]["NEE"]["slots_without"] == 1
    u = s["fluxes"]["USTAR"]
    assert u["missing"] == 4 and u["kept"] == N - 4
    for t in s["fluxes"].values():
        assert t["kept"] + t["no_storage"] + t["discarded"] + t["missing"] == t["slots"]
        assert t["no_err"] + t["mod_err"] + t["sev_err"] == t["slots"] - t["missing"]
        assert t["spikes"] == 0
    assert not s["despiked"] and s["despike_skipped"] == "off"


def test_step_three_is_skipped_on_a_week_and_says_why(tmp_path):
    s = clean_run(_write(tmp_path, _output(n=48 * 7)))
    assert not s["despiked"] and s["despike_skipped"] == "fewer than 10 days"


def test_the_frequency_comes_from_the_rows_or_the_caller(tmp_path):
    df = _output(hz=10.0)
    df.loc[5, "BADM_INST_SAMPLING_INT"] = np.nan
    assert clean_run(_write(tmp_path, df))["hz"] == 10
    df.loc[6, "BADM_INST_SAMPLING_INT"] = 20.0
    src = _write(tmp_path, df)
    with pytest.raises(ValueError, match="changes within the run"):
        clean_run(src)
    s = clean_run(src, hz=20)
    assert s["hz"] == 20 and s["hz_from"] == "argument"
    with pytest.raises(ValueError, match="pass hz"):
        clean_run(_write(tmp_path, df.drop(columns="BADM_INST_SAMPLING_INT")))


def test_an_output_without_sc_is_refused_unless_no_storage(tmp_path):
    src = _write(tmp_path, _output().drop(columns="SC"))
    with pytest.raises(StorageMissingError):
        clean_run(src)
    s = clean_run(src, storage=())
    assert s["storage"] == {} and "NEE" in s["fluxes"]

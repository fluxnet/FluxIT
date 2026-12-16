"""A slot the max-missing gate ends computes no flux, and the run says so
(aqueduct task fluxit-050, from the walker's finding 17): it used to count
such a slot as "ok", so a run in which every slot was skipped ended
"48 slot(s) ok" with exit 0. The rows are written as before -- status "ok",
their biomet means and all; only the summary and the exit status change."""
from __future__ import annotations

import logging
import sys

import pandas as pd
import pytest
from test_planar_fit_e2e import (  # tests/ is on sys.path, the repo root is not
    _MD,
    _slot_csv,
)

from fluxit import run as fluxit_run


def _project(tmp_path, raw, out):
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
        "[raw]\nfilter_physical_thresholds = default\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    return ini


def _gappy_w(path, n_bad):
    """Put W outside its plausible range (|W| <= 10 m/s) on the first
    ``n_bad`` records: the plausibility screen NaNs them, and the
    max-missing gate (30 % by default) then excludes W."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for i in range(n_bad):
        f = lines[i].split(",")
        f[2] = "99"
        lines[i] = ",".join(f)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run(ini, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["python", "run", "--project-settings", str(ini)])
    fluxit_run.main()


def test_a_run_whose_every_slot_is_skipped_exits_no_flux(tmp_path, monkeypatch, caplog):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    ini = _project(tmp_path, raw, out)
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, direction_deg=30.0 + 60.0 * i)
        _gappy_w(raw / f"{stamp}_test.csv", 400)

    caplog.set_level(logging.INFO, logger="fluxit")
    with pytest.raises(SystemExit) as e:
        _run(ini, monkeypatch)
    assert e.value.code == fluxit_run.EXIT_NO_FLUX == 4

    # The gate, and the filter that removed the most wind (fluxit-067).
    reason = ("wind component excluded by raw.max_missing_percent; "
              "most removed by raw.filter_physical_thresholds")
    text = caplog.text
    assert "(0 slot(s) ok, 0 failed, 2 skipped)" in text
    assert f"Slots: 0 computed a flux, 2 skipped ({reason}: 2), 0 failed (none)" in text
    assert f"No slot computed a flux: 2 slot(s) skipped ({reason}: 2), 0 failed (none)" in text

    # What is written is what it was: two rows, status "ok", no flux.
    (path,) = out.glob("fluxit__EX__output.csv")
    # the default output profile, FLUXNET's, writes a missing value -9999
    # (fluxit-209)
    df = pd.read_csv(path, na_values=["-9999", "-9999.0"])
    rows = df[df["status"].isin(["ok", "error", "skip"])]
    assert len(rows) == 2 and (rows["status"] == "ok").all()
    assert "H" not in df.columns or df["H"].isna().all()


def test_a_run_with_one_flux_succeeds_and_counts_the_skipped_one(tmp_path, monkeypatch, caplog):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    ini = _project(tmp_path, raw, out)
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, direction_deg=30.0 + 60.0 * i)
    _gappy_w(raw / "20250101_0030_test.csv", 400)

    caplog.set_level(logging.INFO, logger="fluxit")
    _run(ini, monkeypatch)          # exit 0: no SystemExit

    reason = ("wind component excluded by raw.max_missing_percent; "
              "most removed by raw.filter_physical_thresholds")
    text = caplog.text
    assert "(1 slot(s) ok, 0 failed, 1 skipped)" in text
    assert f"Slots: 1 computed a flux, 1 skipped ({reason}: 1), 0 failed (none)" in text
    assert "No slot computed a flux" not in text


def test_the_reuse_cache_keeps_the_reason(tmp_path):
    """A slot reused from the cache is counted as it was the first time."""
    from fluxit.aggregates import Aggregates

    cfg = {"_reuse_write_dir": str(tmp_path / "cache"), "_reuse_identity": "x" * 64}
    fluxit_run._write_reuse_cache(cfg, 1735689600, Aggregates(), fingerprint="f",
                                  no_flux_reason="gate")
    fluxit_run._write_reuse_cache(cfg, 1735691400, Aggregates(), fingerprint="f")
    entries = fluxit_run._load_reuse_cache_files(fluxit_run._reuse_write_dir(cfg))
    assert entries[1735689600]["no_flux_reason"] == "gate"
    assert "no_flux_reason" not in entries[1735691400]

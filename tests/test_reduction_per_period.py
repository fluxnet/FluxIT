"""The store keeps one reduction per averaging period (fluxit-113).

Every reduction product is per slot -- a 60-minute cospectrum is not the mean
of two 30-minute ones -- and two pipelines of one station may average over
different periods. So the store keeps ``ec/reduction/<slot seconds>/`` per
period, each with its own record in the manifest; ``reduce`` computes the
project's period and leaves the others alone, and every reader takes the
period it needs.
"""

from __future__ import annotations

import json
import sys

import pandas as pd
import pytest
from test_reduce_incremental import _MD, _slot_csv

from fluxit import run as fluxit_run
from fluxit.store import Store


@pytest.fixture
def station(tmp_path, monkeypatch):
    """One store, two projects on it: P30 averages over 30 minutes, P60
    over 60. Four one-minute files at 00:00, 00:30, 01:00 and 01:30."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD.format(north_offset="0", canopy_height="1.0"), encoding="utf-8")
    store_dir = tmp_path / "store"

    def project(pid, minutes, extra=""):
        ini = tmp_path / f"{pid}.ini"
        ini.write_text(
            f"[project]\nid = {pid}\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
            f"store_dir = {store_dir}\n{extra}\n"
            f"[time]\nslot_minutes = {minutes}\ninput_timezone = UTC\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n"
            "[units]\nenabled = true\n\n"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
            encoding="utf-8")
        return ini

    inis = {"P30": project("P30", 30), "P60": project("P60", 60)}

    def cli(pid, *argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(inis[pid])])
        fluxit_run.main()

    for i, stamp in enumerate(("20250101_0000", "20250101_0030",
                               "20250101_0100", "20250101_0130")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1)
    return {"store": store_dir, "cli": cli, "inis": inis}


def _summary_path(store_dir, seconds):
    return Store(store_dir).reduction_dir_for(seconds) / "summary.parquet"


def _log(caplog):
    return "\n".join(r.getMessage() for r in caplog.records)


def test_two_projects_on_one_store_each_find_their_own_reduction(station):
    station["cli"]("P30", "onboard", "ec")
    station["cli"]("P30", "reduce")
    station["cli"]("P60", "reduce")

    s30 = pd.read_parquet(_summary_path(station["store"], 1800))
    s60 = pd.read_parquet(_summary_path(station["store"], 3600))
    assert len(s30) == 4 and len(s60) == 2
    assert sorted(p.name for p in Store(station["store"]).reduction_root.iterdir()) \
        == ["1800", "3600"]

    manifest = Store.open(station["store"]).manifest
    assert set(manifest.reductions) == {"1800", "3600"}
    assert manifest.reduction_for(1800).signature["slot_seconds"] == 1800
    assert manifest.reduction_for(3600).signature["slot_seconds"] == 3600
    assert len(manifest.reduction_for(1800).reduced) == 4
    assert len(manifest.reduction_for(3600).reduced) == 2

    # Every reader takes the project's own period.
    from fluxit import assess_api
    from fluxit.config import load_project_settings
    for pid, seconds, n in (("P30", 1800, 4), ("P60", 3600, 2)):
        cfg = load_project_settings(str(station["inis"][pid]))
        path = fluxit_run._reduction_summary_path(Store.open(station["store"]), cfg)
        assert path == _summary_path(station["store"], seconds)
        loaded = assess_api.load(station["store"], seconds)
        assert len(loaded.summary) == n
        assert loaded.reduction["slot_seconds"] == seconds


def test_a_period_is_computed_once_and_reused(station, caplog):
    station["cli"]("P60", "onboard", "ec")
    station["cli"]("P60", "reduce")
    p60 = _summary_path(station["store"], 3600)
    stamp = p60.stat().st_mtime_ns

    caplog.clear()
    with caplog.at_level("INFO"):
        station["cli"]("P60", "reduce")
    assert "60-minute reduction is up to date" in _log(caplog), _log(caplog)
    assert p60.stat().st_mtime_ns == stamp

    # Another project's period is computed beside it, and leaves it alone.
    caplog.clear()
    with caplog.at_level("INFO"):
        station["cli"]("P30", "reduce")
    assert "no 30-minute reduction yet" in _log(caplog), _log(caplog)
    assert p60.stat().st_mtime_ns == stamp
    caplog.clear()
    with caplog.at_level("INFO"):
        station["cli"]("P60", "reduce")
    assert "60-minute reduction is up to date" in _log(caplog), _log(caplog)
    assert p60.stat().st_mtime_ns == stamp


def test_the_visualisation_reads_the_period_it_is_asked_for(station):
    from fluxit.visualization import read_products
    station["cli"]("P30", "onboard", "ec")
    station["cli"]("P30", "reduce")
    station["cli"]("P60", "reduce")
    assert len(read_products(station["store"], "summary", ())) == 4
    assert len(read_products(station["store"], "summary", (), (), 3600)) == 2
    assert not read_products(station["store"], "summary", (), (), 600).shape[0]


def test_a_store_in_the_old_layout_is_reduced_again(station):
    station["cli"]("P30", "onboard", "ec")
    station["cli"]("P30", "reduce")
    store = Store(station["store"])
    root = store.reduction_root
    # The layout before fluxit-113: the products directly in ec/reduction/,
    # the record at the manifest's top level.
    legacy_summary = root / "summary.parquet"
    legacy_summary.write_bytes(_summary_path(station["store"], 1800).read_bytes())
    (root / "spectra").mkdir()
    (root / "spectra" / "2025-01.parquet").write_bytes(b"old")
    import shutil
    shutil.rmtree(root / "1800")
    doc = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    sig = doc.pop("reductions")["1800"]
    doc["reduction"], doc["reduced"] = sig["signature"], sig["reduced"]
    store.manifest_path.write_text(json.dumps(doc), encoding="utf-8")
    assert Store.open(station["store"]).manifest.reductions == {}

    station["cli"]("P30", "reduce")
    assert not legacy_summary.exists() and not (root / "spectra").exists()
    assert len(pd.read_parquet(_summary_path(station["store"], 1800))) == 4
    doc = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    assert "reduction" not in doc and "reduced" not in doc
    assert set(doc["reductions"]) == {"1800"}


def test_the_api_says_whether_a_projects_period_is_computed_and_current(station):
    from fluxit import assess_api
    from fluxit.config import load_project_settings
    station["cli"]("P30", "onboard", "ec")
    station["cli"]("P30", "reduce")

    status = assess_api.reduction_status(station["store"], station["inis"]["P60"])
    assert (status.slot_seconds, status.exists, status.current) == (3600, False, False)
    assert status.reason == "not computed yet for 60 min"
    assert (status.stale, status.total) == (2, 2)
    p30 = assess_api.reduction_status(station["store"], station["inis"]["P30"])
    assert (p30.slot_seconds, p30.exists, p30.current, p30.reason) == (1800, True, True, "")

    # The settings as a flat mapping say the same as the INI.
    flat = load_project_settings(str(station["inis"]["P60"]))
    assert assess_api.reduction_status(station["store"], flat) == status

    station["cli"]("P60", "reduce")
    status = assess_api.reduction_status(station["store"], station["inis"]["P60"])
    assert (status.exists, status.current, status.stale, status.total) == (True, True, 0, 2)


def test_the_api_says_which_slots_are_out_of_date(station):
    from fluxit import assess_api
    station["cli"]("P30", "onboard", "ec")
    station["cli"]("P30", "reduce")
    _slot_csv(station["store"].parent / "raw" / "20250101_0200_test.csv", seed=9)
    station["cli"]("P30", "onboard", "ec")
    status = assess_api.reduction_status(station["store"], station["inis"]["P30"])
    assert (status.exists, status.current, status.stale, status.total) == (True, False, 1, 5)
    assert status.reason == "1 of 5 slots out of date for 30 min"


def test_the_api_refuses_a_project_it_cannot_read(station):
    from fluxit import assess_api
    station["cli"]("P30", "onboard", "ec")
    with pytest.raises(ValueError, match="project INI or its settings"):
        assess_api.reduction_status(station["store"], "P30")


def test_a_period_is_a_positive_whole_number_of_seconds(tmp_path):
    store = Store(tmp_path)
    assert store.reduction_dir_for(1800) == tmp_path / "ec" / "reduction" / "1800"
    for bad in (0, -60, 1800.5):
        with pytest.raises(ValueError):
            store.reduction_dir_for(bad)

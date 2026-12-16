"""Onboarding's two waits on a long station (fluxit-201), and that cutting
them changes nothing stored.

1. The scan hashes only the files the store already holds (to tell whether
   they changed), on threads; a file new to the store is hashed by the
   worker that reads it. The manifest records the same hash either way.
2. The reduction's biomet overlay aggregates only the slots it reduced, not
   every slot of a biomet record that can span years; each comes out as the
   whole record's aggregation has it.
3. So does a run's start (fluxit-202): `process` aggregates only the slots
   it runs.
"""
from __future__ import annotations

import logging
import sys

import pandas as pd
import pytest
from test_summary_measured_counts import _MD, _write_slot

import fluxit.biomet as biomet_mod
import fluxit.onboard as onboard_mod
from fluxit import run as fluxit_run
from fluxit.biomet import _aggregate_to_slots, _read_from_store, biomet_output_names
from fluxit.io import fast_file_hash
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store

_STAMPS = ("20250101_0000", "20250101_0030")


def _bm_csv(path, days=3):
    """Half-hourly ICOS L2 records over ``days`` days, well past the EC."""
    t0 = pd.Timestamp("2025-01-01 00:00")
    rows = ["TIMESTAMP_START,TIMESTAMP_END,TA,RH"]
    for i in range(days * 48):
        a, b = t0 + pd.Timedelta(minutes=30 * i), t0 + pd.Timedelta(minutes=30 * i + 30)
        rows.append(f"{a:%Y%m%d%H%M},{b:%Y%m%d%H%M},{5.0 + (i % 13) * 0.25:.2f},"
                    f"{60 + (i % 7):.2f}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _site(tmp, workers=1):
    raw, out, store_dir = tmp / "raw", tmp / "out", tmp / "store"
    raw.mkdir()
    out.mkdir()
    md = tmp / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    _bm_csv(tmp / "bm.csv")
    ini = tmp / "project.ini"
    ini.write_text(
        "[project]\nid = W\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store_dir}\n\n"
        f"[biomet]\ndata_file = {tmp / 'bm.csv'}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        f"[runtime]\nnum_workers = {workers}\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    files = []
    for i, stamp in enumerate(_STAMPS):
        f = raw / f"{stamp}_test.csv"
        _write_slot(f, seed=i + 1)
        files.append(f)
    return ini, store_dir, files


def _cli(ini, *argv):
    argv0 = sys.argv
    try:
        sys.argv = ["python", *argv, "--project-settings", str(ini)]
        fluxit_run.main()
    finally:
        sys.argv = argv0


# ── 1. the scan ─────────────────────────────────────────────────────────────

def _spy_known_hashes(monkeypatch):
    seen: list[dict] = []
    real = onboard_mod._hash_known_files

    def spy(files, already, cfg):
        out = real(files, already, cfg)
        seen.append(dict(out))
        return out
    monkeypatch.setattr(onboard_mod, "_hash_known_files", spy)
    return seen


@pytest.mark.parametrize("workers", [1, 2])
def test_new_files_are_hashed_where_they_are_read_and_recorded_alike(
        tmp_path, monkeypatch, workers):
    ini, store_dir, files = _site(tmp_path, workers)
    seen = _spy_known_hashes(monkeypatch)
    _cli(ini, "onboard", "ec")
    # Nothing was in the store, so the scan hashed nothing.
    assert seen == [{}]
    recorded = Store(store_dir).onboarded_files()
    assert recorded == {f.name: fast_file_hash(f) for f in files}


def test_known_files_are_hashed_in_the_scan_and_a_changed_one_is_re_read(
        tmp_path, monkeypatch, caplog):
    ini, store_dir, files = _site(tmp_path)
    _cli(ini, "onboard", "ec")
    before = Store(store_dir).onboarded_files()

    seen = _spy_known_hashes(monkeypatch)
    with caplog.at_level(logging.INFO, logger="fluxit"):
        _cli(ini, "onboard", "ec")
    assert seen == [before]
    assert "Nothing to onboard: 2 file(s) already in the store" in caplog.text

    # One file changes: it alone is re-read, under its new hash.
    _write_slot(files[1], seed=7)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="fluxit"):
        _cli(ini, "onboard", "ec")
    assert "Onboarding 1 file(s): 0 new, 1 changed" in caplog.text
    after = Store(store_dir).onboarded_files()
    assert after[files[0].name] == before[files[0].name]
    assert after[files[1].name] == fast_file_hash(files[1]) != before[files[1].name]


def test_hash_known_files_hashes_only_what_the_store_holds(tmp_path):
    a, b, c = (tmp_path / n for n in ("a.csv", "b.csv", "c.csv"))
    for i, p in enumerate((a, b, c)):
        p.write_bytes(bytes([i]) * (3 << 20))
    already = {"a.csv": "x", "c.csv": "y"}
    for workers in (1, 4):
        got = onboard_mod._hash_known_files([a, b, c], already,
                                            {"runtime.num_workers": workers})
        assert got == {"a.csv": fast_file_hash(a), "c.csv": fast_file_hash(c)}
    assert onboard_mod._hash_known_files([b], already, {}) == {}


# ── 2. the biomet overlay ───────────────────────────────────────────────────

def test_the_overlay_aggregates_only_the_reduced_slots_as_the_whole_record_does(
        tmp_path, monkeypatch):
    ini, store_dir, _files = _site(tmp_path)
    asked: list = []
    real = biomet_mod._aggregate_to_slots

    def spy(*a, **k):
        asked.append(k.get("slots"))
        return real(*a, **k)
    monkeypatch.setattr(biomet_mod, "_aggregate_to_slots", spy)
    _cli(ini, "onboard")
    _cli(ini, "reduce")

    ec_slots = [int(pd.Timestamp(f"2025-01-01 {hm}", tz="UTC").timestamp())
                for hm in ("00:00", "00:30")]
    # Every pass asked for its own slots, never for the whole record.
    assert asked and all(s is not None for s in asked)
    assert sorted(asked[0]) == ec_slots

    store = Store(store_dir)
    summary = (pd.read_parquet(store.reduction_dir_for(1800) / "summary.parquet")
               .sort_values("timestamp").reset_index(drop=True))
    df, cols, _units = _read_from_store(store)
    extremes: dict = {}
    whole = _aggregate_to_slots(df, cols, df[BIOMET_TS_START].to_numpy("int64"),
                                df[BIOMET_TS_END].to_numpy("int64"), 1800,
                                extremes=extremes)
    assert len(whole) == 3 * 48
    for i, ts in enumerate(ec_slots):
        for var in ("TA", "RH"):
            assert float(summary[f"bm_{var}"][i]) == whole[ts][var], var
            lo, hi, n = extremes[ts][var]
            assert float(summary[f"min_bm_{var}"][i]) == lo, var
            assert float(summary[f"max_bm_{var}"][i]) == hi, var
            assert int(summary[f"n_valid_bm_{var}"][i]) == n, var


# ── 3. a run's start (fluxit-202) ───────────────────────────────────────────

def test_process_aggregates_only_its_own_slots_as_the_whole_record_does(
        tmp_path, monkeypatch):
    ini, store_dir, _files = _site(tmp_path)
    _cli(ini, "onboard")
    _cli(ini, "reduce")
    asked: list = []
    real = biomet_mod._aggregate_to_slots

    def spy(*a, **k):
        asked.append(k.get("slots"))
        return real(*a, **k)
    monkeypatch.setattr(biomet_mod, "_aggregate_to_slots", spy)
    _cli(ini, "process")

    ec_slots = [int(pd.Timestamp(f"2025-01-01 {hm}", tz="UTC").timestamp())
                for hm in ("00:00", "00:30")]
    # The run asked for its own two half-hours of the 144 the biomet spans.
    assert asked and all(s is not None for s in asked)
    assert sorted(asked[0]) == ec_slots

    df, cols, _units = _read_from_store(Store(store_dir))
    whole = _aggregate_to_slots(df, cols, df[BIOMET_TS_START].to_numpy("int64"),
                                df[BIOMET_TS_END].to_numpy("int64"), 1800)
    assert len(whole) == 3 * 48
    out = (pd.read_csv(tmp_path / "out" / "fluxit__W__output.csv")
           .sort_values("timestamp").reset_index(drop=True))
    names = biomet_output_names(["TA", "RH"])
    assert list(out["timestamp"]) == ec_slots
    for i, ts in enumerate(ec_slots):
        # The store keeps TA in kelvin; the output writes it in degrees C.
        assert float(out[names["RH"]][i]) == whole[ts]["RH"]
        assert float(out[names["TA"]][i]) == pytest.approx(whole[ts]["TA"] - 273.15)

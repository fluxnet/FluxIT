"""Worker-written days: the schema must be known before anything is read.

Onboarding used to funnel every day's parquet through one parent-side writer
thread — the measured bottleneck (docs/evidence/2026-09-06-performance-notes.md §"Onboarding"). Now each
pool worker writes its own day, which is only safe because the store-wide
column union is *predicted* from the acquisition profiles before dispatch,
through the same rule the loader applies (``io.profile_stored_columns``). If
prediction and loader ever disagree, worker-padded days diverge silently.

These tests pin that contract:
  * the prediction rule equals the loader's behaviour (MF→MR skip, TIMESTAMP
    as index, physical renaming);
  * every day is padded to one uniform schema, mixed profiles included;
  * per-slot column_set still records what each file actually had;
  * a reader that produces an unpredicted column widens its day rather than
    losing the data;
  * a failing file skips only itself, not its day.
"""

from __future__ import annotations

import sys

import pandas as pd
import pyarrow.parquet as pq
import pytest

from fluxit import run as fluxit_run
from fluxit.io import profile_stored_columns
from fluxit.store import Store


# ---------------------------------------------------------------------------
# profile_stored_columns — the shared prediction rule
# ---------------------------------------------------------------------------

def test_prediction_applies_the_mf_to_mr_skip():
    vids = ["U@A", "CO2_MOLE_FRACTION@B", "CO2_MIXING_RATIO@B"]
    assert profile_stored_columns(vids) == ["U@A", "CO2_MIXING_RATIO@B"]


def test_prediction_keeps_mf_when_no_mr_from_same_instrument():
    vids = ["CO2_MOLE_FRACTION@B", "CO2_MIXING_RATIO@C"]
    assert profile_stored_columns(vids) == ["CO2_MOLE_FRACTION@B",
                                            "CO2_MIXING_RATIO@C"]


def test_prediction_drops_the_timestamp_column():
    vids = ["TIMESTAMP@X", "U@A", "V@A"]
    assert profile_stored_columns(vids) == ["U@A", "V@A"]


# ---------------------------------------------------------------------------
# A two-profile site: day 1 narrow (v1), day 2 wide (v2, adds W)
# ---------------------------------------------------------------------------

def _write_metadata(path):
    path.write_text(
        "[Site]\nlatitude = 48.476\nlongitude = 2.780\n"
        "sampling_frequency = 0.00111\nutc_offset = +00:00\n"
        "input_timestamp = utc\ninput_timestamp_reference = start\n\n"
        "[instrument.main]\nid = main\ntype = anemometer\nmodel = custom\npath_length = 125\nhpath_length = 110\nresponse_time = 20\n\n"
        "[profile.v1]\nseparator = comma\nheader_rows = 0\n"
        "columns = U@main, V@main\nexpected_cols = 2\n\n"
        "[profile.v2]\nseparator = comma\nheader_rows = 0\n"
        "columns = U@main, V@main, W@main\nexpected_cols = 3\n\n"
        "[vid.U@main]\nsource_units = m/s\n\n[vid.V@main]\nsource_units = m/s\n\n"
        "[vid.W@main]\nsource_units = m/s\n\n"
        "[metadata.defaults]\nprofile_id = v1\n", encoding="utf-8")


def _write_changes(path):
    # v2 takes over from 2025-01-02 00:00 UTC.
    path.write_text(
        "timestamp_utc,key,value\n"
        "2025-01-02T00:00:00Z,metadata.defaults.profile_id,v2\n",
        encoding="utf-8")


def _write_project(path, md, changes, raw, out, store):
    path.write_text(
        "[project]\nid = TEST\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n"
        f"changes.path = {changes}\nchanges.format = long\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    (raw / "20250101_0000_test.csv").write_text("1,2\n3,4\n", encoding="utf-8")
    (raw / "20250101_0030_test.csv").write_text("5,6\n7,8\n", encoding="utf-8")
    (raw / "20250102_0000_test.csv").write_text("1,2,3\n4,5,6\n", encoding="utf-8")
    md = tmp_path / "metadata.ini"; _write_metadata(md)
    changes = tmp_path / "changes.csv"; _write_changes(changes)
    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"
    _write_project(ini, md, changes, raw, out, store_dir)

    def onboard():
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", "--project-settings", str(ini)])
        fluxit_run.main()

    return {"raw": raw, "store": store_dir, "onboard": onboard,
            "days": {d: store_dir / "ec" / "data" / f"{d}.parquet"
                     for d in ("2025-01-01", "2025-01-02")}}


def _day_columns(day_path) -> set[str]:
    pf = pq.ParquetFile(day_path)
    try:
        return set(pf.schema_arrow.names)
    finally:
        pf.close()


def test_every_day_gets_the_full_predicted_union(site):
    """The v1 day is padded to include W@main even though v1 never had it."""
    site["onboard"]()
    for day_path in site["days"].values():
        assert _day_columns(day_path) == {"U@main", "V@main", "W@main"}


def test_column_set_still_records_what_each_file_had(site):
    site["onboard"]()
    store = Store.open(site["store"])
    by_day = {}
    for s in store.manifest.file_index:
        cols = set(store.manifest.column_sets[s.column_set])
        by_day.setdefault(s.date_str, []).append(cols)
    assert all(c == {"U@main", "V@main"} for c in by_day["2025-01-01"])
    assert all(c == {"U@main", "V@main", "W@main"} for c in by_day["2025-01-02"])


def test_read_as_stored_strips_the_padding(site):
    site["onboard"]()
    store = Store.open(site["store"])
    narrow = [s for s in store.manifest.file_index
              if s.date_str == "2025-01-01"][0]
    d = store.read_file_as_stored(narrow)
    assert set(d.columns) == {"U@main", "V@main"}


def test_manifest_schema_is_the_union(site):
    site["onboard"]()
    store = Store.open(site["store"])
    assert set(store.manifest.column_schema) == {"U@main", "V@main", "W@main"}


def test_a_failing_file_skips_only_itself(site, caplog):
    (site["raw"] / "20250101_0030_test.csv").write_text(
        "not,enough\ncolumns\n", encoding="utf-8")
    # Break it harder: wrong column count against the profile.
    (site["raw"] / "20250101_0030_test.csv").write_text(
        "1,2,3,4\n5,6,7,8\n", encoding="utf-8")
    site["onboard"]()
    store = Store.open(site["store"])
    day1 = [s for s in store.manifest.file_index if s.date_str == "2025-01-01"]
    assert len(day1) == 1, "the good slot of the day must still onboard"
    assert not store.read_file(day1[0]).empty


def test_reonboarding_one_slot_preserves_its_day(site):
    """The merge path now runs inside the worker; the invariant must hold."""
    site["onboard"]()
    before = Store.open(site["store"])
    kept = before.read_file(sorted(before.manifest.file_index,
                                   key=lambda s: s.timestamp)[0])

    (site["raw"] / "20250101_0030_test.csv").write_text("9,9\n9,9\n",
                                                       encoding="utf-8")
    site["onboard"]()

    after = Store.open(site["store"])
    day1 = sorted((s for s in after.manifest.file_index if s.date_str == "2025-01-01"),
                  key=lambda s: s.timestamp)
    pd.testing.assert_frame_equal(after.read_file(day1[0]), kept)
    assert after.read_file(day1[1])["U@main"].tolist() == [9.0, 9.0]
    # a file's chunks are consecutive row groups, the files in time order
    assert [s.row_group for s in day1] == [0, day1[0].n_row_groups]


def test_an_unpredicted_reader_column_widens_its_day(site, monkeypatch):
    """A custom reader may produce columns no profile declares; the day must
    keep them and the manifest schema must learn them."""
    from fluxit import onboard as onboard_mod

    real_reader = onboard_mod._read_csv_raw

    def surprising_reader(path, cfg, md_index, md_flat, md):
        d = real_reader(path, cfg, md_index, md_flat, md)
        d["SURPRISE@main"] = 1.0
        return d

    monkeypatch.setitem(onboard_mod._READERS, ".csv", surprising_reader)
    site["onboard"]()

    assert "SURPRISE@main" in _day_columns(site["days"]["2025-01-01"])
    store = Store.open(site["store"])
    assert "SURPRISE@main" in store.manifest.column_schema

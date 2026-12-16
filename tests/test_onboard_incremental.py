"""Re-onboarding must touch only what changed, and must not corrupt a day.

A daily parquet is written whole — ``ParquetWriter`` opens the path and replaces
it — while the unit of change is a single slot. Re-onboarding one changed slot
used to rewrite its day from that slot alone:

    after first onboard : row groups = 2   slots in manifest = 2
    after re-onboard    : row groups = 1   slots in manifest = 3

The unchanged slot's data was destroyed, its slot-index entry still pointed at
row group 0 — which now held the *other* slot's data, so reading it returned
wrong values with no error — and the changed slot got a duplicate entry pointing
at a row group that no longer existed.

These tests pin the invariants that make partial re-onboarding safe.
"""

from __future__ import annotations

import sys

import pandas as pd
import pyarrow.parquet as pq
import pytest

from fluxit import run as fluxit_run
from fluxit.store import Store

# ---------------------------------------------------------------------------
# A minimal two-slot-per-day site
# ---------------------------------------------------------------------------

def _write_metadata(path):
    path.write_text(
        "[Site]\nlatitude = 48.476\nlongitude = 2.780\n"
        "sampling_frequency = 0.00111\nutc_offset = +00:00\n"
        "input_timestamp = utc\ninput_timestamp_reference = start\n\n"
        "[instrument.main]\nid = main\ntype = anemometer\nmodel = custom\npath_length = 125\nhpath_length = 110\nresponse_time = 20\n\n"
        "[profile.test]\nseparator = comma\nheader_rows = 0\n"
        "columns = U@main, V@main\nexpected_cols = 2\n\n"
        "[vid.U@main]\nsource_units = m/s\n\n[vid.V@main]\nsource_units = m/s\n\n"
        "[metadata.defaults]\nprofile_id = test\n", encoding="utf-8")


def _write_project(path, md, raw, out, store):
    path.write_text(
        "[project]\nid = TEST\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")


class _InlineFuture:
    def __init__(self, fn, *a, **k):
        try:
            self._r, self._e = fn(*a, **k), None
        except Exception as e:            # noqa: BLE001 — re-raised in result()
            self._r, self._e = None, e

    def result(self):
        if self._e:
            raise self._e
        return self._r


class _InlineExecutor:
    def __init__(self, *a, **k):
        init = k.get("initializer")
        if init:
            init(*k.get("initargs", ()))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, *a, **k):
        return _InlineFuture(fn, *a, **k)

    def map(self, fn, iterable):
        return [fn(x) for x in iterable]

    def shutdown(self, *a, **k):
        return None


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Two slots on 2025-01-01, plus the machinery to onboard them."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    (raw / "20250101_0000_test.csv").write_text("1,2\n3,4\n", encoding="utf-8")
    (raw / "20250101_0030_test.csv").write_text("5,6\n7,8\n", encoding="utf-8")
    md = tmp_path / "metadata.ini"; _write_metadata(md)
    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"
    _write_project(ini, md, raw, out, store_dir)

    monkeypatch.setattr(fluxit_run, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(fluxit_run, "as_completed", lambda f: f)

    def onboard():
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", "--project-settings", str(ini)])
        fluxit_run.main()

    return {"raw": raw, "store": store_dir, "onboard": onboard,
            "day": store_dir / "ec" / "data" / "2025-01-01.parquet"}


def _row_groups(day) -> int:
    pf = pq.ParquetFile(day)
    try:
        return pf.metadata.num_row_groups
    finally:
        pf.close()


def _slots(store_dir, date="2025-01-01"):
    return [s for s in Store.open(store_dir).manifest.file_index
            if s.date_str == date]


# ---------------------------------------------------------------------------

def test_first_onboard_writes_each_file_as_its_chunks(site):
    # Two samples in a half-hour file: one in its first 5-minute chunk, one in
    # its fourth. The index stays one entry per FILE; the chunks are implicit.
    site["onboard"]()
    files = _slots(site["store"])
    assert len(files) == 2
    assert [f.chunk_rows for f in files] == [[1, 0, 0, 1], [1, 0, 0, 1]]
    assert _row_groups(site["day"]) == sum(f.n_row_groups for f in files) == 4


def test_changing_one_slot_preserves_the_others(site):
    """The regression: the unchanged slot kept its own data."""
    site["onboard"]()
    before = Store.open(site["store"])
    kept = before.read_file(_slots(site["store"])[0]).to_dict("list")

    (site["raw"] / "20250101_0030_test.csv").write_text("9,9\n9,9\n", encoding="utf-8")
    site["onboard"]()

    after = Store.open(site["store"])
    first, second = _slots(site["store"])
    assert _row_groups(site["day"]) == 4
    assert after.read_file(first).to_dict("list") == kept
    assert after.read_file(second)["U@main"].tolist() == [9.0, 9.0]


def test_the_slot_index_is_replaced_not_appended(site):
    site["onboard"]()
    (site["raw"] / "20250101_0030_test.csv").write_text("9,9\n9,9\n", encoding="utf-8")
    site["onboard"]()

    slots = _slots(site["store"])
    assert len(slots) == 2, "a re-onboarded slot must replace its entry"
    assert len({s.timestamp for s in slots}) == 2, "duplicate timestamps"
    # each file's chunks are consecutive row groups, the files in time order
    assert sorted(s.row_group for s in slots) == [0, 2]


def test_every_slot_index_entry_still_resolves(site):
    """A dangling row_group reads back empty — or, worse, another slot's data."""
    site["onboard"]()
    (site["raw"] / "20250101_0030_test.csv").write_text("9,9\n9,9\n", encoding="utf-8")
    site["onboard"]()

    store = Store.open(site["store"])
    n = _row_groups(site["day"])
    for s in _slots(site["store"]):
        assert s.row_group < n, f"{s.source_file} points past the end of the day"
        assert not store.read_file(s).empty


def test_row_groups_are_ordered_by_timestamp(site):
    site["onboard"]()
    (site["raw"] / "20250101_0000_test.csv").write_text("7,7\n7,7\n", encoding="utf-8")
    site["onboard"]()

    slots = sorted(_slots(site["store"]), key=lambda s: s.row_group)
    assert [s.timestamp for s in slots] == sorted(s.timestamp for s in slots)


def test_reonboarding_with_nothing_changed_is_stable(site):
    site["onboard"]()
    a = Store.open(site["store"])
    frames_a = a.read_day_files(_slots(site["store"]))
    site["onboard"]()
    b = Store.open(site["store"])
    frames_b = b.read_day_files(_slots(site["store"]))

    assert len(frames_a) == len(frames_b) == 2
    for x, y in zip(frames_a, frames_b):
        pd.testing.assert_frame_equal(x, y)
    assert len(_slots(site["store"])) == 2


def test_adding_a_new_day_leaves_the_existing_day_untouched(site):
    site["onboard"]()
    before = Store.open(site["store"]).read_day_files(_slots(site["store"]))

    (site["raw"] / "20250102_0000_test.csv").write_text("5,5\n5,5\n", encoding="utf-8")
    site["onboard"]()

    after = Store.open(site["store"]).read_day_files(_slots(site["store"]))
    assert len(after) == len(before)
    for x, y in zip(before, after):
        pd.testing.assert_frame_equal(x, y)
    assert (site["store"] / "ec" / "data" / "2025-01-02.parquet").exists()

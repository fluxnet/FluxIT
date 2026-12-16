"""The user-correction override layer (Model 2 of the metadata design).

The pair (base INI + changes CSV) can be machine-scraped (e.g. from .ghg
archives) and regenerated at will; user corrections live in a SEPARATE
override changes-file applied with precedence. The layering contract:

  * before an override row's effective time, base + changes resolve as ever;
  * from that time onward the override value shadows the base AND every
    change-log row for that key — including change rows with LATER
    timestamps — until a later override row for the same key;
  * an absent/empty override layer is a provable no-op.

Overrides flow through the same resolution (``md_effective_at``) that
onboarding's drift detection diffs row-by-row, so adding one invalidates
exactly the slots it affects.
"""

from __future__ import annotations

import sys

import pytest

from fluxit import run as fluxit_run
from fluxit.metadata import (
    build_md_index, md_effective_at, timeline_state_times,
)
from fluxit.metadata_validation import validate_md_index
from fluxit.store import Store

BASE = {"flat": {"Site.canopy_height": "1.0",
                 "instrument.A.height": "2.0",
                 "Site.name": "X"}}


def test_before_the_override_time_nothing_changes():
    idx = build_md_index(BASE, [], overrides=[(1000, {"instrument.A.height": "3.5"})])
    assert md_effective_at(idx, 999)["instrument.A.height"] == "2.0"
    assert md_effective_at(idx, 1000)["instrument.A.height"] == "3.5"


def test_override_shadows_a_later_change_row():
    """The defining Model-2 semantic: a re-scrape adding a change AFTER the
    user's correction must not resurrect the wrong value."""
    idx = build_md_index(
        BASE,
        [(2000, {"instrument.A.height": "2.9"})],       # scraped, later
        overrides=[(1000, {"instrument.A.height": "3.5"})])  # user, earlier
    assert md_effective_at(idx, 1500)["instrument.A.height"] == "3.5"
    assert md_effective_at(idx, 2500)["instrument.A.height"] == "3.5"


def test_latest_override_row_wins():
    idx = build_md_index(BASE, [], overrides=[
        (1000, {"Site.canopy_height": "0.5"}),
        (3000, {"Site.canopy_height": "0.8"})])
    assert md_effective_at(idx, 2000)["Site.canopy_height"] == "0.5"
    assert md_effective_at(idx, 3000)["Site.canopy_height"] == "0.8"


def test_override_can_introduce_a_new_key():
    idx = build_md_index(BASE, [], overrides=[(1000, {"Site.utc_offset": "+01:00"})])
    assert "Site.utc_offset" not in md_effective_at(idx, 500)
    assert md_effective_at(idx, 1000)["Site.utc_offset"] == "+01:00"


def test_unrelated_keys_pass_through_both_layers():
    idx = build_md_index(
        BASE,
        [(2000, {"Site.canopy_height": "1.2"})],
        overrides=[(1000, {"instrument.A.height": "3.5"})])
    r = md_effective_at(idx, 2500)
    assert r["Site.canopy_height"] == "1.2"     # change still applies
    assert r["instrument.A.height"] == "3.5"    # override applies
    assert r["Site.name"] == "X"                # base untouched


def test_empty_override_layer_is_a_noop():
    a = build_md_index(BASE, [(2000, {"Site.canopy_height": "1.2"})])
    b = build_md_index(BASE, [(2000, {"Site.canopy_height": "1.2"})],
                       overrides=[])
    for ts in (0, 1999, 2000, 5000):
        assert md_effective_at(a, ts) == md_effective_at(b, ts)


def test_an_index_built_without_the_override_field_still_resolves():
    """Pre-override md_index dicts (e.g. pickled by an older caller) work."""
    idx = {"base": BASE, "changes": [], "times": [], "types": {}}
    assert md_effective_at(idx, 1000)["Site.name"] == "X"


def test_state_times_are_the_union_of_both_layers():
    idx = build_md_index(
        BASE, [(2000, {"Site.canopy_height": "1.2"})],
        overrides=[(1000, {"instrument.A.height": "3.5"})])
    assert timeline_state_times(idx) == [1000, 2000]


def test_validation_enumerates_override_states():
    base = {"flat": {
        "Site.latitude": "50.0", "Site.longitude": "8.0",
        "Site.sampling_frequency": "10",
        "instrument.A.id": "sonic", "instrument.A.type": "anemometer",
        "instrument.A.model": "custom",
        "profile.p1.separator": "comma", "profile.p1.header_rows": "0",
        "profile.p1.columns": "U@A, V@A", "profile.p1.expected_cols": "2",
        "vid.U@A.source_units": "m/s", "vid.V@A.source_units": "m/s",
        "metadata.defaults.profile_id": "p1",
    }}
    idx = build_md_index(base, [],
                         overrides=[(1000, {"instrument.A.height": "3.5"})])
    report = validate_md_index(idx)
    assert report.n_states == 2, "base + one override state"
    assert any("(override)" in s for f in report.findings for s in f.states) \
        or any("override" in f.subject for f in report.findings), \
        "override states should be labelled in the report"


# ---------------------------------------------------------------------------
# End to end: an override invalidates exactly the slots it affects
# ---------------------------------------------------------------------------

def _write_metadata(path):
    path.write_text(
        "[Site]\nlatitude = 48.476\nlongitude = 2.780\n"
        "sampling_frequency = 0.00111\nutc_offset = +00:00\n"
        "input_timestamp = utc\ninput_timestamp_reference = start\n\n"
        "[instrument.main]\nid = main\ntype = anemometer\nmodel = custom\n"
        "path_length = 125\nhpath_length = 110\nresponse_time = 20\n"
        "height = 2.0\n\n"
        "[profile.test]\nseparator = comma\nheader_rows = 0\n"
        "columns = U@main, V@main\nexpected_cols = 2\n\n"
        "[vid.U@main]\nsource_units = m/s\n\n[vid.V@main]\nsource_units = m/s\n\n"
        "[metadata.defaults]\nprofile_id = test\n", encoding="utf-8")


def _write_project(path, md, raw, out, store, overrides=None, changes=None):
    ov = (f"overrides.path = {overrides}\noverrides.format = long\n"
          if overrides else "")
    if changes:
        ov += f"changes.path = {changes}\nchanges.format = long\n"
    path.write_text(
        "[project]\nid = TEST\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n{ov}\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")


def test_an_override_invalidates_only_the_slots_it_affects(tmp_path, monkeypatch, caplog):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    (raw / "20250101_0000_test.csv").write_text("1,2\n3,4\n", encoding="utf-8")
    (raw / "20250101_0030_test.csv").write_text("5,6\n7,8\n", encoding="utf-8")
    (raw / "20250101_0100_test.csv").write_text("9,1\n2,3\n", encoding="utf-8")
    md = tmp_path / "metadata.ini"; _write_metadata(md)
    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"
    _write_project(ini, md, raw, out, store_dir)

    def onboard():
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", "--project-settings", str(ini)])
        fluxit_run.main()

    onboard()
    assert len(Store.open(store_dir).manifest.file_index) == 3

    # User corrects the instrument height from 00:30 UTC onward.
    ov = tmp_path / "overrides.csv"
    ov.write_text("timestamp_utc,key,value\n"
                  "2025-01-01T00:30:00Z,instrument.main.height,3.5\n",
                  encoding="utf-8")
    _write_project(ini, md, raw, out, store_dir, overrides=ov)

    caplog.clear()
    with caplog.at_level("INFO"):
        onboard()
    # Slots at 00:30 and 01:00 are re-read under the corrected metadata;
    # the 00:00 slot is untouched.
    assert "2 unchanged but re-read under new metadata (1 skipped)" in caplog.text

    # And the store's materialized timeline now carries the corrected value.
    store = Store.open(store_dir)
    import pandas as pd
    tl = pd.read_parquet(store.metadata_timeline_path)
    tl = tl.sort_values("timestamp_utc").reset_index(drop=True)
    heights = tl["instrument.main.height"].astype(float).tolist()
    assert heights == [2.0, 3.5, 3.5]


def test_a_release_row_hands_the_key_back_to_the_change_log(tmp_path, monkeypatch):
    """Override from 00:00, released at 01:00; the log changed the height at
    00:30, while the override held. The store's timeline: the override, the
    override, then the log's value."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    for name, body in (("0000", "1,2\n3,4\n"), ("0030", "5,6\n7,8\n"),
                       ("0100", "9,1\n2,3\n")):
        (raw / f"20250101_{name}_test.csv").write_text(body, encoding="utf-8")
    md = tmp_path / "metadata.ini"; _write_metadata(md)
    ch = tmp_path / "changes.csv"
    ch.write_text("timestamp_utc,key,value\n"
                  "2025-01-01T00:30:00Z,instrument.main.height,2.5\n", encoding="utf-8")
    ov = tmp_path / "overrides.csv"
    ov.write_text("timestamp_utc,key,value\n"
                  "2025-01-01T00:00:00Z,instrument.main.height,3.5\n"
                  "2025-01-01T01:00:00Z,instrument.main.height,RELEASE\n",
                  encoding="utf-8")
    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"
    _write_project(ini, md, raw, out, store_dir, overrides=ov, changes=ch)
    monkeypatch.setattr(sys, "argv",
                        ["python", "onboard", "--project-settings", str(ini)])
    fluxit_run.main()

    import pandas as pd
    tl = pd.read_parquet(Store.open(store_dir).metadata_timeline_path)
    tl = tl.sort_values("timestamp_utc").reset_index(drop=True)
    assert tl["instrument.main.height"].astype(float).tolist() == [3.5, 3.5, 2.5]


def test_a_whole_record_override_can_clear_a_base_state_error():
    """An override dated at the epoch means "this was always wrong".

    The synthetic "base" state is the metadata just before the first
    transition. When that transition is the epoch, the base covers only
    t < 1970 -- a period no eddy-covariance record occupies. Validating it
    anyway reported errors against a state no slot could resolve to, which
    made a whole-record correction unable to clear the very error it was
    written to fix. Found end-to-end: a scraped GHG timeline whose EddyPro
    model string is not in fluxit's registry could not be onboarded at all.
    """
    from fluxit.metadata import build_md_index, md_effective_at
    from fluxit.metadata_validation import validate_md_index

    base = {"flat": {
        "Site.name": "X", "Site.latitude": "50.2", "Site.longitude": "8.6",
        "instrument.A.id": "sonic", "instrument.A.type": "anemometer",
        "instrument.A.model": "usoni3_cage_mp",     # not in the registry
    }}
    unfixed = validate_md_index(build_md_index(base, []))
    assert any(f.code == "instrument-model-unknown" for f in unfixed.errors)

    fixed = validate_md_index(build_md_index(
        base, [], overrides=[(0, {"instrument.A.model": "custom"})]))
    assert not any(f.code == "instrument-model-unknown" for f in fixed.errors)


def test_a_dated_override_still_leaves_the_earlier_state_validated():
    """The narrow fix must not stop validating states that DO hold data."""
    import pandas as pd

    from fluxit.metadata import build_md_index
    from fluxit.metadata_validation import validate_md_index

    base = {"flat": {
        "Site.name": "X", "Site.latitude": "50.2", "Site.longitude": "8.6",
        "instrument.A.id": "sonic", "instrument.A.type": "anemometer",
        "instrument.A.model": "usoni3_cage_mp",
    }}
    later = int(pd.Timestamp("2020-01-01", tz="UTC").value // 10 ** 9)
    report = validate_md_index(build_md_index(
        base, [], overrides=[(later, {"instrument.A.model": "custom"})]))
    assert any(f.code == "instrument-model-unknown" for f in report.errors), (
        "data before the correction still runs under the bad model")

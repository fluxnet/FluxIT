"""Editing the metadata must invalidate the slots it changes — and only those.

A raw file is skipped on re-onboard when its content hash is unchanged. That is
right as far as it goes, but what the store holds is not the raw file: it is
the raw file *interpreted* through the metadata, with units harmonized,
calibrations applied and columns named from the acquisition profile. Change a
source unit and every already-onboarded file is byte-identical, so every one of
them was skipped, and the store kept values derived under metadata that no
longer existed anywhere. Nothing said so.

Invalidation is decided by diffing the **resolved** metadata timeline, one row
per slot, rather than by hashing the metadata INI. Hashing the file would
invalidate the whole store for a comment edit, or for a change dated outside
the record; the timeline diff names exactly the slots whose interpretation
moved, which is what makes "I corrected January and added February" cost
January.
"""

from __future__ import annotations

import hashlib
import sys

import pytest

from fluxit import run as fluxit_run
from fluxit.store import Store


_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = {north_offset}
wformat = uvw
wref = spar

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A
expected_cols = 4

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = {t_units}

[metadata.defaults]
profile_id = v1
"""


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"

    def add_slot(stamp):
        (raw / f"{stamp}_test.csv").write_text(
            "\n".join("1.0,0.1,0.05,18.0" for _ in range(200)) + "\n",
            encoding="utf-8")

    def write_md(t_units="degC", north_offset="0"):
        md.write_text(_MD.format(t_units=t_units, north_offset=north_offset),
                      encoding="utf-8")

    def write_project(changes=None):
        chg = f"changes.path = {changes}\nchanges.format = long\n" if changes else ""
        ini.write_text(
            "[project]\nid = DRIFT\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n{chg}\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
            f"store_dir = {store_dir}\n\n"
            "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n"
            "[units]\nenabled = true\n\n"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
            encoding="utf-8")

    def cli(*argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    write_md()
    write_project()
    for stamp in ("20250101_0000", "20250101_0030",
                  "20250101_0100", "20250101_0130"):
        add_slot(stamp)

    return {"tmp": tmp_path, "raw": raw, "store": store_dir, "cli": cli,
            "write_md": write_md, "write_project": write_project,
            "add_slot": add_slot}


def _t_values(store_dir):
    """T_SONIC@A[0] for every slot, keyed by timestamp."""
    store = Store.open(store_dir)
    return {s.timestamp: float(store.read_file(s)["T_SONIC@A"].iloc[0])
            for s in store.manifest.file_index}


def _day_hashes(store_dir):
    return {p.name: hashlib.sha1(p.read_bytes()).hexdigest()
            for p in sorted(Store(store_dir).data_dir.glob("*.parquet"))}


def _log(caplog):
    return "\n".join(r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------

def test_unchanged_metadata_skips_unchanged_files(site, caplog):
    site["cli"]("onboard", "ec")
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("onboard", "ec")
    assert "Nothing to onboard: 4 file(s)" in _log(caplog), _log(caplog)


def test_a_changed_source_unit_reaches_the_stored_values(site):
    """The silent case: files byte-identical, stored values wrong."""
    site["cli"]("onboard", "ec")
    before = _t_values(site["store"])
    assert all(v == pytest.approx(291.15, abs=1e-6) for v in before.values()), \
        before  # 18 degC → K

    site["write_md"](t_units="K")
    site["cli"]("onboard", "ec")

    after = _t_values(site["store"])
    assert set(after) == set(before)
    assert all(v == pytest.approx(18.0, abs=1e-9) for v in after.values()), after


def test_drift_settles_after_one_re_onboard(site, caplog):
    site["cli"]("onboard", "ec")
    site["write_md"](t_units="K")
    site["cli"]("onboard", "ec")

    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("onboard", "ec")
    msg = _log(caplog)
    assert "Metadata changed" not in msg, msg
    assert "Nothing to onboard: 4 file(s)" in msg, msg


def test_the_stored_timeline_is_rewritten_not_only_extended(site):
    site["cli"]("onboard", "ec")
    site["write_md"](north_offset="90")
    site["cli"]("onboard", "ec")

    tl = Store.open(site["store"]).read_metadata_timeline()
    col = "instrument.A.north_offset"
    assert set(tl[col].astype(float)) == {90.0}, sorted(set(tl[col]))


def test_provenance_is_refreshed(site):
    site["cli"]("onboard", "ec")
    prov = Store(site["store"]).provenance_dir / "metadata.ini"
    first = hashlib.sha1(prov.read_bytes()).hexdigest()

    site["write_md"](t_units="K")
    site["cli"]("onboard", "ec")
    assert hashlib.sha1(prov.read_bytes()).hexdigest() != first, \
        "a stale provenance copy looks authoritative and is not"


def test_metadata_that_does_not_reach_the_data_leaves_it_byte_identical(site):
    """north_offset is a rotation input; onboarding only formats.

    The slots are re-read, conservatively — invalidation is decided on the
    resolved metadata as a whole, not on a guess about which keys matter — but
    what lands on disk is unchanged.
    """
    site["cli"]("onboard", "ec")
    before = _day_hashes(site["store"])

    site["write_md"](north_offset="90")
    site["cli"]("onboard", "ec")

    assert _day_hashes(site["store"]) == before


def test_only_the_slots_after_a_mid_record_change_are_invalidated(site, caplog):
    """"I corrected January and added February" must cost January, not both."""
    site["cli"]("onboard", "ec")
    before = _t_values(site["store"])

    changes = site["tmp"] / "changes.csv"
    changes.write_text("timestamp_utc,key,value\n"
                       "2025-01-01T01:00:00Z,vid.T_SONIC@A.source_units,K\n",
                       encoding="utf-8")
    site["write_project"](changes=changes)

    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("onboard", "ec")
    assert "Metadata changed for 2 of 4" in _log(caplog), _log(caplog)

    after = _t_values(site["store"])
    early = [ts for ts in sorted(after)][:2]
    late = [ts for ts in sorted(after)][2:]
    for ts in early:
        assert after[ts] == before[ts], "an unaffected slot was rewritten"
    for ts in late:
        assert after[ts] == pytest.approx(18.0, abs=1e-9), after


def test_new_slots_and_drifted_slots_are_handled_in_one_pass(site, caplog):
    site["cli"]("onboard", "ec")
    site["add_slot"]("20250101_0200")
    site["write_md"](t_units="K")

    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("onboard", "ec")
    msg = _log(caplog)
    assert "1 new" in msg and "4 unchanged but re-read" in msg, msg

    values = _t_values(site["store"])
    assert len(values) == 5
    assert all(v == pytest.approx(18.0, abs=1e-9) for v in values.values())


# ── The timeline and its signatures, built a column at a time ─────────────
#
# Both used to be built a row at a time: every timestamp resolved on its own
# and every signature joined in Python. The faster forms must give exactly
# what the row-wise forms gave, or every store reads as drifted.

def _rowwise_timeline(md_index, timestamps):
    """The timeline as it was built before fluxit-072: one resolution per
    timestamp."""
    import pandas as pd

    from fluxit.metadata import assemble_metadata

    rows = []
    for ts in sorted(set(timestamps)):
        md_flat, _ = assemble_metadata(md_index, ts)
        md_flat["timestamp_utc"] = ts
        rows.append(md_flat)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df[["timestamp_utc"] + [c for c in df.columns if c != "timestamp_utc"]]


def _awkward_index():
    """Keys that appear late, change kind, are overridden and released, and
    one that is typed."""
    from fluxit.metadata import build_md_index

    base = {"flat": {"Site.altitude": "100", "Site.canopy_height": 1.0,
                     "instrument.A.model": "irgason", "Site.note": "a"}}
    changes = [
        (1000, {"Site.canopy_height": 1.5, "Site.new_key": "x"}),
        (2000, {"Site.note": 3.0, "instrument.A.model": "csat3b"}),
        (3000, {"Site.canopy_height": -0.0}),
        (4000, {"Site.canopy_height": 0.0, "Site.note": "a"}),
    ]
    overrides = [(1500, {"Site.canopy_height": 9.0}),
                 (2500, {"Site.canopy_height": "RELEASE"})]
    return build_md_index(base, changes, {"Site": {"altitude": "float"}},
                          overrides)


def test_the_timeline_equals_the_row_wise_one():
    import pandas as pd

    from fluxit.onboard import materialize_metadata_timeline

    md_index = _awkward_index()
    stamps = list(range(0, 5000, 100)) + [700, 700, 2400]
    want = _rowwise_timeline(md_index, stamps)
    got = materialize_metadata_timeline(md_index, stamps)
    assert list(got.columns) == list(want.columns)
    assert list(got.dtypes.astype(str)) == list(want.dtypes.astype(str))
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    for col in want.columns:
        assert ([(type(v), repr(v)) for v in got[col]]
                == [(type(v), repr(v)) for v in want[col]]), col
    assert materialize_metadata_timeline(md_index, []).empty


def test_the_signatures_equal_the_row_wise_join():
    import pandas as pd

    from fluxit.onboard import _ABSENT, _timeline_signatures

    df = pd.DataFrame({
        "timestamp_utc": [10, 20, 30, 40],
        "b.text": ["x", None, "", "y"],
        "a.number": [1.0, float("nan"), -0.0, 2.5],
        "c.mixed": [1, "1", None, 1.5],
        "d.flag": [True, False, True, True],
    })
    cols = sorted(c for c in df.columns if c != "timestamp_utc")
    want_body = (df[cols].astype("string").fillna(_ABSENT)
                 .agg("\x1f".join, axis=1))
    want = {int(t): s for t, s in zip(df["timestamp_utc"], want_body)}
    got = _timeline_signatures(df)
    assert got == want
    assert all(type(s) is str for s in got.values())

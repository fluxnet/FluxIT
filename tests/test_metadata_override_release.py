"""The release row of the override layer.

An override row whose value is ``RELEASE`` (any case) ends the override of
its key: from its time the key resolves from base + changes again, as if no
override had been set — including change rows dated while the override held.
A file without the word resolves exactly as before; the property test below
holds the new resolution to the old one, value, type and key order.
"""

from __future__ import annotations

import bisect
import pathlib
import random

from fluxit.metadata import (
    _apply_types,
    build_md_index,
    is_override_release,
    load_metadata_base_ini,
    load_metadata_changes,
    load_metadata_types,
    md_effective_at,
    timeline_transitions,
)
from fluxit.validate_metadata import validate_pair

H = "instrument.A.height"
BASE = {"flat": {"Site.canopy_height": "1.0", H: "2.0", "Site.name": "X"}}
T1, T_MID, T2, T_LATE = 1000, 1500, 3000, 4000

REFERENCE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "metadata"


def _index(overrides, changes=None):
    return build_md_index(
        BASE,
        changes if changes is not None else [(T_MID, {H: "2.5"}), (T_LATE, {H: "2.9"})],
        overrides=overrides)


# ---------------------------------------------------------------------------
# The semantic
# ---------------------------------------------------------------------------

def test_override_holds_between_t1_and_t2_and_the_log_resolves_after():
    idx = _index([(T1, {H: "3.5"}), (T2, {H: "RELEASE"})])
    assert md_effective_at(idx, T1 - 1)[H] == "2.0"          # base, before t1
    assert md_effective_at(idx, T1)[H] == "3.5"              # override from t1
    assert md_effective_at(idx, T_MID)[H] == "3.5"           # shadows the change
    assert md_effective_at(idx, T2 - 1)[H] == "3.5"
    # the change dated between t1 and t2 takes effect at the release
    assert md_effective_at(idx, T2)[H] == "2.5"
    # and every later change at its own time
    assert md_effective_at(idx, T_LATE)[H] == "2.9"


def test_release_resolves_like_no_override_at_all_from_its_time():
    released = _index([(T1, {H: "3.5"}), (T2, {H: "release"})])
    never = _index([])
    for ts in (T2, T2 + 1, T_LATE - 1, T_LATE, 10_000):
        assert md_effective_at(released, ts) == md_effective_at(never, ts)


def test_the_token_is_case_insensitive_and_stripped():
    for word in ("RELEASE", "release", " Release ", "rElEaSe"):
        assert is_override_release(word)
        idx = _index([(T1, {H: "3.5"}), (T2, {H: word})])
        assert md_effective_at(idx, T2)[H] == "2.5"
    for other in ("released", "RELEASE_", "", None, 3.5):
        assert not is_override_release(other)


def test_a_release_without_an_override_in_force_changes_nothing():
    idx = _index([(T2, {H: "RELEASE"})])
    never = _index([])
    for ts in (0, T1, T_MID, T2, T_LATE):
        assert md_effective_at(idx, ts) == md_effective_at(never, ts)


def test_a_released_key_the_files_never_had_is_gone_again():
    idx = _index([(T1, {"Site.utc_offset": "+01:00"}),
                  (T2, {"Site.utc_offset": "RELEASE"})])
    assert md_effective_at(idx, T1)["Site.utc_offset"] == "+01:00"
    assert "Site.utc_offset" not in md_effective_at(idx, T2)


def test_an_override_after_a_release_holds_again():
    idx = _index([(T1, {H: "3.5"}), (T2, {H: "RELEASE"}), (T_LATE + 500, {H: "4.0"})])
    assert md_effective_at(idx, T_LATE)[H] == "2.9"
    assert md_effective_at(idx, T_LATE + 500)[H] == "4.0"


def test_a_release_lets_go_of_its_key_only():
    idx = _index([(T1, {H: "3.5", "Site.canopy_height": "0.5"}),
                  (T2, {H: "RELEASE"})])
    r = md_effective_at(idx, T2)
    assert r[H] == "2.5"
    assert r["Site.canopy_height"] == "0.5"


def test_the_transition_at_a_release_is_not_a_correction():
    idx = _index([(T1, {H: "3.5"}), (T2, {H: "RELEASE"})])
    tr = {(t.ts_utc, t.key): t for t in timeline_transitions(idx)}
    assert tr[(T1, H)].corrected and tr[(T1, H)].new == "3.5"
    at_release = tr[(T2, H)]
    assert (at_release.old, at_release.new, at_release.corrected) == ("3.5", "2.5", False)
    assert (T_MID, H) not in tr          # shadowed while the override held
    assert tr[(T_LATE, H)].new == "2.9"


# ---------------------------------------------------------------------------
# Without the token: today's resolution, exactly
# ---------------------------------------------------------------------------

def _md_effective_at_before_the_release_row(md_index: dict, ts_utc: int) -> dict:
    """``md_effective_at`` as it was before the release row (fluxit f48f4c4)."""
    base = md_index["base"]["flat"].copy()
    changes, times = md_index["changes"], md_index["times"]
    if times:
        i = bisect.bisect_right(times, ts_utc)
        for j in range(i):
            for k, v in changes[j][1].items():
                base[k] = v
    overrides = md_index.get("overrides") or []
    if overrides:
        o_times = md_index.get("override_times") or [t for (t, _) in overrides]
        i = bisect.bisect_right(o_times, ts_utc)
        for j in range(i):
            for k, v in overrides[j][1].items():
                base[k] = v
    return _apply_types(base, md_index.get("types") or {})


def test_without_the_token_resolution_is_identical_to_before():
    """Random layers, every boundary: same values, same types, same key order."""
    rng = random.Random(46)
    keys = [H, "Site.canopy_height", "Site.name", "Site.new_key", "vid.U@A.source_units"]
    values = ["1.5", 2.25, 3, "m/s", "cm/s", True]
    types_map = load_metadata_types(None, REFERENCE)
    for _ in range(200):
        def layer(n):
            rows = [(rng.randrange(0, 5000),
                     {k: rng.choice(values) for k in rng.sample(keys, rng.randint(1, 3))})
                    for _ in range(n)]
            return sorted(rows, key=lambda r: r[0])
        idx = build_md_index(BASE, layer(rng.randint(0, 6)), types_map=types_map,
                             overrides=layer(rng.randint(0, 6)))
        probes = sorted({0, 5000} | set(idx["times"]) | set(idx["override_times"])
                        | {t - 1 for t in idx["times"] + idx["override_times"]})
        for ts in probes:
            new = md_effective_at(idx, ts)
            old = _md_effective_at_before_the_release_row(idx, ts)
            assert repr(list(new.items())) == repr(list(old.items()))


def test_the_reference_overrides_resolve_as_before():
    base = load_metadata_base_ini(str(REFERENCE / "metadata_reference.ini"))
    changes = load_metadata_changes("changes_reference_long.csv", REFERENCE, "long")
    overrides = load_metadata_changes("overrides_reference.csv", REFERENCE, "long")
    types_map = load_metadata_types(None, REFERENCE)
    idx = build_md_index(base, changes, types_map, overrides=overrides)
    probes = sorted(set(idx["times"]) | set(idx["override_times"]))
    for ts in [probes[0] - 1, *probes, probes[-1] + 86_400]:
        assert repr(list(md_effective_at(idx, ts).items())) == repr(
            list(_md_effective_at_before_the_release_row(idx, ts).items()))


# ---------------------------------------------------------------------------
# From the files
# ---------------------------------------------------------------------------

def _reference_pair():
    base = load_metadata_base_ini(str(REFERENCE / "metadata_reference.ini"))
    changes = load_metadata_changes("changes_reference_long.csv", REFERENCE, "long")
    return base, changes, load_metadata_types(None, REFERENCE)


def test_a_release_row_in_a_wide_file(tmp_path):
    """In the wide format the token shares a column with numbers; the types
    map still casts the override's value."""
    key = "instrument.A.north_offset"
    (tmp_path / "ov.csv").write_text(
        f"timestamp_utc,{key}\n2024-03-15T10:00:00Z,5\n2024-06-01T00:00:00Z,RELEASE\n",
        encoding="utf-8")
    base, changes, types_map = _reference_pair()
    overrides = load_metadata_changes("ov.csv", tmp_path, "wide")
    idx = build_md_index(base, changes, types_map, overrides=overrides)
    plain = build_md_index(base, changes, types_map)
    t1 = 1710496800                      # 2024-03-15T10:00:00Z
    t2 = 1717200000                      # 2024-06-01T00:00:00Z
    assert md_effective_at(idx, t1)[key] == 5.0
    assert md_effective_at(idx, t2 - 1)[key] == 5.0
    assert md_effective_at(idx, t2) == md_effective_at(plain, t2)


def test_a_release_row_in_a_long_file(tmp_path):
    key = "instrument.A.north_offset"
    (tmp_path / "ov.csv").write_text(
        "timestamp_utc,key,value\n"
        f"2024-03-15T10:00:00Z,{key},5\n2024-06-01T00:00:00Z,{key},release\n",
        encoding="utf-8")
    base, changes, types_map = _reference_pair()
    idx = build_md_index(base, changes, types_map,
                         overrides=load_metadata_changes("ov.csv", tmp_path, "long"))
    plain = build_md_index(base, changes, types_map)
    assert md_effective_at(idx, 1717199999)[key] == 5.0
    assert md_effective_at(idx, 1717200000) == md_effective_at(plain, 1717200000)


def test_validation_accepts_a_release_on_a_typed_key(tmp_path):
    ov = tmp_path / "ov.csv"
    ov.write_text("timestamp_utc,key,value\n"
                  "2024-03-15T10:00:00Z,instrument.A.north_offset,5\n"
                  "2024-06-01T00:00:00Z,instrument.A.north_offset,RELEASE\n",
                  encoding="utf-8")
    report = validate_pair(REFERENCE / "metadata_reference.ini",
                           REFERENCE / "changes_reference_long.csv", "long",
                           ov, "long")
    codes = {f.code for f in report.findings}
    assert "value-type" not in codes
    assert "release-outside-overrides" not in codes


def test_validation_warns_about_the_token_in_the_change_log(tmp_path):
    ch = tmp_path / "changes.csv"
    ch.write_text("timestamp_utc,key,value\n"
                  "2024-06-01T00:00:00Z,instrument.A.north_offset,RELEASE\n",
                  encoding="utf-8")
    report = validate_pair(REFERENCE / "metadata_reference.ini", ch, "long")
    found = [f for f in report.findings if f.code == "release-outside-overrides"]
    assert len(found) == 1 and found[0].level == "warning"
    # there it is a literal, so the type check still applies
    assert any(f.code == "value-type" for f in report.findings)

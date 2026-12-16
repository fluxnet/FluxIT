"""``timeline_transitions``: the resolved timeline's changes, as the engine
sees them.

A UI renders this list as the metadata changelog, so it must honour the
override layer's precedence exactly as ``md_effective_at`` does rather than
re-diff the raw change rows: a change row shadowed by an override is not a
change the engine ever applies, and must not be shown as one.
"""
from __future__ import annotations

import random

from fluxit.metadata import (
    OVERRIDE_RELEASE_TOKEN,
    _same_value,
    build_md_index,
    md_effective_at,
    timeline_state_times,
    timeline_transitions,
)

BASE = {"flat": {"Site.canopy_height": "1.0",
                 "instrument.A.height": "2.0",
                 "Site.name": "X"}}


def _tuples(transitions):
    return [(t.ts_utc, t.key, t.old, t.new, t.corrected) for t in transitions]


def test_a_constant_timeline_has_no_transitions():
    assert timeline_transitions(build_md_index(BASE, [])) == []


def test_change_rows_diff_against_the_previous_state():
    # Wide rows restate every key; only what actually differs is a transition.
    idx = build_md_index(BASE, [
        (1000, {"Site.canopy_height": "1.5", "instrument.A.height": "2.0"}),
        (2000, {"Site.canopy_height": "1.5", "instrument.A.height": "2.5"}),
    ])
    assert _tuples(timeline_transitions(idx)) == [
        (1000, "Site.canopy_height", "1.0", "1.5", False),
        (2000, "instrument.A.height", "2.0", "2.5", False),
    ]


def test_a_key_appearing_later_has_no_old_value():
    idx = build_md_index(BASE, [(1000, {"instrument.B.model": "li7200"})])
    (t,) = timeline_transitions(idx)
    assert (t.key, t.old, t.new) == ("instrument.B.model", None, "li7200")


def test_an_override_is_a_corrected_transition_and_shadows_later_rows():
    idx = build_md_index(BASE, [(2000, {"instrument.A.height": "2.5"})],
                         overrides=[(1000, {"instrument.A.height": "3.0"})])
    # 2000 yields nothing: the engine still resolves 3.0 there.
    assert _tuples(timeline_transitions(idx)) == [
        (1000, "instrument.A.height", "2.0", "3.0", True),
    ]


def test_an_override_restating_the_resolved_value_is_not_a_transition():
    idx = build_md_index(BASE, [], overrides=[(1000, {"Site.name": "X"})])
    assert timeline_transitions(idx) == []


def test_ordered_by_time_then_key():
    idx = build_md_index(BASE, [
        (1000, {"instrument.A.height": "2.5", "Site.canopy_height": "1.5"}),
    ])
    assert [t.key for t in timeline_transitions(idx)] == [
        "Site.canopy_height", "instrument.A.height"]


def test_a_value_restated_with_another_type_is_not_a_transition():
    # The base INI keeps strings while the changes CSV parses numbers; a
    # wide row restating 2.0 for a base "2.0" changes nothing.
    idx = build_md_index(BASE, [(1000, {"instrument.A.height": 2.0})])
    assert timeline_transitions(idx) == []
    idx = build_md_index(BASE, [(1000, {"instrument.A.height": 2.5})])
    assert [(t.old, t.new) for t in timeline_transitions(idx)] == [("2.0", 2.5)]


def _full_state_diff(md_index):
    """The definition: resolve every state in full with ``md_effective_at``
    and diff consecutive states over all their keys."""
    times = timeline_state_times(md_index)
    if not times:
        return []
    corrected_at: dict = {}
    for t, row in md_index.get("overrides") or []:
        corrected_at.setdefault(t, set()).update(
            k for k, v in row.items() if v != OVERRIDE_RELEASE_TOKEN)
    out = []
    prev = md_effective_at(md_index, times[0] - 1)
    for t in times:
        cur = md_effective_at(md_index, t)
        for key in sorted(set(prev) | set(cur)):
            old, new = prev.get(key), cur.get(key)
            if not _same_value(old, new):
                out.append((t, key, repr(old), repr(new),
                            key in corrected_at.get(t, set())))
        prev = cur
    return out


def _random_index(rng):
    keys = ["Site.canopy_height", "Site.name", "instrument.A.height",
            "instrument.B.height", "instrument.B.model", "vid.CO2.rule", "bare"]
    values = ["1.0", "2.0", 2.0, 2.5, "3", 3, "yes", "off", "li7200", "x"]
    base = {"flat": {k: rng.choice(values) for k in keys[:4]}}

    def rows(n, release):
        out = []
        for _ in range(n):
            t = rng.choice(range(100, 2000, 100))
            row = {k: (OVERRIDE_RELEASE_TOKEN if release and rng.random() < 0.3
                       else rng.choice(values))
                   for k in rng.sample(keys, rng.randint(1, 4))}
            out.append((t, row))
        return sorted(out, key=lambda x: x[0])

    # Exact and wildcard sections, a bool and a cast that fails on "x".
    types = {"Site": {"canopy_height": "float"},
             "instrument.*": {"height": "float", "model": "str"},
             "vid.CO2": {"rule": "bool"}}
    return build_md_index(base, rows(rng.randint(0, 8), False),
                          types_map=rng.choice([types, {}]),
                          overrides=rows(rng.randint(0, 6), True))


def test_the_incremental_walk_equals_diffing_full_states():
    # Only the keys a state's rows name are compared; this is the same list
    # as diffing every key of fully resolved states, typing included.
    rng = random.Random(57)
    for _ in range(500):
        idx = _random_index(rng)
        got = [(t.ts_utc, t.key, repr(t.old), repr(t.new), t.corrected)
               for t in timeline_transitions(idx)]
        assert got == _full_state_diff(idx)

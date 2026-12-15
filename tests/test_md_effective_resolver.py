"""``md_effective_resolver`` is ``md_effective_at`` for many instants.

The pair's validation asks what is in force before every row of the change
log and of the overrides file (``check_log_file``); replaying the log from the
start for each row made that quadratic in the log's length. The resolver
applies only the rows between one instant and the next. Held here to
``md_effective_at``: the same values, the same types, the same key order, for
instants in time order, out of order and repeated.
"""

from __future__ import annotations

import random

from fluxit.metadata import build_md_index, md_effective_at, md_effective_resolver
from fluxit.validate_metadata import check_log_file

KEYS = ["Site.canopy_height", "instrument.A.height", "Site.utc_offset", "instrument.B.model",
        "instrument.C.height"]
TYPES = {"Site": {"canopy_height": "float"}, "instrument.*": {"height": "float"}}


def _random_index(rng: random.Random, typed: bool) -> dict:
    base = {"flat": {"Site.canopy_height": "1.0", "instrument.A.height": "2.0",
                     "Site.name": "X"}}

    def rows(n, release):
        out = []
        for _ in range(n):
            t = rng.choice([-10, 0, 100, 200, 200, 300, 450, 600, 900])
            delta = {}
            for k in rng.sample(KEYS, rng.randint(1, 3)):
                delta[k] = ("RELEASE" if release and rng.random() < 0.3
                            else rng.choice(["1.0", "2.5", 3.0, "+01:00", "li7200"]))
            out.append((t, delta))
        out.sort(key=lambda x: x[0])
        return out

    return build_md_index(base, rows(rng.randint(0, 8), False),
                          types_map=TYPES if typed else None,
                          overrides=rows(rng.randint(0, 6), True))


def _same(a: dict, b: dict) -> bool:
    return (list(a.items()) == list(b.items())
            and [type(v) for v in a.values()] == [type(v) for v in b.values()])


def test_the_resolver_resolves_as_md_effective_at_in_any_order():
    rng = random.Random(55)
    for case in range(300):
        idx = _random_index(rng, typed=case % 2 == 0)
        at = md_effective_resolver(idx)
        instants = [rng.choice([-11, -10, -1, 0, 99, 100, 199, 200, 250, 300, 450, 899, 900, 5000])
                    for _ in range(25)]
        if case % 3 == 0:
            instants.sort()
        for ts in instants:
            assert _same(at(ts), md_effective_at(idx, ts)), (case, ts)


def test_an_index_with_no_log_resolves_to_the_base():
    idx = build_md_index({"flat": {"Site.name": "X"}}, [])
    at = md_effective_resolver(idx)
    assert at(0) == md_effective_at(idx, 0) == {"Site.name": "X"}


def test_check_log_file_finds_the_same_no_ops_with_the_resolver(tmp_path):
    log = tmp_path / "changes.csv"
    log.write_text("timestamp_utc,instrument.A.height,Site.canopy_height\n"
                   "2024-01-01T00:00:00Z,2.0,\n"
                   "2024-01-02T00:00:00Z,2.5,1.0\n"
                   "2024-01-03T00:00:00Z,2.5,\n"
                   "2024-01-03T00:00:00Z,,1.5\n", encoding="utf-8")
    from fluxit.metadata import load_metadata_changes
    idx = build_md_index({"flat": {"instrument.A.height": "2.0", "Site.canopy_height": "1.0"}},
                         load_metadata_changes(log.name, tmp_path, "wide"))
    old = check_log_file(log, "wide", "changes", {}, in_force=lambda ts: md_effective_at(idx, ts))
    new = check_log_file(log, "wide", "changes", {}, in_force=md_effective_resolver(idx))
    assert new == old
    assert [(f.code, f.subject) for f in new if f.code == "change-noop"] == [
        ("change-noop", "changes row 2"), ("change-noop", "changes row 3"),
        ("change-noop", "changes row 4")]

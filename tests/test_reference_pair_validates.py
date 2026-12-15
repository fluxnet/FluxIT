"""The reference metadata pair -- the base that declares every key, its
change log in both formats, its overrides -- validates, and the two change
logs say the same thing.

``docs/metadata/metadata_reference.ini`` is covered by
``test_shipped_configs_validate.py`` as a base state. This test adds the
timeline: base + ``changes_reference_long.csv`` and base +
``changes_reference_wide.csv`` (+ ``overrides_reference.csv``) pass the strict
gate with no error, resolve to the same metadata at every instant, and carry
the transitions the files are documented to carry (docs/metadata/README.md).
"""

from __future__ import annotations

import pathlib

import pytest

from fluxit.metadata import (
    build_md_index,
    load_metadata_base_ini,
    load_metadata_changes,
    md_effective_at,
    timeline_state_times,
)
from fluxit.metadata_validation import validate_md_index

FOLDER = pathlib.Path(__file__).resolve().parents[1] / "docs" / "metadata"
BASE = FOLDER / "metadata_reference.ini"
LONG = FOLDER / "changes_reference_long.csv"
WIDE = FOLDER / "changes_reference_wide.csv"
OVERRIDES = FOLDER / "overrides_reference.csv"


def _norm(flat: dict) -> dict:
    """The two readers type untyped keys differently (the wide reader's
    cells are parsed by pandas, the long reader's value column is text);
    every consumer parses a number where it needs one, so compare as such."""
    out = {}
    for k, v in flat.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = str(v)
    return out


def _index(changes: pathlib.Path, fmt: str, overrides: bool = False):
    base = load_metadata_base_ini(str(BASE))
    rows = load_metadata_changes(changes.name, changes.parent, fmt)
    over = (load_metadata_changes(OVERRIDES.name, OVERRIDES.parent, "long")
            if overrides else [])
    return build_md_index(base, rows, overrides=over)


@pytest.mark.parametrize("changes,fmt", [(LONG, "long"), (WIDE, "wide")])
@pytest.mark.parametrize("overrides", [False, True])
def test_the_reference_pair_passes_the_gate(changes, fmt, overrides):
    report = validate_md_index(_index(changes, fmt, overrides))
    assert not report.errors, report.render()


def test_the_long_and_the_wide_log_say_the_same_thing():
    long_idx, wide_idx = _index(LONG, "long"), _index(WIDE, "wide")
    times = timeline_state_times(long_idx)
    assert times == timeline_state_times(wide_idx)
    assert len(times) == 5
    probes = [times[0] - 1] + [t + 1 for t in times]
    for t in probes:
        assert _norm(md_effective_at(long_idx, t)) == _norm(md_effective_at(wide_idx, t)), t


def test_the_documented_history_is_what_resolves():
    idx = _index(LONG, "long", overrides=True)

    def at(iso: str) -> dict:
        import pandas as pd
        return _norm(md_effective_at(idx, int(pd.Timestamp(iso, tz="UTC").timestamp())))

    before, after = at("2024-03-01T00:00:00Z"), at("2025-02-01T00:00:00Z")
    # The base is the earliest state; the rows move it forward.
    assert (before["instrument.A.height"], after["instrument.A.height"]) == (3.10, 3.60)
    assert (before["metadata.defaults.profile_id"], after["metadata.defaults.profile_id"]) \
        == ("reference_v1", "reference_v2")
    assert (before["instrument.A.model"], after["instrument.A.model"]) == ("csat3", "csat3b")
    assert (before["Site.sampling_frequency"], after["Site.sampling_frequency"]) == (20, 10)
    # A per-species nominal lag and a calibration curve are keys like any other.
    assert (before["instrument.B.physical_delay.CO2"], after["instrument.B.physical_delay.CO2"]) \
        == (290, 400)
    assert before["calibration.B.serial_number"] != after["calibration.B.serial_number"]
    # The overrides: an epoch-dated one is a base edit, a dated one shadows from its time.
    assert before["Site.longitude"] == after["Site.longitude"] == 8.654421
    assert (before["instrument.A.north_offset"], after["instrument.A.north_offset"]) == (0, 5)


def test_the_model_list_in_the_reference_is_the_registry():
    """The reference names every registry model, by role, in the comment
    block above [instrument.A]; the registry is the source of truth, so
    the list is checked against it rather than trusted."""
    import re
    from fluxit.instruments import registry_entries

    listed: dict[str, set[str]] = {}
    role = None
    for line in BASE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^;\s+(anemometer|gas_analyzer|integrated):\s+(.*)$", line)
        if m:
            role = m.group(1)
            listed.setdefault(role, set()).update(
                t.strip() for t in m.group(2).split(",") if t.strip())
            continue
        m = re.match(r"^;\s{10,}(\S.*)$", line)
        if m and role is not None:
            listed[role].update(t.strip() for t in m.group(1).split(",") if t.strip())
            continue
        role = None

    kinds = {"sa": "anemometer", "ga": "gas_analyzer", "integrated": "integrated"}
    registry: dict[str, set[str]] = {r: set() for r in kinds.values()}
    for e in registry_entries():
        registry[kinds[e.kind]].add(e.model)
    assert listed == registry

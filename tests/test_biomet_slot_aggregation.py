"""Biomet slot aggregation looks only at the records a slot can overlap.

Biomet is stored at its native cadence (one-minute records inside GHG
archives) and aggregated to flux slots at the start of every run, because the
slot length is a processing setting. The aggregation compared every record
with every slot, which grows with the square of the record. It now looks, per
slot, at the records that can overlap it, and must give exactly what the full
comparison gave.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from fluxit.biomet import _aggregate, _aggregate_to_slots
from fluxit.variables_taxonomy import get_biomet_aggregation_rule

COLUMNS = ["TA", "P", "WD", "SW_IN"]


def _every_record_against_every_slot(df, columns, start, end, slot_seconds):
    """The previous implementation, kept as the reference."""
    durations = end - start
    valid = durations > 0
    first = int((start[valid].min() // slot_seconds) * slot_seconds)
    last = int((end[valid].max() // slot_seconds) * slot_seconds)
    rules = {c: get_biomet_aggregation_rule(c) for c in columns}
    values = {c: df[c].to_numpy(dtype=float) for c in columns}
    dur = durations.astype(float)
    dur_safe = np.where(dur > 0, dur, np.nan)
    out = {}
    slot = first
    while slot <= last:
        overlap = (np.minimum(end, slot + slot_seconds) - np.maximum(start, slot)).astype(float)
        overlap = np.where(overlap > 0, overlap, 0.0)
        if overlap.sum() > 0:
            sum_w = overlap / dur_safe
            out[slot] = {c: _aggregate(values[c], sum_w if rules[c] == "sum" else overlap,
                                       rules[c]) for c in columns}
        slot += slot_seconds
    return out


def _frame(rng, n):
    df = pd.DataFrame({
        "TA": 280 + rng.standard_normal(n),
        "P": rng.random(n),
        "WD": rng.random(n) * 360,
        "SW_IN": np.where(rng.random(n) < 0.1, np.nan, rng.random(n) * 800),
    })
    return df


def _assert_same(fast, reference):
    assert fast.keys() == reference.keys()
    for slot, values in reference.items():
        for col, expected in values.items():
            got = fast[slot][col]
            assert (np.isnan(got) and np.isnan(expected)) or got == expected, \
                (slot, col, got, expected)


def test_minute_records_aggregate_exactly_as_before():
    rng = np.random.default_rng(1)
    n = 3 * 24 * 60
    start = 1735689600 + np.arange(n, dtype="int64") * 60
    start = np.delete(start, np.arange(500, 900))          # a gap
    n = len(start)
    end = start + 60
    df = _frame(rng, n)
    _assert_same(_aggregate_to_slots(df, COLUMNS, start, end, 1800),
                 _every_record_against_every_slot(df, COLUMNS, start, end, 1800))


def test_irregular_and_overlapping_records_aggregate_exactly_as_before():
    """Records of every length up to an hour, some overlapping, some of zero
    length, in start order: long records span several slots."""
    rng = np.random.default_rng(2)
    n = 2000
    start = 1735689600 + np.cumsum(rng.integers(0, 600, n)).astype("int64")
    end = start + rng.integers(0, 3700, n).astype("int64")
    df = _frame(rng, n)
    _assert_same(_aggregate_to_slots(df, COLUMNS, start, end, 1800),
                 _every_record_against_every_slot(df, COLUMNS, start, end, 1800))


def test_records_out_of_order_give_the_same_slots():
    rng = np.random.default_rng(3)
    n = 1500
    start = 1735689600 + np.arange(n, dtype="int64") * 60
    end = start + 60
    df = _frame(rng, n)
    shuffle = rng.permutation(n)
    ordered = _aggregate_to_slots(df, COLUMNS, start, end, 1800)
    shuffled = _aggregate_to_slots(df.iloc[shuffle].reset_index(drop=True), COLUMNS,
                                   start[shuffle], end[shuffle], 1800)
    assert ordered.keys() == shuffled.keys()
    for slot in ordered:
        for col in COLUMNS:
            a, b = ordered[slot][col], shuffled[slot][col]
            assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, rel=1e-12)


def test_chosen_slots_aggregate_bit_for_bit_as_the_whole_record():
    """A one-half-hour trace asks for its own slot only (``slots``): each one
    asked for comes out exactly as the whole record's aggregation gives it,
    long records spanning slots included; one off the record's grid, or one
    with no records, is left out as the whole record leaves it out."""
    rng = np.random.default_rng(5)
    n = 2000
    start = 1735689600 + np.cumsum(rng.integers(0, 600, n)).astype("int64")
    end = start + rng.integers(0, 3700, n).astype("int64")
    df = _frame(rng, n)
    whole_extremes: dict = {}
    whole = _aggregate_to_slots(df, COLUMNS, start, end, 1800, extremes=whole_extremes)
    keys = sorted(whole)
    wanted = [keys[0], keys[len(keys) // 2], keys[-1]]
    asked = [*wanted, keys[3] + 60, int(start.min()) - 10 * 1800, int(end.max()) + 10 * 1800]
    some_extremes: dict = {}
    some = _aggregate_to_slots(df, COLUMNS, start, end, 1800, extremes=some_extremes,
                               slots=asked)
    assert sorted(some) == wanted
    _assert_same(some, {s: whole[s] for s in wanted})
    assert some_extremes.keys() == set(wanted)
    for s in wanted:
        for col in COLUMNS:
            np.testing.assert_array_equal(some_extremes[s][col], whole_extremes[s][col])
    assert _aggregate_to_slots(df, COLUMNS, start, end, 1800, slots=()) == {}


def test_a_site_year_of_minute_records_takes_seconds_not_minutes():
    rng = np.random.default_rng(4)
    n = 365 * 24 * 60
    start = 1704067200 + np.arange(n, dtype="int64") * 60
    df = _frame(rng, n)
    t0 = time.perf_counter()
    by_slot = _aggregate_to_slots(df, COLUMNS, start, start + 60, 1800)
    elapsed = time.perf_counter() - t0
    assert len(by_slot) == 17520
    assert elapsed < 30, f"{elapsed:.1f} s"

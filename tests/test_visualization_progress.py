"""Every view a plotting client reads says how far it is (task 130).

``ViewRequest.progress(done, total, unit)``: a view's read goes through
stages, each in its own unit word, counted from 0 up to its total. The hook
changes nothing read, and without it nothing is reported.
"""
import dataclasses
import itertools
import json

import numpy as np
import pandas as pd
import pytest
from test_visualization import view_store as view_store  # noqa: PLC0414  (the fixture)

from fluxit.store import Store
from fluxit.visualization import (
    PRODUCT_UNITS,
    UNIT_ASSESSMENT_CLASSES,
    UNIT_CHUNKS,
    UNIT_CORRELATIONS,
    UNIT_METADATA_CHANGES,
    UNIT_MONTHS,
    UNIT_SPECTRA,
    UNIT_VARIABLES,
    ViewRequest,
    counted,
    read_meteo,
    read_trace_view,
    read_view,
)
from fluxit.visualization_overview import metadata_events, read_overview

SUMMARY, SPECTRA_FILES, CORRELATION_FILES = (PRODUCT_UNITS[k] for k in ("summary", "spectra", "correlations"))
PAIR = ("U@A", "CO2_MIXING_RATIO@B")


class Hook:
    def __init__(self):
        self.calls = []

    def __call__(self, done, total, unit):
        self.calls.append((done, total, unit))


def _stages(calls):
    stages = []
    for call in calls:
        done, _, unit = call
        if not stages or (done == 0 and (stages[-1][-1][0] == stages[-1][-1][1]
                                         or stages[-1][-1][2] != unit)):
            stages.append([])
        stages[-1].append(call)
    return stages


def assert_counted(calls):
    """At least one call and a count that rises; every stage in one unit,
    from 0, rising by one, its last call at its total. The stages' units."""
    assert calls, "the view never called its progress hook"
    assert max(done for done, _, _ in calls) >= 1, calls
    for stage in _stages(calls):
        assert len({unit for _, _, unit in stage}) == 1, stage
        dones = [done for done, _, _ in stage]
        assert dones[0] == 0 and all(0 <= b - a <= 1 for a, b in itertools.pairwise(dones)), stage
        done, total, _ = stage[-1]
        assert done == total, stage
        assert {t for _, t, _ in stage[:-1]} <= {total, None}, stage
    return [stage[0][2] for stage in _stages(calls)]


def _same(a, b):
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(_same(getattr(a, f.name), getattr(b, f.name))
                                          for f in dataclasses.fields(a))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        try:
            return np.array_equal(a, b, equal_nan=True)
        except TypeError:
            return np.array_equal(a, b)
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return a == b


def _with_and_without(read, request, *args, **kwargs):
    """The view read with a hook and without one: the same result."""
    hook = Hook()
    seen = read(*args, dataclasses.replace(request, progress=hook), **kwargs)
    plain = read(*args, request, **kwargs)
    assert _same(seen, plain)
    return hook.calls


def _assessment(root):
    path = root / "ec/assessment/1800/default/spectral_assessment.json"
    path.parent.mkdir(parents=True)
    # A file records its transfer function's source; one that names none is
    # refused since fluxit-214 (29ec661).
    tf_params = {"co2": {"1": {"fc": 1., "Fn": 2., "tf_model": "iir"},
                         "2": {"fc": 100., "Fn": 2., "tf_model": "iir", "unresolved": True}}}
    path.write_text(json.dumps({"config": {"tf_source": "csa"}, "tf_params": tf_params}))


def _two_states(root, start):
    Store.open(root).write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start, start + 1800],
                                                           "instrument.A.height": [2., 3.]}))


def test_one_interval_reads_summary_variables_then_spectra(view_store):
    root, start = view_store
    calls = _with_and_without(read_view, ViewRequest(PAIR, (start,)), root)
    assert assert_counted(calls) == [SUMMARY, UNIT_VARIABLES, SPECTRA_FILES, CORRELATION_FILES,
                                     UNIT_SPECTRA, UNIT_CORRELATIONS]
    assert (2, 2, UNIT_VARIABLES) in calls and (1, 1, UNIT_SPECTRA) in calls


@pytest.mark.parametrize("mode, chunks", [("samples", 12), ("averages", 2)])
def test_the_trace_counts_its_chunks_last(view_store, mode, chunks):
    """Raw data: means, spectra, then the trace's chunks, at their total.
    Samples visit every chunk of the selected periods (six five-minute
    chunks per half-hour); averages the chunks holding samples."""
    root, start = view_store
    request = ViewRequest(("U@A",), (start, start + 1800), trace_mode=mode)
    calls = _with_and_without(read_view, request, root)
    assert assert_counted(calls) == [SUMMARY, SPECTRA_FILES, CORRELATION_FILES, UNIT_SPECTRA,
                                     UNIT_CORRELATIONS, UNIT_CHUNKS]
    assert calls[-1] == (chunks, chunks, UNIT_CHUNKS)


def test_a_viewport_trace_counts_its_chunks(view_store):
    root, start = view_store
    request = ViewRequest(("U@A",), (start, start + 1800), trace_mode="averages",
                          viewport=(start, start + 3600))
    calls = _with_and_without(read_trace_view, request, root)
    assert assert_counted(calls) == [UNIT_CHUNKS]
    assert calls[-1] == (2, 2, UNIT_CHUNKS)


def test_a_covariance_and_the_wind_view_are_counted(view_store):
    root, start = view_store
    # The ensemble wind view reads the declination from the slots' metadata
    # (fluxit-240), which every onboarded store has.
    _two_states(root, start)
    request = ViewRequest(("CO2_MIXING_RATIO@B", "U@A"), (start, start + 1800), covariance=True,
                          include_wind=True)
    units = assert_counted(_with_and_without(read_view, request, root))
    assert units == [SUMMARY, SPECTRA_FILES, SPECTRA_FILES, CORRELATION_FILES, UNIT_SPECTRA,
                     UNIT_CORRELATIONS, SUMMARY]
    single = assert_counted(_with_and_without(read_view, ViewRequest(("U@A",), (start,), include_wind=True), root))
    assert single[-1] == UNIT_VARIABLES


def test_biomet_variables_count_their_months(view_store):
    root, _ = view_store
    request = ViewRequest(("TA",), stream="biomet", months=("2024-01",))
    calls = _with_and_without(read_view, request, root)
    assert assert_counted(calls) == [UNIT_MONTHS] and calls[-1] == (1, 1, UNIT_MONTHS)


def test_weather_counts_its_months(view_store):
    root, _ = view_store
    for months in (("2024-01",), ()):
        hook = Hook()
        seen = read_meteo(root, months, progress=hook)
        assert _same(seen, read_meteo(root, months))
        assert assert_counted(hook.calls) == [UNIT_MONTHS] and hook.calls[-1] == (1, 1, UNIT_MONTHS)


def test_events_count_the_state_changes(view_store):
    root, start = view_store
    _two_states(root, start)
    hook = Hook()
    assert metadata_events(root, progress=hook) == metadata_events(root)
    assert assert_counted(hook.calls) == [UNIT_METADATA_CHANGES]
    assert hook.calls[-1] == (1, 1, UNIT_METADATA_CHANGES)


@pytest.mark.parametrize("kind, units", [
    ("quality", [UNIT_METADATA_CHANGES, SUMMARY]),
    ("temporal", [SUMMARY, SPECTRA_FILES, UNIT_SPECTRA, CORRELATION_FILES, UNIT_CORRELATIONS,
                  UNIT_METADATA_CHANGES]),
    ("diurnal", [SUMMARY, SPECTRA_FILES, CORRELATION_FILES, UNIT_SPECTRA, UNIT_CORRELATIONS]),
    ("relationship", [SUMMARY, SPECTRA_FILES, CORRELATION_FILES, UNIT_SPECTRA, UNIT_CORRELATIONS]),
    ("ogive", [SUMMARY, SPECTRA_FILES, UNIT_SPECTRA]),
    ("assessment", [UNIT_ASSESSMENT_CLASSES]),
])
def test_every_overview_is_counted(view_store, kind, units):
    root, start = view_store
    _two_states(root, start)
    _assessment(root)
    columns = PAIR if kind in ("relationship", "ogive", "temporal") else ("U@A",)
    request = ViewRequest(columns, (start, start + 1800))
    calls = _with_and_without(lambda store, req: read_overview(store, req, kind), request, root)
    assert assert_counted(calls) == units


def test_a_biomet_daily_pattern_counts_its_months(view_store):
    root, _ = view_store
    request = ViewRequest(("TA",), stream="biomet", months=("2024-01",))
    calls = _with_and_without(lambda store, req: read_overview(store, req, "diurnal"), request, root)
    assert assert_counted(calls) == [UNIT_MONTHS]


def test_counted_without_a_hook_is_the_items_themselves():
    items = [1, 2, 3]
    assert counted(items, None, UNIT_CHUNKS, 3) is items


def test_an_unknown_total_says_so_and_ends_at_the_count_reached():
    hook = Hook()
    assert list(counted(iter("ab"), hook, UNIT_CHUNKS)) == ["a", "b"]
    assert hook.calls == [(0, None, UNIT_CHUNKS), (1, None, UNIT_CHUNKS), (2, None, UNIT_CHUNKS),
                          (2, 2, UNIT_CHUNKS)]
    assert_counted(hook.calls)


def test_a_cancelled_trace_stops_counting(view_store):
    root, start = view_store
    hook = Hook()
    asked = iter([False, False, True])
    request = ViewRequest(("U@A",), (start, start + 1800), trace_mode="samples", include_reduction=False,
                          cancelled=lambda: next(asked, True), progress=hook)
    assert read_view(root, request).series == ()
    # Asked before the read, at the first chunk (read), at the second (stop).
    assert hook.calls == [(0, 12, UNIT_CHUNKS), (1, 12, UNIT_CHUNKS)]

"""Past onboarding, the store is the only source of metadata.

Onboarding writes every slot's resolved metadata into the store
(``ec/metadata_timeline.parquet``). Reduce, assess and process used to
re-resolve it from the metadata pair instead, and many of them took the base
INI's value for the whole record: the first sampling frequency for every
reduced slot, the first anemometer height for every storage term, the base
profiles for the output header. These tests hold each consumer to the
store's per-slot metadata.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.metadata import build_md_index
from fluxit.slot_metadata import (
    SlotMetadata,
    metadata_view,
    record_states,
)
from fluxit.store import Store


_MD = """[Site]
latitude = {latitude}
longitude = 2.780
sampling_frequency = 0.00111
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.main]
id = main
type = anemometer
model = custom
path_length = 125
hpath_length = 110
response_time = 20
height = 3.0

[profile.test]
separator = comma
header_rows = 0
columns = U@main, V@main, W@main
expected_cols = 3

[vid.U@main]
source_units = m/s

[vid.V@main]
source_units = m/s

[vid.W@main]
source_units = m/s

[metadata.defaults]
profile_id = test
"""


class _InlineFuture:
    def __init__(self, fn, *args, **kwargs):
        try:
            self._result, self._exc = fn(*args, **kwargs), None
        except Exception as e:           # noqa: BLE001 - re-raised in result()
            self._result, self._exc = None, e

    def result(self):
        if self._exc:
            raise self._exc
        return self._result


class _InlineExecutor:
    def __init__(self, *args, **kwargs):
        init = kwargs.get("initializer")
        if init is not None:
            init(*kwargs.get("initargs", ()))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args, **kwargs):
        return _InlineFuture(fn, *args, **kwargs)


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out, store_dir = tmp_path / "raw", tmp_path / "out", tmp_path / "store"
    raw.mkdir()
    out.mkdir()
    md = tmp_path / "metadata.ini"
    ini = tmp_path / "project.ini"
    for stamp, rows in (("20250101_0000", "1,2,0.10\n3,4,-0.05\n"),
                        ("20250101_0030", "5,6,0.02\n7,8,-0.03\n"),
                        ("20250101_0100", "2,1,0.04\n4,3,-0.02\n"),
                        ("20250101_0130", "6,5,0.01\n8,7,-0.06\n")):
        (raw / f"{stamp}_test.csv").write_text(rows, encoding="utf-8")

    def write_md(latitude="48.476"):
        md.write_text(_MD.format(latitude=latitude), encoding="utf-8")

    def write_project(changes: Path | None = None):
        chg = f"changes.path = {changes}\nchanges.format = long\n" if changes else ""
        ini.write_text(
            "[project]\nid = TEST\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n{chg}\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
            f"store_dir = {store_dir}\n\n"
            "[time]\nslot_minutes = 30\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n"
            "[units]\nenabled = true\n\n"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
            encoding="utf-8")

    def cli(*argv):
        monkeypatch.setattr(fluxit_run, "ProcessPoolExecutor", _InlineExecutor)
        monkeypatch.setattr(fluxit_run, "as_completed", lambda futures: futures)
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        try:
            fluxit_run.main()
        except SystemExit as e:
            # The site logs wind only: with no sonic temperature no slot
            # has a flux, and `process` exits so once its rows are written.
            assert e.code == fluxit_run.EXIT_NO_FLUX

    write_md()
    write_project()
    return SimpleNamespace(tmp=tmp_path, store=store_dir, out=out, cli=cli,
                           write_md=write_md, write_project=write_project)


def _changes(path: Path, *rows: tuple[str, str, str]) -> Path:
    path.write_text("timestamp_utc,key,value\n"
                    + "".join(f"{t},{k},{v}\n" for t, k, v in rows),
                    encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------

def test_process_reads_the_metadata_the_store_holds(site):
    """Editing the pair after onboarding does not reach `process`: it reads
    the store. (`run` re-onboards the drifted slots first.)"""
    site.cli("onboard", "ec")
    site.write_md(latitude="50.000")
    site.cli("process")

    out = pd.read_csv(site.out / "fluxit__TEST__output.csv")
    assert (out["status"] == "ok").all()
    assert set(out["BADM_LOCATION_LAT"]) == {48.476}


def test_timeline_labels_use_each_slots_offset(site):
    from fluxit.timeline import build_timeline_from_store

    site.cli("onboard", "ec")
    store = Store.open(site.store)
    times = [s.timestamp for s in store.manifest.file_index]
    base = store.metadata_at(times[0])
    later = {**base, "Site.utc_offset": "+01:00"}
    sm = SlotMetadata(times, [base, later], [0, 0, 1, 1])

    syscfg = SimpleNamespace(store_dir=site.store, slot_seconds=1800, cfg={})
    labels = {s.timestamp: s.ts_label for s in build_timeline_from_store(syscfg, sm)}
    assert labels[times[0]] == "20250101_0030"       # UTC, end of slot
    assert labels[times[2]] == "20250101_0230"       # +01:00


# ---------------------------------------------------------------------------
# Reduce
# ---------------------------------------------------------------------------

def test_reduction_takes_each_slots_sampling_frequency(site, monkeypatch):
    changes = _changes(site.tmp / "changes.csv",
                       ("2025-01-01T01:00:00Z", "Site.sampling_frequency", "0.00222"))
    site.write_project(changes=changes)
    site.cli("onboard", "ec")

    import fluxit.reduce as reduce_mod
    seen: dict[int, float] = {}

    def fake_reduce(args):
        _root, entry, _cfg, fs = args
        seen[int(entry.timestamp)] = fs
        return {"summary": None, "spectra": None, "ts_utc": entry.timestamp,
                "filename": entry.source_file}

    monkeypatch.setattr(reduce_mod, "_reduce_one_slot", fake_reduce)
    site.cli("reduce")

    by_time = [seen[t] for t in sorted(seen)]
    assert by_time == [0.00111, 0.00111, 0.00222, 0.00222]


# ---------------------------------------------------------------------------
# The record as a whole
# ---------------------------------------------------------------------------

def _gas_state(extra_gas: bool) -> dict:
    flat = {
        "Site.latitude": 48.0, "Site.longitude": 2.0,
        "instrument.A.type": "anemometer", "instrument.A.model": "custom",
        "instrument.B.type": "gas_analyzer", "instrument.B.model": "li7200",
        "instrument.B.path_type": "closed",
        "vid.U@A.source_units": "m/s", "vid.V@A.source_units": "m/s",
        "vid.W@A.source_units": "m/s", "vid.T_SONIC@A.source_units": "K",
        "vid.CO2_MIXING_RATIO@B.source_units": "umol/mol",
        "profile.p.columns": "U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B",
        "metadata.defaults.profile_id": "p",
    }
    if extra_gas:
        flat.update({
            "instrument.C.type": "gas_analyzer", "instrument.C.model": "li7700",
            "instrument.C.path_type": "open",
            "vid.CH4_MOLAR_DENSITY@C.source_units": "mmol/m^3",
            "profile.p.columns": flat["profile.p.columns"] + ", CH4_MOLAR_DENSITY@C",
        })
    return flat


def test_output_schema_has_the_columns_of_every_state():
    """An analyser added mid-record gets its columns in the header."""
    first, second = metadata_view(_gas_state(False)), metadata_view(_gas_state(True))
    only_second = (set(fluxit_run._output_schema_for_view({}, second))
                   - set(fluxit_run._output_schema_for_view({}, first)))
    assert only_second, "the added analyser should contribute columns"

    header = fluxit_run._output_schema({}, [first, second])
    assert only_second <= set(header)
    assert header[:5] == fluxit_run._output_schema_for_view({}, first)[:5]


def test_storage_height_follows_the_slot():
    low = {"instrument.A.type": "anemometer", "instrument.A.height": 2.0}
    high = {"instrument.A.type": "anemometer", "instrument.A.height": 4.5}
    sm = SlotMetadata([0, 1800, 3600], [low, high], [0, 0, 1])
    z_at = fluxit_run._storage_height_at(sm)
    assert (z_at(0), z_at(1800), z_at(3600), z_at(5400)) == (2.0, 2.0, 4.5, 4.5)


def test_the_most_covered_state_decides_a_record_wide_choice(caplog):
    a = {"instrument.S.type": "anemometer"}
    b = {"instrument.T.type": "anemometer"}
    sm = SlotMetadata([0, 1800, 3600], [a, b], [0, 1, 1])
    from fluxit.steps.flux.planar_fit_io import first_sonic_handle
    with caplog.at_level("WARNING"):
        chosen = fluxit_run._record_choice(sm, first_sonic_handle, "first sonic")
    assert chosen == "T"
    assert "'S' (1 slot(s))" in caplog.text


# ---------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------

def test_slot_metadata_lookup_and_transitions():
    df = pd.DataFrame({
        "timestamp_utc": [3600, 0, 1800, 5400],
        "instrument.A.height": [4.0, 3.0, 3.0, 4.0],
        "Site.name": ["x", "x", "x", "x"],
    })
    sm = SlotMetadata.from_frame(df)
    assert len(sm) == 4 and sm.n_states == 2
    assert sm.flat_at(1800)["instrument.A.height"] == 3.0
    assert sm.flat_at(2700)["instrument.A.height"] == 3.0     # between slots
    assert sm.flat_at(-100)["instrument.A.height"] == 3.0     # before the first
    assert sm.flat_at(9999)["instrument.A.height"] == 4.0
    assert sm.transitions("instrument.A.") == [3600]
    assert sm.transitions("Site.") == []


def test_slot_metadata_refuses_an_empty_timeline():
    with pytest.raises(ValueError, match="Re-onboard"):
        SlotMetadata.from_frame(None).flat_at(0)


def test_the_timeline_keeps_a_key_whose_values_mix_text_and_numbers(tmp_path):
    """The base INI's loader keeps "20"; a change log parses 10.0. Parquet
    could not write that column at all."""
    store = Store.create(tmp_path / "s", source_raw_dir=tmp_path)
    df = pd.DataFrame({
        "timestamp_utc": [0, 1800],
        "Site.sampling_frequency": ["20", 10.0],
        "instrument.A.height": [3.5, 3.5],
        "Site.name": ["x", None],
    })
    store.write_metadata_timeline(df)
    back = store.read_metadata_timeline()
    assert list(back["Site.sampling_frequency"]) == ["20", 10.0]
    assert list(back["instrument.A.height"]) == [3.5, 3.5]
    sm = SlotMetadata.from_frame(back)
    assert sm.flat_at(0) == {"Site.sampling_frequency": "20",
                             "instrument.A.height": 3.5, "Site.name": "x"}
    assert "Site.name" not in sm.flat_at(1800)


def _states_typed(sm):
    return [[(k, type(v).__name__, repr(v)) for k, v in s.items()]
            for s in sm._states]


def test_states_found_a_column_at_a_time_are_those_found_a_row_at_a_time():
    """``from_frame`` codes each column and compares codes; the row-wise
    reading builds each row's dict and its JSON signature. They must find
    the same states, in the same order, for the same rows -- including the
    cells whose value and text disagree: 0.0 and -0.0 are equal but print
    apart, 1, 1.0, "1" and True print apart, a date prints as its text.
    Each row is the first one but for a single cell."""
    base = {"a.int": 1, "b.float": 0.0, "c.bool": True, "d.text": "x",
            "e.mixed": 1, "f.str": "p", "g.nullable": 1,
            "h.when": pd.Timestamp("2024-01-01"),
            "i.when_text": "2024-01-01 00:00:00",
            "j.numpy_float": np.float64(2.0)}
    edits = [
        {},                                         # 0
        {"b.float": -0.0},                          # 1: equal, prints apart
        {"e.mixed": 1.0},                           # 2
        {"e.mixed": True},                          # 3
        {"e.mixed": "1"},                           # 4
        {"d.text": None},                           # 5: missing
        {"d.text": float("nan")},                   # missing, as 5
        {"i.when_text": pd.Timestamp("2024-01-01")},  # prints as row 0
        {"f.str": None},                            # 6: pd.NA, kept
        {"g.nullable": None},                       # 7: pd.NA, kept
        {"j.numpy_float": np.float64(-0.0)},        # 8
        {},                                         # row 0 again
        {"h.when": None},                           # 9: NaT, kept
        {"b.float": float("nan")},                  # 10: missing
    ]
    rows = [{**base, **e} for e in edits]
    df = pd.DataFrame({
        "timestamp_utc": [1800 * i for i in range(len(rows))],
        "a.int": [r["a.int"] for r in rows],
        "b.float": [r["b.float"] for r in rows],
        "c.bool": [r["c.bool"] for r in rows],
        "d.text": pd.Series([r["d.text"] for r in rows], dtype=object),
        "e.mixed": pd.Series([r["e.mixed"] for r in rows], dtype=object),
        "f.str": pd.array([r["f.str"] for r in rows], dtype="string"),
        "g.nullable": pd.array([r["g.nullable"] for r in rows], dtype="Int64"),
        "h.when": pd.to_datetime([r["h.when"] for r in rows]),
        "i.when_text": pd.Series([r["i.when_text"] for r in rows], dtype=object),
        "j.numpy_float": pd.Series([r["j.numpy_float"] for r in rows],
                                   dtype=object),
    }).iloc[::-1]                                   # read back in time order
    cols = [c for c in df.columns if c != "timestamp_utc"]
    want = SlotMetadata._from_frame_by_row(df.sort_values("timestamp_utc"), cols)
    got = SlotMetadata.from_frame(df)
    assert want._index == [0, 1, 2, 3, 4, 5, 5, 0, 6, 7, 8, 0, 9, 10]
    assert got.timestamps == want.timestamps
    assert got._index == want._index
    assert _states_typed(got) == _states_typed(want)


def test_record_states_of_a_metadata_index():
    base = {"flat": {"instrument.A.height": "3.0"}, "instruments": {},
            "vids": {}, "profiles": {}}
    idx = build_md_index(base, [(1000, {"instrument.A.height": 4.0}),
                                (2000, {"instrument.A.height": 4.0})])
    states = record_states(idx)
    assert [s["instrument.A.height"] for s in states] == ["3.0", 4.0]


def test_store_only_biomet_reports_what_was_never_onboarded(caplog):
    from fluxit.biomet import load_biomet_bundle
    store = SimpleNamespace(has_biomet=lambda: False)
    with caplog.at_level("WARNING"):
        bundle = load_biomet_bundle({"biomet.data_file": "meteo.csv"},
                                    SimpleNamespace(slot_seconds=1800),
                                    None, store=store, store_only=True)
    assert not bundle.enabled
    assert "the store holds none" in caplog.text

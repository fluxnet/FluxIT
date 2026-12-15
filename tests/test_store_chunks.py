"""The store holds fixed 5-minute chunks; a slot is a read of whole chunks.

Three durations, kept apart: the *file duration* is acquisition metadata
(``[Site] file_duration``), the *chunk* is the store's hidden unit, and the
*slot* is the flux averaging period, a processing choice of any multiple of a
chunk that tiles the day. The acceptance test of the design is that a slot made
of one file's chunks is that file's rows, exactly -- so 30-minute fluxes from
30-minute files are what they were (docs/design/store-chunks.md).
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_run_from_store import _run_main, _write_project_ini

from fluxit.config import build_syscfg_from_cfg, normalize_cfg
from fluxit.store import CHUNK_SECONDS, FileEntry, Store, chunk_layout
from fluxit.timeline import FileTimeKeys, _file_time_keys, file_period_end_utc

T0 = 1_735_689_600            # 2025-01-01T00:00:00Z, on every grid used here


# ---------------------------------------------------------------------------
# Where a file's samples go
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("start, n, hz, expected", [
    (0, 18000, 10, [3000] * 6),                          # exact
    (0, 18003, 10, [3000] * 5 + [3003]),                 # long: the excess stays in the file
    (0, 35999, 20, [6000] * 5 + [5999]),                 # short by one
    (0, 9000, 10, [3000] * 3),                           # stopped halfway: no empty tail
    (360, 13975, 10, [2400, 3000, 3000, 3000, 2575]),    # restarted 6 min in, ends on the boundary
    (120, 18458, 10, [1800, 3000, 3000, 3000, 3000, 4658]),   # restarted, and over-long
    (0, 2, 0.00111, [1, 0, 0, 1]),                       # a chunk without samples has no rows
])
def test_a_file_is_laid_on_the_grid_and_never_past_its_own_period(start, n, hz, expected):
    layout = chunk_layout(T0 + start, n, hz, T0 + 1800)
    assert layout == expected
    assert sum(layout) == n


def test_a_daily_file_is_288_chunks():
    layout = chunk_layout(T0, 864_000, 10, T0 + 86_400)
    assert layout == [3000] * 288


def test_no_sampling_frequency_no_layout():
    with pytest.raises(ValueError, match="sampling frequency"):
        chunk_layout(T0, 100, 0, T0 + 1800)


# ---------------------------------------------------------------------------
# The file duration is metadata
# ---------------------------------------------------------------------------

def _keys(**site) -> FileTimeKeys:
    flat = {"Site.utc_offset": "+00:00", "Site.input_timestamp": "utc",
            "Site.input_timestamp_reference": "start"}
    flat.update({f"Site.{k}": v for k, v in site.items()})
    return _file_time_keys(flat, None)


def test_file_duration_is_read_from_the_metadata_and_defaults_to_thirty_minutes():
    assert _keys(file_duration="60").file_seconds == 3600
    assert _keys().file_seconds == 1800
    with pytest.raises(ValueError, match="file_duration"):
        _keys(file_duration="half an hour")


def test_an_end_stamped_name_is_moved_back_by_the_file_duration_not_by_the_slot():
    from fluxit.timeline import naive_file_time_to_utc
    stamp = datetime(2025, 1, 1, 1, 0)  # noqa: DTZ001 -- a file name has no zone
    keys = _keys(input_timestamp_reference="end", file_duration="60")
    assert naive_file_time_to_utc(stamp, keys) == T0


def test_a_file_ends_on_its_loggers_boundary():
    half_hourly = _keys()
    assert file_period_end_utc(T0, half_hourly) == T0 + 1800
    assert file_period_end_utc(T0 + 360, half_hourly) == T0 + 1800      # a restart
    # A daily file ends at the LOGGER's midnight: 18:30 UTC for a +05:30 clock.
    daily = _keys(utc_offset="+05:30", input_timestamp="local_standard", file_duration="1440")
    start = T0 - int(timedelta(hours=5, minutes=30).total_seconds())     # local midnight
    assert file_period_end_utc(start, daily) == start + 86_400


# ---------------------------------------------------------------------------
# The slot is a processing choice
# ---------------------------------------------------------------------------

def _syscfg(tmp_path: Path, slot_minutes: str):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    ini = tmp_path / "project.ini"
    return build_syscfg_from_cfg(normalize_cfg(
        {"io.raw_data_dir": str(raw), "io.output_dir": str(tmp_path / "out"),
         "time.slot_minutes": slot_minutes}, str(ini)), str(ini))


@pytest.mark.parametrize("minutes", ["5", "10", "15", "20", "30", "45", "60", "120", "1440"])
def test_a_slot_is_any_multiple_of_a_chunk_that_tiles_the_day(tmp_path, minutes):
    assert _syscfg(tmp_path, minutes).slot_seconds == int(minutes) * 60


@pytest.mark.parametrize("minutes", ["7", "25", "0", "-30", "22.5", "half an hour"])
def test_any_other_slot_is_refused(tmp_path, minutes):
    with pytest.raises(ValueError, match="slot_minutes"):
        _syscfg(tmp_path, minutes)


# ---------------------------------------------------------------------------
# Reading slots from a store of files
# ---------------------------------------------------------------------------

def _file(start: int, n: int) -> pd.DataFrame:
    """One sample per second whose value is its own time: what is read says when."""
    t = np.arange(start, start + n, dtype="float64")
    return pd.DataFrame({"U@A": t, "W@A": -t})


@pytest.fixture
def store(tmp_path) -> Store:
    """00:00 a full half-hour; 00:30 a file that stopped after 25 minutes; 01:06 a
    file restarted six minutes into its half-hour; 01:30 a full one."""
    s = Store.create(tmp_path / "site.fluxit", tmp_path / "raw")
    files = [(T0, 1800), (T0 + 1800, 1500), (T0 + 3960, 1440), (T0 + 5400, 1800)]
    frames = [_file(t - T0, n) for t, n in files]
    entries = [FileEntry(timestamp=t, date_str="2025-01-01", row_group=-1, n_rows=n,
                         source_file=f"f{i}.csv",
                         chunk_rows=chunk_layout(t, n, 1.0, t - t % 1800 + 1800))
               for i, (t, n) in enumerate(files)]
    merged, entries = s.merge_day("2025-01-01", frames, entries)
    s.write_daily_parquet("2025-01-01", merged, [e.chunk_rows for e in entries])
    s.replace_day_entries("2025-01-01", entries)
    s.save_manifest()
    return Store.open(s.root)


def _seconds(df: pd.DataFrame) -> list[int]:
    return df["U@A"].astype(int).tolist()


def test_a_slot_of_one_files_chunks_is_that_file_exactly(store):
    for entry in store.manifest.file_index:
        slot = store.read_slot(entry.timestamp - entry.timestamp % 1800, 1800)
        pd.testing.assert_frame_equal(slot, store.read_file(entry))


def test_the_index_is_per_file_and_its_chunks_are_consecutive_row_groups(store):
    files = store.manifest.file_index
    assert [f.chunk_rows for f in files] == [[300] * 6, [300] * 5, [240] + [300] * 4, [300] * 6]
    assert [f.row_group for f in files] == [0, 6, 11, 16]


def test_a_slot_shorter_than_a_file_is_a_part_of_it(store):
    assert _seconds(store.read_slot(T0, 900)) == list(range(900))
    assert _seconds(store.read_slot(T0 + 900, 900)) == list(range(900, 1800))
    assert _seconds(store.read_slot(T0 + 600, CHUNK_SECONDS)) == list(range(600, 900))


def test_a_slot_longer_than_a_file_is_the_files_it_spans_in_order(store):
    hour = _seconds(store.read_slot(T0, 3600))
    assert hour == list(range(1800)) + list(range(1800, 3300))
    assert len(store.slot_files(T0, 3600)) == 2


def test_a_restarted_file_is_read_whole_in_the_slot_it_falls_in(store):
    # It used to lose the fraction of the slot it started late, or everything
    # (docs/evidence/2026-09-21-flux-window-support.md, section 6).
    assert _seconds(store.read_slot(T0 + 3600, 1800)) == list(range(3960, 5400))
    # ... and its first five minutes hold nothing, which a 5-minute slot shows.
    assert store.read_slot(T0 + 3600, 300).empty
    assert _seconds(store.read_slot(T0 + 3900, 300)) == list(range(3960, 4200))


def test_where_there_is_no_file_a_slot_is_empty(store):
    assert store.read_slot(T0 + 86_400, 1800).empty
    assert store.time_range() == (T0, T0 + 7200 - CHUNK_SECONDS)


# ---------------------------------------------------------------------------
# End to end: fluxes over 15, 30 and 60 minutes from half-hourly files
# ---------------------------------------------------------------------------

def _write_metadata(path: Path) -> None:
    path.write_text(
        "[Site]\nlatitude = 48.476\nlongitude = 2.780\nsampling_frequency = 1\n"
        "utc_offset = +00:00\ninput_timestamp = utc\ninput_timestamp_reference = start\n"
        "file_duration = 30\n\n"
        "[instrument.main]\nid = main\ntype = anemometer\nmodel = custom\n"
        "path_length = 125\nhpath_length = 110\nresponse_time = 20\n\n"
        "[profile.test]\nseparator = comma\nheader_rows = 0\n"
        "columns = U@main, V@main, W@main\nexpected_cols = 3\n\n"
        "[vid.U@main]\nsource_units = m/s\n\n[vid.V@main]\nsource_units = m/s\n\n"
        "[vid.W@main]\nsource_units = m/s\n\n[metadata.defaults]\nprofile_id = test\n",
        encoding="utf-8")


@pytest.fixture
def site(monkeypatch, tmp_path):
    """Two half-hour files at 1 Hz whose wind speed steps up every quarter of an hour."""
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(7)
    for i, name in enumerate(("20250101_0000_test.csv", "20250101_0030_test.csv")):
        speed = np.repeat([2.0 * i + 1.0, 2.0 * i + 2.0], 900)
        rows = np.column_stack([speed + rng.normal(0, 0.01, 1800),
                                rng.normal(0, 0.01, 1800), rng.normal(0, 0.01, 1800)])
        np.savetxt(raw / name, rows, delimiter=",", fmt="%.5f")
    md = tmp_path / "metadata.ini"
    _write_metadata(md)

    def run(slot_minutes: int, command: str = "process", with_store: bool = True) -> pd.DataFrame:
        out = tmp_path / f"out_{slot_minutes}_{command}_{with_store}"
        out.mkdir()
        ini = tmp_path / f"project_{slot_minutes}_{with_store}.ini"
        _write_project_ini(ini, md, raw, out, tmp_path / "store" if with_store else None)
        ini.write_text(ini.read_text(encoding="utf-8").replace(
            "slot_minutes = 30\n", f"slot_minutes = {slot_minutes}\n"), encoding="utf-8")
        _run_main(monkeypatch, ["python", command, "--project-settings", str(ini)])
        csv = out / "fluxit__TEST__output.csv"
        return pd.read_csv(csv) if csv.exists() else pd.DataFrame()

    run(30, "onboard")
    return {"run": run, "store": tmp_path / "store"}


@pytest.mark.parametrize("slot_minutes, speeds", [
    (15, [1.0, 2.0, 3.0, 4.0]), (30, [1.5, 3.5]), (60, [2.5])])
def test_fluxes_over_any_slot_from_the_same_store(site, slot_minutes, speeds):
    out = site["run"](slot_minutes)
    ok = out[out["status"] == "ok"]
    assert len(ok) == len(speeds)
    assert ok["FILE_NR"].tolist() == [slot_minutes * 60] * len(speeds)
    assert ok["EXPECT_NR"].tolist() == [slot_minutes * 60] * len(speeds)
    span = (pd.to_datetime(ok["TIMESTAMP_END"].astype(str), format="%Y%m%d%H%M")
            - pd.to_datetime(ok["TIMESTAMP_START"].astype(str), format="%Y%m%d%H%M"))
    assert (span == pd.Timedelta(minutes=slot_minutes)).all()
    assert ok["U"].to_numpy() == pytest.approx(speeds, abs=0.01)


def test_the_reduction_follows_the_slot_and_never_mixes_two_grids(site):
    """Each averaging period is reduced into its own folder with its own
    record: an hourly reduction sits beside the half-hourly one and leaves it
    as it was, and neither holds a row of the other's grid."""
    from fluxit.steps.flux.spectral_assessment_io import read_diagnostics

    site["run"](30, "reduce")
    store = Store.open(site["store"])
    half_hour = store.reduction_dir_for(1800)
    summary, _ = read_diagnostics(half_hour)
    assert len(summary) == 2
    half_hour_record = store.manifest.reduction_for(1800)
    stamp = (half_hour / "summary.parquet").stat().st_mtime_ns

    site["run"](60, "reduce")
    store = Store.open(site["store"])
    summary, _ = read_diagnostics(store.reduction_dir_for(3600))
    assert len(summary) == 1, "half-hourly rows reached the reduction over the hour"
    hour = store.manifest.reduction_for(3600)
    assert hour.signature["slot_seconds"] == 3600
    assert list(hour.reduced) == [str(T0)]

    # The half-hourly reduction is still there, untouched.
    assert sorted(p.name for p in store.reduction_root.iterdir()) == ["1800", "3600"]
    summary, _ = read_diagnostics(half_hour)
    assert len(summary) == 2, "the reduction over the hour replaced the half-hourly one"
    assert (half_hour / "summary.parquet").stat().st_mtime_ns == stamp
    assert store.manifest.reduction_for(1800) == half_hour_record


def test_without_a_store_a_flux_is_per_file_and_any_other_slot_is_refused(site):
    assert len(site["run"](30, with_store=False)) == 2
    with pytest.raises(ValueError, match="file_duration"):
        site["run"](60, with_store=False)

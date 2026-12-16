"""Biomet onboarding: whole-period files → monthly parquets, native cadence.

Biomet arrives shaped differently from EC. EC comes one file per slot, so the
store indexes slots; biomet comes as whole-period files covering months or
years, so the store indexes the *files* (for change detection) and the months
written. What onboarding must not do is aggregate: an ICOS L2 file is
half-hourly, biomet inside a ``.ghg`` archive is one row per minute, and the
flux slot is neither. Slot aggregation depends on ``time.slot_minutes``, a
processing setting, so it stays downstream.

These tests pin that contract, the multi-file rules, and the equivalence
between reading biomet from the store and reading it from its source CSV --
which has to hold, because both paths feed the same flux pipeline.
"""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store

# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
sampling_frequency = 10
utc_offset = +01:00
input_timestamp = local_standard
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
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
source_units = K

[metadata.defaults]
profile_id = v1
"""


def _biomet_csv(path, start="202501010000", n=48, step_min=30,
                ta0=5.0):
    """An ICOS L2 Meteo file: yyyymmddHHMM start/end, bare primary columns."""
    t0 = pd.Timestamp(start)
    rows = ["TIMESTAMP_START,TIMESTAMP_END,TA,PA,RH,WS,WD,P"]
    for i in range(n):
        a = t0 + pd.Timedelta(minutes=i * step_min)
        b = a + pd.Timedelta(minutes=step_min)
        rows.append(
            f"{a.strftime('%Y%m%d%H%M')},{b.strftime('%Y%m%d%H%M')},"
            f"{ta0 + i * 0.1:.2f},{101.3 - i * 0.01:.3f},{70 + i * 0.05:.2f},"
            f"{2.0 + i * 0.01:.3f},{(180 + i) % 360:.1f},{0.1 * (i % 3):.2f}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return n


def _project(path, md, raw, out, store, biomet_lines):
    path.write_text(
        "[project]\nid = BM\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
        f"[biomet]\n{biomet_lines}\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    (raw / "20250101_0000_test.csv").write_text(
        "\n".join("1.0,0.1,0.05,290.0" for _ in range(200)) + "\n", encoding="utf-8")
    md = tmp_path / "metadata.ini"; md.write_text(_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"

    def configure(biomet_lines):
        _project(ini, md, raw, out, store_dir, biomet_lines)

    def cli(*argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    configure(f"data_file = {tmp_path / 'bm.csv'}\n")
    return {"tmp": tmp_path, "ini": ini, "store": store_dir,
            "cli": cli, "configure": configure}


def _months(store_dir):
    return Store(store_dir).biomet_months_present()


# ---------------------------------------------------------------------------
# Shape: native cadence, monthly files, no aggregation
# ---------------------------------------------------------------------------

def test_onboarding_keeps_every_record_at_its_native_cadence(site):
    n = _biomet_csv(site["tmp"] / "bm.csv", n=48, step_min=30)
    site["cli"]("onboard", "biomet")

    store = Store.open(site["store"])
    df = store.read_biomet()
    assert len(df) == n, "records were aggregated or dropped"
    assert {BIOMET_TS_START, BIOMET_TS_END} <= set(df.columns)


def test_a_finer_cadence_survives_untouched(site):
    """A one-minute source must not be rounded to the 30-minute flux slot."""
    n = _biomet_csv(site["tmp"] / "bm.csv", n=90, step_min=1)
    site["cli"]("onboard", "biomet")

    df = Store.open(site["store"]).read_biomet()
    assert len(df) == n
    spacing = (df[BIOMET_TS_START].diff().dropna().unique())
    assert list(spacing) == [60], spacing


def test_records_are_partitioned_by_month(site):
    # 30-min records from 2025-01-31 00:00 spill into February.
    _biomet_csv(site["tmp"] / "bm.csv", start="202501310000", n=96, step_min=30)
    site["cli"]("onboard", "biomet")

    assert "2025-02" in _months(site["store"])
    store = Store.open(site["store"])
    assert len(store.read_biomet()) == 96
    # Each record is written exactly once, in the month of its start.
    assert (len(store.read_biomet_month("2025-01"))
            + len(store.read_biomet_month("2025-02"))) == 96


def test_timestamps_are_stored_in_utc(site):
    """The source is local standard (+01:00 here); the store is UTC epoch."""
    _biomet_csv(site["tmp"] / "bm.csv", start="202501010000", n=2)
    site["cli"]("onboard", "biomet")

    df = Store.open(site["store"]).read_biomet()
    first = pd.Timestamp(int(df[BIOMET_TS_START].iloc[0]), unit="s", tz="UTC")
    assert first == pd.Timestamp("2024-12-31 23:00", tz="UTC")


def test_units_are_harmonized_on_the_way_in(site):
    """ICOS publishes TA in degC and PA in kPa; the store holds canonical SI."""
    _biomet_csv(site["tmp"] / "bm.csv", n=4, ta0=5.0)
    site["cli"]("onboard", "biomet")

    store = Store.open(site["store"])
    df = store.read_biomet()
    assert df["TA"].iloc[0] == pytest.approx(278.15, abs=1e-6)   # 5 degC → K
    assert df["PA"].iloc[0] == pytest.approx(101300.0, rel=1e-9)  # kPa → Pa
    assert store.manifest.biomet_units.get("TA") == "K"


# ---------------------------------------------------------------------------
# Multiple files
# ---------------------------------------------------------------------------

def test_multiple_files_are_all_onboarded(site):
    _biomet_csv(site["tmp"] / "bm_2025a.csv", start="202501010000", n=48)
    _biomet_csv(site["tmp"] / "bm_2025b.csv", start="202502010000", n=48)
    site["configure"](f"data_files = {site['tmp'] / 'bm_*.csv'}\n")
    site["cli"]("onboard", "biomet")

    store = Store.open(site["store"])
    assert len(store.read_biomet()) == 96
    assert sorted(store.manifest.biomet_files) == ["bm_2025a.csv", "bm_2025b.csv"]


def test_a_folder_of_files_can_be_named_instead(site):
    folder = site["tmp"] / "bmdir"; folder.mkdir()
    _biomet_csv(folder / "a.csv", start="202501010000", n=48)
    _biomet_csv(folder / "b.csv", start="202502010000", n=48)
    site["configure"](f"data_dir = {folder}\n")
    site["cli"]("onboard", "biomet")

    assert len(Store.open(site["store"]).read_biomet()) == 96


def test_on_overlap_the_later_file_wins_and_says_so(site, caplog):
    _biomet_csv(site["tmp"] / "bm_a.csv", start="202501010000", n=48, ta0=5.0)
    _biomet_csv(site["tmp"] / "bm_b.csv", start="202501010000", n=48, ta0=20.0)
    site["configure"](f"data_files = {site['tmp'] / 'bm_*.csv'}\n")

    with caplog.at_level("WARNING"):
        site["cli"]("onboard", "biomet")

    df = Store.open(site["store"]).read_biomet()
    assert len(df) == 48, "overlapping records were duplicated"
    assert df["TA"].iloc[0] == pytest.approx(293.15, abs=1e-6)  # 20 degC, from bm_b

    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "bm_a.csv" in msg and "bm_b.csv" in msg, msg


# ---------------------------------------------------------------------------
# The onboarding period
# ---------------------------------------------------------------------------

def _with_period(site, start, end):
    """The fixture's project with an [onboarding] period (local standard)."""
    site["configure"](f"data_file = {site['tmp'] / 'bm.csv'}\n")
    with site["ini"].open("a", encoding="utf-8") as fh:
        fh.write(f"\n[onboarding]\nstart_date = {start}\nend_date = {end}\n")


def test_only_the_records_of_the_onboarding_period_are_stored(site):
    """A table spanning four days, onboarded for one, stores that day only --
    as the raw stream does. Logan's 18-19 Jul onboard stored 13-20 Jul."""
    _biomet_csv(site["tmp"] / "bm.csv", start="202501010000", n=4 * 48)
    _with_period(site, "2025-01-02 00:00", "2025-01-03 00:00")
    site["cli"]("onboard", "biomet")

    df = Store.open(site["store"]).read_biomet()
    assert len(df) == 48
    # The dates are local standard (+01:00): 2 Jan 00:00 local is 1 Jan 23:00 UTC.
    assert pd.Timestamp(int(df[BIOMET_TS_START].min()), unit="s", tz="UTC") == \
        pd.Timestamp("2025-01-01 23:00", tz="UTC")
    assert pd.Timestamp(int(df[BIOMET_TS_END].max()), unit="s", tz="UTC") == \
        pd.Timestamp("2025-01-02 23:00", tz="UTC")


def test_a_record_across_an_edge_of_the_period_is_kept_whole(site):
    _biomet_csv(site["tmp"] / "bm.csv", start="202501010015", n=4 * 48)
    _with_period(site, "2025-01-02 00:00", "2025-01-03 00:00")
    site["cli"]("onboard", "biomet")

    df = Store.open(site["store"]).read_biomet()
    # 1 Jan 23:45 - 2 Jan 00:15 local opens it, 2 Jan 23:45 - 3 Jan 00:15 closes it.
    assert len(df) == 49
    assert set(df[BIOMET_TS_END] - df[BIOMET_TS_START]) == {1800}


def test_the_slots_of_the_period_aggregate_as_from_the_whole_table(site):
    """What the cut must not do: change a slot inside the period. Each slot
    is aggregated from the records overlapping it, so the stored records give
    every slot of the period the values the whole table gives it."""
    from fluxit.biomet import _aggregate_to_slots
    _biomet_csv(site["tmp"] / "bm.csv", start="202501010015", n=4 * 48)
    site["cli"]("onboard", "biomet")
    whole = Store.open(site["store"]).read_biomet()
    _with_period(site, "2025-01-02 00:00", "2025-01-03 00:00")
    site["cli"]("onboard", "biomet")
    cut = Store.open(site["store"]).read_biomet()
    assert len(cut) < len(whole)

    cols = ["TA", "PA", "RH", "WS", "WD", "P"]
    by_whole = _aggregate_to_slots(whole, cols, whole[BIOMET_TS_START], whole[BIOMET_TS_END], 1800)
    by_cut = _aggregate_to_slots(cut, cols, cut[BIOMET_TS_START], cut[BIOMET_TS_END], 1800)
    first = int(pd.Timestamp("2025-01-01 23:00", tz="UTC").timestamp())
    slots = range(first, first + 48 * 1800, 1800)
    assert all(by_cut[s] == by_whole[s] for s in slots)


def test_another_period_re_reads_the_table(site):
    _biomet_csv(site["tmp"] / "bm.csv", start="202501010000", n=4 * 48)
    _with_period(site, "2025-01-02 00:00", "2025-01-03 00:00")
    site["cli"]("onboard", "biomet")
    assert len(Store.open(site["store"]).read_biomet()) == 48

    _with_period(site, "2025-01-02 00:00", "2025-01-04 00:00")
    site["cli"]("onboard", "biomet")
    assert len(Store.open(site["store"]).read_biomet()) == 96


# ---------------------------------------------------------------------------
# Re-onboarding
# ---------------------------------------------------------------------------

def test_unchanged_sources_are_not_rewritten(site):
    _biomet_csv(site["tmp"] / "bm.csv", n=48)
    site["cli"]("onboard", "biomet")
    stamp = (site["store"] / "biomet" / "data" / "2025-01.parquet").stat().st_mtime_ns

    site["cli"]("onboard", "biomet")
    assert (site["store"] / "biomet" / "data"
            / "2025-01.parquet").stat().st_mtime_ns == stamp


def test_a_changed_source_is_picked_up(site):
    _biomet_csv(site["tmp"] / "bm.csv", n=48, ta0=5.0)
    site["cli"]("onboard", "biomet")
    assert Store.open(site["store"]).read_biomet()["TA"].iloc[0] == \
        pytest.approx(278.15, abs=1e-6)

    _biomet_csv(site["tmp"] / "bm.csv", n=48, ta0=20.0)
    site["cli"]("onboard", "biomet")
    assert Store.open(site["store"]).read_biomet()["TA"].iloc[0] == \
        pytest.approx(293.15, abs=1e-6)


def test_months_no_longer_covered_are_removed(site):
    _biomet_csv(site["tmp"] / "bm.csv", start="202501310000", n=96)
    site["cli"]("onboard", "biomet")
    assert _months(site["store"]) == ["2025-01", "2025-02"]

    # The source is republished covering January only.
    _biomet_csv(site["tmp"] / "bm.csv", start="202501010000", n=48)
    site["cli"]("onboard", "biomet")
    months = _months(site["store"])
    assert "2025-02" not in months, (
        "a month left behind reads back as real data")
    # The site is +01:00, so a record starting 1 Jan 00:00 local lands in
    # December UTC -- the months are UTC, like every other store timestamp.
    assert months == ["2024-12", "2025-01"], months


def test_removed_sources_can_stay_in_the_store_while_current_sources_change(site):
    a, b = site["tmp"] / "first.csv", site["tmp"] / "second.csv"
    _biomet_csv(a, start="202501150000", n=48)
    _biomet_csv(b, start="202502150000", n=48)
    site["configure"](f"data_files = {a}, {b}\nretain_removed_sources = true\n")
    site["cli"]("onboard", "biomet")
    original = Store.open(site["store"]).read_biomet()
    stamps = {m: Store.open(site["store"]).biomet_month_path(m).stat().st_mtime_ns
              for m in _months(site["store"])}

    site["configure"](f"data_file = {b}\nretain_removed_sources = true\n")
    site["cli"]("onboard", "biomet")
    pd.testing.assert_frame_equal(Store.open(site["store"]).read_biomet(), original)
    assert stamps == {m: Store.open(site["store"]).biomet_month_path(m).stat().st_mtime_ns
                      for m in _months(site["store"])}

    # Updating the present source replaces its old records, retaining the
    # removed source's actual canonical records at their native cadence.
    _biomet_csv(b, start="202502150000", n=24, ta0=20)
    site["cli"]("onboard", "biomet")
    result = Store.open(site["store"]).read_biomet()
    assert len(result) == 72
    kept = result[result.source_file == a.name].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, original[original.source_file == a.name].reset_index(drop=True))
    assert result[result.source_file == b.name]["TA"].iloc[0] == pytest.approx(293.15)


def test_readded_retained_source_checks_its_own_metadata_signature(site):
    a, b = site["tmp"] / "first.csv", site["tmp"] / "second.csv"
    _biomet_csv(a, start="202501150000", n=48)
    _biomet_csv(b, start="202502150000", n=48)
    site["configure"](f"data_files = {a}, {b}\nretain_removed_sources = true\n")
    site["cli"]("onboard", "biomet")
    original = Store.open(site["store"]).read_biomet()
    first_stamp = original[original.source_file == a.name][BIOMET_TS_START].iloc[0]

    # Only the present source can be re-read under the changed clock.
    site["configure"](f"data_file = {b}\nretain_removed_sources = true\n")
    md = site["tmp"] / "metadata.ini"
    md.write_text(md.read_text(encoding="utf-8").replace("+01:00", "+02:00"), encoding="utf-8")
    site["cli"]("onboard", "biomet")
    retained = Store.open(site["store"])
    assert retained.manifest.biomet_file_metadata[a.name] != retained.manifest.biomet_file_metadata[b.name]
    assert retained.read_biomet().query("source_file == @a.name")[BIOMET_TS_START].iloc[0] == first_stamp

    # Identical bytes on re-add still need the newly resolved metadata.
    site["configure"](f"data_files = {a}, {b}\nretain_removed_sources = true\n")
    site["cli"]("onboard", "biomet")
    updated = Store.open(site["store"])
    frame = updated.read_biomet()
    assert frame[frame.source_file == a.name][BIOMET_TS_START].iloc[0] == first_stamp - 3600
    assert updated.manifest.biomet_file_metadata[a.name] == updated.manifest.biomet_file_metadata[b.name]


def test_removing_a_source_without_retention_replaces_the_stream(site):
    a, b = site["tmp"] / "first.csv", site["tmp"] / "second.csv"
    _biomet_csv(a, start="202501150000", n=48)
    _biomet_csv(b, start="202502150000", n=48)
    site["configure"](f"data_files = {a}, {b}\n")
    site["cli"]("onboard", "biomet")
    site["configure"](f"data_file = {b}\n")
    site["cli"]("onboard", "biomet")
    assert _months(site["store"]) == ["2025-02"]
    assert set(Store.open(site["store"]).read_biomet().source_file) == {b.name}


# ---------------------------------------------------------------------------
# The store and the CSV must agree
# ---------------------------------------------------------------------------

def test_store_backed_and_csv_backed_biomet_agree(site):
    import math
    import pathlib

    from fluxit.biomet import load_biomet_bundle
    from fluxit.config import (
        _resolve_path_cfg,
        build_syscfg_from_cfg,
        load_project_settings,
        normalize_cfg,
    )
    from fluxit.metadata import (
        build_md_index,
        load_metadata_base_ini,
        load_metadata_changes,
        load_metadata_types,
    )

    _biomet_csv(site["tmp"] / "bm.csv", n=48)
    site["cli"]("onboard", "biomet")

    ini = str(site["ini"])
    cfg = normalize_cfg(load_project_settings(ini), ini)
    cfg["__ini_path__"] = ini
    base_dir = pathlib.Path(ini).parent
    md_index = build_md_index(
        load_metadata_base_ini(str(_resolve_path_cfg(base_dir,
                                                     cfg["metadata.base_file"]))),
        load_metadata_changes(None, base_dir, "wide"),
        load_metadata_types(None, base_dir))
    md_flat = dict(md_index["base"]["flat"])
    syscfg = build_syscfg_from_cfg(cfg, ini)

    from_csv = load_biomet_bundle(cfg, syscfg, md_flat, store=None)
    from_store = load_biomet_bundle(cfg, syscfg, md_flat,
                                    store=Store.open(site["store"]))

    assert sorted(from_csv.vars) == sorted(from_store.vars)
    assert from_csv.units == from_store.units
    assert set(from_csv.by_slot) == set(from_store.by_slot)
    for ts, a in from_csv.by_slot.items():
        b = from_store.by_slot[ts]
        for k, x in a.items():
            y = b[k]
            if isinstance(x, float) and math.isnan(x):
                assert math.isnan(y), (ts, k)
            else:
                assert x == y, (ts, k, x, y)


# ---------------------------------------------------------------------------
# Streams stay independent
# ---------------------------------------------------------------------------

def test_onboarding_biomet_does_not_onboard_ec(site):
    _biomet_csv(site["tmp"] / "bm.csv", n=4)
    site["cli"]("onboard", "biomet")

    store = Store.open(site["store"])
    assert store.has_biomet()
    assert store.manifest.file_index == []


def test_onboarding_ec_does_not_onboard_biomet(site):
    _biomet_csv(site["tmp"] / "bm.csv", n=4)
    site["cli"]("onboard", "ec")

    store = Store.open(site["store"])
    assert store.manifest.file_index, "EC should have been onboarded"
    assert not store.has_biomet()


def test_an_unsupported_format_is_refused(site):
    _biomet_csv(site["tmp"] / "bm.csv", n=4)
    site["configure"](f"data_file = {site['tmp'] / 'bm.csv'}\nformat = ameriflux\n")
    with pytest.raises(ValueError, match="Unsupported biomet format"):
        site["cli"]("onboard", "biomet")


def test_no_configured_source_is_not_an_error(site):
    """A project without biomet onboards its EC stream and says nothing broke."""
    site["configure"]("")
    site["cli"]("onboard", "biomet")
    assert not Store.open(site["store"]).has_biomet()

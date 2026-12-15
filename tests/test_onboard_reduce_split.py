"""``onboard`` formats; ``reduce`` derives. The two must stay separable.

Onboarding used to compute the per-slot summary and spectra in the same worker
that read the raw file. That fused the two phases in ways that were only
visible as bugs:

* the store could not be re-reduced without re-reading every raw file, so a
  change to the reduction recipe was indistinguishable from a change to the
  data;
* the reduction products are written whole, but only newly onboarded files
  contributed rows -- so re-onboarding two changed files out of two hundred
  left a two-row ``summary.parquet`` where a 200-row one had been.

These tests pin the split: what each phase writes, that reduction covers the
whole store rather than the last batch, and that a stored slot is reduced as
the columns its raw file actually had.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from fluxit import run as fluxit_run
from fluxit.store import Store


# ---------------------------------------------------------------------------
# Harness: a two-slot site, optionally with a mid-record profile change
# ---------------------------------------------------------------------------

_BASE_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
canopy_height = 1.0
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = LI-7200
path_type = closed

[instrument.C]
id = ch4
type = gas_analyzer
model = LI-7700
path_type = open

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B
expected_cols = 6

[profile.v2]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B, CH4_MIXING_RATIO@C
expected_cols = 7

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[vid.CO2_MIXING_RATIO@B]
source_units = mol/mol

[vid.H2O_MIXING_RATIO@B]
source_units = mol/mol

[vid.CH4_MIXING_RATIO@C]
source_units = mol/mol

[metadata.defaults]
profile_id = v1
"""


def _slot_csv(path, n_cols, n_rows=600, seed=0):
    """A slot of plausible turbulence -- enough for the pipeline to run on."""
    rng = np.random.default_rng(seed)
    u = 2.0 + 0.4 * rng.standard_normal(n_rows)
    v = 0.1 * rng.standard_normal(n_rows)
    w = 0.2 * rng.standard_normal(n_rows)
    t = 290.0 + 0.3 * rng.standard_normal(n_rows)
    co2 = 400e-6 + 5e-6 * rng.standard_normal(n_rows)
    h2o = 10e-3 + 0.5e-3 * rng.standard_normal(n_rows)
    cols = [u, v, w, t, co2, h2o]
    if n_cols == 7:
        cols.append(1.9e-6 + 0.05e-6 * rng.standard_normal(n_rows))
    rows = ["%s" % ",".join(f"{c[i]:.6g}" for c in cols) for i in range(n_rows)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _project(path, md, raw, out, store, changes=None):
    changes_lines = ""
    if changes is not None:
        changes_lines = f"changes.path = {changes}\nchanges.format = long\n"
    path.write_text(
        "[project]\nid = SPLIT\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n{changes_lines}\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"; md.write_text(_BASE_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"
    _project(ini, md, raw, out, store_dir)

    def add_slot(stamp, n_cols=6, seed=0):
        _slot_csv(raw / f"{stamp}_test.csv", n_cols, seed=seed)

    def switch_profile_at(ts_iso):
        """Point the project at a changes CSV that swaps profile mid-record."""
        ch = tmp_path / "changes.csv"
        ch.write_text("timestamp_utc,key,value\n"
                      f"{ts_iso},profile_id,v2\n", encoding="utf-8")
        _project(ini, md, raw, out, store_dir, changes=ch)

    def cli(*argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    add_slot("20250101_0000", seed=1)
    add_slot("20250101_0030", seed=2)
    return {"raw": raw, "store": store_dir, "cli": cli, "ini": ini,
            "add_slot": add_slot, "switch_profile_at": switch_profile_at}


def _reduction(store_dir):
    return Store(store_dir).reduction_dir_for(1800)


# ---------------------------------------------------------------------------
# What each phase writes
# ---------------------------------------------------------------------------

def test_onboard_writes_data_but_no_reduction(site):
    """Onboarding is formatting. It derives nothing."""
    site["cli"]("onboard", "ec")

    store = Store.open(site["store"])
    assert len(store.manifest.file_index) == 2
    assert list(store.data_dir.glob("*.parquet")), "no daily parquet written"
    assert not (_reduction(site["store"]) / "summary.parquet").exists()


def test_reduce_writes_the_reduction_products(site):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")

    red = _reduction(site["store"])
    assert (red / "summary.parquet").exists()
    assert list((red / "spectra").glob("*.parquet"))

    import pandas as pd
    summary = pd.read_parquet(red / "summary.parquet")
    assert len(summary) == 2


def test_reduce_without_a_store_says_what_to_run(site):
    with pytest.raises(FileNotFoundError, match="onboard"):
        site["cli"]("reduce")


def test_reduce_covers_the_whole_store_not_just_the_new_slots(site):
    """The truncation bug: products are written whole, so reduction must be too."""
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")

    # A later session brings one new day and re-reduces.
    site["add_slot"]("20250102_0000", seed=3)
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")

    import pandas as pd
    summary = pd.read_parquet(_reduction(site["store"]) / "summary.parquet")
    assert len(summary) == 3, "reduction dropped the previously onboarded slots"


def test_reduction_survives_re_onboarding_one_changed_slot(site):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")

    _slot_csv(site["raw"] / "20250101_0030_test.csv", 6, seed=99)
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")

    import pandas as pd
    summary = pd.read_parquet(_reduction(site["store"]) / "summary.parquet")
    assert len(summary) == 2


# ---------------------------------------------------------------------------
# A stored slot is reduced as the columns its raw file actually had
# ---------------------------------------------------------------------------

def test_column_sets_are_recorded_per_slot(site):
    site["switch_profile_at"]("2025-01-01T00:30:00Z")
    site["add_slot"]("20250101_0030", n_cols=7, seed=2)
    site["cli"]("onboard", "ec")

    store = Store.open(site["store"])
    slots = sorted(store.manifest.file_index, key=lambda s: s.timestamp)
    assert len(store.manifest.column_sets) == 2, store.manifest.column_sets
    assert slots[0].column_set != slots[1].column_set

    early, late = store.file_columns(slots[0]), store.file_columns(slots[1])
    assert not any("CH4" in c for c in early), early
    assert any("CH4" in c for c in late), late


def test_a_padded_slot_reads_back_without_its_phantom_columns(site):
    """The daily parquet is padded to the store-wide schema; reduction is not."""
    site["switch_profile_at"]("2025-01-01T00:30:00Z")
    site["add_slot"]("20250101_0030", n_cols=7, seed=2)
    site["cli"]("onboard", "ec")

    store = Store.open(site["store"])
    early = sorted(store.manifest.file_index, key=lambda s: s.timestamp)[0]

    padded = store.read_file(early)
    assert any("CH4" in c for c in padded.columns), "expected padding to happen"
    assert padded[[c for c in padded.columns if "CH4" in c][0]].isna().all()

    as_stored = store.read_file_as_stored(early)
    assert not any("CH4" in c for c in as_stored.columns)


def test_reduction_does_not_invent_columns_for_unmeasured_variables(site):
    site["switch_profile_at"]("2025-01-01T00:30:00Z")
    site["add_slot"]("20250101_0030", n_cols=7, seed=2)
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")

    import pandas as pd
    summary = pd.read_parquet(_reduction(site["store"]) / "summary.parquet")
    ch4 = [c for c in summary.columns if "CH4" in c]
    assert ch4, "the v2 slot should contribute CH4 summary columns"
    # Exactly one of the two slots measured CH4; the other must be null, not
    # a statistic computed over a column of padding.
    for c in ch4:
        assert summary[c].isna().sum() >= 1, c


# ---------------------------------------------------------------------------
# The CLI refuses what it does not understand
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("argv,pattern", [
    (("onboard", "bogus"), "Unknown stream"),
    (("reduce", "ec"), "takes no sub-command"),
    (("process", "ec"), "takes no sub-command"),
    (("bogus",), "Unknown command"),
])
def test_unknown_nouns_are_errors(site, argv, pattern, capsys):
    """`onboard biomet` used to run EC onboarding and report success."""
    with pytest.raises(SystemExit):
        site["cli"](*argv)
    assert pattern in capsys.readouterr().err


def test_onboard_accepts_its_streams(site):
    site["cli"]("onboard", "ec")           # explicit stream
    site["cli"]("onboard")                 # all streams
    assert len(Store.open(site["store"]).manifest.file_index) == 2

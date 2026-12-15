"""Each column's spike count per half-hour, kept by the reduction (recipe 52,
fluxit-253): the despiker's ``<col>_spikes`` reaches the summary as
``spikes_<col>``, and the diagnostics API gives one half-hour's count, or
over a period the median and the total."""
from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_summary_measured_counts import _MD

from fluxit import run as fluxit_run
from fluxit.onboard_products import compute_slot_summary
from fluxit.steps.raw.despike_raw_data import SPIKES_PREFIX, spike_counts
from fluxit.store import FileEntry, Store
from fluxit.visualization import ViewRequest, read_view
from fluxit.visualization import spike_counts as view_spike_counts

_N_ROWS = 600
_COLUMNS = ("U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B")
#: The samples made spikes, per column and slot: single samples and, in W,
#: a run of two (Vickers & Mahrt's runs of at most three samples).
_SPIKES = {
    0: {"W@A": (50, 200, 201, 400), "CO2_MIXING_RATIO@B": (120, 480)},
    1: {"W@A": (300,), "H2O_MIXING_RATIO@B": (77, 333, 555)},
}
_SIGMA = {"U@A": 0.4, "V@A": 0.1, "W@A": 0.2, "T_SONIC@A": 0.3,
          "CO2_MIXING_RATIO@B": 5e-6, "H2O_MIXING_RATIO@B": 0.5e-3}
_MEAN = {"U@A": 2.0, "V@A": 0.0, "W@A": 0.0, "T_SONIC@A": 290.0,
         "CO2_MIXING_RATIO@B": 400e-6, "H2O_MIXING_RATIO@B": 10e-3}


def _write_slot(path, seed, spikes):
    """White noise with spikes of 15 standard deviations at known samples."""
    rng = np.random.default_rng(seed)
    cols = {c: _MEAN[c] + _SIGMA[c] * rng.standard_normal(_N_ROWS) for c in _COLUMNS}
    for c, where in spikes.items():
        cols[c][list(where)] += 15 * _SIGMA[c]
    text = [",".join(f"{cols[c][i]:.6g}" for c in _COLUMNS) for i in range(_N_ROWS)]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def reduced(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("spikes")
    raw, out, store_dir = tmp / "raw", tmp / "out", tmp / "store"
    raw.mkdir()
    out.mkdir()
    md = tmp / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    ini = tmp / "project.ini"
    ini.write_text(
        "[project]\nid = SP\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _write_slot(raw / f"{stamp}_test.csv", seed=i + 11, spikes=_SPIKES[i])
    argv0 = sys.argv
    try:
        for argv in (("onboard",), ("reduce",)):
            sys.argv = ["python", *argv, "--project-settings", str(ini)]
            fluxit_run.main()
    finally:
        sys.argv = argv0
    summary = pd.read_parquet(Store(store_dir).reduction_dir_for(1800) / "summary.parquet")
    return {"summary": summary.sort_values("timestamp").reset_index(drop=True),
            "store": store_dir}


def test_the_reduction_keeps_each_column_s_spike_count(reduced):
    s = reduced["summary"]
    assert len(s) == 2
    for i in (0, 1):
        for col in _COLUMNS:
            expected = len(_SPIKES[i].get(col, ()))
            assert s[f"spikes_{col}"][i] == expected, (i, col)


def test_the_api_gives_one_half_hour_s_count(reduced):
    store = Store(reduced["store"])
    first = int(pd.Timestamp(reduced["summary"]["timestamp"][0]).timestamp())
    view = read_view(store.root, ViewRequest(("W@A",), (first,)))
    spikes = view.spikes["W@A"]
    assert spikes.unit == "samples"
    assert spikes.periods == (first,) and spikes.counts == (4.0,)
    assert (spikes.count, spikes.median, spikes.total) == (1, 4.0, 4)


def test_the_api_gives_a_period_s_median_and_total(reduced):
    periods = tuple(int(pd.Timestamp(t).timestamp()) for t in reduced["summary"]["timestamp"])
    view = read_view(Store(reduced["store"]).root, ViewRequest(("W@A", "H2O_MIXING_RATIO@B"), periods))
    w, h2o = view.spikes["W@A"], view.spikes["H2O_MIXING_RATIO@B"]
    assert w.counts == (4.0, 1.0) and (w.median, w.total) == (2.5, 5)
    assert h2o.counts == (0.0, 3.0) and (h2o.median, h2o.total) == (1.5, 3)


def test_spike_counts_take_the_columns_of_the_frame_as_plain_ints():
    d = pd.DataFrame({"W@A": [0.0], "DIAG@A": [0.0]})
    raw = {"W@A_spikes": SimpleNamespace(magnitude=3.0), "W@A_spike_events": 2,
           "GONE@A_spikes": 9, "qc.itc.w": 0.5}
    out = spike_counts(raw, d)
    assert out == {f"{SPIKES_PREFIX}W@A": 3}
    assert type(out[f"{SPIKES_PREFIX}W@A"]) is int


def test_the_summary_row_keeps_the_counts_it_is_given():
    df = pd.DataFrame({"W@A": np.linspace(-1, 1, 20), "DIAG@A": np.zeros(20)})
    row = compute_slot_summary(df, ["W@A", "DIAG@A"], timestamp="2025-01-01 00:30",
                               filename="f", file_id="", qc_raw={"spikes_W@A": 0, "qc.itc.w": 0.1})
    assert row["spikes_W@A"] == 0
    # A column the despiker did not run on has no count, not 0.
    assert "spikes_DIAG@A" not in row


def _store(tmp_path, counts):
    store = Store.create(tmp_path / "station.fluxit", tmp_path)
    store.manifest.column_schema = ["W@A"]
    store.manifest.column_sets = [["W@A"]]
    start = 1704067200
    n = len(counts)
    store.manifest.file_index = [FileEntry(start + 1800 * i, "2024-01-01", i, 4, f"f{i}", 0, [4])
                                 for i in range(n)]
    store.write_daily_parquet("2024-01-01", [pd.DataFrame({"W@A": [1., 2., 3., 4.]})] * n)
    store.save_manifest()
    root = store.reduction_dir_for(1800)
    root.mkdir(parents=True, exist_ok=True)
    stamps = pd.to_datetime([start + 1800 * i for i in range(n)], unit="s")
    pd.DataFrame({"timestamp": stamps, "mean_W@A": [0.] * n, "spikes_W@A": counts}).to_parquet(
        root / "summary.parquet", index=False)
    return store.root, tuple(start + 1800 * i for i in range(n))


def test_a_half_hour_without_a_count_is_left_out_of_the_median_and_total(tmp_path):
    root, periods = _store(tmp_path, [2.0, np.nan, 7.0, 0.0])
    spikes = read_view(root, ViewRequest(("W@A",), periods)).spikes["W@A"]
    assert spikes.count == 3 and spikes.median == 2.0 and spikes.total == 9
    assert spikes.periods == periods
    assert math.isnan(spikes.counts[1])


def test_no_count_gives_no_spikes(tmp_path):
    root, periods = _store(tmp_path, [np.nan, np.nan])
    assert "W@A" not in read_view(root, ViewRequest(("W@A",), periods)).spikes
    summary = pd.DataFrame({"timestamp": pd.to_datetime([periods[0]], unit="s", utc=True),
                            "mean_W@A": [0.0]})
    assert view_spike_counts("W@A", summary) is None

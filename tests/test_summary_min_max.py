"""The reduction's summary keeps each variable's per-half-hour extremes.

High-frequency columns: ``min_<col>`` / ``max_<col>``, the lowest and highest
of the samples ``n_valid_<col>`` counts: after the reduction's screening and
despiking, in the sonic's frame, before the gap fill, the rotation and the
time-lag shift. Biomet: ``min_bm_<var>`` /
``max_bm_<var>`` / ``n_valid_bm_<var>`` over the stored records overlapping
the slot. Recipe 35 (fluxit-171, DESIGN.md D34).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
from test_summary_measured_counts import _MD, _N_ROWS, _write_slot

from fluxit import run as fluxit_run
from fluxit.biomet import BiometBundle, _aggregate_to_slots
from fluxit.onboard_products import compute_slot_summary, measured_extremes
from fluxit.reduce import _overlay_biomet_on_summary
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store
from fluxit.visualization import read_products


def _row(df, measured_counts=None):
    return compute_slot_summary(df, list(df.columns), timestamp="2025-01-01 00:00:00",
                                filename="f", file_id="", measured_counts=measured_counts)


# ── compute_slot_summary ────────────────────────────────────────────────────

def test_a_synthetic_slot_s_minimum_and_maximum_are_its_extreme_samples():
    x = np.array([3.0, -1.5, np.nan, 7.25, 0.0, np.inf])
    row = _row(pd.DataFrame({"x": x}))
    assert row["min_x"] == -1.5
    assert row["max_x"] == 7.25
    assert row["n_valid_x"] == 4


def test_a_column_with_no_sample_has_no_extremes():
    row = _row(pd.DataFrame({"x": [np.nan] * 5}))
    assert np.isnan(row["min_x"]) and np.isnan(row["max_x"])
    # Filled samples the screening never measured: none either.
    row = _row(pd.DataFrame({"x": np.linspace(1.0, 2.0, 5)}), measured_counts={"x": 0})
    assert np.isnan(row["min_x"]) and np.isnan(row["max_x"])


def test_the_measured_extremes_are_the_summary_s_where_given():
    # What the interpolation leaves of [1, nan, nan, 9]: the fill is not a
    # sample, and a column the extremes do not name keeps the frame's.
    filled = pd.DataFrame({"x": [1.0, 2.0, 3.0, 9.0], "y": [5.0, -2.0, 0.0, 1.0]})
    before = pd.DataFrame({"x": [1.0, np.nan, np.nan, 9.0], "label": ["a"] * 4})
    extremes = measured_extremes(before)
    assert extremes == {"x": (1.0, 9.0)}
    row = compute_slot_summary(filled, ["x", "y"], timestamp="2025-01-01 00:00:00",
                               filename="f", file_id="", measured_counts={"x": 2},
                               measured_extremes={"x": (1.0, 8.5)})
    assert (row["min_x"], row["max_x"]) == (1.0, 8.5)
    assert (row["min_y"], row["max_y"]) == (-2.0, 5.0)
    assert all(np.isnan(v) for v in measured_extremes(pd.DataFrame({"x": [np.nan]}))["x"])


def test_one_measured_sample_is_its_own_minimum_and_maximum():
    # The interpolation stretches it over the slot: no std, but its value.
    row = _row(pd.DataFrame({"x": np.full(10, 4.2)}), measured_counts={"x": 1})
    assert np.isnan(row["std_x"])
    assert row["min_x"] == row["max_x"] == 4.2


# ── the reduction end to end ────────────────────────────────────────────────

def _bm_csv(path, n=60):
    """One-minute ICOS L2 records over the first hour, TA a sawtooth."""
    t0 = pd.Timestamp("2025-01-01 00:00")
    rows = ["TIMESTAMP_START,TIMESTAMP_END,TA,RH"]
    for i in range(n):
        a, b = t0 + pd.Timedelta(minutes=i), t0 + pd.Timedelta(minutes=i + 1)
        ta = "-9999" if i == 7 else f"{5.0 + (i * 7) % 11 * 0.5:.2f}"
        rows.append(f"{a:%Y%m%d%H%M},{b:%Y%m%d%H%M},{ta},{60 + i * 0.1:.2f}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def reduced(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("minmax")
    raw, out, store_dir = tmp / "raw", tmp / "out", tmp / "store"
    raw.mkdir(); out.mkdir()
    md = tmp / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    _bm_csv(tmp / "bm.csv")
    ini = tmp / "project.ini"
    ini.write_text(
        "[project]\nid = MM\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store_dir}\n\n"
        f"[biomet]\ndata_file = {tmp / 'bm.csv'}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    files = []
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        f = raw / f"{stamp}_test.csv"
        _write_slot(f, seed=i + 1)
        files.append(f)
    argv0 = sys.argv
    try:
        for argv in (("onboard",), ("reduce",)):
            sys.argv = ["python", *argv, "--project-settings", str(ini)]
            fluxit_run.main()
    finally:
        sys.argv = argv0
    summary = pd.read_parquet(Store(store_dir).reduction_dir_for(1800) / "summary.parquet")
    return {"summary": summary.sort_values("timestamp").reset_index(drop=True),
            "files": files, "store": store_dir}


_COLUMNS = ("U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B")


def test_the_reduction_keeps_the_extremes_of_the_samples_n_valid_counts(reduced):
    s = reduced["summary"]
    assert len(s) == 2
    for i, f in enumerate(reduced["files"]):
        raw = pd.read_csv(f, header=None).to_numpy(float)
        for j, col in enumerate(_COLUMNS):
            measured = raw[np.isfinite(raw[:, j]), j]
            # Nothing in this slot is screened out: n_valid is the file's
            # count, and the extremes are the file's -- the wind's in the
            # sonic's frame (before the rotation), the CO2's without its
            # 400-sample gap filled or its time lag applied.
            assert int(s[f"n_valid_{col}"][i]) == measured.size, col
            assert float(s[f"min_{col}"][i]) == pytest.approx(measured.min(), rel=1e-12), col
            assert float(s[f"max_{col}"][i]) == pytest.approx(measured.max(), rel=1e-12), col
            lo, mean, hi = (float(s[f"{k}_{col}"][i]) for k in ("min", "mean", "max"))
            assert lo < mean < hi, col
    assert list(s["n_valid_CO2_MIXING_RATIO@B"]) == [_N_ROWS - 400] * 2


def test_the_reduction_keeps_each_biomet_variable_s_extremes_and_count(reduced):
    s = reduced["summary"]
    records = Store(reduced["store"]).read_biomet()
    for i, slot in enumerate(pd.to_datetime(s["timestamp"])):
        start = int(pd.Timestamp(slot).timestamp())
        inside = records[(records[BIOMET_TS_START] < start + 1800)
                         & (records[BIOMET_TS_END] > start)]
        for var in ("TA", "RH"):
            vals = pd.to_numeric(inside[var], errors="coerce").dropna()
            assert float(s[f"min_bm_{var}"][i]) == vals.min(), var
            assert float(s[f"max_bm_{var}"][i]) == vals.max(), var
            assert int(s[f"n_valid_bm_{var}"][i]) == len(vals), var
            assert float(s[f"min_bm_{var}"][i]) <= float(s[f"bm_{var}"][i]) \
                <= float(s[f"max_bm_{var}"][i])
    # The first half-hour's TA misses one of its 30 minutes.
    assert list(s["n_valid_bm_TA"]) == [29, 30]
    assert list(s["n_valid_bm_RH"]) == [30, 30]
    # No new column reads as a biomet variable.
    assert not [c for c in s.columns if c.startswith(("bm_min_", "bm_max_", "bm_n_"))]


def test_read_products_returns_the_extremes(reduced):
    keys = ("min_W@A", "max_W@A", "n_valid_W@A", "min_bm_TA", "max_bm_TA", "n_valid_bm_TA")
    frame = read_products(reduced["store"], "summary", keys, slot_seconds=1800)
    assert len(frame) == 2
    for k in keys:
        assert frame[k].notna().all(), k
        assert frame[k].tolist() == reduced["summary"][k].tolist(), k


# ── the biomet pieces ───────────────────────────────────────────────────────

def test_slot_aggregation_reports_extremes_only_when_asked():
    start = np.array([0, 600, 1200, 1800, 2400], dtype="int64")
    end = start + 600
    df = pd.DataFrame({"TA": [280.0, np.nan, 283.5, 279.0, 279.5], "P": [0.0, 0.2, 0.0, 0.0, 0.1]})
    plain = _aggregate_to_slots(df, ["TA", "P"], start, end, 1800)
    extremes: dict = {}
    asked = _aggregate_to_slots(df, ["TA", "P"], start, end, 1800, extremes=extremes)
    assert asked == plain
    assert extremes[0]["TA"] == (280.0, 283.5, 2)
    assert extremes[0]["P"] == (0.0, 0.2, 3)
    assert extremes[1800]["TA"] == (279.0, 279.5, 2)


def test_the_overlay_writes_the_extremes_beside_the_echo():
    epoch = int(pd.Timestamp("2025-01-01 00:00", tz="UTC").timestamp())
    bundle = BiometBundle(enabled=True, by_slot={epoch: {"TA": 281.0}}, vars=["TA"],
                          units={"TA": "K"}, use_for_td=True,
                          extremes={epoch: {"TA": (279.0, 283.0, 30)}})
    rows = [{"timestamp": pd.Timestamp("2025-01-01 00:00", tz="UTC")}]
    assert _overlay_biomet_on_summary({}, rows, bundle) == 1
    assert rows[0] == {"timestamp": rows[0]["timestamp"], "bm_TA": 281.0,
                       "min_bm_TA": 279.0, "max_bm_TA": 283.0, "n_valid_bm_TA": 30}

"""The summary's ``n_valid`` counts measured samples, not interpolated ones.

The reduction interpolates every gap of the science columns (linear, no gap
limit, both directions) before the summary is taken, so the finite count of
the frame it summarises is the slot's length whatever was measured: a slot
with 17 % of its CH4 read 100 % valid (fluxit-066, csi-week 2023-05-03 15:00
UTC). Since recipe v13 the count is taken just before ``interpolate_gaps``.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.onboard_products import (
    compute_slot_summary,
    ec_classing_rh,
    finite_counts,
    measured_means,
)
from fluxit.store import Store


def _summary_row(df, measured_counts=None):
    return compute_slot_summary(df, list(df.columns), timestamp="2025-01-01 00:00:00",
                                filename="f", file_id="", measured_counts=measured_counts)


# ── finite_counts ───────────────────────────────────────────────────────────

def test_finite_counts_counts_finite_numeric_values_only():
    df = pd.DataFrame({
        "a": [1.0, np.nan, 3.0, np.inf],
        "b": pd.array([1, None, 3, 4], dtype="Int64"),
        "flag": [True, False, True, True],
        "label": ["x", "y", "z", "w"],
    })
    assert finite_counts(df) == {"a": 2, "b": 3, "flag": 4}


# ── compute_slot_summary ────────────────────────────────────────────────────

def test_without_measured_counts_n_valid_is_the_frames_finite_count():
    df = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0]})
    row = _summary_row(df)
    assert row["n_valid_x"] == 3 and row["n_total_x"] == 4


def test_measured_counts_are_the_n_valid_and_the_moments_stay_the_frames():
    # What the interpolation leaves: 10 values of which 3 were measured.
    filled = pd.DataFrame({"x": np.linspace(1.0, 10.0, 10), "y": np.arange(10.0)})
    row = _summary_row(filled, measured_counts={"x": 3})
    assert row["n_valid_x"] == 3
    assert row["n_total_x"] == 10
    assert row["mean_x"] == pytest.approx(5.5)
    assert row["std_x"] == pytest.approx(np.std(np.linspace(1.0, 10.0, 10), ddof=1))
    # A column the counts do not name keeps the frame's own count.
    assert row["n_valid_y"] == 10


def test_measured_means_are_the_slot_means_of_the_finite_samples():
    df = pd.DataFrame({
        "a": np.r_[np.arange(20.0), np.full(5, np.nan)],
        "few": np.r_[np.arange(10.0), np.full(15, np.nan)],
        "label": ["x"] * 25,
    })
    assert measured_means(df) == {"a": pytest.approx(9.5), "few": None}


def test_the_classing_rh_takes_the_measured_means_and_the_moments_stay_the_frames():
    # Task 110: the reduction's filled series put the H2O mean 15.6 % low on
    # sj-0707; process averages the measured samples.
    n = 100
    h2o, ts, pa = "H2O_MIXING_RATIO@B", "T_SONIC@A", "PA@B"
    df = pd.DataFrame({h2o: np.full(n, 12e-3), ts: np.full(n, 290.0), pa: np.full(n, 1.0e5)})
    row = compute_slot_summary(df, list(df.columns), timestamp="2025-01-01 00:00:00",
                               filename="f", file_id="", T_col=ts, P_col=pa, h2o_col=h2o,
                               measured_means={h2o: 10e-3})
    assert row["rh_ec_h2o"] == pytest.approx(10e-3)
    # A column the means do not name: the frame's.
    assert row["rh_ec_ts"] == pytest.approx(290.0)
    assert row["rh_ec_pa"] == pytest.approx(1.0e5)
    assert row[f"mean_{h2o}"] == pytest.approx(12e-3)
    expected = ec_classing_rh(h2o_mean=10e-3, h2o_form="MR", t_sonic_k=290.0, p_pa=1.0e5,
                              sonic_id="A")
    assert row["rh"] == pytest.approx(expected) and row["rh_ec"] == pytest.approx(expected)
    framed = compute_slot_summary(df, list(df.columns), timestamp="2025-01-01 00:00:00",
                                  filename="f", file_id="", T_col=ts, P_col=pa, h2o_col=h2o)
    assert framed["rh_ec_h2o"] == pytest.approx(12e-3)
    assert framed["rh"] > row["rh"] + 5.0


def test_one_measured_sample_stretched_over_the_slot_has_no_moments():
    # limit_direction="both" turns one sample into a constant column: its std
    # would read 0, which is not a measurement.
    stretched = pd.DataFrame({"x": np.full(10, 4.2)})
    row = _summary_row(stretched, measured_counts={"x": 1})
    assert row["n_valid_x"] == 1
    for moment in ("mean", "std", "median", "skew", "kurt"):
        assert np.isnan(row[f"{moment}_x"]), moment
    two = _summary_row(pd.DataFrame({"x": np.linspace(1.0, 2.0, 10)}),
                       measured_counts={"x": 2})
    assert np.isfinite(two["std_x"])


# ── the reduction end to end ────────────────────────────────────────────────

_MD = """[Site]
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

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B
expected_cols = 6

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

[metadata.defaults]
profile_id = v1
"""

_N_ROWS = 600
_GAP = slice(100, 500)          # CO2 missing for 400 of the 600 samples


def _write_slot(path, seed):
    rng = np.random.default_rng(seed)
    cols = [
        2.0 + 0.4 * rng.standard_normal(_N_ROWS),
        0.1 * rng.standard_normal(_N_ROWS),
        0.2 * rng.standard_normal(_N_ROWS),
        290.0 + 0.3 * rng.standard_normal(_N_ROWS),
        400e-6 + 5e-6 * rng.standard_normal(_N_ROWS),
        10e-3 + 0.5e-3 * rng.standard_normal(_N_ROWS),
    ]
    text = [[f"{c[i]:.6g}" for c in cols] for i in range(_N_ROWS)]
    for i in range(_GAP.start, _GAP.stop):
        text[i][4] = "NaN"
    path.write_text("\n".join(",".join(r) for r in text) + "\n", encoding="utf-8")


@pytest.fixture
def reduced(tmp_path, monkeypatch):
    raw, out, store_dir = tmp_path / "raw", tmp_path / "out", tmp_path / "store"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = NV\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _write_slot(raw / f"{stamp}_test.csv", seed=i + 1)
    for argv in (("onboard", "ec"), ("reduce",)):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()
    return pd.read_parquet(Store(store_dir).reduction_dir_for(1800) / "summary.parquet")


def test_the_reduction_summary_counts_the_gap_as_missing(reduced):
    assert len(reduced) == 2
    measured = _N_ROWS - (_GAP.stop - _GAP.start)
    co2 = "CO2_MIXING_RATIO@B"
    # Before recipe v13 this read 600 less the time lag's roll-off: the
    # interpolation had filled the 400 missing samples.
    assert list(reduced[f"n_valid_{co2}"]) == [measured, measured]
    assert list(reduced[f"n_total_{co2}"]) == [_N_ROWS, _N_ROWS]
    # The interpolated series is still what the moments describe.
    assert reduced[f"std_{co2}"].notna().all()
    # Complete columns: every sample measured, none lost to the gap.
    assert list(reduced["n_valid_W@A"]) == [_N_ROWS, _N_ROWS]
    assert list(reduced["n_valid_H2O_MIXING_RATIO@B"]) == [_N_ROWS, _N_ROWS]


# ── the classing RH from the measured samples (task 110) ───────────────────

_H2O_GAP = slice(100, 301)      # H2O missing over the crest of its cycle


def _write_h2o_gap_slot(path, seed):
    """A slot whose H2O runs one cycle of a sine and misses its crest: the
    linear fill across the gap is a chord under the curve, so the filled
    series' mean is not the measured samples' (about 6 % apart)."""
    rng = np.random.default_rng(seed)
    i = np.arange(_N_ROWS)
    cols = [
        2.0 + 0.4 * rng.standard_normal(_N_ROWS),
        0.1 * rng.standard_normal(_N_ROWS),
        0.2 * rng.standard_normal(_N_ROWS),
        290.0 + 0.3 * rng.standard_normal(_N_ROWS),
        400e-6 + 5e-6 * rng.standard_normal(_N_ROWS),
        10e-3 + 2e-3 * np.sin(2 * np.pi * i / _N_ROWS) + 0.02e-3 * rng.standard_normal(_N_ROWS),
    ]
    text = [[f"{c[k]:.6g}" for c in cols] for k in range(_N_ROWS)]
    for k in range(_H2O_GAP.start, _H2O_GAP.stop):
        text[k][5] = "NaN"
    path.write_text("\n".join(",".join(r) for r in text) + "\n", encoding="utf-8")


def test_the_classing_rh_is_formed_from_the_measured_h2o_not_the_fill(tmp_path, monkeypatch):
    raw, out, store_dir = tmp_path / "raw", tmp_path / "out", tmp_path / "store"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = NV\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    f = raw / "20250101_0000_test.csv"
    _write_h2o_gap_slot(f, seed=3)
    for argv in (("onboard", "ec"), ("reduce",)):
        monkeypatch.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()
    s = pd.read_parquet(Store(store_dir).reduction_dir_for(1800) / "summary.parquet")
    assert len(s) == 1
    h2o = pd.read_csv(f, header=None)[5].to_numpy(float)
    measured = float(np.nanmean(h2o))
    k = np.arange(_N_ROWS)
    ok = np.isfinite(h2o)
    filled = float(np.interp(k, k[ok], h2o[ok]).mean())
    assert abs(filled / measured - 1) > 0.03          # the test can tell them apart
    col = "H2O_MIXING_RATIO@B"
    assert int(s[f"n_valid_{col}"].iloc[0]) == int(ok.sum())
    assert float(s["rh_ec_h2o"].iloc[0]) == pytest.approx(measured, rel=1e-6)
    # The moments stay the filled series' (D20).
    assert abs(float(s[f"mean_{col}"].iloc[0]) / measured - 1) > 0.03
    # rh is the classing RH of those means.
    expected = ec_classing_rh(h2o_mean=float(s["rh_ec_h2o"].iloc[0]), h2o_form="MR",
                              t_sonic_k=float(s["rh_ec_ts"].iloc[0]),
                              p_pa=None, elevation_m=40.0, sonic_id="A")
    assert float(s["rh"].iloc[0]) == pytest.approx(expected, rel=1e-9)

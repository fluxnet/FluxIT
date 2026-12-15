"""The stored cross-correlations are taken before the time-lag compensation
(recipe v33, fluxit-140; Grey, 17 Nov).

The reduction's covmax step shifts each gas onto w; the CCFs used to be
taken after it, so every one peaked at zero -- a residual nobody asked for.
They are now taken on the slot as it stands just before the step (rotated,
detrended, not yet shifted) and peak at the lag found. The spectra,
cospectra, ACFs and the summary stay those of the compensated frame.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from test_visualization import view_store as view_store  # noqa: PLC0414

from fluxit import run as fluxit_run
from fluxit.onboard_products import SpectralSettings, compute_slot_spectra
from fluxit.reduce import REDUCTION_RECIPE_VERSION
from fluxit.store import Store
from fluxit.visualization import ViewRequest, read_view
from fluxit.visualization_overview import temporal_view

W, CO2, H2O = "W@A", "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"


# ── compute_slot_spectra: ccf_columns replaces a series in the CCFs only ───

def _frames(fs=10.0, n=6000, lag=7, seed=11):
    """A gas that lags w by ``lag`` samples, as measured and as aligned."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    measured = np.roll(w, lag) + 0.2 * rng.standard_normal(n)
    aligned = np.full(n, np.nan)
    aligned[:-lag] = measured[lag:]          # what the time-lag step leaves
    return pd.DataFrame({W: w, CO2: aligned}), measured


def _row(df, **kw):
    return compute_slot_spectra(df, [W, CO2], 10.0, timestamp="2025-01-01 00:00:00",
                                file_id="x", settings=SpectralSettings(), **kw)


def test_the_ccf_takes_the_given_series_and_peaks_at_the_lag():
    df, measured = _frames()
    after, before = _row(df), _row(df, ccf_columns={CO2: measured})
    lags = before["acf_lags"]
    key = f"CCF_{CO2}_{W}"                       # the gas sorts first
    assert lags[int(np.argmax(after[key]))] == 0.0
    # A positive lag of CCF_<gas>_<w> is the gas arriving late.
    assert lags[int(np.argmax(before[key]))] == np.float32(0.7)


def test_everything_but_the_ccf_is_the_frames_own():
    df, measured = _frames()
    after, before = _row(df), _row(df, ccf_columns={CO2: measured})
    assert before.keys() == after.keys()
    for key, value in after.items():
        if key.startswith("CCF_"):
            continue
        if isinstance(value, (np.ndarray, list, float)):
            np.testing.assert_array_equal(before[key], value, err_msg=key)
        else:
            assert before[key] == value, key


def test_no_ccf_columns_is_the_frame_alone():
    df, _ = _frames()
    plain, empty = _row(df), _row(df, ccf_columns={})
    np.testing.assert_array_equal(plain[f"CCF_{CO2}_{W}"], empty[f"CCF_{CO2}_{W}"])


def test_a_given_series_that_is_not_finite_leaves_its_ccfs_missing():
    df, measured = _frames()
    measured = measured.copy()
    measured[:] = np.nan
    row = _row(df, ccf_columns={CO2: measured})
    assert np.isnan(row[f"CCF_{CO2}_{W}"]).all()
    assert np.isfinite(row[f"ACF_{CO2}"]).all()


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

_N_ROWS = 3000
#: The gases' delays behind w, in samples at 10 Hz: inside the covmax
#: window of a closed path with no nominal lag (0 to 0.3 s), off its edges,
#: where the step would fall back to the nominal 0 and shift nothing.
_LAGS = {CO2: 2, H2O: 1}


def _write_slot(path, seed):
    rng = np.random.default_rng(seed)
    w = 0.3 * rng.standard_normal(_N_ROWS)
    cols = [
        2.0 + 0.4 * rng.standard_normal(_N_ROWS),
        0.1 * rng.standard_normal(_N_ROWS),
        w,
        290.0 + 0.3 * rng.standard_normal(_N_ROWS),
        400e-6 + 20e-6 * np.roll(w, _LAGS[CO2]) + 1e-6 * rng.standard_normal(_N_ROWS),
        10e-3 + 2e-3 * np.roll(w, _LAGS[H2O]) + 0.1e-3 * rng.standard_normal(_N_ROWS),
    ]
    text = "\n".join(",".join(f"{c[i]:.8g}" for c in cols) for i in range(_N_ROWS))
    path.write_text(text + "\n", encoding="utf-8")


def _reduce(tmp_path, monkeypatch):
    raw, out, store_dir = tmp_path / "raw", tmp_path / "out", tmp_path / "store"
    raw.mkdir()
    out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = CL\nversion = 0.0.1\n"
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
        monkeypatch.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()
    red = Store(store_dir).reduction_dir_for(1800)
    return (pd.read_parquet(red / "summary.parquet"),
            pd.read_parquet(red / "spectra"), pd.read_parquet(red / "correlations"))


def test_the_reduction_stores_ccfs_that_peak_at_the_lag_found(tmp_path, monkeypatch):
    assert REDUCTION_RECIPE_VERSION >= 33
    summary, spectra, corr = _reduce(tmp_path, monkeypatch)
    assert len(summary) == len(corr) == len(spectra) == 2
    for gas, lag in _LAGS.items():
        # The covmax step found the constructed delay and shifted it ...
        np.testing.assert_allclose(summary[f"timelag_applied_{gas}"].astype(float), lag / 10)
        for _, row in corr.iterrows():
            lags, ccf = np.asarray(row["acf_lags"]), np.asarray(row[f"CCF_{gas}_{W}"])
            # ... and the stored CCF peaks there, not at zero.
            assert lags[int(np.argmax(ccf))] == np.float32(lag / 10), gas
            assert ccf[int(np.argmin(np.abs(lags)))] < 0.2 * ccf.max(), gas
        # The covariance the spectra rows keep is the compensated frame's:
        # the gas on w at the found lag, almost perfectly correlated.
        r = (spectra[f"fft_cov_{gas}_{W}"]
             / np.sqrt(spectra[f"fft_var_{gas}"] * spectra[f"fft_var_{W}"]))
        assert (r > 0.9).all(), gas


# ── the Viz labels ──────────────────────────────────────────────────────────

def test_viz_says_the_ccf_is_before_time_lag_compensation(view_store):
    root, start = view_store
    one = read_view(root, ViewRequest(("U@A", CO2), (start,)))
    assert one.correlation.y_label == "Cross-correlation before time-lag compensation"
    many = read_view(root, ViewRequest(("U@A", CO2), (start, start + 1800)))
    assert many.correlation.y_label == "|Cross-correlation| before time-lag compensation"
    maps = temporal_view(root, ViewRequest(("U@A", CO2), (start, start + 1800)))
    assert [m.title for m in maps.maps][1] == "Cross-correlation before time-lag compensation"
    assert "residual" not in maps.caption.lower()

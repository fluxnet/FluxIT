"""The view's white noise (fluxit-247): over a period, the median
autocovariance lag by lag with its Lenschow fit and the median of the
half-hourly noise values; for one half-hour, its own."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fluxit.lenschow_noise import LAGS, LINEAR, TOO_FEW_MEASURED, TWO_THIRDS
from fluxit.onboard_products import (
    NOISE_COLUMNS,
    SpectralSettings,
    compute_slot_spectra,
)
from fluxit.steps.flux.spectral_assessment_io import write_diagnostics
from fluxit.store import FileEntry, Store
from fluxit.visualization import ViewRequest, read_view, white_noise

START = 1704067200
COLUMNS = ["U@A", "V@A", "W@A", "CO2_MIXING_RATIO@B"]
GRID10 = np.round(np.arange(-7, 8) / 10.0, 1)   # 10 Hz, lags -0.7..0.7 s
GRID20 = np.round(np.arange(-14, 15) / 20.0, 2)  # 20 Hz


def _model(grid, r0, c, noise, power=2.0 / 3.0):
    """R0 - C tau^(2/3) (or tau^power), with the noise at lag 0."""
    acv = r0 - c * np.abs(grid) ** power
    acv[grid == 0] += noise
    return acv.astype(np.float32)


def _noise_row(var, r0, c, why="", form=TWO_THIRDS):
    return {"NOISE_VAR_W@A": var, "NOISE_STD_W@A": np.sqrt(var),
            "NOISE_R0_W@A": r0, "NOISE_C_W@A": c, "NOISE_LAGS_W@A": LAGS,
            "NOISE_SE_W@A": 0.01, "NOISE_WHY_W@A": why, "NOISE_FORM_W@A": form}


def _store(tmp_path, rows):
    store = Store.create(tmp_path / "station.fluxit", tmp_path)
    store.manifest.column_schema = COLUMNS
    store.manifest.column_sets = [COLUMNS]
    n = len(rows)
    store.manifest.file_index = [FileEntry(START + 1800 * i, "2024-01-01", i, 4, f"f{i}", 0, [4])
                                 for i in range(n)]
    raw = pd.DataFrame({c: [1., 2., 3., 4.] for c in COLUMNS})
    store.write_daily_parquet("2024-01-01", [raw] * n)
    store.save_manifest()
    stamps = pd.to_datetime([START + 1800 * i for i in range(n)], unit="s")
    root = store.reduction_dir_for(1800)
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": stamps, "mean_W@A": [0.] * n}).to_parquet(
        root / "summary.parquet", index=False)
    (root / "correlations").mkdir()
    pd.DataFrame([{"timestamp": t, **r} for t, r in zip(stamps, rows, strict=True)]).to_parquet(
        root / "correlations" / "2024-01.parquet", index=False)
    return store.root, tuple(START + 1800 * i for i in range(n))


def _rows():
    return [
        {"acf_lags": GRID10.astype(np.float32), "ACV_W@A": _model(GRID10, 1., .5, .1),
         **_noise_row(.1, 1., .5)},
        {"acf_lags": GRID10.astype(np.float32), "ACV_W@A": _model(GRID10, 2., 1., .2),
         **_noise_row(.2, 2., 1.)},
        {"acf_lags": GRID10.astype(np.float32), "ACV_W@A": _model(GRID10, 3., 1.5, .3),
         **_noise_row(.3, 3., 1.5)},
        # Mostly filled: its values are listed, its curve is left out.
        {"acf_lags": GRID10.astype(np.float32), "ACV_W@A": _model(GRID10, 900., 1., 0.),
         **_noise_row(np.nan, 900., 1., TOO_FEW_MEASURED)},
        # Another sampling rate: its value counts, its curve is not on the grid.
        {"acf_lags": GRID20.astype(np.float32), "ACV_W@A": _model(GRID20, 500., 1., .25),
         **_noise_row(.25, 500., 1.)},
    ]


def test_a_period_gives_the_median_autocovariance_with_its_fit_and_the_median_noise(tmp_path):
    root, periods = _store(tmp_path, _rows())
    noise = read_view(root, ViewRequest(("W@A",), periods)).noise["W@A"]
    assert noise.median and noise.unit == "m/s"
    # Lag by lag, the middle of the three 10 Hz curves.
    ahead = GRID10[GRID10 >= 0]
    np.testing.assert_allclose(noise.lags, ahead, atol=1e-7)
    np.testing.assert_allclose(noise.autocovariance, _model(ahead, 2., 1., .2), rtol=1e-6)
    # Its fit is the model's, in the form the rows were fitted with, and
    # finds its noise.
    assert noise.form == TWO_THIRDS == noise.fit.form
    assert noise.forms == (TWO_THIRDS,) * 5
    assert noise.fit.reason == ""
    assert noise.fit.r0 == pytest.approx(2., rel=1e-5)
    assert noise.fit.c == pytest.approx(1., rel=1e-5)
    assert noise.fit.noise_variance == pytest.approx(.2, rel=1e-4)
    np.testing.assert_allclose(noise.fit_lags, ahead[1:LAGS + 1], atol=1e-7)
    # The median of the half-hourly estimates (four), not of the curve.
    assert noise.count == 4
    assert noise.noise_variance == pytest.approx(np.median([.1, .2, .3, .25]))
    assert noise.noise_std == pytest.approx(np.median(np.sqrt([.1, .2, .3, .25])))
    # Every half-hour's own values, in order.
    assert noise.periods == periods
    assert noise.reasons == ("", "", "", TOO_FEW_MEASURED, "")
    assert noise.variances[:3] == pytest.approx((.1, .2, .3))
    assert math.isnan(noise.variances[3])
    assert noise.r0s == pytest.approx((1., 2., 3., 900., 500.))
    assert noise.cs == pytest.approx((.5, 1., 1.5, 1., 1.))
    assert noise.fitted_lags == (LAGS,) * 5
    assert noise.ses == pytest.approx((.01,) * 5)


def test_one_half_hour_gives_its_own(tmp_path):
    root, periods = _store(tmp_path, _rows())
    noise = read_view(root, ViewRequest(("W@A",), periods[:1])).noise["W@A"]
    assert not noise.median and noise.count == 1
    np.testing.assert_allclose(noise.autocovariance, _model(GRID10[GRID10 >= 0], 1., .5, .1))
    # The reduction's fit, as stored.
    assert (noise.fit.r0, noise.fit.c, noise.fit.noise_variance) == (1., .5, .1)
    assert noise.noise_variance == .1 and noise.noise_std == pytest.approx(math.sqrt(.1))


def test_a_period_fitted_with_straight_lines_is_fitted_with_one(tmp_path):
    rows = [{"acf_lags": GRID10.astype(np.float32),
             "ACV_W@A": _model(GRID10, r0, c, v, power=1.0),
             **_noise_row(v, r0, c, form=LINEAR)}
            for r0, c, v in ((1., .5, .1), (2., 1., .2), (3., 1.5, .3))]
    root, periods = _store(tmp_path, rows)
    noise = read_view(root, ViewRequest(("W@A",), periods)).noise["W@A"]
    assert noise.form == LINEAR == noise.fit.form
    assert noise.fit.r0 == pytest.approx(2., rel=1e-5)
    assert noise.fit.c == pytest.approx(1., rel=1e-5)
    assert noise.fit.noise_variance == pytest.approx(.2, rel=1e-4)
    one = read_view(root, ViewRequest(("W@A",), periods[:1])).noise["W@A"]
    assert one.fit.form == LINEAR and one.fit.r0 == 1.


def test_the_lag_window_bounds_the_curve_not_the_fit(tmp_path):
    root, periods = _store(tmp_path, _rows())
    noise = read_view(root, ViewRequest(("W@A",), periods, lag_window=0.35)).noise["W@A"]
    np.testing.assert_allclose(noise.lags, [0., .1, .2, .3], atol=1e-7)
    assert noise.fit.r0 == pytest.approx(2., rel=1e-5)


def test_a_reduction_without_autocovariances_gives_no_noise(tmp_path):
    rows = [{"acf_lags": GRID10.astype(np.float32), "ACF_W@A": np.ones(15, np.float32)}]
    root, periods = _store(tmp_path, rows)
    assert read_view(root, ViewRequest(("W@A",), periods)).noise == {}
    assert white_noise("W@A", pd.DataFrame()) is None


def test_the_reductions_own_rows_read_back_as_they_were_written(tmp_path):
    """The real product path: compute_slot_spectra's rows, split and written
    by write_diagnostics, read by the view."""
    fs, n = 10.0, 6000
    rng = np.random.default_rng(3)
    spectra_rows, written = [], []
    for i in range(2):
        w = np.cumsum(rng.standard_normal(n)) * 0.01 + rng.standard_normal(n) * 0.05
        w -= np.convolve(w, np.ones(301) / 301, mode="same")
        df = pd.DataFrame({"W@A": w})
        row = compute_slot_spectra(df, ["W@A"], fs, timestamp=pd.Timestamp(START + 1800 * i, unit="s"),
                                   file_id=f"f{i}", settings=SpectralSettings())
        spectra_rows.append(row)
        written.append(row)
    root, periods = _store(tmp_path, [{"acf_lags": GRID10.astype(np.float32)}] * 2)
    reduction = Store(root).reduction_dir_for(1800)
    summary = [{"timestamp": pd.Timestamp(p, unit="s"), "mean_W@A": 0.} for p in periods]
    write_diagnostics(summary, spectra_rows, reduction)
    noise = read_view(root, ViewRequest(("W@A",), periods)).noise["W@A"]
    for i, row in enumerate(written):
        for prefix, attr in NOISE_COLUMNS.items():
            got = {"noise_variance": noise.variances, "noise_std": noise.stds, "r0": noise.r0s,
                   "c": noise.cs, "lags": noise.fitted_lags, "se": noise.ses,
                   "reason": noise.reasons, "form": noise.forms}[attr][i]
            assert got == row[f"{prefix}W@A"] or (isinstance(got, float) and got == pytest.approx(
                row[f"{prefix}W@A"], rel=1e-12))
    one = read_view(root, ViewRequest(("W@A",), periods[:1])).noise["W@A"]
    assert one.fit.noise_variance == written[0]["NOISE_VAR_W@A"]
    assert one.noise_variance > 0

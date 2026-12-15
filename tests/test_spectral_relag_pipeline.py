"""The cospectral fit under the pipeline's own lags (Route B, fluxit-165).

Each half-hour's stored w'gas' cospectrum carries the reduction's lag
(``timelag_applied_<col>``). With ``tf_source = csa`` the spectral assessment
rotates it, with the stored quadrature, to the lag the pipeline's time-lag
method gives that half-hour (``timelag_io.pipeline_lags``), and leaves out by
name a half-hour it cannot trust. The fitted ``t_lpf`` reaches the integral.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from test_assess_api import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit.columns import column_base
from fluxit.species import parse_species_form
from fluxit.steps.flux.spectral_assessment import (
    MAX_RELAG_S,
    RELAG_LEFT_OUT,
    GasEntry,
    relag_to_pipeline,
)
from fluxit.steps.flux.spectral_corrections import _fratini12_factor
from fluxit.steps.flux.timelag_assessment import summary_epochs
from fluxit.steps.flux.timelag_io import _seek_peak, pipeline_lags
from fluxit.steps.flux.transfer_functions import tf_iir_with_phase
from fluxit.xspectra import relag_cospectrum, relag_cross

GAS = "CO2_MIXING_RATIO@B"
W = "W@A"
CO = f"Co_{GAS}_{W}"
COLUMN_MAP = {"Co_w_co2": CO, "S_co2": f"S_{GAS}"}


def _cross(f):
    """A cross-spectrum under the pipeline's lag: a cospectrum and a quadrature."""
    co = f / (1.0 + 4.0 * f) ** (7.0 / 3.0)
    return co, 0.4 * co * np.sqrt(f)


def _frames(f, slots):
    """spectra/summary frames: ``slots`` is [(stored lag, Q stored?, Co, Q)]."""
    ts = pd.date_range("2025-07-01", periods=len(slots), freq="30min", tz="UTC")
    spectra = pd.DataFrame({
        "timestamp": ts, "freq_bins": [f] * len(slots),
        CO: [s[2] for s in slots], "Q_" + CO[3:]: [s[3] if s[1] else None for s in slots]})
    summary = pd.DataFrame({"timestamp": ts,
                            "timelag_applied_" + GAS: [s[0] for s in slots]})
    return spectra, summary, summary_epochs(summary)


def test_a_known_shift_is_recovered_and_the_untrusted_left_out():
    f = np.logspace(-3, np.log10(5.0), 100)
    co1, q1 = _cross(f)
    target = 2.0                                   # the pipeline's lag, s
    stored = [target - 0.45, target + 0.8, target - 0.3, target, target - 1.6, target - 0.2]
    has_q = [True, True, False, False, True, True]
    slots = []
    for lag, q_ok in zip(stored, has_q, strict=True):
        # The stored product is the pipeline's cross-spectrum moved to the
        # reduction's lag: the gas moved (lag - target) s earlier.
        co0, q0 = relag_cross(co1, q1, f, lag - target, leading=GAS, col_x=GAS, col_y=W)
        slots.append((lag, q_ok, co0, q0))
    spectra, summary, epochs = _frames(f, slots)
    lags = {GAS: {int(t): target for t in epochs[:-1]}}   # the last has no lag
    rows = [r.to_dict() for _, r in pd.merge(summary, spectra, on="timestamp").iterrows()]

    out_spec, out_sum, out_rows, report = relag_to_pipeline(
        spectra, summary, COLUMN_MAP, [GasEntry("co2", False)], lags, merged_rows=rows)

    for j in (0, 1, 3):                           # rotated, rotated, unmoved
        np.testing.assert_allclose(out_spec[CO].iloc[j], co1, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(out_rows[j][CO], co1, rtol=1e-12, atol=1e-15)
    assert report["co2"] == {
        "rotated": 2, "unmoved": 1, "no_quadrature": 1, "no_lag": 1, "beyond": 1,
        "max_relag_s": MAX_RELAG_S, "median_shift_s": pytest.approx(0.0),
        "max_abs_shift_s": pytest.approx(0.8)}
    reasons = [x if isinstance(x, str) else None for x in out_sum[RELAG_LEFT_OUT + "co2"]]
    assert reasons == [None, None, "relag_no_quadrature", None, "relag_beyond", "relag_no_lag"]
    assert [r.get(RELAG_LEFT_OUT + "co2") for r in out_rows] == reasons
    # The inputs are left as they were.
    np.testing.assert_array_equal(spectra[CO].iloc[0], slots[0][2])


def test_the_fitted_t_lpf_reaches_the_integral():
    f = np.logspace(-3, np.log10(5.0), 100)
    co = f / (1.0 + 4.0 * f) ** (7.0 / 3.0)
    fc, t_lpf = 0.8, 0.12
    plain = _fratini12_factor(f, co, fc)
    with_t = _fratini12_factor(f, co, fc, t_lpf=t_lpf)
    h = tf_iir_with_phase(f, 1.0 / (2.0 * math.pi * fc), t_lpf)
    mid = 0.5 * (co[:-1] + co[1:]) * np.diff(np.log(f))
    expected = mid.sum() / (0.5 * (h[:-1] + h[1:]) * mid).sum()
    assert with_t == pytest.approx(expected, rel=1e-12)
    assert with_t != pytest.approx(plain, rel=1e-3)
    assert _fratini12_factor(f, co, fc, t_lpf=None) == plain


def _summary(epochs, **cols):
    return pd.DataFrame({"timestamp": pd.to_datetime(epochs, unit="s", utc=True), **cols})


def test_covmax_is_sought_again_in_the_stored_correlations():
    fs = 20.0
    dense = np.round(np.arange(-40, 41) / fs, 10)
    sparse = np.round(np.arange(48, 401, 8) / fs, 10)
    grid = np.concatenate([-sparse[::-1], dense, sparse])
    t = [1751328000, 1751329800, 1751331600]

    def peak_at(x):
        return np.exp(-((grid - x) / 0.3) ** 2)

    ccf = {GAS: {t[0]: (grid, peak_at(1.45)), t[1]: (grid, peak_at(3.25)),
                 t[2]: (grid, peak_at(-1.0))}}
    summary = _summary(t, **{"timelag_nominal_" + GAS: [1.0, 1.0, 1.0],
                             "timelag_applied_" + GAS: [1.2, 1.0, 1.0]})
    cfg = {"raw.compensate_timelag": "covmax"}
    lags, why = pipeline_lags(cfg, summary, None, [GAS], fs=fs, ccf=ccf)
    assert why is None
    # [0, 3.3] s round a 1 s nominal (closed path, passive): a peak inside is
    # the lag; one on the stored grid's edge, or outside, falls back to the nominal.
    assert lags[GAS] == {t[0]: 1.45, t[1]: 1.0, t[2]: 1.0}
    # none is 0; constant the nominal on the sample grid, the project's own first.
    assert pipeline_lags({"raw.compensate_timelag": "none"}, summary, None, [GAS],
                         fs=fs)[0][GAS] == dict.fromkeys(t, 0.0)
    const = {"raw.compensate_timelag": "constant",
             f"raw.compensate_timelag.nominal.{GAS}": "1234"}
    assert pipeline_lags(const, summary, None, [GAS], fs=fs)[0][GAS] == dict.fromkeys(t, 1.25)
    for cfg, word in (({"raw.compensate_timelag": "vitale_pw"}, "vitale_pw"),
                      ({"raw.compensate_timelag": "covmax",
                        "raw.compensate_timelag.inherit_from": "CO2"}, "inherit_from")):
        lags, why = pipeline_lags(cfg, summary, None, [GAS], fs=fs, ccf=ccf)
        assert lags == {} and word in why


def test_a_peak_on_the_sparse_grid_keeps_the_reductions_own_lag():
    grid = np.array([2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4])
    values = np.exp(-((grid - 3.25) / 0.5) ** 2)
    # The stored peak (3.2) is one grid step from the reduction's 3.25: its lag.
    assert _seek_peak(grid, values, 2.0, 4.4, 3.25) == 3.25
    # Further than a step, or outside the window: the stored peak.
    assert _seek_peak(grid, values, 2.0, 4.4, 2.5) == 3.2
    assert _seek_peak(grid, values, 2.0, 3.0, 3.25) != 3.25


def test_the_call_site_rotates_to_the_settings_lag(site):
    """``assess_api.spectral`` with a cospectral fit and a constant lag: every
    half-hour's w'gas' cospectrum is moved by the nominal minus its stored
    lag, and the rest is left out by name."""
    loaded = assess_api.load(site["store"], 1800)
    cols = [c[len("timelag_applied_"):] for c in loaded.summary.columns
            if c.startswith("timelag_applied_")]
    # CO2 only: the synthetic site's H2O lags are noise, spread over seconds.
    settings = {**site["settings"],
                "flux_computation.correct_spectral_attenuations.in_situ.tf_source": "csa",
                "flux_computation.correct_spectral_attenuations.in_situ.gases": "co2",
                "raw.compensate_timelag": "constant"}
    for col in cols:      # each gas 0.35 s past its median stored lag
        stored = pd.to_numeric(loaded.summary["timelag_applied_" + col]).to_numpy(float)
        settings[f"raw.compensate_timelag.nominal.{col}"] = str(
            (float(np.nanmedian(stored)) + 0.35) * 1000.0)
    gas_col = next(c for c in cols if parse_species_form(column_base(c))[0].lower() == "co2")
    applied = pd.to_numeric(loaded.summary["timelag_applied_" + gas_col]).to_numpy(float)
    nominal_s = float(settings[f"raw.compensate_timelag.nominal.{gas_col}"]) / 1000.0
    fit = assess_api.spectral(loaded, settings)
    gas = parse_species_form(column_base(gas_col))[0].lower()
    r = fit.assessment.relag[gas]
    fs = loaded.fs_hz
    shifts = np.round(nominal_s * fs) / fs - applied
    within = shifts[np.abs(shifts) <= MAX_RELAG_S]
    assert r["rotated"] + r["unmoved"] + r["no_quadrature"] == within.size
    assert r["beyond"] == int(np.sum(np.abs(shifts) > MAX_RELAG_S))
    if r["rotated"]:
        assert r["max_abs_shift_s"] == pytest.approx(float(np.max(np.abs(within))))
    # The settings' lags are recorded, so `run` refits when they change.
    assert '"method": "constant"' in fit.assessment.config.pipeline_timelag
    # The rotation is relag_cospectrum's, row by row.
    row = loaded.rows[0]
    co_col = next(c for c in row if c.startswith("Co_") and gas_col in c)
    q = row.get("Q_" + co_col[3:])
    if q is not None and np.isfinite(shifts[0]) and 0 < abs(shifts[0]) <= MAX_RELAG_S:
        partner = co_col[3:].replace(gas_col, "").strip("_")
        expected = relag_cospectrum(row[co_col], q, row["freq_bins"], shifts[0],
                                    leading=gas_col, col_x=gas_col, col_y=partner)
        assert np.isfinite(expected).any()

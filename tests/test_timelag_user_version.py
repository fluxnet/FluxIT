"""A user's version of the time-lag assessment (fluxit-164, decision 12 of
docs/design/timelag-optimisation.md): fitted from the stored products only --
the reduction summary and the stored cross-correlations -- never from the
high-frequency data and never with a re-reduce, with two knobs of its own:
the reach (how far from zero a lag may be, within the stored 20 s) and a
minimum flux (a half-hour whose covariance is weaker does not vote).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from dataclasses import asdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.signal import detrend
from test_planar_fit_e2e import (  # tests/ is on sys.path, the repo root is not
    _DIRECTIONS,
    _MD,
    _slot_csv,
)

from fluxit import assess_api
from fluxit import onboard_products as OP
from fluxit import reduce as R
from fluxit import run as fluxit_run
from fluxit import species as species_mod
from fluxit.config import load_project_settings
from fluxit.steps.flux import timelag_assessment as TA
from fluxit.steps.flux import timelag_io as TIO
from fluxit.store import Store

FS = 20.0
H2O = "H2O_MIXING_RATIO@B"
CO2 = "CO2_MIXING_RATIO@B"
P = TIO.CONFIG_PREFIX


def _grid(fs=FS) -> np.ndarray:
    """The stored lag axis (onboard_products' two zones), in seconds."""
    mlag = int(OP.CCF_MAX_LAG_S * fs)
    return (np.arange(-mlag, mlag + 1) / fs)[OP._corr_lag_keep(mlag, fs)]


def _bumps(peaks: dict[float, float]) -> np.ndarray:
    """A correlation on the stored axis with a bump of height a at each lag p."""
    g = _grid()
    return sum(a * np.exp(-((g - p) / 0.3) ** 2) for p, a in peaks.items())


# ────────────────────────── the reach ──────────────────────────

def _reach_summary() -> pd.DataFrame:
    """Six slots. H2O, sorbing on a closed path, has first looks: 15 s (beyond
    the reach), NaN (on the 20 s edge), 12 s, 3 s, 14 s, 9.6 s. CO2 has none:
    its window is [0, 12.3] s and slot 1's peak is at 11 s. Every flux is
    well above the default minimum, so the minimum takes no vote away."""
    look = [15.0, np.nan, 12.0, 3.0, 14.0, 9.6]
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=6, freq="30min"),
        "rh": [40.0, 50.0, 60.0, 70.0, 80.0, 90.0],
        f"timelag_firstlook_{H2O}": look,
        f"timelag_actual_{H2O}": [2.0, 2.1, 2.2, 3.0, 2.3, 2.4],
        f"timelag_method_{H2O}": ["optimized"] * 6,
        f"timelag_nominal_{H2O}": 0.16,
        f"timelag_min_{H2O}": 1.5,
        f"timelag_max_{H2O}": 3.5,
        f"timelag_actual_{CO2}": [1.0, 11.0, 1.2, 0.8, 1.1, 0.9],
        f"timelag_method_{CO2}": "covmax",
        f"timelag_min_{CO2}": 0.0,
        f"timelag_max_{CO2}": 12.3,
        f"cov_w_{H2O}": 5e-5,
        f"cov_w_{CO2}": -4e-7,
    })


def _reach_ccf(summary) -> dict:
    t = [int(x) for x in TA.summary_epochs(summary)]
    g = _grid()
    h2o = {t[0]: _bumps({15.0: 0.9, 4.0: 0.5}),     # an inner peak at 4 s
           t[1]: _bumps({20.0: 0.9, 6.0: 0.4}),     # the edge, and a peak at 6 s
           t[2]: g / 20.0,                          # rising to the edge
           t[3]: _bumps({3.0: 0.5}),
           t[5]: _bumps({9.6: 0.5})}                # no correlation stored for t[4]
    co2 = {ts: _bumps({1.0: 0.5}) for ts in t}
    co2[t[1]] = _bumps({11.0: 0.9, 1.0: 0.3})
    return {H2O: {ts: (g, v) for ts, v in h2o.items()},
            CO2: {ts: (g, v) for ts, v in co2.items()}}


def test_a_peak_beyond_the_reach_is_sought_again_inside_it():
    summary = _reach_summary()
    view = TA.with_first_looks(summary)
    out = TA.within_reach(view, 10.0, _reach_ccf(summary))
    lag = out[f"timelag_actual_{H2O}"].to_numpy()
    # 15 s -> the inner peak at 4 s; the 20 s edge -> the peak at 6 s inside the
    # reach; 12 s -> its largest value on the reach's edge, so NaN; no stored
    # correlation -> NaN; 3 s and 9.6 s are within the reach and stay.
    np.testing.assert_array_equal(lag, [4.0, 6.0, np.nan, 3.0, np.nan, 9.6])
    assert list(out[f"timelag_method_{H2O}"]) == ["covmax", "covmax", "default", "covmax",
                                                 "default", "covmax"]
    assert list(TA.votes(out, H2O, TA.TimelagConfig())) == [True, True, False, True, False, True]
    # A gas without a first look is sought again in its own window, cut at the reach.
    assert out[f"timelag_actual_{CO2}"].iloc[1] == 1.0
    assert out[f"timelag_method_{CO2}"].iloc[1] == "covmax"
    # The view itself is not touched: within_reach works on a copy.
    assert view[f"timelag_actual_{H2O}"].iloc[0] == 15.0


def test_a_slot_within_the_reach_is_left_to_the_bit():
    summary = _reach_summary()
    view = TA.with_first_looks(summary)
    out = TA.within_reach(view, 10.0, _reach_ccf(summary))
    pd.testing.assert_frame_equal(out.iloc[[3, 5]], view.iloc[[3, 5]])
    co2 = [f"timelag_actual_{CO2}", f"timelag_method_{CO2}"]
    pd.testing.assert_frame_equal(out.loc[[0, 2, 3, 4, 5], co2], view.loc[[0, 2, 3, 4, 5], co2])
    others = [c for c in view.columns if not c.startswith(("timelag_actual_", "timelag_method_"))]
    pd.testing.assert_frame_equal(out[others], view[others])
    # A reach beyond every lag changes nothing a finite lag holds.
    far = TA.within_reach(view, 20.0, _reach_ccf(summary))
    pd.testing.assert_series_equal(far[f"timelag_actual_{CO2}"], view[f"timelag_actual_{CO2}"])


def test_the_reach_changes_the_statistics_it_feeds():
    summary = _reach_summary()
    view = TA.with_first_looks(summary)
    before = TA.timelag_assessment(view, TA.TimelagConfig(min_slots=1))
    after = TA.timelag_assessment(TA.within_reach(view, 10.0, _reach_ccf(summary)),
                                  TA.TimelagConfig(min_slots=1, reach_s=10.0))
    assert before.columns[H2O].overall.n == 5 and after.columns[H2O].overall.n == 4
    assert after.columns[H2O].overall.window_max_s <= 10.0
    assert after.config.reach_s == 10.0


def _delayed(n=6000, delay=80, seed=3):
    """w and a gas that lags it by ``delay`` samples."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n + delay)
    return w[delay:], w[:n]


def _stored_ccf(x, y, fs=FS) -> np.ndarray:
    """CCF_<x>_<y> as the reduction stores it (onboard_products: detrended,
    rFFT'd once, ``_fft_xcorr``, the two-zone axis, float32)."""
    mlag = int(OP.CCF_MAX_LAG_S * fs)
    nfft = 1
    while nfft < len(x) + mlag:
        nfft <<= 1
    dx, dy = detrend(x, type="linear"), detrend(y, type="linear")
    cc = OP._fft_xcorr(np.fft.rfft(dx, nfft), np.fft.rfft(dy, nfft),
                       float(np.sum(dx * dx)), float(np.sum(dy * dy)), mlag, fs)
    return cc[OP._corr_lag_keep(mlag, fs)].astype(np.float32)


def test_stored_correlations_are_read_with_the_gas_lagging_w_positive(tmp_path):
    """``CCF_<gas>_<w>`` peaks at +L for a gas L behind w, ``CCF_<w>_<gas>`` at
    -L; both are read as +L. CO2 is written in the second form here, as for a
    gas whose name sorts after the sonic's."""
    w, gas = _delayed()
    stamp = pd.Timestamp("2025-01-01 00:00")
    frame = pd.DataFrame({"timestamp": [stamp],
                          "acf_lags": [_grid().astype(np.float32)],
                          f"CCF_{H2O}_W@A": [_stored_ccf(gas, w)],
                          f"CCF_W@A_{CO2}": [_stored_ccf(w, gas)]})
    (tmp_path / "correlations").mkdir()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False),
                   str(tmp_path / "correlations" / "2025-01.parquet"))
    # The raw axis: the second form peaks at -4 s.
    raw = frame[f"CCF_W@A_{CO2}"].iloc[0]
    assert _grid()[np.argmax(np.abs(raw))] == -4.0

    stored = TIO.stored_lag_ccf(tmp_path, [H2O, CO2, "CH4_MIXING_RATIO@B"])
    t = int(TA.summary_epochs(frame)[0])
    assert stored["CH4_MIXING_RATIO@B"] == {}
    for col in (H2O, CO2):
        lags, values = stored[col][t]
        assert np.all(np.diff(lags) > 0)
        assert lags[np.argmax(np.abs(values))] == 4.0
        assert 0.05 in lags and 19.6 in lags     # the decimals, not float32's 19.6000003
    # Through within_reach: a 15 s lag of CO2 (window [0, 20]) is found at 4 s.
    summary = pd.DataFrame({"timestamp": [stamp], f"timelag_actual_{CO2}": [15.0],
                            f"timelag_method_{CO2}": ["covmax"],
                            f"timelag_min_{CO2}": [0.0], f"timelag_max_{CO2}": [20.0]})
    out = TA.within_reach(summary, 10.0, stored)
    assert out[f"timelag_actual_{CO2}"].iloc[0] == 4.0


# ────────────────────────── the minimum flux ──────────────────────────

def _flux_summary(n=300, seed=1) -> pd.DataFrame:
    """H2O: strong half-hours (|w'q'| >= 5e-5) lag 2 s; weak ones (< 5e-6) lag
    anywhere in 0-10 s. CO2 lags 1 s with a tiny flux."""
    rng = np.random.default_rng(seed)
    strong = rng.random(n) < 0.6
    sign = rng.choice([-1.0, 1.0], n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-06-01", periods=n, freq="30min"),
        "rh": rng.uniform(15, 95, n),
        "strong": strong,
        f"timelag_actual_{H2O}": np.where(strong, rng.normal(2.0, 0.1, n),
                                          rng.uniform(0.0, 10.0, n)),
        f"timelag_method_{H2O}": "covmax",
        f"cov_w_{H2O}": sign * np.where(strong, rng.uniform(5e-5, 2e-4, n),
                                        rng.uniform(0.0, 5e-6, n)),
        f"timelag_actual_{CO2}": rng.normal(1.0, 0.05, n),
        f"timelag_method_{CO2}": "covmax",
        f"cov_w_{CO2}": rng.uniform(0.0, 1e-8, n),
    })


#: No minimum for either gas: every half-hour with a peak votes.
NO_MINIMUM = {"h2o": 0.0, "co2": 0.0}


def test_a_half_hour_below_the_minimum_flux_does_not_vote():
    df = _flux_summary()
    plain = TA.timelag_assessment(df, TA.TimelagConfig(min_flux=dict(NO_MINIMUM)))
    kept = TA.timelag_assessment(df, TA.TimelagConfig(min_flux={**NO_MINIMUM, "h2o": 2e-5}))
    h2o, h2o_all = kept.columns[H2O].overall, plain.columns[H2O].overall
    assert h2o.n == int(df["strong"].sum()) < h2o_all.n == len(df)
    np.testing.assert_array_equal(TA.votes(df, H2O, kept.config), df["strong"].to_numpy())
    assert h2o.median_s == pytest.approx(2.0, abs=0.05)
    assert h2o.window_max_s - h2o.window_min_s < h2o_all.window_max_s - h2o_all.window_min_s
    assert kept.columns[H2O].min_flux == 2e-5 and plain.columns[H2O].min_flux is None
    # Another species is not touched by H2O's minimum.
    assert TA._columns_dict({CO2: kept.columns[CO2]}) == TA._columns_dict({CO2: plain.columns[CO2]})


def test_by_default_a_gas_votes_with_the_spectral_assessments_own_minimum():
    """No ``min_flux``: each gas takes the minimum the spectral assessment
    screens its half-hours with, about |LE| 20 W m-2 for H2O and 2 umol m-2
    s-1 for CO2 (CH4 and the rest: ``test_min_flux_defaults``); read from
    that one place."""
    from fluxit.steps.flux import spectral_assessment as SA

    sa = SA.SpectralAssessmentConfig()
    cfg = TA.TimelagConfig()
    assert TA.min_flux_for(H2O, cfg) == sa.min_cov_w_gas_overrides["h2o"] == 1.1e-5
    assert TA.min_flux_for(CO2, cfg) == sa.min_cov_w_gas_overrides["co2"] == 4.8e-8
    assert TA.min_flux_for("CH4_MIXING_RATIO@B", cfg) == sa.min_cov_w_gas_overrides["ch4"]
    # A molar density's covariance is a flux: the default is converted
    # (here with no density at hand, at the one the defaults stand for).
    assert TA.min_flux_for("H2O_MOLAR_DENSITY@A", cfg) == 1.1e-5 * TA.NOMINAL_DRY_AIR_DENSITY
    # 1.1e-5 mol/mol m/s x 41.6 mol m-3 x 44.1 kJ mol-1 ~ 20 W m-2;
    # 4.8e-8 mol/mol m/s x 41.6 mol m-3 ~ 2 umol m-2 s-1.
    assert 1.1e-5 * 41.6 * 44.1e3 == pytest.approx(20.2, abs=0.1)
    assert 4.8e-8 * 41.6 * 1e6 == pytest.approx(2.0, abs=0.01)
    df = _flux_summary()
    np.testing.assert_array_equal(TA.votes(df, H2O, cfg), df["strong"].to_numpy())
    assert not TA.votes(df, CO2, cfg).any()             # CO2's flux is tiny here
    res = TA.timelag_assessment(df, cfg)
    assert res.columns[H2O].min_flux == 1.1e-5 and res.columns[CO2].min_flux == 4.8e-8
    assert not res.columns[CO2].overall.resolved
    # A gas's own entry replaces the default for that gas only.
    own = TA.TimelagConfig(min_flux={"co2": 1e-9})
    assert TA.votes(df, CO2, own).sum() > 0 and TA.min_flux_for(H2O, own) == 1.1e-5


def test_an_open_path_gas_compares_the_default_minimum_in_its_own_unit():
    """A molar density's ``cov_w`` is a flux in mol m-2 s-1, a mixing
    ratio's a kinematic |w'c'|: the kinematic default is multiplied by the
    whole reduction's median dry-air density for the first only, and every
    period, the changes assessment's and a UI's selection take that one
    density (fluxit-194). A user's value is taken as it is."""
    from fluxit.steps.flux import changes_io
    from fluxit.steps.flux.spectral_assessment import default_min_cov_w_gas

    md_co2 = "CO2_MOLAR_DENSITY@A"
    n = 200
    rng = np.random.default_rng(3)
    rho = np.where(np.arange(n) < n // 2, 35.0, 40.0)          # median 37.5
    flux = rng.uniform(0.0, 4e-6, n)                           # mol m-2 s-1
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-06-01", periods=n, freq="30min"),
        "rh": rng.uniform(15, 95, n),
        "dry_air_molar_density": rho,
        f"timelag_actual_{md_co2}": rng.normal(0.1, 0.02, n),
        f"timelag_method_{md_co2}": "covmax",
        f"cov_w_{md_co2}": flux,
        f"timelag_actual_{CO2}": rng.normal(1.0, 0.05, n),
        f"timelag_method_{CO2}": "covmax",
        f"cov_w_{CO2}": flux / 37.5,                           # the same fluxes, kinematic
    })
    cfg = TA.TimelagConfig()
    assert TA.dry_air_density(df) == 37.5
    assert TA.dry_air_density(df.drop(columns="dry_air_molar_density")) is None
    k = default_min_cov_w_gas("co2")
    assert TA.min_flux_for(md_co2, cfg, 37.5) == pytest.approx(k * 37.5)
    assert TA.min_flux_for(CO2, cfg, 37.5) == k                # a mixing ratio: as it is
    # The open path votes on the same half-hours as the closed path's same fluxes.
    np.testing.assert_array_equal(TA.votes(df, md_co2, cfg), TA.votes(df, CO2, cfg))
    assert 0 < TA.votes(df, md_co2, cfg).sum() < n
    res = TA.timelag_assessment(df, cfg)
    assert res.columns[md_co2].min_flux == pytest.approx(k * 37.5)
    assert res.columns[md_co2].overall.n == int((flux >= k * 37.5).sum())
    # One density for every subset: the first half alone (35 throughout)
    # still votes with the whole reduction's 37.5.
    half = df.iloc[: n // 2]
    np.testing.assert_array_equal(TA.votes(half, md_co2, cfg, 37.5),
                                  flux[: n // 2] >= k * 37.5)
    cut = TA.TimelagConfig(end=str(df["timestamp"].iloc[n // 2]))
    assert TA.timelag_assessment(df, cut).columns[md_co2].min_flux == pytest.approx(k * 37.5)
    changes = changes_io.timelag_changes(df, tl_cfg=cut, ch_cfg=changes_io.ChangesConfig(),
                                         cuts=[], open_paths=frozenset({"A"}))
    assert changes["columns"][md_co2]["n_slots"] == int((flux[: n // 2] >= k * 37.5).sum())
    # A user's own minimum is in the column's unit already.
    own = TA.TimelagConfig(min_flux={"co2": 2e-6})
    assert TA.min_flux_for(md_co2, own, 37.5) == 2e-6


def test_the_default_minimum_is_read_where_the_spectral_assessment_keeps_it(monkeypatch):
    from fluxit.steps.flux import spectral_assessment as SA

    monkeypatch.setattr(SA, "default_min_cov_w_gas", lambda gas: 1e-4 if gas == "h2o" else 0.0)
    df = _flux_summary()
    assert TA.min_flux_for(H2O, TA.TimelagConfig()) == 1e-4
    assert TA.min_flux_for(CO2, TA.TimelagConfig()) is None
    assert TA.votes(df, CO2, TA.TimelagConfig()).all()
    assert TA.votes(df, H2O, TA.TimelagConfig()).sum() < int(df["strong"].sum())


def test_without_a_flux_a_half_hour_does_not_vote_when_a_minimum_is_set():
    df = _flux_summary()
    df.loc[:9, f"cov_w_{H2O}"] = np.nan
    gone = df.drop(columns=[f"cov_w_{CO2}"])
    # A minimum of 0 is none: every half-hour with a peak votes, flux or not.
    assert TA.votes(df, H2O, TA.TimelagConfig(min_flux={"h2o": 0.0})).sum() == len(df)
    assert TA.votes(gone, CO2, TA.TimelagConfig(min_flux={"co2": 0.0})).all()
    # Under a minimum, the default's or a gas's own, no flux is no vote.
    for cfg in (TA.TimelagConfig(), TA.TimelagConfig(min_flux={"h2o": 1e-9})):
        assert not TA.votes(df, H2O, cfg)[:10].any()
        assert TA.votes(df, H2O, cfg)[10:].sum() > 0
    assert not TA.votes(gone, CO2, TA.TimelagConfig(min_flux={"co2": 1e-12})).any()


def test_without_a_minimum_or_a_reach_the_fit_takes_every_peak():
    """Every minimum at 0 and no reach: the selection is a finite lag found
    at a peak, and the file says which minimum each column voted with."""
    df = TA.with_first_looks(_reach_summary()).pipe(
        lambda v: pd.concat([v, _flux_summary(40)], ignore_index=True))
    doc = TA.as_dict(TA.timelag_assessment(df, TA.TimelagConfig(min_flux=dict(NO_MINIMUM))))
    assert doc["config"]["reach_s"] is None and doc["config"]["min_flux"] == NO_MINIMUM
    assert set(doc["config"]) == {"min_slots", "low_pct", "high_pct", "min_half_width_s",
                                  "rh_class_width", "peaks_only", "start", "end",
                                  "period_breaks", "reach_s", "min_flux"}
    assert all(entry["min_flux"] is None for entry in doc["columns"].values())
    for col, entry in doc["columns"].items():
        lag = pd.to_numeric(df[f"timelag_actual_{col}"], errors="coerce").to_numpy(float)
        method = df[f"timelag_method_{col}"].astype(str).str.lower().to_numpy()
        before = np.isfinite(lag) & np.isin(method, ["covmax", "covmax_pw", "optimized"])
        stats = TA._stats(lag[before], TA.TimelagConfig())
        assert entry["overall"] == TA._stats_dict(stats)


# ────────────────────────── the settings ──────────────────────────

def test_the_builder_reads_the_reach_and_the_minimum_fluxes():
    tc = TIO.build_timelag_config({P + "reach_s": "10", P + "min_flux_h2o": "1.1e-5",
                                   P + "min_flux_co2": "4.8e-8", P + "min_flux_ch4": ""})
    assert tc.reach_s == 10.0 and tc.min_flux == {"h2o": 1.1e-5, "co2": 4.8e-8}
    assert TIO.build_timelag_config({P + "reach_s": "20"}).reach_s == 20.0
    plain = TIO.build_timelag_config({})
    assert plain.reach_s is None and plain.min_flux == {}


@pytest.mark.parametrize("value", ["0", "-1", "20.5", "nan"])
def test_a_reach_outside_the_stored_correlations_is_refused(value):
    with pytest.raises(ValueError, match="reach_s"):
        TIO.build_timelag_config({P + "reach_s": value})


@pytest.mark.parametrize("key, value", [("min_flux_h2o", "-1e-5"), ("min_flux_h2o", "nan"),
                                        ("min_flux_H2O", "1e-5"), ("min_flux_h20", "1e-5")])
def test_a_minimum_that_cannot_mean_anything_is_refused(key, value):
    with pytest.raises(ValueError, match=key):
        TIO.build_timelag_config({P + key: value})


def test_a_minimum_flux_is_read_for_every_species_of_the_registry(tmp_path, monkeypatch):
    """The keys come from species.ini, not from a list in the code: a gas
    nothing in the source knows (as tests/test_new_species_needs_no_code.py)."""
    path = tmp_path / "species.ini"
    path.write_text(species_mod._default_species_path().read_text(encoding="utf-8")
                    + "\n[species.SO2F2]\nmolar_mass = 102.062\n", encoding="utf-8")
    species_mod.load_species_registry.cache_clear()
    monkeypatch.setattr(species_mod, "_default_species_path", lambda: path)
    try:
        tc = TIO.build_timelag_config({P + "min_flux_so2f2": "1e-12"})
        assert tc.min_flux == {"so2f2": 1e-12}
        df = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=3, freq="30min"),
                           "timelag_actual_SO2F2_MIXING_RATIO@B": [1.0, 1.1, 1.2],
                           "timelag_method_SO2F2_MIXING_RATIO@B": "covmax",
                           "cov_w_SO2F2_MIXING_RATIO@B": [1e-13, 2e-12, -3e-12]})
        assert list(TA.votes(df, "SO2F2_MIXING_RATIO@B", tc)) == [False, True, True]
    finally:
        species_mod.load_species_registry.cache_clear()


def test_the_file_carries_both_knobs_back(tmp_path):
    cfg = TA.TimelagConfig(reach_s=10.0, min_flux={"h2o": 1.1e-5})
    res = TA.timelag_assessment(_flux_summary(), cfg)
    path = tmp_path / "timelag_assessment.json"
    TIO.write_timelag(res, path)
    back = TIO.read_timelag(path)
    assert back.config == cfg
    assert json.dumps(TA.as_dict(back), sort_keys=True) == json.dumps(TA.as_dict(res), sort_keys=True)


# ──────────── fitted from the stored products only (the task's test) ────────────

class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture
def station(tmp_path):
    """The synthetic site of test_default_assessments.py: onboarded and reduced,
    its default time-lag assessment made (a closed-path LI-7200: H2O has first
    looks, CO2 does not)."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = USR\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030",
                               "20250101_0100", "20250101_0130",
                               "20250101_0200", "20250101_0230")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, speed=1.5 + 0.5 * i,
                  direction_deg=_DIRECTIONS[i])

    def cli(*argv, ini=ini) -> list[str]:
        lines = _Lines()
        log = logging.getLogger("fluxit")
        log.addHandler(lines)
        try:
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
                fluxit_run.main()
        finally:
            log.removeHandler(lines)
        return lines.lines

    cli("onboard", "ec")
    cli("reduce")
    return {"tmp": tmp_path, "raw": raw, "store": store_dir, "ini": ini, "cli": cli}


def _snapshot(store_dir) -> dict:
    """Every file of the reduction and of the high-frequency data, and the
    manifest: {path: (size, mtime_ns, sha256)}."""
    out = {}
    paths = [store_dir / "manifest.json"]
    for sub in (store_dir / "ec" / "reduction", store_dir / "ec" / "data"):
        paths += [p for p in sorted(sub.rglob("*")) if p.is_file()]
    for p in paths:
        st = p.stat()
        out[str(p.relative_to(store_dir))] = (st.st_size, st.st_mtime_ns,
                                              hashlib.sha256(p.read_bytes()).hexdigest())
    return out


def test_a_users_version_reads_no_raw_file_and_writes_no_reduction(station, monkeypatch):
    store_dir = station["store"]
    store = Store.open(store_dir)
    reduction_dir = store.reduction_dir_for(1800)
    summary = pq.read_table(str(reduction_dir / "summary.parquet")).to_pandas()
    assert f"timelag_firstlook_{H2O}" in summary.columns
    # A minimum that drops some of the half-hours that vote within a 10 s reach.
    view = TIO.lag_view(summary, TA.TimelagConfig(reach_s=10.0), reduction_dir)
    voters = TA.votes(view, H2O, TA.TimelagConfig())
    flux = np.abs(view.loc[voters, f"cov_w_{H2O}"].to_numpy(float))
    assert flux.size >= 2
    minimum = float(np.median(flux))
    knobs = {P + "rh_class_width": "5", P + "reach_s": "10", P + "min_flux_h2o": repr(minimum)}

    before = _snapshot(store_dir)
    assert any(k.endswith("summary.parquet") for k in before)
    assert any("correlations" in k for k in before) and any("data" in k for k in before)
    os.rename(station["raw"], station["tmp"] / "raw moved away")

    def refuse(*_args, **_kwargs):
        raise AssertionError("a user's time-lag version read the high-frequency data or reduced")

    for name in ("read_slot", "read_slot_as_stored", "read_slot_columns", "_read_row_groups",
                 "read_row_group", "read_file", "read_file_as_stored", "read_day_files",
                 "read_daily_parquet"):
        monkeypatch.setattr(Store, name, refuse)
    for name in ("reduce_store", "_reduce_entries", "_reduce_one_slot", "slot_full_resolution",
                 "_default_timelag_assessment"):
        monkeypatch.setattr(R, name, refuse)

    # A UI's way.
    loaded = assess_api.load(store_dir, 1800)
    fit = assess_api.timelag(loaded, knobs)
    saved = assess_api.save(loaded, "user", assess_api.TIMELAG, fit)
    without = assess_api.timelag(loaded, {k: v for k, v in knobs.items()
                                          if "min_flux" not in k})
    assert 0 < fit.result.columns[H2O].overall.n < without.result.columns[H2O].overall.n
    for col in fit.columns:
        lag, used = fit.slots[col]["lag"], fit.slots[col]["used"]
        assert np.all(~np.isfinite(lag) | (np.abs(lag) <= 10.0))
        assert int(used.sum()) == fit.result.columns[col].overall.n

    # The command line's way, with the same keys in a project INI. Every
    # command checks that [io] raw_data_dir exists; this one holds no file.
    empty = station["tmp"] / "raw (empty)"
    empty.mkdir()
    ini = station["tmp"] / "user.ini"
    ini.write_text(station["ini"].read_text(encoding="utf-8").replace(
                       f"raw_data_dir = {station['raw']}\n", f"raw_data_dir = {empty}\n")
                   + "\n[raw.compensate_timelag.optimized]\nrh_class_width = 5\n"
                   f"reach_s = 10\nmin_flux_h2o = {minimum!r}\n", encoding="utf-8")
    assert f"raw_data_dir = {empty}\n" in ini.read_text(encoding="utf-8")
    station["cli"]("assess", "timelag", "--name", "user2", ini=ini)
    saved2 = store.assessment_file(1800, "user2", "timelag")

    for path in (saved, saved2):
        config = json.loads(path.read_text(encoding="utf-8"))["config"]
        assert (config["rh_class_width"], config["reach_s"], config["min_flux"]) == (
            5.0, 10.0, {"h2o": minimum})
    # One fit, whichever way it is asked for.
    assert json.loads(saved.read_text(encoding="utf-8")) == json.loads(
        saved2.read_text(encoding="utf-8"))
    assert _snapshot(store_dir) == before

    # At the project's defaults the onboarding default is still the current one.
    default = store.assessment_file(1800, "default", "timelag")
    settings = asdict(TIO.build_timelag_config(load_project_settings(str(station["ini"]))))
    assert fluxit_run._assessment_rerun(default, settings) is None

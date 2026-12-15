"""The time-lag model of ``fluxit assess changes``, and ``assess timelag``
fitting per period.

Synthetic lag series only: quantised at the sampling interval, with the
failed searches a real record has; a tube shortened on a known day; water
vapour's lag growing with humidity, a season of other humidities that is
not a change, a tube that starts sorbing more; a filter clogging as a
ramp. The real stations are one-off evidence
(``docs/evidence/2026-09-22-timelag-changes.md``).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux import timelag_assessment as TA
from fluxit.steps.flux import timelag_io as TIO
from fluxit.steps.flux.changes import ChangesConfig
from fluxit.steps.flux.changes_io import describe, timelag_changes
from fluxit.steps.flux.timelag_detection import (
    LagModel,
    classwise_separation,
    detect_lag_changes,
    lag_step,
)

T0 = 1_672_617_600
DAY = 86400
PER_DAY = 48


def _ar1(rng, n, rho=0.5):
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + math.sqrt(1.0 - rho * rho) * e[i]
    return x


def _record(days=200, seed=0, fs=20.0, rh_season=None):
    """Times, humidity (%), the AR(1) noise, the sampling step, and a mask
    of slots whose search failed (no peak: a lag anywhere in the window)."""
    rng = np.random.default_rng(seed)
    n = days * PER_DAY
    ts = T0 + np.arange(n) * 1800
    day = np.arange(n) // PER_DAY
    if rh_season is None:
        rh = np.clip(55 + 15 * rng.standard_normal(n), 10, 95)
    else:
        rh = np.clip(np.array([rh_season(d) for d in day]) + 12 * rng.standard_normal(n), 10, 95)
    failed = rng.random(n) < 0.35
    return ts, day, rh, 0.04 * _ar1(rng, n), 1.0 / fs, failed, rng


def _quantise(lag, step):
    return np.round(lag / step) * step


def _h2o(rh, level=0.3, sorb=2.5):
    """A convex dependence on humidity: ``level + sorb * (h^2 + 0.3 h^4)``."""
    h = rh / 100.0
    return level + sorb * (h * h + 0.3 * h ** 4)


# ── the model ────────────────────────────────────────────────────────

def test_the_quantisation_step_and_the_floor_it_gives():
    assert lag_step([0.15, 0.2, 0.2, 0.25, 0.3]) == pytest.approx(0.05)
    assert lag_step([0.2, 0.2, 0.2]) == 0.0
    m = LagModel(with_rh=False, sigma_floor=0.05)
    assert m.sigma_floor == 0.05 and m.min_size == 0.05 and m.unit == "s"
    assert m.design(np.zeros((4, 1))).shape == (4, 1) and m.submodels() == {}
    m2 = LagModel(with_rh=True)
    A = m2.design(np.array([[50.0], [100.0]]))
    assert np.allclose(A, [[1, 0.5, 0.25], [1, 1.0, 1.0]]) and m2.submodels() == {"level": [0], "humidity": [1, 2]}


def test_a_quantised_lag_with_most_slots_on_one_value_is_one_period():
    """More than half the slots sit on the median: the MAD is zero, and
    without the floor every other slot would be an outlier."""
    ts, _day, _rh, e, step, failed, rng = _record(seed=1)
    lag = _quantise(0.2 + 0.3 * e, step)
    assert np.mean(lag == 0.2) > 0.5
    lag[failed] = _quantise(rng.uniform(-1.0, 3.0, failed.sum()), step)   # the window, at random
    det = detect_lag_changes(ts[~failed], lag[~failed])
    assert det.breaks == [] and not det.segments[0]["wander"]["unstable"]
    assert det.keep.mean() > 0.9


def test_a_shortened_tube_is_found_on_its_day():
    ts, day, _rh, e, step, failed, _rng = _record(seed=2)
    lag = _quantise(np.where(day < 90, 0.65, 0.25) + 0.3 * e, step)
    det = detect_lag_changes(ts[~failed], lag[~failed])
    assert [b["date"] for b in det.breaks] == ["2023-04-02"]
    b = det.breaks[0]
    assert b["unit"] == "s" and b["level_change_s"] == pytest.approx(-0.4, abs=0.02)
    assert b["size"] > b["threshold"] >= step                 # never under one sampling step
    assert np.allclose([s["coef"][0] for s in det.segments], [0.65, 0.25], atol=0.02)


def test_a_change_under_one_sampling_step_is_not_a_change():
    """A tenth of the slots moved by one step: a real shift of the mean,
    0.005 s, and nothing the flux computation could apply."""
    ts, day, _rh, e, step, failed, rng = _record(seed=3)
    lag = _quantise(0.2 + 0.2 * e, step)
    late = (day >= 100) & (rng.random(ts.size) < 0.1)
    lag[late] += step
    det = detect_lag_changes(ts[~failed], lag[~failed])
    assert det.breaks == []
    assert all(r["threshold"] >= step for r in det.rejected)


def test_a_clogging_filter_is_a_ramp_and_is_flagged():
    ts, day, _rh, e, step, failed, _rng = _record(seed=4)
    lag = _quantise(0.3 + 0.8 * np.clip((day - 40) / 120.0, 0.0, 1.0) + 0.3 * e, step)
    det = detect_lag_changes(ts[~failed], lag[~failed])
    assert det.breaks == []
    assert det.rejected and all(r.get("gradual") for r in det.rejected)
    seg = det.segments[0]
    assert seg["drift"]["drifting"] and 0.5 < seg["drift"]["size"] < 1.3    # a line across a ramp with flat ends
    assert seg["wander"]["unstable"] and seg["wander"]["unit"] == "s"


def test_water_vapour_a_season_of_other_humidities_is_not_a_change():
    """The same tube all along; humid until day 100, dry after. The
    whole-record quadratic moves, the lag class by class does not."""
    ts, day, rh, e, step, failed, _rng = _record(seed=5, rh_season=lambda d: 75.0 if d < 100 else 35.0)
    lag = _quantise(_h2o(rh) + 0.5 * e, step)
    det = detect_lag_changes(ts[~failed], lag[~failed], rh[~failed])
    assert det.breaks == []
    assert any("class by class" in r["reason"] or "too few humidity" in r["reason"]
               for r in det.rejected)
    # the same humidities with a tube that was shortened on that day do split
    lag2 = _quantise(_h2o(rh, level=np.where(day < 100, 0.3, 0.0)) + 0.5 * e, step)
    det2 = detect_lag_changes(ts[~failed], lag2[~failed], rh[~failed])
    assert [b["date"] for b in det2.breaks] == ["2023-04-12"]
    assert det2.breaks[0]["classwise_size"] > det2.breaks[0]["threshold"]


def test_water_vapour_a_line_that_starts_sorbing_more_is_a_humidity_change():
    ts, day, rh, e, step, failed, _rng = _record(seed=6)
    sorb = np.where(day < 110, 2.5, 4.0)
    lag = _quantise(_h2o(rh, sorb=sorb) + 0.5 * e, step)
    det = detect_lag_changes(ts[~failed], lag[~failed], rh[~failed])
    assert [b["date"] for b in det.breaks] == ["2023-04-22"]
    b = det.breaks[0]
    assert b["verdict"] in ("humidity", "both")
    at = b["change_at_rh_s"]
    assert at["70"] > at["50"] > at["30"] > 0                 # the change grows with humidity
    assert b["classwise_bins"] >= 3


def test_classwise_separation_as_a_function():
    rng = np.random.default_rng(7)
    rh = rng.uniform(20, 80, 4000)
    lag = _h2o(rh)
    rms, bins = classwise_separation(rh[:2000], lag[:2000], rh[2000:], lag[2000:] + 0.3)
    assert rms == pytest.approx(0.3, abs=0.02) and bins == 6
    rms0, _ = classwise_separation(rh[:2000], lag[:2000], rh[2000:], lag[2000:])
    assert rms0 < 0.02
    _, none = classwise_separation(rh[:10], lag[:10], rh[10:20], lag[10:20])
    assert none == 0


# ── the assessment per period ────────────────────────────────────────

def _summary(days=200, seed=8):
    ts, day, rh, e, step, failed, _rng = _record(days=days, seed=seed)
    co2 = _quantise(np.where(day < 120, 1.0, 0.6) + 0.2 * e, step)
    h2o = _quantise(_h2o(rh, level=np.where(day < 120, 1.0, 0.6)) + 0.4 * e, step)
    method = np.where(failed, "default", "covmax")
    return pd.DataFrame({
        "timestamp": pd.to_datetime(ts, unit="s", utc=True),
        "rh": rh,
        "timelag_actual_CO2_MIXING_RATIO@B": co2,
        "timelag_method_CO2_MIXING_RATIO@B": method,
        "timelag_actual_H2O_MIXING_RATIO@B": h2o,
        "timelag_method_H2O_MIXING_RATIO@B": method,
        # Strong fluxes: the default minimum (min_flux_for) takes no vote away.
        "cov_w_CO2_MIXING_RATIO@B": -4e-7,
        "cov_w_H2O_MIXING_RATIO@B": 5e-5,
    })


def test_a_confirmed_break_gives_each_period_its_own_lags(tmp_path):
    df = _summary()
    whole = TA.timelag_assessment(df, TA.TimelagConfig())
    assert whole.periods == [] and whole.version == 2
    cfg = TA.TimelagConfig(period_breaks=["2023-05-02"])
    res = TA.timelag_assessment(df, cfg)
    assert [(p.reason, p.start_utc) for p in res.periods] == [("timeline", T0), ("confirmed", T0 + 120 * DAY)]
    co2 = [p.columns["CO2_MIXING_RATIO@B"].overall.median_s for p in res.periods]
    assert co2 == pytest.approx([1.0, 0.6], abs=0.05)
    assert res.column_at("CO2_MIXING_RATIO@B", T0 + 10 * DAY).overall.median_s == pytest.approx(1.0, abs=0.05)
    assert res.column_at("CO2_MIXING_RATIO@B", T0 + 150 * DAY).overall.median_s == pytest.approx(0.6, abs=0.05)
    assert res.column_at("CO2_MIXING_RATIO@B", None) is res.columns["CO2_MIXING_RATIO@B"]
    assert "(confirmed)" in TA.describe(res)

    # the file carries the periods, and a version 1 file reads as none
    path = tmp_path / "timelag_assessment.json"
    TIO.write_timelag(res, path)
    back = TIO.read_timelag(path)
    assert len(back.periods) == 2 and back.periods[1].reason == "confirmed"
    assert back.column_at("H2O_MIXING_RATIO@B", T0 + 150 * DAY).classes[5].median_s == pytest.approx(
        res.periods[1].columns["H2O_MIXING_RATIO@B"].classes[5].median_s)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["version"] = 1
    doc.pop("periods")
    doc["config"].pop("period_breaks")
    path.write_text(json.dumps(doc), encoding="utf-8")
    v1 = TIO.read_timelag(path)
    assert v1.periods == [] and v1.column_at("CO2_MIXING_RATIO@B", T0 + 150 * DAY) is v1.columns["CO2_MIXING_RATIO@B"]


def test_a_timeline_split_cuts_the_periods_too():
    df = _summary()
    res = TA.timelag_assessment(df, TA.TimelagConfig(), splits=[T0 + 50 * DAY])
    assert [(p.reason, (p.start_utc - T0) // DAY) for p in res.periods] == [("timeline", 0), ("timeline", 50)]


def test_the_knob_is_read_and_checked():
    pre = "raw.compensate_timelag.optimized."
    tc = TIO.build_timelag_config({pre + "period_breaks": "2023-05-02, 2023-07-01T06:00:00"})
    assert tc.period_breaks == ["2023-05-02", "2023-07-01T06:00:00"]
    with pytest.raises(ValueError):
        TIO.build_timelag_config({pre + "period_breaks": "May 2"})


# ── the section of assess changes ────────────────────────────────────

def test_the_timelag_section_proposes_the_tube_change_for_both_gases():
    df = _summary()
    section = timelag_changes(df, tl_cfg=TA.TimelagConfig(), ch_cfg=ChangesConfig(), cuts=[])
    assert section["model"] == "timelag" and set(section["columns"]) == {
        "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"}
    co2, h2o = section["columns"]["CO2_MIXING_RATIO@B"], section["columns"]["H2O_MIXING_RATIO@B"]
    assert not co2["humidity"] and h2o["humidity"] and co2["step_s"] == pytest.approx(0.05)
    assert [b["date"] for b in co2["spans"][0]["breaks"]] == ["2023-05-02"]
    assert [b["date"] for b in h2o["spans"][0]["breaks"]] == ["2023-05-02"]
    assert h2o["spans"][0]["breaks"][0]["verdict"] in ("level", "both")
    text = describe({"config": {"min_days": 14, "k_sigma": 3.0}, "quantities": {"timelag": section}})
    assert "timelag CO2_MIXING_RATIO@B" in text and "proposed 2023-05-02" in text

    # confirmed, the day is a cut and nothing more is proposed
    cut = TA.parse_break("2023-05-02", 0)
    again = timelag_changes(df, tl_cfg=TA.TimelagConfig(period_breaks=["2023-05-02"]),
                            ch_cfg=ChangesConfig(), cuts=[cut])
    assert len(again["columns"]["CO2_MIXING_RATIO@B"]["spans"]) == 2
    assert all(sp["breaks"] == [] for sp in again["columns"]["CO2_MIXING_RATIO@B"]["spans"])


def test_the_timelag_section_searches_the_half_hours_that_vote_for_the_window():
    """One vote selection (``timelag_assessment.votes``): the changes search
    leaves out the half-hours below the gas's minimum flux, the default
    one or a user's, as the fit does."""
    df = _summary()
    rng = np.random.default_rng(5)
    weak = rng.random(len(df)) < 0.3
    df.loc[weak, "cov_w_CO2_MIXING_RATIO@B"] = 1e-9          # below the default 4.8e-8
    df.loc[weak, "cov_w_H2O_MIXING_RATIO@B"] = 1e-6          # below the default 1.1e-5
    for tl_cfg in (TA.TimelagConfig(), TA.TimelagConfig(min_flux={"co2": 0.0, "h2o": 0.0}),
                   TA.TimelagConfig(min_flux={"h2o": 1e-4})):
        section = timelag_changes(df, tl_cfg=tl_cfg, ch_cfg=ChangesConfig(), cuts=[])
        for col, entry in section["columns"].items():
            ok = TA.votes(df, col, tl_cfg)
            if entry["humidity"]:
                ok &= np.isfinite(df["rh"].to_numpy(float))
            assert entry["n_slots"] == int(ok.sum())
    default = timelag_changes(df, tl_cfg=TA.TimelagConfig(), ch_cfg=ChangesConfig(), cuts=[])
    every = timelag_changes(df, tl_cfg=TA.TimelagConfig(min_flux={"co2": 0.0, "h2o": 0.0}),
                            ch_cfg=ChangesConfig(), cuts=[])
    for col in ("CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"):
        assert 0 < default["columns"][col]["n_slots"] < every["columns"][col]["n_slots"]


def test_an_open_path_water_vapour_takes_the_constant_model():
    df = _summary()
    section = timelag_changes(df, tl_cfg=TA.TimelagConfig(), ch_cfg=ChangesConfig(), cuts=[],
                              open_paths=frozenset({"B"}))
    assert not section["columns"]["H2O_MIXING_RATIO@B"]["humidity"]

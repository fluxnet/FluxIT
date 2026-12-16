"""Every gas is reduced in its window (fluxit-182, recipe v39): a first look
in its physical window for a gas other than a sorbing one on a closed path,
then, after the default time-lag assessment, the half-hours whose lag its
window moves reduced again inside it; a gas the assessment cannot resolve
keeps its first look."""
from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fluxit import reduce as R
from fluxit.steps.flux import timelag_assessment as TA
from fluxit.steps.raw import compensate_timelag as TL

FS = 20.0
N = 12000
CO2 = "CO2_MIXING_RATIO@B"          # closed path, passive
CH4 = "CH4_MOLE_FRACTION@B"         # closed path, its flux below the minimum
H2O_OPEN = "H2O_MOLAR_DENSITY@C"    # open path: a sorbing species with no tube
FIRST_LOOK = {TL.FIRST_LOOK_KEY: 20.0}


# ────────────────────────── the step ──────────────────────────

def _ar1(n, seed, phi=0.95):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x / x.std()


def _slot(co2_lag=10, h2o_lag=-4, seed=0):
    rng = np.random.default_rng(seed)
    w = _ar1(N, seed + 1)
    co2 = 400e-6 + 2e-6 * np.roll(w, co2_lag) + 1e-7 * rng.standard_normal(N)
    h2o = 0.5 + 0.02 * np.roll(w, h2o_lag) + 1e-3 * rng.standard_normal(N)
    d = pd.DataFrame({"W@A": w, CO2: co2, H2O_OPEN: h2o})
    d.attrs["vid_type_map"] = {CO2: "gas_analyzer", H2O_OPEN: "gas_analyzer"}
    d.attrs["sa_handle"] = "A"
    return d


def _md(windows=None):
    # B: a closed path with a 0.16 s tube (physical window 0-0.80 s), the
    # nominal fluxit's estimate from its geometry (a declared one would lift
    # the floor of 0, fluxit-244); C: an open path with no declared delay
    # (+/-0.90 s).
    md = {"Site": {"sampling_frequency": FS},
          "instrument.B": {"path_type": "closed", "electronic_delay": 0.0,
                           "tube_length": "100", "tube_inner_diam": "4",
                           "flow_rate": "4.712389"},
          "instrument.C": {"path_type": "open"}}
    if windows is not None:
        md[TL.LAG_WINDOWS_MD_KEY] = windows
    return md


def _step(cfg, md, **slot):
    res = SimpleNamespace(raw={}, bm={})
    TL.compensate_timelag_covmax(cfg, md, _slot(**slot), res)
    return res.raw


def test_every_gas_gets_a_first_look_in_its_physical_window():
    raw = _step(FIRST_LOOK, _md())
    assert raw[f"TIMELAG_FIRSTLOOK_{CO2}"] == pytest.approx(0.5)
    assert (raw[f"TIMELAG_MIN_{CO2}"], raw[f"TIMELAG_MAX_{CO2}"]) == (0.0, 16 / FS)
    assert raw[f"TIMELAG_FIRSTLOOK_{H2O_OPEN}"] == pytest.approx(-0.2)
    assert (raw[f"TIMELAG_MIN_{H2O_OPEN}"], raw[f"TIMELAG_MAX_{H2O_OPEN}"]) == (-18 / FS, 18 / FS)
    # Without a window, each first look is plain covmax's decision.
    plain = _step({}, _md())
    assert {k: v for k, v in raw.items() if "FIRST" not in k} == plain


def test_a_passive_gas_on_a_closed_path_is_decided_in_its_window():
    inside = _step(FIRST_LOOK, _md({CO2: (0.3, 0.7, 0.45, "all")}))
    assert inside[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(0.5)
    assert inside[f"TIMELAG_METHOD_{CO2}"] == "optimized"
    assert inside[f"TIMELAG_CLASS_{CO2}"] == "all"
    edge = _step(FIRST_LOOK, _md({CO2: (-0.1, 0.3, 0.1, "all")}))
    assert edge[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(0.1)          # the median
    assert edge[f"TIMELAG_METHOD_{CO2}"] == "optimized_default"
    assert edge[f"TIMELAG_MIN_{CO2}"] == 0.0                # a closed path: not below 0
    assert edge[f"TIMELAG_FIRSTLOOK_{CO2}"] == pytest.approx(0.5)        # unmoved


def test_a_gas_on_an_open_path_is_decided_in_its_window_on_both_sides_of_zero():
    raw = _step(FIRST_LOOK, _md({H2O_OPEN: (0.1, 0.6, 0.3, "all")}))
    assert raw[f"TIMELAG_APPLIED_{H2O_OPEN}"] == pytest.approx(0.3)      # the median
    assert raw[f"TIMELAG_DECISION_{H2O_OPEN}"] == "edge_assessed"
    raw = _step(FIRST_LOOK, _md({H2O_OPEN: (-0.6, 0.1, -0.35, "all")}), h2o_lag=-15)
    assert raw[f"TIMELAG_APPLIED_{H2O_OPEN}"] == pytest.approx(-0.35)    # below 0 kept
    assert raw[f"TIMELAG_MIN_{H2O_OPEN}"] == pytest.approx(-0.6)


# ─────────────────── the default time-lag assessment ───────────────────

def _looks(rng, n, centre, spread, outside, lo, hi):
    look = np.round(rng.normal(centre, spread, n) * FS) / FS
    out = rng.random(n) < 0.08
    look[out] = outside
    look = np.clip(look, lo, hi)
    look[rng.random(n) < 0.05] = np.nan                          # on the edge
    return look


CH4_BELOW = 1e-10    # ~4 nmol m-2 s-1: under CH4's own minimum, 2.4e-10 (fluxit-203)
CH4_ABOVE = 1e-9     # ~42 nmol m-2 s-1: over it, though under CO2's 4.8e-8


def _summary(n=300, seed=1, ch4_flux=CH4_BELOW):
    """A closed-path CO2 and an open-path H2O whose first looks cluster
    (8 % of them outside the cluster, 5 % on the edge), and a CH4 whose flux
    never clears its minimum -- unless it is given one that does."""
    rng = np.random.default_rng(seed)
    cols = {"timestamp": pd.date_range("2024-06-01", periods=n, freq="30min"),
            "rh": rng.uniform(40, 90, n)}
    # A molar density's covariance is a flux, mol m-2 s-1: the open-path
    # H2O's 2e-3 is |LE| ~ 88 W m-2, above its converted minimum (fluxit-194).
    # A mole fraction's is kinematic: CH4's flux is compared with CH4's own
    # minimum, not CO2's (fluxit-203, D10101).
    specs = ((CO2, 0.16, (0.20, 0.06, 0.70, 0.05, 0.75), -4e-7, (0.0, 0.8)),
             (CH4, 0.16, (0.40, 0.20, 0.40, 0.05, 0.75), ch4_flux, (0.0, 0.8)),
             (H2O_OPEN, 0.0, (-0.15, 0.05, 0.60, -0.85, 0.85), 2e-3, (-0.9, 0.9)))
    for col, nominal, (c, s, out, lo, hi), flux, (wmin, wmax) in specs:
        look = _looks(rng, n, c, s, out, lo, hi)
        edge = np.isnan(look)
        cols.update({
            f"cov_w_{col}": flux,
            f"timelag_firstlook_{col}": look,
            f"timelag_firstcov_{col}": np.where(edge, np.nan, flux),
            f"timelag_actual_{col}": np.where(edge, wmax, look),
            f"timelag_applied_{col}": np.where(edge, round(nominal * FS) / FS, look),
            f"timelag_nominal_{col}": nominal,
            f"timelag_min_{col}": wmin,
            f"timelag_max_{col}": wmax,
            f"timelag_method_{col}": np.where(edge, "default", "covmax"),
        })
    return pd.DataFrame(cols)


def _stub_store(tmp_path, monkeypatch, summary):
    pq.write_table(pa.Table.from_pandas(summary, preserve_index=False),
                   str(tmp_path / "summary.parquet"))
    epochs = TA.summary_epochs(summary)
    record = SimpleNamespace(reduced={str(int(t)): f"fp{t}" for t in epochs})
    store = SimpleNamespace(root=tmp_path, reduction_dir_for=lambda s: tmp_path,
                            manifest=SimpleNamespace(ensure_reduction=lambda s: record,
                                                     reduction_for=lambda s: None),
                            assessment_file=lambda s, name, kind: (
                                tmp_path / "assessment" / str(s) / name / f"{kind}.json"),
                            save_manifest=lambda: None)
    store_md = SimpleNamespace(state_index_at=lambda ts: 0, state=lambda i: {})
    import fluxit.metadata
    import fluxit.onboard
    import fluxit.run
    import fluxit.slot_metadata
    monkeypatch.setattr(fluxit.slot_metadata.SlotMetadata, "from_store",
                        classmethod(lambda cls, s: store_md))
    monkeypatch.setattr(fluxit.slot_metadata, "record_views",
                        lambda md: [{"instruments": {"instrument.C": {"path_type": "open"}}}])
    monkeypatch.setattr(fluxit.run, "_timelag_splits", lambda md, df: [])
    monkeypatch.setattr(fluxit.metadata, "build_md_struct", lambda st: {})
    monkeypatch.setattr(fluxit.onboard, "resolve_onboard_sampling_frequency",
                        lambda md, cfg: FS)
    monkeypatch.setattr(R, "slot_jobs", lambda s, sec: [SimpleNamespace(timestamp=int(t))
                                                        for t in epochs])
    windowed: set[str] = set()

    def reduce_entries(store, cfg, syscfg, store_md, entries, worker_args, out_dir, merge,
                       num_workers, progress_message=R.REDUCE_PROGRESS):
        """`_decide_first_look`'s decision on the stored first look, gas by
        gas, in the windows the slot was handed."""
        stored = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()
        at = dict(zip(TA.summary_epochs(stored), range(len(stored)), strict=True))
        rows = []
        for _root, e, _cfg, fs, windows in worker_args:
            row = stored.iloc[at[e.timestamp]].to_dict()
            for col, window in windows.items():
                windowed.add(col)
                is_open = col.endswith("@C")
                wide = TL.first_look_window_samples(
                    row[f"timelag_nominal_{col}"] * 1000.0, fs, 20.0,
                    is_open=is_open, sorbs=col.startswith("H2O"), declared=False)
                lo, hi, centre = TL.windowed_in_first_look(window, fs, wide, not is_open)
                first = row[f"timelag_firstlook_{col}"]
                inside = bool(np.isfinite(first) and lo < round(first * fs) < hi)
                row.update({f"timelag_min_{col}": lo / fs, f"timelag_max_{col}": hi / fs,
                            f"timelag_applied_{col}": first if inside else centre / fs,
                            f"timelag_method_{col}": ("optimized" if inside
                                                      else "optimized_default"),
                            f"timelag_class_{col}": window[3]})
            rows.append(row)
        return rows, [e.timestamp for e in entries], 0, 0

    monkeypatch.setattr(R, "_reduce_entries", reduce_entries)
    return store, windowed


def test_a_passive_gas_and_an_open_path_gas_are_reduced_again_into_their_windows(
        tmp_path, monkeypatch, caplog):
    summary = _summary()
    store, windowed = _stub_store(tmp_path, monkeypatch, summary)
    with caplog.at_level(logging.INFO, logger="fluxit"):
        n = R._default_timelag_assessment(store, FIRST_LOOK, None, 1800)
    # The step's sentence names every gas, not the sorbing ones (fluxit-185);
    # a host's diagnostics read its numbers.
    said = [r.getMessage() for r in caplog.records if "slot(s) from the store" in r.getMessage()]
    assert len(said) == 1 and re.fullmatch(
        r"Default time-lag assessment: reducing \d+ of \d+ slot\(s\) from the store with each "
        r"gas in its window; \d+ keep the lag of their first look\.", said[0]), said
    out = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()
    doc = json.loads(store.assessment_file(1800, "default", "timelag").read_text("utf-8"))
    for col in (CO2, H2O_OPEN):
        overall = doc["columns"][col]["overall"]
        assert overall["resolved"] and not doc["columns"][col]["classes"]   # no RH classes
        method = out[f"timelag_method_{col}"].astype(str)
        assert method.str.startswith("optimized").all()
        assert (out[f"timelag_class_{col}"].astype(str) == "all").all()
        applied = out[f"timelag_applied_{col}"].to_numpy(dtype=float)
        lo, hi = out[f"timelag_min_{col}"].to_numpy(), out[f"timelag_max_{col}"].to_numpy()
        assert ((applied >= lo - 1e-9) & (applied <= hi + 1e-9)).all()
        # A first look outside the window, or on the physical edge: the median.
        first = out[f"timelag_firstlook_{col}"].to_numpy(dtype=float)
        moved = ~((first > lo + 1e-9) & (first < hi - 1e-9))
        assert moved.sum() >= 20
        assert np.allclose(applied[moved], round(overall["median_s"] * FS) / FS)
        assert np.allclose(applied[~moved], first[~moved])
    # The window reaches below zero; a closed path is cut at zero, an open
    # path is not, and its median lag is negative.
    assert doc["columns"][CO2]["overall"]["window_min_s"] < 0.0
    assert out[f"timelag_min_{CO2}"].min() == 0.0
    assert doc["columns"][H2O_OPEN]["overall"]["median_s"] < 0.0
    assert out[f"timelag_min_{H2O_OPEN}"].max() < 0.0 < out[f"timelag_max_{H2O_OPEN}"].min()
    assert windowed == {CO2, H2O_OPEN} and n > 0
    assert R._default_timelag_assessment(store, FIRST_LOOK, None, 1800) == 0   # converged


def test_an_unresolved_gas_keeps_its_first_look(tmp_path, monkeypatch, caplog):
    # CH4's flux sits between nothing and its own minimum (fluxit-203).
    assert CH4_BELOW < TA.min_flux_for(CH4, TA.TimelagConfig()) < CH4_ABOVE
    summary = _summary()
    store, windowed = _stub_store(tmp_path, monkeypatch, summary)
    with caplog.at_level(logging.INFO, logger="fluxit"):
        R._default_timelag_assessment(store, FIRST_LOOK, None, 1800)
    out = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()
    assert CH4 not in windowed
    for kind in ("method", "applied", "min", "max"):
        assert out[f"timelag_{kind}_{CH4}"].tolist() == summary[f"timelag_{kind}_{CH4}"].tolist()
    doc = json.loads(store.assessment_file(1800, "default", "timelag").read_text("utf-8"))
    assert doc["columns"][CH4]["overall"]["resolved"] is False
    assert doc["columns"][CH4]["overall"]["n"] == 0
    said = [r.getMessage() for r in caplog.records if CH4 in r.getMessage()]
    assert len(said) == 1 and "keeps the lag of its first look" in said[0]
    assert "0 half-hour(s)" in said[0] and "(30 needed)" in said[0]
    result = TA.timelag_assessment(TA.with_first_looks(summary), TA.TimelagConfig())
    said = next(line for line in TA.describe(result).splitlines() if line.startswith(CH4))
    assert "n=0" in said and "UNRESOLVED" in said and "the reduction's first look" in said


def test_a_methane_flux_over_its_own_minimum_is_reduced_again_into_its_window(
        tmp_path, monkeypatch):
    """A CH4 flux of ~42 nmol m-2 s-1 never reached CO2's 2 umol m-2 s-1;
    against CH4's own minimum it votes, and is reduced in its window
    (fluxit-203, D10101)."""
    store, windowed = _stub_store(tmp_path, monkeypatch, _summary(ch4_flux=CH4_ABOVE))
    assert R._default_timelag_assessment(store, FIRST_LOOK, None, 1800) > 0
    assert windowed == {CO2, CH4, H2O_OPEN}
    doc = json.loads(store.assessment_file(1800, "default", "timelag").read_text("utf-8"))
    assert doc["columns"][CH4]["overall"]["resolved"] is True
    out = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()
    assert out[f"timelag_method_{CH4}"].astype(str).str.startswith("optimized").all()
    applied = out[f"timelag_applied_{CH4}"].to_numpy(dtype=float)
    lo, hi = out[f"timelag_min_{CH4}"].to_numpy(), out[f"timelag_max_{CH4}"].to_numpy()
    assert ((applied >= lo - 1e-9) & (applied <= hi + 1e-9)).all()


# ─────────────────── a user's reach on a passive first look ───────────────────

def test_a_reach_seeks_a_passive_first_look_again_in_its_physical_window():
    """Its first look on the edge is sought again inside its own window, cut
    at the reach -- not from 0 out to the reach, as a sorbing gas's is."""
    grid = np.round(np.arange(-2.0, 2.0 + 1e-9, 1 / FS), 10)
    near = np.exp(-((grid - 0.4) / 0.1) ** 2)
    far = 2.0 * np.exp(-((grid - 1.5) / 0.1) ** 2)              # beyond the tube's reach
    mirrored = np.exp(-((grid + 0.3) / 0.1) ** 2) + 2.0 * np.exp(-((grid + 1.5) / 0.1) ** 2)
    df = pd.DataFrame({"timestamp": pd.date_range("2024-06-01", periods=1, freq="30min")})
    for col, nominal in ((CO2, 0.16), (H2O_OPEN, 0.0)):
        df[f"timelag_actual_{col}"] = [0.8]
        df[f"timelag_method_{col}"] = ["default"]
        df[f"timelag_firstlook_{col}"] = [np.nan]
        df[f"timelag_nominal_{col}"] = [nominal]
    ts = int(TA.summary_epochs(df)[0])
    ccf = {CO2: {ts: (grid, near + far)}, H2O_OPEN: {ts: (grid, mirrored)}}
    view = TA.within_reach(TA.with_first_looks(df), 10.0, ccf, frozenset({"C"}))
    assert view[f"timelag_actual_{CO2}"].iloc[0] == pytest.approx(0.4)
    assert view[f"timelag_actual_{H2O_OPEN}"].iloc[0] == pytest.approx(-0.3)
    assert list(view[f"timelag_method_{CO2}"]) == ["covmax"]

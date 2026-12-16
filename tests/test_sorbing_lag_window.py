"""The reduction's lag window for a sorbing gas comes from the data
(fluxit-156, recipe v34): a first look up to 20 s, the time-lag assessment of
the record's first looks per RH class, and the slots decided inside their
class's window."""
from __future__ import annotations

import json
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
H2O = "H2O_MIXING_RATIO@B"
CO2 = "CO2_MIXING_RATIO@B"
FIRST_LOOK = {TL.FIRST_LOOK_KEY: 20.0}


def _ar1(n, seed, phi=0.95):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x / x.std()


def _slot(co2_lag=10, h2o_lag=80, seed=0):
    rng = np.random.default_rng(seed)
    w = _ar1(N, seed + 1)
    co2 = 400e-6 + 2e-6 * np.roll(w, co2_lag) + 1e-7 * rng.standard_normal(N)
    h2o = 10e-3 + 5e-4 * np.roll(w, h2o_lag) + 2e-5 * rng.standard_normal(N)
    d = pd.DataFrame({"W@A": w, CO2: co2, H2O: h2o})
    d.attrs["vid_type_map"] = {CO2: "gas_analyzer", H2O: "gas_analyzer"}
    d.attrs["sa_handle"] = "A"
    return d


def _md(path_type="closed", windows=None):
    # A short tube: a nominal of 0.16 s, so EddyPro's H2O window ends at 2.06 s;
    # fluxit's estimate from the geometry, so a closed path keeps its floor of 0
    # (a declared nominal would lift it, fluxit-244). An open path has no tube:
    # its 0.16 s is declared, and its window centred on it (fluxit-242).
    block = ({"tube_length": "100", "tube_inner_diam": "4", "flow_rate": "4.712389"}
             if path_type == "closed" else {"physical_delay": 160.0})
    md = {"Site": {"sampling_frequency": FS},
          "instrument.B": {"path_type": path_type, "electronic_delay": 0.0, **block}}
    if windows is not None:
        md[TL.LAG_WINDOWS_MD_KEY] = windows
    return md


def _res():
    return SimpleNamespace(raw={}, bm={})


def _covmax(cfg, md, **slot):
    res = _res()
    TL.compensate_timelag_covmax(cfg, md, _slot(**slot), res)
    return res.raw


# ────────────────────────── the step ──────────────────────────

def test_without_the_recipe_key_h2o_keeps_eddypros_window():
    raw = _covmax({}, _md())
    assert raw[f"TIMELAG_MAX_{H2O}"] == pytest.approx(41 / FS)
    assert raw[f"TIMELAG_DECISION_{H2O}"] == "edge_nominal"
    assert f"TIMELAG_FIRSTLOOK_{H2O}" not in raw


def test_the_first_look_finds_a_lag_beyond_eddypros_window():
    raw = _covmax(FIRST_LOOK, _md())
    assert raw[f"TIMELAG_FIRSTLOOK_{H2O}"] == pytest.approx(4.0)
    assert raw[f"TIMELAG_APPLIED_{H2O}"] == pytest.approx(4.0)
    assert raw[f"TIMELAG_METHOD_{H2O}"] == "covmax"
    assert (raw[f"TIMELAG_MIN_{H2O}"], raw[f"TIMELAG_MAX_{H2O}"]) == (0.0, 20.0)


def test_a_passive_gas_first_look_is_plain_covmax():
    """Its first look is its physical window (fluxit-182): plain covmax's
    decision to the bit, with the first look and its covariance beside it."""
    plain, first = _covmax({}, _md()), _covmax(FIRST_LOOK, _md())
    co2 = {k: v for k, v in plain.items() if k.endswith(CO2)}
    looked = {k: v for k, v in first.items() if k.endswith(CO2)}
    assert co2 and co2 == {k: v for k, v in looked.items() if "FIRST" not in k}
    assert looked[f"TIMELAG_FIRSTLOOK_{CO2}"] == looked[f"TIMELAG_APPLIED_{CO2}"] == 0.5


def test_an_open_path_sorbing_gas_looks_in_its_physical_window():
    """No tube to be held on: the separation's window centred on the
    declared nominal (0.16 +/- 0.9 s, fluxit-242), not 20 s."""
    raw = _covmax(FIRST_LOOK, _md("open"), h2o_lag=5)
    assert raw[f"TIMELAG_FIRSTLOOK_{H2O}"] == pytest.approx(0.25)
    assert (raw[f"TIMELAG_MIN_{H2O}"], raw[f"TIMELAG_MAX_{H2O}"]) == (-15 / FS, 21 / FS)


def test_inside_its_class_window_the_peak_is_the_first_looks():
    raw = _covmax(FIRST_LOOK, _md(windows={H2O: (3.0, 5.0, 4.2, "rh60-70")}))
    assert raw[f"TIMELAG_APPLIED_{H2O}"] == pytest.approx(4.0)
    assert raw[f"TIMELAG_ACTUAL_{H2O}"] == raw[f"TIMELAG_FIRSTLOOK_{H2O}"]
    assert raw[f"TIMELAG_METHOD_{H2O}"] == "optimized"
    assert raw[f"TIMELAG_CLASS_{H2O}"] == "rh60-70"
    assert (raw[f"TIMELAG_MIN_{H2O}"], raw[f"TIMELAG_MAX_{H2O}"]) == (3.0, 5.0)


def test_on_its_class_windows_edge_the_class_median_is_applied():
    raw = _covmax(FIRST_LOOK, _md(windows={H2O: (1.0, 2.0, 1.5, "rh20-30")}))
    assert raw[f"TIMELAG_APPLIED_{H2O}"] == pytest.approx(1.5)
    assert raw[f"TIMELAG_METHOD_{H2O}"] == "optimized_default"
    assert raw[f"TIMELAG_DECISION_{H2O}"] == "edge_assessed"
    assert raw[f"TIMELAG_FIRSTLOOK_{H2O}"] == pytest.approx(4.0)


def test_a_window_is_clipped_to_the_first_look():
    assert TL.windowed_in_first_look((-1.0, 30.0, 4.0, "all"), FS, (10, 400), True) == (10, 400, 80)


def _covmax_frame(cfg, md, **slot):
    """The step's results and the summary's covariances of the frame it shifted."""
    from fluxit.onboard_products import _add_covariances
    d, res = _slot(**slot), _res()
    TL.compensate_timelag_covmax(cfg, md, d, res)
    row = {}
    _add_covariances({c: d[c].to_numpy(dtype=float) for c in d.columns}, row, {"W": "W@A"})
    return res.raw, row


def test_the_first_looks_covariance_is_the_summarys_at_the_lag_it_applied():
    """Formed as the summary forms ``cov_w_``: where the first look is the
    lag applied, the same number to the last bit."""
    raw, row = _covmax_frame(FIRST_LOOK, _md())
    assert raw[f"TIMELAG_APPLIED_{H2O}"] == raw[f"TIMELAG_FIRSTLOOK_{H2O}"]
    assert raw[f"TIMELAG_FIRSTCOV_{H2O}"] == row[f"cov_w_{H2O}"]
    assert raw[f"TIMELAG_FIRSTCOV_{H2O}"] > 4e-4              # 5e-4 w'^2 at the peak
    assert raw[f"TIMELAG_FIRSTCOV_{CO2}"] == row[f"cov_w_{CO2}"]   # a passive gas's too


def test_a_window_does_not_move_the_first_looks_covariance():
    """Decided at its class's median on the window's edge: the frame's
    covariance is taken there, the first look's stays the first look's."""
    alone, _row = _covmax_frame(FIRST_LOOK, _md())
    raw, row = _covmax_frame(FIRST_LOOK, _md(windows={H2O: (1.0, 2.0, 1.5, "rh20-30")}))
    assert raw[f"TIMELAG_APPLIED_{H2O}"] == pytest.approx(1.5)
    assert raw[f"TIMELAG_FIRSTCOV_{H2O}"] == alone[f"TIMELAG_FIRSTCOV_{H2O}"]
    assert abs(row[f"cov_w_{H2O}"]) < 0.5 * raw[f"TIMELAG_FIRSTCOV_{H2O}"]


def test_a_first_look_on_the_edge_has_no_covariance():
    raw, _row = _covmax_frame(FIRST_LOOK, _md(), h2o_lag=400)     # on the 20 s edge
    assert np.isnan(raw[f"TIMELAG_FIRSTLOOK_{H2O}"])
    assert np.isnan(raw[f"TIMELAG_FIRSTCOV_{H2O}"])


def test_the_summary_keeps_the_first_looks_covariance():
    from fluxit.onboard_products import _add_timelag_persisted
    row = {}
    _add_timelag_persisted(row, {f"TIMELAG_FIRSTLOOK_{H2O}": 4.0,
                                 f"TIMELAG_FIRSTCOV_{H2O}": 5e-4})
    assert row == {f"timelag_firstlook_{H2O}": 4.0, f"timelag_firstcov_{H2O}": 5e-4}


# ────────────────────────── the first looks' view ──────────────────────────

def test_the_view_takes_a_first_look_as_the_peak_and_leaves_passive_gases():
    df = pd.DataFrame({f"timelag_actual_{H2O}": [1.0, 2.0],
                       f"timelag_method_{H2O}": ["optimized", "optimized_default"],
                       f"timelag_firstlook_{H2O}": [3.5, np.nan],
                       f"timelag_actual_{CO2}": [0.5, 0.6],
                       f"timelag_method_{CO2}": ["covmax", "default"]})
    view = TA.with_first_looks(df)
    assert view[f"timelag_actual_{H2O}"].iloc[0] == 3.5
    assert list(view[f"timelag_method_{H2O}"]) == ["covmax", "default"]
    assert list(view[f"timelag_method_{CO2}"]) == ["covmax", "default"]
    assert df[f"timelag_actual_{H2O}"].iloc[0] == 1.0          # a copy
    plain = df.drop(columns=[f"timelag_firstlook_{H2O}"])
    assert TA.with_first_looks(plain) is plain


def test_the_view_votes_a_first_look_by_its_own_covariance():
    """Where the first look found a peak its covariance is the flux the vote
    reads; an edge first look keeps the stored one, as does every other gas."""
    df = pd.DataFrame({f"timelag_actual_{H2O}": [1.0, 2.0],
                       f"timelag_method_{H2O}": ["optimized", "optimized_default"],
                       f"timelag_firstlook_{H2O}": [3.5, np.nan],
                       f"timelag_firstcov_{H2O}": [5e-5, np.nan],
                       f"cov_w_{H2O}": [2e-6, 3e-6],
                       f"timelag_actual_{CO2}": [0.5, 0.6],
                       f"cov_w_{CO2}": [-4e-7, -5e-7]})
    view = TA.with_first_looks(df)
    assert list(view[f"cov_w_{H2O}"]) == [5e-5, 3e-6]
    assert list(view[f"cov_w_{CO2}"]) == [-4e-7, -5e-7]
    assert list(df[f"cov_w_{H2O}"]) == [2e-6, 3e-6]               # a copy
    ok = TA.votes(view, H2O, TA.TimelagConfig())
    assert list(ok) == [True, False]                               # 5e-5 clears 1.1e-5


# ─────────────────── the default time-lag assessment ───────────────────

def _first_look_summary(n=400, seed=0):
    """H2O first looks growing with RH (1 s at RH 20 to 5 s at RH 90), a few on
    the edge; a passive CO2 with no first look. Every flux is well above the
    default minimum (``timelag_assessment.min_flux_for``), so every peak votes;
    a first look's own covariance is the flux at its peak, which the first
    pass applied."""
    rng = np.random.default_rng(seed)
    rh = rng.uniform(15, 95, n)
    look = np.round((1.0 + (rh - 20) / 70 * 4.0 + rng.normal(0, 0.3, n)) * FS) / FS
    edge = rng.random(n) < 0.05
    look[edge] = np.nan
    return pd.DataFrame({
        f"cov_w_{H2O}": 5e-5,
        f"cov_w_{CO2}": -4e-7,
        "timestamp": pd.date_range("2024-06-01", periods=n, freq="30min"),
        "rh": rh,
        f"timelag_firstlook_{H2O}": look,
        f"timelag_firstcov_{H2O}": np.where(edge, np.nan, 5e-5),
        f"timelag_actual_{H2O}": np.where(edge, 20.0, look),
        f"timelag_applied_{H2O}": np.where(edge, 3 / FS, look),
        f"timelag_nominal_{H2O}": 0.16,
        f"timelag_min_{H2O}": 0.0,
        f"timelag_max_{H2O}": 20.0,
        f"timelag_method_{H2O}": np.where(edge, "default", "covmax"),
        f"timelag_actual_{CO2}": 0.5,
        f"timelag_applied_{CO2}": 0.5,
        f"timelag_method_{CO2}": "covmax",
    })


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
    monkeypatch.setattr(fluxit.slot_metadata, "record_views", lambda md: [{}])
    monkeypatch.setattr(fluxit.run, "_timelag_splits", lambda md, df: [])
    monkeypatch.setattr(fluxit.metadata, "build_md_struct", lambda st: {})
    monkeypatch.setattr(fluxit.onboard, "resolve_onboard_sampling_frequency",
                        lambda md, cfg: FS)
    monkeypatch.setattr(R, "slot_jobs", lambda s, sec: [SimpleNamespace(timestamp=int(t))
                                                        for t in epochs])
    calls, messages = [], []

    def reduce_entries(store, cfg, syscfg, store_md, entries, worker_args, out_dir, merge,
                       num_workers, progress_message=R.REDUCE_PROGRESS):
        """The step's decision, as `_decide_first_look` takes it, on the stored
        first look; a slot decided off its first look has its flux taken at
        the lag applied, below the default minimum, as the reduction takes
        cov_w_ off the peak."""
        stored = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()
        at = dict(zip(TA.summary_epochs(stored), range(len(stored)), strict=True))
        rows = []
        for _root, e, _cfg, fs, windows in worker_args:
            row = stored.iloc[at[e.timestamp]].to_dict()
            lo, hi, centre = TL.windowed_in_first_look(windows[H2O], fs, (0, 400), True)
            first = row[f"timelag_firstlook_{H2O}"]
            inside = np.isfinite(first) and lo < round(first * fs) < hi
            row.update({f"timelag_min_{H2O}": lo / fs, f"timelag_max_{H2O}": hi / fs,
                        f"timelag_applied_{H2O}": first if inside else centre / fs,
                        f"timelag_method_{H2O}": "optimized" if inside else "optimized_default",
                        f"timelag_class_{H2O}": windows[H2O][3]})
            if not inside:
                row[f"cov_w_{H2O}"] = 5e-6
            rows.append(row)
        calls.append(len(rows))
        messages.append(progress_message)
        return rows, [e.timestamp for e in entries], 0, 0

    monkeypatch.setattr(R, "_reduce_entries", reduce_entries)
    store.messages = messages
    return store, record, calls


def test_the_default_time_lag_assessment_decides_every_slot_in_its_class_window(tmp_path, monkeypatch):
    summary = _first_look_summary()
    store, record, calls = _stub_store(tmp_path, monkeypatch, summary)
    n = R._default_timelag_assessment(store, FIRST_LOOK, None, 1800)
    out = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()

    method = out[f"timelag_method_{H2O}"].astype(str)
    assert method.str.startswith("optimized").all()
    # RH 15-20 holds too few slots for a class of its own: the gas's overall.
    assert out[f"timelag_class_{H2O}"].astype(str).str.fullmatch(r"rh\d+-\d+|all").all()
    # Re-reduced: every edge first look and every first look outside its window.
    assert n == calls[0] and n >= int(summary[f"timelag_firstlook_{H2O}"].isna().sum())
    # Counted under the step's own name, never as the reduction's slots.
    assert store.messages == [R.TIMELAG_PROGRESS]
    assert "default time-lag assessment" in R.TIMELAG_PROGRESS
    kept = method == "optimized"
    assert np.allclose(out.loc[kept, f"timelag_applied_{H2O}"],
                       out.loc[kept, f"timelag_firstlook_{H2O}"])
    # The windows grow with RH, as the first looks do.
    by_class = out.groupby(f"timelag_class_{H2O}")[f"timelag_max_{H2O}"].first()
    assert by_class["rh80-90"] > by_class["rh20-30"]
    # The passive gas is not touched, and every fingerprint is kept.
    assert (out[f"timelag_method_{CO2}"] == "covmax").all()
    assert len(record.reduced) == len(summary)


def test_the_default_time_lag_assessment_is_idempotent(tmp_path, monkeypatch):
    store, _record, calls = _stub_store(tmp_path, monkeypatch, _first_look_summary())
    R._default_timelag_assessment(store, FIRST_LOOK, None, 1800)
    saved = store.assessment_file(1800, "default", "timelag")
    before = (tmp_path / "summary.parquet").read_bytes(), saved.read_bytes()
    assert R._default_timelag_assessment(store, FIRST_LOOK, None, 1800) == 0
    assert len(calls) == 1
    assert ((tmp_path / "summary.parquet").read_bytes(), saved.read_bytes()) == before


def test_the_default_is_the_fit_its_windows_come_from(tmp_path, monkeypatch):
    """Kept as the station's default time-lag assessment: the fit at the
    defaults of the first looks, whose windows the slots were decided in."""
    summary = _first_look_summary()
    store, _record, _calls = _stub_store(tmp_path, monkeypatch, summary)
    R._default_timelag_assessment(store, FIRST_LOOK, None, 1800)
    doc = json.loads(store.assessment_file(1800, "default", "timelag").read_text("utf-8"))
    fit = TA.timelag_assessment(TA.with_first_looks(summary), TA.TimelagConfig())
    assert json.dumps(doc, sort_keys=True) == json.dumps(TA.as_dict(fit), sort_keys=True)
    out = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()
    rh80 = next(c for c in fit.columns[H2O].classes if c.label == "rh80-90")
    in80 = out[f"timelag_class_{H2O}"].astype(str) == "rh80-90"
    assert out.loc[in80, f"timelag_max_{H2O}"].max() == pytest.approx(rh80.window_max_s,
                                                                    abs=1 / FS)


def test_a_refit_at_the_defaults_of_the_reduced_store_is_the_saved_default(tmp_path, monkeypatch):
    """The windows move the lag of the slots they reduce again, and with it
    their cov_w_, here below the minimum flux; the votes read each first
    look's own covariance, so the fit ``fluxit assess timelag`` makes at the
    defaults of the reduced store is the saved default to the bit, and a
    second pass finds nothing to do."""
    from fluxit.steps.flux.timelag_io import lag_view
    store, _record, calls = _stub_store(tmp_path, monkeypatch, _first_look_summary())
    R._default_timelag_assessment(store, FIRST_LOOK, None, 1800)
    final = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()
    weak = final[f"cov_w_{H2O}"] < TA.min_flux_for(H2O, TA.TimelagConfig())
    moved = weak & final[f"timelag_firstlook_{H2O}"].notna()
    assert moved.sum() >= 20                  # votes whose cov_w_ the windows took away
    saved = store.assessment_file(1800, "default", "timelag").read_text("utf-8")
    refit = TA.timelag_assessment(lag_view(final, TA.TimelagConfig(), tmp_path),
                                  TA.TimelagConfig())
    assert json.dumps(TA.as_dict(refit), indent=2) == saved
    assert R._default_timelag_assessment(store, FIRST_LOOK, None, 1800) == 0
    assert len(calls) == 1
    # Read at the lag applied, the flux would have lost those votes.
    at_applied = TA.timelag_assessment(
        TA.with_first_looks(final.drop(columns=[f"timelag_firstcov_{H2O}"])), TA.TimelagConfig())
    assert at_applied.columns[H2O].overall.n == refit.columns[H2O].overall.n - int(moved.sum())


def test_without_the_recipe_key_no_slot_is_reduced_in_the_windows(tmp_path, monkeypatch):
    store, _record, calls = _stub_store(tmp_path, monkeypatch, _first_look_summary())
    assert R._default_timelag_assessment(store, {}, None, 1800) == 0
    assert calls == []
    # The default is kept all the same: every station has one.
    assert store.assessment_file(1800, "default", "timelag").is_file()


def test_the_stored_windows_reproduce_a_slots_decision(tmp_path, monkeypatch):
    store, _record, _calls = _stub_store(tmp_path, monkeypatch, _first_look_summary())
    R._default_timelag_assessment(store, FIRST_LOOK, None, 1800)
    out = pq.read_table(str(tmp_path / "summary.parquet")).to_pandas()
    windows = R._stored_lag_windows(store, 1800)
    ts = int(TA.summary_epochs(out)[0])
    lo, hi, centre, cls = windows[ts][H2O]
    assert (lo, hi, cls) == (out[f"timelag_min_{H2O}"].iloc[0], out[f"timelag_max_{H2O}"].iloc[0],
                             out[f"timelag_class_{H2O}"].iloc[0])

"""Time-lag optimisation: the assessment, the ``optimized`` method, lag
inheritance, and the per-slot persistence the assessment is built on."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit.onboard_products import compute_slot_summary
from fluxit.steps.flux import timelag_assessment as TA
from fluxit.steps.flux import timelag_io as TIO
from fluxit.steps.raw import compensate_timelag as TL

FS = 20.0
N = 12000


# ────────────────────────── synthetic slot ──────────────────────────

def _ar1(n, seed, phi=0.95):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x / x.std()


def _slot(co2_lag=20, h2o_lag=30, ch4_signal=0.0, seed=0):
    rng = np.random.default_rng(seed)
    w = _ar1(N, seed + 1)
    t = 290.0 + 0.1 * _ar1(N, seed + 2)
    co2 = 400e-6 + 2e-6 * np.roll(w, co2_lag) + 1e-7 * rng.standard_normal(N)
    h2o = 10e-3 + 5e-4 * np.roll(w, h2o_lag) + 2e-5 * rng.standard_normal(N)
    ch4 = 1.9e-6 + ch4_signal * np.roll(w, co2_lag) + 1e-9 * rng.standard_normal(N)
    d = pd.DataFrame({"W@A": w, "T_SONIC@A": t, "CO2_MIXING_RATIO@B": co2,
                      "H2O_MIXING_RATIO@B": h2o, "CH4_MIXING_RATIO@B": ch4})
    d.attrs["vid_type_map"] = {"CO2_MIXING_RATIO@B": "gas_analyzer",
                               "H2O_MIXING_RATIO@B": "gas_analyzer",
                               "CH4_MIXING_RATIO@B": "gas_analyzer"}
    d.attrs["sa_handle"] = "A"
    return d


def _md(nominal_ms=1000.0):
    return {"Site": {"sampling_frequency": FS, "elevation": 50.0},
            "instrument.B": {"path_type": "closed", "electronic_delay": 0.0,
                             "physical_delay": nominal_ms}}


def _res():
    return SimpleNamespace(raw={}, bm={})


# ────────────────────────── covmax: unchanged, plus inheritance ──────────────────────────

def test_covmax_finds_the_lags_and_records_seconds():
    d, md, res = _slot(), _md(), _res()
    TL.compensate_timelag_covmax({}, md, d, res)
    assert res.raw["TIMELAG_APPLIED_CO2_MIXING_RATIO@B"] == pytest.approx(20 / FS)
    assert res.raw["TIMELAG_APPLIED_H2O_MIXING_RATIO@B"] == pytest.approx(30 / FS)
    assert res.raw["TIMELAG_METHOD_CO2_MIXING_RATIO@B"] == "covmax"
    assert res.raw["TIMELAG_NOMINAL_CO2_MIXING_RATIO@B"] == pytest.approx(1.0)
    assert "TIMELAG_DONOR_CH4_MIXING_RATIO@B" not in res.raw


def test_ch4_without_signal_inherits_co2s_lag_on_the_same_analyser():
    d, md, res = _slot(ch4_signal=0.0), _md(), _res()
    cfg = {"raw.compensate_timelag.inherit_from": "CO2"}
    TL.compensate_timelag_covmax(cfg, md, d, res)
    assert res.raw["TIMELAG_APPLIED_CH4_MIXING_RATIO@B"] == pytest.approx(20 / FS)
    assert res.raw["TIMELAG_METHOD_CH4_MIXING_RATIO@B"] == "inherited"
    assert res.raw["TIMELAG_DONOR_CH4_MIXING_RATIO@B"] == "CO2_MIXING_RATIO@B"
    # the sorbing species keeps its own decision
    assert res.raw["TIMELAG_APPLIED_H2O_MIXING_RATIO@B"] == pytest.approx(30 / FS)
    assert res.raw["TIMELAG_METHOD_H2O_MIXING_RATIO@B"] == "covmax"
    assert "TIMELAG_DONOR_H2O_MIXING_RATIO@B" not in res.raw


def test_inherited_lag_can_be_refined_locally():
    # CH4 carries a real signal at CO2's lag + 2 samples; refinement finds it
    d = _slot(ch4_signal=1e-8, seed=3)
    d["CH4_MIXING_RATIO@B"] = np.roll(d["CH4_MIXING_RATIO@B"].to_numpy(), 2)
    md, res = _md(), _res()
    cfg = {"raw.compensate_timelag.inherit_from": "CO2",
           "raw.compensate_timelag.inherit_refine_s": 0.5}
    TL.compensate_timelag_covmax(cfg, md, d, res)
    assert res.raw["TIMELAG_APPLIED_CH4_MIXING_RATIO@B"] == pytest.approx(22 / FS)
    assert res.raw["TIMELAG_METHOD_CH4_MIXING_RATIO@B"] == "inherited_refined"


def test_inheritance_is_per_analyser():
    d, md, res = _slot(), _md(), _res()
    d = d.rename(columns={"CH4_MIXING_RATIO@B": "CH4_MIXING_RATIO@C"})
    d.attrs["vid_type_map"] = {"CO2_MIXING_RATIO@B": "gas_analyzer",
                               "H2O_MIXING_RATIO@B": "gas_analyzer",
                               "CH4_MIXING_RATIO@C": "gas_analyzer"}
    d.attrs["sa_handle"] = "A"
    md["instrument.C"] = {"path_type": "closed", "electronic_delay": 0.0,
                          "physical_delay": 1000.0}
    TL.compensate_timelag_covmax({"raw.compensate_timelag.inherit_from": "CO2"}, md, d, res)
    assert "TIMELAG_DONOR_CH4_MIXING_RATIO@C" not in res.raw


# ────────────────────────── the summary persists what covmax found ──────────────────────────

def test_summary_row_carries_the_timelag_columns():
    d = _slot()
    row = compute_slot_summary(
        d, list(d.columns), timestamp="2024-06-01 10:00:00", filename="f", file_id="x",
        vid_map={"W": "W@A", "T_SONIC": "T_SONIC@A"},
        qc_raw={"TIMELAG_ACTUAL_CO2_MIXING_RATIO@B": 1.0,
                "TIMELAG_APPLIED_CO2_MIXING_RATIO@B": 1.0,
                "TIMELAG_METHOD_CO2_MIXING_RATIO@B": "covmax",
                "TIMELAG_DONOR_CH4_MIXING_RATIO@B": "CO2_MIXING_RATIO@B",
                "qc.itc.w": 12.0})
    assert row["timelag_actual_CO2_MIXING_RATIO@B"] == 1.0
    assert row["timelag_method_CO2_MIXING_RATIO@B"] == "covmax"
    assert row["timelag_donor_CH4_MIXING_RATIO@B"] == "CO2_MIXING_RATIO@B"
    assert row["qc_itc_w"] == 12.0


# ────────────────────────── the assessment ──────────────────────────

def _summary(n=600, seed=0):
    """CO2 lags around 1.0 s; H2O lag growing with RH (0.8 s at RH 20 to
    3.0 s at RH 90), a few edge-fallback slots that must be ignored. Every
    half-hour's flux is well above the default minimum (|FC| ~ 17 umol m-2
    s-1, |LE| ~ 90 W m-2), so every peak votes."""
    rng = np.random.default_rng(seed)
    rh = rng.uniform(15, 95, n)
    co2 = rng.normal(1.0, 0.05, n)
    h2o = 0.8 + (rh - 20) / 70 * 2.2 + rng.normal(0, 0.05, n)
    method_co2 = np.where(rng.random(n) < 0.05, "default", "covmax")
    co2[method_co2 == "default"] = 9.0                # the nominal, not a peak
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-06-01", periods=n, freq="30min"),
        "rh": rh,
        "timelag_actual_CO2_MIXING_RATIO@B": co2,
        "timelag_method_CO2_MIXING_RATIO@B": method_co2,
        "timelag_actual_H2O_MIXING_RATIO@B": h2o,
        "timelag_method_H2O_MIXING_RATIO@B": "covmax",
        "cov_w_CO2_MIXING_RATIO@B": -4e-7,
        "cov_w_H2O_MIXING_RATIO@B": 5e-5,
    })


def test_assessment_medians_windows_and_rh_classes():
    res = TA.timelag_assessment(_summary(), TA.TimelagConfig())
    co2 = res.columns["CO2_MIXING_RATIO@B"]
    assert not co2.sorbing and co2.overall.resolved
    assert co2.overall.median_s == pytest.approx(1.0, abs=0.02)
    # the edge-fallback slots (lag 9 s) did not enter the statistics
    assert co2.overall.window_max_s < 1.5
    med = co2.overall.median_s
    assert co2.overall.window_min_s <= med - 0.3 + 1e-12
    assert co2.overall.window_max_s >= med + 0.3 - 1e-12
    h2o = res.columns["H2O_MIXING_RATIO@B"]
    assert h2o.sorbing and len(h2o.classes) == 10
    c20 = h2o.stats_for_rh(25.0)
    c80 = h2o.stats_for_rh(85.0)
    assert c20.label == "rh20-30" and c80.label == "rh80-90"
    assert c80.median_s > c20.median_s + 1.5
    # a class with no slots (RH < 15 never happens) and a thin one (RH 15-20
    # only), with none drier, take the nearest resolved class's window
    assert h2o.pooled_classes == {"rh0-10": "rh20-30", "rh10-20": "rh20-30"}
    assert h2o.stats_for_rh(5.0) is h2o.stats_for_rh(15.0) is c20
    assert h2o.stats_for_rh(None) is h2o.overall


def _thin_summary(width=10.0):
    """H2O votes by RH class (10 % classes): 50-60: 60 at ~1 s; 60-70: 10 at
    ~3 s; 70-80: 10 at ~5 s; 80-90: 40 at ~6 s; 90-100: 5 at ~8 s; none
    drier than 50 %. Every flux above the default minimum."""
    rng = np.random.default_rng(3)
    plan = [(55.0, 60, 1.0), (65.0, 10, 3.0), (75.0, 10, 5.0), (85.0, 40, 6.0), (95.0, 5, 8.0)]
    rh = np.concatenate([np.full(n, c) + rng.uniform(-4.9, 4.9, n) for c, n, _ in plan])
    lag = np.concatenate([rng.normal(m, 0.1, n) for _c, n, m in plan])
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-06-01", periods=rh.size, freq="30min"),
        "rh": rh,
        "timelag_actual_H2O_MIXING_RATIO@B": lag,
        "timelag_method_H2O_MIXING_RATIO@B": "covmax",
        "cov_w_H2O_MIXING_RATIO@B": 5e-5,
    })


def test_a_thin_rh_class_is_pooled_into_the_nearest_resolved_drier_class(tmp_path):
    df = _thin_summary()
    res = TA.timelag_assessment(df, TA.TimelagConfig())
    h2o = res.columns["H2O_MIXING_RATIO@B"]
    by = {c.label: c for c in h2o.classes}
    assert h2o.pooled_classes == {
        # none drier than the first resolved class: the nearest resolved one
        "rh0-10": "rh50-60", "rh10-20": "rh50-60", "rh20-30": "rh50-60",
        "rh30-40": "rh50-60", "rh40-50": "rh50-60",
        # the nearest resolved drier class, skipping thin ones between
        "rh60-70": "rh50-60", "rh70-80": "rh50-60", "rh90-100": "rh80-90"}
    # their votes fit one window: the target's, refitted over both
    lag = df["timelag_actual_H2O_MIXING_RATIO@B"].to_numpy()
    rh = df["rh"].to_numpy()
    joint = TA._stats(lag[(rh >= 50) & (rh < 80)], TA.TimelagConfig(), 50.0, 60.0)
    assert by["rh50-60"] == joint and by["rh50-60"].n == 80
    assert by["rh50-60"].window_max_s > 3.0           # the humid votes widen it
    assert by["rh80-90"].n == 45 and by["rh80-90"].resolved
    # a thin class keeps its own statistics, unresolved, and hands out the target's
    assert by["rh60-70"].n == 10 and not by["rh60-70"].resolved
    assert h2o.stats_for_rh(65.0) is by["rh50-60"] and h2o.stats_for_rh(75.0) is by["rh50-60"]
    assert h2o.stats_for_rh(95.0) is by["rh80-90"] and h2o.stats_for_rh(100.0) is by["rh80-90"]
    assert h2o.stats_for_rh(5.0) is by["rh50-60"]
    windows = TA.lag_windows_at(res, None, 72.0)["H2O_MIXING_RATIO@B"]
    assert windows == (joint.window_min_s, joint.window_max_s, joint.median_s, "rh50-60")
    assert "rh60-70: n=10" in TA.describe(res) and "(pooled into rh50-60)" in TA.describe(res)
    # the file keeps the pooling, and the read-back result hands out the same windows
    path = tmp_path / "timelag_assessment.json"
    TIO.write_timelag(res, path)
    back = TIO.read_timelag(path).columns["H2O_MIXING_RATIO@B"]
    assert back.pooled_classes == h2o.pooled_classes
    for x in (5.0, 55.0, 65.0, 85.0, 99.0):
        assert back.stats_for_rh(x) == h2o.stats_for_rh(x)


def test_a_users_version_pools_its_own_thin_classes_by_the_same_rule():
    """5 % classes: 50-55 and 55-60 resolve or not on their own votes, and
    each thin class goes to its nearest resolved drier one."""
    res = TA.timelag_assessment(_thin_summary(), TA.TimelagConfig(rh_class_width=5.0))
    h2o = res.columns["H2O_MIXING_RATIO@B"]
    resolved = [c.label for c in h2o.classes if c.resolved]
    assert resolved and all(h2o.pooled_classes[c.label] in resolved
                            for c in h2o.classes if not c.resolved)
    for c in h2o.classes:
        if not c.resolved:
            into = h2o.pooled_classes[c.label]
            drier = [r for r in h2o.classes if r.resolved and r.rh_max <= c.rh_min]
            assert into == (drier[-1].label if drier else resolved[0])


def test_with_no_class_resolved_nothing_is_pooled():
    df = _thin_summary()
    res = TA.timelag_assessment(df, TA.TimelagConfig(min_slots=100))
    h2o = res.columns["H2O_MIXING_RATIO@B"]
    assert h2o.overall.resolved and not any(c.resolved for c in h2o.classes)
    assert h2o.pooled_classes == {}
    assert h2o.stats_for_rh(65.0) is h2o.overall
    # a gas that is not sorbing has no classes to pool
    assert TA.timelag_assessment(_summary(), TA.TimelagConfig()).columns[
        "CO2_MIXING_RATIO@B"].pooled_classes == {}


def test_assessment_unresolved_below_min_slots():
    res = TA.timelag_assessment(_summary(n=20), TA.TimelagConfig(min_slots=30))
    assert not res.columns["CO2_MIXING_RATIO@B"].overall.resolved


def test_assessment_json_round_trip(tmp_path):
    res = TA.timelag_assessment(_summary(), TA.TimelagConfig(min_slots=25))
    path = tmp_path / "timelag_assessment.json"
    TIO.write_timelag(res, path)
    back = TIO.read_timelag(path)
    assert back.config.min_slots == 25
    assert back.columns.keys() == res.columns.keys()
    # NaN-aware: unresolved classes carry NaN statistics on both sides
    assert json.dumps(TA.as_dict(back), sort_keys=True) == json.dumps(TA.as_dict(res), sort_keys=True)
    assert json.loads(path.read_text())["version"] == TA.TIMELAG_ASSESSMENT_VERSION


def test_config_builder_validates():
    cfg = {"raw.compensate_timelag.optimized.min_slots": "40",
           "raw.compensate_timelag.optimized.peaks_only": "false",
           "raw.compensate_timelag.optimized.rh_class_width": "20"}
    tc = TIO.build_timelag_config(cfg)
    assert tc.min_slots == 40 and tc.peaks_only is False and tc.rh_class_width == 20.0
    with pytest.raises(ValueError):
        TIO.build_timelag_config({"raw.compensate_timelag.optimized.rh_class_width": "30"})
    with pytest.raises(ValueError):
        TIO.build_timelag_config({"raw.compensate_timelag.optimized.low_pct": "95"})
    with pytest.raises(ValueError, match="renamed min_slots"):
        TIO.build_timelag_config({"raw.compensate_timelag.optimized.min_runs": "30"})


# ────────────────────────── the optimized method ──────────────────────────

def _assessment_file(tmp_path, co2_median=1.0, h2o_by_rh=None, resolved=True):
    """An assessment with CO2 around `co2_median` and H2O per RH class."""
    cfg = TA.TimelagConfig()
    co2 = TA.ClassStats(None, None, 100, co2_median, co2_median - 0.4,
                        co2_median + 0.4, resolved)
    classes = []
    for lo in range(0, 100, 10):
        med = (h2o_by_rh or {}).get(lo)
        if med is None:
            classes.append(TA.ClassStats(float(lo), float(lo + 10), 0, float("nan"),
                                         float("nan"), float("nan"), False))
        else:
            classes.append(TA.ClassStats(float(lo), float(lo + 10), 100, med,
                                         med - 0.3, med + 0.3, True))
    h2o = TA.ColumnResult("H2O_MIXING_RATIO@B", "H2O", "B", True,
                          TA.ClassStats(None, None, 500, 1.5, 0.5, 3.5, True), classes)
    result = TA.TimelagAssessmentResult(
        1, cfg, 600,
        {"CO2_MIXING_RATIO@B": TA.ColumnResult("CO2_MIXING_RATIO@B", "CO2", "B", False, co2),
         "H2O_MIXING_RATIO@B": h2o})
    path = tmp_path / "timelag_assessment.json"
    TIO.write_timelag(result, path)
    return path


def test_optimized_searches_inside_the_assessed_window(tmp_path):
    path = _assessment_file(tmp_path, co2_median=1.0)
    d, md, res = _slot(co2_lag=20, h2o_lag=30), _md(), _res()
    cfg = {"raw.compensate_timelag": "optimized",
           "raw.compensate_timelag.optimized.assessment_path": str(path)}
    TL.compensate_timelag_driver(cfg, md, d, res)
    assert res.raw["TIMELAG_APPLIED_CO2_MIXING_RATIO@B"] == pytest.approx(20 / FS)
    assert res.raw["TIMELAG_METHOD_CO2_MIXING_RATIO@B"] == "optimized"
    assert res.raw["TIMELAG_CLASS_CO2_MIXING_RATIO@B"] == "all"
    assert res.raw["TIMELAG_MIN_CO2_MIXING_RATIO@B"] == pytest.approx(0.6)
    assert res.raw["TIMELAG_MAX_CO2_MIXING_RATIO@B"] == pytest.approx(1.4)
    # H2O: no resolved class for this slot's RH -> overall statistics
    assert res.raw["TIMELAG_APPLIED_H2O_MIXING_RATIO@B"] == pytest.approx(30 / FS)
    assert res.raw["TIMELAG_CLASS_H2O_MIXING_RATIO@B"] == "all"
    # CH4 has no assessment entry -> plain covmax with the EddyPro window
    assert res.raw["TIMELAG_METHOD_CH4_MIXING_RATIO@B"] in {"covmax", "default"}


def test_optimized_falls_back_to_the_assessed_median_not_the_nominal(tmp_path):
    # true lag 20 samples = 1.0 s, but the assessed window sits at 2.0 +/- 0.4 s
    path = _assessment_file(tmp_path, co2_median=2.0)
    d, md, res = _slot(co2_lag=20), _md(nominal_ms=5000.0), _res()
    cfg = {"raw.compensate_timelag.optimized.assessment_path": str(path)}
    TL.compensate_timelag_optimized(cfg, md, d, res)
    assert res.raw["TIMELAG_METHOD_CO2_MIXING_RATIO@B"] == "optimized_default"
    assert res.raw["TIMELAG_APPLIED_CO2_MIXING_RATIO@B"] == pytest.approx(2.0)
    assert res.raw["TIMELAG_NOMINAL_CO2_MIXING_RATIO@B"] == pytest.approx(5.0)


def test_optimized_picks_the_rh_class_of_the_run(tmp_path):
    path = _assessment_file(tmp_path, h2o_by_rh={lo: 0.5 + lo / 100 * 3 for lo in range(0, 100, 10)})
    d, md, res = _slot(h2o_lag=30), _md(), _res()
    cfg = {"raw.compensate_timelag.optimized.assessment_path": str(path)}
    rh = TL._slot_rh(cfg, md, d, res)
    assert rh is not None and 0 <= rh <= 100
    TL.compensate_timelag_optimized(cfg, md, d, res)
    lo = int(min(rh // 10, 9) * 10)
    assert res.raw["TIMELAG_CLASS_H2O_MIXING_RATIO@B"] == f"rh{lo}-{lo + 10}"


def test_slot_rh_prefers_biomet_when_used_for_thermodynamics():
    d, md, res = _slot(), _md(), _res()
    d.attrs["_biomet_slot"] = {"RH": 77.0}
    assert TL._slot_rh({}, md, d, res) == pytest.approx(77.0)
    assert TL._slot_rh({"biomet.use_for_td.RH": "false"}, md, d, res) != pytest.approx(77.0)


def test_optimized_unresolved_gas_uses_plain_covmax(tmp_path):
    path = _assessment_file(tmp_path, resolved=False)
    d, md, res = _slot(co2_lag=20), _md(), _res()
    cfg = {"raw.compensate_timelag.optimized.assessment_path": str(path)}
    TL.compensate_timelag_optimized(cfg, md, d, res)
    assert res.raw["TIMELAG_METHOD_CO2_MIXING_RATIO@B"] == "covmax"
    assert "TIMELAG_CLASS_CO2_MIXING_RATIO@B" not in res.raw


def test_optimized_without_assessment_says_how_to_get_one():
    d, md, res = _slot(), _md(), _res()
    with pytest.raises(FileNotFoundError, match="assess timelag"):
        TL.compensate_timelag_optimized(
            {"raw.compensate_timelag.optimized.assessment_path": "/nowhere/x.json"},
            md, d, res)


def test_optimized_reads_the_stations_assessment_at_the_projects_period(tmp_path):
    """The statistics belong to the station (fluxit-124): without an explicit
    path the step reads ``<store>/ec/assessment/<seconds>/default/`` at the
    project's averaging period, whatever the project's id; never a
    store-level file or another period's."""
    from fluxit.steps.flux.timelag_io import timelag_assessment_path
    from fluxit.store import Store
    store = Store(tmp_path / "site.fluxit")
    assert timelag_assessment_path({"_store_root": str(store.root), "project.id": "DK-Sor 60",
                                    "time.slot_minutes": 60}) \
        == store.timelag_path_for(3600) \
        == store.assessment_dir / "3600" / "default" / "timelag_assessment.json"
    assert timelag_assessment_path({"io.store_dir": str(store.root)}) \
        == store.timelag_path_for(1800, "default")
    assert timelag_assessment_path({"io.store_dir": str(store.root), "_assess_name": "dry"}) \
        == store.timelag_path_for(1800, "dry")


def test_open_path_h2o_is_not_classed_by_rh():
    res = TA.timelag_assessment(_summary(), TA.TimelagConfig(),
                                open_path_instruments={"B"})
    h2o = res.columns["H2O_MIXING_RATIO@B"]
    assert not h2o.sorbing and h2o.classes == []
    assert h2o.stats_for_rh(85.0) is h2o.overall


def test_open_path_handles_from_base_metadata():
    base = {"instruments": {"instrument.A": {"type": "anemometer"},
                            "instrument.B": {"type": "gas_analyzer", "path_type": "open"},
                            "instrument.C": {"type": "gas_analyzer", "path_type": "closed"}}}
    assert TIO.open_path_instruments(base) == frozenset({"B"})


# ────────────────────────── the process output says where each lag came from ──────────────────────────

def test_output_labels_carry_the_lag_origin():
    from fluxit.run import _map_output_labels
    out = _map_output_labels({
        "TIMELAG_APPLIED_CH4_MIXING_RATIO@B": 1.0,
        "TIMELAG_METHOD_CH4_MIXING_RATIO@B": "inherited",
        "TIMELAG_DONOR_CH4_MIXING_RATIO@B": "CO2_MIXING_RATIO@B",
        "TIMELAG_METHOD_CO2_MIXING_RATIO@B": "optimized_default",
        "TIMELAG_CLASS_H2O_MIXING_RATIO@B": "rh80-90",
        "TIMELAG_METHOD_H2O_MIXING_RATIO@B": "default",
    })
    assert out["CH4_TLAG_USED"] == 1.0
    assert out["CH4_TLAG_METHOD"] == "inherited" and out["CH4_TLAG_DEF"] == 0
    assert out["CH4_TLAG_DONOR"] == "CO2"
    assert out["CO2_TLAG_DEF"] == 1 and out["CO2_TLAG_METHOD"] == "optimized_default"
    assert out["H2O_TLAG_CLASS"] == "rh80-90" and out["H2O_TLAG_DEF"] == 1


def test_optimized_window_is_floored_at_zero_on_a_closed_path(tmp_path):
    """Without a declared nominal; a declared one, here +1 s, lifts the
    floor (fluxit-244)."""
    path = _assessment_file(tmp_path, co2_median=0.15)      # window [-0.25, 0.55] s
    cfg = {"raw.compensate_timelag.optimized.assessment_path": str(path)}
    md = _md()
    del md["instrument.B"]["physical_delay"]
    d, res = _slot(co2_lag=3), _res()
    TL.compensate_timelag_optimized(cfg, md, d, res)
    assert res.raw["TIMELAG_MIN_CO2_MIXING_RATIO@B"] == 0.0
    assert res.raw["TIMELAG_APPLIED_CO2_MIXING_RATIO@B"] == pytest.approx(3 / FS)
    d, res = _slot(co2_lag=3), _res()
    TL.compensate_timelag_optimized(cfg, _md(), d, res)
    assert res.raw["TIMELAG_MIN_CO2_MIXING_RATIO@B"] == pytest.approx(-0.25)
    assert res.raw["TIMELAG_APPLIED_CO2_MIXING_RATIO@B"] == pytest.approx(3 / FS)


# ────────────── TIMELAG_DECISION: found, or why and from where the fallback ──────────────

CO2, H2O, CH4 = "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B", "CH4_MIXING_RATIO@B"


def _decision(res, col):
    return res.raw[f"TIMELAG_DECISION_{col}"]


def test_decision_found_when_the_peak_is_inside_the_window():
    d, md, res = _slot(), _md(), _res()
    TL.compensate_timelag_covmax({}, md, d, res)
    assert _decision(res, CO2) == "found" and _decision(res, H2O) == "found"
    assert res.raw[f"TIMELAG_ACTUAL_{CO2}"] == res.raw[f"TIMELAG_APPLIED_{CO2}"]


def test_decision_edge_nominal_when_the_peak_sits_on_the_window_edge():
    # CO2 window [0, 3.3] s around a 1 s nominal; the true lag is 5 s
    d, md, res = _slot(co2_lag=100), _md(), _res()
    TL.compensate_timelag_covmax({}, md, d, res)
    assert _decision(res, CO2) == "edge_nominal"
    # ACTUAL is the edge, the lag applied is the nominal -- both unchanged
    assert res.raw[f"TIMELAG_ACTUAL_{CO2}"] == pytest.approx(3.3)
    assert res.raw[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(1.0)
    assert res.raw[f"TIMELAG_METHOD_{CO2}"] == "default"


def test_decision_nocov_nominal_when_there_is_no_covariance():
    d, md, res = _slot(), _md(), _res()
    d[CO2] = np.nan
    TL.compensate_timelag_covmax({}, md, d, res)
    assert _decision(res, CO2) == "nocov_nominal"
    assert res.raw[f"TIMELAG_ACTUAL_{CO2}"] == pytest.approx(1.0)    # the fallback


def test_decision_assessed_under_optimized(tmp_path):
    path = _assessment_file(tmp_path, co2_median=1.0)
    d, md, res = _slot(co2_lag=20), _md(), _res()
    cfg = {"raw.compensate_timelag.optimized.assessment_path": str(path)}
    TL.compensate_timelag_optimized(cfg, md, d, res)
    assert _decision(res, CO2) == "found"
    # window [1.6, 2.4] s, true lag 1.0 s: the edge, then the assessed 2.0 s
    d, res = _slot(co2_lag=20), _res()
    TL.compensate_timelag_optimized(
        {"raw.compensate_timelag.optimized.assessment_path":
         str(_assessment_file(tmp_path, co2_median=2.0))}, md, d, res)
    assert _decision(res, CO2) == "edge_assessed"
    assert res.raw[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(2.0)
    d, res = _slot(), _res()
    d[CO2] = np.nan
    TL.compensate_timelag_optimized(cfg, md, d, res)
    assert _decision(res, CO2) == "nocov_assessed"


def test_decision_optimized_unresolved_gas_falls_back_to_the_nominal(tmp_path):
    path = _assessment_file(tmp_path, resolved=False)
    d, md, res = _slot(co2_lag=100), _md(), _res()
    TL.compensate_timelag_optimized(
        {"raw.compensate_timelag.optimized.assessment_path": str(path)}, md, d, res)
    assert _decision(res, CO2) == "edge_nominal"


def test_decision_donor_when_inherited_without_refinement():
    d, md, res = _slot(), _md(), _res()
    TL.compensate_timelag_covmax({"raw.compensate_timelag.inherit_from": "CO2"}, md, d, res)
    assert _decision(res, CH4) == "donor"
    assert _decision(res, CO2) == "found"


def test_decision_with_refinement_found_edge_or_nocov():
    cfg = {"raw.compensate_timelag.inherit_from": "CO2",
           "raw.compensate_timelag.inherit_refine_s": 0.5}
    md = _md()
    # a real CH4 signal 2 samples after CO2's lag: refinement finds it
    d, res = _slot(ch4_signal=1e-8, seed=3), _res()
    d[CH4] = np.roll(d[CH4].to_numpy(), 2)
    TL.compensate_timelag_covmax(cfg, md, d, res)
    assert _decision(res, CH4) == "found"
    # 20 samples after it, beyond the +/- 10-sample refinement: the edge
    d, res = _slot(ch4_signal=1e-8, seed=3), _res()
    d[CH4] = np.roll(d[CH4].to_numpy(), 20)
    TL.compensate_timelag_covmax(cfg, md, d, res)
    assert _decision(res, CH4) == "edge_donor"
    assert res.raw[f"TIMELAG_APPLIED_{CH4}"] == pytest.approx(20 / FS)   # the donor's
    d, res = _slot(), _res()
    d[CH4] = np.nan
    TL.compensate_timelag_covmax(cfg, md, d, res)
    assert _decision(res, CH4) == "nocov_donor"


def test_decision_nominal_under_constant():
    d, md, res = _slot(), _md(), _res()
    TL.compensate_timelag_constant({}, md, d, res)
    assert _decision(res, CO2) == "nominal"


def test_vitale_decision_found_or_edge():
    from fluxit.steps.raw.compensate_timelag_vitale import compensate_timelag_vitale
    n = 6000
    d, md, res = _slot(co2_lag=20).iloc[:n].copy(), _md(), _res()
    d.attrs.update(_slot().attrs)
    compensate_timelag_vitale({"raw.compensate_timelag.vitale.max_lag": 2.0}, md, d, res)
    assert res.raw[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(20 / FS)
    assert _decision(res, CO2) == "found"
    # the lag on the +/- 0.5 s bound: applied as it is, and said to be the edge
    d, res = _slot(co2_lag=10).iloc[:n].copy(), _res()
    d.attrs.update(_slot().attrs)
    compensate_timelag_vitale({"raw.compensate_timelag.vitale.max_lag": 0.5}, md, d, res)
    assert res.raw[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(10 / FS)
    assert _decision(res, CO2) == "edge"


def test_vitale_decision_labels():
    from fluxit.steps.raw.compensate_timelag_vitale import _vitale_decision
    assert _vitale_decision({"combination": "", "lag_samples": 0}, 200) == "nocov_zero"
    assert _vitale_decision({"combination": "scalar_ar_w", "lag_samples": -200}, 200) == "edge"
    assert _vitale_decision({"combination": "scalar_ar_w", "lag_samples": 199}, 200) == "found"


def test_output_carries_the_decision_as_text():
    from fluxit.run import _map_output_labels
    from fluxit.writer import is_text_column
    out = _map_output_labels({f"TIMELAG_DECISION_{CO2}": "edge_nominal",
                              f"TIMELAG_DECISION_{CH4}": "donor"})
    assert out["CO2_TLAG_DECISION"] == "edge_nominal"
    assert out["CH4_TLAG_DECISION"] == "donor"
    assert is_text_column("CO2_TLAG_DECISION")


def test_the_summary_row_does_not_carry_the_decision():
    # the reduction summary and its recipe stay as they are: no re-reduction
    d = _slot()
    row = compute_slot_summary(
        d, list(d.columns), timestamp="2024-06-01 10:00:00", filename="f", file_id="x",
        vid_map={"W": "W@A", "T_SONIC": "T_SONIC@A"},
        qc_raw={f"TIMELAG_ACTUAL_{CO2}": 1.0, f"TIMELAG_DECISION_{CO2}": "found"})
    assert row[f"timelag_actual_{CO2}"] == 1.0
    assert not any(k.startswith("timelag_decision") for k in row)

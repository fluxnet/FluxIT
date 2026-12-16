"""The in-process assessment API (``fluxit.assess_api``, fluxit-111/112).

A UI loads a store once and refits the spectral and planar-fit
assessments per knob change. What the API fits must be what ``fluxit
assess`` fits on the same settings: ``save`` of the API's fit writes the
CLI's file. The arrays the page draws must have the shape a UI's seam builds its
dataclasses from, and the per-slot reasons must add up to the fit's own counts. The
saved assessments are the station's, by period and name (fluxit-124):
``list``, ``load_saved``, ``rename`` and ``delete`` manage them.

Runs on the synthetic pitched-sonic site of ``test_planar_fit_e2e.py``.
"""
from __future__ import annotations

import json
import math
import re
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_planar_fit_e2e import (  # tests/ is on sys.path, the repo root is not
    _DIRECTIONS,
    _MD,
    _slot_csv,
)

from fluxit import assess_api
from fluxit import run as fluxit_run
from fluxit.config import load_project_settings
from fluxit.onboard_products import _log_bin_fixed
from fluxit.steps.flux.spectral_assessment_io import read_ensemble_spectra
from fluxit.store import Store, read_assessment_record

#: The fields of the host's ``ClassFit`` (``ClassFit(**c)``): no more, no fewer.
CLASS_FIELDS = {"label", "n", "f", "gas", "reference", "ratio", "model", "fc", "fn",
                "noise_b", "fmax", "status", "rh"}
#: What a UI reads beside them (``bands_of``, fluxit-134).
CLASS_BANDS = {"gas_bands", "reference_bands", "ratio_bands"}
#: The name the fixture's ``assess`` commands keep their fits under.
CLI_NAME = "cli"


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("assess_api")
    raw, out = tmp / "raw", tmp / "out"
    raw.mkdir(); out.mkdir()
    md = tmp / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp / "store"
    ini = tmp / "project.ini"
    # Six slots of noise: the selection's diagnostic mode takes every finite
    # one, and a class of three is enough to fit. Noise's w'H2O' cospectra
    # keep no sign, so the site fits power spectra (the default is the
    # cospectra since fluxit-189).
    ini.write_text(
        "[project]\nid = API\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[raw]\ncorrect_anemometer_tilt = planar_fit\n\n"
        "[raw.correct_anemometer_tilt.planar_fit]\nmin_slots = 3\nmin_wind_speed = 2.0\n\n"
        "[flux_computation]\ncorrect_spectral_attenuations = in_situ\n\n"
        "[flux_computation.correct_spectral_attenuations.in_situ]\n"
        "skip_qc = true\nmin_samples_per_class = 3\ntf_source = psa\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030",
                               "20250101_0100", "20250101_0130",
                               "20250101_0200", "20250101_0230")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, speed=1.5 + 0.5 * i,
                  direction_deg=_DIRECTIONS[i])

    def cli(*argv):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
            fluxit_run.main()

    cli("onboard", "ec")
    cli("reduce")
    # `assess` keeps what it fits under a name of its own (fluxit-170).
    cli("assess", "spectral-attenuations", "--name", CLI_NAME)
    cli("assess", "planar-fit", "--name", CLI_NAME)
    cli("assess", "timelag", "--name", CLI_NAME)
    return {"store": store_dir, "ini": ini, "settings": load_project_settings(str(ini))}


@pytest.fixture
def loaded(site):
    return assess_api.load(site["store"], 1800)


def test_spectral_saved_by_the_api_is_the_clis_assessment(site, loaded):
    fit = assess_api.spectral(loaded, site["settings"])
    path = assess_api.save(loaded, "API copy", assess_api.SPECTRAL, fit)
    store = Store.open(site["store"])
    # `assess --name cli` writes the station's `cli` at the project's period.
    cli_path = store.spectral_assessment_path(1800, CLI_NAME)
    assert path == store.spectral_assessment_path(1800, "API copy") != cli_path
    assert path.parent.relative_to(store.root).as_posix() == "ec/assessment/1800/API_copy"
    assert json.loads(path.read_text(encoding="utf-8")) == \
        json.loads(cli_path.read_text(encoding="utf-8"))
    pd.testing.assert_frame_equal(read_ensemble_spectra(path.parent),
                                  read_ensemble_spectra(cli_path.parent))
    assert fit.assessment.tf_params, "the synthetic classes should fit"


def test_planar_fit_saved_by_the_api_is_the_clis_assessment(site, loaded):
    fit = assess_api.planar_fit(loaded, site["settings"])
    store = Store.open(site["store"])
    path = store.planar_fit_path_for(1800, CLI_NAME)
    copy = assess_api.save(loaded, "API copy", assess_api.PLANAR_FIT, fit)
    assert copy == store.planar_fit_path_for(1800, "API copy") != path
    assert copy.read_bytes() == path.read_bytes()
    # The station's default is onboarding's: the user's save is refused it.
    with pytest.raises(ValueError, match="kept for what onboarding"):
        assess_api.save(loaded, "default", assess_api.PLANAR_FIT, fit)
    doc = json.loads(path.read_text(encoding="utf-8"))
    # The file records the reduction it was fitted on (fluxit-118), so `run`
    # refits it when the store's reduction for the project's period changes.
    assert doc.pop("reduction") == loaded.reduction
    assert fit.assessment == doc


def test_timelag_saved_by_the_api_is_the_clis_assessment(site, loaded):
    fit = assess_api.timelag(loaded, site["settings"])
    store = Store.open(site["store"])
    cli_path = store.timelag_path_for(1800, CLI_NAME)
    copy = assess_api.save(loaded, "API copy", assess_api.TIMELAG, fit)
    assert copy == store.timelag_path_for(1800, "API copy") != cli_path
    assert copy.read_bytes() == cli_path.read_bytes()
    doc = json.loads(cli_path.read_text(encoding="utf-8"))
    # The file records the reduction it was made from, so `run` remakes it
    # when the store's reduction for the project's period changes.
    assert doc.pop("reduction") == loaded.reduction
    # (NaN statistics of the unresolved classes: compared as JSON text.)
    assert json.dumps(fit.assessment, sort_keys=True) == json.dumps(doc, sort_keys=True)
    # A saved assessment is never written over, and `default` and `run-...`
    # are not the user's to save under.
    with pytest.raises(ValueError, match="never written over"):
        assess_api.save(loaded, CLI_NAME, assess_api.TIMELAG, fit)
    assert copy.read_bytes() == cli_path.read_bytes()
    for kept in ("default", "run-20250101T000000Z"):
        with pytest.raises(ValueError, match="kept for what onboarding"):
            assess_api.save(loaded, kept, assess_api.TIMELAG, fit)


def test_timelag_result_draws_the_slots_the_statistics_took(site, loaded):
    fit = assess_api.timelag(loaded, site["settings"])
    assert fit.columns == ["CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"]
    for col in fit.columns:
        slots = fit.slots[col]
        n = len(loaded.summary)
        assert {k: len(v) for k, v in slots.items()} == \
            {"t": n, "lag": n, "rh": n, "method": n, "used": n}
        assert slots["used"].dtype == bool
        assert int(slots["used"].sum()) == fit.result.columns[col].overall.n
    # A window that ends before the record leaves nothing to take.
    early = assess_api.timelag(loaded, {**site["settings"],
                                        "raw.compensate_timelag.optimized.end": "2024-12-31"})
    assert not any(early.slots[c]["used"].any() for c in early.columns)
    assert early.result.n_slots == 0


def test_spectral_result_has_the_shapes_the_app_builds_from(site, loaded):
    fit = assess_api.spectral(loaded, site["settings"])
    n = len(loaded.rows)
    assert fit.total == n and fit.gases
    assert sum(c for _r, c in fit.funnel) + fit.kept == n
    for gas, g in fit.per_gas.items():
        assert set(g) >= {"fit_range", "noise_from", "classes", "fc_rh", "cospectra",
                          "ogives", "factors"}
        assert g["classes"], gas
        for c in g["classes"]:
            assert set(c) == CLASS_FIELDS | CLASS_BANDS
            for key in ("gas", "reference", "ratio", "model"):
                assert np.shape(c[key]) == np.shape(c["f"]), (gas, key)
            for key in CLASS_BANDS:
                _assert_bands_shape(c[key], c["f"], c["n"] > 0)
        assert set(g["cospectra"]) >= {"f", "w_ts", "w_gas", "model", "w_ts_bands",
                                       "w_gas_bands"}
        assert set(g["ogives"]) == {"f", "w_ts", "w_gas", "left_out", "w_ts_bands",
                                    "w_gas_bands"}
        for d in (g["cospectra"], g["ogives"], g["ogives"]["left_out"]):
            assert all(np.shape(d[k]) == np.shape(g["ogives"]["f"]) for k in ("w_ts", "w_gas"))
        for d in (g["cospectra"], g["ogives"]):
            for key in ("w_ts_bands", "w_gas_bands"):
                _assert_bands_shape(d[key], d["f"], g["kept"] > 0)
        assert len(g["factors"]["t"]) == len(g["factors"]["factor"]) == g["kept"]
        assert {k: len(v) for k, v in g["slots"].items()} == {"t": n, "reason": n, "class": n}
        assert sum(c for _r, c in g["funnel"]) + g["kept"] == n
        if g["sorbing"] and g["fc_rh"] is not None:
            assert len(g["fc_rh"]["model_rh"]) == len(g["fc_rh"]["model_fc"])


def _assert_bands_shape(bands, f, any_half_hours: bool) -> None:
    """A band list: one (lower, upper) per ``BAND_PERCENTILES`` on f, the
    outer around the inner, or [] for a curve that took no half-hour."""
    if not any_half_hours:
        assert bands == []
        return
    assert len(bands) == len(assess_api.BAND_PERCENTILES) == 2
    for lo, hi in bands:
        assert np.shape(lo) == np.shape(hi) == np.shape(f)
    (lo_out, hi_out), (lo_in, hi_in) = bands
    fin = np.isfinite(lo_out)
    assert np.array_equal(fin, np.isfinite(hi_in))
    assert np.all(lo_out[fin] <= lo_in[fin]) and np.all(lo_in[fin] <= hi_in[fin])
    assert np.all(hi_in[fin] <= hi_out[fin])


@pytest.fixture(params=["default", "fine RH bins"])
def class_fit(request, site, loaded, monkeypatch):
    """The fit on the site's own classes (one per gas: its RH spans 55.2-55.5 %)
    and on RH classes 0.2 % wide, which split H2O's six half-hours 1/2/3; the
    endpoint guard then pools the top class (3 < 4) into the one below, so
    its half-hours belong to that class's ensemble: two classes, 1 and 5."""
    if request.param == "default":
        return assess_api.spectral(loaded, site["settings"]), [6]
    return assess_api.spectral(loaded, _fine_rh_bins(site, monkeypatch)), [1, 5]


def _fine_rh_bins(site, monkeypatch) -> dict:
    """RH classes 0.2 % wide (the config has no INI key for them) and an
    endpoint guard of 4; returns the settings that go with them."""
    build = fluxit_run._build_sa_config

    def fine(cfg):
        sa = build(cfg)
        sa.rh_bins = [55.1, 55.3, 55.5]
        sa.fc_rh_n_min_top = 4
        return sa

    monkeypatch.setattr(fluxit_run, "_build_sa_config", fine)
    return {**site["settings"], assess_api.F12 + "min_samples_per_class": "1"}


def test_each_class_has_the_cospectra_and_ogives_of_its_own_half_hours(class_fit):
    """fluxit-131: per class, the ensemble cospectra and ogives of the
    half-hours its fit took, in the shape of the all-kept ones; the
    classes' half-hours partition the kept ones."""
    fit, h2o_sizes = class_fit
    assert [len(d["t"]) for d in fit.per_gas["h2o"]["class_details"] if len(d["t"])] \
        == h2o_sizes
    for gas, g in fit.per_gas.items():
        per_class = fit.assessment.selection_report["gases"][gas]["per_class"]
        assert len(g["class_details"]) == len(g["classes"]), gas
        ts = []
        for c, d in zip(g["classes"], g["class_details"]):
            assert set(d) >= {"t", "cospectra", "ogives"}, gas
            assert len(d["t"]) == per_class.get(d["class"], {}).get("n_slots", 0), (gas, c)
            ts.extend(d["t"].tolist())
            assert set(d["cospectra"]) <= set(g["cospectra"]), gas
            assert set(d["ogives"]) == set(g["ogives"]), gas
            if len(d["t"]):
                assert set(d["cospectra"]) == set(g["cospectra"]), gas
                np.testing.assert_array_equal(d["cospectra"]["f"], g["cospectra"]["f"])
            for x in (d["cospectra"], d["ogives"]):
                assert all(np.shape(x[k]) == np.shape(x["f"]) for k in ("w_ts", "w_gas"))
        # A partition: every kept half-hour in exactly one class.
        assert len(ts) == len(set(ts)) == g["kept"], gas
        assert sorted(ts) == sorted(g["factors"]["t"].tolist()), gas
        kept_by_slot = {t: lab for t, lab in zip(g["slots"]["t"].tolist(), g["slots"]["class"])
                        if lab}
        for c, d in zip(g["classes"], g["class_details"]):
            assert all(kept_by_slot[t] == c["label"] for t in d["t"].tolist()), gas
        # One class holding every kept half-hour has the all-kept curves.
        whole = [d for d in g["class_details"] if len(d["t"]) == g["kept"]]
        for d in whole:
            np.testing.assert_equal(d["cospectra"], g["cospectra"])
            np.testing.assert_equal(d["ogives"], g["ogives"])


@pytest.mark.parametrize("fine", [False, True], ids=["default", "fine RH bins"])
def test_the_per_class_cospectra_change_nothing_else(site, loaded, monkeypatch, fine):
    """The fit, its ensembles, the factors and every other curve are the same
    with and without the per-class cospectra (fluxit-131)."""
    settings = _fine_rh_bins(site, monkeypatch) if fine else site["settings"]
    with_them = assess_api.spectral(loaded, settings)
    monkeypatch.setattr(assess_api, "_class_cospectra", lambda *a, **k: None)
    without = assess_api.spectral(loaded, settings)
    assert with_them.assessment.tf_params.keys() == without.assessment.tf_params.keys()
    for k, tp in with_them.assessment.tf_params.items():
        np.testing.assert_equal(vars(tp), vars(without.assessment.tf_params[k]))
    np.testing.assert_equal(with_them.ensemble_rows, without.ensemble_rows)
    assert (with_them.funnel, with_them.kept) == (without.funnel, without.kept)
    new = {"t", "cospectra", "ogives"}
    for gas, g in with_them.per_gas.items():
        h = without.per_gas[gas]
        assert g.keys() == h.keys()
        for key in g:
            if key != "class_details":
                np.testing.assert_equal(g[key], h[key], err_msg=f"{gas} {key}")
        np.testing.assert_equal(
            [{k: v for k, v in d.items() if k not in new} for d in g["class_details"]],
            h["class_details"], err_msg=gas)


def _within(lo, curve, hi, what) -> None:
    """``lo <= curve <= hi`` wherever the curve is drawn (a float's slack),
    and the band drawn exactly there."""
    curve = np.asarray(curve, float)
    shown = np.isfinite(curve)
    assert shown.any(), what
    assert np.array_equal(np.isfinite(lo), shown) and np.array_equal(np.isfinite(hi), shown), what
    tol = 1e-12 * np.nanmax(np.abs(curve))
    assert np.all(lo[shown] <= curve[shown] + tol), what
    assert np.all(curve[shown] <= hi[shown] + tol), what


def _all_curves(fit):
    """Every (name, curve, bands) the spectral view gives, overall and per class."""
    for gas, g in fit.per_gas.items():
        for c, d in zip(g["classes"], g["class_details"]):
            if c["n"]:
                for key in ("gas", "reference", "ratio"):
                    yield f"{gas} {c['label']} {key}", c[key], c[f"{key}_bands"]
                for name in ("cospectra", "ogives"):
                    for key in ("w_ts", "w_gas"):
                        yield (f"{gas} {c['label']} {name} {key}", d[name][key],
                               d[name][f"{key}_bands"])
        for name in ("cospectra", "ogives"):
            for key in ("w_ts", "w_gas"):
                yield f"{gas} {name} {key}", g[name][key], g[name][f"{key}_bands"]


def test_the_bands_bracket_the_class_curves_where_they_are_medians(site, loaded):
    """fluxit-134: with median ensembles, each class's gas and reference
    spectra lie inside their 25-75 band, which lies inside the 10-90."""
    fit = assess_api.spectral(loaded, {**site["settings"],
                                       assess_api.F12 + "ensemble_method": "median"})
    n = 0
    for gas, g in fit.per_gas.items():
        for c in g["classes"]:
            if not c["n"]:
                continue
            for key in ("gas", "reference"):
                (lo_out, hi_out), (lo_in, hi_in) = c[f"{key}_bands"]
                _within(lo_in, c[key], hi_in, f"{gas} {c['label']} {key} 25-75")
                _within(lo_out, lo_in, hi_out, f"{gas} {c['label']} {key} 10-90 lower")
                _within(lo_out, hi_in, hi_out, f"{gas} {c['label']} {key} 10-90 upper")
                n += 1
    assert n >= 4


def test_the_full_range_holds_every_curve_of_its_half_hours(site, loaded, monkeypatch):
    """fluxit-134: the bands come from the same half-hours as the curve. With
    the 0-100 band (min to max), each mean curve lies inside it: an ensemble
    mean, the class's ratio (the ensemble gas over the ensemble reference, a
    reference-weighted mean of the half-hours' ratios), the cospectra and their
    ogives (an integral of the mean is the mean of the integrals)."""
    monkeypatch.setattr(assess_api, "BAND_PERCENTILES", ((0.0, 100.0), (25.0, 75.0)))
    fit = assess_api.spectral(loaded, site["settings"])
    names = []
    for name, curve, bands in _all_curves(fit):
        lo, hi = bands[0]
        _within(lo, curve, hi, name)
        names.append(name)
    assert any("ratio" in x for x in names) and any("ogives" in x for x in names)


@pytest.mark.parametrize("fine", [False, True], ids=["default", "fine RH bins"])
def test_the_bands_change_nothing_else(site, loaded, monkeypatch, fine):
    """fluxit-134: the fit, its ensembles, the factors and every curve are the
    same with and without the bands; only the ``*_bands`` keys differ."""
    settings = _fine_rh_bins(site, monkeypatch) if fine else site["settings"]
    with_them = assess_api.spectral(loaded, settings)
    monkeypatch.setattr(assess_api, "_bands", lambda *a, **k: [])
    without = assess_api.spectral(loaded, settings)
    assert with_them.assessment.tf_params.keys() == without.assessment.tf_params.keys()
    for k, tp in with_them.assessment.tf_params.items():
        np.testing.assert_equal(vars(tp), vars(without.assessment.tf_params[k]))
    np.testing.assert_equal(with_them.ensemble_rows, without.ensemble_rows)
    assert (with_them.funnel, with_them.kept) == (without.funnel, without.kept)
    assert any(b for _n, _c, b in _all_curves(with_them))

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if not k.endswith("_bands")}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    for gas, g in with_them.per_gas.items():
        np.testing.assert_equal(strip(g), strip(without.per_gas[gas]), err_msg=gas)


def _store_bins(fs=10.0, slot_s=1800.0, n_bins=100):
    """The store's log bins (``onboard_products.compute_slot_spectra``): edges
    from 1/slot to Nyquist, centres the mean full-resolution FFT frequency in
    each, NaN where none; and the Welch frequencies of N/8-sample segments."""
    n = int(fs * slot_s)
    edges = np.array([(1 / slot_s) * math.exp(i * math.log(fs / 2 * slot_s) / n_bins)
                      for i in range(n_bins + 1)])
    raw = np.arange(1, n // 2 + 1) * fs / n
    idx = np.searchsorted(edges, raw, side="left") - 1
    ok = (idx >= 0) & (idx < n_bins)
    count = np.bincount(idx[ok], minlength=n_bins)[:n_bins]
    total = np.bincount(idx[ok], weights=raw[ok], minlength=n_bins)[:n_bins]
    centres = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    nperseg = n // 8
    return edges, centres, np.arange(1, nperseg // 2 + 1) * fs / nperseg


@pytest.mark.parametrize("f0", [0.003, 0.01, 0.05, 0.3])
def test_an_ogive_integrates_the_bins_that_hold_data_and_names_the_rest(f0):
    """fluxit-132: a Lorentzian cospectrum Co = 1/(1+(f/f0)^2), sampled at the
    Welch frequencies and binned as the store bins it, leaves the bins below
    the lowest Welch frequency empty and most bins up to about 0.04 Hz too.
    The ogive is its tail integral f0·(atan(fN/f0) - atan(f/f0)) at every
    bin from the lowest that holds data (counting the empty ones as zero
    reached 29 % of it at f0 = 3 mHz, 75 % at 50 mHz), NaN below it, and
    ``left_out`` names exactly the empty bins."""
    edges, f, fw = _store_bins()
    fco = _log_bin_fixed(fw, fw / (1 + (fw / f0) ** 2), edges, f)
    empty = ~np.isfinite(fco)
    lowest = int(np.argmax(~empty))
    assert f[lowest] == pytest.approx(fw[0], rel=0.05)
    assert empty[:lowest].all() and empty[lowest:].sum() > 10, "empty bins inside the range too"

    ogive = assess_api._tail_ogive(f, fco)
    exact = f0 * (np.arctan(5.0 / f0) - np.arctan(f / f0))
    assert np.isnan(ogive[:lowest]).all()
    # A bin no full-resolution frequency falls in has no centre, and no ogive.
    np.testing.assert_array_equal(np.isfinite(ogive[lowest:]), np.isfinite(f[lowest:]))
    np.testing.assert_allclose(ogive[lowest:], exact[lowest:], rtol=0, atol=0.01 * f0 * np.pi / 2)
    assert ogive[-1] == 0.0

    loaded = SimpleNamespace(rows=[{"freq_bins": f.tolist(), "Co_w_Ts": fco.tolist(),
                                    "Co_w_x": fco.tolist(), "fft_cov_w_Ts": 1.0,
                                    "fft_cov_w_x": 1.0}])
    _co, og = assess_api._cospectra(loaded, "x", {"Co_w_Ts": "Co_w_Ts", "Co_w_x": "Co_w_x"},
                                    [0], None)
    for name in ("w_ts", "w_gas"):
        np.testing.assert_array_equal(og["left_out"][name], empty)
        np.testing.assert_allclose(og[name], ogive, equal_nan=True)


def test_each_slots_reason_adds_up_to_the_selection_report(site, loaded):
    settings = {**site["settings"], assess_api.F12 + "skip_qc": "false",
                assess_api.F12 + "min_ustar": "0.0", assess_api.F12 + "min_cov_w_Ts": "0.0",
                assess_api.F12 + "min_cov_w_gas": "0.0", assess_api.F12 + "max_hf5_pct": "100",
                assess_api.F12 + "min_cov_w_gas.h2o": "0.0",
                assess_api.F12 + "min_cov_w_gas.co2": "0.0"}
    fit = assess_api.spectral(loaded, settings)
    for gas, g in fit.per_gas.items():
        report = fit.assessment.selection_report["gases"][gas]
        reasons = pd.Series(g["slots"]["reason"])
        counted = reasons[reasons != ""].value_counts().to_dict()
        too_small = counted.pop("class_too_small", 0)
        assert counted == {k: v for k, v in report["reasons"].items() if v}, gas
        assert g["kept"] + too_small == report["n_accepted"], gas
        in_classes = sum(v["n_slots"] for v in report["per_class"].values())
        assert g["kept"] == in_classes, gas


def test_the_planar_fits_reasons_add_up_to_its_selection(site, loaded):
    pf = "raw.correct_anemometer_tilt.planar_fit."
    fit = assess_api.planar_fit(loaded, {**site["settings"], pf + "max_abs_w": "0.05"})
    sel = fit.assessment["selection"]
    reasons = pd.Series(fit.slots["reason"]).value_counts().to_dict()
    for code in assess_api.PLANAR_REASONS:
        assert reasons.get(code, 0) == sel[code], code
    assert sum(reasons.get(c, 0) for c in ("", "trimmed", "unresolved_sector")) == sel["used"]
    assert sel["low_wind"] > 0, "min_wind_speed = 2 must leave the 1.5 m/s slot out"
    n = len(loaded.winds[0])
    assert all(len(v) == n for v in fit.slots.values())
    assert len(fit.per_sector) == len(fit.edges) == len(fit.curves) == \
        len(fit.assessment["periods"])
    for period, counts in zip(fit.assessment["periods"], fit.per_sector):
        assert len(counts) == len(period["sectors"])
        fitted = sum(s["fit"]["n"] for s in period["sectors"] if s["fit"])
        assert sum(c[1] for c in counts) == fitted
    used = fit.slots["reason"] == ""
    assert np.isfinite(fit.slots["w_after"][used]).all()


def test_a_period_leaves_the_slots_outside_it_out(site, loaded):
    fit = assess_api.spectral(loaded, {**site["settings"], assess_api.PERIOD_START: "2025-01-01",
                                       assess_api.PERIOD_END: "2025-01-01"})
    assert ("outside the period", 0) not in fit.funnel
    with pytest.raises(ValueError, match="inside the period"):
        assess_api.spectral(loaded, {**site["settings"], assess_api.PERIOD_START: "2025-02-01"})


def test_a_gas_without_a_fit_says_why_and_what_a_run_does_instead(site, loaded):
    """fluxit-231: the page said "No fit for CO2: too few half-hours"
    whatever the reason, and nothing of what a run would apply. Each gas
    now carries why its fit holds no transfer function, in one line, and
    what a run with these settings does with its flux: the run's own codes
    (fluxes._applied_scf, _mark_uncorrected)."""
    from fluxit.aggregates import SCF_PATH_UNCORRECTED
    from fluxit.steps.flux.fluxes import UNCORRECTED_REASONS

    fitted = assess_api.spectral(loaded, site["settings"])
    for view in fitted.per_gas.values():
        assert view["classes"]
        assert view["no_fit"] is None and view["instead"] is None

    small = assess_api.spectral(loaded, {**site["settings"],
                                         assess_api.F12 + "min_samples_per_class": "100"})
    for gas, view in small.per_gas.items():
        assert not view["classes"]
        assert view["no_fit"] == "no class holds the 100 half-hours a fit needs (6 kept)", gas
        assert view["instead"] == assess_api.NO_FIT_INSTEAD

    none = assess_api.spectral(loaded, {**site["settings"],
                                        assess_api.F12 + "skip_qc": "false",
                                        assess_api.F12 + "min_cov_w_Ts": "1000"},
                               on_its_own=False)
    for view in none.per_gas.values():
        assert view["no_fit"] == "no accepted half-hour, the selection left out all 6 (low_H 6)"
        assert view["instead"] == assess_api.NO_FIT_INSTEAD

    instead = assess_api.NO_FIT_INSTEAD
    assert f"'{SCF_PATH_UNCORRECTED}'" in instead and "'no_fc'" in instead
    assert "no_fc" in UNCORRECTED_REASONS


def test_refusals_are_words(site, loaded):
    with pytest.raises(ValueError, match="rolling"):
        assess_api.spectral(loaded, {**site["settings"],
                                     assess_api.F12 + "classification_mode": "rolling"})
    loaded.reduction = {**loaded.reduction, "recipe": -1}
    with pytest.raises(ValueError, match="Reduce the store again"):
        assess_api.spectral(loaded, site["settings"])


def test_save_of_the_apps_own_view_writes_the_last_fit(site, loaded):
    first = assess_api.spectral(loaded, site["settings"])
    path = assess_api.save(loaded, 12, assess_api.SPECTRAL, object())
    assert path == Store.open(site["store"]).spectral_assessment_path(1800, "12")
    assert json.loads(path.read_text(encoding="utf-8"))["tf_params"]
    assert loaded.last[assess_api.SPECTRAL] is first
    fresh = assess_api.load(site["store"], 1800)
    with pytest.raises(ValueError, match="No planar_fit fit"):
        assess_api.save(fresh, "X", assess_api.PLANAR_FIT, None)
    for empty in ("", "  ", None):
        with pytest.raises(ValueError, match="saved under a name"):
            assess_api.save(loaded, empty, assess_api.SPECTRAL, first)


def test_load_defaults_to_the_thirty_minute_reduction(site):
    assert assess_api.load(site["store"]).slot_seconds == 1800
    assert not hasattr(assess_api, "project_id")


# -- the saved assessments (fluxit-124) -----------------------------------------

def test_list_and_load_saved_say_what_made_each_assessment(site, loaded):
    fit = assess_api.timelag(loaded, site["settings"])
    path = assess_api.save(loaded, "Listed one", assess_api.TIMELAG, fit)
    listed = {(s.slot_seconds, s.name): s for s in assess_api.list(site["store"])}
    # what onboarding's reduce made, under the default name (at the default
    # settings it makes no spectral assessment of these six half-hours)
    default = listed[(1800, "default")]
    assert {"planar_fit", "timelag"} <= set(default.kinds) and default.current
    assert default.kinds["planar_fit"]["settings"]["time.slot_minutes"] == "30"
    assert (default.made_by, default.run) == ("onboarding", None)
    # what the fixture's `assess` commands made, under the name they were given
    cli = listed[(1800, CLI_NAME)]
    assert {"spectral", "planar_fit", "timelag"} <= set(cli.kinds) and cli.current
    assert (cli.made_by, cli.run) == ("user", None)
    one = listed[(1800, "Listed one")]
    assert set(one.kinds) == {"timelag"} and one.folder == path.parent and one.current
    assert (one.made_by, one.run) == ("user", None)
    entry = one.kinds["timelag"]
    assert entry["file"] == path and entry["reduction"] == loaded.reduction
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", entry["made"])
    assert one.made == entry["made"]
    assert [s.name for s in assess_api.list(site["store"], 1800)] == \
        [s.name for s in assess_api.list(site["store"]) if s.slot_seconds == 1800]
    assert assess_api.list(site["store"], 3600) == []

    saved = assess_api.load_saved(site["store"], 1800, "Listed one", assess_api.TIMELAG)
    assert (saved.name, saved.slot_seconds, saved.kind, saved.path) == \
        ("Listed one", 1800, assess_api.TIMELAG, path)
    # (NaN statistics of the unresolved classes: compared as JSON text.)
    assert json.dumps(saved.document, sort_keys=True) == \
        json.dumps(json.loads(path.read_text(encoding="utf-8")), sort_keys=True)
    # the page's knobs as they were, and the period it was made at
    assert saved.settings == {**fit.settings, "time.slot_minutes": "30"}
    assert saved.made == entry["made"] and saved.reduction == loaded.reduction
    assert saved.current is True
    assert (saved.made_by, saved.run) == ("user", None)

    with pytest.raises(FileNotFoundError, match="no assessment named 'Nowhere' for 30 minutes"):
        assess_api.load_saved(site["store"], 1800, "Nowhere", assess_api.TIMELAG)
    with pytest.raises(FileNotFoundError, match="no assessment named 'Listed one' for 60"):
        assess_api.load_saved(site["store"], 3600, "Listed one", assess_api.TIMELAG)
    with pytest.raises(FileNotFoundError, match="holds no planar_fit assessment"):
        assess_api.load_saved(site["store"], 1800, "Listed one", assess_api.PLANAR_FIT)
    with pytest.raises(ValueError, match="kind must be one of"):
        assess_api.load_saved(site["store"], 1800, "Listed one", "spectra")
    # a name whose key is another name's folder is not that name
    with pytest.raises(FileNotFoundError, match="no assessment named 'Listed_one'"):
        assess_api.load_saved(site["store"], 1800, "Listed_one", assess_api.TIMELAG)


def test_rename_moves_every_kind_and_refuses_a_name_held(site, loaded):
    pf = assess_api.planar_fit(loaded, site["settings"])
    tl = assess_api.timelag(loaded, site["settings"])
    old = assess_api.save(loaded, "To rename", assess_api.PLANAR_FIT, pf).parent
    assess_api.save(loaded, "To rename", assess_api.TIMELAG, tl)
    before = read_assessment_record(old)

    folder = assess_api.rename(site["store"], 1800, "To rename", "Renamed one")
    assert folder == Store.open(site["store"]).named_assessment_dir(1800, "Renamed one")
    assert not old.exists()
    after = read_assessment_record(folder)
    assert after["name"] == "Renamed one" and after["kinds"] == before["kinds"]
    names = {s.name for s in assess_api.list(site["store"], 1800)}
    assert "Renamed one" in names and "To rename" not in names
    assert assess_api.load_saved(site["store"], 1800, "Renamed one",
                                 assess_api.PLANAR_FIT).document == pf.assessment | {
        "reduction": loaded.reduction}
    with pytest.raises(FileNotFoundError, match="no assessment named 'To rename'"):
        assess_api.load_saved(site["store"], 1800, "To rename", assess_api.PLANAR_FIT)

    with pytest.raises(ValueError, match=f"already holds an assessment named '{CLI_NAME}'"):
        assess_api.rename(site["store"], 1800, "Renamed one", CLI_NAME)
    # `default` and `run-...` are kept for onboarding and runs, and what they
    # made is not the user's to rename.
    for kept in ("default", "run-20250101T000000Z"):
        with pytest.raises(ValueError, match="kept for what onboarding"):
            assess_api.rename(site["store"], 1800, "Renamed one", kept)
    with pytest.raises(ValueError, match="only an assessment the user saved can be renamed"):
        assess_api.rename(site["store"], 1800, "default", "Anything")
    with pytest.raises(ValueError, match="renamed to a name"):
        assess_api.rename(site["store"], 1800, "Renamed one", " ")
    with pytest.raises(FileNotFoundError, match="no assessment named 'To rename'"):
        assess_api.rename(site["store"], 1800, "To rename", "Anything")
    # A new name with the same key keeps the folder and changes the name.
    same = assess_api.rename(site["store"], 1800, "Renamed one", "Renamed_one")
    assert same == folder and read_assessment_record(folder)["name"] == "Renamed_one"


def test_delete_takes_one_kind_or_the_whole_name(site, loaded):
    sp = assess_api.spectral(loaded, site["settings"])
    tl = assess_api.timelag(loaded, site["settings"])
    folder = assess_api.save(loaded, "To delete", assess_api.SPECTRAL, sp).parent
    assess_api.save(loaded, "To delete", assess_api.TIMELAG, tl)
    assert (folder / "ensemble_spectra.parquet").is_file()

    # one kind: the spectral one takes its ensemble spectra along
    assess_api.delete(site["store"], 1800, "To delete", assess_api.SPECTRAL)
    assert not (folder / "spectral_assessment.json").exists()
    assert not (folder / "ensemble_spectra.parquet").exists()
    assert list(read_assessment_record(folder)["kinds"]) == ["timelag"]
    (left,) = [s for s in assess_api.list(site["store"], 1800) if s.name == "To delete"]
    assert set(left.kinds) == {"timelag"}
    # the last kind takes the folder with it
    assess_api.delete(site["store"], 1800, "To delete", assess_api.TIMELAG)
    assert not folder.exists()

    # the whole name at once
    whole = assess_api.save(loaded, "Whole", assess_api.TIMELAG, tl).parent
    assess_api.save(loaded, "Whole", assess_api.SPECTRAL, sp)
    assess_api.delete(site["store"], 1800, "Whole")
    assert not whole.exists()
    assert "Whole" not in {s.name for s in assess_api.list(site["store"])}
    with pytest.raises(FileNotFoundError, match="no assessment named 'Whole'"):
        assess_api.delete(site["store"], 1800, "Whole")
    with pytest.raises(ValueError, match="kind must be one of"):
        assess_api.delete(site["store"], 1800, CLI_NAME, "spectra")
    assert Store.open(site["store"]).planar_fit_path_for(1800, CLI_NAME).is_file(), \
        "a refused delete leaves the assessment as it was"
    # onboarding's default is not the user's to delete, whole or in part
    # (a run's own is, fluxit-178: test_run_reuses_identical_objects)
    for kind in (None, assess_api.PLANAR_FIT):
        with pytest.raises(ValueError,
                           match="only one the user saved or a run fitted can be deleted"):
            assess_api.delete(site["store"], 1800, "default", kind)
    assert Store.open(site["store"]).planar_fit_path_for(1800).is_file()

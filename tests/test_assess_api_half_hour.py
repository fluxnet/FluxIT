"""One kept half-hour's spectra (``assess_api.half_hour_spectrum``) and the
spectral view's cospectra rotated by a display lag (``spectral``'s ``lag``),
fluxit-138. Both only read: the fit, its ensembles and the factors are the
same with them as without.

Runs on the synthetic site of ``test_assess_api.py``.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from test_assess_api import site as site  # noqa: PLC0414 - the module's store fixture

from fluxit import assess_api
from fluxit.xspectra import relag_cospectrum


@pytest.fixture
def loaded(site):
    return assess_api.load(site["store"], 1800)


def _same_fit(a, b) -> None:
    """The fit, its ensembles, its selection and the factors are equal."""
    assert a.assessment.tf_params.keys() == b.assessment.tf_params.keys()
    for k, tp in a.assessment.tf_params.items():
        np.testing.assert_equal(vars(tp), vars(b.assessment.tf_params[k]))
    np.testing.assert_equal(a.ensemble_rows, b.ensemble_rows)
    assert (a.funnel, a.kept) == (b.funnel, b.kept)
    for gas in a.gases:
        np.testing.assert_equal(a.per_gas[gas]["factors"], b.per_gas[gas]["factors"])
        np.testing.assert_equal(a.per_gas[gas]["classes"], b.per_gas[gas]["classes"])


def _w_gas_by_hand(loaded, settings, gas, idx, lag):
    """The ensemble w'gas' cospectrum over the FFT covariance, each kept
    half-hour's rotated by ``lag`` with its stored quadrature (0: as
    stored; a rotated bin without a centre frequency is NaN)."""
    cmap = assess_api._column_map(loaded, assess_api._cfg(loaded, settings))
    co_col, gas_col = cmap[f"Co_w_{gas}"], cmap[f"S_{gas}"][2:]
    x, y = assess_api._pair_of(co_col, gas_col)
    rows = []
    for i in idx:
        r = loaded.rows[i]
        co = r[co_col] if not lag else relag_cospectrum(
            r[co_col], r["Q_" + co_col[3:]], r["freq_bins"], lag,
            leading=gas_col, col_x=x, col_y=y)
        rows.append(np.asarray(co, float) / float(r["fft_cov_" + co_col[3:]]))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.vstack(rows), axis=0)


def test_a_display_lag_leaves_the_fit_and_the_factors_unchanged(site):
    """Fitted afresh on two loads of the store, with and without a lag: the
    fit, the ensembles, the classes and the factors are identical."""
    settings = site["settings"]
    without = assess_api.spectral(assess_api.load(site["store"], 1800), settings)
    with_lag = assess_api.spectral(assess_api.load(site["store"], 1800), settings, lag=0.7)
    _same_fit(without, with_lag)
    assert without.lag == {} and with_lag.lag == {g: 0.7 for g in with_lag.gases}


def test_a_display_lag_rotates_the_w_gas_cospectra_only(site, loaded):
    settings = site["settings"]
    stored = assess_api.spectral(loaded, settings)
    lag = {"co2": 0.7}
    turned = assess_api.spectral(loaded, settings, lag=lag)
    _same_fit(stored, turned)
    for gas in stored.gases:
        a, b = stored.per_gas[gas], turned.per_gas[gas]
        kept = [i for i, t in enumerate(loaded.row_ts) if t in set(a["factors"]["t"].tolist())]
        np.testing.assert_array_equal(a["cospectra"]["w_ts"], b["cospectra"]["w_ts"])
        np.testing.assert_array_equal(a["ogives"]["w_ts"], b["ogives"]["w_ts"])
        assert b["cospectra"]["lag"] == lag.get(gas, 0.0)
        assert b["cospectra"]["lag_missing"] == 0
        if gas not in lag:
            np.testing.assert_equal(a["cospectra"], {**b["cospectra"]})
            continue
        np.testing.assert_allclose(b["cospectra"]["w_gas"],
                                   _w_gas_by_hand(loaded, settings, gas, kept, lag[gas]),
                                   rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(a["cospectra"]["w_gas"],
                                   _w_gas_by_hand(loaded, settings, gas, kept, 0.0),
                                   rtol=1e-12, equal_nan=True)
        fin = np.isfinite(a["cospectra"]["w_gas"])
        assert not np.allclose(a["cospectra"]["w_gas"][fin], b["cospectra"]["w_gas"][fin])
        # Each class's own cospectra turn with it.
        for d in b["class_details"]:
            if len(d["t"]):
                assert d["cospectra"]["lag"] == lag[gas]


def test_lag_zero_is_the_stored_cospectra(site, loaded):
    stored = assess_api.spectral(loaded, site["settings"])
    zero = assess_api.spectral(loaded, site["settings"], lag=0)
    for gas in stored.gases:
        np.testing.assert_equal(stored.per_gas[gas]["cospectra"], zero.per_gas[gas]["cospectra"])
        np.testing.assert_equal(stored.per_gas[gas]["ogives"], zero.per_gas[gas]["ogives"])
    assert zero.lag == {}


def test_turning_the_lag_does_not_refit(site, loaded, monkeypatch):
    first = assess_api.spectral(loaded, site["settings"])
    from fluxit.steps.flux import spectral_assessment as sa

    def refit(*a, **k):
        raise AssertionError("the lag refitted")

    monkeypatch.setattr(sa, "spectral_assessment", refit)
    again = assess_api.spectral(loaded, site["settings"], lag=-0.4)
    assert again.assessment is first.assessment
    with pytest.raises(AssertionError, match="refitted"):
        assess_api.spectral(loaded, {**site["settings"],
                                     assess_api.F12 + "min_samples_per_class": "2"})


def test_a_lag_that_is_not_a_number_is_refused_in_words(site, loaded):
    with pytest.raises(ValueError, match="not a number of seconds"):
        assess_api.spectral(loaded, site["settings"], lag={"co2": "soon"})


def test_one_half_hour_is_what_its_class_took(site, loaded):
    settings = site["settings"]
    fit = assess_api.spectral(loaded, settings)
    for gas in fit.gases:
        view = fit.per_gas[gas]
        assert len(view["factors"]["t"]), gas
        labels = dict(zip(view["slots"]["t"].tolist(), view["slots"]["class"]))
        for j, t in enumerate(view["factors"]["t"].tolist()):
            hh = assess_api.half_hour_spectrum(loaded, settings, t, gas)
            assert hh["t"] == t and hh["gas"] == gas and hh["class"] == labels[t]
            cls = next(c for c in view["classes"] if c["label"] == hh["class"])
            np.testing.assert_array_equal(hh["f"], cls["f"])
            g, ref = fit.slot_spectra[gas][loaded.rows[
                int(np.flatnonzero(loaded.row_ts == t)[0])]["timestamp"]]
            np.testing.assert_array_equal(hh["gas_spectrum"], g)
            np.testing.assert_array_equal(hh["reference"], ref)
            for key in ("gas_spectrum", "reference", "ratio", "model"):
                assert np.shape(hh[key]) == np.shape(hh["f"]), key
            assert np.isfinite(hh["gas_spectrum"]).any()
            np.testing.assert_array_equal(hh["model"], cls["model"])
            assert (hh["fc"], hh["fn"], hh["status"]) == (cls["fc"], cls["fn"], cls["status"])
            np.testing.assert_equal(hh["factor"], view["factors"]["factor"][j])
            i = int(np.flatnonzero(loaded.row_ts == t)[0])
            np.testing.assert_allclose(hh["cospectra"]["w_gas"],
                                       _w_gas_by_hand(loaded, settings, gas, [i], 0.0),
                                       rtol=1e-12, equal_nan=True)
            turned = assess_api.half_hour_spectrum(loaded, settings, t, gas, lag=0.5)
            np.testing.assert_allclose(turned["cospectra"]["w_gas"],
                                       _w_gas_by_hand(loaded, settings, gas, [i], 0.5),
                                       rtol=1e-12, equal_nan=True)
    # It reused the fit it was given: nothing was refitted.
    assert loaded.last[assess_api.SPECTRAL] is fit


@pytest.mark.parametrize("method", ["mean", "median"])
def test_a_class_is_the_ensemble_of_its_half_hours(site, loaded, method):
    """The class's ensemble spectra are the mean (or median) of its
    half-hours' as ``half_hour_spectrum`` gives them, wherever the
    ensemble keeps a bin, and so is its ratio's numerator."""
    settings = {**site["settings"], assess_api.F12 + "ensemble_method": method}
    fit = assess_api.spectral(loaded, settings)
    for gas in fit.gases:
        view = fit.per_gas[gas]
        for c, d in zip(view["classes"], view["class_details"]):
            if not len(d["t"]):
                continue
            hhs = [assess_api.half_hour_spectrum(loaded, settings, int(t), gas) for t in d["t"]]
            assert {h["class"] for h in hhs} == {c["label"]}
            on = np.isfinite(c["gas"])
            assert on.any(), (gas, c["label"])
            stat = np.nanmedian if method == "median" else np.nanmean
            for key, ens in (("gas_spectrum", "gas"), ("reference", "reference")):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    pooled = stat(np.vstack([h[key] for h in hhs]), axis=0)
                np.testing.assert_allclose(pooled[on], c[ens][on], rtol=1e-10, err_msg=key)


def test_a_half_hour_not_kept_names_the_nearest_kept_one(site, loaded):
    settings = site["settings"]
    fit = assess_api.spectral(loaded, settings)
    gas = fit.gases[0]
    kept = fit.per_gas[gas]["factors"]["t"]
    t = int(kept[0]) - 7 * 86400
    with pytest.raises(ValueError, match=re.escape(f"({int(kept[0])})")):
        assess_api.half_hour_spectrum(loaded, settings, t, gas)
    with pytest.raises(ValueError, match="fit's gases"):
        assess_api.half_hour_spectrum(loaded, settings, int(kept[0]), "xx")
    # A timestamp is read as UTC epoch seconds.
    hh = assess_api.half_hour_spectrum(loaded, settings,
                                       pd.Timestamp(int(kept[0]), unit="s", tz="UTC"), gas)
    assert hh["t"] == int(kept[0])


def test_the_full_resolution_spectrum_is_given_on_request(site, loaded):
    settings = site["settings"]
    fit = assess_api.spectral(loaded, settings)
    gas = fit.gases[0]
    t = int(fit.per_gas[gas]["factors"]["t"][0])
    plain = assess_api.half_hour_spectrum(loaded, settings, t, gas)
    assert "spectrum" not in plain
    full = assess_api.half_hour_spectrum(loaded, settings, t, gas, full_resolution=True)
    if full["spectrum"] is None:
        assert full["spectrum_error"]
    else:
        assert full["spectrum"]["t"] == t and full["spectrum_error"] is None
        assert np.shape(full["spectrum"]["f"]) == np.shape(full["spectrum"]["psd"])

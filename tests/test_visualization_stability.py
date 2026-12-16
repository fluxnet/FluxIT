"""The median spectra and cospectra of a period by stability class
(``visualization_stability``): exact medians, the classes and sub-classes,
both frequency frames, and a read-only boundary."""
import hashlib
import math
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux.cospectral_models import cospectrum_kaimal
from fluxit.store import Store
from fluxit.visualization import ViewRequest
from fluxit.visualization_stability import (
    CLASSES,
    MODELS,
    STABLE_BOUNDS,
    model_form,
    stability_spectra,
)
from fluxit.xspectra import pair_key

START = 1704067200
F = np.logspace(-2, 1, 13)                 # four bins per decade
#: (z/L, U) per half-hour: three of each class, then one with no z/L.
ROWS = [(-0.5, 1.), (-0.3, 2.), (-0.2, 3.), (-0.05, 1.), (0.0, 2.), (0.05, 3.),
        (0.2, 1.), (0.5, 2.), (2.0, 3.), (np.nan, 2.)]
PAIR = ("W@A", "T_SONIC@A")
Z, D = 4.0, 0.67                           # instrument.A.height, 0.67 * canopy height 1


def _write(root, rows=ROWS, lengths=None):
    store = Store.open(root)
    times = [START + 1800 * i for i in range(len(rows))]
    stamps = pd.to_datetime(times, unit="s")
    reduction = store.reduction_dir_for(1800)
    reduction.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": stamps, "stability": [r[0] for r in rows],
                  "wind_speed": [r[1] for r in rows]}).to_parquet(reduction / "summary.parquet",
                                                                  index=False)
    co, cov = pair_key("Co", *PAIR), pair_key("fft_cov", *PAIR)
    mco, mcov = pair_key("Co", "U@A", "W@A"), pair_key("fft_cov", "U@A", "W@A")
    spectra = {"timestamp": stamps, "freq_bins": [], "S_W@A": [], "fft_var_W@A": [],
               "S_T_SONIC@A": [], "fft_var_T_SONIC@A": [], co: [], cov: [],
               "S_U@A": [], "fft_var_U@A": [], mco: [], mcov: []}
    for i, (zl, _u) in enumerate(rows):
        n = (lengths or {}).get(i, len(F))
        c = float(i + 1)                   # each half-hour's normalised level
        sign = -1.0 if zl > 0 else 1.0     # stable: a downward heat flux
        spectra["freq_bins"].append(F[:n].tolist())
        for col, var in (("W@A", 2.0), ("T_SONIC@A", 0.5), ("U@A", 4.0)):
            spectra[f"S_{col}"].append((var * c * np.ones(n)).tolist())
            spectra[f"fft_var_{col}"].append(var)
        spectra[co].append((0.1 * sign * c * np.ones(n)).tolist())
        spectra[cov].append(0.1 * sign)
        spectra[mco].append((-0.05 * c * np.ones(n)).tolist())
        spectra[mcov].append(-0.05)
    (reduction / "spectra").mkdir(exist_ok=True)
    pd.DataFrame(spectra).to_parquet(reduction / "spectra" / "2024-01.parquet", index=False)
    return store


@pytest.fixture
def station(tmp_path):
    store = Store.create(tmp_path / "station.fluxit", tmp_path)
    _write(store.root)
    store.write_metadata_timeline(pd.DataFrame({
        "timestamp_utc": [START], "Site.canopy_height": [1.],
        "instrument.A.type": ["anemometer"], "instrument.A.height": [Z]}))
    return store.root


def _all():
    return tuple(START + 1800 * i for i in range(len(ROWS)))


def _group(groups, label):
    return next(g for g in groups if g.label == label)


def test_the_classes_are_fluxits_own():
    from fluxit.assess_api import MODEL_SET_CLASSES
    assert CLASSES == MODEL_SET_CLASSES


def test_classes_counts_and_natural_medians_are_exact(station):
    r = stability_spectra(station, ViewRequest(PAIR, _all()))
    assert (r.selected, r.considered, r.classified) == (10, 10, 9)
    assert [(label, n) for label, _lo, _hi, n in r.classes] == [
        ("unstable", 3), ("near-neutral", 3), ("stable", 3)]
    g = _group(r.natural, "unstable")
    assert g.split == "class" and g.count == 3 and g.periods == _all()[:3]
    assert g.median_z_over_l == -0.3 and g.median_wind_speed == 2.0
    for curve in (g.spectra["W@A"], g.spectra["T_SONIC@A"], g.cospectrum):
        np.testing.assert_allclose(curve.x, F)
        np.testing.assert_allclose(curve.median, 2.0)
        np.testing.assert_allclose(curve.q25, 1.5)
        np.testing.assert_allclose(curve.q75, 2.5)
        assert curve.counts.tolist() == [3] * len(F) and curve.contributors == 3


def test_a_cospectrum_is_over_its_covariance_whatever_its_sign(station):
    r = stability_spectra(station, ViewRequest(PAIR, _all()))
    # Stable: negative cospectra over negative covariances, levels 7, 8, 9.
    np.testing.assert_allclose(_group(r.natural, "stable").cospectrum.median, 8.0)


def test_each_class_splits_by_its_own_wind_speed_terciles(station):
    r = stability_spectra(station, ViewRequest(PAIR, _all()))
    subs = [g for g in r.natural if g.stability == "near-neutral" and g.split == "wind speed"]
    assert [g.count for g in subs] == [1, 1, 1]
    assert [g.median_wind_speed for g in subs] == [1.0, 2.0, 3.0]
    assert subs[0].wind_speed[0] == 0.0 and subs[-1].wind_speed[1] == math.inf
    np.testing.assert_allclose(subs[0].wind_speed[1], np.percentile([1, 2, 3], 100 / 3))
    np.testing.assert_allclose(subs[1].cospectrum.median, 5.0)
    assert [g.label for g in r.natural][:4] == [
        "unstable", "unstable, U below 1.67 m/s", "unstable, U 1.67 to 2.33 m/s",
        "unstable, U from 2.33 m/s"]


def test_normalised_frequency_scales_each_half_hour_and_splits_stable_by_z_over_l(station):
    r = stability_spectra(station, ViewRequest(PAIR, _all()))
    assert [g.label for g in r.normalised] == [
        "unstable", "near-neutral", "stable", "stable, z/L 0.1 to 0.3", "stable, z/L 0.3 to 1",
        "stable, z/L from 1"]
    subs = [g for g in r.normalised if g.split == "z/L"]
    assert [g.z_over_l for g in subs] == list(pairwise(STABLE_BOUNDS))
    assert [g.count for g in subs] == [1, 1, 1]
    for g, level, u in zip(subs, (7.0, 8.0, 9.0), (1.0, 2.0, 3.0)):
        curve = g.spectra["W@A"]
        on = curve.counts > 0
        np.testing.assert_allclose(curve.median[on], level)
        assert set(curve.counts.tolist()) <= {0, 1}
        # Every filled bin is within half a bin (1/8 decade) of a stored
        # centre times (z-d)/U, and every stored centre lands in one.
        own = np.log10(F * (Z - D) / u)
        gaps = np.abs(np.log10(curve.x[on])[:, None] - own[None, :])
        assert gaps.min(axis=1).max() <= 0.125 + 1e-12
        assert gaps.min(axis=0).max() <= 0.125 + 1e-12


def test_bounds_select_the_half_hours_starting_inside(station):
    r = stability_spectra(station, ViewRequest(PAIR, bounds=(START, START + 3 * 1800)))
    assert (r.selected, r.considered) == (3, 3)
    assert [n for *_x, n in r.classes] == [3, 0, 0]
    with pytest.raises(ValueError, match="interval"):
        stability_spectra(station, ViewRequest(PAIR))


def test_without_heights_only_natural_frequency_is_drawn(tmp_path):
    store = Store.create(tmp_path / "bare.fluxit", tmp_path)
    _write(store.root)
    r = stability_spectra(store.root, ViewRequest(("W@A",), _all()))
    assert all(g.count == 0 and not g.spectra for g in r.normalised)
    assert any("height" in m for m in r.messages)
    assert _group(r.natural, "unstable").spectra["W@A"].contributors == 3
    assert _group(r.natural, "unstable").cospectrum is None


def test_a_half_hour_on_another_bin_layout_is_left_out_and_said(tmp_path):
    store = Store.create(tmp_path / "mixed.fluxit", tmp_path)
    _write(store.root, lengths={0: 12})
    r = stability_spectra(store.root, ViewRequest(PAIR, _all()))
    assert "1 half-hour has another frequency-bin layout than the period's most common one " \
           "and is left out." in r.messages
    curve = _group(r.natural, "unstable").cospectrum
    assert curve.contributors == 2
    np.testing.assert_allclose(curve.median, 2.5)


def test_it_writes_nothing(station):
    def digest():
        return {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(station.rglob("*")) if p.is_file()}
    before = digest()
    stability_spectra(station, ViewRequest(PAIR, _all()))
    assert digest() == before


# -- the model curves -------------------------------------------------------

def test_the_pair_chooses_the_models_form():
    assert model_form(("W@A", "T_SONIC@A")) == "scalar"
    assert model_form(("CO2_MIXING_RATIO@B", "W@A")) == "scalar"
    assert model_form(("U@A", "W@A")) == "momentum"
    assert model_form(("V@A", "W@A")) is None
    assert model_form(("T_SONIC@A", "CO2_MIXING_RATIO@B")) is None
    assert model_form(("W@A",)) is None


def test_every_model_is_listed_by_name_and_author(station):
    r = stability_spectra(station, ViewRequest(PAIR, _all()))
    assert r.models == MODELS and r.model_form == "scalar"
    assert [(m.key, m.name, m.author, m.forms) for m in MODELS] == [
        ("kaimal", "Kaimal model cospectrum",
         "Kaimal et al. (1972), as Moncrieff et al. (1997) give it", ("scalar", "momentum"))]


def test_the_model_is_at_each_groups_medians_and_the_stations_heights(station):
    r = stability_spectra(station, ViewRequest(PAIR, _all()))
    (m,) = _group(r.natural, "unstable").models
    assert (m.key, m.form, m.z_over_l, m.wind_speed, m.z, m.d) == (
        "kaimal", "scalar", -0.3, 2.0, Z, D)
    np.testing.assert_allclose(m.x, F)
    np.testing.assert_allclose(m.y, cospectrum_kaimal(F, Z, D, 2.0, -0.3, "scalar"))
    g = _group(r.normalised, "stable, z/L from 1")
    (m,) = g.models
    np.testing.assert_allclose(m.x, g.cospectrum.x)
    np.testing.assert_allclose(m.y, cospectrum_kaimal(g.cospectrum.x, 1.0, 0.0, 1.0, 2.0))
    # One curve: the model at f in Hz is the normalised one at f(z-d)/U.
    np.testing.assert_allclose(cospectrum_kaimal(F, Z, D, 3.0, 2.0),
                               cospectrum_kaimal(F * (Z - D) / 3.0, 1.0, 0.0, 1.0, 2.0))


def test_u_and_w_take_the_momentum_form_and_one_column_none(station):
    r = stability_spectra(station, ViewRequest(("U@A", "W@A"), _all()))
    g = _group(r.normalised, "near-neutral")
    (m,) = g.models
    assert m.form == "momentum" and m.z_over_l == 0.0
    np.testing.assert_allclose(m.y, cospectrum_kaimal(g.cospectrum.x, 1.0, 0.0, 1.0, 0.0,
                                                      "momentum"))
    np.testing.assert_allclose(_group(r.natural, "near-neutral").cospectrum.median, 5.0)
    r = stability_spectra(station, ViewRequest(("W@A",), _all()))
    assert r.model_form is None and r.models == MODELS
    assert all(not g.models for g in (*r.normalised, *r.natural))

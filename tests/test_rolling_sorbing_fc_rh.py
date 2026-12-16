"""Rolling mode corrects every sorbing gas with its own fc(RH) model (fluxit-151).

With ``classification_mode = rolling`` the assessment fits, per window, an
fc(RH) model for every sorbing gas the species registry declares (H2O, NH3,
SO2, HCHO, CH3OH), but kept only H2O's (``h2o_fc_periods``), and the
correction evaluated H2O's model for any sorbing gas. Each gas now keeps its
own per-period models (``sorbing_fc_periods``, ``{gas: {period: model}}``),
the file carries them, and the correction reads the gas's own.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fluxit.species import load_species_registry
from fluxit.steps.flux.spectral_assessment import (
    FcRhModel,
    GasEntry,
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
    _assess_rolling,
)
from fluxit.steps.flux.spectral_assessment_io import read_assessment, write_assessment
from fluxit.steps.flux.spectral_corrections import _get_fratini_fc

_SORBING = sorted(
    name.lower() for name, rec in load_species_registry().items()
    if str(rec.get("sorbing", "false")).strip().lower() in {"true", "1", "yes"})

_PERIODS = ["2025-01-03", "2025-01-04", "2025-01-05"]
_RHS = (12.5, 40.0, 63.3, 81.7, 97.9)
_H2O = {p: FcRhModel(-1.2e-4 * (i + 1), 2.7e-3, -1.1, "percent", None)
        for i, p in enumerate(_PERIODS)}


def _model_for(gas: str, i: int) -> FcRhModel:
    """A model of its own per gas and period, in each form a fit can take:
    the EddyPro fraction scale and the endpoint guard's high-RH clamp."""
    k = _SORBING.index(gas) + 1
    return FcRhModel(-3.1e-5 * k * (i + 1), 1.7e-3 / k, -0.9 - 0.1 * k,
                     "fraction" if k % 2 else "percent",
                     70.0 + k if k % 3 == 0 else None)


def _periods_for(gas: str) -> dict:
    if gas == "h2o":
        return dict(_H2O)
    return {p: _model_for(gas, i) for i, p in enumerate(_PERIODS)}


def _result(periods: dict) -> SpectralAssessmentResult:
    return SpectralAssessmentResult(
        tf_params={("co2", p): TFParams(fc=0.88, Fn=1.01, tf_model="iir")
                   for p in _PERIODS},
        h2o_fc_model=None,
        ibrom_stable=None, ibrom_unstable=None,
        config=SpectralAssessmentConfig(tf_source="psa", classification_mode="rolling"),
        classification_mode="rolling",
        period_timestamps=list(_PERIODS),
        h2o_fc_periods=periods.get("h2o"),
        sorbing_fc_periods=periods or None,
    )


def _md(day: str) -> dict:
    epoch = int(pd.Timestamp(f"{day} 12:00").timestamp())
    return {"Site": {"elevation": 300.0}, "_slot_epoch_utc": epoch}


def _fc(gas: str, result, day: str, rh: float):
    return _get_fratini_fc(gas, _md(day), {}, result, cfg={}, bm={"RH": rh})


def _fc_of(model: FcRhModel, rh: float) -> tuple:
    return model.eval(rh), None


# ── the fit keeps every sorbing gas ──────────────────────────────────────

_VID = {"h2o": "H2O_MIXING_RATIO@B", "nh3": "NH3_MOLE_FRACTION@C"}
#: True cut-offs: NH3 sticks to the walls harder than H2O, so it is
#: attenuated from a lower frequency at every humidity.
_FC_TRUE = {"h2o": lambda rh: np.exp(-0.025 * rh + 0.4),
            "nh3": lambda rh: 0.35 * np.exp(-0.025 * rh + 0.4)}


def _dataset(n_slots: int = 288, seed: int = 7):
    """Six days of half-hours with RH sweeping 15-95 %, and an H2O and an NH3
    whose spectra are the sonic temperature's through each gas's first-order
    low-pass at its own fc(RH)."""
    rng = np.random.default_rng(seed)
    f = np.logspace(-2, np.log10(5), 100)
    ref = 10.0 * f / (1 + 10 * f) ** 1.7
    ts_all = pd.date_range("2025-01-01", periods=n_slots, freq="30min")
    summary, spectra = [], []
    for i, ts in enumerate(ts_all):
        rh = 15.0 + 80.0 * ((i * 7) % 48) / 47.0
        row = {"timestamp": ts, "cov_w_T_SONIC@A": 0.05,
               "friction_velocity": 0.35, "rh": rh,
               "qc_hf5_W@A": 0.1, "qc_hf5_T_SONIC@A": 0.1,
               "wind_speed": 3.0, "stability": -0.05}
        srow = {"timestamp": ts, "freq_bins": f.tolist(),
                "S_T_SONIC@A": ref.tolist(),
                "fft_var_T_SONIC@A": float(np.sum(ref))}
        for gas, vid in _VID.items():
            h2 = 1.0 / (1.0 + (f / _FC_TRUE[gas](rh)) ** 2)
            spec = 0.98 * ref * h2 * (1 + 1e-4 * rng.standard_normal(f.size))
            row[f"cov_w_{vid}"] = 0.005
            row[f"qc_hf5_{vid}"] = 0.1
            srow[f"S_{vid}"] = spec.tolist()
            srow[f"fft_var_{vid}"] = float(np.sum(spec))
        summary.append(row)
        spectra.append(srow)
    cmap = {"S_Ts": "S_T_SONIC@A", "cov_w_Ts": "cov_w_T_SONIC@A",
            "qc_hf5_W": "qc_hf5_W@A", "qc_hf5_Ts": "qc_hf5_T_SONIC@A"}
    for gas, vid in _VID.items():
        cmap[f"S_{gas}"] = f"S_{vid}"
        cmap[f"cov_w_{gas}"] = f"cov_w_{vid}"
        cmap[f"qc_hf5_{gas}"] = f"qc_hf5_{vid}"
    return pd.DataFrame(summary), pd.DataFrame(spectra), cmap


@pytest.fixture(scope="module")
def fitted():
    summary, spectra, cmap = _dataset()
    config = SpectralAssessmentConfig(tf_source="psa", classification_mode="rolling",
                                      window_days=2, step_days=1,
                                      min_samples_per_class=5)
    gases = [GasEntry("h2o", True), GasEntry("nh3", True)]
    return _assess_rolling(spectra, summary, config, cmap, gases)


def test_the_registry_declares_sorbing_gases_besides_h2o():
    assert "h2o" in _SORBING
    assert "nh3" in _SORBING


def test_a_rolling_fit_keeps_each_sorbing_gas_s_own_models(fitted):
    periods = fitted.sorbing_fc_periods
    assert set(periods) == {"h2o", "nh3"}
    assert fitted.h2o_fc_periods is periods["h2o"]
    common = sorted(set(periods["h2o"]) & set(periods["nh3"]))
    assert common, "no window gave both gases an fc(RH) model"
    for p in common:
        for rh in (30.0, 50.0, 70.0):
            fc_h2o = periods["h2o"][p].eval(rh)
            fc_nh3 = periods["nh3"][p].eval(rh)
            # Each model follows its own gas: NH3's cut-off is about 0.35 of
            # H2O's, as the spectra were built.
            assert fc_nh3 / fc_h2o == pytest.approx(0.35, rel=0.25)


def test_the_correction_reads_each_gas_s_own_rolling_model(fitted):
    periods = fitted.sorbing_fc_periods
    common = sorted(set(periods["h2o"]) & set(periods["nh3"]))
    for p in common:
        for rh in _RHS:
            fc_h2o = _fc("h2o", fitted, p, rh)
            fc_nh3 = _fc("nh3", fitted, p, rh)
            assert fc_h2o == _fc_of(periods["h2o"][p], rh)
            assert fc_nh3 == _fc_of(periods["nh3"][p], rh)
            assert fc_nh3[0] < fc_h2o[0]


def test_h2o_s_cut_off_is_the_one_the_h2o_map_alone_gives(fitted):
    """H2O does not move: the cut-off from the per-gas map is the one
    ``h2o_fc_periods`` alone gave before the map existed, to the bit."""
    h2o_only = _result({})
    h2o_only.h2o_fc_periods = fitted.h2o_fc_periods
    h2o_only.period_timestamps = fitted.period_timestamps
    for p in fitted.period_timestamps:
        for rh in _RHS:
            assert _fc("h2o", fitted, p, rh) == _fc("h2o", h2o_only, p, rh)


def test_a_fitted_rolling_assessment_round_trips(fitted, tmp_path):
    path = tmp_path / "spectral_assessment.json"
    write_assessment(fitted, path)
    loaded = read_assessment(path)
    assert loaded.sorbing_fc_periods == fitted.sorbing_fc_periods
    assert loaded.h2o_fc_periods == fitted.h2o_fc_periods
    for p in fitted.period_timestamps:
        for gas in ("h2o", "nh3"):
            assert [_fc(gas, loaded, p, rh) for rh in _RHS] == \
                   [_fc(gas, fitted, p, rh) for rh in _RHS]


# ── the file ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("gas", [g for g in _SORBING if g != "h2o"])
def test_a_sorbing_gas_s_periods_round_trip_beside_h2o(tmp_path, gas):
    original = _result({"h2o": _periods_for("h2o"), gas: _periods_for(gas)})
    path = tmp_path / "spectral_assessment.json"
    write_assessment(original, path)
    loaded = read_assessment(path)

    assert loaded.sorbing_fc_periods == original.sorbing_fc_periods
    for i, p in enumerate(_PERIODS):
        for rh in _RHS:
            assert _fc("h2o", loaded, p, rh) == _fc_of(_H2O[p], rh)
            assert _fc(gas, loaded, p, rh) == _fc_of(_model_for(gas, i), rh)
            assert _fc(gas, loaded, p, rh) == _fc(gas, original, p, rh)


def test_every_sorbing_gas_at_once(tmp_path):
    periods = {g: _periods_for(g) for g in _SORBING}
    original = _result(periods)
    path = tmp_path / "spectral_assessment.json"
    write_assessment(original, path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["h2o_fc_periods"] == doc["sorbing_fc_periods"]["h2o"]

    loaded = read_assessment(path)
    assert loaded.sorbing_fc_periods == periods
    for g in _SORBING:
        for p in _PERIODS:
            assert [_fc(g, loaded, p, rh) for rh in _RHS] == \
                   [_fc(g, original, p, rh) for rh in _RHS]


def test_a_gas_without_a_model_in_the_period_does_not_take_h2o_s():
    """NH3 has a model in the first period only: in the others it finds no
    cut-off of its own, and is not given H2O's."""
    nh3 = {_PERIODS[0]: _model_for("nh3", 0)}
    result = _result({"h2o": _periods_for("h2o"), "nh3": nh3})
    assert _fc("nh3", result, _PERIODS[0], 63.3) == _fc_of(nh3[_PERIODS[0]], 63.3)
    for p in _PERIODS[1:]:
        assert _fc("h2o", result, p, 63.3) == _fc_of(_H2O[p], 63.3)
        assert _fc("nh3", result, p, 63.3) == (None, None)


def test_a_file_written_before_the_key_still_corrects_h2o(tmp_path):
    """A rolling assessment written before fluxit-151 holds only
    ``h2o_fc_periods``: H2O is found through it as before; the other sorbing
    gases have no model until the assessment is fitted again, rather than
    H2O's."""
    path = tmp_path / "spectral_assessment.json"
    write_assessment(_result({"h2o": _periods_for("h2o"),
                              "nh3": _periods_for("nh3")}), path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["sorbing_fc_periods"]
    path.write_text(json.dumps(doc), encoding="utf-8")

    loaded = read_assessment(path)
    assert loaded.sorbing_fc_periods is None
    for p in _PERIODS:
        assert _fc("h2o", loaded, p, 63.3) == _fc_of(_H2O[p], 63.3)
        assert _fc("nh3", loaded, p, 63.3) == (None, None)


def test_no_sorbing_model_writes_no_key(tmp_path):
    path = tmp_path / "spectral_assessment.json"
    write_assessment(_result({}), path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert "sorbing_fc_periods" not in doc
    assert "h2o_fc_periods" not in doc
    loaded = read_assessment(path)
    assert loaded.sorbing_fc_periods is None
    assert _fc("nh3", loaded, _PERIODS[0], 63.3) == (None, None)

"""Concentration-drift correction (Fratini et al. 2014).

The tests are built around a *round trip*: take a clean signal, push it
through the instrument model the paper describes (Eq. 9, ``a_m = a0 +
(1-a0) a``) to make a biased measurement, then ask the correction to
recover the original. If the optics and the algebra are right the recovery
is exact, so these are equality tests, not tolerance-band tests.

The calibration coefficients are the real ones of LI-7200 unit 72H-0638,
read out of the ``system_config/co2app.conf`` that travels inside its .ghg
archives.
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit.calibration import (CalibrationCurve, CalibrationError,
                                curves_from_licor_config, curves_from_metadata,
                                parse_licor_config)
from fluxit.constants import RU
from fluxit.drift import (DriftError, absorptance_offset, anchors_from_reference,
                          offset_at, read_anchor_file)
from fluxit.steps.raw import correct_concentration_drift as D
from fluxit.units import _build_unit_registry

CO2_COEF = (9.96994e+01, 2.29587e+04, 4.13223e+06, 8.35128e+07, -1.82959e+10)
H2O_COEF = (5.71765e+03, 4.58704e+06, -1.09117e+08)

N = 2000
T_K, P_PA = 293.15, 100_000.0
N_AIR = P_PA / (RU * T_K)


def _store_units(d: pd.DataFrame) -> pd.DataFrame:
    """Mark a frame's units as a store frame carries them (``io.py``): every
    column the variables taxonomy types holds its canonical SI unit and is
    listed in ``_units_current``; an untyped one (``T_CELL``, ``PRESS_CELL``)
    is listed nowhere and holds its metadata's ``source_units``."""
    from fluxit.columns import column_base
    from fluxit.units import get_profile_units, get_var_type

    si = get_profile_units("SI")
    d.attrs["_units_current"] = {
        c: si[get_var_type(column_base(c))] for c in d.columns
        if get_var_type(column_base(c)) in si}
    return d


def _co2_curve():
    return CalibrationCurve(gas="CO2", coefficients=CO2_COEF,
                            band_broadening=1.15, serial_number="72H-0638")


def _h2o_curve():
    return CalibrationCurve(gas="H2O", coefficients=H2O_COEF, broadened=False)


# ---------------------------------------------------------------- the curve

def test_curve_round_trips_to_machine_precision():
    curve = _co2_curve()
    rho = np.array([200e-6, 400e-6, 700e-6, 1000e-6]) * N_AIR
    pe = curve.equivalent_pressure(P_PA, 0.013)
    back = curve.density(curve.absorptance(rho, pe), pe)
    np.testing.assert_allclose(back, rho, rtol=0, atol=1e-15)


def test_absorptance_lands_in_the_physical_range():
    """A units error of 1000x would show up here and nowhere else: the
    round trip above is self-consistent whatever the units are."""
    curve = _co2_curve()
    pe = curve.equivalent_pressure(P_PA, 0.013)
    a = float(curve.absorptance(400e-6 * N_AIR, pe))
    assert 0.05 < a < 0.30, a


def test_unreachable_and_invalid_densities_become_nan():
    curve = _co2_curve()
    pe = np.full(4, float(curve.equivalent_pressure(P_PA, 0.013)))
    a = curve.absorptance(np.array([400e-6 * N_AIR, np.nan, -1.0, 1e9]), pe)
    assert np.isfinite(a[0])
    assert np.isnan(a[1:]).all()


def test_curve_that_is_not_monotone_is_refused():
    with pytest.raises(CalibrationError):
        CalibrationCurve(gas="X", coefficients=(100.0, -1e7))
    with pytest.raises(CalibrationError):
        CalibrationCurve(gas="X", coefficients=(-1.0, 2.0))


def test_equivalent_pressure_uses_the_band_coefficient():
    curve = _co2_curve()
    assert float(curve.equivalent_pressure(100_000.0, 0.02)) == pytest.approx(
        100_000.0 * (1 + 0.15 * 0.02))
    # the water band is not broadened by water
    assert float(_h2o_curve().equivalent_pressure(100_000.0, 0.02)) == 100_000.0


# ------------------------------------------------------- the LI-COR parser

LICOR_SNIPPET = (
    "(Calibrate (ZeroCO2 (Val 1.1062)(Date Dec 6 2023 at 17:16:17))"
    "(SpanCO2 (Val 0.9950)(Target 746.7)(Tdensity 29.942)"
    "(Date Dec 6 2023 at 17:17:59))"
    "(MaxRef (CX 39107.6)(WX 50321.5)(Date Sep 27 2024 at 13:43:59)))"
    "(Coef(Current(SerialNo 72H-0638)(Band (A 1.15))"
    "(CO2 (A 9.96994e+01)(B 2.29587e+04)(C 4.13223e+06)(D 8.35128e+07)"
    "(E -1.82959e+10)(XS 0.00055)(Z 7.310e-06)(SD1 5.580e-02))"
    "(H2O (A 5.71765e+03)(B 4.58704e+06)(C -1.09117e+08)(XS -0.00073))"
    "(Pressure (A0 58.689)(A1 15.438))))"
)


def test_licor_config_parses_coefficients_and_dates():
    parsed = parse_licor_config(LICOR_SNIPPET)
    assert parsed["serial_number"] == "72H-0638"
    assert parsed["band_broadening"] == 1.15
    assert parsed["curves"]["CO2"] == list(CO2_COEF)
    assert parsed["curves"]["H2O"] == list(H2O_COEF)
    assert parsed["calibrations"]["ZeroCO2"]["date"].startswith("Dec 6 2023")
    assert parsed["calibrations"]["MaxRef"]["cx"] == 39107.6


def test_licor_parser_stops_at_the_curve_and_ignores_the_rest():
    """XS, Z and SD* are cross-sensitivity and drift-compensation terms the
    instrument has already applied; they are not curve coefficients."""
    curves = curves_from_licor_config(LICOR_SNIPPET)
    assert curves["CO2"].coefficients == CO2_COEF
    assert curves["H2O"].coefficients == H2O_COEF
    assert curves["H2O"].broadened is False


def test_licor_parser_survives_a_config_without_coefficients():
    parsed = parse_licor_config("(Outputs (BW 5))")
    assert parsed["curves"] == {}
    assert parsed["serial_number"] == ""


# --------------------------------------------------------------- anchors

def _anchor_file(tmp_path, rows):
    p = tmp_path / "calibration_checks.csv"
    p.write_text(rows, encoding="utf-8")
    return p


def test_anchor_file_round_trip(tmp_path):
    p = _anchor_file(tmp_path, "\n".join([
        "timestamp,gas,measured,reference,units,cleaning",
        "2024-01-01 00:00,CO2,410.0,400.0,umol/mol,0",
        "2024-02-01 00:00,CO2,470.0,400.0,umol/mol,1",
        "2024-01-01 00:00,H2O,11.5,11.18,mmol/mol,0",
    ]) + "\n")
    rows = read_anchor_file(p)
    assert len(rows) == 3
    co2 = [r for r in rows if r["gas"] == "CO2"]
    assert co2[0]["measured"] == pytest.approx(410e-6)
    assert co2[0]["reference"] == pytest.approx(400e-6)
    assert co2[1]["cleaning"] is True


def test_anchor_file_refuses_missing_units(tmp_path):
    p = _anchor_file(tmp_path, "timestamp,gas,measured,reference\n"
                               "2024-01-01 00:00,CO2,410.0,400.0\n")
    with pytest.raises(DriftError, match="units"):
        read_anchor_file(p)


def test_anchor_file_refuses_missing_columns(tmp_path):
    p = _anchor_file(tmp_path, "timestamp,gas\n2024-01-01 00:00,CO2\n")
    with pytest.raises(DriftError, match="measured"):
        read_anchor_file(p)


def test_offset_column_is_equivalent_to_measured(tmp_path):
    a = read_anchor_file(_anchor_file(
        tmp_path, "timestamp,gas,measured,reference,units\n"
                  "2024-01-01 00:00,CO2,410.0,400.0,umol/mol\n"))
    b = read_anchor_file(_anchor_file(
        tmp_path, "timestamp,gas,offset,reference,units\n"
                  "2024-01-01 00:00,CO2,10.0,400.0,umol/mol\n"))
    assert a[0]["measured"] == pytest.approx(b[0]["measured"])


def test_exact_offset_form_differs_from_eddypro_by_a_over_one_minus_a():
    """EddyPro takes a0 = a_m - a, which holds z/z0 = 1 while the correction
    that consumes it holds z/z0 = 1 - a0. The gap is a/(1-a)."""
    curve = _co2_curve()
    kw = dict(temperature=T_K, pressure=P_PA, h2o_mole_fraction=0.013)
    exact = absorptance_offset(curve, 470e-6, 400e-6, form="exact", **kw)
    eddy = absorptance_offset(curve, 470e-6, 400e-6, form="eddypro", **kw)
    a_true = float(curve.absorptance(
        400e-6 * N_AIR, curve.equivalent_pressure(P_PA, 0.013)))
    assert exact == pytest.approx(eddy / (1.0 - a_true), rel=1e-12)
    assert exact > eddy
    assert 0.10 < (exact - eddy) / exact < 0.20


# ---------------------------------------------------------------- models

def _two_anchors(v0=0.001, v1=0.005, cleaning=False):
    rows = [
        {"timestamp": 0.0, "gas": "CO2", "measured": v0, "reference": 0.0,
         "cleaning": cleaning, "residual": math.nan, "proxy": 100.0},
        {"timestamp": 86400.0, "gas": "CO2", "measured": v1, "reference": 0.0,
         "cleaning": False, "residual": math.nan, "proxy": 50.0},
    ]
    from fluxit.drift import Anchor
    return [Anchor(timestamp=r["timestamp"], gas="CO2",
                   absorptance_offset=r["measured"], cleaning=r["cleaning"],
                   residual=0.0 if r["cleaning"] else math.nan,
                   proxy=r["proxy"]) for r in rows]


def test_linear_model_ramps_between_anchors():
    a = _two_anchors()
    assert offset_at(a, 0.0, model="linear") == pytest.approx(0.001)
    assert offset_at(a, 43200.0, model="linear") == pytest.approx(0.003)
    assert offset_at(a, 86400.0, model="linear") == pytest.approx(0.005)


def test_step_model_holds_the_previous_anchor():
    a = _two_anchors()
    assert offset_at(a, 43200.0, model="step") == pytest.approx(0.001)


def test_nearest_model_picks_the_closer_anchor():
    a = _two_anchors()
    assert offset_at(a, 40000.0, model="nearest") == pytest.approx(0.001)
    assert offset_at(a, 50000.0, model="nearest") == pytest.approx(0.005)


def test_cleaning_resets_the_bias_to_zero():
    a = _two_anchors(cleaning=True)
    # at the anchor the optics have just been cleaned
    assert offset_at(a, 0.0, model="step") == pytest.approx(0.0)
    # and the ramp to the next check starts from zero, not from 0.001
    assert offset_at(a, 43200.0, model="linear") == pytest.approx(0.0025)


def test_proxy_model_interpolates_on_the_proxy_not_on_time():
    a = _two_anchors()
    # proxy runs 100 -> 50; halfway in proxy is 75 regardless of the clock
    assert offset_at(a, 1.0, model="proxy", proxy=75.0) == pytest.approx(0.003)
    assert offset_at(a, 86000.0, model="proxy", proxy=75.0) == pytest.approx(0.003)


def test_proxy_outside_its_endpoints_is_clamped_not_extrapolated():
    a = _two_anchors()
    assert offset_at(a, 1.0, model="proxy", proxy=200.0) == pytest.approx(0.001)
    assert offset_at(a, 1.0, model="proxy", proxy=-5.0) == pytest.approx(0.005)


def test_proxy_model_without_a_proxy_declines_rather_than_guesses():
    a = _two_anchors()
    assert math.isnan(offset_at(a, 1.0, model="proxy", proxy=math.nan))


def test_extrapolation_is_bounded_and_can_be_switched_off():
    a = _two_anchors()
    far = 86400.0 * 100
    assert math.isnan(offset_at(a, far, model="linear",
                                max_extrapolation_days=30))
    assert offset_at(a, 86400.0 * 10, model="linear",
                     max_extrapolation_days=30) == pytest.approx(0.005)
    assert math.isnan(offset_at(a, 86400.0 * 10, model="linear",
                                extrapolate="none"))


def test_unknown_model_is_an_error_not_a_silent_default():
    with pytest.raises(DriftError):
        offset_at(_two_anchors(), 1.0, model="magic")


def test_reference_series_is_low_passed():
    """A drift is slow and an ecosystem is not. The smoothing window is what
    keeps the correction from subtracting the diurnal cycle as if it were
    dirt on a window."""
    t = np.arange(0, 30 * 86400, 1800.0)
    # a real 30 umol/mol diurnal swing on top of a 10 umol/mol drift
    diurnal = 15e-6 * np.sin(2 * np.pi * t / 86400.0)
    drift = 10e-6 * t / t[-1]
    reference = np.full(t.size, 400e-6)
    measured = reference + diurnal + drift

    anchors = anchors_from_reference(
        t, measured, reference, "CO2", _co2_curve(),
        temperature=T_K, pressure=P_PA, smooth_days=7.0)
    assert anchors
    # recovered offsets must track the drift, not the diurnal swing
    recovered = np.array([a.measured - a.reference for a in anchors])
    assert np.nanmax(np.abs(recovered - np.interp(
        [a.timestamp for a in anchors], t, drift))) < 2e-6

    unsmoothed = anchors_from_reference(
        t, measured, reference, "CO2", _co2_curve(),
        temperature=T_K, pressure=P_PA, smooth_days=0.0)
    rec_raw = np.array([a.measured - a.reference for a in unsmoothed])
    assert np.nanmax(np.abs(rec_raw - np.interp(
        [a.timestamp for a in unsmoothed], t, drift))) > 10e-6


# ------------------------------------------------------ the driver, end to end

def _biased_frame(bias_umol=70.0, form="MD", with_h2o=True, seed=3):
    """A frame whose CO2 is what a drifted LI-7200 would have reported."""
    rng = np.random.default_rng(seed)
    curve = _co2_curve()
    w = rng.standard_normal(N) * 0.4
    chi_w = np.full(N, 0.013)
    noise = rng.standard_normal(N)
    # exactly 400 umol/mol in the mean, so the anchor's a0 and the
    # fixture's a0 are the same number rather than the same to O(1/sqrt(N))
    chi_true = (400e-6 + 2e-6 * (noise - noise.mean())
                + 1.5e-6 * (w - w.mean()))
    rho_true = chi_true * N_AIR
    pe = curve.equivalent_pressure(P_PA, chi_w)

    a_true_bar = float(curve.absorptance(float(np.mean(rho_true)),
                                         float(np.mean(pe))))
    a_meas_bar = float(curve.absorptance((400e-6 + bias_umol * 1e-6) * N_AIR,
                                         float(np.mean(pe))))
    a0 = (a_meas_bar - a_true_bar) / (1.0 - a_true_bar)

    a_meas = a0 + (1.0 - a0) * curve.absorptance(rho_true, pe)
    rho_meas = curve.density(a_meas, pe)

    if form == "MD":
        co2_col, co2_val = "CO2_MOLAR_DENSITY@B", rho_meas
    elif form == "MF":
        co2_col, co2_val = "CO2_MOLE_FRACTION@B", rho_meas / N_AIR
    else:
        co2_col, co2_val = "CO2_MIXING_RATIO@B", rho_meas / N_AIR / (1 - chi_w)

    cols = {"W@A": w, co2_col: co2_val,
            "T_CELL@B": np.full(N, T_K - 273.15),
            "PRESS_CELL@B": np.full(N, P_PA / 1000.0)}
    if with_h2o:
        cols["H2O_MOLE_FRACTION@B"] = chi_w
    d = _store_units(pd.DataFrame(cols))
    d.attrs["vid_type_map"] = {c: "gas_analyzer" for c in cols if c.endswith("@B")}
    d.attrs["_slot_timestamp"] = 86400.0 * 15
    return d, co2_col, rho_true, w, a0


#: The analyser's calibration-check file, as its metadata names it
#: ([calibration.B] drift_anchors, fluxit-121): ``checks.csv`` in the test's
#: own directory, which ``_cfg`` writes (and points this at, for the
#: modules that import the two helpers).
_ANCHORS = ""


@pytest.fixture(autouse=True)
def _declared_anchor_path(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_ANCHORS", str(tmp_path / "checks.csv"))


def _md():
    return {
        "instrument.B": {"type": "gas_analyzer", "path_type": "closed"},
        "vid.T_CELL@B": {"source_units": "degC"},
        "vid.PRESS_CELL@B": {"source_units": "kPa"},
        "calibration.B": {
            "serial_number": "72H-0638", "band_broadening": "1.15",
            "CO2": ", ".join(repr(c) for c in CO2_COEF),
            "H2O": ", ".join(repr(c) for c in H2O_COEF),
            "drift_anchors": _ANCHORS,
        },
    }


def _without_anchors(md):
    md["calibration.B"] = {k: v for k, v in md["calibration.B"].items()
                           if k != "drift_anchors"}
    return md


def _cfg(tmp_path, method="fratini14", bias_umol=70.0):
    """The project's method; the anchors it reads are the metadata's
    (``_md``), written here."""
    global _ANCHORS
    p = tmp_path / "checks.csv"
    _ANCHORS = str(p)
    p.write_text("timestamp,gas,measured,reference,units,temperature,pressure,h2o\n"
                 f"1970-01-01 00:00,CO2,{400.0 + bias_umol},400.0,umol/mol,"
                 f"{T_K},{P_PA},13.0\n"
                 f"1970-01-31 00:00,CO2,{400.0 + bias_umol},400.0,umol/mol,"
                 f"{T_K},{P_PA},13.0\n", encoding="utf-8")
    return {"raw.correct_concentration_drift": method}


def test_metadata_declaration_builds_the_curves():
    curves = curves_from_metadata(_md(), "B")
    assert curves["CO2"].coefficients == CO2_COEF
    assert curves["CO2"].serial_number == "72H-0638"
    assert curves["H2O"].broadened is False


def _as_density(values, form, chi_w=0.013):
    """The column back in mol m^-3, whatever form it is reported in."""
    if form == "MD":
        return values
    if form == "MF":
        return values * N_AIR
    return values * (1 - chi_w) * N_AIR


def _samplewise_reference(curve, values, form, a0, chi_w=0.013,
                          n_air=None, pressure=None):
    """Fratini et al. (2014) Eq. (10), sample by sample.

    The engine had this and dropped it (2026-09-13): it is exact only if the
    per-sample state it reconstructs the absorptance from is the analyser's
    real cell state, and where ambient stands in for a cell its extra terms are
    reconstruction noise. It is kept here as the reference the linearised gain
    is measured against -- the same arrangement as `_fit_ar_py` and the
    `_*_pass_py` despiker originals.
    """
    n_air = N_AIR if n_air is None else n_air
    pressure = P_PA if pressure is None else pressure
    if form == "MD":
        rho = np.asarray(values, dtype=float)
    elif form == "MF":
        rho = np.asarray(values, dtype=float) * n_air
    else:
        rho = np.asarray(values, dtype=float) * (1 - chi_w) * n_air

    pe = curve.equivalent_pressure(pressure, chi_w if curve.gas != "H2O" else None)
    a_meas = curve.absorptance(rho, pe)
    a_true = (a_meas - a0) / (1.0 - a0)
    rho_corr = curve.density(a_true, pe)

    if form == "MD":
        return rho_corr
    if form == "MF":
        return rho_corr / n_air
    return rho_corr / n_air / (1 - chi_w)


@pytest.mark.parametrize("form", ["MD", "MF", "MR"])
def test_recovers_the_true_signal(tmp_path, form):
    """The gain method recovers the signal a known bias was applied to. Not
    bit-exact -- it is a linearisation -- but to about a part in 10^7, which
    is what the linearisation costs."""
    d, col, rho_true, w, a0 = _biased_frame(form=form)
    res = SimpleNamespace(raw={})
    rho_biased = _as_density(d[col].to_numpy().copy(), form)
    D.correct_concentration_drift_driver(_cfg(tmp_path), _md(), d, res)

    info = res.raw["drift_correction"][col]
    assert info["a0"] == pytest.approx(a0, rel=1e-9)
    assert info["method"] == "fratini14"

    # 2e-6 measured on the worst sample: the whole cost of linearising about
    # the operating point instead of inverting each sample
    rho_corr = _as_density(d[col].to_numpy(), form)
    np.testing.assert_allclose(rho_corr, rho_true, rtol=5e-6)

    # the flux is recovered, from about 5 % high
    true_cov = np.cov(w, rho_true)[0, 1]
    assert abs(np.cov(w, rho_corr)[0, 1] - true_cov) / abs(true_cov) < 1e-5
    biased_err = (np.cov(w, rho_biased)[0, 1] - true_cov) / true_cov
    assert 0.03 < biased_err < 0.08, biased_err


def test_zero_offset_leaves_the_column_untouched(tmp_path):
    """The round trip through the operating point must be exact, or every
    uncorrected slot drifts a little on its own."""
    d, col, _, _, _ = _biased_frame(bias_umol=0.0)
    original = d[col].to_numpy().copy()
    res = SimpleNamespace(raw={})
    D.correct_concentration_drift_driver(
        _cfg(tmp_path, bias_umol=0.0), _md(), d, res)
    np.testing.assert_array_equal(d[col].to_numpy(), original)


@pytest.mark.parametrize("form", ["MD", "MF", "MR"])
def test_gain_matches_the_dropped_samplewise_reference(tmp_path, form):
    """The gain against the exact inversion, on the same slot.

    Water is constant here, which is the condition under which the two are
    supposed to agree: with water fluctuating they legitimately diverge, by
    ~0.2 % for a density and ~1.5 % for a dry mixing ratio, because the
    equivalent pressure is per-sample in one and a slot mean in the other, and
    because a dry mixing ratio is a nonlinear function of the corrected
    density. That divergence is measured in
    docs/evidence/2026-09-13-drift-gain-only.md, not asserted here.
    """
    d, col, _, w, a0 = _biased_frame(form=form)
    measured = d[col].to_numpy().copy()
    res = SimpleNamespace(raw={})
    D.correct_concentration_drift_driver(_cfg(tmp_path), _md(), d, res)

    reference = _samplewise_reference(_co2_curve(), measured, form, a0)
    engine = d[col].to_numpy()

    ref_cov = np.cov(w, reference)[0, 1]
    eng_cov = np.cov(w, engine)[0, 1]
    # 3.4e-6 measured, worst of the three forms
    assert abs(eng_cov - ref_cov) / abs(ref_cov) < 1e-5, form
    assert np.nanmean(engine) == pytest.approx(np.nanmean(reference), rel=1e-6)


def test_the_gain_is_the_flux_correction_factor(tmp_path):
    """The point of the gain method: the number it reports IS the factor a
    downstream flux would have to be multiplied by."""
    d, col, rho_true, w, _ = _biased_frame()
    biased_cov = np.cov(w, d[col].to_numpy())[0, 1]
    res = SimpleNamespace(raw={})
    D.correct_concentration_drift_driver(
        _cfg(tmp_path, method="fratini14_gain"), _md(), d, res)
    gain = res.raw["drift_correction"][col]["gain"]
    corrected_cov = np.cov(w, d[col].to_numpy())[0, 1]
    assert biased_cov * gain == pytest.approx(corrected_cov, rel=1e-12)
    # a positive bias inflates the measured fluctuations, so the
    # correction shrinks them: the gain is below one
    assert 0.90 < gain < 1.0, gain


def test_flux_error_is_about_a_third_of_the_concentration_error(tmp_path):
    """The paper's headline, reproduced end to end."""
    d, col, rho_true, w, _ = _biased_frame(bias_umol=70.0)
    biased = np.cov(w, d[col].to_numpy())[0, 1]
    true = np.cov(w, rho_true)[0, 1]
    frac_flux = abs(biased - true) / abs(true)
    frac_conc = 70.0 / 400.0
    assert 0.25 < frac_flux / frac_conc < 0.40


def test_offset_method_moves_the_mean_and_leaves_the_flux_alone(tmp_path):
    d, col, rho_true, w, _ = _biased_frame()
    before_cov = np.cov(w, d[col].to_numpy())[0, 1]
    before_mean = float(d[col].mean())
    res = SimpleNamespace(raw={})
    # no curve at all, only the anchors: the offset method must not need one
    md = {**_md(), "calibration.B": {"drift_anchors": _ANCHORS}}
    D.correct_concentration_drift_driver(
        _cfg(tmp_path, method="offset"), md, d, res)
    assert float(d[col].mean()) < before_mean
    assert np.cov(w, d[col].to_numpy())[0, 1] == pytest.approx(before_cov,
                                                               rel=1e-12)
    assert float(d[col].mean()) == pytest.approx(float(np.mean(rho_true)),
                                                 rel=2e-3)


def test_no_anchors_is_an_explicit_error(tmp_path):
    d, col, _, _, _ = _biased_frame()
    res = SimpleNamespace(raw={})
    with pytest.raises(DriftError, match=r"drift_anchors.*\[calibration\.B\]"):
        D.correct_concentration_drift_driver(
            {"raw.correct_concentration_drift": "fratini14"},
            _without_anchors(_md()), d, res)


def test_the_old_pipeline_keys_are_refused_naming_the_metadata_keys(tmp_path):
    """fluxit-121: what describes the drift is station metadata. A project
    that still sets the anchors or their interpolation stops, before the
    failure policy can swallow it, and the sentence says where they went."""
    from fluxit.config import build_syscfg_from_cfg

    d = _biased_frame()[0]
    for key, moved in (("anchors", "drift_anchors"), ("model", "drift_model"),
                       ("offset_form", "drift_offset_form"),
                       ("extrapolate", "drift_extrapolate"),
                       ("max_extrapolation_days", "drift_max_extrapolation_days"),
                       ("proxy", "drift_proxy")):
        cfg = {"raw.correct_concentration_drift": "fratini14",
               "raw.correct_concentration_drift.failure_policy": "skip",
               f"raw.correct_concentration_drift.{key}": "x"}
        with pytest.raises(ValueError, match=rf"\[calibration\.<HANDLE>\] section "
                                             rf"\(correct_concentration_drift\.{key} -> {moved}\)"):
            D.correct_concentration_drift_driver(cfg, _md(), d, SimpleNamespace(raw={}))
        # the same refusal at start-up, whatever the method
        cfg["raw.correct_concentration_drift"] = "none"
        with pytest.raises(ValueError, match=rf"{key} -> {moved}"):
            build_syscfg_from_cfg(cfg, str(tmp_path / "p.ini"))
    # the method and the failure policy stay the project's
    D.correct_concentration_drift_driver(
        {"raw.correct_concentration_drift": "none",
         "raw.correct_concentration_drift.failure_policy": "skip"}, _md(), d,
        SimpleNamespace(raw={}))


def test_each_analyser_reads_its_own_anchors(tmp_path, caplog):
    """The anchors are per analyser ([calibration.<HANDLE>]): one that
    declares none is left as measured, with a warning, while another is
    corrected."""
    d, col, _, _, _ = _biased_frame()
    d["CO2_MOLAR_DENSITY@C"] = d[col].to_numpy()
    d.attrs["vid_type_map"]["CO2_MOLAR_DENSITY@C"] = "gas_analyzer"
    d["T_CELL@C"], d["PRESS_CELL@C"] = d["T_CELL@B"], d["PRESS_CELL@B"]
    _store_units(d)
    original = d["CO2_MOLAR_DENSITY@C"].to_numpy().copy()
    md = _md()
    md.update({"instrument.C": md["instrument.B"], "vid.T_CELL@C": md["vid.T_CELL@B"],
               "vid.PRESS_CELL@C": md["vid.PRESS_CELL@B"],
               "calibration.C": {k: v for k, v in md["calibration.B"].items()
                                 if k != "drift_anchors"}})
    res = SimpleNamespace(raw={})
    with caplog.at_level("WARNING"):
        D.correct_concentration_drift_driver(_cfg(tmp_path), md, d, res)
    assert col in res.raw["drift_correction"]
    np.testing.assert_array_equal(d["CO2_MOLAR_DENSITY@C"].to_numpy(), original)
    assert res.raw["drift_correction_skipped"] == ["C"]
    assert "drift_anchors in [calibration.C]" in caplog.text


def test_the_interpolation_is_the_metadatas(tmp_path):
    """drift_model and the extrapolation are read from the analyser's
    metadata: past the last check, `none` leaves the slot alone and the
    default `hold` corrects it."""
    d, col, _, _, _ = _biased_frame()
    d.attrs["_slot_timestamp"] = 86400.0 * 40          # 9 days after the last check
    held = _md()
    res = SimpleNamespace(raw={})
    D.correct_concentration_drift_driver(_cfg(tmp_path), held, d.copy(), res)
    assert col in res.raw["drift_correction"]
    off = _md()
    off["calibration.B"]["drift_extrapolate"] = "none"
    res = SimpleNamespace(raw={})
    D.correct_concentration_drift_driver(_cfg(tmp_path), off, d.copy(), res)
    assert "drift_correction" not in res.raw
    bad = _md()
    bad["calibration.B"]["drift_model"] = "cubic"
    with pytest.raises(DriftError, match="cubic"):
        D.correct_concentration_drift_driver(_cfg(tmp_path), bad, d.copy(),
                                             SimpleNamespace(raw={}))


def test_missing_calibration_curve_warns_and_leaves_data_untouched(tmp_path, caplog):
    d, col, _, _, _ = _biased_frame()
    original = d[col].to_numpy().copy()
    res = SimpleNamespace(raw={})
    md = {**_md(), "calibration.B": {"drift_anchors": _ANCHORS}}
    with caplog.at_level("WARNING"):
        D.correct_concentration_drift_driver(_cfg(tmp_path), md, d, res)
    np.testing.assert_array_equal(d[col].to_numpy(), original)
    assert "co2app.conf" in caplog.text
    assert res.raw["drift_correction_skipped"] == ["B"]


def test_none_is_the_default_and_touches_nothing():
    d, col, _, _, _ = _biased_frame()
    original = d[col].to_numpy().copy()
    res = SimpleNamespace(raw={})
    D.correct_concentration_drift_driver({}, _md(), d, res)
    np.testing.assert_array_equal(d[col].to_numpy(), original)
    assert "drift_correction" not in res.raw


def test_failure_policy_warn_does_not_abort_the_slot(tmp_path, caplog):
    d, col, _, _, _ = _biased_frame()
    original = d[col].to_numpy().copy()
    res = SimpleNamespace(raw={})
    with caplog.at_level("WARNING"):
        D.correct_concentration_drift_driver(
            {"raw.correct_concentration_drift": "fratini14",
             "raw.correct_concentration_drift.failure_policy": "warn"},
            _without_anchors(_md()), d, res)
    np.testing.assert_array_equal(d[col].to_numpy(), original)
    assert "anchors" in caplog.text


def test_a_slot_outside_the_anchor_window_is_left_alone(tmp_path):
    d, col, _, _, _ = _biased_frame()
    d.attrs["_slot_timestamp"] = 86400.0 * 900        # years after the checks
    original = d[col].to_numpy().copy()
    res = SimpleNamespace(raw={})
    D.correct_concentration_drift_driver(_cfg(tmp_path), _md(), d, res)
    np.testing.assert_array_equal(d[col].to_numpy(), original)


def test_h2o_is_corrected_before_the_gases_that_depend_on_it(tmp_path):
    """H2O enters CO2's equivalent pressure, so it has to be corrected
    first; the driver sorts for that and this pins the ordering."""
    d, col, _, _, _ = _biased_frame()
    d["H2O_MOLE_FRACTION@B"] = 0.013
    p = tmp_path / "both.csv"
    p.write_text("timestamp,gas,measured,reference,units,temperature,pressure\n"
                 f"1970-01-01 00:00,CO2,470.0,400.0,umol/mol,{T_K},{P_PA}\n"
                 f"1970-01-31 00:00,CO2,470.0,400.0,umol/mol,{T_K},{P_PA}\n"
                 f"1970-01-01 00:00,H2O,14.0,13.0,mmol/mol,{T_K},{P_PA}\n"
                 f"1970-01-31 00:00,H2O,14.0,13.0,mmol/mol,{T_K},{P_PA}\n",
                 encoding="utf-8")
    res = SimpleNamespace(raw={})
    md = _md()
    md["calibration.B"]["drift_anchors"] = str(p)
    D.correct_concentration_drift_driver(
        {"raw.correct_concentration_drift": "fratini14"}, md, d, res)
    applied = res.raw["drift_correction"]
    assert "H2O_MOLE_FRACTION@B" in applied and col in applied
    assert float(d["H2O_MOLE_FRACTION@B"].mean()) < 0.013


# ------------------------------------------------- ambient state fallbacks

def test_biomet_supplies_the_state_when_the_raw_stream_has_none(tmp_path):
    """DE-Sor carries no temperature or pressure in the raw EC stream at all;
    ambient state arrives through biomet. Refusing those sites was right but
    unusable, so the chain descends to biomet."""
    d, col, rho_true, w, a0 = _biased_frame()
    d.drop(columns=["T_CELL@B", "PRESS_CELL@B"], inplace=True)
    # biomet values reach a raw step as Pint quantities carrying their unit
    ureg = _build_unit_registry({}, "")
    d.attrs["_biomet_slot"] = {"TA": ureg.Quantity(T_K - 273.15, "degC"),
                               "PA": ureg.Quantity(P_PA / 1000.0, "kPa")}
    res = SimpleNamespace(raw={})
    md = {k: v for k, v in _md().items()
          if k not in ("vid.T_CELL@B", "vid.PRESS_CELL@B")}
    D.correct_concentration_drift_driver(_cfg(tmp_path), md, d, res)
    info = res.raw["drift_correction"][col]
    assert "biomet" in info["state"]
    assert info["a0"] == pytest.approx(a0, rel=1e-9)


def test_barometric_pressure_is_the_last_resort(tmp_path):
    d, col, _, _, _ = _biased_frame()
    d.drop(columns=["T_CELL@B", "PRESS_CELL@B"], inplace=True)
    d["T_SONIC@A"] = T_K          # canonical, as the frame holds it
    _store_units(d)
    d.attrs["sa_handle"] = "A"
    res = SimpleNamespace(raw={})
    md = {k: v for k, v in _md().items()
          if k not in ("vid.T_CELL@B", "vid.PRESS_CELL@B")}
    md["vid.T_SONIC@A"] = {"source_units": "degC"}
    md["Site"] = {"elevation": "40"}
    D.correct_concentration_drift_driver(_cfg(tmp_path), md, d, res)
    info = res.raw["drift_correction"][col]
    assert "sonic T" in info["state"] and "barometric P" in info["state"]


# ------------------------- the ambient TA checked against the sonic (task 081)

#: The sonic temperature whose humidity-corrected value is T_K at the
#: fixture's 13 mmol/mol of water: T_s = T (1 + 0.51 q).
_Q = 0.013 * 18.01528 / (0.013 * 18.01528 + 0.987 * 28.9645)
T_SONIC_K = T_K * (1.0 + 0.51 * _Q)


def _open_path_frame(ta_k=None, *, with_h2o=True, biomet_ta_k=None):
    """An open-path slot with no cell state: the sonic, and a raw TA/PA pair
    or a biomet TA/PA pair. The raw columns hold their canonical units (K,
    Pa) and say so in ``_units_current``, while the metadata declares the
    logger's degC and kPa -- as a real frame does. CO2 as a mole fraction,
    so the temperature taken moves the operating point (a molar density
    reaches the curve without it)."""
    d, col, _, _, _ = _biased_frame(form="MF", with_h2o=with_h2o)
    d.drop(columns=["T_CELL@B", "PRESS_CELL@B"], inplace=True)
    d["T_SONIC@A"] = T_SONIC_K
    d.attrs["sa_handle"] = "A"
    md = {k: v for k, v in _md().items()
          if k not in ("vid.T_CELL@B", "vid.PRESS_CELL@B")}
    md["instrument.B"] = {"type": "gas_analyzer", "path_type": "open"}
    md["vid.T_SONIC@A"] = {"source_units": "degC"}
    if ta_k is not None:
        d["TA"] = ta_k
        d["PA"] = P_PA
        md["vid.TA"] = {"source_units": "degC"}
        md["vid.PA"] = {"source_units": "kPa"}
    _store_units(d)
    if biomet_ta_k is not None:
        ureg = _build_unit_registry({}, "")
        d.attrs["_biomet_slot"] = {"TA": ureg.Quantity(biomet_ta_k - 273.15, "degC"),
                                   "PA": ureg.Quantity(P_PA / 1000.0, "kPa")}
    return d, col, md


def _state_and_gain(tmp_path, d, col, md, **cfg_extra):
    cfg = _cfg(tmp_path)
    cfg.update(cfg_extra)
    res = SimpleNamespace(raw={})
    D.correct_concentration_drift_driver(cfg, md, d, res)
    info = res.raw["drift_correction"][col]
    return info["state"], info["gain"]


def test_the_check_reference_is_the_humidity_corrected_sonic():
    from fluxit.plausibility import humidity_corrected_sonic
    # to the molar masses' rounding: well inside any tolerance
    assert float(humidity_corrected_sonic(T_SONIC_K, 0.013, "MF", P_PA)) == \
        pytest.approx(T_K, abs=1e-3)


def test_a_ta_40_k_below_the_sonic_gives_way_to_the_sonic(tmp_path):
    """San Joaquin's dead probe: the raw TA is passed over, the slot takes the
    sonic, and the gain is the one a slot with no TA at all gets."""
    d, col, md = _open_path_frame(T_K - 40.0)
    state, gain = _state_and_gain(tmp_path, d, col, md)
    assert state == "sonic T (TA implausible)"

    d2, _, md2 = _open_path_frame(T_K - 40.0)
    d2["TA"] = np.nan          # no TA: the sonic, with the same raw PA
    del md2["vid.TA"]
    state2, gain2 = _state_and_gain(tmp_path, d2, col, md2)
    assert state2 == "sonic T"
    assert gain == gain2


def test_a_ta_within_the_tolerance_is_kept(tmp_path):
    d, col, md = _open_path_frame(T_K - 3.0)
    state, gain = _state_and_gain(tmp_path, d, col, md)
    assert state == "ambient"

    d2, _, md2 = _open_path_frame(T_K - 40.0)
    state2, gain2 = _state_and_gain(
        tmp_path, d2, col, md2, **{"onboarding.air_temperature_tolerance": "50"})
    assert state2 == "ambient"
    assert gain2 != gain        # the 40 K is used: the operating point moved


def test_with_the_switch_off_the_ta_is_kept(tmp_path):
    d, col, md = _open_path_frame(T_K - 40.0)
    state, _ = _state_and_gain(
        tmp_path, d, col, md,
        **{"flux_computation.air_temperature_sonic_fallback": "false"})
    assert state == "ambient"


def test_a_slot_without_humidity_is_not_compared(tmp_path):
    d, col, md = _open_path_frame(T_K - 40.0, with_h2o=False)
    state, _ = _state_and_gain(tmp_path, d, col, md)
    assert state == "ambient"


def test_an_implausible_biomet_ta_descends_the_same_way(tmp_path):
    d, col, md = _open_path_frame(biomet_ta_k=T_K - 40.0)
    state, _ = _state_and_gain(tmp_path, d, col, md)
    assert state == "biomet P, sonic T (biomet TA implausible)"

    d2, _, md2 = _open_path_frame(biomet_ta_k=T_K - 2.0)
    state2, _ = _state_and_gain(tmp_path, d2, col, md2)
    assert state2 == "biomet T, biomet P"


def test_a_passed_over_raw_ta_falls_to_a_plausible_biomet_ta(tmp_path):
    d, col, md = _open_path_frame(T_K - 40.0, biomet_ta_k=T_K - 1.0)
    state, _ = _state_and_gain(tmp_path, d, col, md)
    assert state == "biomet T (TA implausible)"


def test_the_cell_is_not_checked(tmp_path):
    d, col, _, _, _ = _biased_frame()
    d["T_SONIC@A"] = T_SONIC_K + 40.0
    _store_units(d)
    d.attrs["sa_handle"] = "A"
    md = _md()
    md["vid.T_SONIC@A"] = {"source_units": "degC"}
    state, _ = _state_and_gain(tmp_path, d, col, md)
    assert state == "cell"


def test_no_state_anywhere_names_every_rung_it_tried(tmp_path):
    d, col, _, _, _ = _biased_frame()
    d.drop(columns=["T_CELL@B", "PRESS_CELL@B"], inplace=True)
    res = SimpleNamespace(raw={})
    md = {k: v for k, v in _md().items()
          if k not in ("vid.T_CELL@B", "vid.PRESS_CELL@B")}
    with pytest.raises(DriftError, match="biomet"):
        D.correct_concentration_drift_driver(_cfg(tmp_path), md, d, res)


# ------------------------------- the state in the frame's own units (task 085)

def test_canonical_ambient_columns_are_read_in_the_frames_unit(tmp_path):
    """TA, PA and the sonic reach the step in K and Pa, with the metadata
    still declaring the logger's degC and kPa. Converting them again from
    source_units read San Joaquin's 246.6 K TA as 519.8 K and its PA as
    1.0e8 Pa; read in the frame's unit they are what they are, and the gain
    is the one a frame with unit harmonisation off (the columns still in
    degC and kPa, no ``_units_current``) gets."""
    d, col, md = _open_path_frame(T_K - 3.0)
    cfg = _cfg(tmp_path)
    assert np.allclose(D._series_si(cfg, md, d, "TA", "K"), T_K - 3.0)
    assert np.allclose(D._series_si(cfg, md, d, "PA", "Pa"), P_PA)
    assert np.allclose(D._series_si(cfg, md, d, "T_SONIC@A", "K"), T_SONIC_K)
    t, p, word = D._cell_state(cfg, md, d, SimpleNamespace(raw={}), "B", "open")
    assert word == "ambient"
    assert np.allclose(t, T_K - 3.0) and np.allclose(p, P_PA)
    state, gain = _state_and_gain(tmp_path, d, col, md)

    raw, _, md_raw = _open_path_frame(T_K - 3.0)
    raw["TA"] -= 273.15
    raw["PA"] /= 1000.0
    raw["T_SONIC@A"] -= 273.15
    del raw.attrs["_units_current"]
    state_raw, gain_raw = _state_and_gain(tmp_path, raw, col, md_raw)
    assert state == state_raw == "ambient"
    assert gain == pytest.approx(gain_raw, rel=1e-12)


def test_a_column_without_a_current_unit_is_converted_from_its_source_unit(tmp_path):
    """The cell's T and P are not in the variables taxonomy, so a store frame
    holds them as logged and lists no unit for them: their ``source_units``
    is the unit. A frame from ingest lists that same unit, with the same
    result."""
    d, _, _, _, _ = _biased_frame()
    cfg, md = _cfg(tmp_path), _md()
    assert "T_CELL@B" not in d.attrs["_units_current"]
    assert np.allclose(D._series_si(cfg, md, d, "T_CELL@B", "K"), T_K)
    assert np.allclose(D._series_si(cfg, md, d, "PRESS_CELL@B", "Pa"), P_PA)
    d.attrs["_units_current"].update({"T_CELL@B": "degC", "PRESS_CELL@B": "kPa"})
    assert np.allclose(D._series_si(cfg, md, d, "T_CELL@B", "K"), T_K)
    assert np.allclose(D._series_si(cfg, md, d, "PRESS_CELL@B", "Pa"), P_PA)
    # and a column with neither has no unit, so no state
    del md["vid.T_CELL@B"]
    del d.attrs["_units_current"]["T_CELL@B"]
    assert D._series_si(cfg, md, d, "T_CELL@B", "K") is None


_BENCH_SJ = (testdata.bench()
             / "csi-tob1" / "data" / "san-joaquin")
_SJ_FILE = "TOB1_San_Joaquin.Time_Series_2026_04_27_0000.dat"


@pytest.mark.skipif(not (_BENCH_SJ / _SJ_FILE).is_file(),
                    reason=f"the test bench is absent: {_BENCH_SJ}")
def test_san_joaquin_gain_with_the_state_read_once(tmp_path, monkeypatch):
    """San Joaquin's first two hours onboarded, each slot read back as
    ``process`` reads it, through the drift step with fratini14, a synthetic
    LI-7200 curve and anchors 70 umol/mol high (fluxit-081's bench). Its
    dead TA probe is still passed over for the sonic, and with PA read as
    the 87 kPa it is the gain is the 0.957 fluxit-081 computed by hand, not
    the 1.0156 the twice-converted 1.0e8 Pa gave."""
    from fluxit import run as fluxit_run
    from fluxit import tob1
    from fluxit.io import load_window_from_store
    from fluxit.store import Store

    f = _BENCH_SJ / _SJ_FILE
    cmap = {"Ux": ("U@A", "m/s"), "Uy": ("V@A", "m/s"), "Uz": ("W@A", "m/s"),
            "T_SONIC": ("T_SONIC@A", "degC"),
            "H2O_density": ("H2O_MOLAR_DENSITY@A", "g/m^3"),
            "CO2_density": ("CO2_MOLAR_DENSITY@A", "mg/m^3"),
            "TA_1_1_1": ("TA@A", "degC"), "PA": ("PA@A", "kPa")}
    names = [cmap.get(c, ("IGNORE",))[0] for c in tob1.read_header(f).column_names]
    vids = "".join(f"[vid.{v}]\nsource_units = {u}\n\n" for v, u in cmap.values())
    first = tob1.read_tob1(f)[0]
    start = (pd.Timestamp("1990-01-01")
             + pd.Timedelta(seconds=int(first["SECONDS"].iloc[0]))).ceil("30min")
    end = start + pd.Timedelta(hours=2)
    calib = ("[calibration.A]\nserial_number = SYNTH\nband_broadening = 1.15\n"
             f"CO2 = {', '.join(repr(c) for c in CO2_COEF)}\n"
             f"H2O = {', '.join(repr(c) for c in H2O_COEF)}\n\n")
    (tmp_path / "metadata.ini").write_text(
        "[Site]\nname = bench\nlatitude = 41.766\nlongitude = -111.855\n"
        "elevation = 1356\ncanopy_height = 0.5\nsampling_frequency = 10\n"
        "utc_offset = -07:00\ninput_timestamp = local_standard\n"
        "input_timestamp_reference = start\n\n"
        "[instrument.A]\nmodel = irgason\ntype = integrated\nheight = 3.0\n"
        "north_offset = 0.0\nwformat = uvw\nga_path_width = 1.0\n"
        f"ga_response_time = 1.0\n\n{calib}"
        f"[profile.p]\nseparator = comma\nheader_rows = 5\ncolumns = {', '.join(names)}\n"
        f"expected_cols = {len(names)}\n\n{vids}"
        "[metadata.defaults]\nprofile_id = p\n", encoding="utf-8")
    anchors = tmp_path / "checks.csv"
    anchors.write_text(
        "timestamp,gas,measured,reference,units,temperature,pressure,h2o\n"
        "2026-04-01 00:00,CO2,470.0,400.0,umol/mol,293.15,87000,13.0\n"
        "2026-05-31 00:00,CO2,470.0,400.0,umol/mol,293.15,87000,13.0\n",
        encoding="utf-8")
    (tmp_path / "out").mkdir()
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = CSI\nversion = 0.0.1\nfile_name_template = any.dat\n\n"
        f"[metadata]\nbase_file = {tmp_path / 'metadata.ini'}\n\n"
        f"[io]\nraw_data_dir = {_BENCH_SJ}\nglob_pattern = {_SJ_FILE}\n"
        f"output_dir = {tmp_path / 'out'}\nstore_dir = {tmp_path / 'store'}\n\n"
        f"[onboarding]\nstart_date = {start:%Y-%m-%d %H:%M}\n"
        f"end_date = {end:%Y-%m-%d %H:%M}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "--project-settings", str(ini)])
    fluxit_run.main()

    md = {"instrument.A": {"type": "integrated"},
          "calibration.A": {"serial_number": "SYNTH", "band_broadening": "1.15",
                            "CO2": ", ".join(map(repr, CO2_COEF)),
                            "H2O": ", ".join(map(repr, H2O_COEF)),
                            "drift_anchors": str(anchors)},
          "vid.TA@A": {"source_units": "degC"}, "vid.T_SONIC@A": {"source_units": "degC"},
          # an elevation the barometer's ~101.7 kPa is plausible at (task 086)
          "vid.PA@A": {"source_units": "kPa"}, "Site": {"elevation": "100"}}
    cfg = {"raw.correct_concentration_drift": "fratini14"}
    first_utc = Store.open_for_reading(tmp_path / "store").manifest.file_index[0].first_chunk_utc
    t0 = (int(first_utc) // 1800) * 1800
    gains = []
    for k in range(5):
        d = load_window_from_store(tmp_path / "store", t0 + 1800 * k, 1800, md)
        if d.empty:
            continue
        d.attrs.update(sa_handle="A", _slot_timestamp=float(t0 + 1800 * k))
        res = SimpleNamespace(raw={})
        D.correct_concentration_drift_driver(cfg, md, d, res)
        info = res.raw["drift_correction"]["CO2_MOLAR_DENSITY@A"]
        assert info["state"] == "sonic T (TA implausible)"
        gains.append(info["gain"])
    assert len(gains) >= 3
    assert gains == pytest.approx([0.957] * len(gains), abs=2e-3)


def test_offset_does_not_touch_the_covariance_in_any_form():
    """The one thing `offset` promises. It was broken for MIXING_RATIO: the
    round trip through density divided by the per-sample (1 - chi_w), so the
    subtracted amount tracked water and therefore w, and the method moved the
    flux by 0.7 %. The fixtures above hold water constant, which is exactly
    why they could not see it -- so this one lets water fluctuate, correlated
    with w."""
    import pathlib
    import tempfile

    rng = np.random.default_rng(7)
    w = rng.standard_normal(N) * 0.4
    chi_w = 0.013 + 5e-4 * rng.standard_normal(N) + 3e-4 * w
    chi_c = 400e-6 + 2e-6 * rng.standard_normal(N) + 1.5e-6 * w

    tmp = pathlib.Path(tempfile.mkdtemp())
    anchors = tmp / "a.csv"
    anchors.write_text(
        "timestamp,gas,measured,reference,units,temperature,pressure,h2o\n"
        f"1970-01-01 00:00,CO2,440.0,400.0,umol/mol,{T_K},{P_PA},13\n"
        f"1970-01-31 00:00,CO2,440.0,400.0,umol/mol,{T_K},{P_PA},13\n",
        encoding="utf-8")
    cfg = {"raw.correct_concentration_drift": "offset"}

    for form, col, values in (
            ("MR", "CO2_MIXING_RATIO@B", chi_c / (1 - chi_w)),
            ("MF", "CO2_MOLE_FRACTION@B", chi_c),
            ("MD", "CO2_MOLAR_DENSITY@B", chi_c * N_AIR)):
        d = _store_units(pd.DataFrame({
            "W@A": w, col: values.copy(),
            "H2O_MIXING_RATIO@B": chi_w / (1 - chi_w),
            "T_CELL@B": np.full(N, T_K - 273.15),
            "PRESS_CELL@B": np.full(N, P_PA / 1000.0)}))
        d.attrs["vid_type_map"] = {c: "gas_analyzer" for c in d.columns
                                   if c.endswith("@B")}
        d.attrs["_slot_timestamp"] = 86400.0 * 15
        md = {"instrument.B": {"type": "gas_analyzer", "path_type": "closed"},
              "vid.T_CELL@B": {"source_units": "degC"},
              "vid.PRESS_CELL@B": {"source_units": "kPa"},
              "calibration.B": {"drift_anchors": str(anchors)}}

        before = np.cov(w, values)[0, 1]
        res = SimpleNamespace(raw={})
        D.correct_concentration_drift_driver(cfg, md, d, res)
        after = np.cov(w, d[col].to_numpy())[0, 1]

        shift = values - d[col].to_numpy()
        assert np.std(shift) < 1e-18, (form, np.std(shift))
        assert abs(after - before) / abs(before) < 1e-12, (form, after, before)
        assert float(np.mean(shift)) > 0


def test_gain_is_the_exact_flux_factor_with_fluctuating_water():
    """`fratini14_gain` makes exactly one claim -- corrected flux = g x
    uncorrected flux. It was failing by 1.7 % for a mixing ratio in wet
    conditions, because applying the gain in density space and converting
    every sample back divides by the per-sample n_air*(1 - chi_w), and water
    correlates with w. The earlier fixtures held water constant, which is why
    they could not see it."""
    import pathlib
    import tempfile

    tmp = pathlib.Path(tempfile.mkdtemp())
    anchors = tmp / "a.csv"
    anchors.write_text(
        "timestamp,gas,measured,reference,units,temperature,pressure,h2o\n"
        f"1970-01-01 00:00,CO2,470.0,400.0,umol/mol,{T_K},{P_PA},13\n"
        f"1970-01-31 00:00,CO2,470.0,400.0,umol/mol,{T_K},{P_PA},13\n",
        encoding="utf-8")
    cfg = {"raw.correct_concentration_drift": "fratini14_gain"}
    md = _md()
    md["calibration.B"]["drift_anchors"] = str(anchors)

    rng = np.random.default_rng(11)
    w = rng.standard_normal(N) * 0.4
    chi_w = 0.013 + 8e-4 * rng.standard_normal(N) + 6e-4 * w   # wet, and with w
    chi_c = 400e-6 + 2e-6 * rng.standard_normal(N) + 1.5e-6 * w

    for col, values in (("CO2_MOLAR_DENSITY@B", chi_c * N_AIR),
                        ("CO2_MOLE_FRACTION@B", chi_c),
                        ("CO2_MIXING_RATIO@B", chi_c / (1 - chi_w))):
        d = _store_units(pd.DataFrame({
            "W@A": w, col: values.copy(),
            "H2O_MIXING_RATIO@B": chi_w / (1 - chi_w),
            "T_CELL@B": np.full(N, T_K - 273.15),
            "PRESS_CELL@B": np.full(N, P_PA / 1000.0)}))
        d.attrs["vid_type_map"] = {c: "gas_analyzer" for c in d.columns
                                   if c.endswith("@B")}
        d.attrs["_slot_timestamp"] = 86400.0 * 15

        before = np.cov(w, values)[0, 1]
        res = SimpleNamespace(raw={})
        D.correct_concentration_drift_driver(cfg, md, d, res)
        gain = res.raw["drift_correction"][col]["gain"]
        after = np.cov(w, d[col].to_numpy())[0, 1]
        assert before * gain == pytest.approx(after, rel=1e-11), col
        assert 0.90 < gain < 1.0, (col, gain)


def test_the_old_method_name_still_works(tmp_path):
    """`fratini14_gain` named the linearised form while a sample-wise
    `fratini14` also existed. It is now just `fratini14`; the old name stays
    an alias so configs written against the first day's docs still run."""
    out = {}
    for name in ("fratini14", "fratini14_gain"):
        d, col, _, w, _ = _biased_frame()
        res = SimpleNamespace(raw={})
        D.correct_concentration_drift_driver(
            _cfg(tmp_path, method=name), _md(), d, res)
        info = res.raw["drift_correction"][col]
        assert info["method"] == "fratini14"
        out[name] = (info["gain"], np.cov(w, d[col].to_numpy())[0, 1])
    assert out["fratini14"] == out["fratini14_gain"]


# ------------------- the ambient TA follows the day's verdict (task 086)

def _checks(**ta):
    return {"_slot_air_checks": {"ta": ta}}


def test_a_day_that_follows_keeps_a_raw_ta_the_slot_check_would_pass_over(tmp_path):
    d, col, md = _open_path_frame(T_K - 40.0)
    state, _ = _state_and_gain(tmp_path, d, col, md, **_checks(**{"ec:TA": "follows"}))
    assert state == "ambient"


def test_a_day_for_the_sonic_passes_over_a_raw_ta_within_the_tolerance(tmp_path):
    d, col, md = _open_path_frame(T_K - 1.0)
    state, _ = _state_and_gain(tmp_path, d, col, md, **_checks(**{"ec:TA": "far"}))
    assert state == "sonic T (TA implausible)"


def test_the_biomet_ta_follows_its_own_day_verdict(tmp_path):
    d, col, md = _open_path_frame(biomet_ta_k=T_K - 1.0)
    state, _ = _state_and_gain(tmp_path, d, col, md,
                               **_checks(**{"biomet:TA": "confirmed"}))
    assert state == "biomet P, sonic T (biomet TA implausible)"
    d, col, md = _open_path_frame(biomet_ta_k=T_K - 40.0)
    state, _ = _state_and_gain(tmp_path, d, col, md, **_checks(**{"biomet:TA": "close"}))
    assert state == "biomet T, biomet P"


def test_an_ambient_pa_implausible_at_the_site_s_elevation_is_missing(tmp_path):
    d, col, md = _open_path_frame(T_K)
    md["Site"] = {"elevation": "40"}
    state, _ = _state_and_gain(tmp_path, d, col, md)
    assert state == "ambient"
    md["Site"] = {"elevation": "3000"}          # ~70 kPa: the frame's PA is 30 % off
    state, _ = _state_and_gain(tmp_path, d, col, md)
    assert "barometric P" in state


def test_a_short_day_is_the_slot_check(tmp_path):
    d, col, md = _open_path_frame(T_K - 40.0)
    state, _ = _state_and_gain(tmp_path, d, col, md, **_checks(**{"ec:TA": "short"}))
    assert state == "sonic T (TA implausible)"

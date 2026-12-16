"""The spectral assessment's two run-log lines in plain words (fluxit-206).

A UI's run dialog shows fluxit's lines; the fc(RH) model used to read
``fc = exp(0.0000·x² + 0.0000·x + -0.3111)`` and a lone class "1 classes
fitted".
"""
from __future__ import annotations

import math

from fluxit.steps.flux.spectral_assessment import (
    FcRhModel,
    classes_fitted,
    describe_fc_rh,
)


def test_a_flat_model_is_one_cut_off_for_every_humidity():
    m = FcRhModel(0.0, 0.0, -0.3111, rh_scale="percent")
    said = describe_fc_rh("h2o", m)
    assert said == f"H2O cut-off frequency: {math.exp(-0.3111):.3g} Hz, one cut-off for every humidity"
    assert "exp" not in said


def test_the_eddypro_constant_fallback_is_flat_too():
    # The 'fraction' constant fallback is exp(1e-15·x² + 1e-15·x + C).
    m = FcRhModel(1e-15, 1e-15, math.log(0.4), rh_scale="fraction")
    assert describe_fc_rh("H2O", m) == "H2O cut-off frequency: 0.4 Hz, one cut-off for every humidity"


def test_a_sloped_model_is_said_at_fifty_seventy_and_ninety_percent():
    m = FcRhModel(-0.0002, -0.01, 1.0, rh_scale="percent")
    want = ", ".join(f"{m.eval(rh):.3g} Hz at {rh} %" for rh in (50, 70, 90))
    assert describe_fc_rh("h2o", m) == f"H2O cut-off frequency by relative humidity: {want}"


def test_a_fraction_model_is_evaluated_in_its_own_convention():
    m = FcRhModel(-1.0, -2.0, 1.0, rh_scale="fraction")
    said = describe_fc_rh("nh3", m)
    assert said.startswith("NH3 cut-off frequency by relative humidity: ")
    assert f"{math.exp(-0.25 - 1.0 + 1.0):.3g} Hz at 50 %" in said


def test_classes_fitted_agrees_with_its_number():
    assert classes_fitted(1) == "1 class fitted"
    assert classes_fitted(0) == "0 classes fitted"
    assert classes_fitted(7) == "7 classes fitted"

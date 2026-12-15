"""An open-path analyser's flux, and everything derived from it, uses its
molar density.

The mixing ratio and mole fraction an open-path analyser may also log are
derived inside the instrument and are not flux-grade unless the user declares
them so (``instrument.<h>.allow_openpath_mr``). The covariance selection kept
that rule. The random uncertainty, the flux QC, the spectral assessment's
column map, the record counts and an inherited time lag each picked the
mixing ratio first, and a missing ``path_type`` made an open path closed even
though the registry knows it. A molar-density flux whose WPL inputs were
missing was published uncorrected.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.constants import RU
from fluxit.instruments import (FLUX_FORMS_ANY, FLUX_FORMS_OPEN_PATH,
                                flux_form_order, gas_path_type)

_COLS = ["U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MIXING_RATIO@B",
         "CO2_MOLAR_DENSITY@B", "H2O_MIXING_RATIO@B", "H2O_MOLAR_DENSITY@B"]


def _md(path_type=None, allow=None, model="li7500ds", columns=_COLS):
    block = {"type": "gas_analyzer", "model": model}
    if path_type is not None:
        block["path_type"] = path_type
    if allow is not None:
        block["allow_openpath_mr"] = allow
    return {"instrument.A": {"type": "anemometer", "model": "csat3b"},
            "instrument.B": block,
            "profile.p": {"columns": ", ".join(columns)}}


def _frame():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.standard_normal((600, len(_COLS))), columns=_COLS)
    d.attrs["vid_type_map"] = {c: ("gas_analyzer" if c.endswith("@B") else "anemometer")
                               for c in _COLS}
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}
    return d


def test_path_type_comes_from_the_metadata_else_the_registry():
    assert gas_path_type(_md("closed"), "B") == "closed"
    assert gas_path_type(_md(), "B") == "open"              # li7500ds, registry
    assert gas_path_type(_md(model="li7200"), "B") == "closed"
    assert gas_path_type(_md(model="custom"), "B") == ""


@pytest.mark.parametrize("path, allow, expected", [
    ("open", None, FLUX_FORMS_OPEN_PATH),
    ("open", "true", FLUX_FORMS_ANY),
    ("closed", None, FLUX_FORMS_ANY),
    (None, None, FLUX_FORMS_OPEN_PATH),        # the registry says open
])
def test_flux_form_order(path, allow, expected):
    assert flux_form_order(_md(path, allow), "B") == expected


def test_covariances_use_the_density_without_a_declared_path_type():
    from fluxit.steps.stats.statistics import _select_covariance_columns
    d = _frame()
    cov_cols, _w = _select_covariance_columns(d, _md(), list(d.columns))
    assert "CO2_MOLAR_DENSITY@B" in cov_cols
    assert "CO2_MIXING_RATIO@B" not in cov_cols


def test_random_uncertainty_follows_the_flux_column_and_its_units():
    from fluxit.output_fluxnet import derive_random_uncertainty
    from fluxit.steps.flux.random_uncertainty import _resolve_targets

    targets = {name: (col, form) for name, col, form in _resolve_targets(_frame(), _md())}
    assert targets["FC"] == ("CO2_MOLAR_DENSITY@B", "MD")
    assert targets["FH2O"] == ("H2O_MOLAR_DENSITY@B", "MD")

    out = {"PA_USED": 101325.0, "TA_USED": 293.15, "VAPOR_PARTIAL_PRESSURE": 1500.0,
           "rand_uncer.cov.FC": 2e-7, "rand_uncer.form.FC": "MD",
           "rand_uncer.cov.FH2O": 1e-7, "rand_uncer.form.FH2O": "MF"}
    ru = derive_random_uncertainty(out)
    assert ru["FC_RANDUNC_HF"] == pytest.approx(2e-7)       # already mol m-2 s-1
    assert ru["FH2O_RANDUNC_HF"] == pytest.approx(1e-7 * 101325.0 / (RU * 293.15))


def test_flux_qc_uses_the_density():
    from fluxit.steps.raw.qc_tests._common import flux_pairs
    d = _frame()
    assert flux_pairs({}, d, _md())["FC"] == [("W@A", "CO2_MOLAR_DENSITY@B")]
    # Without metadata the old preference stands.
    assert flux_pairs({}, d)["FC"] == [("W@A", "CO2_MIXING_RATIO@B")]


def test_spectral_column_map_uses_the_density():
    from fluxit.run import _build_column_map
    md = _md()
    base_meta = {"instruments": {k: v for k, v in md.items() if k.startswith("instrument.")},
                 "vids": {f"vid.{c}": {} for c in _COLS},
                 "flat": {}}
    column_map = _build_column_map({}, base_meta)
    assert column_map["cov_w_co2"] == "cov_w_CO2_MOLAR_DENSITY@B"
    assert column_map["path_type_co2"] == "open"


def test_record_counts_come_from_the_density():
    from fluxit.output_fluxnet import derive_sample_counts
    out = {"CO2_MIXING_RATIO_COUNT": 36000, "CO2_MIXING_RATIO_MISSING": 0,
           "CO2_MOLAR_DENSITY_COUNT": 36000, "CO2_MOLAR_DENSITY_MISSING": 120}
    assert derive_sample_counts(out, 1800, 20.0, _md())["CO2_NR"] == 35880
    assert derive_sample_counts(out, 1800, 20.0, None)["CO2_NR"] == 36000


def test_an_inherited_lag_comes_from_the_donors_flux_column():
    from fluxit.steps.raw.compensate_timelag import _apply_inheritance, _LagDecision
    md = _md(columns=_COLS + ["CH4_MOLAR_DENSITY@B"])
    decisions = {
        "CO2_MOLAR_DENSITY@B": _LagDecision("CO2_MOLAR_DENSITY@B", 9, "covmax", 0.0, 0, -18, 18, 9),
        "CO2_MIXING_RATIO@B": _LagDecision("CO2_MIXING_RATIO@B", 5, "covmax", 0.0, 0, -18, 18, 5),
        "CH4_MOLAR_DENSITY@B": _LagDecision("CH4_MOLAR_DENSITY@B", 0, "covmax", 0.0, 0, -18, 18, 0),
    }
    _apply_inheritance(decisions, "CO2", 0.0, np.zeros(10), _frame(), 10.0, False, md)
    assert decisions["CH4_MOLAR_DENSITY@B"].lag == 9
    assert decisions["CH4_MOLAR_DENSITY@B"].donor == "CO2_MOLAR_DENSITY@B"


def test_a_density_flux_without_its_wpl_inputs_is_not_published():
    from fluxit.run import _final_fx_value
    from fluxit.steps.flux.fluxes import _matter_wpl
    entry = {"raw": {"measure_type": "MD", "path_type": "open", "allow_openpath_mr": False,
                     "raw": 1e-6, "raw_scf": 1e-6}}
    matter = {"CO2_MOLAR_DENSITY@B": entry}
    td = {"TA": 293.15, "RHO_CP": 1200.0, "RHO_DRY": 41.0, "SIGMA": 0.01, "RHO_W": 0.01}
    _matter_wpl(matter, td, {"CO2_MOLAR_DENSITY@B": 0.016}, {}, "wpl")
    assert entry["wpl"]["refused"]
    assert _final_fx_value(entry) is None


def test_validation_warns_about_an_open_path_without_densities():
    from fluxit.metadata_validation import validate_metadata
    md = _md("open", columns=["U@A", "V@A", "W@A", "T_SONIC@A",
                              "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"])
    found = {(f.code, f.level) for f in validate_metadata(md).findings}
    assert ("open-path-no-molar-density", "warning") in found
    allowed = _md("open", allow="true", columns=["U@A", "CO2_MIXING_RATIO@B"])
    assert "open-path-no-molar-density" not in {f.code for f in validate_metadata(allowed).findings}


def test_validation_warns_when_no_path_type_can_be_resolved():
    from fluxit.metadata_validation import validate_metadata
    codes = {f.code for f in validate_metadata(_md(model="custom")).findings}
    assert "gas-analyzer-path-type-unknown" in codes

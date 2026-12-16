"""Water vapour on an open path is fitted as CO2 is, in one class (fluxit-254).

The in-situ spectral assessment split every sorbing species into RH classes
and fitted a cut-off against RH across them. The humidity dependence is the
gas held and released by the walls of a tube, a filter and a cell: an open
path has none, and its water vapour is attenuated by the path, the separation
and the response time alone, as CO2 is (Grey, 25 Nov: "open path water vapor
behaves like any other gas"). So a sorbing species is split into RH classes
only on a closed path (``spectral_assessment.rh_classed``), and the
per-half-hour correction reads an open path's H2O from its one class.

Runs on the synthetic site of ``test_planar_fit_e2e.py`` twice: its LI-7200
(closed path) as it is, and the same data declared as an LI-7500A's (open
path, its mixing ratios declared flux-grade).
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from test_planar_fit_e2e import _DIRECTIONS, _MD, _slot_csv

from fluxit import run as fluxit_run
from fluxit.steps.flux.spectral_assessment import (
    GasEntry,
    SpectralAssessmentConfig,
    TFParams,
    rh_classed,
)
from fluxit.steps.flux.spectral_corrections import _get_fratini_fc

_CLOSED_B = "model = LI-7200\npath_type = closed\n"
_OPEN_B = "model = li7500a\npath_type = open\nallow_openpath_mr = true\n"


def _site(tmp, path: str) -> dict:
    raw, out = tmp / "raw", tmp / "out"
    raw.mkdir()
    out.mkdir()
    md = tmp / "metadata.ini"
    assert _CLOSED_B in _MD
    md.write_text(_MD if path == "closed" else _MD.replace(_CLOSED_B, _OPEN_B),
                  encoding="utf-8")
    store_dir = tmp / "store"
    ini = tmp / "project.ini"
    ini.write_text(
        "[project]\nid = H2O\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[flux_computation]\ncorrect_spectral_attenuations = in_situ\n\n"
        "[flux_computation.correct_spectral_attenuations.in_situ]\n"
        "skip_qc = true\nmin_samples_per_class = 3\ntf_source = psa\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030", "20250101_0100",
                               "20250101_0130", "20250101_0200", "20250101_0230")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, speed=1.5 + 0.5 * i,
                  direction_deg=_DIRECTIONS[i])

    def cli(*argv):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
            fluxit_run.main()

    cli("onboard", "ec")
    cli("reduce")
    cli("assess", "spectral-attenuations", "--name", "fit")
    cli("process")
    fit = json.loads((store_dir / "ec" / "assessment" / "1800" / "fit"
                      / "spectral_assessment.json").read_text(encoding="utf-8"))
    (csv,) = out.glob("*output.csv")
    return {"fit": fit, "output": pd.read_csv(csv, low_memory=False)}


@pytest.fixture(scope="module")
def stations(tmp_path_factory):
    return {p: _site(tmp_path_factory.mktemp(f"h2o_{p}"), p) for p in ("open", "closed")}


def test_only_a_sorbing_gas_on_a_closed_path_is_rh_classed():
    assert rh_classed("h2o", "closed")
    assert rh_classed("h2o", "")              # undeclared: a closed path
    assert rh_classed("nh3", "Closed")
    assert not rh_classed("h2o", "open")
    assert not rh_classed("h2o", " Open ")
    assert not rh_classed("co2", "closed")
    assert not rh_classed("ch4", "open")


def test_an_open_path_s_h2o_is_fitted_in_co2_s_one_class(stations):
    fit = stations["open"]["fit"]
    assert set(fit["tf_params"]["h2o"]) == set(fit["tf_params"]["co2"]) == {"0"}
    assert "h2o" not in (fit.get("sorbing_fc_models") or {})
    assert "h2o" not in (fit.get("pooled_classes") or {})


def test_a_closed_path_s_h2o_keeps_its_rh_classes(stations):
    fit = stations["closed"]["fit"]
    assert set(fit["tf_params"]["co2"]) == {"0"}
    h2o = set(fit["tf_params"]["h2o"])
    assert h2o and h2o <= {str(b) for b in SpectralAssessmentConfig().rh_bins}


def test_an_open_path_s_le_is_corrected_from_its_one_fit(stations):
    """The correction finds the open path's H2O cut-off in its one class: no
    half-hour is left uncorrected for want of an fc(RH) model. (The site is
    noise, whose fit finds no roll-off: the factor is then the analytic one,
    ``test_no_rolloff_analytic.py``.)"""
    df = stations["open"]["output"]
    ok = df[df["status"] == "ok"]
    assert len(ok) == 6
    assert set(ok["LE_SCF_PATH"]) <= {"direct", "ibrom", "moncrieff97"}
    assert not ok["LE_SCF_PATH_REASON"].isin(["no_fc", "no_assessment"]).any()
    assert (pd.to_numeric(ok["LE_SCF"], errors="coerce") >= 1.0).all()


def _assessment(tf_params: dict, sorbing_fc_models=None):
    return SimpleNamespace(classification_mode="static", config=SpectralAssessmentConfig(),
                           tf_params=tf_params, sorbing_fc_models=sorbing_fc_models,
                           h2o_fc_model=None, pooled_classes=None)


def test_the_half_hour_reads_an_h2o_fitted_in_one_class_from_that_class():
    tp = TFParams(fc=1.7, Fn=1.0, tf_model="iir")
    md = {"_slot_epoch_utc": 1735689600}
    a = _assessment({("h2o", 0): tp})
    assert _get_fratini_fc("h2o", md, {}, a, cfg={}, bm={"RH": 60.0},
                           rh_classes=False) == (1.7, tp)
    # Read as a closed path's, the same assessment holds no fc(RH) model.
    assert _get_fratini_fc("h2o", md, {}, a, cfg={}, bm={"RH": 60.0},
                           rh_classes=True) == (None, None)


def test_the_gas_entry_says_whether_the_fit_is_rh_classed():
    assert GasEntry("h2o", rh_classed("h2o", "open")) == GasEntry("h2o", False)

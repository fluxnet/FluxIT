"""ET, the evapotranspiration EddyPro writes, was not written.

ET_UNCORR, ET_STAGE1, ET_RANDUNC_HF, ET_SCF and SET_SINGLE were; the corrected
ET itself was not, so a consumer's ET column stayed blank.
"""
from __future__ import annotations

import pandas as pd
import pytest

# The site and CLI harness of the store column-type tests: an open-path
# analyser with H2O, so a run has a water flux to write ET from.
from test_store_column_types import _cli, _project, _site

from fluxit.aggregates import SonicResults
from fluxit.constants import MW, RHO_WATER
from fluxit.run import _flatten_sa_results
from fluxit.variables_taxonomy import get_var_type

_FH2O = 2.5e-3                                                # mol/m²/s
_ET = _FH2O * MW["H2O"] / RHO_WATER * 3600.0 * 1000.0         # mm/h


def test_et_is_the_water_flux_as_a_depth():
    out: dict = {}
    _flatten_sa_results("A", SonicResults(anemometer_id="A",
                                          raw={"FH2O": _FH2O, "LAMBDA": 2.45e6}),
                        {}, out)
    assert out["ET"] == pytest.approx(_ET, rel=1e-12)
    assert out["LE"] == pytest.approx(_FH2O * MW["H2O"] * 2.45e6, rel=1e-12)


def test_et_needs_no_latent_heat():
    out: dict = {}
    _flatten_sa_results("A", SonicResults(anemometer_id="A", raw={"FH2O": _FH2O}),
                        {}, out)
    assert "LE" not in out
    assert out["ET"] == pytest.approx(_ET, rel=1e-12)


def test_et_against_eddypros_factor():
    # EddyPro: ET [mm/h] = FH2O [mmol/m²/s] * 0.0648 (h2o_to_ET, water at
    # 1000 kg/m³, truncated). FluxIT takes 997 kg/m³, as ET_UNCORR and
    # SET_SINGLE already did: 0.4 % more.
    assert _ET / (_FH2O * 1e3 * 0.0648) == pytest.approx(1.0038, abs=5e-4)


def test_et_is_typed_like_its_variants():
    assert get_var_type("ET") == "et_flux" == get_var_type("ET_UNCORR")


def test_a_run_writes_et(tmp_path, monkeypatch):
    raw, md = _site(tmp_path, "separate")
    out = tmp_path / "out"
    out.mkdir()
    ini = tmp_path / "project.ini"
    _project(ini, md, raw, out, None, "none")
    _cli(monkeypatch, "--project-settings", str(ini))
    df = pd.read_csv(out / "fluxit__TYPES__output.csv")
    assert (df["status"] == "ok").all()
    assert df["ET"].notna().all()
    # Unit-free: ET follows the water flux exactly as ET_UNCORR does.
    ratio = (df["ET"] / df["ET_UNCORR"]) / (df["FH2O"] / df["FH2O_UNCORR"])
    assert ratio.to_numpy() == pytest.approx(1.0, rel=1e-9)

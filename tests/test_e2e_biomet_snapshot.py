"""The biomet snapshot's output, checked under pytest when it exists.

``tests/e2e/configs/bedor_biomet`` runs FluxIT with the biomet on, from the
ICOS L2 Meteo CSV ``ep2fluxit --biomet-data`` writes for BE-Dor's EddyPro
biomet file. The batch runner leaves its output under the e2e root; this
test applies ``tests/e2e/e2e_check_biomet.py`` to it -- the biomet means are
in the output under their FLUXNET names and TA_USED / PA_USED / RH_USED are
the biomet's on every ok slot -- and is skipped where the workspace or the
source is absent, like the TOB1 corpus smoke test.
"""
from __future__ import annotations

import pathlib
import sys

import pytest
import testdata

E2E_ROOT = testdata.path("e2e", "bedor_biomet")
WORKSPACE = E2E_ROOT / "batch_runs" / "bedor_biomet"
SOURCE = E2E_ROOT / "be-dor" / "biomet" / "meteo_be-dor_L2.csv"


@pytest.mark.skipif(not (WORKSPACE / "out_fluxit").exists() or not SOURCE.exists(),
                    reason="bedor_biomet batch output or its ICOS L2 source not present")
def test_the_biomet_snapshot_output_carries_the_biomet_and_uses_it():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "e2e"))
    from e2e_check_biomet import check

    rep = check(WORKSPACE, SOURCE)
    assert not rep.failures, rep.render()
    assert rep.n_ok > 0
    for var in ("TA", "PA", "RH"):
        assert rep.used_from_biomet[var] == rep.n_ok, rep.render()
        assert rep.matches_source[var] == rep.n_ok, rep.render()

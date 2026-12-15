"""The ITC QC test (Foken & Wichura 1996) runs on its own preliminary u*
and stability, and parameterises the models on (z - d)/L."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.raw.qc_tests import itc


def _slot(seed=0, n=18000):
    rng = np.random.default_rng(seed)
    w = 0.3 * rng.standard_normal(n)
    u = 3.0 + 0.8 * rng.standard_normal(n) - 0.6 * w      # downward momentum flux
    v = 0.6 * rng.standard_normal(n)
    t = 290.0 + 0.2 * rng.standard_normal(n) + 0.3 * w     # upward heat flux
    d = pd.DataFrame({"U@A": u, "V@A": v, "W@A": w, "T_SONIC@A": t})
    d.attrs["sa_handle"] = "A"
    return d


def _md(z=10.0, disp=0.0):
    ctx = SimpleNamespace(latitude=45.0, z={"A": z}, d=disp)
    return {"_slot_ctx": ctx}


def _run(d, md):
    res = SimpleNamespace(raw={})
    itc.run({}, md, d, res)
    return res.raw


def test_itc_runs_without_a_downstream_ustar():
    raw = _run(_slot(), _md())
    for k in ("qc.itc.w", "qc.itc.u", "qc.itc.t"):
        assert k in raw and np.isfinite(raw[k])


def test_itc_uses_z_minus_d():
    d = _slot()
    # same run, z = 10 m with d = 6 m must equal z = 4 m with d = 0
    with_d = _run(d, _md(z=10.0, disp=6.0))
    no_d = _run(d, _md(z=4.0, disp=0.0))
    for k in ("qc.itc.w", "qc.itc.u", "qc.itc.t"):
        assert with_d[k] == pytest.approx(no_d[k], rel=1e-12)
    # and differs from ignoring d
    ignoring = _run(d, _md(z=10.0, disp=0.0))
    assert ignoring["qc.itc.t"] != pytest.approx(with_d["qc.itc.t"], rel=1e-6)


def test_itc_skips_when_z_minus_d_is_not_positive(caplog):
    with caplog.at_level("WARNING", logger="fluxit"):
        raw = _run(_slot(), _md(z=5.0, disp=5.0))
    assert "qc.itc.w" not in raw
    assert "z - d" in caplog.text

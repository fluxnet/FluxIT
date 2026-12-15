"""No gas or pressure column of the reduction is the last of its name
(fluxit-118).

Two analysers measuring one form store ``CO2_MIXING_RATIO@B`` and
``CO2_MIXING_RATIO@C``. The reduction keyed its columns by name, last wins,
so only ``@C`` got a ``cov_w_`` (the spectral assessment asks for the first
analyser's) and the classing RH took ``@C``'s H2O and the last ``PA``. The
rule is fluxit-116's for the sonic: the column the project uses --
thermodynamics' primary H2O analyser, the sonic's own pressure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fluxit.onboard_products import _add_covariances
from fluxit.reduce import _build_vid_map, _find_special_cols

_COLS = ["CO2_MIXING_RATIO@B", "CO2_MIXING_RATIO@C", "H2O_MIXING_RATIO@B",
         "H2O_MIXING_RATIO@C", "PA@A", "PA@B", "T_SONIC@A", "U@A", "V@A", "W@A"]


def _frame(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    w = rng.standard_normal(n)
    data = {c: rng.standard_normal(n) for c in _COLS}
    data["W@A"] = w
    data["CO2_MIXING_RATIO@B"] = 400e-6 + 2e-6 * w + 1e-7 * rng.standard_normal(n)
    data["CO2_MIXING_RATIO@C"] = 400e-6 - 3e-6 * w + 1e-7 * rng.standard_normal(n)
    d = pd.DataFrame(data)[_COLS]
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}
    return d


def _md(b_path: str = "closed", c_path: str = "closed") -> dict:
    return {"instrument.A": {"type": "anemometer", "id": "sonic"},
            "instrument.B": {"type": "gas_analyzer", "id": "li7200", "path_type": b_path},
            "instrument.C": {"type": "gas_analyzer", "id": "li7000", "path_type": c_path}}


def test_every_analysers_gas_is_paired_with_w():
    d = _frame()
    vid_map = _build_vid_map(d)
    assert vid_map["CO2_MIXING_RATIO"] == "CO2_MIXING_RATIO@C"    # by name: the last
    arrays = {c: d[c].to_numpy(dtype=float) for c in d.columns}
    row: dict = {}
    _add_covariances(arrays, row, vid_map)
    w = arrays["W@A"] - arrays["W@A"].mean()
    for col, sign in (("CO2_MIXING_RATIO@B", 1), ("CO2_MIXING_RATIO@C", -1)):
        s = arrays[col] - arrays[col].mean()
        np.testing.assert_allclose(row[f"cov_w_{col}"], np.mean(w * s), rtol=1e-12)
        assert np.sign(row[f"cov_w_{col}"]) == sign
        assert f"var_{col}" in row
    assert "cov_w_H2O_MIXING_RATIO@B" in row and "cov_w_T_SONIC@A" in row


def test_the_classing_rh_takes_the_primary_analysers_h2o_and_the_sonics_pressure():
    d = _frame()
    vid_map = _build_vid_map(d)
    # by name alone: the last of each
    assert _find_special_cols(vid_map) == ("T_SONIC@A", "PA@B", "H2O_MIXING_RATIO@C")
    t_col, p_col, h2o_col = _find_special_cols(vid_map, d, _md())
    assert (t_col, p_col, h2o_col) == ("T_SONIC@A", "PA@A", "H2O_MIXING_RATIO@B")


def test_the_closed_path_analyser_is_the_primary_h2o():
    d = _frame()
    _, _, h2o_col = _find_special_cols(_build_vid_map(d), d, _md(b_path="open"))
    assert h2o_col == "H2O_MIXING_RATIO@C"


def test_without_the_sonics_own_pressure_the_first():
    d = _frame().drop(columns=["PA@A"])
    d["PA@C"] = 1.0
    _, p_col, _ = _find_special_cols(_build_vid_map(d), d, _md())
    assert p_col == "PA@B"


def test_a_preferred_form_of_the_primary_beats_another_analysers():
    """The primary analyser's own H2O in its preferred form, before a
    preferred form of another analyser: its mole fraction over C's
    mixing ratio."""
    d = _frame().rename(columns={"H2O_MIXING_RATIO@B": "H2O_MOLE_FRACTION@B"})
    _, _, h2o_col = _find_special_cols(_build_vid_map(d), d, _md())
    assert h2o_col == "H2O_MOLE_FRACTION@B"

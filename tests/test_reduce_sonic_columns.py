"""The reduction's wind and sonic temperature are the anemometer's (fluxit-116).

LI-COR's ``.metadata`` declares an LI-7200's Aux 1-4 analog inputs as u, v,
w, ts on the analyser (bench ghg-week, Kronenhof), so the store holds
``U@B`` ... ``T_SONIC@B`` beside the sonic's ``@A``, sorted. The summary
took its W and T_SONIC by name alone, the last column of that name: the
analyser's flat inputs. Every w'T' was then about zero and the spectral
assessment rejected every slot ``low_H``.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from test_planar_fit_e2e import _MD, _slot_csv  # tests/ is on sys.path

from fluxit import run as fluxit_run
from fluxit.reduce import _build_vid_map
from fluxit.store import Store


def test_the_vid_map_takes_the_sonics_wind_over_a_later_namesake():
    cols = ["CO2_MIXING_RATIO@B", "T_SONIC@A", "T_SONIC@B", "U@A", "U@B", "V@A", "V@B",
            "W@A", "W@B"]
    d = pd.DataFrame(np.zeros((3, len(cols))), columns=cols)
    assert _build_vid_map(d)["W"] == "W@B"          # by name alone: the last one
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}
    vid_map = _build_vid_map(d)
    assert {k: vid_map[k] for k in ("U", "V", "W", "T_SONIC")} == \
        {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"}
    assert vid_map["CO2_MIXING_RATIO"] == "CO2_MIXING_RATIO@B"


_AUX_MD = _MD.replace(
    "columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B\n"
    "expected_cols = 6",
    "columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B, "
    "U@B, V@B, W@B, T_SONIC@B\nexpected_cols = 10",
).replace("[metadata.defaults]",
          "[vid.U@B]\nsource_units = m/s\n\n[vid.V@B]\nsource_units = m/s\n\n"
          "[vid.W@B]\nsource_units = m/s\n\n[vid.T_SONIC@B]\nsource_units = K\n\n"
          "[metadata.defaults]")


def _summary(tmp_path, md_text: str, aux: bool) -> pd.DataFrame:
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(parents=True)
    out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(md_text, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = AUX\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n[units]\nenabled = true\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030", "20250101_0100")):
        path = raw / f"{stamp}_test.csv"
        _slot_csv(path, seed=i + 1, speed=2.0 + 0.5 * i, direction_deg=30.0 * (i + 1))
        if aux:
            # The analyser's Aux 1-4: near-constant, as Kronenhof's are.
            rng = np.random.default_rng(100 + i)
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(
                f"{line},{0.003 + 1e-4 * rng.standard_normal():.6g},"
                f"{0.039 + 1e-4 * rng.standard_normal():.6g},"
                f"{-0.005 + 1e-4 * rng.standard_normal():.6g},"
                f"{288.155 + 1e-3 * rng.standard_normal():.6g}"
                for line in lines) + "\n", encoding="utf-8")
    for argv in (("onboard", "ec"), ("reduce",)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
            fluxit_run.main()
    path = Store.open(store_dir).reduction_dir_for(1800) / "summary.parquet"
    return pq.read_table(str(path)).to_pandas()


def test_an_analysers_aux_wind_columns_leave_the_summary_the_sonics(tmp_path):
    plain = _summary(tmp_path / "plain", _MD, aux=False)
    with_aux = _summary(tmp_path / "aux", _AUX_MD, aux=True)
    assert "cov_w_T_SONIC@B" not in with_aux.columns
    assert "var_W@B" not in with_aux.columns
    for col in ("cov_w_T_SONIC@A", "cov_w_CO2_MIXING_RATIO@B", "cov_w_H2O_MIXING_RATIO@B",
                "var_W@A", "friction_velocity", "stability"):
        np.testing.assert_allclose(with_aux[col].to_numpy(dtype=float),
                                   plain[col].to_numpy(dtype=float), rtol=1e-12, err_msg=col)
    assert (with_aux["cov_w_T_SONIC@A"].abs() > 1e-4).all()

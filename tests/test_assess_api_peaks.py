"""``assess_api.peaks`` (fluxit-114, DESIGN.md D26): per gas, the narrow
peaks the reduction stored, over the half-hours the spectral assessment
keeps, grouped by frequency with the share carrying each, and the
full-resolution spectrum of the half-hour with the strongest, recomputed
from the store by the reduction's own code.

Six slots of the synthetic site of ``test_planar_fit_e2e.py``; CO2 carries a
2.5 Hz line in four of them, H2O none.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest
from test_planar_fit_e2e import _DIRECTIONS, _MD, _slot_csv

from fluxit import assess_api
from fluxit import run as fluxit_run
from fluxit.config import load_project_settings

LINE_HZ = 2.5
WITH_LINE = (0, 1, 3, 4)
STAMPS = ("20250101_0000", "20250101_0030", "20250101_0100", "20250101_0130",
          "20250101_0200", "20250101_0230")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("assess_api_peaks")
    raw, out = tmp / "raw", tmp / "out"
    raw.mkdir(); out.mkdir()
    md = tmp / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp / "store"
    ini = tmp / "project.ini"
    ini.write_text(
        "[project]\nid = PEAKS\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[flux_computation]\ncorrect_spectral_attenuations = in_situ\n\n"
        "[flux_computation.correct_spectral_attenuations.in_situ]\n"
        # Noise keeps no cospectral sign: power spectra (fluxit-189's default
        # is the cospectra).
        "skip_qc = true\nmin_samples_per_class = 3\ntf_source = psa\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(STAMPS):
        path = raw / f"{stamp}_test.csv"
        _slot_csv(path, seed=i + 1, speed=1.5 + 0.5 * i, direction_deg=_DIRECTIONS[i])
        if i in WITH_LINE:
            data = np.loadtxt(path, delimiter=",")
            t = np.arange(data.shape[0]) / 10.0
            data[:, 4] += 10e-6 * np.sin(2 * np.pi * LINE_HZ * t + i)
            path.write_text("\n".join(",".join(f"{v:.8g}" for v in r) for r in data)
                            + "\n", encoding="utf-8")

    for argv in (("onboard", "ec"), ("reduce",)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
            fluxit_run.main()
    return {"store": store_dir, "settings": load_project_settings(str(ini))}


@pytest.fixture(scope="module")
def result(site):
    loaded = assess_api.load(site["store"], 1800)
    fit = assess_api.spectral(loaded, site["settings"])
    return loaded, fit, assess_api.peaks(loaded, site["settings"])


def test_the_line_is_one_group_carried_by_the_kept_half_hours_that_have_it(result):
    loaded, fit, pk = result
    co2 = pk.per_gas["co2"]
    kept = fit.per_gas["co2"]["slots"]["reason"] == ""
    starts = [int(t) for t in loaded.row_ts]
    line_ts = {starts[i] for i in WITH_LINE}
    kept_with_line = sum(1 for i, t in enumerate(starts) if kept[i] and t in line_ts)
    assert kept_with_line >= 3, "the synthetic selection should keep most slots"
    assert co2["kept"] == int(kept.sum()) and co2["searched"] == len(starts)
    [group] = co2["groups"]
    assert group["f"] == pytest.approx(LINE_HZ, abs=pk.df_hz / 2)
    assert group["n"] == kept_with_line
    assert co2["kept_searched"] == co2["kept"]
    assert group["share"] == pytest.approx(kept_with_line / co2["kept_searched"])
    assert group["n_all"] == len(WITH_LINE)
    assert group["t_max"] in line_ts
    assert pk.per_gas["h2o"]["groups"] == []
    assert pk.per_gas["h2o"]["spectrum"] is None


def test_the_panels_spectrum_is_the_reductions_own(result):
    loaded, _fit, pk = result
    co2 = pk.per_gas["co2"]
    s = co2["spectrum"]
    assert s is not None, co2["spectrum_error"]
    assert s["t"] == co2["strongest"]["t"]
    assert s["f"].shape == s["psd"].shape == s["background"].shape
    assert s["f"][1] - s["f"][0] == pytest.approx(pk.df_hz)
    # Recomputed from the store, the search finds what the reduction stored.
    row = loaded.rows[list(loaded.row_ts).index(s["t"])]
    col = co2["column"]
    np.testing.assert_allclose(s["peaks"]["f"], row[f"PKF_{col}"], rtol=1e-9)
    np.testing.assert_allclose(s["peaks"]["height"], row[f"PKH_{col}"], rtol=1e-9)
    assert co2["strongest"]["height"] == pytest.approx(max(row[f"PKH_{col}"]))


def test_a_spectral_fit_on_other_settings_is_not_reused(site, result):
    loaded, _fit, _pk = result
    other = {**site["settings"], "period.start": "2025-01-01", "period.end": "2025-01-01"}
    pk = assess_api.peaks(loaded, other, spectrum=False)
    assert loaded.last[assess_api.SPECTRAL].settings == pk.settings
    assert pk.per_gas["co2"]["spectrum"] is None

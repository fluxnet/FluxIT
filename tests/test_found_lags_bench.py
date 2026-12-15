"""The view's found lags on the bench's csi-week and ghg-week (fluxit-224).

One day of each set, onboarded and reduced with fluxit's defaults (the
reduction's second pass searches the window the time-lag assessment found):
for every pair of w and a gas the reduction shifted, the view's
``found_lags`` equal the summary's ``timelag_actual_<gas>`` over the
half-hours drawn, and none lies outside its half-hour's searched window
unless ``timelag_method_<gas>`` says it fell back. csi-week's gases are
logged as densities (an open path); ghg-week's LI-7200 logs mixing ratios and
densities, its Aux inputs ignored as task 222's proof does. Skipped where
the bench is absent.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.visualization import (
    ViewRequest,
    available_periods,
    read_products,
    read_view,
)

_BENCH = testdata.bench()
_CSI = _BENCH / "csi-week"
_GHG = _BENCH / "ghg-week"
_AUX = ("U@B", "V@B", "W@B", "T_SONIC@B")

pytestmark = pytest.mark.skipif(
    not ((_CSI / "meta").is_dir() and (_GHG / "data").is_dir()),
    reason=f"the test bench is absent: {_BENCH} lacks csi-week or ghg-week")


def _run(*argv: str) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["python", *argv])
        fluxit_run.main()


def _write_ini(keys: dict[str, str], path: Path) -> Path:
    sections: dict[str, list[str]] = {}
    for k, v in keys.items():
        section, key = k.split(".", 1)
        value = "\n    ".join(map(str, v)) if isinstance(v, list) else str(v)
        sections.setdefault(section, []).append(f"{key} = {value}")
    path.write_text("".join(f"[{s}]\n" + "\n".join(lines) + "\n\n" for s, lines in sections.items()),
                    encoding="utf-8")
    return path


def _csi_keys(root: Path) -> dict:
    from fluxit.ep2fluxit.cli import RunOptions
    from fluxit.ep2fluxit.cli import run as ep2fluxit
    from fluxit.identify import identify
    r = identify([_CSI])
    (raw,) = r.groups["raw"]
    (base,) = r.groups["base_metadata"]
    (bio,) = r.groups["biomet"]
    res = ep2fluxit(RunOptions(metadata=Path(base.files[0]), out_dir=root / "md", force=True))
    (md,) = [p for p in res.written if p.suffix == ".ini"]
    return {"project.id": "CSI224", "project.file_name_template": raw.ini["project.file_name_template"],
            "metadata.base_file": str(md), "io.raw_data_dir": raw.ini["io.raw_data_dir"],
            "onboarding.start_date": "2023-05-01 00:00", "onboarding.end_date": "2023-05-02 00:00",
            **bio.ini, "biomet.data_files": str(_CSI / "meta" / "biomet.csv"),
            "biomet.columns": "TA = Air_TempC_Avg [degC], RH [percent]"}


def _ghg_keys(root: Path) -> dict:
    from fluxit.identify import identify
    subprocess.run([sys.executable, "-m", "fluxit.build_metadata_timeline", "--from-ghg", str(_GHG / "data"),
                    "--out-dir", str(root / "md"), "--id", "KH"], capture_output=True, text=True, check=True)
    lines = []
    for ln in (root / "md" / "metadata_KH.ini").read_text(encoding="utf-8").splitlines(keepends=True):
        if ln.startswith("columns = "):
            head, body = ln.split("=", 1)
            cols = ["IGNORE" if c.strip() in _AUX else c.strip() for c in body.split(",")]
            ln = head + "= " + ", ".join(cols) + "\n"
        lines.append(ln)
    md = root / "md" / "metadata.ini"
    md.write_text("".join(lines), encoding="utf-8")
    r = identify([_GHG])
    (raw,) = r.groups["raw"]
    (bio,) = r.groups["biomet"]
    return {"project.id": "GHG224", "metadata.base_file": str(md), "io.raw_data_dir": raw.ini["io.raw_data_dir"],
            "onboarding.start_date": "2025-04-05 00:00", "onboarding.end_date": "2025-04-06 00:00", **bio.ini}


def _reduced(root: Path, keys: dict) -> Path:
    keys = {**keys, "metadata.validation": "warn", "io.output_dir": str(root / "out"),
            "io.store_dir": str(root / "store"), "runtime.num_workers": "2"}
    ini = _write_ini(keys, root / "project.ini")
    _run("onboard", "--project-settings", str(ini))
    _run("reduce", "--project-settings", str(ini))
    return root / "store"


@pytest.fixture(scope="module")
def csi(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("csi224")
    return _reduced(root, _csi_keys(root))


@pytest.fixture(scope="module")
def ghg(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ghg224")
    return _reduced(root, _ghg_keys(root))


def _check(store: Path, gas: str, columns: tuple[str, str]) -> None:
    periods = available_periods(store)
    view = read_view(store, ViewRequest(columns, periods, lag_window=10.0, trace_mode="means"))
    found = view.found_lags
    # csi-week's first day has a CCF for 21 of its 48 half-hours.
    assert found is not None and found.gas == gas and len(found.lags) >= 12
    summary = read_products(store, "summary", (f"timelag_actual_{gas}", f"timelag_method_{gas}"), found.periods)
    stamps = (pd.to_datetime(summary["timestamp"], utc=True) - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    by_stamp = dict(zip(stamps.astype(int), pd.to_numeric(summary[f"timelag_actual_{gas}"]), strict=True))
    assert list(found.lags) == [by_stamp[t] for t in found.periods]
    methods = dict(zip(stamps.astype(int), summary[f"timelag_method_{gas}"].astype(str), strict=True))
    assert list(found.methods) == [methods[t] for t in found.periods]
    lag, lo, hi = (np.asarray(v, float) for v in (found.lags, found.lows, found.highs))
    inside = (lag >= lo - 1e-9) & (lag <= hi + 1e-9)
    assert np.all(inside | np.asarray(found.fell_back)), "a found lag outside its window that is no default"
    assert found.window and found.window[0] < found.window[1]
    assert view.ccf_peaks_outside is not None and len(view.ccf_peak_lags) >= len(found.lags)


@pytest.mark.parametrize("gas", ["CO2_MOLAR_DENSITY@B", "H2O_MOLAR_DENSITY@B"])
def test_csi_week_found_lags_are_the_summarys(csi, gas):
    _check(csi, gas, ("W@A", gas))


@pytest.mark.parametrize("gas", ["CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B", "CO2_MOLAR_DENSITY@B"])
def test_ghg_week_found_lags_are_the_summarys(ghg, gas):
    _check(ghg, gas, (gas, "W@A"))

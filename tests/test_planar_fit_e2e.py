"""The planar fit through the store: onboard -> reduce -> assess -> process.

Proves the plumbing, not the science (``test_planar_fit.py`` does that):
the reduction carries the pre-rotation run means, ``assess planar-fit``
fits and writes the assessment from them, ``process`` fits its own when
the tilt method asks for it and the station's default does not serve
(kept as a new ``run-...`` assessment, fluxit-170), and the rotation angles
reach the output.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.store import Store, saved_assessments

_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
canopy_height = 1.0
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = LI-7200
path_type = closed

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B
expected_cols = 6

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[vid.CO2_MIXING_RATIO@B]
source_units = mol/mol

[vid.H2O_MIXING_RATIO@B]
source_units = mol/mol

[metadata.defaults]
profile_id = v1
"""

# A sonic pitched by 2 degrees: the true wind (w = 0) shows a mean w of
# about -u * tan(2 deg) in the sonic frame. Six runs from six directions,
# so the plane's cross-wind slope is determined.
_PITCH_DEG = 2.0
_DIRECTIONS = (30.0, 60.0, 120.0, 150.0, 210.0, 240.0)


def _slot_csv(path, seed=0, n_rows=600, speed=2.0, direction_deg=0.0):
    """One run: true wind FROM ``direction_deg`` (fluxit's convention, +u
    north and +v west), zero true mean w, seen by the pitched sonic. The
    runs must span directions or the plane's cross-wind slope has nothing
    to fix it (Wilczak's own requirement of 90 degrees or more)."""
    rng = np.random.default_rng(seed)
    theta = np.radians(direction_deg)
    u_t = -speed * np.cos(theta) + 0.4 * rng.standard_normal(n_rows)
    v_t = speed * np.sin(theta) + 0.1 * rng.standard_normal(n_rows)
    w_t = 0.2 * rng.standard_normal(n_rows)
    b = np.radians(_PITCH_DEG)
    # R_y(beta)^T applied to the true vector: what a sonic pitched by beta reads
    u = np.cos(b) * u_t + np.sin(b) * w_t
    w = -np.sin(b) * u_t + np.cos(b) * w_t
    cols = [u, v_t, w,
            290.0 + 0.3 * rng.standard_normal(n_rows),
            400e-6 + 5e-6 * rng.standard_normal(n_rows),
            10e-3 + 0.5e-3 * rng.standard_normal(n_rows)]
    path.write_text("\n".join(
        ",".join(f"{c[i]:.6g}" for c in cols) for i in range(n_rows)
    ) + "\n", encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = PF\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[raw]\ncorrect_anemometer_tilt = planar_fit\n\n"
        "[raw.correct_anemometer_tilt.planar_fit]\nmin_slots = 3\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")

    for i, stamp in enumerate(("20250101_0000", "20250101_0030",
                               "20250101_0100", "20250101_0130",
                               "20250101_0200", "20250101_0230")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, speed=1.5 + 0.5 * i,
                  direction_deg=_DIRECTIONS[i])

    def cli(*argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    return {"tmp": tmp_path, "store": store_dir, "out": out, "cli": cli}


def _planes_runs_fitted(site, slot_seconds=1800) -> list:
    """The planar-fit files the runs fitted and kept as assessments of
    their own (``run-...``, fluxit-170), in the order of their names."""
    return [s.kinds["planar_fit"]["file"]
            for s in saved_assessments(Store.open(site["store"]), slot_seconds)
            if s.made_by == "run" and "planar_fit" in s.kinds]


def _output(site) -> pd.DataFrame:
    (path,) = site["out"].glob("fluxit__PF__output.csv")
    df = pd.read_csv(path)
    # a units row may follow the header
    for col in ("ROT_PITCH", "ROT_ROLL", "ROT_YAW"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["ROT_PITCH"])


def test_the_reduction_carries_the_pre_rotation_wind(site):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    summary = pd.read_parquet(Store(site["store"]).reduction_dir_for(1800) / "summary.parquet")
    for col in ("wind_u_unrot", "wind_v_unrot", "wind_w_unrot"):
        assert col in summary.columns
        assert summary[col].notna().all()
    # a pitch about y leaves v alone: the sonic reads w = -u * tan(2 deg)
    ratio = summary["wind_w_unrot"] / summary["wind_u_unrot"]
    assert np.allclose(ratio, -np.tan(np.radians(_PITCH_DEG)), atol=0.02)
    # the direction is geographic: the CSAT3 family's 180-degree axis
    # convention (instruments.ini) is applied by adjust_anemometer_coordinates
    wd = summary.sort_values("timestamp")["wind_direction"].to_numpy()
    assert np.allclose(wd, [(d + 180.0) % 360.0 for d in _DIRECTIONS], atol=1.5)


def test_assess_planar_fit_writes_the_planes(site, capsys):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    site["cli"]("assess", "planar-fit", "--name", "planes")
    path = Store(site["store"]).planar_fit_path_for(1800, "planes")
    assert path.is_file()
    doc = json.loads(path.read_text(encoding="utf-8"))
    (period,) = doc["periods"]
    (sector,) = period["sectors"]
    assert sector["fit"] is not None and sector["fit"]["n"] == 6
    assert sector["fit"]["beta_deg"] == pytest.approx(_PITCH_DEG, abs=0.3)
    assert abs(sector["fit"]["alpha_deg"]) < 0.5
    assert "Planar-Fit Assessment Summary" in capsys.readouterr().out


def test_process_fits_the_planes_itself_and_reports_the_angles(site):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    # Onboarding left the station's default planar fit, at the default
    # settings (fluxit-164); the project's differ (min_slots), so process
    # fits the planes with its own and keeps them as a new assessment of
    # its own, leaving the default as it is (fluxit-170).
    from fluxit.store import read_assessment_record
    path = Store(site["store"]).planar_fit_path_for(1800)
    assert read_assessment_record(path.parent)["kinds"]["planar_fit"]["settings"] == \
        {"time.slot_minutes": "30"}
    default = path.read_bytes()
    site["cli"]("process")
    assert path.read_bytes() == default
    (own,) = _planes_runs_fitted(site)
    assert "raw.correct_anemometer_tilt.planar_fit.min_slots" in \
        read_assessment_record(own.parent)["kinds"]["planar_fit"]["settings"], \
        "process must run the assessment when the tilt method needs it"

    df = _output(site)
    assert len(df) == 6
    assert np.allclose(df["ROT_PITCH"], _PITCH_DEG, atol=0.3)
    assert (df["ROT_ROLL"].abs() < 0.5).all()
    assert "ROTATION_PLANAR_FIT_SECTOR" in df.columns or "ROT_YAW" in df.columns


def test_the_residual_mean_w_reaches_the_output_with_its_yardstick(site):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    site["cli"]("process")
    df = _output(site)
    resid = pd.to_numeric(df["ROTATION_PLANAR_FIT_W_RESIDUAL"])
    rmse = pd.to_numeric(df["ROTATION_PLANAR_FIT_RMSE"])

    # the plane took the tilt out: what is left is far below the sonic-frame
    # mean w (-u tan 2 deg, 5 to 14 cm/s here) and of the size of the scatter
    assert (resid.abs() < 0.2 * pd.to_numeric(df["W_UNROT"]).abs().max()).all()
    assert (resid.abs() < 3.0 * rmse).all()
    # nothing after the rotation moves the mean of w, so the generic mean
    # column carries the same number
    assert np.allclose(resid, pd.to_numeric(df["W"]), atol=1e-9)
    # the yardstick is the sector's, as the assessment the run fitted has it
    (own,) = _planes_runs_fitted(site)
    doc = json.loads(own.read_text(encoding="utf-8"))
    fit = doc["periods"][0]["sectors"][0]["fit"]
    assert np.allclose(rmse, fit["rmse"], atol=1e-12)


def test_a_planar_fit_run_writes_its_columns_filled_and_not_the_double_rotations(site):
    """The output columns follow the configuration (fluxit-089): the planar
    fit's columns are written, filled; the double rotation's are not."""
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    site["cli"]("process")
    df = _output(site)
    for col in ("ROT_YAW", "ROT_PITCH", "ROT_ROLL", *(
            f"ROTATION_PLANAR_FIT_{k}"
            for k in ("W_OFFSET", "W_RESIDUAL", "RMSE", "SECTOR", "FALLBACK"))):
        assert col in df.columns, col
        assert pd.to_numeric(df[col], errors="coerce").notna().all(), col
    assert not {"ROTATION_DOUBLE_THETA", "ROTATION_DOUBLE_PHI"} & set(df.columns)


def test_each_process_fits_its_planes_with_its_settings_and_writes_none_over(site):
    """The default does not serve the project's settings, so a process fits
    its own planes and keeps them as a new assessment (fluxit-170); the
    same process again uses them rather than fitting the same planes twice
    (fluxit-178); a changed setting reaches a new fit, and no earlier fit
    moves."""
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    default = Store(site["store"]).planar_fit_path_for(1800)
    default_bytes = default.read_bytes()
    site["cli"]("process")
    (first,) = _planes_runs_fitted(site)
    fitted = first.read_bytes()

    site["cli"]("process")
    assert _planes_runs_fitted(site) == [first], "an identical run fits no planes again"
    assert first.read_bytes() == fitted, "a run never writes over another run's planes"

    ini = site["tmp"] / "project.ini"
    ini.write_text(ini.read_text(encoding="utf-8").replace(
        "min_slots = 3\n", "min_slots = 3\nmax_abs_w = 0.5\n"), encoding="utf-8")
    before = set(_planes_runs_fitted(site))
    site["cli"]("process")
    (new,) = set(_planes_runs_fitted(site)) - before
    doc = json.loads(new.read_text(encoding="utf-8"))
    assert doc["config"]["max_abs_w"] == 0.5, "a changed setting must reach the new fit"
    assert first.read_bytes() == fitted and default.read_bytes() == default_bytes


def test_process_refits_the_planes_on_another_averaging_period(site):
    """The planes record the reduction they were fitted on (fluxit-118), and
    the station keeps its assessments per averaging period (fluxit-124): a
    project that moves to another slot length reads another reduction and
    another period's planes, fitted on it, and the 30-minute ones stay."""
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    site["cli"]("process")
    (path,) = _planes_runs_fitted(site)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["reduction"]["slot_seconds"] == 1800
    assert doc["reduction"] == Store.open(site["store"]).manifest.reduction_for(1800).signature
    fitted_30 = path.read_bytes()

    ini = site["tmp"] / "project.ini"
    ini.write_text(ini.read_text(encoding="utf-8").replace(
        "slot_minutes = 30", "slot_minutes = 60"), encoding="utf-8")
    site["cli"]("reduce")
    site["cli"]("process")
    (hourly,) = _planes_runs_fitted(site, 3600)
    doc = json.loads(hourly.read_text(encoding="utf-8"))
    assert doc["reduction"]["slot_seconds"] == 3600, \
        "the 60-minute pipeline's planes must be fitted on the 60-minute reduction"
    (period,) = doc["periods"]
    assert period["sectors"][0]["fit"]["n"] == 3
    assert path.read_bytes() == fitted_30, "the 30-minute planes are the station's still"


def test_the_continuous_fit_rotates_every_slot_and_reports_its_order(site):
    """``sectors = continuous`` through the pipeline. The tilt step used to
    return ``None`` for the configuration and the metadata from the
    continuous branch, so every slot failed at the next step while the run
    exited 0 (REPORT-001, finding 1)."""
    ini = site["tmp"] / "project.ini"
    # six slots: enough for harmonics up to 1 (2 k + 4), not for the default 3
    ini.write_text(ini.read_text(encoding="utf-8").replace(
        "min_slots = 3\n", "min_slots = 3\nsectors = continuous\nharmonics_max = 1\n"),
        encoding="utf-8")
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    site["cli"]("process")

    (own,) = _planes_runs_fitted(site)
    doc = json.loads(own.read_text(encoding="utf-8"))
    (period,) = doc["periods"]
    assert period["harmonics"] and "unresolved_reason" not in period["harmonics"]
    assert period["sectors"] == []

    (path,) = site["out"].glob("fluxit__PF__output.csv")
    raw = pd.read_csv(path)
    rows = raw[raw["status"].isin(["ok", "error"])]
    assert len(rows) == 6
    assert (rows["status"] == "ok").all(), rows[["ts_label", "status", "reason"]]

    df = _output(site)
    assert len(df) == 6
    # a rigid tilt is one harmonic: the tangent plane is the plane itself
    assert np.allclose(df["ROT_PITCH"], _PITCH_DEG, atol=0.3)
    assert (df["ROT_ROLL"].abs() < 0.5).all()
    order = pd.to_numeric(df["ROTATION_PLANAR_FIT_HARMONICS"])
    assert (order == period["harmonics"]["k"]).all()
    from fluxit.steps.raw.correct_anemometer_tilt import PF_CONTINUOUS
    assert (pd.to_numeric(df["ROTATION_PLANAR_FIT_FALLBACK"]) == PF_CONTINUOUS).all()


def test_with_a_declination_the_sectors_are_magnetic_in_the_assessment_and_the_rotation(site):
    """Two equal sectors, [0, 180) and [180, 360) from magnetic north, at a
    site whose declination is 12.35 degrees. The slot from 175 degrees
    magnetic is 187.35 geographic: the assessment counts it in the first
    sector and the tilt step rotates it with the first sector's plane
    (DESIGN.md D16, aqueduct decision 3001)."""
    decl = 12.35
    md = site["tmp"] / "metadata.ini"
    md.write_text(md.read_text(encoding="utf-8").replace(
        "utc_offset = +00:00\n", f"utc_offset = +00:00\nmagnetic_offset = {decl}\n"),
        encoding="utf-8")
    ini = site["tmp"] / "project.ini"
    ini.write_text(ini.read_text(encoding="utf-8").replace(
        "min_slots = 3\n", "min_slots = 3\nn_sectors = 2\n"), encoding="utf-8")
    # magnetic directions 60, 90, 120, 175 | 240, 270, 300: four and three;
    # geographically three and four. The CSAT3 convention adds 180 degrees.
    raw = site["tmp"] / "raw"
    stamps = ("20250101_0000", "20250101_0030", "20250101_0100", "20250101_0130",
              "20250101_0200", "20250101_0230", "20250101_0300")
    for i, (stamp, mag) in enumerate(zip(stamps, (60.0, 90.0, 120.0, 175.0,
                                                  240.0, 270.0, 300.0))):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, speed=3.0,
                  direction_deg=mag - 180.0)

    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    site["cli"]("process")

    summary = pd.read_parquet(Store(site["store"]).reduction_dir_for(1800) / "summary.parquet")
    mag =(summary.sort_values("timestamp")["wind_direction"].to_numpy() - decl) % 360.0
    assert np.allclose(mag, (60, 90, 120, 175, 240, 270, 300), atol=1.5)

    (own,) = _planes_runs_fitted(site)
    doc = json.loads(own.read_text(encoding="utf-8"))
    assert doc["config"]["sector_frame"] == "magnetic"
    (period,) = doc["periods"]
    assert [s["n_candidates"] for s in period["sectors"]] == [4, 3]

    df = _output(site)
    assert len(df) == 7
    wd = pd.to_numeric(df["WD"]).to_numpy()
    wd_mag = pd.to_numeric(df["WD_MAG"]).to_numpy()
    assert np.allclose((wd - wd_mag) % 360.0, decl, atol=1e-9)
    sector = pd.to_numeric(df["ROTATION_PLANAR_FIT_SECTOR"]).to_numpy()
    assert (pd.to_numeric(df["ROTATION_PLANAR_FIT_FALLBACK"]) == 0).all()
    assert (sector == np.where(wd_mag < 180.0, 1, 2)).all()
    # the 175-degree slot is the one the frame decides
    assert ((wd_mag < 180.0) != (wd < 180.0)).sum() == 1

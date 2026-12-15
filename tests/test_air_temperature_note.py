"""The reduction notes an air temperature far from the sonic's.

Thermodynamics prefers the EC system's air temperature to the sonic's, with
no check; a dead probe (San Joaquin's ``TA_1_1_1``, about -26 degC, 38-49 K
below the sonic) then drives the air density, the humidity
and every flux silently. ``fluxit.plausibility`` compares each reduced
slot's mean air temperature with the humidity-corrected sonic temperature
and, when the median absolute difference exceeds the tolerance, puts one
``air-temperature-implausible`` note in the store manifest's
``reduce_notes``. Nothing it does changes a number.

The bench part onboards and reduces the first two hours of the csi-tob1
TOB1s (San Joaquin's first day: a note; EA4 and Logan: none), under a
description written here from each table's header. Skipped where the bench
is absent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit import tob1
from fluxit.constants import MW, RU
from fluxit.notes import NOTE_CODES, NOTE_VALUES
from fluxit.plausibility import (
    DEFAULT_TOLERANCE_K,
    air_temperature_notes,
    biomet_air_temperature_notes,
    biomet_ta_selection,
    sonic_air_temperature,
    tolerance_from,
)
from fluxit.store import Store

_CODE = "air-temperature-implausible"


def _summary(ta, ts, h2o, *, h2o_col="H2O_MIXING_RATIO@A", pa=101325.0):
    n = len(ta)
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-04-27 08:00", periods=n, freq="30min"),
        "mean_TA@A": np.asarray(ta, float),
        "mean_T_SONIC@A": np.asarray(ts, float),
        f"mean_{h2o_col}": np.asarray(h2o, float),
        "mean_PA@A": np.full(n, pa),
    })


# ── The check on summary rows ────────────────────────────────────────────

def test_the_code_is_catalogued_with_its_values():
    assert NOTE_CODES[_CODE].origin == "reduce"
    assert NOTE_VALUES[_CODE] == ("median_difference", "slots", "slots_compared",
                                  "tolerance", "first_slot_utc", "last_slot_utc")


def test_the_sonic_is_corrected_for_humidity_as_thermodynamics_corrects_it():
    r = 0.012                                   # mol/mol dry air
    x = r / (1 + r)
    q = x * MW["H2O"] / (x * MW["H2O"] + (1 - x) * MW["AIR"])
    ts = 290.0
    want = ts / (1 + 0.51 * q)
    mr = sonic_air_temperature(_summary([0], [ts], [r]), "T_SONIC@A",
                               "H2O_MIXING_RATIO@A", "PA@A")
    mf = sonic_air_temperature(_summary([0], [ts], [x], h2o_col="H2O_MOLE_FRACTION@A"),
                               "T_SONIC@A", "H2O_MOLE_FRACTION@A", "PA@A")
    rho = x * 101325.0 / (RU * want)            # mol/m^3 at the corrected T
    md = sonic_air_temperature(_summary([0], [ts], [rho], h2o_col="H2O_MOLAR_DENSITY@A"),
                               "T_SONIC@A", "H2O_MOLAR_DENSITY@A", "PA@A")
    assert mr[0] == pytest.approx(want, abs=1e-9)
    assert mf[0] == pytest.approx(want, abs=1e-9)
    assert md[0] == pytest.approx(want, abs=1e-6)
    assert ts - want == pytest.approx(1.1, abs=0.1)     # ~1 K at 12 mmol/mol


def test_a_dead_probe_is_one_note_with_its_values():
    ts = np.full(6, 286.0)
    ta = np.array([247.0, 247.5, 248.0, 285.5, 247.2, 246.9])
    notes = air_temperature_notes(_summary(ta, ts, np.full(6, 0.01)))
    assert len(notes) == 1
    n = notes[0].to_dict()
    assert (n["level"], n["code"], n["subject"], n["source"]) == \
        ("warning", _CODE, "vid.TA@A", "reduce")
    v = n["values"]
    assert set(v) == set(NOTE_VALUES[_CODE])
    assert v["median_difference"] < -35
    assert (v["slots"], v["slots_compared"], v["tolerance"]) == (5, 6, DEFAULT_TOLERANCE_K)
    assert (v["first_slot_utc"], v["last_slot_utc"]) == \
        ("2026-04-27T08:00:00", "2026-04-27T10:30:00")
    json.dumps(n)


def test_a_working_probe_and_a_tolerance_not_exceeded_give_no_note():
    ts = np.full(4, 290.0)
    assert air_temperature_notes(_summary(ts - 1.5, ts, np.full(4, 0.01))) == []
    # 6 K off: a note under the default, none under a tolerance of 8 K.
    assert len(air_temperature_notes(_summary(ts - 7.0, ts, np.full(4, 0.01)))) == 1
    assert air_temperature_notes(_summary(ts - 7.0, ts, np.full(4, 0.01)), 8.0) == []


def test_a_slot_without_humidity_is_not_compared():
    ts = np.full(4, 286.0)
    ta = np.full(4, 247.0)
    h2o = np.array([np.nan, 0.01, np.nan, 0.01])
    (note,) = air_temperature_notes(_summary(ta, ts, h2o))
    assert note.values["slots_compared"] == 2
    # No humidity in any slot, or no humidity column: nothing is compared.
    assert air_temperature_notes(_summary(ta, ts, np.full(4, np.nan))) == []
    no_h2o = _summary(ta, ts, h2o).drop(columns=["mean_H2O_MIXING_RATIO@A"])
    assert air_temperature_notes(no_h2o) == []


def _with_biomet(n=4, ts=286.0, **bm):
    s = _summary(np.full(n, np.nan), np.full(n, ts), np.full(n, 0.01))
    s = s.drop(columns=["mean_TA@A"])
    for var, v in bm.items():
        s[f"bm_{var}"] = np.asarray(v, float)
    return s


def test_a_dead_biomet_probe_is_one_note_named_for_its_variable():
    t_air = sonic_air_temperature(_with_biomet(1), "T_SONIC@A", "H2O_MIXING_RATIO@A", "PA@A")[0]
    good = np.full(4, t_air - 0.5)
    assert biomet_air_temperature_notes(_with_biomet(TA=good)) == []
    (note,) = biomet_air_temperature_notes(_with_biomet(TA=good + 40.0))
    n = note.to_dict()
    assert (n["level"], n["code"], n["subject"], n["source"]) == \
        ("warning", _CODE, "biomet.vid.TA", "reduce")
    assert set(n["values"]) == set(NOTE_VALUES[_CODE])
    assert n["values"]["median_difference"] == pytest.approx(39.5, abs=1e-6)
    assert (n["values"]["slots"], n["values"]["slots_compared"]) == (4, 4)
    assert "biomet TA" in n["message"]
    json.dumps(n)
    # Thermodynamics takes no biomet TA: nothing to note.
    assert biomet_air_temperature_notes(_with_biomet(TA=good + 40.0), use_for_td=False) == []


def test_the_biomet_variable_is_the_one_thermodynamics_takes_slot_by_slot():
    t_air = sonic_air_temperature(_with_biomet(1), "T_SONIC@A", "H2O_MIXING_RATIO@A", "PA@A")[0]
    dead, good = t_air + 40.0, t_air
    # No TA: the first TA_* finite in the slot, in name order.
    s = _with_biomet(TA_1_1_1=[dead, np.nan, dead, np.nan],
                     TA_1_2_1=[good, good, good, good])
    (note,) = biomet_air_temperature_notes(s)
    assert note.subject == "biomet.vid.TA_1_1_1"
    assert note.values["slots_compared"] == 2
    # The other way round: TA_1_1_1 good, TA_1_2_1 dead where it is taken.
    s = _with_biomet(TA_1_1_1=[good, np.nan, good, np.nan],
                     TA_1_2_1=[dead, dead, dead, dead])
    (note,) = biomet_air_temperature_notes(s)
    assert (note.subject, note.values["slots_compared"]) == ("biomet.vid.TA_1_2_1", 2)
    # biomet.thermodynamics.TA names the variable: only it, NaN not filled.
    s = _with_biomet(TA_1_1_1=[good] * 4, TA_1_2_1=[dead, np.nan, dead, dead])
    (note,) = biomet_air_temperature_notes(s, configured="TA_1_2_1")
    assert (note.subject, note.values["slots_compared"]) == ("biomet.vid.TA_1_2_1", 3)
    assert biomet_air_temperature_notes(s, configured="TA_1_1_1") == []
    # A bare TA is taken before any TA_*, even where it is NaN.
    s = _with_biomet(TA=[np.nan] * 4, TA_1_1_1=[dead] * 4)
    assert biomet_air_temperature_notes(s) == []


def test_the_biomet_selection_is_thermodynamics_own():
    assert biomet_ta_selection({}) == (True, None)
    assert biomet_ta_selection({"biomet.use_for_td": "false"}) == (False, None)
    assert biomet_ta_selection({"biomet.use_for_td": "false",
                                "biomet.use_for_td.TA": "true",
                                "biomet.thermodynamics.TA": "TA_1_2_1"}) == (True, "TA_1_2_1")


def test_the_tolerance_is_read_from_onboarding():
    assert tolerance_from({}) == DEFAULT_TOLERANCE_K
    assert tolerance_from({"onboarding.air_temperature_tolerance": "8"}) == 8.0
    assert tolerance_from({"onboarding.air_temperature_tolerance": "-1"}) == DEFAULT_TOLERANCE_K
    assert tolerance_from({"onboarding.air_temperature_tolerance": "x"}) == DEFAULT_TOLERANCE_K


# ── The bench: csi-tob1, onboarded and reduced ───────────────────────────

_BENCH = testdata.bench()
_SET = _BENCH / "csi-tob1" / "data"

_MAP = {"Ux": ("U@A", "m/s"), "Uy": ("V@A", "m/s"), "Uz": ("W@A", "m/s"),
        "T_SONIC": ("T_SONIC@A", "degC"),
        "H2O_density": ("H2O_MOLAR_DENSITY@A", "g/m^3"),
        "TA_1_1_1": ("TA@A", "degC"), "PA": ("PA@A", "kPa")}

_FILES = {
    "san-joaquin": "TOB1_San_Joaquin.Time_Series_2026_04_27_0000.dat",
    "ea4": "TOB1_High_Freq_EA4_Data_09_05_to_09_07_UT.dat",
    "logan": "TOB1_TimeSeries_SN1195_07180000_07190000_2026_2026_199_0000.dat",
}


def _reduce_first_hours(root: Path, name: str, monkeypatch) -> Store:
    """The set's file into a store, its first two hours, onboarded and
    reduced: the sonic, the humidity, TA_1_1_1 and PA; the rest IGNORE."""
    f = _SET / name / _FILES[name]
    header = tob1.read_header(f)
    names = [_MAP.get(c, ("IGNORE",))[0] for c in header.column_names]
    vids = "".join(f"[vid.{v}]\nsource_units = {u}\n\n" for v, u in _MAP.values())
    first = tob1.read_tob1(f)[0]
    root.mkdir(parents=True)
    md = root / "metadata.ini"
    md.write_text(
        "[Site]\nname = bench\nlatitude = 41.766\nlongitude = -111.855\n"
        "elevation = 1356\ncanopy_height = 0.5\nsampling_frequency = 10\n"
        "utc_offset = -07:00\ninput_timestamp = local_standard\n"
        "input_timestamp_reference = start\n\n"
        "[instrument.A]\nmodel = irgason\ntype = integrated\nheight = 3.0\n"
        "north_offset = 0.0\nwformat = uvw\nga_path_width = 1.0\n"
        "ga_response_time = 1.0\n\n"
        f"[profile.p]\nseparator = comma\nheader_rows = 5\ncolumns = {', '.join(names)}\n"
        f"expected_cols = {len(names)}\n\n{vids}"
        "[metadata.defaults]\nprofile_id = p\n", encoding="utf-8")
    start = _first_time(first).ceil("30min")
    end = start + pd.Timedelta(hours=2)
    (root / "out").mkdir()
    ini = root / "project.ini"
    ini.write_text(
        f"[project]\nid = CSI\nversion = 0.0.1\nfile_name_template = any.dat\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {_SET / name}\nglob_pattern = {_FILES[name]}\n"
        f"output_dir = {root / 'out'}\nstore_dir = {root / 'store'}\n\n"
        f"[onboarding]\nstart_date = {start:%Y-%m-%d %H:%M}\nend_date = {end:%Y-%m-%d %H:%M}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for step in ("onboard", "reduce"):
        monkeypatch.setattr(sys, "argv", ["python", step, "--project-settings", str(ini)])
        fluxit_run.main()
    return Store.open(root / "store")


def _first_time(frame: pd.DataFrame) -> pd.Timestamp:
    """The decoded frame's first stamp: TOB1's SECONDS count from
    1990-01-01, the logger's clock."""
    return pd.Timestamp("1990-01-01") + pd.Timedelta(seconds=int(frame["SECONDS"].iloc[0]))


@pytest.mark.skipif(not _SET.is_dir(), reason=f"the test bench is absent: {_SET}")
@pytest.mark.parametrize("name, noted, true_elevation", [
    ("san-joaquin", True, 10.0), ("ea4", False, 260.0), ("logan", False, None)])
def test_the_bench_sets_air_temperature(tmp_path, monkeypatch, name, noted, true_elevation):
    store = _reduce_first_hours(tmp_path / name, name, monkeypatch)
    record = store.manifest.reduction_for(1800)
    assert record is not None and record.reduced, "nothing was reduced"
    # Every set is put at Logan's 1356 m: San Joaquin's and EA4's working
    # barometers (101.7 and 98.1 kPa, 14-18 % above the 86.1 kPa there) say
    # the elevation is wrong (task 088), and imply their own.
    elevation = [n for n in store.manifest.reduce_notes
                 if n["code"] == "site-elevation-doubtful"]
    if true_elevation is None:
        assert elevation == []
    else:
        (e,) = elevation
        assert e["values"]["elevation"] == 1356.0
        assert e["values"]["implied_elevation"] == pytest.approx(true_elevation, abs=60.0)
    notes = [n for n in store.manifest.reduce_notes if n["code"] == _CODE]
    if not noted:
        assert notes == []
        return
    (note,) = notes
    assert (note["code"], note["subject"], note["level"]) == (_CODE, "vid.TA@A", "warning")
    v = note["values"]
    assert -50 < v["median_difference"] < -35            # San Joaquin: 38-49 K below
    assert v["slots"] == v["slots_compared"] == 4


# ── The bench: csi-week with its biomet TA ───────────────────────────────

_CSI = _BENCH / "csi-week"


@pytest.fixture(scope="module")
def csi(tmp_path_factory):
    from fluxit.ep2fluxit.cli import RunOptions
    from fluxit.ep2fluxit.cli import run as ep2fluxit
    from fluxit.identify import identify

    r = identify([_CSI])
    (raw,) = r.groups["raw"]
    (base,) = r.groups["base_metadata"]
    (bio,) = r.groups["biomet"]
    res = ep2fluxit(RunOptions(metadata=Path(base.files[0]),
                               out_dir=tmp_path_factory.mktemp("ep2fluxit")))
    (md,) = [p for p in res.written if p.suffix == ".ini"]
    return {"raw": raw, "bio": bio, "md": md}


def _csi_first_hour(root: Path, csi, monkeypatch, shift_k: float) -> Store:
    """csi-week's first hour (two slots) onboarded and reduced with its
    biomet's Air_TempC_Avg as TA (degC, the store's K), shifted by
    ``shift_k`` in a copy of the day's biomet rows."""
    src = pd.read_csv(_CSI / "meta" / "biomet.csv", dtype=str)
    day = src[src["TIMESTAMP_START"].str.startswith("20230501")].copy()
    t = pd.to_numeric(day["Air_TempC_Avg"], errors="coerce")
    day["Air_TempC_Avg"] = np.where(t == -9999.0, t, t + shift_k)
    root.mkdir(parents=True)
    (root / "out").mkdir()
    day.to_csv(root / "biomet.csv", index=False)
    keys = {"project.id": "US-MBP", "project.version": "0.0.1",
            "project.file_name_template": csi["raw"].ini["project.file_name_template"],
            "metadata.base_file": str(csi["md"]), "metadata.validation": "warn",
            "io.raw_data_dir": csi["raw"].ini["io.raw_data_dir"],
            "io.output_dir": str(root / "out"), "io.store_dir": str(root / "store"),
            "onboarding.start_date": "2023-05-01 00:00",
            "onboarding.end_date": "2023-05-01 01:00",
            **csi["bio"].ini, "biomet.data_files": str(root / "biomet.csv"),
            "biomet.columns": "TA = Air_TempC_Avg [degC], RH [percent]",
            "time.slot_minutes": 30, "runtime.num_workers": 1, "units.enabled": "true",
            "output.dynamic_filename_pattern": "fluxit__${id}__output.csv"}
    sections: dict[str, list[str]] = {}
    for k, v in keys.items():
        section, key = k.split(".", 1)
        value = "\n    ".join(map(str, v)) if isinstance(v, list) else str(v)
        sections.setdefault(section, []).append(f"{key} = {value}")
    ini = root / "project.ini"
    ini.write_text("".join(f"[{s}]\n" + "\n".join(lines) + "\n\n"
                           for s, lines in sections.items()), encoding="utf-8")
    for step in ("onboard", "reduce"):
        monkeypatch.setattr(sys, "argv", ["python", step, "--project-settings", str(ini)])
        fluxit_run.main()
    return Store.open(root / "store")


@pytest.mark.skipif(not (_CSI / "meta" / "biomet.csv").is_file(),
                    reason=f"the test bench is absent: {_CSI}")
@pytest.mark.parametrize("shift_k, noted", [(0.0, False), (40.0, True)])
def test_csi_week_s_biomet_air_temperature(csi, tmp_path, monkeypatch, shift_k, noted):
    store = _csi_first_hour(tmp_path / "csi", csi, monkeypatch, shift_k)
    record = store.manifest.reduction_for(1800)
    assert record is not None and record.reduced, "nothing was reduced"
    # The biomet TA is stored in kelvin, the unit thermodynamics reads it in.
    assert store.manifest.biomet_units["TA"] == "K"
    summary = pd.read_parquet(store.reduction_dir_for(1800) / "summary.parquet")
    assert summary["bm_TA"].notna().all() and len(summary) == 2
    notes = store.manifest.reduce_notes
    if not noted:
        assert notes == []
        return
    (note,) = notes
    assert (note["code"], note["subject"], note["level"]) == \
        (_CODE, "biomet.vid.TA", "warning")
    v = note["values"]
    assert 35 < v["median_difference"] < 45
    assert v["slots"] == v["slots_compared"] == 2

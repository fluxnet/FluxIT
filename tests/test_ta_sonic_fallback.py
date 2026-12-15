"""An air temperature far from the humidity-corrected sonic is not used (task 075).

San Joaquin's TA_1_1_1 (a dead probe, about -26 degC, 38-49 K below the
sonic) drove the air density, RH, H and FC. Tasks 064 and
073 noted it in the reduction; thermodynamics still took it. Now each slot's
TA is compared with the slot's sonic temperature corrected for humidity
(``plausibility.humidity_corrected_sonic``, the note's own definition), and
beyond ``onboarding.air_temperature_tolerance`` (5 K) the slot takes the
corrected sonic, as a slot with no TA does. ``TA_USED_SOURCE`` says which.

The bench part runs onboard, reduce and process on the csi-tob1 TOB1s
(San Joaquin's first day: every slot falls back; EA4 and Logan, the first
day too: none). Skipped where the bench is absent.
"""
from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import pandas as pd
import pytest
import testdata
from slot_science import slot_science

from fluxit import run as fluxit_run
from fluxit import tob1
from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.plausibility import humidity_corrected_sonic, sonic_fallback_from
from fluxit.steps.flux.thermodynamics import (
    NO_AIR_TEMPERATURE_NOTE,
    thermodynamics_driver,
)
from fluxit.writer import is_text_column

TS = 300.0          # K, the sonic temperature
R_H2O = 0.012       # mol/mol dry air, the H2O mixing ratio
PA = 95_000.0       # Pa


def _mag(v):
    return getattr(v, "magnitude", v)


def _td(st, bm=None, **cfg):
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": "500"},
          "instrument.A": {"id": "irga", "type": "integrated", "model": "irgason"}}
    _, _, res = thermodynamics_driver(normalize_cfg(dict(cfg), "x.ini"), md, res, science_variables=slot_science(res.st),
                                      bm=bm, primary_h2o_ga="A")
    return res.td


def _st(ta=None, h2o=R_H2O):
    st = {"T_SONIC@A": TS, "PA@A": PA}
    if h2o is not None:
        st["H2O_MIXING_RATIO@A"] = h2o
    if ta is not None:
        st["TA@A"] = ta
    return st


def _corrected():
    return float(humidity_corrected_sonic(TS, R_H2O, "MR", PA))


def test_a_ta_beyond_the_tolerance_gives_way_to_the_corrected_sonic():
    td = _td(_st(ta=_corrected() - 40.0))
    assert td["TA_SOURCE"] == "sonic:ec_implausible"
    assert _mag(td["TA"]) == pytest.approx(_corrected(), abs=1e-3)
    # the slot is the sonic's from TA on: what a slot without a TA gives
    no_ta = _td(_st())
    assert no_ta["TA_SOURCE"] == "sonic"
    for key in ("TA", "RH", "RHO_AIR", "RHO_CP", "E", "LAMBDA"):
        assert _mag(td[key]) == pytest.approx(_mag(no_ta[key]), rel=1e-12), key


def test_a_ta_within_the_tolerance_is_kept():
    ta = _corrected() - 1.5
    td = _td(_st(ta=ta))
    assert td["TA_SOURCE"] == "ec"
    assert _mag(td["TA"]) == pytest.approx(ta)


def test_a_slot_without_humidity_is_not_compared():
    ta = TS - 40.0
    td = _td(_st(ta=ta, h2o=None))
    assert td["TA_SOURCE"] == "ec"
    assert _mag(td["TA"]) == pytest.approx(ta)


def test_a_nan_humidity_is_no_humidity():
    ta = TS - 40.0
    td = _td(_st(ta=ta, h2o=math.nan))
    assert td["TA_SOURCE"] == "ec"
    assert _mag(td["TA"]) == pytest.approx(ta)


def test_the_fallback_switched_off_keeps_the_ta():
    ta = _corrected() - 40.0
    td = _td(_st(ta=ta), **{"flux_computation.air_temperature_sonic_fallback": "false"})
    assert td["TA_SOURCE"] == "ec"
    assert _mag(td["TA"]) == pytest.approx(ta)


def test_the_fallback_is_on_by_default_and_read_as_a_flag():
    assert sonic_fallback_from({}) is True
    assert sonic_fallback_from(None) is True
    assert sonic_fallback_from({"flux_computation.air_temperature_sonic_fallback": "no"}) is False
    assert sonic_fallback_from({"flux_computation.air_temperature_sonic_fallback": True}) is True


def test_the_tolerance_is_the_note_s():
    ta = _corrected() + 7.0
    assert _td(_st(ta=ta))["TA_SOURCE"] == "sonic:ec_implausible"
    td = _td(_st(ta=ta), **{"onboarding.air_temperature_tolerance": "10"})
    assert td["TA_SOURCE"] == "ec"


def test_a_biomet_ta_beyond_the_tolerance_gives_way_too():
    td = _td(_st(ta=_corrected()), bm={"TA_1_1_1": _corrected() + 40.0})
    assert td["TA_SOURCE"] == "sonic:biomet_implausible"
    assert _mag(td["TA"]) == pytest.approx(_corrected(), abs=1e-3)
    kept = _td(_st(), bm={"TA_1_1_1": _corrected() + 1.0})
    assert kept["TA_SOURCE"] == "biomet"


def test_a_molar_density_is_compared_at_the_pressure_resolved():
    """An open path's humidity (mol/m^3): the comparison uses the same
    fixed point as the note."""
    md_h2o = 0.6     # mol/m^3
    t_check = float(humidity_corrected_sonic(TS, md_h2o, "MD", PA))
    st = {"T_SONIC@A": TS, "PA@A": PA, "H2O_MOLAR_DENSITY@A": md_h2o}
    assert _td({**st, "TA@A": t_check - 6.0})["TA_SOURCE"] == "sonic:ec_implausible"
    assert _td({**st, "TA@A": t_check - 4.0})["TA_SOURCE"] == "ec"


def test_the_output_column_is_text_and_named_for_ta_used():
    assert is_text_column("TA_USED_SOURCE")
    sa = SonicResults(anemometer_id="A", td={"TA": 290.0, "TA_SOURCE": "ec"})
    out: dict = {}
    fluxit_run._flatten_sa_results("A", sa, {}, out)
    assert (out["TA_USED"], out["TA_USED_SOURCE"]) == (290.0, "ec")
    assert "TA_SOURCE" not in out


# ── The bench: csi-tob1, onboarded, reduced and processed ────────────────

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

#: Each set's elevation (task 087). Logan's is its logger's own metadata
#: (meta\70306.MetaData_*.dat: 1356 m). San Joaquin and EA4 state none; theirs
#: is the ISA height of the set's own median barometer, rounded (101.7 kPa:
#: sea level, taken as 10 m; 98.25 kPa: 260 m), so that the pressure check
#: (task 086) judges each barometer against its own site, not Logan's.
_ELEVATION_M = {"san-joaquin": 10, "ea4": 260, "logan": 1356}


def _first_time(frame: pd.DataFrame) -> pd.Timestamp:
    """TOB1's SECONDS count from 1990-01-01, the logger's clock."""
    return pd.Timestamp("1990-01-01") + pd.Timedelta(seconds=int(frame["SECONDS"].iloc[0]))


def _process_first_day(root: Path, name: str, monkeypatch) -> pd.DataFrame:
    """The set's file, its first day, onboarded, reduced and processed with
    the sonic, the humidity, TA_1_1_1 and PA (the rest IGNORE); the output."""
    f = _SET / name / _FILES[name]
    header = tob1.read_header(f)
    names = [_MAP.get(c, ("IGNORE",))[0] for c in header.column_names]
    vids = "".join(f"[vid.{v}]\nsource_units = {u}\n\n" for v, u in _MAP.values())
    first = tob1.read_tob1(f)[0]
    root.mkdir(parents=True)
    md = root / "metadata.ini"
    md.write_text(
        "[Site]\nname = bench\nlatitude = 41.766\nlongitude = -111.855\n"
        f"elevation = {_ELEVATION_M[name]}\ncanopy_height = 0.5\nsampling_frequency = 10\n"
        "utc_offset = -07:00\ninput_timestamp = local_standard\n"
        "input_timestamp_reference = start\n\n"
        "[instrument.A]\nmodel = irgason\ntype = integrated\nheight = 3.0\n"
        "north_offset = 0.0\nwformat = uvw\nga_path_width = 1.0\n"
        "ga_response_time = 1.0\n\n"
        f"[profile.p]\nseparator = comma\nheader_rows = 5\ncolumns = {', '.join(names)}\n"
        f"expected_cols = {len(names)}\n\n{vids}"
        "[metadata.defaults]\nprofile_id = p\n", encoding="utf-8")
    start = _first_time(first).ceil("30min")
    end = start + pd.Timedelta(days=1)
    (root / "out").mkdir()
    ini = root / "project.ini"
    ini.write_text(
        f"[project]\nid = CSI\nversion = 0.0.1\nfile_name_template = any.dat\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {f}\n"
        f"output_dir = {root / 'out'}\nstore_dir = {root / 'store'}\n\n"
        f"[onboarding]\nstart_date = {start:%Y-%m-%d %H:%M}\nend_date = {end:%Y-%m-%d %H:%M}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for step in ("onboard", "reduce", "process"):
        monkeypatch.setattr(sys, "argv", ["python", step, "--project-settings", str(ini)])
        fluxit_run.main()
    (csv,) = sorted((root / "out").rglob("*output*.csv"))
    # The output profile is FLUXNET's by default (fluxit-209): a missing
    # value is written -9999, in a text column as in a number column.
    out = pd.read_csv(csv, low_memory=False, na_values=["-9999", "-9999.0"])
    return out[out["status"] == "ok"]


@pytest.mark.skipif(not _SET.is_dir(), reason=f"the test bench is absent: {_SET}")
@pytest.mark.parametrize("name, sources", [
    # task 086: San Joaquin's local day does not follow the sonic and sits
    # 40 K from it, so the day decides; EA4's and Logan's TA follows on a
    # day long enough to judge and is kept slot by slot on a shorter one
    ("san-joaquin", {"sonic:ec_day_far"}),
    ("ea4", {"ec", "ec:day_follows"}), ("logan", {"ec", "ec:day_follows"})])
def test_the_bench_sets_first_day(tmp_path, monkeypatch, caplog, name, sources):
    with caplog.at_level(logging.INFO, logger=fluxit_run.logger.name):
        out = _process_first_day(tmp_path / name, name, monkeypatch)
    # the process run says once, after its tally, that it took the sonic
    # where every slot did (fluxit-177), and nothing where TA was kept
    messages = [r.getMessage() for r in caplog.records]
    after = messages[max(i for i, m in enumerate(messages) if m.startswith("All done.")):]
    notes = [m for m in after if m.startswith("no air temperature")]
    assert notes == ([NO_AIR_TEMPERATURE_NOTE] if name == "san-joaquin" else [])
    ta_used = pd.to_numeric(out["TA_USED"], errors="coerce")
    # a slot with an air temperature says where it came from, and only one
    assert (out["TA_USED_SOURCE"].notna() == ta_used.notna()).all()
    out = out[ta_used.notna()]
    assert len(out) >= 20
    # each set's barometer is plausible at its own elevation and is kept
    pa_used = pd.to_numeric(out["PA_USED"], errors="coerce")
    pa = pd.to_numeric(out["PA"], errors="coerce")
    assert pa.notna().all() and ((pa_used / pa - 1).abs() < 1e-9).all()
    assert set(out["TA_USED_SOURCE"]) <= sources
    ta_used = pd.to_numeric(out["TA_USED"], errors="coerce")
    ta = pd.to_numeric(out["TA"], errors="coerce")
    if not any(s.startswith("sonic") for s in sources):
        assert (ta_used - ta).abs().max() < 1e-6       # every TA as before
    else:
        assert ((ta_used - ta) > 30).all()               # the probe 38-49 K low

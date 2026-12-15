"""A station with an IRGASON, and one with an EC150 by a CSAT3A, onboard on
the registry's figures alone: no path width or response time typed by the
user (fluxit-251, Ben Conrad's figures, CSI, 24 Nov 2026).

Until then both heads were ``incomplete`` and the metadata gate refused the
run with ``instrument-specs-missing``. The gate runs before
every step and, under the default ``[metadata] validation = strict``, raises
on an error, so an onboard that completes is one the gate let through.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit import tob1
from fluxit.store import Store

_BENCH = testdata.bench()
_SET = _BENCH / "csi-tob1" / "data" / "logan"
_FILE = "TOB1_TimeSeries_SN1195_07180000_07190000_2026_2026_199_0000.dat"

_SITE = ("[Site]\nname = bench\nlatitude = 41.766\nlongitude = -111.855\n"
         "elevation = 1356\ncanopy_height = 0.5\nsampling_frequency = 10\n"
         "utc_offset = -07:00\ninput_timestamp = local_standard\n"
         "input_timestamp_reference = start\n\n")

#: The two stations: their instrument sections (no figure but the model's
#: name, the mounting and the analyser's position) and the columns' VIDs.
_STATIONS = {
    "irgason": (
        ("[instrument.A]\nmodel = irgason\ntype = integrated\nheight = 3.0\n"
         "north_offset = 0.0\nwformat = uvw\n\n"),
        {"Ux": ("U@A", "m/s"), "Uy": ("V@A", "m/s"), "Uz": ("W@A", "m/s"),
         "T_SONIC": ("T_SONIC@A", "degC"),
         "H2O_density": ("H2O_MOLAR_DENSITY@A", "g/m^3"),
         "TA_1_1_1": ("TA@A", "degC"), "PA": ("PA@A", "kPa")}),
    "ec150": (
        ("[instrument.A]\nmodel = csat3a\ntype = anemometer\nheight = 3.0\n"
         "north_offset = 0.0\nwformat = uvw\n\n"
         "[instrument.B]\nmodel = ec150\ntype = gas_analyzer\nheight = 3.0\n"
         "offset_north = -4.066\noffset_east = 2.905\noffset_vertical = 0.0\n\n"),
        {"Ux": ("U@A", "m/s"), "Uy": ("V@A", "m/s"), "Uz": ("W@A", "m/s"),
         "T_SONIC": ("T_SONIC@A", "degC"),
         "H2O_density": ("H2O_MOLAR_DENSITY@B", "g/m^3"),
         "TA_1_1_1": ("TA@B", "degC"), "PA": ("PA@B", "kPa")}),
}


def _onboard_first_hour(root: Path, station: str, monkeypatch) -> Store:
    instruments, vid_map = _STATIONS[station]
    f = _SET / _FILE
    header = tob1.read_header(f)
    names = [vid_map.get(c, ("IGNORE",))[0] for c in header.column_names]
    vids = "".join(f"[vid.{v}]\nsource_units = {u}\n\n" for v, u in vid_map.values())
    first = tob1.read_tob1(f)[0]
    root.mkdir(parents=True)
    md = root / "metadata.ini"
    md.write_text(
        _SITE + instruments
        + f"[profile.p]\nseparator = comma\nheader_rows = 5\ncolumns = {', '.join(names)}\n"
        f"expected_cols = {len(names)}\n\n{vids}"
        "[metadata.defaults]\nprofile_id = p\n", encoding="utf-8")
    start = (pd.Timestamp("1990-01-01")
             + pd.Timedelta(seconds=int(first["SECONDS"].iloc[0]))).ceil("30min")
    end = start + pd.Timedelta(hours=1)
    (root / "out").mkdir()
    ini = root / "project.ini"
    ini.write_text(
        f"[project]\nid = CSI\nversion = 0.0.1\nfile_name_template = any.dat\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {_SET}\nglob_pattern = {_FILE}\n"
        f"output_dir = {root / 'out'}\nstore_dir = {root / 'store'}\n\n"
        f"[onboarding]\nstart_date = {start:%Y-%m-%d %H:%M}\nend_date = {end:%Y-%m-%d %H:%M}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "onboard", "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(root / "store")


@pytest.mark.skipif(not (_SET / _FILE).is_file(), reason=f"the test bench is absent: {_SET}")
@pytest.mark.parametrize("station", sorted(_STATIONS))
def test_a_campbell_station_onboards_on_the_registry_s_figures(tmp_path, monkeypatch,
                                                               caplog, station):
    store = _onboard_first_hour(tmp_path / station, station, monkeypatch)
    assert store.manifest.onboarded_files, "nothing was onboarded"
    assert "instrument-specs-missing" not in caplog.text

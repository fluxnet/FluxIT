"""The rose's two norths on Farm Eagle (fluxit-240).

One Farm Eagle day (``farm-eagle-tob3``, TOB3, 20 Hz, sonic only), the
sonic's north offset from the station configuration and a declination of
11 degrees east (Farm Eagle's; the configuration declares none), onboarded
and reduced into a fresh store. The rose and ``wind_sectors`` are in
geographic north (WD); the step's ranges are typed and applied against
magnetic north (WD_MAG), so a range typed as magnetic lands on the rose at
range + D, and drops there exactly the half-hours the filter's frame puts
inside it.

On the bench (the test data, ``tests/testdata.py``), skipped where it is absent.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit import assess_api, tob3
from fluxit import campbell_station as cs
from fluxit import run as fluxit_run
from fluxit.slot_metadata import SlotMetadata
from fluxit.steps.flux.planar_fit_io import magnetic_directions
from fluxit.store import Store
from fluxit.visualization import read_products

_BENCH = testdata.bench()
_EAGLE = _BENCH / "farm-eagle-tob3"
_DAY = "TimeSeries_SN1218_10020000_10030000_2026.dat"
_D = 11.0

pytestmark = pytest.mark.skipif(
    not ((_EAGLE / "data" / _DAY).is_file()
         and (_EAGLE / "meta" / "stn_confg_array_TOA5.dat").is_file()),
    reason=f"the test bench is absent: {_EAGLE} lacks {_DAY} or its station configuration")


def _run(*argv: str) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["python", *argv])
        fluxit_run.main()


def _project(root: Path, label: str, extra: str = "") -> Path:
    """A project over the module's store; ``extra`` goes to the end."""
    (root / label).mkdir(exist_ok=True)
    path = root / f"{label}.ini"
    path.write_text(
        "[project]\nid = EAGLE\nversion = 0.0.1\nfile_name_template = x.dat\n\n"
        f"[metadata]\nbase_file = {root / 'metadata.ini'}\n\n"
        f"[io]\nraw_data_dir = {root / 'raw'}\noutput_dir = {root / label}\n"
        f"store_dir = {root / 'store'}\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 2\n\n"
        "[units]\nenabled = true\n\n"
        "[raw]\ncompensate_timelag = none\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n" + extra,
        encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def eagle(tmp_path_factory):
    root = tmp_path_factory.mktemp("eagle")
    raw = root / "raw"
    raw.mkdir()
    shutil.copyfile(_EAGLE / "data" / _DAY, raw / _DAY)
    keys = cs.map_file(_EAGLE / "meta" / "stn_confg_array_TOA5.dat").ini_keys(
        {"sonic": "A", "co2_h2o_analyser": "B", "ch4_analyser": "C"})
    north = keys.get("instrument.A.north_offset")
    frame = keys.get("instrument.A.angle_frame")
    names = tob3.read_header(raw / _DAY).frame_columns
    mapping = {"Ux": "U@A", "Uy": "V@A", "Uz": "W@A", "Ts": "T_SONIC@A", "T_SONIC": "T_SONIC@A"}
    (root / "metadata.ini").write_text(
        "[Site]\nname = EAGLE\nlatitude = 41.766\nlongitude = -111.855\n"
        "elevation = 1356\nsampling_frequency = 20\nutc_offset = -06:00\n"
        "input_timestamp = local_standard\ninput_timestamp_reference = end\n"
        f"magnetic_offset = {_D}\n\n"
        "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = custom\n"
        "path_length = 10\nhpath_length = 5.8\nresponse_time = 20\nheight = 2.0\n"
        + (f"north_offset = {north}\n" if north is not None else "")
        + (f"angle_frame = {frame}\n" if frame else "") + "\n"
        "[profile.ts]\nseparator = comma\nheader_rows = 6\n"
        f"columns = {', '.join(mapping.get(c, 'IGNORE') for c in names)}\n"
        f"expected_cols = {len(names)}\n\n"
        "[vid.U@A]\nsource_units = m/s\n\n[vid.V@A]\nsource_units = m/s\n\n"
        "[vid.W@A]\nsource_units = m/s\n\n[vid.T_SONIC@A]\nsource_units = degC\n\n"
        "[metadata.defaults]\nprofile_id = ts\n", encoding="utf-8")
    base = _project(root, "base")
    _run("--project-settings", str(base), "onboard", "ec")
    _run("--project-settings", str(base), "reduce")
    return root


def test_the_rose_and_its_suggestion_are_in_geographic_north_with_d(eagle):
    store = eagle / "store"
    assert assess_api.store_declination(store) == pytest.approx(_D)
    out = assess_api.wind_sectors(store)
    assert out.declination == pytest.approx(_D) and out.n > 0
    assert out.suggested_magnetic == assess_api.ranges_in_magnetic(out.suggested, _D)
    summary = read_products(store, "summary", ("wind_direction", "wind_speed", "std_W@A"))
    again = assess_api.sector_statistics(
        pd.to_numeric(summary["wind_direction"], errors="coerce").to_numpy(float),
        pd.to_numeric(summary["wind_speed"], errors="coerce").to_numpy(float),
        pd.to_numeric(summary["std_W@A"], errors="coerce").to_numpy(float))
    # The statistics are WD's, as before: the declination moves no sector.
    np.testing.assert_array_equal(out.speed.counts, again.speed.counts)
    assert out.suggested == again.suggested


def test_a_magnetic_range_lands_on_the_rose_at_range_plus_d(eagle):
    store = eagle / "store"
    summary = read_products(store, "summary", ("wind_direction",))
    wd = pd.to_numeric(summary["wind_direction"], errors="coerce").to_numpy(float)
    ts = pd.to_datetime(summary["timestamp"])
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("UTC")
    ts_utc = ((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    found = np.isfinite(wd)
    wd, ts_utc = wd[found], ts_utc[found]
    wd_mag = magnetic_directions(ts_utc, wd, SlotMetadata.from_store(Store.open(store)))
    np.testing.assert_allclose(np.mod(wd - wd_mag, 360.0), _D, atol=1e-9)
    # A 30-degree range typed against magnetic north, centred on the
    # day's median magnetic direction: the filter's frame.
    centre = float(np.median(wd_mag))
    typed = [((centre - 15.0) % 360.0, (centre + 15.0) % 360.0)]
    drawn = assess_api.ranges_in_geographic(typed, assess_api.store_declination(store))
    (lo, hi), = drawn
    assert lo == pytest.approx((typed[0][0] + _D) % 360.0)
    assert hi == pytest.approx((typed[0][1] + _D) % 360.0)

    def inside(direction, ranges):
        out = np.zeros(len(direction), dtype=bool)
        for a, b in ranges:
            out |= ((direction >= a) & (direction < b)) if a <= b else \
                   ((direction >= a) | (direction < b))
        return out

    # The half-hours the rose drops are the ones the filter's frame does.
    dropped = inside(wd, drawn)
    assert dropped.any() and not dropped.all()
    np.testing.assert_array_equal(dropped, inside(wd_mag, typed))
    # Drawn where it was typed (at range rather than range + D), it would not.
    assert not np.array_equal(inside(wd, typed), dropped)


def test_a_sonic_only_run_under_the_default_spectral_method_ends_clean(eagle, caplog):
    """fluxit-237 (a): the spectral step finds no gas and writes nothing;
    the run keeps no spectral object rather than failing to read one, and
    H and TAU are published, corrected by their own method."""
    project = _project(eagle, "spec")
    with caplog.at_level("WARNING", logger="fluxit"):
        _run("--project-settings", str(project), "process")
    assert any("has nothing to fit" in r.getMessage() for r in caplog.records)
    out_dir = eagle / "spec"
    output = out_dir / "fluxit__EAGLE__output.csv"
    frame = pd.read_csv(output, na_values=["-9999"])
    ok = frame[frame["status"] == "ok"]
    assert len(ok) > 0
    assert np.isfinite(ok["H"]).any() and np.isfinite(ok["TAU"]).any()
    assert not list(out_dir.rglob("spectral_assessment.json"))
    assert not list((eagle / "store").rglob("spectral_assessment.json"))

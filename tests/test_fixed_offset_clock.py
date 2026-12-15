"""A raw clock kept on one offset of its own: ``input_timestamp = fixed_offset``
with ``input_timestamp_offset`` (fluxit-252).

Farm Eagle's logger ran on MDT, UTC-6, for its whole record (Ben Conrad, CSI,
24 Nov 2026) at a site whose standard time is UTC-7. Read as local standard
time (bench-068), every slot was an hour late: the logger's 11:11 became the
11:00 half-hour. Declared ``fixed_offset`` at -06:00 the same stamp is 17:11
UTC, 10:11 local standard time. Still no DST rules: a clock that changes
offset inside a record is not this case.

The bench part onboards Farm Eagle's first file (the test data, ``tests/testdata.py``), skipped
where it is absent.
"""
from __future__ import annotations

import shutil
import sys
from datetime import UTC, datetime, timedelta

import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit import tob3
from fluxit.metadata_validation import validate_metadata
from fluxit.store import Store
from fluxit.timeline import (
    _file_time_keys,
    filename_ts_to_local_standard,
    naive_clock_shift,
    naive_file_time_to_utc,
)

_MDT = timedelta(hours=-6)
_MST = timedelta(hours=-7)


def _epoch(*args: int) -> int:
    return int(datetime(*args, tzinfo=UTC).timestamp())


# ── The conversion ──────────────────────────────────────────────────────────

def test_a_fixed_offset_stamp_is_its_clock_less_the_offset_in_utc():
    stamp = datetime(2026, 9, 21, 11, 11)  # noqa: DTZ001 -- a logger's clock
    assert filename_ts_to_local_standard(stamp, "fixed_offset", _MST, _MDT) \
        == datetime(2026, 9, 21, 10, 11)  # noqa: DTZ001
    # Read as local standard time, as bench-068 did, it is an hour later.
    assert filename_ts_to_local_standard(stamp, "local_standard", _MST) \
        == datetime(2026, 9, 21, 11, 11)  # noqa: DTZ001


def test_the_offset_equal_to_standard_time_or_to_utc_is_those_conventions():
    stamp = datetime(2026, 1, 5, 8, 0)  # noqa: DTZ001
    assert filename_ts_to_local_standard(stamp, "fixed_offset", _MST, _MST) \
        == filename_ts_to_local_standard(stamp, "local_standard", _MST)
    assert filename_ts_to_local_standard(stamp, "fixed_offset", _MST, timedelta(0)) \
        == filename_ts_to_local_standard(stamp, "utc", _MST)


def test_a_fixed_offset_without_its_offset_refuses():
    with pytest.raises(ValueError, match="input_timestamp_offset"):
        filename_ts_to_local_standard(datetime(2026, 9, 21), "fixed_offset", _MST)  # noqa: DTZ001


def _keys(**site):
    flat = {"Site.utc_offset": "-07:00", "Site.input_timestamp_reference": "start",
            "Site.file_duration": "30"}
    flat.update({f"Site.{k}": v for k, v in site.items()})
    return _file_time_keys(flat, None)


def test_the_keys_carry_the_clock_offset_and_every_placement_reads_it():
    keys = _keys(input_timestamp="fixed_offset", input_timestamp_offset="UTC-6")
    assert keys.input_type == "fixed_offset"
    assert keys.clock_offset == _MDT
    stamp = datetime(2026, 9, 21, 11, 11)  # noqa: DTZ001
    assert naive_file_time_to_utc(stamp, keys) == _epoch(2026, 9, 21, 17, 11)
    # A logger's samples (TOB1/TOB3, the GHG Date/Time) are shifted by it.
    assert naive_clock_shift(keys) == -6 * 3600
    assert naive_clock_shift(_keys(input_timestamp="local_standard")) == -7 * 3600


def test_the_offset_is_read_only_under_fixed_offset():
    keys = _keys(input_timestamp="local_standard", input_timestamp_offset="-06:00")
    assert keys.clock_offset is None
    assert naive_clock_shift(keys) == -7 * 3600


def test_an_offset_that_does_not_parse_refuses():
    with pytest.raises(ValueError, match="input_timestamp_offset"):
        _keys(input_timestamp="fixed_offset", input_timestamp_offset="MDT")


# ── The metadata gate ───────────────────────────────────────────────────────

def _codes(md: dict, level: str) -> set[str]:
    return {f.code for f in validate_metadata(md).findings if f.level == level}


def _md(**site) -> dict:
    return {"Site": {"name": "x", "latitude": 41.76, "longitude": -111.87,
                     "utc_offset": "-07:00", **site}}


def test_the_gate_accepts_fixed_offset_with_its_offset():
    md = _md(input_timestamp="fixed_offset", input_timestamp_offset="-06:00")
    codes = _codes(md, "error") | _codes(md, "warning")
    assert not {c for c in codes if c.startswith("site-input-timestamp")}


def test_the_gate_refuses_fixed_offset_without_its_offset():
    assert "site-input-timestamp-offset-missing" in _codes(
        _md(input_timestamp="fixed_offset"), "error")


def test_the_gate_refuses_an_offset_that_does_not_parse():
    assert "site-input-timestamp-offset-invalid" in _codes(
        _md(input_timestamp="fixed_offset", input_timestamp_offset="MDT"), "error")


def test_the_gate_warns_of_an_offset_no_convention_reads():
    md = _md(input_timestamp="local_standard", input_timestamp_offset="-06:00")
    assert "site-input-timestamp-offset-unread" in _codes(md, "warning")
    assert not _codes(md, "error") & {"site-input-timestamp-offset-invalid",
                                      "site-input-timestamp-offset-missing"}


# ── Farm Eagle's first file ─────────────────────────────────────────────────

_BENCH = testdata.bench()
_EAGLE = _BENCH / "farm-eagle-tob3" / "data"
_FIRST = "TimeSeries_SN1218_09211111_09220000_2026.dat"

_CLOCKS = {
    # bench-068's reading: the MDT stamps taken as local standard time.
    "local_standard": "input_timestamp = local_standard\n",
    "fixed_offset": "input_timestamp = fixed_offset\ninput_timestamp_offset = -06:00\n",
}


@pytest.fixture(scope="module")
def eagle_first_file(tmp_path_factory):
    if not (_EAGLE / _FIRST).is_file():
        pytest.skip(f"the test bench is absent: {_EAGLE / _FIRST}")
    root = tmp_path_factory.mktemp("eagle_clock")
    raw = root / "raw"
    raw.mkdir()
    shutil.copyfile(_EAGLE / _FIRST, raw / _FIRST)
    names = tob3.read_header(raw / _FIRST).frame_columns
    mapping = {"Ux": "U@A", "Uy": "V@A", "Uz": "W@A", "T_SONIC": "T_SONIC@A"}
    ranges = {}
    for label, clock in _CLOCKS.items():
        here = root / label
        (here / "out").mkdir(parents=True)
        (here / "metadata.ini").write_text(
            "[Site]\nname = EAGLE\nlatitude = 41.76499\nlongitude = -111.87\n"
            "elevation = 1356.3\nsampling_frequency = 20\nutc_offset = -07:00\n"
            + clock + "input_timestamp_reference = end\nfile_duration = 1440\n\n"
            "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = csat3a\n"
            "height = 2.5\nnorth_offset = 180\n\n"
            "[profile.ts]\nseparator = comma\nheader_rows = 6\n"
            f"columns = {', '.join(mapping.get(c, 'IGNORE') for c in names)}\n"
            f"expected_cols = {len(names)}\n\n"
            "[vid.U@A]\nsource_units = m/s\n\n[vid.V@A]\nsource_units = m/s\n\n"
            "[vid.W@A]\nsource_units = m/s\n\n[vid.T_SONIC@A]\nsource_units = degC\n\n"
            "[metadata.defaults]\nprofile_id = ts\n", encoding="utf-8")
        ini = here / "project.ini"
        ini.write_text(
            "[project]\nid = EAGLE\nversion = 0.0.1\nfile_name_template = x.dat\n\n"
            f"[metadata]\nbase_file = {here / 'metadata.ini'}\n\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {here / 'out'}\n"
            f"store_dir = {here / 'store'}\n\n"
            "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\n\n"
            "[units]\nenabled = true\n\n"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
            encoding="utf-8")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sys, "argv", ["python", "--project-settings", str(ini),
                                     "onboard", "ec"])
            fluxit_run.main()
        ranges[label] = Store.open(here / "store").time_range()
    return ranges


def test_farm_eagle_on_mdt_lands_an_hour_before_bench_068(eagle_first_file):
    """bench-068 read the logger's first stamp, 11:11 on 21 Sep, as local
    standard time: the first half-hour began 11:00 UTC-7 (18:00 UTC). On
    MDT it is 17:11 UTC, so the first half-hour begins 17:00 UTC, 10:00
    local standard time; every slot moves one hour earlier."""
    old, new = eagle_first_file["local_standard"], eagle_first_file["fixed_offset"]
    assert old[0] - old[0] % 1800 == _epoch(2026, 9, 21, 18, 0)
    assert new[0] - new[0] % 1800 == _epoch(2026, 9, 21, 17, 0)
    assert new[0] == old[0] - 3600
    assert new[1] == old[1] - 3600

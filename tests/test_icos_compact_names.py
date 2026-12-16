"""ICOS file names: a ``yyyymmddHHMM`` stamp with no separator.

``BE-Dor_EC_202409010000_v01.csv`` and ``BE-Dor_EC_202001010000_L01_F01.csv``
carry the slot as twelve digits in a row. The template grammar reads them
(``timeline.extract_timestamp_from_filename``: every token is its own digit
count, so no separator is needed), ``FileClock.place`` turns the name into
the file's start under either reference, the metadata gate accepts the
template, and ``identify`` infers it from the names. These tests pin what
was already true when fluxit-033 asked for it.
"""
# The stamps are a file name's naive clock.
# ruff: noqa: DTZ001
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from fluxit.identify import infer_template
from fluxit.metadata_validation import validate_metadata
from fluxit.timeline import FileClock, extract_timestamp_from_filename

V01 = "BE-Dor_EC_yyyymmddHHMM_v01.csv"
L01 = "BE-Dor_EC_yyyymmddHHMM_L01_F01.csv"


@pytest.mark.parametrize(("name", "template", "when"), [
    ("BE-Dor_EC_202409010000_v01.csv", V01, datetime(2024, 9, 1, 0, 0)),
    ("BE-Dor_EC_202409011230_v01.csv", V01, datetime(2024, 9, 1, 12, 30)),
    ("BE-Dor_EC_202412312330_v01.csv", V01, datetime(2024, 12, 31, 23, 30)),
    ("BE-Dor_EC_202001010000_L01_F01.csv", L01, datetime(2020, 1, 1, 0, 0)),
    ("DE-Geb_EC_202308240800_L01_F01.csv", "DE-Geb_EC_yyyymmddHHMM_L01_F01.csv",
     datetime(2023, 8, 24, 8, 0)),
    # EddyPro's own prototype for these files: ? is any one character
    ("BE-Dor_EC_202409010030_v01.csv", "??????????yyyymmddHHMM????.csv",
     datetime(2024, 9, 1, 0, 30)),
])
def test_the_grammar_reads_twelve_digits_with_no_separator(name, template, when):
    assert extract_timestamp_from_filename(name, {"file_name_template": template}) == when


def test_a_name_of_another_shape_is_not_read():
    with pytest.raises(ValueError, match="does not match"):
        extract_timestamp_from_filename("BE-Dor_EC_2024-09-01T0000_v01.csv",
                                        {"file_name_template": V01})


def _clock(reference: str) -> FileClock:
    return FileClock.single({"Site.utc_offset": "+01:00",
                             "Site.input_timestamp": "local_standard",
                             "Site.input_timestamp_reference": reference,
                             "Site.file_duration": "30",
                             "file_name_template": V01})


def _utc(y, mo, d, h, mi) -> int:
    return int(datetime(y, mo, d, h, mi, tzinfo=UTC).timestamp())


@pytest.mark.parametrize(("reference", "start_utc"), [
    # the name stamps the END of 2024-08-31 23:30 .. 09-01 00:00 local (+01:00)
    ("end", _utc(2024, 8, 31, 22, 30)),
    # the name stamps the START of 09-01 00:00 .. 00:30 local
    ("start", _utc(2024, 8, 31, 23, 0)),
])
def test_file_clock_places_an_icos_name_under_either_reference(reference, start_utc):
    ts, keys = _clock(reference).place("BE-Dor_EC_202409010000_v01.csv")
    assert ts == start_utc
    assert keys.utc_offset == timedelta(hours=1) and keys.reference == reference


def test_a_compact_template_passes_the_metadata_gate():
    md = {
        "Site": {"latitude": "50.3119", "longitude": "4.9681", "utc_offset": "+01:00",
                 "input_timestamp": "local_standard", "input_timestamp_reference": "end",
                 "file_duration": "30", "sampling_frequency": "20",
                 "file_name_template": V01},
        "instrument.A": {"id": "sonic", "type": "anemometer", "model": "csat3"},
        "profile.v1": {"columns": "U@A, V@A, W@A, T_SONIC@A"},
        "vid.U@A": {"source_units": "m/s"}, "vid.V@A": {"source_units": "m/s"},
        "vid.W@A": {"source_units": "m/s"}, "vid.T_SONIC@A": {"source_units": "K"},
    }
    report = validate_metadata(md)
    assert not [f for f in report.findings if f.code.startswith("site-")], report.render()


def test_identify_infers_the_compact_template_and_the_clock_reads_it_back():
    names = [f"BE-Dor_EC_2024090{d}{h:02d}{m:02d}_v01.csv"
             for d in (1, 2) for h in (0, 13) for m in (0, 30)]
    template, why = infer_template(names)
    assert template == V01, why
    clock = FileClock.single({"Site.utc_offset": "+01:00",
                              "Site.input_timestamp": "local_standard",
                              "Site.input_timestamp_reference": "start",
                              "file_name_template": template})
    placed = [clock.place(n)[0] for n in names]
    assert placed == sorted(placed) and len(set(placed)) == len(names)

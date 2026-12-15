"""A name whose own letters spell a token is still read (fluxit-260's leftover).

The grammar reads tokens longest first wherever they start, so fixed text
holding ``dd`` (eddypro) or ``mm`` (Hamm) was a template that read a token
twice, and inference gave up. The templates FluxIT writes now put ``?`` over
those letters, outside the stamp.
"""
# A name's time is a logger clock's, with no zone: the datetimes are naive.
# ruff: noqa: DTZ001
from __future__ import annotations

from datetime import datetime

import pytest

from fluxit import name_template
from fluxit.build_metadata_timeline import _template_from_name
from fluxit.identify import infer_template
from fluxit.timeline import extract_timestamp_from_filename


def _read(name: str, template: str) -> datetime:
    return extract_timestamp_from_filename(name, {"file_name_template": template})


def test_eddypro_names_are_read():
    names = ["eddypro_2023-05-01T0000.csv", "eddypro_2023-05-01T0030.csv"]
    template, why = infer_template(names)
    assert why == ""
    assert template == "e??ypro_yyyy-mm-ddTHHMM.csv"
    assert _read(names[1], template) == datetime(2023, 5, 1, 0, 30)


def test_hamm_names_are_read():
    names = ["Hamm_20230501_0000.dat", "Hamm_20230501_0030.dat",
             "Hamm_20230502_1200.dat"]
    template, why = infer_template(names)
    assert why == ""
    assert template == "Ha??_yyyymmdd_HHMM.dat"
    assert [_read(n, template) for n in names] == [
        datetime(2023, 5, 1, 0, 0), datetime(2023, 5, 1, 0, 30),
        datetime(2023, 5, 2, 12, 0)]


def test_a_name_with_no_token_letters_keeps_its_own_text():
    names = ["TOA5_site_2023_05_01_0000.dat", "TOA5_site_2023_05_01_0030.dat"]
    template, _ = infer_template(names)
    assert template == "TOA5_site_yyyy_mm_dd_HHMM.dat"


@pytest.mark.parametrize(("segments", "expected"), [
    # a y before the year would make yyyy start one place early
    ([("day", False), ("yyyy", True), ("mm", True), ("dd", True), ("_", False),
      ("HH", True), ("MM", True)], "da?yyyymmdd_HHMM"),
    # a two-digit year followed by the letters yy reads as yyyy
    ([("yy", True), ("yy", False), ("ddd", True), ("HH", True), ("MM", True)],
     "yy??dddHHMM"),
    # a day followed by a d reads as ddd
    ([("yyyy", True), ("mm", True), ("dd", True), ("d", False), ("HH", True),
      ("MM", True)], "yyyymmdd?HHMM"),
    # nothing to mask
    ([("site_", False), ("yyyy", True), ("-", False), ("mm", True),
      ("-", False), ("dd", True), ("T", False), ("HH", True), ("MM", True)],
     "site_yyyy-mm-ddTHHMM"),
])
def test_compose_masks_only_letters_that_would_read_as_a_token(segments, expected):
    template = name_template.compose(segments)
    assert template == expected
    assert [p for p in name_template.parts(template) if p in name_template.TOKENS] \
        == [t for t, is_token in segments if is_token]


def test_the_ghg_scrape_template_masks_token_letters_in_the_instrument_id():
    name = "2024-06-01T003000_MM-1464.ghg"
    template = _template_from_name(name)
    assert template == "yyyy-mm-ddTHHMM??_??-1464.ghg"
    assert _read(name, template) == datetime(2024, 6, 1, 0, 30)
    assert _template_from_name("2024-06-01T003000_AIU-1464.ghg") \
        == "yyyy-mm-ddTHHMM??_AIU-1464.ghg"

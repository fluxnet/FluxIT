"""identify finds a file-name stamp written with a day of the year or a
two-digit year, under its rule as it stands (task 259): the stamp whose times
vary across the names, and among equals the one nearest the end. And
EddyPro's ``file_prototype``, which writes ``ddd`` and ``yy`` too, passes
through the converter as it is.
"""
# A name's time is naive (a logger clock's).
# ruff: noqa: DTZ001
from __future__ import annotations

import re
from datetime import datetime

import pytest
from test_ep2fluxit_eddypro import _convert_patched

from fluxit.ep2fluxit._eddypro import _convert_file_template
from fluxit.identify import infer_template
from fluxit.timeline import extract_timestamp_from_filename


def _times(names, template):
    return [extract_timestamp_from_filename(n, {"file_name_template": template})
            for n in names]


@pytest.mark.parametrize(("names", "template", "first"), [
    (["CR3000_Flux_2023121_0030.dat", "CR3000_Flux_2023121_0100.dat"],
     "CR3000_Flux_yyyyddd_HHMM.dat", datetime(2023, 5, 1, 0, 30)),
    (["CR3000_Flux_23121_0030.dat", "CR3000_Flux_23122_0000.dat"],
     "CR3000_Flux_yyddd_HHMM.dat", datetime(2023, 5, 1, 0, 30)),
    (["CR3000_Flux_230501_0030.dat", "CR3000_Flux_230501_0100.dat"],
     "CR3000_Flux_yymmdd_HHMM.dat", datetime(2023, 5, 1, 0, 30)),
    (["site_2024-366_2330.csv", "site_2024-001_0000.csv"],
     "site_yyyy-ddd_HHMM.csv", datetime(2024, 12, 31, 23, 30)),
    (["site_99365_2330.csv", "site_00001_0000.csv"],
     "site_yyddd_HHMM.csv", datetime(1999, 12, 31, 23, 30)),
])
def test_a_day_of_the_year_or_a_two_digit_year_is_found(names, template, first):
    found, why = infer_template(names)
    assert found == template, why
    assert _times(names, found)[0] == first


def test_the_four_digit_forms_are_found_as_before():
    names = ["TOA5_Flux_2023_05_01_0030.dat", "TOA5_Flux_2023_05_01_0100.dat"]
    assert infer_template(names)[0] == "TOA5_Flux_yyyy_mm_dd_HHMM.dat"
    names = ["BE-Dor_EC_202409010000_v01.csv", "BE-Dor_EC_202409010030_v01.csv"]
    assert infer_template(names)[0] == "BE-Dor_EC_yyyymmddHHMM_v01.csv"


def test_a_two_digit_year_inside_a_four_digit_stamp_is_not_read():
    # 05_01_1215 reads as 12 January 2005 15:00 and ends where the true
    # stamp does; the longer stamp wins, with seconds as ?? (task 260)
    names = ["TOA5_Flux_2023_05_01_121500.dat", "TOA5_Flux_2023_05_01_124500.dat"]
    found, why = infer_template(names)
    assert found == "TOA5_Flux_yyyy_mm_dd_HHMM??.dat", why
    assert _times(names, found) == [datetime(2023, 5, 1, 12, 15),
                                   datetime(2023, 5, 1, 12, 45)]


def test_the_stamp_whose_times_vary_wins_over_a_card_date():
    # a fixed card date (yyyyddd) ahead of the varying slot stamp
    names = ["CARD_2023120_Flux_23121_0030.dat", "CARD_2023120_Flux_23121_0100.dat"]
    found, why = infer_template(names)
    assert found == "CARD_2023120_Flux_yyddd_HHMM.dat", why


def test_a_logger_naming_its_files_by_day_of_the_year():
    # Campbell's TOB1 names: card start, card end, then year_year_doy_HHMM
    names = ["TOB1_TimeSeries_SN1195_07180000_07190000_2026_2026_199_0000.dat",
             "TOB1_TimeSeries_SN1195_07200000_07210000_2026_2026_201_0000.dat"]
    found, why = infer_template(names)
    # the card dates differ between the names: ? (task 260)
    assert found == "TOB1_TimeSeries_SN1195_????????_????????_2026_yyyy_ddd_HHMM.dat", why
    assert _times(names, found) == [datetime(2026, 7, 18), datetime(2026, 7, 20)]


@pytest.mark.parametrize("prototype", ["CR3000_yyddd_HHMM.dat",
                                       "site_yyyyddd_HHMM??.csv",
                                       "yyyy-mm-ddTHHMM??_AIU-1464.ghg"])
def test_eddypro_prototypes_with_ddd_and_yy_pass_through(prototype):
    assert _convert_file_template(prototype) == prototype


def test_an_eddypro_prototype_s_seconds_become_wildcards():
    # FluxIT reads no seconds and matches fixed text exactly (task 260)
    assert _convert_file_template("yyyy-mm-ddTHHMMSS_AIU-1464.ghg") == \
        "yyyy-mm-ddTHHMM??_AIU-1464.ghg"
    assert _times(["2024-09-27T133012_AIU-1464.ghg"],
                  _convert_file_template("yyyy-mm-ddTHHMMSS_AIU-1464.ghg")) == \
        [datetime(2024, 9, 27, 13, 30)]


# ── infer_template writes ? where the names differ outside the stamp (task 260) ──

@pytest.mark.parametrize(("names", "template"), [
    # a counter
    (["CR3000_Flux_009_2023_05_01_0030.dat", "CR3000_Flux_010_2023_05_01_0100.dat"],
     "CR3000_Flux_???_yyyy_mm_dd_HHMM.dat"),
    # an instrument id that changes
    (["site_A1_20230501_0030.csv", "site_B2_20230501_0100.csv"],
     "site_??_yyyymmdd_HHMM.csv"),
    # seconds, the same in every name, are still ??
    (["site_20230501_003000.csv", "site_20230501_010000.csv"],
     "site_yyyymmdd_HHMM??.csv"),
    # where the names agree, their own text
    (["CR3000_Flux_007_2023_05_01_0030.dat", "CR3000_Flux_007_2023_05_01_0100.dat"],
     "CR3000_Flux_007_yyyy_mm_dd_HHMM.dat"),
])
def test_the_names_differences_outside_the_stamp_are_wildcards(names, template):
    found, why = infer_template(names)
    assert found == template, why
    assert len(set(_times(names, found))) == len(names)


def test_a_name_with_another_extension_is_not_read_by_the_inferred_template():
    found, _why = infer_template(["site_20230501_0030.dat", "site_20230501_0100.dat"])
    with pytest.raises(ValueError, match="fixed text"):
        _times(["site_20230501_0030.csv"], found)


def test_an_eddypro_project_with_a_day_of_the_year_converts_to_a_readable_template(tmp_path):
    r = _convert_patched(tmp_path, file_prototype="CR3000_yyddd_HHMM??.dat")
    m = re.search(r"(?m)^file_name_template\s*=\s*(\S+)\s*$", r.text)
    assert m, "no file_name_template in the converted project"
    assert m.group(1) == "CR3000_yyddd_HHMM??.dat"
    assert _times(["CR3000_23121_003000.dat"], m.group(1)) == [datetime(2023, 5, 1, 0, 30)]

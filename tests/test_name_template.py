"""The file-name template grammar reads a day of the year (``ddd``) and a
two-digit year (``yy``) beside ``yyyy mm dd HH MM`` (task 259); its fixed
text matches exactly and ``?`` is any one character (task 260).

Every reader of the tokens goes through ``fluxit.name_template``: onboarding
(``timeline.extract_timestamp_from_filename``), the metadata gate and the
scrape's template comparison are checked here against the one grammar.
"""
# A name's time is naive (a logger clock's).
# ruff: noqa: DTZ001, DTZ007
from __future__ import annotations

from datetime import datetime

import pytest

from fluxit import name_template
from fluxit.metadata_validation import validate_metadata
from fluxit.timeline import extract_timestamp_from_filename


def _read(name: str, template: str) -> datetime:
    return extract_timestamp_from_filename(name, {"file_name_template": template})


@pytest.mark.parametrize(("name", "when"), [
    ("site_2024001_0030.dat", datetime(2024, 1, 1, 0, 30)),     # leap, 1 Jan
    ("site_2024060_0030.dat", datetime(2024, 2, 29, 0, 30)),    # leap, 29 Feb
    ("site_2024366_2330.dat", datetime(2024, 12, 31, 23, 30)),  # leap, 31 Dec
    ("site_2023001_0000.dat", datetime(2023, 1, 1, 0, 0)),      # common, 1 Jan
    ("site_2023060_0000.dat", datetime(2023, 3, 1, 0, 0)),      # common, 1 Mar
    ("site_2023365_2330.dat", datetime(2023, 12, 31, 23, 30)),  # common, 31 Dec
])
def test_ddd_is_the_day_of_the_year(name, when):
    assert _read(name, "site_yyyyddd_HHMM.dat") == when


@pytest.mark.parametrize("name", ["site_2023366_0000.dat",   # common year
                                  "site_2024000_0000.dat",   # no day 0
                                  "site_2024367_0000.dat"])
def test_a_day_of_the_year_that_is_not_one_is_refused(name):
    with pytest.raises(ValueError, match="day of the year"):
        _read(name, "site_yyyyddd_HHMM.dat")


@pytest.mark.parametrize(("yy", "year"), [("68", 2068), ("69", 1969),
                                          ("00", 2000), ("99", 1999),
                                          ("23", 2023)])
def test_yy_reads_as_pythons_percent_y(yy, year):
    assert _read(f"site_{yy}0501_0030.dat", "site_yymmdd_HHMM.dat") == \
        datetime(year, 5, 1, 0, 30)
    assert datetime.strptime(yy, "%y").year == year
    assert name_template.full_year(yy) == year


def test_yy_and_ddd_together():
    assert _read("CR3000_23121_0030.dat", "CR3000_yyddd_HHMM.dat") == \
        datetime(2023, 5, 1, 0, 30)


def test_longest_token_first():
    # yyyy is one token, never yy twice; ddd one token, never dd + a literal
    assert name_template.parts("yyyymmdd_HHMM.dat") == \
        ("yyyy", "mm", "dd", "_", "HH", "MM", ".dat")
    assert name_template.parts("yyyyddd_HHMM.dat") == \
        ("yyyy", "ddd", "_", "HH", "MM", ".dat")
    assert name_template.parts("yymmdd_HHMM.dat") == \
        ("yy", "mm", "dd", "_", "HH", "MM", ".dat")
    assert name_template.parts("yyddd_HHMM.dat") == ("yy", "ddd", "_", "HH", "MM", ".dat")


def test_four_and_two_digit_years_and_both_dates_side_by_side():
    names = {
        "a_20230501_0030.dat": ("a_yyyymmdd_HHMM.dat", datetime(2023, 5, 1, 0, 30)),
        "a_230501_0030.dat": ("a_yymmdd_HHMM.dat", datetime(2023, 5, 1, 0, 30)),
        "a_2023121_0030.dat": ("a_yyyyddd_HHMM.dat", datetime(2023, 5, 1, 0, 30)),
        "a_23121_0030.dat": ("a_yyddd_HHMM.dat", datetime(2023, 5, 1, 0, 30)),
        "a_2023-12-01_0030.dat": ("a_yyyy-mm-dd_HHMM.dat", datetime(2023, 12, 1, 0, 30)),
    }
    for name, (template, when) in names.items():
        assert _read(name, template) == when, name
    # a template reads only names of its own shape
    with pytest.raises(ValueError):
        _read("a_2023121_0030.dat", "a_yymmdd_HHMM.dat")


@pytest.mark.parametrize(("template", "words"), [
    ("site_yyyymmddd_HHMM.dat", "ddd"),       # ddd with mm
    ("site_yyyyddd_dd_HHMM.dat", "ddd"),      # ddd with dd
    ("site_yyyy_yy_mmdd_HHMM.dat", "both yyyy and yy"),
    ("site_mmdd_HHMM.dat", "yyyy or yy"),
    ("site_yyyy_HHMM.dat", "mm, dd"),
    ("site_yyyymmdd_HH.dat", "MM"),
    ("site_yyyymmdd_HHMM_MM.dat", "more than once"),
])
def test_a_template_the_grammar_cannot_read_is_refused_with_a_reason(template, words):
    why = name_template.problem(template)
    assert words in why, why
    with pytest.raises(ValueError, match="cannot be read"):
        _read("x" * len(template), template)


def test_the_metadata_gate_uses_the_grammar():
    def codes(template):
        md = {"Site": {"file_name_template": template}}
        return {f.code for f in validate_metadata(md).findings}
    bad = "site-file-name-template-invalid"
    assert bad not in codes("site_yyyyddd_HHMM.dat")
    assert bad not in codes("site_yyddd_HHMM.dat")
    assert bad not in codes("site_yymmdd_HHMM.dat")
    assert bad in codes("site_yyyymmddd_HHMM.dat")
    assert bad in codes("site_yyyy_HHMM.dat")


def test_every_token_has_its_words():
    assert set(name_template.TOKENS) == set(name_template.TOKEN_MEANINGS)
    by_length = [len(t) for t in name_template.TOKENS]
    assert by_length == sorted(by_length, reverse=True)


# ── Fixed text matches exactly; ? is any one character (task 260) ──

def test_the_extension_is_fixed_text():
    # A .dat template used to read .csv names
    assert _read("site_20230501_0030.dat", "site_yyyymmdd_HHMM.dat") == \
        datetime(2023, 5, 1, 0, 30)
    with pytest.raises(ValueError, match=r"fixed text '\.dat' is '\.csv'"):
        _read("site_20230501_0030.csv", "site_yyyymmdd_HHMM.dat")


def test_a_typo_in_the_fixed_text_is_caught():
    with pytest.raises(ValueError, match="fixed text 'sight_' is 'site_1'"):
        _read("site_120230501_0030.dat", "sight_yyyymmdd_HHMM.dat")
    assert "fixed text" in name_template.mismatch("Site_20230501_0030.dat",
                                                  "site_yyyymmdd_HHMM.dat")


@pytest.mark.parametrize("name", ["CR3000_1_20230501_003000.dat",
                                  "CR3000_7_20230501_003012.dat",
                                  "CR3000_x_20230501_003059.dat"])
def test_a_question_mark_reads_any_one_character(name):
    template = "CR3000_?_yyyymmdd_HHMM??.dat"
    assert name_template.problem(template) == ""
    assert name_template.mismatch(name, template) == ""
    assert _read(name, template) == datetime(2023, 5, 1, 0, 30)


def test_a_question_mark_is_one_character_not_several():
    with pytest.raises(ValueError, match="characters"):
        _read("CR3000_12_20230501_0030.dat", "CR3000_?_yyyymmdd_HHMM.dat")


def test_a_token_over_letters_says_so():
    assert "HH falls on 'ab'" in name_template.mismatch("site_20230501_ab30.dat",
                                                        "site_yyyymmdd_HHMM.dat")


@pytest.mark.parametrize(("name", "template"), [
    ("site_2024060_0030.dat", "site_yyyyddd_HHMM.dat"),
    ("CR3000_23121_0030.dat", "CR3000_yyddd_HHMM.dat"),
    ("BE-Dor_EC_202409010000_v01.csv", "BE-Dor_EC_yyyymmddHHMM_v01.csv"),
    ("2024-09-27T133000_AIU-1464.ghg", "yyyy-mm-ddTHHMM00_AIU-1464.ghg"),
    ("TOA5_1982.ts_data20230504_2023_05_01_0000.dat",
     "TOA5_1982.ts_data20230504_yyyy_mm_dd_HHMM.dat"),
])
def test_a_template_with_its_names_own_text_reads_it_to_the_same_time(name, template):
    """A template whose fixed text is the name's own reads it as before; the
    same template with every fixed character a ? -- what counting read --
    gives the same time."""
    counted = "".join(p if p in name_template.TOKENS else "?" * len(p)
                      for p in name_template.parts(template))
    assert _read(name, template) == _read(name, counted)


def test_the_wildcard_has_its_words():
    assert name_template.WILDCARD == "?"
    assert name_template.WILDCARD not in name_template.TOKENS
    assert "any one character" in name_template.WILDCARD_MEANING

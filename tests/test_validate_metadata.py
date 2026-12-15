"""``python -m fluxit.validate_metadata``: the formal checks of a metadata
pair, then the gate, in one report.

The timeline gate already catches what a resolved state gets wrong. What a
converter writes wrong before that -- a misspelled key, a value that is not
the number the schema says, a timestamp written as an epoch integer, two
rows for one key at one instant, a blank value meant as a removal, a row
that changes nothing -- was caught by nobody, and the loader read every one
of them quietly. Guide: docs/metadata/README.md.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from fluxit.validate_metadata import classify_key, known_key, main, validate_pair

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs" / "metadata"
BASE = DOCS / "metadata_reference.ini"


def _codes(report, level=None):
    return [f.code for f in report.findings if level is None or f.level == level]


def test_the_reference_pair_is_clean_on_both_layers():
    report = validate_pair(BASE, DOCS / "changes_reference_long.csv", "long",
                           DOCS / "overrides_reference.csv", "long")
    assert not report.errors, report.render()
    assert "key-unknown" not in _codes(report)
    assert "section-unknown" not in _codes(report)
    assert "change-noop" not in _codes(report)
    assert report.n_states == 6


def test_a_misspelled_key_is_named_with_its_nearest_neighbour(tmp_path):
    ini = tmp_path / "m.ini"
    ini.write_text(BASE.read_text(encoding="utf-8").replace(
        "\nnorth_offset = 0\n", "\nnort_offset = 0\n", 1), encoding="utf-8")
    report = validate_pair(ini)
    found = [f for f in report.warnings if f.code == "key-unknown"]
    assert len(found) == 1 and found[0].subject == "instrument.A.nort_offset"
    assert "did you mean 'north_offset'" in found[0].message


def test_an_unknown_section_and_a_wrong_case_are_warned(tmp_path):
    ini = tmp_path / "m.ini"
    ini.write_text(BASE.read_text(encoding="utf-8")
                   + "\n[instruments.F]\nid = x\n\n[notes]\nauthor = me\n", encoding="utf-8")
    report = validate_pair(ini)
    subjects = {f.subject: f.message for f in report.warnings if f.code == "section-unknown"}
    assert set(subjects) == {"instruments.F", "notes"}
    assert "singular" in subjects["instruments.F"]


def test_a_value_of_the_wrong_type_is_an_error(tmp_path):
    ini = tmp_path / "m.ini"
    ini.write_text(BASE.read_text(encoding="utf-8").replace(
        "\nheight = 3.10\n", "\nheight = 3,10\n", 1), encoding="utf-8")
    report = validate_pair(ini)
    errs = [f for f in report.errors if f.code == "value-type"]
    assert len(errs) == 1 and errs[0].subject == "instrument.A.height", errs
    assert "float" in errs[0].message


@pytest.mark.parametrize('start,shadowed', [('1970-01-01T00:00:00Z', True),
                                          ('2026-07-18T00:00:00Z', False)])
def test_base_type_error_is_cleared_only_by_a_valid_whole_record_correction(tmp_path, start, shadowed):
    ini = tmp_path / 'metadata.ini'
    original = BASE.read_text(encoding='utf-8').replace('\nheight = 3.10\n', '\nheight = 3,10\n', 1)
    ini.write_text(original, encoding='utf-8')
    override = _log(tmp_path, f'timestamp_utc,key,value\n{start},instrument.A.height,6\n', 'overrides.csv')
    report = validate_pair(ini, overrides=override, overrides_format='long')
    assert any(f.code == 'value-type-shadowed' for f in report.findings) == shadowed
    assert any(f.code == 'value-type' for f in report.errors) != shadowed
    assert ini.read_text(encoding='utf-8') == original


def test_an_invalid_later_state_is_not_hidden_by_a_whole_record_correction(tmp_path):
    ini = tmp_path / 'metadata.ini'
    ini.write_text(BASE.read_text(encoding='utf-8').replace('\nheight = 3.10\n', '\nheight = 3,10\n', 1), encoding='utf-8')
    override = _log(tmp_path, 'timestamp_utc,key,value\n1970-01-01T00:00:00Z,instrument.A.height,6\n'
                             '2026-07-18T00:00:00Z,instrument.A.height,bad\n', 'overrides.csv')
    report = validate_pair(ini, overrides=override, overrides_format='long')
    assert any(f.code == 'value-type' and f.subject == 'instrument.A.height' for f in report.errors)
    assert not any(f.code == 'value-type-shadowed' for f in report.findings)


def _log(tmp_path, text, name="changes.csv"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_an_epoch_integer_timestamp_is_an_error_with_the_hint(tmp_path):
    log = _log(tmp_path, "timestamp_utc,key,value\n1710496800,instrument.A.height,3.6\n")
    report = validate_pair(BASE, log, "long")
    errs = [f for f in report.errors if f.code == "timestamp-epoch"]
    assert len(errs) == 1 and "nanoseconds" in errs[0].message


def test_an_unparseable_timestamp_is_an_error(tmp_path):
    """pandas' parser is lenient -- ``15/03/2024 10h`` parses -- so the check
    catches what nothing can read, not every spelling to avoid."""
    log = _log(tmp_path, "timestamp_utc,key,value\n2024-13-45T00:00:00Z,instrument.A.height,3.6\n")
    report = validate_pair(BASE, log, "long")
    assert "timestamp-invalid" in _codes(report, "error")


def test_two_values_for_one_key_at_one_instant_is_an_error(tmp_path):
    log = _log(tmp_path, "timestamp_utc,key,value\n"
                         "2024-03-15T10:00:00Z,instrument.A.height,3.6\n"
                         "2024-03-15T10:00:00Z,instrument.A.height,3.7\n"
                         "2024-04-01T00:00:00Z,Site.canopy_height,1.2\n"
                         "2024-04-01T00:00:00Z,Site.canopy_height,1.2\n")
    report = validate_pair(BASE, log, "long")
    assert "change-duplicate" in _codes(report, "error")
    assert "change-repeated" in _codes(report, "info")


def test_a_blank_value_is_a_warning_that_says_a_key_cannot_be_removed(tmp_path):
    log = _log(tmp_path, "timestamp_utc,key,value\n2024-03-15T10:00:00Z,instrument.A.height,\n")
    report = validate_pair(BASE, log, "long")
    w = [f for f in report.warnings if f.code == "change-blank-value"]
    assert len(w) == 1 and "cannot be removed" in w[0].message
    assert not report.errors


def test_a_row_that_changes_nothing_is_noticed(tmp_path):
    # 3.10 is the base's height; the second row repeats the first one later.
    log = _log(tmp_path, "timestamp_utc,key,value\n"
                         "2024-03-15T10:00:00Z,instrument.A.height,3.10\n"
                         "2024-05-01T00:00:00Z,Site.canopy_height,1.5\n"
                         "2024-06-01T00:00:00Z,Site.canopy_height,1.5\n")
    report = validate_pair(BASE, log, "long")
    noops = [f.subject for f in report.infos if f.code == "change-noop"]
    assert noops == ["changes row 2", "changes row 4"]


def test_a_wide_row_with_every_cell_blank_is_a_warning(tmp_path):
    log = _log(tmp_path, "timestamp_utc,instrument.A.height\n"
                         "2024-03-15T10:00:00Z,\n2024-04-01T00:00:00Z,3.6\n")
    report = validate_pair(BASE, log, "wide")
    assert "change-empty-row" in _codes(report, "warning")


def test_a_change_to_a_key_the_engine_does_not_read_is_a_warning(tmp_path):
    log = _log(tmp_path, "timestamp_utc,key,value\n"
                         "2024-03-15T10:00:00Z,instrument.A.heigth,3.6\n"
                         "2024-03-15T10:00:00Z,logbook.visit,yes\n")
    report = validate_pair(BASE, log, "long")
    msgs = [f.message for f in report.warnings if f.code == "key-unknown"]
    assert len(msgs) == 2
    assert any("did you mean 'height'" in m for m in msgs)
    assert any("names no section" in m for m in msgs)


def test_the_gate_still_runs_after_the_file_checks(tmp_path):
    # A row that creates an instrument section with no type: the gate's error.
    log = _log(tmp_path, "timestamp_utc,key,value\n2024-03-15T10:00:00Z,instrument.Q.height,3.6\n")
    report = validate_pair(BASE, log, "long")
    assert "instrument-type-invalid" in _codes(report, "error")


def test_the_vocabulary_knows_the_per_species_delays_and_the_curve():
    assert classify_key("instrument.B.physical_delay.CO2") == ("instrument", "physical_delay.CO2")
    assert known_key("instrument", "physical_delay.CO2") == (True, None)
    assert known_key("instrument", "physical_delay.XX")[0] is False
    assert known_key("calibration", "CO2") == (True, None)
    assert known_key("calibration", "band_broadening") == (True, None)
    assert classify_key("biomet.vid.TA_1_1_1.source_units") == ("biomet.vid", "source_units")
    assert classify_key("vid.CO2_MIXING_RATIO@B.source_units") == ("vid", "source_units")
    assert classify_key("metadata.defaults.profile_id") == ("metadata.defaults", "profile_id")
    assert classify_key("logbook.visit") == (None, "logbook.visit")


def test_the_command_line_exit_codes_and_json(tmp_path, capsys):
    rc = main(["--base", str(BASE), "--changes", str(DOCS / "changes_reference_wide.csv"),
               "--changes-format", "wide", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["errors"] == 0 and out["states"] == 6
    bad = _log(tmp_path, "timestamp_utc,key,value\n1710496800,instrument.A.height,3.6\n")
    assert main(["--base", str(BASE), "--changes", str(bad), "--changes-format", "long"]) == 2
    assert "timestamp-epoch" in capsys.readouterr().out
    assert main(["--base", str(tmp_path / "missing.ini")]) == 2
    project = tmp_path / "project.ini"
    project.write_text(f"[metadata]\nbase_file = {BASE}\nchanges.path = {DOCS / 'changes_reference_long.csv'}\n"
                       "changes.format = long\n", encoding="utf-8")
    assert main(["--project-settings", str(project)]) == 0
    assert main(["--project-settings", str(tmp_path / "none.ini")]) == 1


@pytest.mark.parametrize("fmt,name", [("long", "changes_reference_long.csv"),
                                      ("wide", "changes_reference_wide.csv")])
def test_both_reference_logs_pass(fmt, name):
    assert not validate_pair(BASE, DOCS / name, fmt).errors


def test_the_project_section_and_the_instrument_key_are_read_by_the_engine(tmp_path):
    """run.py reads ``[project] file_name_template`` (the GHG scrape writes
    it) and output_badm reads ``instrument`` as the BADM model descriptor;
    the validator called both unread (REPORT-001, finding 4)."""
    text = BASE.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert "\n[project]\n" in text
    assert "\nfile_name_template = " in text.split("\n[project]\n", 1)[1]
    assert "\ninstrument = CSAT3\n" in text
    report = validate_pair(BASE)
    assert "section-unknown" not in _codes(report)
    assert "key-unknown" not in _codes(report)
    # a key the engine does not read in [project] is still named
    ini = tmp_path / "m.ini"
    ini.write_text(text.replace("[project]\n", "[project]\nstart_date = 2024-01-01\n", 1),
                   encoding="utf-8")
    found = [f for f in validate_pair(ini).warnings if f.code == "key-unknown"]
    assert [f.subject for f in found] == ["project.start_date"]

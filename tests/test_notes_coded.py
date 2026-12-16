"""The scrape's and the converter's notes carry codes (fluxit-039).

A note carries what a check's Finding carries -- a stable code, a level,
the subject -- so a UI groups and words notes by code. These tests hold
the catalogue (``fluxit.notes.NOTE_CODES``) equal to the codes the sources
use, and pin the three behaviours the task names: no "linear scaling" note
for a column EddyPro does not scale, one note listing the columns FluxIT
does not read, and no note that repeats a check.
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import zipfile

import pytest
import testdata

from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.ep2fluxit._metadata import convert_metadata
from fluxit.notes import LEVELS, NOTE_CODES, SCRAPE_NOTE_CODES, Note

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "fluxit"
_FIXTURE = (pathlib.Path(__file__).resolve().parent
            / "e2e" / "configs" / "frfon_test1_minimal" / "FR-Fon.metadata")
_BENCH = testdata.bench()
_KRONENHOF = _BENCH / "ghg-week" / "data"

# Which catalogue origin each source file's codes belong to.
_ORIGIN_OF = {
    "build_metadata_timeline.py": "scrape",
    "ghg_archive.py": "scrape",
    "timeline.py": "timeline",
    "onboard.py": "onboard",
    "onboard_biomet.py": "onboard",
    "ep2fluxit/_metadata.py": "metadata",
    "ep2fluxit/_eddypro.py": "eddypro",
    "ep2fluxit/_caveats.py": "eddypro",
    "ep2fluxit/_dynamic.py": "dynamic",
    "ep2fluxit/_biomet.py": "biomet",
    "ep2fluxit/cli.py": "biomet",
    "plausibility.py": "reduce",
}


def _string_constants(node) -> list[str]:
    """The string literals a ``code=`` value can take (a constant, or the
    two arms of a conditional)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        return _string_constants(node.body) + _string_constants(node.orelse)
    raise AssertionError(f"a code is not a literal: {ast.dump(node)}")


def _codes_used(rel: str) -> set[str]:
    tree = ast.parse((_SRC / rel).read_text(encoding="utf-8"))
    codes: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        is_caveat = (name == "add" and node.args
                     and isinstance(node.args[0], ast.Constant)
                     and node.args[0].value in {"info", "warn", "manual"})
        if not (is_caveat or name in {"_note", "skip_note"}):
            continue
        code = [k.value for k in node.keywords if k.arg == "code"]
        assert code, f"{rel}:{node.lineno}: a note without a code"
        codes |= set(_string_constants(code[0]))
    return codes


def test_every_code_the_sources_use_is_in_the_catalogue_and_back():
    used: dict[str, str] = {}
    for rel, origin in _ORIGIN_OF.items():
        for code in _codes_used(rel):
            used[code] = origin
    assert sorted(set(used) - set(NOTE_CODES)) == [], "codes missing from NOTE_CODES"
    assert sorted(set(NOTE_CODES) - set(used)) == [], "catalogue codes no source uses"
    wrong = {c: (o, NOTE_CODES[c].origin) for c, o in used.items()
             if NOTE_CODES[c].origin != o}
    assert wrong == {}
    assert all(re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)+", c) for c in NOTE_CODES)


def test_no_scrape_code_is_read_as_a_check_by_the_app():
    """The host reads every ``"timezone-..."`` literal in the scrape's
    source as a check code; the notes' time-zone codes are spelt
    ``time-zone-`` so they are not mistaken for one."""
    text = (_SRC / "build_metadata_timeline.py").read_text(encoding="utf-8")
    assert not set(re.findall(r'"(timezone-[a-z-]+)"', text)) & set(NOTE_CODES)


# ── The converter ───────────────────────────────────────────────────────

_MD_HEAD = """[Project]
file_name=t.metadata

[Files]
end_of_line=lf
tstamp_end=0

[Site]
site_id=T
altitude=100
latitude=50.0
longitude=8.0
canopy_height=0.1
displacement_height=0.5

[Timing]
acquisition_frequency=10.000
file_duration=30
pc_time_settings=local

[Instruments]
instr_1_manufacturer=gill
instr_1_model=r3_50_1
instr_1_height=3.00
instr_1_wformat=uvw
instr_1_wref=spar

[FileDescription]
separator=comma
header_rows=1
data_label=Not set
"""


def _col(i, var, *, conversion="none", a="0", b="0", lo="0", hi="0"):
    return (f"col_{i}_variable={var}\ncol_{i}_instrument=r3_50_1\n"
            f"col_{i}_measure_type=\ncol_{i}_unit_in=m_sec\n"
            f"col_{i}_conversion={conversion}\ncol_{i}_min_value={lo}\n"
            f"col_{i}_max_value={hi}\ncol_{i}_unit_out=\n"
            f"col_{i}_a_value={a}\ncol_{i}_b_value={b}\n")


def _convert(tmp_path, *cols):
    md = tmp_path / "t.metadata"
    md.write_text(_MD_HEAD + "".join(cols), encoding="utf-8")
    return convert_metadata(md)


def _with_code(r, code):
    return [c for c in r.log.items if c.code == code]


def test_a_column_eddypro_does_not_scale_has_no_scaling_note(tmp_path):
    """EddyPro writes a=0 b=0 under conversion=none on every LI-COR column
    and applies nothing; 24 of Kronenhof's 38 notes said otherwise."""
    r = _convert(tmp_path, _col(1, "u"), _col(2, "v", conversion="", a="0", b="0"),
                 _col(3, "w", conversion="gain_offset", a="1", b="0"),
                 _col(4, "ts", conversion="zero_fullscale", lo="0", hi="5", a="0", b="5"))
    assert not [c for c in r.log.items if "linear scaling" in c.summary]


def test_a_column_eddypro_scales_keeps_its_note(tmp_path):
    r = _convert(tmp_path, _col(1, "u", conversion="gain_offset", a="2", b="0.5"),
                 _col(2, "v", conversion="zero_fullscale", lo="0", hi="5", a="-30", b="30"),
                 _col(3, "w"))
    notes = _with_code(r, "column-scaling")
    assert [c.columns for c in notes] == [((1, "u"),), ((2, "v"),)]
    assert [c.subject for c in notes] == ["vid.U@A", "vid.V@A"]
    assert "gain_offset, a=2.0, b=0.5" in notes[0].summary
    assert "zero_fullscale, 0.0..5.0 -> -30.0..30.0" in notes[1].summary
    assert all(c.severity == "manual" for c in notes)


def test_the_columns_fluxit_does_not_read_are_one_note(tmp_path):
    r = _convert(tmp_path, _col(1, "u"), _col(2, "vin_sf"), _col(3, "dew_point"),
                 _col(4, "not_numeric"), _col(5, "flowrate"), _col(6, "not_numeric"))
    unread = _with_code(r, "columns-not-read")
    assert len(unread) == 1
    assert unread[0].columns == ((2, "vin_sf"), (3, "dew_point"), (5, "flowrate"))
    assert unread[0].subject.startswith("profile.")
    assert "no FluxIT equivalent" in unread[0].summary
    assert "2 ('vin_sf'), 3 ('dew_point'), 5 ('flowrate')" in unread[0].summary
    dropped = _with_code(r, "columns-not-numeric")
    assert len(dropped) == 1 and dropped[0].columns == ((4, "not_numeric"), (6, "not_numeric"))
    assert "Columns 4, 6 are 'not_numeric'" in dropped[0].summary
    assert not [c for c in r.log.items if c.summary.startswith("Column 2 ")]


def test_one_column_not_read_keeps_the_one_column_sentence(tmp_path):
    r = _convert(tmp_path, _col(1, "u"), _col(2, "vin_sf"))
    (unread,) = _with_code(r, "columns-not-read")
    assert unread.summary == "Column 2 ('vin_sf') has no FluxIT equivalent; ignored."


def test_every_caveat_of_a_real_metadata_is_coded():
    r = convert_metadata(_FIXTURE)
    assert r.log.items
    for c in r.log.items:
        assert c.code in NOTE_CODES and NOTE_CODES[c.code].origin == "metadata", c
        assert c.subject, c


# ── The scrape ──────────────────────────────────────────────────────────

def _ghg_folder(tmp_path) -> pathlib.Path:
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    folder = tmp_path / "ghg"
    folder.mkdir()
    for name in ("2016-06-01T000000_AIU-0838.ghg", "2016-06-01T003000_AIU-0838.ghg"):
        with zipfile.ZipFile(folder / name, "w") as zf:
            zf.writestr(name.replace(".ghg", ".metadata"), text)
    with zipfile.ZipFile(folder / "no_timestamp_here.ghg", "w") as zf:
        zf.writestr("no_timestamp_here.metadata", text)
    return folder


def _check_shape(r):
    assert r.coded_notes
    for n in r.coded_notes:
        assert isinstance(n, Note)
        assert n.level in LEVELS and n.code in SCRAPE_NOTE_CODES and n.subject, n
    said = {(f.code, f.subject) for f in r.validation.findings}
    assert not [n for n in r.coded_notes if (n.code, n.subject) in said]
    assert not [c for c in r.caveats if (c.code, c.subject) in said]
    payload = json.loads(json.dumps(r.notes_json()))
    assert set(payload[0]) == {"level", "code", "subject", "message", "columns",
                               "source", "values"}
    return payload


def test_the_scrapes_notes_are_coded_and_json_ready(tmp_path):
    r = scrape_ghg_folder(_ghg_folder(tmp_path))
    _check_shape(r)
    skipped = [n for n in r.coded_notes if n.code == "archive-undated"]
    assert [n.subject for n in skipped] == ["no_timestamp_here.ghg"]
    assert skipped[0].source == "scrape" and skipped[0].level == "warning"
    # The text list a UI reads today is the scrape's own notes' messages.
    assert r.notes == [n.message for n in r.coded_notes if n.source == "scrape"]
    converter = [n for n in r.coded_notes if n.source == "converter"]
    assert len(converter) == len(r.caveats)


def test_a_note_that_repeats_a_check_is_not_emitted(tmp_path):
    """A METEK sonic's anemometer_diagnostic: the converter says its model
    has no rule, and the gate says the same (diag-rule-missing on the same
    VID). The scrape keeps the check and drops the note."""
    md = _MD_HEAD.replace("instr_1_manufacturer=gill\ninstr_1_model=r3_50_1",
                          "instr_1_manufacturer=metek\ninstr_1_model=usoni3_cage_mp_1")
    md += "".join(_col(i, v).replace("r3_50_1", "usoni3_cage_mp_1")
                  for i, v in enumerate(("u", "v", "w", "ts"), start=1))
    md += (_col(5, "anemometer_diagnostic").replace("r3_50_1", "usoni3_cage_mp_1")
           .replace("col_5_unit_in=m_sec", "col_5_unit_in="))
    folder = tmp_path / "ghg"
    folder.mkdir()
    with zipfile.ZipFile(folder / "2024-10-09T000000_AIU-1464.ghg", "w") as zf:
        zf.writestr("2024-10-09T000000_AIU-1464.metadata", md)
    r = scrape_ghg_folder(folder)
    assert [f.subject for f in r.validation.findings
            if f.code == "diag-rule-missing"] == ["vid.SA_DIAG@A"]
    _check_shape(r)
    assert not [n for n in r.coded_notes if n.code == "diag-rule-missing"]
    assert not [c for c in r.caveats if c.code == "diag-rule-missing"]


@pytest.mark.skipif(not _KRONENHOF.is_dir(),
                    reason=f"the test bench is absent: no {_KRONENHOF}")
def test_kronenhofs_notes():
    """Kronenhof (bench ghg-week) gave 38 notes: 24 a=0 b=0 scalings, 9
    dropped columns one per line, one repeating diag-rule-missing."""
    r = scrape_ghg_folder(_KRONENHOF)
    payload = _check_shape(r)
    codes = [n["code"] for n in payload]
    assert "column-scaling" not in codes
    assert not [n for n in payload if "a=0.0, b=0.0" in n["message"]]
    assert "diag-rule-missing" not in codes
    (unread,) = [n for n in payload if n["code"] == "columns-not-read"]
    assert [c["name"] for c in unread["columns"]] == [
        "vin_sf", "dew_point", "avg_signal_strength_7200",
        "delta_signal_strength_7200", "flowrate", "hit_power", "hit_vin"]
    (dropped,) = [n for n in payload if n["code"] == "columns-not-numeric"]
    assert [c["index"] for c in dropped["columns"]] == [6, 7]
    assert sorted(codes) == sorted([
        "time-zone-from-archives", "calibration-none", "displacement-estimated",
        "instrument-fields-ignored", "instrument-fields-ignored",
        "columns-not-read", "columns-not-numeric", "signal-strength-not-declared"])

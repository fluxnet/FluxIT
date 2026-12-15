"""A text raw file cut short by a logger and padded with NUL bytes (a truncated
write) must not turn its cut-off last line into a sample.

csi-week's ``TOA5_1982.ts_data20230504_2023_05_02_1700.dat`` stops at byte
1 048 576 inside a number, ``...,"NAN","NAN",13.`` followed by 1.28 MB of NUL.
pandas' C tokenizer ends the input at the first NUL and returned that line as a
row, so the store held a T_SONIC of 13.0 degC (286.15 K) beside neighbours at
286.98 K, and a NaN for every column the cut removed. Its twin ``..._1630.dat``
is cut inside a quoted token (``"NA``) and the same read raised "EOF inside
string", so the whole file, 8 105 complete rows, was not onboarded
(fluxit-069). The reader now reads the complete lines before the first NUL and
says so (fluxit-077).
"""
from __future__ import annotations

import json
import logging

from test_files_outside_period import _NAMES
from test_onboard_skips_counted import csv_site  # noqa: F401 - a fixture

from fluxit.io import NUL_PADDING_ATTR, load_raw_file_with_profile
from fluxit.notes import NOTE_CODES, NOTE_VALUES

_GOOD = ('"TIMESTAMP","Ux","Uy","Ts"\n'
         '"2023-05-02 17:13:31.2",1.90450,-1.7010,13.86077\n'
         '"2023-05-02 17:13:31.3",1.55975,-1.9850,13.83369\n')


def _profile() -> dict:
    return {"separator": ",", "header_rows": 1, "decimal": ".", "encoding": "utf-8",
            "expected_cols": 4, "vids": ["U", "V", "T_SONIC"], "ignore_positions": {0}}


def test_the_line_cut_off_by_nul_padding_is_not_a_sample(tmp_path):
    raw = tmp_path / "padded.dat"
    raw.write_bytes(_GOOD.encode() + b'"2023-05-02 17:13:31.4",1.57075,-1.735,13.' + b"\x00" * 4096)
    try:
        _md, df, _cols = load_raw_file_with_profile(raw, {}, {"vids": {}}, _profile())
    except Exception:  # noqa: BLE001 - a refused file is one of the two acceptable outcomes
        return
    assert len(df) == 2
    assert df["T_SONIC"].tolist() == [13.86077, 13.83369]


def test_a_file_cut_inside_a_quoted_token_keeps_its_complete_rows(tmp_path, caplog):
    raw = tmp_path / "padded_1630.dat"
    partial = b'"2023-05-02 17:13:31.4",1.57075,"NA'
    cut = _GOOD.encode() + partial
    raw.write_bytes(cut + b"\x00" * 4096)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _md, df, _cols = load_raw_file_with_profile(raw, {}, {"vids": {}}, _profile())
    assert df["U"].tolist() == [1.90450, 1.55975]
    assert df.attrs[NUL_PADDING_ATTR] == {"rows": 2, "padding_byte": len(cut),
                                          "size": len(cut) + 4096}
    said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(said) == 1
    assert "padded_1630.dat" in said[0]
    assert f"from byte {len(cut)} of {len(cut) + 4096}" in said[0]
    assert "the 2 complete row(s)" in said[0]
    assert f"incomplete last line ({len(partial)} bytes) dropped" in said[0]


def test_padding_that_starts_at_a_line_end_drops_nothing(tmp_path, caplog):
    raw = tmp_path / "padded_at_eol.dat"
    text = _GOOD.replace("\n", "\r\n").encode()
    raw.write_bytes(text + b"\x00" * 100)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _md, df, _cols = load_raw_file_with_profile(raw, {}, {"vids": {}}, _profile())
    assert df["T_SONIC"].tolist() == [13.86077, 13.83369]
    assert df.attrs[NUL_PADDING_ATTR]["padding_byte"] == len(text)
    assert "dropped" not in caplog.records[-1].getMessage()


def test_a_file_without_nul_is_read_as_before(tmp_path, caplog):
    raw = tmp_path / "whole.dat"
    raw.write_bytes(_GOOD.encode())
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _md, df, _cols = load_raw_file_with_profile(raw, {}, {"vids": {}}, _profile())
    assert len(df) == 2
    assert NUL_PADDING_ATTR not in df.attrs
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_padding_before_any_complete_line_refuses_the_file(tmp_path):
    raw = tmp_path / "all_padding.dat"
    raw.write_bytes(b'"TIMESTAMP","Ux"' + b"\x00" * 100)
    try:
        load_raw_file_with_profile(raw, {}, {"vids": {}}, _profile())
    except ValueError as e:
        assert "no complete line before it" in str(e)
    else:
        raise AssertionError("a file with no complete line was read")


def test_utf16_text_is_not_cut_at_its_nul_bytes(tmp_path):
    raw = tmp_path / "wide.csv"
    raw.write_bytes(_GOOD.encode("utf-16"))
    prof = {**_profile(), "encoding": "utf-16"}
    _md, df, _cols = load_raw_file_with_profile(raw, {}, {"vids": {}}, prof)
    assert len(df) == 2
    assert NUL_PADDING_ATTR not in df.attrs


# ── Onboarding: the rows kept, one warning, one note per file ─────────────

_PADDED = "0,1\n0,2\n0,3\n0,"     # three complete rows, a fourth cut off


def _padded_notes(store) -> list[dict]:
    return [n for n in store.manifest.onboard_notes if n["code"] == "file-nul-padded"]


def test_the_code_is_catalogued():
    assert NOTE_CODES["file-nul-padded"].origin == "onboard"
    assert NOTE_VALUES["file-nul-padded"] == ("file", "rows", "padding_byte", "size")


def test_onboarding_keeps_the_rows_before_the_padding_and_notes_the_file(csv_site,  # noqa: F811
                                                                         caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    # The first file: onboarding also reads it for the sampling-rate check.
    store = csv_site({_NAMES[0]: _PADDED + "\x00" * 64})
    entries = {e.source_file: e.n_rows for e in store.manifest.file_index}
    assert entries[_NAMES[0]] == 3
    assert entries[_NAMES[1]] == 2, "the other files as before"
    (note,) = _padded_notes(store)
    assert note["level"] == "warning"
    assert note["source"] == "onboard"
    assert note["subject"] == "onboarding"
    data = (csv_site.raw / _NAMES[0]).read_bytes()     # \r\n on Windows
    assert note["values"] == {"file": _NAMES[0], "rows": 3,
                              "padding_byte": data.index(b"\x00"), "size": len(data)}
    json.dumps(note)
    said = [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and "padded with NUL bytes from" in r.getMessage()]
    assert len(said) == 1, "once per file, though the rate check reads it too"
    assert said[0].startswith(f"{_NAMES[0]} is cut short")


def test_the_note_stays_while_the_file_is_in_the_store(csv_site):  # noqa: F811
    padded = {_NAMES[3]: _PADDED + "\x00" * 64}
    first = _padded_notes(csv_site(padded))
    assert [n["values"]["file"] for n in first] == [_NAMES[3]]
    # Nothing changed: no file is read again, and the note describes the store.
    assert _padded_notes(csv_site(padded)) == first
    # The file replaced by a whole one: read again, no longer padded.
    assert _padded_notes(csv_site({_NAMES[3]: "3,1\n3,2\n"})) == []

"""Wind or sonic temperature declared on a gas analyser (fluxit-040).

LI-COR's own ``.metadata`` in the bench's ghg-week assigns columns 18-21
(``u``, ``v``, ``w``, ``ts``) to ``li7200_1``, the gas analyser, beside the
same variables on the sonic at 48-51; the scrape follows it faithfully as
``U@B`` ... ``T_SONIC@B``. The gate says so (``wind-on-non-anemometer``, a
warning), names the analyser, the columns and the anemometer that declares
them too, and the two override rows that settle it: the columns ignored, or
given to the anemometer. Nothing is decided for the user, and once either
row is in force the finding is gone.
"""
from __future__ import annotations

import csv
import json
import logging
import shutil
import sys

import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.build_metadata_timeline import main as timeline_main
from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.metadata import (
    build_md_index,
    build_md_struct,
    load_metadata_base_ini,
    parse_profile,
)
from fluxit.metadata_validation import validate_md_index, validate_metadata
from fluxit.validate_metadata import _to_json, validate_pair

_BENCH = testdata.bench()
_KRONENHOF = _BENCH / "ghg-week" / "data"
_CODE = "wind-on-non-anemometer"

_UNITS = {"U": "m/s", "V": "m/s", "W": "m/s", "SOS": "m/s", "T_SONIC": "degC",
          "CO2_MOLE_FRACTION": "umol/mol"}


def _flat(columns: str, *, b_type: str = "gas_analyzer", sonic: bool = True,
          units: dict[str, str] | None = None) -> dict:
    """A one-profile pair: sonic A (unless ``sonic`` is false), instrument
    B of ``b_type``, units for every VID the columns name."""
    flat = {"Site.latitude": "50", "Site.longitude": "8",
            "instrument.B.type": b_type, "instrument.B.model": "li7200",
            "profile.p.separator": "comma", "profile.p.columns": columns,
            "metadata.defaults.profile_id": "p"}
    if sonic:
        flat |= {"instrument.A.type": "anemometer", "instrument.A.model": "csat3"}
    for tok in columns.split(","):
        vid = tok.strip()
        base = vid.partition("@")[0]
        if base in _UNITS:
            flat[f"vid.{vid}.source_units"] = _UNITS[base]
    flat |= {f"vid.{k}.source_units": v for k, v in (units or {}).items()}
    return flat


def _found(flat: dict, overrides: dict | None = None):
    idx = build_md_index({"flat": flat}, [],
                         overrides=[(0, overrides)] if overrides else None)
    return validate_md_index(idx)


def _wind(report):
    return [f for f in report.findings if f.code == _CODE]


def _columns(value: str) -> list[str]:
    return [t.strip() for t in value.split(",")]


_BOTH = "U@A, V@A, W@A, T_SONIC@A, CO2_MOLE_FRACTION@B, U@B, V@B, W@B, T_SONIC@B"


# ── The check (item 1) ──────────────────────────────────────────────────

def test_wind_on_an_analyser_is_one_warning_naming_it_the_columns_and_the_anemometer():
    (f,) = _wind(_found(_flat(_BOTH)))
    assert (f.level, f.subject) == ("warning", "instrument.B")
    assert f.message.startswith("U@B, V@B, W@B, T_SONIC@B (columns 6-9 of profile.p)")
    assert "instrument B, a gas analyser (li7200)" in f.message
    assert "Anemometer A also declares U@A, V@A, W@A, T_SONIC@A (columns 1-4)" in f.message


def test_the_files_own_names_are_said_when_the_profile_carries_them():
    flat = _flat("IGNORE, CO2_MOLE_FRACTION@B, U@B, U@A")
    flat["profile.p.names"] = "DATA, co2, u, u"
    flat["profile.p.name_instruments"] = ", li7200_1, li7200_1, sonic_1"
    (f,) = _wind(_found(flat))
    assert "(column 3 of profile.p, the file's u of li7200_1)" in f.message


def test_the_speed_of_sound_on_an_analyser_is_one_too():
    (f,) = _wind(_found(_flat("U@A, V@A, W@A, SOS@A, CO2_MOLE_FRACTION@B, SOS@B")))
    assert f.message.startswith("SOS@B (column 6 of profile.p)")


def test_the_anemometer_alone_declaring_wind_raises_nothing():
    assert not _wind(_found(_flat("U@A, V@A, W@A, T_SONIC@A, CO2_MOLE_FRACTION@B")))


def test_an_integrated_instrument_declaring_wind_raises_nothing():
    flat = _flat("U@B, V@B, W@B, T_SONIC@B, CO2_MOLE_FRACTION@B",
                 b_type="integrated", sonic=False)
    flat["instrument.B.model"] = "irgason"
    assert not _wind(_found(flat))


def test_the_check_does_not_block_the_gate():
    report = _found(_flat(_BOTH))
    assert not [f for f in report.errors if f.code == _CODE]
    assert _wind(report)[0] in report.warnings


def test_the_validate_command_prints_it(tmp_path, capsys):
    ini = tmp_path / "m.ini"
    sections: dict[str, list[str]] = {}
    for k, v in _flat(_BOTH).items():
        sec, key = k.rsplit(".", 1)
        sections.setdefault(sec, []).append(f"{key} = {v}")
    ini.write_text("".join(f"[{s}]\n" + "\n".join(lines) + "\n\n"
                           for s, lines in sections.items()), encoding="utf-8")
    timeline_main(["--base", str(ini)])
    assert f"WARNING [{_CODE}] instrument.B: U@B, V@B, W@B, T_SONIC@B" in capsys.readouterr().out


# ── The two resolutions, as overrides (item 2) ──────────────────────────

def test_the_two_resolutions_are_override_rows_of_the_profiles_columns():
    (f,) = _wind(_found(_flat(_BOTH)))
    ignore, reassign = f.resolutions
    assert (ignore.name, ignore.instrument) == ("ignore", "")
    ((key, value),) = ignore.overrides
    assert key == "profile.p.columns"
    assert _columns(value) == ["U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MOLE_FRACTION@B",
                               "IGNORE", "IGNORE", "IGNORE", "IGNORE"]
    assert (reassign.name, reassign.instrument) == ("reassign", "A")
    ((key, value),) = reassign.overrides
    assert key == "profile.p.columns"
    assert _columns(value) == ["IGNORE", "IGNORE", "IGNORE", "IGNORE", "CO2_MOLE_FRACTION@B",
                               "U@A", "V@A", "W@A", "T_SONIC@A"]
    assert ("Say which with an override row of profile.p.columns: IGNORE in columns 6-9 "
            "if they are not a sonic's; or U@A, V@A, W@A, T_SONIC@A in columns 6-9 and "
            "IGNORE in A's columns 1-4 if they are A's.") in f.message


@pytest.mark.parametrize("name", ["ignore", "reassign"])
def test_each_resolution_clears_it_and_raises_nothing_else(name):
    flat = _flat(_BOTH)
    before = _found(flat)
    (f,) = _wind(before)
    (r,) = [r for r in f.resolutions if r.name == name]
    after = _found(flat, dict(r.overrides))
    assert not _wind(after)
    new = {(g.level, g.code) for g in after.findings} - {(g.level, g.code) for g in before.findings}
    # B's four [vid.*] sections are left behind: an override cannot remove one.
    assert new <= {("info", "vid-unreferenced")}
    assert not [g for g in after.errors if g not in before.errors]


def test_giving_the_columns_to_an_anemometer_that_lacks_them_carries_their_description():
    flat = _flat("U@A, V@A, W@A, CO2_MOLE_FRACTION@B, T_SONIC@B")
    (f,) = _wind(_found(flat))
    (r,) = [r for r in f.resolutions if r.name == "reassign"]
    assert r.overrides[1:] == (("vid.T_SONIC@A.source_units", "degC"),)
    assert _columns(r.overrides[0][1])[-1] == "T_SONIC@A"
    assert "(with vid.T_SONIC@A.source_units = degC)" in f.message
    after = _found(flat, dict(r.overrides))
    assert not _wind(after)
    assert not [g for g in after.findings if g.code == "vid-units-missing"]


def test_no_reassignment_is_offered_where_the_anemometers_description_differs():
    flat = _flat(_BOTH, units={"U@A": "cm/s"})
    (f,) = _wind(_found(flat))
    assert [r.name for r in f.resolutions] == ["ignore"]
    assert "Giving them to A is not offered as an override: [vid.U@A]" in f.message


def test_without_an_anemometer_only_ignoring_is_offered():
    (f,) = _wind(_found(_flat("CO2_MOLE_FRACTION@B, U@B, V@B, W@B", sonic=False)))
    assert [r.name for r in f.resolutions] == ["ignore"]
    assert "No anemometer is declared" in f.message


def test_states_with_another_columns_line_are_their_own_finding():
    flat = _flat(_BOTH)
    later = _BOTH + ", CO2_MOLE_FRACTION@A"
    t = 1_700_000_000
    idx = build_md_index({"flat": flat}, [(t, {"profile.p.columns": later,
                                               "vid.CO2_MOLE_FRACTION@A.source_units": "umol/mol"})])
    found = _wind(validate_md_index(idx))
    assert len(found) == 2
    assert [f.states[0] for f in found] == ["base", "2023-11-14T22:13:20Z"]
    # Each finding's rows, dated at its first state, clear the whole record.
    rows = [(0, dict(found[0].resolutions[0].overrides)),
            (t, dict(found[1].resolutions[0].overrides))]
    idx = build_md_index({"flat": flat}, idx["changes"], overrides=rows)
    assert not _wind(validate_md_index(idx))


def test_the_overrides_file_says_it(tmp_path):
    """The existing grammar, end to end: the rows in a long-format overrides
    file, read by the loader and the formal checks, clear the warning and
    raise nothing about the file."""
    flat = _flat(_BOTH)
    ini = tmp_path / "m.ini"
    sections: dict[str, list[str]] = {}
    for k, v in flat.items():
        sec, key = k.rsplit(".", 1)
        sections.setdefault(sec, []).append(f"{key} = {v}")
    ini.write_text("".join(f"[{s}]\n" + "\n".join(lines) + "\n\n"
                           for s, lines in sections.items()), encoding="utf-8")
    (f,) = _wind(validate_pair(ini))
    for r in f.resolutions:
        path = tmp_path / f"overrides_{r.name}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp_utc", "key", "value"])
            for key, value in r.overrides:
                # A UI's "whole record" date.
                w.writerow(["1970-01-01 00:00:00", key, value])
        report = validate_pair(ini, overrides=path, overrides_format="long")
        assert not _wind(report), r.name
        assert not [g for g in report.findings
                    if g.subject.startswith(path.name)], [g.message for g in report.findings]


def test_the_json_report_carries_the_resolutions_as_actions():
    data = json.loads(_to_json(_found(_flat(_BOTH))))
    (f,) = [f for f in data["findings"] if f["code"] == _CODE]
    assert [r["name"] for r in f["resolutions"]] == ["ignore", "reassign"]
    assert f["resolutions"][1]["instrument"] == "A"
    (action,) = f["resolutions"][0]["actions"]
    assert action["target"] == "overrides" and action["key"] == "profile.p.columns"
    assert all(g["resolutions"] == [] for g in data["findings"] if g["code"] != _CODE)


def test_a_single_state_validation_has_it_too():
    md = build_md_struct(_flat(_BOTH))
    assert [f.code for f in validate_metadata(md).findings].count(_CODE) == 1


# ── The bench: Kronenhof's GHG week ─────────────────────────────────────

@pytest.fixture(scope="module")
def kronenhof():
    if not _KRONENHOF.is_dir():
        pytest.skip(f"the test bench is absent: no {_KRONENHOF}")
    return scrape_ghg_folder(_KRONENHOF)


def _base_meta(r, tmp_path) -> dict:
    ini = tmp_path / "kronenhof.ini"
    ini.write_text(r.base_text, encoding="utf-8")
    return load_metadata_base_ini(str(ini))


def test_kronenhof_raises_it_once_for_b_on_eddypros_columns_18_to_21(kronenhof):
    (f,) = _wind(kronenhof.validation)
    assert (f.level, f.subject) == ("warning", "instrument.B")
    sec = next(s for s in kronenhof.base_text.splitlines() if s.startswith("[profile."))
    cp_columns = next(ln for ln in kronenhof.base_text.splitlines()
                      if ln.startswith("columns = "))
    tokens = _columns(cp_columns.split("=", 1)[1])
    (ignore, reassign) = f.resolutions
    changed = [i for i, (a, b) in enumerate(zip(tokens, _columns(ignore.overrides[0][1])))
               if a != b]
    # The profile's first token is the DATA label, so its 0-based position N
    # is the .metadata's col_N: EddyPro's columns 18-21, the file's 19-22.
    assert changed == [18, 19, 20, 21]
    assert [tokens[i] for i in changed] == ["U@B", "V@B", "W@B", "T_SONIC@B"]
    names_line = next(ln for ln in kronenhof.base_text.splitlines() if ln.startswith("names = "))
    insts_line = next(ln for ln in kronenhof.base_text.splitlines()
                      if ln.startswith("name_instruments = "))
    names = _columns(names_line.split("=", 1)[1])
    insts = [t.strip() for t in insts_line.split("=", 1)[1].split(",")]
    assert [names[i] for i in changed] == ["u", "v", "w", "ts"]
    assert {insts[i] for i in changed} == {"li7200_1"}
    assert ignore.overrides[0][0] == f"{sec.strip('[]')}.columns"
    moved = _columns(reassign.overrides[0][1])
    assert [moved[i] for i in changed] == ["U@A", "V@A", "W@A", "T_SONIC@A"]
    assert moved[48:52] == ["IGNORE"] * 4 and tokens[48:52] == ["U@A", "V@A", "W@A", "T_SONIC@A"]
    assert "Anemometer A also declares U@A, V@A, W@A, T_SONIC@A (columns 49-52)" in f.message


def test_kronenhof_is_cleared_by_each_resolution(kronenhof, tmp_path):
    (f,) = _wind(kronenhof.validation)
    base = _base_meta(kronenhof, tmp_path)
    before = validate_md_index(build_md_index(base, []))
    for r in f.resolutions:
        after = validate_md_index(build_md_index(base, [], overrides=[(0, dict(r.overrides))]))
        assert not _wind(after), r.name
        assert {g.code for g in after.errors} == {g.code for g in before.errors}
        assert not after.warnings
    prof = parse_profile({"columns": f.resolutions[0].overrides[0][1]})
    assert not [v for v in prof["vids"] if v.endswith("@B")
                and v.partition("@")[0] in {"U", "V", "W", "T_SONIC", "SOS"}]


def test_the_preflight_command_says_it_before_its_own_checks(tmp_path, monkeypatch, caplog):
    """Pre-flight, like every command of the engine, runs the metadata gate
    first: the warning is in its log; its report is about the raw files."""
    if not _KRONENHOF.is_dir():
        pytest.skip(f"the test bench is absent: no {_KRONENHOF}")
    data = tmp_path / "data"
    data.mkdir()
    for a in sorted(_KRONENHOF.glob("*.ghg"))[:2]:
        shutil.copy2(a, data / a.name)
    base = tmp_path / "metadata.ini"
    base.write_text(scrape_ghg_folder(data).base_text, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = KH\nversion = 0\n\n"
        # The scraped week's SA_DIAG has no rule (diag-rule-missing): an error
        # beside the point here, so the gate only warns.
        f"[metadata]\nbase_file = {base}\nvalidation = warn\n\n"
        f"[io]\nraw_data_dir = {data}\noutput_dir = {tmp_path / 'out'}\n"
        f"store_dir = {tmp_path / 'store'}\nmissing_values = NaN\n\n"
        "[time]\nslot_minutes = 30\n\n[runtime]\nnum_workers = 1\n",
        encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "preflight", "--project-settings", str(ini),
                                      "--report", str(tmp_path / "preflight.json")])
    with caplog.at_level(logging.INFO, logger="fluxit"), pytest.raises(SystemExit):
        fluxit_run.main()
    # Its own line (the gate also logs the whole report, under validation = warn).
    said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
            and r.getMessage().startswith(f"metadata [{_CODE}] instrument.B")]
    assert len(said) == 1 and "U@B, V@B, W@B, T_SONIC@B" in said[0]

"""The onboarding pre-flight (docs/design/onboarding-preflight.md).

A synthetic site with one CSAT3 and one open-path analyser at 10 Hz; each test writes raw
files that carry one of the seams the 2026-09 campaign broke on, and checks the finding,
its proposal, and the two actions (the deletion manifest, the gate).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from fluxit.config import build_syscfg_from_cfg, load_project_settings, normalize_cfg
from fluxit.metadata import (
    build_md_index,
    load_metadata_base_ini,
    load_metadata_changes,
    load_metadata_types,
)
from fluxit.preflight import DELETED_MANIFEST, delete_files, gate, run_preflight
from fluxit.run import _resolve_path_cfg

_MD = """[Site]
latitude = 45.0
longitude = 7.0
elevation = 100
sampling_frequency = 10
utc_offset = +01:00
input_timestamp = local_standard
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.0
north_offset = 0
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = li7500
path_type = open
offset_north = 0.2

[profile.v1]
separator = comma
header_rows = 1
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@B, H2O_MOLAR_DENSITY@B
expected_cols = 6

[vid.U@A]
source_units = m/s
[vid.V@A]
source_units = m/s
[vid.W@A]
source_units = m/s
[vid.T_SONIC@A]
source_units = degC
[vid.CO2_MOLAR_DENSITY@B]
source_units = {co2_unit}
[vid.H2O_MOLAR_DENSITY@B]
source_units = mmol/m^3

[metadata.defaults]
profile_id = v1
"""

_INI = """[project]
id = PRE
file_name_template = raw_yyyymmdd_HHMM.csv

[metadata]
base_file = md.ini

[io]
raw_data_dir = {raw}
output_dir = {out}
store_dir = {store}

[time]
slot_minutes = 30

[units]
enabled = true

[raw]
filter_physical_thresholds = {thresholds}
filter_physical_thresholds.min.CO2_MOLAR_DENSITY = {co2_lo}
filter_physical_thresholds.max.CO2_MOLAR_DENSITY = {co2_hi}
filter_diagnostic_flags = none
"""


def _site(tmp_path, *, co2_unit="mmol/m^3", thresholds="none", co2_lo=0.2, co2_hi=0.9, md=None):
    raw = tmp_path / "raw"; raw.mkdir()
    (tmp_path / "md.ini").write_text(md or _MD.format(co2_unit=co2_unit), encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(_INI.format(raw=raw, out=tmp_path / "out", store=tmp_path / "store",
                               thresholds=thresholds, co2_lo=co2_lo, co2_hi=co2_hi), encoding="utf-8")
    cfg = normalize_cfg(load_project_settings(str(ini)), str(ini))
    cfg["__ini_path__"] = str(ini)
    base_dir = pathlib.Path(str(ini)).parent
    md_index = build_md_index(
        load_metadata_base_ini(str(_resolve_path_cfg(base_dir, cfg["metadata.base_file"]))),
        load_metadata_changes(None, base_dir, "wide"), load_metadata_types(None, base_dir))
    syscfg = build_syscfg_from_cfg(cfg, str(ini))
    return cfg, md_index, syscfg, raw


def _rows(n: int, *, co2=16.5, rng=None) -> list[str]:
    rng = rng or np.random.default_rng(0)
    out = []
    for _ in range(n):
        u, v, w, t = rng.normal(2.0, 0.5), rng.normal(0.3, 0.5), rng.normal(0.0, 0.3), rng.normal(15.0, 0.2)
        out.append(f"{u:.3f},{v:.3f},{w:.3f},{t:.3f},{co2 + rng.normal(0, 0.02):.4f},{rng.normal(500, 5):.2f}")
    return out


def _write(raw, name, rows, *, header="U,V,W,Ts,CO2,H2O", transform=None):
    lines = [header] + rows
    if transform:
        lines = [transform(i, ln) for i, ln in enumerate(lines)]
    (raw / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_malformed_text_is_a_finding_and_does_not_abort_other_files(tmp_path):
    cfg, index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20240101_0000.csv", _rows(3))
    with (raw / "raw_20240101_0000.csv").open("ab") as stream:
        stream.write(b"x" * 150000)
    _write(raw, "raw_20240101_0030.csv", _rows(3))
    report = run_preflight(cfg, index, syscfg)
    found = [f for f in report.errors if f.kind == "read"]
    assert len(found) == 1 and found[0].files == ["raw_20240101_0000.csv"]
    assert "field larger" in found[0].message
    assert report.n_files == 2
    assert "raw_20240101_0000.csv" not in report.deletable_files()


@pytest.mark.parametrize("cut_line", [False, True], ids=["after-a-line-end", "inside-a-line"])
def test_a_file_padded_with_nul_is_read_as_onboarding_reads_it(tmp_path, cut_line):
    # csi-week's 2023-05-02 1630 and 1700 files: a logger write cut short,
    # then NUL to the reserved size. Onboarding reads the complete rows before
    # the padding (fluxit-077), so the pre-flight warns, it does not refuse.
    cfg, index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20240101_0000.csv", _rows(5))
    with (raw / "raw_20240101_0000.csv").open("ab") as stream:
        stream.write((b"1.234,0.5" if cut_line else b"") + b"\0" * 150000)
    _write(raw, "raw_20240101_0030.csv", _rows(5))
    report = run_preflight(cfg, index, syscfg, deep=True)
    assert not report.errors, report.render()
    (found,) = [f for f in report.findings if f.kind == "read"]
    assert found.severity == "warn" and found.files == ["raw_20240101_0000.csv"]
    assert "NUL" in found.message and "onboarding reads the complete rows" in found.message
    assert found.count == 5 and found.sample.startswith("raw_20240101_0000.csv: 5 rows before the padding")
    facts = {f.name: f for f in report.files}
    assert facts["raw_20240101_0000.csv"].rows == 5 and facts["raw_20240101_0000.csv"].fields == 6


def test_a_file_that_is_only_nul_padding_is_still_refused(tmp_path):
    cfg, index, syscfg, raw = _site(tmp_path)
    (raw / "raw_20240101_0000.csv").write_bytes(b"\0" * 150000)
    _write(raw, "raw_20240101_0030.csv", _rows(5))
    report = run_preflight(cfg, index, syscfg)
    (found,) = [f for f in report.findings if f.kind == "read"]
    assert found.severity == "error" and "no complete line" in found.message


def _kinds(report):
    return {f.kind: f for f in report.findings}


def test_a_clean_site_has_no_findings_beyond_notices(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    _write(raw, "raw_20260101_0030.csv", _rows(18000))
    r = run_preflight(cfg, md_index, syscfg)
    assert r.n_files == 2 and r.n_deep == 1
    assert not r.errors and not r.warnings, r.render()


def test_a_leading_label_token_is_proposed_as_an_ignore_column(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000),
           header="DATAH,U,V,W,Ts,CO2,H2O", transform=lambda i, ln: ln if i == 0 else "DATA," + ln)
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["field_count"]
    assert f.severity == "warn" and "'DATA'" in f.message and "leading IGNORE" in f.proposal


def test_a_trailing_checksum_is_proposed_as_an_ignore_column(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000),
           header="U,V,W,Ts,CO2,H2O,CHK", transform=lambda i, ln: ln if i == 0 else ln + ",0F2")
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["field_count"]
    assert f.severity == "warn" and "trailing IGNORE" in f.proposal


def test_a_field_count_no_layout_explains_is_an_error_without_proposal(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000), transform=lambda i, ln: ln if i == 0 else ln + ",1.0,2.0")
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["field_count"]
    assert f.severity == "error" and f.proposal == ""


def test_a_declared_header_line_that_is_data_is_proposed_away(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    rows = _rows(18000)
    _write(raw, "raw_20260101_0000.csv", rows[1:], header=rows[0])     # no header line
    _write(raw, "raw_20260101_0030.csv", rows[1:], header=rows[0])
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["header_is_data"]
    assert f.severity == "warn" and f.column == ""
    assert f.files == ["raw_20260101_0000.csv", "raw_20260101_0030.csv"] and f.count == 2
    assert f.message.startswith("line 1 of the file, declared a header (header_rows = 1), is a data row: "
                                "6 fields")
    assert f.sample == rows[0]
    assert f.proposal == "header_rows = 0"
    assert f.actions == [{"target": "overrides", "key": "profile.v1.header_rows", "value": "0"}]
    # Nothing is read differently: the line is still skipped as declared.
    assert [x.rows for x in r.files] == [17999, 17999]


def test_a_header_of_numbers_unlike_the_data_rows_is_not_data(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000), header="1,2,3")      # numbers, another shape
    _write(raw, "raw_20260101_0030.csv", _rows(18000), header="U,V,W,Ts,1,2")  # one name is text
    r = run_preflight(cfg, md_index, syscfg)
    assert "header_is_data" not in _kinds(r), r.render()


def test_only_the_trailing_header_lines_that_are_data_are_proposed_away(tmp_path):
    from fluxit.preflight import _check_header_is_data, _Collector
    first = ["1.0", "2.0", "3.0"]
    c = _Collector()
    _check_header_is_data(c, "a.csv", ["TOA5,x,y", "U,V,W", "0.5,0.6,0.7", "0.8,0.9,1.0"], first,
                          profile="p")
    (f,) = c.findings()
    assert f.message.startswith("lines 3-4 of the file, declared a header (header_rows = 4), are data rows")
    assert "its first 2 records" in f.message and f.count == 2 and f.sample == "0.5,0.6,0.7"
    assert f.proposal == "header_rows = 2"
    assert f.actions == [{"target": "overrides", "key": "profile.p.header_rows", "value": "2"}]
    c = _Collector()
    _check_header_is_data(c, "b.csv", ["0.5,0.6,0.7", "U,V,W"], first, profile="p")
    assert not c.findings(), "a data-like line above a real header is not the header's end"


def test_short_and_long_files_are_listed_as_deletable_and_deleted_on_record(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    _write(raw, "raw_20260101_0030.csv", _rows(1200))        # an interruption
    _write(raw, "raw_20260101_0100.csv", _rows(18000))
    _write(raw, "raw_20260101_0130.csv", _rows(72000))       # a two-hour dump
    r = run_preflight(cfg, md_index, syscfg)
    ext = [f for f in r.findings if f.kind == "file_extent"]
    assert {f.files[0] for f in ext} == {"raw_20260101_0030.csv", "raw_20260101_0130.csv"}
    assert all(f.deletable and "delete-extent" in f.proposal for f in ext)
    assert sorted(r.deletable_files()) == ["raw_20260101_0030.csv", "raw_20260101_0130.csv"]
    listed = delete_files(r, raw, tmp_path / "out", yes=False)
    assert len(listed) == 2 and all(p.exists() for p in listed)     # nothing removed without --yes
    gone = delete_files(r, raw, tmp_path / "out", yes=True)
    assert len(gone) == 2 and not any(p.exists() for p in gone)
    manifest = (tmp_path / "out" / DELETED_MANIFEST).read_text(encoding="utf-8").splitlines()
    assert len(manifest) == 2
    assert any("raw_20260101_0030.csv\t" in ln and "\tshort" in ln for ln in manifest)
    assert any("raw_20260101_0130.csv\t" in ln and "\tlong" in ln for ln in manifest)
    assert sorted(p.name for p in raw.iterdir()) == ["raw_20260101_0000.csv", "raw_20260101_0100.csv"]


def test_a_text_token_is_reported_with_a_sample_and_a_proposal(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000),
           transform=lambda i, ln: ln if i == 0 or i % 100 else ln.replace(ln.split(",")[4], "BAD"))
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["non_numeric"]
    assert f.severity == "warn" and f.column == "CO2_MOLAR_DENSITY@B" and f.sample == "'BAD'"
    assert "missing_values" in f.proposal and f.count == 180


def test_a_whole_text_column_is_an_error(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000),
           transform=lambda i, ln: ln if i == 0 else ln.replace(ln.split(",")[3], "2026-01-01 00:00:00"))
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["non_numeric"]
    assert f.severity == "error" and f.column == "T_SONIC@A" and "cannot carry text" in f.proposal


def test_known_sentinels_are_only_a_notice(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000),
           transform=lambda i, ln: ln if i == 0 or i % 50 else ln.replace(ln.split(",")[0], "-9999"))
    r = run_preflight(cfg, md_index, syscfg)
    k = _kinds(r)
    assert "non_numeric" not in k
    assert k["sentinels"].severity == "info" and k["sentinels"].count == 360


def test_a_mass_density_for_a_molar_variable_is_a_notice(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path, co2_unit="mg/m^3")
    _write(raw, "raw_20260101_0000.csv", _rows(18000, co2=726.0))
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["unit_form"]
    assert f.severity == "info" and f.column == "CO2_MOLAR_DENSITY@B" and "44.0095" in f.message


def test_a_unit_of_the_wrong_dimension_is_an_error(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path, co2_unit="m/s")
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["unit_form"]
    assert f.severity == "error" and f.column == "CO2_MOLAR_DENSITY@B"


def test_a_screen_that_removes_everything_is_an_error(tmp_path):
    # the converter's old bounds: 0.2-0.9 against a density of 0.0165 mol/m3
    cfg, md_index, syscfg, raw = _site(tmp_path, thresholds="basic", co2_lo=0.2, co2_hi=0.9)
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["screen_dry_run"]
    assert f.severity == "error" and f.column == "CO2_MOLAR_DENSITY@B" and "100 %" in f.message


def test_a_screen_that_empties_every_file_read_in_full_stays_an_error(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path, thresholds="basic", co2_lo=0, co2_hi=1)
    _write(raw, "raw_20260101_0000.csv", _rows(18000, co2=5000.0))
    _write(raw, "raw_20260102_0000.csv", _rows(18000, co2=5000.0))
    r = run_preflight(cfg, md_index, syscfg, deep=True)
    f = _kinds(r)["screen_dry_run"]
    assert f.severity == "error" and len(f.files) == 2 and "check the bounds' units" in f.proposal


def test_a_screen_that_passes_another_file_of_the_state_is_an_outage(tmp_path):
    # csi-week 2023-05-01/02: the analysers' screens empty the outage's files
    # and pass every other day; the rule is right, the files are an outage
    cfg, md_index, syscfg, raw = _site(tmp_path, thresholds="basic", co2_lo=0, co2_hi=1)
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    _write(raw, "raw_20260102_0000.csv", _rows(18000, co2=5000.0))
    _write(raw, "raw_20260103_0000.csv", _rows(18000))
    r = run_preflight(cfg, md_index, syscfg, deep=True)
    assert not r.errors, r.render()
    f = _kinds(r)["screen_dry_run"]
    assert f.severity == "warn" and f.files == ["raw_20260102_0000.csv"]
    assert "remove 100 % of the finite samples in 1 of the 3 files read in full" in f.message
    assert "at most 0 % in the other 2" in f.message and "outage" in f.message
    assert f.proposal.startswith("none in the description")


# Station long's LI-7200 (BE-Dor, converted from EddyPro): the cell columns are
# logged in degC and kPa, which the store keeps (the taxonomy does not type
# them), while their plausibility bounds are SI (K, Pa).
_MD_CELL = _MD.split("[instrument.B]")[0] + """[instrument.B]
id = LI7200
type = gas_analyzer
model = li7200
path_type = closed
tube_length = 71.1
tube_inner_diam = 5.3
flow_rate = 12

[profile.v1]
separator = comma
header_rows = 1
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B, T_CELL@B, T_CELL_IN@B, T_CELL_OUT@B, PRESS_CELL@B
expected_cols = 10

[vid.U@A]
source_units = m/s
[vid.V@A]
source_units = m/s
[vid.W@A]
source_units = m/s
[vid.T_SONIC@A]
source_units = degC
[vid.CO2_MIXING_RATIO@B]
source_units = umol/mol
[vid.H2O_MIXING_RATIO@B]
source_units = mmol/mol
[vid.T_CELL@B]
source_units = degC
[vid.T_CELL_IN@B]
source_units = degC
[vid.T_CELL_OUT@B]
source_units = degC
[vid.PRESS_CELL@B]
source_units = kPa

[metadata.defaults]
profile_id = v1
"""


def _cell_rows(n: int, *, press_kpa: float = 98.5) -> list[str]:
    rng = np.random.default_rng(1)
    out = []
    for _ in range(n):
        u, v, w, t = rng.normal(2.0, 0.5), rng.normal(0.3, 0.5), rng.normal(0.0, 0.3), rng.normal(15.0, 0.2)
        out.append(f"{u:.3f},{v:.3f},{w:.3f},{t:.3f},{rng.normal(415, 2):.3f},{rng.normal(12, 0.2):.3f},"
                   f"{rng.normal(22.5, 0.1):.3f},{rng.normal(24.0, 0.1):.3f},{rng.normal(22.1, 0.1):.3f},"
                   f"{press_kpa + rng.normal(0, 0.02):.3f}")
    return out


def test_cell_columns_in_degc_and_kpa_are_screened_in_their_own_unit(tmp_path):
    # long's cell temperatures (22-24 degC) and pressure (98.5 kPa) are inside
    # their bounds (200-373.15 K, 100 Pa-150 kPa) once like is compared with
    # like; compared raw with the SI numbers they were "100 % removed".
    cfg, md_index, syscfg, raw = _site(tmp_path, thresholds="basic", md=_MD_CELL)
    _write(raw, "raw_20260101_0000.csv", _cell_rows(18000),
           header="U,V,W,Ts,CO2,H2O,Tcell,Tin,Tout,Pcell")
    r = run_preflight(cfg, md_index, syscfg)
    screens = [f for f in r.findings if f.kind == "screen_dry_run"]
    assert not screens, r.render()


def test_a_cell_value_outside_its_bounds_is_still_found_in_its_unit(tmp_path):
    # a dead transducer reading zero (within 0.08 kPa = 80 Pa) is under the
    # 100 Pa floor; the finding states the bounds in the column's unit, kPa
    cfg, md_index, syscfg, raw = _site(tmp_path, thresholds="basic", md=_MD_CELL)
    _write(raw, "raw_20260101_0000.csv", _cell_rows(18000, press_kpa=0.0),
           header="U,V,W,Ts,CO2,H2O,Tcell,Tin,Tout,Pcell")
    r = run_preflight(cfg, md_index, syscfg)
    screens = {f.column: f for f in r.findings if f.kind == "screen_dry_run"}
    assert set(screens) == {"PRESS_CELL@B"}, r.render()
    f = screens["PRESS_CELL@B"]
    assert f.severity == "error" and "[0.1, 150] kPa" in f.message and "100 %" in f.message


def test_the_joint_wind_speed_is_screened_as_the_run_screens_it(tmp_path):
    # with a wind-speed bound the run screens U and V jointly by
    # sqrt(U^2 + V^2), not by their own bounds; so does the dry run
    cfg, md_index, syscfg, raw = _site(tmp_path, thresholds="basic", co2_lo=0, co2_hi=1)
    cfg["raw.filter_physical_thresholds.max.WS"] = 1.0
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    r = run_preflight(cfg, md_index, syscfg)
    screens = {f.column: f for f in r.findings if f.kind == "screen_dry_run"}
    assert set(screens) == {"WS (U@A, V@A)"}, r.render()
    assert screens["WS (U@A, V@A)"].severity == "warn"


def test_unmatched_names_and_the_json_report(tmp_path):
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    _write(raw, "other_20260101_0000.csv", _rows(18000))
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["template_unmatched"]
    assert f.files == ["other_20260101_0000.csv"] and f.severity == "warn"
    out = tmp_path / "report.json"
    r.write_json(out)
    j = json.loads(out.read_text(encoding="utf-8"))
    assert j["n_files"] == 2 and {x["kind"] for x in j["findings"]} >= {"template_unmatched"}
    assert {x["name"] for x in j["files"]} == {"raw_20260101_0000.csv", "other_20260101_0000.csv"}


def test_the_gate_warns_by_default_and_stops_when_strict(tmp_path, caplog):
    cfg, md_index, syscfg, raw = _site(tmp_path, co2_unit="m/s")
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    gate(cfg, md_index, syscfg)                       # warn: logged, no exception
    assert any("Pre-flight found errors" in rec.message for rec in caplog.records)
    cfg["metadata.preflight"] = "strict"
    with pytest.raises(ValueError, match="Pre-flight found errors"):
        gate(cfg, md_index, syscfg)
    cfg["metadata.preflight"] = "off"
    gate(cfg, md_index, syscfg)


def test_a_proposal_carries_the_edits_a_writer_applies(tmp_path):
    """Beside the text, each mechanical proposal names its edits: the
    override rows for an IGNORE column, the project key for a sentinel, the
    deletion of the listed files (REPORT-001, finding 10: a UI's
    Accept had only prose to hand to the writers)."""
    cfg, md_index, syscfg, raw = _site(tmp_path)
    _write(raw, "raw_20260101_0000.csv", _rows(18000),
           header="DATAH,U,V,W,Ts,CO2,H2O", transform=lambda i, ln: ln if i == 0 else "DATA," + ln)
    r = run_preflight(cfg, md_index, syscfg)
    f = _kinds(r)["field_count"]
    assert f.actions == [
        {"target": "overrides", "key": "profile.v1.columns",
         "value": "IGNORE, U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@B, H2O_MOLAR_DENSITY@B"},
        {"target": "overrides", "key": "profile.v1.expected_cols", "value": "7"},
    ]

    (tmp_path / "trailing").mkdir()
    cfg, md_index, syscfg, raw = _site(tmp_path / "trailing")
    _write(raw, "raw_20260101_0000.csv", _rows(18000),
           header="U,V,W,Ts,CO2,H2O,CHK", transform=lambda i, ln: ln if i == 0 else ln + ",0F2")
    f = _kinds(run_preflight(cfg, md_index, syscfg))["field_count"]
    assert f.actions[0]["value"].endswith(", IGNORE") and f.actions[1]["value"] == "7"

    (tmp_path / "token").mkdir()
    cfg, md_index, syscfg, raw = _site(tmp_path / "token")
    _write(raw, "raw_20260101_0000.csv", _rows(18000),
           transform=lambda i, ln: ln if i == 0 or i % 100 else ln.replace(ln.split(",")[4], "BAD"))
    f = _kinds(run_preflight(cfg, md_index, syscfg))["non_numeric"]
    assert f.actions == [{"target": "project", "key": "io.missing_values", "value": "-9999, BAD"}]

    (tmp_path / "extent").mkdir()
    cfg, md_index, syscfg, raw = _site(tmp_path / "extent")
    _write(raw, "raw_20260101_0000.csv", _rows(1200))
    f = _kinds(run_preflight(cfg, md_index, syscfg))["file_extent"]
    assert f.actions == [{"target": "files", "key": "delete", "value": ""}]
    assert f.files == ["raw_20260101_0000.csv"]

    # the JSON carries the edits beside the text
    assert all("actions" in d for d in r.to_dict()["findings"])


# ── Which files: raw data of the kind the metadata declares, and nothing else ──

_EP_METADATA = ";GHG_METADATA\n[FileDescription]\nseparator=tab\n[Instruments]\ninstr_1_model=x\n"

#: Files that are not raw data of the declared kind, each a reason the
#: pre-flight used to warn: an EddyPro .metadata, a README, a project INI, a
#: biomet table, and a note named like the raw files under another extension
#: (a template read it while its fixed text was only counted, before task 260).
_NOT_RAW = {
    "raw_20260101_0000.metadata": _EP_METADATA,
    "README.txt": "Raw data of the PRE site, one file per half hour.\n",
    "settings.ini": "[project]\nid = PRE\n",
    "biomet_20260101.csv": "TIMESTAMP,TA,RH\n" + "".join(
        f"2026-01-01 00:{m:02d}:00,{1 + m / 100:.2f},80\n" for m in range(30)),
    "raw_20260101_0030.txt": "Station visit.\nFilter replaced, nothing else to say.\n",
}


def _with_other_files(raw):
    _write(raw, "raw_20260101_0000.csv", _rows(18000))
    _write(raw, "other_20260101_0000.csv", _rows(18000))
    for name, text in _NOT_RAW.items():
        (raw / name).write_text(text, encoding="utf-8")


def test_files_that_are_not_raw_data_are_not_reported_at_all(tmp_path, caplog):
    """Grey, 2026-11-04 (feedback 185820, 204825): a .metadata beside the
    archives came up as a warning; files of other kinds are skipped, not
    reported. A raw table under a name no template reads still is."""
    import dataclasses
    import logging

    cfg, md_index, syscfg, raw = _site(tmp_path)
    # The template in the metadata, as a GHG scrape writes it, leaves the
    # glob at '*': every file under the sources is listed.
    syscfg = dataclasses.replace(syscfg, glob_pattern="*")
    _with_other_files(raw)

    with caplog.at_level(logging.INFO, logger="fluxit"):
        r = run_preflight(cfg, md_index, syscfg)
    assert {f.name for f in r.files} == {"raw_20260101_0000.csv", "other_20260101_0000.csv"}
    assert r.n_files == 2
    assert _kinds(r)["template_unmatched"].files == ["other_20260101_0000.csv"]
    shown = r.render() + json.dumps(r.to_dict())
    assert not [n for n in _NOT_RAW if n in shown], shown
    assert not r.deletable_files()
    # A count, in the log only.
    (rec,) = [rec for rec in caplog.records if "raw sources ignored" in rec.getMessage()]
    assert rec.getMessage().startswith(
        f"preflight: {len(_NOT_RAW)} file(s) under the raw sources ignored")
    assert rec.levelno == logging.INFO

    caplog.clear()
    gate(cfg, md_index, syscfg)
    assert not [rec for rec in caplog.records if rec.levelno >= logging.INFO
                and any(n in rec.getMessage() for n in _NOT_RAW)]


def test_preflight_logs_how_many_files_it_has_checked(tmp_path, caplog):
    """Grey, 14 Nov 16:43: pre-flight shows a progress bar, not a moving line.
    One "Progress: checked K / N files" per file, in onboard's form, whichever
    way the walk leaves the file (checked, unmatched, ignored); N counts every
    file under the sources. The onboarding gate logs them at DEBUG only."""
    import dataclasses
    import logging

    cfg, md_index, syscfg, raw = _site(tmp_path)
    syscfg = dataclasses.replace(syscfg, glob_pattern="*")
    _with_other_files(raw)
    _write(raw, "raw_20260101_0030.csv", _rows(1200))
    n = len(list(raw.iterdir()))

    with caplog.at_level(logging.DEBUG, logger="fluxit"):
        run_preflight(cfg, md_index, syscfg)
    lines = [(rec.levelno, rec.getMessage()) for rec in caplog.records
             if rec.getMessage().startswith("Progress:")]
    assert lines == [(logging.INFO, f"Progress: checked {k} / {n} files")
                     for k in range(1, n + 1)]

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="fluxit"):
        run_preflight(cfg, md_index, syscfg, first_only=True)
    levels = {rec.levelno for rec in caplog.records
              if rec.getMessage().startswith("Progress: checked")}
    assert levels == {logging.DEBUG}


def test_declared_raw_sniffs_only_what_the_template_does_not_read(tmp_path):
    from fluxit.identify import identify_file
    from fluxit.timeline import FileClock, declared_raw

    clock = FileClock.single({"file_name_template": "raw_yyyymmdd_HHMM.csv",
                              "Site.utc_offset": "+01:00",
                              "Site.input_timestamp": "local_standard",
                              "Site.input_timestamp_reference": "start",
                              "Site.file_duration": "30"})
    _with_other_files(tmp_path)
    # A short file the template names stays the pre-flight's, for its extent
    # finding, though identify alone would not take it for raw data.
    _write(tmp_path, "raw_20260101_0100.csv", _rows(100))
    assert identify_file(tmp_path / "raw_20260101_0100.csv").kind == "unrecognised"

    got = {p.name: declared_raw(p, clock) for p in tmp_path.iterdir()}
    assert got == {"raw_20260101_0000.csv": True, "raw_20260101_0100.csv": True,
                   "other_20260101_0000.csv": True, **{n: False for n in _NOT_RAW}}

    # The template's extension names the reader: under a .ghg template a
    # raw table is not of the declared kind, an EddyPro .metadata neither.
    ghg = FileClock.single({"file_name_template": "yyyy-mm-ddTHHMM00_AIU-1464.ghg",
                            "Site.utc_offset": "+01:00",
                            "Site.input_timestamp": "local_standard",
                            "Site.input_timestamp_reference": "start",
                            "Site.file_duration": "30"})
    assert not declared_raw(tmp_path / "other_20260101_0000.csv", ghg)
    assert not declared_raw(tmp_path / "raw_20260101_0000.metadata", ghg)
    (tmp_path / "2026-01-01T000000_AIU-1464.ghg").write_bytes(b"not a zip archive")
    assert declared_raw(tmp_path / "2026-01-01T000000_AIU-1464.ghg", ghg)  # named by the template
    (tmp_path / "2026-01-01T000000_AIU-1464-copy.ghg").write_bytes(b"not a zip archive")
    assert not declared_raw(tmp_path / "2026-01-01T000000_AIU-1464-copy.ghg", ghg)

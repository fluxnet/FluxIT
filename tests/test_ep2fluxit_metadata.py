"""Tests for ep2fluxit metadata conversion of displacement_height.

EP's ``displacement_height = 0`` is the "auto-estimate as 0.67 × canopy_height"
sentinel, not a literal zero. FluxIT takes 0 literally, so the converter must
*omit* the key entirely on 0 (FluxIT then applies its own 0.67 × canopy_height
default, matching EP) and pass any real nonzero value through verbatim. The
caveat for the 0 case is informational (it's an auto-fix, not a divergence).
"""
from __future__ import annotations

import pathlib

import pytest

from fluxit.ep2fluxit._metadata import convert_metadata

# A real EP .metadata with displacement_height=0 (the auto sentinel).
_FIXTURE = (pathlib.Path(__file__).resolve().parents[1]
            / "tests" / "e2e" / "configs" / "frfon_test1_minimal"
            / "FR-Fon.metadata")


def _config_assigns(text: str, key: str) -> bool:
    """True if the INI text has a real (non-comment) ``key = …`` line."""
    for ln in text.splitlines():
        stripped = ln.lstrip()
        if stripped.startswith(";"):
            continue
        if stripped.split("=", 1)[0].strip() == key:
            return True
    return False


def test_displacement_zero_is_omitted():
    """EP displacement_height=0 → no displacement_height key in FluxIT metadata,
    plus an info (not warn) caveat explaining the omission."""
    assert _FIXTURE.is_file(), f"fixture missing: {_FIXTURE}"
    r = convert_metadata(_FIXTURE)

    assert not _config_assigns(r.text, "displacement_height"), \
        "displacement_height=0 must be omitted from FluxIT metadata"

    disp_caveats = [c for c in r.log.items
                    if "displacement_height" in c.ep_keys]
    assert len(disp_caveats) == 1, disp_caveats
    assert disp_caveats[0].severity == "info", disp_caveats[0].severity
    assert "0.67" in disp_caveats[0].detail


def test_displacement_nonzero_is_preserved(tmp_path):
    """A real nonzero displacement_height is written through verbatim with no
    caveat (nothing surprising happened)."""
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    patched = text.replace("displacement_height=0", "displacement_height=2.5")
    assert "displacement_height=2.5" in patched, "fixture format changed"
    p = tmp_path / "FR-Fon-nonzero.metadata"
    p.write_text(patched, encoding="utf-8")

    r = convert_metadata(p)
    assert _config_assigns(r.text, "displacement_height")
    assert "displacement_height = 2.5" in r.text
    # No displacement caveat for a genuine value.
    assert not any("displacement_height" in c.ep_keys for c in r.log.items)


# ── altitude=-9999 'missing' sentinel → omit elevation ──────────────────────

def test_real_altitude_is_preserved():
    """A real EP altitude (FR-Fon: 103) maps to elevation verbatim, no caveat."""
    r = convert_metadata(_FIXTURE)   # altitude=103
    assert _config_assigns(r.text, "elevation")
    assert "elevation = 103" in r.text
    assert not any("altitude" in c.ep_keys for c in r.log.items)


@pytest.mark.parametrize("sentinel", ["-9999", "-9999.0", "-2000", "N/A"])
def test_altitude_missing_sentinel_omits_elevation(tmp_path, sentinel):
    """EP altitude <= -1000 m (or unparseable) is a missing sentinel: omit
    elevation (so FluxIT uses its sea-level default) + an info caveat. Mirrors the
    displacement_height=0 omit."""
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    patched = text.replace("altitude=103", f"altitude={sentinel}")
    assert f"altitude={sentinel}" in patched, "fixture format changed"
    p = tmp_path / "FR-Fon-altmissing.metadata"
    p.write_text(patched, encoding="utf-8")

    r = convert_metadata(p)
    assert not _config_assigns(r.text, "elevation"), \
        f"altitude={sentinel} must omit elevation"
    alt_caveats = [c for c in r.log.items if "altitude" in c.ep_keys]
    assert len(alt_caveats) == 1, alt_caveats
    assert alt_caveats[0].severity == "info"


# ── [Timing] file_duration → [Site] file_duration ───────────────────────────

def test_file_duration_is_carried_into_site():
    """A declared file_duration (FR-Fon: 30 minutes) reaches [Site], with the
    stamp convention beside it, so pre-flight finds it declared (task 206)."""
    r = convert_metadata(_FIXTURE)
    assert "file_duration = 30" in r.text
    assert "input_timestamp_reference = end" in r.text   # tstamp_end=1
    site = r.text.split("[Site]", 1)[1].split("\n[", 1)[0]
    assert "file_duration = 30" in site


@pytest.mark.parametrize("declared, want", [
    ("file_duration=60", "file_duration = 60"),
    ("file_duration=7.5", "file_duration = 7.5"),
    ("file_duration=", None),
    ("file_duration=0", None),
    ("file_duration=-9999", None),
    ("file_duration=thirty", None),
])
def test_file_duration_only_when_a_positive_number(tmp_path, declared, want):
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    patched = text.replace("file_duration=30", declared)
    assert declared in patched, "fixture format changed"
    p = tmp_path / "FR-Fon-duration.metadata"
    p.write_text(patched, encoding="utf-8")

    r = convert_metadata(p)
    if want is None:
        assert not _config_assigns(r.text, "file_duration")
    else:
        assert want in r.text


# ── diagnostic-column policy caveats ────────────────────────────────────────
# BE-Dor has a diag_72 column on an LI-7200 (closed-path); the registry now
# supplies its bitmask policy, so no manual caveat should be needed. Patching
# the analyser to a model without a declared diag_rule must surface a caveat.
_BEDOR_MD = (pathlib.Path(__file__).resolve().parents[1]
             / "tests" / "e2e" / "configs" / "bedor_test1_fratini12_3weeks"
             / "BE-Dor.metadata")


def test_diag_column_recognized_model_no_manual_caveat():
    """LI-7200 diagnostic column resolves via the registry → no Diagnostics
    caveat, and the GA_DIAG VID is emitted."""
    assert _BEDOR_MD.is_file(), f"fixture missing: {_BEDOR_MD}"
    r = convert_metadata(_BEDOR_MD)
    assert "[vid.GA_DIAG@B]" in r.text
    diag_caveats = [c for c in r.log.items if c.category == "Diagnostics"]
    assert diag_caveats == [], diag_caveats


def test_diag_column_model_without_policy_emits_manual_caveat(tmp_path):
    """A recognised analyser that declares no diag_rule (LI-6262) leaves the
    diagnostic column unscreenable → a MANUAL caveat naming it."""
    # EP references the analyser by model token in both instr_2_model and every
    # col_N_instrument, so rename the token consistently (else the diag column
    # detaches to the default handle).
    text = _BEDOR_MD.read_text(encoding="utf-8", errors="replace")
    patched = text.replace("li7200", "li6262")
    assert "instr_2_model=li6262_1" in patched, "fixture format changed"
    p = tmp_path / "BE-Dor-li6262.metadata"
    p.write_text(patched, encoding="utf-8")

    r = convert_metadata(p)
    diag_caveats = [c for c in r.log.items if c.category == "Diagnostics"]
    assert len(diag_caveats) == 1, diag_caveats
    assert diag_caveats[0].severity == "manual"
    assert "GA_DIAG@B" in diag_caveats[0].summary


# ── not_numeric column resolution (--raw-sample) ────────────────────────

def _profile_columns(text: str) -> list[str]:
    for ln in text.splitlines():
        if ln.strip().startswith("columns ="):
            return [c.strip() for c in ln.split("=", 1)[1].split(",")]
    raise AssertionError("no columns line in rendered metadata")


_ICOS_HEADER = ("U,V,W,T_SONIC,CO2,H2O,SA_DIAG,GA_DIAG,"
                "T_CELL,T_CELL_IN,T_CELL_OUT,PRESS_CELL\n")


def test_not_numeric_column_resolved_from_raw_sample(tmp_path):
    """EP metadata cannot express the ICOS sonic diagnostic (operators mark
    the column not_numeric), silently dropping a live QC input — SA_DIAG==0
    is a SevErr source in the Vitale et al. 2020 scheme. --raw-sample resolves the
    column from the raw-file header instead."""
    raw = tmp_path / "FR-Fon_EC_202304010000_v01.csv"
    raw.write_text(_ICOS_HEADER +
                   "1.0,1.0,0.1,291.8,409.9,8.8,1,8190,12.2,13.9,11.8,98.4\n",
                   encoding="utf-8")
    r = convert_metadata(_FIXTURE, raw_sample=raw)
    cols = _profile_columns(r.text)
    assert cols[6].startswith("SA_DIAG@"), cols
    assert f"[vid.{cols[6]}]" in r.text
    infos = [c for c in r.log.items
             if c.severity == "info" and "SA_DIAG" in c.summary]
    assert infos, "expected an info caveat about the header resolution"


def test_not_numeric_column_dropped_with_warning():
    """Without --raw-sample the column stays ignored, but loudly: a warn
    caveat names the SA_DIAG risk instead of the previous silent drop."""
    r = convert_metadata(_FIXTURE)
    cols = _profile_columns(r.text)
    assert cols[6] == "ignore", cols
    warns = [c for c in r.log.items
             if c.severity == "warn" and "not_numeric" in c.summary]
    assert warns, "expected a warn caveat for the dropped not_numeric column"
    assert "SA_DIAG" in warns[0].summary


_GENERIC_MD = """[Project]
title=
id=
creation_date=2026-09-13T22:00:00
last_change_date=2026-09-13T22:00:00
start_date=
end_date=
file_name=generic.metadata
sw_version=7.0.9
ini_version=3.2.2

[Files]
data_path=
saved_native=0
timestamp=0
iso_format=0
end_of_line=lf
enable_processing=1
tstamp_end=0

[Site]
site_name=
site_id=
altitude=182.4
latitude=25.123456
longitude=-90.123456
canopy_height=0.1
displacement_height=0
roughness_length=0

[Station]
station_name=
station_id=

[Timing]
acquisition_frequency=10.000
file_duration=30
pc_time_settings=local

[Instruments]
instr_1_manufacturer=other_sonic
instr_1_model=generic_sonic_1
instr_1_sw_version=
instr_1_id=
instr_1_height=4.50
instr_1_wformat=uvw
instr_1_wref=na
instr_1_north_offset=
instr_1_northward_separation=0.00
instr_1_eastward_separation=0.00
instr_1_vertical_separation=0.00
instr_1_vpath_length=1.0000
instr_1_hpath_length=1.0000
instr_1_tau=0.1000
instr_2_manufacturer=other_irga
instr_2_model=generic_open_path_1
instr_2_sw_version=
instr_2_id=
instr_2_tube_length=0.0
instr_2_tube_diameter=0.0
instr_2_tube_flowrate=0.00
instr_2_northward_separation=0.00
instr_2_eastward_separation=0.00
instr_2_vertical_separation=0.00
instr_2_vpath_length=12.0000
instr_2_hpath_length=2.0000
instr_2_tau=0.1000
instr_2_kw=0.150000
instr_2_ko=0.008500
instr_3_manufacturer=metek
instr_3_model=usoni3_cage_mp_1
instr_3_sw_version=
instr_3_id=
instr_3_height=4.10
instr_3_wformat=uvw
instr_3_wref=na
instr_3_north_offset=45
instr_3_vpath_length=1.0000
instr_3_hpath_length=1.0000
instr_3_tau=0.1000

[FileDescription]
separator=comma
header_rows=1
data_label=Not set
"""


def _col(i, var, inst, mtype, unit):
    return (f"col_{i}_variable={var}\ncol_{i}_instrument={inst}\ncol_{i}_measure_type={mtype}\n"
            f"col_{i}_unit_in={unit}\ncol_{i}_min_value=0.000000\ncol_{i}_max_value=0.000000\n"
            f"col_{i}_conversion=\ncol_{i}_unit_out=\ncol_{i}_a_value=1.000000\ncol_{i}_b_value=0.000000\n"
            f"col_{i}_nom_timelag=0.00\ncol_{i}_min_timelag=0.00\ncol_{i}_max_timelag=0.00\n")


def test_unknown_models_become_custom_with_eddypro_specs(tmp_path):
    """EddyPro's generic_sonic / generic_open_path map to fluxit's generic
    registry entries, which carry no figures, so they are written by name
    with EddyPro's path lengths (cm -> mm) and response time (s -> ms); a
    model the registry lacks becomes ``model = custom`` the same way; a METEK
    token maps to its entry."""
    md = tmp_path / "generic.metadata"
    md.write_text(_GENERIC_MD + _col(1, "u", "generic_sonic_1", "", "m_sec")
                  + _col(2, "v", "generic_sonic_1", "", "m_sec") + _col(3, "w", "generic_sonic_1", "", "m_sec")
                  + _col(4, "ts", "generic_sonic_1", "", "celsius")
                  + _col(5, "co2", "generic_open_path_1", "molar_density", "mmol_m3")
                  + _col(6, "h2o", "generic_open_path_1", "molar_density", "mmol_m3"),
                  encoding="utf-8")
    r = convert_metadata(md)
    text = r.text
    sonic = text.split("[instrument.A]", 1)[1].split("[instrument.", 1)[0]
    assert "model = generic_sonic" in sonic and "instrument = generic_sonic_1" in sonic
    assert "path_length = 10" in sonic and "hpath_length = 10" in sonic
    assert "response_time = 100" in sonic
    ga = text.split("[instrument.B]", 1)[1].split("[instrument.", 1)[0]
    assert "model = generic_open_path" in ga and "path_type = open" in ga
    assert "path_length = 120" in ga and "path_width = 20" in ga and "response_time = 100" in ga
    metek = text.split("[instrument.C]", 1)[1].split("\n[", 1)[0]
    assert "model = usonic3_mp" in metek and "custom" not in metek
    spec_caveats = [c for c in r.log.items
                    if c.category == "Instruments" and "EddyPro's path lengths" in c.summary]
    assert len(spec_caveats) == 2, [c.summary for c in spec_caveats]
    assert all("generic" in c.summary for c in spec_caveats)


def test_data_label_adds_a_leading_ignore_column(tmp_path):
    """A .ghg data member starts every row with the DATA label EddyPro's data_label names;
    it is not one of the counted columns (54 fields against 53 columns at AGROFLUX and
    KAPITI, 2026-09 campaign), so the profile gets a leading IGNORE and expected_cols + 1."""
    base = pathlib.Path(__file__).parent / "fixtures" if (pathlib.Path(__file__).parent / "fixtures").exists() else None
    text = (
        ";GHG_METADATA\n[Project]\nini_version=3.2.2\n[Files]\n[Site]\nsite_name=X\naltitude=10\nlatitude=50\nlongitude=4\n"
        "canopy_height=0.1\n[Timing]\nacquisition_frequency=10\nfile_duration=30\n[Instruments]\n"
        "instr_1_manufacturer=csi\ninstr_1_model=csat3_1\ninstr_1_height=3\ninstr_1_wformat=uvw\ninstr_1_wref=na\n"
        "instr_1_north_offset=0\n[FileDescription]\nseparator=tab\nheader_rows=8\ndata_label=DATA\n"
    )
    for i, (var, unit) in enumerate([("u", "m_sec"), ("v", "m_sec"), ("w", "m_sec"), ("ts", "celsius")], start=1):
        text += (f"col_{i}_variable={var}\ncol_{i}_instrument=csat3_1\ncol_{i}_measure_type=\ncol_{i}_unit_in={unit}\n"
                 f"col_{i}_min_value=0\ncol_{i}_max_value=0\ncol_{i}_conversion=\ncol_{i}_unit_out=\ncol_{i}_a_value=1\n"
                 f"col_{i}_b_value=0\ncol_{i}_nom_timelag=0\ncol_{i}_min_timelag=0\ncol_{i}_max_timelag=0\n")
    md = tmp_path / "x.metadata"
    md.write_text(text, encoding="utf-8")
    out = convert_metadata(str(md)).text
    cols = _profile_columns(out)
    assert cols[0].upper() == "IGNORE" and len(cols) == 5, cols
    assert "expected_cols = 5" in out
    assert "data_label" in out and "leading IGNORE" in out


def test_eddypro_model_none_is_no_model_and_the_gate_asks_for_one(tmp_path):
    """``instr_1_model=none_1`` is the model left unset in the GHG software
    (US-Jo3 2021-10), not a model the registry lacks: it is written as
    ``model = none`` (a change row cannot remove a key, so writing nothing
    would inherit an earlier state's model), none of EddyPro's placeholder
    figures are copied, and the gate reports an unknown model that says
    where the token came from, not a wall of figures (REPORT-001,
    finding 3)."""
    from fluxit.validate_metadata import validate_pair

    text = (
        ";GHG_METADATA\n[Project]\nini_version=3.2.2\n[Files]\n[Site]\nsite_name=X\naltitude=10\nlatitude=50\nlongitude=4\n"
        "canopy_height=0.1\n[Timing]\nacquisition_frequency=10\nfile_duration=30\n[Instruments]\n"
        "instr_1_manufacturer=csi\ninstr_1_model=none_1\ninstr_1_height=2.75\ninstr_1_wformat=uvw\ninstr_1_wref=spar\n"
        "instr_1_north_offset=88.2\ninstr_1_vpath_length=0.01\ninstr_1_hpath_length=0.01\ninstr_1_tau=0.1\n"
        "[FileDescription]\nseparator=tab\nheader_rows=8\ndata_label=DATA\n"
    )
    for i, (var, unit) in enumerate([("u", "m_sec"), ("v", "m_sec"), ("w", "m_sec"), ("ts", "celsius")], start=1):
        text += (f"col_{i}_variable={var}\ncol_{i}_instrument=none_1\ncol_{i}_measure_type=\ncol_{i}_unit_in={unit}\n"
                 f"col_{i}_min_value=0\ncol_{i}_max_value=0\ncol_{i}_conversion=\ncol_{i}_unit_out=\ncol_{i}_a_value=1\n"
                 f"col_{i}_b_value=0\ncol_{i}_nom_timelag=0\ncol_{i}_min_timelag=0\ncol_{i}_max_timelag=0\n")
    md = tmp_path / "x.metadata"
    md.write_text(text, encoding="utf-8")
    r = convert_metadata(str(md))
    # the caveats block quotes "[instrument.A]" in prose: anchor on the section line
    sonic = r.text.split("\n[instrument.A]\n", 1)[1].split("\n[", 1)[0]
    assert "model = none" in sonic and "custom" not in sonic, sonic
    assert "path_length" not in sonic and "response_time" not in sonic, sonic
    assert "manufacturer = csi" in sonic and "type = anemometer" in sonic
    assert "instrument =" not in sonic
    assert any("declares no model" in c.summary for c in r.log.items)

    ini = tmp_path / "base.ini"
    ini.write_text(r.text, encoding="utf-8")
    report = validate_pair(ini)
    codes = {f.code: f for f in report.findings}
    unknown = codes["instrument-model-unknown"]
    assert unknown.level == "error" and "EddyPro" in unknown.message
    assert "instrument-specs-missing" not in codes
    assert "instrument-no-model" not in codes


def test_a_speed_of_sound_column_keeps_its_name_and_unit(tmp_path):
    """A CSAT3 logging ``sos`` (US-Jo3 from 2021-10-30) was converted as
    T_SONIC in m/s, which the gate refused on every file of that state
    (REPORT-003, left open). EddyPro derives Ts = c^2 / 403 on read, and so
    does FluxIT's first raw step since 2026-10-19 (D14); the column is SOS@A
    with its unit and the caveat says what the engine derives from it."""
    text = (
        ";GHG_METADATA\n[Project]\nini_version=3.2.2\n[Files]\n[Site]\nsite_name=X\naltitude=10\nlatitude=50\nlongitude=4\n"
        "canopy_height=0.1\n[Timing]\nacquisition_frequency=10\nfile_duration=30\n[Instruments]\n"
        "instr_1_manufacturer=csi\ninstr_1_model=csat3_1\ninstr_1_height=3\ninstr_1_wformat=uvw\ninstr_1_wref=spar\n"
        "instr_1_north_offset=0\n[FileDescription]\nseparator=tab\nheader_rows=8\ndata_label=DATA\n"
    )
    for i, (var, unit) in enumerate([("u", "m_sec"), ("v", "m_sec"), ("w", "m_sec"), ("sos", "m_sec")], start=1):
        text += (f"col_{i}_variable={var}\ncol_{i}_instrument=csat3_1\ncol_{i}_measure_type=\ncol_{i}_unit_in={unit}\n"
                 f"col_{i}_min_value=0\ncol_{i}_max_value=0\ncol_{i}_conversion=\ncol_{i}_unit_out=\ncol_{i}_a_value=1\n"
                 f"col_{i}_b_value=0\ncol_{i}_nom_timelag=0\ncol_{i}_min_timelag=0\ncol_{i}_max_timelag=0\n")
    md = tmp_path / "x.metadata"
    md.write_text(text, encoding="utf-8")
    r = convert_metadata(str(md))
    cols = _profile_columns(r.text)
    assert "SOS@A" in cols and not any(c.startswith("T_SONIC") for c in cols), cols
    assert "[vid.SOS@A]\nsource_units = m/s" in r.text.replace("\r\n", "\n")
    (caveat,) = [c for c in r.log.items if "speed of sound" in c.summary]
    assert caveat.severity == "info" and "derives T_SONIC@A" in caveat.summary
    assert "derived_sos" in caveat.summary


# ── EddyPro's sonic diagnostic and the LI-7200 signal strengths (task 017) ──

def _vid_block(text: str, label: str) -> str:
    assert f"[vid.{label}]" in text, text
    return text.split(f"[vid.{label}]", 1)[1].split("\n[", 1)[0]


def test_anemometer_diagnostic_is_sa_diag_with_the_models_rule(tmp_path):
    """EddyPro's ``anemometer_diagnostic`` becomes ``SA_DIAG@<sonic>``; no
    rule is written for it (the model's in instruments.ini applies), and a
    model without one gets the MANUAL Diagnostics caveat and nothing else."""
    md = tmp_path / "metek.metadata"
    md.write_text(_GENERIC_MD + _col(1, "u", "usoni3_cage_mp_1", "", "m_sec")
                  + _col(2, "v", "usoni3_cage_mp_1", "", "m_sec") + _col(3, "w", "usoni3_cage_mp_1", "", "m_sec")
                  + _col(4, "ts", "usoni3_cage_mp_1", "", "celsius")
                  + _col(5, "anemometer_diagnostic", "usoni3_cage_mp_1", "", ""),
                  encoding="utf-8")
    r = convert_metadata(md)
    cols = _profile_columns(r.text)
    assert cols[4] == "SA_DIAG@C", cols
    block = _vid_block(r.text, "SA_DIAG@C")
    assert "source_units = dimensionless" in block and "diag_rule" not in block
    diag = [c for c in r.log.items if c.category == "Diagnostics"]
    assert len(diag) == 1 and diag[0].severity == "manual" and "usonic3_mp" in diag[0].summary
    assert "diag-rule-missing" in diag[0].detail and "No rule is invented" in diag[0].detail
    assert not [c for c in r.log.items if "no FluxIT equivalent" in c.summary]


def test_the_icos_header_resolved_sa_diag_still_declares_the_zero_rule(tmp_path):
    """The ICOS raw-file convention is the header-resolved column's, not an
    EddyPro-declared sonic diagnostic's."""
    raw = tmp_path / "FR-Fon_EC_202304010000_v01.csv"
    raw.write_text(_ICOS_HEADER + "1.0,1.0,0.1,291.8,409.9,8.8,1,8190,12.2,13.9,11.8,98.4\n",
                   encoding="utf-8")
    r = convert_metadata(_FIXTURE, raw_sample=raw)
    cols = _profile_columns(r.text)
    assert "diag_rule = zero" in _vid_block(r.text, cols[6])


def test_the_7200_signal_strengths_declare_one_column_per_instrument(tmp_path):
    """``co2_signal_strength_7200`` is ``SIGNAL_STRENGTH@<7200>`` in percent;
    ``h2o_signal_strength_7200`` is reported, not declared (DECISIONS.md 381);
    EddyPro's own ``ignore`` columns say nothing."""
    md = tmp_path / "li7200.metadata"
    md.write_text(_GENERIC_MD + _col(1, "u", "generic_sonic_1", "", "m_sec")
                  + _col(2, "co2", "generic_open_path_1", "molar_density", "mmol_m3")
                  + _col(3, "co2_signal_strength_7200", "generic_open_path_1", "", "")
                  + _col(4, "h2o_signal_strength_7200", "generic_open_path_1", "", "")
                  + _col(5, "ignore", "generic_open_path_1", "", ""),
                  encoding="utf-8")
    r = convert_metadata(md)
    cols = _profile_columns(r.text)
    assert cols[2] == "SIGNAL_STRENGTH@B" and cols[3] == "ignore" and cols[4] == "ignore", cols
    assert "source_units = percent" in _vid_block(r.text, "SIGNAL_STRENGTH@B")
    reported = [c for c in r.log.items if "h2o_signal_strength_7200" in c.summary]
    assert len(reported) == 1 and reported[0].severity == "info"
    assert "SIGNAL_STRENGTH@B" in reported[0].summary and "not declared" in reported[0].summary
    assert not [c for c in r.log.items if "no FluxIT equivalent" in c.summary]


# ── a gas's nominal time lag, signed (fluxit-242) ───────────────────

def _lagged(i, var, inst, mtype, unit, nom, lo, hi):
    """``_col`` with its declared time lag (s)."""
    return (_col(i, var, inst, mtype, unit)
            .replace(f"col_{i}_nom_timelag=0.00", f"col_{i}_nom_timelag={nom}")
            .replace(f"col_{i}_min_timelag=0.00", f"col_{i}_min_timelag={lo}")
            .replace(f"col_{i}_max_timelag=0.00", f"col_{i}_max_timelag={hi}"))


def _leading_station(tmp_path, co2=("-0.10", "-0.40", "0.20"), h2o=("-0.10", "-0.40", "0.20")):
    """csi-week's case: the gases lead w in the records; the station's
    metadata declares CO2/H2O at -0.10 s, window -0.40..+0.20 s."""
    md = tmp_path / "leading.metadata"
    md.write_text(_GENERIC_MD + _col(1, "u", "generic_sonic_1", "", "m_sec")
                  + _col(2, "v", "generic_sonic_1", "", "m_sec")
                  + _col(3, "w", "generic_sonic_1", "", "m_sec")
                  + _lagged(4, "co2", "generic_open_path_1", "molar_density", "mmol_m3", *co2)
                  + _lagged(5, "h2o", "generic_open_path_1", "molar_density", "mmol_m3", *h2o),
                  encoding="utf-8")
    return convert_metadata(md)


def _block(text: str, handle: str) -> str:
    return text.split(f"[instrument.{handle}]", 1)[1].split("\n[", 1)[0]


def test_a_gas_nominal_time_lag_is_carried_signed_with_its_window(tmp_path):
    text = _leading_station(tmp_path).text
    ga = _block(text, "B")
    assert "physical_delay.CO2 = -100" in ga and "physical_delay.H2O = -100" in ga
    assert "; CO2 (column 4): EddyPro's time-lag window -400 to 200 ms" in ga
    assert "physical_delay" not in _block(text, "A")


def test_the_carried_nominal_is_the_lag_fluxit_resolves(tmp_path):
    """Through fluxit's own metadata reading: the nominal of the gas column
    is EddyPro's, sign and all."""
    from fluxit.metadata import build_md_struct, load_metadata_base_ini
    from fluxit.steps.raw.compensate_timelag import _nominal_lag

    ini = tmp_path / "base.ini"
    ini.write_text(_leading_station(tmp_path, h2o=("0.0739286", "-0.665357", "0.813215")).text,
                   encoding="utf-8")
    md = build_md_struct(load_metadata_base_ini(str(ini))["flat"])
    assert _nominal_lag(md, None, "CO2_MOLAR_DENSITY@B") == pytest.approx(-100.0)
    assert _nominal_lag(md, None, "H2O_MOLAR_DENSITY@B") == pytest.approx(73.9286)


def test_the_ghg_scrape_carries_no_nominal_lag(tmp_path):
    """A .ghg archive's nominal is the GHG software's transit estimate for
    that file's flow (73.6-75.4 ms over the GHG week): carried, it would
    be a metadata state per half-hour."""
    import inspect

    import fluxit.build_metadata_timeline as bmt

    md = tmp_path / "leading.metadata"
    md.write_text(_GENERIC_MD + _col(1, "u", "generic_sonic_1", "", "m_sec")
                  + _lagged(2, "co2", "generic_open_path_1", "molar_density", "mmol_m3",
                            "0.0739286", "-0.221786", "0.369643"), encoding="utf-8")
    assert "physical_delay" not in convert_metadata(md, carry_nominal_lags=False).text
    assert "physical_delay.CO2 = 73.9286" in convert_metadata(md).text
    assert "carry_nominal_lags=False" in inspect.getsource(bmt)


def test_eddypros_unset_lags_carry_nothing_and_a_declared_zero_is_carried(tmp_path):
    unset = _leading_station(tmp_path, co2=("0.00", "0.00", "0.00"), h2o=("0.00", "0.00", "0.00"))
    assert "physical_delay" not in unset.text
    zero = _leading_station(tmp_path, co2=("0.00", "-0.50", "0.50"), h2o=("0.00", "0.00", "0.00"))
    ga = _block(zero.text, "B")
    assert "physical_delay.CO2 = 0" in ga and "physical_delay.H2O" not in ga


def test_a_non_gas_columns_lag_is_not_carried(tmp_path):
    """csi-week's LI-7700 RSSI column declares +1.00 s like its CH4: a
    signal strength has no lag to compensate."""
    md = tmp_path / "rssi.metadata"
    md.write_text(_GENERIC_MD + _col(1, "u", "generic_sonic_1", "", "m_sec")
                  + _lagged(2, "co2_signal_strength_7200", "generic_open_path_1", "", "",
                            "1.00", "0.78", "1.22"),
                  encoding="utf-8")
    assert "physical_delay" not in convert_metadata(md).text

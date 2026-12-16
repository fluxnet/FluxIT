"""Metadata validation: state checks, timeline checks, the `zero` rule kind."""
from __future__ import annotations

import numpy as np

from fluxit.metadata import build_md_index, parse_diag_rule
from fluxit.metadata_validation import validate_md_index, validate_metadata


# ---------------------------------------------------------------------------
# The `zero` diag_rule kind (ICOS SA_DIAG convention: 0 = error state)
# ---------------------------------------------------------------------------

def test_zero_rule_parse_and_evaluate():
    rule = parse_diag_rule("zero")
    bad = rule.evaluate(np.array([0.0, 1.0, 7.0, np.nan]))
    assert bad.tolist() == [True, False, False, True]  # NaN always bad


def test_zero_rule_rejects_arguments():
    import pytest
    with pytest.raises(ValueError):
        parse_diag_rule("zero 1")


# ---------------------------------------------------------------------------
# Single-state validation
# ---------------------------------------------------------------------------

def _clean_md() -> dict:
    return {
        "Site": {"latitude": "48.476", "longitude": "2.780"},
        "instrument.A": {"id": "sonic", "type": "anemometer",
                         "model": "csat3"},
        "instrument.B": {"id": "irga", "type": "gas_analyzer",
                         "model": "li7200", "path_type": "closed"},
        "profile.v1": {"columns": "U@A, V@A, W@A, T_SONIC@A, "
                                  "CO2_MOLE_FRACTION@B, GA_DIAG@B, "
                                  "SA_DIAG@A, FRATTINI_K@B"},
        "vid.U@A": {"source_units": "m/s"},
        "vid.V@A": {"source_units": "m/s"},
        "vid.W@A": {"source_units": "m/s"},
        "vid.T_SONIC@A": {"source_units": "K"},
        "vid.CO2_MOLE_FRACTION@B": {"source_units": "umol/mol"},
        "vid.SA_DIAG@A": {"diag_rule": "zero"},
        # GA_DIAG@B needs no vid block: the li7200 registry entry
        # declares `bitmask 4576 4576`.
    }


def _codes(report, level=None):
    return [f.code for f in report.findings
            if level is None or f.level == level]


def test_clean_metadata_has_no_errors():
    report = validate_metadata(_clean_md())
    assert not report.errors, report.render()
    # The unknown variable is noticed, not erred.
    assert "vid-auxiliary" in _codes(report, "info")


def test_missing_latitude_is_error():
    md = _clean_md()
    del md["Site"]["latitude"]
    report = validate_metadata(md)
    assert "site-latitude-missing" in _codes(report, "error")


def test_unknown_model_is_error():
    md = _clean_md()
    md["instrument.A"]["model"] = "frattini3000"
    report = validate_metadata(md)
    assert "instrument-model-unknown" in _codes(report, "error")


def test_dangling_instrument_reference_is_error():
    md = _clean_md()
    md["profile.v1"]["columns"] += ", PA@Z"
    report = validate_metadata(md)
    assert "vid-instrument-unknown" in _codes(report, "error")


def test_timestamp_pseudo_vid_with_dangling_handle_is_a_notice_not_an_error():
    """``TIMESTAMP@<handle>`` must not fail the gate on an unknown handle.

    The timestamp column is parsed, set as the frame's datetime index and
    dropped before any instrument resolution (``io.load_raw_file_with_profile``),
    so its handle is decorative. Demanding a matching [instrument.<handle>]
    section failed the strict gate on 15 shipped example configurations for a
    handle the pipeline never looks at.
    """
    md = _clean_md()
    md["profile.v1"]["columns"] = "TIMESTAMP@C, " + md["profile.v1"]["columns"]
    report = validate_metadata(md)
    assert not report.errors, report.render()
    assert "vid-timestamp-handle" in _codes(report, "info")


def test_timestamp_pseudo_vid_with_a_real_handle_is_silent():
    md = _clean_md()
    md["profile.v1"]["columns"] = "TIMESTAMP@A, " + md["profile.v1"]["columns"]
    report = validate_metadata(md)
    assert not report.errors, report.render()
    assert "vid-timestamp-handle" not in _codes(report)


def test_dangling_handle_on_a_real_variable_is_still_an_error():
    """The TIMESTAMP exemption must not weaken the check for real variables."""
    md = _clean_md()
    md["profile.v1"]["columns"] += ", T_SONIC@Z"
    report = validate_metadata(md)
    assert "vid-instrument-unknown" in _codes(report, "error")


def test_diag_without_rule_is_error():
    md = _clean_md()
    del md["vid.SA_DIAG@A"]           # csat3 declares no registry diag_rule
    report = validate_metadata(md)
    assert "diag-rule-missing" in _codes(report, "error")


def test_malformed_diag_rule_is_error():
    md = _clean_md()
    md["vid.SA_DIAG@A"]["diag_rule"] = "garbage"
    report = validate_metadata(md)
    assert "diag-rule-malformed" in _codes(report, "error")


def test_science_without_units_is_an_error():
    """Undeclared source_units is not a warning: nothing converts the column,
    so a CO2 channel in umol/mol is carried as a mixing ratio a million times
    too large and nothing downstream can tell. Raised to an error 2026-09-12."""
    md = _clean_md()
    del md["vid.CO2_MOLE_FRACTION@B"]
    report = validate_metadata(md)
    assert "vid-units-missing" in _codes(report, "error")


def test_science_without_instrument_is_error():
    md = _clean_md()
    md["profile.v1"]["columns"] = md["profile.v1"]["columns"].replace(
        "W@A", "W")
    report = validate_metadata(md)
    assert "vid-no-instrument" in _codes(report, "error")


# ---------------------------------------------------------------------------
# Timeline validation
# ---------------------------------------------------------------------------

def _flat(md: dict) -> dict:
    out = {}
    for sec, blk in md.items():
        for k, v in blk.items():
            out[f"{sec}.{k}"] = v
    return out


def test_timeline_transitions_and_state_dedup():
    base = {"flat": _flat(_clean_md())}
    ts1, ts2 = 1_600_000_000, 1_610_000_000
    changes = [
        (ts1, {"Site.canopy_height": "1.2"}),                 # non-structural
        (ts2, {"vid.CH4_MOLE_FRACTION@B.source_units": "nmol/mol"}),
    ]
    report = validate_md_index(build_md_index(base, changes))
    assert report.n_states == 3
    assert not report.errors, report.render()

    codes = _codes(report)
    assert "transition" in codes               # canopy height: info
    assert "transition-structural" in codes    # new vid key: warning

    # A finding common to all states is merged, annotated with every state.
    aux = [f for f in report.findings if f.code == "vid-auxiliary"]
    assert len(aux) == 1
    assert len(aux[0].states) == 3


def test_timeline_error_introduced_by_change():
    base = {"flat": _flat(_clean_md())}
    # A change that breaks the SA_DIAG rule declaration mid-record.
    changes = [(1_600_000_000, {"vid.SA_DIAG@A.diag_rule": "garbage"})]
    report = validate_md_index(build_md_index(base, changes))
    errs = [f for f in report.findings if f.code == "diag-rule-malformed"]
    assert len(errs) == 1
    # Only the post-change state carries the error.
    assert errs[0].states == ("2020-09-13T12:26:40Z",)


def test_per_species_nominal_lags_are_not_mistaken_for_an_instrument():
    """``instrument.B.physical_delay.CO2`` lands as a nested block under the
    instrument (what compensate_timelag reads); the gate used to take that
    block for an instrument section and fail it on its missing ``type``."""
    md = _clean_md()
    md["instrument.B"]["physical_delay"] = "300"
    md["instrument.B.physical_delay"] = {"CO2": "290", "H2O": "450"}
    report = validate_metadata(md)
    assert not report.errors, report.render()
    assert "instrument-type-invalid" not in _codes(report)


# ---------------------------------------------------------------------------
# Vocabulary, grammar and units: what the engine would misread silently
# ---------------------------------------------------------------------------

def test_site_time_keys_that_do_not_parse_are_errors():
    md = _clean_md()
    md["Site"].update({
        "utc_offset": "CET",
        "input_timestamp": "local",
        "input_timestamp_reference": "middle",
        "file_duration": "30 minutes",
        "sampling_frequency": "0",
        "file_name_template": "yyyymmdd_site.csv",
    })
    errors = _codes(validate_metadata(md), "error")
    for code in ("site-utc-offset-invalid", "site-input-timestamp-invalid",
                 "site-input-timestamp-reference-invalid",
                 "site-file-duration-invalid", "site-sampling-frequency-invalid",
                 "site-file-name-template-invalid"):
        assert code in errors, code


def test_site_time_keys_that_parse_are_silent():
    md = _clean_md()
    md["Site"].update({
        "utc_offset": "+01:00", "input_timestamp": "utc",
        "input_timestamp_reference": "end", "file_duration": "30",
        "sampling_frequency": "10",
        "file_name_template": "yyyy-mm-ddTHHMM??_smart3-00513.ghg",
        "elevation": "312",
    })
    report = validate_metadata(md)
    assert not report.errors, report.render()
    assert not [c for c in _codes(report) if c.startswith("site-")]


def test_local_with_dst_is_recognised_but_refused():
    md = _clean_md()
    md["Site"]["input_timestamp"] = "local_with_dst"
    assert "site-input-timestamp-invalid" in _codes(validate_metadata(md), "error")


def test_elevation_outside_the_plausible_band_is_a_warning_and_text_an_error():
    md = _clean_md()
    md["Site"]["elevation"] = "-9999"
    assert "site-elevation-implausible" in _codes(validate_metadata(md), "warning")
    md["Site"]["elevation"] = "sea level"
    assert "site-elevation-invalid" in _codes(validate_metadata(md), "error")


def test_instrument_tokens_outside_their_vocabulary_are_errors():
    md = _clean_md()
    md["instrument.A"].update({"wformat": "uwv", "wref": "sparr", "angle_frame": "true"})
    md["instrument.B"].update({"path_type": "opne", "allow_openpath_mr": "ture"})
    errors = _codes(validate_metadata(md), "error")
    for code in ("instrument-wformat-invalid", "instrument-wref-invalid",
                 "instrument-path-type-invalid",
                 "instrument-allow-openpath-mr-invalid",
                 "instrument-angle-frame-invalid"):
        assert code in errors, code
    md["instrument.A"].update({"wformat": "polar_w", "wref": "axis",
                               "angle_frame": "geographic"})
    md["instrument.B"].update({"path_type": "open", "allow_openpath_mr": "yes"})
    assert not [c for c in _codes(validate_metadata(md), "error")
                if c.startswith("instrument-")]


def test_units_the_engine_cannot_parse_are_errors():
    md = _clean_md()
    md["vid.CO2_MOLE_FRACTION@B"]["source_units"] = "mmol/m3"
    md["biomet.vid.SW_IN_1_1_1"] = {"source_units": "W/m2"}
    errors = _codes(validate_metadata(md), "error")
    assert "vid-units-invalid" in errors
    assert "biomet-units-invalid" in errors
    md["vid.CO2_MOLE_FRACTION@B"]["source_units"] = "mmol/mol"
    md["biomet.vid.SW_IN_1_1_1"]["source_units"] = "W/m^2"
    report = validate_metadata(md)
    assert "vid-units-invalid" not in _codes(report)
    assert "biomet-units-invalid" not in _codes(report)


def _finding(report, code, subject):
    return next(f for f in report.findings if f.code == code and f.subject == subject)


def test_a_unit_that_parses_but_does_not_convert_is_refused_with_its_spellings():
    """mmol/m^3 parses, but a mole fraction is held in mol/mol: ingest
    would stop on it, so the gate refuses it (fluxit-286)."""
    md = _clean_md()
    md["vid.CO2_MOLE_FRACTION@B"]["source_units"] = "mmol/m^3"
    md["vid.U@A"]["source_units"] = "degC"
    md["biomet.vid.SW_IN_1_1_1"] = {"source_units": "m/s"}
    report = validate_metadata(md)
    co2 = _finding(report, "vid-units-invalid", "vid.CO2_MOLE_FRACTION@B")
    assert co2.level == "error"
    assert "'mmol/m^3' does not convert to mol/mol" in co2.message
    assert "umol/mol" in co2.message          # an accepted spelling
    u = _finding(report, "vid-units-invalid", "vid.U@A")
    assert "does not convert to m/s" in u.message
    sw = _finding(report, "biomet-units-invalid", "biomet.vid.SW_IN_1_1_1")
    assert "does not convert to W/m^2" in sw.message


def test_a_mass_density_declared_for_a_molar_density_still_validates():
    """The one conversion pint cannot do alone: ingest divides by the
    species' molar mass, and the gate tries the same conversion."""
    md = _clean_md()
    md["profile.v1"]["columns"] = md["profile.v1"]["columns"].replace(
        "CO2_MOLE_FRACTION@B", "CO2_MOLAR_DENSITY@B")
    md["vid.CO2_MOLAR_DENSITY@B"] = {"source_units": "mg/m^3"}
    assert "vid-units-invalid" not in _codes(validate_metadata(md))


def test_a_cell_variable_must_convert_to_what_the_raw_steps_read_it_in():
    """T_CELL / PRESS_CELL have no taxonomy type and are stored as
    declared, but the closed-path conversion reads them in K and Pa."""
    md = _clean_md()
    md["profile.v1"]["columns"] += ", T_CELL@B, PRESS_CELL@B"
    md["vid.T_CELL@B"] = {"source_units": "degC"}
    md["vid.PRESS_CELL@B"] = {"source_units": "kPa"}
    assert "vid-units-invalid" not in _codes(validate_metadata(md))
    md["vid.PRESS_CELL@B"]["source_units"] = "degC"
    found = _finding(validate_metadata(md), "vid-units-invalid", "vid.PRESS_CELL@B")
    assert "does not convert to Pa" in found.message and "kPa" in found.message


def test_calibration_units_are_the_spellings_the_curve_reader_knows():
    md = _clean_md()
    md["calibration.B"] = {"density_units": "mmol/m3", "pressure_units": "kPa"}
    assert "calibration-units-invalid" not in _codes(validate_metadata(md))
    md["calibration.B"] = {"density_units": "mol/m^3", "pressure_units": "hPa"}
    assert "calibration-units-invalid" not in _codes(validate_metadata(md))
    md["calibration.B"] = {"density_units": "g/m^3", "pressure_units": "psi"}
    found = [f for f in validate_metadata(md).findings
             if f.code == "calibration-units-invalid"]
    assert len(found) == 2 and all(f.level == "error" for f in found)
    assert any("'psi'" in f.message and "kpa, hpa, mbar, pa" in f.message for f in found)


def test_an_untyped_column_keeps_any_unit_that_parses():
    md = _clean_md()
    md["biomet.vid.DAQM_T"] = {"source_units": "V"}
    assert "biomet-units-invalid" not in _codes(validate_metadata(md))


def test_the_timestamp_pseudo_vid_units_are_never_parsed():
    md = _clean_md()
    md["profile.v1"]["columns"] = "TIMESTAMP@L, " + md["profile.v1"]["columns"]
    md["vid.TIMESTAMP@L"] = {"source_units": "datetime", "format": "%Y%m%d%H%M%S"}
    assert "vid-units-invalid" not in _codes(validate_metadata(md))


def test_a_unit_the_project_defines_is_honoured():
    import pint
    md = _clean_md()
    md["vid.CO2_MOLE_FRACTION@B"]["source_units"] = "ppbv"
    assert "vid-units-invalid" in _codes(validate_metadata(md), "error")
    ureg = pint.UnitRegistry()
    ureg.define("ppbv = 1e-9")
    assert "vid-units-invalid" not in _codes(validate_metadata(md, ureg=ureg))


def test_wref_na_is_accepted_as_no_reference():
    """EddyPro writes ``wref = na`` for every sonic that is not a Gill and the
    GHG scrape copies it; the engine reads wref only to apply the registry's
    UV rotation under ``axis``, so ``na`` is ``spar`` by another name
    (REPORT-001, finding 2: a METEK archive could not be onboarded)."""
    md = _clean_md()
    md["instrument.A"]["wref"] = "na"
    assert "instrument-wref-invalid" not in _codes(validate_metadata(md), "error")
    md["instrument.A"]["wref"] = "NA"
    assert "instrument-wref-invalid" not in _codes(validate_metadata(md), "error")


def test_an_instrument_without_a_model_is_told_to_name_one_first():
    """No model: the registry supplies nothing, and the way out the gate
    names first is a model name, the figures second (REPORT-001, finding 3)."""
    md = _clean_md()
    md["instrument.A"].pop("model", None)
    report = validate_metadata(md)
    assert "instrument-no-model" in _codes(report, "info")
    (specs,) = [f for f in report.findings if f.code == "instrument-specs-missing"
                and f.subject == "instrument.A"]
    assert specs.message.startswith("no model is declared: name it (model = ")
    assert "path_length [mm]" in specs.message


def test_a_mass_density_vid_is_refused_with_the_declaration_that_works():
    """A Campbell open path logs CO2 in mg m-3 and H2O in g m-3. Declared as
    *_MASS_DENSITY the column reached the flux stage with no vapour pressure
    and no flux (REPORT-002, finding 1); the gate now says to declare the
    molar-density VID with the mass unit, which onboarding converts."""
    md = _clean_md()
    md["profile.v1"]["columns"] = md["profile.v1"]["columns"].replace(
        "CO2_MOLE_FRACTION@B", "CO2_MASS_DENSITY@B")
    md["vid.CO2_MASS_DENSITY@B"] = md.pop("vid.CO2_MOLE_FRACTION@B")
    md["vid.CO2_MASS_DENSITY@B"]["source_units"] = "mg/m^3"
    report = validate_metadata(md)
    (f,) = [x for x in report.findings if x.code == "vid-mass-density"]
    assert f.level == "error" and f.subject == "vid.CO2_MASS_DENSITY@B"
    assert "CO2_MOLAR_DENSITY" in f.message and "44.0095 g/mol" in f.message


def test_a_missing_diag_rule_names_the_override_key_and_the_grammar():
    """The finding a UI's Fix must act on (REPORT-002, finding 4): the
    override row's key and every rule kind, so the UI needs no rules of its
    own."""
    md = _clean_md()
    md["profile.v1"]["columns"] += ", GA_DIAG@B"
    md["vid.GA_DIAG@B"] = {"source_units": "dimensionless"}
    md["instrument.B"]["model"] = "tga200a"
    md["instrument.B"].update({"path_type": "closed", "path_length": "1464",
                               "path_width": "12.7", "response_time": "45"})
    report = validate_metadata(md)
    (f,) = [x for x in report.findings if x.code == "diag-rule-missing"]
    assert "vid.GA_DIAG@B.diag_rule" in f.message
    for kind in ("nonzero", "zero", "below", "above", "outside", "bitmask"):
        assert kind in f.message


# ── a sonic diagnostic declared without a rule (task 017) ──

def test_sa_diag_takes_the_sonic_models_registry_rule():
    """An EddyPro ``anemometer_diagnostic`` converted to ``SA_DIAG@A`` with
    no rule of its own passes when the model declares one (the EC100 word
    of a CSAT3A, bitmask 63 0) ..."""
    md = _clean_md()
    md["instrument.A"]["model"] = "csat3a"
    md["vid.SA_DIAG@A"] = {"source_units": "dimensionless"}
    report = validate_metadata(md)
    assert "diag-rule-missing" not in _codes(report)
    assert not report.errors, report.render()


def test_sa_diag_on_a_model_without_a_rule_is_the_gates_finding():
    """... and is refused, by name and with the grammar, when the model has
    none (METEK uSonic-3 MP): the converter invents no rule, the gate asks."""
    md = _clean_md()
    md["instrument.A"]["model"] = "usonic3_mp"
    md["vid.SA_DIAG@A"] = {"source_units": "dimensionless"}
    report = validate_metadata(md)
    (f,) = [x for x in report.findings if x.code == "diag-rule-missing"]
    assert f.level == "error" and f.subject == "vid.SA_DIAG@A"
    md["vid.SA_DIAG@A"]["diag_rule"] = "nonzero"       # the user's declaration
    assert "diag-rule-missing" not in _codes(validate_metadata(md))

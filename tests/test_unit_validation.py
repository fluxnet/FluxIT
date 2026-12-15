"""fluxit-286: a unit the run cannot convert stops it before anything runs.

The metadata gate (``metadata_validation``) checks every declared unit
against the table the run converts with (``units.internal_unit``: the SI
profile's unit for the variable's taxonomy type, ``units.CELL_UNITS``), and
the project file's output units against the output profiles. These tests
hold the table itself to converting, and the run to refusing on the gate.
"""
from __future__ import annotations

import pathlib

import pytest
from test_planar_fit_e2e import _MD  # tests/ is on sys.path
from test_run_refusals import _cli, _project

from fluxit.biomet import ICOS_L2_SOURCE_UNITS
from fluxit.calibration import DENSITY_UNITS, PRESSURE_UNITS
from fluxit.metadata import build_md_index, load_metadata_base_ini
from fluxit.metadata_validation import (
    validate_biomet_column_units,
    validate_md_index,
    validate_output_units,
)
from fluxit.units import CELL_UNITS, _build_unit_registry, internal_unit, unit_examples
from fluxit.units_profiles import OUTPUT_PROFILES, get_profile_units

UREG = _build_unit_registry({}, "")


# ── The table converts ─────────────────────────────────────────────────

_PAIRS = [(profile, vtype, unit)
          for profile in OUTPUT_PROFILES
          for vtype, unit in get_profile_units(profile).items()]


@pytest.mark.parametrize("profile, vtype, unit", _PAIRS,
                         ids=[f"{p}-{t}" for p, t, _u in _PAIRS])
def test_every_output_unit_converts_from_the_internal_one(profile, vtype, unit):
    """The scaling converts each type from its SI unit to the profile's:
    every entry of every profile does, so a unit that reaches the internal
    one reaches every output."""
    si = get_profile_units("SI")
    assert vtype in si, f"{profile} gives {vtype} a unit the SI profile does not"
    UREG.Quantity(1.0, si[vtype]).to(unit)


def test_every_profile_spelling_is_offered_and_parses():
    for vtype in get_profile_units("SI"):
        for u in unit_examples(vtype):
            UREG.Quantity(1.0, u)


@pytest.mark.parametrize("base, unit", sorted(ICOS_L2_SOURCE_UNITS.items()))
def test_every_icos_default_source_unit_converts(base, unit):
    """The units the biomet reader assumes when nothing is declared."""
    target, _t = internal_unit(base, biomet=True)
    if target:
        UREG.Quantity(1.0, unit).to(target)


def test_the_cell_units_and_calibration_tables_are_what_pint_says():
    for base, u in CELL_UNITS.items():
        assert internal_unit(f"{base}@B")[0] == u
    for spelling, factor in DENSITY_UNITS.items():
        unit = (spelling.replace(" m^-3", "/m^3").replace(" m-3", "/m^3")
                .replace("m3", "m^3"))
        assert UREG.Quantity(1.0, unit).to("mol/m^3").magnitude == pytest.approx(factor)
    pint_spelling = {"kpa": "kPa", "hpa": "hPa", "mbar": "mbar", "pa": "Pa"}
    for spelling, factor in PRESSURE_UNITS.items():
        assert (UREG.Quantity(1.0, pint_spelling[spelling]).to("Pa").magnitude
                == pytest.approx(factor))


def _curve(pressure_units: str, density_units: str, coefficients):
    from fluxit.calibration import curves_from_metadata
    md = {"calibration.B": {"pressure_units": pressure_units, "density_units": density_units,
                            "CO2": ", ".join(repr(c) for c in coefficients)}}
    return curves_from_metadata(md, "B")["CO2"]


def test_a_calibration_in_hpa_or_mol_per_m3_reads_as_the_same_curve_in_pa():
    """One curve, written for each unit: rho = P(a / pe) * pe in the curve's
    units. Where the unit makes pe's number s times the reference's and
    rho's r times, coefficient k (from the linear term) becomes
    c_k * r * s**(k - 1)."""
    import numpy as np
    c_kpa = (9.96994e+01, 2.29587e+04, 4.13223e+06, 8.35128e+07, -1.82959e+10)

    def rescale(s, r):
        return tuple(c * r * s ** (k - 1) for k, c in enumerate(c_kpa, start=1))

    reference = _curve("kPa", "mmol/m3", c_kpa)
    pe = np.array([88_000.0, 96_500.0, 101_325.0])             # Pa
    a = np.array([0.05, 0.10, 0.15])
    rho = reference.density(a, pe)
    assert np.all(np.isfinite(rho)) and np.all(rho > 0)
    for pu, s in (("Pa", 1.0e3), ("hPa", 10.0), ("mbar", 10.0)):
        for du, r in (("mmol/m3", 1.0), ("mol/m^3", 1.0e-3), ("mol m^-3", 1.0e-3)):
            curve = _curve(pu, du, rescale(s, r))
            np.testing.assert_allclose(curve.density(a, pe), rho, rtol=1e-12)
            np.testing.assert_allclose(curve.absorptance(rho, pe), a, rtol=1e-9)


# ── The project file's output units ────────────────────────────────────

def _codes(findings):
    return [(f.code, f.subject) for f in findings]


def test_an_unknown_output_profile_is_refused_with_the_names():
    found = validate_output_units({"units.output_profile": "fluxnet"}, UREG)
    assert _codes(found) == [("units-output-profile-unknown", "units.output_profile")]
    assert "FLUXNET, SI, Human" in found[0].message
    assert validate_output_units({"units.output_profile": "SI"}, UREG) == []
    assert validate_output_units({}, UREG) == []


def test_overrides_must_parse_and_convert():
    cfg = {"units.override.U": "cm/s", "units.override.FC": "mmol/m^2/s",
           "units.override.TA": "degF"}
    assert validate_output_units(cfg, UREG) == []
    bad = validate_output_units({"units.override.U": "cm/s^2",
                                 "units.override.FC": "umol/m2s"}, UREG)
    assert sorted(_codes(bad)) == [("units-override-invalid", "units.override.FC"),
                                   ("units-override-invalid", "units.override.U")]
    u = next(f for f in bad if f.subject == "units.override.U")
    assert "'cm/s^2' does not convert from m/s" in u.message and "cm/s" in u.message


def test_an_override_of_an_untyped_column_is_checked_against_its_source_unit():
    states = [{"vid.FLOW_RATE@B.source_units": "l/min"}]
    assert validate_output_units({"units.override.FLOW_RATE": "m^3/s"}, UREG, states) == []
    bad = validate_output_units({"units.override.FLOW_RATE": "K"}, UREG, states)
    assert _codes(bad) == [("units-override-invalid", "units.override.FLOW_RATE")]
    assert "l/min" in bad[0].message


def test_nothing_is_checked_when_units_are_off():
    cfg = {"units.enabled": "false", "units.output_profile": "nope",
           "units.override.U": "K"}
    assert validate_output_units(cfg, UREG) == []


def test_the_timeline_gate_adds_the_project_findings():
    md = load_metadata_base_ini_from_text(_MD)
    report = validate_md_index(build_md_index(md, []), ureg=UREG,
                               cfg={"units.override.U": "K"})
    assert ("units-override-invalid", "units.override.U") in _codes(report.errors)


# ── The project's biomet.columns units (fluxit-288) ────────────────────

_CSV = {"biomet.format": "csv"}


def test_biomet_columns_units_are_checked_by_the_gate():
    ok = {**_CSV, "biomet.columns": "TA = AirT [degC], PA = P [hPa], RH = H [%]"}
    assert validate_biomet_column_units(ok, UREG) == []
    bad = {**_CSV, "biomet.columns": "TA = AirT [m/s], PA = P [hPa], RH = H [zorks]"}
    found = validate_biomet_column_units(bad, UREG)
    assert _codes(found) == [("biomet-units-invalid", "biomet.columns")] * 2
    ta, rh = found
    assert "column TA in 'm/s' does not convert to K" in ta.message
    assert "column RH declares the unit 'zorks', which FluxIT does not read" in rh.message
    assert all("[unit] biomet.columns gives it" in f.message for f in found)


def test_a_metadata_unit_over_a_biomet_columns_unit_is_what_the_gate_checks():
    bad = {**_CSV, "biomet.columns": "TA = AirT [m/s]"}
    assert validate_biomet_column_units(bad, UREG, [{"biomet.vid.TA.source_units": "degC"}]) == []
    # Any state that leaves it in force is enough.
    assert len(validate_biomet_column_units(
        bad, UREG, [{"biomet.vid.TA.source_units": "degC"}, {}])) == 1


def test_biomet_columns_of_another_format_or_with_units_off_are_not_checked():
    cols = {"biomet.columns": "TA = AirT [m/s]"}
    assert validate_biomet_column_units(cols, UREG) == []
    assert validate_biomet_column_units({**_CSV, **cols, "units.enabled": "false"}, UREG) == []
    assert validate_biomet_column_units({**_CSV, "biomet.columns": "TA = AirT [m/s"}, UREG) == []


def test_the_timeline_gate_checks_the_biomet_columns_units():
    md = load_metadata_base_ini_from_text(_MD)
    report = validate_md_index(build_md_index(md, []), ureg=UREG,
                               cfg={**_CSV, "biomet.columns": "PA = P [degC]"})
    assert ("biomet-units-invalid", "biomet.columns") in _codes(report.errors)


def load_metadata_base_ini_from_text(text: str):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "metadata.ini"
        p.write_text(text, encoding="utf-8")
        return load_metadata_base_ini(str(p))


# ── The run does not start ─────────────────────────────────────────────

def test_the_run_refuses_an_unworkable_source_unit_before_onboarding(tmp_path):
    ini = _project(tmp_path)
    md = tmp_path / "metadata.ini"
    md.write_text(md.read_text(encoding="utf-8").replace(
        "[vid.CO2_MIXING_RATIO@B]\nsource_units = mol/mol",
        "[vid.CO2_MIXING_RATIO@B]\nsource_units = mmol/m^3"), encoding="utf-8")
    done = _cli("--project-settings", str(ini), "run", cwd=tmp_path)
    assert done.returncode == 2, done.stderr[-2000:]
    assert "Metadata validation failed" in done.stderr
    assert "vid.CO2_MIXING_RATIO@B" in done.stderr
    assert "'mmol/m^3' does not convert to mol/mol" in done.stderr
    assert "Traceback" not in done.stderr
    assert not (tmp_path / "store").exists() or not any((tmp_path / "store").iterdir())
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").rglob("*.csv"))


def test_the_run_refuses_an_unworkable_output_unit_before_onboarding(tmp_path):
    ini = _project(tmp_path)
    ini.write_text(ini.read_text(encoding="utf-8")
                   + "\n[units.override]\nFC = W/m^2\n", encoding="utf-8")
    done = _cli("--project-settings", str(ini), "run", cwd=tmp_path)
    assert done.returncode == 2, done.stderr[-2000:]
    assert "units.override.FC" in done.stderr
    assert not (tmp_path / "store").exists() or not any((tmp_path / "store").iterdir())


def test_the_run_refuses_an_unworkable_biomet_columns_unit_before_onboarding(tmp_path):
    ini = _project(tmp_path)
    ini.write_text(ini.read_text(encoding="utf-8")
                   + "\n[biomet]\nformat = csv\ndata_file = biomet.csv\n"
                     "timestamp_end_column = TIMESTAMP\ntimestamp_format = %Y%m%d%H%M\n"
                     "columns = PA = P [degC]\n", encoding="utf-8")
    done = _cli("--project-settings", str(ini), "run", cwd=tmp_path)
    assert done.returncode == 2, done.stderr[-2000:]
    assert "Metadata validation failed" in done.stderr
    assert "column PA in 'degC' does not convert to Pa" in done.stderr
    assert "Traceback" not in done.stderr
    assert not (tmp_path / "store").exists() or not any((tmp_path / "store").iterdir())


def test_validate_metadata_project_mode_checks_the_output_units(tmp_path):
    from fluxit.validate_metadata import main
    ini = _project(tmp_path)
    ini.write_text(ini.read_text(encoding="utf-8")
                   + "\n[units]\noutput_profile = fluxnet\n", encoding="utf-8")
    assert main(["--project-settings", str(ini)]) == 2

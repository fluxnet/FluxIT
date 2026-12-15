"""The instrument registry's completeness contract, checked against the
shipped ``instruments.ini`` and the code that reads it.

A named model is usable only when it carries every spec the engine reads
for its role, and the file says so honestly: no placeholder values, a
``status`` per entry that matches what the contract derives, and the
tables CONFIG.md carries rendered from the file rather than typed.
"""
from __future__ import annotations

import pathlib

import pytest

from fluxit import instruments as reg
from fluxit.instruments import (
    GA_REQUIRED,
    SA_REQUIRED,
    SPEC_UNITS,
    STATUS_DESCRIBED,
    STATUS_GENERIC,
    STATUS_INCOMPLETE,
    VALID_PATH_TYPES,
    VALID_STATUSES,
    instrument_gaps,
    registry_entries,
    registry_tables_block,
    resolve_ga_specs,
    resolve_instrument_specs,
    resolve_sa_specs,
)
from fluxit.metadata_validation import validate_metadata

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ENTRIES = registry_entries()
BY_SECTION = {e.section: e for e in ENTRIES}

_NUMERIC_KEYS = set(SPEC_UNITS) | {f"{p}_{k}" for p in ("sa", "ga") for k in SPEC_UNITS}


def test_the_registry_is_not_empty():
    assert len(ENTRIES) >= 50
    assert {e.kind for e in ENTRIES} == {"sa", "ga", "integrated"}


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e.section)
def test_every_entry_declares_a_status_the_contract_agrees_with(entry):
    assert entry.declared_status in VALID_STATUSES, (
        f"{entry.section}: status must be one of {sorted(VALID_STATUSES)}")
    if entry.is_generic:
        numeric = sorted(k for k in entry.entry if k in _NUMERIC_KEYS)
        assert not numeric, f"{entry.section}: a generic entry carries no figures, has {numeric}"
        return
    assert entry.declared_status == reg.derived_status(entry.kind, entry.entry), (
        f"{entry.section}: declared {entry.declared_status!r} but the contract "
        f"derives {reg.derived_status(entry.kind, entry.entry)!r} (gaps: {entry.gaps})")


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e.section)
def test_no_entry_carries_a_zero_or_a_non_number(entry):
    """Zero is how a consumer reads "absent": an unknown figure is an empty
    key, never a zero, so a placeholder can never look computed."""
    for key, val in entry.entry.items():
        if key in _NUMERIC_KEYS:
            assert float(val) > 0, f"{entry.section}: {key} = {val!r}"


@pytest.mark.parametrize("entry", [e for e in ENTRIES if e.kind != "sa"],
                         ids=lambda e: e.section)
def test_every_gas_or_integrated_entry_names_its_path_type(entry):
    assert entry.path_type in VALID_PATH_TYPES, (
        f"{entry.section}: path_type is always knowable, and is {entry.path_type!r}")


@pytest.mark.parametrize("entry", [e for e in ENTRIES if e.kind == "sa"],
                         ids=lambda e: e.section)
def test_a_sonic_carries_no_path_width(entry):
    """The sonic path-averaging model uses the path length alone."""
    assert "path_width" not in entry.entry


@pytest.mark.parametrize("entry", [e for e in ENTRIES if e.kind == "integrated"],
                         ids=lambda e: e.section)
def test_an_integrated_entry_uses_the_role_prefixes(entry):
    """Its figures are ``sa_`` / ``ga_`` prefixed so both halves can carry a
    path length and a response time; a plain one would be ambiguous."""
    for key in ("path_length", "hpath_length", "path_width", "response_time",
                "diag_rule", "bandwidth"):
        assert key not in entry.entry, f"{entry.section}: plain {key} is ambiguous"


def test_the_statuses_the_contract_derives_today():
    """Hand-counted from the vendor sweep of 2026-09-12 and the lookups of
    2026-09-16: a change here is a change of what the engine is told."""
    described = {e.section for e in ENTRIES if e.status == STATUS_DESCRIBED}
    incomplete = {e.section for e in ENTRIES if e.status == STATUS_INCOMPLETE}
    generic = {e.section for e in ENTRIES if e.status == STATUS_GENERIC}

    assert generic == {"sa.generic_sonic", "ga.generic_open_path",
                       "ga.generic_closed_path"}
    for sec in ("sa.csat3", "sa.csat3a", "sa.csat3b", "sa.hs_50",
                "ga.li7200", "ga.li7500", "ga.li7700", "ga.li6262"):
        assert sec in described, sec
    # Campbell's heads, completed by Ben Conrad's figures (CSI, 24 Nov 2026).
    for sec in ("ga.ec150", "ga.ec155", "integrated.irgason", "integrated.ec150"):
        assert sec in described, sec
    # The TGAs, on Ben Conrad's figures and two placeholders, all to be
    # validated (Grey, 26-27 Nov 2026; fluxit-263).
    for sec in ("ga.tga100", "ga.tga100a", "ga.tga200", "ga.tga200a", "ga.tga300"):
        assert sec in described, sec
    for sec in ("integrated.li720", "ga.qcl", "sa.81000"):
        assert sec in incomplete, sec
    assert BY_SECTION["sa.81000"].gaps == ["hpath_length"]


@pytest.mark.parametrize(("model", "itype", "path_length", "path_width", "response_time"), [
    ("ec150", "gas_analyzer", 153.7, 19.0, 8.0),
    ("ec150", "integrated", 153.7, 19.0, 8.0),
    # Ben's 14.4 cm, not the EC150's 15.37 cm the entry carried
    ("irgason", "integrated", 144.0, 19.0, 8.0),
    ("ec155", "gas_analyzer", 120.0, 7.94, 37.0),
])
def test_campbell_s_heads_carry_ben_conrad_s_figures(model, itype, path_length, path_width,
                                                     response_time):
    """Ben Conrad, CSI, 24 Nov 2026; the response time at the EC100's factory
    20 Hz bandwidth (DECISIONS 15001)."""
    ga = resolve_ga_specs(_md(model, itype), "A")
    assert float(ga["path_length"]) == path_length
    assert float(ga["path_width"]) == path_width
    assert float(ga["response_time"]) == response_time
    assert instrument_gaps(_md(model, itype), "A") == []


@pytest.mark.parametrize(
    ("model", "path_length", "path_width", "response_time", "cell_pressure"), [
        ("tga100", 1530.8, 20.0, 35.0, 2.0),
        ("tga100a", 1530.8, 20.0, 35.0, 2.0),
        # Ben's 146.4 cm, not the manual's TABLE 5-2 146.6 cm (DECISIONS 16943)
        ("tga200", 1464.0, 19.1, 42.0, 2.0),
        # Campbell's 12.7 mm and 31 mb, not Ben's 1.32 cm and the 2 kPa
        # placeholder (fluxit-269)
        ("tga200a", 1464.0, 12.7, 55.0, 3.1),
        # the 20 mm bore is a placeholder: Ben's ".035 cm" looks like the beam
        ("tga300", 995.4, 20.0, 43.0, 2.0),
    ])
def test_the_tgas_carry_ben_conrad_s_figures_and_a_cell_pressure(
        model, path_length, path_width, response_time, cell_pressure):
    """Ben Conrad, CSI, 24 Nov 2026: the cell's length and inner diameter and
    the response time with the EC filter; the cell pressure is 2 kPa, a
    placeholder (Grey, 27 Nov 2026). All to be validated. The TGA200A's cell
    is Campbell's published one: 12.7 mm inner diameter and 3.1 kPa (31 mb at
    3.7 standard L/min, low-power-eddy-covariance.pdf; Grey, 27 Nov 2026)."""
    ga = resolve_ga_specs(_md(model, "gas_analyzer"), "A")
    assert ga["path_type"] == "closed"
    assert float(ga["path_length"]) == path_length
    assert float(ga["path_width"]) == path_width
    assert float(ga["response_time"]) == response_time
    assert float(ga["cell_pressure"]) == cell_pressure
    assert instrument_gaps(_md(model, "gas_analyzer"), "A") == []


def test_only_the_tgas_carry_a_cell_pressure():
    """A closed path without one keeps the averaging of a sensor in the wind
    (the LI-COR cells, the EC155): the registry gives it to the TGAs alone."""
    carriers = {e.section for e in ENTRIES if "cell_pressure" in e.entry}
    assert carriers == {"ga.tga100", "ga.tga100a", "ga.tga200", "ga.tga200a",
                        "ga.tga300"}


# ─────────────────────────────────────────────────────────────────────
# The resolver: role projection and the contract on merged specs
# ─────────────────────────────────────────────────────────────────────

def _md(model: str, itype: str, **overrides) -> dict:
    return {"instrument.A": {"id": "X", "type": itype, "model": model, **overrides}}


def test_an_integrated_entry_is_read_by_role():
    md = _md("irgason", "integrated")
    sa = resolve_sa_specs(md, "A")
    ga = resolve_ga_specs(md, "A")
    for key in SA_REQUIRED:
        assert key in sa, key
    assert float(sa["path_length"]) == 115.0
    assert float(sa["hpath_length"]) == 58.0
    assert float(sa["response_time"]) == pytest.approx(16.67)
    assert sa["diag_rule"] == "bitmask 63 0"
    assert not any(k.startswith(("sa_", "ga_")) for k in sa)

    assert ga["path_type"] == "open"
    assert float(ga["path_length"]) == 144.0
    assert float(ga["path_width"]) == 19.0
    assert float(ga["response_time"]) == 8.0
    assert ga["diag_rule"] == "bitmask 1 0"
    assert not any(k.startswith(("sa_", "ga_")) for k in ga)
    # Descriptive readers get the raw entry.
    raw = resolve_instrument_specs(md, "A")
    assert "sa_path_length" in raw and "ga_path_length" in raw


def test_metadata_overrides_an_integrated_entry_with_the_same_prefixes():
    md = _md("irgason", "integrated", ga_path_width="10", ga_response_time="50")
    assert instrument_gaps(md, "A") == []
    ga = resolve_ga_specs(md, "A")
    assert ga["path_width"] == "10" and ga["response_time"] == "50"


def test_a_described_model_has_no_gaps_and_an_incomplete_one_names_them():
    assert instrument_gaps(_md("li7200", "gas_analyzer"), "A") == []
    assert instrument_gaps(_md("csat3", "anemometer"), "A") == []
    assert instrument_gaps(_md("ec150", "gas_analyzer"), "A") == []
    assert instrument_gaps(_md("irgason", "integrated"), "A") == []
    assert instrument_gaps(_md("tga200a", "gas_analyzer"), "A") == []
    assert instrument_gaps(_md("qcl", "gas_analyzer"), "A") == [
        "path_length", "path_width", "response_time"]
    assert instrument_gaps(_md("li720", "integrated"), "A") == [
        "sa_path_length", "sa_hpath_length", "sa_response_time",
        "ga_path_length", "ga_path_width", "ga_response_time"]
    assert instrument_gaps(_md("81000", "anemometer"), "A") == ["hpath_length"]


def test_a_generic_model_requires_everything_but_its_path_type():
    assert instrument_gaps(_md("generic_open_path", "gas_analyzer"), "A") == [
        "path_length", "path_width", "response_time"]
    assert instrument_gaps(_md("generic_sonic", "anemometer"), "A") == list(SA_REQUIRED)
    assert resolve_ga_specs(_md("generic_closed_path", "gas_analyzer"), "A")["path_type"] == "closed"


def test_custom_and_no_model_require_everything():
    assert instrument_gaps(_md("custom", "gas_analyzer"), "A") == list(GA_REQUIRED)
    assert instrument_gaps({"instrument.A": {"type": "anemometer"}}, "A") == list(SA_REQUIRED)


def test_zero_and_a_wrong_path_type_are_not_values():
    md = _md("custom", "gas_analyzer", path_type="enclosed", path_length="0",
             path_width="abc", response_time="100")
    assert instrument_gaps(md, "A") == ["path_type", "path_length", "path_width"]


# ─────────────────────────────────────────────────────────────────────
# The validation gate
# ─────────────────────────────────────────────────────────────────────

def _site_md(inst: dict, columns: str, vids: dict) -> dict:
    return {"Site": {"latitude": "48.4", "longitude": "2.7"},
            **inst, "profile.v1": {"columns": columns}, **vids}


def _errors(report):
    return {f.code: f.message for f in report.findings if f.level == "error"}


_SONIC_AND_CO2 = {"vid.U@A": {"source_units": "m/s"}, "vid.V@A": {"source_units": "m/s"},
                  "vid.W@A": {"source_units": "m/s"}, "vid.T_SONIC@A": {"source_units": "K"},
                  "vid.CO2_MOLAR_DENSITY@A": {"source_units": "mmol/m^3"}}


def test_the_gate_refuses_an_incomplete_model_until_the_metadata_fills_it():
    inst = {"instrument.A": {"id": "X", "type": "integrated", "model": "li720"}}
    md = _site_md(inst, "U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@A", dict(_SONIC_AND_CO2))
    errors = _errors(validate_metadata(md))
    assert "instrument-specs-missing" in errors, errors
    assert "ga_path_width [mm]" in errors["instrument-specs-missing"]
    assert "ga_response_time [ms]" in errors["instrument-specs-missing"]

    md["instrument.A"].update({"sa_path_length": "100", "sa_hpath_length": "50",
                               "sa_response_time": "50", "ga_path_length": "100",
                               "ga_path_width": "10", "ga_response_time": "50"})
    assert not validate_metadata(md).errors, validate_metadata(md).render()


@pytest.mark.parametrize("inst", [
    {"instrument.A": {"id": "X", "type": "integrated", "model": "irgason"}},
    {"instrument.A": {"id": "X", "type": "integrated", "model": "ec150"}},
])
def test_the_gate_passes_campbell_s_heads_on_the_registry_alone(inst):
    """With Ben Conrad's figures (CSI, 24 Nov 2026) an IRGASON or an EC150
    needs no figure typed by the user (fluxit-251)."""
    md = _site_md(inst, "U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@A, SA_DIAG@A, GA_DIAG@A",
                  dict(_SONIC_AND_CO2))
    report = validate_metadata(md)
    assert "instrument-specs-missing" not in _errors(report), report.render()
    # The registry's diagnostic rules cover both flags of the integrated head.
    assert not report.errors, report.render()


def test_the_gate_refuses_a_generic_model_without_specs():
    inst = {"instrument.A": {"id": "X", "type": "anemometer", "model": "generic_sonic"}}
    md = _site_md(inst, "U@A, V@A, W@A, T_SONIC@A",
                  {"vid.U@A": {"source_units": "m/s"}, "vid.V@A": {"source_units": "m/s"},
                   "vid.W@A": {"source_units": "m/s"}, "vid.T_SONIC@A": {"source_units": "K"}})
    errors = _errors(validate_metadata(md))
    assert "instrument-specs-missing" in errors
    assert "generic" in errors["instrument-specs-missing"]
    md["instrument.A"].update({"path_length": "150", "hpath_length": "100",
                               "response_time": "50"})
    assert not validate_metadata(md).errors


# ─────────────────────────────────────────────────────────────────────
# CONFIG.md carries the tables this module renders
# ─────────────────────────────────────────────────────────────────────

def test_config_md_carries_the_rendered_registry_tables():
    text = (REPO_ROOT / "docs" / "CONFIG.md").read_text(encoding="utf-8")
    i = text.find(reg.REGISTRY_TABLES_BEGIN)
    j = text.find(reg.REGISTRY_TABLES_END)
    assert i >= 0 and j > i, "CONFIG.md has no registry-tables block"
    carried = text[i:j + len(reg.REGISTRY_TABLES_END) + 1]
    assert carried == registry_tables_block(), (
        "docs/CONFIG.md's model tables are stale: run "
        "`python -m fluxit.instruments --write docs/CONFIG.md`")


# ─────────────────────────────────────────────────────────────────────
# The converter reaches the registry it targets
# ─────────────────────────────────────────────────────────────────────

def test_ep2fluxit_reaches_every_eddypro_model_the_registry_has():
    from fluxit.ep2fluxit._instruments import detect_ep_path_type, map_ep_model
    from fluxit.instruments import lookup_instrument
    for token, itype in (("usa1_standard_1", "anemometer"), ("usa1_fast_1", "anemometer"),
                         ("usoni3_cage_mp_1", "anemometer"), ("csat3_1", "anemometer"),
                         ("li7200_1", "gas_analyzer"), ("li7500ds_1", "gas_analyzer")):
        model = map_ep_model(token)
        assert lookup_instrument(model, itype), f"{token} -> {model} is not in the registry"
    assert detect_ep_path_type({}, "li720") == "open"
    assert detect_ep_path_type({"path_type": "enclosed"}, "li7200") == "closed"

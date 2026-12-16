"""The machine-readable key schema (``fluxit/metadata_keys.toml``, fluxit-039).

The schema is written by hand from ``docs/metadata/metadata_reference.ini``;
these tests hold it to the engine: every key the validator accepts is in it
and nothing else is, every key the reference declares is in it, its units
parse, its vocabularies are the validator's, its types the type map's, and
the checks it names exist.
"""
from __future__ import annotations

import configparser
import pathlib
import re

import pint
import pytest

from fluxit import metadata_validation as mv
from fluxit import validate_metadata as vm
from fluxit.instruments import VALID_PATH_TYPES
from fluxit.metadata_keys import FIELDS, SCHEMA_PATH, load, lookup

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REFERENCE = _ROOT / "docs" / "metadata" / "metadata_reference.ini"
_TYPES = _ROOT / "src" / "fluxit" / "metadata_types.ini"

_ACCEPTED = {
    "Site": vm.SITE_KEYS, "project": vm.PROJECT_KEYS,
    "instrument": vm.INSTRUMENT_KEYS, "vid": vm.VID_KEYS,
    "profile": vm.PROFILE_KEYS, "calibration": vm.CALIBRATION_KEYS,
    "biomet.vid": vm.BIOMET_VID_KEYS, "metadata.defaults": vm.DEFAULTS_KEYS,
}
_SECTION_OF = {
    "Site": "Site", "project": "project", "instrument": "instrument.<HANDLE>",
    "calibration": "calibration.<HANDLE>", "vid": "vid.<VID>",
    "profile": "profile.<NAME>", "biomet.vid": "biomet.vid.<NAME>",
    "metadata.defaults": "metadata.defaults",
}
# The patterned keys: any species of species.ini.
_PATTERNS = {("instrument", "physical_delay.<GAS>"), ("calibration", "<GAS>")}


def test_the_schema_is_shipped_beside_the_package():
    assert SCHEMA_PATH.parent == _ROOT / "src" / "fluxit"
    text = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'(?m)^"fluxit" = \[.*"metadata_keys\.toml"', text)


def test_every_key_has_the_fields_and_a_type_it_can_have():
    keys = load()
    assert keys
    for k in keys:
        assert tuple(k) == FIELDS, k
        assert k["section"] == _SECTION_OF[k["kind"]], k
        assert k["type"] in {"text", "number", "integer", "boolean", "choice",
                             "list", "numbers"}, k
        assert k["meaning"] and k["accepted"], k
        assert bool(k["values"]) == (k["type"] == "choice"), k
    names = [(k["kind"], k["name"]) for k in keys]
    assert len(names) == len(set(names)), "a key twice"


def test_every_key_the_reader_accepts_is_in_the_schema_and_nothing_else():
    keys = {(k["kind"], k["name"]) for k in load()}
    for kind, vocab in _ACCEPTED.items():
        in_schema = {n for kd, n in keys if kd == kind and (kd, n) not in _PATTERNS}
        assert in_schema == set(vocab), kind
    assert _PATTERNS <= keys
    for kind, name in keys:
        probe = name.replace("<GAS>", "CO2")
        assert vm.known_key(kind, probe)[0], (kind, name)


def test_every_key_of_the_reference_file_is_in_the_schema():
    cp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    cp.optionxform = str
    cp.read(_REFERENCE, encoding="utf-8")
    missing = [f"{sec}.{key}" for sec in cp.sections() for key in cp[sec]
               if lookup(f"{sec}.{key}") is None]
    assert missing == []


def test_units_parse():
    ureg = pint.UnitRegistry()
    for k in load():
        if k["unit"]:
            ureg.Unit(k["unit"])
            assert k["type"] == "number", k


def test_the_vocabularies_are_the_validators():
    values = {(k["kind"], k["name"]): set(k["values"]) for k in load()}
    assert values[("instrument", "type")] == mv._VALID_INSTRUMENT_TYPES
    assert values[("instrument", "wformat")] == mv._WFORMATS
    assert values[("instrument", "wref")] == mv._WREFS
    assert values[("instrument", "angle_frame")] == mv._ANGLE_FRAMES
    assert values[("instrument", "path_type")] == VALID_PATH_TYPES
    assert values[("Site", "input_timestamp")] == mv._INPUT_TIMESTAMPS_SUPPORTED
    assert values[("Site", "input_timestamp_reference")] == mv._INPUT_TIMESTAMP_REFERENCES
    # The calibration units offered are spellings the curve reader knows.
    from fluxit.calibration import DENSITY_UNITS, PRESSURE_UNITS
    assert {v.lower() for v in values[("calibration", "density_units")]} <= set(DENSITY_UNITS)
    assert {v.lower() for v in values[("calibration", "pressure_units")]} <= set(PRESSURE_UNITS)


def test_the_types_agree_with_the_type_map():
    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str
    cp.read(_TYPES, encoding="utf-8")
    want = {"float": {"number"}, "int": {"integer"}, "str": {"text", "choice"}}
    for sec in cp.sections():
        kind = sec.split(".", 1)[0] if "." in sec else sec
        for key, t in cp[sec].items():
            (entry,) = [k for k in load() if k["kind"] == kind and k["name"] == key]
            assert entry["type"] in want[t], (sec, key, t, entry["type"])


def test_the_checks_named_exist():
    text = "".join((_ROOT / "src" / "fluxit" / f).read_text(encoding="utf-8")
                   for f in ("metadata_validation.py", "validate_metadata.py"))
    named = {c for k in load() for c in k["checks"]}
    assert named
    # A code is a literal, or built by an f-string (f"site-{key}-missing").
    built = [re.compile(re.sub(r"\\\{[^}]*\\\}", "[a-z_]+", re.escape(t)) + "$")
             for t in re.findall(r'f"([a-z]+-[a-z{}_-]*\{[^"]*)"', text)]
    assert built, "the f-string codes are read"
    assert sorted(c for c in named if f'"{c}"' not in text
                  and not any(b.match(c) for b in built)) == []


@pytest.mark.parametrize("flat, unit", [
    ("Site.latitude", "deg"), ("Site.file_duration", "min"),
    ("instrument.B.tube_length", "cm"), ("instrument.B.physical_delay.CO2", "ms"),
    ("calibration.B.H2O", ""), ("vid.CO2_MIXING_RATIO@B.source_units", ""),
    ("biomet.vid.TA_1_1_1.source_units", ""), ("metadata.defaults.profile_id", ""),
])
def test_lookup(flat, unit):
    assert lookup(flat)["unit"] == unit


def test_lookup_of_a_key_the_engine_does_not_read():
    assert lookup("Site.colour") is None
    assert lookup("instrument.B.physical_delay.XYZ") is None
    assert lookup("Instruments.A.height") is None

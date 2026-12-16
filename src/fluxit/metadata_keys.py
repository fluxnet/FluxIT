"""The metadata keys, machine-readable: ``metadata_keys.toml``.

Every key the metadata INI can carry -- its section, name, unit, meaning,
accepted values and what the engine does without it -- as
``docs/metadata/metadata_reference.ini`` gives them in comments. A reader
(a UI's catalogue) takes units and words from here instead of
copying them. ``tests/test_metadata_keys.py`` holds the file equal to the
keys :mod:`fluxit.validate_metadata` accepts and to the reference file.

::

    from fluxit.metadata_keys import load, lookup
    lookup("instrument.B.tube_length")["unit"]      # 'cm'
"""
from __future__ import annotations

import functools
import pathlib
import tomllib

#: The schema file, shipped with the package.
SCHEMA_PATH = pathlib.Path(__file__).with_name("metadata_keys.toml")

#: The fields every key has, in the file's order.
FIELDS = ("section", "kind", "name", "type", "unit", "meaning", "accepted",
          "values", "absent", "checks")


@functools.cache
def _schema() -> dict:
    with open(SCHEMA_PATH, "rb") as fh:
        return tomllib.load(fh)


def load() -> list[dict]:
    """Every key, as dicts with :data:`FIELDS` (copies: safe to change)."""
    return [dict(k) for k in _schema()["key"]]


def lookup(flat_key: str) -> dict | None:
    """The schema entry of a flat ``section.key`` (``Site.latitude``,
    ``instrument.B.physical_delay.CO2``, ``calibration.B.CO2``,
    ``biomet.vid.TA_1_1_1.source_units``), or None for a key the engine
    does not read."""
    from fluxit.species import species_names
    from fluxit.validate_metadata import classify_key

    kind, key = classify_key(flat_key)
    if kind is None:
        return None
    gases = {s.upper() for s in species_names()}
    if kind == "instrument" and key.startswith("physical_delay."):
        if key.split(".", 1)[1].upper() not in gases:
            return None
        key = "physical_delay.<GAS>"
    elif kind == "calibration" and key.upper() in gases:
        key = "<GAS>"
    for entry in _schema()["key"]:
        if entry["kind"] == kind and entry["name"] == key:
            return dict(entry)
    return None

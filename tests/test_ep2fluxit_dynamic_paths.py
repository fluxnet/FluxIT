"""A dynamic metadata file's path lengths reach FluxIT in mm, as the static ones do.

EddyPro writes every path length in cm; FluxIT's ``path_length``,
``hpath_length`` and ``path_width`` are in mm. The static converter always
multiplied by ten; the dynamic one copied the cm figure into the mm keys, so a
sonic path read ten times too short (fluxit-261, D16545). Both now go through
one rule, `_instruments.ep_path_key_mm` and `ep_path_cm_to_mm`.
"""
from __future__ import annotations

import csv
import io

import pytest

from fluxit.ep2fluxit import _caveats as cav
from fluxit.ep2fluxit._dynamic import convert_dynamic
from fluxit.ep2fluxit._metadata import _build_instrument_section


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


@pytest.fixture
def dynamic_file(tmp_path):
    p = tmp_path / "site_dynamic.csv"
    p.write_text(
        "date,time,master_sonic_height,master_sonic_hpath_length,"
        "master_sonic_vpath_length,co2_irga_hpath_length,co2_irga_vpath_length\n"
        "2024-06-01,00:00,3.5,10,15,1.2,12.5\n"
        "2024-07-01,12:30,3.6,5.8,-9999,,12.5\n",
        encoding="utf-8")
    return p


def test_sonic_paths_are_written_in_mm_under_fluxit_keys(dynamic_file):
    res = convert_dynamic(dynamic_file, species_to_handle={"co2": "B"})
    rows = _rows(res.text)
    assert float(rows[0]["instrument.A.hpath_length"]) == 100.0
    assert float(rows[0]["instrument.A.path_length"]) == 150.0
    assert float(rows[1]["instrument.A.hpath_length"]) == 58.0
    # FluxIT reads a sonic's slant path as path_length; vpath_length is no key.
    assert "instrument.A.vpath_length" not in rows[0]
    # The height is in m and stays as it is.
    assert float(rows[0]["instrument.A.height"]) == 3.5


def test_analyser_paths_are_its_length_and_width_in_mm(dynamic_file):
    rows = _rows(convert_dynamic(dynamic_file,
                                 species_to_handle={"co2": "B"}).text)
    assert float(rows[0]["instrument.B.path_length"]) == 125.0
    assert float(rows[0]["instrument.B.path_width"]) == 12.0
    assert "instrument.B.hpath_length" not in rows[0]
    assert "instrument.B.vpath_length" not in rows[0]


def test_missing_values_are_not_scaled(dynamic_file):
    rows = _rows(convert_dynamic(dynamic_file,
                                 species_to_handle={"co2": "B"}).text)
    assert float(rows[1]["instrument.A.path_length"]) == -9999.0
    assert rows[1]["instrument.B.path_width"] == ""


def test_a_path_reads_the_same_from_the_static_and_the_dynamic_file(dynamic_file):
    text, inst_type, _ = _build_instrument_section(
        "A", {"model": "my_sonic", "manufacturer": "acme",
              "hpath_length": "10", "vpath_length": "15", "tau": "0.1"},
        3.5, cav.CaveatLog())
    assert inst_type == "anemometer"
    static = dict(line.split(" = ", 1) for line in text.splitlines()
                  if " = " in line)
    rows = _rows(convert_dynamic(dynamic_file,
                                 species_to_handle={"co2": "B"}).text)
    assert float(static["hpath_length"]) == float(rows[0]["instrument.A.hpath_length"])
    assert float(static["path_length"]) == float(rows[0]["instrument.A.path_length"])

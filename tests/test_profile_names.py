"""The files' own column names beside the layout (fluxit-039).

A profile may carry ``names`` (and, for a LI-COR .ghg, ``name_instruments``)
beside ``columns``: the file's own name for each column, so a UI names a
column as the operator sees it. For a GHG archive the source is the embedded
``.metadata`` only (``col_<N>_variable``, ``col_<N>_instrument``), never the
data file's header line (Grey, 2026-11-04); for text, TOB1, TOB3 and bundles
it is their own header, as identify reports it.
"""
from __future__ import annotations

import configparser
import pathlib
import struct
import zipfile

import pytest
import testdata

from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.ep2fluxit._metadata import convert_metadata
from fluxit.identify import identify_file
from fluxit.metadata import parse_profile, profile_names
from fluxit.validate_metadata import check_base_file

_BENCH = testdata.bench()
_KRONENHOF = _BENCH / "ghg-week" / "data"

_MD = """[Project]
file_name=t.metadata

[Files]
end_of_line=lf
tstamp_end=0

[Site]
site_id=T
altitude=100
latitude=50.0
longitude=8.0
canopy_height=0.1

[Timing]
acquisition_frequency=10.000
file_duration=30
pc_time_settings=local

[Instruments]
instr_1_manufacturer=gill
instr_1_model=r3_50_1
instr_1_height=3.00
instr_1_wformat=uvw
instr_1_wref=spar
instr_2_manufacturer=licor
instr_2_model=li7200_1
instr_2_tube_length=71.0
instr_2_tube_diameter=5.3
instr_2_tube_flowrate=15.0

[FileDescription]
separator=tab
header_rows=8
data_label=DATA
"""


def _col(i, var, inst, unit="m_sec", mtype=""):
    return (f"col_{i}_variable={var}\ncol_{i}_instrument={inst}\n"
            f"col_{i}_measure_type={mtype}\ncol_{i}_unit_in={unit}\n"
            f"col_{i}_conversion=none\ncol_{i}_a_value=0\ncol_{i}_b_value=0\n")


_COLS = (_col(1, "ignore", "li7200_1", "") + _col(2, "u", "r3_50_1")
         + _col(3, "v", "r3_50_1") + _col(4, "vin_sf", "li7200_1", "")
         + _col(5, "co2", "li7200_1", "mmol_m3", "molar_density"))
# What the .data member's header line says: other names, on purpose.
_DATAH = "DATAH\tSeconds\tU (m/s)\tV (m/s)\tVin SmartFlux (V)\tCO2 (mmol/m^3)\n"


def _profile(text: str) -> dict:
    cp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    cp.optionxform = str
    cp.read_string(text)
    (sec,) = [s for s in cp.sections() if s.startswith("profile.")]
    return dict(cp[sec])


def test_the_converter_names_the_columns_from_the_metadata(tmp_path):
    md = tmp_path / "t.metadata"
    md.write_text(_MD + _COLS, encoding="utf-8")
    raw = tmp_path / "t.data"
    raw.write_text(_DATAH, encoding="utf-8")
    r = convert_metadata(md, raw_sample=raw, data_row_prefix_tokens=1)
    prof = parse_profile(_profile(r.text))
    assert prof["names"] == ["DATA", "ignore", "u", "v", "vin_sf", "co2"]
    assert prof["name_instruments"] == ["", "li7200_1", "r3_50_1", "r3_50_1",
                                        "li7200_1", "li7200_1"]
    assert len(prof["names"]) == len(prof["columns_raw"]) == prof["expected_cols"]


def test_without_a_data_label_token_the_names_start_at_the_first_column(tmp_path):
    md = tmp_path / "t.metadata"
    md.write_text(_MD.replace("data_label=DATA", "data_label=Not set") + _COLS,
                  encoding="utf-8")
    prof = parse_profile(_profile(convert_metadata(md).text))
    assert prof["names"] == ["ignore", "u", "v", "vin_sf", "co2"]


def test_names_are_optional_and_positional():
    base = {"columns": "IGNORE, U@A, V@A", "separator": "tab"}
    assert parse_profile(base)["names"] == []
    prof = parse_profile({**base, "names": ", Ux, Uy"})
    assert prof["names"] == ["", "Ux", "Uy"]
    assert profile_names({"names": "  "}) == []


def test_the_validator_reads_names_as_profile_keys(tmp_path):
    ini = tmp_path / "m.ini"
    ini.write_text("[profile.p]\ncolumns = U@A\nnames = Ux\nname_instruments = sonic\n",
                   encoding="utf-8")
    assert not [f for f in check_base_file(ini, {}) if f.code == "key-unknown"]


def _ghg(folder: pathlib.Path, name: str, metadata: str, data: str) -> pathlib.Path:
    p = folder / name
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr(name.replace(".ghg", ".metadata"), metadata)
        zf.writestr(name.replace(".ghg", ".data"),
                    "Model:\tLI-7200 Enclosed CO2/H2O Analyzer\nTimezone:\tUTC\n" + data)
    return p


def test_identify_names_a_ghgs_columns_from_its_metadata(tmp_path):
    p = _ghg(tmp_path, "2024-10-09T000000_AIU-1464.ghg", _MD + _COLS,
             _DATAH + "DATA\t1\t1.0\t2.0\t3.0\t4.0\n")
    f = identify_file(p)
    assert f.kind == "ghg"
    assert f.details["columns"] == ["DATA", "ignore", "u", "v", "vin_sf", "co2"]
    assert f.details["column_instruments"][1:] == ["li7200_1", "r3_50_1", "r3_50_1",
                                                   "li7200_1", "li7200_1"]


def test_the_scraped_layout_carries_the_metadatas_names(tmp_path):
    folder = tmp_path / "ghg"
    folder.mkdir()
    _ghg(folder, "2024-10-09T000000_AIU-1464.ghg", _MD + _COLS,
         _DATAH + "DATA\t1\t1.0\t2.0\t3.0\t4.0\n")
    r = scrape_ghg_folder(folder)
    prof = parse_profile(_profile(r.base_text))
    assert prof["names"] == ["DATA", "ignore", "u", "v", "vin_sf", "co2"]
    assert not [f for f in r.validation.findings if "names" in f.subject]


def test_a_text_and_a_tob1_are_named_by_their_own_header(tmp_path):
    txt = tmp_path / "20240101_0000.csv"
    txt.write_text("TIMESTAMP,Ux,Uy,Uz,Ts\n"
                   + "".join(f"2024-01-01 00:00:{s:02d},1,2,3,20\n" for s in range(30)),
                   encoding="utf-8")
    assert identify_file(txt).details["columns"] == ["TIMESTAMP", "Ux", "Uy", "Uz", "Ts"]
    head = (b'"TOB1","70306","CR1000X","70306","CR1000X.Std","CPU:t.cr1x","1","Time_Series"\r\n'
            b'"SECONDS","NANOSECONDS","RECORD","Ux"\r\n"SECONDS","NANOSECONDS","RN","m s-1"\r\n'
            b'"","","","Smp"\r\n"ULONG","ULONG","ULONG","IEEE4"\r\n')
    tob1 = tmp_path / "ts.dat"
    tob1.write_bytes(head + b"".join(struct.pack("<IIIf", 1154637000, 100_000_000 * i, i, 1.0)
                                     for i in range(10)))
    assert identify_file(tob1).details["columns"] == ["SECONDS", "NANOSECONDS", "RECORD", "Ux"]


@pytest.mark.skipif(not _KRONENHOF.is_dir(),
                    reason=f"the test bench is absent: no {_KRONENHOF}")
def test_kronenhofs_layout_names_its_columns_as_eddypro_does():
    r = scrape_ghg_folder(_KRONENHOF)
    prof = parse_profile(_profile(r.base_text))
    names, insts = prof["names"], prof["name_instruments"]
    assert len(names) == len(insts) == len(prof["columns_raw"])
    assert names[0] == "DATA" and insts[0] == ""
    assert names[52] == "anemometer_diagnostic" and insts[52] == "usoni3_cage_mp_1"
    assert prof["columns_raw"][52] == "SA_DIAG@A"
    archive = min(_KRONENHOF.glob("*.ghg"))
    assert identify_file(archive).details["columns"] == names

"""A plain biomet CSV read by its declared layout (``[biomet] format = csv``).

The ``[biomet]`` section says which column(s) stamp each record's start or
end, the stamps' format, and the variables (``<name> = <column> [<unit>]``).
These tests pin the records' edges from either stamp or both, the joined
DATE + TIME stamp, the units (the layout's, the metadata's over them, the
ICOS convention where neither says), the missing values, the refusals
(an incomplete layout, a column the file lacks) and the rows left out, that
a changed layout is re-read, and what identify gives the onboarding INI for
such a file.
"""
# The stamps are a logger's naive clock.
# ruff: noqa: DTZ001
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta

import numpy as np
import pytest

from fluxit import identify
from fluxit import run as fluxit_run
from fluxit.biomet_tables import csv_layout, parse_columns
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store

UTC_OFFSET_S = 3600

_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
sampling_frequency = 10
utc_offset = +01:00
input_timestamp = local_standard
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
wformat = uvw
wref = spar

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A
expected_cols = 4

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[metadata.defaults]
profile_id = v1
"""

T0 = datetime(2025, 1, 1, 0, 0)


def _csi_like(path, n=6, step_min=30, sep=",", rows_extra=()):
    """csi-week's biomet.csv in shape: an index column with an empty name,
    TIMESTAMP_START/END (yyyymmddHHMM), DATE_TIME (the end), DATE, TIME and
    variables under the logger's own names."""
    lines = [sep.join(['""', '"TIMESTAMP_START"', '"TIMESTAMP_END"', '"DATE_TIME"',
                       '"DATE"', '"TIME"', '"Air_TempC_Avg"', '"RH"', '"WS_ms"'])]
    for i in range(n):
        a = T0 + timedelta(minutes=step_min * i)
        b = a + timedelta(minutes=step_min)
        lines.append(sep.join([f'"{i + 1}"', f'"{a:%Y%m%d%H%M}"', f'"{b:%Y%m%d%H%M}"',
                               f"{b:%Y-%m-%d %H:%M:%S}", f"{b:%Y-%m-%d}", f'"{b:%H:%M}"',
                               f"{-3.5 + i:.1f}", f"{90 + i}", f"{1.5 + 0.1 * i:.2f}"]))
    lines.extend(rows_extra)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _project(path, md, raw, out, store, biomet_lines):
    path.write_text(
        "[project]\nid = BM\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
        f"[biomet]\n{biomet_lines}\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    (raw / "20250101_0000_test.csv").write_text(
        "\n".join("1.0,0.1,0.05,290.0" for _ in range(200)) + "\n", encoding="utf-8")
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"

    def configure(biomet_lines, md_text=None):
        if md_text is not None:
            md.write_text(md_text, encoding="utf-8")
        _project(ini, md, raw, out, store_dir, biomet_lines)

    def cli(*argv):
        monkeypatch.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    def stored():
        return Store.open(store_dir).read_biomet().sort_values(BIOMET_TS_START) \
            .reset_index(drop=True)

    return {"tmp": tmp_path, "store": store_dir, "cli": cli,
            "configure": configure, "stored": stored}


def _utc(local: datetime) -> int:
    return int((local - datetime(1970, 1, 1)).total_seconds()) - UTC_OFFSET_S


def _layout(p, stamps: str, columns="TA = Air_TempC_Avg [degC], RH [percent]",
            extra=""):
    return (f"format = csv\ndata_file = {p}\n{stamps}"
            f"columns = {columns}\n{extra}")


START_END = ("timestamp_start_column = TIMESTAMP_START\n"
             "timestamp_end_column = TIMESTAMP_END\ntimestamp_format = %Y%m%d%H%M\n")


# ── Edges ───────────────────────────────────────────────────────────────

def test_both_stamps_give_each_record_its_edges(site):
    p = _csi_like(site["tmp"] / "biomet.csv")
    site["configure"](_layout(p, START_END))
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    assert got[BIOMET_TS_START].tolist() == [_utc(T0 + timedelta(minutes=30 * i)) for i in range(6)]
    assert got[BIOMET_TS_END].tolist() == [_utc(T0 + timedelta(minutes=30 * (i + 1))) for i in range(6)]
    # the declared names, the declared units converted, nothing else read
    assert set(got.columns) - {BIOMET_TS_START, BIOMET_TS_END, "source_file"} == {"TA", "RH"}
    np.testing.assert_allclose(got["TA"], [-3.5 + i + 273.15 for i in range(6)], atol=1e-9)
    np.testing.assert_allclose(got["RH"], [90 + i for i in range(6)])
    assert Store.open(site["store"]).manifest.biomet_units == {"TA": "K", "RH": "percent"}


@pytest.mark.parametrize("stamps", [
    "timestamp_end_column = DATE_TIME\ntimestamp_format = %Y-%m-%d %H:%M:%S\n",
    "timestamp_end_column = DATE, TIME\ntimestamp_format = %Y-%m-%d %H:%M\n",
    "timestamp_start_column = TIMESTAMP_START\ntimestamp_format = %Y%m%d%H%M\n",
], ids=["end", "date-and-time-end", "start"])
def test_one_stamp_and_the_spacing_give_the_same_edges(site, stamps):
    p = _csi_like(site["tmp"] / "biomet.csv")
    site["configure"](_layout(p, stamps))
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    assert got[BIOMET_TS_START].tolist() == [_utc(T0 + timedelta(minutes=30 * i)) for i in range(6)]
    assert (got[BIOMET_TS_END] - got[BIOMET_TS_START]).eq(1800).all()


def test_rows_whose_stamp_does_not_read_are_left_out_with_a_warning(site, caplog):
    p = _csi_like(site["tmp"] / "biomet.csv", rows_extra=['"7","total","","","","","","",""'])
    site["configure"](_layout(p, START_END))
    caplog.set_level(logging.WARNING, logger="fluxit")
    site["cli"]("onboard", "biomet")
    assert len(site["stored"]()) == 6
    assert sum("1 row(s) whose time stamp does not read" in r.getMessage()
               for r in caplog.records) == 1


# ── Units and values ────────────────────────────────────────────────────

def test_a_unit_left_out_is_the_icos_convention_s_and_the_metadata_wins(site):
    p = _csi_like(site["tmp"] / "biomet.csv")
    # TA has no unit in the layout: ICOS's degC; RH's percent is overruled
    # by the metadata (a fraction, as a test of precedence only)
    site["configure"](_layout(p, START_END, columns="TA = Air_TempC_Avg, RH [percent], WS = WS_ms"),
                      md_text=_MD + "\n[biomet.vid.RH]\nsource_units = dimensionless\n")
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    np.testing.assert_allclose(got["TA"], [-3.5 + i + 273.15 for i in range(6)], atol=1e-9)
    np.testing.assert_allclose(got["RH"], [100.0 * (90 + i) for i in range(6)])
    np.testing.assert_allclose(got["WS"], [1.5 + 0.1 * i for i in range(6)])


def test_a_declared_unit_fluxit_does_not_read_is_refused(site):
    p = _csi_like(site["tmp"] / "biomet.csv")
    site["configure"](_layout(p, START_END, columns="TA = Air_TempC_Avg [centigrade-ish]"))
    with pytest.raises(ValueError, match=r"column TA declares the unit 'centigrade-ish'"):
        site["cli"]("onboard", "biomet")


def test_missing_values_are_nan_and_na_values_can_be_declared(site):
    p = _csi_like(site["tmp"] / "biomet.csv", n=4)
    text = p.read_text(encoding="utf-8").splitlines()
    text[2] = text[2].replace(",-2.5,", ",-9999,")       # second record's TA
    text[3] = text[3].replace(",92,", ",-6999,")         # third record's RH
    p.write_text("\n".join(text) + "\n", encoding="utf-8")
    site["configure"](_layout(p, START_END))
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    assert np.isnan(got["TA"][1]) and got["RH"][2] == -6999.0
    site["configure"](_layout(p, START_END, extra="na_values = -9999, -6999\n"))
    site["cli"]("onboard", "biomet")                       # a new layout: re-read
    got = site["stored"]()
    assert np.isnan(got["TA"][1]) and np.isnan(got["RH"][2])


def test_a_semicolon_file_with_a_units_row(site):
    p = _csi_like(site["tmp"] / "biomet.csv", sep=";")
    lines = p.read_text(encoding="utf-8").splitlines()
    lines.insert(1, '"";"";"";"";"";"";"degC";"%";"m/s"')
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    site["configure"](_layout(p, START_END, extra="separator = semicolon\nskip_rows = 1\n"))
    site["cli"]("onboard", "biomet")
    got = site["stored"]()
    assert len(got) == 6
    np.testing.assert_allclose(got["TA"][0], -3.5 + 273.15, atol=1e-9)


# ── Refusals ────────────────────────────────────────────────────────────

def test_an_incomplete_layout_is_refused_naming_every_key(site):
    p = _csi_like(site["tmp"] / "biomet.csv")
    site["configure"](f"format = csv\ndata_file = {p}\n")
    with pytest.raises(ValueError) as e:
        site["cli"]("onboard", "biomet")
    for key in ("timestamp_start_column or timestamp_end_column",
                "timestamp_format", "columns"):
        assert key in str(e.value)


def test_a_column_the_file_lacks_is_refused_naming_the_file_s_columns(site):
    p = _csi_like(site["tmp"] / "biomet.csv")
    site["configure"](_layout(p, START_END, columns="TA = Air_Temp"))
    with pytest.raises(ValueError, match=r"no column 'Air_Temp'.*Air_TempC_Avg"):
        site["cli"]("onboard", "biomet")


def test_a_run_without_a_store_refuses_a_csv(tmp_path):
    from fluxit.biomet import load_biomet_bundle
    p = _csi_like(tmp_path / "biomet.csv")
    cfg = {"biomet.format": "csv", "biomet.data_file": str(p),
           "__ini_path__": str(tmp_path / "project.ini")}
    with pytest.raises(ValueError, match="read into the store"):
        load_biomet_bundle(cfg, None, None, store=None)


# ── Re-reading ──────────────────────────────────────────────────────────

def test_a_changed_layout_is_re_read_and_the_same_one_is_not(site, caplog):
    p = _csi_like(site["tmp"] / "biomet.csv")
    site["configure"](_layout(p, START_END))
    site["cli"]("onboard", "biomet")
    caplog.set_level(logging.INFO, logger="fluxit")
    site["cli"]("onboard", "biomet")
    assert any("Biomet unchanged" in r.getMessage() for r in caplog.records)
    site["configure"](_layout(p, START_END, columns="TA = Air_TempC_Avg [degC], RH, WS = WS_ms"))
    site["cli"]("onboard", "biomet")
    assert "WS" in site["stored"]().columns


def test_a_declared_replicate_is_stored_separately(site, caplog):
    p = _csi_like(site["tmp"] / "biomet.csv")
    site["configure"](_layout(p, START_END, columns="TA = Air_TempC_Avg, TS_2 = WS_ms"))
    caplog.set_level(logging.WARNING, logger="fluxit")
    site["cli"]("onboard", "biomet")
    assert "TS_2" in site["stored"]().columns
    assert not any("does not keep" in r.getMessage() for r in caplog.records)


def test_positioned_measurements_and_new_icos_units_reach_the_store(site):
    p = site["tmp"] / "positions.csv"
    p.write_text("TIMESTAMP_START,TIMESTAMP_END,air,shallow,deep,water,circumference,sensitivity,flag\n"
                 "202501010000,202501010030,20,5,10,-0.4,12345,25,1\n", encoding="utf-8")
    columns = ("TA = air [degC], TS_1_1_1 = shallow [degC], TS_1_2_1 = deep [degC], "
               "WTD_1_1_1 = water [m], CBH_1_1_1 = circumference [micrometer], "
               "G_SF_1_1_1 = sensitivity [microvolt*m^2/W], G_ISCAL = flag [1]")
    site["configure"](_layout(p, START_END, columns=columns))
    site["cli"]("onboard", "biomet")
    data = site["stored"]()
    expected = {"TA": 293.15, "TS_1_1_1": 278.15, "TS_1_2_1": 283.15,
                "WTD_1_1_1": -.4, "CBH_1_1_1": .012345, "G_SF_1_1_1": 25e-6, "G_ISCAL": 1}
    for name, value in expected.items():
        assert data[name].iloc[0] == pytest.approx(value)
    assert "TS" not in data  # No sensor/depth is silently promoted to a primary.
    from types import SimpleNamespace
    from fluxit.biomet import load_biomet_bundle
    bundle = load_biomet_bundle({}, SimpleNamespace(slot_seconds=1800), store=Store.open(site["store"]))
    row = next(iter(bundle.by_slot.values()))
    assert row["TA"] == pytest.approx(293.15)
    assert row["TS_1_1_1"] == pytest.approx(278.15)
    assert row["TS_1_2_1"] == pytest.approx(283.15)
    assert "TS" not in row


# ── The grammar ─────────────────────────────────────────────────────────

def test_the_columns_grammar():
    assert parse_columns("TA = Air_TempC_Avg [degC], RH, PPFD_IN = PAR [umol/m^2/s]") == (
        ("TA", "Air_TempC_Avg", "degC"), ("RH", "RH", ""),
        ("PPFD_IN", "PAR", "umol/m^2/s"))
    with pytest.raises(ValueError, match="more than once"):
        parse_columns("TA = a, TA = b")
    with pytest.raises(ValueError, match="is not"):
        parse_columns("TA = [degC]")


def test_the_layout_s_defaults():
    lay = csv_layout({"biomet.timestamp_end_column": "DATE, TIME",
                      "biomet.timestamp_format": "%Y-%m-%d %H:%M",
                      "biomet.columns": "TA"})
    assert lay.end_columns == ("DATE", "TIME") and lay.start_columns == ()
    assert lay.separator == "," and lay.skip_rows == 0 and lay.na_values == ("-9999",)


# ── identify ────────────────────────────────────────────────────────────

def test_identify_gives_the_layout_a_start_end_csv_tells(tmp_path):
    p = _csi_like(tmp_path / "biomet.csv")
    f = identify.identify_file(p)
    assert f.kind == "biomet-csv" and [(r.group, r.readable) for r in f.roles] == [("biomet", True)]
    (bio,) = identify.identify([tmp_path]).groups["biomet"]
    assert bio.readable
    assert bio.ini == {"biomet.format": "csv", "biomet.data_files": str(p),
                       "biomet.timestamp_start_column": "TIMESTAMP_START",
                       "biomet.timestamp_end_column": "TIMESTAMP_END",
                       "biomet.timestamp_format": "%Y%m%d%H%M"}
    assert any("biomet.columns" in n for n in bio.notes)


def test_identify_leaves_the_edge_of_a_single_time_column_to_the_user(tmp_path):
    p = tmp_path / "met.csv"
    rows = ["TIMESTAMP,AirT,Hum"] + [
        f"{T0 + timedelta(minutes=10 * i):%Y-%m-%d %H:%M:%S},{5 + i},{80 + i}" for i in range(12)]
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    (bio,) = identify.identify([tmp_path]).groups["biomet"]
    assert bio.readable and bio.kind == "biomet-csv"
    assert bio.ini == {"biomet.format": "csv", "biomet.data_files": str(p),
                       "biomet.timestamp_format": "%Y-%m-%d %H:%M:%S"}
    assert any("timestamp_start_column or biomet.timestamp_end_column = TIMESTAMP" in n
               for n in bio.notes)

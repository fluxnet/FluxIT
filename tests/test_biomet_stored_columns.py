"""Which biomet columns a source gives, predicted from its description.

``onboard_biomet.biomet_stored_columns`` is the biomet counterpart of
``io.profile_stored_columns``: the columns the store will hold (and the
pipeline carry), their names, the units they are converted from and to,
the columns left out and why -- from the ``[biomet]`` keys, the station's
metadata and, where a file carries it, the source's own column list,
without opening a file. These tests pin it on each format, and pin it
against what onboarding the same source actually stores.
"""
from __future__ import annotations

import pathlib

import pytest
from test_biomet_campbell import COLUMNS, T0, write_toa5, write_tob1
from test_biomet_campbell import site as site  # noqa: PLC0414
from test_biomet_csv import START_END, _csi_like, _layout
from test_ghg_meaning_from_metadata import _BIO_MD, _DAY, _ID, _bio_archive

from fluxit.onboard_biomet import (
    BiometColumn,
    _read_ghg_biomet_member,
    biomet_stored_columns,
    ghg_biomet_metadata_columns,
)
from fluxit.store import Store


def _by_name(pred):
    return {c.name: c for c in pred.columns}


# ── A declared CSV: renamed, ignored and converted columns ──────────────

def test_a_csv_layout_names_converts_and_leaves_out_its_columns():
    cfg = {"biomet.format": "csv",
           "biomet.columns": ("TA = Air_TempC_Avg [degC], RH [percent], "
                              "SWIN = Rad_in [W m-2], PA = P_kPa [kPa], "
                              "TA_1_1_1_SD = Air_sd [degC], e_amb = ea"),
           "biomet.timestamp_start_column": "TIMESTAMP_START",
           "biomet.timestamp_format": "%Y%m%d%H%M"}
    pred = biomet_stored_columns(cfg, {})
    assert pred.format == "csv" and pred.complete and not pred.problems
    assert pred.names == ["TA", "RH", "SWIN", "PA", "e_amb"]
    got = _by_name(pred)
    # renamed: the store name is the layout's, read from the column it names
    assert got["TA"] == BiometColumn("TA", "Air_TempC_Avg", "degC", "K", "TA")
    assert got["PA"].source == "P_kPa"
    # converted to canonical SI, from the layout's unit in the registry's spelling
    assert (got["PA"].source_unit, got["PA"].unit) == ("kPa", "Pa")
    assert got["RH"].unit == "percent"
    # the flux-output name is the FLUXNET one
    assert got["SWIN"].output_name == "SW_IN"
    # an untyped variable is stored as read
    assert (got["e_amb"].source_unit, got["e_amb"].unit) == (None, None)
    # a statistic companion is not stored
    assert pred.ignored == (("Air_sd", "a statistic companion"),)


def test_the_metadata_unit_wins_over_the_layout_s_and_icos_fills_a_gap():
    cfg = {"biomet.format": "csv",
           "biomet.columns": "TA = Air_TempC_Avg, RH [percent]"}
    pred = biomet_stored_columns(cfg, {"biomet.vid.RH.source_units": "dimensionless"})
    got = _by_name(pred)
    assert got["TA"].source_unit == "degC"            # the ICOS convention
    assert got["RH"].source_unit == "dimensionless"   # the metadata over the layout


def test_units_off_converts_nothing():
    cfg = {"biomet.format": "csv", "biomet.columns": "TA [degC]",
           "units.enabled": "false"}
    (col,) = biomet_stored_columns(cfg, {}).columns
    assert (col.source_unit, col.unit) == (None, None)


def test_a_unit_onboarding_would_refuse_is_said_as_onboarding_says_it():
    cfg = {"biomet.format": "csv", "biomet.columns": "TA = Air_TempC_Avg [centigrade-ish]",
           "biomet.timestamp_end_column": "DATE_TIME",
           "biomet.timestamp_format": "%Y-%m-%d %H:%M:%S"}
    pred = biomet_stored_columns(cfg, {})
    assert pred.names == ["TA"]
    (problem,) = pred.problems
    assert "column TA declares the unit 'centigrade-ish'" in problem
    # declared in the metadata, it reads
    ok = biomet_stored_columns(cfg, {"biomet.vid.TA.source_units": "degC"})
    assert not ok.problems and ok.columns[0].unit == "K"


# ── Descriptions with no columns ────────────────────────────────────────

@pytest.mark.parametrize("cfg", [
    {}, {"biomet.format": "icos_l2"}, {"biomet.format": "ghg"},
    {"biomet.format": "campbell"}], ids=["none", "icos_l2", "ghg", "campbell"])
def test_with_nothing_described_there_are_no_columns(cfg):
    pred = biomet_stored_columns(cfg, {})
    assert pred.columns == () and pred.ignored == ()
    assert not pred.complete          # only the metadata spoke, and it named none


def test_a_csv_layout_without_columns_gives_none_and_says_what_is_missing():
    pred = biomet_stored_columns({"biomet.format": "csv"}, {})
    assert pred.columns == () and pred.complete
    (problem,) = pred.problems
    assert problem.startswith("[biomet] format = csv reads a plain CSV by its declared layout")
    assert "columns (the variables" in problem


def test_an_incomplete_layout_still_names_its_columns():
    pred = biomet_stored_columns({"biomet.format": "csv", "biomet.columns": "TA [degC]"}, {})
    assert pred.names == ["TA"] and len(pred.problems) == 1


def test_an_empty_source_header_gives_none():
    pred = biomet_stored_columns({"biomet.format": "icos_l2"}, {}, source_columns=[])
    assert pred.columns == () and pred.complete


# ── The formats whose files carry their columns ─────────────────────────

def test_a_ghg_biomet_metadata_names_the_columns():
    pred = biomet_stored_columns({"biomet.format": "ghg"}, {},
                                 source_columns=ghg_biomet_metadata_columns(_BIO_MD))
    assert pred.complete and pred.names == ["TA", "RH"]
    got = _by_name(pred)
    assert got["TA"] == BiometColumn("TA", "TA_1_1_1", "degC", "K", "TA")
    assert got["RH"].source == "RH_1_1_1"
    assert pred.ignored == (("DATE", "a time stamp"), ("TIME", "a time stamp"))


def test_without_a_source_header_the_metadata_names_what_it_declares():
    md = {"biomet.vid.TA.source_units": "degC", "biomet.vid.SWIN.source_units": "W/m^2",
          "Site.latitude": "55.4"}
    pred = biomet_stored_columns({"biomet.format": "ghg"}, md)
    assert not pred.complete
    assert pred.names == ["TA", "SWIN"]
    assert _by_name(pred)["SWIN"].output_name == "SW_IN"


def test_a_campbell_header_names_its_variables():
    header = ([("TIMESTAMP", "TS"), ("RECORD", "RN")]
              + [(c, u) for c, u, _t in COLUMNS if c != "note"])
    pred = biomet_stored_columns({"biomet.format": "campbell"}, {}, source_columns=header)
    assert pred.names == ["TA", "RH", "PA", "WS", "WD", "G", "G_1_1_1", "TA_1_1_2", "e_amb"]
    got = _by_name(pred)
    assert got["TA"] == BiometColumn("TA", "TA_1_1_1", "degC", "K", "TA")
    assert got["G_1_1_1"].source == "G_1_1_1"          # the logger's own bare G keeps G
    assert pred.ignored == (("TIMESTAMP", "a time stamp or record number"),
                            ("RECORD", "a time stamp or record number"))


def test_an_icos_l2_header_keeps_positions_and_leaves_out_stamps_and_companions():
    header = ["TIMESTAMP_START", "TIMESTAMP_END", "TA", "TA_1_1_1", "TA_1_1_1_SD",
              "TA_1_1_1_N", "PA", "P"]
    pred = biomet_stored_columns({}, {}, source_columns=header)
    assert pred.format == "icos_l2" and pred.complete
    assert pred.names == ["TA", "TA_1_1_1", "PA", "P"]
    assert _by_name(pred)["PA"].unit == "Pa"
    assert dict(pred.ignored) == {"TIMESTAMP_START": "a time stamp",
                                  "TIMESTAMP_END": "a time stamp",
                                  "TA_1_1_1_SD": "a statistic companion",
                                  "TA_1_1_1_N": "a statistic companion"}


# ── The prediction is what onboarding stores ────────────────────────────

def _assert_is_the_store(pred, store_dir):
    manifest = Store.open(store_dir).manifest
    assert pred.names == manifest.biomet_column_schema
    assert {c.name: c.unit for c in pred.columns if c.unit} == manifest.biomet_units


def test_a_csv_prediction_is_what_onboarding_stores(site):
    p = _csi_like(site["tmp"] / "biomet.csv")
    columns = "TA = Air_TempC_Avg [degC], RH [percent], WS = WS_ms"
    site["configure"](_layout(p, START_END, columns=columns))
    site["cli"]("onboard", "biomet")
    pred = biomet_stored_columns({"biomet.format": "csv", "biomet.columns": columns}, {})
    _assert_is_the_store(pred, site["store"])


@pytest.mark.parametrize("writer", [write_tob1, write_toa5], ids=["TOB1", "TOA5"])
def test_a_campbell_prediction_is_what_onboarding_stores(site, writer):
    columns = [c for c in COLUMNS if c[0] != "note"]
    p = writer(site["tmp"] / "met.dat", T0, 6, 1800, columns=columns)
    site["configure"](f"format = campbell\ndata_file = {p}\n")
    site["cli"]("onboard", "biomet")
    stamps = ([("SECONDS", ""), ("NANOSECONDS", ""), ("RECORD", "")] if writer is write_tob1
              else [("TIMESTAMP", "TS"), ("RECORD", "RN")])
    pred = biomet_stored_columns({"biomet.format": "campbell"}, {},
                                 source_columns=stamps + [(c, u) for c, u, _t in columns])
    _assert_is_the_store(pred, site["store"])


def test_a_ghg_prediction_is_what_the_reader_gives(tmp_path: pathlib.Path):
    datah = "DATAH\tDATE\tTIME\tTA_1_1_1(C)\tRH_1_1_1(%)"
    archive = _bio_archive(tmp_path / f"{_DAY:%Y-%m-%dT%H%M%S}_{_ID}.ghg", datah, _BIO_MD)
    df, units = _read_ghg_biomet_member(archive, 3600, {}, str(archive), {})
    pred = biomet_stored_columns({"biomet.format": "ghg"}, {},
                                 source_columns=ghg_biomet_metadata_columns(_BIO_MD))
    stored = [c for c in df.columns
              if c not in {"timestamp_start_utc", "timestamp_end_utc", "source_file"}]
    assert pred.names == stored
    assert {c.name: c.unit for c in pred.columns if c.unit} == units


# ── An untyped column keeps the unit its logger declares (fluxit-256) ────

_UNTYPED_DATAH = "DATAH\tDATE\tTIME\tTA_1_1_1(C)\tDAQM_T(C)\tDAQM_V(V)"


@pytest.mark.parametrize("enabled", ["true", "false"])
def test_an_untyped_ghg_column_is_stored_as_read_in_its_declared_unit(
        tmp_path: pathlib.Path, enabled: str):
    archive = _bio_archive(tmp_path / f"{_DAY:%Y-%m-%dT%H%M%S}_{_ID}.ghg",
                           _UNTYPED_DATAH, None)
    cfg = {"units.enabled": enabled}
    df, units = _read_ghg_biomet_member(archive, 3600, cfg, str(archive), {})
    # the logger's own channels: their unit, their values as logged
    assert units["DAQM_T"] == "degC" and units["DAQM_V"] == "V"
    assert (df["DAQM_T"] == 50.0).all()
    assert df["DAQM_V"].tolist() == [float(k) for k in range(30)]
    # a typed column is converted when units are on, and has no unit when off
    if enabled == "true":
        assert units["TA"] == "K" and df["TA"].iloc[0] == pytest.approx(283.15)
    else:
        assert "TA" not in units and df["TA"].iloc[0] == 10.0
    # the prediction says the same, stored as read: from and to the same unit
    pred = _by_name(biomet_stored_columns(
        {"biomet.format": "ghg", **cfg}, {},
        source_columns=[("DATE", ""), ("TIME", ""), ("TA_1_1_1", "C"),
                        ("DAQM_T", "C"), ("DAQM_V", "V")]))
    assert (pred["DAQM_T"].source_unit, pred["DAQM_T"].unit) == ("degC", "degC")
    assert (pred["DAQM_V"].source_unit, pred["DAQM_V"].unit) == ("V", "V")


def test_an_untyped_biomet_column_s_unit_reaches_the_output_unit_table():
    from fluxit.output_units import column_unit
    from fluxit.run import _merge_biomet_into_output
    from fluxit.units import _scale_metrics_for_output

    canonical: dict = {}
    out = _merge_biomet_into_output({}, {"DAQM_T": 21.5, "DAQM_V": 12.1},
                                    {"DAQM_T": "degC", "DAQM_V": "V"}, canonical)
    written: dict = {}
    scaled = _scale_metrics_for_output({}, out, canonical, "", written_units=written)
    # no conversion: an untyped column is written as logged
    assert scaled == {"DAQM_T": 21.5, "DAQM_V": 12.1}
    filled = ["DAQM_T", "DAQM_V"]
    assert column_unit("DAQM_T", {}, written, filled) == "degC"
    assert column_unit("DAQM_V", {}, written, filled) == "V"

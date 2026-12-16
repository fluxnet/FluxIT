"""Tests for the EP-aligned BADM per-row column emitter."""
from __future__ import annotations

import pytest

from fluxit.output_badm import (
    _gases_from_columns,
    _gases_from_metadata,
    _sa_handle,
    derive_badm,
    expected_badm_columns,
)


def _md_de_geb_like():
    """Realistic metadata for a single-sonic + LI-7200 closed-path setup."""
    return {
        "Site": {
            "name": "DE-Geb",
            "latitude": 51.1,
            "longitude": 10.92,
            "elevation": 161.0,
            "canopy_height": 1.0,
            "displacement_height": 0.67,
            "roughness_length": 0.1,
            "logger_swver": "7.0.9",
        },
        "instrument.A": {
            "id": "HS50", "type": "anemometer", "model": "hs_50",
            "height": 3.05, "north_offset": 180.0,
            "wformat": "uvw", "wref": "spar",
        },
        "instrument.B": {
            "id": "LI7200", "type": "gas_analyzer", "model": "li7200",
            "path_type": "closed",
            "tube_length": 100.0, "tube_inner_diam": 4.0, "flow_rate": 15.0,
            "offset_east": 0.0, "offset_north": 0.0, "offset_vertical": -2.0,
        },
        "vid.CO2_MIXING_RATIO@B": {"source_units": "umol/mol"},
        "vid.H2O_MIXING_RATIO@B": {"source_units": "mmol/mol"},
        "d": 0.67,
    }


def _md_open_path_only():
    """Open-path GA (LI-7500) — should suppress tube fields."""
    md = _md_de_geb_like()
    md["instrument.B"]["model"] = "li7500"
    md["instrument.B"]["path_type"] = "open"
    md["instrument.B"].pop("tube_length", None)
    md["instrument.B"].pop("tube_inner_diam", None)
    md["instrument.B"].pop("flow_rate", None)
    return md


# -----------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------

def test_sa_handle_picks_anemometer_first():
    md = _md_de_geb_like()
    assert _sa_handle(md) == "A"


def test_gases_from_metadata():
    md = _md_de_geb_like()
    assert _gases_from_metadata(md) == ["CO2", "H2O"]


def test_gases_from_columns_recognises_short_names():
    out = {"CO2_DRY": 400e-6, "H2O_DRY": 10e-3, "CH4_DRY": 1.9e-6}
    species = _gases_from_columns(out)
    assert "CO2" in species
    assert "H2O" in species
    assert "CH4" in species


# -----------------------------------------------------------------
# Site / canopy / acquisition timing
# -----------------------------------------------------------------

def test_site_location_columns():
    md = _md_de_geb_like()
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    assert d["BADM_LOCATION_LAT"]  == pytest.approx(51.1)
    assert d["BADM_LOCATION_LONG"] == pytest.approx(10.92)
    assert d["BADM_LOCATION_ELEV"] == pytest.approx(161.0)
    assert d["BADM_HEIGHTC"]       == pytest.approx(1.0)
    assert d["DISPLACEMENT_HEIGHT"] == pytest.approx(0.67)
    assert d["ROUGHNESS_LENGTH"]   == pytest.approx(0.1)


def test_acquisition_timing_columns():
    md = _md_de_geb_like()
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    # 1800 s = 30 min
    assert d["FILE_TIME_DURATION"]      == pytest.approx(30.0)
    assert d["BADM_INST_AVERAGING_INT"] == pytest.approx(30.0)
    # EP convention: column is misnamed "INT" but actually carries Hz.
    assert d["BADM_INST_SAMPLING_INT"]  == pytest.approx(20.0)


def test_logger_swver_parsed():
    md = _md_de_geb_like()
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    assert d["LOGGER_SWVER_MAJOR"]    == 7
    assert d["LOGGER_SWVER_MINOR"]    == 0
    assert d["LOGGER_SWVER_REVISION"] == 9


# -----------------------------------------------------------------
# Sonic anemometer block
# -----------------------------------------------------------------

def test_sonic_anemometer_block_from_db():
    md = _md_de_geb_like()
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    # User metadata
    assert d["BADM_INST_HEIGHT_SA"]      == pytest.approx(3.05)
    assert d["BADM_SA_OFFSET_NORTH"]     == pytest.approx(180.0)
    assert d["BADM_INST_SA_WIND_FORMAT"] == "uvw"
    assert d["BADM_INST_SA_GILL_ALIGN"]  == "spar"
    # Database (instruments.ini sa.hs_50)
    assert d["MANUFACTURER_SA"] == "Gill"
    assert d["BADM_INST_MODEL_SA"] == "HS-50"
    # Path lengths: instruments.ini stores mm; EP outputs cm. /10 conversion.
    assert d["HPATH_SA"] == pytest.approx(11.0)   # 110 mm -> 11 cm
    assert d["VPATH_SA"] == pytest.approx(12.5)   # 125 mm -> 12.5 cm
    # Response time: ms in ini -> s in output. /1000 conversion.
    assert d["RESPONSE_TIME_SA"] == pytest.approx(0.02)


# -----------------------------------------------------------------
# Per-gas-analyzer block (gas-agnostic)
# -----------------------------------------------------------------

def test_gas_analyzer_block_emits_per_species():
    md = _md_de_geb_like()
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    # CO2 + H2O on instrument B (LI-7200, closed path)
    for sp in ("CO2", "H2O"):
        assert d[f"MANUFACTURER_GA_{sp}"] == "LI-COR"
        assert d[f"BADM_INST_MODEL_GA_{sp}"] == "LI-7200"
        # Closed-path tube fields populated.
        assert d[f"BADM_INST_GA_CP_TUBE_LENGTH_GA_{sp}"]  == pytest.approx(100.0)
        assert d[f"BADM_INST_GA_CP_TUBE_IN_DIAM_GA_{sp}"] == pytest.approx(4.0)
        assert d[f"BADM_INST_GA_CP_TUBE_FLOW_RATE_GA_{sp}"] == pytest.approx(15.0)
    # No CH4 / N2O configured — those columns must not appear.
    assert "MANUFACTURER_GA_CH4" not in d
    assert "BADM_INST_MODEL_GA_N2O" not in d
    # No GS4 placeholder either.
    assert "MANUFACTURER_GA_GS4" not in d
    assert "MANUFACTURER_GA_NONE" not in d


def test_open_path_suppresses_tube_fields_to_err_label():
    md = _md_open_path_only()
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    for sp in ("CO2", "H2O"):
        # None → writer fills configured err_label (e.g. -9999)
        assert d[f"BADM_INST_GA_CP_TUBE_LENGTH_GA_{sp}"]  is None
        assert d[f"BADM_INST_GA_CP_TUBE_IN_DIAM_GA_{sp}"] is None
        assert d[f"BADM_INST_GA_CP_TUBE_FLOW_RATE_GA_{sp}"] is None


def test_pair_separation_subtracts_sa_offset():
    md = _md_de_geb_like()
    md["instrument.A"]["offset_east"] = 1.0
    md["instrument.A"]["offset_north"] = 0.5
    md["instrument.A"]["offset_vertical"] = 0.0
    md["instrument.B"]["offset_east"] = 1.5    # +0.5 east of SA
    md["instrument.B"]["offset_north"] = 0.0   # -0.5 of SA
    md["instrument.B"]["offset_vertical"] = -2.0
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    assert d["BADM_INSTPAIR_EASTWARD_SEP_GA_CO2"]  == pytest.approx(0.5)
    assert d["BADM_INSTPAIR_NORTHWARD_SEP_GA_CO2"] == pytest.approx(-0.5)
    assert d["BADM_INSTPAIR_HEIGHT_SEP_GA_CO2"]    == pytest.approx(-2.0)


def test_no_pair_separation_when_the_sonic_lookup_fails(monkeypatch):
    """A sonic whose specs cannot be looked up has unknown offsets: the
    separations are not written, where they were measured from an assumed 0
    (fluxit-285). The analyser's own columns stay."""
    from fluxit import output_badm

    def fail(md, handle):
        raise KeyError(handle)

    monkeypatch.setattr(output_badm, "resolve_sa_specs", fail)
    md = _md_de_geb_like()
    md["instrument.A"]["offset_east"] = 1.0
    md["instrument.B"]["offset_east"] = 1.5
    md["instrument.B"]["offset_vertical"] = -2.0
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    for axis in ("EASTWARD", "NORTHWARD", "HEIGHT"):
        assert f"BADM_INSTPAIR_{axis}_SEP_GA_CO2" not in d
    assert "BADM_INST_MODEL_GA_CO2" in d


def test_pair_separation_is_written_against_true_north():
    """Farm Eagle (bench-068): CSI's separation, 19 cm north and 3 cm west of
    the sonic against true north, declared ``angle_frame = geographic`` with a
    declination of 10.84 deg east. The slot's md holds it turned to magnetic
    north (18.10 / -6.52); the BADM columns carry the true 19 / -3 back, as
    the dictionary's N-S / E-W separation (ECSYS_SEP_*) names no other north.
    """
    from fluxit.metadata import build_md_struct
    flat = {
        "Site.magnetic_offset": 10.84,
        "instrument.A.type": "anemometer", "instrument.A.model": "csat3a",
        "instrument.A.north_offset": 180.0,
        "instrument.A.angle_frame": "geographic",
        "instrument.B.type": "gas_analyzer", "instrument.B.model": "li7700",
        "instrument.B.path_type": "open",
        "instrument.B.offset_north": 19.0, "instrument.B.offset_east": -3.0,
        "instrument.B.offset_vertical": 0.0,
        "instrument.B.angle_frame": "geographic",
        "vid.CH4_MIXING_RATIO@B.source_units": "nmol/mol",
    }
    md = build_md_struct(flat)
    # The slot's md is against magnetic north, as the bench saw it.
    assert md["instrument.B"]["offset_north"] == pytest.approx(18.10, abs=0.005)
    assert md["instrument.B"]["offset_east"] == pytest.approx(-6.52, abs=0.005)
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    assert d["BADM_INSTPAIR_NORTHWARD_SEP_GA_CH4"] == pytest.approx(19.0)
    assert d["BADM_INSTPAIR_EASTWARD_SEP_GA_CH4"] == pytest.approx(-3.0)
    assert d["BADM_INSTPAIR_HEIGHT_SEP_GA_CH4"] == pytest.approx(0.0)
    # The sonic's orientation stays magnetic: EC_SA_OFFSET_N is "from magnetic
    # north" in the same dictionary.
    assert d["BADM_SA_OFFSET_NORTH"] == pytest.approx(180.0 - 10.84)


def test_pair_separation_declared_magnetic_is_turned_to_true_north():
    """A separation entered against magnetic north (the default frame) is
    turned by +D: 10 cm magnetic north under D = 90 deg east is 10 cm east."""
    md = _md_de_geb_like()
    md["Site"]["magnetic_offset"] = 90.0
    md["instrument.B"]["offset_north"] = 10.0
    md["instrument.B"]["offset_east"] = 0.0
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    assert d["BADM_INSTPAIR_NORTHWARD_SEP_GA_CO2"] == pytest.approx(0.0, abs=1e-12)
    assert d["BADM_INSTPAIR_EASTWARD_SEP_GA_CO2"] == pytest.approx(10.0)


# -----------------------------------------------------------------
# Schema helper
# -----------------------------------------------------------------

def test_expected_badm_columns_gas_agnostic():
    md = _md_de_geb_like()
    cols = expected_badm_columns(md)
    # Always-on columns
    assert "BADM_LOCATION_LAT" in cols
    assert "BADM_INST_HEIGHT_SA" in cols
    # Per-gas columns only for present species.
    assert "BADM_INST_MODEL_GA_CO2" in cols
    assert "BADM_INST_MODEL_GA_H2O" in cols
    assert "BADM_INST_MODEL_GA_CH4" not in cols
    assert "BADM_INST_MODEL_GA_GS4" not in cols
    assert "BADM_INST_MODEL_GA_NONE" not in cols


def test_missing_metadata_returns_nones_not_crash():
    """An empty Site block shouldn't crash; values come back as None."""
    md = {"Site": {}}
    d = derive_badm(md, cfg=None, slot_seconds=1800, sampling_hz=20.0)
    assert d["BADM_LOCATION_LAT"] is None
    assert d["FILE_TIME_DURATION"] == 30.0  # cfg-derived, not metadata

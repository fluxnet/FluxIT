"""GHG ingestion: reader, biomet member, timezone/template scraping helpers.

The real-data e2e (AGROFLUX: 166 archives, EC + biomet, verified value-by-value
against the archives' own embedded EddyPro outputs) ran during development;
these tests pin the pieces with synthetic archives so the suite needs no
external data.

Units and timestamps get the emphasis: the payload timezone header uses POSIX
sign inversion (``Etc/GMT-1`` is UTC+1), biomet rows cover [stamp, stamp+cadence),
and every value crossing the store boundary is unit-harmonized.
"""

from __future__ import annotations

import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.biomet import biomet_source_unit_for
from fluxit.build_metadata_timeline import (
    _payload_timezone, _standard_utc_offset_str, _template_from_name,
)
from fluxit.onboard_biomet import ghg_biomet_store_name
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_store_name_maps_the_position_1_primary_to_bare():
    assert ghg_biomet_store_name("TA_1_1_1") == "TA"
    assert ghg_biomet_store_name("DAQM_T_1_1_1") == "DAQM_T"
    assert ghg_biomet_store_name("ALB_1_1_2") == "ALB_1_1_2"   # not position 1
    assert ghg_biomet_store_name("SWIN_2_1_1") == "SWIN_2_1_1"


def test_standard_utc_offset_handles_posix_inversion():
    assert _standard_utc_offset_str("Etc/GMT-1") == "+01:00"   # = UTC+1 (!)
    assert _standard_utc_offset_str("Etc/GMT+5") == "-05:00"
    assert _standard_utc_offset_str("UTC") == "+00:00"


def test_standard_utc_offset_strips_dst():
    # Berlin standard time is +01:00 regardless of when it is sampled.
    assert _standard_utc_offset_str("Europe/Berlin") == "+01:00"
    # Southern hemisphere: standard is +10:00 even though January is DST.
    assert _standard_utc_offset_str("Australia/Sydney") == "+10:00"


def test_payload_timezone_parses_the_preamble():
    payload = (b"Model:\tLI-7200\nSN:\t72H-0638\nInstrument:\tAIU-1464\n"
               b"File Type:\t2\nSoftware Version:\t8.9.0\n"
               b"Timestamp:\t13:30:00\nTimezone:\tEtc/GMT-1\nDATAH\t...\n")
    assert _payload_timezone(payload) == "Etc/GMT-1"
    assert _payload_timezone(b"no preamble here\n") is None


def test_template_derived_from_an_archive_name():
    t = _template_from_name("2024-09-27T133000_AIU-1464.ghg")
    assert t == "yyyy-mm-ddTHHMM??_AIU-1464.ghg"
    from fluxit.timeline import extract_timestamp_from_filename
    ts = extract_timestamp_from_filename("2024-09-27T133000_AIU-1464.ghg",
                                         {"file_name_template": t})
    assert (ts.year, ts.month, ts.day, ts.hour, ts.minute) == (2024, 9, 27, 13, 30)
    # a file restarted mid-slot, and nothing of another analyser
    assert extract_timestamp_from_filename("2024-09-27T134512_AIU-1464.ghg",
                                           {"file_name_template": t}).minute == 45
    with pytest.raises(ValueError, match="fixed text"):
        extract_timestamp_from_filename("2024-09-27T133000_AIU-1500.ghg",
                                        {"file_name_template": t})


def test_biomet_source_unit_precedence():
    md = {"biomet.vid.TA.source_units": "degF",
          "biomet.vid.SWC_2_1_1.source_units": "percent"}
    # pair (base name) beats the ICOS convention
    assert biomet_source_unit_for("TA", md) == "degF"
    assert biomet_source_unit_for("TA", {}) == "degC"          # convention
    # pair exact-column beats base
    assert biomet_source_unit_for("SWC_2_1_1", md) == "percent"
    # unknown column, no declaration -> None
    assert biomet_source_unit_for("WEIRD_THING", {}) is None


# ---------------------------------------------------------------------------
# Synthetic .ghg archives, end to end through the CLI
# ---------------------------------------------------------------------------

_EC_PREAMBLE = ("Model:\tLI-7200 Enclosed CO2/H2O Analyzer\nSN:\t72H-0000\n"
                "Instrument:\tTEST-0001\nFile Type:\t2\n"
                "Software Version:\t8.9.0\nTimestamp:\t{hhmm}\n"
                "Timezone:\tEtc/GMT-1\n")


def _ec_member(name_hhmm: str, epoch0: int, n: int = 4) -> str:
    """A tiny .data payload: DATA token, Seconds, U, V (tab-separated)."""
    lines = [_EC_PREAMBLE.format(hhmm=name_hhmm)
             + "DATAH\tSeconds\tU (m/s)\tV (m/s)"]
    for i in range(n):
        lines.append(f"DATA\t{epoch0 + i}\t{1.0 + i}\t{2.0 + i}")
    return "\n".join(lines) + "\n"


def _biomet_member(date: str, hhmm0: tuple[int, int], n: int = 3) -> str:
    hdr = ("Instrument:\tsmart2-test\nFile Type:\t2\nSoftware Version:\t8.9.0\n"
           f"Timestamp:\t{hhmm0[0]:02d}:{hhmm0[1]:02d}:00\nTimezone:\tEtc/GMT-1\n"
           "DATAH\tDATE\tTIME\tTA_1_1_1(C)\tRH_1_1_1(%)\tSWIN_1_1_1(W/m^2)")
    rows = []
    for i in range(n):
        rows.append(f"DATA\t{date}\t{hhmm0[0]:02d}:{hhmm0[1] + i:02d}:00:000"
                    f"\t{20.0 + i}\t{50.0}\t{400.0 + i}")
    return hdr + "\n" + "\n".join(rows) + "\n"


def _write_archive(folder, name_local: str, epoch_utc: int):
    """One synthetic archive stamped ``name_local`` (local = UTC+1)."""
    date, hhmmss = name_local.split("T")
    hh, mi = int(hhmmss[:2]), int(hhmmss[2:4])
    arc = folder / f"{name_local}_TEST-0001.ghg"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr(f"{name_local}_TEST-0001.data",
                    _ec_member(f"{hh:02d}:{mi:02d}:00", epoch_utc))
        zf.writestr(f"{name_local}_TEST-0001-biomet.data",
                    _biomet_member(date, (hh, mi)))
    return arc


def _write_pair(md_path):
    md_path.write_text(
        "[Site]\nname = T\nlatitude = 50.0\nlongitude = 8.0\n"
        "elevation = 100\nsampling_frequency = 0.00222\n"
        "utc_offset = +01:00\n"
        "input_timestamp = local_standard\ninput_timestamp_reference = start\n\n"
        "[instrument.A]\nid = sonic\ntype = anemometer\nmodel = custom\npath_length = 125\nhpath_length = 110\nresponse_time = 20\n"
        "height = 3.0\n\n"
        "[profile.ghg_v1]\nseparator = tab\nheader_rows = 8\n"
        "columns = IGNORE, IGNORE, U@A, V@A\nexpected_cols = 4\n\n"
        "[vid.U@A]\nsource_units = m/s\n\n[vid.V@A]\nsource_units = m/s\n\n"
        "[biomet.vid.TA]\nsource_units = degC\n\n"
        "[metadata.defaults]\nprofile_id = ghg_v1\n\n"
        "[project]\nfile_name_template = yyyy-mm-ddTHHMM00_TEST-0001.ghg\n",
        encoding="utf-8")


@pytest.fixture
def ghg_site(tmp_path, monkeypatch):
    raw = tmp_path / "raw"; raw.mkdir()
    out = tmp_path / "out"; out.mkdir()
    # Two half-hour archives: 13:30 and 14:00 local = 12:30, 13:00 UTC.
    _write_archive(raw, "2024-09-27T133000", 1727440200)
    _write_archive(raw, "2024-09-27T140000", 1727442000)
    md = tmp_path / "metadata.ini"; _write_pair(md)
    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"
    ini.write_text(
        "[project]\nid = GHGTEST\nversion = 0.0.1\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\nglob_pattern = *.ghg\n"
        f"output_dir = {out}\nstore_dir = {store_dir}\n\n"
        f"[biomet]\nformat = ghg\ndata_dir = {raw}\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")

    def onboard():
        monkeypatch.setattr(sys, "argv",
                            ["python", "onboard", "--project-settings", str(ini)])
        fluxit_run.main()

    return {"onboard": onboard, "store": store_dir, "raw": raw}


def test_ghg_ec_onboarding_resolves_local_names_to_utc_slots(ghg_site):
    ghg_site["onboard"]()
    store = Store.open(ghg_site["store"])
    ts = sorted(s.timestamp for s in store.manifest.file_index)
    # 13:30 / 14:00 local at UTC+1 -> 12:30 / 13:00 UTC
    assert ts == [1727440200, 1727442000]


def test_ghg_ec_payload_values_and_columns(ghg_site):
    ghg_site["onboard"]()
    store = Store.open(ghg_site["store"])
    e = min(store.manifest.file_index, key=lambda s: s.timestamp)
    d = store.read_file_as_stored(e)
    assert list(d.columns) == ["U@A", "V@A"], "DATA token and IGNORE dropped"
    assert d["U@A"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_ghg_biomet_native_cadence_units_and_intervals(ghg_site):
    ghg_site["onboard"]()
    store = Store.open(ghg_site["store"])
    bio = store.read_biomet()
    assert len(bio) == 6, "3 one-minute rows per archive x 2 archives"
    # 13:30 local -> 12:30 UTC; row covers [stamp, stamp+cadence)
    first = bio.sort_values(BIOMET_TS_START).iloc[0]
    assert first[BIOMET_TS_START] == 1727440200
    assert first[BIOMET_TS_END] - first[BIOMET_TS_START] == 60
    # TA declared degC in the pair -> canonical K in the store
    assert first["TA"] == pytest.approx(20.0 + 273.15)
    # SWIN taken from the DATAH header unit (W/m^2), stored as-is
    assert first["SWIN"] == pytest.approx(400.0)


def test_ghg_pair_override_beats_the_header_unit(ghg_site, tmp_path):
    """A user override of a biomet unit flows into the stored values."""
    md = tmp_path / "metadata.ini"
    text = md.read_text(encoding="utf-8")
    md.write_text(text.replace("[biomet.vid.TA]\nsource_units = degC",
                               "[biomet.vid.TA]\nsource_units = K"),
                  encoding="utf-8")
    ghg_site["onboard"]()
    store = Store.open(ghg_site["store"])
    bio = store.read_biomet().sort_values(BIOMET_TS_START)
    # declared K -> no conversion: 20.0 stays 20.0
    assert bio.iloc[0]["TA"] == pytest.approx(20.0)


def test_the_onboarding_period_bounds_the_biomet_archives_too(ghg_site):
    """The biomet stream used to hash and read every archive of the folder
    whatever the period, which is where a week out of a 2711-archive folder
    spent its minutes (REPORT-001, finding 11). An archive is one slot,
    placed by name, so the period bounds it as it bounds the EC stream."""
    ini = ghg_site["raw"].parent / "project.ini"
    ini.write_text(ini.read_text(encoding="utf-8")
                   + "\n[onboarding]\nstart_date = 2024-09-27T13:30\nend_date = 2024-09-27T14:00\n",
                   encoding="utf-8")
    ghg_site["onboard"]()
    store = Store.open(ghg_site["store"])
    assert [s.timestamp for s in store.manifest.file_index] == [1727440200]
    assert list(store.manifest.biomet_files) == ["2024-09-27T133000_TEST-0001.ghg"]
    bio = store.read_biomet()
    assert len(bio) == 3 and bio[BIOMET_TS_START].min() == 1727440200

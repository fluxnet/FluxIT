"""A GHG archive's meaning comes from its embedded .metadata, not from the
data file's header lines (Grey, 2026-11-04; fluxit-042).

Each test builds an archive whose header lines say something the .metadata
does not, and checks that FluxIT reads the .metadata. Where the .metadata
says nothing, the header is read as before; the bench tests show that on the
bench the two agree.
"""
# The stamps are a logger's clock, which carries no zone.
# ruff: noqa: DTZ001
from __future__ import annotations

import pathlib
import zipfile
from datetime import datetime, timedelta

import pytest
import testdata

from fluxit import ghg_archive
from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.timeline import FileClock

_BENCH = testdata.bench()
_KRONENHOF = _BENCH / "ghg-week" / "data"
_ARCTIC = _BENCH / "samples" / "arctic_tundra"

_MD = """;GHG_METADATA
[Site]
site_name=T
altitude=100
latitude=50.0
longitude=8.0
canopy_height=0.1

[Timing]
acquisition_frequency=10.0
file_duration=30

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


def _col(i: int, var: str, inst: str, unit: str = "m_sec", mtype: str = "") -> str:
    return (f"col_{i}_variable={var}\ncol_{i}_instrument={inst}\n"
            f"col_{i}_measure_type={mtype}\ncol_{i}_unit_in={unit}\n"
            f"col_{i}_conversion=none\ncol_{i}_a_value=0\ncol_{i}_b_value=0\n")


_COLS = (_col(1, "not_numeric", "r3_50_1", "") + _col(2, "u", "r3_50_1")
         + _col(3, "v", "r3_50_1") + _col(4, "w", "r3_50_1")
         + _col(5, "co2", "li7200_1", "mmol_m3", "molar_density"))


def _profile_columns(base_text: str) -> list[str]:
    line = next(ln for ln in base_text.splitlines() if ln.startswith("columns ="))
    return [t.strip() for t in line.split("=", 1)[1].split(",")]


# ── 1. The converter is given no raw sample ──────────────────────────

def test_the_scrape_names_no_column_from_the_data_members_first_line(tmp_path):
    # A first line that would name column 1 the sonic's SA_DIAG, were it read:
    # the converter resolves a not_numeric column from a raw sample's first
    # line, its first token for the .metadata's col_1.
    folder = tmp_path / "ghg"
    folder.mkdir()
    name = "2024-10-09T000000_AIU-1464"
    with zipfile.ZipFile(folder / f"{name}.ghg", "w") as zf:
        zf.writestr(f"{name}.metadata", _MD + _COLS)
        zf.writestr(f"{name}.data",
                    "SA_DIAG\tU\tV\tW\tCO2\nTimezone:\tUTC\n"
                    "DATAH\tSeconds\tU\tV\tW\tCO2\nDATA\t0\t1.0\t2.0\t3.0\t4.0\n")
    r = scrape_ghg_folder(folder)
    columns = _profile_columns(r.base_text)
    assert not any(c.startswith("SA_DIAG") for c in columns)
    assert columns[1].upper() == "IGNORE"
    assert not [n for n in r.notes_json() if n["code"] == "column-from-header"]


def test_a_real_preamble_resolves_nothing_either_way(tmp_path):
    folder = tmp_path / "ghg"
    folder.mkdir()
    name = "2024-10-09T000000_AIU-1464"
    with zipfile.ZipFile(folder / f"{name}.ghg", "w") as zf:
        zf.writestr(f"{name}.metadata", _MD + _COLS)
        zf.writestr(f"{name}.data",
                    "Model:\tLI-7200 Enclosed CO2/H2O Analyzer\nTimezone:\tEtc/GMT-1\n"
                    "DATAH\tSeconds\tU\tV\tW\tCO2\nDATA\t0\t1.0\t2.0\t3.0\t4.0\n")
    r = scrape_ghg_folder(folder)
    assert _profile_columns(r.base_text)[1].upper() == "IGNORE"
    # The preamble's Timezone still dates the archive name: the .metadata
    # declares no zone.
    assert "utc_offset = +01:00" in r.base_text


# ── 2. The multi-period cut's stamp fields ───────────────────────────

_DAY = datetime(2026, 4, 10)
_OFFSET = timedelta(hours=1)          # Etc/GMT-1
_MIDNIGHT_UTC = int((_DAY - _OFFSET - datetime(1970, 1, 1)).total_seconds())
_ID = "TST-0001"


def _cut_metadata(date_var: str, time_var: str) -> str:
    """A period's .metadata: Seconds, Nanoseconds, then the date and time
    columns as ``date_var`` and ``time_var`` call them, then u and v."""
    return (_MD + _col(1, "ignore", "li7200_1", "") + _col(2, "ignore", "li7200_1", "")
            + _col(3, date_var, "li7200_1", "") + _col(4, time_var, "li7200_1", "")
            + _col(5, "u", "r3_50_1") + _col(6, "v", "r3_50_1"))


def _ec_member(start: datetime, n: int, datah: str) -> str:
    lines = ["Model:\tLI-7200 Enclosed CO2/H2O Analyzer\nTimezone:\tEtc/GMT-1\n" + datah]
    for i in range(n):
        t = start + timedelta(seconds=i)
        utc = int((t - _OFFSET - datetime(1970, 1, 1)).total_seconds())
        lines.append(f"DATA\t{utc}\t0\t{t:%Y-%m-%d}\t{t:%H:%M:%S}:000\t{i}\t2.0")
    return "\n".join(lines) + "\n"


def _multi(path: pathlib.Path, datah: str, metadata: str | None) -> pathlib.Path:
    """Two half hours at 1 Hz, each period with the given DATAH row and, if
    given, the .metadata."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for k in range(2):
            start = _DAY + timedelta(minutes=30 * k)
            stem = f"{start:%Y-%m-%dT%H%M%S}_{_ID}"
            zf.writestr(f"{stem}.data", _ec_member(start, 1800, datah))
            if metadata is not None:
                zf.writestr(f"{stem}.metadata", metadata)
    return path


def _clock() -> FileClock:
    return FileClock.single({"Site.utc_offset": "+01:00",
                             "Site.input_timestamp": "local_standard",
                             "Site.input_timestamp_reference": "start",
                             "Site.file_duration": "30"})


_DATAH_OTHER = "DATAH\tSeconds\tNanoseconds\tDatum\tZeit\tU (m/s)\tV (m/s)"
_DATAH = "DATAH\tSeconds\tNanoseconds\tDate\tTime\tU (m/s)\tV (m/s)"


def test_the_cut_finds_the_stamps_where_the_metadata_says(tmp_path):
    # The DATAH row names the two fields Datum and Zeit: by the header alone
    # the archive cannot be placed.
    p = _multi(tmp_path / f"2026-04-10_two_{_ID}.ghg", _DATAH_OTHER,
               _cut_metadata("DATE", "TIME"))
    assert ghg_archive.piece_starts(p, _clock(), 1800) == [_MIDNIGHT_UTC,
                                                           _MIDNIGHT_UTC + 1800]
    lo = (_MIDNIGHT_UTC + 3600) * 10**9
    text, ns = ghg_archive.read_piece(p, lo, lo + 1800 * 10**9, end_ref=False)
    assert len(ns) == 1800 and ns[0] == lo
    assert text.count(b"\nDATA\t") == 1800


def test_where_the_metadata_names_neither_the_header_is_read_as_before(tmp_path):
    # LI-COR's loggers call the date and time columns not_numeric.
    p = _multi(tmp_path / f"2026-04-10_two_{_ID}.ghg", _DATAH,
               _cut_metadata("not_numeric", "not_numeric"))
    assert ghg_archive.piece_starts(p, _clock(), 1800) == [_MIDNIGHT_UTC,
                                                           _MIDNIGHT_UTC + 1800]
    q = _multi(tmp_path / f"2026-04-10_other_{_ID}.ghg", _DATAH_OTHER,
               _cut_metadata("not_numeric", "not_numeric"))
    with pytest.raises(ValueError, match="names no Date and Time"):
        ghg_archive.piece_starts(q, _clock(), 1800)


def test_the_metadata_names_the_stamp_fields_once_each_or_not_at_all():
    assert ghg_archive.metadata_stamp_fields(_cut_metadata("DATE", "TIME")) == (3, 4)
    assert ghg_archive.metadata_stamp_fields(_cut_metadata("date", "Time")) == (3, 4)
    assert ghg_archive.metadata_stamp_fields(_cut_metadata("not_numeric", "TIME")) is None
    assert ghg_archive.metadata_stamp_fields(_cut_metadata("DATE", "DATE")) is None
    assert ghg_archive.metadata_stamp_fields("[Site]\nsite_name=T\n") is None
    assert ghg_archive.metadata_stamp_fields(None) is None


def _member_fields(path: pathlib.Path) -> list[tuple[tuple[int, int] | None, tuple[int, int]]]:
    """Each EC member's stamp fields by its .metadata, and by its DATAH row."""
    out = []
    with zipfile.ZipFile(path) as zf:
        for m in ghg_archive.members(zf):
            md = zf.read(m.metadata).decode("utf-8") if m.metadata else None
            with zf.open(m.data) as fh:
                head = fh.read(64 * 1024).decode("utf-8", errors="replace")
            datah = next(ln for ln in head.splitlines() if ln.startswith("DATAH"))
            names = [t.strip() for t in datah.split("\t")]
            out.append((ghg_archive.metadata_stamp_fields(md),
                        (names.index("Date"), names.index("Time"))))
    return out


@pytest.mark.skipif(not _ARCTIC.is_dir(), reason=f"the test bench is absent: no {_ARCTIC}")
def test_the_arctic_metadata_and_header_put_the_stamps_in_the_same_fields():
    archives = sorted(_ARCTIC.glob("*.ghg"))
    assert len(archives) == 2
    pairs = [pair for a in archives for pair in _member_fields(a)]
    assert len(pairs) == 7
    assert all(md == hdr == (6, 7) for md, hdr in pairs)


@pytest.mark.skipif(not _KRONENHOF.is_dir(), reason=f"the test bench is absent: no {_KRONENHOF}")
def test_kronenhofs_metadata_names_no_stamp_field():
    # LI-COR's own: col_6 and col_7 are not_numeric, so the header decides.
    (md, hdr), = _member_fields(min(_KRONENHOF.glob("*.ghg")))
    assert md is None and hdr == (6, 7)


# ── 3. GHG biomet's names and units ──────────────────────────────────

def _bvar(i: int, var: str, ident: str, unit: str) -> str:
    return (f"biomet_{i}_variable={var}\nbiomet_{i}_id={ident}\nbiomet_{i}_instrument=\n"
            f"biomet_{i}_unit_in={unit}\nbiomet_{i}_gain=\nbiomet_{i}_offset=\n"
            f"biomet_{i}_unit_out=\n")


_BIO_MD = (";GHG_BIOMET_METADATA\n[BiometFileDescription]\nbiomet_separator=tab\n"
           "biomet_header_rows=6\nbiomet_file_duration=30\nbiomet_data_label=DATA\n\n"
           "[BiometVariables]\n" + _bvar(1, "DATE", "DATE", "") + _bvar(2, "TIME", "TIME", "")
           + _bvar(3, "TA_1_1_1", "TA_1_1_1", "C") + _bvar(4, "", "RH_1_1_1", "%"))


def _bio_data(datah: str, start: datetime = _DAY, n: int = 30) -> str:
    rows = [f"DATA\t{t:%Y-%m-%d}\t{t:%H:%M:%S}:000\t{10.0 + k}\t50.0\t{k:03d}"
            for k, t in enumerate(start + timedelta(minutes=k) for k in range(n))]
    return ("Instrument:\tsmart2-test\nFile Type:\t2\nSoftware Version:\t8.9.0\n"
            f"Timestamp:\t{start:%H:%M:%S}\nTimezone:\tEtc/GMT-1\n{datah}\n"
            + "\n".join(rows) + "\n")


# What a header row says: other names and units than the .metadata's, and a
# last field the .metadata does not describe, as LI-COR's CHK is in none.
_BIO_DATAH_OTHER = "DATAH\tDATE\tTIME\tAirT(K)\tHum(other)\tCHK"


def _bio_archive(path: pathlib.Path, datah: str, metadata: str | None) -> pathlib.Path:
    stem = f"{_DAY:%Y-%m-%dT%H%M%S}_{_ID}"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{stem}-biomet.data", _bio_data(datah))
        if metadata is not None:
            zf.writestr(f"{stem}-biomet.metadata", metadata)
    return path


def _read_bio(path: pathlib.Path):
    from fluxit.onboard_biomet import _read_ghg_biomet_member
    return _read_ghg_biomet_member(path, 3600, {}, str(path), {})


def test_biomet_names_and_units_are_the_biomet_metadatas(tmp_path):
    df, units = _read_bio(_bio_archive(tmp_path / f"{_DAY:%Y-%m-%dT%H%M%S}_{_ID}.ghg",
                                       _BIO_DATAH_OTHER, _BIO_MD))
    # TA_1_1_1 in C, as the .metadata says: not the header's AirT in K.
    assert "TA" in df.columns and "AIRT" not in df.columns and "AirT" not in df.columns
    assert df["TA"].iloc[0] == pytest.approx(10.0 + 273.15)
    assert units["TA"] == "K"
    # A column the .metadata names by its id alone is named by it.
    assert "RH" in df.columns
    # The field past the .metadata's columns keeps the header's name.
    assert df["CHK"].tolist()[:3] == [0.0, 1.0, 2.0]


def test_without_a_biomet_metadata_the_header_names_them_as_before(tmp_path):
    df, _units = _read_bio(_bio_archive(tmp_path / f"{_DAY:%Y-%m-%dT%H%M%S}_{_ID}.ghg",
                                        _BIO_DATAH_OTHER, None))
    # The header's name, and its value as logged: AirT is no known variable.
    assert "AirT" in df.columns and "TA" not in df.columns
    assert df["AirT"].iloc[0] == pytest.approx(10.0)


def test_a_biomet_unit_that_does_not_convert_refuses_the_archive_in_words(tmp_path):
    """fluxit-288: the GHG reader checks its declared units as the other
    biomet readers do, so the refusal names the file, column and unit
    instead of being pint's DimensionalityError."""
    from fluxit.onboard_biomet import biomet_stored_columns
    md = _BIO_MD.replace("biomet_3_unit_in=C", "biomet_3_unit_in=%")
    path = _bio_archive(tmp_path / f"{_DAY:%Y-%m-%dT%H%M%S}_{_ID}.ghg", _BIO_DATAH_OTHER, md)
    with pytest.raises(ValueError, match=r"Biomet file .*\.ghg: column TA in '.*' does "
                                         r"not convert to K .*\[biomet\.vid\.TA\]"):
        _read_bio(path)
    # Declared over in the metadata, the archive reads.
    from fluxit.onboard_biomet import _read_ghg_biomet_member
    df, _u = _read_ghg_biomet_member(path, 3600, {}, str(path),
                                     {"biomet.vid.TA.source_units": "degC"})
    assert df["TA"].iloc[0] == pytest.approx(10.0 + 273.15)
    # The prediction from the archive's columns says the same.
    pred = biomet_stored_columns({"biomet.format": "ghg"}, {},
                                 [("DATE", ""), ("TIME", ""), ("TA_1_1_1", "%")])
    assert any("column TA in" in p for p in pred.problems)


def test_the_biomet_metadatas_columns_run_in_field_order():
    from fluxit.onboard_biomet import ghg_biomet_metadata_columns
    assert ghg_biomet_metadata_columns(_BIO_MD) == [
        ("DATE", ""), ("TIME", ""), ("TA_1_1_1", "C"), ("RH_1_1_1", "%")]
    gap = _BIO_MD.replace("biomet_4_", "biomet_5_")
    assert ghg_biomet_metadata_columns(gap) is None
    assert ghg_biomet_metadata_columns("[BiometFileDescription]\nbiomet_separator=tab\n") is None
    assert ghg_biomet_metadata_columns(None) is None


def test_a_periods_biomet_is_placed_by_the_date_and_time_its_metadata_names(tmp_path):
    # The header names the stamp fields otherwise: by it alone the period's
    # first record could not be read.
    p = tmp_path / f"2026-04-10_two_{_ID}.ghg"
    with zipfile.ZipFile(p, "w") as zf:
        for k in range(2):
            start = _DAY + timedelta(minutes=30 * k)
            stem = f"{start:%Y-%m-%dT%H%M%S}_{_ID}"
            zf.writestr(f"{stem}.data", _ec_member(start, 1800, _DATAH))
            zf.writestr(f"{stem}-biomet.data",
                        _bio_data("DATAH\tD\tT\tTA_1_1_1(C)\tRH_1_1_1(%)\tCHK", start))
            zf.writestr(f"{stem}-biomet.metadata", _BIO_MD)
    firsts = ghg_archive.biomet_firsts(p)
    assert [t for _m, t in firsts] == [_DAY, _DAY + timedelta(minutes=30)]


def _without_biomet_metadata(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for n in zin.namelist():
            if not n.lower().endswith("-biomet.metadata"):
                zout.writestr(n, zin.read(n))
    return dst


@pytest.mark.skipif(not _KRONENHOF.is_dir(), reason=f"the test bench is absent: no {_KRONENHOF}")
def test_kronenhofs_biomet_reads_alike_by_its_metadata_and_by_its_header(tmp_path):
    import pandas as pd
    archives = sorted(_KRONENHOF.glob("*.ghg"))
    for src in (archives[0], archives[len(archives) // 2], archives[-1]):
        by_md, units_md = _read_bio(src)
        by_hdr, units_hdr = _read_bio(_without_biomet_metadata(src, tmp_path / src.name))
        by_hdr["source_file"] = by_md["source_file"]
        pd.testing.assert_frame_equal(by_md, by_hdr)
        assert units_md == units_hdr
        # The record checksum, in no -biomet.metadata, is still stored.
        assert "CHK" in by_md.columns

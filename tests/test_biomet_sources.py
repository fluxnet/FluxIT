"""``biomet.data_dir`` as a set of sources, like ``io.raw_data_dir``.

One source per line, each a folder (walked through its subfolders) or a
file; the format's files, or ``glob_pattern``'s. The union is what onboards,
a file reached twice is read once, a source that does not exist is an
error naming it, and two distinct files of one bare name are refused naming
both (the manifest knows a biomet file by its name). A one-line
``data_dir`` reads its folder as before, now with its subfolders.
"""
from __future__ import annotations

import logging
import sys

import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.io import SourceCollisionError
from fluxit.onboard_biomet import resolve_biomet_files
from fluxit.store import Store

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


def _meteo(path, start: str, n: int = 48) -> None:
    """An ICOS L2 Meteo file of ``n`` half hours from ``start``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = pd.Timestamp(start)
    rows = ["TIMESTAMP_START,TIMESTAMP_END,TA,PA"]
    for i in range(n):
        a = t0 + pd.Timedelta(minutes=30 * i)
        b = a + pd.Timedelta(minutes=30)
        rows.append(f"{a:%Y%m%d%H%M},{b:%Y%m%d%H%M},{5 + 0.1 * i:.2f},101.3")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    out.mkdir()
    (raw / "20250101_0000_test.csv").write_text(
        "\n".join("1.0,0.1,0.05,290.0" for _ in range(200)) + "\n", encoding="utf-8")
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    ini = tmp_path / "project.ini"

    def configure(biomet_lines):
        ini.write_text(
            "[project]\nid = BM\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {tmp_path / 'store'}\n\n"
            f"[biomet]\n{biomet_lines}\n"
            "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n[units]\nenabled = true\n\n"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
            encoding="utf-8")

    def cli(*argv):
        monkeypatch.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    return {"tmp": tmp_path, "ini": ini, "configure": configure, "cli": cli,
            "store": tmp_path / "store"}


def _sources(*paths) -> str:
    """``data_dir`` as the INI writes several sources: one per line."""
    return "data_dir = " + "\n    ".join(str(p) for p in paths) + "\n"


def test_two_folders_and_a_subfolder_onboard_their_union(site):
    a, b = site["tmp"] / "a", site["tmp"] / "b"
    _meteo(a / "m_2025-01.csv", "202501010000")
    _meteo(a / "older" / "m_2025-02.csv", "202502010000")      # a subfolder is walked
    _meteo(b / "m_2025-03.csv", "202503010000")
    (b / "notes.txt").write_text("not biomet", encoding="utf-8")
    site["configure"](_sources(a, b))
    site["cli"]("onboard", "biomet")
    store = Store.open(site["store"])
    assert sorted(store.manifest.biomet_files) == ["m_2025-01.csv", "m_2025-02.csv",
                                                   "m_2025-03.csv"]
    assert len(store.read_biomet()) == 3 * 48


def test_a_one_line_data_dir_reads_its_folder_and_its_subfolders(site):
    a = site["tmp"] / "a"
    _meteo(a / "m_2025-01.csv", "202501010000")
    _meteo(a / "sub" / "m_2025-02.csv", "202502010000")
    site["configure"](f"data_dir = {a}\n")
    files = resolve_biomet_files(_cfg(site), str(site["ini"]))
    assert [p.name for p in files] == ["m_2025-01.csv", "m_2025-02.csv"]


def test_a_source_may_be_a_file_and_one_reached_twice_is_read_once(site, caplog):
    a = site["tmp"] / "a"
    _meteo(a / "m_2025-01.csv", "202501010000")
    _meteo(site["tmp"] / "extra" / "m_2025-02.csv", "202502010000")
    (site["tmp"] / "extra" / "readme.md").write_text("x", encoding="utf-8")
    caplog.set_level(logging.WARNING, logger="fluxit")
    site["configure"](_sources(a, a / "m_2025-01.csv", site["tmp"] / "extra" / "m_2025-02.csv",
                               site["tmp"] / "extra" / "readme.md")
                      + f"data_files = {a / 'm_2025-01.csv'}\n")
    files = resolve_biomet_files(_cfg(site), str(site["ini"]))
    assert [p.name for p in files] == ["m_2025-01.csv", "m_2025-02.csv"]
    assert any("readme.md" in r.getMessage() and "not read" in r.getMessage()
               for r in caplog.records)


def test_a_source_that_does_not_exist_is_an_error_naming_it(site):
    a = site["tmp"] / "a"
    _meteo(a / "m_2025-01.csv", "202501010000")
    site["configure"](_sources(a, site["tmp"] / "gone"))
    with pytest.raises(FileNotFoundError, match="gone"):
        site["cli"]("onboard", "biomet")


def test_a_name_in_two_sources_is_an_error_naming_both(site):
    a, b = site["tmp"] / "a", site["tmp"] / "b"
    _meteo(a / "meteo.csv", "202501010000")
    _meteo(b / "deep" / "meteo.csv", "202502010000")
    site["configure"](_sources(a, b))
    with pytest.raises(SourceCollisionError) as e:
        site["cli"]("onboard", "biomet")
    assert str(a / "meteo.csv") in str(e.value) and str(b / "deep" / "meteo.csv") in str(e.value)


def _cfg(site) -> dict:
    from fluxit.config import load_project_settings
    return load_project_settings(str(site["ini"]))

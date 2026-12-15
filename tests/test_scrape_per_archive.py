"""The GHG scrape takes each archive's name and calibration from the archive.

The scrape turns one ``.metadata`` per archive into a timeline. Beside the
time zone (test_scrape_timezone.py), two more of its inputs were read once and
applied to every state: the first archive's name gave the file-name template,
and the first calibration curve found was written for the whole record, with
an analyser swap left to a note.
"""
from __future__ import annotations

import pathlib
import zipfile

import pandas as pd

from fluxit.build_metadata_timeline import load_timeline_files, scrape_ghg_folder
from fluxit.calibration import curves_from_metadata
from fluxit.metadata import build_md_struct, md_effective_at
from fluxit.timeline import FileClock

_FIXTURE = (pathlib.Path(__file__).resolve().parent
            / "e2e" / "configs" / "frfon_test1_minimal" / "FR-Fon.metadata")


def _conf(serial: str, co2_a: str) -> str:
    return ("(Coef(Current(SerialNo " + serial + ")(Band (A 1.15))"
            f"(CO2 (A {co2_a})(B 2.29587e+04)(C 4.13223e+06)(D 8.35128e+07)"
            "(E -1.82959e+10)(XS 0.00055))"
            "(H2O (A 5.71765e+03)(B 4.58704e+06)(C -1.09117e+08))))")


def _archive(folder: pathlib.Path, name: str, conf: str | None = None) -> None:
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    with zipfile.ZipFile(folder / name, "w") as zf:
        zf.writestr(name.replace(".ghg", ".metadata"), text)
        if conf is not None:
            zf.writestr("system_config/co2app.conf", conf)


def _pair(tmp_path: pathlib.Path, result) -> dict:
    base = tmp_path / "base.ini"
    base.write_text(result.base_text, encoding="utf-8")
    changes = None
    if result.changes_rows:
        changes = tmp_path / "changes.csv"
        changes.write_text(result.changes_csv_text(), encoding="utf-8")
    return load_timeline_files(base, changes)


def _utc(stamp: str) -> int:
    return int(pd.Timestamp(stamp, tz="UTC").value // 10**9)


def test_a_change_in_the_archive_names_is_a_template_change(tmp_path):
    folder = tmp_path / "ghg"
    folder.mkdir()
    for name in ("2016-06-01T000000_AIU-0838.ghg", "2016-06-01T003000_AIU-0838.ghg",
                 "2016-06-01T010000_AIU-0838-B.ghg"):
        _archive(folder, name)
    result = scrape_ghg_folder(folder)

    assert "file_name_template = yyyy-mm-ddTHHMM??_AIU-0838.ghg" in result.base_text
    (row,) = result.changes_rows
    # The fixture's names mark the end of 30-minute files.
    assert row["timestamp_utc"] == "2016-06-01 00:30:00"
    assert row["project.file_name_template"] == "yyyy-mm-ddTHHMM??_AIU-0838-B.ghg"

    clock = FileClock.from_index(_pair(tmp_path, result))
    placed = clock.place("2016-06-01T010000_AIU-0838-B.ghg")
    assert placed[0] == _utc("2016-06-01 00:30")
    assert placed[1].template == "yyyy-mm-ddTHHMM??_AIU-0838-B.ghg"
    assert clock.place("2016-06-01T003000_AIU-0838.ghg")[0] \
        == _utc("2016-06-01 00:00")


def test_a_name_that_differs_only_in_literals_is_no_template_change(tmp_path):
    """US-Jo3 names a file restarted mid-slot with its seconds
    (2021-10-05T095534); the template writes the seconds as ?? (task 260:
    fixed text matches exactly), so one template reads every archive."""
    folder = tmp_path / "ghg"
    folder.mkdir()
    names = ("2016-06-01T000000_AIU-0838.ghg", "2016-06-01T003512_AIU-0838.ghg",
             "2016-06-01T010000_AIU-0838.ghg")
    for name in names:
        _archive(folder, name)
    result = scrape_ghg_folder(folder)
    assert result.changes_rows == []
    assert "file_name_template = yyyy-mm-ddTHHMM??_AIU-0838.ghg" in result.base_text
    from fluxit.timeline import extract_timestamp_from_filename
    for name in names:
        extract_timestamp_from_filename(
            name, {"file_name_template": "yyyy-mm-ddTHHMM??_AIU-0838.ghg"})


def test_another_instrument_id_is_another_template(tmp_path):
    """A swapped analyser names its archives with its own id: the template
    before does not read them, so the scrape starts a new one."""
    folder = tmp_path / "ghg"
    folder.mkdir()
    for name in ("2016-06-01T000000_AIU-0838.ghg", "2016-06-01T010000_AIU-0921.ghg"):
        _archive(folder, name)
    result = scrape_ghg_folder(folder)
    assert "file_name_template = yyyy-mm-ddTHHMM??_AIU-0838.ghg" in result.base_text
    assert any("yyyy-mm-ddTHHMM??_AIU-0921.ghg" in str(row) for row in result.changes_rows), \
        result.changes_rows


def _patched(**entries: str) -> str:
    import re
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    for key, value in entries.items():
        text, n = re.subn(rf"(?m)^{key}=.*$", f"{key}={value}", text, count=1)
        assert n == 1, key
    return text


def test_a_start_stamped_archive_is_dated_at_its_name(tmp_path):
    folder = tmp_path / "ghg"
    folder.mkdir()
    for name, height in (("2016-06-01T000000_AIU-0838.ghg", "30"),
                         ("2016-06-01T010000_AIU-0838.ghg", "31.5")):
        with zipfile.ZipFile(folder / name, "w") as zf:
            zf.writestr(name.replace(".ghg", ".metadata"),
                        _patched(tstamp_end="0", canopy_height=height))
    (row,) = scrape_ghg_folder(folder).changes_rows
    assert row["timestamp_utc"] == "2016-06-01 01:00:00"


def test_a_restarted_file_that_starts_a_new_zone_is_dated_to_the_minute(tmp_path):
    """US-Jo3 2021-10-05: the second archive, a file restarted at 13:51:31,
    is the first to declare Etc/GMT+7. The change was dated to the second
    while names are read to the minute, so that archive fell before its own
    state and was read with the previous zone."""
    folder = tmp_path / "ghg"
    folder.mkdir()
    names = ("2021-10-05T095534_smart3-00513.ghg", "2021-10-05T135131_smart3-00513.ghg")
    for name, zone in zip(names, ("Etc/GMT+6", "Etc/GMT+7")):
        with zipfile.ZipFile(folder / name, "w") as zf:
            zf.writestr(name.replace(".ghg", ".metadata"), _patched(tstamp_end="0"))
            zf.writestr(name.replace(".ghg", ".data"),
                        f"Timezone:\t{zone}\nDATAH\tSeconds\tNanoseconds\n")
    result = scrape_ghg_folder(folder)
    (row,) = result.changes_rows
    assert row == {"timestamp_utc": "2021-10-05 20:51:00", "Site.utc_offset": "-07:00"}

    clock = FileClock.from_index(_pair(tmp_path, result))
    assert clock.place(names[0])[0] == _utc("2021-10-05 15:55")
    # A zone moving west repeats local times: the archive's own first sample
    # (20:51:31 UTC) decides, as onboarding lets it.
    assert clock.place(names[1], near=_utc("2021-10-05 20:51:31"))[0] \
        == _utc("2021-10-05 20:51")


def test_utc_names_are_not_read_in_the_declared_zone(tmp_path):
    folder = tmp_path / "ghg"
    folder.mkdir()
    for name, height in (("2016-06-01T000000_AIU-0838.ghg", "30"),
                         ("2016-06-01T010000_AIU-0838.ghg", "31.5")):
        with zipfile.ZipFile(folder / name, "w") as zf:
            zf.writestr(name.replace(".ghg", ".metadata"),
                        _patched(tstamp_end="0", pc_time_settings="utc",
                                 canopy_height=height))
            zf.writestr(name.replace(".ghg", ".data"),
                        "Timezone:\tEtc/GMT+7\nDATAH\tSeconds\tNanoseconds\n")
    (row,) = scrape_ghg_folder(folder).changes_rows
    assert row["timestamp_utc"] == "2016-06-01 01:00:00"


def test_a_swapped_analyser_is_a_calibration_change(tmp_path):
    folder = tmp_path / "ghg"
    folder.mkdir()
    _archive(folder, "2016-06-01T000000_AIU-0838.ghg", _conf("72H-0638", "9.96994e+01"))
    _archive(folder, "2016-06-01T003000_AIU-0838.ghg", _conf("72H-0638", "9.96994e+01"))
    _archive(folder, "2016-06-01T010000_AIU-0838.ghg", _conf("72H-9999", "1.00000e+02"))
    result = scrape_ghg_folder(folder)

    assert "serial_number = 72H-0638" in result.base_text
    (row,) = result.changes_rows
    serial_keys = [k for k in row if k.startswith("calibration.")
                   and k.endswith(".serial_number")]
    assert serial_keys, row
    assert row[serial_keys[0]] == "72H-9999"
    handle = serial_keys[0].split(".")[1]

    md = _pair(tmp_path, result)
    # End-stamped names: the archive named 01:00 holds the slot from 00:30.
    early = curves_from_metadata(build_md_struct(md_effective_at(md, _utc("2016-06-01 00:00"))), handle)
    late = curves_from_metadata(build_md_struct(md_effective_at(md, _utc("2016-06-01 00:30"))), handle)
    assert early["CO2"].serial_number == "72H-0638"
    assert early["CO2"].coefficients[0] == 9.96994e+01
    assert late["CO2"].serial_number == "72H-9999"
    assert late["CO2"].coefficients[0] == 1.0e+02


def test_one_calibration_throughout_is_no_change(tmp_path):
    folder = tmp_path / "ghg"
    folder.mkdir()
    for name in ("2016-06-01T000000_AIU-0838.ghg", "2016-06-01T003000_AIU-0838.ghg"):
        _archive(folder, name, _conf("72H-0638", "9.96994e+01"))
    result = scrape_ghg_folder(folder)
    assert result.changes_rows == []
    assert "[calibration." in result.base_text

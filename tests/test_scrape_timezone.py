"""A GHG record whose declared time zone changes is a timeline change.

Archive names are local times in the zone each payload declares. The scrape
used to take the zone from the first archives and convert every name with it:
in US-Jo3's 2021 folder the first archive and the 336 from 23 October to
12 November declare Etc/GMT+6 and the other 2374 Etc/GMT+7, so 88 % of the
names were an hour off. Each archive is now dated with its own declaration,
and a change of declaration is a ``Site.utc_offset`` change in the timeline.
"""
from __future__ import annotations

import pathlib
import zipfile

from fluxit.build_metadata_timeline import scrape_ghg_folder

_FIXTURE = (pathlib.Path(__file__).resolve().parent
            / "e2e" / "configs" / "frfon_test1_minimal" / "FR-Fon.metadata")

_NAMES = ("2021-10-31T233000_smart3-00513.ghg",
          "2021-11-01T000000_smart3-00513.ghg",
          "2021-11-01T003000_smart3-00513.ghg")


def _archive(folder: pathlib.Path, name: str, zone: str | None) -> None:
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    with zipfile.ZipFile(folder / name, "w") as zf:
        zf.writestr(name.replace(".ghg", ".metadata"), text)
        if zone is not None:
            zf.writestr(name.replace(".ghg", ".data"),
                        "Model:\tLI-7500DS Open Path CO2/H2O Analyzer\n"
                        f"Timezone:\t{zone}\n"
                        "DATAH\tSeconds\tNanoseconds\n")


def _scrape(tmp_path, zones, **kwargs):
    folder = tmp_path / "ghg"
    folder.mkdir()
    for name, zone in zip(_NAMES, zones):
        _archive(folder, name, zone)
    result = scrape_ghg_folder(folder, **kwargs)
    return result, [f for f in result.validation.findings
                    if f.code == "timezone-changed"]


def test_one_declared_zone_is_no_finding(tmp_path):
    result, findings = _scrape(tmp_path, ["Etc/GMT+7"] * 3)
    assert findings == []
    assert result.changes_rows == []
    assert any("Etc/GMT+7" in note for note in result.notes)


def test_a_change_of_declared_zone_is_a_utc_offset_change(tmp_path):
    result, findings = _scrape(tmp_path, ["Etc/GMT+6", "Etc/GMT+7", "Etc/GMT+7"])
    assert "utc_offset = -06:00" in result.base_text
    (row,) = result.changes_rows
    assert row["Site.utc_offset"] == "-07:00"
    # Named 00:00 at UTC-7 (the first zone would have made it 06:00), and the
    # fixture's names mark the end of 30-minute files: the slot starts 06:30.
    assert row["timestamp_utc"] == "2021-11-01 06:30:00"

    (finding,) = findings
    assert finding.level == "info"
    assert finding.subject == "Site.utc_offset"
    assert "2 time zones (Etc/GMT+6, Etc/GMT+7)" in finding.message
    assert f"'{_NAMES[1]}' Etc/GMT+7" in finding.message


def test_a_given_zone_overrides_the_declarations_and_says_so(tmp_path):
    result, findings = _scrape(tmp_path, ["Etc/GMT+6", "Etc/GMT+7", "Etc/GMT+7"],
                               input_timezone="Etc/GMT+7")
    assert result.changes_rows == []
    (finding,) = findings
    assert finding.level == "warning"
    assert "Etc/GMT+7 (utc_offset -07:00)" in finding.message


def test_an_archive_without_a_declaration_is_not_a_change(tmp_path):
    result, findings = _scrape(tmp_path, ["Etc/GMT+7", None, "Etc/GMT+7"])
    assert findings == []
    assert result.changes_rows == []

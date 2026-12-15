"""Metadata timeline builder: GHG scrape, dedup, emission, --base mode."""
from __future__ import annotations

import pathlib
import re
import zipfile

import pandas as pd

from fluxit.build_metadata_timeline import main, scrape_ghg_folder
from fluxit.metadata import load_metadata_changes

_FIXTURE = (pathlib.Path(__file__).resolve().parent
            / "e2e" / "configs" / "frfon_test1_minimal" / "FR-Fon.metadata")


def _write_archive(folder: pathlib.Path, name: str, metadata_text: str):
    with zipfile.ZipFile(folder / name, "w") as zf:
        zf.writestr(name.replace(".ghg", ".metadata"), metadata_text)


def _make_folder(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str]:
    """Three archives: two identical states, then a canopy-height change.

    The fixture's EddyPro metadata declares ``tstamp_end=1`` and
    ``file_duration=30``: its names mark the END of each file, so the
    archive named 01:00 holds the slot starting 00:30, and that is when its
    state begins.

    Canopy height is used deliberately: it is a genuine site property that
    changes as vegetation grows. Site POSITION cannot be used here -- it is
    telemetry, excluded from state detection on purpose (see
    test_telemetry_keys.py), so varying it would produce no transition.
    """
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    assert re.search(r"(?m)^canopy_height=", text), "fixture format changed"
    patched = re.sub(r"(?m)^canopy_height=.*$", "canopy_height=31.5",
                     text, count=1)
    folder = tmp_path / "ghg"
    folder.mkdir()
    _write_archive(folder, "2016-06-01T000000_AIU-0838.ghg", text)
    _write_archive(folder, "2016-06-01T003000_AIU-0838.ghg", text)      # dup
    _write_archive(folder, "2016-06-01T010000_AIU-0838.ghg", patched)
    return folder, patched


def test_scrape_dedup_and_transition(tmp_path):
    folder, _ = _make_folder(tmp_path)
    r = scrape_ghg_folder(folder)

    assert r.n_archives == 3
    assert r.n_skipped == 0
    assert r.n_states == 2                      # dup archive collapsed
    assert len(r.changes_rows) == 1
    row = r.changes_rows[0]
    assert row["timestamp_utc"] == "2016-06-01 00:30:00"
    assert row["Site.canopy_height"] == "31.5"
    assert r.validation.n_states == 2
    # The base INI is FluxIT dialect, not EP dialect.
    assert "[Site]" in r.base_text and "[vid." in r.base_text


def test_changes_csv_round_trips_through_loader(tmp_path):
    folder, _ = _make_folder(tmp_path)
    r = scrape_ghg_folder(folder)
    csv_path = tmp_path / "changes.csv"
    csv_path.write_text(r.changes_csv_text(), encoding="utf-8")

    changes = load_metadata_changes(str(csv_path), tmp_path)
    assert len(changes) == 1
    ts, delta = changes[0]
    expected = int(pd.Timestamp("2016-06-01 00:30:00", tz="UTC").value // 10**9)
    assert ts == expected
    # pandas type-infers CSV cells (as for any user-authored changes CSV).
    assert float(delta["Site.canopy_height"]) == 31.5


def test_unparseable_name_is_skipped_with_note(tmp_path):
    folder, _ = _make_folder(tmp_path)
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    _write_archive(folder, "no_timestamp_here.ghg", text)
    r = scrape_ghg_folder(folder)
    assert r.n_skipped == 1
    assert any("no parseable timestamp" in n for n in r.notes)
    assert r.n_states == 2                      # unaffected otherwise


def test_input_timezone_shifts_transition(tmp_path):
    folder, _ = _make_folder(tmp_path)
    r = scrape_ghg_folder(folder, input_timezone="Etc/GMT-1")   # UTC+1
    assert r.changes_rows[0]["timestamp_utc"] == "2016-05-31 23:30:00"


def test_cli_writes_timeline(tmp_path, capsys):
    folder, _ = _make_folder(tmp_path)
    out = tmp_path / "out"
    rc = main(["--from-ghg", str(folder), "--out-dir", str(out),
               "--id", "FR-Fon"])
    assert rc == 0
    assert (out / "metadata_FR-Fon.ini").is_file()
    assert (out / "metadata_changes_FR-Fon.csv").is_file()
    printed = capsys.readouterr().out
    assert "2 metadata state(s)" in printed
    assert "Metadata validation:" in printed


def test_cli_base_mode_validates_existing_timeline(tmp_path, capsys):
    folder, _ = _make_folder(tmp_path)
    out = tmp_path / "out"
    assert main(["--from-ghg", str(folder), "--out-dir", str(out),
                 "--id", "FR-Fon"]) == 0
    capsys.readouterr()
    rc = main(["--base", str(out / "metadata_FR-Fon.ini"),
               "--changes", str(out / "metadata_changes_FR-Fon.csv")])
    printed = capsys.readouterr().out
    assert "Metadata validation:" in printed
    assert "2 metadata state(s)" in printed
    assert rc == 0        # scraped FR-Fon timeline validates clean

"""Two bench sets onboard their biomet with FluxIT alone.

``csi-week``: identify names its ``meta/biomet.csv`` a plain biomet CSV,
readable, and gives the layout the file tells (both stamp columns and their
format); the user's part is ``biomet.columns`` (Tair and RH, which the
set's readme says the flux processing used). With the set's EddyPro
``.metadata`` through ``ep2fluxit`` and the raw files as identify lists
them, the first hour's EC and the whole year's biomet go into one store.

``ghg-week`` split over two folders, one archive in a subfolder: identify
gives the biomet candidate both folders as ``biomet.data_dir``, and the
embedded biomet of every archive onboards, the same records as from the
flat folder.

The bench is read in place and never written. Skipped where it is absent.
"""
# The stamps are a logger's naive clock.
# ruff: noqa: DTZ001
from __future__ import annotations

import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.ep2fluxit.cli import RunOptions
from fluxit.ep2fluxit.cli import run as ep2fluxit
from fluxit.identify import identify
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store

_BENCH = testdata.bench()
_CSI = _BENCH / "csi-week"
_WEEK = _BENCH / "ghg-week" / "data"

needs_csi = pytest.mark.skipif(not (_CSI / "meta" / "biomet.csv").is_file(),
                               reason=f"the test bench is absent: {_CSI}")
needs_week = pytest.mark.skipif(not _WEEK.is_dir(),
                                reason=f"the test bench is absent: {_WEEK}")


def _ini_text(keys: dict) -> str:
    """Onboarding keys (``section.key``) as INI sections; a list is one
    entry per line, as ``io.raw_data_dir`` and ``biomet.data_dir`` take it."""
    sections: dict[str, list[str]] = {}
    for k, v in keys.items():
        section, key = k.split(".", 1)
        value = "\n    ".join(map(str, v)) if isinstance(v, list) else str(v)
        sections.setdefault(section, []).append(f"{key} = {value}")
    return "".join(f"[{s}]\n" + "\n".join(lines) + "\n\n" for s, lines in sections.items())


def _onboard(ini: Path, monkeypatch, *streams: str) -> Store:
    monkeypatch.setattr(sys, "argv", ["python", "onboard", *streams, "--project-settings", str(ini)])
    fluxit_run.main()
    return Store.open(ini.parent / "store")


def _naive(local: datetime) -> int:
    return int((local - datetime(1970, 1, 1)).total_seconds())


# ── csi-week: TOA5 raw, an EddyPro .metadata, and a plain biomet CSV ───

@pytest.fixture(scope="module")
def csi(tmp_path_factory):
    r = identify([_CSI])
    (raw,) = r.groups["raw"]
    (base,) = r.groups["base_metadata"]
    (bio,) = r.groups["biomet"]
    res = ep2fluxit(RunOptions(metadata=Path(base.files[0]),
                               out_dir=tmp_path_factory.mktemp("ep2fluxit")))
    (md,) = [p for p in res.written if p.suffix == ".ini"]
    return {"raw": raw, "base": base, "bio": bio, "md": md}


@needs_csi
def test_identify_names_csi_week_s_biomet_csv_readable_with_its_stamps(csi):
    bio = csi["bio"]
    assert bio.kind == "biomet-csv" and bio.readable
    assert bio.ini == {"biomet.format": "csv",
                       "biomet.data_files": str(_CSI / "meta" / "biomet.csv"),
                       "biomet.timestamp_start_column": "TIMESTAMP_START",
                       "biomet.timestamp_end_column": "TIMESTAMP_END",
                       "biomet.timestamp_format": "%Y%m%d%H%M"}
    assert any("biomet.columns" in n for n in bio.notes)
    assert csi["base"].kind == "eddypro-metadata" and csi["raw"].kind == "text-slot"


@needs_csi
def test_csi_week_onboards_with_its_biomet_with_fluxit_alone(csi, tmp_path, monkeypatch):
    keys = {"project.id": "US-MBP", "project.version": "0.0.1",
            "project.file_name_template": csi["raw"].ini["project.file_name_template"],
            "metadata.base_file": str(csi["md"]),
            # MBP.metadata converts with the sonic's diag rule left to the
            # user ([MANUAL] in its conversion report); not a biomet matter
            "metadata.validation": "warn",
            "io.raw_data_dir": csi["raw"].ini["io.raw_data_dir"],
            "io.output_dir": str(tmp_path / "out"), "io.store_dir": str(tmp_path / "store"),
            "onboarding.start_date": "2023-05-01 00:00",
            "onboarding.end_date": "2023-05-01 01:00",
            **csi["bio"].ini,
            # the user's part of the layout: the variables
            "biomet.columns": "TA = Air_TempC_Avg [degC], RH [percent]",
            "time.slot_minutes": 30, "runtime.num_workers": 1, "units.enabled": "true",
            "output.dynamic_filename_pattern": "fluxit__${id}__output.csv"}
    (tmp_path / "out").mkdir()
    ini = tmp_path / "project.ini"
    ini.write_text(_ini_text(keys), encoding="utf-8")
    store = _onboard(ini, monkeypatch)

    entries = sorted(store.manifest.file_index, key=lambda e: e.timestamp)
    assert [e.source_file for e in entries] == [
        "TOA5_1982.ts_data20230504_2023_05_01_0000.dat",
        "TOA5_1982.ts_data20230504_2023_05_01_0030.dat"]
    # the offset the EC slots were placed with (the site's local standard time)
    utc_offset = _naive(datetime(2023, 5, 1)) - entries[0].timestamp

    src = pd.read_csv(_CSI / "meta" / "biomet.csv", dtype=str)
    assert len(src) > 17000                          # the table holds the year
    starts = pd.to_datetime(src["TIMESTAMP_START"], format="%Y%m%d%H%M")
    ends = pd.to_datetime(src["TIMESTAMP_END"], format="%Y%m%d%H%M")
    # ... and the store the records overlapping the onboarding period, which
    # is local standard time as the table's stamps are (fluxit-051; it used
    # to store the whole year).
    inside = ((ends > datetime(2023, 5, 1, 0, 0)) & (starts < datetime(2023, 5, 1, 1, 0))).to_numpy()
    src, starts, ends = (src.loc[inside].reset_index(drop=True),
                         starts[inside].reset_index(drop=True), ends[inside].reset_index(drop=True))
    got = store.read_biomet().sort_values(BIOMET_TS_START).reset_index(drop=True)
    assert len(got) == len(src) == 2
    seconds = (starts.to_numpy("datetime64[s]").astype("int64"),
               ends.to_numpy("datetime64[s]").astype("int64"))
    order = np.argsort(seconds[0], kind="stable")
    np.testing.assert_array_equal(got[BIOMET_TS_START], seconds[0][order] - utc_offset)
    np.testing.assert_array_equal(got[BIOMET_TS_END], seconds[1][order] - utc_offset)

    def col(name):
        v = pd.to_numeric(src[name], errors="coerce").to_numpy(np.float64)[order]
        v[v == -9999.0] = np.nan
        return v
    np.testing.assert_allclose(got["TA"], col("Air_TempC_Avg") + 273.15, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(got["RH"], col("RH"))
    assert set(got.columns) - {BIOMET_TS_START, BIOMET_TS_END, "source_file"} == {"TA", "RH"}
    assert store.manifest.biomet_units == {"TA": "K", "RH": "percent"}


# ── csi-tob1: a Campbell summary table and a bundle's Biomet table ─────

@pytest.mark.skipif(not (_BENCH / "csi-tob1").is_dir(),
                    reason=f"the test bench is absent: {_BENCH / 'csi-tob1'}")
def test_identify_reports_csi_tob1_s_summary_table_and_bundle_as_biomet():
    logan = _BENCH / "csi-tob1" / "data" / "logan"
    r = identify([_BENCH / "csi-tob1"])
    bio = {c.kind: c for c in r.groups["biomet"]}
    assert set(bio) == {"campbell-table", "dl-bundle"}
    assert all(c.readable for c in bio.values())
    assert bio["campbell-table"].ini == {
        "biomet.format": "campbell",
        "biomet.data_files": str(logan / "TOB1_CSFlux_SN1195_07131434_07200000_2026_2026_194_1500.dat")}
    assert bio["dl-bundle"].ini == {"biomet.format": "campbell",
                                    "biomet.data_dir": [str(logan)],
                                    "biomet.glob_pattern": "*.tar"}
    assert not [c for c in r.conflicts if c.group == "biomet"]   # July and August


# ── ghg-week split over two folders ─────────────────────────────────────

@pytest.fixture(scope="module")
def split(tmp_path_factory):
    """Four of the week's archives: flat/ all four; A/ the first two; B/
    the third, and the fourth in B/sub/. Copies: the bench stays as it is."""
    root = tmp_path_factory.mktemp("ghg_week_split")
    archives = sorted(_WEEK.glob("*.ghg"))[:4]
    flat, a, b = root / "flat", root / "A", root / "B"
    for folder, names in ((flat, archives), (a, archives[:2]), (b, archives[2:3]),
                          (b / "sub", archives[3:])):
        folder.mkdir(parents=True, exist_ok=True)
        for p in names:
            shutil.copy2(p, folder / p.name)
    return {"root": root, "flat": flat, "A": a, "B": b, "archives": archives}


def _ghg_project(tmp: Path, name: str, sources: list[Path], biomet: dict) -> Path:
    result = scrape_ghg_folder(sources)
    md = tmp / f"md_{name}"
    md.mkdir(parents=True)
    (md / "metadata.ini").write_text(result.base_text, encoding="utf-8")
    keys = {"project.id": "KH", "project.version": "0",
            "metadata.base_file": str(md / "metadata.ini"),
            # the scraped week declares SA_DIAG without a rule (the user's to give)
            "metadata.validation": "warn"}
    if result.changes_rows:
        (md / "changes.csv").write_text(result.changes_csv_text(), encoding="utf-8")
        keys.update({"metadata.changes.path": str(md / "changes.csv"),
                     "metadata.changes.format": "wide"})
    root = tmp / name
    root.mkdir()
    (root / "out").mkdir()
    keys.update({"io.raw_data_dir": [str(s) for s in sources],
                 "io.output_dir": str(root / "out"), "io.store_dir": str(root / "store"),
                 **biomet, "time.slot_minutes": 30, "runtime.num_workers": 1,
                 "units.enabled": "true"})
    ini = root / "project.ini"
    ini.write_text(_ini_text(keys), encoding="utf-8")
    return ini


def _biomet_rows(archive: Path) -> int:
    with zipfile.ZipFile(archive) as zf:
        (member,) = [n for n in zf.namelist() if n.endswith("-biomet.data")]
        return sum(ln.startswith("DATA\t")
                   for ln in zf.read(member).decode("utf-8", "replace").splitlines())


@needs_week
def test_identify_reports_the_split_week_s_biomet_over_both_folders(split):
    r = identify([split["A"], split["B"]])
    (bio,) = r.groups["biomet"]
    assert bio.kind == "ghg" and bio.readable and len(bio.files) == 4
    assert bio.ini == {"biomet.format": "ghg",
                       "biomet.data_dir": [str(split["A"]), str(split["B"])]}


@needs_week
def test_ghg_week_split_over_two_folders_onboards_the_biomet_of_both(split, tmp_path, monkeypatch):
    (bio,) = identify([split["A"], split["B"]]).groups["biomet"]
    two = _onboard(_ghg_project(tmp_path, "split", [split["A"], split["B"]], bio.ini),
                   monkeypatch, "biomet")
    one = _onboard(_ghg_project(tmp_path, "flat", [split["flat"]],
                                {"biomet.format": "ghg", "biomet.data_dir": str(split["flat"])}),
                   monkeypatch, "biomet")
    got = two.read_biomet().sort_values(BIOMET_TS_START).reset_index(drop=True)
    want = one.read_biomet().sort_values(BIOMET_TS_START).reset_index(drop=True)
    assert sorted(two.manifest.biomet_files) == sorted(p.name for p in split["archives"])
    assert sorted(set(got["source_file"])) == sorted(p.name for p in split["archives"])
    assert len(got) == sum(_biomet_rows(p) for p in split["archives"]) > 0
    pd.testing.assert_frame_equal(got, want)
    assert two.manifest.biomet_units == one.manifest.biomet_units

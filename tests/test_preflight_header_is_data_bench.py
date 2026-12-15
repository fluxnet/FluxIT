"""Pre-flight says when a declared header line is a data row, on the bench.

``icos-ascii-noheader`` is ``icos-ascii`` with every file's header line
removed, and the same ``BE-Dor.metadata``, which declares one header line
(fluxit-051's caveat). Read as declared, every file loses its first record
and nothing said so. The pre-flight now reports it (``header_is_data``) with
the files, the line and the proposal ``header_rows = 0``, as an edit of the
profile; the description is not changed. ``icos-ascii``, whose files have
their header, and every other text set of the bench give no such finding.

Each set's first files are copied into a scratch folder and described the
way a UI describes them: ``ep2fluxit`` on the set's EddyPro
``.metadata`` for the CSV and TOA5 sets, the GHG scrape for the archives.
The DE-Geb sample CSV comes with no description and is scanned with the one
header line it has. The multi-day archives of ``samples\\arctic_tundra`` are
placed by their own stamps and get no content checks, so they are not here.
Skipped where the bench is absent.
"""
from __future__ import annotations

import pathlib
import shutil
from pathlib import Path

import pytest
import testdata

from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.config import build_syscfg_from_cfg, load_project_settings, normalize_cfg
from fluxit.ep2fluxit.cli import RunOptions
from fluxit.ep2fluxit.cli import run as ep2fluxit
from fluxit.identify import identify
from fluxit.metadata import (
    build_md_index,
    load_metadata_base_ini,
    load_metadata_changes,
    load_metadata_types,
)
from fluxit.preflight import (
    _cheap_scan,
    _check_header_is_data,
    _Collector,
    run_preflight,
)
from fluxit.run import _resolve_path_cfg

_BENCH = testdata.bench()
_NOHEADER = _BENCH / "icos-ascii-noheader"

pytestmark = pytest.mark.skipif(not (_NOHEADER / "data").is_dir(),
                                reason=f"the test bench is absent: {_NOHEADER / 'data'}")

KIND = "header_is_data"


def _copy(files: list[Path], data: Path) -> list[str]:
    data.mkdir(parents=True)
    for f in files:
        shutil.copy2(f, data / f.name)
    return [f.name for f in files]


def _preflight(root: Path, md: Path, data: Path, template: str | None):
    ini = root / "project.ini"
    project = "[project]\nid = BENCH\nversion = 0\n" + (
        f"file_name_template = {template}\n" if template else "")
    ini.write_text(
        project + "\n"
        f"[metadata]\nbase_file = {md}\nvalidation = warn\n\n"
        f"[io]\nraw_data_dir = {data}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\n\n"
        "[time]\nslot_minutes = 30\n\n[units]\nenabled = true\n",
        encoding="utf-8")
    cfg = normalize_cfg(load_project_settings(str(ini)), str(ini))
    cfg["__ini_path__"] = str(ini)
    base_dir = pathlib.Path(str(ini)).parent
    md_index = build_md_index(
        load_metadata_base_ini(str(_resolve_path_cfg(base_dir, cfg["metadata.base_file"]))),
        load_metadata_changes(None, base_dir, "wide"), load_metadata_types(None, base_dir))
    return run_preflight(cfg, md_index, build_syscfg_from_cfg(cfg, str(ini)))


def _described_text(root: Path, raw: list[Path], eddypro_md: Path):
    """The pre-flight of ``raw`` described from an EddyPro .metadata."""
    data = root / "data"
    names = _copy(raw, data)
    res = ep2fluxit(RunOptions(metadata=eddypro_md, out_dir=root / "ep2fluxit"))
    (md,) = [p for p in res.written if p.suffix == ".ini"]
    (group,) = identify([data]).groups["raw"]
    return _preflight(root, md, data, group.ini["project.file_name_template"]), names


def _scraped_ghg(root: Path, archive: Path):
    data = root / "data"
    names = _copy([archive], data)
    scraped = scrape_ghg_folder(data)
    assert not scraped.changes_rows, "one archive: one state"
    md = root / "metadata.ini"
    md.write_text(scraped.base_text, encoding="utf-8")
    return _preflight(root, md, data, None), names


# ── icos-ascii-noheader: the finding ───────────────────────────────────

def test_a_declared_header_line_that_is_data_is_a_finding(tmp_path):
    raw = sorted((_NOHEADER / "data").glob("BE-Dor_EC_*.csv"))[:2]
    report, names = _described_text(tmp_path, raw, _NOHEADER / "meta" / "BE-Dor.metadata")

    (f,) = [f for f in report.findings if f.kind == KIND]
    assert f.severity == "warn"
    assert f.files == names
    assert f.count == 2, "one record per file"
    assert f.message.startswith("line 1 of the file, declared a header (header_rows = 1), is a data row")
    assert "12 fields" in f.message and "loses its first record" in f.message
    first_line = raw[0].read_text(encoding="utf-8").splitlines()[0]
    assert f.sample == ",".join(first_line.split(",")[:6]) + ",..."
    assert f.proposal == "header_rows = 0"
    (action,) = f.actions
    assert action["target"] == "overrides" and action["value"] == "0"
    assert action["key"].startswith("profile.") and action["key"].endswith(".header_rows")
    # The finding is a question: the files are still read as declared.
    assert all(x.rows == 36000 - 1 for x in report.files)


# ── every other text set: none ─────────────────────────────────────────

@testdata.needs(_BENCH / "icos-ascii" / "data")
def test_icos_ascii_with_its_header_gives_no_finding(tmp_path):
    src = _BENCH / "icos-ascii"
    raw = sorted((src / "data").glob("BE-Dor_EC_*.csv"))[:2]
    report, _ = _described_text(tmp_path, raw, src / "meta" / "BE-Dor.metadata")
    assert report.n_files == 2
    assert KIND not in {f.kind for f in report.findings}, report.render()
    assert all(x.rows == 36000 for x in report.files)


def test_csi_week_toa5_gives_no_finding(tmp_path):
    src = _BENCH / "csi-week"
    raw = sorted((src / "data").glob("TOA5_*.dat"))[:2]
    if not raw:
        pytest.skip(f"the test bench is absent: {src / 'data'}")
    report, _ = _described_text(tmp_path, raw, src / "meta" / "MBP.metadata")
    assert report.n_files == 2 and all(x.rows for x in report.files)
    assert KIND not in {f.kind for f in report.findings}, report.render()


def _ghg_sets() -> list[Path]:
    sets = [_BENCH / "ghg-week" / "data", _BENCH / "samples",
            *sorted(p / "data" for p in (_BENCH / "synthetic").glob("ghg-*"))]
    return [s for s in sets if s.is_dir() and any(s.glob("*.ghg"))]


@pytest.mark.parametrize("folder", _ghg_sets(), ids=lambda p: p.relative_to(_BENCH).as_posix())
def test_the_ghg_sets_give_no_finding(tmp_path, folder):
    archive = min(folder.glob("*.ghg"))
    report, names = _scraped_ghg(tmp_path, archive)
    assert [x.name for x in report.files] == names
    assert all(x.rows for x in report.files), "the text scan read the archive's data"
    assert KIND not in {f.kind for f in report.findings}, report.render()


def test_the_de_geb_sample_csv_gives_no_finding():
    csv_file = _BENCH / "samples" / "DE-Geb_EC_202308240800_L01_F01.csv"
    if not csv_file.is_file():
        pytest.skip(f"the test bench is absent: {csv_file}")
    header, rows, first, _ = _cheap_scan(csv_file, ",", 1, "utf-8")
    assert rows == 36000
    c = _Collector()
    _check_header_is_data(c, csv_file.name, header, first, ",", profile="v1")
    assert not c.findings()

"""A report bundle for a station and a period (fluxit-274, DESIGN.md D45).

On the bench's ghg-week (one day onboarded, reduced and processed into a
temporary folder) and csi-tob1 (San Joaquin's TOB1, its first hour onboarded
and reduced, never processed): the bundle carries the run's configuration
and output rows for the period, the store cut to the period in the store's
format, and the list of the period's raw files; the bundle's store opens as
a station's store and reads the same per-slot products and the same view as
the source; raw files are copied for named slots only; a dry run writes
nothing and says the sizes the bundle has. The bench is read in place and
never written. Skipped where it is absent.
"""
from __future__ import annotations

import configparser
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import testdata
from test_csi_tob1_onboards import _onboard

from fluxit import report_bundle
from fluxit import run as fluxit_run
from fluxit.io import fast_file_hash
from fluxit.store import Store
from fluxit.visualization import (
    ViewRequest,
    available_periods,
    read_products,
    read_view,
)

_BENCH = testdata.bench()
_GHG = _BENCH / "ghg-week"
_CSI = _BENCH / "csi-tob1" / "data"
_AUX = ("U@B", "V@B", "W@B", "T_SONIC@B")
_DAY = ("2025-04-05 00:00", "2025-04-06 00:00")

pytestmark = pytest.mark.skipif(
    not ((_GHG / "data").is_dir() and _CSI.is_dir()),
    reason=f"the test bench is absent: {_BENCH} lacks ghg-week or csi-tob1")


def _run(*argv: str) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["python", *argv])
        fluxit_run.main()


@pytest.fixture(scope="module")
def ghg(tmp_path_factory) -> Path:
    """ghg-week's first day, onboarded, reduced and processed: the
    project INI (its store and output folder beside it)."""
    from fluxit.identify import identify
    root = tmp_path_factory.mktemp("ghg274")
    subprocess.run([sys.executable, "-m", "fluxit.build_metadata_timeline", "--from-ghg",
                    str(_GHG / "data"), "--out-dir", str(root / "md"), "--id", "KH"],
                   capture_output=True, text=True, check=True)
    lines = []
    for ln in (root / "md" / "metadata_KH.ini").read_text(encoding="utf-8").splitlines(True):
        if ln.startswith("columns = "):
            head, body = ln.split("=", 1)
            ln = head + "= " + ", ".join("IGNORE" if c.strip() in _AUX else c.strip()
                                         for c in body.split(",")) + "\n"
        lines.append(ln)
    md = root / "md" / "metadata.ini"
    md.write_text("".join(lines), encoding="utf-8")
    r = identify([_GHG])
    (raw,) = r.groups["raw"]
    (bio,) = r.groups["biomet"]
    keys = {"project.id": "GHG274", "metadata.base_file": str(md),
            "io.raw_data_dir": raw.ini["io.raw_data_dir"],
            "onboarding.start_date": _DAY[0], "onboarding.end_date": _DAY[1], **bio.ini,
            "metadata.validation": "warn", "io.output_dir": str(root / "out"),
            "io.store_dir": str(root / "store"), "runtime.num_workers": "2"}
    sections: dict[str, list[str]] = {}
    for k, v in keys.items():
        section, key = k.split(".", 1)
        value = "\n    ".join(map(str, v)) if isinstance(v, list) else str(v)
        sections.setdefault(section, []).append(f"{key} = {value}")
    ini = root / "project.ini"
    ini.write_text("".join(f"[{s}]\n" + "\n".join(ls) + "\n\n" for s, ls in sections.items()),
                   encoding="utf-8")
    for step in ("onboard", "reduce", "process"):
        _run(step, "--project-settings", str(ini))
    return ini


@pytest.fixture(scope="module")
def ghg_day(ghg, tmp_path_factory) -> tuple[Path, dict]:
    """The default bundle of ghg-week's first day."""
    out = tmp_path_factory.mktemp("bundles") / "day"
    manifest = report_bundle.build(ghg, *_DAY, out=out)
    return out, manifest


@pytest.fixture(scope="module")
def sj(tmp_path_factory) -> Path:
    """San Joaquin's TOB1, its first hour onboarded and reduced: the
    project INI."""
    from fluxit.identify import identify
    cand = next(c for c in identify([_CSI]).groups["raw"]
                if c.kind == "tob1" and Path(c.files[0]).parent.name == "san-joaquin")
    root = tmp_path_factory.mktemp("sj274") / "sj"
    with pytest.MonkeyPatch.context() as mp:
        _onboard(root, cand, mp)
    _run("reduce", "--project-settings", str(root / "project.ini"))
    return root / "project.ini"


def _window(ini: Path) -> tuple[str, str]:
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini)
    return cp["onboarding"]["start_date"], cp["onboarding"]["end_date"]


def _same_products(source: Path, bundle: Path, periods) -> None:
    root = Store(source).reduction_dir_for(1800)
    for kind in ("summary", "spectra", "correlations"):
        path = root / "summary.parquet" if kind == "summary" else \
            min((root / kind).glob("*.parquet"))
        cols = tuple(c for c in pq.read_schema(path).names
                     if c not in ("timestamp", "file_id", "filename"))
        a = read_products(source, kind, cols, periods).reset_index(drop=True)
        b = read_products(bundle, kind, cols, periods).reset_index(drop=True)
        assert len(a) == len(periods), kind
        assert a.equals(b), kind


# ── ghg-week ────────────────────────────────────────────────────────────

def test_a_bundle_holds_the_runs_configuration_output_and_the_cut_store(ghg, ghg_day):
    out, m = ghg_day
    assert m["period"]["slots"] == 48 and m["period"]["utc_offset"] == "+01:00"
    assert m["fluxit"]["version"] and m["command"] == []
    assert {"project.ini", "metadata.ini"} <= set(m["parts"]["config"]["files"])
    assert (out / "config" / "project.ini").read_bytes() == ghg.read_bytes()
    run = m["parts"]["run"]
    assert run["output_rows"] == 48
    lines = (out / "run" / run["output"]).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 49
    assert (out / "run" / "fluxit__GHG274__output.units.json").is_file()
    assert list((out / "run" / "objects").glob("*/objects.json"))
    assert not (out / "raw").exists()
    assert not (out / "store" / "ec" / "data").exists()
    assert json.loads((out / "bundle.json").read_text(encoding="utf-8")) == m
    assert m["bytes"] == sum(p["bytes"] for p in m["parts"].values())
    assert m["bytes"] < 15_000_000


def test_the_raw_files_of_the_period_are_listed_with_size_and_hash(ghg, ghg_day):
    _, m = ghg_day
    store = Store.open(ghg.parent / "store")
    raw = m["raw_files"]
    assert len(raw) == 48 and not any(r["copied"] for r in raw)
    for r in raw:
        assert r["sha1"] == store.manifest.onboarded_files[r["name"]]
        assert r["bytes"] == Path(r["path"]).stat().st_size
        assert len(r["slots"]) == 1
    assert raw[0]["slots"] == ["2025-04-05 00:00"]


def test_the_bundles_store_opens_as_the_station_and_reads_the_same(ghg, ghg_day):
    out, _ = ghg_day
    bundle, source = out / "store", ghg.parent / "store"
    periods = available_periods(bundle)
    assert len(periods) == 48 and periods == available_periods(source)
    _same_products(source, bundle, periods)
    req = ViewRequest(columns=("W@A", "T_SONIC@A"), periods=periods,
                      spectral_mode="cospectrum")
    a, b = read_view(source, req), read_view(bundle, req)
    assert a.spectrum is not None
    np.testing.assert_array_equal(a.spectrum.x, b.spectrum.x)
    np.testing.assert_array_equal(a.spectrum.median, b.spectrum.median)
    assert len(a.spectrum.traces) == len(b.spectrum.traces) == 48
    for sa, sb in zip(a.series, b.series, strict=True):
        assert sa.column == sb.column
        np.testing.assert_array_equal(sa.y, sb.y)


def test_a_shorter_period_keeps_only_its_slots(ghg, tmp_path):
    m = report_bundle.build(ghg, "2025-04-05 06:00", "2025-04-05 09:00",
                            out=tmp_path / "b")
    assert m["period"]["slots"] == 6 and m["parts"]["run"]["output_rows"] == 6
    assert m["parts"]["store"]["slots_reduced"] == 6
    store = Store.open(tmp_path / "b" / "store")
    assert len(store.manifest.file_index) == 6
    (record,) = store.manifest.reductions.values()
    assert len(record.reduced) == 6
    assert len(list((tmp_path / "b" / "store" / "ec" / "cache").glob("*/[0-9]*.json"))) == 6


def test_raw_files_are_copied_for_two_named_slots(ghg, tmp_path):
    m = report_bundle.build(ghg, *_DAY, out=tmp_path / "b",
                            raw_slots=["2025-04-05 12:00", "2025-04-05 12:30"])
    copied = [r for r in m["raw_files"] if r["copied"]]
    assert [r["name"] for r in copied] == ["2025-04-05T120000_AIU-1464.ghg",
                                           "2025-04-05T123000_AIU-1464.ghg"]
    for r in copied:
        assert fast_file_hash(tmp_path / "b" / "raw" / r["name"]) == r["sha1"]
    assert m["parts"]["raw"] == {"files": 2, "bytes": sum(r["bytes"] for r in copied)}
    assert m["raw_slots"] == ["2025-04-05 12:00", "2025-04-05 12:30"]


def test_a_dry_run_writes_nothing_and_says_the_sizes(ghg, ghg_day, tmp_path):
    _, m = ghg_day
    dry =report_bundle.build(ghg, *_DAY, out=None, dry_run=True)
    for part in ("config", "run", "store"):
        assert dry["parts"][part]["bytes"] == m["parts"][part]["bytes"], part
    every = report_bundle.build(ghg, *_DAY, out=tmp_path / "never", dry_run=True,
                                all_raw=True)
    assert not (tmp_path / "never").exists()
    assert every["parts"]["raw"]["files"] == 48
    assert every["parts"]["raw"]["bytes"] == sum(r["bytes"] for r in every["raw_files"])
    assert {r["kind"] for r in every["raw_files"]} == {"ec+biomet"}


def test_a_bundle_is_never_written_beside_the_station(ghg, tmp_path):
    with pytest.raises(report_bundle.BundleRefusal, match="inside the store"):
        report_bundle.build(ghg, *_DAY, out=ghg.parent / "store" / "bundle")
    with pytest.raises(report_bundle.BundleRefusal, match="output folder"):
        report_bundle.build(ghg, *_DAY, out=ghg.parent / "out" / "bundle")
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x.txt").write_text("x", encoding="utf-8")
    with pytest.raises(report_bundle.BundleRefusal, match="not an empty folder"):
        report_bundle.build(ghg, *_DAY, out=tmp_path / "full")


def test_named_slots_must_be_slots_of_the_period(ghg, tmp_path, capsys):
    with pytest.raises(report_bundle.BundleRefusal, match="outside the period"):
        report_bundle.build(ghg, *_DAY, out=tmp_path / "a", raw_slots=["2025-04-06 12:00"])
    with pytest.raises(report_bundle.BundleRefusal, match="not the start"):
        report_bundle.build(ghg, *_DAY, out=tmp_path / "b", raw_slots=["2025-04-05 12:10"])
    code = report_bundle.main(["--project-settings", str(ghg), "--start", _DAY[1],
                               "--end", _DAY[0], "--dry-run"])
    assert code == 1 and "is empty" in capsys.readouterr().err


def test_the_command_line_prints_the_manifest(ghg, capsys):
    code = report_bundle.main(["--project-settings", str(ghg), "--start", "202504050000",
                               "--end", "202504050100", "--dry-run"])
    assert code == 0
    m = json.loads(capsys.readouterr().out)
    assert m["dry_run"] and m["period"]["slots"] == 2
    assert m["command"][2:4] == ["fluxit.report_bundle", "--project-settings"]
    assert m["command"][-5:] == ["--start", "202504050000", "--end", "202504050100",
                                 "--dry-run"]


# ── csi-tob1 ────────────────────────────────────────────────────────────

def test_a_tob1_station_without_a_run_bundles_its_store(sj, tmp_path):
    start, end = _window(sj)
    m = report_bundle.build(sj, start, end, out=tmp_path / "b")
    assert m["station"]["output"] is None and m["parts"]["run"]["output_rows"] == 0
    assert any("No run output" in n for n in m["notes"])
    (raw,) = m["raw_files"]
    assert raw["name"] == "TOB1_San_Joaquin.Time_Series_2026_04_27_0000.dat"
    assert len(raw["slots"]) == 2 and not raw["copied"]
    periods = available_periods(tmp_path / "b" / "store")
    assert len(periods) == 2
    _same_products(sj.parent / "store", tmp_path / "b" / "store", periods)


def test_two_slots_of_one_tob1_file_copy_it_once(sj, tmp_path):
    start, end = _window(sj)
    second = report_bundle.parse_local(start) + timedelta(minutes=30)
    slots = [start, f"{second:%Y-%m-%d %H:%M}"]
    m = report_bundle.build(sj, start, end, out=tmp_path / "b", raw_slots=slots)
    (raw,) = m["raw_files"]
    assert raw["copied"] and m["parts"]["raw"]["files"] == 1
    assert fast_file_hash(tmp_path / "b" / "raw" / raw["name"]) == raw["sha1"]

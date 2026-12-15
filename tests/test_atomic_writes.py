"""A store file is written beside itself and replaced, never truncated in place.

A reader that opens a store file while fluxit rewrites it sees the old file
or the new one, never a partial one (``fluxit.atomic``). Each writer is shown
to do so deterministically: ``atomic.replace`` is wrapped so that at the
moment of the replace -- the new content whole in the ``.tmp``, the target
not yet touched -- the target's bytes and the tmp's are recorded. The target
must then still hold the old bytes exactly (it was never opened for writing),
and afterwards hold the tmp's, with no ``.tmp`` left behind.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from test_rh_day_rule import _no_store_md as _no_store_md  # noqa: PLC0414
from test_rh_day_rule import _rh_a, _Store, _summary

from fluxit import assess_api, atomic, reuse
from fluxit import run as fluxit_run
from fluxit.aggregates import Aggregates
from fluxit.config import normalize_cfg
from fluxit.recipe import build_reduction_cfg
from fluxit.reduce import _apply_rh_day_check
from fluxit.steps.flux.changes import ChangesConfig
from fluxit.steps.flux.changes_io import read_changes, write_changes
from fluxit.steps.flux.planar_fit_assessment import PlanarFitResult
from fluxit.steps.flux.planar_fit_io import (
    build_planar_fit_config,
    read_planar_fit,
    write_planar_fit,
)
from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
)
from fluxit.steps.flux.spectral_assessment_io import (
    read_assessment,
    read_ensemble_spectra,
    write_assessment,
    write_diagnostics,
    write_ensemble_spectra,
    write_summary_frame,
)
from fluxit.steps.flux.timelag_assessment import (
    TIMELAG_ASSESSMENT_VERSION,
    TimelagAssessmentResult,
)
from fluxit.steps.flux.timelag_io import (
    build_timelag_config,
    read_timelag,
    write_timelag,
)
from fluxit.store import (
    MADE_BY_USER,
    Manifest,
    Store,
    read_assessment_record,
    record_assessment,
)

# -- the wrapper and the check ------------------------------------------------

@dataclass
class _Replace:
    target: Path
    before: bytes | None   # the target's bytes at the moment of the replace
    staged: bytes          # the tmp's bytes then: the new content, whole


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


@pytest.fixture
def replaces(monkeypatch) -> list[_Replace]:
    """Every ``atomic.replace`` call, recorded just before the real one runs."""
    seen: list[_Replace] = []
    real = atomic.replace

    def spy(tmp, path):
        tmp, path = Path(tmp), Path(path)
        seen.append(_Replace(path, path.read_bytes() if path.exists() else None,
                             tmp.read_bytes()))
        real(tmp, path)

    monkeypatch.setattr(atomic, "replace", spy)
    return seen


def _replaced_whole(seen: list[_Replace], path, old: bytes | None) -> None:
    """``path`` went through one replace, held ``old`` exactly until then,
    holds what the tmp held now, and its folder has no ``.tmp`` left."""
    path = Path(path)
    calls = [r for r in seen if _key(r.target) == _key(path)]
    assert len(calls) == 1, f"{path} was replaced {len(calls)} times, not once"
    (call,) = calls
    assert call.before == old, f"{path} was touched before its replace"
    assert call.staged != old, "the new version is not different from the old"
    assert path.read_bytes() == call.staged
    assert not list(path.parent.glob("*.tmp"))


def _rewritten(seen, path, write_old, write_new) -> None:
    """Write the old version, then the new one, and check the second write."""
    write_old()
    old = Path(path).read_bytes()
    seen.clear()
    write_new()
    _replaced_whole(seen, path, old)


# -- the store's own JSON -------------------------------------------------------

def test_record_assessment(tmp_path, replaces):
    folder = tmp_path / "mine"
    path = folder / "assessment.json"

    def rec(value):
        return lambda: record_assessment(folder, "Mine", 1800, "spectral",
                                         settings={"a.b": value}, reduction=None,
                                         made_by=MADE_BY_USER)

    _rewritten(replaces, path, rec(1), rec(2))
    assert read_assessment_record(folder)["kinds"]["spectral"]["settings"] == {"a.b": "2"}


def test_manifest_save(tmp_path, replaces):
    path = tmp_path / "manifest.json"
    _rewritten(replaces, path,
               lambda: Manifest(created="t", source_raw_dir="old").save(path),
               lambda: Manifest(created="t", source_raw_dir="new").save(path))
    assert Manifest.load(path).source_raw_dir == "new"


def test_store_save_manifest(tmp_path, replaces):
    store = Store.create(tmp_path / "s.fluxit", tmp_path / "raw")
    old = store.manifest_path.read_bytes()
    replaces.clear()
    store.manifest.source_raw_dir = "elsewhere"
    store.save_manifest()
    _replaced_whole(replaces, store.manifest_path, old)
    assert Store.open(tmp_path / "s.fluxit").manifest.source_raw_dir == "elsewhere"


# -- the assessments ----------------------------------------------------------

def _spectral(fc: float) -> SpectralAssessmentResult:
    return SpectralAssessmentResult(
        tf_params={("co2", 1): TFParams(fc=fc, Fn=1.0, tf_model="iir")},
        h2o_fc_model=None, ibrom_stable=None, ibrom_unstable=None,
        config=SpectralAssessmentConfig())


def test_write_assessment(tmp_path, replaces):
    path = tmp_path / "spectral_assessment.json"
    _rewritten(replaces, path, lambda: write_assessment(_spectral(0.9), path),
               lambda: write_assessment(_spectral(1.4), path))
    assert read_assessment(path).tf_params[("co2", 1)].fc == pytest.approx(1.4)


def test_write_ensemble_spectra(tmp_path, replaces):
    def rows(fc):
        return [{"gas": "co2", "class": 1, "n_slots": 3, "fc": fc, "Fn": 1.0}]

    path = tmp_path / "ensemble_spectra.parquet"
    _rewritten(replaces, path, lambda: write_ensemble_spectra(rows(0.9), tmp_path),
               lambda: write_ensemble_spectra(rows(1.4), tmp_path))
    assert read_ensemble_spectra(tmp_path)["fc"].tolist() == [1.4]


def _timelag(n_slots: int) -> TimelagAssessmentResult:
    return TimelagAssessmentResult(TIMELAG_ASSESSMENT_VERSION, build_timelag_config({}),
                                   n_slots, {})


def test_write_timelag(tmp_path, replaces):
    path = tmp_path / "timelag_assessment.json"
    _rewritten(replaces, path, lambda: write_timelag(_timelag(0), path),
               lambda: write_timelag(_timelag(7), path, reduction={"recipe": 1}))
    assert read_timelag(path).n_slots == 7


def test_write_planar_fit(tmp_path, replaces):
    def planes(sonic):
        return PlanarFitResult(config=build_planar_fit_config({}), sonic=sonic,
                               periods=[], selection={})

    path = tmp_path / "planar_fit_assessment.json"
    _rewritten(replaces, path, lambda: write_planar_fit(planes("A"), path),
               lambda: write_planar_fit(planes("B"), path))
    assert read_planar_fit(path).sonic == "B"


def test_write_changes(tmp_path, replaces):
    path = tmp_path / "changes_assessment.json"

    def changes(sonic):
        return lambda: write_changes({"tilt": {"spans": []}}, ChangesConfig(), path,
                                     sonic=sonic, confirmed={"tilt": []})

    _rewritten(replaces, path, changes("A"), changes("B"))
    assert read_changes(path)["sonic"] == "B"


# -- the reduction ------------------------------------------------------------

def test_write_summary_frame(tmp_path, replaces):
    path = tmp_path / "summary.parquet"
    _rewritten(replaces, path,
               lambda: write_summary_frame(pd.DataFrame({"timestamp": [1], "x": [1.0]}),
                                           tmp_path),
               lambda: write_summary_frame(pd.DataFrame({"timestamp": [1], "x": [2.0]}),
                                           tmp_path))
    assert pq.read_table(str(path)).to_pandas()["x"].tolist() == [2.0]


@pytest.mark.parametrize("merge", [False, True])
def test_write_diagnostics_month_files(tmp_path, replaces, merge):
    """The summary and both month files (spectra/, correlations/) are each
    replaced whole, with or without the merge that reads the month first."""
    t = pd.Timestamp("2024-01-10 12:00")

    def write(v):
        return lambda: write_diagnostics(
            [{"timestamp": t, "x": v}],
            [{"timestamp": t, "file_id": "f", "S_co2": [v, v], "ACF_co2": [v, 0.0]}],
            tmp_path, merge=merge)

    paths = [tmp_path / "summary.parquet", tmp_path / "spectra" / "2024-01.parquet",
             tmp_path / "correlations" / "2024-01.parquet"]
    write(1.0)()
    old = [p.read_bytes() for p in paths]
    replaces.clear()
    write(2.0)()
    for p, before in zip(paths, old):
        _replaced_whole(replaces, p, before)
    assert pq.read_table(str(paths[0])).to_pandas()["x"].tolist() == [2.0]
    assert pq.read_table(str(paths[1])).to_pandas()["S_co2"].iloc[0].tolist() == [2.0, 2.0]
    assert pq.read_table(str(paths[2])).to_pandas()["ACF_co2"].iloc[0].tolist() == [2.0, 0.0]


def test_the_rh_day_check_rewrites_the_summary(tmp_path, replaces, _no_store_md):
    s = _summary(days=2)
    s["rh_ec"] = np.clip(_rh_a(s), 0, 100)
    bm = np.where(np.arange(len(s)) < 48, 60.0, s["rh_ec"] + 2.0)
    s["bm_RH"] = bm
    s["rh"] = bm
    path = tmp_path / "summary.parquet"
    s.to_parquet(path, index=False)
    old = path.read_bytes()
    project = normalize_cfg({}, "x.ini")
    _apply_rh_day_check(_Store(tmp_path), build_reduction_cfg(project), project)
    _replaced_whole(replaces, path, old)
    out = pd.read_parquet(path)
    np.testing.assert_allclose(out["rh"][:48], s["rh_ec"][:48])


# -- the store's data -----------------------------------------------------------

@pytest.fixture
def store(tmp_path) -> Store:
    return Store.create(tmp_path / "s.fluxit", tmp_path / "raw")


def test_write_daily_parquet(store, replaces):
    path = store.daily_parquet_path("2024-01-10")
    _rewritten(replaces, path,
               lambda: store.write_daily_parquet("2024-01-10", [pd.DataFrame({"a": [1.0, 2.0]})]),
               lambda: store.write_daily_parquet("2024-01-10", [pd.DataFrame({"a": [3.0, 4.0]})]))
    assert pq.read_table(str(path)).to_pandas()["a"].tolist() == [3.0, 4.0]


def test_write_daily_parquet_of_no_frames_leaves_the_day(store, replaces):
    path = store.daily_parquet_path("2024-01-10")
    store.write_daily_parquet("2024-01-10", [pd.DataFrame({"a": [1.0]})])
    old = path.read_bytes()
    replaces.clear()
    store.write_daily_parquet("2024-01-10", [])
    assert replaces == [] and path.read_bytes() == old
    assert not list(path.parent.glob("*.tmp"))


def test_write_biomet_month(store, replaces):
    path = store.biomet_month_path("2024-01")
    _rewritten(replaces, path,
               lambda: store.write_biomet_month("2024-01", pd.DataFrame({"TA": [1.0]})),
               lambda: store.write_biomet_month("2024-01", pd.DataFrame({"TA": [2.0]})))
    assert store.read_biomet_month("2024-01")["TA"].tolist() == [2.0]


def test_write_metadata_timeline(store, replaces):
    def timeline(h):
        return pd.DataFrame({"timestamp": [0, 1800], "height": [h, h],
                             "mixed": ["a", 1.5]})

    _rewritten(replaces, store.metadata_timeline_path,
               lambda: store.write_metadata_timeline(timeline(2.0)),
               lambda: store.write_metadata_timeline(timeline(3.0)))
    back = store.read_metadata_timeline()
    assert back["height"].tolist() == [3.0, 3.0] and back["mixed"].tolist() == ["a", 1.5]


# -- provenance copies ------------------------------------------------------------

def test_store_create_copies_provenance_through_a_tmp(tmp_path, replaces):
    ini = tmp_path / "site.ini"
    root = tmp_path / "s.fluxit"
    copy = Store(root).provenance_dir / "site.ini"

    def create(text):
        def go():
            ini.write_text(text, encoding="utf-8")
            Store.create(root, tmp_path / "raw", metadata_ini_path=ini)
        return go

    _rewritten(replaces, copy, create("[Site]\nh = 1\n"), create("[Site]\nh = 2\n"))
    assert copy.read_text(encoding="utf-8") == "[Site]\nh = 2\n"


@pytest.mark.parametrize("which", ["metadata_ini_path", "changes_path"])
def test_refresh_provenance(store, tmp_path, replaces, which):
    src = tmp_path / ("site.ini" if which == "metadata_ini_path" else "changes.csv")
    copy = store.provenance_dir / src.name

    def refresh(text):
        def go():
            src.write_text(text, encoding="utf-8")
            store.refresh_provenance(**{which: src})
        return go

    _rewritten(replaces, copy, refresh("old\n"), refresh("new\n"))
    assert copy.read_text(encoding="utf-8") == "new\n"


# -- the reuse cache ----------------------------------------------------------------

def test_write_reuse_cache(tmp_path, replaces):
    cfg = {"_reuse_write_dir": str(tmp_path / "cache"), "_reuse_identity": "x" * 64}
    path = tmp_path / "cache" / "1735689600.json"
    _rewritten(replaces, path,
               lambda: fluxit_run._write_reuse_cache(cfg, 1735689600, Aggregates(),
                                                     fingerprint="old"),
               lambda: fluxit_run._write_reuse_cache(cfg, 1735689600, Aggregates(),
                                                     fingerprint="new"))
    entries = fluxit_run._load_reuse_cache_files(tmp_path / "cache")
    assert entries[1735689600]["fingerprint"] == "new"


def test_write_identity_file(tmp_path, replaces):
    """Written once and never again (an existing file is kept), so there is no
    old version to keep: the file appears whole through its replace."""
    identity = reuse.CacheIdentity(hex="a" * 64, parts={"raw_pipeline": "1"})
    reuse.write_identity_file(tmp_path, identity)
    _replaced_whole(replaces, tmp_path / reuse.IDENTITY_FILE, None)
    assert reuse.read_identity_file(tmp_path)["identity"] == "a" * 64
    replaces.clear()
    reuse.write_identity_file(tmp_path, reuse.CacheIdentity(hex="b" * 64, parts={}))
    assert replaces == [] and reuse.read_identity_file(tmp_path)["identity"] == "a" * 64


# -- a UI's actions on a saved assessment -------------------------------------------

def _saved(store: Store, name: str):
    """A user's assessment holding a spectral and a time-lag kind."""
    folder = store.named_assessment_dir(1800, name)
    for kind in (assess_api.SPECTRAL, assess_api.TIMELAG):
        record_assessment(folder, name, 1800, kind, settings={}, reduction=None,
                          made_by=MADE_BY_USER)
        store.assessment_file(1800, name, kind).write_text("{}", encoding="utf-8")
    return folder


@pytest.mark.parametrize("new_name", ["Mine_one", "Another"])
def test_rename(store, replaces, new_name):
    """Under a name with the same key (the folder stays) and another (the
    folder moves first, its record with it)."""
    old = (_saved(store, "Mine one") / "assessment.json").read_bytes()
    replaces.clear()
    folder = assess_api.rename(store.root, 1800, "Mine one", new_name)
    _replaced_whole(replaces, folder / "assessment.json", old)
    assert read_assessment_record(folder)["name"] == new_name


def test_delete_one_kind(store, replaces):
    folder = _saved(store, "Mine")
    old = (folder / "assessment.json").read_bytes()
    replaces.clear()
    assess_api.delete(store.root, 1800, "Mine", assess_api.SPECTRAL)
    _replaced_whole(replaces, folder / "assessment.json", old)
    assert list(read_assessment_record(folder)["kinds"]) == ["timelag"]


# -- the module itself -----------------------------------------------------------------

def _pair(tmp_path) -> tuple[Path, Path]:
    path = tmp_path / "f.json"
    path.write_bytes(b"old")
    tmp = atomic.tmp_path(path)
    tmp.write_bytes(b"new")
    return path, tmp


def test_the_tmp_is_beside_the_file(tmp_path):
    assert atomic.tmp_path(tmp_path / "a.parquet") == tmp_path / "a.parquet.tmp"


def test_a_refused_replace_is_tried_again(tmp_path, monkeypatch):
    path, tmp = _pair(tmp_path)
    real, calls, sleeps = os.replace, [], []

    def refusing_twice(src, dst):
        calls.append(dst)
        if len(calls) <= 2:
            raise PermissionError(13, "held open", str(dst))
        real(src, dst)

    monkeypatch.setattr(atomic.os, "replace", refusing_twice)
    monkeypatch.setattr(atomic.time, "sleep", sleeps.append)
    atomic.replace(tmp, path)
    assert len(calls) == 3 and sleeps == [atomic.REPLACE_PAUSE_S] * 2
    assert path.read_bytes() == b"new" and not tmp.exists()


def test_a_replace_refused_throughout_says_so_in_one_line(tmp_path, monkeypatch):
    path, tmp = _pair(tmp_path)
    calls = []

    def refusing(src, dst):
        calls.append(dst)
        raise PermissionError(13, "held open", str(dst))

    monkeypatch.setattr(atomic.os, "replace", refusing)
    monkeypatch.setattr(atomic.time, "sleep", lambda s: None)
    with pytest.raises(atomic.ReplaceBlocked) as caught:
        atomic.replace(tmp, path)
    assert isinstance(caught.value, OSError)
    assert len(calls) == atomic.REPLACE_TRIES
    message = str(caught.value)
    assert "\n" not in message and str(path) in message
    assert not tmp.exists() and path.read_bytes() == b"old"


def test_a_write_that_raises_leaves_the_file(tmp_path, replaces):
    path = tmp_path / "f.json"
    path.write_bytes(b"old")
    with pytest.raises(RuntimeError), atomic.written_beside(path) as tmp:
        tmp.write_bytes(b"half")
        raise RuntimeError("the writer failed")
    assert replaces == [] and path.read_bytes() == b"old"
    assert not atomic.tmp_path(path).exists()


def test_written_beside_makes_the_folder(tmp_path, replaces):
    path = tmp_path / "new" / "deeper" / "f.txt"
    atomic.write_text(path, "é")
    _replaced_whole(replaces, path, None)
    assert path.read_text(encoding="utf-8") == "é"


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to replace "
                                                    "a file a reader holds open")
def test_a_reader_holding_the_file_delays_the_replace(tmp_path):
    path, tmp = _pair(tmp_path)
    reader = open(path, "rb")  # noqa: SIM115 -- closed by the timer
    timer = threading.Timer(0.5, reader.close)
    timer.start()
    try:
        t0 = time.monotonic()
        atomic.replace(tmp, path)
        waited = time.monotonic() - t0
    finally:
        timer.join()
        reader.close()
    assert waited >= 0.4
    assert path.read_bytes() == b"new" and not tmp.exists()

"""Store layout: one subtree per stream, ``ec/`` and ``biomet/``, same shape.

The store used to be flat — ``data/``, ``metadata_timeline.parquet``,
``diagnostics/``, ``assessment/``, ``provenance/`` all at the root — which left
nowhere natural for biomet, and nowhere at all for biomet's own metadata
timeline when it arrives. Everything now sits under a per-stream subtree, so a
stream gains a capability without the layout changing.

``diagnostics/`` was also renamed ``reduction/``: "diagnostic" already means an
instrument error flag throughout this codebase (``diag_rule``,
``filter_diagnostic_flags``, the ``diagnostic`` variable class), and that
directory holds none of those — it holds the processing-independent reduction of
the high-frequency data.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from fluxit.store import MANIFEST_VERSION, Store


@pytest.fixture
def store(tmp_path) -> Store:
    return Store.create(tmp_path / "site.fluxit", tmp_path / "raw")


def test_created_tree_is_split_by_stream(store):
    root = store.root
    assert store.ec_dir == root / "ec"
    assert store.biomet_dir == root / "biomet"
    assert store.manifest_path == root / "manifest.json"


@pytest.mark.parametrize("accessor,expected", [
    ("data_dir", "ec/data"),
    ("metadata_timeline_path", "ec/metadata_timeline.parquet"),
    ("reduction_root", "ec/reduction"),
    ("assessment_dir", "ec/assessment"),
    ("provenance_dir", "ec/provenance"),
    ("biomet_data_dir", "biomet/data"),
    ("biomet_metadata_timeline_path", "biomet/metadata_timeline.parquet"),
    ("biomet_provenance_dir", "biomet/provenance"),
])
def test_every_path_is_under_its_stream(store, accessor, expected):
    got = getattr(store, accessor).relative_to(store.root).as_posix()
    assert got == expected


def test_each_averaging_period_has_its_reduction_under_the_ec_stream(store):
    """The reduction is one folder per averaging period below ``ec/reduction/``;
    the store-wide ``reduction_dir`` of before is gone."""
    got = store.reduction_dir_for(1800).relative_to(store.root).as_posix()
    assert got == "ec/reduction/1800"
    assert not hasattr(store, "reduction_dir")


def test_every_assessment_is_the_stations_by_period_and_name(store):
    """Assessments belong to the station (fluxit-124): one folder per
    averaging period below ``ec/assessment/``, in each one folder per name
    the user gives, ``default`` when none is given; the per-project
    (fluxit-111/116) and store-level accessors of before are gone."""
    rel = {name: getattr(store, name)(1800, "DK-Sor 60").relative_to(store.root).as_posix()
           for name in ("named_assessment_dir", "spectral_assessment_path",
                        "planar_fit_path_for", "timelag_path_for", "changes_path_for")}
    assert rel == {
        "named_assessment_dir": "ec/assessment/1800/DK-Sor_60",
        "spectral_assessment_path": "ec/assessment/1800/DK-Sor_60/spectral_assessment.json",
        "planar_fit_path_for": "ec/assessment/1800/DK-Sor_60/planar_fit_assessment.json",
        "timelag_path_for": "ec/assessment/1800/DK-Sor_60/timelag_assessment.json",
        "changes_path_for": "ec/assessment/1800/DK-Sor_60/changes_assessment.json",
    }
    assert store.assessment_period_dir(3600).relative_to(store.root).as_posix() \
        == "ec/assessment/3600"
    assert store.spectral_assessment_path(1800).relative_to(store.root).as_posix() \
        == "ec/assessment/1800/default/spectral_assessment.json"
    assert store.assessment_file(900, "x", "timelag") == store.timelag_path_for(900, "x")
    with pytest.raises(ValueError, match="assessment kind"):
        store.assessment_file(1800, "x", "spectra")
    for gone in ("assessment_path", "planar_fit_path", "timelag_path", "changes_path",
                 "pipeline_assessment_dir"):
        assert not hasattr(store, gone)


def test_the_two_streams_have_the_same_shape(store):
    """Symmetry is the point: whatever ec/ has, biomet/ has a slot for."""
    for name in ("data", "metadata_timeline.parquet", "provenance"):
        ec = (store.ec_dir / name).relative_to(store.ec_dir)
        bm = (store.biomet_dir / name).relative_to(store.biomet_dir)
        assert ec == bm


def test_create_makes_the_directories_that_are_written_immediately(store):
    for d in (store.data_dir, store.provenance_dir, store.biomet_data_dir):
        assert d.is_dir(), d


def test_nothing_is_left_at_the_old_flat_locations(store):
    for stale in ("data", "diagnostics", "assessment", "provenance",
                  "metadata_timeline.parquet"):
        assert not (store.root / stale).exists(), stale


# ---------------------------------------------------------------------------
# Version handling — refuse, never guess
# ---------------------------------------------------------------------------

def _write_manifest(root: pathlib.Path, version: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({
        "version": version, "created": "", "source_raw_dir": "",
        "onboarded_files": {}, "column_schema": [], "file_index": [],
    }), encoding="utf-8")


def test_an_older_store_is_refused_with_a_remedy(tmp_path):
    """A v2 store's files are simply not where this code looks.

    Reading it would silently produce nothing rather than fail, which is the
    failure mode worth spending an exception on.
    """
    root = tmp_path / "old.fluxit"
    _write_manifest(root, MANIFEST_VERSION - 1)
    with pytest.raises(ValueError, match="delete the store directory"):
        Store.open(root)


def test_a_newer_store_is_refused_too(tmp_path):
    root = tmp_path / "new.fluxit"
    _write_manifest(root, MANIFEST_VERSION + 1)
    with pytest.raises(ValueError, match="newer than supported"):
        Store.open(root)


def test_a_current_store_opens(tmp_path):
    root = tmp_path / "ok.fluxit"
    Store.create(root, tmp_path / "raw")
    assert Store.open(root).manifest.version == MANIFEST_VERSION


def test_a_store_holding_a_trace_gas_ratio_in_nanomoles_is_refused(tmp_path):
    """A store onboarded before 2026-10-19 holds a TGA's methane in nmol/mol
    (no ``ratio_unit`` in its manifest); the engine now reads every ratio as
    mol/mol, so such a store is refused rather than read a billion times
    too large. A store without such a column opens as before."""
    root = tmp_path / "old.fluxit"
    root.mkdir()
    base = {"version": MANIFEST_VERSION, "created": "", "source_raw_dir": "",
            "onboarded_files": {}, "file_index": []}
    (root / "manifest.json").write_text(json.dumps(
        {**base, "column_schema": ["U@A", "CH4_MIXING_RATIO@C"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="CH4_MIXING_RATIO@C in nmol/mol"):
        Store.open(root)
    (root / "manifest.json").write_text(json.dumps(
        {**base, "column_schema": ["U@A", "CO2_MIXING_RATIO@B", "CH4_MOLAR_DENSITY@C"]}),
        encoding="utf-8")
    Store.open(root)
    (root / "manifest.json").write_text(json.dumps(
        {**base, "column_schema": ["CH4_MIXING_RATIO@C"], "ratio_unit": "mol/mol"}),
        encoding="utf-8")
    assert Store.open(root).manifest.ratio_unit == "mol/mol"

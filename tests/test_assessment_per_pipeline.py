"""The assessments belong to the station, per averaging period and name (fluxit-124).

One station's store serves every project that processes it. Its
assessments are kept per averaging period -- a 60-minute fit is not made on
the 30-minute reduction -- and, in each period, under names the user
gives: ``ec/assessment/<slot seconds>/<assessment key>/``, each folder with
its record ``assessment.json`` (the name as given, the period, and per kind
the file, when it was made, its settings and the reduction it read) and who
made it. ``assess`` writes the name ``--name`` or the pipeline gives, never
``default``, which onboarding's reduce alone writes; a run that names none
reads ``default`` at its project's period when it serves, else fits its own
as a new ``run-...`` assessment. Nothing saved is written over (fluxit-170).
A folder of the layouts before --
``ec/assessment/<project key>/`` (fluxit-111/116) or the store-level files
-- is never read (DESIGN.md D23).

The file keeps its name from the per-project layout it used to test.
Runs on the synthetic pitched-sonic site of ``test_planar_fit_e2e.py``.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from test_planar_fit_e2e import (  # tests/ is on sys.path, the repo root is not
    _DIRECTIONS,
    _MD,
    _PITCH_DEG,
    _slot_csv,
)

import fluxit.store as store_mod
from fluxit import assess_api
from fluxit import run as fluxit_run
from fluxit.config import load_project_settings, normalize_cfg
from fluxit.steps.raw.correct_anemometer_tilt import _planar_fit_path
from fluxit.store import (
    ASSESSMENT_FILES,
    ASSESSMENT_RECORD_FILENAME,
    DEFAULT_ASSESSMENT_NAME,
    MADE_AT_ONBOARDING,
    MADE_BY_RUN,
    MADE_BY_USER,
    PLANAR_FIT_FILENAME,
    ReductionRecord,
    Store,
    assessment_key,
    assessment_name_of,
    assessment_path_of,
    claim_assessment_name,
    project_id_of,
    read_assessment_record,
    record_assessment,
    saved_assessments,
)

_MADE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


# -- names, keys and paths ------------------------------------------------------

@pytest.mark.parametrize("name,key", [
    ("DK-Sor", "DK-Sor"),
    ("DK-Sor_v2.1", "DK-Sor_v2.1"),
    ("Sorø 2024", "Sor__2024"),
    ("a/b\\c:d", "a_b_c_d"),
    ("../up", "_up"),
    (".hidden", "hidden"),
    ("  padded  ", "padded"),
    ("", "default"),
    ("...", "default"),
    (42, "42"),
])
def test_assessment_key_is_one_safe_path_component(name, key):
    assert assessment_key(name) == key


def test_the_per_project_key_is_gone_and_the_project_id_stays():
    assert not hasattr(store_mod, "project_key")
    assert DEFAULT_ASSESSMENT_NAME == "default"
    assert project_id_of({"project.id": "X 1"}) == "X 1"
    assert project_id_of({}) == "PROJECT"
    assert project_id_of({"project.id": ""}) == "PROJECT"


def test_a_config_names_its_assessment_and_period(tmp_path):
    """``--name`` (``_assess_name``) else ``default``; the period is the
    project's ``[time] slot_minutes``, 30 minutes when it names none. The
    project's id plays no part."""
    store = Store(tmp_path / "site.fluxit")
    assert assessment_name_of({}, "spectral") == "default"
    assert assessment_name_of({"_assess_name": "  "}, "timelag") == "default"
    assert assessment_name_of({"_assess_name": " dry season "}, "changes") == "dry season"
    with pytest.raises(ValueError, match="assessment kind"):
        assessment_name_of({}, "spectra")
    assert assessment_path_of({"project.id": "PF-A"}, store.root, "planar_fit") \
        == store.planar_fit_path_for(1800) \
        == store.root / "ec/assessment/1800/default" / PLANAR_FIT_FILENAME
    assert assessment_path_of({"time.slot_minutes": 60, "_assess_name": "dry season"},
                              store.root, "spectral") \
        == store.root / "ec/assessment/3600/dry_season/spectral_assessment.json"


# -- the record -----------------------------------------------------------------

def test_record_assessment_keeps_the_name_period_settings_made_and_reduction(tmp_path):
    folder = Store(tmp_path / "site.fluxit").named_assessment_dir(1800, "a b")
    assert read_assessment_record(folder) == {}
    reduction = {"recipe": 7, "slot_seconds": 1800}
    before = datetime.now(UTC).replace(microsecond=0)
    record_assessment(folder, " a b ", 1800, "timelag",
                      settings={"time.slot_minutes": 30, "x.y": 1.5, "a.b": True},
                      reduction=reduction, made_by=MADE_BY_USER)
    after = datetime.now(UTC)
    assert (folder / ASSESSMENT_RECORD_FILENAME).is_file()
    assert [p.name for p in folder.iterdir()] == [ASSESSMENT_RECORD_FILENAME]  # no .tmp left
    doc = read_assessment_record(folder)
    assert doc == json.loads((folder / ASSESSMENT_RECORD_FILENAME).read_text(encoding="utf-8"))
    assert doc["name"] == "a b" and doc["slot_seconds"] == 1800
    assert doc["made_by"] == "user" and "run" not in doc
    assert list(doc["kinds"]) == ["timelag"]
    entry = doc["kinds"]["timelag"]
    assert entry["file"] == ASSESSMENT_FILES["timelag"] == "timelag_assessment.json"
    # the settings as flat strings, what a refit reads back
    assert entry["settings"] == {"a.b": "True", "time.slot_minutes": "30", "x.y": "1.5"}
    assert entry["reduction"] == reduction
    assert _MADE.fullmatch(entry["made"])
    made = datetime.strptime(entry["made"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert before <= made <= after

    # Another kind joins the record, in the store's kind order; the first stays.
    record_assessment(folder, "a b", 1800, "spectral", settings=None, reduction={},
                      made_by=MADE_BY_USER)
    doc = read_assessment_record(folder)
    assert list(doc["kinds"]) == ["spectral", "timelag"]
    assert doc["kinds"]["spectral"]["settings"] == {}
    assert doc["kinds"]["spectral"]["reduction"] is None
    assert doc["kinds"]["timelag"] == entry

    with pytest.raises(ValueError, match="assessment kind"):
        record_assessment(folder, "a b", 1800, "spectra", settings={}, reduction=None,
                          made_by=MADE_BY_USER)
    with pytest.raises(ValueError, match="averaging period"):
        record_assessment(folder, "a b", 0, "changes", settings={}, reduction=None,
                          made_by=MADE_BY_USER)
    assert "changes" not in read_assessment_record(folder)["kinds"]
    # Who made it is one of three, and a folder keeps its maker.
    with pytest.raises(ValueError, match="at onboarding, by a run or by the user"):
        record_assessment(folder, "a b", 1800, "changes", settings={}, reduction=None,
                          made_by="someone")
    for other in (MADE_AT_ONBOARDING, MADE_BY_RUN):
        with pytest.raises(ValueError, match="was made by the user"):
            record_assessment(folder, "a b", 1800, "changes", settings={}, reduction=None,
                              made_by=other, run="run-x")
    assert read_assessment_record(folder) == doc

    # A run's record says which run made it.
    by_run = folder.parent / "run-20250101T000000Z"
    record_assessment(by_run, "run-20250101T000000Z", 1800, "planar_fit", settings={},
                      reduction=None, made_by=MADE_BY_RUN, run="run-20250101T000000Z")
    doc = read_assessment_record(by_run)
    assert (doc["made_by"], doc["run"]) == ("run", "run-20250101T000000Z")


def test_a_record_that_cannot_be_read_is_no_record(tmp_path):
    (tmp_path / ASSESSMENT_RECORD_FILENAME).write_text("not json", encoding="utf-8")
    assert read_assessment_record(tmp_path) == {}
    (tmp_path / ASSESSMENT_RECORD_FILENAME).write_text("[1, 2]", encoding="utf-8")
    assert read_assessment_record(tmp_path) == {}


def test_a_name_is_refused_the_folder_another_name_holds(tmp_path):
    """``a b`` and ``a_b`` make the same key: the second is refused rather
    than written over the first."""
    store = Store(tmp_path / "site.fluxit")
    folder = store.named_assessment_dir(1800, "a_b")
    assert store.named_assessment_dir(1800, "a b") == folder
    record_assessment(folder, "a_b", 1800, "planar_fit", settings={}, reduction=None,
                      made_by=MADE_BY_USER)
    with pytest.raises(ValueError, match="shares its folder 'a_b' with the assessment 'a_b'"):
        claim_assessment_name(folder, "a b")
    with pytest.raises(ValueError, match="choose another name"):
        record_assessment(folder, "a b", 1800, "timelag", settings={}, reduction=None,
                          made_by=MADE_BY_USER)
    assert read_assessment_record(folder)["name"] == "a_b"
    assert list(read_assessment_record(folder)["kinds"]) == ["planar_fit"]
    claim_assessment_name(folder, "a_b")                 # its own name
    claim_assessment_name(folder, " a_b ")
    claim_assessment_name(store.named_assessment_dir(1800, "free"), "a b")   # nobody's


# -- what the store holds -------------------------------------------------------

def test_saved_assessments_are_current_until_the_reduction_moves_on(tmp_path):
    store = Store.create(tmp_path / "site.fluxit", tmp_path / "raw")
    signature = {"recipe": 7, "slot_seconds": 1800}
    store.manifest.reductions["1800"] = ReductionRecord(signature=signature)
    store.save_manifest()

    def make(seconds, name, kind, reduction):
        path = store.assessment_file(seconds, name, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        record_assessment(path.parent, name, seconds, kind,
                          settings={"time.slot_minutes": f"{seconds / 60:g}"},
                          reduction=reduction, made_by=MADE_BY_USER)
        return path

    fresh_pf = make(1800, "fresh", "planar_fit", signature)
    make(1800, "mixed one", "planar_fit", signature)
    make(1800, "mixed one", "timelag", {**signature, "recipe": 6})
    make(3600, "hourly", "timelag", {"recipe": 7, "slot_seconds": 3600})
    # A folder of the layout before fluxit-124, a store-level file, and a
    # named folder whose files are gone are not saved assessments.
    legacy = store.assessment_dir / "PROJECT"
    legacy.mkdir()
    (legacy / PLANAR_FIT_FILENAME).write_text("{}", encoding="utf-8")
    (store.assessment_dir / PLANAR_FIT_FILENAME).write_text("{}", encoding="utf-8")
    emptied = make(1800, "emptied", "spectral", signature)
    emptied.unlink()

    saved = saved_assessments(Store.open(store.root))
    # by period, then by folder (lower case here: a path sorts without case on Windows)
    assert [(s.slot_seconds, s.name) for s in saved] == \
        [(1800, "fresh"), (1800, "mixed one"), (3600, "hourly")]
    fresh, mixed, hourly = saved
    assert fresh.folder == store.named_assessment_dir(1800, "fresh")
    entry = fresh.kinds["planar_fit"]
    assert set(fresh.kinds) == {"planar_fit"} and entry["file"] == fresh_pf
    assert entry["settings"] == {"time.slot_minutes": "30"}
    assert entry["reduction"] == signature and _MADE.fullmatch(entry["made"])
    assert fresh.current and entry["current"] and fresh.made == entry["made"]
    # one kind on an older reduction makes the whole name stale
    assert mixed.folder.name == "mixed_one" and set(mixed.kinds) == {"planar_fit", "timelag"}
    assert mixed.kinds["planar_fit"]["current"] and not mixed.kinds["timelag"]["current"]
    assert not mixed.current
    assert mixed.made == max(k["made"] for k in mixed.kinds.values())
    # the store holds no 60-minute reduction: nothing at 60 minutes is current
    assert not hourly.current

    assert [s.name for s in saved_assessments(store, 3600)] == ["hourly"]
    assert saved_assessments(store, 900) == []

    # The store's 30-minute reduction moves on: what was current is stale.
    store.manifest.reductions["1800"] = ReductionRecord(signature={**signature, "recipe": 8})
    store.save_manifest()
    again = saved_assessments(Store.open(store.root), 1800)
    assert [s.name for s in again] == ["fresh", "mixed one"]
    assert not any(s.current for s in again)


def test_a_store_without_assessments_lists_none(tmp_path):
    store = Store.create(tmp_path / "site.fluxit", tmp_path / "raw")
    assert not store.assessment_dir.exists()
    assert saved_assessments(store) == []
    assert saved_assessments(store, 1800) == []


# -- the CLI --------------------------------------------------------------------

def _ini_text(project_id, md, raw, out, store_dir, extra_pf="", slot_minutes=30):
    # The time lag and the spectral correction are named off: these tests
    # count the assessments a run makes and reads, all planar fits, and a
    # project that names neither runs `optimized` (fluxit-176) and `in_situ`
    # (fluxit-209), each of which reads or fits an assessment of its own.
    return (
        f"[project]\nid = {project_id}\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        f"[time]\nslot_minutes = {slot_minutes}\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[raw]\ncorrect_anemometer_tilt = planar_fit\ncompensate_timelag = none\n\n"
        f"[raw.correct_anemometer_tilt.planar_fit]\nmin_slots = 3\n{extra_pf}\n"
        "[flux_computation]\ncorrect_spectral_attenuations = none\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n")


@pytest.fixture
def station(tmp_path, monkeypatch):
    """One store, three projects on it: ``PF-A`` and ``PF B``, whose
    planar-fit selections differ, at 30 minutes, and ``PF-60`` at 60."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    inis = {
        "PF-A": tmp_path / "a.ini",
        "PF B": tmp_path / "b.ini",
        "PF-60": tmp_path / "c.ini",
    }
    inis["PF-A"].write_text(_ini_text("PF-A", md, raw, out, store_dir), encoding="utf-8")
    inis["PF B"].write_text(_ini_text("PF B", md, raw, out, store_dir, "max_abs_w = 0.5\n"),
                            encoding="utf-8")
    inis["PF-60"].write_text(_ini_text("PF-60", md, raw, out, store_dir, slot_minutes=60),
                             encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030",
                               "20250101_0100", "20250101_0130",
                               "20250101_0200", "20250101_0230")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, speed=1.5 + 0.5 * i,
                  direction_deg=_DIRECTIONS[i])

    def cli(project, *argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(inis[project])])
        fluxit_run.main()

    cli("PF-A", "onboard", "ec")
    cli("PF-A", "reduce")
    # These tests are about the assessments `assess` and the pipelines make
    # and name: they start from a station without the defaults onboarding
    # leaves (fluxit-164, tests/test_default_assessments.py).
    import shutil
    shutil.rmtree(Store(store_dir).assessment_dir)
    return {"store": store_dir, "out": out, "cli": cli, "inis": inis}


def _spy_planar_fit(monkeypatch) -> list[str]:
    calls: list[str] = []
    real = fluxit_run._assess_planar_fit_command

    def spy(cfg, syscfg):
        calls.append(project_id_of(cfg))
        return real(cfg, syscfg)

    monkeypatch.setattr(fluxit_run, "_assess_planar_fit_command", spy)
    return calls


def _onboarding_default(station, project):
    """The station's default planar fit as onboarding's reduce keeps it,
    fitted at ``project``'s settings (six slots are too few at the
    defaults, tests/test_default_assessments.py)."""
    loaded = assess_api.load(station["store"], 1800)
    settings = load_project_settings(str(station["inis"][project]))
    return assess_api._save(loaded, DEFAULT_ASSESSMENT_NAME, assess_api.PLANAR_FIT,
                            assess_api.planar_fit(loaded, settings),
                            made_by=MADE_AT_ONBOARDING)


def _run_objects(store_dir, slot_seconds=1800):
    """What runs fitted and kept, as the station lists them."""
    return [s for s in saved_assessments(Store.open(store_dir), slot_seconds)
            if s.made_by == MADE_BY_RUN]


def test_two_names_at_one_period_are_kept_apart_and_a_run_fits_its_own_beside_the_default(
        station, monkeypatch):
    store = Store(station["store"])
    default = store.planar_fit_path_for(1800)
    dry = store.planar_fit_path_for(1800, "dry season")
    assert default.parent.relative_to(store.root).as_posix() == "ec/assessment/1800/default"
    assert dry.parent.relative_to(store.root).as_posix() == "ec/assessment/1800/dry_season"

    # `assess` keeps what it fits under a name of its own, never `default`.
    with pytest.raises(ValueError, match="give one with --name"):
        station["cli"]("PF-A", "assess", "planar-fit")
    assert not default.exists()
    _onboarding_default(station, "PF-A")
    assert default.is_file() and not dry.exists()
    first = default.read_bytes()

    station["cli"]("PF B", "assess", "planar-fit", "--name", "dry season")
    station["cli"]("PF B", "assess", "timelag", "--name", "dry season")
    assert dry.is_file() and store.timelag_path_for(1800, "dry season").is_file()
    assert default.read_bytes() == first, "a named assessment must not overwrite the default"
    assert not store.timelag_path_for(1800).exists()
    assert json.loads(default.read_text(encoding="utf-8"))["config"]["max_abs_w"] == 0.35
    assert json.loads(dry.read_text(encoding="utf-8"))["config"]["max_abs_w"] == 0.5
    assert not (store.assessment_dir / PLANAR_FIT_FILENAME).exists()

    # Each folder's record: the name as given, the period, and per kind the
    # settings it was made with and the reduction it read.
    signature = Store.open(station["store"]).manifest.reduction_for(1800).signature
    record = read_assessment_record(dry.parent)
    assert record["name"] == "dry season" and record["slot_seconds"] == 1800
    assert list(record["kinds"]) == ["planar_fit", "timelag"]
    entry = record["kinds"]["planar_fit"]
    assert entry["file"] == PLANAR_FIT_FILENAME and _MADE.fullmatch(entry["made"])
    assert entry["settings"]["raw.correct_anemometer_tilt.planar_fit.max_abs_w"] == "0.5"
    assert entry["settings"]["time.slot_minutes"] == "30"
    assert not [k for k in entry["settings"] if k.startswith(("io.", "project.", "_"))]
    assert entry["reduction"] == signature
    assert read_assessment_record(default.parent)["name"] == "default"
    listed = [(s.name, sorted(s.kinds), s.current, s.made_by)
              for s in saved_assessments(Store.open(station["store"]))]
    assert listed == [("default", ["planar_fit"], True, "onboarding"),
                      ("dry season", ["planar_fit", "timelag"], True, "user")]

    # A name whose folder another name holds is refused before anything is written.
    with pytest.raises(ValueError, match="shares its folder 'dry_season'"):
        station["cli"]("PF-A", "assess", "planar-fit", "--name", "dry_season")
    assert json.loads(dry.read_text(encoding="utf-8"))["config"]["max_abs_w"] == 0.5

    # Whatever the project's id, its tilt step reads the default at its period.
    for project in ("PF-A", "PF B"):
        ini = str(station["inis"][project])
        assert _planar_fit_path(normalize_cfg(load_project_settings(ini), ini)) == default

    # PF-A's settings are the default's: process reads it and refits nothing.
    calls = _spy_planar_fit(monkeypatch)
    stamps = (default.stat().st_mtime_ns, dry.stat().st_mtime_ns)
    station["cli"]("PF-A", "process")
    assert calls == []
    assert (default.stat().st_mtime_ns, dry.stat().st_mtime_ns) == stamps
    (out,) = station["out"].glob("fluxit__PF-A__output.csv")
    df = pd.read_csv(out)
    rows = df[df["status"].isin(["ok", "error"])]
    assert len(rows) == 6 and (rows["status"] == "ok").all()
    assert np.allclose(pd.to_numeric(rows["ROT_PITCH"]), _PITCH_DEG, atol=0.3)

    # PF B's are not: the run fits its own with its settings and keeps it as
    # a new assessment of its own; neither the default nor a named one moves.
    station["cli"]("PF B", "process")
    assert calls == ["PF B"]
    assert default.read_bytes() == first
    assert dry.stat().st_mtime_ns == stamps[1]
    (own,) = _run_objects(station["store"])
    assert own.name.startswith("run-") and own.run == own.name and set(own.kinds) == \
        {"planar_fit"}
    assert json.loads(own.kinds["planar_fit"]["file"].read_text(encoding="utf-8"))[
        "config"]["max_abs_w"] == 0.5


def test_one_name_at_two_periods_is_two_assessments(station):
    station["cli"]("PF-A", "assess", "planar-fit", "--name", "season")
    station["cli"]("PF-60", "reduce")
    station["cli"]("PF-60", "assess", "planar-fit", "--name", "season")
    store = Store.open(station["store"])
    half, hourly = (store.planar_fit_path_for(1800, "season"),
                    store.planar_fit_path_for(3600, "season"))
    assert hourly.relative_to(store.root).as_posix() == \
        "ec/assessment/3600/season/planar_fit_assessment.json"
    half_doc = json.loads(half.read_text(encoding="utf-8"))
    hourly_doc = json.loads(hourly.read_text(encoding="utf-8"))
    assert half_doc["reduction"] == store.manifest.reduction_for(1800).signature
    assert hourly_doc["reduction"] == store.manifest.reduction_for(3600).signature
    assert half_doc["periods"][0]["sectors"][0]["fit"]["n"] == 6
    assert hourly_doc["periods"][0]["sectors"][0]["fit"]["n"] == 3
    assert read_assessment_record(hourly.parent)["slot_seconds"] == 3600
    assert read_assessment_record(hourly.parent)["kinds"]["planar_fit"]["settings"][
        "time.slot_minutes"] == "60"
    assert [(s.slot_seconds, s.name, s.current) for s in saved_assessments(store)
            if s.name == "season"] == [(1800, "season", True), (3600, "season", True)]
    # A project that names none reads the default at its own period.
    ini = str(station["inis"]["PF-60"])
    assert _planar_fit_path(normalize_cfg(load_project_settings(ini), ini)) == \
        store.planar_fit_path_for(3600) == store.assessment_dir / "3600/default" / \
        PLANAR_FIT_FILENAME


def test_a_planar_fit_in_an_older_layout_is_not_read(station, monkeypatch):
    """A fit with this very project's settings, left where the store kept
    one before fluxit-124 (``ec/assessment/<project key>/``) and before
    fluxit-111 (``ec/assessment/``): process does not take either, it fits
    its own at its period, and leaves both as they are."""
    import shutil

    store = Store(station["store"])
    own = store.planar_fit_path_for(1800, "PF-A fit")
    station["cli"]("PF-A", "assess", "planar-fit", "--name", "PF-A fit")
    per_project = store.assessment_dir / "PF-A" / PLANAR_FIT_FILENAME
    store_level = store.assessment_dir / PLANAR_FIT_FILENAME
    per_project.parent.mkdir()
    for stale in (per_project, store_level):
        stale.write_bytes(own.read_bytes())
    shutil.rmtree(own.parent)
    assert saved_assessments(Store.open(station["store"])) == []

    calls = _spy_planar_fit(monkeypatch)
    before = {p: p.read_bytes() for p in (per_project, store_level)}
    station["cli"]("PF-A", "process")
    assert calls == ["PF-A"], "process must fit its own at the project's period"
    assert {p: p.read_bytes() for p in before} == before, \
        "the files of the older layouts are neither read nor rewritten"
    (made,) = saved_assessments(Store.open(station["store"]))
    assert (made.slot_seconds, made.made_by, set(made.kinds)) == (1800, "run", {"planar_fit"})
    assert made.name.startswith("run-")
    assert not store.planar_fit_path_for(1800).exists(), "a run never writes the default"


# -- a pipeline names the assessment it uses (item 2) ------------------------------

def _naming_project(station, project_id, name, extra_pf=""):
    """A project on the station's store whose planar fit names ``name``."""
    tmp = station["inis"]["PF-A"].parent
    ini = tmp / f"{project_id}.ini"
    ini.write_text(_ini_text(project_id, tmp / "metadata.ini", tmp / "raw", station["out"],
                             station["store"], f"assessment = {name}\n{extra_pf}"),
                   encoding="utf-8")
    station["inis"][project_id] = ini
    return ini


def test_the_pipeline_key_names_the_assessment_and_the_assess_name_wins():
    key = store_mod.ASSESSMENT_NAME_KEYS
    assert key == {
        "spectral": "flux_computation.correct_spectral_attenuations.in_situ.assessment",
        "planar_fit": "raw.correct_anemometer_tilt.planar_fit.assessment",
        "timelag": "raw.compensate_timelag.optimized.assessment",
    }
    cfg = {key["planar_fit"]: " dry season ", "time.slot_minutes": 60}
    assert store_mod.assessment_named_by(cfg, "planar_fit") == "dry season"
    assert store_mod.assessment_named_by(cfg, "timelag") is None
    assert store_mod.assessment_named_by(cfg, "changes") is None
    assert assessment_name_of(cfg, "planar_fit") == "dry season"
    assert assessment_name_of(cfg, "spectral") == DEFAULT_ASSESSMENT_NAME
    assert assessment_name_of({**cfg, "_assess_name": "wet"}, "planar_fit") == "wet"
    assert assessment_path_of(cfg, "S", "planar_fit").as_posix().endswith(
        "ec/assessment/3600/dry_season/planar_fit_assessment.json")


def test_a_pipeline_that_names_its_assessment_reads_that_one_as_it_is(station, monkeypatch):
    """The named fit was made with max_abs_w 0.5; the pipeline's own setting
    is the default 0.35. The run uses the named one, refits nothing and
    makes no default."""
    station["cli"]("PF B", "assess", "planar-fit", "--name", "dry season")
    store = Store(station["store"])
    dry = store.planar_fit_path_for(1800, "dry season")
    ini = _naming_project(station, "PF-N", "dry season")
    assert _planar_fit_path(normalize_cfg(load_project_settings(str(ini)), str(ini))) == dry

    calls = _spy_planar_fit(monkeypatch)
    stamp = dry.stat().st_mtime_ns
    station["cli"]("PF-N", "process")
    assert calls == []
    assert dry.stat().st_mtime_ns == stamp
    assert not store.planar_fit_path_for(1800).exists(), "a named pipeline makes no default"
    (out,) = station["out"].glob("fluxit__PF-N__output.csv")
    rows = pd.read_csv(out)
    assert (rows[rows["status"].isin(["ok", "error"])]["status"] == "ok").sum() == 6


def test_a_named_assessment_the_store_lacks_stops_the_run_in_words(station, monkeypatch):
    station["cli"]("PF B", "assess", "planar-fit", "--name", "dry season")
    _naming_project(station, "PF-W", "wet season")
    calls = _spy_planar_fit(monkeypatch)
    with pytest.raises(ValueError) as err:
        station["cli"]("PF-W", "process")
    words = str(err.value)
    assert "planar-fit assessment named 'wet season'" in words
    assert "holds none by that name for 30 minutes; it holds 'dry season'" in words
    assert 'fluxit assess planar-fit --name "wet season"' in words
    assert calls == []
    assert not Store(station["store"]).planar_fit_path_for(1800, "wet season").exists()


def _ok_rows(station, project_id) -> int:
    (out,) = station["out"].glob(f"fluxit__{project_id}__output.csv")
    rows = pd.read_csv(out)
    return int((rows[rows["status"].isin(["ok", "error"])]["status"] == "ok").sum())


def test_a_stale_named_assessment_is_used_as_it_is_and_left_unchanged(station, monkeypatch):
    """Made on a reduction the store no longer holds: a saved assessment is
    never refitted or written over (fluxit-170); the run uses it and goes on."""
    station["cli"]("PF B", "assess", "planar-fit", "--name", "dry season")
    store = Store.open(station["store"])
    dry = store.planar_fit_path_for(1800, "dry season")
    signature = store.manifest.reduction_for(1800).signature
    record_path = dry.parent / ASSESSMENT_RECORD_FILENAME
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["kinds"]["planar_fit"]["reduction"] = {**signature, "recipe": -1}
    record_path.write_text(json.dumps(record), encoding="utf-8")
    assert [s.current for s in saved_assessments(store)] == [False]
    before = {p: p.read_bytes() for p in (dry, record_path)}

    _naming_project(station, "PF-N", "dry season")
    calls = _spy_planar_fit(monkeypatch)
    station["cli"]("PF-N", "process")
    assert calls == []
    assert {p: p.read_bytes() for p in before} == before
    listed = saved_assessments(Store.open(station["store"]))
    assert [(s.name, s.current) for s in listed] == [("dry season", False)], \
        "nothing refitted, nothing new made"
    assert _ok_rows(station, "PF-N") == 6


def test_a_named_assessment_whose_record_is_lost_is_used_as_it_is(station, monkeypatch):
    """No record, so no settings and no reduction to judge it by: it is
    still the one the pipeline names, used unchanged."""
    station["cli"]("PF B", "assess", "planar-fit", "--name", "dry season")
    dry = Store(station["store"]).planar_fit_path_for(1800, "dry season")
    (dry.parent / ASSESSMENT_RECORD_FILENAME).unlink()
    before = dry.read_bytes()
    _naming_project(station, "PF-N", "dry season")
    calls = _spy_planar_fit(monkeypatch)
    station["cli"]("PF-N", "process")
    assert calls == []
    assert dry.read_bytes() == before
    assert not (dry.parent / ASSESSMENT_RECORD_FILENAME).exists()
    assert _ok_rows(station, "PF-N") == 6


@pytest.mark.parametrize("argv,message", [
    (("run", "--name", "x"), "it is for 'assess' only"),
    (("process", "--name", "x"), "it is for 'assess' only"),
    (("onboard", "ec", "--name", "x"), "it is for 'assess' only"),
    (("assess", "planar-fit", "--name", "  "), "--name needs a name"),
])
def test_name_is_for_assess_only_and_needs_a_name(argv, message, tmp_path, monkeypatch, capsys):
    """Refused before the project is read: the INI need not exist."""
    monkeypatch.setattr(sys, "argv", ["python", *argv, "--project-settings",
                                      str(tmp_path / "nowhere.ini")])
    with pytest.raises(SystemExit) as exc:
        fluxit_run.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err

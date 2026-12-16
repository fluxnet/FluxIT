"""Self-contained data store for onboarded data.

A ``.fluxit`` store holds one subtree per data stream — ``ec/`` and
``biomet/`` — with the same shape in each, plus a single ``manifest.json``
indexing both. See the layout comment below for the full tree.

Onboarding is a **formatting** operation: read whatever arrived, harmonise
names, units, timestamps and missing-value sentinels, and write parquet.
Nothing is aggregated, filtered or QC'd on the way in. The derived,
processing-independent reduction of the high-frequency data (means,
variances, covariances, spectra) is a separate step that reads the store —
see ``fluxit reduce``.

The store is the single source of truth for the processing phase.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fluxit import atomic
from fluxit.refusal import StoreMissing, StoreRefusal

logger = logging.getLogger("fluxit")

# Bumped to 3 for the ec/ + biomet/ layout. A store written by an older
# version is refused rather than guessed at — see Store.open. 7: the daily
# parquets hold one row group per CHUNK, not per raw file, and the index is
# ``file_index`` with each file's chunk layout.
MANIFEST_VERSION = 7

# ── The three durations ───────────────────────────────────────────────
# *File duration* is how long a raw file lasts: acquisition metadata
# (``[Site] file_duration``). *Slot* is the flux averaging period: a processing
# choice (``[time] slot_minutes``), read from ``reduce`` onward. The *chunk* is
# the store's own unit and neither of those: the high-frequency data are held
# in row groups of CHUNK_SECONDS whatever the files lasted, so a slot of any
# multiple of it is a read of whole row groups, never a cut through one.
# Hidden on purpose -- nobody chooses it, and "slot" never refers to it.
# Five minutes and not ten: +9 % disk instead of +4 %, and it divides 15
# (docs/evidence/2026-09-21-five-minute-chunks-cost.md, section 2.9).
CHUNK_SECONDS = 300

# Bumped when onboarding would place an unchanged file at a different slot, or
# read it differently. Unlike MANIFEST_VERSION it leaves a store readable: the
# next onboarding rebuilds the store's streams from the raw files
# (``onboard.rebuild_if_recipe_changed``), and until then reduce, assess and
# process refuse the store. 1: each file is placed in time and read with the
# metadata of its own slot, not the base state's. 2: a text file padded with
# NUL bytes is read up to its last complete line before the padding, not up to
# the first NUL with the line it cut off as a sample (fluxit-077).
ONBOARD_RECIPE_VERSION = 2

# Canonical timestamp columns of a stored biomet frame. Records carry a start
# and an end because biomet is an interval measurement at its own cadence, and
# slot aggregation needs the overlap of each record with each slot -- a single
# instant would not say how much of the record falls where.
BIOMET_TS_START = "timestamp_start_utc"
BIOMET_TS_END = "timestamp_end_utc"
MANIFEST_FILENAME = "manifest.json"

# ── Layout ────────────────────────────────────────────────────────────
# The store holds one subtree per data stream, and the two subtrees have the
# same shape, so a stream can gain a capability without the layout changing:
#
#   <site>.fluxit/
#   ├── manifest.json                     the single index for both streams
#   ├── ec/
#   │   ├── data/<date>.parquet           high-frequency, one row group per chunk
#   │   ├── metadata_timeline.parquet     resolved per raw file
#   │   ├── reduction/                    summary + spectra + correlations
#   │   ├── assessment/                   time-lag and changes assessments
#   │   │   └── <project id>/             spectral + planar-fit, ensemble
#   │   └── provenance/                   the human-authored metadata inputs
#   └── biomet/
#       ├── data/<date>.parquet           native cadence, harmonised only
#       ├── metadata_timeline.parquet     (when biomet metadata exists)
#       └── provenance/                   (ditto)
#
# ``reduction`` is what used to be called ``diagnostics``. Renamed because
# "diagnostic" already means an instrument error flag throughout this codebase
# (diag_rule, filter_diagnostic_flags, the `diagnostic` variable class), and
# this directory holds nothing of the kind: it is the processing-independent
# reduction of the high-frequency data — means, variances, covariances, binned
# spectra and cospectra — computed once so the UI and the spectral assessment
# never have to read 20 Hz data. (``process`` still reads it; only those two
# are spared.)
EC_DIR = "ec"
BIOMET_DIR = "biomet"

DATA_SUBDIR = "data"
REDUCTION_SUBDIR = "reduction"
ASSESSMENT_SUBDIR = "assessment"
PROVENANCE_SUBDIR = "provenance"
METADATA_TIMELINE_FILENAME = "metadata_timeline.parquet"
ASSESSMENT_FILENAME = "spectral_assessment.json"
PLANAR_FIT_FILENAME = "planar_fit_assessment.json"
TIMELAG_FILENAME = "timelag_assessment.json"
CHANGES_FILENAME = "changes_assessment.json"
#: What a named assessment's folder says about itself (:func:`record_assessment`).
ASSESSMENT_RECORD_FILENAME = "assessment.json"
#: The kinds of assessment a named one holds, and the file each is in.
ASSESSMENT_FILES = {
    "spectral": ASSESSMENT_FILENAME,
    "planar_fit": PLANAR_FIT_FILENAME,
    "timelag": TIMELAG_FILENAME,
    "changes": CHANGES_FILENAME,
}
#: The assessment a pipeline that names none uses when it serves the
#: pipeline's settings: onboarding's, written by a reduce only (fluxit-164).
DEFAULT_ASSESSMENT_NAME = "default"
#: Who made a saved assessment (``made_by`` in its record, fluxit-170):
#: onboarding's reduce (the ``default``), a run that fitted its own (named
#: ``run-<UTC moment>``, :data:`RUN_ASSESSMENT_PREFIX`), or the user (a name
#: of their own: ``fluxit assess --name``, ``assess_api.save``).
MADE_AT_ONBOARDING = "onboarding"
MADE_BY_RUN = "run"
MADE_BY_USER = "user"
#: The names a run gives what it fits begin with this; a user's may not.
RUN_ASSESSMENT_PREFIX = "run-"
#: Beside a run's output ``<output file>``: the folder of the fixed copies of
#: every saved assessment the run used (``objects/<run key>/``), and the
#: record that names them.
RUN_OBJECTS_FOLDER = "objects"
RUN_OBJECTS_RECORD = "objects.json"
_RUN_STAMP = re.compile(r"\d{8}T\d{6}Z")

# The project id a config without ``[project] id`` carries, the same default
# run, config and output fall back to.
DEFAULT_PROJECT_ID = "PROJECT"
_NAME_KEY_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def assessment_key(name: object) -> str:
    """The directory name a named assessment lives under.

    Assessments belong to the station, not to a pipeline: several per
    averaging period, each under a name the user gives, in
    ``ec/assessment/<slot seconds>/<key>/`` (DESIGN.md D23). The key is the
    name made safe as one path component on every OS: every character
    outside ``[A-Za-z0-9._-]`` becomes ``_``, leading dots go (no hidden
    directory, no ``..``), and a name that leaves nothing is ``default``.
    The name as given is kept in the folder's record.
    """
    key = _NAME_KEY_UNSAFE.sub("_", str(name).strip()).lstrip(".")
    return key or DEFAULT_ASSESSMENT_NAME


def project_id_of(cfg) -> str:
    """The project id a config names, ``PROJECT`` when it names none."""
    return str(cfg.get("project.id") or DEFAULT_PROJECT_ID)


#: The averaging period a config without ``[time] slot_minutes`` carries.
DEFAULT_SLOT_SECONDS = 1800


def slot_seconds_of(cfg) -> int:
    """The averaging period a project config names, in seconds (``[time]
    slot_minutes``; 30 minutes when it names none). The reduction is per
    averaging period -- a 60-minute cospectrum is not the mean of two
    30-minute ones -- so this is the period a project's reduction is read
    from and written to (:meth:`Store.reduction_dir_for`)."""
    raw = (cfg or {}).get("time.slot_minutes")
    return round(float(raw) * 60) if raw not in (None, "") else DEFAULT_SLOT_SECONDS


#: The key a pipeline names the assessment of each kind it uses by, read at
#: the pipeline's own averaging period (fluxit-124). No run reads a changes
#: assessment, so no pipeline names one.
ASSESSMENT_NAME_KEYS = {
    "spectral": "flux_computation.correct_spectral_attenuations.in_situ.assessment",
    "planar_fit": "raw.correct_anemometer_tilt.planar_fit.assessment",
    "timelag": "raw.compensate_timelag.optimized.assessment",
}


def assessment_named_by(cfg, kind: str) -> str | None:
    """The name the pipeline gives its assessment of ``kind``
    (:data:`ASSESSMENT_NAME_KEYS`), None when it names none."""
    key = ASSESSMENT_NAME_KEYS.get(kind)
    named = str((cfg or {}).get(key) or "").strip() if key else ""
    return named or None


def assessment_name_of(cfg, kind: str) -> str:
    """The name of the assessment of ``kind`` a run reads or an ``assess``
    command writes: ``fluxit assess --name`` (``_assess_name``), else the
    name the pipeline gives that kind (:func:`assessment_named_by`), else
    ``default``."""
    if kind not in ASSESSMENT_FILES:
        raise ValueError(f"An assessment kind is one of {sorted(ASSESSMENT_FILES)}, not {kind!r}.")
    given = str((cfg or {}).get("_assess_name") or "").strip()
    return given or assessment_named_by(cfg, kind) or DEFAULT_ASSESSMENT_NAME


def assessment_path_of(cfg, store_dir, kind: str) -> Path:
    """Where the assessment of ``kind`` a config names lives in the store at
    ``store_dir``: its period (:func:`slot_seconds_of`), its name
    (:func:`assessment_name_of`)."""
    return Store(Path(str(store_dir))).assessment_file(
        slot_seconds_of(cfg), assessment_name_of(cfg, kind), kind)


def _period_seconds(slot_seconds) -> int:
    """An averaging period as the folder name the store keeps it under."""
    seconds = int(slot_seconds)
    if seconds <= 0 or seconds != slot_seconds:
        raise ValueError(f"An averaging period is a positive whole number of "
                         f"seconds, not {slot_seconds!r}.")
    return seconds


# -- named assessments ------------------------------------------------------

def read_assessment_record(folder: Path) -> dict:
    """A named assessment's record (``assessment.json``), {} when it has none."""
    try:
        doc = json.loads((Path(folder) / ASSESSMENT_RECORD_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def claim_assessment_name(folder: Path, name: object) -> None:
    """Refuse to write ``name`` into a folder another name already holds
    (two names that make the same key, ``a b`` and ``a_b``)."""
    held = read_assessment_record(folder).get("name")
    if held is not None and str(held) != str(name).strip():
        raise ValueError(f"The assessment name {str(name)!r} shares its folder "
                         f"{Path(folder).name!r} with the assessment {held!r}; "
                         "choose another name.")


def record_assessment(folder: Path, name: object, slot_seconds: int, kind: str, *,
                      settings: dict | None, reduction: dict | None,
                      made_by: str, run: str | None = None,
                      identity: dict | None = None) -> None:
    """Record one kind of a named assessment in the folder's
    ``assessment.json``: the name as given, the averaging period, who made
    it (``made_by``: :data:`MADE_AT_ONBOARDING`, :data:`MADE_BY_RUN` with
    the ``run`` that did, :data:`MADE_BY_USER`), and per kind its file, when
    it was made (UTC, ISO 8601), the settings it was made with (flat
    ``section.key`` strings), the reduction signature it read (what says
    whether it is current) and, for what a run fits, its ``identity``
    (``run._run_object_identity``: what a later run compares to reuse it,
    :func:`find_run_object`). A folder another maker holds is refused."""
    if kind not in ASSESSMENT_FILES:
        raise ValueError(f"An assessment kind is one of {sorted(ASSESSMENT_FILES)}, not {kind!r}.")
    if made_by not in (MADE_AT_ONBOARDING, MADE_BY_RUN, MADE_BY_USER):
        raise ValueError(f"An assessment is made at onboarding, by a run or by the user, "
                         f"not by {made_by!r}.")
    folder = Path(folder)
    claim_assessment_name(folder, name)
    doc = read_assessment_record(folder)
    held = doc.get("made_by")
    if held is not None and held != made_by:
        raise ValueError(f"The assessment {str(name)!r} was made {_made_words(held)}; "
                         f"what is made {_made_words(made_by)} is kept under another name.")
    kinds = doc.get("kinds") if isinstance(doc.get("kinds"), dict) else {}
    kinds[kind] = {
        "file": ASSESSMENT_FILES[kind],
        "made": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "settings": {str(k): str(v) for k, v in sorted((settings or {}).items())},
        "reduction": reduction or None,
        **({"identity": dict(identity)} if identity else {}),
    }
    doc = {"name": str(name).strip(), "slot_seconds": _period_seconds(slot_seconds),
           "made_by": made_by, **({"run": str(run)} if run else {}),
           "kinds": {k: kinds[k] for k in ASSESSMENT_FILES if k in kinds}}
    _write_json(folder / ASSESSMENT_RECORD_FILENAME, doc)


def _write_json(path: Path, doc) -> None:
    """``doc`` as indented JSON at ``path``, through a ``.tmp`` beside it."""
    atomic.write_text(path, json.dumps(doc, indent=2, sort_keys=False))


def _copy_beside(src: Path, dest: Path) -> None:
    """``src`` copied to ``dest`` (with its times, as ``shutil.copy2``),
    through a ``.tmp`` beside ``dest``."""
    with atomic.written_beside(dest) as tmp:
        shutil.copy2(src, tmp)


def _made_words(made_by: object) -> str:
    """``made_by`` in words: ``at onboarding``, ``by a run``, ``by the user``."""
    return {MADE_AT_ONBOARDING: "at onboarding", MADE_BY_RUN: "by a run",
            MADE_BY_USER: "by the user"}.get(str(made_by), f"by {made_by!r}")


@dataclass
class SavedAssessment:
    """One named assessment of a station over one averaging period.

    ``kinds`` holds, per kind present, ``file`` (the path), ``made``,
    ``settings``, ``reduction`` and ``current`` (made on the reduction the
    store holds for the period now). ``made`` is the latest kind's;
    ``current`` is every kind's. ``made_by`` says how it was made
    (``onboarding``, ``run``, ``user``; empty when its record does not say)
    and ``run`` which run made it."""

    name: str
    slot_seconds: int
    folder: Path
    kinds: dict[str, dict]
    made: str
    current: bool
    made_by: str = ""
    run: str | None = None


def saved_assessments(store: Store, slot_seconds: int | None = None) -> list[SavedAssessment]:
    """The named assessments the store holds, every period or one, sorted
    by period then name. A folder of the layout before fluxit-124
    (``ec/assessment/<project key>/``) is not one and is passed over."""
    def now_for(seconds: int):
        record = store.manifest.reduction_for(seconds)
        return (record.signature or None) if record is not None else None

    return _scan_assessments(store.assessment_dir, slot_seconds, now_for)


def _scan_assessments(root: Path, slot_seconds: int | None, now_for) -> list[SavedAssessment]:
    """The named assessments under ``root/<seconds>/<key>/``, every period
    or one; ``now_for(seconds)`` is the reduction signature a kind must
    have been made on to be current."""
    if slot_seconds is not None:
        periods = [Path(root) / str(_period_seconds(slot_seconds))]
    else:
        periods = sorted((p for p in Path(root).iterdir() if p.is_dir() and p.name.isdigit()),
                         key=lambda p: int(p.name)) if Path(root).is_dir() else []
    out: list[SavedAssessment] = []
    for pdir in periods:
        if not pdir.is_dir():
            continue
        seconds = int(pdir.name)
        now = now_for(seconds)
        for folder in sorted((p for p in pdir.iterdir() if p.is_dir()), key=lambda p: p.name):
            doc = read_assessment_record(folder)
            entries = doc.get("kinds") if isinstance(doc.get("kinds"), dict) else {}
            kinds = {}
            for kind, filename in ASSESSMENT_FILES.items():
                path = folder / filename
                if not path.is_file():
                    continue
                entry = entries.get(kind) if isinstance(entries.get(kind), dict) else {}
                kinds[kind] = {
                    "file": path,
                    "made": str(entry.get("made") or ""),
                    "settings": dict(entry.get("settings") or {}),
                    "reduction": entry.get("reduction") or None,
                    "current": now is not None and (entry.get("reduction") or None) == now,
                }
            if not kinds:
                continue
            out.append(SavedAssessment(
                name=str(doc.get("name") or folder.name), slot_seconds=seconds,
                folder=folder, kinds=kinds,
                made=max(k["made"] for k in kinds.values()),
                current=all(k["current"] for k in kinds.values()),
                made_by=str(doc.get("made_by") or ""),
                run=str(doc["run"]) if doc.get("run") else None))
    return out


def find_run_object(store: Store, slot_seconds: int, kind: str, identity: dict) -> str | None:
    """The name of an object an earlier run fitted (``made_by`` ``run``)
    whose ``kind`` has the recorded ``identity`` (:func:`record_assessment`)
    and whose file is still there, at the period ``slot_seconds``; the
    first made when several do, None when none does. A run uses it rather
    than fitting the same object again (fluxit-178)."""
    if not identity:
        return None
    pdir = store.assessment_dir / str(_period_seconds(slot_seconds))
    if not pdir.is_dir():
        return None
    found: list[tuple[str, str]] = []
    for folder in (p for p in pdir.iterdir() if p.is_dir()):
        doc = read_assessment_record(folder)
        entry = (doc.get("kinds") or {}).get(kind) if isinstance(doc.get("kinds"), dict) else None
        if (doc.get("made_by") == MADE_BY_RUN and isinstance(entry, dict)
                and entry.get("identity") == identity
                and (folder / ASSESSMENT_FILES[kind]).is_file()):
            found.append((str(entry.get("made") or ""), str(doc.get("name") or folder.name)))
    return min(found)[1] if found else None


# -- what a run used ----------------------------------------------------------

def run_objects_dir(output_path) -> Path:
    """The folder beside a run's output that keeps the fixed copies of the
    saved assessments the run used: ``objects/<run key>/`` in the output's
    folder, laid out as the store's (``<seconds>/<name key>/``) with
    :data:`RUN_OBJECTS_RECORD` at its top, which names the output.

    The run key is the output name's UTC stamp (``20261125T094457Z``, what
    ``${now}`` gives) when it carries one, else eight hex characters of its
    name's hash: never the output's whole name, which already carries the
    station's, so that a long root and station name stay inside Windows'
    path limit (fluxit-250, D14981)."""
    import hashlib

    output_path = Path(str(output_path))
    stamps = _RUN_STAMP.findall(output_path.name)
    key = stamps[0] if len(stamps) == 1 else \
        hashlib.sha1(output_path.name.encode("utf-8")).hexdigest()[:8]
    return output_path.parent / RUN_OBJECTS_FOLDER / key


def run_settings_copy_path(output_path, project_id: str) -> Path:
    """The copy of the project INI a run keeps beside its output, named by
    the output name's UTC stamp alone (``project__20261125T094457Z.ini``):
    the output's name carries the station's already (fluxit-250). An output
    named without a stamp gives ``project__<project id>__unknown_time.ini``."""
    output_path = Path(str(output_path))
    m = re.search(r"__(\d{8}T\d{6}Z)__", output_path.name)
    return output_path.parent / (
        f"project__{m.group(1)}.ini" if m else f"project__{project_id}__unknown_time.ini")


def keep_run_objects(output_path, used: list[dict], *, run: str | None,
                     store_reduction: dict | None) -> Path:
    """Copy every assessment a run used beside its output and name them.

    ``used`` holds per kind ``kind`` and ``path`` (the file the run reads),
    and ``name`` -- the saved assessment's, None for a file of the
    pipeline's own (``...assessment_path``/``...assessment_file``). Each is
    copied whole (the spectral one with its ensemble spectra) into
    :func:`run_objects_dir` under its period and name with its record, so
    that the copy reloads as the original did whatever later happens to the
    station's. The record :data:`RUN_OBJECTS_RECORD` names each: kind,
    name, how it was made (``onboarding``, ``run``, ``user``) and by which
    run, its settings, period, reduction, when, where it came from and
    where its copy is. ``store_reduction`` is the reduction the store held
    for the run (what each copy is current against). Returns the record."""
    from fluxit import path_limit

    root = run_objects_dir(output_path)
    # Each record is written through a ``.tmp`` beside it (_write_json).
    path_limit.check(atomic.tmp_path(root / RUN_OBJECTS_RECORD),
                     "the record of the assessments it uses")
    entries = []
    for item in used:
        kind, src = item["kind"], Path(str(item["path"]))
        folder_src = src.parent
        name = item.get("name")
        doc = read_assessment_record(folder_src) if name is not None else {}
        entry = (doc.get("kinds") or {}).get(kind) or {}
        try:
            file_doc = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"The {kind} assessment the run uses ({src}) cannot be read "
                             f"to keep with the run's output: {exc}") from exc
        seconds = int(doc.get("slot_seconds") or item.get("slot_seconds") or DEFAULT_SLOT_SECONDS)
        shown = str(name) if name is not None else src.name
        made_by = str(doc.get("made_by") or "") if name is not None else MADE_BY_USER
        dest = root / str(seconds) / assessment_key(shown if name is not None else f"file-{src.stem}")
        written = (dest / ASSESSMENT_FILES[kind], atomic.tmp_path(dest / ASSESSMENT_RECORD_FILENAME),
                   *([dest / "ensemble_spectra.parquet"] if kind == "spectral" else []))
        path_limit.check(dest, f"the copy of the {kind} assessment it uses", folder=True)
        for path in written:
            path_limit.check(path, f"the copy of the {kind} assessment it uses")
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / ASSESSMENT_FILES[kind])
        ensemble = folder_src / "ensemble_spectra.parquet"
        if kind == "spectral" and name is not None and ensemble.is_file():
            shutil.copy2(ensemble, dest / ensemble.name)
        kept = {
            "file": ASSESSMENT_FILES[kind],
            "made": str(entry.get("made") or ""),
            "settings": dict(entry.get("settings") or {}),
            "reduction": entry.get("reduction") or file_doc.get("reduction") or None,
            **({"identity": dict(entry["identity"])} if entry.get("identity") else {}),
        }
        record = read_assessment_record(dest) if (dest / ASSESSMENT_RECORD_FILENAME).is_file() else {}
        kinds = record.get("kinds") if isinstance(record.get("kinds"), dict) else {}
        kinds[kind] = kept
        _write_json(dest / ASSESSMENT_RECORD_FILENAME, {
            "name": shown, "slot_seconds": seconds, "made_by": made_by,
            **({"run": str(doc["run"])} if doc.get("run") else {}),
            "kinds": {k: kinds[k] for k in ASSESSMENT_FILES if k in kinds}})
        entries.append({
            "kind": kind, "name": shown, "made_by": made_by,
            "run": str(doc["run"]) if doc.get("run") else None,
            "slot_seconds": seconds, "settings": kept["settings"],
            "reduction": kept["reduction"], "made": kept["made"],
            "source": str(src), "copy": (dest / ASSESSMENT_FILES[kind]).relative_to(root).as_posix(),
        })
    record_path = root / RUN_OBJECTS_RECORD
    _write_json(record_path, {"output": Path(str(output_path)).name, "run": run,
                              "store_reduction": store_reduction or None, "objects": entries})
    return record_path


def read_run_objects(output_path) -> dict:
    """The record of the assessments a run used (:func:`keep_run_objects`);
    raises ``FileNotFoundError`` in words when the run kept none."""
    path = run_objects_dir(output_path) / RUN_OBJECTS_RECORD
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(
            f"The run whose output is {Path(str(output_path)).name!r} kept no saved "
            f"assessments beside it ({RUN_OBJECTS_FOLDER}/{path.parent.name} is missing): "
            "it used none.") from None
    return doc if isinstance(doc, dict) else {}


def run_saved_assessments(output_path) -> list[SavedAssessment]:
    """The copies a run kept of the assessments it used, as
    :func:`saved_assessments` lists a station's: each is current against
    the reduction the store held for the run."""
    doc = read_run_objects(output_path)
    return _scan_assessments(run_objects_dir(output_path), None,
                             lambda _seconds: doc.get("store_reduction") or None)


@dataclass
class ReductionRecord:
    """What one averaging period's reduction is (``Manifest.reductions``).

    ``signature`` is what its products are the output of
    (``reduce.reduction_signature``: the recipe and the slot length), written
    when a reduction of the period completes; ``reduced`` what each reduced
    slot was reduced *from* (its fingerprint, by the slot start as a string).
    """

    signature: dict = field(default_factory=dict)
    reduced: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"signature": self.signature, "reduced": self.reduced}

    @classmethod
    def from_dict(cls, data: dict) -> ReductionRecord:
        return cls(signature=dict(data.get("signature") or {}),
                   reduced=dict(data.get("reduced") or {}))


def _stabilize_numeric_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Cast integer columns to float64 so a column's stored parquet type is
    stable across slots and days.

    A raw measurement column is inferred as int64 when every value is a whole
    number, but as float64 the moment any value is missing (the -9999 sentinel
    becomes NaN, which only float can hold). That makes a column's dtype depend
    on its data, so two slots of the same variable can disagree and the daily
    ParquetWriter — which locks its schema to the first frame — rejects the
    second. Storing all numeric columns as float64 removes the ambiguity;
    integer diagnostics represent exactly in float64 and are read back the same.
    Non-numeric columns (datetime, string, bool) are left untouched.
    """
    int_cols = [c for c in df.columns
                if pd.api.types.is_integer_dtype(df[c].dtype)]
    if not int_cols:
        return df
    df = df.copy()
    for c in int_cols:
        df[c] = df[c].astype("float64")
    return df


# ──────────────────────────────────────────────────────────────────────
# The index: one entry per raw file, its chunks implicit
# ──────────────────────────────────────────────────────────────────────

def chunk_layout(start_utc: int, n_rows: int, sampling_hz: float,
                 period_end_utc: int) -> list[int]:
    """Rows per chunk for one raw file laid on the store's grid.

    Sample ``i`` of a file that starts at ``start_utc`` is at
    ``start_utc + i / sampling_hz``, and goes to the chunk holding that
    instant -- except that **a file never reaches past the end of its own
    period** (``period_end_utc``, the file-duration boundary after its start):
    whatever it holds beyond that stays in its last chunk.

    That exception is what makes the layout file-anchored, and it is
    deliberate. Loggers close files on a regular boundary, so a file that
    holds a few samples too many (42 % of US-Ona's hold 1-3) has not recorded
    the next period's first instants, and a file restarted mid-period ends at
    the boundary, not a file-duration after its start. Laying rows out by time
    alone would hand those samples to the next slot and change every flux
    computed from such a file; this way a slot made of one file's chunks is
    that file's rows, exactly, whatever its length. The approximation that is
    left -- a slot boundary falling *inside* a file that is not its nominal
    length -- needs per-sample time stamps to avoid, which the store does not
    hold.

    The first element is the chunk holding ``start_utc``; a zero is a chunk
    the file has no sample in, and has no row group.
    """
    if n_rows <= 0:
        return []
    if not (sampling_hz and sampling_hz > 0):
        raise ValueError("A sampling frequency is needed to lay a file on the "
                         "store's grid.")
    first = int(start_utc) // CHUNK_SECONDS
    last = max(first, (int(period_end_utc) - 1) // CHUNK_SECONDS)
    # Row index at which each later chunk begins: the first sample at or after
    # the chunk's start. The epsilon keeps 3000.0000000004 from becoming 3001.
    starts = (np.arange(first + 1, last + 1) * CHUNK_SECONDS - int(start_utc)) \
        * float(sampling_hz)
    bounds = np.concatenate(([0], np.ceil(starts - 1e-6), [n_rows]))
    bounds = np.clip(bounds, 0, n_rows).astype("int64")
    rows = np.diff(bounds).tolist()
    while rows and rows[-1] == 0:
        rows.pop()
    return rows


@dataclass
class FileEntry:
    """Where one raw file -- or one piece of a multi-period binary -- is held.

    A file's chunks are consecutive row groups of one daily parquet, so the
    index stays one entry per file and the chunks are implicit: indexing per
    chunk made the manifest, the metadata timeline and the drift check six
    times dearer for nothing (same evidence, section 2.6).
    """
    timestamp: int          # UTC epoch seconds of the file's first sample, as placed
    date_str: str           # YYYY-MM-DD (daily parquet filename stem)
    row_group: int          # the file's FIRST row group within the daily parquet
    n_rows: int             # rows in the file
    source_file: str        # original raw filename
    column_set: int = -1    # index into Manifest.column_sets; -1 = unrecorded
    # Rows per chunk, from the chunk holding ``timestamp`` (``chunk_layout``).
    # A zero is a chunk without samples and has no row group.
    chunk_rows: list[int] = field(default_factory=list)

    @property
    def first_chunk_utc(self) -> int:
        return int(self.timestamp) // CHUNK_SECONDS * CHUNK_SECONDS

    @property
    def end_utc(self) -> int:
        """End of the last chunk the file has samples in."""
        return self.first_chunk_utc + len(self.chunk_rows) * CHUNK_SECONDS

    @property
    def n_row_groups(self) -> int:
        return sum(1 for n in self.chunk_rows if n > 0)

    def row_groups_between(self, start_utc: int, end_utc: int) -> list[int]:
        """The file's row groups whose chunk starts in ``[start_utc, end_utc)``."""
        out = []
        group = self.row_group
        t = self.first_chunk_utc
        for n in self.chunk_rows:
            if n > 0:
                if start_utc <= t < end_utc:
                    out.append(group)
                group += 1
            t += CHUNK_SECONDS
        return out

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "date_str": self.date_str,
            "row_group": self.row_group,
            "n_rows": self.n_rows,
            "source_file": self.source_file,
            "column_set": self.column_set,
            "chunk_rows": list(self.chunk_rows),
        }

    @classmethod
    def from_dict(cls, d: dict) -> FileEntry:
        return cls(
            timestamp=d["timestamp"],
            date_str=d["date_str"],
            row_group=d["row_group"],
            n_rows=d["n_rows"],
            source_file=d["source_file"],
            column_set=d.get("column_set", -1),
            chunk_rows=[int(n) for n in d.get("chunk_rows", [])],
        )


# ──────────────────────────────────────────────────────────────────────
# Manifest
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Manifest:
    version: int = MANIFEST_VERSION
    created: str = ""
    source_raw_dir: str = ""
    onboarded_files: dict[str, str] = field(default_factory=dict)   # filename → sha1
    column_schema: list[str] = field(default_factory=list)          # superset VID columns
    file_index: list[FileEntry] = field(default_factory=list)       # one per raw file, by time
    # Distinct column sets seen across files, in first-seen order. A daily
    # parquet is padded to the store-wide superset schema, so a file read back
    # carries columns it never had (all-NaN). ``FileEntry.column_set``
    # indexes into this list, which is how a reader recovers the file's real
    # columns. Interned rather than stored per file because a project has one
    # set per acquisition profile -- typically one or two, against tens of
    # thousands of files.
    column_sets: list[list[str]] = field(default_factory=list)
    # ── Biomet stream ──
    # Symmetric with the EC fields above, one level down: biomet arrives as
    # whole-period files rather than one file per slot, so what is indexed is
    # the source files (for change detection) and the months written, not a
    # per-slot location. Biomet source files are hashed here rather than copied
    # into provenance/ -- they are the site's own published records, often
    # large, and re-fetching one is not this store's job.
    biomet_files: dict[str, str] = field(default_factory=dict)      # filename → sha1
    biomet_column_schema: list[str] = field(default_factory=list)
    biomet_months: list[str] = field(default_factory=list)          # YYYY-MM written
    biomet_units: dict[str, str] = field(default_factory=dict)      # column → unit
    # A retained source may have been read under an earlier metadata/layout
    # signature than the currently configured files. Re-adding it must still
    # detect that difference, even when its bytes have not changed.
    biomet_file_metadata: dict[str, str] = field(default_factory=dict)
    # ── Reduction state ──
    # One record per averaging period, by its length in seconds as a string
    # (JSON object keys are strings), each reduction under
    # ``ec/reduction/<seconds>/`` (``Store.reduction_dir_for``): two
    # pipelines of one station may average over different periods, and each
    # reads its own. A record holds what each already-reduced slot was
    # reduced *from* -- a fingerprint over the source file's hash, the slot's
    # resolved metadata and the reduction recipe; a slot whose fingerprint
    # still matches needs no work -- and the signature of what the products
    # are the output of (``reduce.reduction_signature``), which the spectral
    # assessment records and ``run`` compares. A store from before the
    # per-period layout (top-level ``reduced`` and ``reduction``) reads as
    # no reduction at all and is reduced again.
    reductions: dict[str, ReductionRecord] = field(default_factory=dict)
    # ── Onboarding ──
    # The recipe the store was onboarded with (ONBOARD_RECIPE_VERSION); a store
    # from before this field existed reads as 0.
    onboard_recipe: int = ONBOARD_RECIPE_VERSION
    # What the biomet stream's placement and units were resolved from: every
    # metadata state's UTC offset and biomet source units. A change rebuilds
    # the stream even when no biomet file moved.
    biomet_metadata: str = ""
    # The unit every trace-gas RATIO column holds (CO2 and H2O were always
    # mol/mol). Until 2026-10-19 the SI profile said nmol/mol for them, so a
    # store written before holds a TGA's methane a billion times too large
    # for the engine; a manifest without the field reads as that, and
    # ``Store.open`` refuses such a store when it holds such a column.
    ratio_unit: str = "mol/mol"
    # What the last EC onboarding assumed in placing its files -- an inferred
    # UTC offset, an undeclared time key -- as coded notes
    # (``fluxit.notes.Note.to_dict``, ``FileClock.assumption_notes``), for a
    # caller that reads the store after onboarding. A note, never a setting:
    # nothing reads it back. A store from before this field reads as [].
    onboard_notes: list[dict] = field(default_factory=list)
    # What the last reduction's plausibility checks found in the reduced
    # slots (``fluxit.plausibility``: an air temperature far from the
    # sonic's), as coded notes, rewritten by every ``reduce`` of any
    # averaging period: what they judge -- a sensor's days against the
    # sonic, the site's elevation -- is the station's, so one list serves
    # every period. A note, never a setting: nothing reads it back. A store
    # from before this field reads as [].
    reduce_notes: list[dict] = field(default_factory=list)

    def reduction_for(self, slot_seconds: int) -> ReductionRecord | None:
        """The record of the reduction over ``slot_seconds``, None when the
        store holds none for that averaging period."""
        return self.reductions.get(str(int(slot_seconds)))

    def ensure_reduction(self, slot_seconds: int) -> ReductionRecord:
        """The record of the reduction over ``slot_seconds``, made empty
        when there is none yet: for the reduction writing it."""
        return self.reductions.setdefault(str(int(slot_seconds)), ReductionRecord())

    def save(self, path: Path) -> None:
        data = {
            "version": self.version,
            "created": self.created,
            "source_raw_dir": self.source_raw_dir,
            "onboarded_files": self.onboarded_files,
            "column_schema": self.column_schema,
            "column_sets": self.column_sets,
            "file_index": [s.to_dict() for s in self.file_index],
            "biomet_files": self.biomet_files,
            "biomet_column_schema": self.biomet_column_schema,
            "biomet_months": self.biomet_months,
            "biomet_units": self.biomet_units,
            "biomet_file_metadata": self.biomet_file_metadata,
            "reductions": {k: r.to_dict() for k, r in sorted(
                self.reductions.items(), key=lambda kv: int(kv[0]))},
            "onboard_recipe": self.onboard_recipe,
            "biomet_metadata": self.biomet_metadata,
            "ratio_unit": self.ratio_unit,
            "onboard_notes": self.onboard_notes,
            "reduce_notes": self.reduce_notes,
        }
        # Every store read opens the manifest, and reduce saves it while a
        # UI reads: written beside itself and replaced, never truncated.
        atomic.write_text(path, json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> Manifest:
        data = json.loads(path.read_text(encoding="utf-8"))
        files = [FileEntry.from_dict(s) for s in data.get("file_index", [])]
        return cls(
            version=data.get("version", 1),
            created=data.get("created", ""),
            source_raw_dir=data.get("source_raw_dir", ""),
            onboarded_files=data.get("onboarded_files", {}),
            column_schema=data.get("column_schema", []),
            column_sets=[list(c) for c in data.get("column_sets", [])],
            file_index=files,
            biomet_files=data.get("biomet_files", {}),
            biomet_column_schema=data.get("biomet_column_schema", []),
            biomet_months=data.get("biomet_months", []),
            biomet_units=data.get("biomet_units", {}),
            biomet_file_metadata=data.get("biomet_file_metadata", {}),
            reductions={str(k): ReductionRecord.from_dict(v or {})
                        for k, v in (data.get("reductions") or {}).items()},
            onboard_recipe=int(data.get("onboard_recipe", 0)),
            biomet_metadata=data.get("biomet_metadata", ""),
            ratio_unit=str(data.get("ratio_unit") or "nmol/mol"),
            onboard_notes=list(data.get("onboard_notes") or []),
            reduce_notes=list(data.get("reduce_notes") or []),
        )

    def trace_gas_ratio_columns(self) -> list[str]:
        """The ratio columns of species other than CO2 and H2O in the schema:
        the ones ``ratio_unit`` is about."""
        from fluxit.columns import column_base
        from fluxit.variables_taxonomy import get_var_type
        return [c for c in self.column_schema
                if get_var_type(column_base(c)) == "gas_concentration"]

    def intern_columns(self, cols) -> int:
        """Return the index of ``cols`` in ``column_sets``, adding it if new."""
        key = sorted(cols)
        for i, existing in enumerate(self.column_sets):
            if existing == key:
                return i
        self.column_sets.append(key)
        return len(self.column_sets) - 1

    def _lookup(self) -> tuple[list[int], list[FileEntry], int]:
        """``(starts, entries, longest)`` sorted by time, rebuilt when the
        index is replaced or changes length. The lookups were scans over the
        whole index, once per slot: 1.4 ms each at ten site-years."""
        key = (id(self.file_index), len(self.file_index))
        if getattr(self, "_lookup_key", None) != key:
            entries = sorted(self.file_index, key=lambda e: e.timestamp)
            self._lookup_cache = (
                [e.first_chunk_utc for e in entries], entries,
                max((e.end_utc - e.first_chunk_utc for e in entries), default=0))
            self._lookup_key = key
        return self._lookup_cache

    def file_by_timestamp(self, ts: int) -> FileEntry | None:
        """The file placed exactly at ``ts``, or None."""
        import bisect
        starts, entries, _longest = self._lookup()
        chunk = int(ts) // CHUNK_SECONDS * CHUNK_SECONDS
        i = bisect.bisect_left(starts, chunk)
        while i < len(entries) and starts[i] == chunk:
            if entries[i].timestamp == ts:
                return entries[i]
            i += 1
        return None

    def files_overlapping(self, start_utc: int, end_utc: int) -> list[FileEntry]:
        """Files holding at least one chunk that starts in ``[start_utc,
        end_utc)``, in time order."""
        import bisect
        starts, entries, longest = self._lookup()
        lo = bisect.bisect_left(starts, int(start_utc) - longest)
        hi = bisect.bisect_left(starts, int(end_utc))
        return [e for e in entries[lo:hi]
                if e.end_utc > start_utc and e.row_groups_between(start_utc, end_utc)]


# ──────────────────────────────────────────────────────────────────────
# Open-handle cache
# ──────────────────────────────────────────────────────────────────────
#
# A daily parquet holds one row group per averaging interval (~48). Reading
# them one at a time through a fresh ``ParquetFile`` re-reads the footer and
# re-establishes buffers every time: measured at 0.44 s for a day's 46 row
# groups against 0.07 s when the file is opened once. Workers read a day's
# intervals consecutively, so a cache of one or two handles removes almost all
# of that.
#
# Keyed on (path, mtime_ns, size) rather than path alone: onboarding rewrites a
# daily file in place when a slot changes, and a handle cached across that write
# would serve the old contents. A rewritten file gets a different key and the
# stale handle is evicted and closed.

_HANDLE_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_HANDLE_CACHE_MAX = 2

# Stores opened for reading, by (root, manifest mtime_ns, manifest size): see
# ``Store.open_for_reading``.
_READ_STORES: dict = {}


def _open_parquet(path: Path):
    """An open ``ParquetFile`` for ``path``, cached per process."""
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    pf = _HANDLE_CACHE.get(key)
    if pf is not None:
        _HANDLE_CACHE.move_to_end(key)
        return pf
    try:
        # pre_buffer coalesces a call's column-chunk reads into few large ones.
        # A slot is six row groups, contiguous in the file, so on a cold file
        # cache this is the difference between +50 % and +8 % on the read
        # (docs/evidence/2026-09-21-five-minute-chunks-cost.md, section 2.4).
        pf = pq.ParquetFile(str(path), pre_buffer=True)
    except Exception as e:                       # noqa: BLE001 — caller sees empty
        logger.warning("Cannot open %s: %s", path.name, e)
        return None
    # Any handle for the same path under a different key is stale: the file was
    # rewritten. Drop it explicitly rather than waiting for LRU eviction.
    for k in [k for k in _HANDLE_CACHE if k[0] == str(path)]:
        _close_handle(_HANDLE_CACHE.pop(k))
    _HANDLE_CACHE[key] = pf
    while len(_HANDLE_CACHE) > _HANDLE_CACHE_MAX:
        _close_handle(_HANDLE_CACHE.popitem(last=False)[1])
    return pf


def _close_handle(pf) -> None:
    try:
        pf.close()
    except Exception:
        logger.debug("Could not close cached parquet handle", exc_info=True)


def close_open_handles() -> None:
    """Close and forget every cached handle.

    Windows will not let a file be replaced while a handle to it is open, so
    anything that rewrites a daily parquet in the same process must call this
    first.
    """
    while _HANDLE_CACHE:
        _close_handle(_HANDLE_CACHE.popitem()[1])


# ──────────────────────────────────────────────────────────────────────
# Store
# ──────────────────────────────────────────────────────────────────────

class Store:
    """Manages a ``.fluxit`` data store folder."""

    def __init__(self, root: Path):
        self.root = root
        self._manifest: Manifest | None = None

    @property
    def manifest_path(self) -> Path:
        return self.root / MANIFEST_FILENAME

    # ── EC subtree ────────────────────────────────────────────────────

    @property
    def ec_dir(self) -> Path:
        return self.root / EC_DIR

    @property
    def data_dir(self) -> Path:
        """EC high-frequency daily parquet."""
        return self.ec_dir / DATA_SUBDIR

    @property
    def metadata_timeline_path(self) -> Path:
        return self.ec_dir / METADATA_TIMELINE_FILENAME

    @property
    def reduction_root(self) -> Path:
        """``ec/reduction/``: one folder per averaging period below it
        (:meth:`reduction_dir_for`), nothing else."""
        return self.ec_dir / REDUCTION_SUBDIR

    def reduction_dir_for(self, slot_seconds: int) -> Path:
        """The processing-independent reduction of the high-frequency data
        over one averaging period: ``ec/reduction/<seconds>/``. Every
        product is per slot, so each period has its own; a pipeline reads
        the one of its ``[time] slot_minutes`` (:func:`slot_seconds_of`)."""
        return self.reduction_root / str(_period_seconds(slot_seconds))

    def legacy_reduction_paths(self) -> list[Path]:
        """What a reduction written before the per-period layout left
        directly in ``ec/reduction/`` (its summary and its spectra and
        correlations by month); nothing reads them."""
        root = self.reduction_root
        if not root.is_dir():
            return []
        return [p for p in sorted(root.iterdir()) if not p.name.isdigit()]

    @property
    def assessment_dir(self) -> Path:
        """``ec/assessment/``: one folder per averaging period below it
        (:meth:`assessment_period_dir`), and in each one folder per named
        assessment (:meth:`named_assessment_dir`). Assessments belong to the
        station: a pipeline only names the one it uses (fluxit-124)."""
        return self.ec_dir / ASSESSMENT_SUBDIR

    def assessment_period_dir(self, slot_seconds: int) -> Path:
        """``ec/assessment/<seconds>/``: the assessments made on the
        reduction over one averaging period."""
        return self.assessment_dir / str(_period_seconds(slot_seconds))

    def named_assessment_dir(self, slot_seconds: int, name: object) -> Path:
        """``ec/assessment/<seconds>/<assessment_key(name)>/``: one named
        assessment, holding up to one file per kind (:data:`ASSESSMENT_FILES`)
        and its record (``assessment.json``)."""
        return self.assessment_period_dir(slot_seconds) / assessment_key(name)

    def assessment_file(self, slot_seconds: int, name: object, kind: str) -> Path:
        """The file of one kind (``spectral``, ``planar_fit``, ``timelag``,
        ``changes``) in a named assessment over an averaging period."""
        if kind not in ASSESSMENT_FILES:
            raise ValueError(f"An assessment kind is one of {sorted(ASSESSMENT_FILES)}, "
                             f"not {kind!r}.")
        return self.named_assessment_dir(slot_seconds, name) / ASSESSMENT_FILES[kind]

    def spectral_assessment_path(self, slot_seconds: int,
                                 name: object = DEFAULT_ASSESSMENT_NAME) -> Path:
        """A spectral assessment (``fluxit assess spectral-attenuations``),
        its ensemble spectra beside it."""
        return self.assessment_file(slot_seconds, name, "spectral")

    def planar_fit_path_for(self, slot_seconds: int,
                            name: object = DEFAULT_ASSESSMENT_NAME) -> Path:
        """A planar-fit assessment (``fluxit assess planar-fit``)."""
        return self.assessment_file(slot_seconds, name, "planar_fit")

    def timelag_path_for(self, slot_seconds: int,
                         name: object = DEFAULT_ASSESSMENT_NAME) -> Path:
        """A time-lag assessment (``fluxit assess timelag``): lag statistics
        over the period's slots, made with its own ``optimized.*`` settings."""
        return self.assessment_file(slot_seconds, name, "timelag")

    def changes_path_for(self, slot_seconds: int,
                         name: object = DEFAULT_ASSESSMENT_NAME) -> Path:
        """A changes assessment (``fluxit assess changes``): the days on
        which a quantity of the record changed, proposed, applied to
        nothing; searched in the period's slots with its own settings."""
        return self.assessment_file(slot_seconds, name, "changes")

    @property
    def provenance_dir(self) -> Path:
        return self.ec_dir / PROVENANCE_SUBDIR

    # ── Biomet subtree (same shape) ───────────────────────────────────

    @property
    def biomet_dir(self) -> Path:
        return self.root / BIOMET_DIR

    @property
    def biomet_data_dir(self) -> Path:
        """Biomet at native cadence, harmonised only — no aggregation."""
        return self.biomet_dir / DATA_SUBDIR

    @property
    def biomet_metadata_timeline_path(self) -> Path:
        """Not written yet: biomet has no metadata stream of its own today."""
        return self.biomet_dir / METADATA_TIMELINE_FILENAME

    @property
    def biomet_provenance_dir(self) -> Path:
        """Ditto — the home for biomet metadata inputs when they exist."""
        return self.biomet_dir / PROVENANCE_SUBDIR

    @property
    def manifest(self) -> Manifest:
        if self._manifest is None:
            self._manifest = Manifest.load(self.manifest_path)
        return self._manifest

    def save_manifest(self) -> None:
        self.manifest.save(self.manifest_path)

    # ── Factory methods ───────────────────────────────────────────────

    @classmethod
    def create(cls, root: Path, source_raw_dir: Path,
               metadata_ini_path: Path | None = None,
               changes_path: Path | None = None) -> Store:
        """Create a new store with folder structure and manifest."""
        root.mkdir(parents=True, exist_ok=True)
        store = cls(root)
        for d in (store.data_dir, store.provenance_dir, store.biomet_data_dir):
            d.mkdir(parents=True, exist_ok=True)

        manifest = Manifest(
            created=datetime.now(UTC).isoformat(),
            source_raw_dir=str(source_raw_dir),
        )
        manifest.save(root / MANIFEST_FILENAME)

        # Copy provenance files — the human-authored metadata inputs. Raw EC
        # and biomet data files are NOT copied (they are data, often large);
        # they are tracked by hash in the manifest instead.
        for src in (metadata_ini_path, changes_path):
            if src and Path(src).exists():
                _copy_beside(Path(src), store.provenance_dir / Path(src).name)

        store._manifest = manifest
        logger.info("Created store at %s", root)
        return store

    def refresh_provenance(self, metadata_ini_path: Path | None = None,
                           changes_path: Path | None = None) -> None:
        """Re-copy the human-authored metadata inputs into ``provenance/``.

        These were copied once, at store creation, and then left to go stale:
        edit the metadata INI and the store's copy still showed the version the
        data was *first* onboarded under, which is the opposite of what a
        provenance directory is for. Re-copied on every onboard instead.
        """
        self.provenance_dir.mkdir(parents=True, exist_ok=True)
        for src in (metadata_ini_path, changes_path):
            if src and Path(src).exists():
                _copy_beside(Path(src), self.provenance_dir / Path(src).name)

    @classmethod
    def open(cls, root: Path) -> Store:
        """Open an existing store, validating the manifest."""
        manifest_path = root / MANIFEST_FILENAME
        if not manifest_path.exists():
            raise StoreMissing(f"No manifest found at {manifest_path}")
        store = cls(root)
        found = store.manifest.version
        if found > MANIFEST_VERSION:
            raise StoreRefusal(
                f"Store manifest version {found} is newer than supported "
                f"version {MANIFEST_VERSION}. Upgrade fluxit."
            )
        if found < MANIFEST_VERSION:
            # Refuse rather than guess. Version 3 moved every path under ec/
            # and biomet/, so an older store's files are not where this code
            # looks; version 4 added the per-slot column set, without which a
            # reduction reads phantom all-NaN columns as real ones. Either way
            # the failure is silent — nothing found, or a partial result — so
            # it is worth an exception. There is no migration: re-onboarding is
            # cheap relative to being wrong.
            # Onboarding opens the store before it writes, so it refuses an
            # old one the same way: the only way out is to remove it, and
            # the message has to say so (REPORT-001, finding 5).
            raise StoreRefusal(
                f"Store at {root} was written by an older fluxit "
                f"(manifest version {found}, this build expects {MANIFEST_VERSION}). "
                f"Both the layout and the slot index have changed since, and "
                f"there is no migration: delete the store directory {root} "
                f"and run `fluxit onboard` again. Onboarding does not rebuild "
                f"an old store in place; it refuses it like this until it is gone."
            )
        stale = (store.manifest.trace_gas_ratio_columns()
                 if store.manifest.ratio_unit != "mol/mol" else [])
        if stale:
            raise StoreRefusal(
                f"Store at {root} holds {', '.join(stale)} in "
                f"{store.manifest.ratio_unit}: it was onboarded before "
                "2026-10-19, when a trace gas's ratio was stored a billion "
                "times too large for the engine (units_profiles.py). Delete "
                "the store directory and run `fluxit onboard` again."
            )
        logger.info("Opened store at %s (%d files onboarded)",
                     root, len(store.manifest.onboarded_files))
        return store

    @classmethod
    def open_for_reading(cls, root: Path) -> Store:
        """An open store for the per-slot read path, parsed once per process.

        ``Store.open`` parses ``manifest.json`` every time, and the slot loader
        called it for every slot: 25.7 ms a slot on a one-year record against
        0.8 ms to read the slot's data, 37 % of a ``process`` run
        (docs/evidence/2026-09-21-five-minute-chunks-cost.md, section 3). The
        cost per slot grows with the record, so the total grew with its square.

        Keyed on the manifest's (path, mtime_ns, size), as the parquet handles
        above are: a store rewritten between two runs of one process is opened
        afresh. Read-only by contract -- anything that changes the manifest
        goes through ``open`` and owns its own copy, so a writer's in-memory
        edits never show through here before they are on disk.
        """
        root = Path(root)
        st = (root / MANIFEST_FILENAME).stat()
        key = (str(root), st.st_mtime_ns, st.st_size)
        hit = _READ_STORES.get(key)
        if hit is None:
            _READ_STORES.clear()                  # one store per process is the case
            hit = _READ_STORES[key] = cls.open(root)   # parses the manifest
        return hit

    @classmethod
    def open_or_create(cls, root: Path, source_raw_dir: Path,
                       metadata_ini_path: Path | None = None,
                       changes_path: Path | None = None) -> Store:
        """Open existing store or create a new one."""
        if (root / MANIFEST_FILENAME).exists():
            return cls.open(root)
        return cls.create(root, source_raw_dir, metadata_ini_path, changes_path)

    # ── Daily parquet I/O ─────────────────────────────────────────────

    def daily_parquet_path(self, date_str: str) -> Path:
        """Path to a daily parquet file: data/YYYY-MM-DD.parquet"""
        return self.data_dir / f"{date_str}.parquet"

    def write_daily_parquet(self, date_str: str,
                            frames: list[pd.DataFrame],
                            layouts: list[list[int]] | None = None) -> None:
        """Write a daily parquet: each file's frame as its chunks, one row
        group per chunk that holds samples.

        ``layouts[i]`` is the rows per chunk of ``frames[i]`` (``chunk_layout``)
        and must add up to the frame; without layouts each frame is one row
        group. A frame becomes one Arrow table and its
        chunks are zero-copy slices of it, so cutting costs a row group's
        bookkeeping and not a conversion per chunk.

        All frames must have the same column schema (use pad_to_schema
        before calling).

        A column's *dtype* is pinned to float64 for all numeric columns, so it
        can't flip between int64 and float64 across files/days depending on
        whether the missing-value sentinel (-9999 → NaN) made that file's
        column all-null. Without this, a raw file with e.g. ``GA_DIAG=-9999``
        throughout infers float64 while other files infer int64, and the
        single-schema ParquetWriter rejects the second frame.
        """
        if layouts is None:
            layouts = [[len(df)] for df in frames]
        if len(layouts) != len(frames):
            raise ValueError("One chunk layout is needed per frame.")
        for df, layout in zip(frames, layouts):
            if sum(layout) != len(df):
                raise ValueError(
                    f"A chunk layout of {sum(layout)} rows for a frame of {len(df)}.")
        path = self.daily_parquet_path(date_str)
        # Windows refuses to replace a file that this process still holds open,
        # and a handle cached from an earlier read would serve the pre-write
        # contents afterwards. Drop them before touching the path.
        close_open_handles()
        writer = None
        schema = None
        n_groups = 0
        # Written beside itself and replaced whole (atomic.py): a reader in
        # another process sees the old day or the new one.
        tmp = atomic.tmp_path(path)
        try:
            for df, layout in zip(frames, layouts):
                table = pa.Table.from_pandas(_stabilize_numeric_dtypes(df),
                                             preserve_index=False)
                if writer is None:
                    schema = table.schema
                    writer = pq.ParquetWriter(str(tmp), schema,
                                              compression="zstd")
                elif not table.schema.equals(schema):
                    # Reconcile any residual mismatch (e.g. an all-null column
                    # inferred as a different type) against the pinned schema.
                    table = table.cast(schema)
                offset = 0
                for n in layout:
                    if n > 0:
                        # row_group_size pinned: the index counts row groups, and
                        # pyarrow would split a chunk of more than 2**20 rows.
                        writer.write_table(table.slice(offset, n), row_group_size=n)
                        n_groups += 1
                    offset += n
            if writer is not None:
                writer.close()
        except BaseException:
            try:
                if writer is not None:
                    writer.close()
            finally:
                tmp.unlink(missing_ok=True)
            raise
        if writer is not None:
            atomic.replace(tmp, path)
        logger.debug("Wrote daily parquet %s (%d files, %d row groups)",
                     path.name, len(frames), n_groups)

    def read_day_files(self, entries: list[FileEntry]) -> list[pd.DataFrame]:
        """Read back the frame of each of a day's files, given their entries.

        Opens the file once and closes it before returning, so the caller can
        overwrite the same path immediately afterwards — which is exactly what
        a partial re-onboard of that day does.
        """
        if not entries:
            return []
        path = self.daily_parquet_path(entries[0].date_str)
        if not path.exists():
            return []
        pf = pq.ParquetFile(path)
        try:
            have = pf.metadata.num_row_groups
            out = []
            for e in entries:
                groups = list(range(e.row_group, e.row_group + e.n_row_groups))
                if not groups or groups[-1] >= have:
                    out.append(None)
                    continue
                out.append(pf.read_row_groups(groups).to_pandas())
            return out
        finally:
            pf.close()
            # The caller is about to overwrite this path; a cached handle would
            # both block the replace on Windows and serve stale rows after it.
            close_open_handles()

    def merge_day(self, date_str: str,
                  new_frames: list[pd.DataFrame],
                  new_entries: list[FileEntry],
                  ) -> tuple[list[pd.DataFrame], list[FileEntry]]:
        """Combine a day already in the store with newly onboarded files of it.

        A daily parquet is written whole — ``ParquetWriter`` opens the path and
        replaces it — while the unit of change is a single file. Re-onboarding
        one changed file therefore used to rewrite its day from that file alone,
        silently destroying the other 47, and append a duplicate index entry
        pointing at a row group that no longer existed. Reading the untouched
        files afterwards returned the *replacement* file's data with no error
        at all.

        So a day is rebuilt from everything it should contain: the files already
        in the store, read back from the store rather than re-parsed from raw,
        with the new files overlaid on matching timestamps. Row groups are
        reassigned in timestamp order -- a file's chunks stay consecutive -- and
        the caller replaces the day's index entries rather than extending them.
        A stored file keeps the chunk layout it was given when it was onboarded.
        """
        merged: dict[int, tuple[pd.DataFrame, FileEntry]] = {}

        prior = sorted((s for s in self.manifest.file_index
                        if s.date_str == date_str),
                       key=lambda s: s.row_group)
        if prior:
            stored = self.read_day_files(prior)
            lost = [e.source_file for e, f in zip(prior, stored) if f is None]
            if lost or len(stored) != len(prior):
                logger.warning(
                    "Store inconsistency for %s: %d of its %d indexed file(s) are "
                    "not in the daily parquet (%s). Keeping the rest.",
                    date_str, len(lost) + len(prior) - len(stored), len(prior),
                    ", ".join(lost[:3]))
            for entry, frame in zip(prior, stored):
                if frame is not None:
                    merged[entry.timestamp] = (frame, entry)

        replaced: list[tuple[str, str]] = []
        for frame, entry in zip(new_frames, new_entries):
            before = merged.get(entry.timestamp)
            if before is not None and before[1].source_file != entry.source_file:
                replaced.append((before[1].source_file, entry.source_file))
            merged[entry.timestamp] = (frame, entry)
        if replaced:
            # Two raw files for one piece: a half hour retrieved twice under
            # two names, or two partial files sharing a piece. The store
            # holds one file per piece, so one replaces the other; say which.
            logger.warning(
                "%s: %d piece(s) come from more than one raw file; the store "
                "keeps one file per piece, so the later one replaces the "
                "earlier: %s.", date_str, len(replaced),
                "; ".join(f"'{new}' replaces '{old}'" for old, new in replaced[:3]))

        ordered = [merged[ts] for ts in sorted(merged)]
        frames = [f for f, _ in ordered]
        entries = []
        group = 0
        for f, e in ordered:
            entries.append(FileEntry(
                timestamp=e.timestamp, date_str=date_str, row_group=group,
                n_rows=len(f), source_file=e.source_file,
                column_set=e.column_set, chunk_rows=list(e.chunk_rows)))
            group += entries[-1].n_row_groups
        return frames, entries

    def replace_day_entries(self, date_str: str,
                            entries: list[FileEntry]) -> None:
        """Swap in a day's index entries, dropping any it already had."""
        self.manifest.file_index = [
            s for s in self.manifest.file_index if s.date_str != date_str
        ] + list(entries)

    def _read_row_groups(self, date_str: str, groups: list[int]) -> pd.DataFrame:
        """Consecutive or not, one call: a read per row group and a concat cost
        3-4 times as much (docs/evidence/2026-09-21-five-minute-chunks-cost.md,
        section 2.4). The handle is cached per process (``_open_parquet``)."""
        path = self.daily_parquet_path(date_str)
        if not groups or not path.exists():
            return pd.DataFrame()
        pf = _open_parquet(path)
        if pf is None:
            return pd.DataFrame()
        if max(groups) >= pf.metadata.num_row_groups:
            logger.warning("Row group %d out of range in %s", max(groups), path.name)
            return pd.DataFrame()
        return pf.read_row_groups(groups).to_pandas()

    def read_row_group(self, date_str: str, row_group: int) -> pd.DataFrame:
        """One row group -- one chunk -- of a daily parquet."""
        return self._read_row_groups(date_str, [row_group])

    def read_file(self, entry: FileEntry) -> pd.DataFrame:
        """One raw file's rows, exactly as onboarding formatted them."""
        return self._read_row_groups(
            entry.date_str,
            list(range(entry.row_group, entry.row_group + entry.n_row_groups)))

    def file_columns(self, entry: FileEntry) -> list[str] | None:
        """The columns this raw file actually had, or None if unrecorded.

        A file read back from a daily parquet is padded to the store-wide
        schema, so it can carry all-NaN columns that never existed in it -- a
        site that gained a CH4 analyser mid-record gives every earlier file a
        phantom CH4 column. Anything deriving per-column results from the store
        should restrict to this.
        """
        i = entry.column_set
        if i < 0 or i >= len(self.manifest.column_sets):
            return None
        return list(self.manifest.column_sets[i])

    def read_file_as_stored(self, entry: FileEntry) -> pd.DataFrame:
        """A file restricted to the columns it actually had: what the reader
        produced at onboarding time. The full padded frame when the column set
        was not recorded."""
        df = self.read_file(entry)
        cols = self.file_columns(entry)
        if cols is None or df.empty:
            return df
        keep = [c for c in df.columns if c in set(cols)]
        return df[keep]

    # ── Slots ─────────────────────────────────────────────────────────
    #
    # A slot is the flux averaging period, a processing choice, and the store
    # knows nothing of it but this: the chunks that start inside it. Which
    # files they came from does not matter to the read -- a slot of one file,
    # of two half-hour files, of a file and the one restarted after it, or of
    # a twelfth of a daily file are all the same read.

    def slot_files(self, start_utc: int, slot_seconds: int) -> list[FileEntry]:
        """The files with samples in the slot, in time order."""
        return self.manifest.files_overlapping(int(start_utc),
                                               int(start_utc) + int(slot_seconds))

    def read_slot(self, start_utc: int, slot_seconds: int) -> pd.DataFrame:
        """Every sample of the chunks that start in ``[start_utc, start_utc +
        slot_seconds)``, in time order; empty when there is none."""
        start, end = int(start_utc), int(start_utc) + int(slot_seconds)
        by_day: dict[str, list[int]] = {}
        for e in self.manifest.files_overlapping(start, end):
            by_day.setdefault(e.date_str, []).extend(e.row_groups_between(start, end))
        frames = [f for f in (self._read_row_groups(day, groups)
                              for day, groups in by_day.items()) if not f.empty]
        if not frames:
            return pd.DataFrame()
        return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)

    def slot_columns(self, start_utc: int, slot_seconds: int) -> list[str] | None:
        """The columns the slot's files actually had between them, or None when
        any of them did not record its own."""
        cols: set[str] = set()
        for e in self.slot_files(start_utc, slot_seconds):
            own = self.file_columns(e)
            if own is None:
                return None
            cols.update(own)
        return sorted(cols)

    def read_slot_as_stored(self, start_utc: int, slot_seconds: int) -> pd.DataFrame:
        """A slot restricted to the columns its files actually had."""
        df = self.read_slot(start_utc, slot_seconds)
        cols = self.slot_columns(start_utc, slot_seconds)
        if cols is None or df.empty:
            return df
        keep = [c for c in df.columns if c in set(cols)]
        return df[keep]

    def read_slot_columns(self, start_utc: int, slot_seconds: int, columns) -> pd.DataFrame:
        """Projected stored chunks, preserving placement and row order."""
        start, end = int(start_utc), int(start_utc) + int(slot_seconds)
        by_day = {}
        for entry in self.manifest.files_overlapping(start, end):
            by_day.setdefault(entry.date_str, []).extend(entry.row_groups_between(start, end))
        frames = []
        for day, groups in by_day.items():
            reader = _open_parquet(self.daily_parquet_path(day))
            if reader is None or not groups:
                continue
            present = [c for c in columns if c in reader.schema_arrow.names]
            if present:
                frames.append(reader.read_row_groups(groups, columns=present).to_pandas())
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def read_daily_parquet(self, date_str: str) -> pa.Table | None:
        """Read a full daily parquet, or None if it doesn't exist."""
        path = self.daily_parquet_path(date_str)
        if not path.exists():
            return None
        return pq.read_table(str(path))

    # ── Metadata timeline ─────────────────────────────────────────────

    # ── Biomet I/O ────────────────────────────────────────────────────
    #
    # Biomet is stored at its **native cadence**, whatever that is: an ICOS L2
    # Meteo file is half-hourly, the biomet embedded in a .ghg archive is one
    # row per minute, and neither is the flux slot. Aggregating to slots is a
    # *use* of the data -- it depends on ``time.slot_minutes``, a processing
    # setting -- so it happens downstream, not here.
    #
    # Monthly files rather than the EC stream's daily ones: biomet is three to
    # four orders of magnitude smaller per unit time, so a daily split would
    # trade a useful seek granularity for several hundred files of a few tens
    # of kB each. A month is still small enough to read whole.

    def biomet_month_path(self, month_str: str) -> Path:
        """Path to a monthly biomet parquet: biomet/data/YYYY-MM.parquet"""
        return self.biomet_data_dir / f"{month_str}.parquet"

    def write_biomet_month(self, month_str: str, df: pd.DataFrame) -> None:
        """Write one month of biomet, replacing whatever was there."""
        with atomic.written_beside(self.biomet_month_path(month_str)) as tmp:
            df.to_parquet(str(tmp), engine="pyarrow", compression="zstd", index=False)
        logger.debug("Wrote biomet month %s (%d rows)", month_str, len(df))

    def read_biomet_month(self, month_str: str) -> pd.DataFrame:
        """Read one month of biomet, or an empty frame if absent."""
        path = self.biomet_month_path(month_str)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(str(path))

    def biomet_months_present(self) -> list[str]:
        """Months actually on disk, sorted -- not what the manifest claims."""
        if not self.biomet_data_dir.exists():
            return []
        return sorted(p.stem for p in self.biomet_data_dir.glob("*.parquet"))

    def read_biomet(self, months: list[str] | None = None, *, progress=None) -> pd.DataFrame:
        """Read biomet across months, concatenated and ordered by start time.

        ``months`` selects a subset (``YYYY-MM`` strings); the default reads
        everything the store holds. ``progress(done, total)``, if given, is
        told 0 of the months to read first and then each month as it is read.
        """
        want = sorted(months if months is not None else self.biomet_months_present())
        if progress is not None:
            progress(0, len(want))
        frames = []
        for done, month in enumerate(want, 1):
            frame = self.read_biomet_month(month)
            if not frame.empty:
                frames.append(frame)
            if progress is not None:
                progress(done, len(want))
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        if BIOMET_TS_START in out.columns:
            out = out.sort_values(BIOMET_TS_START).reset_index(drop=True)
        return out

    def has_biomet(self) -> bool:
        return bool(self.biomet_months_present())

    def write_metadata_timeline(self, df: pd.DataFrame) -> None:
        """Write the metadata timeline: one row per slot, every resolved key.

        Columns whose values mix text and numbers across slots are stored as
        JSON text (``slot_metadata.encode_timeline``) and listed in the
        file's schema metadata, so the timeline reads back exactly.
        """
        from fluxit.slot_metadata import JSON_COLUMNS_KEY, encode_timeline

        encoded, json_columns = encode_timeline(df)
        table = pa.Table.from_pandas(encoded, preserve_index=False)
        meta = dict(table.schema.metadata or {})
        meta[JSON_COLUMNS_KEY] = json.dumps(json_columns).encode("utf-8")
        table = table.replace_schema_metadata(meta)
        with atomic.written_beside(self.metadata_timeline_path) as tmp:
            pq.write_table(table, str(tmp), compression="zstd")
        logger.debug("Wrote metadata timeline (%d rows)", len(df))

    def read_metadata_timeline(self) -> pd.DataFrame | None:
        """Read the metadata timeline, or None if it doesn't exist."""
        from fluxit.slot_metadata import JSON_COLUMNS_KEY, decode_timeline

        if not self.metadata_timeline_path.exists():
            return None
        table = pq.read_table(str(self.metadata_timeline_path))
        raw = (table.schema.metadata or {}).get(JSON_COLUMNS_KEY)
        json_columns = json.loads(raw.decode("utf-8")) if raw else []
        return decode_timeline(table.to_pandas(), json_columns)

    def metadata_at(self, timestamp_utc: int) -> dict[str, Any]:
        """The flat metadata a timestamp is read under: its slot's, else the
        preceding slot's (``slot_metadata.SlotMetadata.flat_at``). Empty when
        the store holds no timeline."""
        from fluxit.slot_metadata import SlotMetadata

        sm = SlotMetadata.from_store(self)
        return sm.flat_at(timestamp_utc) if len(sm) else {}

    # ── Queries ───────────────────────────────────────────────────────

    def list_dates(self) -> list[str]:
        """List available daily parquet dates (sorted)."""
        if not self.data_dir.exists():
            return []
        return sorted(p.stem for p in self.data_dir.glob("*.parquet"))

    def onboarded_files(self) -> dict[str, str]:
        """Return filename → sha1 hash of all onboarded files."""
        return dict(self.manifest.onboarded_files)

    def time_range(self) -> tuple[int, int] | None:
        """``(start of the first chunk, start of the last chunk)`` that hold
        samples, or None. The slots of any length that contain data are those
        from the one holding the first to the one holding the second."""
        idx = self.manifest.file_index
        if not idx:
            return None
        return (min(e.first_chunk_utc for e in idx),
                max(e.end_utc for e in idx) - CHUNK_SECONDS)

    # ── Schema helpers ────────────────────────────────────────────────

    @staticmethod
    def pad_to_schema(df: pd.DataFrame, schema: list[str]) -> pd.DataFrame:
        """Pad DataFrame with NaN columns to match the superset schema."""
        for col in schema:
            if col not in df.columns:
                df[col] = np.nan
        ordered = [c for c in schema if c in df.columns]
        extra = [c for c in df.columns if c not in schema]
        return df[ordered + extra]

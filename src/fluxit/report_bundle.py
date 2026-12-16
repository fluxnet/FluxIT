"""A report bundle: what a report on FluxIT needs, for a station and a period.

A beta tester who reports a bug in FluxIT seldom knows what went wrong or
where, and a bug often shows only in one station's data. The bundle carries
by default what the view on screen was computed from, for the period shown
(DESIGN.md D45):

- ``config/`` -- the project INI the command was given, the copy of it the
  run kept beside its output, and the metadata files it names;
- ``run/`` -- the run's output rows for the period (the output's own format
  and name), its unit table, the fixed copies of the assessments it used
  (``objects/``) and the logs the caller kept (FluxIT logs to stderr);
- ``store/`` -- the station's store cut to the period **in the store's own
  format**: the manifest indexing only the period's files, the per-slot
  products of every averaging period (summary, spectra, cospectra,
  correlations, the process cache) for the period's slots, the biomet
  records overlapping it, and the station-wide pieces whole (metadata
  timeline, provenance, assessments). It opens as a station's store and
  reads the same per-slot products as the source for the period. It holds
  no high-frequency data: that is the raw files' job;
- ``raw/`` -- only on request: the raw files of named slots
  (``--raw-slots``), or every raw file of the station (``--all-raw``).

``bundle.json`` beside them says what the bundle is: FluxIT's version and
commit, the command line, the period in local standard time and UTC, the
size of each part, and every raw file the period's slots came from, with its
size, the hash onboarding recorded and whether it was copied.

It reads the station and writes only the bundle's folder, which must be new
or empty and outside the store, the run's output folder and the raw
sources. ``--dry-run`` writes nothing: it builds the small parts in a
temporary folder to measure them and prints the manifest the bundle would
have.

Usage::

    python -m fluxit.report_bundle --project-settings <project.ini>
        --start "2025-04-05 00:00" --end "2025-04-06 00:00"
        [--store <store>] [--output <the run's output file>] [--log <file> ...]
        [--raw-slots "2025-04-05 12:00" "2025-04-05 12:30" | --all-raw]
        (--out <new folder> | --dry-run)

The period and the slots are in local standard time, as ``[project]
start_date`` / ``end_date`` and ``TIMESTAMP_START`` are: a slot belongs to
the period when it starts at or after ``--start`` and ends at or before
``--end``; a named slot is its start.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fluxit.config import load_project_settings, raw_data_entries, resolve_cfg_path
from fluxit.io import fast_file_hash, find_source_files
from fluxit.output_units import units_path
from fluxit.store import (
    ASSESSMENT_SUBDIR,
    BIOMET_TS_END,
    BIOMET_TS_START,
    DATA_SUBDIR,
    DEFAULT_PROJECT_ID,
    EC_DIR,
    MANIFEST_FILENAME,
    REDUCTION_SUBDIR,
    Manifest,
    Store,
    run_objects_dir,
    run_settings_copy_path,
    slot_seconds_of,
)
from fluxit.timeline import local_standard_to_utc_epoch, utc_epoch_to_local_standard

logger = logging.getLogger("fluxit")

#: Bumped when the bundle's layout or ``bundle.json`` changes meaning.
BUNDLE_VERSION = 1
BUNDLE_FILENAME = "bundle.json"
CONFIG_PART = "config"
RUN_PART = "run"
STORE_PART = "store"
RAW_PART = "raw"
#: The per-slot process cache under ``ec/`` (``fluxit.reuse``): one JSON per
#: slot start, by its UTC epoch.
CACHE_SUBDIR = "cache"
#: The metadata files a project INI names, copied into ``config/``.
_METADATA_KEYS = ("metadata.base_file", "metadata.changes.path", "metadata.types_file")
_SLOT_FILE = re.compile(r"^\d+\.json$")


class BundleRefusal(Exception):
    """A bundle that cannot be made as asked; the message says why."""


@dataclass
class Station:
    """What a bundle is made from: the settings, the store, the run."""

    settings: Path
    cfg: dict
    store_root: Path
    output: Path | None
    slot_seconds: int
    notes: list[str] = field(default_factory=list)

    @property
    def project_id(self) -> str:
        return str(self.cfg.get("project.id") or DEFAULT_PROJECT_ID)


# ── The station ─────────────────────────────────────────────────────────

def _settings(path: Path) -> dict:
    if not path.is_file():
        raise BundleRefusal(f"The project settings {path} do not exist.")
    cfg = load_project_settings(str(path))
    cfg["__ini_path__"] = str(path.resolve())
    return cfg


def _sources(cfg: dict, key: str) -> list[Path]:
    """The paths a settings key lists one per line, resolved as the run
    resolves them (relative to the project INI's folder)."""
    out = []
    for entry in raw_data_entries(cfg.get(key)):
        p = resolve_cfg_path({**cfg, key: entry}, key)
        if p is not None:
            out.append(Path(p))
    return out


def _store_of(cfg: dict) -> Path | None:
    store = resolve_cfg_path(cfg, "io.store_dir")
    if store is not None:
        return Path(store)
    sources = _sources(cfg, "io.raw_data_dir")
    if len(sources) == 1:
        return sources[0].parent / f"{sources[0].name}.fluxit"
    return None


def _output_of(cfg: dict) -> Path | None:
    """The run's output the settings name: the file the pattern gives, or
    the newest match when the pattern carries ``${now}``."""
    out_dir = resolve_cfg_path(cfg, "io.output_dir")
    if out_dir is None or not Path(out_dir).is_dir():
        return None
    pattern = str(cfg.get("output.dynamic_filename_pattern", "fluxit__${id}__output.csv"))
    pattern = pattern.replace("${id}", str(cfg.get("project.id", DEFAULT_PROJECT_ID)))
    if "${now" not in pattern:
        path = Path(out_dir) / pattern
        return path if path.is_file() else None
    glob = re.sub(r"\$\{now(:[^}]*)?\}", "*", pattern)
    found = [p for p in Path(out_dir).glob(glob) if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def station(settings: Path, store: Path | None = None,
            output: Path | None = None) -> Station:
    """The station a bundle is made from. ``store`` and ``output`` default to
    what the settings name; the store must exist, the output need not (a
    station not yet processed has none)."""
    settings = Path(settings)
    cfg = _settings(settings)
    notes: list[str] = []
    root = Path(store) if store is not None else _store_of(cfg)
    if root is None:
        raise BundleRefusal(f"{settings} names no store ([io] store_dir) and has several "
                            "raw sources: give --store.")
    if not (root / MANIFEST_FILENAME).is_file():
        raise BundleRefusal(f"No store at {root}: it holds no {MANIFEST_FILENAME}.")
    if output is not None:
        output = Path(output)
        if not output.is_file():
            raise BundleRefusal(f"The run's output {output} does not exist.")
    else:
        output = _output_of(cfg)
        if output is None:
            notes.append("No run output was found where the settings put it: the bundle "
                         "carries no output rows.")
    return Station(settings, cfg, root, output, slot_seconds_of(cfg), notes)


# ── The period ──────────────────────────────────────────────────────────

def parse_local(text: str) -> datetime:
    """A local standard time as ``[project] start_date`` takes it
    (``2025-04-05 00:00``, ``2025-04-05``) or as ``TIMESTAMP_START`` is
    written (``202504050000``)."""
    s = str(text).strip()
    # Naive on purpose: local standard time, placed in UTC by the station's offset.
    stamp = lambda v: datetime.strptime(v, "%Y%m%d%H%M")  # noqa: DTZ007
    for parse in (datetime.fromisoformat, stamp):
        try:
            value = parse(s)
        except ValueError:
            continue
        if value.tzinfo is not None:
            raise BundleRefusal(f"{text!r}: a time here is local standard time, with no "
                                "zone or offset.")
        return value
    raise BundleRefusal(f"{text!r} is not a time (YYYY-MM-DD HH:MM or YYYYMMDDHHMM).")


def _offset_at(store: Store, cfg: dict):
    """``ts -> UTC offset`` from the store's metadata timeline, as the
    run's slots are labelled."""
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.timeline import _resolve_utc_offset

    md = SlotMetadata.from_store(store)
    cache: dict[int, timedelta] = {}

    def offset_at(ts: int | None) -> timedelta:
        if not len(md):
            return _resolve_utc_offset({}, cfg)
        i = 0 if ts is None else md.state_index_at(int(ts))
        if i not in cache:
            cache[i] = _resolve_utc_offset(md.state(i), cfg)
        return cache[i]

    return offset_at


def to_utc(local: datetime, offset_at) -> int:
    """A local standard time as UTC epoch seconds, in the offset in force
    at that time."""
    guess = local_standard_to_utc_epoch(local, offset_at(None))
    return local_standard_to_utc_epoch(local, offset_at(guess))


def _offset_words(offset: timedelta) -> str:
    minutes = round(offset.total_seconds() / 60)
    sign = "-" if minutes < 0 else "+"
    return f"{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def _in_period(ts: int, seconds: int, start: int, end: int) -> bool:
    return start <= ts and ts + seconds <= end


def _epochs(column: pa.ChunkedArray) -> np.ndarray:
    """A time column as UTC epoch seconds: an integer column is that
    already, a timestamp column (naive UTC, as the reduction writes it) is
    converted."""
    if pa.types.is_timestamp(column.type):
        values = column.to_numpy()
        return values.astype("datetime64[s]").astype("int64")
    return np.asarray(column.to_numpy(zero_copy_only=False), dtype="float64").astype("int64")


# ── The store part ──────────────────────────────────────────────────────

def _write_parquet(table: pa.Table, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(dest), compression="zstd")


def _period_seconds_of(rel: Path, default: int) -> int:
    """The averaging period a store file belongs to: the ``<seconds>``
    folder under ``reduction/``, ``assessment/``, or the project's."""
    parts = rel.parts
    for i, part in enumerate(parts[:-1]):
        if part in (REDUCTION_SUBDIR, ASSESSMENT_SUBDIR) and i + 1 < len(parts) - 1 \
                and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return default


def _cut_parquet(src: Path, dest: Path, rel: Path, start: int, end: int,
                 slot_seconds: int) -> int | None:
    """Write ``src`` cut to the period at ``dest``, in its own schema: a
    per-slot product (a ``timestamp`` column, the slot start) keeps the
    period's slots, a record product (biomet's start and end) the records
    overlapping it, anything else is copied whole. Returns the rows kept,
    None for a whole copy; a cut that keeps nothing writes nothing."""
    names = pq.read_schema(str(src)).names
    if "timestamp" in names:
        table = pq.read_table(str(src))
        ts = _epochs(table.column("timestamp"))
        seconds = _period_seconds_of(rel, slot_seconds)
        keep = (ts >= start) & (ts + seconds <= end)
    elif BIOMET_TS_START in names and BIOMET_TS_END in names:
        table = pq.read_table(str(src))
        t0 = _epochs(table.column(BIOMET_TS_START))
        t1 = _epochs(table.column(BIOMET_TS_END))
        keep = (t0 < end) & (t1 > start)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        return None
    if not keep.any():
        return 0
    _write_parquet(table.filter(pa.array(keep)), dest)
    return int(keep.sum())


def _cut_manifest(store: Store, start: int, end: int) -> Manifest:
    """The store's manifest for the period: the files holding a chunk in
    it, their hashes, and each reduction's record of the period's slots.
    The column sets stay whole: the files index them by position."""
    m = Manifest.load(store.manifest_path)
    kept = m.files_overlapping(start, end)
    names = {e.source_file for e in kept}
    m.file_index = kept
    m.onboarded_files = {k: v for k, v in m.onboarded_files.items() if k in names}
    for key, record in m.reductions.items():
        record.reduced = {t: f for t, f in record.reduced.items()
                          if _in_period(int(t), int(key), start, end)}
    return m


def write_store_part(store: Store, dest: Path, start: int, end: int,
                     slot_seconds: int) -> dict:
    """The store cut to ``[start, end)`` (UTC epoch seconds), in the store's
    format, at ``dest``. Returns what was kept, by file."""
    root = store.root
    m = _cut_manifest(store, start, end)
    kept: dict[str, int | None] = {}
    data_dirs = {Path(EC_DIR, DATA_SUBDIR), Path("biomet", DATA_SUBDIR)}
    biomet_months = []
    for src in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = src.relative_to(root)
        if rel.name == MANIFEST_FILENAME and len(rel.parts) == 1:
            continue
        if src.suffix == ".tmp" or rel.parts[:2] == (EC_DIR, DATA_SUBDIR):
            continue                    # the high-frequency data: the raw files' job
        out = dest / rel
        if rel.parts[:2] == (EC_DIR, CACHE_SUBDIR) and _SLOT_FILE.match(rel.name):
            if not _in_period(int(rel.stem), slot_seconds, start, end):
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)
            kept[rel.as_posix()] = 1
            continue
        if src.suffix == ".parquet":
            rows = _cut_parquet(src, out, rel, start, end, slot_seconds)
            if rows == 0:
                continue
            kept[rel.as_posix()] = rows
            if rel.parent in data_dirs:
                biomet_months.append(rel.stem)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        kept[rel.as_posix()] = None
    m.biomet_months = [mo for mo in m.biomet_months if mo in biomet_months]
    dest.mkdir(parents=True, exist_ok=True)
    m.save(dest / MANIFEST_FILENAME)
    return kept


# ── The raw files ───────────────────────────────────────────────────────

def _located(station_: Station) -> dict[str, Path]:
    """Every file under the station's raw and biomet sources, by name (the
    store knows a file by its bare name)."""
    cfg = station_.cfg
    roots = [p for key in ("io.raw_data_dir", "biomet.data_dir", "biomet.data_files")
             for p in _sources(cfg, key) if p.exists()]
    found: dict[str, Path] = {}
    for f in find_source_files(roots):
        found.setdefault(Path(f).name, Path(f))
    return found


def _slots_of(entry, slot_seconds: int, start: int, end: int) -> list[int]:
    """The period's slots an indexed file has a chunk in."""
    first = max(start, entry.first_chunk_utc // slot_seconds * slot_seconds)
    return [t for t in range(first, min(end, entry.end_utc), slot_seconds)
            if _in_period(t, slot_seconds, start, end)
            and entry.row_groups_between(t, t + slot_seconds)]


def raw_files(station_: Station, store: Store, start: int, end: int,
              offset_at, *, everything: bool = False) -> list[dict]:
    """The raw files the period's slots came from -- every raw file of the
    station when ``everything`` -- each with its path, size, the hash
    onboarding recorded and the period's slots it holds (local standard
    starts)."""
    m = store.manifest
    located = _located(station_)
    secs = station_.slot_seconds

    def label(ts: int) -> str:
        return f"{utc_epoch_to_local_standard(ts, offset_at(ts)):%Y-%m-%d %H:%M}"

    rows: dict[str, dict] = {}
    entries = m.file_index if everything else m.files_overlapping(start, end)
    for e in sorted(entries, key=lambda e: e.timestamp):
        row = rows.setdefault(e.source_file, {
            "name": e.source_file, "kind": "ec", "sha1": m.onboarded_files.get(e.source_file),
            "slots": []})
        row["slots"] += [label(t) for t in _slots_of(e, secs, start, end)]
    if everything:
        for name, sha1 in m.biomet_files.items():
            if name in rows:
                rows[name]["kind"] = "ec+biomet"
            else:
                rows[name] = {"name": name, "kind": "biomet", "sha1": sha1, "slots": []}
    for row in rows.values():
        path = located.get(row["name"])
        row["path"] = str(path) if path is not None else None
        row["bytes"] = path.stat().st_size if path is not None else None
        row["copied"] = False
    return list(rows.values())


def named_slots(texts, offset_at, slot_seconds: int) -> list[int]:
    """The UTC starts of the slots named by their local standard starts;
    a time off the slot grid is refused."""
    out = []
    for text in texts:
        ts = to_utc(parse_local(text), offset_at)
        if ts % slot_seconds:
            raise BundleRefusal(f"{text!r} is not the start of a {slot_seconds // 60}-minute "
                                "slot.")
        out.append(ts)
    return sorted(set(out))


# ── The bundle ──────────────────────────────────────────────────────────

def _fluxit_identity() -> dict:
    """FluxIT's version, and its commit when it runs from a git checkout."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        ver = version("fluxit")
    except PackageNotFoundError:
        ver = None
    here = Path(__file__).resolve().parent
    commit = dirty = None
    try:
        commit = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=20,
                                check=True).stdout.strip() or None
        status = subprocess.run(["git", "-C", str(here), "status", "--porcelain",
                                 "--untracked-files=no"],
                                capture_output=True, text=True, timeout=20, check=True).stdout
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"version": ver, "commit": commit, "uncommitted_changes": dirty}


def _bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _check_out(out: Path, station_: Station) -> None:
    """The bundle's folder is new or empty and outside the station's own
    files: its store, its run's output folder and its sources."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise BundleRefusal(f"{out} exists and is not an empty folder: a bundle is written "
                            "into a new folder.")
    own = [("the store", station_.store_root)]
    if station_.output is not None:
        own.append(("the run's output folder", station_.output.parent))
    out_dir = resolve_cfg_path(station_.cfg, "io.output_dir")
    if out_dir is not None:
        own.append(("the run's output folder", Path(out_dir)))
    for key in ("io.raw_data_dir", "biomet.data_dir", "biomet.data_files"):
        own += [("a raw source", p if p.is_dir() else p.parent)
                for p in _sources(station_.cfg, key)]
    for what, root in own:
        if _inside(out, root):
            raise BundleRefusal(f"{out} is inside {what} ({root}): a bundle is never written "
                                "beside the station's own files.")


def _cut_output(src: Path, dest: Path, start: int, end: int, slot_seconds: int) -> int:
    """The run's output rows of the period, in the output's own format: a
    CSV keeps its header and the period's lines as written, a parquet its
    schema."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".parquet":
        table = pq.read_table(str(src))
        ts = _epochs(table.column("timestamp"))
        keep = (ts >= start) & (ts + slot_seconds <= end)
        pq.write_table(table.filter(pa.array(keep)), str(dest))
        return int(keep.sum())
    import csv
    n = 0
    with src.open("r", encoding="utf-8", newline="") as fin, \
            dest.open("w", encoding="utf-8", newline="") as fout:
        header = fin.readline()
        fout.write(header)
        col = next(csv.reader([header])).index("timestamp")
        for line in fin:
            fields = next(csv.reader([line]))
            try:
                ts = int(float(fields[col]))
            except (ValueError, IndexError):
                continue
            if _in_period(ts, slot_seconds, start, end):
                fout.write(line)
                n += 1
    return n


def _copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dest, dirs_exist_ok=True)
    else:
        shutil.copyfile(src, dest)


def _write_parts(station_: Station, store: Store, out: Path, start: int, end: int,
                 logs: list[Path], notes: list[str]) -> dict:
    """config/, run/ and store/ into ``out``; what each holds."""
    cfg, secs = station_.cfg, station_.slot_seconds
    config_files = [station_.settings]
    if station_.output is not None:
        copy = run_settings_copy_path(station_.output, station_.project_id)
        if copy.is_file():
            config_files.append(copy)
    for key in _METADATA_KEYS:
        p = resolve_cfg_path(cfg, key)
        if p is not None and Path(p).is_file():
            config_files.append(Path(p))
    names: list[str] = []
    for f in config_files:
        name = f.name if f.name not in names else f"{len(names)}_{f.name}"
        names.append(name)
        _copy(f, out / CONFIG_PART / name)

    run: dict = {"output": None, "output_rows": 0, "logs": []}
    if station_.output is not None:
        src = station_.output
        run["output"] = src.name
        run["output_rows"] = _cut_output(src, out / RUN_PART / src.name, start, end, secs)
        for extra in (units_path(src), run_objects_dir(src)):
            if extra.exists():
                _copy(extra, out / RUN_PART / extra.relative_to(src.parent))
    for log in logs:
        if log.is_file():
            _copy(log, out / RUN_PART / "logs" / log.name)
            run["logs"].append(log.name)
        else:
            notes.append(f"The log {log} does not exist; it is not in the bundle.")
    if not logs:
        notes.append("No log was given: FluxIT logs to stderr, so the run's log is the "
                     "file its caller kept (--log).")
    kept = write_store_part(store, out / STORE_PART, start, end, secs)
    return {"config": names, "run": run, "store": kept}


def build(settings: Path, start: str, end: str, *, out: Path | None,
          store: Path | None = None, output: Path | None = None,
          logs: list[Path] | None = None, raw_slots: list[str] | None = None,
          all_raw: bool = False, dry_run: bool = False,
          command: list[str] | None = None) -> dict:
    """Make the bundle (or, with ``dry_run``, only measure it) and return
    its manifest. Raises :class:`BundleRefusal` when it cannot be made."""
    if raw_slots and all_raw:
        raise BundleRefusal("--raw-slots and --all-raw exclude each other: --all-raw already "
                            "carries every raw file.")
    if out is None and not dry_run:
        raise BundleRefusal("Give the bundle's folder (--out), or ask for --dry-run.")
    st = station(settings, store, output)
    notes = list(st.notes)
    if out is not None:
        _check_out(Path(out), st)
    s = Store.open(st.store_root)
    offset_at = _offset_at(s, st.cfg)
    start_local, end_local = parse_local(start), parse_local(end)
    t0, t1 = to_utc(start_local, offset_at), to_utc(end_local, offset_at)
    if t1 <= t0:
        raise BundleRefusal(f"The period {start} to {end} is empty: its end is not after "
                            "its start.")
    secs = st.slot_seconds
    slots = [t for t in range(-(-t0 // secs) * secs, t1, secs) if t + secs <= t1]
    wanted = named_slots(raw_slots or [], offset_at, secs)
    outside = [t for t in wanted if not _in_period(t, secs, t0, t1)]
    if outside:
        raise BundleRefusal(
            f"{len(outside)} named slot(s) lie outside the period, e.g. "
            f"{utc_epoch_to_local_standard(outside[0], offset_at(outside[0])):%Y-%m-%d %H:%M}.")
    raw = raw_files(st, s, t0, t1, offset_at, everything=all_raw)
    to_copy = {r["name"] for r in raw} if all_raw else {
        e.source_file for t in wanted for e in s.slot_files(t, secs)}
    missing = sorted(n for n in to_copy
                     if next((r for r in raw if r["name"] == n), {}).get("path") is None)
    if missing:
        notes.append(f"{len(missing)} raw file(s) to copy were not found under the "
                     f"station's sources, e.g. {missing[0]}; they are listed, not copied.")
    for r in raw:
        r["requested"] = r["name"] in to_copy and r["path"] is not None

    manifest: dict = {
        "bundle_version": BUNDLE_VERSION,
        "fluxit": _fluxit_identity(),
        "command": list(command or []),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "station": {"project_settings": str(Path(settings).resolve()),
                    "project_id": st.project_id,
                    "store": str(st.store_root.resolve()),
                    "output": str(st.output.resolve()) if st.output is not None else None},
        "period": {"start_local": f"{start_local:%Y-%m-%d %H:%M}",
                   "end_local": f"{end_local:%Y-%m-%d %H:%M}",
                   "utc_offset": _offset_words(offset_at(t0)),
                   "start_utc": t0, "end_utc": t1, "slot_seconds": secs,
                   "slots": len(slots)},
        "raw_slots": [f"{utc_epoch_to_local_standard(t, offset_at(t)):%Y-%m-%d %H:%M}"
                      for t in wanted],
        "all_raw": bool(all_raw),
        "dry_run": bool(dry_run),
    }
    with tempfile.TemporaryDirectory(prefix="fluxit-bundle-") as tmp:
        target = Path(tmp) if dry_run else Path(out)
        target.mkdir(parents=True, exist_ok=True)
        parts = _write_parts(st, s, target, t0, t1, list(logs or []), notes)
        sizes = {p: _bytes(target / p) for p in (CONFIG_PART, RUN_PART, STORE_PART)}
        reduced = parts["store"].get(
            f"{EC_DIR}/{REDUCTION_SUBDIR}/{secs}/summary.parquet") or 0
        raw_bytes = raw_count = 0
        for r in raw:
            if not r.pop("requested"):
                continue
            raw_bytes += r["bytes"] or 0
            raw_count += 1
            if dry_run:
                continue
            dest = target / RAW_PART / r["name"]
            _copy(Path(r["path"]), dest)
            r["copied"] = True
            now = fast_file_hash(dest)
            if r["sha1"] and now != r["sha1"]:
                notes.append(f"{r['name']} has changed since it was onboarded (its hash "
                             "differs from the store's): the copy is today's file.")
                r["sha1_now"] = now
        sizes[RAW_PART] = raw_bytes
    manifest["parts"] = {
        "config": {"files": parts["config"], "bytes": sizes[CONFIG_PART]},
        "run": {**parts["run"], "bytes": sizes[RUN_PART]},
        "store": {"files": len(parts["store"]), "slots_reduced": reduced,
                  "bytes": sizes[STORE_PART]},
        "raw": {"files": raw_count, "bytes": sizes[RAW_PART]},
    }
    manifest["bytes"] = sum(sizes.values())
    manifest["raw_files"] = raw
    manifest["notes"] = notes
    if not dry_run:
        (Path(out) / BUNDLE_FILENAME).write_text(json.dumps(manifest, indent=2),
                                                 encoding="utf-8")
    return manifest


# ── Command line ────────────────────────────────────────────────────────

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m fluxit.report_bundle",
        description="A report bundle for a station and a period: the run's configuration, "
                    "log and output rows, the store's per-slot products in the store's "
                    "format, and the list of raw files (copied only on request).")
    p.add_argument("--project-settings", required=True, type=Path,
                   help="the project (or run) settings INI")
    p.add_argument("--start", required=True,
                   help="the period's start, local standard time (YYYY-MM-DD HH:MM)")
    p.add_argument("--end", required=True,
                   help="the period's end, local standard time (YYYY-MM-DD HH:MM)")
    p.add_argument("--out", type=Path, help="the bundle's folder: new, or empty")
    p.add_argument("--store", type=Path, help="the store (default: the settings' store)")
    p.add_argument("--output", type=Path,
                   help="the run's output file (default: the one the settings name)")
    p.add_argument("--log", type=Path, action="append", default=[],
                   help="a log the caller kept of the run; repeatable")
    raw = p.add_mutually_exclusive_group()
    raw.add_argument("--raw-slots", nargs="+", metavar="SLOT",
                     help="copy the raw files of these slots (local standard starts)")
    raw.add_argument("--all-raw", action="store_true",
                     help="copy every raw file of the station")
    p.add_argument("--dry-run", action="store_true",
                   help="write nothing; print the manifest with the sizes")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    command = [os.path.basename(sys.executable), "-m", "fluxit.report_bundle",
               *(sys.argv[1:] if argv is None else argv)]
    try:
        manifest = build(args.project_settings, args.start, args.end, out=args.out,
                         store=args.store, output=args.output, logs=args.log,
                         raw_slots=args.raw_slots, all_raw=args.all_raw,
                         dry_run=args.dry_run, command=command)
    except BundleRefusal as e:
        print(f"report_bundle: {e}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Biomet onboarding: source files → monthly parquets in a .fluxit store.

The biomet counterpart to ``fluxit.onboard``, and the same kind of step:
formatting, nothing more. It reads the site's meteorological records, puts
their timestamps on one footing (UTC epoch seconds), keeps the columns the
pipeline can use, converts them to fluxit's canonical SI, and writes them to
``<store>/biomet/data/`` **at their native cadence**.

What it deliberately does not do is aggregate to flux slots. An ICOS L2 Meteo
file is half-hourly, the biomet embedded in a ``.ghg`` archive is one row per
minute, and neither cadence is the flux slot's: aggregating depends on
``time.slot_minutes``, which is a processing setting, so it belongs downstream
where that setting lives. Storing the native records keeps the store honest
about what was measured and lets the slot length change without re-onboarding.

Arrival shape differs from EC, and the layout follows. EC arrives one file per
slot, so its index is per-slot. Biomet arrives as whole-period files covering
months or years at a time, so what is indexed is the *files* -- for change
detection -- and the months written.

Multiple files are supported and expected (a site publishes a file per year, or
splits by logger). A single **format** is not negotiable within a project: all
files are read through one source spec. Where records from two files cover the
same interval, the later file in sorted order wins, on the reasoning that a
site republishing a period is correcting it; both files are named in the log so
the overlap is never silent.

Today the source spec is constant -- ICOS L2 Meteo -- but it is resolved
through ``biomet_source_spec_at(timestamp)`` rather than hardcoded at the call
site. Biomet files will eventually carry their own metadata, and change with
time exactly as the EC metadata does; when they do, that resolver grows a
timeline behind it and nothing above it has to move.
"""
from __future__ import annotations

import logging
import pathlib
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from fluxit.config import SysCfg, _resolve_path_cfg
from fluxit.io import fast_file_hash
from fluxit.store import BIOMET_TS_END, BIOMET_TS_START, Store
from fluxit.timeline import FileClock

logger = logging.getLogger("fluxit")

BIOMET_SOURCE_FILE = "source_file"


# ──────────────────────────────────────────────────────────────────────
# Source spec — the seam a biomet metadata timeline will slot into
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BiometSourceSpec:
    """How to read a biomet source file: everything format-dependent.

    This is the biomet equivalent of an EC acquisition profile. It is resolved
    per timestamp (see ``biomet_source_spec_at``) because the answer will one
    day be time-varying -- a site swaps a logger, republishes in a new layout,
    changes a unit -- exactly as the EC metadata timeline already is.
    """
    format: str
    timestamp_columns: tuple[str, str]
    timestamp_format: str
    na_values: tuple
    header_rows: int = 1
    separator: str = ","

    @property
    def label(self) -> str:
        return self.format


ICOS_L2_SPEC = BiometSourceSpec(
    format="icos_l2",
    timestamp_columns=("TIMESTAMP_START", "TIMESTAMP_END"),
    # yyyymmddHHMM in local standard time (no DST) -- ICOS ETC convention.
    timestamp_format="%Y%m%d%H%M",
    na_values=(-9999, -9999.0, "-9999", "-9999.0"),
)

# The biomet embedded in LI-COR .ghg archives: a ``*-biomet.data`` member per
# archive -- tab-separated, a short ``Key:<TAB>value`` preamble, one DATAH
# header row naming columns as ``NAME(unit)``, then DATA rows at the logger's
# native cadence (typically one per minute) stamped DATE + TIME in the
# station's local standard time -- described by the ``*-biomet.metadata``
# beside it, whose names and units are read first.
GHG_SPEC = BiometSourceSpec(
    format="ghg",
    timestamp_columns=("DATE", "TIME"),
    timestamp_format="%Y-%m-%d %H:%M:%S:%f",
    na_values=("nan", "NaN", "-9999", "-9999.0"),
    header_rows=0,
    separator="\t",
)
#: A GHG biomet member's stamp columns, under the names its reader gives them.
GHG_STAMP_COLUMNS = ("DATE", "TIME")

# A Campbell Scientific data table: a TOA5 or TOB1 summary table, or an
# EasyFlux DL bundle's Biomet table; its layout in its own header -- the
# columns' names and units -- and each record stamped at the end of the
# interval it covers (``fluxit.biomet_tables``). The timestamp fields are
# the reader's, not a spec's: the table declares them.
CAMPBELL_SPEC = BiometSourceSpec(
    format="campbell",
    timestamp_columns=("", ""),
    timestamp_format="",
    na_values=("-9999",),
    header_rows=0,
)

# A plain CSV whose layout ``[biomet]`` declares (``biomet_tables.csv_layout``:
# the stamp columns and format, the variables, the separator); the fields
# here are placeholders for that declaration.
CSV_SPEC = BiometSourceSpec(
    format="csv",
    timestamp_columns=("", ""),
    timestamp_format="",
    na_values=("-9999",),
)

_SUPPORTED_FORMATS = {"icos_l2": ICOS_L2_SPEC, "ghg": GHG_SPEC,
                      "campbell": CAMPBELL_SPEC, "csv": CSV_SPEC}

#: Formats whose files declare their layout, read by fluxit.biomet_tables.
_DECLARED_FORMATS = {"campbell", "csv"}

#: What ``biomet.data_dir`` lists of a format without ``biomet.glob_pattern``.
_DEFAULT_GLOBS = {"ghg": ["*.ghg"], "campbell": ["*.dat", "*.tar"]}


def biomet_source_spec_at(timestamp_utc: int | None = None,
                          cfg: dict | None = None) -> BiometSourceSpec:
    """The source spec in force at ``timestamp_utc``.

    Constant today within a project: ``biomet.format`` selects ``icos_l2``
    (default) or ``ghg``. The signature takes a timestamp anyway, because the
    resolver is the seam a biomet metadata timeline will slot into and
    callers should already be asking the question the right way round.
    """
    fmt = str((cfg or {}).get("biomet.format") or "icos_l2").strip().lower()
    spec = _SUPPORTED_FORMATS.get(fmt)
    if spec is None:
        raise ValueError(
            f"Unsupported biomet format '{fmt}'. "
            f"Supported: {', '.join(sorted(_SUPPORTED_FORMATS))}."
        )
    return spec


def ghg_biomet_store_name(raw_name: str) -> str:
    """Store column name for a GHG biomet DATAH column.

    The ``_1_1_1`` position-1 sensor is the EP/ICOS primary convention, so
    ``TA_1_1_1`` becomes the bare primary ``TA`` (which is what the flux
    pipeline consumes downstream); every other H_V_R index stays as-is. The
    metadata scraper uses this same function to name the pair's
    ``[biomet.vid.*]`` sections — one rule, two consumers, no drift.
    """
    name = raw_name.strip()
    import re
    m = re.match(r"^(.+?)_1_1_1$", name)
    return m.group(1).upper() if m else name


def ghg_biomet_metadata_columns(text: str | None) -> list[tuple[str, str]] | None:
    """The columns a ``-biomet.metadata`` member describes, in field order:
    for each ``biomet_N``, its name (``biomet_N_id``, else
    ``biomet_N_variable``, as the scrape names the pair's sections) and its
    declared unit (``biomet_N_unit_in``); the N-th entry is field N of a data
    row, the ``DATA`` label being field 0. Either may be empty where the
    ``.metadata`` leaves it so.

    None when there is no text, no ``[BiometVariables]``, or the N do not run
    1..n, which leaves no field order to read."""
    if not text:
        return None
    import configparser

    from fluxit.ep2fluxit._common import collect_indexed_all, get_str, parse_ep_ini_text
    try:
        sections = parse_ep_ini_text(text)
    except configparser.Error:
        return None
    variables = next((v for k, v in sections.items() if k.lower() == "biometvariables"),
                     None)
    grouped = collect_indexed_all(variables or {}, "biomet")
    if not grouped or sorted(grouped) != list(range(1, len(grouped) + 1)):
        return None
    return [(get_str(grouped[n], "id") or get_str(grouped[n], "variable"),
             get_str(grouped[n], "unit_in"))
            for n in sorted(grouped)]


def ghg_biomet_metadata_member(names: list[str], data_member: str) -> str | None:
    """The ``-biomet.metadata`` beside a ``-biomet.data`` member: the one with
    its stem, any case; None when the archive has none."""
    low = data_member.lower()
    if not low.endswith("-biomet.data"):
        return None
    want = low[:-len("-biomet.data")] + "-biomet.metadata"
    return next((n for n in names if n.lower() == want), None)


def ghg_biomet_columns(declared: list[tuple[str, str]],
                       header: list[tuple[str, str]] | None = None,
                       ) -> tuple[list[str], dict[str, str]]:
    """A GHG biomet member's store column names, field by field, and the
    units it declares for them: ``(names, {name: unit})``.

    ``declared`` is the ``-biomet.metadata``'s column list
    (:func:`ghg_biomet_metadata_columns`), ``header`` the DATAH row's
    ``(NAME, unit)`` pairs; the metadata's name and unit win where it gives
    them, field by field. The stamp columns come out as ``DATE`` and
    ``TIME`` whatever their case; every other name goes through
    :func:`ghg_biomet_store_name`. A unit is declared when it maps to one
    (``map_ep_unit``) other than dimensionless or ``other``.
    """
    from fluxit.ep2fluxit._units import map_ep_unit

    header = header or []
    names: list[str] = []
    declared_units: dict[str, str] = {}
    for i in range(max(len(header), len(declared))):
        md_name, md_unit = declared[i] if i < len(declared) else ("", "")
        hd_name, hd_unit = header[i] if i < len(header) else ("", "")
        base_raw, unit_raw = md_name or hd_name, md_unit or hd_unit
        # The stamp columns by name whatever their case: LI-COR writes DATE
        # and TIME, the bench's arctic archives Date and Time.
        final = (base_raw.strip().upper() if base_raw.strip().upper() in GHG_STAMP_COLUMNS
                 else ghg_biomet_store_name(base_raw))
        names.append(final)
        u = map_ep_unit(unit_raw) if unit_raw else ""
        if u and u.lower() not in {"dimensionless", "other", ""}:
            declared_units[final] = u
    return names, declared_units


# ──────────────────────────────────────────────────────────────────────
# Source file resolution
# ──────────────────────────────────────────────────────────────────────

def resolve_biomet_files(cfg: dict, ini_path: str) -> list[pathlib.Path]:
    """Every configured biomet source file, deduplicated and sorted.

    Three ways to say it, and they combine:

    ``biomet.data_file``
        One path (the original single-file setting; still exact).
    ``biomet.data_files``
        A comma-separated list of paths and/or glob patterns.
    ``biomet.data_dir`` (+ optional ``biomet.glob_pattern``)
        A set of sources, one per line as ``io.raw_data_dir`` takes them: a
        folder, walked through its subfolders, or a file. A folder gives
        every match, a file is kept when it matches; without a pattern, the
        format's files (``*.ghg``, ``*.dat`` and ``*.tar`` for Campbell
        tables, else ``*.csv``). A source that does not exist is returned
        as it is, so the caller's existence check names it.

    Sorted by name, which is what fixes the "later file wins" rule to something
    a user can predict and control by naming files sensibly. A file is known
    by its bare name (the manifest hashes it under it), so two distinct files
    of one name are refused, naming both (``SourceCollisionError``), as among
    the raw sources.
    """
    import fnmatch

    from fluxit.config import raw_data_entries
    from fluxit.io import check_name_collisions, find_input_files
    base = pathlib.Path(ini_path).resolve().parent if ini_path else pathlib.Path.cwd()
    found: list[pathlib.Path] = []

    def _add_pattern(raw: str) -> None:
        raw = raw.strip()
        if not raw:
            return
        p = _resolve_path_cfg(base, raw)
        if any(ch in raw for ch in "*?["):
            found.extend(sorted(p.parent.glob(p.name)))
        else:
            found.append(p)

    single = cfg.get("biomet.data_file") or cfg.get("biomet.data_path")
    if single:
        _add_pattern(str(single))

    many = cfg.get("biomet.data_files")
    if many:
        for part in str(many).split(","):
            _add_pattern(part)

    entries = raw_data_entries(cfg.get("biomet.data_dir"))
    if entries:
        fmt = str(cfg.get("biomet.format") or "icos_l2").strip().lower()
        pattern = cfg.get("biomet.glob_pattern")
        patterns = [str(pattern)] if pattern else _DEFAULT_GLOBS.get(fmt, ["*.csv"])
        for entry in entries:
            d = _resolve_path_cfg(base, entry)
            if d.is_dir():
                for pat in patterns:
                    found.extend(sorted(pathlib.Path(f) for f in
                                        find_input_files(str(d), glob_pattern=pat)))
            elif not d.exists() or any(fnmatch.fnmatch(d.name, pat) for pat in patterns):
                found.append(d)
            else:
                logger.warning("Biomet source %s does not match %s; it is not read.",
                               d, " or ".join(patterns))

    seen: dict[str, pathlib.Path] = {}
    for p in found:
        seen[str(p.resolve()).lower()] = p
    check_name_collisions([p for p in seen.values() if p.exists()],
                          what="biomet sources")
    return sorted(seen.values(), key=lambda p: p.name)


# ──────────────────────────────────────────────────────────────────────
# Reading
# ──────────────────────────────────────────────────────────────────────

def _read_ghg_biomet_member(path: pathlib.Path, utc_offset_seconds: int,
                            cfg: dict, ini_path: str,
                            md_flat: dict | None,
                            member: str | None = None,
                            ) -> tuple[pd.DataFrame, dict[str, str]]:
    """One .ghg archive's ``*-biomet.data`` member → native-cadence records.

    ``member`` names it in an archive of several file periods
    (``fluxit.ghg_archive``); by default it is the archive's first.

    Timestamp semantics, pinned against EddyPro's own per-slot biomet output
    (which stamps the slot END and aggregates the rows stamped inside
    [start, end)): a DATA row stamped ``t`` covers ``[t, t + cadence)``, with
    the cadence inferred from the median row spacing rather than trusted from
    the declared ``biomet_data_rate``. DATE + TIME are local standard time;
    the pair's ``utc_offset`` puts them on UTC epoch seconds.

    Names and units: the member's ``-biomet.metadata`` says them, column by
    column (:func:`ghg_biomet_metadata_columns`). Where it does not -- an
    archive without one, a column it leaves unnamed or without a unit, a
    field past the ones it describes (LI-COR's record checksum ``CHK``) --
    the DATAH header's ``NAME(unit)`` does, as it did before. Source units
    are resolved pair-first (``[biomet.vid.*]`` sections — user-overridable),
    then that declaration, then the ICOS naming convention; the declared
    unit is injected as a default without shadowing any pair declaration.
    """
    import re
    import zipfile

    import numpy as np

    from fluxit.biomet import _harmonize_units, _select_stored_columns

    with zipfile.ZipFile(path) as zf:
        if member is None:
            member = next((n for n in zf.namelist()
                           if n.lower().endswith("-biomet.data")), None)
        if member is None:
            logger.info("No biomet member in %s; skipped.", path.name)
            return pd.DataFrame(), {}
        text = zf.read(member).decode("utf-8", errors="replace")
        md_member = ghg_biomet_metadata_member(zf.namelist(), member)
        md_text = (zf.read(md_member).decode("utf-8", errors="replace")
                   if md_member else None)

    lines = text.splitlines()
    datah = next((ln for ln in lines if ln.startswith("DATAH\t")), None)
    declared = ghg_biomet_metadata_columns(md_text) or []
    if datah is None and not declared:
        raise ValueError(f"No DATAH header row in biomet member of {path.name}")

    header: list[tuple[str, str]] = []
    for rn in ([t.strip() for t in datah.split("\t")[1:]] if datah else []):
        m = re.match(r"^(.*?)\(([^()]*)\)\s*$", rn)
        header.append((m.group(1), m.group(2)) if m else (rn, ""))
    names, declared_units = ghg_biomet_columns(declared, header)

    rows =[ln.split("\t")[1:] for ln in lines if ln.startswith("DATA\t")]
    if not rows:
        return pd.DataFrame(), {}
    width = len(names)
    rows = [r[:width] + [None] * (width - len(r)) for r in rows]
    df = pd.DataFrame(rows, columns=names)

    # ── Timestamps ──
    ts_local = pd.to_datetime(df["DATE"] + " " + df["TIME"],
                              format="%Y-%m-%d %H:%M:%S:%f", errors="raise")
    start = ts_local - pd.Timedelta(seconds=utc_offset_seconds)
    start_epoch = start.values.astype("datetime64[s]").astype("int64")
    if len(start_epoch) > 1:
        cadence = int(np.median(np.diff(start_epoch)))
        if cadence <= 0:
            raise ValueError(f"Non-increasing biomet timestamps in {path.name}")
    else:
        cadence = 60
    end_epoch = start_epoch + cadence

    df = df.drop(columns=list(GHG_STAMP_COLUMNS))
    for c in df.columns:
        df[c] = pd.to_numeric(
            df[c].replace(list(GHG_SPEC.na_values), np.nan), errors="coerce")

    bare_columns = _select_stored_columns(list(df.columns))
    if not bare_columns:
        logger.warning("Biomet member of %s has no usable columns.", path.name)
        return pd.DataFrame(), {}

    # The archive's declared units as defaults, never shadowing a pair
    # declaration (exact column or base name). A unit that does not convert
    # refuses the archive in words, not with pint's traceback (fluxit-288).
    md_units = _with_declared_units(md_flat, declared_units)
    _check_declared_units(path.name, bare_columns, md_units, {}, cfg, ini_path)
    canonical_units = _harmonize_units(cfg, df, bare_columns, ini_path, md_flat=md_units)

    out = pd.DataFrame({
        BIOMET_TS_START: start_epoch.astype("int64"),
        BIOMET_TS_END: end_epoch.astype("int64"),
    })
    for c in bare_columns:
        out[c] = df[c].astype("float64")
    out[BIOMET_SOURCE_FILE] = path.name
    return out, canonical_units


def read_biomet_source(path: pathlib.Path, spec: BiometSourceSpec,
                       utc_offset_seconds: int, cfg: dict,
                       ini_path: str,
                       md_flat: dict | None = None,
                       ) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read one biomet file into the store's shape, at its native cadence.

    Returns the frame and the column → canonical-unit map. The frame carries
    ``timestamp_start_utc`` / ``timestamp_end_utc`` (epoch seconds), the bare
    primary columns in canonical SI, and the source filename.
    """
    from fluxit.biomet import (
        _harmonize_units,
        _parse_icos_timestamps,
        _select_stored_columns,
    )

    if spec.format == "ghg":
        return _read_ghg_biomet_member(path, utc_offset_seconds, cfg,
                                       ini_path, md_flat)

    df = pd.read_csv(path, sep=spec.separator, na_values=list(spec.na_values))

    ts_a, ts_b = spec.timestamp_columns
    missing = [c for c in (ts_a, ts_b) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Biomet file missing {' / '.join(missing)} "
            f"(expected {spec.label} format): {path}"
        )

    ts_start_epoch, ts_end_epoch = _parse_icos_timestamps(df, utc_offset_seconds)

    bare_columns = _select_stored_columns(list(df.columns))
    if not bare_columns:
        logger.warning("Biomet file %s has no measurement columns.",
                       path.name)
        return pd.DataFrame(), {}

    canonical_units = _harmonize_units(cfg, df, bare_columns, ini_path,
                                       md_flat=md_flat)

    out = pd.DataFrame({
        BIOMET_TS_START: ts_start_epoch.astype("int64"),
        BIOMET_TS_END: ts_end_epoch.astype("int64"),
    })
    for c in bare_columns:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    out[BIOMET_SOURCE_FILE] = path.name
    return out, canonical_units


def _resolve_overlaps(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-file frames, letting the later file win on collisions.

    Files arrive in sorted order, so "later" means later in that order. Every
    overlap is logged with both filenames and the number of records involved:
    a republished period is a normal event, but a silent one would hide a
    misconfigured glob picking up two copies of the same year.
    """
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    key = [BIOMET_TS_START, BIOMET_TS_END]

    dup_mask = combined.duplicated(subset=key, keep=False)
    if dup_mask.any():
        losers: dict[tuple[str, str], int] = defaultdict(int)
        dups = combined.loc[dup_mask, key + [BIOMET_SOURCE_FILE]]
        for _, grp in dups.groupby(key, sort=False):
            names = list(grp[BIOMET_SOURCE_FILE])
            winner = names[-1]
            for loser in dict.fromkeys(names[:-1]):
                losers[(loser, winner)] += 1
        for (loser, winner), n in sorted(losers.items()):
            logger.warning(
                "Biomet: %d record(s) in '%s' cover intervals also present in "
                "'%s'; '%s' wins (later in sorted file order).",
                n, loser, winner, winner)

    out = combined.drop_duplicates(subset=key, keep="last")
    return out.sort_values(BIOMET_TS_START).reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────

def _as_md_index(metadata) -> dict:
    """A metadata index from an index or from one flat metadata state."""
    from fluxit.metadata import build_md_index
    if isinstance(metadata, dict) and "base" in metadata and "changes" in metadata:
        return metadata
    return build_md_index({"flat": dict(metadata or {}), "instruments": {},
                           "vids": {}, "profiles": {}, "misc": {}}, [])


def _biomet_metadata_signature(md_index: dict, clock: FileClock) -> str:
    """What the stream's placement and units are resolved from: each metadata
    state's start, UTC offset and ``biomet.vid.*`` declarations."""
    import hashlib
    import json

    from fluxit.metadata import md_effective_at
    parts = []
    for i in range(clock.n_states):
        flat = md_effective_at(md_index, clock.state_time(i))
        parts.append([clock.start(i), int(clock.keys(i).utc_offset.total_seconds()),
                      sorted((k, str(v)) for k, v in flat.items()
                             if k.startswith("biomet.vid."))])
    return hashlib.sha1(json.dumps(["positioned-channels-v1", parts]).encode("utf-8")).hexdigest()


def _archives_in_window(files: list[pathlib.Path], cfg: dict, clock: FileClock,
                        left_out: list[str] | None = None) -> list[pathlib.Path]:
    """The archives the onboarding period admits, placed by name (the
    payload's first sample decides a name the zone change leaves open, as
    in the EC stream). An archive no template places is kept: it is read
    with the first state, with the warning below. The names of the archives
    the period leaves out are appended to ``left_out`` when one is given."""
    from fluxit.onboard import ghg_payload_start, onboarding_window
    in_window = onboarding_window(cfg, clock)
    kept: list[pathlib.Path] = []
    for p in files:
        near = None
        if not clock.is_decided(p.name):
            near = ghg_payload_start(p)
        placed = clock.place(p.name, near=near)
        if placed is None or in_window(int(placed[0])):
            kept.append(p)
        elif left_out is not None:
            left_out.append(p.name)
    return kept


def _biomet_outside_note(names: list[str], cfg: dict):
    """The biomet sources the period left out whole (``biomet-outside-period``):
    archives placed outside it, and tables or multi-period archives none of
    whose records overlaps it."""
    from fluxit.onboard import _examples, onboarding_period, skip_note
    start, end = onboarding_period(cfg)

    def _text(t) -> str:
        return t.isoformat(sep=" ", timespec="minutes") if t else "open"

    return skip_note(
        "info", names, code="biomet-outside-period", subject="biomet",
        message=(f"{len(set(names))} biomet source(s) lie wholly outside the "
                 f"onboarding period {_text(start)} .. {_text(end)} (local "
                 f"standard time) and were not onboarded: {_examples(names)}."),
        start=start.isoformat() if start else None,
        end=end.isoformat() if end else None)


def _biomet_no_records_note(names: list[str]):
    """The biomet sources that yielded no records (``biomet-no-records``): no
    biomet member, no measurement columns."""
    from fluxit.onboard import _examples, skip_note
    return skip_note(
        "warning", names, code="biomet-no-records", subject="biomet",
        message=(f"{len(set(names))} biomet source(s) yielded no records and add "
                 f"nothing to the store: {_examples(names)}."))


def _keep_biomet_notes(store: Store, notes: list) -> bool:
    """Put biomet onboarding's notes (``notes``: notes, or dicts kept from
    the manifest; None entries skipped) in the manifest's ``onboard_notes``
    in place of the last biomet run's, after the EC stream's, which stay as
    they are; True when that changed them."""
    from fluxit.notes import BIOMET_ONBOARD_CODES
    kept = [n for n in store.manifest.onboard_notes
            if n.get("code") not in BIOMET_ONBOARD_CODES]
    new = kept + [n if isinstance(n, dict) else n.to_dict()
                  for n in notes if n is not None]
    if store.manifest.onboard_notes == new:
        return False
    store.manifest.onboard_notes = new
    return True


def _period_signature(cfg: dict) -> str:
    """The onboarding period as it bounds a table's records ('' when unset):
    part of what a table was onboarded with, so another period re-reads it."""
    from fluxit.onboard import onboarding_period
    start_local, end_local = onboarding_period(cfg)
    if start_local is None and end_local is None:
        return ""
    return f"period={start_local or ''}..{end_local or ''}"


def _records_in_period(df: pd.DataFrame, cfg: dict, clock: FileClock) -> pd.DataFrame:
    """The records of one biomet source that overlap the onboarding period,
    each kept whole.

    The dates are local standard time, and each record is compared in the
    local time of the state in force at its start, as raw files and GHG
    archives are (onboard.onboarding_window). A record is kept when any of it
    lies inside the period, not only when all of it does: a slot is
    aggregated from the records that overlap it, each weighted by its
    overlap (biomet._aggregate_to_slots), so a slot inside the period sees
    exactly the records it saw when the whole table was stored, and the one
    straddling an edge still counts for its part inside."""
    import numpy as np

    from fluxit.onboard import onboarding_period
    start_local, end_local = onboarding_period(cfg)
    if df.empty or (start_local is None and end_local is None):
        return df
    starts = df[BIOMET_TS_START].to_numpy(dtype="int64")
    ends = df[BIOMET_TS_END].to_numpy(dtype="int64")
    # The state in force at each record's start (FileClock.keys_at, vectorised).
    begins = [clock.start(i) for i in range(1, clock.n_states)]
    state = np.searchsorted(np.asarray(begins, dtype="int64"), starts, side="right")
    offsets = np.asarray([int(clock.keys(i).utc_offset.total_seconds())
                          for i in range(clock.n_states)], dtype="int64")[state]
    epoch = pd.Timestamp("1970-01-01")
    keep = np.ones(len(df), dtype=bool)
    if start_local is not None:
        keep &= ends + offsets > int((pd.Timestamp(start_local) - epoch).total_seconds())
    if end_local is not None:
        keep &= starts + offsets < int((pd.Timestamp(end_local) - epoch).total_seconds())
    return df.loc[keep]


def _read_archive_under_its_state(path: pathlib.Path, spec: BiometSourceSpec,
                                  cfg: dict, ini_path: str, md_index: dict,
                                  clock: FileClock,
                                  ) -> tuple[pd.DataFrame, dict[str, str]]:
    """One archive's biomet, read with the metadata of the EC slot the
    archive holds: its UTC offset and its declared source units. An archive
    of several file periods is read period by period
    (:func:`_read_periods_under_their_states`)."""
    from fluxit import ghg_archive
    from fluxit.metadata import md_effective_at
    if ghg_archive.is_multi(path):
        return _read_periods_under_their_states(path, spec, cfg, ini_path,
                                                md_index, clock)
    near = None
    if not clock.is_decided(path.name):
        from fluxit.onboard import ghg_payload_start
        near = ghg_payload_start(path)
    placed = clock.place(path.name, near=near)
    if placed is None:
        logger.warning("Biomet archive %s matches no file_name_template; its "
                       "records are read with the first metadata state.", path.name)
        ts, keys = clock.state_time(0), clock.keys(0)
    else:
        ts, keys = placed
    return read_biomet_source(path, spec, int(keys.utc_offset.total_seconds()),
                              cfg, ini_path, md_flat=md_effective_at(md_index, ts))


def _read_periods_under_their_states(path: pathlib.Path, spec: BiometSourceSpec,
                                     cfg: dict, ini_path: str, md_index: dict,
                                     clock: FileClock,
                                     ) -> tuple[pd.DataFrame, dict[str, str]]:
    """A GHG archive of several file periods (``fluxit.ghg_archive``): every
    period's ``-biomet.data`` member, the archive opened once for each, each
    read with the metadata in force at its own first record -- placed by its
    ``DATE`` and ``TIME`` as the EC members are by theirs."""
    from fluxit import ghg_archive
    from fluxit.metadata import md_effective_at
    frames: list[pd.DataFrame] = []
    units: dict[str, str] = {}
    for member, first in ghg_archive.biomet_firsts(path):
        ts, keys = clock.place_instant(first)
        df, canon = _read_ghg_biomet_member(
            path, int(keys.utc_offset.total_seconds()), cfg, ini_path,
            md_effective_at(md_index, ts), member=member)
        if not df.empty:
            frames.append(df)
            units.update(canon)
    if not frames:
        logger.info("No biomet member in %s; skipped.", path.name)
        return pd.DataFrame(), {}
    return pd.concat(frames, ignore_index=True), units


def _read_table_under_each_state(path: pathlib.Path, spec: BiometSourceSpec,
                                 cfg: dict, ini_path: str, md_index: dict,
                                 clock: FileClock,
                                 ) -> tuple[pd.DataFrame, dict[str, str]]:
    """A whole-period table (ICOS L2 Meteo): every record put on UTC with the
    UTC offset in force at its own time, and converted with the source units
    its own metadata state declares. One offset and one set of units, the base
    state's, used to serve every record of every file."""
    import numpy as np

    from fluxit.biomet import _harmonize_units, _select_stored_columns
    from fluxit.metadata import md_effective_at

    df = pd.read_csv(path, sep=spec.separator, na_values=list(spec.na_values))
    ts_a, ts_b = spec.timestamp_columns
    missing = [c for c in (ts_a, ts_b) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Biomet file missing {' / '.join(missing)} "
            f"(expected {spec.label} format): {path}"
        )

    def naive_epochs(col: str) -> np.ndarray:
        parsed = pd.to_datetime(df[col].astype(str), format=spec.timestamp_format,
                                errors="raise")
        return parsed.values.astype("datetime64[s]").astype("int64")

    start_naive, end_naive = naive_epochs(ts_a), naive_epochs(ts_b)
    start_utc, state = clock.local_to_utc(start_naive)
    offsets = start_naive - start_utc          # per record, seconds
    end_utc = end_naive - offsets

    bare_columns = _select_stored_columns(list(df.columns))
    if not bare_columns:
        logger.warning("Biomet file %s has no measurement columns.",
                       path.name)
        return pd.DataFrame(), {}

    canonical_units: dict[str, str] = {}
    for i in np.unique(state):
        rows = state == i
        part = df.loc[rows, bare_columns].apply(pd.to_numeric, errors="coerce")
        canon = _harmonize_units(cfg, part, bare_columns, ini_path,
                                 md_flat=md_effective_at(md_index, clock.state_time(int(i))))
        df.loc[rows, bare_columns] = part.to_numpy()
        canonical_units.update(canon)

    out = pd.DataFrame({
        BIOMET_TS_START: start_utc.astype("int64"),
        BIOMET_TS_END: end_utc.astype("int64"),
    })
    for c in bare_columns:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float64").to_numpy()
    out[BIOMET_SOURCE_FILE] = path.name
    return out, canonical_units


def _with_declared_units(md_flat: dict, declared: dict[str, str]) -> dict:
    """The metadata state with a file's declared units as defaults: a
    ``[biomet.vid.*]`` declaration of the column, or of its base name, wins
    (the pair is user-correctable), as for a GHG archive's DATAH units."""
    from fluxit.biomet import _strip_replicate_index
    out = dict(md_flat or {})
    for col, u in declared.items():
        exact = f"biomet.vid.{col}.source_units"
        base_key = f"biomet.vid.{_strip_replicate_index(col.upper())}.source_units"
        if exact not in out and base_key not in out:
            out[exact] = u
    return out


def declared_unit_problems(columns: list[str], md_flat: dict, unreadable: dict[str, str],
                           cfg: dict, ini_path: str, *, ureg=None) -> dict[str, str]:
    """``{column: why}`` for each of ``columns`` that needs converting and
    has no unit FluxIT reads: one the source declares and the registry does
    not read, with no ``[biomet.vid.*]`` declaration over it, or one that
    does not convert to the column's canonical unit. ``why`` follows the
    words "column <name>". Onboarding refuses a file on the first
    (:func:`_check_declared_units`); the metadata gate reports the
    project's ``biomet.columns`` units with it (fluxit-288)."""
    from fluxit.biomet import _strip_replicate_index, biomet_source_unit_for
    from fluxit.config import flag_on
    from fluxit.units import DEFAULT_ENABLED as _D_UNITS
    from fluxit.units import _build_unit_registry
    from fluxit.units_profiles import get_profile_units
    from fluxit.variables_taxonomy import get_biomet_var_type
    problems: dict[str, str] = {}
    if not flag_on(cfg.get("units.enabled", _D_UNITS)):
        return problems
    profile = get_profile_units("SI")
    ureg = ureg if ureg is not None else _build_unit_registry(cfg, ini_path)
    for col in columns:
        canon = profile.get(get_biomet_var_type(col))
        if not canon:
            continue
        declared_in_pair = (f"biomet.vid.{col}.source_units" in md_flat or
                            f"biomet.vid.{_strip_replicate_index(col.upper())}"
                            ".source_units" in md_flat)
        if col in unreadable and not declared_in_pair:
            problems[col] = (
                f"declares the unit '{unreadable[col]}', which FluxIT does not read. "
                f"Declare it in the metadata as [biomet.vid.{col}] source_units = "
                f"<unit> (it converts to {canon}).")
            continue
        src = biomet_source_unit_for(col, md_flat)
        if not src:
            continue
        try:
            ureg.Quantity(1.0, src).to(canon)
        except Exception as e:  # noqa: BLE001 -- pint raises several unrelated types
            problems[col] = (
                f"in '{src}' does not convert to {canon} ({e}). Declare its unit "
                f"in the metadata as [biomet.vid.{col}] source_units = <unit>.")
    return problems


def _check_declared_units(name: str, columns: list[str], md_flat: dict,
                          unreadable: dict[str, str], cfg: dict, ini_path: str) -> None:
    """Refuse a file (``name``, as the message names it) on the first of
    its columns :func:`declared_unit_problems` finds. Never a fall back to
    a naming convention over a unit the file states."""
    problems = declared_unit_problems(columns, md_flat, unreadable, cfg, ini_path)
    if problems:
        col, why = next(iter(problems.items()))
        raise ValueError(f"Biomet file {name}: column {col} {why}")


def _read_declared_under_each_state(path: pathlib.Path, spec: BiometSourceSpec,
                                    cfg: dict, ini_path: str, md_index: dict,
                                    clock: FileClock, layout=None,
                                    ) -> tuple[pd.DataFrame, dict[str, str]]:
    """A table that declares its layout (``fluxit.biomet_tables``: a
    Campbell table's header, or ``layout``, a plain CSV's), placed
    and converted as an ICOS L2 table is: every record put on UTC with the
    UTC offset in force at its own start, and converted with the units of
    its own metadata state -- the pair's ``[biomet.vid.*]`` first, then the
    unit the file declares, then the ICOS naming convention."""
    import numpy as np

    from fluxit import biomet_tables
    from fluxit.biomet import _harmonize_units, _select_stored_columns
    from fluxit.metadata import md_effective_at

    if spec.format == "csv":
        table = biomet_tables.read_csv_table(path, layout)
    else:
        table = biomet_tables.read_campbell_table(
            path, tuple(str(v) for v in spec.na_values))
    if table is None:
        return pd.DataFrame(), {}
    bare_columns = _select_stored_columns(list(table.values.columns))
    if spec.format == "csv":
        dropped = [c for c in table.values.columns if c not in bare_columns]
        if dropped:
            logger.warning("Biomet file %s: biomet.columns names %s, which the "
                           "store does not keep (a statistic "
                           "companion: measured positions are kept separately).",
                           path.name, ", ".join(dropped))
    if not bare_columns:
        logger.warning("Biomet file %s has no measurement columns.", path.name)
        return pd.DataFrame(), {}

    start_utc, state = clock.local_to_utc(table.start)
    end_utc = table.end - (table.start - start_utc)

    values = table.values[bare_columns].copy()
    canonical_units: dict[str, str] = {}
    for i in np.unique(state):
        rows = state == i
        md_flat = _with_declared_units(md_effective_at(md_index, clock.state_time(int(i))),
                                       table.units)
        _check_declared_units(path.name, bare_columns, md_flat, table.unreadable_units,
                              cfg, ini_path)
        part = values.loc[rows, bare_columns].copy()
        canon = _harmonize_units(cfg, part, bare_columns, ini_path, md_flat=md_flat)
        values.loc[rows, bare_columns] = part.to_numpy()
        canonical_units.update(canon)

    out = pd.DataFrame({
        BIOMET_TS_START: start_utc.astype("int64"),
        BIOMET_TS_END: end_utc.astype("int64"),
    })
    for c in bare_columns:
        out[c] = values[c].to_numpy(dtype="float64")
    out[BIOMET_SOURCE_FILE] = path.name
    return out, canonical_units


# ──────────────────────────────────────────────────────────────────────
# The stored columns, predicted from a source's description
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BiometColumn:
    """One biomet column as the store will hold it and the pipeline reads it.

    ``name`` is the store column (and the name ``res.bm`` and the pipeline
    use), ``source`` the column of the source file it is read from (differs
    when the reader renames it), ``source_unit`` / ``unit`` the unit it is
    converted from and to (both None when its source declares no unit, or
    when units are off and it is typed; the same unit when it is an untyped
    column stored as read in the unit its source declares), and
    ``output_name`` its name in the flux output (``biomet_output_names``).
    """
    name: str
    source: str
    source_unit: str | None
    unit: str | None
    output_name: str


@dataclass(frozen=True)
class BiometColumns:
    """What :func:`biomet_stored_columns` predicts for a biomet source.

    ``columns`` in the store's order; ``ignored`` the source columns not
    stored, as ``(source column, why)``; ``complete`` False when the
    prediction rests only on the metadata's ``[biomet.vid.*]`` sections,
    which name the columns that declare a unit and no others; ``problems``
    the reasons onboarding would refuse a Campbell or CSV source (an
    incomplete CSV layout; a unit it cannot read or convert, the first, since
    onboarding stops at it), as onboarding words them.
    """
    format: str
    columns: tuple[BiometColumn, ...]
    ignored: tuple[tuple[str, str], ...]
    complete: bool
    problems: tuple[str, ...] = ()

    @property
    def names(self) -> list[str]:
        """The store column names, in order."""
        return [c.name for c in self.columns]


def _source_pairs(source_columns) -> list[tuple[str, str]]:
    """``source_columns`` as ``(name, unit)`` pairs; a bare name has no unit."""
    out: list[tuple[str, str]] = []
    for item in source_columns:
        if isinstance(item, str):
            out.append((item, ""))
        else:
            name, unit = (tuple(item) + ("",))[:2]
            out.append((str(name or ""), str(unit or "")))
    return out


def _metadata_biomet_columns(md_flat: dict) -> list[str]:
    """The columns the metadata's ``[biomet.vid.<name>]`` sections name."""
    prefix, suffix = "biomet.vid.", ".source_units"
    return list(dict.fromkeys(k[len(prefix):-len(suffix)] for k in md_flat
                              if k.startswith(prefix) and k.endswith(suffix)))


def biomet_stored_columns(cfg: dict, md_flat: dict | None = None,
                          source_columns=None) -> BiometColumns:
    """The biomet columns onboarding will store, and the flux pipeline will
    carry, for one biomet source -- predicted from its description, without
    opening a file.

    The biomet counterpart of ``fluxit.io.profile_stored_columns``, and like
    it the readers' own decisions, not a copy of them: the store names
    (``ghg_biomet_columns``, ``biomet_tables.campbell_header_columns``,
    ``biomet_tables.parse_columns``), the columns kept
    (``biomet._select_stored_columns``), the units declared, read and
    checked (``biomet_tables.declared_units``, ``_with_declared_units``,
    ``_check_declared_units``) and converted
    (``biomet.biomet_conversion_plan``).

    ``cfg`` holds the project's ``[biomet]`` keys as flat ``biomet.*``
    (``format``, and for ``format = csv`` its ``columns``, which declare
    every column). ``md_flat`` is the station's resolved metadata (one
    state, flat ``section.key``): its ``[biomet.vid.*]`` sections give
    source units, and name the columns when nothing else does.
    ``source_columns`` is the source's own column list, as ``(name, unit)``
    pairs or bare names, for the formats whose files carry it: a GHG
    archive's ``-biomet.metadata`` (``ghg_biomet_metadata_columns``), a
    Campbell table's header names and units, an ICOS L2 file's header row.
    Without it, for those formats, the columns are the metadata's and the
    prediction is not ``complete``.

    The metadata is one state: under a metadata timeline whose units change
    with time, the stored columns are the same and a unit is the one in
    force in that state. What a reader leaves out by content -- a Campbell
    column of text, a GHG field past the ones the ``-biomet.metadata``
    describes (LI-COR's checksum ``CHK``) -- a description does not show.
    """
    from fluxit import biomet_tables
    from fluxit.biomet import (
        _select_stored_columns,
        biomet_conversion_plan,
        biomet_output_names,
    )

    md_flat = dict(md_flat or {})
    spec = biomet_source_spec_at(None, cfg)
    fmt = spec.format
    ignored: list[tuple[str, str]] = []
    units: dict[str, str] = {}
    unreadable: dict[str, str] = {}
    complete = True
    problems: list[str] = []

    if fmt == "csv":
        # The layout as onboarding reads it, refused as onboarding refuses it.
        try:
            entries = biomet_tables.csv_layout(cfg).columns
        except ValueError as e:
            problems.append(str(e))
            try:
                entries = biomet_tables.parse_columns(cfg.get("biomet.columns"))
            except ValueError:
                entries = ()
        source ={n: c for n, c, _u in entries}
        units, unreadable = biomet_tables.declared_units((n, u) for n, _c, u in entries)
    elif source_columns is not None:
        pairs = _source_pairs(source_columns)
        if fmt == "ghg":
            names, units = ghg_biomet_columns(pairs)
            raw = [p[0] for p in pairs] + [""] * (len(names) - len(pairs))
            source = {}
            for name, raw_name in zip(names, raw):
                if name in GHG_STAMP_COLUMNS:
                    ignored.append((raw_name or name, "a time stamp"))
                else:
                    source[name] = raw_name or name
        elif fmt == "campbell":
            store, units, unreadable = biomet_tables.campbell_header_columns(
                [p[0] for p in pairs], [p[1] for p in pairs])
            source = {s: c for c, s in store.items()}
            ignored += [(p[0], "a time stamp or record number") for p in pairs
                        if p[0] not in store]
        else:
            source = {p[0]: p[0] for p in pairs}
    else:
        complete = False
        source = {n: n for n in _metadata_biomet_columns(md_flat)}

    names = list(source)
    stored = _select_stored_columns(names)
    for n in names:
        if n and n in spec.timestamp_columns:
            ignored.append((source[n], "a time stamp"))
        elif n not in stored:
            ignored.append((source[n], "a statistic companion"))

    md_units = _with_declared_units(md_flat, units)
    if fmt in _DECLARED_FORMATS or (fmt == "ghg" and source_columns is not None):
        try:
            _check_declared_units("(as described)", stored, md_units, unreadable, cfg,
                                  cfg.get("__ini_path__", ""))
        except ValueError as e:
            problems.append(str(e))
    inp, canon = biomet_conversion_plan(cfg, stored, md_units)
    out_names = biomet_output_names(stored)
    return BiometColumns(
        format=fmt,
        columns=tuple(BiometColumn(n, source[n], inp.get(n), canon.get(n), out_names[n])
                      for n in stored),
        ignored=tuple(ignored),
        complete=complete,
        problems=tuple(problems))


def onboard_biomet(cfg: dict, metadata, syscfg: SysCfg,
                   store: Store) -> Store:
    """Onboard every configured biomet file into ``<store>/biomet/data/``.

    ``metadata`` is the metadata index (one flat state is accepted too). Each
    record is placed in time, and converted, with the metadata in force at
    its own time.

    Rebuilds the whole biomet stream whenever any source file, or the
    metadata it is placed and converted with, has changed, rather than
    patching the months a changed file touches. A month can hold records from
    several files, and monthly parquets are written whole, so a partial
    rebuild would have to merge — and biomet is small enough (a year of
    half-hourly records is ~17k rows) that re-reading everything costs less
    than the machinery to avoid it. When nothing has changed, nothing is
    written.

    With ``biomet.retain_removed_sources``, stored canonical records from
    sources outside the configured set are kept. Hashes and metadata/layout
    signatures remain per source, so re-adding one can still require a read.
    Sources still configured replace their own records as usual.

    Returns the store.
    """
    ini_path = cfg.get("__ini_path__", "")
    from fluxit.config import flag_on
    retain_removed = flag_on(cfg.get("biomet.retain_removed_sources", False))
    files = resolve_biomet_files(cfg, ini_path)
    if not files:
        logger.info("No biomet source files configured; nothing to onboard. "
                    "Set biomet.data_file, biomet.data_files or biomet.data_dir.")
        return store

    missing = [p for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Biomet source file(s) not found: "
            + ", ".join(str(p) for p in missing))

    md_index = _as_md_index(metadata)
    clock = FileClock.from_index(md_index, cfg)
    md_signature = _biomet_metadata_signature(md_index, clock)
    spec = biomet_source_spec_at(None, cfg)
    layout = None
    if spec.format == "csv":
        # The declaration is read, and refused when incomplete, before any
        # file is opened.
        from fluxit.biomet_tables import csv_layout
        layout = csv_layout(cfg)
    if spec.format in _DECLARED_FORMATS:
        # How such a file is read is part of what it was onboarded with: a
        # store onboarded under another format or layout is not up to date.
        import hashlib
        how = spec.format if layout is None else f"{spec.format}|{layout.signature()}"
        md_signature = hashlib.sha1(f"{md_signature}|{how}".encode()).hexdigest()
    period = _period_signature(cfg)
    if period:
        # Every source is cut to the period record by record (below), so the
        # period is part of what it was onboarded with: a table's hash, or a
        # multi-period archive's, does not change with it.
        import hashlib
        md_signature = hashlib.sha1(f"{md_signature}|{period}".encode()).hexdigest()

    # The sources left out whole -- archives placed outside the period, and
    # sources none of whose records overlaps it -- and those that yielded no
    # records, for their notes in onboard_notes.
    outside: list[str] = []
    no_records: list[str] = []
    if spec.format == "ghg":
        # An archive is one slot, placed by its name like the EC stream's,
        # so the onboarding period bounds it the same way -- before any
        # archive is hashed or opened. A whole-period table (icos_l2) is
        # not a slot and is read whole.
        files = _archives_in_window(files, cfg, clock, left_out=outside)
        if not files:
            note = _biomet_outside_note(outside, cfg)
            logger.info("%s", note.message)
            logger.info("No biomet archive lies in the onboarding period; "
                        "nothing to onboard.")
            if _keep_biomet_notes(store, [note]):
                store.save_manifest()
            return store

    hashes = {p.name: fast_file_hash(p) for p in files}
    previous_hashes = store.manifest.biomet_files
    previous_metadata = {
        name: store.manifest.biomet_file_metadata.get(name, store.manifest.biomet_metadata)
        for name in previous_hashes}
    same_sources = (all(previous_hashes.get(name) == digest for name, digest in hashes.items())
                    if retain_removed else hashes == previous_hashes)
    unchanged = (same_sources
                 and all(previous_metadata.get(name) == md_signature for name in hashes)
                 and store.biomet_months_present())
    if unchanged:
        logger.info("Biomet unchanged (%d file(s)); store is up to date.",
                    len(files))
        # Nothing is read, so what the last read found stands. Only which
        # archives the period leaves out is decided again, by their names: an
        # archive another one beside it was added for, say. (An archive the
        # period admits by name has its first period inside it, so none is
        # found wholly outside only by reading it.)
        if spec.format == "ghg":
            note = _biomet_outside_note(outside, cfg)
            if note is not None:
                logger.info("%s", note.message)
            last = [n for n in store.manifest.onboard_notes
                    if n.get("code") == "biomet-no-records"]
            if _keep_biomet_notes(store, [note, *last]):
                store.save_manifest()
        return store

    logger.info("Onboarding %d biomet file(s) [%s].", len(files), spec.label)

    frames: list[pd.DataFrame] = []
    units: dict[str, str] = {}
    if retain_removed and store.has_biomet():
        prior = store.read_biomet()
        retained = prior.loc[~prior[BIOMET_SOURCE_FILE].isin(hashes)].copy()
        if not retained.empty:
            frames.append(retained)
            units.update(store.manifest.biomet_units)
            logger.info("Keeping %d biomet records from sources no longer configured.",
                        len(retained))
    for p in files:
        if spec.format == "ghg":
            df, canon = _read_archive_under_its_state(
                p, spec, cfg, ini_path, md_index, clock)
        elif spec.format in _DECLARED_FORMATS:
            df, canon = _read_declared_under_each_state(
                p, spec, cfg, ini_path, md_index, clock, layout)
        else:
            df, canon = _read_table_under_each_state(
                p, spec, cfg, ini_path, md_index, clock)
        # A table spans as long as it was logged, and a GHG archive of several
        # periods as long as its periods, often past the period the raw
        # stream is onboarded for: only the records that overlap it are
        # stored, as only the raw files inside it are.
        n_read = len(df)
        df = _records_in_period(df, cfg, clock)
        if len(df) < n_read:
            logger.info("  %s: %d of %d records lie outside the onboarding period.",
                        p.name, n_read - len(df), n_read)
        if n_read == 0:
            no_records.append(p.name)
        elif df.empty:
            outside.append(p.name)
        if df.empty:
            continue
        frames.append(df)
        units.update(canon)
        logger.info("  %s: %d records, %d columns.",
                    p.name, len(df), len(df.columns) - 3)

    outside_note = _biomet_outside_note(outside, cfg)
    no_records_note = _biomet_no_records_note(no_records)
    if outside_note is not None:
        logger.info("%s", outside_note.message)
    if no_records_note is not None:
        logger.warning("%s", no_records_note.message)
    notes_changed = _keep_biomet_notes(store, [outside_note, no_records_note])

    combined = _resolve_overlaps(frames)
    if combined.empty:
        logger.warning("Biomet source files yielded no usable records; "
                       "nothing written.")
        if notes_changed:
            store.save_manifest()
        return store

    # Partition by the month of each record's start, so a record is written
    # exactly once even when it straddles a month boundary.
    month = pd.to_datetime(combined[BIOMET_TS_START], unit="s", utc=True)
    month_keys = month.dt.strftime("%Y-%m")

    # Months that existed before but are no longer covered would otherwise
    # linger and be read back as real data.
    stale = set(store.biomet_months_present()) - set(month_keys.unique())
    for m in sorted(stale):
        store.biomet_month_path(m).unlink()
        logger.info("Removed biomet month %s (no longer covered by any source).", m)

    written: list[str] = []
    for m, part in combined.groupby(month_keys, sort=True):
        store.write_biomet_month(str(m), part.reset_index(drop=True))
        written.append(str(m))

    store.manifest.biomet_files = {**(previous_hashes if retain_removed else {}), **hashes}
    store.manifest.biomet_file_metadata = {
        **(previous_metadata if retain_removed else {}),
        **{name: md_signature for name in hashes}}
    store.manifest.biomet_months = written
    store.manifest.biomet_units = units
    store.manifest.biomet_metadata = md_signature
    store.manifest.biomet_column_schema = [
        c for c in combined.columns
        if c not in {BIOMET_TS_START, BIOMET_TS_END, BIOMET_SOURCE_FILE}
    ]
    store.save_manifest()

    logger.info("Biomet onboarding complete: %d records across %d month(s).",
                len(combined), len(written))
    return store

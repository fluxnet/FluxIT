"""Identify: what a path holds, and how FluxIT would read it.

The FluxIT store is the only way data enters a host, and recognising a
file is reading it, so the recognising is done here, once. Given folders
(walked through their subfolders by default) and files, :func:`identify` says
for every file what it is and how FluxIT would read it, then groups the
result the way the onboarding INI takes it:

``raw``
    raw EC data, by reader: a LI-COR GHG archive (with its embedded
    metadata), a Campbell TOB1 or TOB3 time series, an EasyFlux DL ``.tar``
    bundle, delimited text named per slot (with the ``file_name_template`` it
    infers) or text holding several days -> ``[io] raw_data_dir``;
``base_metadata``
    a FluxIT metadata INI (``[metadata] base_file``), an EddyPro
    ``.metadata`` (``python -m fluxit.ep2fluxit``), the metadata embedded in
    GHG archives (``python -m fluxit.build_metadata_timeline --from-ghg``);
``changes`` / ``overrides``
    a change-log CSV (``changes.path``), a corrections CSV
    (``overrides.path``), an EddyPro dynamic-metadata file (``ep2fluxit``);
``biomet``
    by format: ICOS L2 Meteo, the biomet embedded in GHG archives, an
    EddyPro biomet CSV (``ep2fluxit``), a Campbell summary table, a plain CSV.

Anything else is ``ignored``, with the reason. A kind FluxIT recognises but
cannot read yet is named all the same, its role marked ``readable = False``
with "no reader yet". Two candidates for one slot are a **conflict**; nothing
FluxIT can read is the **empty** case. Both are named as such.

Reading is a sniff, never the payload: a zip's member list and its small
``.metadata`` member, a tar's member list and each member's first line, a
Campbell TOB3's ASCII header (checked by its reader), a text file's first 16 KiB and
last 4 KiB, a Campbell binary's ASCII header and the first and last record
(TOB1) or frame header (TOB3). Times are given as each file states them --
the logger's or the file name's clock, no time zone applied.

CLI::

    python -m fluxit.identify <path> [<path> ...] [--no-recursive]
        [--json | --files] [--out result.json]
"""
# Every time here is a file's own clock -- a logger's, a file name's --
# which carries no zone; naive datetimes are the honest type for it.
# ruff: noqa: DTZ001, DTZ007, DTZ901
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import pairwise
from typing import Any

from fluxit import name_template

SCHEMA_VERSION = 1

GROUPS = ("raw", "base_metadata", "changes", "overrides", "biomet")

GROUP_TITLES = {
    "raw": "raw sources",
    "base_metadata": "base metadata",
    "changes": "changes",
    "overrides": "overrides",
    "biomet": "biomet",
}

# What each kind is, for a person. The key is the stable name the JSON uses.
KINDS: dict[str, str] = {
    "ghg": "LI-COR GHG archive",
    "ghg-multi": "LI-COR GHG archive holding several half hours",
    "tob1": "Campbell TOB1 time series",
    "tob3": "Campbell TOB3 time series",
    "dl-bundle": "EasyFlux DL bundle (.tar)",
    "text-slot": "delimited text, one file per slot",
    "text-multiday": "delimited text holding several days",
    "eddypro-metadata": "EddyPro .metadata",
    "eddypro-biomet-metadata": "EddyPro biomet .metadata",
    "eddypro-dynamic-metadata": "EddyPro dynamic metadata",
    "fluxit-metadata": "FluxIT metadata INI",
    "fluxit-changes": "FluxIT metadata changes CSV",
    "fluxit-overrides": "FluxIT metadata overrides CSV",
    "icos-l2": "ICOS L2 Meteo CSV",
    "eddypro-biomet": "EddyPro biomet CSV",
    "campbell-table": "Campbell summary table",
    "biomet-csv": "plain biomet CSV",
    "eddypro-project": "EddyPro project file",
    "fluxit-project": "FluxIT project INI",
    "licor-data": "LI-COR .data table",
    "campbell-record": "Campbell table of one record",
    "campbell-station-config": "Campbell station configuration",
    "campbell-station-config-sidecar": "FluxIT keys beside a Campbell station configuration",
    "unrecognised": "not recognised",
}

NO_READER = "no reader yet"

#: The kinds that are raw EC data, whatever their reader can do with them today.
RAW_KINDS = frozenset({"ghg", "ghg-multi", "tob1", "tob3", "dl-bundle",
                       "text-slot", "text-multiday"})

_HEAD_BYTES = 16 * 1024
_TAIL_BYTES = 4 * 1024
_INI_MAX_BYTES = 2 * 1024 * 1024
# Below one second between records a series is high-frequency (raw EC data);
# at a second or more it is a summary table (biomet, fluxes, diagnostics).
_HF_MAX_INTERVAL_S = 1.0
# A text file whose own time stamps span more than this holds several days and
# is "multi-day" text, which onboarding cuts into pieces by its stamps; up to
# it, it is read as one file. A day and a chunk, so a day file holding a few
# samples too many stays one file: fluxit.multiday_text.MULTIDAY_SPAN_SECONDS,
# kept here as a number so identify imports nothing heavy (a test pins both).
_MULTIDAY_SPAN = timedelta(days=1, minutes=5)
# A headerless or timeless table is taken for raw EC data only from this many
# (estimated) rows: a half hour at 1 Hz is 1800.
_MIN_RAW_ROWS = 1000
_CS_EPOCH = datetime(1990, 1, 1)

_EXT_READERS = (".csv", ".txt", ".dat")  # the delimited-text readers of onboard


# ──────────────────────────────────────────────────────────────────────
# Result types
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Role:
    """One way a file feeds the onboarding INI."""
    group: str                 # one of GROUPS
    how: str                   # how FluxIT reads it, in words
    readable: bool             # FluxIT has the reader today
    reason: str = ""           # why not, when it is not readable
    candidate: str = ""        # the grouped candidate it belongs to

    def to_dict(self) -> dict:
        return {"group": self.group, "how": self.how, "readable": self.readable,
                "reason": self.reason, "candidate": self.candidate}


@dataclass
class FileId:
    """What one file is and how FluxIT would read it."""
    path: str
    kind: str
    what: str
    roles: list[Role] = field(default_factory=list)
    reason: str = ""           # for an ignored file: why
    details: dict = field(default_factory=dict)
    start: datetime | None = None
    end: datetime | None = None

    @property
    def ignored(self) -> bool:
        return not self.roles

    @property
    def name(self) -> str:
        return pathlib.Path(self.path).name

    def to_dict(self) -> dict:
        return {"path": self.path, "name": self.name, "kind": self.kind,
                "what": self.what, "roles": [r.to_dict() for r in self.roles],
                "ignored": self.ignored, "reason": self.reason,
                "start": _iso(self.start), "end": _iso(self.end),
                "details": _jsonable(self.details)}


@dataclass
class Candidate:
    """One way to fill one group of the onboarding INI."""
    id: str
    group: str
    kind: str
    what: str
    how: str
    readable: bool
    reason: str = ""
    files: list[str] = field(default_factory=list)
    copies: list[str] = field(default_factory=list)   # identical copies, not read
    first: datetime | None = None
    last: datetime | None = None
    ini: dict = field(default_factory=dict)
    command: list[str] = field(default_factory=list)
    supplement: bool = False   # completes the base, does not compete for it
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "group": self.group, "kind": self.kind,
                "what": self.what, "how": self.how, "readable": self.readable,
                "reason": self.reason, "n_files": len(self.files),
                "first": _iso(self.first), "last": _iso(self.last),
                "ini": _jsonable(self.ini), "command": list(self.command),
                "supplement": self.supplement, "notes": list(self.notes),
                "files": list(self.files), "copies": list(self.copies)}


@dataclass
class Conflict:
    """Two (or more) candidates for one slot."""
    group: str
    candidates: list[str]
    what: str
    examples: list[list[str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"group": self.group, "candidates": list(self.candidates),
                "what": self.what, "examples": [list(e) for e in self.examples]}


@dataclass
class IdentifyResult:
    paths: list[str]
    recursive: bool
    files: list[FileId]
    groups: dict[str, list[Candidate]]
    conflicts: list[Conflict]
    missing: list[str]
    skipped: list[dict]
    notes: list[str]
    #: Each distinct Campbell station configuration found (a loose table or
    #: a bundle's metadata table), mapped to metadata keys
    #: (``fluxit.campbell_station.StationConfiguration.to_dict``) with the
    #: ``files`` that carry it, in file order.
    station_configuration: list[dict] = field(default_factory=list)

    @property
    def ignored(self) -> list[FileId]:
        return [f for f in self.files if f.ignored]

    @property
    def empty(self) -> bool:
        """Nothing FluxIT can read: no readable candidate in any group."""
        return not any(c.readable for cands in self.groups.values()
                       for c in cands)

    def to_dict(self) -> dict:
        return {
            "fluxit_identify": SCHEMA_VERSION,
            "paths": list(self.paths),
            "recursive": self.recursive,
            "empty": self.empty,
            "summary": summary_line(self),
            "groups": {g: [c.to_dict() for c in self.groups.get(g, [])]
                       for g in GROUPS},
            "conflicts": [c.to_dict() for c in self.conflicts],
            "ignored": [{"path": f.path, "name": f.name, "kind": f.kind,
                         "what": f.what, "reason": f.reason}
                        for f in self.ignored],
            "missing": list(self.missing),
            "skipped": list(self.skipped),
            "notes": list(self.notes),
            "station_configuration": _jsonable(self.station_configuration),
            "files": [f.to_dict() for f in self.files],
        }

    def to_json(self, indent: int | None = 1) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


def _iso(t: datetime | None) -> str | None:
    return None if t is None else t.isoformat()


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, pathlib.Path):
        return str(v)
    return v


# ──────────────────────────────────────────────────────────────────────
# Small readers
# ──────────────────────────────────────────────────────────────────────

def _read_head(path: pathlib.Path, n: int = _HEAD_BYTES) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


def _read_tail(path: pathlib.Path, size: int, n: int = _TAIL_BYTES) -> bytes:
    with open(path, "rb") as f:
        f.seek(max(0, size - n))
        return f.read(n)


def _decode(b: bytes) -> str:
    return b.decode("utf-8", errors="replace").removeprefix("﻿")


def _head_lines(head: bytes, size: int) -> list[str]:
    """The complete lines of a file's head: the last is dropped when the head
    stops inside it."""
    lines = _decode(head).splitlines()
    if len(head) < size and lines:
        lines = lines[:-1]
    return lines


def _last_line(path: pathlib.Path, size: int) -> str | None:
    """The file's last non-empty line, from its tail."""
    tail = _decode(_read_tail(path, size))
    lines = [ln for ln in tail.splitlines() if ln.strip()]
    if size > _TAIL_BYTES and len(lines) > 1:
        lines = lines[1:]   # the first line of a tail is partial
    elif size > _TAIL_BYTES:
        return None
    return lines[-1] if lines else None


_TIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M",
    "%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M",
)
# Compact stamps by their digit count: strptime takes one digit for a field
# when it can, and would read 202211230030 as 00:03:00 under %Y%m%d%H%M%S.
_COMPACT_TIME_RE = re.compile(r"^(\d{12})(\d{2})?(\.\d{1,6})?$")


def _parse_time(text: str) -> datetime | None:
    s = text.strip().strip('"').strip()
    if not s or len(s) < 12:
        return None
    m = _COMPACT_TIME_RE.match(s)
    if m:
        d = m.group(1)
        try:
            t = datetime(int(d[:4]), int(d[4:6]), int(d[6:8]), int(d[8:10]),
                         int(d[10:12]), int(m.group(2) or 0))
        except ValueError:
            return None
        frac = m.group(3)
        return t + timedelta(microseconds=int(frac[1:].ljust(6, "0"))) \
            if frac else t
    for fmt in _TIME_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _time_format(text: str) -> str | None:
    """The strftime format that reads ``text`` as :func:`_parse_time` does:
    what a profile's ``[vid.TIMESTAMP@<handle>] format`` takes."""
    s = text.strip().strip('"').strip()
    m = _COMPACT_TIME_RE.match(s)
    if m:
        if _parse_time(s) is None:
            return None
        return ("%Y%m%d%H%M" + ("%S" if m.group(2) else "")
                + (".%f" if m.group(3) else ""))
    for fmt in _TIME_FORMATS:
        try:
            datetime.strptime(s, fmt)
            return fmt
        except ValueError:
            continue
    return None


def _is_number(tok: str) -> bool:
    t = tok.strip().strip('"').strip()
    if not t:
        return False
    try:
        float(t)
        return True
    except ValueError:
        return t.upper() in {"NAN", "INF", "-INF", "+INF", "NA"}


def _sniff_separator(line: str) -> str | None:
    counts = {s: line.count(s) for s in (",", "\t", ";")}
    sep, n = max(counts.items(), key=lambda kv: kv[1])
    if n > 0:
        return sep
    return " " if len(line.split()) > 1 else None


def _split(line: str, sep: str) -> list[str]:
    if sep == " ":
        return line.split()
    return [c.strip() for c in next(csv.reader([line], delimiter=sep))]


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ignored(path: pathlib.Path, kind: str, reason: str,
             what: str | None = None, **details) -> FileId:
    return FileId(str(path), kind, what or KINDS.get(kind, kind), [],
                  reason=reason, details=details)


# ──────────────────────────────────────────────────────────────────────
# File names: the stamp a name carries, and the template that reads it
# ──────────────────────────────────────────────────────────────────────

# A date-time stamp in a name: a year (four digits or two), a date (month and
# day, or the day of the year), hour, minute, optional seconds, with the
# separators a logger writes between them (none included). One pattern per
# form the template grammar (fluxit.name_template) reads.
_STAMP_TIME = (r"(?P<s2>[-_T. ]?)(?P<H>\d{2})(?P<s3>[-_:.]?)(?P<M>\d{2})"
               r"(?:(?P=s3)(?P<S>\d{2}))?(?!\d)")
_STAMP_RES = tuple(re.compile(year + date + _STAMP_TIME) for year in (
    r"(?P<y>\d{4})", r"(?P<y>\d{2})") for date in (
    r"(?P<s1>[-_.]?)(?P<m>\d{2})(?P=s1)(?P<d>\d{2})",
    r"(?P<s1>[-_.]?)(?P<j>\d{3})"))
# A stamp's groups and the token each is written as; the year's by its length.
_GROUP_TOKENS = {"m": "mm", "d": "dd", "j": "ddd", "H": "HH", "M": "MM"}


def _stamp_matches(name: str) -> list[re.Match]:
    """Every plausible date-time stamp in a name, overlapping ones included
    (``..._20230504_2023_05_01_0000`` holds two), in every form the grammar
    reads: ``2023-05-01``, ``230501``, ``2023121``, ``23121``."""
    out = []
    for pos in range(len(name)):
        if not name[pos].isdigit() or (pos and name[pos - 1].isdigit()):
            continue
        for stamp_re in _STAMP_RES:
            m = stamp_re.match(name, pos)
            if not m:
                continue
            g = m.groupdict()
            try:
                name_template.stamp(g["y"], g["H"], g["M"], month=g.get("m"),
                                    day=g.get("d"), day_of_year=g.get("j"))
            except ValueError:
                continue
            out.append(m)
    return out


def _template_of(name: str, m: re.Match, names: Sequence[str] = ()) -> str:
    """The name with the stamp's year..minute replaced by the template
    grammar's tokens and its seconds by ``??``; outside the stamp, ``?``
    wherever one of ``names`` differs from it -- a whole run of digits when
    one of its digits does (a counter, a card date) -- and the name's own
    text where they all agree, except letters that spell a token
    (:func:`fluxit.name_template.compose`)."""
    spans = [(m.span("y"), "yyyy" if len(m["y"]) == 4 else "yy")]
    spans += [(m.span(g), t) for g, t in _GROUP_TOKENS.items()
              if m.groupdict().get(g) is not None]
    stamp_at = {i for (a, b), _t in spans for i in range(a, b)}
    wild = set(range(*m.span("S"))) if m["S"] is not None else set()
    stamp_at |= wild
    for other in names:
        if len(other) == len(name):
            wild |= {i for i, (c, o) in enumerate(zip(name, other, strict=True))
                     if c != o and i not in stamp_at}
    for i in sorted(wild - stamp_at):
        if name[i].isdigit():
            for step in (-1, 1):
                j = i + step
                while 0 <= j < len(name) and name[j].isdigit() and j not in stamp_at:
                    wild.add(j)
                    j += step
    # the name's own letters may spell a token (eddypro's dd, Hamm's mm):
    # compose writes ? over them, so the template reads only the stamp's
    token_at = {a: (b, token) for (a, b), token in spans}
    segments: list[tuple[str, bool]] = []
    i = 0
    while i < len(name):
        if i in token_at:
            b, token = token_at[i]
            segments.append((token, True))
            i = b
            continue
        segments.append((name_template.WILDCARD if i in wild else name[i], False))
        i += 1
    return name_template.compose(segments)


def _skeleton(name: str) -> str:
    return re.sub(r"\d", "#", name)


def infer_template(names: Sequence[str]) -> tuple[str | None, str]:
    """The ``file_name_template`` that reads a time from each of ``names``
    (one name shape), and why not when there is none.

    The stamp chosen is the one whose times vary across the names -- a card
    date that two dumps share is not the slot's -- and, among equals, the one
    nearest the end of the name. The template keeps the names' own text
    where they agree and writes ``?`` where they differ outside the stamp
    (:func:`_template_of`). Every name is read back through
    :func:`fluxit.timeline.extract_timestamp_from_filename`, the function
    onboarding places files with, so the template is one FluxIT reads.
    """
    from fluxit.timeline import extract_timestamp_from_filename
    if not names:
        return None, "no names"
    first = names[0]
    matches = _stamp_matches(first)
    if not matches:
        return None, ("no date and time (year, month, day, hour, minute) in "
                      "the file name")
    best: tuple | None = None
    for m in matches:
        template = _template_of(first, m, names)
        times = set()
        ok = True
        for nm in names:
            try:
                times.add(extract_timestamp_from_filename(
                    nm, {"file_name_template": template}))
            except (ValueError, IndexError, re.error):
                # no match, a token missing, or a literal run that reads as
                # a token twice: the grammar cannot say this name
                ok = False
                break
        if not ok:
            continue
        # among stamps ending at one place, the longest: 2023_05_01_121500
        # is 1 May 12:15, not 12 January 2005 at 15:00 read from 05_01_1215
        score = (len(times), m.end(), -m.start())
        if best is None or score > best[0]:
            best = (score, template)
    if best is None:
        return None, (f"the template grammar ({' '.join(name_template.TOKENS)}) "
                      "cannot read the time in the file name")
    return best[1], ""


def template_raw_kinds(template: str) -> frozenset[str]:
    """The raw kinds a ``file_name_template`` declares, by the reader its
    extension names: a ``.ghg`` template LI-COR archives, a ``.tar`` one
    EasyFlux DL bundles, a ``.csv`` / ``.txt`` one delimited text, a ``.dat``
    one delimited text or a Campbell binary. A template with another
    extension, or none, names no reader, and declares every raw kind.
    """
    ext = pathlib.PurePath(template).suffix.lower()
    if ext == ".ghg":
        return frozenset({"ghg", "ghg-multi"})
    if ext == ".tar":
        return frozenset({"dl-bundle"})
    if ext in _EXT_READERS:
        text = frozenset({"text-slot", "text-multiday"})
        return (text | {"tob1", "tob3"}) if ext == ".dat" else text
    return RAW_KINDS


# ──────────────────────────────────────────────────────────────────────
# Per file
# ──────────────────────────────────────────────────────────────────────

def identify_file(path: str | os.PathLike) -> FileId:
    """What one file is and how FluxIT would read it, from a sniff.

    Per-slot text gets its ``file_name_template`` from its own name here;
    :func:`identify` infers it over every file of one name shape instead.
    """
    p = pathlib.Path(path)
    try:
        size = p.stat().st_size
    except OSError as e:
        return _ignored(p, "unrecognised", f"cannot be read: {e}")
    if size == 0:
        return _ignored(p, "unrecognised", "empty file")
    ext = p.suffix.lower()
    try:
        if ext == ".ghg":
            return _identify_ghg(p)
        if ext == ".tar":
            return _identify_tar(p)
        if ext == ".parquet":
            return _identify_parquet(p)
        head = _read_head(p)
        if head.startswith(b'"TOB1"'):
            return _identify_tob1(p, size)
        if head.startswith(b'"TOB3"'):
            return _identify_tob3(p, size, head)
        if head.startswith(b'"TOA5"'):
            return _identify_toa5(p, size, head)
        if head.startswith(b"PK\x03\x04"):
            return _ignored(p, "unrecognised", "a zip archive: FluxIT reads "
                            "zip archives only as LI-COR .ghg")
        if b"\x00" in head[:4096]:
            return _ignored(p, "unrecognised", "binary, not a format FluxIT "
                            "reads")
        text = _decode(head)
        if re.search(r"(?m)^\s*\[[^\]\n]+\]\s*$", text[:4096]):
            return _identify_ini(p, size)
        if ext == ".json" or text.lstrip()[:1] in ("{",):
            return _ignored(p, "unrecognised", "JSON, not a format FluxIT reads")
        return _identify_text(p, size, head)
    except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError,
            struct.error, UnicodeError, csv.Error) as e:
        return _ignored(p, "unrecognised", f"could not be sniffed: {e}")


# ── LI-COR GHG ────────────────────────────────────────────────────────

_FILE_DURATION_RE = re.compile(r"(?m)^\s*file_duration\s*=\s*([0-9.]+)")


def _ghg_logger_key(name: str) -> str:
    from fluxit.build_metadata_timeline import _TS_RE
    return _TS_RE.sub("*", name, count=1)


def _ghg_column_names(meta_text: str) -> tuple[list[str], list[str]] | None:
    """A GHG archive's columns as its embedded ``.metadata`` names them:
    ``(col_<N>_variable ..., col_<N>_instrument ...)`` after the DATA token
    every data row starts with (named by ``data_label``), the order of the
    profile the scrape writes. Never the ``.data`` member's header line: for
    a GHG archive the ``.metadata`` is the description. None when the text
    does not parse or describes no column."""
    import configparser

    from fluxit.ep2fluxit._common import parse_ep_ini_text
    from fluxit.ep2fluxit._metadata import file_column_names

    try:
        sections = parse_ep_ini_text(meta_text)
    except configparser.Error:
        return None
    descr = sections.get("FileDescription") or sections.get("filedescription") or {}
    names, instruments = file_column_names(descr, prefix_tokens=1)
    return (names, instruments) if len(names) > 1 else None


def _identify_ghg(p: pathlib.Path) -> FileId:
    from fluxit.build_metadata_timeline import _TS_RE, _template_from_name
    try:
        zf = zipfile.ZipFile(p)
    except zipfile.BadZipFile:
        return _ignored(p, "unrecognised", "named .ghg but not a zip archive")
    with zf:
        names = zf.namelist()
        low = [(n, n.lower()) for n in names]
        data = [n for n, lo in low if lo.endswith(".data")
                and not lo.endswith("-biomet.data")]
        meta = [n for n, lo in low if lo.endswith(".metadata")
                and not lo.endswith("-biomet.metadata")]
        bdata = [n for n, lo in low if lo.endswith("-biomet.data")]
        bmeta = [n for n, lo in low if lo.endswith("-biomet.metadata")]
        duration = None
        columns: tuple[list[str], list[str]] | None = None
        if meta:
            meta_text = zf.read(meta[0]).decode("utf-8", errors="replace")
            m = _FILE_DURATION_RE.search(meta_text)
            if m:
                duration = float(m.group(1))
            columns = _ghg_column_names(meta_text)
    if not data:
        return _ignored(p, "unrecognised", "a zip archive with no EC .data "
                        "member: not a GHG archive FluxIT reads",
                        what="zip archive named .ghg")
    details: dict[str, Any] = {
        "data_members": len(data), "metadata_members": meta,
        "biomet_metadata_members": bmeta, "biomet": bool(bdata),
        "file_duration_minutes": duration, "logger": _ghg_logger_key(p.name)}
    if columns is not None:
        # The columns as the scraped profile takes them, named by the
        # embedded .metadata (the first period's, in a multi-period archive).
        details["columns"], details["column_instruments"] = columns
    stamp = _TS_RE.search(p.name)
    if len(data) > 1:
        stamps = sorted(_parse_member_stamp(n) for n in data
                        if _parse_member_stamp(n) is not None)
        start = stamps[0] if stamps else None
        end = (stamps[-1] + timedelta(minutes=duration)
               if stamps and duration else None)
        if stamps:
            details["logger"] = _ghg_logger_key(pathlib.Path(data[0]).name)
            # The template a one-period archive of this logger carries, which
            # the scrape gives the metadata; this archive is placed by its
            # stamps, not by it.
            details["template"] = _template_from_name(
                pathlib.PurePosixPath(data[0]).stem + p.suffix)
        details["periods"] = len(data)
        roles = [Role("raw", "onboard reads it in 30-minute pieces cut by its "
                      "members' own Date and Time (.ghg reader, "
                      "fluxit.ghg_archive) under the scraped profile of each "
                      "period", True)]
        if meta and stamps:
            roles.append(Role("base_metadata", "the scrape reads each period's "
                              ".metadata, dated by its member's name "
                              "(build_metadata_timeline --from-ghg)", True))
        elif meta:
            roles.append(Role("base_metadata", "", False,
                              "its members' names carry no time stamp "
                              "(yyyy-mm-ddTHHMMSS): the scrape skips them"))
        if bdata:
            roles.append(Role("biomet", "onboard_biomet reads each period's "
                              "-biomet.data member ([biomet] format = ghg)", True))
        return FileId(str(p), "ghg-multi",
                      f"{KINDS['ghg-multi']} ({len(data)} EC .data members)",
                      roles, details=details, start=start, end=end)
    what = KINDS["ghg"] + (" with embedded metadata" if meta else
                           ", no embedded metadata")
    if bdata:
        what += " and biomet"
    if stamp is None:
        why = ("its name carries no time stamp (yyyy-mm-ddTHHMMSS): the scrape "
               "skips it and onboarding cannot place it")
        roles = [Role("raw", "", False, why)]
        if meta:
            roles.append(Role("base_metadata", "", False, why))
        if bdata:
            roles.append(Role("biomet", "", False, why))
        return FileId(str(p), "ghg", what, roles, details=details)
    y, mo, dd, hh, mi, ss = (int(x) for x in stamp.groups())
    start = datetime(y, mo, dd, hh, mi, ss)
    end = start + timedelta(minutes=duration) if duration else None
    details["template"] = _template_from_name(p.name)
    roles = [Role("raw", "onboard reads the EC .data member (.ghg reader) "
                  "under the scraped profile; the name's time stamp places it",
                  True)]
    if not meta:
        roles[0].reason = ("no embedded .metadata: the scrape skips it, so its "
                           "description must come from elsewhere")
    else:
        roles.append(Role("base_metadata", "the scrape reads the embedded "
                          ".metadata into a base INI + changes CSV "
                          "(build_metadata_timeline --from-ghg)", True))
    if bdata:
        roles.append(Role("biomet", "onboard_biomet reads the embedded "
                          "-biomet.data member ([biomet] format = ghg)", True))
    return FileId(str(p), "ghg", what, roles, details=details,
                  start=start, end=end)


def _parse_member_stamp(member: str) -> datetime | None:
    from fluxit.build_metadata_timeline import _TS_RE
    m = _TS_RE.search(pathlib.PurePosixPath(member).name)
    if not m:
        return None
    try:
        return datetime(*(int(x) for x in m.groups()))
    except ValueError:
        return None


# ── EasyFlux DL bundle ────────────────────────────────────────────────

_DL_TABLE_RE = re.compile(r"^(?P<serial>[^.]+)\.(?P<table>[A-Za-z_]+?)_\d+\.dat$")


_DL_TABLE_TITLES = {"time_series": "Time_Series", "biomet": "Biomet",
                    "metadata": "MetaData"}


def _identify_tar(p: pathlib.Path) -> FileId:
    # The members are known by their own header, as the reader knows them
    # (fluxit.dl_bundle); the member's name only gives the logger serial
    # when its header does not.
    from fluxit import dl_bundle, tob1
    found = dl_bundle.tables(p)
    with tarfile.open(p) as tf:
        members = [m.name for m in tf.getmembers() if m.isfile()]
        if dl_bundle.TIME_SERIES not in found:
            return _ignored(p, "unrecognised", "a tar archive without an "
                            "EasyFlux Time_Series table", what="tar archive",
                            members=members[:20])
        series = found[dl_bundle.TIME_SERIES]
        info = tf.getmember(series[0])
        fh = tf.extractfile(info)
        serial = None
        columns: list[str] = []
        fmt = ""
        start = end = None
        n = 0
        if fh is not None:
            env = tob1._parse_csv_line(fh.readline(512).decode("ascii", "replace").strip())
            fmt = env[0] if env else ""
            serial = env[3] if len(env) > 3 and env[3] else None
            if fmt == dl_bundle.TOB1:
                columns = tob1._parse_csv_line(
                    fh.readline(8192).decode("ascii", "replace").strip())
                fh.seek(0)
                times = _tob1_times(fh, info.size)
                if times is not None:
                    start, end, n = times[0], times[2], times[3]
    if fmt == dl_bundle.TOB3 and len(series) == 1:
        # Campbell's TAR: a TOB3 member of about a megabyte, decoded whole
        # by the reader onboarding uses (a pre-sized or part-filled table
        # is read to its last record)
        try:
            ts, _hdr = dl_bundle.read_table(p)
        except dl_bundle.BundleError as e:
            return _ignored(p, "unrecognised", "a tar whose Time_Series table "
                            f"FluxIT's TOB3 reader does not read: {e}",
                            what="Campbell TAR archive", members=members[:20])
        columns = list(ts.columns)
        n = len(ts)
        if n:
            t = tob1.naive_datetimes(ts)
            start, end = t.min().to_pydatetime(), t.max().to_pydatetime()
    if serial is None:
        m = _DL_TABLE_RE.match(pathlib.PurePosixPath(series[0]).name)
        serial = m["serial"] if m else None
    tables = {_DL_TABLE_TITLES[k]: (v[0] if len(v) == 1 else v)
              for k, v in found.items()}
    details = {"logger": serial, "tables": tables, "format": fmt,
               "time_series_records": n, "columns": columns}
    if dl_bundle.METADATA in found and len(found[dl_bundle.METADATA]) == 1:
        from fluxit import campbell_station
        try:
            rec = campbell_station.read(p)
        except (campbell_station.StationConfigError, dl_bundle.BundleError):
            rec = None
        if rec is not None:
            details["metadata_table"] = rec.values
            details["station_configuration"] = campbell_station.with_sidecar(
                campbell_station.map_record(
                    rec.values, rec.units, source=rec.source, table=rec.table,
                    fmt=rec.format, record_time=rec.record_time,
                    n_records=rec.n_records), p).to_dict()
        else:
            try:
                details["metadata_table"] = dl_bundle.read_metadata(p)
            except dl_bundle.BundleError:
                pass
    # Campbell's TAR with a station configuration: its record is a state of
    # the timeline build_metadata_timeline --from-tar reads (D44)
    tar_changes = (fmt == dl_bundle.TOB3 and "station_configuration" in details)
    if tar_changes:
        details["tar_record"] = _tar_record(p)
    if len(series) > 1:
        roles = [Role("raw", "", False, f"the bundle holds {len(series)} "
                      "Time_Series tables; the bundle reader reads one")]
    elif n == 0 and fmt == dl_bundle.TOB3:
        roles = [Role("raw", "", False, "its Time_Series table holds no record")]
    else:
        roles = [Role("raw", f"onboard reads its Time_Series table ({fmt or 'TOB1'}) "
                      "with the bundle reader (.tar), cut into 30-minute pieces "
                      "by its own time stamps", True)]
    if dl_bundle.BIOMET in found:
        roles.append(Role("biomet", "onboard_biomet reads the bundle's Biomet "
                          "table ([biomet] format = campbell): the variables by "
                          "the names and units its header declares, each "
                          "record ending at its time stamp", True))
    if tar_changes:
        roles.append(Role("changes", "build_metadata_timeline --from-tar reads "
                          "every archive's Metadata record over the base INI "
                          "that describes the instruments, into a changes CSV",
                          True))
    head = (KINDS["dl-bundle"] if fmt != dl_bundle.TOB3
            else "Campbell TAR (.tar, TOB3 tables)")
    what = f"{head}: " + ", ".join(sorted(tables)) + " tables"
    return FileId(str(p), "dl-bundle", what, roles, details=details,
                  start=start, end=end)


def _tar_record(p: pathlib.Path) -> dict:
    """A Metadata record as the TAR mode reads it, every role kept under its
    own name: ``{"record_time", "keys"}``, or ``{"refused": reason}``."""
    from fluxit.build_metadata_timeline import TAR_ROLES, read_tar_record
    got = read_tar_record(p, {r: r for r in TAR_ROLES}, dated=False)
    if isinstance(got, str):
        return {"refused": got}
    return {"record_time": str(got.record_time), "keys": got.keys}


def _tar_changes(groups: dict[str, list[Candidate]], ids: list[FileId]) -> None:
    """The TAR archives' ``changes`` candidate, worded and its command
    written: the loose configuration tables in the archives' folders join it
    (they stay ignored files), and the changes are counted as
    ``build_metadata_timeline --from-tar`` counts them."""
    import pandas as pd

    from fluxit import campbell_station
    from fluxit.build_metadata_timeline import TarRecord, count_tar_changes
    by_path = {f.path: f for f in ids}
    loose = [f for f in ids if f.kind == campbell_station.KIND
             and "station_configuration" in f.details]
    for c in groups["changes"]:
        if c.kind != "dl-bundle":
            continue
        folders = {str(pathlib.Path(p).parent) for p in c.files}
        joined = [f for f in loose if str(pathlib.Path(f.path).parent) in folders]
        for f in joined:
            f.details.setdefault("tar_record", _tar_record(pathlib.Path(f.path)))
        c.files.extend(f.path for f in joined)
        files = [by_path[p] for p in c.files]
        records, refused = [], []
        for f in files:
            rec = f.details.get("tar_record") or {}
            if "keys" in rec:
                records.append(TarRecord(f.path, pd.Timestamp(rec["record_time"]),
                                         None, rec["keys"]))
            else:
                refused.append(rec.get("refused", "not read"))
        k = count_tar_changes(records)
        n = len(files) - len(joined)
        c.what = (f"the site and positions the Metadata tables of {n} "
                  f"archive{'s' if n != 1 else ''}"
                  + (f" and {len(joined)} loose table{'s' if len(joined) != 1 else ''}"
                     if joined else "")
                  + f" record: {k} change{'s' if k != 1 else ''}")
        c.command = (["python", "-m", "fluxit.build_metadata_timeline", "--from-tar"]
                     + _sources(files)
                     + ["--authored-base", "<the base INI that describes the instruments>",
                        "--handle", "sonic=<handle>",
                        "--handle", "co2_h2o_analyser=<handle>",
                        "--out-dir", "<out-dir>"])
        c.notes.append("needs the instruments described in Import: the Metadata "
                       "table names no instrument, so the timeline is built over the "
                       "base INI that describes them, with the handle of each role "
                       "(--handle sonic=, co2_h2o_analyser=, ch4_analyser=)")
        if joined:
            c.notes.append("with the loose configuration table"
                           f"{'s' if len(joined) != 1 else ''} beside the archives: "
                           + ", ".join(f.name for f in joined))
        if refused:
            c.notes.append(f"{len(refused)} of the {len(files)} records "
                           f"{'is' if len(refused) == 1 else 'are'} refused whole, so "
                           f"none of {'its' if len(refused) == 1 else 'their'} figures "
                           f"is taken: {refused[0]}")


def _tob1_times(fh, size: int):
    """``(first, second, last, records)`` of a TOB1 table read from an open
    binary file: its ASCII header and three records' SECONDS/NANOSECONDS,
    as :func:`fluxit.tob1.time_range` reads them. None when it is not a
    TOB1 with a SECONDS column and two records."""
    import numpy as np

    from fluxit import tob1
    lines = [fh.readline() for _ in range(5)]
    if not lines[0].startswith(b'"TOB1"'):
        return None
    hb = sum(len(x) for x in lines)
    names = tob1._parse_csv_line(lines[1].decode("ascii", "replace").strip())
    types = tob1._parse_csv_line(lines[4].decode("ascii", "replace").strip())
    dtype = tob1._np_dtype(names, types)
    n = (size - hb) // dtype.itemsize
    if n < 2 or "SECONDS" not in names:
        return None
    sec = names.index("SECONDS")
    ns = names.index("NANOSECONDS") if "NANOSECONDS" in names else None

    def at(i: int) -> datetime:
        fh.seek(hb + i * dtype.itemsize)
        rec = np.frombuffer(fh.read(dtype.itemsize), dtype=dtype)[0]
        nano = int(rec[f"f{ns}"]) if ns is not None else 0
        return _CS_EPOCH + timedelta(seconds=int(rec[f"f{sec}"]),
                                     microseconds=nano // 1000)
    return at(0), at(1), at(n - 1), int(n)


# ── Campbell station configuration ────────────────────────────────────

def _station_config_columns(names: Sequence[str]) -> bool:
    from fluxit import campbell_station
    return campbell_station.has_configuration_columns(names)


def _station_config_max() -> int:
    from fluxit import campbell_station
    return campbell_station.MAX_RECORDS


def _tob3_records(p: pathlib.Path, frames_written: int | None) -> int:
    """A small TOB3 table's records, decoded; more than a configuration
    holds when it has more frames written than that (each holds one record
    at least), none when it cannot be decoded."""
    if frames_written is None or frames_written > _station_config_max():
        return _station_config_max() + 1
    from fluxit import tob3
    try:
        return len(tob3.read_tob3(p)[0])
    except (tob3.Tob3Error, OSError, ValueError):
        return 0


def _station_config(p: pathlib.Path, fmt: str, table: str, n: int,
                    details: dict) -> FileId | None:
    """The file as the station configuration when the recognition rule
    (:mod:`fluxit.campbell_station`) takes it, whatever its table's name;
    None otherwise."""
    from fluxit import campbell_station
    if not campbell_station.is_station_configuration(details.get("columns") or [], n):
        return None
    details = dict(details, format=fmt, records=n)
    reason = ("station metadata, not data: onboarding reads nothing from it; "
              "its values describe the station")
    try:
        details["station_configuration"] = campbell_station.map_file(p).to_dict()
        reason += " (station_configuration)"
    except campbell_station.StationConfigError as e:
        reason += f", but they cannot be read: {e}"
    return FileId(str(p), campbell_station.KIND,
                  f"{KINDS[campbell_station.KIND]} ({fmt}), table '{table}', "
                  f"{n} record{'s' if n != 1 else ''}", [],
                  reason=reason, details=details)


# ── Campbell binaries ─────────────────────────────────────────────────

def _campbell_biomet_role() -> Role:
    """A TOA5, TOB1 or TOB3 summary table (fluxit.biomet_tables). Its
    records end at their stamps, which is when a Campbell logger stores a
    record."""
    return Role("biomet", "onboard_biomet reads it ([biomet] format = "
                "campbell): the variables by the names and units its header "
                "declares, each record ending at its time stamp", True)


def _identify_tob1(p: pathlib.Path, size: int) -> FileId:
    from fluxit import tob1
    hdr = tob1.read_header(p)
    n = (size - hdr.header_bytes) // hdr.record_bytes
    details: dict[str, Any] = {
        "station": hdr.station, "logger": hdr.logger_model,
        "serial": hdr.serial_number, "table": hdr.table_name,
        "columns": hdr.column_names, "records": int(n)}
    found = _station_config(p, "TOB1", hdr.table_name, int(n), dict(details))
    if found is not None:
        return found
    if "SECONDS" not in hdr.column_names:
        return _ignored(p, "unrecognised", "a TOB1 table without a SECONDS "
                        "column cannot be placed in time",
                        what="Campbell TOB1 table", **details)
    if n < 2:
        return _ignored(p, "campbell-record", "one record: not a time series",
                        what=f"Campbell TOB1 table '{hdr.table_name}' of "
                        f"{n} record(s)", **details)
    with open(p, "rb") as fh:
        times = _tob1_times(fh, size)
    if times is None:
        return _ignored(p, "unrecognised", "its records cannot be read",
                        what="Campbell TOB1 table", **details)
    start, second, end, _n = times
    interval = (second - start).total_seconds()
    if interval <= 0:
        return _ignored(p, "unrecognised", "its first two records' times do "
                        "not increase", what="Campbell TOB1 table", **details)
    details["interval_seconds"] = round(interval, 6)
    if interval < _HF_MAX_INTERVAL_S:
        details["sampling_hz"] = round(1.0 / interval, 3) if interval > 0 else None
        what = (f"{KINDS['tob1']}, table '{hdr.table_name}', "
                f"{_hz(interval)}")
        if p.suffix.lower() != ".dat":
            role = Role("raw", "", False, "onboard reads TOB1 through its .dat "
                        f"reader; this file's extension is '{p.suffix}'")
        else:
            role = Role("raw", "onboard reads it with the TOB1 reader (.dat), "
                        "cut into 30-minute pieces by its own time stamps",
                        True)
        return FileId(str(p), "tob1", what, [role], details=details,
                      start=start, end=end)
    details["format"] = "TOB1"
    return FileId(str(p), "campbell-table",
                  f"{KINDS['campbell-table']} (TOB1), table "
                  f"'{hdr.table_name}', every {_every(interval)}",
                  [_campbell_biomet_role()], details=details, start=start, end=end)


_TOB3_UNITS = {"NSEC": 1e-9, "USEC": 1e-6, "MSEC": 1e-3, "SEC": 1.0,
               "MIN": 60.0, "HR": 3600.0, "HOUR": 3600.0}
def _tob3_subsec() -> dict[str, float]:
    # Seconds per unit of a frame's sub-seconds, the reader's table (fluxit.tob3,
    # as Campbell's converter reads them: SecUsec is ten microseconds).
    from fluxit.tob3 import _RESOLUTION_NS
    return {k: ns * 1e-9 for k, ns in _RESOLUTION_NS.items()}


_TOB3_SUBSEC = _tob3_subsec()


def _tob3_interval(text: str) -> float | None:
    m = re.match(r"^\s*([0-9.]+)\s*([A-Za-z]+)\s*$", text)
    if not m or m.group(2).upper() not in _TOB3_UNITS:
        return None
    return float(m.group(1)) * _TOB3_UNITS[m.group(2).upper()]


def _identify_tob3(p: pathlib.Path, size: int, head: bytes) -> FileId:
    raw = head.split(b"\n")
    if len(raw) < 7:
        return _ignored(p, "unrecognised", "a TOB3 file with an incomplete "
                        "header", what="Campbell TOB3 file")
    lines = [_split(ln.decode("ascii", errors="replace").strip(), ",")
             for ln in raw[:6]]
    header_bytes = sum(len(ln) + 1 for ln in raw[:6])
    env, frame, names = lines[0], lines[1], lines[2]
    table = frame[0] if frame else ""
    interval = _tob3_interval(frame[1]) if len(frame) > 1 else None
    frame_size = int(frame[2]) if len(frame) > 2 and frame[2].isdigit() else 0
    details: dict[str, Any] = {
        "station": env[1] if len(env) > 1 else "",
        "logger": env[2] if len(env) > 2 else "",
        "serial": env[3] if len(env) > 3 else "",
        "created": env[7] if len(env) > 7 else "",
        # The columns the reader hands the profile: SECONDS, NANOSECONDS and
        # RECORD first, as in the file's TOB1 conversion (fluxit.tob3).
        "table": table, "columns": ["SECONDS", "NANOSECONDS", "RECORD"] + names,
        "interval_seconds": interval, "frame_bytes": frame_size}
    start = end = None
    stamp = int(frame[4]) if len(frame) > 4 and frame[4].isdigit() else None
    if frame_size > 16 and stamp is not None and size >= header_bytes + frame_size:
        res = _TOB3_SUBSEC.get(frame[5] if len(frame) > 5 else "", 0.0)
        n_frames = (size - header_bytes) // frame_size
        with open(p, "rb") as f:
            start, end, n_valid = _tob3_span(f, header_bytes, frame_size,
                                             n_frames, stamp, res,
                                             _tob3_header_or_none(p))
        details["frames"] = int(n_frames)
        details["frames_written"] = n_valid
    if _station_config_columns(names):
        found = _station_config(p, "TOB3", table,
                                _tob3_records(p, details.get("frames_written")),
                                details)
        if found is not None:
            return found
    if interval is not None and interval < _HF_MAX_INTERVAL_S:
        return FileId(str(p), "tob3", f"{KINDS['tob3']}, table '{table}', "
                      f"{_hz(interval)}", [_tob3_raw_role(p)],
                      details=details, start=start, end=end)
    if interval is None:
        return _ignored(p, "unrecognised", "a TOB3 file whose record interval "
                        f"('{frame[1] if len(frame) > 1 else ''}') cannot be "
                        "read", what="Campbell TOB3 file", **details)
    details["format"] = "TOB3"
    return FileId(str(p), "campbell-table",
                  f"{KINDS['campbell-table']} (TOB3), table '{table}', every "
                  f"{_every(interval)}",
                  [_campbell_biomet_role() if _tob3_header_or_none(p) is not None
                   else Role("biomet", "", False, "FluxIT's TOB3 reader does "
                             "not read its header")],
                  details=details, start=start, end=end)


def _tob3_raw_role(p: pathlib.Path) -> Role:
    """Raw, readable when the TOB3 reader reads the header: its types,
    interval and resolution are ones it reads (fluxit.tob3)."""
    from fluxit import tob3
    try:
        tob3.read_header(p)
    except tob3.Tob3Error as e:
        return Role("raw", "", False, f"FluxIT's TOB3 reader does not read it: {e}")
    if p.suffix.lower() != ".dat":
        return Role("raw", "", False, "onboard reads TOB3 through its .dat "
                    f"reader; this file's extension is '{p.suffix}'")
    return Role("raw", "onboard reads it with the TOB3 reader (.dat), cut into "
                "30-minute pieces by its own time stamps", True)


def _tob3_header_or_none(p: pathlib.Path):
    from fluxit import tob3
    try:
        return tob3.read_header(p)
    except tob3.Tob3Error:
        return None


def _tob3_span(f, hb: int, fs: int, n: int, stamp: int, res: float, hdr):
    """``(first, last, frames written)`` of a TOB3 file from its frame
    headers: the first frame's time, and the time of the last record of the
    last frame whose footer carries the header's validation stamp, found by
    bisection. A file the logger sized in advance holds zeros past its data
    (never-written frames), so that frame is the data's end even when the
    record numbers jump inside the file (a logger pause) or the last frame
    is partly filled (minor frames). The last record is dated by the TOB3
    reader's own rule (:func:`fluxit.tob3.frame_record_times`), so ``last``
    is the time ``read_tob3`` gives the file's last record. None when the
    header is not one the reader reads, or when that record is older than
    the first frame (a ring that has wrapped, whose newest record is inside
    it)."""
    def frame(i: int):
        f.seek(hb + i * fs)
        s, sub = struct.unpack("<II", f.read(8))
        f.seek(hb + i * fs + fs - 4)
        foot = struct.unpack("<I", f.read(4))[0] >> 16
        ok = foot in (stamp, (~stamp) & 0xFFFF)
        return _CS_EPOCH + timedelta(seconds=s + sub * res), ok

    t0, ok0 = frame(0)
    if not ok0:
        return None, None, 0
    lo, hi = 0, n - 1
    if not frame(hi)[1]:
        while hi - lo > 1:            # frame lo valid, frame hi not
            mid = (lo + hi) // 2
            if frame(mid)[1]:
                lo = mid
            else:
                hi = mid
        last = lo
    else:
        last = hi
    if hdr is None:
        return t0, None, last + 1
    from fluxit import tob3
    for i in range(last, -1, -1):     # an empty last frame: the one before
        f.seek(hb + i * fs)
        try:
            t = tob3.frame_record_times(f.read(fs), hdr)
        except tob3.Tob3Error:
            break
        if t.size:
            # the records' own time: a frame holding only minor frames
            # carries none in its own header
            end = _CS_EPOCH + timedelta(microseconds=int(t.max()) // 1000)
            return t0, (end if end >= t0 else None), last + 1
    return t0, None, last + 1


def _hz(interval: float) -> str:
    return f"{1.0 / interval:g} Hz" if interval > 0 else "interval 0"


def _every(seconds: float) -> str:
    if seconds >= 60 and seconds % 60 == 0:
        return f"{seconds / 60:g} min"
    return f"{seconds:g} s"


# ── Campbell TOA5 text ────────────────────────────────────────────────

def _identify_toa5(p: pathlib.Path, size: int, head: bytes) -> FileId:
    lines = _head_lines(head, size)
    if len(lines) < 4:
        return _ignored(p, "unrecognised", "a TOA5 file with an incomplete "
                        "header", what="Campbell TOA5 file")
    env = _split(lines[0], ",")
    names = _split(lines[1], ",")
    rows = [_split(ln, ",") for ln in lines[4:6]]
    table = env[7] if len(env) > 7 else ""
    details: dict[str, Any] = {
        "station": env[1] if len(env) > 1 else "",
        "logger": env[2] if len(env) > 2 else "",
        "serial": env[3] if len(env) > 3 else "", "table": table,
        "columns": names, "header_rows": 4, "separator": ","}
    if rows and _station_config_columns(names):
        # Every record of a small file is in its head; a file whose head
        # does not hold it whole holds more records than a configuration.
        n = len([ln for ln in lines[4:] if ln.strip()]) if len(head) >= size \
            else _station_config_max() + 1
        found = _station_config(p, "TOA5", table, n, details)
        if found is not None:
            return found
    if names[:1] != ["TIMESTAMP"] or not rows:
        return _ignored(p, "unrecognised", "a TOA5 table without a TIMESTAMP "
                        "column or without records", what="Campbell TOA5 table",
                        **details)
    t0 = _parse_time(rows[0][0])
    t1 = _parse_time(rows[1][0]) if len(rows) > 1 else None
    if t0 is None:
        return _ignored(p, "unrecognised", "its TIMESTAMP cannot be read",
                        what="Campbell TOA5 table", **details)
    if t1 is None:
        last = _last_line(p, size)
        if last is None or _parse_time(_split(last, ",")[0]) in (None, t0):
            return _ignored(p, "campbell-record", "one record: not a time "
                            "series", what=f"Campbell TOA5 table '{table}' of "
                            "one record", **details)
        t1 = _parse_time(_split(last, ",")[0])
    interval = (t1 - t0).total_seconds()
    last_line = _last_line(p, size)
    tlast = _parse_time(_split(last_line, ",")[0]) if last_line else None
    details["interval_seconds"] = round(interval, 6)
    if interval <= 0:
        return _ignored(p, "unrecognised", "its first two time stamps do not "
                        "increase", what="Campbell TOA5 table", **details)
    if interval < _HF_MAX_INTERVAL_S:
        return _text_raw(p, details, t0, tlast, interval,
                         what=f"Campbell TOA5 time series, table '{table}'")
    details["format"] = "TOA5"
    return FileId(str(p), "campbell-table",
                  f"{KINDS['campbell-table']} (TOA5), table '{table}', every "
                  f"{_every(interval)}",
                  [_campbell_biomet_role()], details=details, start=t0, end=tlast)


# ── INI-shaped text ───────────────────────────────────────────────────

def _identify_ini(p: pathlib.Path, size: int) -> FileId:
    if size > _INI_MAX_BYTES:
        return _ignored(p, "unrecognised", "INI-shaped but larger than any "
                        "metadata file", what="INI-shaped text")
    text = _decode(_read_head(p, _INI_MAX_BYTES))
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    sections = re.findall(r"(?m)^\s*\[([^\]\n]+)\]\s*$", text)
    secs = set(sections)
    details: dict[str, Any] = {"sections": sections[:40]}
    from fluxit import campbell_station
    if campbell_station.is_sidecar(p):
        return _ignored(p, "campbell-station-config-sidecar", "read with the station "
                        "configuration of the same name beside it, whose mapping "
                        "carries its keys; never base metadata", **details)
    if first.upper().startswith(";GHG_BIOMET_METADATA") or \
            {"BiometFileDescription", "BiometVariables"} & secs:
        return FileId(str(p), "eddypro-biomet-metadata",
                      KINDS["eddypro-biomet-metadata"],
                      [Role("base_metadata", "python -m fluxit.ep2fluxit "
                            "--biomet-metadata converts it into the base INI's "
                            "[biomet.vid.*] sections", True)], details=details)
    if first.upper().startswith(";GHG_METADATA") or \
            {"FileDescription", "Instruments"} <= secs:
        return FileId(str(p), "eddypro-metadata", KINDS["eddypro-metadata"],
                      [Role("base_metadata", "python -m fluxit.ep2fluxit "
                            "--metadata converts it into a FluxIT metadata INI",
                            True)], details=details)
    if first.upper().startswith(";EDDYPRO_PROCESSING") or any(
            s.startswith(("RawProcess_", "FluxCorrection_")) for s in secs):
        return _ignored(p, "eddypro-project", "processing settings, not data "
                        "or a station description: ep2fluxit --eddypro turns "
                        "them into a FluxIT project INI", **details)
    if "Site" in secs and any(s.startswith(("instrument.", "profile.", "vid."))
                              for s in secs):
        return FileId(str(p), "fluxit-metadata", KINDS["fluxit-metadata"],
                      [Role("base_metadata", "[metadata] base_file (mode 1 of "
                            "build_metadata_timeline)", True)], details=details)
    if {"project", "io"} & secs or ("metadata" in secs and "base_file" in text):
        return _ignored(p, "fluxit-project", "project settings, not data or "
                        "metadata", **details)
    return _ignored(p, "unrecognised", "an INI file FluxIT does not read "
                    f"(sections: {', '.join(sections[:6])})",
                    what="INI-shaped text", **details)


# ── Parquet ───────────────────────────────────────────────────────────

def _identify_parquet(p: pathlib.Path) -> FileId:
    import pyarrow.parquet as pq
    cols = list(pq.read_schema(p).names)
    if "timestamp_utc" in cols:
        return _changes_file(p, cols, None, None)
    return _ignored(p, "unrecognised", "a Parquet table without "
                    "timestamp_utc: FluxIT reads Parquet only as a metadata "
                    "change log", what="Parquet table", columns=cols[:40])


def _changes_file(p: pathlib.Path, cols: list[str], t0, t1) -> FileId:
    fmt = "long" if {"key", "value"} <= set(cols) else "wide"
    over = "override" in p.name.lower()
    kind = "fluxit-overrides" if over else "fluxit-changes"
    group = "overrides" if over else "changes"
    how = (f"[metadata] {group}.path, {group}.format = {fmt}")
    keys = [c for c in cols if c != "timestamp_utc"]
    return FileId(str(p), kind, f"{KINDS[kind]} ({fmt})",
                  [Role(group, how, True)],
                  details={"format": fmt, "keys": keys[:60]},
                  start=t0, end=t1)


# ── Delimited text ────────────────────────────────────────────────────

_TIME_COLUMNS = {"TIMESTAMP", "DATE_TIME", "DATETIME", "TIME_STAMP"}
_ICOS_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_EP_DYNAMIC_KEYS = {"canopy_height", "acquisition_frequency", "file_length"}


def _identify_text(p: pathlib.Path, size: int, head: bytes) -> FileId:
    lines = [ln for ln in _head_lines(head, size) if ln.strip()]
    if not lines:
        return _ignored(p, "unrecognised", "no complete line of text")
    if any(ln.startswith("DATAH\t") for ln in lines[:40]):
        return _ignored(p, "licor-data", "FluxIT reads a LI-COR .data table "
                        "inside its .ghg archive, not on its own")
    sep = _sniff_separator(lines[0])
    widths = Counter(len(_split(ln, sep)) for ln in lines[:20]) if sep else None
    if sep is None or (width := widths.most_common(1)[0])[0] < 2 \
            or width[1] < 0.8 * min(len(lines), 20):
        return _ignored(p, "unrecognised", "text, neither a table nor an INI "
                        "FluxIT reads", what="text")
    first = _split(lines[0], sep)
    header = not all(_is_number(t) for t in first if t.strip())
    names = first if header else []
    upper = [n.strip().strip('"').upper() for n in names]
    data = [_split(ln, sep) for ln in lines[(1 if header else 0):]]
    # ``columns`` is the header's names, as for every other kind -- a list,
    # empty when the file has no header row; the width is ``n_columns``. A
    # header-less file used to carry its width in ``columns`` itself, an int
    # where a reader iterates names.
    details: dict[str, Any] = {"separator": _sep_name(sep),
                               "header_rows": 1 if header else 0,
                               "columns": names, "n_columns": len(first)}
    if not data:
        return _ignored(p, "unrecognised", "a header and no data rows",
                        what="delimited text", **details)
    low = [n.lower() for n in upper]
    last = _last_line(p, size)
    last_row = _split(last, sep) if last else None

    # FluxIT's own change log / corrections
    if low[:1] == ["timestamp_utc"]:
        t0 = _parse_time(data[0][0]) if data[0] else None
        t1 = _parse_time(last_row[0]) if last_row else None
        return _changes_file(p, [n.strip() for n in names], t0, t1)

    # EddyPro biomet data (two-row header: names, then units)
    if header and data[0] and "YYYY" in data[0][0].upper():
        return _eddypro_biomet(p, upper, data, last_row, details)

    # EddyPro dynamic metadata
    if low[:2] == ["date", "time"] and (
            _EP_DYNAMIC_KEYS & set(low)
            or any(n.startswith(("master_sonic_", "co2_irga_", "h2o_irga_"))
                   for n in low)):
        t0 = _parse_time(f"{data[0][0]} {data[0][1]}") if len(data[0]) > 1 else None
        t1 = (_parse_time(f"{last_row[0]} {last_row[1]}")
              if last_row and len(last_row) > 1 else None)
        return FileId(str(p), "eddypro-dynamic-metadata",
                      KINDS["eddypro-dynamic-metadata"],
                      [Role("changes", "python -m fluxit.ep2fluxit "
                            "--dynamic-metadata converts it, with the EddyPro "
                            ".metadata it amends, into a changes CSV", True)],
                      details={"keys": [n for n in names[2:]][:60]},
                      start=t0, end=t1)

    # ICOS-style half-hourly table: TIMESTAMP_START / TIMESTAMP_END
    if "TIMESTAMP_START" in upper and "TIMESTAMP_END" in upper:
        i0, i1 = upper.index("TIMESTAMP_START"), upper.index("TIMESTAMP_END")
        t0 = _parse_time(data[0][i0]) if len(data[0]) > i0 else None
        t1 = (_parse_time(last_row[i1])
              if last_row and len(last_row) > i1 else None)
        if t0 is not None:
            rest = [n for n in upper if n not in {"TIMESTAMP_START",
                                                  "TIMESTAMP_END"}]
            off = [n for n in rest if not _ICOS_NAME_RE.match(n)]
            details["columns"] = names
            if not off and _icos_names_known(rest):
                return FileId(str(p), "icos-l2", KINDS["icos-l2"],
                              [Role("biomet", "onboard_biomet reads it "
                                    "([biomet] format = icos_l2)", True)],
                              details=details, start=t0, end=t1)
            details["not_icos_names"] = [n for n in names
                                         if n.strip().upper() in off][:20]
            # Both edges of every record are named: the layout's stamps
            # are known, its variables are the user's to declare.
            details["time_start_column"] = names[i0].strip().strip('"')
            details["time_end_column"] = names[i1].strip().strip('"')
            details["time_format"] = _time_format(data[0][i0])
            return FileId(str(p), "biomet-csv",
                          f"{KINDS['biomet-csv']} with ICOS-style "
                          "TIMESTAMP_START/END",
                          [_csv_biomet_role("its variables do not carry ICOS "
                                            "names")],
                          details=details, start=t0, end=t1)

    # A time-stamp column, by name, or a first column of date-times
    tcol = next((i for i, n in enumerate(upper) if n in _TIME_COLUMNS), None)
    if tcol is None and data[0] and _parse_time(data[0][0]) is not None:
        tcol = 0
    numeric = [i for i, t in enumerate(data[0]) if i != tcol and _is_number(t)]
    if tcol is not None:
        times = [_parse_time(r[tcol]) if len(r) > tcol else None
                 for r in data[:11]]
        t0 = times[0]
        t1 = times[1] if len(times) > 1 else None
        tlast = (_parse_time(last_row[tcol])
                 if last_row and len(last_row) > tcol else None)
        others = max(1, len(data[0]) - 1)
        # A time series: regular steps and mostly numbers. A table of dated
        # events (ICOS's variations, a station log) is neither.
        if t0 is not None and t1 is not None and t1 > t0 \
                and _regular(times) and len(numeric) >= 0.5 * others:
            interval = (t1 - t0).total_seconds()
            details["time_column"] = names[tcol] if names else tcol
            details["time_format"] = _time_format(data[0][tcol])
            details["interval_seconds"] = round(interval, 6)
            if interval < _HF_MAX_INTERVAL_S:
                return _text_raw(p, details, t0, tlast, interval,
                                 what="delimited text with a time-stamp column")
            return FileId(str(p), "biomet-csv",
                          f"{KINDS['biomet-csv']}, every {_every(interval)}",
                          [_csv_biomet_role("a plain CSV")],
                          details=details, start=t0, end=tlast)
    # No time column: raw EC data named per slot, when it is a long table of
    # numbers.
    widths = {len(r) for r in data[:20]}
    all_numeric = all(_is_number(t) for r in data[:20] for t in r if t.strip())
    if all_numeric and len(widths) == 1 and min(widths) >= 3:
        mean_line = max(1.0, sum(len(ln) + 1 for ln in lines) / len(lines))
        est_rows = int(size / mean_line)
        details["estimated_rows"] = est_rows
        if est_rows >= _MIN_RAW_ROWS:
            return _text_raw(p, details, None, None, None,
                             what="delimited text without a time-stamp column")
    return _ignored(p, "unrecognised", "a delimited table FluxIT does not "
                    "read: no time-stamp column FluxIT recognises and not a "
                    "long table of numbers", what="delimited text", **details)


def _csv_biomet_role(what: str) -> Role:
    """A plain biomet CSV: read by the layout ``[biomet]`` declares
    (fluxit.biomet_tables.csv_layout)."""
    return Role("biomet", f"onboard_biomet reads it ({what}) by its declared "
                "layout: [biomet] format = csv, the column(s) whose stamps mark "
                "each record's start or end (timestamp_start_column / "
                "timestamp_end_column), timestamp_format, and columns = "
                "<name> = <column> [<unit>], ...", True)


def _regular(times: list[datetime | None]) -> bool:
    """True when the first rows' times step evenly: at least 60 % of the
    steps equal the first, to the millisecond."""
    steps = [round((b - a).total_seconds(), 3)
             for a, b in pairwise(times) if a is not None and b is not None]
    if not steps or steps[0] <= 0:
        return False
    return sum(s == steps[0] for s in steps) >= 0.6 * len(steps)


def _sep_name(sep: str) -> str:
    return {",": "comma", "\t": "tab", ";": "semicolon", " ": "space"}[sep]


def _icos_names_known(names: Iterable[str]) -> bool:
    from fluxit.biomet import ICOS_L2_SOURCE_UNITS
    base = {re.sub(r"(_\d+)+(_(SD|N))?$", "", n) for n in names}
    return bool(base & set(ICOS_L2_SOURCE_UNITS))


def _eddypro_biomet(p, upper, data, last_row, details) -> FileId:
    if upper[:2] == ["DATE", "TIME"]:
        layout = "EddyPro output (date, time)"
        rows = data[1:]
        t0 = (_parse_time(f"{rows[0][0]} {rows[0][1]}")
              if rows and len(rows[0]) > 1 else None)
        t1 = (_parse_time(f"{last_row[0]} {last_row[1]}")
              if last_row and len(last_row) > 1 else None)
    else:
        layout = "EddyPro input (TIMESTAMP_1)"
        rows = data[1:]
        t0 = _parse_time(rows[0][0]) if rows and rows[0] else None
        t1 = _parse_time(last_row[0]) if last_row else None
    details = dict(details, layout=layout, header_rows=2)
    return FileId(str(p), "eddypro-biomet", f"{KINDS['eddypro-biomet']}, "
                  f"{layout}",
                  [Role("biomet", "python -m fluxit.ep2fluxit --biomet-data "
                        "converts it into an ICOS L2 Meteo CSV, which "
                        "onboard_biomet reads", True)],
                  details=details, start=t0, end=t1)


def _text_raw(p: pathlib.Path, details: dict, t0, tlast, interval,
              what: str) -> FileId:
    """Raw EC data in delimited text: per slot, or holding several days."""
    if interval:
        details["sampling_hz"] = round(1.0 / interval, 3)
    if t0 is not None and tlast is not None and tlast - t0 > _MULTIDAY_SPAN:
        return FileId(str(p), "text-multiday",
                      f"{KINDS['text-multiday']} ({what}, {_hz(interval)}, "
                      f"{_span_words(tlast - t0)})",
                      [_text_multiday_role(p, details)], details=details,
                      start=t0, end=tlast)
    template, why = infer_template([p.name])
    details["template"] = template
    role = _text_slot_role(p, template, why)
    hz = f", {_hz(interval)}" if interval else ""
    return FileId(str(p), "text-slot", f"{KINDS['text-slot']} ({what}{hz})",
                  [role], details=details, start=t0, end=tlast)


def _text_multiday_role(p: pathlib.Path, details: dict) -> Role:
    ext = p.suffix.lower()
    if ext not in _EXT_READERS:
        return Role("raw", "", False, f"onboard reads delimited text from "
                    f"{', '.join(_EXT_READERS)} files; this one is '{p.suffix}'")
    col = details.get("time_column")
    named = (f"'{col}'" if isinstance(col, str)
             else f"{col + 1}" if isinstance(col, int) else "of its time stamps")
    fmt = details.get("time_format") or "its strftime format"
    return Role("raw", f"onboard cuts it into 30-minute pieces by its own time "
                f"stamps, with the delimited-text reader ({ext}), once the "
                f"metadata profile declares column {named} as "
                f"TIMESTAMP@<handle> with format = {fmt} in "
                "[vid.TIMESTAMP@<handle>]; without that it is refused", True)


def _text_slot_role(p: pathlib.Path, template: str | None, why: str) -> Role:
    ext = p.suffix.lower()
    if ext not in _EXT_READERS:
        return Role("raw", "", False, f"onboard reads delimited text from "
                    f"{', '.join(_EXT_READERS)} files; this one is '{p.suffix}'")
    if template is None:
        return Role("raw", "", False, f"onboard places a text file by its "
                    f"name: {why}")
    return Role("raw", f"onboard reads it with the delimited-text reader "
                f"({ext}) under the metadata profile; file_name_template "
                f"'{template}' places it", True)


def _span_words(span: timedelta) -> str:
    days = span.total_seconds() / 86400
    return f"{days:.1f} days"


# ──────────────────────────────────────────────────────────────────────
# The walk
# ──────────────────────────────────────────────────────────────────────

def _is_store(d: pathlib.Path) -> bool:
    return (d / "manifest.json").is_file() and (
        d.name.lower().endswith(".fluxit") or (d / "ec").is_dir()
        or (d / "biomet").is_dir())


def walk(paths: Sequence[str | os.PathLike], recursive: bool = True
         ) -> tuple[list[pathlib.Path], list[str], list[dict]]:
    """The files under ``paths`` (folders walked through their subfolders
    unless ``recursive`` is False), each once; the paths that do not exist;
    and the folders not walked (FluxIT stores), with the reason."""
    files: list[pathlib.Path] = []
    missing: list[str] = []
    skipped: list[dict] = []
    seen: set[str] = set()

    def add(f: pathlib.Path) -> None:
        key = os.path.normcase(os.path.abspath(f))
        if key not in seen:
            seen.add(key)
            files.append(pathlib.Path(os.path.abspath(f)))

    for raw in paths:
        src = pathlib.Path(raw)
        if src.is_file():
            add(src)
            continue
        if not src.is_dir():
            missing.append(str(raw))
            continue
        if _is_store(src):
            skipped.append({"path": str(src.resolve()),
                            "reason": "a FluxIT store, not walked"})
            continue
        if not recursive:
            for f in sorted(src.iterdir()):
                if f.is_file():
                    add(f)
            continue
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames.sort()
            keep = []
            for dn in dirnames:
                d = pathlib.Path(dirpath) / dn
                if _is_store(d):
                    skipped.append({"path": str(d.resolve()),
                                    "reason": "a FluxIT store, not walked"})
                else:
                    keep.append(dn)
            dirnames[:] = keep
            for fn in sorted(filenames):
                add(pathlib.Path(dirpath) / fn)
    return files, missing, skipped


# ──────────────────────────────────────────────────────────────────────
# Grouping
# ──────────────────────────────────────────────────────────────────────

def identify(paths: str | os.PathLike | Sequence[str | os.PathLike], *,
             recursive: bool = True) -> IdentifyResult:
    """Identify every file under ``paths`` and group the result as the
    onboarding INI takes it. See the module docstring."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files, missing, skipped = walk(paths, recursive=recursive)
    ids = [identify_file(f) for f in files]
    _infer_text_templates(ids)
    _mark_metadata_copies(ids)
    groups, notes = _group(ids)
    conflicts = _conflicts(ids, groups)
    result = IdentifyResult([str(p) for p in paths], recursive, ids, groups,
                            conflicts, missing, skipped, notes,
                            _station_configurations(ids))
    if result.empty:
        result.notes.insert(0, _empty_reason(result))
    elif not any(c.readable for c in groups["raw"]):
        result.notes.insert(0, "no raw data FluxIT can read: the minimum to "
                            "import is one raw data file")
    return result


def _station_configurations(ids: list[FileId]) -> list[dict]:
    """Each distinct station configuration of the walk, once, with the files
    carrying it; each file's ``details["station_configuration"]`` becomes
    the index of its entry, so a year of bundles carries the mapping once."""
    out: list[dict] = []
    seen: dict[str, int] = {}
    for f in sorted(ids, key=lambda x: x.path):
        m = f.details.get("station_configuration")
        if not isinstance(m, dict):
            continue
        key = json.dumps([m.get("values"), m.get("undeclared"), m.get("reported")],
                         sort_keys=True, default=str)
        if key not in seen:
            seen[key] = len(out)
            out.append(dict(m, files=[]))
        out[seen[key]]["files"].append(f.path)
        f.details["station_configuration"] = seen[key]
    return out


def _empty_reason(r: IdentifyResult) -> str:
    n = len(r.files)
    if n == 0:
        return "nothing importable: no files found"
    unreadable = [c for cands in r.groups.values() for c in cands]
    if unreadable:
        kinds = sorted({KINDS.get(c.kind, c.kind) for c in unreadable})
        reasons = sorted({c.reason for c in unreadable if c.reason})
        return (f"nothing importable: of {n} file(s), FluxIT recognises "
                f"{'; '.join(kinds)} but cannot read them"
                + (f" ({'; '.join(reasons)})" if reasons else ""))
    return f"nothing importable: none of {n} file(s) is a kind FluxIT reads"


def _infer_text_templates(ids: list[FileId]) -> None:
    """Re-infer each per-slot text file's template over every file of its
    name shape and layout, so the stamp is the one that varies."""
    by_shape: dict[tuple, list[FileId]] = defaultdict(list)
    for f in ids:
        if f.kind == "text-slot":
            by_shape[_text_key(f)].append(f)
    for members in by_shape.values():
        names = [f.name for f in members]
        template, why = infer_template(names)
        steps = []
        if template is not None:
            from fluxit.timeline import extract_timestamp_from_filename
            times = sorted(extract_timestamp_from_filename(
                n, {"file_name_template": template}) for n in names)
            steps = [b - a for a, b in pairwise(times) if b > a]
        step = Counter(steps).most_common(1)[0][0] if steps else None
        for f in members:
            f.details["template"] = template
            f.roles = [_text_slot_role(pathlib.Path(f.path), template, why)]
            if template is None:
                continue
            from fluxit.timeline import extract_timestamp_from_filename
            name_time = extract_timestamp_from_filename(
                f.name, {"file_name_template": template})
            f.details["name_time"] = name_time
            if f.start is None:      # no time column: the name is the time
                f.start = name_time
                f.end = name_time + step if step else None
                if step:
                    f.details["step_between_files_seconds"] = step.total_seconds()
            else:
                f.details["name_marks"] = _name_marks(name_time, f.start, f.end)


def _name_marks(name_time: datetime, t0: datetime, t1: datetime | None) -> str:
    """Whether a name's time is the start or the end of the file's own
    period, to the minute."""
    tol = timedelta(seconds=60)
    if abs(name_time - t0) <= tol:
        return "start"
    if t1 is not None and abs(name_time - t1) <= tol:
        return "end"
    return "neither"


def _text_key(f: FileId) -> tuple:
    cols = f.details.get("columns")
    cols = tuple(cols) if isinstance(cols, list) else cols
    return (f.kind, pathlib.Path(f.path).suffix.lower(), _skeleton(f.name),
            f.details.get("header_rows"), cols, f.details.get("n_columns"))


def _mark_metadata_copies(ids: list[FileId]) -> None:
    """An EddyPro ``.metadata`` (or biomet ``.metadata``) that is a byte-for-
    byte copy of the one embedded in a GHG archive of the same walk is that
    description, not a second one."""
    members: dict[str, tuple[str, str]] = {}
    for f in ids:
        if f.kind not in ("ghg", "ghg-multi"):
            continue
        for key in ("metadata_members", "biomet_metadata_members"):
            for mem in f.details.get(key, []):
                members.setdefault(pathlib.PurePosixPath(mem).name.lower(),
                                   (f.path, mem))
    for f in ids:
        if f.kind not in ("eddypro-metadata", "eddypro-biomet-metadata"):
            continue
        hit = members.get(f.name.lower())
        if hit is None:
            continue
        archive, mem = hit
        try:
            with zipfile.ZipFile(archive) as zf:
                same = zf.read(mem) == pathlib.Path(f.path).read_bytes()
        except (OSError, zipfile.BadZipFile, KeyError):
            same = False
        if same:
            f.details["copy_of"] = f"{archive}!{mem}"


def _group(ids: list[FileId]) -> tuple[dict[str, list[Candidate]], list[str]]:
    groups: dict[str, list[Candidate]] = {g: [] for g in GROUPS}
    notes: list[str] = []
    buckets: dict[tuple, list[tuple[FileId, Role]]] = {}
    for f in ids:
        for role in f.roles:
            buckets.setdefault((role.group,) + _candidate_key(f, role),
                               []).append((f, role))
    prefix = {"raw": "raw", "base_metadata": "base", "changes": "changes",
              "overrides": "overrides", "biomet": "biomet"}
    roles_of: dict[int, list[Role]] = {}
    for key, members in buckets.items():
        group = key[0]
        files = [f for f, _ in members if "copy_of" not in f.details]
        if not files:
            # copies alone: they join the archive's embedded candidate below
            continue
        f0 = files[0]
        kept = {id(f) for f in files}
        readable = all(r.readable for f, r in members if id(f) in kept)
        reasons = sorted({r.reason for f, r in members
                          if r.reason and id(f) in kept})
        starts = [f.start for f in files if f.start is not None]
        ends = [f.end or f.start for f in files if (f.end or f.start) is not None]
        cand = Candidate(
            id="", group=group, kind=f0.kind,
            what=_candidate_what(f0, group, len(files)),
            how=next((r.how for f, r in members if r.how), ""),
            readable=readable, reason="; ".join(reasons),
            files=[f.path for f in files],
            first=min(starts) if starts else None,
            last=max(ends) if ends else None,
            supplement=(f0.kind == "eddypro-biomet-metadata"))
        _fill_ini(cand, files)
        roles_of[id(cand)] = [r for _f, r in members]
        groups[group].append(cand)
    _tar_changes(groups, ids)
    # A copy of an embedded description joins the candidate of the
    # archives it was copied from.
    embedded = {p: c for c in groups["base_metadata"]
                if c.kind in ("ghg", "ghg-multi") for p in c.files}
    for f in ids:
        src = f.details.get("copy_of")
        c = embedded.get(src.split("!", 1)[0]) if src else None
        if c is not None:
            c.copies.append(f.path)
            roles_of[id(c)].extend(f.roles)
    # Readable first, then by time; ids follow that order.
    for group, cands in groups.items():
        cands.sort(key=lambda c: (not c.readable, c.supplement,
                                  c.first or datetime.max, c.files[0]))
        for i, c in enumerate(cands, 1):
            c.id = f"{prefix[group]}-{i}"
            for r in roles_of[id(c)]:
                r.candidate = c.id
    return groups, notes


def _candidate_key(f: FileId, role: Role) -> tuple:
    d = f.details
    if f.kind in ("ghg", "ghg-multi"):
        return (f.kind, d.get("logger"))
    if f.kind in ("tob1", "tob3", "campbell-table"):
        return (f.kind, d.get("format"), d.get("station"), d.get("table"),
                tuple(d.get("columns") or ()))
    if f.kind == "dl-bundle":
        return (f.kind, d.get("logger"))
    if f.kind in ("text-slot", "text-multiday"):
        return _text_key(f)
    if f.kind == "icos-l2":
        return (f.kind,)
    if f.kind in ("eddypro-metadata", "eddypro-biomet-metadata",
                  "fluxit-metadata", "fluxit-changes", "fluxit-overrides",
                  "eddypro-dynamic-metadata", "eddypro-biomet", "biomet-csv"):
        if "copy_of" in d:
            return (f.kind, "copy", d["copy_of"])
        return (f.kind, _sha256(pathlib.Path(f.path)))
    return (f.kind, f.path)


def _candidate_what(f: FileId, group: str, n: int) -> str:
    if f.kind == "ghg" and group == "base_metadata":
        return f"metadata embedded in {n} GHG archive(s)"
    if f.kind == "ghg" and group == "biomet":
        return f"biomet embedded in {n} GHG archive(s)"
    if f.kind == "ghg-multi" and group != "raw":
        return f"{group.replace('_', ' ')} embedded in {n} multi-slot GHG archive(s)"
    if f.kind == "dl-bundle" and group == "biomet":
        return f"Biomet table of {n} EasyFlux DL bundle(s)"
    what = f.what
    if f.kind == "text-slot" and f.details.get("template"):
        what += f", template {f.details['template']}"
    return what


def _folders(files: list[FileId]) -> list[str]:
    """The folders holding ``files``, a folder inside another listed one
    left out (the walk is recursive)."""
    dirs = sorted({str(pathlib.Path(f.path).parent) for f in files})
    out: list[str] = []
    for d in dirs:
        if not any(pathlib.Path(d).is_relative_to(pathlib.Path(o)) for o in out):
            out.append(d)
    return out


def _norm(p: str | os.PathLike) -> str:
    return os.path.normcase(os.path.abspath(p))


def _sources(files: list[FileId], recursive: bool = True) -> list[str]:
    """The sources to list for ``files``: each folder holding them, when
    every file of their extension in it (through its subfolders, as
    onboarding walks a source) is one of them; otherwise the files
    themselves. Only names are listed, nothing is read."""
    exts = {pathlib.Path(f.path).suffix.lower() for f in files}
    want = {_norm(f.path) for f in files}
    dirs = _folders(files) if recursive else sorted(
        {str(pathlib.Path(f.path).parent) for f in files})
    out: list[str] = []
    for d in dirs:
        if recursive:
            found = [os.path.join(dp, fn) for dp, _dn, fns in os.walk(d)
                     for fn in fns if os.path.splitext(fn)[1].lower() in exts]
        else:
            found = [str(x) for x in pathlib.Path(d).iterdir()
                     if x.is_file() and x.suffix.lower() in exts]
        if all(_norm(x) in want for x in found):
            out.append(d)
        else:
            base = pathlib.Path(d)
            out.extend(f.path for f in files
                       if pathlib.Path(f.path).is_relative_to(base)
                       and (recursive or pathlib.Path(f.path).parent == base))
    return out


def _fill_ini(c: Candidate, files: list[FileId]) -> None:
    """What the onboarding INI (or the converting command) takes."""
    f0 = files[0]
    if c.group == "raw":
        c.ini["io.raw_data_dir"] = _sources(files)
        tmpl = f0.details.get("template")
        if c.kind == "text-slot" and tmpl:
            c.ini["project.file_name_template"] = tmpl
        if c.kind == "ghg":
            c.notes.append("the file-name template comes with the scraped "
                           "metadata")
        if c.kind == "ghg-multi":
            c.notes.append("placed by its own time stamps (each member's Date "
                           "and Time), not its name; the file-name template "
                           "comes with the scraped metadata")
        if c.kind in ("tob1", "tob3", "dl-bundle"):
            ext = pathlib.Path(f0.path).suffix.lower()
            c.notes.append("placed by its own time stamps, not its name: "
                           "project.file_name_template only has to end in "
                           f"'{ext}', the extension onboarding then reads")
        if c.kind == "text-multiday":
            ext = pathlib.Path(f0.path).suffix.lower()
            c.notes.append("placed by its own time stamps, not its name: "
                           "the metadata profile declares its time-stamp column "
                           "(TIMESTAMP@<handle>, format = "
                           f"{f0.details.get('time_format') or '<strftime>'}); "
                           "project.file_name_template need not read this "
                           f"name, but has to end in '{ext}', the extension "
                           "onboarding then reads")
    elif c.group == "base_metadata":
        if c.kind == "fluxit-metadata":
            c.ini["metadata.base_file"] = f0.path
        elif c.kind == "eddypro-metadata":
            c.command = ["python", "-m", "fluxit.ep2fluxit", "--metadata",
                         f0.path, "--out-dir", "<out-dir>"]
        elif c.kind == "eddypro-biomet-metadata":
            c.command = ["python", "-m", "fluxit.ep2fluxit",
                         "--biomet-metadata", f0.path, "--out-dir", "<out-dir>"]
        elif c.kind in ("ghg", "ghg-multi"):
            c.command = (["python", "-m", "fluxit.build_metadata_timeline",
                          "--from-ghg"] + _sources(files)
                         + ["--out-dir", "<out-dir>"])
    elif c.group in ("changes", "overrides"):
        if c.kind in ("fluxit-changes", "fluxit-overrides"):
            c.ini[f"metadata.{c.group}.path"] = f0.path
            c.ini[f"metadata.{c.group}.format"] = f0.details.get("format", "wide")
        elif c.kind == "eddypro-dynamic-metadata":
            c.command = ["python", "-m", "fluxit.ep2fluxit", "--metadata",
                         "<the EddyPro .metadata>", "--dynamic-metadata",
                         f0.path, "--out-dir", "<out-dir>"]
    elif c.group == "biomet":
        if c.kind == "icos-l2":
            c.ini["biomet.format"] = "icos_l2"
            c.ini["biomet.data_files"] = ",".join(f.path for f in files)
        elif c.kind in ("ghg", "ghg-multi"):
            # The archives' sources, one per line as io.raw_data_dir lists
            # them: data_dir walks a folder through its subfolders
            c.ini["biomet.format"] = "ghg"
            c.ini["biomet.data_dir"] = _sources(files)
        elif c.kind == "eddypro-biomet":
            c.command = ["python", "-m", "fluxit.ep2fluxit", "--biomet-data",
                         f0.path, "--out-dir", "<out-dir>"]
        elif c.kind == "campbell-table" and f0.details.get("format") in ("TOA5", "TOB1",
                                                                         "TOB3"):
            # The tables by name: a logger's folder also holds its time series
            c.ini["biomet.format"] = "campbell"
            c.ini["biomet.data_files"] = ",".join(f.path for f in files)
        elif c.kind == "dl-bundle":
            # The bundles only: a logger's folder also holds .dat tables,
            # which format = campbell would read too
            c.ini["biomet.format"] = "campbell"
            c.ini["biomet.data_dir"] = _sources(files)
            c.ini["biomet.glob_pattern"] = "*.tar"
        elif c.kind == "biomet-csv":
            _fill_csv_layout(c, files)


def _fill_csv_layout(c: Candidate, files: list[FileId]) -> None:
    """A plain biomet CSV's layout, as far as the file tells it: the format,
    the file, the separator, the stamps' column(s) and format when both edges
    are named; the rest is said in the notes for the user to declare."""
    d = files[0].details
    c.ini["biomet.format"] = "csv"
    c.ini["biomet.data_files"] = ",".join(f.path for f in files)
    if d.get("separator") and d["separator"] != "comma":
        c.ini["biomet.separator"] = d["separator"]
    if d.get("time_start_column") and d.get("time_end_column"):
        c.ini["biomet.timestamp_start_column"] = d["time_start_column"]
        c.ini["biomet.timestamp_end_column"] = d["time_end_column"]
    elif d.get("time_column") is not None:
        c.notes.append(f"declare which edge of each record its time column "
                       f"'{d['time_column']}' stamps: biomet.timestamp_start_column "
                       f"or biomet.timestamp_end_column = {d['time_column']}")
    if d.get("time_format"):
        c.ini["biomet.timestamp_format"] = d["time_format"]
    c.notes.append("declare biomet.columns, the variables to read: <name> = "
                   "<column> [<unit>], ...; a unit may be left out where the "
                   "metadata's [biomet.vid.<name>] or the ICOS convention for "
                   "the name gives it")


def _conflicts(ids: list[FileId],
               groups: dict[str, list[Candidate]]) -> list[Conflict]:
    out: list[Conflict] = []
    # One base, one change log, one overrides file per project.
    for group, word in (("base_metadata", "the base metadata"),
                        ("changes", "the metadata changes"),
                        ("overrides", "the metadata overrides")):
        cands = [c for c in groups[group] if not c.supplement]
        if len(cands) > 1:
            out.append(Conflict(group, [c.id for c in cands],
                                f"{len(cands)} candidates for {word}; a "
                                "project takes one"))
    # Raw: the same bare name twice, and candidates covering one slot.
    out += _raw_conflicts(ids, groups["raw"])
    # Biomet: candidates covering the same time (a project reads one format).
    bio = groups["biomet"]
    pairs = []
    for i, a in enumerate(bio):
        for b in bio[i + 1:]:
            if _overlap(a.first, a.last, b.first, b.last):
                pairs.append((a, b))
    if pairs:
        ids_ = sorted({c.id for p in pairs for c in p})
        out.append(Conflict("biomet", ids_, f"{len(ids_)} biomet candidates "
                            "cover the same time; a project reads one biomet "
                            "format", [[a.files[0], b.files[0]]
                                       for a, b in pairs[:5]]))
    return out


def _overlap(a0, a1, b0, b1) -> bool:
    """Two periods share time; a period with no known start shares it with
    everything (it cannot be ruled out)."""
    if a0 is None or b0 is None:
        return True
    a1 = a1 or a0
    b1 = b1 or b0
    if a1 == a0 or b1 == b0:          # a point: inside the other, ends included
        return a0 <= b1 and b0 <= a1
    return a0 < b1 and b0 < a1


def _raw_conflicts(ids: list[FileId], raw: list[Candidate]) -> list[Conflict]:
    out: list[Conflict] = []
    by_id = {c.id: c for c in raw}
    rows = []
    names: dict[str, list[str]] = defaultdict(list)
    for f in ids:
        for r in f.roles:
            if r.group == "raw" and r.candidate in by_id:
                rows.append((f.start, f.end, r.candidate, f.path))
                names[f.name.lower()].append(f.path)
    twice = {n: ps for n, ps in names.items() if len(ps) > 1}
    if twice:
        cands = sorted({r.candidate for f in ids for r in f.roles
                        if r.group == "raw" and f.name.lower() in twice})
        out.append(Conflict("raw", cands, f"{len(twice)} file name(s) held in "
                            "more than one place: onboarding refuses a name it "
                            "would read from two places",
                            [ps[:2] for ps in list(twice.values())[:5]]))
    # Same slot within a candidate (two files starting at one time), and
    # overlapping time across candidates.
    starts: dict[tuple[str, datetime], list[str]] = defaultdict(list)
    for t0, _t1, cid, path in rows:
        if t0 is not None:
            starts[(cid, t0)].append(path)
    dup = [ps for ps in starts.values() if len(ps) > 1]
    if dup:
        cands = sorted({cid for (cid, _t), ps in starts.items() if len(ps) > 1})
        out.append(Conflict("raw", cands, f"{len(dup)} slot(s) with more than "
                            "one file starting at the same time",
                            [ps[:2] for ps in dup[:5]]))
    per_pair: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    timed = sorted((r for r in rows if r[0] is not None), key=lambda r: r[0])
    active: list[tuple] = []
    for row in timed:
        t0, t1 = row[0], row[1] or row[0]
        active = [a for a in active if (a[1] or a[0]) >= t0]
        for a in active:
            if a[2] != row[2] and _overlap(a[0], a[1], t0, t1):
                pair = tuple(sorted((a[2], row[2])))
                per_pair[pair].append([a[3], row[3]])
        active.append(row)
    untimed = {r[2] for r in rows if r[0] is None}
    for cid in sorted(untimed):
        for other in raw:
            if other.id != cid:
                per_pair.setdefault(tuple(sorted((cid, other.id))), [])
    for (a, b), ex in sorted(per_pair.items()):
        if ex:
            what = (f"{by_id[a].what} and {by_id[b].what} cover the same time "
                    f"({len(ex)} overlapping file pair(s))")
        else:
            what = (f"{by_id[a].what} and {by_id[b].what} may cover the same "
                    "time (one has no time FluxIT can read without its payload)")
        out.append(Conflict("raw", [a, b], what, ex[:5]))
    return out


# ──────────────────────────────────────────────────────────────────────
# Rendering
# ──────────────────────────────────────────────────────────────────────

def summary_line(r: IdentifyResult) -> str:
    n = len(r.files)
    parts = [f"{n} file(s)"]
    for g in GROUPS:
        k = len(r.groups.get(g, []))
        if k:
            parts.append(f"{GROUP_TITLES[g]}: {k} candidate(s)")
    parts.append(f"ignored: {len(r.ignored)}")
    if r.conflicts:
        parts.append(f"{len(r.conflicts)} conflict(s)")
    if r.empty:
        parts.append("EMPTY: nothing importable")
    return "; ".join(parts)


def _t(t: datetime | None) -> str:
    return "?" if t is None else t.strftime("%Y-%m-%d %H:%M")


def _abbrev(v: str | list[str], keep: int = 4) -> str:
    """A value for the table: a long list shortened, its length said."""
    if isinstance(v, str):
        return v
    if len(v) <= keep:
        return " | ".join(v)
    return " | ".join(v[:2]) + f" | ... ({len(v)} in all)"


def render_table(r: IdentifyResult, files: bool = False) -> str:
    out: list[str] = []
    out.append(f"fluxit identify: {', '.join(r.paths)}"
               + ("" if r.recursive else "  (no subfolders)"))
    out.append(summary_line(r))
    for note in r.notes:
        out.append(f"NOTE: {note}")
    for g in GROUPS:
        cands = r.groups.get(g, [])
        if not cands:
            continue
        out.append("")
        out.append(GROUP_TITLES[g].upper())
        for c in cands:
            state = "readable" if c.readable else f"NOT readable: {c.reason}"
            span = (f"{_t(c.first)} -> {_t(c.last)}"
                    if c.first or c.last else "no time")
            out.append(f"  {c.id:<11} {len(c.files):>6} file(s)  {span}  {state}")
            out.append(f"  {'':<11} {c.what}")
            if c.how:
                out.append(f"  {'':<11} how: {c.how}")
            for k, v in c.ini.items():
                items = v.split(",") if k.endswith("data_files") else v
                out.append(f"  {'':<11} {k} = {_abbrev(items)}")
            if c.command:
                cmd = c.command
                shown = (" ".join(cmd) if len(cmd) <= 12 else
                         " ".join(cmd[:6]) + f" ... ({len(cmd)} arguments)")
                out.append(f"  {'':<11} run: {shown}")
            if c.copies:
                out.append(f"  {'':<11} copies (not read): {len(c.copies)}")
            for note in c.notes:
                out.append(f"  {'':<11} note: {note}")
            if not files and c.files:
                first = pathlib.Path(c.files[0]).name
                last = pathlib.Path(c.files[-1]).name
                out.append(f"  {'':<11} {first}" + (f" ... {last}"
                                                    if len(c.files) > 1 else ""))
    if r.conflicts:
        out.append("")
        out.append("CONFLICTS")
        for c in r.conflicts:
            out.append(f"  {c.group}: {', '.join(c.candidates)}: {c.what}")
            for ex in c.examples[:2]:
                out.append(f"      e.g. {' | '.join(pathlib.Path(x).name for x in ex)}")
    for i, m in enumerate(r.station_configuration):
        if i == 0:
            out.append("")
            out.append("STATION CONFIGURATION (Campbell)")
        names = m.get("files") or [m.get("source", "")]
        first = pathlib.Path(names[0]).name
        more = f" and {len(names) - 1} more" if len(names) > 1 else ""
        out.append(f"  {first}{more}: table '{m.get('table')}' ({m.get('format')}), "
                   f"record {m.get('record_time')}"
                   + ("" if m.get("units_declared") else ", no units declared"))
        for v in m.get("values", []):
            mark = "  (assumed)" if v["assumed"] else ""
            out.append(f"    {v['key']} = {v['value']:.10g} {v['unit']}{mark}: {v['how']}")
        for u in m.get("undeclared", []):
            out.append(f"    not declared {u['key'] or ', '.join(u['columns'])}: {u['reason']}")
        for rep in m.get("reported", []):
            mark = "  (assumed)" if rep["assumed"] else ""
            unit = f" {rep['unit']}" if rep["unit"] else ""
            out.append(f"    read, maps to nothing: {rep['column']} = {rep['value']}"
                       f"{unit}{mark}: {rep['meaning']}")
        side = m.get("sidecar")
        if side:
            name = pathlib.Path(side["path"]).name
            for c in side["conflicts"]:
                out.append(f"    {name} also gives {c['key']} = {c['sidecar']:.10g}: "
                           f"not taken, the configuration's {c['configuration']:.10g} is")
            for x in side["refused"]:
                out.append(f"    {name}: not taken {x['key'] or ''}: {x['reason']}")
    if r.ignored:
        out.append("")
        out.append("IGNORED")
        for f in r.ignored:
            out.append(f"  {f.name}: {f.what}: {f.reason}")
    for m in r.missing:
        out.append(f"MISSING: {m}")
    for s in r.skipped:
        out.append(f"NOT WALKED: {s['path']}: {s['reason']}")
    if files:
        out.append("")
        out.append("FILES")
        for f in r.files:
            roles = ", ".join(f"{x.group}{'' if x.readable else ' (no)'}"
                              for x in f.roles) or "ignored"
            out.append(f"  {f.path}\t{f.kind}\t{roles}\t{_t(f.start)}\t{f.what}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m fluxit.identify",
        description="Say what each file under the given folders and files is, "
                    "how FluxIT would read it, and group the result as the "
                    "onboarding INI takes it: raw sources, base metadata, "
                    "changes, overrides, biomet; with conflicts and the empty "
                    "case. Reads headers and member lists, never the payload.")
    ap.add_argument("paths", nargs="+", type=pathlib.Path, metavar="PATH",
                    help="folders (walked through their subfolders) and files")
    ap.add_argument("--no-recursive", action="store_true",
                    help="read only the files directly in each folder")
    ap.add_argument("--json", action="store_true",
                    help="print the result as JSON instead of the table")
    ap.add_argument("--files", action="store_true",
                    help="with the table: one line per file as well")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="also write the JSON result to this file")
    args = ap.parse_args(argv)
    result = identify(args.paths, recursive=not args.no_recursive)
    if args.out is not None:
        args.out.write_text(result.to_json(), encoding="utf-8")
    if args.json:
        sys.stdout.write(result.to_json() + "\n")
    else:
        sys.stdout.write(render_table(result, files=args.files) + "\n")
    return 1 if len(result.missing) == len(args.paths) else 0


if __name__ == "__main__":
    raise SystemExit(main())

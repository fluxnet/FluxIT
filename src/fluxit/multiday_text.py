"""Delimited text holding several days, cut into pieces by its own time stamps.

A text file named per slot is placed by its name (``file_name_template``) and
read whole. A text file whose own time stamps span more than a day holds many
slots, so it is placed the way a Campbell TOB1 is (``fluxit.campbell``): by
the stamps inside it, and onboarded in pieces of ``onboard.TOB1_PIECE_SECONDS``.

That needs the metadata to say which column holds the stamps and how they are
written: a ``TIMESTAMP@<handle>`` entry in the profile's ``columns``, with its
strftime ``format`` in ``[vid.TIMESTAMP@<handle>]``. It is the declaration a
per-slot file already makes for its index. A multi-day file that no profile
of the metadata reads is refused, with that reason
(:func:`undeclared_refusal`): nothing else in it says where its samples are.

**Multi-day** is more than a day and a chunk of stamps
(:data:`MULTIDAY_SPAN_SECONDS`). A day file holding a few samples too many is
still one file (``store.chunk_layout``), and ``fluxit.identify`` draws the
line in the same place.

**A sample's piece** is the one its stamp falls in under the metadata's
``input_timestamp_reference``. ``end`` stamps a sample at the end of its scan
interval, so a stamp on a boundary closes the piece before it (the TOB1
rule); ``start`` opens the piece after it. The clock is the metadata's
``input_timestamp`` convention, as for a file name.

**What is read** -- never the whole file at once:

- to tell a multi-day file: its first data row and its last row (:func:`span`);
- to list its pieces: the stamps of the lines met by bisecting its bytes, so
  a piece without a sample is not listed and a file with gaps makes no empty
  pieces (:func:`piece_starts`);
- to read one piece: the stamp of the first line after every MiB, kept per
  worker as an index, then that piece's bytes only (:func:`read_window`).

Bisecting needs the stamps in time order. A file whose stamps are seen going
back in time is refused rather than read wrong.
"""
from __future__ import annotations

import csv
import io
import logging
import os
import pathlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd

from fluxit.metadata import md_effective_resolver, parse_profile
from fluxit.slot_metadata import metadata_view
from fluxit.store import CHUNK_SECONDS

logger = logging.getLogger("fluxit")

#: The kind, as fluxit.identify names it.
KIND = "text-multiday"

#: The extensions onboarding reads as delimited text (``.dat`` when it is
#: neither TOB1 nor TOB3).
TEXT_SUFFIXES = (".csv", ".txt", ".dat")

#: Stamps spanning more than this make a text file multi-day: a day and a chunk.
MULTIDAY_SPAN_SECONDS = 86400 + CHUNK_SECONDS

_INDEX_STEP = 1 << 20        # bytes between two lines of a worker's index
_TAIL_BYTES = 64 * 1024      # where the last line is looked for
_SKIP_LINES = 64             # lines whose stamp does not read, skipped at a probe
_NAT = np.iinfo(np.int64).min


@dataclass(frozen=True)
class StampColumn:
    """Where a metadata profile declares a text file's time stamps."""
    vid: str                 # TIMESTAMP@<handle>
    position: int            # 0-based, among all the file's fields
    format: str | None       # strftime, from [vid.TIMESTAMP@<handle>] format
    separator: str
    header_rows: int
    encoding: str
    expected_cols: int


def stamp_column(md_flat: dict) -> StampColumn | None:
    """The time-stamp column one metadata state's profile declares: the first
    ``TIMESTAMP@`` entry of its ``columns``, as the delimited-text reader takes
    it (``io.apply_profile_to_frame``). None when it declares none."""
    prof_id = (md_flat.get("profile_id") or md_flat.get("metadata.active_profile")
               or md_flat.get("metadata.defaults.profile_id"))
    if not prof_id:
        return None
    view = metadata_view(md_flat)
    sec = view["profiles"].get(f"profile.{prof_id}")
    if not sec:
        return None
    prof = parse_profile(sec)
    for i, col in enumerate(prof["columns_raw"]):
        if col.startswith("TIMESTAMP@"):
            fmt = (view["vids"].get(f"vid.{col}", {}) or {}).get("format")
            return StampColumn(col, i, str(fmt) if fmt else None, prof["separator"],
                               int(prof["header_rows"]), prof["encoding"],
                               int(prof["expected_cols"]))
    return None


def stamp_columns(md_index: dict, clock) -> list[StampColumn]:
    """The distinct time-stamp columns the metadata states declare, in state
    order; empty when no state declares one (then no text file is sniffed)."""
    out: list[StampColumn] = []
    state_at = md_effective_resolver(md_index)      # the states in time order
    for i in range(clock.n_states):
        sc = stamp_column(state_at(clock.state_time(i)))
        if sc is not None and sc not in out:
            out.append(sc)
    return out


def _stamps_ns(values, fmt: str) -> np.ndarray:
    """Stamps as int64 nanoseconds of the file's own (naive) clock; a value
    the format does not read is ``_NAT``. One parse for every caller, so a
    probe and a piece read a stamp alike."""
    s = pd.Series(values, dtype="string").str.strip().str.strip('"')
    t = pd.to_datetime(s, format=fmt, errors="coerce")
    return t.astype("datetime64[ns]").to_numpy().view("int64")


class _Text:
    """A text file's data lines by byte offset, and the stamp each holds."""

    def __init__(self, path: str | os.PathLike, sc: StampColumn):
        self.path = pathlib.Path(path)
        self.sc = sc
        self.fh = open(self.path, "rb")  # noqa: SIM115 -- closed by __exit__
        try:
            for _ in range(sc.header_rows):
                self.fh.readline()
            self.data_start = self.fh.tell()
            self.end = self._end_of_data()
        except BaseException:
            self.fh.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.fh.close()

    def _end_of_data(self) -> int:
        """The offset just past the last line that holds anything."""
        size = os.fstat(self.fh.fileno()).st_size
        start = max(self.data_start, size - _TAIL_BYTES)
        while True:
            self.fh.seek(start)
            kept = self.fh.read(size - start).rstrip(b" \t\r\n")
            if kept or start == self.data_start:
                return start + len(kept)
            size, start = start, max(self.data_start, start - _TAIL_BYTES)

    def fields(self, line: bytes) -> list[str]:
        text = line.decode(self.sc.encoding, errors="replace").rstrip("\r\n")
        sep = self.sc.separator
        if len(sep) == 1:
            return next(csv.reader([text], delimiter=sep), [])
        return text.split(sep)

    def stamp(self, line: bytes) -> int | None:
        f = self.fields(line)
        if len(f) <= self.sc.position or not self.sc.format:
            return None
        ns = int(_stamps_ns([f[self.sc.position]], self.sc.format)[0])
        return None if ns == _NAT else ns

    def line_at(self, off: int, limit: int) -> int | None:
        """The first line starting at or after ``off`` and before ``limit``."""
        if off <= self.data_start:
            pos = self.data_start
        else:
            self.fh.seek(off - 1)
            self.fh.readline()
            pos = self.fh.tell()
        return pos if pos < limit else None

    def stamped(self, off: int, limit: int) -> tuple[int, int | None] | None:
        """``(offset, stamp)`` of the first line at or after ``off`` and before
        ``limit`` whose stamp reads, skipping up to ``_SKIP_LINES`` that do not
        (then the stamp is None); None when no line starts in the range."""
        pos = self.line_at(off, limit)
        if pos is None:
            return None
        first = pos
        for _ in range(_SKIP_LINES):
            self.fh.seek(pos)
            line = self.fh.readline()
            if line.strip():
                ns = self.stamp(line)
                if ns is not None:
                    return pos, ns
            pos = self.fh.tell()
            if pos >= limit or not line:
                break
        return first, None

    def last_stamped(self) -> tuple[int, int] | None:
        """``(offset, stamp)`` of the last line whose stamp reads, among the
        last ``_SKIP_LINES``."""
        start = max(self.data_start, self.end - _TAIL_BYTES)
        self.fh.seek(start)
        block = self.fh.read(self.end - start)
        lines, off = [], 0
        for part in block.split(b"\n"):
            lines.append((start + off, part))
            off += len(part) + 1
        if start > self.data_start:
            lines = lines[1:]            # the first may be the tail of a line
        tried = 0
        for pos, line in reversed(lines):
            if not line.strip():
                continue
            ns = self.stamp(line)
            if ns is not None:
                return pos, ns
            tried += 1
            if tried >= _SKIP_LINES:
                break
        return None

    def field_count(self) -> tuple[int, bool]:
        """The first data line's number of fields, and whether its last is empty."""
        self.fh.seek(self.data_start)
        f = self.fields(self.fh.readline())
        return len(f), bool(f) and not f[-1].strip()


@dataclass(frozen=True)
class Span:
    """A text file's first and last stamps, naive nanoseconds of its clock."""
    column: StampColumn
    first: int
    last: int

    @property
    def seconds(self) -> float:
        return (self.last - self.first) / 1e9

    @property
    def first_time(self) -> pd.Timestamp:
        return pd.Timestamp(self.first, unit="ns")

    @property
    def last_time(self) -> pd.Timestamp:
        return pd.Timestamp(self.last, unit="ns")


def _fields_match(n: int, trailing_empty: bool, expected: int) -> bool:
    """A file's field count against a profile's, as the reader trims a
    trailing separator (``io.load_raw_file_with_profile``)."""
    return n == expected or (n == expected + 1 and trailing_empty)


def span(path: str | os.PathLike, sc: StampColumn) -> Span | None:
    """The first and last stamps of ``path`` read under ``sc``; None when
    ``sc`` has no format, the file's field count is not the profile's, or
    the first or last stamp does not read."""
    if not sc.format:
        return None
    try:
        with _Text(path, sc) as t:
            if not _fields_match(*t.field_count(), sc.expected_cols):
                return None
            a = t.stamped(t.data_start, t.end)
            b = t.last_stamped()
    except (OSError, UnicodeError, csv.Error):
        return None
    if a is None or a[1] is None or b is None:
        return None
    return Span(sc, a[1], b[1])


def multiday(path: str | os.PathLike, columns: Iterable[StampColumn]) -> Span | None:
    """The span of ``path`` under the first of ``columns`` that reads its
    stamps, when that span makes it multi-day text; None for every other file."""
    for sc in columns:
        sp = span(path, sc)
        if sp is not None:
            return sp if sp.seconds > MULTIDAY_SPAN_SECONDS else None
    return None


def _disorder(path: pathlib.Path) -> str:
    return (f"{path.name}: its time stamps go back in time, so it cannot be cut "
            "into pieces by them; FluxIT reads multi-day text in time order")


def piece_starts(path: str | os.PathLike, sp: Span, clock, piece_seconds: int) -> list[int]:
    """UTC start of every piece of ``path`` that holds at least one sample.

    Found by bisecting the file's bytes: a stretch whose two ends fall in one
    piece or in neighbouring ones is done, one with no line inside it is a
    gap, and any other is split at the first line after its middle. The clock
    and the reference are those of the metadata state in force at the file's
    first stamp, as for a TOB1 (``onboard.tob1_piece_starts``)."""
    from fluxit.timeline import naive_clock_shift
    p = pathlib.Path(path)
    _utc, keys = clock.place_instant(sp.first_time.floor("s").to_pydatetime())
    shift = naive_clock_shift(keys) * 10**9
    step = piece_seconds * 10**9
    end_ref = keys.reference == "end"

    def piece(ns: int) -> int:
        return (ns - shift - 1) // step if end_ref else (ns - shift) // step

    found: set[int] = set()
    with _Text(p, sp.column) as t:
        a = t.stamped(t.data_start, t.end)
        b = t.last_stamped()
        if a is None or a[1] is None or b is None:
            raise ValueError(f"{p.name}: its first or last time stamp does not read "
                             f"under {sp.column.vid} format {sp.column.format!r}")
        stack = [(a[0], a[1], b[0], b[1])]
        while stack:
            oa, ta, ob, tb = stack.pop()
            if tb < ta:
                raise ValueError(_disorder(p))
            pa, pb = piece(ta), piece(tb)
            found.update((pa, pb))
            if pb - pa <= 1:
                continue
            m = t.stamped(max((oa + ob) // 2, oa + 1), ob)
            if m is None:
                continue                       # no line between: a gap
            om, tm = m
            if tm is None:                     # lines whose stamps do not read
                found.update(range(pa, pb + 1))
                continue
            if not ta <= tm <= tb:
                raise ValueError(_disorder(p))
            stack.append((oa, ta, om, tm))
            stack.append((om, tm, ob, tb))
    return [int(i) * piece_seconds for i in sorted(found)]


#: A worker's index of one file: (mtime_ns, size, column, offsets, stamps,
#: end of data, field count, trailing empty field).
_INDEX_CACHE: dict = {}


def _index(path: pathlib.Path, sc: StampColumn):
    st = path.stat()
    key = str(path)
    hit = _INDEX_CACHE.get(key)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size and hit[2] == sc:
        return hit[3:]
    offsets: list[int] = []
    stamps: list[int] = []
    with _Text(path, sc) as t:
        n_fields, trailing = t.field_count()
        for off in range(t.data_start, max(t.end, t.data_start + 1), _INDEX_STEP):
            m = t.stamped(off, t.end)
            if m is None or m[1] is None or (offsets and m[0] <= offsets[-1]):
                continue
            offsets.append(m[0])
            stamps.append(m[1])
        last = t.last_stamped()
        if last is not None and (not offsets or last[0] > offsets[-1]):
            offsets.append(last[0])
            stamps.append(last[1])
        end = t.end
    off_a = np.asarray(offsets, dtype=np.int64)
    ns_a = np.asarray(stamps, dtype=np.int64)
    if ns_a.size > 1 and np.any(np.diff(ns_a) < 0):
        raise ValueError(_disorder(path))
    _INDEX_CACHE.clear()                       # one file per worker at a time
    _INDEX_CACHE[key] = (st.st_mtime_ns, st.st_size, sc, off_a, ns_a, end,
                         n_fields, trailing)
    return off_a, ns_a, end, n_fields, trailing


def read_window(path: str | os.PathLike, sc: StampColumn, lo_ns: int, hi_ns: int,
                usecols: list[int], na_values: list, decimal: str = "."
                ) -> tuple[pd.DataFrame, np.ndarray]:
    """The rows of ``path`` that can hold stamps in ``[lo_ns, hi_ns]`` (naive
    nanoseconds), read from that stretch of bytes only, as the delimited-text
    reader reads a file (``io.load_raw_file_with_profile``): the fields
    ``usecols`` by position, and every row's stamp (``_NAT`` where it does not
    read). The caller keeps the rows of its piece."""
    p = pathlib.Path(path)
    offsets, stamps, end, n_fields, trailing = _index(p, sc)
    if not _fields_match(n_fields, trailing, sc.expected_cols):
        raise ValueError(f"Column count {n_fields} != expected {sc.expected_cols} "
                         f"for {p.name} under the profile declaring {sc.vid}.")
    cols = sorted(set(usecols) | {sc.position})
    if offsets.size == 0:
        return pd.DataFrame(columns=cols), np.empty(0, dtype=np.int64)
    i0 = max(int(np.searchsorted(stamps, lo_ns, side="left")) - 1, 0)
    i1 = int(np.searchsorted(stamps, hi_ns, side="right"))
    a = int(offsets[i0])
    b = int(offsets[i1]) if i1 < offsets.size else int(end)
    with open(p, "rb") as fh:
        fh.seek(a)
        buf = fh.read(max(b - a, 0))
    if not buf.strip():
        return pd.DataFrame(columns=cols), np.empty(0, dtype=np.int64)
    df = pd.read_csv(io.BytesIO(buf), sep=sc.separator, header=None, usecols=cols,
                     dtype={sc.position: str}, encoding=sc.encoding, decimal=decimal,
                     na_values=na_values)
    ns = _stamps_ns(df[sc.position], sc.format)
    unread = ns == _NAT
    valid = ns[~unread]
    if valid.size > 1 and np.any(np.diff(valid) < 0):
        raise ValueError(_disorder(p))
    if unread.any() and str(p) not in _UNREAD_WARNED:
        _UNREAD_WARNED.add(str(p))
        logger.warning(
            "%s: %d row(s) near %s have a time stamp that %s does not read "
            "under format %r (e.g. %r); a row without a stamp cannot be placed "
            "and is not onboarded. Said once per file.", p.name, int(unread.sum()),
            pd.Timestamp(lo_ns, unit="ns"), sc.vid, sc.format,
            str(df[sc.position][unread].iloc[0]))
    return df, ns


#: Files whose unreadable stamps were already reported, once per process.
_UNREAD_WARNED: set = set()


def undeclared_refusal(path: str | os.PathLike) -> str | None:
    """Why a text file that ``fluxit.identify`` names multi-day, and that no
    profile of the metadata reads by its stamps, is not onboarded; None for
    any other file."""
    from fluxit.identify import identify_file
    try:
        f = identify_file(path)
    except Exception:  # noqa: BLE001 -- a sniff that fails names nothing
        return None
    if f.kind != KIND:
        return None
    col = f.details.get("time_column")
    fmt = f.details.get("time_format") or "<its strftime format>"
    named = f" '{col}'" if isinstance(col, str) else (f" {col + 1}" if col is not None else "")
    return (f"delimited text holding several days (its own stamps run from {f.start} "
            f"to {f.end}): FluxIT cuts such a file into slots by the time-stamp "
            "column its metadata profile declares, and no profile of the metadata "
            "reads this file's stamps. Declare the column" + named + " in the "
            "profile's columns as TIMESTAMP@<handle>, with format = " + fmt +
            " in [vid.TIMESTAMP@<handle>], and expected_cols the file's field count")

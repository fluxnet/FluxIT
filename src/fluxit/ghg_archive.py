"""LI-COR GHG archives holding several file periods, cut into pieces by their
own time stamps.

A ``.ghg`` archive normally holds one file period: an EC ``.data`` member, its
``.metadata`` and, where the station logs biomet, a ``-biomet.data`` (and a
``-biomet.metadata``). It is placed by its name (``file_name_template``) and
read whole (``onboard._read_ghg_raw``).

An archive can hold several periods instead: one set of members per period,
each named with its own start (``2026-04-10T000000_ATS-0001.data``,
``2026-04-10T003000_ATS-0001.data``, ...) and each with its own
``.metadata``, under an archive name no template reads
(``2026-03-01_to_2026-03-05_ATS-0001.ghg``). Such an archive holds many slots,
so it is placed the way a Campbell TOB1 is (``fluxit.campbell``): by the stamps
inside it, and onboarded in pieces of ``onboard.TOB1_PIECE_SECONDS``.

**Its stamps** are each data row's date and time fields (``2026-04-10`` and
``00:29:59:900``). Where they are is the member's ``.metadata``'s to say: the
``col_N_variable`` that reads ``date`` and the one that reads ``time``, field N
of a data row. Where the ``.metadata`` names neither (LI-COR's own loggers
call both ``not_numeric``), or there is no ``.metadata``, they are found by
name in the member's ``DATAH`` row, ``Date`` and ``Time``. They are
the logger's clock, read through the metadata's ``input_timestamp`` convention
and ``Site.utc_offset`` as a file name is, and they are what the members'
names, and the scrape that dates each period by them, say. The ``Seconds``
field (the logger's UTC epoch) is compared with them, warn-only, as it is
compared with a one-period archive's name. The same comparison, as data, is
:func:`clock_notes`: the scrape's ``archive-clock`` notes, and
:func:`archive_clock_notes` for a caller that places files.

**A sample's piece** is the one its stamp falls in under the metadata's
``input_timestamp_reference``, the rule of multi-day text
(``fluxit.multiday_text``): ``start`` opens the piece at a stamp on its
boundary, ``end`` closes the piece before it.

**What is read:**

- to tell such an archive: its member names, from the zip's directory;
- to list its pieces: each EC member's first data row and its last;
- to read one piece: the members whose periods meet it, each decompressed and
  its stamps parsed once per worker, then the piece's rows under the header of
  their member, through the delimited-text reader that reads a one-period
  archive (``onboard._read_csv_raw``). A piece is read as the member would be
  if the logger had cut its file there.

Design: ``docs/design/ghg-several-periods.md``.
"""
from __future__ import annotations

import configparser
import csv
import io
import itertools
import logging
import os
import pathlib
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from fluxit.notes import Note

logger = logging.getLogger("fluxit")

#: The kind, as fluxit.identify and fluxit.campbell name it.
KIND = "ghg-multi"

#: How a data row writes its stamp: its ``Date`` and ``Time`` fields joined
#: by a space (``2026-04-10 00:29:59:900``). The biomet members write theirs
#: the same way (``onboard_biomet._read_ghg_biomet_member``).
STAMP_FORMAT = "%Y-%m-%d %H:%M:%S:%f"

_NAT = np.iinfo(np.int64).min
_HEAD_BYTES = 64 * 1024      # where a member's header and first row are looked for
_TAIL_BYTES = 64 * 1024      # where its last row is looked for


@dataclass(frozen=True)
class Member:
    """One period of an archive: its EC ``.data`` member and those beside it."""
    data: str
    metadata: str | None
    biomet_data: str | None
    biomet_metadata: str | None

    @property
    def name(self) -> str:
        """The EC member's bare name, which carries the period's stamp."""
        return pathlib.PurePosixPath(self.data).name


def _is_ec_data(name: str) -> bool:
    low = name.lower()
    return low.endswith(".data") and not low.endswith("-biomet.data")


def members(zf: zipfile.ZipFile) -> list[Member]:
    """The archive's periods, one per EC ``.data`` member, in name order;
    each with the ``.metadata``, ``-biomet.data`` and ``-biomet.metadata``
    members that share its stem."""
    names = zf.namelist()
    by_lower = {n.lower(): n for n in names}
    out: list[Member] = []
    for n in sorted((n for n in names if _is_ec_data(n)), key=str.lower):
        stem = n[:-len(".data")].lower()
        out.append(Member(n, by_lower.get(stem + ".metadata"),
                          by_lower.get(stem + "-biomet.data"),
                          by_lower.get(stem + "-biomet.metadata")))
    return out


def is_multi(path: str | os.PathLike) -> bool:
    """True for an archive holding more than one EC ``.data`` member: one
    FluxIT places by its own stamps. Reads the zip's directory only."""
    try:
        with zipfile.ZipFile(path) as zf:
            return sum(_is_ec_data(n) for n in zf.namelist()) > 1
    except (OSError, zipfile.BadZipFile):
        return False


# ── Stamps ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Fields:
    """Where a member's data rows hold their stamp, by position among the
    tab-separated fields (the leading ``DATA`` token is field 0, as
    ``DATAH`` is in the header row)."""
    date: int
    time: int
    seconds: int | None


def metadata_stamp_fields(metadata: str | None) -> tuple[int, int] | None:
    """Where an EC member's ``.metadata`` puts the date and the time of a data
    row: the N of the ``col_N_variable`` reading ``date`` and of the one reading
    ``time`` (any case), each field N of the row. The ``.metadata`` counts its
    columns from 1 past the row's ``DATA`` label, field 0, as the scrape's
    conversion does (``data_row_prefix_tokens=1``); every row this module reads
    begins with that label.

    None when the text names not both, each once: LI-COR's loggers write
    ``not_numeric`` for the two, which says what EddyPro does with them, not
    what they are."""
    if not metadata:
        return None
    cp = configparser.ConfigParser(interpolation=None, strict=False,
                                   inline_comment_prefixes=(";",))
    try:
        cp.read_string(metadata)
    except configparser.Error:
        return None
    section = next((cp[s] for s in cp.sections() if s.lower() == "filedescription"),
                   None)
    if section is None:
        return None
    found: dict[str, list[int]] = {"date": [], "time": []}
    for key, value in section.items():
        m = re.fullmatch(r"col_(\d+)_variable", key.strip().lower())
        what = str(value).strip().lower()
        if m and what in found:
            found[what].append(int(m.group(1)))
    if len(found["date"]) != 1 or len(found["time"]) != 1:
        return None
    return found["date"][0], found["time"][0]


def _fields(datah: str, where: str, metadata: str | None = None) -> _Fields:
    """The stamp fields: the ``.metadata``'s (:func:`metadata_stamp_fields`)
    where it names them, else the ``DATAH`` row's ``Date`` and ``Time``. The
    ``Seconds`` field, which only a warning compares, is the ``DATAH`` row's."""
    names = [t.strip() for t in datah.rstrip("\r\n").split("\t")]
    seconds = names.index("Seconds") if "Seconds" in names else None
    declared = metadata_stamp_fields(metadata)
    if declared is not None:
        return _Fields(declared[0], declared[1], seconds)
    try:
        return _Fields(names.index("Date"), names.index("Time"), seconds)
    except ValueError:
        raise ValueError(
            f"{where}: its DATAH row names no Date and Time fields, and its "
            ".metadata no date and time column, by which an archive of several "
            "periods is placed") from None


def _metadata_text(zf: zipfile.ZipFile, m: Member) -> str | None:
    """The period's ``.metadata``, as text; None when it has none."""
    if m.metadata is None:
        return None
    return zf.read(m.metadata).decode("utf-8", errors="replace")


def stamps_ns(dates, times) -> np.ndarray:
    """Naive logger stamps as int64 nanoseconds; ``_NAT`` where a row's
    ``Date`` and ``Time`` do not read as :data:`STAMP_FORMAT`."""
    d = pd.Series(dates, dtype="string").str.strip()
    t = pd.Series(times, dtype="string").str.strip()
    parsed = pd.to_datetime(d + " " + t, format=STAMP_FORMAT, errors="coerce")
    return parsed.to_numpy(dtype="datetime64[ns]").view("int64").copy()


def _stamp_of(row: list[str] | None, f: _Fields) -> int | None:
    if row is None or len(row) <= max(f.date, f.time):
        return None
    ns = int(stamps_ns([row[f.date]], [row[f.time]])[0])
    return None if ns == _NAT else ns


def _first_data_offset(buf: bytes) -> int:
    """Where the first data row starts; -1 when ``buf`` holds none."""
    if buf.startswith(b"DATA\t"):
        return 0
    i = buf.find(b"\nDATA\t")
    return -1 if i < 0 else i + 1


def _datah(header: bytes, where: str) -> str:
    text = header.decode("utf-8", errors="replace")
    row = next((ln for ln in text.splitlines() if ln.startswith("DATAH")), None)
    if row is None:
        raise ValueError(f"{where}: no DATAH row before its first data row")
    return row.rstrip("\r")


def _row(line: bytes) -> list[str]:
    return line.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")


def _first_row(zf: zipfile.ZipFile, m: Member, where: str) -> tuple[_Fields, list[str]]:
    """The period's stamp fields and its first data row, from its head."""
    with zf.open(m.data) as fh:
        head = fh.read(_HEAD_BYTES)
    off = _first_data_offset(head)
    if off < 0:
        raise ValueError(f"{where}: no data row in its first {_HEAD_BYTES} bytes")
    fields = _fields(_datah(head[:off], where), where, _metadata_text(zf, m))
    end = head.find(b"\n", off)
    return fields, _row(head[off:end if end >= 0 else len(head)])


def _last_stamped_row(zf: zipfile.ZipFile, member: str,
                      fields: _Fields) -> list[str] | None:
    """The member's last data row whose stamp reads, from its tail. The
    member is decompressed to its end to get there (a zip member does not
    seek), and not kept."""
    size = zf.getinfo(member).file_size
    with zf.open(member) as fh:
        if size > _TAIL_BYTES:
            fh.seek(size - _TAIL_BYTES)
        tail = fh.read()
    for line in reversed(tail.split(b"\n")):
        if line.startswith(b"DATA\t"):
            row = _row(line)
            if _stamp_of(row, fields) is not None:
                return row
    return None


# ── Pieces ───────────────────────────────────────────────────────────

#: Archives whose disagreeing ``Seconds`` were reported, once per run.
_SECONDS_WARNED: set[str] = set()


def piece_starts(path: str | os.PathLike, clock, piece_seconds: int) -> list[int]:
    """UTC start of every piece an archive of several periods covers: each EC
    member from its first data row to its last, cut by the rule of the module
    docstring. Each member is read under the metadata state in force at its
    first stamp, as a TOB1 file is at its first (``onboard.tob1_piece_starts``).

    Refused, with the reason, when a member's stamps do not read or two
    members' periods overlap: the archive's samples could not be placed
    unambiguously.
    """
    from fluxit.timeline import naive_clock_shift
    p = pathlib.Path(path)
    step = piece_seconds * 10**9
    spans: list[tuple[int, int, str]] = []
    found: set[int] = set()
    with zipfile.ZipFile(p) as zf:
        for m in members(zf):
            where = f"{p.name}!{m.name}"
            fields, first = _first_row(zf, m, where)
            t0 = _stamp_of(first, fields)
            t1 = _stamp_of(_last_stamped_row(zf, m.data, fields), fields)
            if t0 is None or t1 is None:
                raise ValueError(
                    f"{where}: the Date and Time of its first or last data row "
                    f"do not read as {STAMP_FORMAT!r}")
            if t1 < t0:
                raise ValueError(f"{where}: its last data row is stamped before its first")
            _utc0, keys = clock.place_instant(
                pd.Timestamp(t0).floor("s").to_pydatetime())
            shift = naive_clock_shift(keys) * 10**9
            if keys.reference == "end":
                a, b = (t0 - shift - 1) // step, (t1 - shift - 1) // step
            else:
                a, b = (t0 - shift) // step, (t1 - shift) // step
            found.update(range(int(a), int(b) + 1))
            spans.append((t0, t1, m.name))
            _check_seconds(p.name, m.name, first, fields, (t0 - shift) // 10**9, keys)
    spans.sort()
    for (_a0, a1, a), (b0, _b1, b) in itertools.pairwise(spans):
        if b0 <= a1:
            raise ValueError(
                f"{p.name}: the periods of its members {a} and {b} overlap in "
                "time, so their samples cannot be placed one way")
    return [int(i) * piece_seconds for i in sorted(found)]


def _check_seconds(archive: str, member: str, row: list[str], f: _Fields,
                   utc: int, keys) -> None:
    """Warn, once per archive, when a member's first ``Seconds`` disagrees
    with its ``Date`` and ``Time`` read through the metadata: a mis-declared
    zone or convention, or a logger whose two clocks part. Never refuses."""
    if f.seconds is None or archive in _SECONDS_WARNED or len(row) <= f.seconds:
        return
    try:
        seconds = int(float(row[f.seconds]))
    except ValueError:
        return
    if abs(seconds - utc) > SECONDS_TOLERANCE:
        _SECONDS_WARNED.add(archive)
        logger.warning(
            "%s: the Seconds field of %s's first data row (%d) disagrees by %d s "
            "with its Date and Time read through the metadata (utc_offset %s, "
            "%s); the archive is placed by Date and Time. Check Site.utc_offset "
            "and input_timestamp.", archive, member, seconds, seconds - utc,
            keys.utc_offset, keys.input_type)


# ── The logger's two clocks, as a note ───────────────────────────────

#: How far a period's ``Seconds`` may lie from its Date and Time before the
#: two are said to disagree, in seconds: they are one instant, ``Seconds``
#: whole and Date and Time read to the second. :func:`_check_seconds`'s
#: margin.
SECONDS_TOLERANCE = 2

#: Bytes of an EC member's head that :func:`first_clock` is given by the
#: scrape: its preamble, ``DATAH`` row and first data row.
CLOCK_HEAD_BYTES = 8192


@dataclass(frozen=True)
class ClockReading:
    """A period's first data row as the logger's two clocks write it."""
    archive: str        # the archive's file name
    member: str         # the period's EC ``.data`` member, bare name
    seconds: int        # its ``Seconds`` field: the logger's UTC epoch
    stamp: str          # its Date and Time, as written
    naive: datetime     # the same, read to the second, no zone


def first_clock(head: bytes, archive: str, member: str,
                metadata: str | None = None) -> ClockReading | None:
    """The first data row's ``Seconds`` and Date and Time, from the head of
    an EC member (one period of any archive, one-period or several). The
    stamp fields are the ones that place a period (:func:`_fields`). None
    when the head holds no whole data row, the member has no ``Seconds``
    field or no Date and Time, or one of them does not read: there is then
    nothing to compare."""
    where = f"{archive}!{member}"
    off = _first_data_offset(head)
    if off < 0:
        return None
    end = head.find(b"\n", off)
    if end < 0:                          # the row runs past the head
        return None
    try:
        f = _fields(_datah(head[:off], where), where, metadata)
    except ValueError:
        return None
    row = _row(head[off:end])
    ns = _stamp_of(row, f)
    if f.seconds is None or ns is None or len(row) <= f.seconds:
        return None
    try:
        seconds = int(float(row[f.seconds]))
    except ValueError:
        return None
    return ClockReading(archive, member, seconds,
                        f"{row[f.date].strip()} {row[f.time].strip()}",
                        pd.Timestamp(ns).floor("s").to_pydatetime())


def first_clocks(path: str | os.PathLike) -> list[ClockReading]:
    """:func:`first_clock` of every period of an archive, in name order;
    the periods with nothing to compare left out. Heads only."""
    p = pathlib.Path(path)
    out: list[ClockReading] = []
    with zipfile.ZipFile(p) as zf:
        for m in members(zf):
            with zf.open(m.data) as fh:
                head = fh.read(_HEAD_BYTES)
            r = first_clock(head, p.name, m.name, _metadata_text(zf, m))
            if r is not None:
                out.append(r)
    return out


def _hhmm(seconds: int) -> str:
    sign = "-" if seconds < 0 else "+"
    s = abs(int(seconds))
    return f"{sign}{s // 3600:02d}:{s % 3600 // 60:02d}"


def suggested_utc_offset(offset_seconds: int, difference: int) -> str | None:
    """The UTC offset (``±HH:MM``) under which Date and Time, read at
    ``offset_seconds``, would agree with ``Seconds``: the offset less the
    difference. None unless the difference is a whole number of hours and
    the offset it gives within ±14 h -- otherwise it is not a time zone that
    parts the two."""
    if difference % 3600:
        return None
    suggested = int(offset_seconds) - int(difference)
    return _hhmm(suggested) if abs(suggested) <= 14 * 3600 else None


def _note(level: str, *, code: str, subject: str, message: str,
          values: dict) -> Note:
    return Note(level=level, code=code, subject=subject, message=message,
                values=values)


def _clock_group(reading: ClockReading, difference: int):
    """What one note gathers: a difference a time zone can make (a whole
    number of quarter hours) wherever it is seen, any other within its own
    archive -- a ``Seconds`` that does not move with Date and Time differs
    by another amount in every period, and would otherwise be a note per
    period."""
    return ("zone", difference) if difference % 900 == 0 else ("archive", reading.archive)


def clock_notes(readings) -> list[Note]:
    """``archive-clock`` notes (:mod:`fluxit.notes`) for the periods whose
    ``Seconds`` and Date and Time disagree by more than
    :data:`SECONDS_TOLERANCE`: one per distinct difference a time zone can
    make, with how many periods and archives show it, and one per archive
    for any other (:func:`_clock_group`), in the order they first appear.
    Each carries the first period it gathers.

    ``readings`` is a sequence of ``(ClockReading, utc, utc_offset)``: the
    reading, its Date and Time read as a UTC epoch, and the offset (a
    ``timedelta``) that reading used. The caller reads them -- the scrape in
    the zone each archive declares, onboarding through the metadata
    (:func:`archive_clock_notes`). A note: nothing is read or placed
    differently, the archive is placed by Date and Time."""
    groups: dict[tuple, list] = {}
    for reading, utc, offset in readings:
        difference = reading.seconds - int(utc)
        if abs(difference) > SECONDS_TOLERANCE:
            groups.setdefault(_clock_group(reading, difference), []).append(
                (reading, int(utc), int(offset.total_seconds()), difference))
    notes: list[Note] = []
    for shown in groups.values():
        r, utc, offset, difference = shown[0]
        archives = len({x[0].archive for x in shown})
        amounts = sorted({x[3] for x in shown})
        suggested = suggested_utc_offset(offset, difference)
        if len(shown) == 1:
            spread = ""
        elif len(amounts) == 1:
            spread = (f" {len(shown)} periods in {archives} archive(s) disagree "
                      "by as much.")
        else:
            spread = (f" {len(shown)} periods of the archive disagree, by "
                      f"{len(amounts)} amounts from {amounts[0]} s to "
                      f"{amounts[-1]} s.")
        verdict = (f"they would agree at UTC{suggested}: check Site.utc_offset "
                   "and input_timestamp" if suggested else
                   "no whole-hour UTC offset makes them agree")
        notes.append(_note(
            "warning", code="archive-clock", subject="Site.utc_offset",
            message=(f"{r.archive}: the Seconds field of {r.member}'s first data "
                     f"row ({r.seconds}) disagrees by {difference} s with its "
                     f"Date and Time ({r.stamp}, read at UTC{_hhmm(offset)}); "
                     f"{verdict}.{spread} The archive is placed by Date and Time."),
            values={"archive": r.archive, "member": r.member,
                    "seconds": r.seconds, "date_time": r.stamp,
                    "date_time_utc": utc, "utc_offset": _hhmm(offset),
                    "difference": difference,
                    "suggested_utc_offset": suggested,
                    "periods": len(shown), "archives": archives,
                    "differences": len(amounts)}))
    return notes


def archive_clock_notes(path: str | os.PathLike, clock) -> list[Note]:
    """:func:`clock_notes` of one archive as onboarding reads it: each
    period's Date and Time placed through the metadata state in force at it
    (``FileClock.place_instant``), as :func:`piece_starts` places a period.
    For a caller that places files and wants what the log line says as data;
    an archive of one period or of several."""
    pairs = []
    for r in first_clocks(path):
        utc, keys = clock.place_instant(r.naive)
        pairs.append((r, utc, keys.utc_offset))
    return clock_notes(pairs)


@dataclass
class _Decoded:
    """One member, decompressed: its header lines, its data lines by byte
    offset, and each line's stamp."""
    header: bytes        # every line before the first data row
    body: bytes          # the data rows
    starts: np.ndarray   # where each line of ``body`` starts
    ends: np.ndarray     # where it ends, past its newline
    ns: np.ndarray       # its naive stamp, int64 ns; _NAT if it has none
    datah: str


def _line_stamps(body: bytes, n_lines: int, f: _Fields) -> np.ndarray:
    """Each line's stamp, one per line of ``body``: ``_NAT`` for a line that
    is not a data row or whose stamp does not read."""
    cols = [0, f.date, f.time]
    df = None
    try:
        df = pd.read_csv(io.BytesIO(body), sep="\t", header=None, usecols=cols,
                         dtype=str, skip_blank_lines=False, na_filter=False,
                         quoting=csv.QUOTE_NONE, engine="c")
    except (ValueError, pd.errors.ParserError):
        df = None
    if df is not None and len(df) == n_lines:
        tag, dates, times = df[0], df[f.date], df[f.time]
    else:
        # A row the C parser will not take (a short or ragged line): one line
        # at a time, which every line survives.
        rows = [_row(ln) for ln in body.split(b"\n")[:n_lines]]
        tag = pd.Series([r[0] for r in rows], dtype="string")
        dates = [r[f.date] if len(r) > f.date else None for r in rows]
        times = [r[f.time] if len(r) > f.time else None for r in rows]
    ns = stamps_ns(dates, times)
    ns[np.asarray(pd.Series(tag, dtype="string").fillna("") != "DATA")] = _NAT
    return ns


def _decode(payload: bytes, where: str, metadata: str | None = None) -> _Decoded:
    off = _first_data_offset(payload)
    if off < 0:
        raise ValueError(f"{where}: no data row")
    header, body = payload[:off], payload[off:]
    datah = _datah(header, where)
    fields = _fields(datah, where, metadata)
    nl = np.flatnonzero(np.frombuffer(body, dtype=np.uint8) == 10)
    starts = np.concatenate(([0], nl + 1)).astype(np.int64)
    ends = np.concatenate((nl + 1, [len(body)])).astype(np.int64)
    if starts[-1] >= len(body):          # the newline closing the last row
        starts, ends = starts[:-1], ends[:-1]
    return _Decoded(header, body, starts, ends,
                    _line_stamps(body, len(starts), fields), datah)


#: A worker's decoded member: (path, member) -> (mtime_ns, size, _Decoded).
#: One at a time, as a TOB1 frame is: pieces arrive in time order.
_DECODED: dict = {}

#: A worker's members of an archive by first stamp:
#: path -> (mtime_ns, size, [(first ns, member)]).
_FIRSTS: dict = {}


def _decoded(p: pathlib.Path, member: str) -> _Decoded:
    st = p.stat()
    key = (str(p), member)
    hit = _DECODED.get(key)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return hit[2]
    with zipfile.ZipFile(p) as zf:
        payload = zf.read(member)
        period = next((m for m in members(zf) if m.data == member), None)
        metadata = _metadata_text(zf, period) if period is not None else None
    dec = _decode(payload, f"{p.name}!{pathlib.PurePosixPath(member).name}", metadata)
    _DECODED.clear()
    _DECODED[key] = (st.st_mtime_ns, st.st_size, dec)
    return dec


def _member_firsts(p: pathlib.Path) -> list[tuple[int, str]]:
    """Each EC member with the stamp of its first data row, in time order.
    Heads only."""
    st = p.stat()
    hit = _FIRSTS.get(str(p))
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return hit[2]
    out: list[tuple[int, str]] = []
    with zipfile.ZipFile(p) as zf:
        for m in members(zf):
            fields, first = _first_row(zf, m, f"{p.name}!{m.name}")
            t0 = _stamp_of(first, fields)
            if t0 is None:
                raise ValueError(f"{p.name}!{m.name}: the Date and Time of its "
                                 f"first data row do not read as {STAMP_FORMAT!r}")
            out.append((t0, m.data))
    out.sort()
    _FIRSTS[str(p)] = (st.st_mtime_ns, st.st_size, out)
    return out


def read_piece(path: str | os.PathLike, lo_ns: int, hi_ns: int,
               end_ref: bool) -> tuple[bytes, np.ndarray]:
    """The rows of an archive of several periods stamped in one piece --
    ``[lo, hi)`` on the logger's naive clock, ``(lo, hi]`` under an end
    reference -- as text: the header of the member they are in, then the rows
    in file order. With them, each row's stamp (naive ns). Empty when no row
    is stamped in the piece.

    A piece holding rows of two members is read under the first one's header,
    and refused when their ``DATAH`` rows differ: one profile reads a piece.
    """
    p = pathlib.Path(path)
    firsts = _member_firsts(p)
    parts: list[tuple[str, _Decoded, np.ndarray]] = []
    for i, (first, member) in enumerate(firsts):
        nxt = firsts[i + 1][0] if i + 1 < len(firsts) else None
        # A member's rows run from its first stamp to before the next
        # member's (piece_starts refuses an archive whose periods overlap).
        if first > hi_ns or (nxt is not None and nxt <= lo_ns):
            continue
        dec = _decoded(p, member)
        ns = dec.ns
        mask = ((ns > lo_ns) & (ns <= hi_ns)) if end_ref else ((ns >= lo_ns) & (ns < hi_ns))
        idx = np.flatnonzero(mask)
        if len(idx):
            parts.append((member, dec, idx))
    if not parts:
        return b"", np.empty(0, dtype=np.int64)
    if len({dec.datah for _m, dec, _i in parts}) > 1:
        names = " and ".join(pathlib.PurePosixPath(m).name for m, _d, _i in parts)
        raise ValueError(f"{p.name}: one piece holds rows of {names}, whose DATAH "
                         "rows differ; one profile reads a piece")
    chunks = [parts[0][1].header]
    stamps = []
    for _m, dec, idx in parts:
        if idx[-1] - idx[0] + 1 == len(idx):
            text = dec.body[dec.starts[idx[0]]:dec.ends[idx[-1]]]
        else:
            text = b"".join(dec.body[dec.starts[j]:dec.ends[j]] for j in idx)
        chunks.append(text if text.endswith(b"\n") else text + b"\n")
        stamps.append(dec.ns[idx])
    ns = np.concatenate(stamps)
    if np.any(np.diff(ns) < 0):
        raise ValueError(f"{p.name}: the rows of one piece are not in time order")
    return b"".join(chunks), ns


# ── Biomet ───────────────────────────────────────────────────────────

def _biomet_stamp_fields(datah: str | None, metadata: str | None) -> _Fields:
    """Where a biomet member's records hold their ``DATE`` and ``TIME``: as
    its ``-biomet.metadata`` names its columns, where it names each once
    (``onboard_biomet.ghg_biomet_metadata_columns``, the biomet reader's own
    rule), else by name in its ``DATAH`` row. ValueError when neither does."""
    from fluxit.onboard_biomet import ghg_biomet_metadata_columns
    declared = [name.strip().upper()
                for name, _unit in ghg_biomet_metadata_columns(metadata) or []]
    if declared.count("DATE") == 1 and declared.count("TIME") == 1:
        return _Fields(declared.index("DATE") + 1, declared.index("TIME") + 1, None)
    names = [t.strip().upper() for t in (datah or "").split("\t")]
    return _Fields(names.index("DATE"), names.index("TIME"), None)


def biomet_firsts(path: str | os.PathLike) -> list[tuple[str, datetime]]:
    """Each period's ``-biomet.data`` member with the naive stamp of its first
    record (its ``DATE`` and ``TIME``, as the biomet reader reads them), in
    time order; a member whose first record does not read is left out, with a
    warning. Heads only."""
    p = pathlib.Path(path)
    out: list[tuple[str, datetime]] = []
    with zipfile.ZipFile(p) as zf:
        for m in members(zf):
            if m.biomet_data is None:
                continue
            where = f"{p.name}!{pathlib.PurePosixPath(m.biomet_data).name}"
            with zf.open(m.biomet_data) as fh:
                head = fh.read(_HEAD_BYTES)
            metadata = (zf.read(m.biomet_metadata).decode("utf-8", errors="replace")
                        if m.biomet_metadata else None)
            off = _first_data_offset(head)
            t0 = None
            if off >= 0:
                datah = next((ln.rstrip("\r") for ln in head[:off].decode(
                    "utf-8", errors="replace").splitlines() if ln.startswith("DATAH")), None)
                try:
                    f = _biomet_stamp_fields(datah, metadata)
                    end = head.find(b"\n", off)
                    t0 = _stamp_of(_row(head[off:end if end >= 0 else len(head)]), f)
                except ValueError:
                    t0 = None
            if t0 is None:
                logger.warning("%s: its first record's DATE and TIME do not read; "
                               "its biomet is not onboarded.", where)
                continue
            out.append((m.biomet_data, pd.Timestamp(t0).to_pydatetime()))
    out.sort(key=lambda x: x[1])
    return out

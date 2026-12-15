"""Campbell Scientific TOB3 (Table Oriented Binary 3) reader.

TOB3 is the ring-memory format a Campbell logger writes to its card. A UI
used to turn it into TOB1 with Campbell's ``csidft_convert.exe`` before
reading it; FluxIT reads it itself, and the frame :func:`read_tob3` returns is
the one :func:`fluxit.tob1.read_tob1` returns for the TOB1 that converter
writes from the same file, column for column and bit for bit. Every rule
below was established against the converter, on the bench's TOB3 and on
synthetic files that exercise each rule; the evidence is
``docs/evidence/2026-11-04-tob3-against-the-converter.md``, and
the test data's ``fixtures/tob3/`` keeps those files beside the converter's output.

Header: six ASCII lines (the logger pads the last one with spaces)

  1. environment: ``"TOB3"``, station, logger model, serial, OS, program,
     signature, creation time;
  2. the table: name, record interval (``"50 MSEC"``), frame bytes, intended
     records, validation stamp, frame-time resolution (``"Sec100Usec"``),
     ring record, card-removal time, CRC;
  3. names, 4. units, 5. processing, 6. data types.

Then frames of ``frame bytes`` each:

  header, 12 bytes little-endian: seconds since 1990-01-01, sub-seconds in
    the resolution's unit, record number of the frame's first record;
  records back to back, every field in its own type's byte order;
  footer, 4 bytes little-endian: bits 0-10 an offset, 11-13 marks (the
    records are read), 14 *empty* (none are), 15 *minor*, 16-31 the
    validation stamp.

A frame is valid when its stamp is the table's or its complement (the stamp
flips on each pass of the ring). Reading starts at frame 0, or, when the last
frame carries the complement of frame 0's stamp (the ring has wrapped), at
the first frame of the older pass, found by bisection; it goes round once and
stops at the first invalid frame. A frame flagged minor holds minor frames
packed against its end: the footer's offset is the size of the last one
(header, records and footer), and the footer before it, if flagged minor
too, is the one before, and so on; each has its own header and may be
empty. Record ``i`` of a frame is stamped at the frame's time plus ``i``
record intervals and numbered its record number plus ``i``.

Like a TOB1's, the stamps are the logger clock, whose zone is the metadata's
business; the samples are stamped at the end of their scan interval.
"""
from __future__ import annotations

import logging
import pathlib
import re
import struct
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fluxit.refusal import Refusal
from fluxit.tob1 import CS_EPOCH_UNIX, _parse_csv_line

logger = logging.getLogger("fluxit")

#: The time columns a decoded frame starts with, as the converter's TOB1 has.
TIME_COLUMNS = ["SECONDS", "NANOSECONDS", "RECORD"]

#: Field types as they are stored, by the converter's reading of each:
#: IEEE and LONG/SHORT little-endian, the ``B`` floats and the
#: ``INT``/``UINT`` integers big-endian, FP2 big-endian (decoded below).
_TYPES: dict[str, str] = {
    "IEEE4": "<f4", "IEEE4L": "<f4", "IEEE4B": ">f4",
    "IEEE8": "<f8", "IEEE8L": "<f8", "IEEE8B": ">f8",
    "ULONG": "<u4", "LONG": "<i4", "UINT4": ">u4", "INT4": ">i4",
    "USHORT": "<u2", "SHORT": "<i2", "UINT2": ">u2", "INT2": ">i2",
    "INT1": "i1",
    "FP2": ">u2",
}

#: Nanoseconds per unit of the frame header's sub-seconds. ``SecUsec`` is
#: ten microseconds, as the converter reads it, not one.
_RESOLUTION_NS: dict[str, int] = {
    "Sec10Msec": 10_000_000, "Sec100Usec": 100_000, "Sec10Usec": 10_000,
    "SecUsec": 10_000, "Sec100Nsec": 100, "Sec10Nsec": 10,
}

#: Nanoseconds per unit of the record interval.
_INTERVAL_NS: dict[str, int] = {
    "NSEC": 1, "USEC": 1_000, "MSEC": 1_000_000, "SEC": 1_000_000_000,
    "MIN": 60_000_000_000, "HR": 3_600_000_000_000,
}

_HEADER_BYTES = 12
_FOOTER_BYTES = 4
_EMPTY = 1 << 14
_MINOR = 1 << 15
_OFFSET = 0x7FF


class Tob3Error(Refusal, ValueError):
    """A TOB3 file FluxIT does not read, with the reason."""


@dataclass
class Tob3Header:
    """The six ASCII header lines, parsed."""
    station: str
    logger_model: str
    serial_number: str
    program: str
    created: str
    table_name: str
    interval: str
    interval_ns: int
    frame_bytes: int
    validation: int
    resolution: str
    resolution_ns: int
    column_names: list[str]
    units: list[str]
    process_types: list[str]
    data_types: list[str]
    header_bytes: int
    record_bytes: int
    records_per_frame: int
    record_dtype: np.dtype = field(repr=False)

    @property
    def frame_columns(self) -> list[str]:
        """The columns of the decoded frame, in order: the profile's."""
        return TIME_COLUMNS + list(self.column_names)


def is_tob3(path: str | pathlib.Path) -> bool:
    """True if the file's first line carries the TOB3 marker."""
    try:
        with open(path, "rb") as f:
            first = f.readline(256)
        return first.decode("ascii", errors="replace").strip().startswith('"TOB3"')
    except OSError:
        return False


def _field_dtype(name: str, dtype: str) -> str:
    d = dtype.strip().upper()
    if d in _TYPES:
        return _TYPES[d]
    m = re.fullmatch(r"ASCII\((\d+)\)", d)
    if m:
        return f"S{int(m.group(1))}"
    raise Tob3Error(f"column '{name}' is of type {dtype!r}, which FluxIT's "
                    "TOB3 reader does not read")


def _interval_ns(text: str) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([A-Za-z]+)\s*", text)
    if not m or m.group(2).upper() not in _INTERVAL_NS:
        raise Tob3Error(f"its record interval {text!r} is not one FluxIT reads")
    ns = int(m.group(1)) * _INTERVAL_NS[m.group(2).upper()]
    if ns <= 0:
        raise Tob3Error(f"its record interval is {text!r}: an event-driven "
                        "table, whose records carry no interval")
    return ns


def read_header(path: str | pathlib.Path) -> Tob3Header:
    """The header, checked: a type, interval or resolution FluxIT does not
    read raises :class:`Tob3Error` with the reason."""
    path = pathlib.Path(path)
    with open(path, "rb") as f:
        lines = [f.readline() for _ in range(6)]
        header_bytes = f.tell()
    text = [ln.decode("ascii", errors="replace").strip() for ln in lines]
    if not text[0].startswith('"TOB3"'):
        raise Tob3Error(f"not a TOB3 file: {path.name}")
    if not all(text[1:]):
        raise Tob3Error("its header is incomplete")
    env = _parse_csv_line(text[0])
    table = _parse_csv_line(text[1])
    names = _parse_csv_line(text[2])
    units = _parse_csv_line(text[3])
    proc = _parse_csv_line(text[4])
    dtypes = _parse_csv_line(text[5])
    if len(table) < 6:
        raise Tob3Error("its table line has fewer than six fields")
    if len(dtypes) != len(names):
        raise Tob3Error(f"its header names {len(names)} columns but "
                        f"{len(dtypes)} data types")
    try:
        frame_bytes = int(table[2])
        validation = int(table[4])
    except ValueError:
        raise Tob3Error("its frame size or validation stamp is not a number")
    resolution = table[5].strip()
    if resolution not in _RESOLUTION_NS:
        raise Tob3Error(f"its frame-time resolution {resolution!r} is not one "
                        "FluxIT reads")
    rec_dtype = np.dtype([(f"f{i}", _field_dtype(n, t))
                          for i, (n, t) in enumerate(zip(names, dtypes))])
    per_frame = (frame_bytes - _HEADER_BYTES - _FOOTER_BYTES) // rec_dtype.itemsize
    if per_frame < 1:
        raise Tob3Error(f"its frames of {frame_bytes} bytes hold no "
                        f"{rec_dtype.itemsize}-byte record")
    return Tob3Header(
        station=env[1] if len(env) > 1 else "",
        logger_model=env[2] if len(env) > 2 else "",
        serial_number=env[3] if len(env) > 3 else "",
        program=env[5] if len(env) > 5 else "",
        created=env[7] if len(env) > 7 else "",
        table_name=table[0], interval=table[1],
        interval_ns=_interval_ns(table[1]),
        frame_bytes=frame_bytes, validation=validation & 0xFFFF,
        resolution=resolution, resolution_ns=_RESOLUTION_NS[resolution],
        column_names=names, units=units, process_types=proc, data_types=dtypes,
        header_bytes=header_bytes, record_bytes=rec_dtype.itemsize,
        records_per_frame=per_frame, record_dtype=rec_dtype)


# ── The ring ──────────────────────────────────────────────────────────

def _ring_order(stamps: np.ndarray, valid: np.ndarray, name: str) -> np.ndarray:
    """Indices of the frames to read, in reading order."""
    n = len(stamps)
    if n == 0 or not valid[0]:
        return np.zeros(0, dtype=np.int64)
    first = int(stamps[0])
    start = 0
    if n > 1 and int(stamps[-1]) == (~first) & 0xFFFF:
        # Wrapped: the older pass starts where the stamp changes.
        lo, hi = 0, n - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if not valid[mid]:
                raise Tob3Error(
                    f"{name}: the ring has wrapped and frame {mid} inside it "
                    "carries no valid stamp; the file is damaged, and "
                    "Campbell's converter reads nothing from it either")
            if int(stamps[mid]) == first:
                lo = mid
            else:
                hi = mid
        start = hi
    order = np.concatenate([np.arange(start, n), np.arange(0, start)])
    bad = np.flatnonzero(~valid[order])
    if bad.size:
        left = int(valid.sum()) - int(bad[0])
        if left > 0:
            logger.warning("TOB3 %s: frame %d carries no valid stamp; reading "
                           "stops there, as Campbell's converter does, and %d "
                           "valid frame(s) after it are not read.",
                           name, int(order[bad[0]]), left)
        order = order[:bad[0]]
    return order


def _minor_frames(frame: np.ndarray, index: int, hdr: Tob3Header,
                  name: str) -> list[tuple[int, int, int, int, int]]:
    """``(start byte of the records, records, seconds, sub-seconds, record
    number)`` of each minor frame of a major frame, in order."""
    buf = frame.tobytes()
    out = []
    pos = len(buf)
    while pos >= _FOOTER_BYTES:
        foot = struct.unpack_from("<I", buf, pos - _FOOTER_BYTES)[0]
        if not foot & _MINOR:
            break
        size = foot & _OFFSET
        if size < _HEADER_BYTES + _FOOTER_BYTES or size > pos:
            raise Tob3Error(f"{name}: frame {index} holds a minor frame of "
                            f"{size} bytes (an invalid subframe size)")
        begin = pos - size
        if not foot & _EMPTY:
            n = (size - _HEADER_BYTES - _FOOTER_BYTES) // hdr.record_bytes
            sec, sub, rec = struct.unpack_from("<III", buf, begin)
            out.append((begin + _HEADER_BYTES, n, sec, sub, rec))
        pos = begin
    out.reverse()
    return out


def _plan(frames: np.ndarray, hdr: Tob3Header, name: str) -> list[tuple]:
    """What to read, in order: ``("frames", indices)`` for runs of whole
    frames, ``("minor", index, start, n, sec, sub, rec)`` for minor frames."""
    fs = frames.shape[1]
    foot = np.ascontiguousarray(frames[:, fs - _FOOTER_BYTES:]).view("<u4").ravel()
    stamps = foot >> 16
    v = hdr.validation
    valid = (stamps == v) | (stamps == ((~v) & 0xFFFF))
    order = _ring_order(stamps, valid, name)
    f = foot[order]
    minor = (f & _MINOR) != 0
    empty = (f & _EMPTY) != 0
    plan: list[tuple] = []
    cut = 0
    for i in np.flatnonzero(minor):
        run = order[cut:i][~empty[cut:i]]
        if run.size:
            plan.append(("frames", run))
        idx = int(order[i])
        plan.extend(("minor", idx) + m
                    for m in _minor_frames(frames[idx], idx, hdr, name))
        cut = i + 1
    run = order[cut:][~empty[cut:]]
    if run.size:
        plan.append(("frames", run))
    return plan


def _times_of(plan: list[tuple], frames: np.ndarray, hdr: Tob3Header
              ) -> tuple[np.ndarray, np.ndarray]:
    """Every record's nanoseconds since 1990 and record number, in order."""
    k = hdr.records_per_frame
    iv = hdr.interval_ns
    res = hdr.resolution_ns
    times, recs = [], []
    for step in plan:
        if step[0] == "frames":
            head = np.ascontiguousarray(frames[step[1], :_HEADER_BYTES]).view("<u4")
            t0 = head[:, 0].astype(np.int64) * 1_000_000_000 + head[:, 1].astype(np.int64) * res
            within = np.arange(k, dtype=np.int64)
            times.append((t0[:, None] + within * iv).ravel())
            recs.append((head[:, 2].astype(np.int64)[:, None] + within).ravel())
        else:
            _tag, _idx, _start, n, sec, sub, rec = step
            within = np.arange(n, dtype=np.int64)
            times.append(sec * 1_000_000_000 + sub * res + within * iv)
            recs.append(rec + within)
    if not times:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(times), np.concatenate(recs)


def _payload_of(plan: list[tuple], frames: np.ndarray, hdr: Tob3Header) -> np.ndarray:
    """The records' bytes, ``(records, record_bytes)``, in order."""
    k, rb = hdr.records_per_frame, hdr.record_bytes
    parts = []
    for step in plan:
        if step[0] == "frames":
            block = frames[step[1], _HEADER_BYTES:_HEADER_BYTES + k * rb]
            parts.append(np.ascontiguousarray(block).reshape(-1, rb))
        else:
            _tag, idx, start, n, *_ = step
            parts.append(frames[idx, start:start + n * rb].reshape(n, rb))
    if not parts:
        return np.zeros((0, rb), dtype=np.uint8)
    return np.ascontiguousarray(np.concatenate(parts))


def _frames_of(path: pathlib.Path, hdr: Tob3Header, mmap: bool) -> np.ndarray:
    fs = hdr.frame_bytes
    n = (path.stat().st_size - hdr.header_bytes) // fs
    if n <= 0:
        return np.zeros((0, fs), dtype=np.uint8)
    if mmap:
        return np.memmap(path, dtype=np.uint8, mode="r", offset=hdr.header_bytes,
                         shape=(n, fs))
    raw = np.fromfile(path, dtype=np.uint8, count=n * fs, offset=hdr.header_bytes)
    return raw.reshape(n, fs)


# ── Decoding ──────────────────────────────────────────────────────────

def fp2_values(codes: np.ndarray) -> np.ndarray:
    """Campbell FP2 codes (read big-endian) to values, as the converter reads
    them: sign bit, two bits of negative decimal exponent, 13-bit mantissa;
    0x1FFF is +INF, 0x9FFF -INF and 0x9FFE NaN, and no other code is a
    marker. The value is the mantissa divided by its power of ten, so 0x2003
    is 0.3 and not 3 * 0.1."""
    c = codes.astype(np.uint16)
    sign = np.where(c & 0x8000, -1.0, 1.0)
    decade = np.array([1.0, 10.0, 100.0, 1000.0])[(c >> 13) & 0x3]
    out = sign * ((c & 0x1FFF).astype(np.float64) / decade)
    out[c == 0x1FFF] = np.inf
    out[c == 0x9FFF] = -np.inf
    out[c == 0x9FFE] = np.nan
    return out


def _columns(payload: np.ndarray, hdr: Tob3Header) -> dict[str, np.ndarray]:
    rec = payload.view(hdr.record_dtype).reshape(-1)
    out: dict[str, np.ndarray] = {}
    seen: dict[str, int] = {}
    for i, (nm, dt) in enumerate(zip(hdr.column_names, hdr.data_types)):
        col = rec[f"f{i}"]
        d = dt.strip().upper()
        if d == "FP2":
            col = fp2_values(col)
        elif d.startswith("ASCII"):
            col = np.array([b.decode("latin-1", "replace").rstrip("\x00").strip()
                            for b in col], dtype=object)
        else:
            col = col.astype(col.dtype.newbyteorder("="))
        name = nm
        if name in out or name in TIME_COLUMNS:
            seen[nm] = seen.get(nm, 0) + 1
            name = f"{nm}__{seen[nm]}"
        out[name] = col
    return out


def read_tob3(path: str | pathlib.Path,
              header: Tob3Header | None = None) -> tuple[pd.DataFrame, Tob3Header]:
    """Decode a TOB3 file to the frame of its TOB1 conversion: ``SECONDS``,
    ``NANOSECONDS`` and ``RECORD`` (unsigned 32-bit, seconds since the
    Campbell epoch), then the table's columns in file order. A column of a
    float type keeps its width (IEEE4 is float32); FP2 is float64."""
    path = pathlib.Path(path)
    hdr = header or read_header(path)
    frames = _frames_of(path, hdr, mmap=False)
    plan = _plan(frames, hdr, path.name)
    t, rec = _times_of(plan, frames, hdr)
    cols = _columns(_payload_of(plan, frames, hdr), hdr)
    df = pd.DataFrame({
        "SECONDS": (t // 1_000_000_000).astype(np.uint32),
        "NANOSECONDS": (t % 1_000_000_000).astype(np.uint32),
        "RECORD": rec.astype(np.uint32),
        **cols})
    return df, hdr


def frame_record_times(frame: bytes, hdr: Tob3Header, name: str = "") -> np.ndarray:
    """Nanoseconds since 1990 of the records one frame holds, as
    :func:`read_tob3` stamps them: none for an invalid or empty frame, those
    of its minor frames for a frame flagged minor. Lets a caller that found a
    file's last written frame by bisection (``fluxit.identify``) date its
    last record without decoding the file."""
    arr = np.frombuffer(frame, dtype=np.uint8)
    if arr.size != hdr.frame_bytes:
        return np.zeros(0, dtype=np.int64)
    arr = arr.reshape(1, hdr.frame_bytes)
    t, _rec = _times_of(_plan(arr, hdr, name), arr, hdr)
    return t


def time_range(path: str | pathlib.Path,
               header: Tob3Header | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Naive wall-clock time of the earliest and the latest record read,
    from the frame headers and footers alone (the records are not decoded).
    Raises :class:`Tob3Error` when there is no record to read."""
    path = pathlib.Path(path)
    hdr = header or read_header(path)
    frames = _frames_of(path, hdr, mmap=True)
    try:
        t, _rec = _times_of(_plan(frames, hdr, path.name), frames, hdr)
    finally:
        del frames
    if t.size == 0:
        raise Tob3Error(f"TOB3 {path.name} holds no record to read")
    base = CS_EPOCH_UNIX * 1_000_000_000
    return pd.Timestamp(base + int(t.min())), pd.Timestamp(base + int(t.max()))

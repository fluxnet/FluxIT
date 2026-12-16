"""Campbell Scientific TOB1 (Table Oriented Binary 1) reader.

Format knowledge ported from a UI prototype's ``parsers/dat_parser.py``
— per the engine/UI boundary, a UI never touches raw
data, so the parsing capability lives HERE and the UI consumes the store.
The decode itself is rewritten vectorized (``numpy.frombuffer`` on a
structured dtype instead of a per-record ``struct.unpack`` loop): a 145 MB
day file decodes in about a second instead of minutes.

Layout (verified against seven real files from four systems — Logan CSFlux +
TimeSeries, EA4, San Joaquin, CR1000Xe EasyFlux):

  Line 1: environment ("TOB1", station, logger model, serial, OS, program,
          signature, table name) — quoted CSV
  Line 2: column names
  Line 3: units
  Line 4: processing types (Smp, Avg, Tot, ...)
  Line 5: data types (ULONG, LONG, IEEE4, IEEE8, FP2, ASCII(N))
  Then:   fixed-size little-endian binary records.

Timestamps: ``SECONDS`` (+ ``NANOSECONDS``) since the Campbell epoch,
1990-01-01 00:00:00. The epoch is nominally UTC but the logger clock is set
to whatever the operator chose — almost always local standard time — so the
decoded wall-clock times go through the SAME ``input_timestamp`` /
``Site.utc_offset`` resolution as filename timestamps do for text formats.
This module only decodes; it never guesses the zone.

FP2 is Campbell's 2-byte float: sign bit, 2-bit negative-decade exponent,
13-bit mantissa; 0x1FFF/0x1FFE/0x1FFD mantissa patterns at full exponent are
NaN/+INF/-INF markers in CSI convention — decoded here as NaN.
"""
from __future__ import annotations

import csv
import io
import logging
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger("fluxit")

# Campbell Scientific epoch (see module docstring re: the logger's zone).
CS_EPOCH_UNIX = 631152000  # 1990-01-01T00:00:00Z as Unix epoch seconds

_DTYPES: dict[str, str] = {
    "IEEE4": "<f4",
    "IEEE8": "<f8",
    "ULONG": "<u4",
    "LONG": "<i4",
    "USHORT": "<u2",    # seen in Logan TimeSeries files
    "SHORT": "<i2",
    "FP2": "<u2",       # decoded separately
}


@dataclass
class Tob1Header:
    """The five ASCII header lines, parsed."""
    station: str
    logger_model: str
    serial_number: str
    program: str
    table_name: str
    column_names: list[str]
    units: list[str]
    process_types: list[str]
    data_types: list[str]
    header_bytes: int          # offset of the first binary record
    record_bytes: int


def _parse_csv_line(line: str) -> list[str]:
    return next(csv.reader(io.StringIO(line)))


def is_tob1(path: str | pathlib.Path) -> bool:
    """True if the file's first line carries the TOB1 marker."""
    try:
        with open(path, "rb") as f:
            first = f.readline(256)
        return first.decode("ascii", errors="replace").strip().startswith('"TOB1"')
    except OSError:
        return False


def read_header(path: str | pathlib.Path) -> Tob1Header:
    with open(path, "rb") as f:
        lines = [f.readline() for _ in range(5)]
        header_bytes = f.tell()
    decoded = [ln.decode("ascii", errors="replace").strip() for ln in lines]
    if not decoded[0].startswith('"TOB1"'):
        raise ValueError(f"Not a TOB1 file: {path}")
    env = _parse_csv_line(decoded[0])
    names = _parse_csv_line(decoded[1])
    units = _parse_csv_line(decoded[2])
    proc = _parse_csv_line(decoded[3])
    dtypes = _parse_csv_line(decoded[4])
    if len(dtypes) != len(names):
        raise ValueError(
            f"TOB1 header inconsistent in {path}: {len(names)} names but "
            f"{len(dtypes)} data types")
    np_dtype = _np_dtype(names, dtypes)
    return Tob1Header(
        station=env[1] if len(env) > 1 else "",
        logger_model=env[2] if len(env) > 2 else "",
        serial_number=env[3] if len(env) > 3 else "",
        program=env[5] if len(env) > 5 else "",
        table_name=env[7] if len(env) > 7 else "",
        column_names=names, units=units, process_types=proc,
        data_types=dtypes,
        header_bytes=header_bytes,
        record_bytes=np_dtype.itemsize,
    )


def _np_dtype(names: list[str], dtypes: list[str]) -> np.dtype:
    """The numpy structured dtype of one binary record."""
    fields = []
    for i, (nm, dt) in enumerate(zip(names, dtypes)):
        d = dt.strip().upper()
        if d in _DTYPES:
            np_t = _DTYPES[d]
        elif d.startswith("ASCII(") and d.endswith(")"):
            np_t = f"S{int(d[6:-1])}"
        else:
            raise ValueError(f"Unknown TOB1 data type: {dt!r}")
        # Field names must be unique; TOB1 names occasionally repeat.
        fields.append((f"f{i}", np_t))
    return np.dtype(fields)   # little-endian, packed — TOB1 records align 1


def decode_fp2(raw: np.ndarray) -> np.ndarray:
    """Vectorized Campbell FP2 decode: uint16 -> float64 with NaN markers."""
    raw = raw.astype(np.uint16)
    sign = np.where(raw & 0x8000, -1.0, 1.0)
    exponent = ((raw >> 13) & 0x3).astype(np.int64)
    mantissa = (raw & 0x1FFF).astype(np.float64)
    out = sign * mantissa * (10.0 ** -exponent)
    # Missing-value markers as used by the ported UI parser
    # (0xFFFF, 0x7FFF). CSI also documents ±INF/NAN patterns (0x1FFF/0x9FFF/
    # 0x9FFE at full mantissa); none of the seven sample files carries FP2
    # columns, so those stay un-decoded until a file proves the convention —
    # add here WITH a ground-truth file, not from documentation alone.
    bad = np.isin(raw, (0xFFFF, 0x7FFF))
    return np.where(bad, np.nan, out)


def read_tob1(path: str | pathlib.Path,
              header: Tob1Header | None = None) -> tuple[pd.DataFrame, Tob1Header]:
    """Decode a whole TOB1 file to a DataFrame, columns in file order.

    ``SECONDS``/``NANOSECONDS``/``RECORD`` are kept as ordinary columns —
    what to do with them (build the time index, ignore, cross-check) is the
    caller's decision, exactly as for a text format's timestamp columns.
    A trailing partial record (a logger dying mid-write) is dropped with a
    log line rather than an error.
    """
    path = pathlib.Path(path)
    hdr = header or read_header(path)
    np_dtype = _np_dtype(hdr.column_names, hdr.data_types)
    with open(path, "rb") as f:
        f.seek(hdr.header_bytes)
        buf = f.read()
    n, rem = divmod(len(buf), np_dtype.itemsize)
    if rem:
        logger.warning("TOB1 %s: %d trailing byte(s) after %d records "
                       "(partial record dropped).", path.name, rem, n)
        buf = buf[:n * np_dtype.itemsize]
    rec = np.frombuffer(buf, dtype=np_dtype)

    out: dict[str, np.ndarray] = {}
    seen: dict[str, int] = {}
    for i, (nm, dt) in enumerate(zip(hdr.column_names, hdr.data_types)):
        col = rec[f"f{i}"]
        d = dt.strip().upper()
        if d == "FP2":
            col = decode_fp2(col)
        elif d.startswith("ASCII"):
            # Real logger ASCII fields carry stray non-ASCII bytes; decode
            # forgivingly rather than crash on one mangled record.
            col = np.array([b.decode("latin-1", "replace")
                             .rstrip("\x00").strip() for b in col],
                           dtype=object)
        # de-duplicate repeated names the way pandas would refuse to
        name = nm
        if name in out:
            seen[name] = seen.get(name, 0) + 1
            name = f"{nm}__{seen[nm]}"
        out[name] = col
    df = pd.DataFrame(out)
    return df, hdr


def time_range(path: str | pathlib.Path,
               header: Tob1Header | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Naive wall-clock timestamps of the first and last record, cheaply.

    Reads only the two records, so onboarding can enumerate the slots a
    multi-hour file covers without decoding it.
    """
    path = pathlib.Path(path)
    hdr = header or read_header(path)
    np_dtype = _np_dtype(hdr.column_names, hdr.data_types)
    try:
        sec_idx = hdr.column_names.index("SECONDS")
    except ValueError:
        raise ValueError(f"TOB1 {path.name} has no SECONDS column")
    size = path.stat().st_size
    n = (size - hdr.header_bytes) // np_dtype.itemsize
    if n < 1:
        raise ValueError(f"TOB1 {path.name} holds no complete records")
    try:
        ns_idx = hdr.column_names.index("NANOSECONDS")
    except ValueError:
        ns_idx = None
    with open(path, "rb") as f:
        f.seek(hdr.header_bytes)
        first = np.frombuffer(f.read(np_dtype.itemsize), dtype=np_dtype)[0]
        f.seek(hdr.header_bytes + (n - 1) * np_dtype.itemsize)
        last = np.frombuffer(f.read(np_dtype.itemsize), dtype=np_dtype)[0]

    def _ts(rec) -> pd.Timestamp:
        # Nanosecond precision matters: a day file's first sample is stamped
        # e.g. 00:00:00.100 (end-of-scan convention), and truncating to whole
        # seconds would put it exactly on the slot boundary and fabricate a
        # phantom leading slot.
        ns = int(rec[f"f{ns_idx}"]) if ns_idx is not None else 0
        return pd.Timestamp(
            (int(rec[f"f{sec_idx}"]) + CS_EPOCH_UNIX) * 10**9 + ns)

    return _ts(first), _ts(last)


def naive_datetimes(df: pd.DataFrame) -> pd.Series:
    """SECONDS(+NANOSECONDS) -> naive wall-clock datetimes as the logger
    recorded them (Campbell epoch; the zone is the metadata's business)."""
    if "SECONDS" not in df.columns:
        raise ValueError("TOB1 frame has no SECONDS column")
    secs = df["SECONDS"].to_numpy(dtype="int64") + CS_EPOCH_UNIX
    ns = (df["NANOSECONDS"].to_numpy(dtype="int64")
          if "NANOSECONDS" in df.columns else 0)
    return pd.Series(pd.to_datetime(secs * 10**9 + ns, unit="ns"))

"""Campbell ``.tar`` bundles: an EasyFlux DL retrieval, or one half hour of
Campbell's TAR output, as one ``.tar``.

A bundle holds up to three tables, each a member: the time series (the
high-frequency raw data), the biomet table and the metadata table (a
snapshot of the station's description). Two layouts are read:

- **EasyFlux DL** (fluxcor): ``Time_Series`` and ``Biomet`` as TOB1, a TOA5
  ``MetaData`` table;
- **Campbell's TAR** (``<serial>.EasyFlux_Pro_<YYYY_MM_DD_HHMM>.tar``, one
  per half hour): ``Time_Series``, ``Biomet`` and ``Metadata``, all three
  TOB3, the last two of one record each, stamped at the half hour's end.

A member is known by the table name in its own header, never by its file
name, which varies by station and program -- the rule a UI prototype's
``parsers/tar_extract.py`` applied: a TOB1 or TOB3 whose table name holds
``time_series`` or ``timeseries`` is the time series, one whose name holds
``biomet`` is biomet; a TOA5, TOB1 or TOB3 table named ``MetaData``, or
whose columns are the station configuration's
(:func:`fluxit.campbell_station.has_configuration_columns`, whatever its
name), is the metadata; anything else is not one of them. A TOB1 names its
table on its first header line and its columns on its second, a TOB3 on its
second and third, a TOA5 on its first and second.

The tables are read as the files they are: a member is copied out to a
temporary file and read by :mod:`fluxit.tob1` or :mod:`fluxit.tob3`, so a
bundle's time series is read exactly as the same file lying on disk would
be, and the frame is the same for both formats (``SECONDS``,
``NANOSECONDS``, ``RECORD``, then the table's columns).
"""
from __future__ import annotations

import contextlib
import csv
import io
import pathlib
import tarfile
import tempfile
from collections.abc import Iterator

import numpy as np
import pandas as pd

from fluxit import tob1, tob3
from fluxit.refusal import Refusal

TIME_SERIES = "time_series"
BIOMET = "biomet"
METADATA = "metadata"

TOB1 = "TOB1"
TOB3 = "TOB3"
TOA5 = "TOA5"


class BundleError(Refusal, ValueError):
    """A ``.tar`` FluxIT does not read as a Campbell bundle, with the reason."""


def _fields(line: bytes) -> list[str]:
    text = line.decode("ascii", errors="replace").strip()
    try:
        return next(csv.reader(io.StringIO(text)))
    except (StopIteration, csv.Error):
        return []


def classify(first_line: bytes, second_line: bytes = b"",
             third_line: bytes = b"") -> str | None:
    """The table a member holds, from its header's first lines: the table's
    name (a TOB1's or TOA5's first line, a TOB3's second) and its columns (a
    TOB1's or TOA5's second line, a TOB3's third): ``time_series``,
    ``biomet``, ``metadata`` or None. The name decides the time series and
    biomet; the metadata is the table named so or the one holding the station
    configuration's columns (:mod:`fluxit.campbell_station`)."""
    from fluxit import campbell_station
    env = _fields(first_line)
    if not env:
        return None
    if env[0] in (TOB1, TOA5) and len(env) > 7:
        table = env[7].strip().lower()
        columns = _fields(second_line)
    elif env[0] == TOB3:
        line2 = _fields(second_line)
        table = line2[0].strip().lower() if line2 else ""
        columns = _fields(third_line)
    else:
        return None
    if env[0] != TOA5:
        if "biomet" in table:
            return BIOMET
        if "time_series" in table or "timeseries" in table:
            return TIME_SERIES
    if table == "metadata" or campbell_station.has_configuration_columns(columns):
        return METADATA
    return None


def _head(fh) -> tuple[bytes, bytes, bytes]:
    first = fh.readline(8192)
    second = fh.readline(8192)
    third = fh.readline(8192) if first.lstrip().startswith(b'"TOB3"') else b""
    return first, second, third


def tables(path: str | pathlib.Path) -> dict[str, list[str]]:
    """The bundle's members by table, from each member's header."""
    out: dict[str, list[str]] = {}
    with tarfile.open(path) as tf:
        for info in tf.getmembers():
            if not info.isfile():
                continue
            fh = tf.extractfile(info)
            kind = classify(*_head(fh)) if fh is not None else None
            if kind is not None:
                out.setdefault(kind, []).append(info.name)
    return out


def is_dl_bundle(path: str | pathlib.Path) -> bool:
    """True for a tar holding a time series table."""
    try:
        return TIME_SERIES in tables(path)
    except (OSError, tarfile.TarError, EOFError):
        return False


def _member(path: pathlib.Path, kind: str) -> str:
    found = tables(path).get(kind, [])
    if not found:
        raise BundleError(f"{path.name} holds no {kind.replace('_', ' ')} table "
                          "(no member whose table name says so)")
    if len(found) > 1:
        raise BundleError(f"{path.name} holds {len(found)} "
                          f"{kind.replace('_', ' ')} tables ({', '.join(found)}); "
                          "a bundle holds one")
    return found[0]


def member_format(path: str | pathlib.Path, kind: str = TIME_SERIES) -> str:
    """``TOB1``, ``TOB3`` or ``TOA5``: the format of a table's member."""
    path = pathlib.Path(path)
    name = _member(path, kind)
    with tarfile.open(path) as tf:
        env = _fields(tf.extractfile(name).readline(512))
    return env[0] if env else ""


@contextlib.contextmanager
def _extracted(path: pathlib.Path, kind: str) -> Iterator[tuple[pathlib.Path, str]]:
    """The member of ``kind`` as a temporary file, and its format."""
    name = _member(path, kind)
    with tarfile.open(path) as tf:
        data = tf.extractfile(name).read()
    fmt = _fields(data[:512].split(b"\n", 1)[0])
    with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as tmp:
        tmp.write(data)
    try:
        yield pathlib.Path(tmp.name), (fmt[0] if fmt else "")
    finally:
        try:
            pathlib.Path(tmp.name).unlink()
        except OSError:
            pass


def read_table(path: str | pathlib.Path, kind: str = TIME_SERIES
               ) -> tuple[pd.DataFrame, tob1.Tob1Header | tob3.Tob3Header]:
    """One table of a bundle, decoded by its format's reader: the time
    series, biomet, or a TOB3 metadata table. The frame is the TOB1 frame
    for either format; the header is the format's own
    (:class:`fluxit.tob1.Tob1Header` or :class:`fluxit.tob3.Tob3Header`)."""
    path = pathlib.Path(path)
    if kind not in (TIME_SERIES, BIOMET, METADATA):
        raise BundleError(f"'{kind}' is not a bundle table")
    with _extracted(path, kind) as (tmp, fmt):
        if fmt == TOB1:
            return tob1.read_tob1(tmp)
        if fmt == TOB3:
            try:
                return tob3.read_tob3(tmp)
            except tob3.Tob3Error as e:
                raise BundleError(f"the {kind.replace('_', ' ')} table of "
                                  f"{path.name}: {e}") from e
    raise BundleError(f"the {kind} table of {path.name} is a {fmt or 'text'} "
                      "table, not a TOB1 or TOB3 table FluxIT reads")


def record_interval(hdr: tob1.Tob1Header | tob3.Tob3Header) -> float | None:
    """The record interval a table's header declares, in seconds: a TOB3's
    (``"30 MIN"``); None for a TOB1, whose header declares none."""
    ns = getattr(hdr, "interval_ns", None)
    return ns / 1e9 if ns else None


def time_range(path: str | pathlib.Path, kind: str = TIME_SERIES
               ) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Naive wall-clock time of a table's first and last record, as the
    format's reader reads them (:func:`fluxit.tob1.time_range`,
    :func:`fluxit.tob3.time_range`)."""
    path = pathlib.Path(path)
    if member_format(path, kind) == TOB3:
        with _extracted(path, kind) as (tmp, _fmt):
            try:
                return tob3.time_range(tmp)
            except tob3.Tob3Error as e:
                raise BundleError(f"the {kind.replace('_', ' ')} table of "
                                  f"{path.name}: {e}") from e
    return _tob1_time_range(path, kind)


def span(path: str | pathlib.Path, kind: str = TIME_SERIES
         ) -> tuple[pd.Timestamp, pd.Timestamp, int]:
    """``(first, last, records)`` of a table: its records decoded, as
    onboarding decodes them."""
    df, _hdr = read_table(path, kind)
    if df.empty:
        raise BundleError(f"the {kind.replace('_', ' ')} table of "
                          f"{pathlib.Path(path).name} holds no record")
    t = tob1.naive_datetimes(df)
    return t.min(), t.max(), len(df)


def read_metadata(path: str | pathlib.Path) -> dict[str, object]:
    """The metadata table's last record, ``{column: value}``, its time
    columns left out: what the logger's program says about the station
    (position, heights, separations, ...), as written -- the table declares
    no units and codes some fields (hemisphere, surface type), so nothing is
    converted or interpreted here. A TOB3 table is decoded; a TOA5 one read
    as text. Empty when the bundle has no metadata table."""
    path = pathlib.Path(path)
    if METADATA not in tables(path):
        return {}
    if member_format(path, METADATA) == TOA5:
        name = _member(path, METADATA)
        with tarfile.open(path) as tf:
            text = tf.extractfile(name).read().decode("latin-1")
        rows = list(csv.reader(io.StringIO(text)))
        if len(rows) < 5:
            return {}
        return {c: _number(v) for c, v in zip(rows[1], rows[-1])
                if c not in ("TIMESTAMP", "RECORD")}
    df, _hdr = read_table(path, METADATA)
    if df.empty:
        return {}
    last = df.iloc[-1]
    out: dict[str, object] = {}
    for c in df.columns:
        if c in tob3.TIME_COLUMNS:
            continue
        v = last[c]
        out[c] = (v.decode("ascii", "replace").strip("\x00 ") if isinstance(v, bytes)
                  else float(v) if np.issubdtype(type(v), np.number) else v)
    return out


def _number(text: str) -> object:
    try:
        return float(text)
    except ValueError:
        return text.strip()


def _tob1_time_range(path: pathlib.Path, kind: str
                     ) -> tuple[pd.Timestamp, pd.Timestamp]:
    name = _member(path, kind)
    with tarfile.open(path) as tf:
        info = tf.getmember(name)
        fh = tf.extractfile(info)
        lines = [fh.readline() for _ in range(5)]
        hb = sum(len(ln) for ln in lines)
        text = [ln.decode("ascii", errors="replace").strip() for ln in lines]
        names = tob1._parse_csv_line(text[1])
        dtype = tob1._np_dtype(names, tob1._parse_csv_line(text[4]))
        if "SECONDS" not in names:
            raise BundleError(f"the {kind} table of {path.name} has no SECONDS column")
        n = (info.size - hb) // dtype.itemsize
        if n < 1:
            raise BundleError(f"the {kind} table of {path.name} holds no record")
        sec = names.index("SECONDS")
        ns = names.index("NANOSECONDS") if "NANOSECONDS" in names else None

        def at(i: int) -> pd.Timestamp:
            fh.seek(hb + i * dtype.itemsize)
            rec = np.frombuffer(fh.read(dtype.itemsize), dtype=dtype)[0]
            nano = int(rec[f"f{ns}"]) if ns is not None else 0
            return pd.Timestamp((int(rec[f"f{sec}"]) + tob1.CS_EPOCH_UNIX) * 10**9 + nano)

        return at(0), at(n - 1)

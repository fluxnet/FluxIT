"""Biomet tables that say what they hold: Campbell summary tables, and a
plain CSV whose layout the project declares.

``fluxit.onboard_biomet`` reads four biomet formats. Two have their layout
fixed by a convention (ICOS L2 Meteo, the biomet embedded in a ``.ghg``);
the two read here have it declared:

``campbell``
    A Campbell Scientific data table: a TOA5 (text) or TOB1 (binary)
    summary table, or the Biomet table of an EasyFlux DL bundle (``.tar``,
    a TOB1 member). The table's own header names every column and gives its
    unit; the logger stamps each record when it stores it, at the END of
    the interval the record covers.
``csv``
    A plain delimited file. The ``[biomet]`` section declares which
    column(s) hold the time stamps, and whether they mark each record's
    start or end, the stamps' format, and the variables: each one's name in
    the store, the column it is read from and, optionally, its unit.

Both come out of here in one shape, :class:`DeclaredTable`: the values under
their store names, each record's naive local start and end, and the unit
each column declares. Placing the records on UTC and converting the units is
``onboard_biomet``'s, with the metadata in force at each record's time, as
for an ICOS L2 table. Nothing here changes a value: a declared missing value
becomes NaN, every other number is passed on as read.
"""
from __future__ import annotations

import csv
import json
import logging
import pathlib
import re
import tarfile
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from fluxit.onboard_biomet import ghg_biomet_store_name

logger = logging.getLogger("fluxit")

#: A table whose records are closer than this is a time series, which the EC
#: stream reads; at this or more it is a summary table (identify's line,
#: ``fluxit.identify._HF_MAX_INTERVAL_S``; a test pins the two equal).
SUMMARY_MIN_INTERVAL_S = 1.0

#: The suite's missing-value sentinel, missing in every biomet format.
DEFAULT_NA_VALUES = ("-9999",)

_TIME_COLUMNS = ("SECONDS", "NANOSECONDS", "RECORD")        # a TOB1's
_TOA5_TIME_COLUMNS = ("TIMESTAMP", "RECORD")


@dataclass
class DeclaredTable:
    """One biomet file's records, as the file declares them.

    ``values`` holds one float column per variable, under its store name;
    ``start`` and ``end`` are each record's edges as naive local epoch
    seconds (the logger's clock); ``units`` the unit each column declares,
    in a form the unit registry reads; ``unreadable_units`` the units a
    column declares that it does not read, kept so a conversion that needs
    one stops with the reason rather than falling back to a convention.
    """
    values: pd.DataFrame
    start: np.ndarray
    end: np.ndarray
    units: dict[str, str]
    unreadable_units: dict[str, str]
    what: str


# ──────────────────────────────────────────────────────────────────────
# Units
# ──────────────────────────────────────────────────────────────────────

# Spellings a logger writes for a unit the registry spells otherwise. Matched
# whole, case-insensitively. "C" is Celsius here: a logger header does not
# give a meteorological variable in coulombs.
_CELSIUS = {"deg c", "degc", "deg_c", "degrees c", "°c", "oc", "c", "celsius"}
_WHOLE_UNITS = {
    "1": "dimensionless", "dimensionless": "dimensionless",
    "%": "percent", "percent": "percent",
    "decimal degrees": "deg", "degrees": "deg", "degree": "deg", "deg": "deg",
    "k": "K", "kelvin": "K",
}
_UNIT_TOKEN = re.compile(r"^([A-Za-z]+)(-?\d+)?$")


def _registry():
    from fluxit.units import _build_unit_registry
    return _build_unit_registry({}, "")


def _reads(unit: str) -> bool:
    try:
        _registry().Quantity(1.0, unit)
    except Exception:  # noqa: BLE001 -- pint raises several unrelated types
        return False
    return True


def campbell_unit(text: str | None) -> str | None:
    """A unit as a logger header writes it, in the registry's spelling.

    Campbell writes units as space-separated factors with their exponents
    appended (``W m-2``, ``m s-1``, ``umol m-2 s-1``), and a few whole
    spellings (``deg C``, ``%``, ``decimal degrees``). A unit already in the
    registry's notation (``W/m^2``) is kept. None when the text is empty or
    names no unit the registry reads: never a guess.
    """
    s = (text or "").strip()
    if not s:
        return None
    low = s.lower()
    if low in _CELSIUS:
        return "degC"
    if low in _WHOLE_UNITS:
        return _WHOLE_UNITS[low]
    if any(ch in s for ch in "/^*"):
        candidate = s
    else:
        factors = []
        for token in s.split():
            m = _UNIT_TOKEN.match(token)
            if not m:
                return None
            unit, exponent = m.groups()
            factors.append(unit if exponent in (None, "1") else f"{unit}**{exponent}")
        candidate = " * ".join(factors)
    return candidate if _reads(candidate) else None


# ──────────────────────────────────────────────────────────────────────
# Names, edges, values
# ──────────────────────────────────────────────────────────────────────

def campbell_store_names(names: list[str]) -> dict[str, str]:
    """``{column: store name}`` for a Campbell header.

    A name keeps its own spelling, except that the position-1 sensor of an
    ``_H_V_R`` triplet is the bare primary, by the rule the GHG reader
    applies (``TA_1_1_1`` -> ``TA``; :func:`ghg_biomet_store_name`). Where
    the table also has that bare column (EasyFlux writes ``G`` beside
    ``G_1_1_1``), the logger's own bare column keeps the name and the other
    keeps its triplet.
    """
    bare = {n for n in names if ghg_biomet_store_name(n) == n}
    out: dict[str, str] = {}
    taken: set[str] = set()
    for n in names:
        s = ghg_biomet_store_name(n)
        if s != n and (s in bare or s in taken):
            s = n
        taken.add(s)
        out[n] = s
    return out


def _numeric(series: pd.Series, na_values: tuple[str, ...]) -> np.ndarray:
    """A column as float64: what does not read as a number is NaN, and so is
    every declared missing value."""
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(str).str.strip()
        text_na = {v for v in na_values if not _is_number(v)}
        if text_na:
            series = series.where(~series.isin(text_na))
    out = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", copy=True)
    for v in na_values:
        if _is_number(v):
            out[out == float(v)] = np.nan
    return out


def _is_text_column(series: pd.Series) -> bool:
    """A text table's column that holds words, not numbers: some cell is
    filled and none reads as a number (``NAN``, a logger's missing value,
    is a number's)."""
    s = series.astype(str).str.strip()
    filled = s[s != ""]
    if filled.empty:
        return False
    numeric = pd.to_numeric(filled, errors="coerce").notna()
    nan_word = filled.str.upper().isin({"NAN", "+INF", "-INF", "INF"})
    return not (numeric | nan_word).any()


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _naive_seconds(stamps: pd.Series) -> np.ndarray:
    return stamps.to_numpy(dtype="datetime64[ns]").astype("datetime64[s]").astype("int64")


def _interval(seconds: np.ndarray, name: str) -> int:
    """The record length: the median spacing of the stamps, in seconds."""
    steps = np.diff(seconds)
    step = int(np.median(steps))
    if step <= 0:
        raise ValueError(f"Biomet file {name}: its time stamps do not increase "
                         f"(median step {step} s).")
    return step


def _edges(seconds: np.ndarray, marks: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Each record's start and end from one stamp per record that marks its
    ``start`` or its ``end``, the record length being the stamps' median
    spacing."""
    step = _interval(seconds, name)
    if marks == "end":
        return seconds - step, seconds
    return seconds, seconds + step


# ──────────────────────────────────────────────────────────────────────
# Campbell tables
# ──────────────────────────────────────────────────────────────────────

def _campbell_kind(path: pathlib.Path) -> str | None:
    """``"bundle"`` for a ``.tar``, else ``"TOB1"``, ``"TOA5"`` or ``"TOB3"``
    by content; None for anything else."""
    if path.suffix.lower() == ".tar":
        return "bundle" if tarfile.is_tarfile(path) else None
    with open(path, "rb") as fh:
        head = fh.read(8)
    for kind in ("TOB1", "TOA5", "TOB3"):
        if head.startswith(f'"{kind}"'.encode("ascii")):
            return kind
    return None


def _tob1_head_interval(path: pathlib.Path, hdr) -> float | None:
    """The spacing of a TOB1 table's first two records, in seconds, from
    those two records alone; None with fewer than two."""
    from fluxit import tob1
    dtype = tob1._np_dtype(hdr.column_names, hdr.data_types)
    if "SECONDS" not in hdr.column_names:
        return None
    with open(path, "rb") as fh:
        fh.seek(hdr.header_bytes)
        buf = fh.read(2 * dtype.itemsize)
    if len(buf) < 2 * dtype.itemsize:
        return None
    rec = np.frombuffer(buf, dtype=dtype)
    sec = hdr.column_names.index("SECONDS")
    ns = hdr.column_names.index("NANOSECONDS") if "NANOSECONDS" in hdr.column_names else None
    t = [int(r[f"f{sec}"]) + (int(r[f"f{ns}"]) * 1e-9 if ns is not None else 0.0)
         for r in rec]
    return t[1] - t[0]


def _from_tob1_frame(df: pd.DataFrame, hdr, name: str, what: str,
                     na_values: tuple[str, ...]) -> DeclaredTable | None:
    """A decoded Campbell binary table as biomet: a TOB1 (its header's units
    and types cover every column of the frame) or a TOB3 (they cover the
    table's columns only, after the frame's three time columns, and its
    header declares the record interval)."""
    from fluxit import tob1
    if "SECONDS" not in df.columns:
        logger.warning("Biomet file %s: a TOB1 table without a SECONDS column "
                       "cannot be placed in time; not read.", name)
        return None
    units, dtypes = list(hdr.units), list(hdr.data_types)
    declared_ns = getattr(hdr, "interval_ns", None)       # TOB3 only
    if declared_ns is not None:
        pad = len(df.columns) - len(units)
        units, dtypes = [""] * pad + units, ["ULONG"] * pad + dtypes
    step = declared_ns / 1e9 if declared_ns else None
    if len(df) < (1 if step else 2):
        logger.warning("Biomet file %s: %s holds %d record(s); the time a record "
                       "covers cannot be told from one, so it is not read.",
                       name, what, len(df))
        return None
    seconds = _naive_seconds(tob1.naive_datetimes(df))
    if (step if step else seconds[1] - seconds[0]) < SUMMARY_MIN_INTERVAL_S:
        logger.info("Biomet file %s: %s is a time series, read by the EC "
                    "stream, not a summary table; not read as biomet.", name, what)
        return None
    keep = [(col, unit) for col, unit, dtype in zip(df.columns, units, dtypes)
            if col not in _TIME_COLUMNS and not dtype.strip().upper().startswith("ASCII")]
    return _declared(df, [c for c, _u in keep], dict(keep), seconds, name, what,
                     na_values, step=step)


def declared_units(pairs) -> tuple[dict[str, str], dict[str, str]]:
    """The units a table declares, ``(units, unreadable)``.

    ``pairs`` are ``(store name, unit as written)``; an empty unit declares
    nothing. ``units`` holds those the registry reads, in its spelling
    (:func:`campbell_unit`); ``unreadable`` the rest, as written.
    """
    units: dict[str, str] = {}
    unreadable: dict[str, str] = {}
    for name, text in pairs:
        raw = (text or "").strip()
        if not raw:
            continue
        u = campbell_unit(raw)
        if u is None:
            unreadable[name] = raw
        else:
            units[name] = u
    return units, unreadable


def _unique_names(names: list[str]) -> list[str]:
    """A TOA5 header's names with a repeated one numbered (``X``, ``X__1``)."""
    unique: list[str] = []
    seen: dict[str, int] = {}
    for n in names:
        if n in unique:
            seen[n] = seen.get(n, 0) + 1
            n = f"{n}__{seen[n]}"
        unique.append(n)
    return unique


def campbell_header_columns(names: list[str], units: list[str] | None = None
                            ) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """What a Campbell header makes of its columns, before any record:
    ``({column: store name}, units, unreadable units)`` for its variables.

    The stamp and record-number columns of a TOA5 (``TIMESTAMP``,
    ``RECORD``) or a TOB1 (``SECONDS``, ``NANOSECONDS``, ``RECORD``) are not
    variables; a repeated name is numbered as the TOA5 reader numbers it.
    A column of words (a TOB1's ASCII field, a TOA5 column of text) is left
    out by the readers from its type or content, which a header of names
    does not show.
    """
    unique = _unique_names(list(names))
    units = list(units or [])
    header_units = {c: (units[i] if i < len(units) else "") for i, c in enumerate(unique)}
    columns = [c for c in unique if c not in _TIME_COLUMNS + _TOA5_TIME_COLUMNS]
    store = campbell_store_names(columns)
    units_read, unreadable = declared_units((store[c], header_units.get(c))
                                            for c in columns)
    return store, units_read, unreadable


def _declared(df: pd.DataFrame, columns: list[str], header_units: dict[str, str],
              seconds: np.ndarray, name: str, what: str,
              na_values: tuple[str, ...], step: float | None = None) -> DeclaredTable:
    """A Campbell table's columns under their store names, the records
    ending at their stamps; each record as long as ``step``, the interval
    its header declares (a TOB3's), or else the stamps' median spacing."""
    names = campbell_store_names(columns)
    values = pd.DataFrame({names[c]: _numeric(df[c], na_values) for c in columns},
                          index=pd.RangeIndex(len(df)))
    units, unreadable = declared_units((names[c], header_units.get(c)) for c in columns)
    if step:
        start, end = seconds - round(step), seconds
    else:
        start, end = _edges(seconds, "end", name)
    return DeclaredTable(values, start, end, units, unreadable, what)


def _read_tob1_table(path: pathlib.Path, na_values) -> DeclaredTable | None:
    from fluxit import tob1
    hdr = tob1.read_header(path)
    what = f"the TOB1 table '{hdr.table_name}'"
    step = _tob1_head_interval(path, hdr)
    if step is not None and step < SUMMARY_MIN_INTERVAL_S:
        logger.info("Biomet file %s: %s is a time series, read by the EC "
                    "stream, not a summary table; not read as biomet.", path.name, what)
        return None
    df, hdr = tob1.read_tob1(path, hdr)
    return _from_tob1_frame(df, hdr, path.name, what, na_values)


def _read_bundle_biomet(path: pathlib.Path, na_values) -> DeclaredTable | None:
    """A Campbell bundle's Biomet table, read by ``fluxit.dl_bundle`` as the
    TOB1 or TOB3 it is (Campbell's TAR holds one record per archive, which
    its TOB3 header's interval places)."""
    from fluxit import dl_bundle
    try:
        found = dl_bundle.tables(path)
    except (OSError, tarfile.TarError, EOFError) as e:
        logger.warning("Biomet file %s: not a tar FluxIT reads (%s); not read.",
                       path.name, e)
        return None
    if dl_bundle.BIOMET not in found:
        logger.info("Biomet file %s: the bundle holds no Biomet table; skipped.",
                    path.name)
        return None
    df, hdr = dl_bundle.read_table(path, dl_bundle.BIOMET)
    return _from_tob1_frame(df, hdr, path.name,
                            f"the bundle's Biomet table '{hdr.table_name}'", na_values)


def _read_tob3_table(path: pathlib.Path, na_values) -> DeclaredTable | None:
    """A TOB3 summary table, decoded by ``fluxit.tob3``; its header declares
    the record interval, so a table of one record is placed too."""
    from fluxit import tob3
    try:
        hdr = tob3.read_header(path)
    except tob3.Tob3Error as e:
        logger.warning("Biomet file %s: a TOB3 table FluxIT does not read (%s); "
                       "not read.", path.name, e)
        return None
    what = f"the TOB3 table '{hdr.table_name}'"
    if hdr.interval_ns / 1e9 < SUMMARY_MIN_INTERVAL_S:
        logger.info("Biomet file %s: %s is a time series, read by the EC "
                    "stream, not a summary table; not read as biomet.", path.name, what)
        return None
    df, hdr = tob3.read_tob3(path, hdr)
    return _from_tob1_frame(df, hdr, path.name, what, na_values)


def _read_toa5_table(path: pathlib.Path, na_values) -> DeclaredTable | None:
    with open(path, encoding="latin-1", newline="") as fh:
        reader = csv.reader(fh)
        header = [next(reader, []) for _ in range(4)]
    env, names, units = header[0], header[1], header[2]
    table = env[7] if len(env) > 7 else ""
    what = f"the TOA5 table '{table}'"
    if names[:1] != ["TIMESTAMP"]:
        logger.warning("Biomet file %s: a TOA5 table whose first column is not "
                       "TIMESTAMP; not read.", path.name)
        return None
    unique = _unique_names(names)
    df = pd.read_csv(path, skiprows=4, header=None, names=unique, dtype=str,
                     keep_default_na=False, encoding="latin-1")
    stamps = pd.to_datetime(df["TIMESTAMP"].str.strip(), format="ISO8601",
                            errors="coerce")
    bad = int(stamps.isna().sum())
    if bad:
        logger.warning("Biomet file %s: %d row(s) whose TIMESTAMP does not read "
                       "are left out.", path.name, bad)
        df, stamps = df[stamps.notna()].reset_index(drop=True), \
            stamps[stamps.notna()].reset_index(drop=True)
    if len(df) < 2:
        logger.warning("Biomet file %s: %s holds %d record(s); the time a record "
                       "covers cannot be told from one, so it is not read.",
                       path.name, what, len(df))
        return None
    seconds = _naive_seconds(stamps)
    first_step = (stamps.iloc[1] - stamps.iloc[0]).total_seconds()
    if first_step < SUMMARY_MIN_INTERVAL_S:
        logger.info("Biomet file %s: %s is a time series, read by the EC "
                    "stream, not a summary table; not read as biomet.", path.name, what)
        return None
    # A column of words (a TOB1 declares it ASCII; a TOA5 only shows it) is
    # not a variable.
    keep = [c for c in unique if c not in _TOA5_TIME_COLUMNS
            and not _is_text_column(df[c])]
    header_units = {c: u for c, u in zip(unique, units)}
    return _declared(df, keep, header_units, seconds, path.name, what, na_values)


def read_campbell_table(path: str | pathlib.Path,
                        na_values: tuple[str, ...] = DEFAULT_NA_VALUES
                        ) -> DeclaredTable | None:
    """One Campbell table as biomet: a TOA5, TOB1 or TOB3 summary table, or
    a bundle's Biomet table (an EasyFlux DL ``.tar`` or Campbell's TAR),
    told apart by content.

    None, with the reason logged, for a file that holds no biomet table: a
    time series (the EC stream's), a bundle without a Biomet table, a TOA5
    or TOB1 table of one record (a TOB3 declares its interval, so one record
    is placed), or a file that is not a Campbell table.
    """
    path = pathlib.Path(path)
    kind = _campbell_kind(path)
    if kind == "bundle":
        return _read_bundle_biomet(path, na_values)
    if kind == "TOB1":
        return _read_tob1_table(path, na_values)
    if kind == "TOA5":
        return _read_toa5_table(path, na_values)
    if kind == "TOB3":
        return _read_tob3_table(path, na_values)
    logger.warning("Biomet file %s is not a Campbell table (TOA5, TOB1 or an "
                   "EasyFlux DL bundle); not read.", path.name)
    return None


# ──────────────────────────────────────────────────────────────────────
# Plain CSV with a declared layout
# ──────────────────────────────────────────────────────────────────────

_SEPARATORS = {"comma": ",", "tab": "\t", "semicolon": ";", "space": r"\s+"}
_COLUMN_ENTRY = re.compile(
    r"^\s*(?:(?P<name>[^=\[\]\s][^=\[\]]*?)\s*=\s*)?"
    r"(?P<column>[^=\[\]\s][^=\[\]]*?)\s*(?:\[(?P<unit>[^\[\]]*)\])?\s*$")


@dataclass(frozen=True)
class CsvLayout:
    """A plain CSV's declared layout (``[biomet]`` with ``format = csv``)."""
    start_columns: tuple[str, ...]
    end_columns: tuple[str, ...]
    timestamp_format: str
    columns: tuple[tuple[str, str, str], ...]      # (name, column, unit or "")
    separator: str = ","
    skip_rows: int = 0
    na_values: tuple[str, ...] = DEFAULT_NA_VALUES

    def signature(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def _list(value) -> tuple[str, ...]:
    return tuple(p.strip() for p in str(value or "").split(",") if p.strip())


def parse_columns(text: str | None) -> tuple[tuple[str, str, str], ...]:
    """``biomet.columns`` as ``(name, column, unit)`` triplets.

    Comma-separated entries ``<name> = <column> [<unit>]``: the variable's
    name in the store, the CSV column it is read from, and its unit in
    brackets. ``= <column>`` may be left out when the column already has the
    name; ``[<unit>]`` may be left out when the metadata or the ICOS naming
    convention gives it.
    """
    out: list[tuple[str, str, str]] = []
    for entry in (e for e in str(text or "").split(",") if e.strip()):
        m = _COLUMN_ENTRY.match(entry)
        if not m:
            raise ValueError(f"biomet.columns: '{entry.strip()}' is not "
                             "'<name> = <column> [<unit>]'.")
        column = m["column"].strip()
        out.append(((m["name"] or column).strip(), column, (m["unit"] or "").strip()))
    names = [n for n, _c, _u in out]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"biomet.columns names {', '.join(twice)} more than once.")
    return tuple(out)


def csv_layout(cfg: dict) -> CsvLayout:
    """The declared layout of a plain biomet CSV, read from ``[biomet]``.

    Required: ``timestamp_start_column`` and/or ``timestamp_end_column``
    (each one column, or several joined with a space, e.g. ``DATE, TIME``),
    ``timestamp_format`` (strftime), and ``columns``. Optional:
    ``separator`` (``comma`` default, ``tab``, ``semicolon``, ``space`` or
    the character), ``skip_rows`` (lines after the header that are not
    data, such as a units row) and ``na_values`` (default ``-9999``).
    Raises ValueError naming every key missing.
    """
    start = _list(cfg.get("biomet.timestamp_start_column"))
    end = _list(cfg.get("biomet.timestamp_end_column"))
    fmt = str(cfg.get("biomet.timestamp_format") or "").strip()
    columns = parse_columns(cfg.get("biomet.columns"))
    missing = []
    if not start and not end:
        missing.append("timestamp_start_column or timestamp_end_column (the "
                       "column(s) whose stamps mark each record's start or end)")
    if not fmt:
        missing.append("timestamp_format (the stamps' strftime format)")
    if not columns:
        missing.append("columns (the variables, as '<name> = <column> [<unit>]')")
    if missing:
        raise ValueError("[biomet] format = csv reads a plain CSV by its declared "
                         "layout; declare " + "; ".join(missing) + ".")
    sep_raw = str(cfg.get("biomet.separator") or "comma").strip()
    sep = _SEPARATORS.get(sep_raw.lower(), sep_raw)
    skip = int(str(cfg.get("biomet.skip_rows") or "0").strip())
    na = _list(cfg.get("biomet.na_values")) or DEFAULT_NA_VALUES
    return CsvLayout(start, end, fmt, columns, sep, skip, na)


def _read_text_table(path: pathlib.Path, layout: CsvLayout) -> pd.DataFrame:
    kwargs = {"sep": layout.separator, "header": 0, "dtype": str,
              "keep_default_na": False,
              "skiprows": range(1, 1 + layout.skip_rows) if layout.skip_rows else None}
    if layout.separator == r"\s+":
        kwargs["engine"] = "python"
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", **kwargs)


def _stamps(df: pd.DataFrame, columns: tuple[str, ...], fmt: str) -> pd.Series:
    text = df[columns[0]].astype(str).str.strip()
    for c in columns[1:]:
        text = text + " " + df[c].astype(str).str.strip()
    return pd.to_datetime(text, format=fmt, errors="coerce")


def read_csv_table(path: str | pathlib.Path, layout: CsvLayout) -> DeclaredTable | None:
    """A plain CSV read by its declared layout.

    Rows whose stamp does not read with ``timestamp_format`` are left out,
    with one warning. With both stamp columns declared each record runs from
    its start to its end; with one, the record length is the stamps' median
    spacing. None, with a warning, for a file of fewer than two records and
    only one stamp column.
    """
    path = pathlib.Path(path)
    df = _read_text_table(path, layout)
    stamp_cols = layout.start_columns + layout.end_columns
    wanted = list(dict.fromkeys(stamp_cols + tuple(c for _n, c, _u in layout.columns)))
    absent = [c for c in wanted if c not in df.columns]
    if absent:
        raise ValueError(f"Biomet file {path.name} has no column "
                         f"{', '.join(repr(c) for c in absent)} that [biomet] "
                         f"declares; its columns are {', '.join(map(str, df.columns))}.")
    start_ts = _stamps(df, layout.start_columns, layout.timestamp_format) \
        if layout.start_columns else None
    end_ts = _stamps(df, layout.end_columns, layout.timestamp_format) \
        if layout.end_columns else None
    ok = np.ones(len(df), dtype=bool)
    for ts in (start_ts, end_ts):
        if ts is not None:
            ok &= ts.notna().to_numpy()
    if not ok.any():
        first = df[stamp_cols[0]].iloc[0] if len(df) else ""
        raise ValueError(f"Biomet file {path.name}: no time stamp reads with "
                         f"timestamp_format '{layout.timestamp_format}' (the first "
                         f"is '{first}').")
    if not ok.all():
        logger.warning("Biomet file %s: %d row(s) whose time stamp does not read "
                       "with '%s' are left out.", path.name, int((~ok).sum()),
                       layout.timestamp_format)
    df = df[ok].reset_index(drop=True)
    start_s = _naive_seconds(start_ts[ok].reset_index(drop=True)) if start_ts is not None else None
    end_s = _naive_seconds(end_ts[ok].reset_index(drop=True)) if end_ts is not None else None
    if start_s is not None and end_s is not None:
        if (end_s <= start_s).any():
            raise ValueError(f"Biomet file {path.name}: a record does not end "
                             "after it starts.")
    elif len(df) < 2:
        logger.warning("Biomet file %s holds %d record(s); with one stamp column "
                       "the time a record covers cannot be told from one, so it "
                       "is not read.", path.name, len(df))
        return None
    elif start_s is not None:
        start_s, end_s = _edges(start_s, "start", path.name)
    else:
        start_s, end_s = _edges(end_s, "end", path.name)
    values = pd.DataFrame({n: _numeric(df[c], layout.na_values)
                           for n, c, _u in layout.columns},
                          index=pd.RangeIndex(len(df)))
    # The registry's spelling of each unit, or a logger's.
    units, unreadable = declared_units((n, u) for n, _c, u in layout.columns)
    return DeclaredTable(values, start_s, end_s, units, unreadable,
                         "the declared CSV layout")

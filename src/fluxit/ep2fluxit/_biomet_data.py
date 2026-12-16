"""EddyPro biomet **data** CSV → fluxit ICOS L2 Meteo CSV converter.

Companion to :mod:`fluxit.ep2fluxit._biomet` (which converts the EP biomet
*metadata* file). This one converts a biomet *data* table EddyPro either
reads or writes, in its two layouts:

* the **EP-input** file EddyPro ingests at runtime (the two-row-header
  format of ICOS official runs)::

      TIMESTAMP_1,Ta,Pa,RH,Rn,LWin,LWout,SWin,SWout,SWdif,PPFD,PPFDd,
      PPFDr,PPFDbc,P,SNOWd,Ts,SHF,SWC
      yyyymmddHHMM,degC,kPa,%,W/m^2,...

* the **EP-output** biomet file EddyPro writes beside its full output,
  ``eddypro_<site>_biomet_<run>_adv.csv`` (since 2026-10-19)::

      date,time,DOY,Ta,Pa,RH,Rn,...,P,SNOWd,Ts,SHF,SWC
      [yyyy-mm-dd],[HH:MM],[ddd.ddd],[K],[Pa],[%],[W/m^2],...,[m],[m],[K],[W/m^2],[m^3/m^3]

into the fluxit-canonical ICOS L2 Meteo schema (``TIMESTAMP_START`` /
``TIMESTAMP_END``, single-row header, ALL-CAPS underscore names, ``-9999``
missing sentinel), in the units fluxit's reader assumes for an ICOS L2 file
(:data:`fluxit.biomet.ICOS_L2_SOURCE_UNITS`: degC, kPa, %, mm, cm, W/m^2,
umol/m^2/s). The output is what the fluxit runtime biomet reader
(:mod:`fluxit.biomet`) consumes.

**Units are read from the file's units row and converted with Pint**, column
by column, to the ICOS unit of the column's name: K → degC, Pa → kPa, m →
mm for precipitation, m → cm for snow depth. A column whose units row is
empty is copied as it is (the reader then assumes the ICOS unit), except
precipitation, which EP-input files carry in cm (:data:`ASSUMED_SOURCE_UNITS`).
A unit Pint cannot read, or cannot convert to the target, leaves the column
as it is and is reported in the result's ``notes``. One physical rule: a
column declared as a fraction (``m^3/m^3``) whose values exceed 1 is already
in percent and is not scaled -- EddyPro writes soil water content under
``[m^3/m^3]`` while carrying the input's percent (BE-Dor, FR-Fon, 2026-10-19).

Timestamps mark the END of the record's period in both layouts (EddyPro's
convention); ``TIMESTAMP_START`` is ``slot_minutes`` earlier.

This is an implementation module of the ``ep2fluxit`` package: its :func:`convert`
is driven by the ``--biomet-data`` flag of ``python -m fluxit.ep2fluxit`` (see
:mod:`fluxit.ep2fluxit.cli`), which pairs it with the biomet *metadata* converter
and points the generated FluxIT project's ``[biomet] data_path`` at the result.

Design points relevant to multi-site bundle prep on a compute cluster:

* **Schema-tolerant.** Maps only columns present in the source; absent
  columns are silently omitted. Unknown columns produce a warning and are
  dropped. Case-insensitive column matching, so ``ta`` / ``Ta`` / ``TA``
  all resolve.
* **Best-effort separator.** Comma is the default; tab is auto-detected
  on the first header line.
* **Errors raised, never silently corrupted.** Callers (e.g. the cluster
  wrapper) can catch and skip biomet for the affected site.
"""
from __future__ import annotations

import logging
import pathlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pint

from fluxit.biomet import ICOS_L2_SOURCE_UNITS, _strip_replicate_index

logger = logging.getLogger(__name__)


# EP column name → ICOS L2 Meteo column name. Keys are matched
# case-insensitively; values are emitted verbatim.
COLUMN_MAP: dict[str, str] = {
    "Ta": "TA",
    "Pa": "PA",
    "RH": "RH",
    "Rn": "NETRAD",
    "LWin": "LW_IN",
    "LWout": "LW_OUT",
    "SWin": "SW_IN",
    "SWout": "SW_OUT",
    "SWdif": "SW_DIF",
    "PPFD": "PPFD_IN",
    "PPFDd": "PPFD_DIF",
    "PPFDr": "PPFD_OUT",
    "PPFDbc": "PPFD_BC_IN",
    "P": "P",
    "SNOWd": "D_SNOW",
    "Ts": "TS_1",      # single soil-temp sensor → replicate index 1
    "SHF": "G_1",      # single soil-heat-flux → G with replicate index 1
    "SWC": "SWC_1",    # single SWC sensor → replicate index 1
    "VPD": "VPD",      # vapour pressure deficit; the reader's unit is hPa
}

#: The EP-output layout's time columns: the first two make the timestamp,
#: the day-of-year is redundant with it.
_TIME_COLUMNS = ("date", "time", "doy")

#: What a column is in when its units row says nothing. EP-input files carry
#: precipitation in cm (ICOS L2 publishes mm); everything else EP-input
#: already matches ICOS and is copied as it is.
ASSUMED_SOURCE_UNITS: dict[str, str] = {
    "P": "cm",
}


@dataclass
class ConvertResult:
    output_path: pathlib.Path
    n_rows: int
    n_cols: int
    columns_mapped: list[str]
    columns_dropped: list[str]
    #: ICOS column → (declared unit, unit written); only the converted ones.
    unit_conversions: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: Findings a caveat should carry: a unit not read, a fraction already
    #: in percent, a column copied unconverted.
    notes: list[str] = field(default_factory=list)


def _sniff_separator(first_line: str) -> str:
    """Best-effort separator detection from the header line."""
    if "\t" in first_line and first_line.count("\t") >= 2:
        return "\t"
    if ";" in first_line and first_line.count(";") > first_line.count(","):
        return ";"
    return ","


def _build_case_insensitive_map(present_columns: list[str]) -> dict[str, str]:
    """Return ``{<present column>: <COLUMN_MAP value>}`` for known cols."""
    lower_to_canonical = {k.lower(): v for k, v in COLUMN_MAP.items()}
    out: dict[str, str] = {}
    for col in present_columns:
        canonical = lower_to_canonical.get(col.lower())
        if canonical is not None:
            out[col] = canonical
    return out


def _resolve_output_path(input_path: pathlib.Path,
                        output_arg: str) -> pathlib.Path:
    """File path; auto-derive a filename if ``output_arg`` is a directory.

    Directory intent is detected from (a) raw string ending in a separator
    (``pathlib.Path`` strips trailing separators, so check the raw string
    pre-normalization), (b) path existing and being a directory, or (c)
    path having no suffix (e.g. ``./out``).
    """
    looks_like_dir = (
        output_arg.endswith(("/", "\\"))
        or (pathlib.Path(output_arg).exists() and pathlib.Path(output_arg).is_dir())
        or pathlib.Path(output_arg).suffix == ""
    )
    out = pathlib.Path(output_arg)
    if looks_like_dir:
        out.mkdir(parents=True, exist_ok=True)
        return out / f"{input_path.stem}_icos_l2.csv"
    return out


def _units_row(line: str, sep: str, n: int) -> list[str | None]:
    """The units row as declared, one entry per column: the token with its
    square brackets and blanks stripped, ``None`` where it says nothing."""
    cells = line.rstrip("\r\n").split(sep)
    cells += [""] * (n - len(cells))
    out: list[str | None] = []
    for c in cells[:n]:
        tok = c.strip()
        if tok.startswith("[") and tok.endswith("]"):
            tok = tok[1:-1].strip()
        out.append(tok or None)
    return out


def _convert_units(df: pd.DataFrame, declared: dict[str, str | None],
                   result: ConvertResult) -> None:
    """Bring every mapped column to its ICOS L2 unit, in place.

    ``declared`` maps each ICOS column to the unit its units row gave it (or
    the assumed one). A column with no target in ``ICOS_L2_SOURCE_UNITS`` or
    no declared unit is left as it is.
    """
    ureg = pint.UnitRegistry()
    for col in df.columns:
        target = ICOS_L2_SOURCE_UNITS.get(_strip_replicate_index(col))
        src = declared.get(col)
        if target is None or src is None:
            continue
        try:
            src_u = ureg.Unit(src)
            tgt_u = ureg.Unit(target)
        except (pint.errors.PintError, ValueError, TypeError, AttributeError) as e:
            result.notes.append(f"{col}: unit '{src}' not read ({type(e).__name__}); copied as it is")
            continue
        if src_u == tgt_u:
            continue
        values = df[col].to_numpy(dtype=float)
        if src_u.dimensionless and tgt_u == ureg.Unit("percent"):
            finite = values[np.isfinite(values)]
            if finite.size and finite.max() > 1.0:
                result.notes.append(
                    f"{col}: declared '{src}' but values reach {finite.max():.3g}, above 1: "
                    "already in percent, not scaled")
                continue
        if not src_u.is_compatible_with(tgt_u):
            result.notes.append(
                f"{col}: declared '{src}' cannot be converted to the ICOS unit '{target}'; copied as it is")
            continue
        df[col] = ureg.Quantity(values, src_u).to(tgt_u).magnitude
        result.unit_conversions[col] = (src, target)


def convert(input_path: pathlib.Path | str,
            output_path: pathlib.Path | str,
            *,
            slot_minutes: int = 30) -> ConvertResult:
    """Convert an EddyPro biomet CSV (either layout) to ICOS L2 Meteo schema.

    Raises ``FileNotFoundError`` if the input doesn't exist,
    ``ValueError`` for unrecoverable schema problems (no timestamp column,
    inconsistent header / row widths, no recognized data columns).
    """
    input_path = pathlib.Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Biomet input file not found: {input_path}")

    output_path = (_resolve_output_path(input_path, str(output_path))
                   if not isinstance(output_path, pathlib.Path)
                   else output_path)

    # Read the two header rows: names, then units.
    with input_path.open("r", encoding="utf-8", errors="replace") as fh:
        header_line = fh.readline().rstrip("\r\n")
        units_line = fh.readline()
    if not header_line:
        raise ValueError(f"Empty biomet file: {input_path}")
    sep = _sniff_separator(header_line)
    names_row = [c.strip() for c in header_line.split(sep)]
    units_by_name = dict(zip(names_row, _units_row(units_line, sep, len(names_row))))

    df = pd.read_csv(input_path, sep=sep, skiprows=2, header=None,
                     na_values=[-9999, -9999.0, "-9999", "-9999.0"])
    if df.shape[1] != len(names_row):
        raise ValueError(
            f"Biomet column count mismatch in {input_path.name}: "
            f"header has {len(names_row)}, data rows have {df.shape[1]}."
        )
    df.columns = names_row

    # The timestamp: a TIMESTAMP* column (EP-input), else date + time
    # (EP-output). Both mark the end of the record's period.
    lower = {c.lower(): c for c in df.columns}
    ts_col = next((c for c in df.columns if c.upper().startswith("TIMESTAMP")), None)
    if ts_col is not None:
        ts_end = pd.to_datetime(df[ts_col].astype(str).str.zfill(12),
                                format="%Y%m%d%H%M", errors="raise")
        time_cols = [ts_col]
    elif "date" in lower and "time" in lower:
        stamp = (df[lower["date"]].astype(str).str.strip() + " "
                 + df[lower["time"]].astype(str).str.strip())
        ts_end = pd.to_datetime(stamp, format="%Y-%m-%d %H:%M", errors="raise")
        time_cols = [lower[c] for c in _TIME_COLUMNS if c in lower]
    else:
        raise ValueError(
            f"No TIMESTAMP column, and no date + time columns, in {input_path.name}; "
            f"header was: {names_row[:6]!r}..."
        )
    ts_start = ts_end - pd.Timedelta(minutes=slot_minutes)
    df = df.drop(columns=time_cols)

    # Case-insensitive rename for present columns.
    rename = _build_case_insensitive_map(list(df.columns))
    df = df.rename(columns=rename)

    # Drop anything we don't recognise; warn so per-site format drift is
    # visible in the wrapper's stdout.
    kept_canonical = set(rename.values())
    unknown = [c for c in df.columns if c not in kept_canonical]
    if unknown:
        logger.warning(
            "Dropping %d unrecognised biomet column(s) from %s: %s",
            len(unknown), input_path.name, unknown,
        )
        df = df.drop(columns=unknown)

    if df.empty or len(df.columns) == 0:
        raise ValueError(
            f"No recognised biomet columns in {input_path.name}; "
            f"after renaming, all columns were unknown."
        )

    result = ConvertResult(
        output_path=output_path, n_rows=0, n_cols=0,
        columns_mapped=sorted(rename.values()), columns_dropped=sorted(unknown))
    declared = {icos: units_by_name.get(src) or ASSUMED_SOURCE_UNITS.get(icos)
                for src, icos in rename.items()}
    _convert_units(df, declared, result)

    out = pd.DataFrame({
        "TIMESTAMP_START": ts_start.dt.strftime("%Y%m%d%H%M"),
        "TIMESTAMP_END": ts_end.dt.strftime("%Y%m%d%H%M"),
    })
    for col in df.columns:
        out[col] = df[col].values

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False, na_rep="-9999",
               float_format="%.6g")

    result.n_rows = len(out)
    result.n_cols = len(out.columns)
    return result

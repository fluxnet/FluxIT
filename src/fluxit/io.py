from __future__ import annotations

import fnmatch
import hashlib
import logging
import math
import os
import pathlib
from typing import Any, Dict, List, Tuple

import pandas as pd

from fluxit.columns import column_base, vid_to_physical_name
from fluxit.refusal import Refusal
from fluxit.species import parse_species_form

logger = logging.getLogger("fluxit")


def find_input_files(root_dir: str, glob_pattern: str | None = None, suffix: str | None = None,
                     left_out: list[str] | None = None) -> List[str]:
    """Every file under ``root_dir`` whose name matches ``glob_pattern`` and
    ends in ``suffix``. The paths ``glob_pattern`` rejects are appended to
    ``left_out`` when one is given, so a caller can say what it did not read."""
    matches = []
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if glob_pattern and not fnmatch.fnmatch(filename, glob_pattern):
                if left_out is not None:
                    left_out.append(os.path.join(dirpath, filename))
                continue
            if suffix and not filename.lower().endswith(suffix.lower()):
                continue
            matches.append(os.path.join(dirpath, filename))
    return matches


class SourceCollisionError(Refusal, ValueError):
    """Two distinct files of one set of raw sources share a bare file name."""


def as_sources(sources) -> list[pathlib.Path]:
    """One source or several, as a list of paths (a str or path is one)."""
    if isinstance(sources, (str, os.PathLike)):
        return [pathlib.Path(sources)]
    return [pathlib.Path(s) for s in sources]


def sources_of(syscfg) -> list[pathlib.Path]:
    """The raw sources of a run configuration: ``SysCfg.sources``, or its
    ``input_dir`` alone for an object that carries only that."""
    srcs = getattr(syscfg, "sources", None)
    if srcs:
        return as_sources(srcs)
    root = getattr(syscfg, "input_dir", None)
    return [] if root is None else as_sources(root)


def describe_sources(sources) -> str:
    """The sources as one string: the path itself for one, joined by
    ``os.pathsep`` (the PATH convention) for several."""
    return os.pathsep.join(str(s) for s in as_sources(sources))


def find_source_files(sources, glob_pattern: str | None = None,
                      suffix: str | None = None,
                      left_out: list[str] | None = None) -> list[str]:
    """Every file of a set of raw sources, as :func:`find_input_files` lists
    the files of one folder.

    ``sources`` is one path or a sequence of them, each a folder -- walked
    recursively -- or a single file, kept when it passes the same filters.
    The result is what one folder holding the union would list; a file
    reached twice (a folder listed with one of its subfolders, a file listed
    beside its folder) is listed once. Names are NOT checked for collisions
    here: which files count is the caller's to say
    (:func:`check_name_collisions`). The files ``glob_pattern`` rejects are
    appended to ``left_out`` when one is given, each once.
    """
    matches: list[str] = []
    seen: set[str] = set()
    rejected: list[str] = []
    for src in as_sources(sources):
        if src.is_file():
            name = src.name
            if glob_pattern and not fnmatch.fnmatch(name, glob_pattern):
                logger.warning("Raw source %s does not match the pattern '%s'; "
                               "it is not read.", src, glob_pattern)
                rejected.append(str(src))
                continue
            if suffix and not name.lower().endswith(suffix.lower()):
                logger.warning("Raw source %s is not a '%s' file; it is not "
                               "read.", src, suffix)
                continue
            found = [str(src)]
        else:
            found = find_input_files(str(src), glob_pattern=glob_pattern,
                                     suffix=suffix, left_out=rejected)
        for f in found:
            key = os.path.normcase(os.path.abspath(f))
            if key not in seen:
                seen.add(key)
                matches.append(f)
    if left_out is not None:
        once: set[str] = set()
        for f in rejected:
            key = os.path.normcase(os.path.abspath(f))
            if key not in once:
                once.add(key)
                left_out.append(f)
    return matches


def check_name_collisions(paths, what: str = "raw files") -> None:
    """Refuse two distinct files with one bare name.

    The store indexes a raw file by its bare name (``Store.onboarded_files``)
    and the scrape dates an archive by it, so two files of one set sharing a
    name cannot both be read: the second would read as the first "changed"
    and overwrite it. That is an error naming both paths, never a silent
    overwrite. Raises :class:`SourceCollisionError` listing every collision.
    """
    first: dict[str, str] = {}
    clashes: list[tuple[str, str]] = []
    for p in paths:
        p = str(p)
        name = os.path.basename(p)
        other = first.setdefault(name, p)
        if other is p:
            continue
        try:
            if os.path.samefile(other, p):
                continue
        except OSError:
            pass
        clashes.append((other, p))
    if not clashes:
        return
    shown = "; ".join(f"'{os.path.basename(a)}' is both {a} and {b}"
                      for a, b in clashes[:5])
    more = f" (and {len(clashes) - 5} more)" if len(clashes) > 5 else ""
    raise SourceCollisionError(
        f"{len(clashes)} file name(s) occur twice among the {what}: {shown}{more}. "
        "A file is known by its bare name, so one would silently replace the "
        "other: remove or rename one copy, or leave its folder out of the "
        "sources.")


def read_fluxnet_csv_fast(path: pathlib.Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, engine="pyarrow")
    except Exception:
        df = pd.read_csv(path)
    return df


def coerce_numeric_columns(d: pd.DataFrame,
                           columns=("U", "V", "W", "T_SONIC", "CO2", "H2O")) -> pd.DataFrame:
    for col in columns:
        if col not in d.columns:
            raise ValueError(f"Required column '{col}' not found in data.")
        d[col] = pd.to_numeric(d[col], errors='raise')
    return d


def fast_file_hash(path: pathlib.Path, block_size: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            b = f.read(block_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def profile_mf_skip_mask(vids: List[str]) -> List[bool]:
    """Per-VID keep decision for a profile's declared columns (True = keep).

    When both MF and MR of the same species exist from the same instrument,
    the MF column is skipped on load — MR is the preferred form for flux
    computation. This is the ONLY rule under which a declared VID does not
    become a data column, and it is a pure function of the declared names, so
    a file's store columns can be predicted without reading it.
    """
    keep_mask = [True] * len(vids)
    mf_to_mr = {"_MOLE_FRACTION": "_MIXING_RATIO"}
    mr_vids = {v for v in vids
               if any(v.split("@")[0].endswith(mr) for mr in mf_to_mr.values())}
    for i, v in enumerate(vids):
        base = v.split("@")[0]
        handle = v.split("@")[1] if "@" in v else ""
        for mf_suffix, mr_suffix in mf_to_mr.items():
            if base.endswith(mf_suffix):
                mr_base = base[:-len(mf_suffix)] + mr_suffix
                mr_vid = f"{mr_base}@{handle}" if handle else mr_base
                if mr_vid in mr_vids:
                    keep_mask[i] = False
    return keep_mask


def profile_stored_columns(vids: List[str]) -> List[str]:
    """The store column names loading a file under this profile produces.

    Single authority shared by the raw loader (which applies the same
    decisions to the physical frame below) and by onboarding, which uses it
    to precompute the store-wide column union before reading anything so a
    pool worker can pad its own day to the final schema. If loader and
    prediction ever apply different rules, worker-padded days diverge
    silently — change them together.

    ``vids`` is the profile's declared VID list (``parse_profile`` has
    already stripped IGNORE tokens). Applies the MF→MR skip, drops the
    TIMESTAMP column (it becomes the index), and maps each survivor through
    ``vid_to_physical_name`` exactly as the loader's rename does.
    """
    keep = profile_mf_skip_mask(vids)
    return [vid_to_physical_name(v)[0]
            for v, k in zip(vids, keep)
            if k and not v.startswith("TIMESTAMP@")]


# Tokens a datalogger writes in place of a number. Never data, always missing.
TEXT_SENTINELS = ["NaN", "nan", "NAN", "INF", "-INF", "+INF", "Inf", "-Inf"]


def _spellings_of_numeric_sentinels(tokens: list) -> list:
    """pandas matches a sentinel as text, so ``-9999.0`` in the configuration
    does not catch the ``-9999`` a SmartFlux writes for a missing sonic sample
    (AGROFLUX 2024-10-10 06:00: 6 222 samples at -9999 m/s taken as wind, LE of
    1 200 W m-2). Every numeric token is listed in its integer, one-decimal and
    two-decimal spellings; the text tokens stay as they are."""
    out: list = []
    for tok in tokens:
        if tok not in out:
            out.append(tok)
        try:
            x = float(tok)
        except ValueError:
            continue
        if not math.isfinite(x):     # NaN / INF are text tokens, listed above
            continue
        forms = [f"{x:.1f}", f"{x:.2f}"] + ([str(int(x))] if x == int(x) else [])
        for f in forms:
            if f not in out:
                out.append(f)
    return out


def missing_value_tokens(cfg: Dict[str, Any]) -> list:
    """The tokens the raw reader treats as missing: the configured ``io.missing_values``
    (default -9999), the textual tokens a logger writes for a missing number, -9999
    whatever the user configured, each numeric one in every spelling.

    -9999 is the FLUXNET / EddyPro / SmartFlux error label; a 10 Hz sample never
    has that value (AGROFLUX's converted project said "NaN" and took 6 222 samples
    of -9999 m/s as wind: LE of 1 200 W m-2, 2024-10-10 06:00).
    """
    missing_raw = cfg.get("io.missing_values")
    if missing_raw is None or str(missing_raw).strip() == "":
        missing_values: list = ["-9999", "-9999.0"]
    else:
        # Accept comma-separated tokens and/or a single value.
        missing_values = [tok.strip() for tok in str(missing_raw).split(",") if tok.strip()]
    missing_values += [t for t in TEXT_SENTINELS if t not in missing_values]
    missing_values += [t for t in ("-9999",) if t not in missing_values]
    return _spellings_of_numeric_sentinels(missing_values)


def _coerce_numeric_columns(df: pd.DataFrame, prof: dict, p: pathlib.Path) -> None:
    """Every raw column is numeric. A token no sentinel names leaves pandas with
    a text column, which the store cannot write; coerce it to NaN and say so
    for the columns the profile keeps (an ignored column, e.g. a TOA5 time
    stamp, is text by design and dropped a step later)."""
    ignored = set(prof.get("ignore_positions") or [])
    vids = list(prof.get("vids") or [])
    k = 0
    for j in range(df.shape[1]):
        name = None
        if j not in ignored:
            name = vids[k] if k < len(vids) else None
            k += 1
        col = df.iloc[:, j]
        if pd.api.types.is_numeric_dtype(col):
            continue
        # pandas 3 reads text as StringDtype, not object; replace the column,
        # an iloc assignment would keep the string dtype.
        coerced = pd.to_numeric(col, errors="coerce")
        bad = coerced.isna() & col.notna()
        if name and bad.any():
            logger.warning("%s: column %d (%s) holds %d non-numeric value(s), e.g. %r; set to NaN",
                           p.name, j + 1, name, int(bad.sum()), str(col[bad].iloc[0]))
        df[df.columns[j]] = coerced


#: ``df.attrs`` key under which the text reader leaves what it did with a file
#: cut short and padded with NUL bytes: ``{"rows": <rows kept>,
#: "padding_byte": <offset of the first NUL>, "size": <file size, bytes>}``.
NUL_PADDING_ATTR = "_nul_padding"


def nul_padding_start(p: pathlib.Path, block_size: int = 1 << 20) -> int | None:
    """The byte offset of the first NUL in ``p``, or None when it holds none.

    A logger whose write was cut short leaves its file at the size it
    reserved, padded with NUL bytes from the byte where the write stopped
    (csi-week's ``..._2023_05_02_1630.dat``: cut at 2^20, then 1.28 MB of
    NUL). No delimited text holds a NUL in its data."""
    offset = 0
    with p.open("rb") as f:
        while True:
            b = f.read(block_size)
            if not b:
                return None
            i = b.find(b"\x00")
            if i >= 0:
                return offset + i
            offset += len(b)


def _newline_is_one_byte(encoding: str) -> bool:
    """Whether ``encoding`` writes a line end as the one byte ``\\n``, so a
    NUL byte in its text is padding, not half of a character (UTF-16)."""
    try:
        return len("\n\n".encode(encoding)) - len("\n".encode(encoding)) == 1
    except LookupError:
        return False


def _text_before_nul_padding(p: pathlib.Path, encoding: str):
    """What the text reader reads of ``p``: the path itself, or, when the file
    is padded with NUL bytes, its complete lines before the first NUL.

    Returns ``(source, cut)``: ``cut`` is None for a file without NUL, else
    ``(padding_byte, size, dropped)`` with the bytes of the incomplete last
    line ``dropped``. pandas' C tokenizer ends its input at the first NUL, so
    the line the write cut off came back as a row (``13.`` read as a
    temperature of 13.0) or, cut inside a quoted token, failed the whole file
    with "EOF inside string" (fluxit-069)."""
    if not _newline_is_one_byte(encoding):
        return p, None
    start = nul_padding_start(p)
    if start is None:
        return p, None
    with p.open("rb") as f:
        head = f.read(start)
    # A line ends at its \n (or a lone \r, the old Mac convention); what
    # follows the last line end is a line the write did not finish.
    end = max(head.rfind(b"\n"), head.rfind(b"\r")) + 1
    if end == 0:
        raise ValueError(f"{p.name}: NUL padding from byte {start} of "
                         f"{p.stat().st_size}, with no complete line before it.")
    import io as _io
    return _io.BytesIO(head[:end]), (start, p.stat().st_size, start - end)


def load_raw_file_with_profile(p: pathlib.Path, cfg: Dict[str, Any],
                               base_meta: dict, prof: dict) -> Tuple[Dict[str, Any], pd.DataFrame, List[str]]:
    sep = prof["separator"]
    header_rows = prof["header_rows"]
    decimal = prof["decimal"]
    encoding = prof["encoding"]
    expected_cols = prof["expected_cols"]
    vids = list(prof["vids"])

    # Missing-value sentinels (analogous to EP's `err_label`). Default
    # picks up the standard EP values; users can override via `io.missing_values`.
    # The textual tokens a logger writes for a missing number (Campbell's
    # "NAN", "INF") can never be data, so they are sentinels whatever the
    # user configured: a column of them used to come back as text and fail
    # the parquet write (CEH's HT8500 transmittance, 2026-09 campaign).
    missing_values = missing_value_tokens(cfg)

    logger.info("Reading file: %s", p)
    # The profile's keys and tokens are a developer's (fluxit-208).
    logger.debug(
        "Profile expects %d columns, header_rows=%d, sep='%s', missing=%s",
        expected_cols, header_rows, sep, missing_values,
    )

    try:
        source, cut = _text_before_nul_padding(p, encoding)
        # pyarrow engine doesn't support na_values; use C engine when sentinels
        # are configured (for raw EC data this is essentially always).
        df = pd.read_csv(
            source,
            sep=sep,
            header=None,
            skiprows=header_rows,
            engine=None,
            encoding=encoding,
            decimal=decimal,
            na_values=missing_values,
        )
        logger.info("Loaded shape: %s", df.shape)
        while df.shape[1] > expected_cols:
            last = df.iloc[:, -1]
            if last.isna().all() or ((last.astype(str).str.strip() == "").all()):
                df = df.iloc[:, :-1]
                logger.info("Dropped empty trailing column; new shape: %s", df.shape)
            else:
                break
        _coerce_numeric_columns(df, prof, p)
    except Exception as e:
        logger.error("CSV read failed for %s: %s", p, e)
        raise

    if cut is None:
        return apply_profile_to_frame(df, cfg, base_meta, prof)
    padding_byte, size, dropped = cut
    # The file stays identifiable as damaged (docs/design/onboarding-preflight.md,
    # "Damaged text inputs"): its rows are kept, and said to be all there is.
    logger.warning(
        "%s is cut short and padded with NUL bytes from byte %d of %d: read "
        "the %d complete row(s) before the padding%s.",
        p.name, padding_byte, size, len(df),
        f", the incomplete last line ({dropped} bytes) dropped" if dropped else "")
    md, df, cols = apply_profile_to_frame(df, cfg, base_meta, prof)
    df.attrs[NUL_PADDING_ATTR] = {"rows": len(df), "padding_byte": padding_byte,
                                  "size": size}
    return md, df, cols


_WIND_BASES = frozenset({"U", "V", "W", "T_SONIC"})


def vid_column_type(base: str, inst_type: str) -> str | None:
    """The role a column plays in ``vid_type_map``, or None for neither.

    Not the instrument's type: ``anemometer`` marks the wind the anemometer
    steps read and ``gas_analyzer`` the gas columns the gas steps select
    (time lag, covariances, gas-form conversions, random uncertainty). An
    integrated instrument's wind is ``anemometer`` and its gas
    ``gas_analyzer``; an analyser's ambient ``TA`` / ``PA`` and its
    housekeeping columns are neither, since no species parses from them. The
    raw reader and the store reader both call this, so a stored slot is
    typed exactly as its raw file was.
    """
    itype = (inst_type or "").strip().lower()
    if base in _WIND_BASES:
        return "anemometer" if itype in {"anemometer", "integrated"} else None
    species, form = parse_species_form(base)
    if species and form and itype in {"gas_analyzer", "integrated"}:
        return "gas_analyzer"
    return None


def apply_profile_to_frame(df: pd.DataFrame, cfg: Dict[str, Any],
                           base_meta: dict, prof: dict
                           ) -> Tuple[Dict[str, Any], pd.DataFrame, List[str]]:
    """Apply an acquisition profile to a physical frame, however it was read.

    The second half of ``load_raw_file_with_profile``, factored out so binary
    readers (TOB1) share the exact same column selection (IGNORE positions,
    the MF->MR skip), VID naming and attrs as the delimited-text path — one
    rule, every format.
    """
    expected_cols = prof["expected_cols"]
    vids = list(prof["vids"])

    if df.shape[1] != expected_cols:
        logger.error(
            "Column count mismatch: got %d, expected %d",
            df.shape[1],
            expected_cols,
        )
        raise ValueError(
            f"Column count {df.shape[1]} != expected {expected_cols} for profile '{prof}'."
        )

    try:
        # Profile-declared `ignore` columns: the profile parser owns the
        # token (parse_profile strips them from ``vids`` and reports their
        # 0-based positions); here we only drop the physical columns, by
        # position, before any name is assigned.
        ignore_positions = set(prof.get("ignore_positions") or [])
        n_declared = len(vids) + len(ignore_positions)
        df = df.iloc[:, :n_declared].copy()
        if ignore_positions:
            keep_idx = [i for i in range(df.shape[1]) if i not in ignore_positions]
            df = df.iloc[:, keep_idx]
        df = df.iloc[:, :len(vids)].copy()
        # When both MF and MR exist from the same instrument, skip the MF
        # column — MR is the preferred form for flux computation. The rule
        # lives in profile_mf_skip_mask so onboarding can predict a file's
        # store columns without reading it (see profile_stored_columns).
        keep_mask = profile_mf_skip_mask(vids)
        for v, keep in zip(vids, keep_mask):
            if not keep:
                logger.debug("Skipping %s on load (MR column available)", v)
        df = df.loc[:, keep_mask]
        vids = [v for v, keep in zip(vids, keep_mask) if keep]
        df.columns = vids
        orig_cols = list(df.columns)
        logger.info("Trimmed to %d columns for profile mapping (%d ignored, %d MF skipped)",
                     len(orig_cols), len(ignore_positions),
                     sum(not k for k in keep_mask))

        ts_vids = [c for c in df.columns if c.startswith("TIMESTAMP@")]
        if ts_vids:
            ts_col = ts_vids[0]
            fmt = base_meta["vids"].get(f"vid.{ts_col}", {}).get("format")
            if not fmt:
                raise ValueError(
                    f"vid.{ts_col} declares no 'format'. A raw timestamp "
                    "column cannot be parsed by guessing: the EuroFlux "
                    "%Y%m%d%H%M%S default silently turned an ISO or "
                    "day-first column into an all-missing index. Declare "
                    f"format for vid.{ts_col}.")
            parsed = pd.to_datetime(df[ts_col].astype(str), format=fmt,
                                    errors="coerce", utc=True)
            n_valid = int(parsed.notna().sum())
            if n_valid == 0:
                raise ValueError(
                    f"no value in '{ts_col}' matches its declared format "
                    f"{fmt!r}; the whole column parsed as missing.")
            if n_valid < len(parsed):
                logger.warning("Timestamp column '%s': %d of %d values do not "
                               "match the declared format %r.",
                               ts_col, len(parsed) - n_valid, len(parsed), fmt)
            df[ts_col] = parsed
            df = df.set_index(ts_col)
            logger.info("Timestamp column '%s' set as index (%d valid timestamps)",
                        ts_col, n_valid)

        for c in ts_vids:
            if c in vids:
                vids.remove(c)
    except Exception as e:
        logger.error(
            "Failed to assign VID headers (%d names) to DataFrame (%d cols): %s",
            len(vids),
            df.shape[1],
            e,
        )
        raise

    rename_map = {}
    vid_map = {}
    vid_role_map = {}
    vid_base_map = {}
    vid_type_map = {}
    vid_inst_map = {}

    inst_types: dict[str, str] = {}
    for sec, block in base_meta.get("instruments", {}).items():
        if not sec.startswith("instrument.") or not isinstance(block, dict):
            continue
        parts = sec.split(".")
        if len(parts) != 2:
            continue
        inst_handle = parts[1]
        inst_type = str(block.get("type", "")).strip().lower()
        if inst_type:
            inst_types[inst_handle] = inst_type
    for vid in vids:
        if vid not in df.columns:
            logger.warning("VID %s not found in dataframe columns.", vid)
            continue
        col, base, role_full, _role_id = vid_to_physical_name(vid)
        rename_map[vid] = col
        vid_map[vid] = col
        vid_base_map[col] = base
        if role_full:
            vid_role_map[col] = role_full
        if "@" in col:
            vid_inst_map[col] = col.split("@", 1)[1]
        col_type = vid_column_type(base, inst_types.get(vid_inst_map.get(col), ""))
        if col_type:
            vid_type_map[col] = col_type

    if rename_map:
        df = df.rename(columns=rename_map)
        df.attrs["vid_map"] = vid_map
        df.attrs["vid_role_map"] = vid_role_map
        df.attrs["vid_base_map"] = vid_base_map
        df.attrs["vid_type_map"] = vid_type_map
        df.attrs["vid_inst_map"] = vid_inst_map
        logger.info("Renamed %d columns to physical names; mapping stored in attrs.", len(rename_map))

    required_profile_vars = sorted({
        vid_to_physical_name(v)[1]
        for v in vids
        if not v.startswith("TIMESTAMP@")
    })
    present_bases = {column_base(c) for c in df.columns}
    missing = [v for v in required_profile_vars if v not in present_bases]
    logger.debug("Columns after rename: %s", list(df.columns))
    logger.debug("VID map: %s", df.attrs.get("vid_map"))

    md: dict = {}
    # Internal variable names, once per file: a developer's (fluxit-208).
    logger.debug(
        "Frame profiled successfully with columns: %s",
        ", ".join(df.columns[:10]),
    )
    if missing:
        logger.warning("Missing required profile vars: %s", ", ".join(missing))

    return md, df, orig_cols


# ──────────────────────────────────────────────────────────────────────
# Store-based loading
# ──────────────────────────────────────────────────────────────────────

def load_window_from_store(store_dir: pathlib.Path, timestamp: int,
                           window_seconds: int,
                           md: dict) -> pd.DataFrame:
    """Load a flux window from a .fluxit store.

    Reads the relevant daily parquet(s), slices by timestamp, and
    reconstructs DataFrame attrs from the metadata.

    Parameters
    ----------
    store_dir : Path
        Root of the .fluxit store.
    timestamp : int
        Window start as UTC epoch seconds.
    window_seconds : int
        Duration of the flux window in seconds.
    md : dict
        Structured metadata for this slot (from metadata timeline).

    Returns
    -------
    DataFrame with VID columns in canonical units, attrs populated.
    """
    from fluxit.store import Store

    store = Store.open_for_reading(store_dir)
    d = store.read_slot(timestamp, window_seconds)

    if d.empty:
        return d

    # Reconstruct the attrs the pipeline expects, typed by the raw reader's
    # rule. Copying the instrument's type onto every column it owns selected
    # an analyser's ambient TA / PA for time-lag compensation and left an
    # integrated instrument's gas unselected by every gas step.
    vid_type_map = {}
    vid_inst_map = {}
    for col in d.columns:
        if "@" not in col:
            continue
        base, inst_handle = col.split("@", 1)
        vid_inst_map[col] = inst_handle
        block = md.get(f"instrument.{inst_handle}", {})
        inst_type = str(block.get("type", "")) if isinstance(block, dict) else ""
        col_type = vid_column_type(base, inst_type)
        if col_type:
            vid_type_map[col] = col_type

    d.attrs["vid_type_map"] = vid_type_map
    d.attrs["vid_inst_map"] = vid_inst_map
    d.attrs["_stat_cols"] = list(d.columns)
    d.attrs["_slot_timestamp"] = timestamp

    # Units are already canonical from onboarding; reconstruct _units_current
    # from the column schema (all SI canonical)
    from fluxit.units import get_profile_units, get_var_type
    si_units = get_profile_units("SI")
    units_current = {}
    for col in d.columns:
        base = column_base(col)
        vtype = get_var_type(base)
        u = si_units.get(vtype)
        if u:
            units_current[col] = u
    d.attrs["_units_current"] = units_current

    return d

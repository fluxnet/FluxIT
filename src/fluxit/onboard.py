"""Onboarding: raw files → harmonized daily parquets in a .fluxit store.

Onboarding is a **formatting** step and nothing more. It reads raw EC data
files, applies VID naming, unit harmonization and calibrations, writes daily
parquet files to the store, and materializes the metadata timeline: one row
per raw file, every resolved metadata key on it. It does not despike, rotate,
detrend or summarize: what it writes is the raw data in a standard, convenient
shape.

Everything *derived* from the data — summary statistics, spectra, cospectra,
correlations — is the reduction's job (``fluxit.reduce``), computed from the
store rather than from the raw files. The two were one pass until they were
split, which meant the store could not be re-reduced without re-reading every
raw file, and a change to the reduction recipe was indistinguishable from a
change to the data.

Readers are chosen by file extension (``_READERS``): delimited text
(``.csv``, ``.txt``) through ``load_raw_file_with_profile()`` -- or, for text
holding several days, in pieces cut by its own stamp column
(``fluxit.multiday_text``) -- ``.dat`` (content-sniffed: Campbell TOB1 or
TOB3 binary, or delimited text), LI-COR ``.ghg`` archives -- or, for an
archive holding several file periods, in pieces cut by its own stamps
(``fluxit.ghg_archive``) -- and EasyFlux DL ``.tar`` bundles.
``register_reader`` adds one for another extension.
"""
from __future__ import annotations

import contextlib
import logging
from collections import defaultdict
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit import multiday_text
from fluxit.config import SysCfg
from fluxit.refusal import SettingRefusal
from fluxit.io import (
    NUL_PADDING_ATTR, describe_sources, fast_file_hash, find_source_files,
    load_raw_file_with_profile, nul_padding_start, profile_stored_columns,
    sources_of,
)
from fluxit.metadata import (
    assemble_metadata, parse_profile, build_md_index, md_effective_resolver,
    resolve_sampling_frequency, timeline_state_times,
)
from fluxit.notes import BIOMET_ONBOARD_CODES, SKIP_NOTE_FILES, Note
from fluxit.slot_metadata import metadata_view
from fluxit.store import CHUNK_SECONDS, FileEntry, Store, chunk_layout
from fluxit.timeline import (
    FileClock,
    FileTimeKeys,
    _file_time_keys,
    check_raw_name_collisions,
    declared_raw,
    file_period_end_utc,
    local_standard_to_utc_epoch,
)
from fluxit.units import harmonize_units_on_ingest_from_metadata

logger = logging.getLogger("fluxit")

# Default number of workers for parallel onboarding.
# Set to 1 for serial (debug), or higher for throughput.
_DEFAULT_ONBOARD_WORKERS = 4




# ──────────────────────────────────────────────────────────────────────
# Pluggable readers
# ──────────────────────────────────────────────────────────────────────

def _read_csv_raw(path: Path, cfg: dict, md_index: dict,
                  md_flat: dict, md: dict) -> pd.DataFrame:
    """Default reader for CSV-based raw files.

    Applies profile parsing, VID renaming, and unit harmonization.
    Returns a DataFrame with VID column names in canonical units.
    """
    prof_id = (md_flat.get("profile_id")
               or md_flat.get("metadata.active_profile")
               or md_flat.get("metadata.defaults.profile_id"))
    if not prof_id:
        raise ValueError(f"No profile_id in metadata for {path.name}")

    # The file's own resolved metadata, not the base INI's: a profile, VID or
    # instrument type changed by a change-log or override row applies from its
    # date. The base's profiles were read for every file, so a column-layout
    # change failed on the column count or, when the count matched, put names
    # on the wrong columns.
    view = metadata_view(md_flat)
    prof_sec = view["profiles"].get(f"profile.{prof_id}")
    if not prof_sec:
        raise ValueError(f"Profile not found: {prof_id}")
    prof = parse_profile(prof_sec)

    _md_unused, d, orig_cols = load_raw_file_with_profile(path, cfg, view, prof)

    # VID resolution and unit harmonization
    vids_dict = view["vids"]
    vids_used = prof["vids"]
    harmonize_units_on_ingest_from_metadata(cfg, d, vids_dict, vids_used,
                                            ini_path=cfg.get("__ini_path__", ""))

    return d


def ghg_payload_start(path: Path) -> int | None:
    """UTC epoch of a ``.ghg`` archive's first sample: the ``Seconds`` field
    of the first DATA row of its EC ``.data`` member. None when unreadable."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as zf:
            member = next((n for n in zf.namelist()
                           if n.lower().endswith(".data")
                           and not n.lower().endswith("-biomet.data")), None)
            if member is None:
                return None
            with zf.open(member) as fh:
                head = fh.read(8192).decode("utf-8", errors="replace")
        first = next((ln for ln in head.splitlines() if ln.startswith("DATA\t")), None)
        return int(float(first.split("\t")[1])) if first else None
    except (OSError, ValueError, IndexError, zipfile.BadZipFile):
        return None


def _read_ghg_raw(path: Path, cfg: dict, md_index: dict,
                  md_flat: dict, md: dict) -> pd.DataFrame:
    """Reader for LI-COR ``.ghg`` archives: the EC ``.data`` member.

    A ``.ghg`` is a zip; its ``.data`` member is tab-separated text with a
    short preamble, a DATAH header row and DATA rows — i.e. exactly what the
    delimited-text machinery reads, once the member is extracted. Parsing is
    driven by the RESOLVED metadata profile (scraped by
    ``fluxit.build_metadata_timeline --from-ghg``, then possibly user-overridden),
    never by the archive's embedded ``.metadata`` directly: that is what
    makes the override layer effective and keeps onboarding's precomputed
    schema exact.

    Timestamp safety: the payload's own epoch column (``Seconds``, field 1
    of the first DATA row) is cross-checked against the archive-name
    timestamp resolved through the metadata (utc_offset and all); a
    disagreement beyond the slot's first sample is a mis-declared timezone
    or reference, and is warned about with both values.
    """
    import tempfile
    import zipfile

    with zipfile.ZipFile(path) as zf:
        member = next((n for n in zf.namelist()
                       if n.lower().endswith(".data")
                       and not n.lower().endswith("-biomet.data")), None)
        if member is None:
            raise ValueError(f"No .data member in {path.name}")
        payload = zf.read(member)

    # ── Timestamp cross-check (warn-only) ──
    # Against the slot onboarding placed the archive at, through the metadata
    # of that slot. It used to re-derive the time here with no start/end
    # reference, so an end-stamped site warned on every archive.
    try:
        head = payload[:8192].decode("utf-8", errors="replace")
        first_data = next((ln for ln in head.splitlines()
                           if ln.startswith("DATA\t")), None)
        expected = md.get("_piece_epoch_utc")
        if first_data is not None and expected is not None:
            payload_epoch = int(float(first_data.split("\t")[1]))
            expected = int(expected)
            if abs(payload_epoch - expected) > 2:
                logger.warning(
                    "%s: payload epoch %d disagrees with the slot the archive "
                    "name was placed at through the metadata (%d, utc_offset "
                    "%s) by %d s — check Site.utc_offset / input_timestamp / "
                    "input_timestamp_reference.",
                    path.name, payload_epoch, expected,
                    md_flat.get("Site.utc_offset"), payload_epoch - expected)
    except Exception as e:  # the check must never block onboarding
        logger.debug("GHG timestamp cross-check skipped for %s: %s",
                     path.name, e)

    tmp = tempfile.NamedTemporaryFile(suffix=".data", delete=False)
    try:
        tmp.write(payload)
        tmp.close()
        return _read_csv_raw(Path(tmp.name), cfg, md_index, md_flat, md)
    finally:
        try:
            Path(tmp.name).unlink()
        except OSError:
            pass


def _read_ghg_archive(path: Path, cfg: dict, md_index: dict,
                      md_flat: dict, md: dict) -> pd.DataFrame:
    """Reader for ``.ghg``: an archive of one file period is read whole
    (:func:`_read_ghg_raw`); one holding several periods, one piece at a time
    (:func:`_read_ghg_piece`). The zip's directory decides."""
    from fluxit import ghg_archive
    if ghg_archive.is_multi(path):
        return _read_ghg_piece(path, cfg, md_index, md_flat, md)
    return _read_ghg_raw(path, cfg, md_index, md_flat, md)


def _read_ghg_piece(path: Path, cfg: dict, md_index: dict,
                    md_flat: dict, md: dict) -> pd.DataFrame:
    """One piece of a GHG archive holding several file periods
    (``fluxit.ghg_archive``): the rows its members stamp in the piece, under
    their member's header, read by :func:`_read_csv_raw` exactly as a
    one-period archive's member is, and cut into chunks by their own stamps.
    """
    import tempfile

    from fluxit import ghg_archive
    from fluxit.timeline import naive_clock_shift

    slot_start = md.get("_piece_epoch_utc")
    if slot_start is None:
        raise ValueError("Reading a GHG archive of several periods needs the "
                         "piece's timestamp (_piece_epoch_utc); it is stamped "
                         "by onboarding.")
    keys = _file_time_keys(md_flat, cfg)
    end_ref = keys.reference == "end"
    lo = (int(slot_start) + naive_clock_shift(keys)) * 10**9     # naive clock
    hi = lo + TOB1_PIECE_SECONDS * 10**9
    text, ns = ghg_archive.read_piece(path, lo, hi, end_ref)
    if not len(ns):
        raise ValueError(
            f"No samples in the piece at {slot_start} of {path.name} (gap in file)")
    rel = (ns - lo - 1) if end_ref else (ns - lo)
    chunk_rows = np.bincount(rel // (CHUNK_SECONDS * 10**9),
                             minlength=TOB1_PIECE_SECONDS // CHUNK_SECONDS).tolist()
    while chunk_rows and chunk_rows[-1] == 0:
        chunk_rows.pop()

    with tempfile.NamedTemporaryFile(suffix=".data", delete=False) as tmp:
        tmp.write(text)
    try:
        d = _read_csv_raw(Path(tmp.name), cfg, md_index, md_flat, md)
    finally:
        try:
            Path(tmp.name).unlink()
        except OSError:
            pass
    d.attrs["_chunk_rows"] = chunk_rows
    return d


# ── TOB1 (Campbell Scientific binary) ─────────────────────────────────
# A TOB1 file spans hours to days, so unlike every text format it holds MANY
# slots: the worklist expands it into per-slot entries (see onboard()) and
# the reader slices the decoded frame per slot. The decode is cached per
# worker so a day-task touching 48 slots of one file decodes it once.

_TOB1_CACHE: dict = {}   # path -> (mtime_ns, size, frame, naive_epochs)


def _tob1_epoch_shift(keys: FileTimeKeys) -> int:
    """Seconds to SUBTRACT from a naive logger timestamp to get UTC.

    The logger clock follows the site's ``input_timestamp`` convention
    exactly like filename timestamps do; the shift is computed through the
    same canonical helpers so the two can never disagree. ``keys`` are one
    metadata state's time keys: each slot is sliced with its own state's, so
    a logger switched to UTC mid-file is followed from the switch.
    """
    from datetime import datetime
    probe = datetime(2000, 1, 1, 12, 0)
    utc = local_standard_to_utc_epoch(keys.to_local_standard(probe), keys.utc_offset)
    # naive-epoch of the probe (never datetime.timestamp(), which would
    # apply the MACHINE's zone) minus its resolved UTC epoch.
    naive_epoch = int((probe - datetime(1970, 1, 1)).total_seconds())
    return naive_epoch - utc


def _tob1_frame_utc(path: Path, shift: int):
    """Decoded TOB1 frame + per-sample UTC epochs under ``shift``.

    The decode is cached per worker, once per file; the epochs follow the
    shift of the slot being read."""
    return _payload_frame_utc(path, shift, _decode_tob1)


def _decode_tob1(path: Path) -> pd.DataFrame:
    from fluxit import tob1
    return tob1.read_tob1(path)[0]


def _decode_tob3(path: Path) -> pd.DataFrame:
    from fluxit import tob3
    return tob3.read_tob3(path)[0]


def _decode_bundle(path: Path) -> pd.DataFrame:
    from fluxit import dl_bundle
    return dl_bundle.read_table(path, dl_bundle.TIME_SERIES)[0]


def _payload_frame_utc(path: Path, shift: int, decode):
    """A file placed by its payload, decoded by ``decode`` into the TOB1
    frame (``SECONDS``/``NANOSECONDS`` first), + per-sample UTC epochs under
    ``shift``. Cached per worker, one file at a time, whatever its format."""
    from fluxit import tob1
    st = path.stat()
    key = str(path)
    hit = _TOB1_CACHE.get(key)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        df, naive_epoch = hit[2], hit[3]
    else:
        df = decode(path)
        naive = tob1.naive_datetimes(df)
        naive_epoch = (naive - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()
        _TOB1_CACHE.clear()          # hold at most one big file per worker
        _TOB1_CACHE[key] = (st.st_mtime_ns, st.st_size, df, naive_epoch)
    return df, naive_epoch - shift


#: A multi-period binary is onboarded in pieces of this length: a unit of work
#: and of re-reading, nothing else. It has nothing to do with the flux slot.
TOB1_PIECE_SECONDS = 1800


def tob1_piece_starts(path: Path, clock: FileClock) -> list[int]:
    """UTC start of every piece a TOB1 file covers, from a 2-record peek.

    Samples are stamped at the END of their scan interval (a day file runs
    (00:00:00.05 .. 24:00:00.00]), so a sample stamped exactly on a slot
    boundary belongs to the PRECEDING piece — hence the -1 on both bounds.
    The logger clock is read under the metadata state in force at the
    file's first sample.
    """
    from fluxit import tob1
    t0, t1 = tob1.time_range(path)
    return _piece_starts_between(t0, t1, clock)


def tob3_piece_starts(path: Path, clock: FileClock) -> list[int]:
    """UTC start of every piece a TOB3 file covers: from its earliest to its
    latest record, read from the frame headers (``tob3.time_range``), cut as
    a TOB1's are (:func:`tob1_piece_starts`)."""
    from fluxit import tob3
    t0, t1 = tob3.time_range(path)
    return _piece_starts_between(t0, t1, clock)


def bundle_piece_starts(path: Path, clock: FileClock) -> list[int]:
    """UTC start of every piece an EasyFlux DL bundle's Time_Series table
    covers, from its first and last record read in the archive, cut as a
    TOB1's are (:func:`tob1_piece_starts`)."""
    from fluxit import dl_bundle
    t0, t1 = dl_bundle.time_range(path, dl_bundle.TIME_SERIES)
    return _piece_starts_between(t0, t1, clock)


def ghg_multi_piece_starts(path: Path, clock: FileClock) -> list[int]:
    """UTC start of every piece a GHG archive of several file periods covers:
    each EC member from its first data row to its last, by their ``Date`` and
    ``Time`` (``fluxit.ghg_archive.piece_starts``)."""
    from fluxit import ghg_archive
    return ghg_archive.piece_starts(path, clock, TOB1_PIECE_SECONDS)


def _piece_starts_between(t0: pd.Timestamp, t1: pd.Timestamp,
                          clock: FileClock) -> list[int]:
    """The pieces from the sample stamped ``t0`` to the one stamped ``t1``
    (naive logger clock), the rule of :func:`tob1_piece_starts`."""
    _utc0, keys = clock.place_instant(t0.floor("s").to_pydatetime())
    shift_ns = _tob1_epoch_shift(keys) * 10**9
    slot_seconds = TOB1_PIECE_SECONDS
    slot_ns = slot_seconds * 10**9
    e0_ns = (t0 - pd.Timestamp("1970-01-01")).value - shift_ns
    e1_ns = (t1 - pd.Timestamp("1970-01-01")).value - shift_ns
    first = int((e0_ns - 1) // slot_ns) * slot_seconds
    last = int((e1_ns - 1) // slot_ns) * slot_seconds
    return list(range(first, last + slot_seconds, slot_seconds))


def _read_tob1_raw(path: Path, cfg: dict, md_index: dict,
                   md_flat: dict, md: dict) -> pd.DataFrame:
    """Reader for one PIECE of a Campbell TOB1 binary file.

    The frame's columns arrive in file order (SECONDS, NANOSECONDS, RECORD
    first — declared IGNORE in the profile like any other non-science
    column) and go through the same ``apply_profile_to_frame`` as text
    formats: positions, IGNORE, MF→MR, VID naming — one rule, every format.
    The time index is built from the binary SECONDS/NANOSECONDS fields, not
    from any text column.
    """
    return _read_payload_piece(path, cfg, md_flat, md, _decode_tob1, "TOB1")


def _read_tob3_raw(path: Path, cfg: dict, md_index: dict,
                   md_flat: dict, md: dict) -> pd.DataFrame:
    """Reader for one PIECE of a Campbell TOB3 ring-memory file.

    ``tob3.read_tob3`` decodes it into the frame of its TOB1 conversion
    (SECONDS, NANOSECONDS, RECORD, then the table), so it is sliced, named
    and harmonised exactly as a TOB1 is, under the same profile.
    """
    return _read_payload_piece(path, cfg, md_flat, md, _decode_tob3, "TOB3")


def _read_bundle_raw(path: Path, cfg: dict, md_index: dict,
                     md_flat: dict, md: dict) -> pd.DataFrame:
    """Reader for one PIECE of a Campbell bundle (``.tar``: EasyFlux DL or
    Campbell's TAR): its Time_Series table, a TOB1 or TOB3
    (``dl_bundle.read_table``), sliced, named and harmonised exactly as the
    same file on disk is, under the same profile. The Biomet table is the
    biomet stream's (``dl_bundle.read_table(path, "biomet")``); the metadata
    table is not onboarded (``dl_bundle.read_metadata`` reads it)."""
    return _read_payload_piece(path, cfg, md_flat, md, _decode_bundle,
                               "EasyFlux DL bundle")


def _read_payload_piece(path: Path, cfg: dict, md_flat: dict, md: dict,
                        decode, fmt: str) -> pd.DataFrame:
    """One piece of a file placed by its payload: the samples stamped in
    ``(piece start, piece end]``, through the profile, cut into chunks by
    their own time stamps."""
    from fluxit.io import apply_profile_to_frame

    slot_start = md.get("_piece_epoch_utc")
    if slot_start is None:
        raise ValueError(f"{fmt} reading needs the piece's timestamp "
                         "(_piece_epoch_utc); it is stamped by onboarding.")
    slot_seconds = TOB1_PIECE_SECONDS

    prof_id = (md_flat.get("profile_id")
               or md_flat.get("metadata.active_profile")
               or md_flat.get("metadata.defaults.profile_id"))
    if not prof_id:
        raise ValueError(f"No profile_id in metadata for {path.name}")
    view = metadata_view(md_flat)
    prof_sec = view["profiles"].get(f"profile.{prof_id}")
    if not prof_sec:
        raise ValueError(f"Profile not found: {prof_id}")
    prof = parse_profile(prof_sec)

    frame, epochs = _payload_frame_utc(
        path, _tob1_epoch_shift(_file_time_keys(md_flat, cfg)), decode)
    mask = (epochs > slot_start) & (epochs <= slot_start + slot_seconds)
    if not mask.any():
        raise ValueError(
            f"No samples in the piece at {slot_start} of {path.name} (gap in file)")
    sliced = frame.loc[mask].reset_index(drop=True)
    # The payload carries every sample's time, so the chunks are cut by it
    # rather than by row count: a sample stamped on a boundary belongs to
    # the chunk before it, as it does to the piece before it.
    in_chunk = ((epochs[mask] - 1e-6 - slot_start) // CHUNK_SECONDS).astype("int64")
    chunk_rows = np.bincount(np.clip(in_chunk, 0, None),
                             minlength=slot_seconds // CHUNK_SECONDS).tolist()
    while chunk_rows and chunk_rows[-1] == 0:
        chunk_rows.pop()

    _md_unused, d, _orig = apply_profile_to_frame(sliced, cfg, view, prof)
    harmonize_units_on_ingest_from_metadata(cfg, d, view["vids"], prof["vids"],
                                            ini_path=cfg.get("__ini_path__", ""))
    d.attrs["_chunk_rows"] = chunk_rows
    return d


#: Files placed by their payload: the extensions, and each kind's pieces.
_PAYLOAD_SUFFIXES = (".dat", ".tar", ".ghg")
_PIECE_STARTS = {"tob1": tob1_piece_starts, "tob3": tob3_piece_starts,
                 "dl-bundle": bundle_piece_starts,
                 "ghg-multi": ghg_multi_piece_starts}


def _read_text_raw(path: Path, cfg: dict, md_index: dict,
                   md_flat: dict, md: dict) -> pd.DataFrame:
    """Reader for delimited text (``.csv``, ``.txt``, a text ``.dat``).

    A file named per slot is read whole (``_read_csv_raw``). A file whose own
    stamps span several days (``fluxit.multiday_text``) is read one piece at
    a time, by the time-stamp column its profile declares; when no profile
    reads its stamps it is refused, with the reason, rather than laid whole
    into one slot.
    """
    sc = multiday_text.stamp_column(md_flat)
    if sc is not None and multiday_text.multiday(path, [sc]) is not None:
        return _read_text_piece(path, cfg, md_flat, md, sc)
    why = multiday_text.undeclared_refusal(path)
    if why:
        raise ValueError(why)
    return _read_csv_raw(path, cfg, md_index, md_flat, md)


def _read_text_piece(path: Path, cfg: dict, md_flat: dict, md: dict,
                     sc) -> pd.DataFrame:
    """One piece of a multi-day text file: its rows stamped in the piece,
    through the same profile, naming and harmonisation as a per-slot file,
    cut into chunks by their own stamps."""
    from fluxit.io import (
        _coerce_numeric_columns,
        apply_profile_to_frame,
        missing_value_tokens,
    )
    from fluxit.metadata import PROFILE_IGNORE_TOKEN

    slot_start = md.get("_piece_epoch_utc")
    if slot_start is None:
        raise ValueError("Multi-day text reading needs the piece's timestamp "
                         "(_piece_epoch_utc); it is stamped by onboarding.")
    prof_id = (md_flat.get("profile_id")
               or md_flat.get("metadata.active_profile")
               or md_flat.get("metadata.defaults.profile_id"))
    view = metadata_view(md_flat)
    prof = parse_profile(view["profiles"][f"profile.{prof_id}"])

    keys = _file_time_keys(md_flat, cfg)
    piece_ns = TOB1_PIECE_SECONDS * 10**9
    chunk_ns = CHUNK_SECONDS * 10**9
    lo = int(slot_start) * 10**9 + _tob1_epoch_shift(keys) * 10**9   # naive clock
    hi = lo + piece_ns
    # The fields the profile keeps, by position: every one but IGNORE and the
    # time stamps (which become the chunk cut, as a TOB1's SECONDS do).
    kept = [(i, c) for i, c in enumerate(prof["columns_raw"])
            if c.upper() != PROFILE_IGNORE_TOKEN and not c.startswith("TIMESTAMP@")]
    frame, ns = multiday_text.read_window(
        path, sc, lo, hi, [i for i, _c in kept], missing_value_tokens(cfg),
        prof["decimal"])
    if keys.reference == "end":
        mask = (ns > lo) & (ns <= hi)
        rel = ns[mask] - lo - 1
    else:
        mask = (ns >= lo) & (ns < hi)
        rel = ns[mask] - lo
    if not mask.any():
        raise ValueError(
            f"No samples in the piece at {slot_start} of {path.name} (gap in file)")
    sliced = frame.loc[mask, [i for i, _c in kept]].reset_index(drop=True)
    sliced.columns = range(len(kept))
    chunk_rows = np.bincount(rel // chunk_ns,
                             minlength=TOB1_PIECE_SECONDS // CHUNK_SECONDS).tolist()
    while chunk_rows and chunk_rows[-1] == 0:
        chunk_rows.pop()

    kept_vids = [c for _i, c in kept]
    reduced = dict(prof, vids=kept_vids, columns_raw=kept_vids,
                   ignore_positions=[], expected_cols=len(kept_vids))
    _coerce_numeric_columns(sliced, reduced, path)
    _md_unused, d, _orig = apply_profile_to_frame(sliced, cfg, view, reduced)
    harmonize_units_on_ingest_from_metadata(cfg, d, view["vids"], prof["vids"],
                                            ini_path=cfg.get("__ini_path__", ""))
    d.attrs["_chunk_rows"] = chunk_rows
    return d


def _read_dat_raw(path: Path, cfg: dict, md_index: dict,
                  md_flat: dict, md: dict) -> pd.DataFrame:
    """Dispatcher for ``.dat``: Campbell TOB1 and TOB3 binaries and plain
    delimited text share the extension, so the first bytes decide."""
    from fluxit import tob1, tob3
    if tob1.is_tob1(path):
        return _read_tob1_raw(path, cfg, md_index, md_flat, md)
    if tob3.is_tob3(path):
        return _read_tob3_raw(path, cfg, md_index, md_flat, md)
    return _read_text_raw(path, cfg, md_index, md_flat, md)


# Reader registry: extension → callable(path, cfg, md_index, md_flat, md) -> DataFrame
_READERS: dict[str, Any] = {
    ".dat": _read_dat_raw,
    ".csv": _read_text_raw,
    ".txt": _read_text_raw,
    ".ghg": _read_ghg_archive,
    ".tar": _read_bundle_raw,
}


def register_reader(extension: str, reader_func) -> None:
    """Register a reader for a file extension (e.g., '.ghg')."""
    _READERS[extension.lower()] = reader_func


def _get_reader(path: Path):
    """Get the reader registered for a file's extension.

    Refuses an unregistered extension rather than assuming delimited text:
    handing a binary logger file to the CSV reader fails with an error about
    parsing rather than about the format, or worse, parses. ``register_reader``
    exists precisely so this map is the authority.
    """
    ext = path.suffix.lower()
    reader = _READERS.get(ext)
    if reader is None:
        raise ValueError(
            f"no reader registered for '{ext}' files ({path.name}). "
            f"Registered: {', '.join(sorted(_READERS))}. Use "
            "fluxit.onboard.register_reader to add one.")
    return reader






def _onboard_one_file(args):
    """Read one raw file and hand back the frame the store will hold.

    Onboarding is a formatting step: read, apply VID naming, harmonize units
    and calibrations, and stop. Everything derived from the data -- summary
    statistics, spectra, cospectra -- is the reduction's job (``fluxit.reduce``)
    and is computed from the store, not from the raw file, so the store can be
    re-reduced without touching raw data again.

    Top-level function for ProcessPoolExecutor compatibility.

    Parameters
    ----------
    args : tuple
        ``(path, ts_utc, file_hash, date_str, cfg, md_index)``;
        ``file_hash`` is None for a file new to the store, hashed here.

    Returns
    -------
    dict with keys ``df``, ``filename``, ``file_hash``, ``ts_utc``,
    ``date_str``, ``columns``, or ``error`` if the read failed.
    """
    p, ts_utc, h, date_str, cfg, md_index = args
    try:
        md_flat, md = assemble_metadata(md_index, ts_utc)
        # Multi-period formats (TOB1) slice their frame per piece; every
        # reader may know which piece it is serving.
        md["_piece_epoch_utc"] = int(ts_utc)
        reader = _get_reader(p)
        d = reader(p, cfg, md_index, md_flat, md)
        # Where the file's samples go on the store's grid. A reader that
        # knows each sample's time has said so; otherwise by row count from
        # the file's start, never past the end of the file's own period.
        chunk_rows = d.attrs.get("_chunk_rows")
        if chunk_rows is None or sum(chunk_rows) != len(d):
            keys = _file_time_keys(md_flat, cfg)
            chunk_rows = chunk_layout(
                ts_utc, len(d), _sampling_frequency_of(md, cfg),
                file_period_end_utc(ts_utc, keys))

        return {
            'df': d,
            'filename': p.name,
            # A file new to the store comes without its hash (the scan needs
            # none to call it new) and is hashed here, beside its read.
            'file_hash': h if h is not None else fast_file_hash(p),
            'ts_utc': ts_utc,
            'date_str': date_str,
            'columns': set(d.columns),
            'chunk_rows': chunk_rows,
            # A text file cut short and padded with NUL: what the reader kept,
            # for its note. Taken off the frame, which the store writes.
            'nul_padding': d.attrs.pop(NUL_PADDING_ATTR, None),
        }
    except Exception as e:
        return {'error': str(e), 'filename': p.name}


#: Sampling frequencies already resolved in this process, so a disagreement
#: between the metadata and ``raw.sample_hz`` is reported once, not per file.
_FS_RESOLVED: dict = {}


def _sampling_frequency_of(md: dict, cfg: dict) -> float:
    key = (resolve_sampling_frequency(md), cfg.get("raw.sample_hz"))
    if key not in _FS_RESOLVED:
        _FS_RESOLVED[key] = resolve_onboard_sampling_frequency(md, cfg)
    return _FS_RESOLVED[key]


def _predict_store_columns(md_index: dict, timestamps: list[int]) -> set[str]:
    """Union of store columns the given slots' profiles will produce.

    Resolved without reading any file, through the same rule the loader
    applies (``io.profile_stored_columns``), so onboarding can pad every day
    to the final schema no matter which worker writes it. Profiles only
    change at metadata change points, so this resolves once per distinct
    change interval rather than once per slot.
    """
    import bisect
    # Change-log and override transitions both: an override that switches
    # the profile changes the columns as surely as a change row does.
    times = timeline_state_times(md_index)
    intervals: dict[int, int] = {}   # interval index -> representative ts
    for ts in timestamps:
        intervals.setdefault(bisect.bisect_right(times, ts), ts)

    predicted: set[str] = set()
    for ts in intervals.values():
        md_flat, _md = assemble_metadata(md_index, ts)
        prof_id = (md_flat.get("profile_id")
                   or md_flat.get("metadata.active_profile")
                   or md_flat.get("metadata.defaults.profile_id"))
        if not prof_id:
            continue   # the per-file read will fail with the real error
        prof_sec = metadata_view(md_flat)["profiles"].get(f"profile.{prof_id}")
        if not prof_sec:
            continue
        predicted.update(profile_stored_columns(parse_profile(prof_sec)["vids"]))
    return predicted


def _onboard_one_day(args):
    """Read one day's raw files, merge with what the store already holds for
    that day, and write the daily parquet — all in the worker.

    The write used to happen on a single parent-side thread, which was the
    measured onboarding bottleneck: reading parallelises at ~4.4× on 8
    workers, and the serial writer gave most of it back (docs/evidence/2026-09-06-performance-notes.md
    §"Onboarding"). A day is one file on disk and is dispatched at most once
    per run, so this worker is the sole writer of its path.

    The manifest stays parent-owned: the worker loads the on-disk manifest
    (read-only, for ``merge_day``), returns slot entries with
    ``column_set=-1`` plus each new slot's actual column list, and the parent
    interns those into *its* manifest. ``schema`` is the precomputed
    store-wide column union; a reader that produces a column the profile did
    not predict widens its own day rather than losing data, and the parent
    trues the manifest schema up from the actual columns afterwards.

    Top-level function for ProcessPoolExecutor compatibility.
    """
    date_str, items, store_root, schema, cfg, md_index = args[:6]
    progress_queue = args[6] if len(args) > 6 else None
    frames: list[pd.DataFrame] = []
    new_entries: list[FileEntry] = []
    new_columns: dict[int, list[str]] = {}
    onboarded: dict[str, str] = {}
    errors: list[tuple[str, str]] = []
    padded: dict[str, dict] = {}

    for p, ts_utc, h in items:
        res = _onboard_one_file((p, ts_utc, h, date_str, cfg, md_index))
        if progress_queue is not None:
            progress_queue.put(p.name)
        if 'error' in res:
            errors.append((res['filename'], res['error']))
            continue
        if res['nul_padding'] is not None:
            padded[res['filename']] = res['nul_padding']
        d = res['df']
        new_entries.append(FileEntry(
            timestamp=res['ts_utc'], date_str=date_str,
            row_group=-1, n_rows=len(d),
            source_file=res['filename'], column_set=-1,
            chunk_rows=res['chunk_rows']))
        frames.append(d)
        new_columns[res['ts_utc']] = sorted(res['columns'])
        onboarded[res['filename']] = res['file_hash']

    if not frames:
        return {'date_str': date_str, 'entries': [], 'new_columns': {},
                'onboarded': {}, 'errors': errors, 'n_files': len(items),
                'nul_padded': {}}

    store = Store(Path(store_root))    # loads the on-disk manifest lazily
    merged_frames, entries = store.merge_day(date_str, frames, new_entries)
    actual = set().union(*(set(f.columns) for f in merged_frames))
    day_schema = sorted(set(schema) | actual)
    padded_frames = [Store.pad_to_schema(f, day_schema) for f in merged_frames]
    store.write_daily_parquet(date_str, padded_frames, [e.chunk_rows for e in entries])
    return {'date_str': date_str, 'entries': entries, 'new_columns': new_columns,
            'onboarded': onboarded, 'errors': errors, 'n_files': len(items),
            'nul_padded': padded}


# ──────────────────────────────────────────────────────────────────────
# Metadata timeline
# ──────────────────────────────────────────────────────────────────────

def materialize_metadata_timeline(md_index: dict,
                                  timestamps: list[int]) -> pd.DataFrame:
    """Build a dense metadata timeline: one row per raw file.

    Every row carries every resolved key, whether or not anything changed
    since the previous file; ``SlotMetadata`` collapses the rows back to
    their distinct states when the store is read.

    Parameters
    ----------
    md_index : dict
        Metadata index from ``build_md_index()``.
    timestamps : list of int
        UTC epoch timestamps, one per raw file (one per piece of a TOB1
        file).

    Returns
    -------
    DataFrame with ``timestamp_utc`` column + all metadata keys as columns.

    The timestamps are resolved in time order by ``md_effective_resolver``,
    which hands back the same dict for consecutive timestamps in one state,
    so a site-year of a handful of states builds a handful of rows and
    repeats them, rather than resolving and typing every key of every file.
    The frame equals the one built row by row from ``assemble_metadata``:
    the columns appear in the same order (the union of the states' keys in
    order of first appearance), and a column's dtype is inferred from the
    same set of values, repeated or not.
    """
    stamps = sorted(set(timestamps))
    if not stamps:
        return pd.DataFrame()

    state_at = md_effective_resolver(md_index)
    states: list[dict] = []
    which: list[int] = []
    for ts in stamps:
        state = state_at(ts)
        if not states or state is not states[-1]:
            states.append(state)
        which.append(len(states) - 1)

    df = pd.DataFrame(states).iloc[which].reset_index(drop=True)
    # A key of that name, were there one, was overwritten by the timestamp.
    df = df.drop(columns="timestamp_utc", errors="ignore")
    df.insert(0, "timestamp_utc", stamps)
    return df




# Stands in for a metadata value that is absent on one side of a comparison.
# A real value equal to this string would mask a change in that one key; the
# alternative -- a control character -- cannot be written into a source file.
_ABSENT = "<absent>"


def _timeline_signatures(df: pd.DataFrame) -> dict[int, str]:
    """One comparable signature per timestamp, over every metadata column."""
    if df is None or df.empty or "timestamp_utc" not in df.columns:
        return {}
    cols = sorted(c for c in df.columns if c != "timestamp_utc")
    if not cols:
        return {int(t): "" for t in df["timestamp_utc"]}
    # ``astype(str)`` preserves NA as a float under pandas 3, which then fails
    # to join; ``astype("string")`` gives a proper string dtype whose NA can be
    # filled with a marker no real value collides with.
    # The columns are joined a whole column at a time, with the separator
    # a row-wise ``"\x1f".join`` puts between them: each row gets the same
    # string, without a Python call per row.
    text = df[cols].astype("string").fillna(_ABSENT)
    body = text.iloc[:, 0]
    for j in range(1, text.shape[1]):
        body = body + "\x1f" + text.iloc[:, j]
    return {int(t): str(sig) for t, sig in zip(df["timestamp_utc"], body)}


def detect_metadata_drift(store: Store, md_index: dict
                          ) -> tuple[set[int], pd.DataFrame]:
    """Timestamps whose resolved metadata no longer matches the store's.

    Raw files are skipped on re-onboard when their content hash is unchanged,
    which is right as far as it goes: the *data* has not moved. But what the
    store holds is not the raw file — it is the raw file interpreted through
    the metadata, with units harmonized, calibrations applied and columns named
    from the acquisition profile. Edit the metadata and every unchanged file
    still needs re-reading, or the store silently keeps values derived under
    metadata that no longer exists anywhere.

    Rather than invalidate the whole store whenever the metadata INI's hash
    moves — a one-line edit to a comment, or to a date outside the record,
    would cost a full re-onboard — the *resolved* timeline is recomputed and
    compared row by row. The store already materializes exactly that, one row
    per raw file with every metadata key on it, so the comparison is exact and
    names precisely the files whose interpretation changed.

    A column appearing or disappearing counts as drift for every row: the
    signature is taken over the union of both column sets, with an absent
    column reading as ``_ABSENT`` on the side that lacks it.

    Returns the drifted timestamps and the freshly resolved timeline for the
    files already in the store, so the caller can write it back rather than
    resolve every file a second time.
    """
    empty = pd.DataFrame()
    stored = store.read_metadata_timeline()
    if stored is None or stored.empty:
        return set(), empty

    timestamps = [int(t) for t in stored["timestamp_utc"].tolist()]
    current = materialize_metadata_timeline(md_index, timestamps)
    if current.empty:
        return set(), empty

    # Compare over the union of columns so that gaining or losing a metadata
    # key registers, rather than being silently excluded from the comparison.
    all_cols = sorted(set(stored.columns) | set(current.columns))
    stored_aligned = stored.reindex(columns=all_cols)
    current_aligned = current.reindex(columns=all_cols)

    old_sig = _timeline_signatures(stored_aligned)
    new_sig = _timeline_signatures(current_aligned)
    drift = {ts for ts, sig in new_sig.items() if old_sig.get(ts) != sig}
    if drift:
        logger.info("Metadata changed for %d of %d already-onboarded file(s); "
                    "they will be re-onboarded.", len(drift), len(new_sig))
    return drift, current


def _is_text_raw(p: Path) -> bool:
    """Whether onboarding reads ``p`` as delimited text (a ``.dat`` that is
    neither TOB1 nor TOB3 included)."""
    suffix = p.suffix.lower()
    if suffix == ".dat":
        from fluxit import tob1, tob3
        return not (tob1.is_tob1(p) or tob3.is_tob3(p))
    return suffix in multiday_text.TEXT_SUFFIXES


def _onboarded_nul_padded(m, raw_files: list[str]) -> list[str]:
    """The names of the store's onboarded text raw files that hold a NUL
    byte: what recipe 1 read up to the NUL with the cut-off line as a row
    (or refused, but then the file is not in the store)."""
    found = []
    for f in raw_files:
        p = Path(f)
        if (p.name in m.onboarded_files and _is_text_raw(p)
                and nul_padding_start(p) is not None):
            found.append(p.name)
    return sorted(found)


def rebuild_if_recipe_changed(store: Store, md_index: dict,
                              raw_files: list[str] | None = None) -> bool:
    """Empty a store onboarded under an older recipe so it is rebuilt.

    ``store.ONBOARD_RECIPE_VERSION`` moves when onboarding would place an
    unchanged file at a different slot, or read it differently. Re-onboarding
    cannot repair such a store: its files are skipped by content hash, and a
    file placed at a new slot would leave its old slot behind. So its EC and
    biomet data, reduction, assessments and metadata timeline are removed and
    the raw files are onboarded again.

    Only a store the change touches is rebuilt; any other is stamped with the
    current recipe. Recipe 1 placed and read each file with the metadata of
    its own slot: metadata with a single state places and reads every file
    alike under either. Recipe 2 reads a text file padded with NUL bytes up
    to its last complete line: a store none of whose onboarded text files
    (among ``raw_files``, the paths under the raw sources) holds a NUL reads
    alike under either. Returns whether anything was removed.
    """
    import shutil
    from fluxit.store import ONBOARD_RECIPE_VERSION, close_open_handles

    m = store.manifest
    if m.onboard_recipe == ONBOARD_RECIPE_VERSION:
        return False
    holds_data = bool(m.file_index or m.onboarded_files or m.biomet_files)
    why = None
    if holds_data and m.onboard_recipe < 1 and timeline_state_times(md_index):
        why = ("placed every file in time with the base metadata state's UTC "
               "offset and read it with the base INI's profiles, while this "
               "metadata changes over the record")
    elif holds_data and m.onboard_recipe < 2:
        padded = _onboarded_nul_padded(m, raw_files or [])
        if padded:
            why = (f"read {len(padded)} text file(s) padded with NUL bytes up "
                   "to the first NUL, a line the padding cut off included, "
                   f"as samples ({_examples(padded)})")
    removed = why is not None
    if removed:
        logger.warning(
            "This store was onboarded by an older recipe (%d; this build is %d), "
            "which %s. Its data, reduction, assessments and metadata timeline "
            "are removed and rebuilt from the raw files.",
            m.onboard_recipe, ONBOARD_RECIPE_VERSION, why)
        close_open_handles()
        for d in (store.data_dir, store.reduction_root, store.assessment_dir,
                  store.biomet_data_dir):
            if d.exists():
                shutil.rmtree(d)
        if store.metadata_timeline_path.exists():
            store.metadata_timeline_path.unlink()
        store.data_dir.mkdir(parents=True, exist_ok=True)
        store.biomet_data_dir.mkdir(parents=True, exist_ok=True)
        m.onboarded_files = {}
        m.column_schema = []
        m.column_sets = []
        m.file_index = []
        m.reductions = {}
        m.biomet_files = {}
        m.biomet_column_schema = []
        m.biomet_months = []
        m.biomet_units = {}
        m.biomet_metadata = ""
    m.onboard_recipe = ONBOARD_RECIPE_VERSION
    store.save_manifest()
    return removed


def resolve_onboard_sampling_frequency(md: dict, cfg: dict) -> float:
    """Resolve the acquisition sampling frequency [Hz] for onboarding.

    Sampling frequency is a property of the acquisition system, so it is read
    from the metadata (``[Site] sampling_frequency``), which wins. The project
    key ``raw.sample_hz`` is honoured only as a fallback when the metadata omits
    it. If neither is present the frequency is unknown and every stored
    frequency bin would be wrong — so this raises rather than silently
    defaulting. (The old ``or 20`` default is exactly what let a 10 Hz site be
    processed as if it were 20 Hz, fabricating the top third of its spectrum.)
    """
    fs_meta = resolve_sampling_frequency(md)
    override = cfg.get("raw.sample_hz")
    fs_cfg = None
    if override is not None:
        try:
            v = float(override)
            if v > 0:
                fs_cfg = v
        except (TypeError, ValueError):
            fs_cfg = None

    if fs_meta and fs_meta > 0:
        if fs_cfg is not None and abs(fs_cfg - fs_meta) / fs_meta > 0.01:
            logger.warning(
                "raw.sample_hz=%.4g disagrees with metadata "
                "sampling_frequency=%.4g Hz; metadata wins.", fs_cfg, fs_meta)
        return float(fs_meta)

    if fs_cfg is not None:
        logger.warning(
            "sampling_frequency absent from metadata; falling back to "
            "raw.sample_hz=%.4g Hz. Prefer [Site] sampling_frequency in the "
            "metadata file.", fs_cfg)
        return fs_cfg

    raise ValueError(
        "Sampling frequency is undefined: set [Site] sampling_frequency in the "
        "metadata (preferred) or raw.sample_hz in the project settings. It sets "
        "every frequency in the spectra and must not be guessed.")


def _warn_if_sampling_frequency_mismatches_data(
        fs: float, nrows: int, file_seconds: float) -> None:
    """Cross-check the declared sampling frequency against the data's own row
    count (``nrows / file_seconds ≈ fs``), the file duration being the
    metadata's (a piece's length, for a multi-period binary).

    A clean factor-of-two error (a 10 Hz site declared as 20 Hz, or vice-versa)
    shows up here immediately; genuine record gaps only shave a few percent, so
    a generous 15 % tolerance keeps this quiet on healthy files. Warn-only — the
    declared value is still used.
    """
    if not (fs and fs > 0 and nrows > 0 and file_seconds > 0):
        return
    implied = nrows / float(file_seconds)
    if abs(implied - fs) / fs > 0.15:
        logger.warning(
            "Declared sampling_frequency=%.4g Hz disagrees with the data: the "
            "first file has %d rows over %.0f s, implying %.4g Hz. Check [Site] "
            "sampling_frequency — every stored frequency bin depends on it.",
            fs, nrows, file_seconds, implied)


def onboarding_period(cfg: dict):
    """``[onboarding] start_date`` .. ``end_date`` (``[project]``'s as the
    fallback) as naive local-standard datetimes, None where unset."""
    from datetime import datetime as _dt
    start_date_str = cfg.get("onboarding.start_date") or cfg.get("project.start_date")
    end_date_str = cfg.get("onboarding.end_date") or cfg.get("project.end_date")
    start_local = (_dt.fromisoformat(start_date_str.replace("T", " ").split("+")[0])
                   if start_date_str else None)
    end_local = (_dt.fromisoformat(end_date_str.replace("T", " ").split("+")[0])
                 if end_date_str else None)
    return start_local, end_local


def onboarding_window(cfg: dict, clock: FileClock):
    """The onboarding period as a predicate ``in_window(ts_utc, seconds=None)``:
    whether a thing placed at ``ts_utc`` and lasting ``seconds`` (the file
    duration of its metadata state unless said otherwise) lies within
    ``[onboarding] start_date`` .. ``end_date`` (``[project]``'s as the
    fallback). The dates are local standard time, and each slot is compared
    in the local time of its own state. Without dates everything is in.

    Shared by the EC stream and the biomet archives (onboard_biomet), so a
    period set once bounds what either stream reads: the biomet stream used
    to hash and read every archive of the folder whatever the period
    (REPORT-001, finding 11).
    """
    from datetime import datetime as _dt, timedelta
    start_local, end_local = onboarding_period(cfg)

    def in_window(ts_utc: int, seconds: int | None = None) -> bool:
        if start_local is None and end_local is None:
            return True
        if seconds is None:
            seconds = clock.keys_at(ts_utc).file_seconds
        offset = clock.keys_at(ts_utc).utc_offset
        slot_local = (_dt.fromtimestamp(ts_utc, tz=timezone.utc).replace(tzinfo=None)
                      + offset)
        if start_local is not None and slot_local < start_local:
            return False
        return not (end_local is not None and
                    slot_local + timedelta(seconds=seconds) > end_local)

    return in_window


def _note(level: str, *, code: str, subject: str, message: str,
          values: dict) -> Note:
    return Note(level=level, code=code, subject=subject, message=message,
                source="onboard", values=values)


def _local_standard(ts_utc: int, clock: FileClock) -> datetime:
    """A UTC epoch as naive local standard time, in the offset of the state
    in force at it -- the time the onboarding period is compared in."""
    return (datetime.fromtimestamp(ts_utc, tz=UTC).replace(tzinfo=None)
            + clock.keys_at(ts_utc).utc_offset)


def outside_period_note(outside: list[tuple[int, str]], cfg: dict,
                        clock: FileClock) -> Note | None:
    """The raw files onboarding left out because they fall outside the
    period (``[onboarding] start_date`` .. ``end_date``), as one note
    (``files-outside-period``, :data:`fluxit.notes.NOTE_VALUES`); None when
    it left none out. ``outside`` holds each such file's start (UTC epoch)
    and name. A file placed by its own stamps counts when none of its pieces
    is inside the period."""
    if not outside:
        return None
    start, end = onboarding_period(cfg)
    first, last = min(outside), max(outside)
    first_time = _local_standard(first[0], clock)
    last_time = _local_standard(last[0], clock)

    def _text(t: datetime | None) -> str:
        return t.isoformat(sep=" ", timespec="minutes") if t else "open"

    message = (f"{len(outside)} raw file(s) fall outside the onboarding period "
               f"{_text(start)} .. {_text(end)} (local standard time) and were "
               f"not onboarded: the first {first[1]} ({_text(first_time)}), "
               f"the last {last[1]} ({_text(last_time)}).")
    return _note("info", code="files-outside-period", subject="onboarding",
                 message=message,
                 values={"count": len(outside),
                         "start": start.isoformat() if start else None,
                         "end": end.isoformat() if end else None,
                         "first_file": first[1],
                         "first_time": first_time.isoformat(),
                         "last_file": last[1],
                         "last_time": last_time.isoformat()})


def skip_note(level: str, names: list[str], *, code: str, message: str,
              subject: str = "onboarding", **values) -> Note | None:
    """One kind of file onboarding left out, as one note: ``level`` warning
    for files it could not read, info for files it left out on purpose;
    ``message`` its sentence; ``subject`` ``onboarding`` for the EC stream,
    ``biomet`` for the biomet one. Its values
    (:data:`fluxit.notes.NOTE_VALUES`) are the ``count`` of distinct files
    and ``files``, the first :data:`~fluxit.notes.SKIP_NOTE_FILES` of their
    names in name order, then ``values``. None when ``names`` is empty."""
    if not names:
        return None
    first = sorted(set(names))[:SKIP_NOTE_FILES]
    return Note(level=level, code=code, subject=subject,
                message=message, source="onboard",
                values={"count": len(set(names)), "files": first, **values})


def _pieces_outside_note(partial: list[tuple[str, int]], cfg: dict) -> Note | None:
    """The files placed by their own stamps that lie partly inside the
    period, as one note (``pieces-outside-period``): ``partial`` holds each
    one's name and how many of its pieces lie outside. A file wholly outside
    is :func:`outside_period_note`'s."""
    if not partial:
        return None
    start, end = onboarding_period(cfg)
    names = [n for n, _ in partial]
    pieces = sum(k for _, k in partial)

    def _text(t: datetime | None) -> str:
        return t.isoformat(sep=" ", timespec="minutes") if t else "open"

    return skip_note(
        "info", names, code="pieces-outside-period",
        message=(f"{pieces} piece(s) of {len(set(names))} file(s) placed by their "
                 "own stamps fall outside the onboarding period "
                 f"{_text(start)} .. {_text(end)} (local standard time) and were "
                 f"not onboarded; the rest of each file was: {_examples(names)}."),
        pieces=pieces,
        start=start.isoformat() if start else None,
        end=end.isoformat() if end else None)


def _examples(names: list[str]) -> str:
    """The first names a skip note lists, for its sentence."""
    first = sorted(set(names))[:SKIP_NOTE_FILES]
    more = ", ..." if len(set(names)) > len(first) else ""
    return ", ".join(first) + more


def nul_padded_note(name: str, cut: dict) -> Note:
    """One text file the reader found cut short and padded with NUL bytes,
    as a note (``file-nul-padded``): its ``file`` name, the ``rows`` read
    from it, the ``padding_byte`` where the padding starts and the file's
    ``size`` in bytes (``cut`` is the reader's
    :data:`fluxit.io.NUL_PADDING_ATTR`)."""
    return _note(
        "warning", code="file-nul-padded", subject="onboarding",
        message=(f"{name} is cut short and padded with NUL bytes from byte "
                 f"{cut['padding_byte']} of {cut['size']}: the {cut['rows']} "
                 "complete row(s) before the padding were onboarded."),
        values={"file": name, "rows": int(cut["rows"]),
                "padding_byte": int(cut["padding_byte"]), "size": int(cut["size"])})


def _padded_notes(store: Store, padded: dict[str, dict],
                  reread: set[str]) -> list[dict]:
    """The ``file-nul-padded`` notes of the store's files, by file name: one
    for each file this run read padded (``padded``), and the earlier run's
    for each file still onboarded that this run did not read (``reread``),
    since its rows in the store are still the ones that note describes."""
    kept = {n["values"]["file"]: n for n in store.manifest.onboard_notes
            if n.get("code") == "file-nul-padded"
            and n["values"].get("file") not in reread
            and n["values"].get("file") in store.manifest.onboarded_files}
    kept.update({name: nul_padded_note(name, cut).to_dict()
                 for name, cut in padded.items()})
    return [kept[name] for name in sorted(kept)]


class _BelowErrorFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.ERROR


@contextlib.contextmanager
def _reader_warnings_muted():
    """The ``fluxit`` logger's warnings and info dropped for the duration: a
    file read twice warns once."""
    f = _BelowErrorFilter()
    logger.addFilter(f)
    try:
        yield
    finally:
        logger.removeFilter(f)


def _keep_onboard_notes(store: Store, clock: FileClock,
                        skipped: list[Note | None],
                        padded: dict[str, dict] | None = None,
                        reread: set[str] = frozenset()) -> bool:
    """Put what placing the files assumed (``FileClock.assumption_notes``)
    and what onboarding left out (:func:`outside_period_note`,
    :func:`skip_note`) in the manifest's ``onboard_notes``, where a caller
    reading the store finds them; True when that changed them. They describe
    the latest onboarding: a run that leaves no file out drops an earlier
    run's note. The files read short for NUL padding
    (:func:`nul_padded_note`) describe the store instead: ``padded`` holds
    this run's, by name, and an earlier note stays for as long as its file
    is in the store and not read again (``reread``). Biomet onboarding's
    notes (:data:`fluxit.notes.BIOMET_ONBOARD_CODES`) are kept as they are."""
    notes = [n.to_dict() for n in clock.assumption_notes()]
    notes += [n.to_dict() for n in skipped if n is not None]
    notes += _padded_notes(store, padded or {}, reread)
    notes += [n for n in store.manifest.onboard_notes
              if n.get("code") in BIOMET_ONBOARD_CODES]
    if store.manifest.onboard_notes == notes:
        return False
    store.manifest.onboard_notes = notes
    return True


#: Threads that hash the files already in the store, at most: the hash is
#: read-bound (hashlib and file reads release the GIL), and more threads than
#: this only queue on the disk.
_HASH_THREADS = 8


def _hash_known_files(files, already: dict[str, str], cfg: dict) -> dict[str, str]:
    """The hash of every listed file the store already holds, by name, taken
    on up to ``runtime.num_workers`` threads (at most :data:`_HASH_THREADS`).

    Only these are hashed before anything is read: a file's hash tells
    whether a file the store holds has changed, and a file it does not hold
    is new whatever its hash. Each is the same ``fast_file_hash`` the loop
    took one at a time."""
    paths = [Path(f) for f in files if Path(f).name in already]
    if not paths:
        return {}
    from fluxit.config import _max_supported_workers
    n = min(int(cfg.get("runtime.num_workers") or _DEFAULT_ONBOARD_WORKERS),
            _max_supported_workers(), _HASH_THREADS, len(paths))
    if n <= 1:
        return {p.name: fast_file_hash(p) for p in paths}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n) as pool:
        return dict(zip((p.name for p in paths), pool.map(fast_file_hash, paths)))


def onboard(cfg: dict, md_index: dict, syscfg: SysCfg,
            store: Store) -> Store:
    """Onboard raw files into the store.

    Reads raw files, harmonizes data, writes daily parquets, and
    materializes the metadata timeline.

    Parameters
    ----------
    cfg : dict
        Project configuration (flat).
    md_index : dict
        Metadata index from ``build_md_index()``.
    syscfg : SysCfg
        System configuration.
    store : Store
        Target store (already created/opened).

    Returns
    -------
    The updated Store.
    """
    # Every file is placed in time by the metadata state in force at its own
    # time (timeline.FileClock): UTC offset, timestamp convention, start/end
    # reference and file-name template. They used to be resolved once, from
    # the base state, for every file.
    clock = FileClock.from_index(md_index, cfg)
    if not clock.templates:
        raise SettingRefusal("file_name_template missing in project config or metadata.")

    # Scan raw files: every entry of io.raw_data_dir, folders walked
    # recursively. The store knows a file by its bare name, so two files
    # read under one name are refused here, before anything is hashed.
    sources = sources_of(syscfg)
    off_pattern: list[str] = []
    files = find_source_files(sources, glob_pattern=syscfg.glob_pattern,
                              left_out=off_pattern)
    off_names = [Path(f).name for f in off_pattern]
    pattern_note = skip_note(
        "info", off_names, code="files-outside-pattern",
        message=(f"{len(off_names)} file(s) under the raw sources do not match "
                 f"the pattern '{syscfg.glob_pattern}' and were not read, e.g. "
                 f"{_examples(off_names)}."),
        pattern=syscfg.glob_pattern)
    if pattern_note is not None:
        logger.info("%s", pattern_note.message)
    if not files:
        logger.info("No raw files found in %s", describe_sources(sources))
        # What the pattern left out is the whole story of such a run.
        if _keep_onboard_notes(store, clock, [pattern_note]):
            store.save_manifest()
        return store
    check_raw_name_collisions(files, clock)

    # Check which files are already onboarded, and which of those were
    # onboarded under metadata that has since changed.
    already = store.onboarded_files()
    drifted, resolved_timeline = detect_metadata_drift(store, md_index)
    # Hashing is what the check costs (2,920 files of 3 MB: 25 s, one after
    # another): a file already in the store is hashed to tell whether it
    # changed, and those are hashed together, on threads, here. A file new
    # to the store needs no hash to be new; the worker that reads it hashes it.
    known_hashes = _hash_known_files(files, already, cfg)

    # The time keys are resolved once per metadata state, in FileClock, not
    # per file: a UTC offset inferred from lat/lon builds a TimezoneFinder and
    # warns, which per file cost minutes and thousands of log lines.
    in_window = onboarding_window(cfg, clock)

    # Parse timestamps and filter. The timestamp is resolved before the
    # already-onboarded check because that check now needs it: a file can be
    # byte-identical and still need re-reading, if the metadata it is
    # interpreted through has changed.
    # (path, ts_utc, file_hash); the hash is None for a file new to the store,
    # which the worker that reads it hashes.
    file_entries: list[tuple[Path, int, str | None]] = []
    n_unchanged = 0
    n_changed = 0
    n_restated = 0
    unmatched: list[str] = []
    ignored: list[str] = []
    # (start as UTC epoch, name) of every raw file left out because it lies
    # outside the onboarding period, for its note and log line.
    outside: list[tuple[int, str]] = []
    # The other files left out, each kind for its note: a file placed by its
    # own stamps whose slots cannot be read, text of several days no profile
    # reads by its stamps, and (name, pieces left out) of a file placed by its
    # own stamps that lies partly outside the period.
    unenumerable: list[str] = []
    undeclared: list[str] = []
    partial: list[tuple[str, int]] = []
    # Text holding several days is placed by its own stamps when a metadata
    # state's profile declares the stamp column; with none declared, no text
    # file is sniffed for it (fluxit.multiday_text).
    stamp_cols = multiday_text.stamp_columns(md_index, clock)
    multiday_paths: list[str] = []
    for f in files:
        p = Path(f)

        # ── Files placed by their own stamps: multi-slot binaries (Campbell
        # TOB1, TOB3, EasyFlux DL bundles), GHG archives of several periods
        # and multi-day delimited text ──
        # One file spans hours to days, so it expands into one worklist entry
        # per slot it covers, with the timestamps taken from the PAYLOAD
        # (a TOB1's two-record peek, a TOB3's frame headers, a bundle's
        # Time_Series table, a GHG member's Date and Time, a text file's
        # stamp column), never the filename.
        # Skip/re-read logic applies at slot granularity: an unchanged file
        # re-reads only drifted slots.
        kind = None
        if p.suffix.lower() in _PAYLOAD_SUFFIXES:
            from fluxit.campbell import placed_by_payload
            kind = placed_by_payload(p)
        text_span = None
        if kind is None and stamp_cols and p.suffix.lower() in multiday_text.TEXT_SUFFIXES:
            text_span = multiday_text.multiday(p, stamp_cols)
            if text_span is not None:
                kind = multiday_text.KIND
                multiday_paths.append(str(p))
        if kind is not None:
            try:
                slot_ts = (multiday_text.piece_starts(p, text_span, clock,
                                                      TOB1_PIECE_SECONDS)
                           if text_span is not None
                           else _PIECE_STARTS[kind](p, clock))
            except Exception as e:
                logger.error("Cannot enumerate slots of %s %s: %s",
                             kind.upper(), p.name, e)
                unenumerable.append(p.name)
                continue
            # Every slot of the file carries the one hash, so it is taken here
            # even for a new file rather than once per slot in the workers.
            h = known_hashes.get(p.name) or fast_file_hash(p)
            changed = p.name in already and already[p.name] != h
            if changed:
                n_changed += 1
            any_inside = False
            n_out = 0
            for ts_utc in slot_ts:
                if not in_window(ts_utc, TOB1_PIECE_SECONDS):
                    n_out += 1
                    continue
                any_inside = True
                if p.name in already and not changed:
                    if ts_utc in drifted:
                        n_restated += 1
                    else:
                        n_unchanged += 1
                        continue
                file_entries.append((p, ts_utc, h))
            if not any_inside and len(slot_ts):
                outside.append((min(slot_ts), p.name))
            elif n_out:
                partial.append((p.name, n_out))
            continue

        # Only raw data of the kind the metadata declares is onboarded, by
        # the rule the pre-flight applies (timeline.declared_raw): an
        # EddyPro .metadata beside the archives, an INI or a biomet CSV is
        # ignored and counted, never warned about.
        if not declared_raw(p, clock):
            ignored.append(p.name)
            continue

        # A name the metadata leaves open (a zone change repeats local times)
        # is decided by the archive's own first sample, where there is one.
        near = None
        if p.suffix.lower() == ".ghg" and not clock.is_decided(p.name):
            near = ghg_payload_start(p)
        placed = clock.place(p.name, near=near)
        if placed is None:
            # Text holding several days that no profile reads by its stamps
            # is refused with that reason, not as a name no template reads.
            why = (multiday_text.undeclared_refusal(p)
                   if p.suffix.lower() in multiday_text.TEXT_SUFFIXES else None)
            if why:
                logger.error("Failed to onboard %s: %s", p.name, why)
                undeclared.append(p.name)
                continue
            unmatched.append(p.name)
            continue
        ts_utc = placed[0]
        # Filter by date range: start_date = start of FIRST slot,
        # end_date = end of LAST slot, so a slot whose end exceeds end_date
        # is excluded.
        if not in_window(ts_utc):
            outside.append((ts_utc, p.name))
            continue

        h = None
        if p.name in already:
            h = known_hashes.get(p.name) or fast_file_hash(p)
            if already[p.name] != h:
                n_changed += 1
                logger.info("File %s changed since last onboard; re-onboarding.",
                            p.name)
            elif ts_utc in drifted:
                n_restated += 1
                logger.debug("File %s is unchanged but its metadata is not; "
                             "re-onboarding.", p.name)
            else:
                n_unchanged += 1
                continue

        file_entries.append((p, ts_utc, h))

    # The store knows a file by its bare name; multi-day text is read
    # whatever its name, so two of them under one name are refused here as
    # check_raw_name_collisions refuses the files a template reads.
    if len(multiday_paths) > 1:
        from fluxit.io import check_name_collisions
        check_name_collisions(multiday_paths)

    if unmatched:
        # A name no template matches used to be skipped at DEBUG, so a
        # template change that altered the names' length dropped every later
        # file without a word.
        logger.warning(
            "%d file(s) match no file_name_template of the metadata and were "
            "not onboarded, e.g. %s. Templates: %s.",
            len(unmatched), ", ".join(unmatched[:3]), ", ".join(clock.templates))
    if ignored:
        logger.info(
            "Ignored %d file(s) under the raw sources: not raw data of the kind "
            "the metadata declares, e.g. %s.", len(ignored), ", ".join(ignored[:3]))
        for name in ignored:
            logger.debug("Ignored %s: not raw data of the kind the metadata "
                         "declares.", name)
    # Files outside the period used to be passed over without a word, so a
    # period that left every file out read as "Nothing to onboard" alone.
    outside_note = outside_period_note(outside, cfg, clock)
    if outside_note is not None:
        logger.info("%s", outside_note.message)
    # Each kind of file left out is one note in the manifest. The ones that
    # had a summary line above keep it; the rest were one error line per file
    # or nothing, and get their note's sentence as a line.
    pieces_note = _pieces_outside_note(partial, cfg)
    if pieces_note is not None:
        logger.info("%s", pieces_note.message)
    skipped = [outside_note,
               pieces_note,
               pattern_note,
               skip_note(
                   "info", ignored, code="files-not-raw",
                   message=(f"{len(ignored)} file(s) under the raw sources are "
                            "not raw data of the kind the metadata declares "
                            f"and were left out, e.g. {_examples(ignored)}.")),
               skip_note(
                   "warning", unmatched, code="files-no-template",
                   message=(f"{len(unmatched)} file(s) match no "
                            "file_name_template of the metadata and were not "
                            f"onboarded, e.g. {_examples(unmatched)}."))]
    for note in (
            skip_note(
                "warning", undeclared, code="files-multiday-undeclared",
                message=(f"{len(undeclared)} text file(s) hold several days but "
                         "no acquisition profile declares their stamp column, "
                         f"so they were not onboarded: {_examples(undeclared)}.")),
            skip_note(
                "warning", unenumerable, code="files-slots-unreadable",
                message=(f"The slots of {len(unenumerable)} file(s) placed by "
                         "their own stamps could not be read, so they were not "
                         f"onboarded: {_examples(unenumerable)}."))):
        if note is not None:
            logger.warning("%s", note.message)
            skipped.append(note)

    if not file_entries:
        logger.info("Nothing to onboard: %d file(s) already in the store and "
                    "unchanged.", n_unchanged)
        # Every file was still placed, so what that assumed is current.
        if _keep_onboard_notes(store, clock, skipped):
            store.save_manifest()
        return store

    n_new = len(file_entries) - n_changed - n_restated
    logger.info("Onboarding %d file(s): %d new, %d changed, %d unchanged but "
                "re-read under new metadata (%d skipped).",
                len(file_entries), n_new, n_changed, n_restated, n_unchanged)

    # Sort by timestamp
    file_entries.sort(key=lambda x: x[1])

    # Group by date
    day_groups: dict[str, list[tuple[Path, int, str | None]]] = defaultdict(list)
    all_timestamps: list[int] = []
    all_columns: set[str] = set(store.manifest.column_schema)

    # Declared sampling frequency. Onboarding no longer computes spectra --
    # that is the reduction's job -- but the declared rate is still checked
    # here, against the first file's row count, because a declared/actual
    # mismatch (e.g. 10 Hz declared as 20) is a property of the incoming data
    # and is far cheaper to surface at read time than to diagnose later from a
    # store that looks fine. Read from the metadata (a property of the
    # acquisition system), not the processing settings; absent → fatal, never
    # a silent default.
    _ref_ts = file_entries[0][1]
    _md_flat_ref, _md_ref = assemble_metadata(md_index, _ref_ts)
    fs = resolve_onboard_sampling_frequency(_md_ref, cfg)
    try:
        _p0 = file_entries[0][0]
        # The file is read again below, where what its reader says is said;
        # here only an error would be news.
        with _reader_warnings_muted():
            _d0 = _get_reader(_p0)(_p0, cfg, md_index, _md_flat_ref, _md_ref)
        # A file cut short says nothing about the rate it was logged at.
        if NUL_PADDING_ATTR not in _d0.attrs:
            _warn_if_sampling_frequency_mismatches_data(
                fs, len(_d0), TOB1_PIECE_SECONDS if _d0.attrs.get("_chunk_rows") is not None
                else _file_time_keys(_md_flat_ref, cfg).file_seconds)
    except Exception as _e:  # cross-check is best-effort; never blocks onboard
        logger.debug("Sampling-frequency data cross-check skipped: %s", _e)

    for p, ts_utc, h in file_entries:
        date_str = datetime.fromtimestamp(ts_utc, tz=UTC).strftime("%Y-%m-%d")
        day_groups[date_str].append((p, ts_utc, h))
        all_timestamps.append(ts_utc)

    # Resolve parallelism
    from fluxit.config import _max_supported_workers
    num_workers = min(int(cfg.get("runtime.num_workers") or _DEFAULT_ONBOARD_WORKERS),
                      _max_supported_workers())

    from concurrent.futures import ProcessPoolExecutor
    from fluxit.run import _init_pool_worker

    # ── Precomputed store-wide schema ──
    # Each worker writes its own day (the parent-side single writer thread was
    # the measured bottleneck — docs/evidence/2026-09-06-performance-notes.md §"Onboarding"), so the
    # final column union must be known BEFORE anything is read. It is
    # predicted from the acquisition profiles through the same rule the
    # loader applies (io.profile_stored_columns). Every day is padded to this
    # one schema — including days whose own profile is narrower, which under
    # the old running-union code stayed narrow on a fresh onboard but were
    # widened on any later partial re-onboard; now the width is uniform
    # either way. Per-slot ``column_set`` still records what each file
    # actually had, so a reduction can tell a real all-NaN column from a
    # padded one.
    predicted = _predict_store_columns(md_index, all_timestamps)
    schema = sorted(all_columns | predicted)

    day_args = [
        (date_str, day_groups[date_str], str(store.root), schema, cfg, md_index)
        for date_str in sorted(day_groups.keys())
    ]

    pool = (ProcessPoolExecutor(max_workers=num_workers,
                                initializer=_init_pool_worker)
            if num_workers > 1 and len(day_args) > 1 else None)
    total_files = len(file_entries)
    files_done = 0
    files_failed = 0
    failed_names: list[str] = []
    # Text files cut short and padded with NUL, by name: what the reader kept.
    nul_padded: dict[str, dict] = {}
    any_day_written = False
    from fluxit.onboard_progress import ReadProgress
    read_progress = ReadProgress(total_files, parallel=pool is not None)
    day_args = [(*args, read_progress.queue) for args in day_args]
    try:
        # pool.map yields in submission (= day) order, so manifest updates —
        # column-set interning above all — happen in a deterministic order
        # regardless of which worker finishes first.
        if pool is not None:
            result_iter = pool.map(_onboard_one_day, day_args)
        else:
            result_iter = map(_onboard_one_day, day_args)

        for day_res in result_iter:
            for fname, msg in day_res['errors']:
                logger.error("Failed to onboard %s: %s", fname, msg)
                files_failed += 1
                failed_names.append(Path(fname).name)
            nul_padded.update(day_res['nul_padded'])
            files_done += day_res['n_files']
            # Hosts (e.g. a UI) scrape this exact format for
            # their progress bars — keep it stable. One line per day now,
            # not one per 20 files.
            logger.info("Progress: onboarded %d / %d files",
                        files_done, total_files)

            if not day_res['entries']:
                continue
            any_day_written = True
            for e in day_res['entries']:
                cols = day_res['new_columns'].get(e.timestamp)
                if cols is not None:
                    all_columns.update(cols)
                    if e.column_set == -1:
                        e.column_set = store.manifest.intern_columns(cols)
            store.replace_day_entries(day_res['date_str'],
                                      day_res['entries'])
            store.manifest.onboarded_files.update(day_res['onboarded'])
    finally:
        if pool is not None:
            pool.shutdown()
        read_progress.close()

    # Every written day was padded to ``schema``, so the manifest must carry
    # those columns even if no file actually produced some of them; if
    # nothing was written, nothing on disk changed and neither should the
    # recorded schema.
    if any_day_written:
        all_columns.update(schema)

    # Sort slot index by timestamp and update schema
    store.manifest.file_index.sort(key=lambda s: s.timestamp)
    store.manifest.column_schema = sorted(all_columns)
    # The summary line below ("Skipped N of M files ...") stays as it was.
    skipped.append(skip_note(
        "warning", failed_names, code="files-read-failed",
        message=(f"{len(set(failed_names))} file(s) could not be read and were "
                 f"not onboarded: {_examples(failed_names)}.")))
    _keep_onboard_notes(store, clock, skipped, nul_padded,
                        {p.name for p, _ts, _h in file_entries})
    store.save_manifest()

    # ── Metadata timeline ──
    # The timeline must describe the metadata every file in the store is
    # currently interpreted under, so it is rebuilt rather than only extended:
    # appending new rows alone would leave drifted files described by the
    # metadata they were *first* onboarded with, and the drift would then be
    # re-detected on every subsequent run, forever.
    #
    # `resolved_timeline` is the current resolution for the files that were
    # already in the store, computed during drift detection above; only
    # genuinely new timestamps have to be resolved here.
    known_ts = (set(resolved_timeline["timestamp_utc"].tolist())
                if not resolved_timeline.empty else set())
    new_ts = [ts for ts in all_timestamps if ts not in known_ts]
    parts = [df for df in (resolved_timeline,
                           materialize_metadata_timeline(md_index, new_ts))
             if not df.empty]
    if parts:
        combined = pd.concat(parts, ignore_index=True)
        combined = (combined.drop_duplicates(subset="timestamp_utc", keep="last")
                            .sort_values("timestamp_utc")
                            .reset_index(drop=True))
        store.write_metadata_timeline(combined)

    if files_failed:
        # Per-file failures were logged at ERROR above; summarize so a
        # partial onboard can't masquerade as a complete one (host UIs
        # scrape this exact line -- keep the format stable).
        logger.warning("Skipped %d of %d files due to onboarding errors.",
                       files_failed, total_files)
    logger.info("Onboarding complete: %d files in store.",
                len(store.manifest.onboarded_files))
    return store

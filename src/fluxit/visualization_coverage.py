"""Read-only, bounded interval availability for the station coverage drawer."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fluxit.store import BIOMET_TS_START, Store, _open_parquet, close_open_handles
from fluxit.variables_taxonomy import get_biomet_var_type, is_biomet_statistic_companion
from fluxit.visualization import _READ_LOCK, UNIT_HALF_HOURS, available_periods, counted
from fluxit.visualization_overview import Map, _grid

# The largest finite value of each floating type. pyarrow starts a chunk's
# min at +max and its max at -max and skips NaN, so a chunk holding only NaN
# and +inf is written with min = +max: a bound that no sample has. Statistics
# at those values decide nothing.
_FLOAT_LIMITS = {"DOUBLE": float(np.finfo(np.float64).max),
                 "FLOAT": float(np.finfo(np.float32).max)}
_INTEGER_TYPES = ("INT32", "INT64", "BOOLEAN")


def read_variable_coverage(store_dir, cancelled=lambda: False, *, progress=None):
    """Percentage of half-hours with any finite value, including empty intervals.

    Native biomet samples are assigned by their recorded start timestamp.
    This is availability, never a valid-sample fraction or a QC score.

    A half-hour is a whole number of store chunks, each one row group of a
    daily parquet. Whether a chunk holds a finite value of a column is read
    from that column chunk's statistics, the null count and min/max in the
    parquet footer (``_chunk_has_finite``); the samples are decoded only for
    the chunks those cannot decide, and only for the undecided columns.

    The store's read lock is held for the manifest and biomet read, then for
    one stored half-hour at a time, so another view's read is never kept
    waiting for the whole record. ``progress(done, total, "half-hours")``
    (``visualization.report_progress``) counts the stored half-hours read;
    the biomet rows, already in memory by then, are not counted.
    """
    try:
        with _READ_LOCK:
            store = Store.open_for_reading(Path(store_dir))
            periods = available_periods(store_dir)
            hf = list(store.manifest.column_schema)
            bio = [c for c in store.manifest.biomet_column_schema
                   if get_biomet_var_type(c) != "unknown" and not is_biomet_statistic_companion(c)]
            frame = store.read_biomet() if bio else pd.DataFrame()
        bt = (pd.to_numeric(frame[BIOMET_TS_START], errors="coerce").to_numpy(float)
              if not frame.empty else np.array([]))
        valid_time = np.isfinite(bt)
        bio_slots = np.floor(bt[valid_time] / 1800).astype(np.int64) * 1800
        bounds = list(periods) + bio_slots.tolist()
        if not bounds:
            return None
        edges, _ = _grid([min(bounds), max(bounds)], limit=720)
        hf_range = None
        if periods:
            hf_edges, _ = _grid(periods, limit=720)
            edges = np.unique(np.r_[edges, hf_edges])
            hf_range = (float(min(periods)), float(max(periods) + 1800))
        counts = np.zeros((len(hf) + len(bio), len(edges) - 1))
        for t in counted(periods, progress, UNIT_HALF_HOURS, len(periods)):
            if cancelled():
                return None
            with _READ_LOCK:
                found = _slot_has_finite(store, t, 1800, hf)
            i = np.searchsorted(edges, t, side="right") - 1
            counts[:len(hf), i] += found
        for j, column in enumerate(bio, len(hf)):
            if cancelled():
                return None
            if column not in frame:
                continue
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)[valid_time]
            occupied = np.unique(bio_slots[np.isfinite(values)])
            bins = np.searchsorted(edges, occupied, side="right") - 1
            np.add.at(counts[j], bins, 1)
        # Last display bin may extend beyond the actual record.
        denominator = np.maximum(1, (np.minimum(edges[1:], max(bounds) + 1800) - edges[:-1]) / 1800)
        values = 100 * counts / denominator
        rows = tuple("High frequency · " + c for c in hf) + tuple("Biomet · " + c for c in bio)
        return Map("Variable availability (UTC)", edges, np.arange(len(rows) + 1),
                   values, "Half-hours with any finite value (%)", rows=rows, levels=(0, 100),
                   default_x_range=hf_range)
    finally:
        with _READ_LOCK:
            close_open_handles()


def _slot_has_finite(store, start_utc, slot_seconds, columns):
    """Per column, whether the slot's stored chunks hold a finite value of it.

    The same answer as testing ``store.read_slot_columns(start_utc,
    slot_seconds, columns)`` for a finite value per column: the same row
    groups (the chunks that start in the slot), a column counted only where a
    daily parquet has it. Statistics answer first; a column still undecided
    after them has its undecided chunks of that day decoded.
    """
    start, end = int(start_utc), int(start_utc) + int(slot_seconds)
    by_day: dict[str, list[int]] = {}
    for entry in store.manifest.files_overlapping(start, end):
        by_day.setdefault(entry.date_str, []).extend(entry.row_groups_between(start, end))
    found = np.zeros(len(columns), dtype=bool)
    for day, groups in by_day.items():
        reader = _open_parquet(store.daily_parquet_path(day))
        if reader is None or not groups:
            continue
        names = set(reader.schema_arrow.names)
        meta = reader.metadata
        leaf = {meta.schema.column(k).path: k for k in range(meta.num_columns)}
        undecided_groups: set[int] = set()
        undecided_columns = []
        for j, column in enumerate(columns):
            if found[j] or column not in names:
                continue
            open_groups = []
            for g in groups:
                rg = meta.row_group(g)
                k = leaf.get(column)
                verdict = None if k is None else _chunk_has_finite(rg.column(k), rg.num_rows)
                if verdict:
                    found[j] = True
                    break
                if verdict is None:
                    open_groups.append(g)
            if not found[j] and open_groups:
                undecided_columns.append(j)
                undecided_groups.update(open_groups)
        if undecided_columns:
            # Every chunk read here is, for each column read, either undecided
            # or known to hold no finite value: reading them together cannot
            # find a value the per-chunk reads would not.
            data = reader.read_row_groups(sorted(undecided_groups),
                                          columns=[columns[j] for j in undecided_columns]).to_pandas()
            for j in undecided_columns:
                found[j] = bool(np.isfinite(pd.to_numeric(data[columns[j]], errors="coerce")).any())
    return found


def _chunk_has_finite(chunk, n_rows):
    """Whether one column chunk holds a finite value, from its statistics alone.

    True or False when they decide it, None when they do not: no statistics,
    a type other than plain integer, boolean or float, or a float chunk whose
    min and max are infinite or the type's limit (NaN-only and inf-only
    chunks, which pyarrow writes without, or with a bounding, min/max).
    """
    stats = chunk.statistics
    if stats is None:
        return None
    if stats.has_null_count and stats.null_count >= n_rows:
        return False
    logical = stats.logical_type
    if logical is not None and logical.type not in ("NONE", "INT"):
        return None
    kind = chunk.physical_type
    if kind in _INTEGER_TYPES:
        return True if stats.has_null_count else None
    limit = _FLOAT_LIMITS.get(kind)
    if limit is None or not stats.has_min_max:
        return None
    if any(math.isfinite(v) and abs(v) < limit for v in (stats.min, stats.max)):
        return True
    return None

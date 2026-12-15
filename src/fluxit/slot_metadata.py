"""The metadata each slot of the store is read with.

Onboarding is where metadata is organised. Whatever the source -- a base INI
and a change log, an overrides layer, one ``.metadata`` per GHG archive --
every file's metadata is resolved for that file and written into the store
beside its data, one row per slot of ``ec/metadata_timeline.parquet``.
Everything downstream of onboarding (reduce, assess, process) reads it from
there and from nowhere else. ``SlotMetadata`` is that reader.

It used to be written and then ignored: the drift check and the reduction's
fingerprint read it, while every consumer re-resolved metadata from the
metadata pair, and many of those took the base INI's value for the whole
record -- the first day's UTC offset, the first sonic, the first profile.

A store-less run (raw files streamed straight to fluxes) still resolves from
the pair; ``slot_metadata_at`` and ``record_views`` take either source.
"""
from __future__ import annotations

import bisect
import json
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from fluxit.metadata import (
    assemble_metadata,
    build_md_struct,
    md_effective_at,
    timeline_state_times,
)

TIMESTAMP_COLUMN = "timestamp_utc"

# Parquet schema-metadata key listing the columns stored as JSON text.
JSON_COLUMNS_KEY = b"fluxit.json_columns"


# ──────────────────────────────────────────────────────────────────────
# Views
# ──────────────────────────────────────────────────────────────────────

def metadata_view(md_flat: dict) -> dict:
    """One resolved metadata state in the shape ``load_metadata_base_ini``
    returns: ``flat`` plus the ``instruments``, ``vids``, ``profiles`` and
    ``misc`` section dicts.

    The readers and the output schema were written against that shape and
    were handed the base INI's; built from a slot's resolved metadata
    instead, a profile, VID or instrument changed by a change-log or override
    row reaches them.
    """
    view: dict[str, Any] = {"flat": dict(md_flat or {}), "instruments": {},
                            "vids": {}, "profiles": {}, "misc": {}}
    for key, value in (md_flat or {}).items():
        if not isinstance(key, str) or "." not in key:
            continue
        section, field = key.rsplit(".", 1)
        if section.startswith("instrument."):
            group = "instruments"
        elif section.startswith("vid."):
            group = "vids"
        elif section.startswith("profile."):
            group = "profiles"
        else:
            group = "misc"
        view[group].setdefault(section, {})[field] = value
    return view


# ──────────────────────────────────────────────────────────────────────
# Parquet encoding
# ──────────────────────────────────────────────────────────────────────

def _native(value: Any) -> Any:
    """A parquet/pandas cell as a plain Python value; missing is ``None``."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value != value:
        return None
    return value


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def encode_timeline(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The timeline as parquet can hold it, and the columns written as JSON.

    A key's value can be text in one state and a number in another: the base
    INI's loader keeps strings, a change log's CSV parses numbers, and only
    typed keys are cast. A parquet column has one type, so such a column is
    written as JSON text and decoded on the way back -- exactly, where
    stringifying it would turn 10.0 into "10.0" for good.
    """
    out = df.copy()
    json_columns: list[str] = []
    for col in df.columns:
        if col == TIMESTAMP_COLUMN or df[col].dtype != object:
            continue
        kinds = {_kind(v) for v in (_native(x) for x in df[col]) if v is not None}
        if len(kinds) > 1:
            out[col] = [None if (v := _native(x)) is None else json.dumps(v)
                        for x in df[col]]
            json_columns.append(col)
    return out, json_columns


def decode_timeline(df: pd.DataFrame, json_columns: list[str]) -> pd.DataFrame:
    """Reverse of ``encode_timeline``."""
    for col in json_columns:
        if col in df.columns:
            df[col] = [None if (v := _native(x)) is None else json.loads(v)
                       for x in df[col]]
    return df


def _column_codes(column: pd.Series) -> np.ndarray:
    """One integer per cell of a timeline column, equal for two cells
    exactly when ``SlotMetadata.from_frame`` encodes them alike: both
    missing as ``_native`` reads them (code -1), or the same text under
    ``json.dumps(value, default=str)``.

    The common dtypes are coded by value, where value and text agree: a
    numpy integer or boolean column (never missing); a numpy float column
    by its bits, NaN as missing (``_float_codes``); a text column, its
    missing cells all of one kind; an object column of plain text, ints,
    floats, bools and None -- the timeline's columns that mix text and
    numbers -- by type and then by value, since no two of those types
    encode alike. Anything else -- a nullable, a date or a category
    column, an object column holding other things -- is encoded cell by
    cell, as the row's signature would encode it.
    """
    dtype = column.dtype
    if isinstance(dtype, np.dtype) and dtype.kind in "iub":
        return pd.factorize(column.to_numpy())[0]
    if isinstance(dtype, np.dtype) and dtype.kind == "f":
        return _float_codes(column.to_numpy(dtype=np.float64))
    if isinstance(dtype, pd.StringDtype):
        # Missing is NaN (read as missing) or pd.NA (kept, encoded alike)
        # in every cell of one column: one code serves either way.
        return pd.factorize(column)[0]
    if dtype == object:
        cells = column.to_numpy(dtype=object)
        kinds = np.array(list(map(type, cells)), dtype=object)
        present = set(kinds)
        if present <= _PLAIN_KINDS:
            codes = np.full(len(cells), -1, dtype=np.int64)
            offset = 0
            for kind in present - {type(None)}:
                at = kinds == kind
                part = cells[at]
                sub = (_float_codes(part.astype(np.float64)) if kind is float
                       else pd.factorize(part)[0])
                codes[at] = np.where(sub >= 0, sub + offset, -1)
                offset += len(part)
            return codes
    tokens = [None if (v := _native(x)) is None else json.dumps(v, default=str)
              for x in column]
    return pd.factorize(pd.Series(tokens, dtype=object))[0]


# Plain values whose JSON text is told apart by type alone: text is quoted,
# a float always prints a point, an exponent or a word, an int never does,
# and a bool prints ``true`` or ``false``. Exact types: a subclass (numpy's
# float64, say) is read through ``_native`` cell by cell instead.
_PLAIN_KINDS = {str, int, float, bool, type(None)}


def _float_codes(values: np.ndarray) -> np.ndarray:
    """Codes for float64 values by their bits, NaN as missing (-1): 0.0 and
    -0.0 are equal but print apart, and no other two floats are."""
    values = np.ascontiguousarray(values, dtype=np.float64)
    codes = pd.factorize(values.view(np.int64))[0]
    codes[np.isnan(values)] = -1
    return codes


# ──────────────────────────────────────────────────────────────────────
# The reader
# ──────────────────────────────────────────────────────────────────────

class SlotMetadata:
    """The store's per-slot metadata, held as its distinct states.

    A site-year has ~17 500 slots and a handful of states, so each slot
    points into a short list of states rather than carrying its own copy;
    that is also what goes to every worker.
    """

    def __init__(self, times: list[int], states: list[dict], index: list[int]):
        self._times = [int(t) for t in times]
        self._states = states
        self._index = [int(i) for i in index]

    @classmethod
    def from_frame(cls, df: pd.DataFrame | None) -> "SlotMetadata":
        """The distinct states of a timeline frame and which one each row
        is read under.

        A row's state is its cells read as plain values (``_native``), the
        missing ones left out; two rows share a state when their states
        encode to the same JSON (``json.dumps`` with ``default=str``), and
        each state is held as it reads on its first row. That encoding is
        decided a column at a time: within a column, two cells get one
        code exactly when they encode alike (both missing, or the same JSON
        text), so two rows encode alike exactly when every column's code
        agrees. Only the first row of each state is read into a dict.
        """
        if df is None or df.empty or TIMESTAMP_COLUMN not in df.columns:
            return cls([], [], [])
        df = df.sort_values(TIMESTAMP_COLUMN)
        cols = [c for c in df.columns if c != TIMESTAMP_COLUMN]
        if len(set(cols)) != len(cols):
            # A repeated column name: a row's dict keeps one of its cells,
            # which a column at a time cannot follow.
            return cls._from_frame_by_row(df, cols)
        n = len(df)
        group = np.zeros(n, dtype=np.int64)
        for col in cols:
            codes = _column_codes(df[col]).astype(np.int64) + 1     # -1 -> 0
            group = pd.factorize(group * (int(codes.max()) + 1) + codes)[0]
        group = pd.factorize(group)[0]          # numbered in order of first row
        _, firsts = np.unique(group, return_index=True)
        states: list[dict] = []
        for row in df[cols].iloc[firsts].itertuples(index=False, name=None):
            flat = {}
            for col, cell in zip(cols, row):
                value = _native(cell)
                if value is not None:
                    flat[col] = value
            states.append(flat)
        times = [int(ts) for ts in df[TIMESTAMP_COLUMN]]
        return cls(times, states, group.tolist())

    @classmethod
    def _from_frame_by_row(cls, df: pd.DataFrame, cols: list) -> SlotMetadata:
        """``from_frame`` one row at a time: each row's dict and its JSON
        signature. For a frame whose column names repeat."""
        times: list[int] = []
        states: list[dict] = []
        index: list[int] = []
        seen: dict[str, int] = {}
        for ts, row in zip(df[TIMESTAMP_COLUMN],
                           df[cols].itertuples(index=False, name=None)):
            flat = {}
            for col, cell in zip(cols, row):
                value = _native(cell)
                if value is not None:
                    flat[col] = value
            signature = json.dumps(sorted(flat.items()), default=str)
            i = seen.get(signature)
            if i is None:
                i = seen[signature] = len(states)
                states.append(flat)
            times.append(int(ts))
            index.append(i)
        return cls(times, states, index)

    @classmethod
    def from_store(cls, store) -> "SlotMetadata":
        return cls.from_frame(store.read_metadata_timeline())

    # ── Lookup ────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._times)

    @property
    def timestamps(self) -> list[int]:
        return list(self._times)

    @property
    def n_states(self) -> int:
        return len(self._states)

    def state(self, i: int) -> dict:
        """State ``i``, as a copy."""
        return dict(self._states[i])

    @property
    def states(self) -> list[dict]:
        """Every distinct state, in order of first appearance, as copies."""
        return [dict(s) for s in self._states]

    def state_index_at(self, ts_utc: int) -> int:
        """The state a timestamp is read under.

        A slot's own state; for a timestamp between slots -- a flux window
        with no file of its own -- the state of the slot before it, or of
        the first slot when it precedes them all.
        """
        if not self._times:
            raise ValueError(
                "The store holds no metadata for its slots. Re-onboard it: "
                "`fluxit onboard` writes ec/metadata_timeline.parquet.")
        i = bisect.bisect_right(self._times, int(ts_utc)) - 1
        return self._index[max(i, 0)]

    def state_indices_at(self, ts_utc) -> np.ndarray:
        """``state_index_at`` for many timestamps at once, as an array."""
        if not self._times:
            raise ValueError(
                "The store holds no metadata for its slots. Re-onboard it: "
                "`fluxit onboard` writes ec/metadata_timeline.parquet.")
        i = np.searchsorted(np.asarray(self._times, dtype=np.int64),
                            np.asarray(ts_utc, dtype=np.int64), side="right") - 1
        return np.asarray(self._index, dtype=np.int64)[np.maximum(i, 0)]

    def flat_at(self, ts_utc: int) -> dict:
        return dict(self._states[self.state_index_at(ts_utc)])

    def assemble(self, ts_utc: int) -> tuple[dict, dict]:
        """``(md_flat, md)`` for one slot, as ``metadata.assemble_metadata``."""
        flat = self.flat_at(ts_utc)
        return flat, build_md_struct(flat)

    # ── The record as a whole ─────────────────────────────────────────

    def dominant_state_index(self) -> int:
        """The state that covers the most slots (the earliest on a tie)."""
        counts = Counter(self._index)
        return min(counts, key=lambda i: (-counts[i], i))

    def slot_counts(self) -> dict[int, int]:
        """Slots per state index."""
        return dict(Counter(self._index))

    def transitions(self, prefix: str) -> list[int]:
        """The first slot at which any key starting with ``prefix`` differs
        from the slot before it."""
        out: list[int] = []
        compared: dict[tuple[int, int], bool] = {}
        for k in range(1, len(self._times)):
            a, b = self._index[k - 1], self._index[k]
            if a == b:
                continue
            key = (a, b)
            if key not in compared:
                sa = {x: v for x, v in self._states[a].items() if x.startswith(prefix)}
                sb = {x: v for x, v in self._states[b].items() if x.startswith(prefix)}
                compared[key] = sa != sb
            if compared[key]:
                out.append(self._times[k])
        return out


# ──────────────────────────────────────────────────────────────────────
# Either source
# ──────────────────────────────────────────────────────────────────────

def slot_metadata_at(source, ts_utc: int) -> tuple[dict, dict]:
    """``(md_flat, md)`` for one slot: from the store when the run uses one,
    from the metadata index when it streams raw files."""
    if isinstance(source, SlotMetadata):
        return source.assemble(ts_utc)
    return assemble_metadata(source, ts_utc)


def record_states(source) -> list[dict]:
    """Every distinct metadata state the record is read under, oldest first."""
    if isinstance(source, SlotMetadata):
        return source.states
    times = timeline_state_times(source)
    probes = [(times[0] - 1) if times else 0] + list(times)
    states: list[dict] = []
    seen: set[str] = set()
    for ts in probes:
        flat = md_effective_at(source, ts)
        signature = json.dumps(sorted(flat.items()), default=str)
        if signature not in seen:
            seen.add(signature)
            states.append(flat)
    return states


def record_views(source) -> list[dict]:
    """``metadata_view`` of every state in ``record_states``."""
    return [metadata_view(s) for s in record_states(source)]

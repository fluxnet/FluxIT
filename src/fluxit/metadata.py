from __future__ import annotations

import bisect
import configparser
import dataclasses
import fnmatch
import logging
import pathlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from fluxit.config import _resolve_path

logger = logging.getLogger("fluxit")


# ──────────────────────────────────────────────────────────────────────
# diag_rule parsing  (per-VID diagnostic-flag rule, see docs/design/diagnostic-filtering.md)
# ──────────────────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class DiagRule:
    """Parsed diagnostic-flag rule for a VID column.

    ``kind`` is one of ``"nonzero"``, ``"below"``, ``"above"``, ``"outside"``,
    ``"bitmask"``. ``params`` carries the rule's numeric thresholds (none, one,
    or two). A NaN sample is always considered bad regardless of ``kind``.

    Threshold kinds (nonzero/below/above/outside) test the raw value. Real
    IRGA/sonic diagnostics are bit fields, so ``bitmask <mask> <expected>``
    tests specific bits: a sample is bad iff ``(value & mask) != expected``
    (e.g. LI-7200 ``bitmask 4576 4576``: bits 5-8 and bit 12 must all be set).
    A status word is an unsigned bit field, so under ``bitmask`` a negative
    value is always bad, whatever the mask: it is a logger's missing marker
    (the long-integer -2147483648 = 0x80000000, or TOA5's -2147484000), not a
    status. Without this, a mask over the low bits with ``expected = 0``
    (LI-7700 ``bitmask 61216 0``) would accept -2147483648, whose low 16 bits
    are clear. The other kinds test the raw value and are unaffected.
    """
    kind: str
    params: tuple[float, ...] = ()

    def evaluate(self, arr: np.ndarray) -> np.ndarray:
        """Return a boolean bad-mask of the same shape as ``arr``."""
        a = np.asarray(arr, dtype=float)
        bad_nan = ~np.isfinite(a)
        if self.kind == "nonzero":
            return bad_nan | (a != 0.0)
        if self.kind == "zero":
            return bad_nan | (a == 0.0)
        if self.kind == "below":
            (x,) = self.params
            return bad_nan | (a < x)
        if self.kind == "above":
            (x,) = self.params
            return bad_nan | (a > x)
        if self.kind == "outside":
            lo, hi = self.params
            return bad_nan | (a < lo) | (a > hi)
        if self.kind == "bitmask":
            mask, expected = int(self.params[0]), int(self.params[1])
            # Cast finite values to int for the bitwise test; NaN handled above.
            # A negative status word is a missing marker, never a status.
            ai = np.where(np.isfinite(a), a, 0.0).astype(np.int64)
            return bad_nan | (a < 0.0) | ((ai & mask) != expected)
        raise ValueError(f"Unknown diag_rule kind: {self.kind!r}")


def _int_literal(s: str) -> int:
    """Parse an integer literal, accepting ``0x``-hex or plain decimal."""
    s = str(s).strip()
    try:
        return int(s, 0)
    except ValueError:
        return int(s)  # e.g. leading-zero decimal like "0480"


def parse_diag_rule(spec: Any) -> DiagRule:
    """Parse a ``diag_rule`` string (or pre-parsed DiagRule) into a DiagRule.

    Grammar (see ``docs/design/diagnostic-filtering.md``):

        nonzero                    value != 0  (default)
        zero                       value == 0  (0 is the error state, e.g.
                                   the ICOS ``SA_DIAG`` convention)
        below   <X>                value < X
        above   <X>                value > X
        outside <LO> <HI>          value < LO or value > HI
        bitmask <MASK> <EXPECTED>  value < 0 or (value & MASK) != EXPECTED
                                   (bit fields)

    ``bitmask`` args accept decimal or ``0x``-prefixed hex. A NaN sample is
    always bad. Under ``bitmask`` a negative sample is bad too: a status word
    is an unsigned bit field, so a negative one is a logger's missing marker
    (e.g. -2147483648), never a status.

    Raises ``ValueError`` on malformed input.
    """
    if isinstance(spec, DiagRule):
        return spec
    if spec is None:
        return DiagRule("nonzero")
    s = str(spec).strip()
    if not s:
        return DiagRule("nonzero")
    parts = s.split()
    kind = parts[0].lower()
    args = parts[1:]
    try:
        if kind == "nonzero":
            if args:
                raise ValueError("'nonzero' takes no arguments")
            return DiagRule("nonzero")
        if kind == "zero":
            if args:
                raise ValueError("'zero' takes no arguments")
            return DiagRule("zero")
        if kind == "below":
            if len(args) != 1:
                raise ValueError("'below' requires exactly one argument: below <X>")
            return DiagRule("below", (float(args[0]),))
        if kind == "above":
            if len(args) != 1:
                raise ValueError("'above' requires exactly one argument: above <X>")
            return DiagRule("above", (float(args[0]),))
        if kind == "outside":
            if len(args) != 2:
                raise ValueError("'outside' requires two arguments: outside <LO> <HI>")
            lo, hi = float(args[0]), float(args[1])
            if not (lo <= hi):
                raise ValueError(f"'outside' requires LO <= HI, got LO={lo}, HI={hi}")
            return DiagRule("outside", (lo, hi))
        if kind == "bitmask":
            if len(args) != 2:
                raise ValueError("'bitmask' requires two arguments: "
                                 "bitmask <mask> <expected>")
            mask, expected = _int_literal(args[0]), _int_literal(args[1])
            if mask < 0 or expected < 0:
                raise ValueError("'bitmask' arguments must be non-negative")
            if (expected & mask) != expected:
                raise ValueError(
                    f"'bitmask' expected ({expected}) has bits outside mask "
                    f"({mask}); no value could ever match - check the spec")
            return DiagRule("bitmask", (mask, expected))
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Malformed diag_rule {spec!r}: {e}") from e
    raise ValueError(f"Unknown diag_rule kind {kind!r} in {spec!r}")


def resolve_sampling_frequency(md: dict, d: pd.DataFrame | None = None) -> float:
    """Resolve sampling frequency in Hz.

    Priority:
    1. ``md["Site"]["sampling_frequency"]`` (metadata)
    2. Infer from DataFrame index spacing (last resort) -- only from a time
       index (datetime or timedelta). A frame read without timestamps has a
       row-number index, and its spacing of 1 is not a time: read as
       nanoseconds it gave 1e9 Hz, a lag window of 3e8 samples and a run
       that never ended.

    Returns 0.0 if neither yields a valid value.
    """
    # 1. Metadata
    site = md.get("Site") if isinstance(md, dict) else None
    if isinstance(site, dict):
        val = site.get("sampling_frequency")
        if val is not None:
            try:
                fs = float(val)
                if fs > 0:
                    return fs
            except (ValueError, TypeError):
                pass

    # 2. Infer from DataFrame index
    if (d is not None and len(d) > 1
            and isinstance(d.index, (pd.DatetimeIndex, pd.TimedeltaIndex))):
        try:
            idx = d.index
            if hasattr(idx, "freq") and idx.freq is not None:
                fs = 1.0 / (idx.freq.nanos / 1e9)
                if fs > 0:
                    return fs
            # In seconds whatever the index's resolution (ns, us, ms):
            # its int64 view counts that resolution's units, not ns.
            head = idx[:min(1000, len(idx))].values
            diffs = np.diff(head) / np.timedelta64(1, "s")
            diffs = diffs[diffs > 0]
            if len(diffs) > 0:
                median_dt = float(np.median(diffs))
                if median_dt > 0:
                    return 1.0 / median_dt
        except Exception:
            pass

    return 0.0


def load_metadata_base_ini(path: str) -> dict:
    """Load global metadata INI (instruments, vids, profiles, site, etc.) into a dict with structured blocks."""
    cfgp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    cfgp.optionxform = str
    read = cfgp.read(path)
    if not read:
        raise FileNotFoundError(path)
    flat = {}
    instruments, vids, profiles, misc = {}, {}, {}, {}
    for sec in cfgp.sections():
        if sec.startswith("instrument."):
            instruments[sec] = dict(cfgp.items(sec))
        elif sec.startswith("vid."):
            vids[sec] = dict(cfgp.items(sec))
        elif sec.startswith("profile."):
            profiles[sec] = dict(cfgp.items(sec))
        else:
            misc[sec] = dict(cfgp.items(sec))
        for k, v in cfgp.items(sec):
            flat[f"{sec}.{k}"] = v
    return {"flat": flat, "instruments": instruments, "vids": vids, "profiles": profiles, "misc": misc}


def load_metadata_changes(path: str | None, ini_base_dir: pathlib.Path, fmt: str = "wide") -> list[tuple[int, dict]]:
    """Load sparse change log (optional). Returns sorted list of (ts_utc, delta_dict)."""
    if not path:
        return []
    p = _resolve_path(ini_base_dir, path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if "timestamp_utc" not in df.columns:
        raise ValueError("changes file missing 'timestamp_utc'")
    fmt = (fmt or "wide").lower()
    out: list[tuple[int, dict]] = []

    if fmt == "wide":
        for _, row in df.iterrows():
            ts = pd.Timestamp(row["timestamp_utc"], tz="UTC").value // 10**9
            delta = {k: row[k] for k in df.columns if k != "timestamp_utc" and pd.notna(row[k])}
            out.append((int(ts), delta))
    elif fmt == "long":
        required = {"key", "value"}
        if not required.issubset(df.columns):
            raise ValueError("long-format metadata changes must have columns: timestamp_utc,key,value")
        for ts_str, grp in df.groupby("timestamp_utc"):
            ts = pd.Timestamp(ts_str, tz="UTC").value // 10**9
            delta: dict = {}
            for _, row in grp.iterrows():
                key = row["key"]
                if pd.isna(key):
                    continue
                val = row["value"]
                if pd.isna(val):
                    continue
                delta[str(key)] = val
            if delta:
                out.append((int(ts), delta))
    else:
        raise ValueError(f"Unknown metadata changes format: {fmt}")

    out.sort(key=lambda x: x[0])
    return out


def load_metadata_types(path: str | None, ini_base_dir: pathlib.Path) -> dict:
    if not path:
        default = _default_metadata_types_path()
        if default.exists():
            path = str(default)
        else:
            return {}
    p = _resolve_path(ini_base_dir, path)
    if p is None or not p.exists():
        raise FileNotFoundError(p)
    cfgp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    cfgp.optionxform = str
    read = cfgp.read(p)
    if not read:
        raise FileNotFoundError(p)
    out = {}
    for sec in cfgp.sections():
        out[sec] = dict(cfgp.items(sec))
    return out


def _default_metadata_types_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent / "metadata_types.ini"


def _cast_bool(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if val is None:
        return val
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    return val


def _cast_value(val: Any, type_name: str) -> Any:
    if val is None:
        return val
    t = str(type_name).strip().lower()
    try:
        if t in {"str", "string", "text"}:
            return str(val)
        if t in {"int", "integer"}:
            return int(val)
        if t in {"float", "double"}:
            return float(val)
        if t in {"bool", "boolean"}:
            return _cast_bool(val)
    except Exception:
        return val
    return val


def _lookup_type(types_map: dict, section: str, key: str) -> str | None:
    if section in types_map and key in types_map[section]:
        return types_map[section][key]
    for sec_pat, keys in (types_map or {}).items():
        if sec_pat == section:
            continue
        if fnmatch.fnmatchcase(section, sec_pat) and key in keys:
            return keys[key]
    return None


def _apply_types(flat: dict, types_map: dict) -> dict:
    if not types_map:
        return flat
    out = {}
    for k, v in (flat or {}).items():
        if "." not in k:
            out[k] = v
            continue
        sec, key = k.rsplit(".", 1)
        t = _lookup_type(types_map, sec, key)
        out[k] = _cast_value(v, t) if t else v
    return out


#: Reserved (case-insensitive) value of an override row: from the row's time
#: on, the key is no longer overridden and resolves from the base and the
#: change log again, as if no override had been set. Its meaning is defined
#: here, once (``is_override_release``); in the change log it has none.
OVERRIDE_RELEASE_TOKEN = "RELEASE"


def is_override_release(value: Any) -> bool:
    """Whether an override row's value is the release token."""
    return (isinstance(value, str)
            and value.strip().upper() == OVERRIDE_RELEASE_TOKEN)


def build_md_index(base_meta: dict, changes: list[tuple[int, dict]],
                   types_map: dict | None = None,
                   overrides: list[tuple[int, dict]] | None = None) -> dict:
    """Assemble the in-memory metadata timeline.

    ``changes`` is the machine/authored change log (the pair's CSV).
    ``overrides`` is the USER CORRECTION layer (Model 2 of the metadata
    design): same shape and loaders as ``changes``, but applied *after* the
    full base+changes resolution — so an override row for a key shadows the
    base and every change row of that key from the override's effective time
    onward, until a later override row for the same key. A later row whose
    value is :data:`OVERRIDE_RELEASE_TOKEN` ends the shadowing: from its time
    the key resolves from base+changes again, including change rows dated
    while the override held. This keeps
    machine-scraped timelines (e.g. from .ghg archives) regenerable at will
    while user corrections survive in their own layer, and the diff between
    the layers is the record of what the user corrected.
    """
    times = [t for (t, _) in changes]
    overrides = overrides or []
    return {"base": base_meta, "changes": changes, "times": times,
            "types": types_map or {},
            "overrides": overrides,
            "override_times": [t for (t, _) in overrides]}


def timeline_state_times(md_index: dict) -> list[int]:
    """Every timestamp at which the resolved metadata can change: the sorted
    union of change-log and override transition times."""
    return sorted(set(md_index.get("times") or [])
                  | set(md_index.get("override_times") or []))


@dataclasses.dataclass(frozen=True)
class Transition:
    """One key taking a new value at one state boundary of the timeline."""

    ts_utc: int
    key: str            # flat metadata key, e.g. "instrument.A.height"
    old: Any            # None when the key first appears at ``ts_utc``
    new: Any
    corrected: bool     # the new value comes from the override layer


def _same_value(a: Any, b: Any) -> bool:
    """Equality across the pair's two loaders: the base INI keeps strings
    while the changes CSV parses numbers, and "2.0" restated as 2.0 is not
    a change."""
    if a == b:
        return True
    if a is None or b is None:
        return False
    if str(a) == str(b):
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def timeline_transitions(md_index: dict) -> list[Transition]:
    """Every (time, key, old, new) at which the RESOLVED metadata changes.

    Diffs consecutive states as ``md_effective_at`` resolves them, so the
    override layer's precedence is honoured exactly as the engine sees it:
    a change row shadowed by an earlier override yields no transition, and
    an override that merely restates the resolved value yields none either.
    A UI renders this as the metadata changelog; nothing else should diff
    states client-side. Ordered by time, then key.

    The states are walked in time order, as ``md_effective_resolver`` does:
    the base-plus-changes state and the override layer are carried from one
    state to the next and only the rows in between are applied. A key no row
    in between names keeps both its change-log value and its override, and
    typing (``_apply_types``) is per key, so only the keys those rows name
    can differ; just they are typed and compared. The result equals diffing
    full ``md_effective_at`` states key by key.
    """
    times = timeline_state_times(md_index)
    if not times:
        return []
    # A release row's new value comes from the change log, not the layer.
    override_keys_at: dict[int, set[str]] = {}
    for t, row in md_index.get("overrides") or []:
        override_keys_at.setdefault(t, set()).update(
            k for k, v in row.items() if not is_override_release(v))

    changes, c_times = md_index["changes"], md_index["times"]
    overrides = md_index.get("overrides") or []
    o_times = ((md_index.get("override_times") or [t for (t, _) in overrides])
               if overrides else [])
    types_map = md_index.get("types") or {}
    resolved: dict = md_index["base"]["flat"].copy()
    held: dict = {}

    def apply(n_c: int, i: int, n_o: int, o: int) -> None:
        """Apply change rows [n_c, i) and override rows [n_o, o)."""
        for j in range(n_c, i):
            resolved.update(changes[j][1])
        for j in range(n_o, o):
            for k, v in overrides[j][1].items():
                if is_override_release(v):
                    held.pop(k, None)
                else:
                    held[k] = v

    def effective(key: str) -> Any:
        """The key's value as ``md_effective_at`` types it; None if absent,
        as ``dict.get`` gives on a full state."""
        if key in held:
            v = held[key]
        elif key in resolved:
            v = resolved[key]
        else:
            return None
        return _apply_types({key: v}, types_map)[key]

    def counts(ts_utc: int) -> tuple[int, int]:
        """How many change rows and override rows are dated at or before."""
        return (bisect.bisect_right(c_times, ts_utc) if c_times else 0,
                bisect.bisect_right(o_times, ts_utc) if overrides else 0)

    out: list[Transition] = []
    n_c, n_o = counts(times[0] - 1)
    apply(0, n_c, 0, n_o)
    for t in times:
        i, o = counts(t)
        named: set[str] = set()
        for j in range(n_c, i):
            named.update(changes[j][1])
        for j in range(n_o, o):
            named.update(overrides[j][1])
        keys = sorted(named)
        before = [effective(k) for k in keys]
        apply(n_c, i, n_o, o)
        n_c, n_o = i, o
        corrected = override_keys_at.get(t, set())
        for key, old in zip(keys, before):
            new = effective(key)
            if _same_value(old, new):
                continue
            out.append(Transition(t, key, old, new, key in corrected))
    return out


def md_effective_at(md_index: dict, ts_utc: int) -> dict:
    base = md_index["base"]["flat"].copy()
    changes, times = md_index["changes"], md_index["times"]
    if times:
        i = bisect.bisect_right(times, ts_utc)
        for j in range(i):
            for k, v in changes[j][1].items():
                base[k] = v
    # User override layer: applied after the whole base+changes resolution,
    # in its own chronological order — see build_md_index. An index built
    # before this layer existed (or without one) simply has no entries.
    # ``held`` is what the layer holds at ts_utc: the last value of each key,
    # less the keys a later release row let go of.
    overrides = md_index.get("overrides") or []
    if overrides:
        o_times = md_index.get("override_times") or [t for (t, _) in overrides]
        i = bisect.bisect_right(o_times, ts_utc)
        held: dict = {}
        for j in range(i):
            for k, v in overrides[j][1].items():
                if is_override_release(v):
                    held.pop(k, None)
                else:
                    held[k] = v
        base.update(held)
    types_map = md_index.get("types") or {}
    return _apply_types(base, types_map)


def md_effective_resolver(md_index: dict) -> Callable[[int], dict]:
    """``md_effective_at`` for many instants of one index, without replaying
    the whole log at each.

    What is in force at ``ts_utc`` depends only on how many change rows and
    how many override rows are dated at or before it. The resolver keeps the
    base-plus-changes state and the override layer of the last instant asked
    and applies only the rows in between when the next instant is later; an
    earlier instant resolves from the start, as ``md_effective_at`` does. The
    result equals ``md_effective_at(md_index, ts_utc)``, key order included.

    An instant in the same state as the one before gets the same dict back:
    read it, do not change it.
    """
    flat = md_index["base"]["flat"]
    changes, times = md_index["changes"], md_index["times"]
    overrides = md_index.get("overrides") or []
    o_times = ((md_index.get("override_times") or [t for (t, _) in overrides])
               if overrides else [])
    types_map = md_index.get("types") or {}
    n_changes = -1          # rows applied to ``resolved``; -1 before the first
    n_overrides = -1        # rows applied to ``held``
    resolved: dict = {}
    held: dict = {}
    last: dict = {}

    def at(ts_utc: int) -> dict:
        nonlocal n_changes, n_overrides, resolved, held, last
        i = bisect.bisect_right(times, ts_utc) if times else 0
        o = bisect.bisect_right(o_times, ts_utc) if overrides else 0
        if i == n_changes and o == n_overrides:
            return last
        if i != n_changes:
            if not 0 <= n_changes <= i:
                resolved, n_changes = flat.copy(), 0
            for j in range(n_changes, i):
                for k, v in changes[j][1].items():
                    resolved[k] = v
            n_changes = i
        if o != n_overrides:
            if not 0 <= n_overrides <= o:
                held, n_overrides = {}, 0
            for j in range(n_overrides, o):
                for k, v in overrides[j][1].items():
                    if is_override_release(v):
                        held.pop(k, None)
                    else:
                        held[k] = v
            n_overrides = o
        out = resolved.copy()
        out.update(held)
        last = _apply_types(out, types_map)
        return last

    return at


def build_md_struct(md_flat: dict) -> dict:
    """Build structured metadata dict from flat section.key mapping.

    Every instrument block's angles come out against local magnetic north,
    the frame FluxIT works in: a block declaring ``angle_frame = geographic``
    is turned by the site's declination in force (:func:`resolve_angle_frames`).
    """
    md: dict = {}
    for k, v in (md_flat or {}).items():
        if "." not in k:
            md[k] = v
            continue
        sec, key = k.rsplit(".", 1)
        block = md.setdefault(sec, {})
        if isinstance(block, dict):
            block[key] = v
    resolve_angle_frames(md)
    return md


#: ``[instrument.*] angle_frame``: the north the block's angles are measured
#: from. ``magnetic`` (the default) like every angle a user enters (DESIGN.md
#: D16); ``geographic`` for angles a file gives against true north (a Campbell
#: station configuration's ``sonic_azimuth``, fluxit-234).
ANGLE_FRAMES: tuple[str, ...] = ("magnetic", "geographic")


def _number_or_none(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def resolve_angle_frames(md: dict) -> dict:
    """Turn every ``angle_frame = geographic`` instrument block to magnetic
    north, in place, by ``[Site] magnetic_offset`` D (east positive) in force.

    A block's angles are its ``north_offset`` and its ``offset_north`` /
    ``offset_east``. Against magnetic north a bearing is the true one less D:
    ``north_offset - D``, wrapped to 0..360, and the separation, a vector of
    true components (N, E), has the magnetic ones ``N cos D + E sin D`` and
    ``E cos D - N sin D``. The block then reads ``angle_frame = magnetic``, so
    resolving twice changes nothing. With D 0 or undeclared nothing is touched:
    the two frames coincide. A value that is not a number is left as it is
    (the metadata check says so). ``md`` is returned.
    """
    site = md.get("Site")
    decl = _number_or_none(site.get("magnetic_offset")) if isinstance(site, dict) else None
    if not decl:
        return md
    cos_d, sin_d = np.cos(np.radians(decl)), np.sin(np.radians(decl))
    for sec, block in md.items():
        if not (str(sec).startswith("instrument.") and isinstance(block, dict)):
            continue
        if str(block.get("angle_frame", "")).strip().lower() != "geographic":
            continue
        offset = _number_or_none(block.get("north_offset"))
        if offset is not None:
            out = (offset - decl) % 360.0
            block["north_offset"] = 0.0 if out >= 360.0 else float(out)
        given = [block.get(k) for k in ("offset_north", "offset_east")]
        north, east = (_number_or_none(v) for v in given)
        unreadable = any(v not in (None, "") and x is None
                         for v, x in zip(given, (north, east)))
        if not unreadable and (north is not None or east is not None):
            n, e = north or 0.0, east or 0.0
            block["offset_north"] = float(n * cos_d + e * sin_d)
            block["offset_east"] = float(e * cos_d - n * sin_d)
        block["angle_frame"] = "magnetic"
    return md


def assemble_metadata(md_index: dict, ts_utc: int) -> tuple[dict, dict]:
    """Build per-slot metadata (flat + structured)."""
    md_flat = md_effective_at(md_index, ts_utc)
    md = build_md_struct(md_flat)
    return md_flat, md


# Reserved (case-insensitive) profile token for raw-file columns that are
# irrelevant to processing. The token's meaning is defined HERE, once:
# every consumer of ``vids`` receives real variables only, and the raw
# loader uses ``ignore_positions`` to drop the physical columns before
# any name is assigned. No other code should compare against this token.
PROFILE_IGNORE_TOKEN = "IGNORE"


def parse_profile(profile_section: dict) -> dict:
    """Normalize a profile block into dialect + ordered VID list.

    ``columns =`` tokens equal to :data:`PROFILE_IGNORE_TOKEN`
    (case-insensitive) declare irrelevant raw-file columns: they count
    toward ``expected_cols`` (positional alignment with the file) but are
    excluded from ``vids``; their 0-based positions are reported in
    ``ignore_positions``.
    """
    sep = profile_section.get("separator", "comma").lower()
    separator = {"comma": ",", "tab": "\t", "space": " "}.get(sep, sep)
    header_rows = int(profile_section.get("header_rows", 0))
    decimal = profile_section.get("decimal", ".")
    encoding = profile_section.get("encoding", "utf-8")
    cols_raw = [c.strip() for c in profile_section.get("columns", "").split(",") if c.strip()]
    expected_cols = int(profile_section.get("expected_cols", len(cols_raw)))
    ignore_positions = [i for i, c in enumerate(cols_raw)
                        if c.upper() == PROFILE_IGNORE_TOKEN]
    vids = [c for c in cols_raw if c.upper() != PROFILE_IGNORE_TOKEN]
    return {
        "separator": separator,
        "header_rows": header_rows,
        "decimal": decimal,
        "encoding": encoding,
        "expected_cols": expected_cols,
        "vids": vids,
        "columns_raw": cols_raw,
        "ignore_positions": ignore_positions,
        "names": profile_names(profile_section, "names"),
        "name_instruments": profile_names(profile_section, "name_instruments"),
    }


def profile_names(profile_section: dict, key: str = "names") -> list[str]:
    """A profile's positional name list (``names``, ``name_instruments``):
    the file's own name for each ``columns`` token, in order, an empty
    token where the source names none. ``[]`` when the profile declares
    none. Optional and read by nothing in the processing: it lets a reader
    name a column as the operator sees it. Not checked against ``columns``;
    a reader pairs the two by position only when their lengths agree."""
    value = str(profile_section.get(key) or "").strip()
    if not value:
        return []
    return [t.strip() for t in value.split(",")]


def vids_to_canonical_map(vids: list[str]) -> dict:
    """
    Map VID list (e.g., 'U@A') to canonical column names we compute on.
    Chooses first occurrence per variable name.
    Bare gas names are not synthesized from measured forms.
    """
    want_base = {"U", "V", "W", "T_SONIC"}
    measure_suffixes = (
        "_MIXING_RATIO",
        "_MOLE_FRACTION",
        "_MOLAR_DENSITY",
        "_MASS_MIXING_RATIO",
        "_MASS_FRACTION",
        "_MASS_DENSITY",
    )

    def _canonical(base: str) -> str | None:
        if base == "TS":
            return "T_SONIC"
        if base in want_base:
            return base
        if any(base.endswith(sfx) for sfx in measure_suffixes):
            return base
        return None

    out: dict[str, str] = {}
    for vid in vids:
        base = vid.split("@", 1)[0] if "@" in vid else vid
        canon = _canonical(base)
        if canon and canon not in out:
            out[canon] = vid
    return out

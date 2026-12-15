from __future__ import annotations

import bisect
import logging
import pathlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
from functools import lru_cache
from typing import Dict, List, Any, Optional

import numpy as np

from fluxit import name_template
from fluxit.config import SysCfg
from fluxit.io import check_name_collisions, find_source_files, sources_of
from fluxit.notes import Note

logger = logging.getLogger("fluxit")


# ---------------------------------------------------------------------------
# UTC offset parsing
# ---------------------------------------------------------------------------

def parse_utc_offset(value: str | None) -> timedelta:
    """Parse a fixed UTC offset string into a timedelta.

    Accepted formats: ``"+01:00"``, ``"UTC+1"``, ``"-05:30"``, ``"0"`` (= UTC).
    Raises ``ValueError`` on unrecognised input.
    """
    if not value:
        return timedelta(0)
    s = str(value).strip().upper()
    if s in {"UTC", "0", "+0", "+00", "+00:00", "UTC+0", "UTC+00", "UTC+00:00"}:
        return timedelta(0)
    # Strip leading "UTC" if present
    if s.startswith("UTC"):
        s = s[3:]
    m = re.match(r"^([+-])(\d{1,2})(?::(\d{2}))?$", s)
    if not m:
        raise ValueError(
            f"Cannot parse utc_offset '{value}'. "
            "Expected formats: '+01:00', 'UTC+1', '-05:30', '0'."
        )
    sign = 1 if m.group(1) == "+" else -1
    hours = int(m.group(2))
    minutes = int(m.group(3) or 0)
    return timedelta(hours=sign * hours, minutes=sign * minutes)


def _get_timezonefinder():
    """Lazy singleton — `TimezoneFinder()` loads polygon shapefiles from
    disk on construction (~100 MB). At per-call cost it dominates any
    timestamp-handling loop. Build it once per process."""
    cached = getattr(_get_timezonefinder, "_tf", None)
    if cached is not None:
        return cached
    try:
        from timezonefinder import TimezoneFinder
    except ImportError:
        _get_timezonefinder._tf = False
        return False
    cached = TimezoneFinder()
    _get_timezonefinder._tf = cached
    return cached


def _utc_inference_available() -> bool:
    """True iff both libraries needed for lat/lon → UTC-offset inference are
    importable.

    Uses ``find_spec`` so the check is cheap and does not construct the
    ~100 MB ``TimezoneFinder`` just to test availability.
    """
    import importlib.util
    return (importlib.util.find_spec("timezonefinder") is not None
            and importlib.util.find_spec("pytz") is not None)


def _infer_utc_offset_from_latlon(
    lat: float, lon: float,
) -> timedelta | None:
    """Infer the standard-time UTC offset from latitude/longitude; ``None``
    if the libraries are not available or the lookup fails."""
    found = _infer_zone_from_latlon(lat, lon)
    return found[1] if found is not None else None


@lru_cache(maxsize=64)
def _infer_zone_from_latlon(
    lat: float, lon: float,
) -> tuple[str, timedelta] | None:
    """The IANA time zone at latitude/longitude and its standard-time UTC
    offset.

    Uses the ``timezonefinder`` library to map coordinates to an IANA
    timezone, then extracts the standard-time (non-DST) UTC offset.
    Returns ``None`` if the library is not available or lookup fails.

    Cached: the lookup is expensive (polygon-in-point on a global tz
    map) and the result is invariant for a given (lat, lon).  The
    ``WARNING`` log is emitted only on the first cache miss per
    coordinate pair, not on every call.
    """
    tf = _get_timezonefinder()
    if not tf:
        return None
    try:
        import pytz
    except ImportError:
        return None
    try:
        tz_name = tf.timezone_at(lng=lon, lat=lat)
        if tz_name is None:
            return None
        tz_obj = pytz.timezone(tz_name)
        # Standard offset: use January for N hemisphere, July for S
        ref_month = 1 if lat >= 0 else 7
        std_offset = tz_obj.utcoffset(datetime(2020, ref_month, 15))
        logger.warning(
            "Site.utc_offset not set; inferred UTC%+.1f from lat=%.3f, "
            "lon=%.3f (timezone: %s). Set Site.utc_offset explicitly to "
            "override.", std_offset.total_seconds() / 3600, lat, lon, tz_name)
        return tz_name, std_offset
    except Exception:
        return None


@dataclass(frozen=True)
class InferredOffset:
    """Where an inferred ``Site.utc_offset`` came from: the position the
    metadata gives and the time zone found there."""
    latitude: float
    longitude: float
    time_zone: str


def _resolve_utc_offset(md_flat: Dict[str, Any], cfg: Dict[str, Any] | None = None) -> timedelta:
    """Resolve the fixed UTC offset from metadata, with config fallback.

    Priority:
    1. ``Site.utc_offset`` in metadata (explicit, always wins).
    2. ``time.input_timezone`` in config (deprecated legacy).
    3. Inferred from ``Site.latitude`` / ``Site.longitude`` via
       ``timezonefinder`` (standard-time offset, warns).
    4. Error if none of the above are available.
    """
    return _resolve_utc_offset_and_source(md_flat, cfg)[0]


def _resolve_utc_offset_and_source(
        md_flat: dict[str, Any], cfg: dict[str, Any] | None = None,
) -> tuple[timedelta, InferredOffset | None]:
    """:func:`_resolve_utc_offset`, and where the offset came from when it
    was inferred from the position (None when it was declared)."""
    # Primary: metadata [Site].utc_offset
    raw = md_flat.get("Site.utc_offset") or md_flat.get("utc_offset")
    if raw:
        return parse_utc_offset(str(raw)), None
    # Fallback 1: config time.input_timezone (legacy)
    if cfg:
        tz_name = cfg.get("time.input_timezone")
        if tz_name:
            logger.warning(
                "time.input_timezone is deprecated; use [Site].utc_offset in metadata instead. "
                "Attempting to interpret '%s' as a fixed offset.", tz_name
            )
            try:
                return parse_utc_offset(tz_name), None
            except ValueError:
                pass
    # Fallback 2: infer from lat/lon
    lat = md_flat.get("Site.latitude") or md_flat.get("latitude")
    lon = md_flat.get("Site.longitude") or md_flat.get("longitude")
    if lat is not None and lon is not None:
        try:
            found = _infer_zone_from_latlon(float(lat), float(lon))
            if found is not None:
                return found[1], InferredOffset(float(lat), float(lon), found[0])
        except (ValueError, TypeError):
            pass
        # lat/lon are present but inference produced nothing. The usual cause
        # is that the inference libraries aren't installed (they're declared
        # dependencies, but an ad-hoc env may lack them). Name the fix instead
        # of emitting the generic message that points back at lat/lon.
        if not _utc_inference_available():
            raise ValueError(
                "Cannot infer the UTC offset from Site.latitude / "
                "Site.longitude because the 'timezonefinder' and/or 'pytz' "
                "packages are not installed. Install them with "
                "`pip install timezonefinder pytz` (they are declared "
                "dependencies, so `uv sync` provides them too), or set "
                "Site.utc_offset explicitly in the metadata "
                "(e.g., utc_offset = +01:00)."
            )
    raise ValueError(
        "Cannot determine UTC offset. Set Site.utc_offset in the metadata "
        "file (e.g., utc_offset = +01:00), or ensure Site.latitude and "
        "Site.longitude are set so the offset can be inferred."
    )


# ---------------------------------------------------------------------------
# Timestamp conversion
# ---------------------------------------------------------------------------

_INPUT_TIMESTAMP_TYPES = {"local_standard", "utc", "fixed_offset", "local_with_dst"}
_INPUT_TIMESTAMP_REFERENCES = {"start", "end"}


#: Keys already reported as undeclared, so an assumption is announced once
#: per run rather than once per file.
_ASSUMED_WARNED: set[str] = set()

#: What the engine assumes for an undeclared time key, and what the
#: assumption costs if wrong. Announced when the key is first USED to place
#: a file (``FileClock.readings`` for a name, ``place_instant`` for a logger
#: stamp), not when the metadata is read: a TOB1 file is placed by its own
#: time stamps and reads ``input_timestamp`` alone, so the two keys a name
#: needs were warned about on every TOB1 onboard and run for nothing
#: (REPORT-002, finding 5).
_ASSUMPTIONS: Dict[str, tuple[str, str]] = {
    "input_timestamp": (
        "local_standard",
        "a site that stamps filenames in UTC is displaced by the whole UTC "
        "offset"),
    "input_timestamp_reference": (
        "start",
        "a site whose filenames mark the END of the averaging period is "
        "displaced by one slot"),
    "file_duration": (
        "30 minutes",
        "file names that stamp the end of the file are displaced, files are "
        "checked against the wrong length, and samples are laid on the store's "
        "grid against the wrong boundary"),
}


def _assumed_value(keys: FileTimeKeys, key: str):
    """The value a state uses for an assumed time key, as the metadata would
    declare it (``file_duration`` in minutes)."""
    if key == "input_timestamp":
        return keys.input_type
    if key == "input_timestamp_reference":
        return keys.reference
    minutes = keys.file_seconds / 60
    return int(minutes) if minutes == int(minutes) else minutes


def _offset_text(offset: timedelta) -> str:
    """A UTC offset as ``Site.utc_offset`` is written: ``+01:00``."""
    seconds = int(offset.total_seconds())
    sign = "-" if seconds < 0 else "+"
    s = abs(seconds)
    return f"{sign}{s // 3600:02d}:{s % 3600 // 60:02d}"


def _note(level: str, *, code: str, subject: str, message: str,
          values: dict) -> Note:
    return Note(level=level, code=code, subject=subject, message=message,
                source="timeline", values=values)


def _warn_assumed_once(key: str) -> None:
    """Say that metadata is silent and what the assumption costs if wrong."""
    if key in _ASSUMED_WARNED:
        return
    _ASSUMED_WARNED.add(key)
    assumed, consequence = _ASSUMPTIONS[key]
    logger.warning(
        "[Site] %s is not declared; assuming '%s'. If that is wrong, %s. "
        "Declare it to remove the assumption.", key, assumed, consequence)


def _resolve_input_timestamp_type(md_flat: Dict[str, Any],
                                  assumed: list[str] | None = None) -> str:
    """Return the input timestamp convention from metadata. An undeclared
    key is appended to ``assumed`` when given, else warned about at once."""
    raw = md_flat.get("Site.input_timestamp") or md_flat.get("input_timestamp")
    if raw:
        val = str(raw).strip().lower()
        if val in _INPUT_TIMESTAMP_TYPES:
            return val
        logger.warning("Unknown input_timestamp '%s'; assuming 'local_standard'.", val)
        return "local_standard"
    # Absent, rather than unrecognised. This used to return silently, and a
    # site that stamps its filenames in UTC had every slot displaced by the
    # whole UTC offset with nothing in the log to show it.
    _note_assumed("input_timestamp", assumed)
    return "local_standard"


def _resolve_clock_offset(md_flat: dict[str, Any], input_type: str) -> timedelta | None:
    """``[Site] input_timestamp_offset`` -- the raw clock's offset from UTC --
    under ``input_timestamp = fixed_offset``; None under any other convention,
    which never reads it, and when it is not declared (the conversion then
    refuses: there is no offset to assume)."""
    if input_type != "fixed_offset":
        return None
    raw = (md_flat.get("Site.input_timestamp_offset")
           or md_flat.get("input_timestamp_offset"))
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return parse_utc_offset(str(raw))
    except ValueError:
        raise ValueError(
            f"[Site] input_timestamp_offset = {raw!r} is not a UTC offset "
            "(-06:00, UTC-6).") from None


def _note_assumed(key: str, assumed: list[str] | None) -> None:
    if assumed is None:
        _warn_assumed_once(key)
    elif key not in assumed:
        assumed.append(key)


def _resolve_input_timestamp_reference(md_flat: Dict[str, Any],
                                       assumed: list[str] | None = None) -> str:
    """Return whether raw file timestamps mark the start or end of the period.

    Reads ``Site.input_timestamp_reference`` from metadata.  Default is
    ``"start"`` (the timestamp in the filename marks the beginning of the
    averaging interval).
    """
    raw = (md_flat.get("Site.input_timestamp_reference")
           or md_flat.get("input_timestamp_reference"))
    if raw:
        val = str(raw).strip().lower()
        if val in _INPUT_TIMESTAMP_REFERENCES:
            return val
        logger.warning(
            "Unknown input_timestamp_reference '%s'; assuming 'start'.", val)
        return "start"
    _note_assumed("input_timestamp_reference", assumed)
    return "start"


#: What a raw file lasts when the metadata does not say, in minutes.
DEFAULT_FILE_DURATION_MINUTES = 30


def _resolve_file_seconds(md_flat: dict, assumed: list[str] | None = None) -> int:
    """How long a raw file lasts, in seconds: ``[Site] file_duration``, minutes.

    Acquisition metadata, like the convention of the file names it completes:
    it turns a name that stamps the END of a file into its start, it is what a
    file's row count is checked against, and it is the boundary a file's
    samples are never laid past in the store. It used to be read from
    ``[time] slot_minutes``, which is the flux averaging period -- a processing
    choice that has nothing to do with how the logger cuts its files.
    """
    raw = md_flat.get("Site.file_duration") or md_flat.get("file_duration")
    if raw is not None and str(raw).strip() != "":
        try:
            minutes = float(str(raw).strip())
        except ValueError:
            raise ValueError(
                f"[Site] file_duration = {raw!r} is not a number of minutes.") from None
        if minutes <= 0:
            raise ValueError(f"[Site] file_duration = {raw} must be positive.")
        return round(minutes * 60)
    _note_assumed("file_duration", assumed)
    return DEFAULT_FILE_DURATION_MINUTES * 60


def extract_timestamp_from_filename(filename: str, md: Dict[str, Any]) -> datetime:
    """Parse filename using ``md["file_name_template"]``, read by the
    template grammar of :mod:`fluxit.name_template` (``yyyy`` or ``yy``,
    ``mm`` and ``dd`` or ``ddd``, ``HH``, ``MM``).  Returns a **naive**
    datetime representing the timestamp as encoded in the filename.
    """
    prototype = md.get("file_name_template") or md.get("project.file_name_template")
    if not prototype:
        raise ValueError("file_name_template not defined in metadata/settings.")
    return name_template.read(filename, prototype)


def filename_ts_to_local_standard(
    ts_naive: datetime,
    input_type: str,
    utc_offset: timedelta,
    clock_offset: timedelta | None = None,
) -> datetime:
    """Convert a naive filename timestamp to local standard time.

    ``input_type`` is one of:
    * ``"local_standard"`` — already in local standard time, no conversion.
    * ``"utc"`` — add ``utc_offset``.
    * ``"fixed_offset"`` — the clock keeps ``clock_offset`` (clock time minus
      UTC, ``[Site] input_timestamp_offset``) for the whole state: a logger
      left on daylight time. Less ``clock_offset`` is UTC, plus
      ``utc_offset`` is local standard time.
    * ``"local_with_dst"`` — not yet implemented (requires DST rules).
    """
    if input_type == "local_standard":
        return ts_naive
    if input_type == "utc":
        return ts_naive + utc_offset
    if input_type == "fixed_offset":
        if clock_offset is None:
            raise ValueError(
                "input_timestamp = fixed_offset needs [Site] input_timestamp_offset, "
                "the clock's offset from UTC (-06:00 for a logger on MDT).")
        return ts_naive - clock_offset + utc_offset
    if input_type == "local_with_dst":
        raise NotImplementedError(
            "input_timestamp = local_with_dst requires DST rules and is not yet supported. "
            "Use local_standard, utc, or fixed_offset with input_timestamp_offset."
        )
    return ts_naive


def local_standard_to_utc_epoch(ts_local: datetime, utc_offset: timedelta) -> int:
    """Convert a naive local-standard datetime to a UTC epoch integer."""
    ts_utc = ts_local - utc_offset
    return int(ts_utc.replace(tzinfo=timezone.utc).timestamp())


def utc_epoch_to_local_standard(ts_utc: int, utc_offset: timedelta) -> datetime:
    """Convert a UTC epoch integer to a naive local-standard datetime."""
    return datetime.fromtimestamp(ts_utc, tz=timezone.utc).replace(tzinfo=None) + utc_offset


def floor_to_slot(ts_epoch: int, slot_seconds: int) -> int:
    return ts_epoch - (ts_epoch % slot_seconds)


def label_local(ts_local: datetime, slot_seconds: int) -> str:
    """End-of-period label in local standard time, no timezone suffix."""
    end = ts_local + timedelta(seconds=slot_seconds)
    return end.strftime("%Y%m%d_%H%M")


def label_local_from_epoch(ts_utc: int, utc_offset: timedelta, slot_seconds: int) -> str:
    """End-of-period label from a UTC epoch."""
    ts_local = utc_epoch_to_local_standard(ts_utc, utc_offset)
    return label_local(ts_local, slot_seconds)


# ---------------------------------------------------------------------------
# Placing a file in time
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FileTimeKeys:
    """What places a raw file on the time axis, as one metadata state
    declares it."""
    template: Optional[str]
    utc_offset: timedelta
    input_type: str
    reference: str
    file_seconds: int = DEFAULT_FILE_DURATION_MINUTES * 60
    #: The keys the metadata did not declare, so these are assumptions
    #: (``_ASSUMPTIONS``); announced when a placement first uses them.
    assumed: tuple[str, ...] = ()
    #: Where ``utc_offset`` came from when the metadata does not declare it
    #: and it was inferred from the position; None when it was declared.
    offset_source: InferredOffset | None = field(default=None, compare=False)
    #: The clock's own offset from UTC under ``input_type = fixed_offset``
    #: (``[Site] input_timestamp_offset``); None under any other convention.
    clock_offset: timedelta | None = None

    @property
    def placement(self) -> tuple:
        """Everything but the template: what turns a parsed name into UTC. The
        file duration is part of it only where it moves the result, under an
        end reference."""
        return (self.utc_offset, self.input_type, self.reference,
                self.file_seconds if self.reference == "end" else None,
                self.clock_offset)

    def to_local_standard(self, ts_naive: datetime) -> datetime:
        """A naive stamp of this state's clock in local standard time."""
        return filename_ts_to_local_standard(
            ts_naive, self.input_type, self.utc_offset, self.clock_offset)

    def announce(self, *keys: str) -> None:
        """Warn, once per run, about each of ``keys`` this state assumed."""
        for key in keys:
            if key in self.assumed:
                _warn_assumed_once(key)


#: What placing a FILE NAME reads; a logger stamp (``place_instant``) reads
#: the convention alone.
_NAME_KEYS = ("input_timestamp", "input_timestamp_reference", "file_duration")


def _file_time_keys(flat: Dict[str, Any], cfg: Dict[str, Any] | None) -> FileTimeKeys:
    template = ((cfg.get("project.file_name_template") if cfg else None)
                or flat.get("project.file_name_template")
                or flat.get("file_name_template"))
    assumed: list[str] = []
    offset, source = _resolve_utc_offset_and_source(flat, cfg)
    input_type = _resolve_input_timestamp_type(flat, assumed)
    return FileTimeKeys(template or None, offset, input_type,
                        _resolve_input_timestamp_reference(flat, assumed),
                        _resolve_file_seconds(flat, assumed),
                        tuple(assumed), source,
                        _resolve_clock_offset(flat, input_type))


def naive_file_time_to_utc(ts_naive: datetime, keys: FileTimeKeys) -> int:
    """UTC epoch of the start of the file a name stamps, under one state's keys."""
    if keys.reference == "end":
        ts_naive = ts_naive - timedelta(seconds=keys.file_seconds)
    return local_standard_to_utc_epoch(keys.to_local_standard(ts_naive), keys.utc_offset)


def naive_clock_shift(keys: FileTimeKeys) -> int:
    """Seconds to SUBTRACT from a naive logger time to get UTC, under one
    state's keys -- through the same helpers that place a file name, so the
    two can never disagree."""
    probe = datetime(2000, 1, 1, 12, 0)  # noqa: DTZ001 -- a logger's clock has no zone
    utc = local_standard_to_utc_epoch(keys.to_local_standard(probe), keys.utc_offset)
    # The probe's naive epoch, never datetime.timestamp(), which would apply
    # the MACHINE's zone.
    return int((probe - datetime(1970, 1, 1)).total_seconds()) - utc  # noqa: DTZ001


def file_period_end_utc(start_utc: int, keys: FileTimeKeys) -> int:
    """The file-duration boundary after ``start_utc``, on the logger's clock.

    Loggers cut their files on a regular grid of their own clock -- the half
    hour, midnight -- so that is where a file ends, whether it started on the
    grid or was restarted inside a period. Taken on the naive clock because a
    daily file ends at the logger's midnight, not UTC's.
    """
    shift = naive_clock_shift(keys)
    naive = int(start_utc) + shift
    return (naive // keys.file_seconds + 1) * keys.file_seconds - shift


#: Ambiguous placements and template mismatches already reported, so each is
#: announced once per run rather than once per file.
_PLACEMENT_WARNED: set = set()


def _fmt_utc(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class FileClock:
    """The time keys of every metadata state, and the rule that places a file.

    A file name is a local time until a UTC offset, a timestamp convention and
    a start/end reference turn it into a slot, and all three -- like the
    file-name template -- are metadata that can change mid-record: a logger
    switched to UTC, a site that changed zone, a renamed logger. They were
    resolved once, from the base state, for every file.

    Each file is placed by the state in force at its own time. Which state
    that is depends on the time being found, so the reading is iterated: read
    the name under a state's keys, look up the state at that instant, and
    repeat until the placement no longer changes.
    """

    def __init__(self, starts: List[int], keys: List[FileTimeKeys]):
        # keys[0] holds before starts[0]; keys[k] holds from starts[k-1].
        self._starts = [int(t) for t in starts]
        self._keys = list(keys)
        # Both are read for every file placed and depend on the states alone,
        # which do not change after this: worked out once, here.
        self._templates: list[str] = []
        for k in self._keys:
            if k.template and k.template not in self._templates:
                self._templates.append(k.template)
        self._distinct: list[FileTimeKeys] = []
        seen: set = set()
        for k in self._keys:
            if k.placement not in seen:
                seen.add(k.placement)
                self._distinct.append(k)
        # The assumed name keys a placement used, by (key, value), in the
        # order first used: what assumption_notes() reports.
        self._assumed_used: dict[tuple[str, Any], None] = {}

    @classmethod
    def from_index(cls, md_index: dict, cfg: Dict[str, Any] | None = None) -> "FileClock":
        from fluxit.metadata import md_effective_resolver, timeline_state_times
        times = timeline_state_times(md_index)
        state_at = md_effective_resolver(md_index)      # the states in time order
        first = state_at((times[0] - 1) if times else 0)
        keys = [_file_time_keys(first, cfg)]
        keys += [_file_time_keys(state_at(t), cfg) for t in times]
        return cls(times, keys)

    @classmethod
    def single(cls, flat: Dict[str, Any] | None,
               cfg: Dict[str, Any] | None = None) -> "FileClock":
        return cls([], [_file_time_keys(flat or {}, cfg)])

    # ── States ────────────────────────────────────────────────────────

    @property
    def n_states(self) -> int:
        return len(self._keys)

    def keys(self, i: int) -> FileTimeKeys:
        return self._keys[i]

    def start(self, i: int) -> int | None:
        """When state ``i`` begins; None for the first, which has no start."""
        return self._starts[i - 1] if i > 0 else None

    def state_time(self, i: int) -> int:
        """A timestamp at which state ``i`` is in force."""
        if i > 0:
            return self._starts[i - 1]
        return (self._starts[0] - 1) if self._starts else 0

    @property
    def templates(self) -> List[str]:
        return list(self._templates)

    def keys_at(self, ts_utc: int) -> FileTimeKeys:
        return self._keys[bisect.bisect_right(self._starts, int(ts_utc))]

    # ── Placement ─────────────────────────────────────────────────────

    def readings(self, filename: str):
        """``(template, [(file_start_utc, keys, lands_in_its_state), ...])``,
        one reading per distinct placement, for the first template that
        matches the name; None when none does."""
        for template in self.templates:
            try:
                naive = extract_timestamp_from_filename(
                    filename, {"file_name_template": template})
            except ValueError:
                continue
            for k in self._distinct_placements():
                k.announce(*_NAME_KEYS)
                self._use_assumed(k, _NAME_KEYS)
            return template, self._readings(
                lambda k, naive=naive: naive_file_time_to_utc(naive, k))
        return None

    def reads_name(self, filename: str) -> bool:
        """True when a file-name template of the metadata reads a time from
        the name, i.e. the file is one the metadata describes."""
        return self.reading_template(filename) is not None

    def reading_template(self, filename: str) -> str | None:
        """The first file-name template of the metadata that reads a time from
        the name; None when none does."""
        for template in self.templates:
            try:
                extract_timestamp_from_filename(
                    filename, {"file_name_template": template})
            except ValueError:
                continue
            return template
        return None

    def is_decided(self, filename: str) -> bool:
        """True when exactly one reading of the name lands in its own state."""
        found = self.readings(filename)
        return found is not None and sum(ok for _t, _k, ok in found[1]) == 1

    def place(self, filename: str, near: int | None = None):
        """``(file_start_utc, keys)`` for a file name, ``keys`` being the
        state in force at that time; None when no state's template matches.

        ``near`` is an independent UTC time for the file -- a GHG payload's
        first sample -- and decides between readings the name leaves open.
        """
        found = self.readings(filename)
        if found is None:
            return None
        template, readings = found
        ts, keys = self._choose(filename, readings, near)
        if keys.template and keys.template != template:
            self._warn_template(filename, template, keys.template, ts)
        return ts, keys

    def place_instant(self, ts_naive: datetime):
        """``(utc_epoch, keys)`` for a logger's naive sample stamp, which has
        no start/end reference."""
        def to_utc(k: FileTimeKeys) -> int:
            return local_standard_to_utc_epoch(k.to_local_standard(ts_naive), k.utc_offset)
        for k in self._distinct_placements():
            k.announce("input_timestamp")
            self._use_assumed(k, ("input_timestamp",))
        return self._choose(str(ts_naive), self._readings(to_utc), None)

    # ── What was assumed ──────────────────────────────────────────────

    def _use_assumed(self, k: FileTimeKeys, keys: tuple[str, ...]) -> None:
        for key in keys:
            if key in k.assumed:
                self._assumed_used.setdefault((key, _assumed_value(k, key)), None)

    def assumption_notes(self) -> list[Note]:
        """What placing files through this clock assumed, as coded notes
        (:mod:`fluxit.notes`), once per key and value: a UTC offset inferred
        from the position (``utc-offset-inferred``, from every state that
        infers one) and each undeclared time key a placement used
        (``time-key-assumed``, as :meth:`FileTimeKeys.announce` warns). The
        log lines stay; a note never changes the value used."""
        notes = []
        offsets: set[str] = set()
        for k in self._keys:
            src = k.offset_source
            value = _offset_text(k.utc_offset)
            if src is None or value in offsets:
                continue
            offsets.add(value)
            notes.append(_note(
                "warning", code="utc-offset-inferred", subject="Site.utc_offset",
                message=(f"[Site] utc_offset is not declared; inferred UTC{value} "
                         f"from latitude {src.latitude:.4f}, longitude "
                         f"{src.longitude:.4f} (time zone {src.time_zone}, "
                         "standard time). Declare it to remove the assumption."),
                values={"utc_offset": value, "latitude": src.latitude,
                        "longitude": src.longitude, "time_zone": src.time_zone}))
        for key, value in self._assumed_used:
            assumed, consequence = _ASSUMPTIONS[key]
            notes.append(_note(
                "warning", code="time-key-assumed", subject=f"Site.{key}",
                message=(f"[Site] {key} is not declared; assuming '{assumed}'. "
                         f"If that is wrong, {consequence}. Declare it to "
                         "remove the assumption."),
                values={"value": value}))
        return notes

    def _distinct_placements(self) -> List[FileTimeKeys]:
        """The first state of each distinct placement, in state order."""
        return self._distinct

    def _readings(self, to_utc) -> list:
        out = []
        for k in self._distinct_placements():
            ts = int(to_utc(k))
            out.append((ts, k, self.keys_at(ts).placement == k.placement))
        return out

    def _choose(self, what: str, readings: list, near: int | None):
        """Keep the reading that lands in a state with its own placement.

        Exactly one does, away from a change. Where a change is dated, a name
        can read validly under two states -- the change repeats local times,
        as a zone moving west does, or a switch from local time to UTC east of
        Greenwich -- or under none: the change skips times, or is dated inside
        the time the file covers. A name alone cannot decide; ``near`` can,
        and without it the earliest reading is taken and the choice reported
        once.
        """
        valid = sorted({ts for ts, _k, ok in readings if ok})
        if len(valid) == 1:
            return valid[0], self.keys_at(valid[0])
        candidates = valid or sorted(ts for ts, _k, _ok in readings)
        if near is not None:
            ts = min(candidates, key=lambda t: (abs(t - int(near)), t))
            if abs(ts - int(near)) > self.keys_at(ts).file_seconds / 2:
                warn_key = ("far", what)
                if warn_key not in _PLACEMENT_WARNED:
                    _PLACEMENT_WARNED.add(warn_key)
                    logger.warning(
                        "%s: its own first sample is at %s, and no reading of its "
                        "name is within half a file of it. Placed at %s.",
                        what, _fmt_utc(int(near)), _fmt_utc(ts))
            return ts, self.keys_at(ts)
        ts = candidates[0]
        kind = "repeated" if valid else "skipped"
        warn_key = (kind, tuple(k.placement for _, k, _ok in readings))
        if warn_key not in _PLACEMENT_WARNED:
            _PLACEMENT_WARNED.add(warn_key)
            shown = " or ".join(
                f"{_fmt_utc(t)} (utc_offset {k.utc_offset}, {k.input_type}, "
                f"{k.reference})" for t, k, _ok in readings
                if kind == "skipped" or t in valid)
            if kind == "repeated":
                cause = ("each of which falls in the metadata state that reads it: "
                         "the change between them repeats local times")
            else:
                cause = ("none of which falls in the metadata state that reads it: "
                         "a change of Site.utc_offset, input_timestamp or "
                         "input_timestamp_reference is dated inside the time it covers")
            logger.warning(
                "%s reads as %s, %s. The name alone cannot decide; placed at the "
                "earliest, %s. Files like it are placed the same way without "
                "a further warning.", what, shown, cause, _fmt_utc(ts))
        return ts, self.keys_at(ts)

    def local_to_utc(self, naive_epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """UTC epochs and state indices for naive local-standard epoch seconds
        (a biomet table's timestamps), each read with the UTC offset in force
        at its own time -- by the same rule as ``_choose``."""
        naive = np.asarray(naive_epochs, dtype="int64")
        starts = np.asarray(self._starts, dtype="int64")
        state_offsets = np.array([int(k.utc_offset.total_seconds()) for k in self._keys],
                                 dtype="int64")
        offsets = np.unique(state_offsets)
        readings = naive[None, :] - offsets[:, None]
        valid = state_offsets[np.searchsorted(starts, readings, side="right")] \
            == offsets[:, None]
        n_valid = valid.sum(axis=0)
        earliest_valid = np.where(valid, readings, np.iinfo("int64").max).min(axis=0)
        utc = np.where(n_valid > 0, earliest_valid, readings.min(axis=0))
        idx = np.searchsorted(starts, utc, side="right")
        n_undecided = int((n_valid != 1).sum())
        warn_key = ("table", tuple(self._starts))
        if n_undecided and warn_key not in _PLACEMENT_WARNED:
            _PLACEMENT_WARNED.add(warn_key)
            logger.warning(
                "%d biomet record(s) read validly under more than one UTC offset, "
                "or under none, where a change of Site.utc_offset is dated; each "
                "is placed at its earliest reading.", n_undecided)
        return utc, idx

    @staticmethod
    def _warn_template(filename: str, named: str, declared: str, ts: int) -> None:
        try:
            extract_timestamp_from_filename(filename, {"file_name_template": declared})
            return
        except ValueError:
            pass
        warn_key = ("template", named, declared)
        if warn_key in _PLACEMENT_WARNED:
            return
        _PLACEMENT_WARNED.add(warn_key)
        logger.warning(
            "%s is named like '%s', but the metadata in force at its slot (%s) "
            "declares file_name_template '%s'. It is placed by its name; check "
            "the date of the template change.", filename, named, _fmt_utc(ts),
            declared)


class SlotSource(Enum):
    RAW_FILE = "raw_file"
    STORE = "store"


@dataclass
class Slot:
    timestamp: int
    ts_label: str
    source: SlotSource = SlotSource.RAW_FILE
    file_path: Optional[pathlib.Path] = None
    store_dir: Optional[pathlib.Path] = None
    window_seconds: int = 1800
    # What the slot's data IS, for the statistics reuse cache: a store slot's
    # reduction fingerprint (``reduce._slot_fingerprints`` -- the source
    # file's hash, the resolved metadata, the recipe, the biomet sources, the
    # species registry, the slot length), stamped by ``run.main`` as the
    # store stands at process time. A raw-file slot carries nothing here: its
    # identity is the file's hash, taken when a cache entry has to be checked.
    identity: Optional[str] = None
    # The slot's resolved metadata as one signature (``reuse.metadata_signature``)
    # and, for a store slot, the fingerprint an entry must carry to be reused
    # (``reuse.slot_fingerprint`` over the cache identity, ``identity`` and
    # ``md_signature``); a raw-file slot's fingerprint is computed in
    # ``slot_task``, where the file is hashed. Both stamped by ``run.main``.
    md_signature: Optional[str] = None
    fingerprint: Optional[str] = None


def check_raw_name_collisions(files, clock: FileClock) -> None:
    """Refuse two distinct raw files with one bare name among those a run
    reads (:func:`fluxit.io.check_name_collisions`).

    A file is read when a template of the metadata reads its name, or when it
    is placed by its payload (``fluxit.campbell``). Other files under the
    sources -- a ``desktop.ini`` in every folder, a README beside each year --
    may share a name freely: nothing reads them. Only repeated names are
    looked at, so the common case costs one pass over the names.
    """
    by_name: dict[str, list[str]] = {}
    for f in files:
        by_name.setdefault(pathlib.Path(f).name, []).append(str(f))
    repeated = {n: ps for n, ps in by_name.items() if len(ps) > 1}
    if not repeated:
        return
    read: list[str] = []
    for name, paths in repeated.items():
        if clock.reads_name(name):
            read.extend(paths)
        else:
            from fluxit.campbell import placed_by_payload
            read.extend(p for p in paths if placed_by_payload(p) is not None)
    check_name_collisions(read)


def declared_raw(path, clock: FileClock) -> bool:
    """Whether a file under the raw sources is raw data of the kind the
    metadata declares -- asked of a file its payload does not place (a
    Campbell binary, text holding several days whose stamps a profile reads),
    the same way by onboarding and the pre-flight, so the two agree on the
    file set (docs/design/onboarding-preflight.md, *Which files*).

    A name a template reads, with the template's extension, is: it is the
    file the template describes, and a short or broken one is what the
    pre-flight is for. Any other file is sniffed by :mod:`fluxit.identify`
    and is declared raw when its kind is one the templates' readers take
    (:func:`fluxit.identify.template_raw_kinds`): an archive or a raw table
    under a name the templates do not read, which is worth a warning. The
    rest -- an EddyPro ``.metadata`` beside the archives, an INI, a biomet
    CSV, anything unrecognised, or a name a template reads under another
    extension because the template writes it with ``?`` -- is not.
    """
    p = pathlib.Path(path)
    template = clock.reading_template(p.name)
    if template is not None and p.suffix.lower() == pathlib.PurePath(template).suffix.lower():
        return True
    from fluxit.identify import identify_file, template_raw_kinds
    declared: set[str] = set()
    for t in ([template] if template is not None else clock.templates):
        declared |= template_raw_kinds(t)
    return identify_file(p).kind in declared


def build_timeline(syscfg: SysCfg, md_flat_base: Dict[str, Any],
                   md_index: dict | None = None) -> List[Slot]:
    """The slots of a store-less run, from the raw files' names.

    With ``md_index`` each file is placed by the metadata state in force at
    its own time (``FileClock``); without it, by ``md_flat_base`` alone.
    """
    clock = (FileClock.from_index(md_index, syscfg.cfg) if md_index is not None
             else FileClock.single(md_flat_base, syscfg.cfg))
    if not clock.templates:
        raise ValueError("file_name_template missing in [project] or global metadata.")

    files = find_source_files(sources_of(syscfg), glob_pattern=syscfg.glob_pattern)
    if not files:
        logger.info("No input files found.")
        return []
    check_raw_name_collisions(files, clock)

    def _parse_window(value: str | None):
        if not value:
            return None
        try:
            return datetime.fromisoformat(value)
        except Exception:
            pass
        try:
            return datetime.strptime(value, "%Y-%m-%d")
        except Exception:
            return None

    start_dt = _parse_window(syscfg.cfg.get("project.start_date"))
    end_dt = _parse_window(syscfg.cfg.get("project.end_date"))

    ts_to_path: Dict[int, pathlib.Path] = {}
    for f in files:
        p = pathlib.Path(f)
        placed = clock.place(p.name)
        if placed is None:
            continue
        ts_utc, keys = placed
        if keys.file_seconds != syscfg.slot_seconds:
            # Streaming computes one flux per raw file, so the slot is the
            # file here by construction. Any other slot is a read of the
            # store's chunks.
            raise ValueError(
                f"[time] slot_minutes = {syscfg.slot_seconds // 60} but the raw "
                f"files last {keys.file_seconds // 60} minutes ([Site] "
                "file_duration). Without a store a flux is computed per file: "
                "set io.store_dir, or slot_minutes to the file duration.")
        utc_offset = keys.utc_offset
        slot_utc = floor_to_slot(ts_utc, syscfg.slot_seconds)

        if start_dt or end_dt:
            # start_date / end_date are in local standard time.
            # Semantics: start_date = start of FIRST slot,
            #            end_date   = end   of LAST  slot.
            slot_local = utc_epoch_to_local_standard(slot_utc, utc_offset)
            slot_end = slot_local + timedelta(seconds=syscfg.slot_seconds)
            if start_dt and slot_local < start_dt:
                continue
            if end_dt and slot_end > end_dt:
                continue

        label = label_local_from_epoch(slot_utc, utc_offset, syscfg.slot_seconds)

        if slot_utc in ts_to_path:
            logger.warning(
                "Duplicate file for slot %s (%s vs %s); keeping first.",
                label,
                ts_to_path[slot_utc],
                p,
            )
        else:
            ts_to_path[slot_utc] = p

    if not ts_to_path:
        logger.info("No parsable timestamps found in filenames.")
        return []

    # Continuous, like the store timeline: every slot from the first file's to
    # the last file's, the ones without a file carrying file_path=None. The
    # dispatcher skips those and the writer emits them as status="missing",
    # reason="no_file" rows, so the output is a gap-free half-hourly series.
    slots: List[Slot] = []
    step = syscfg.slot_seconds
    first, last = min(ts_to_path), max(ts_to_path)
    n_missing = 0
    for ts_utc in range(first, last + step, step):
        label = label_local_from_epoch(ts_utc, clock.keys_at(ts_utc).utc_offset, step)
        path = ts_to_path.get(ts_utc)
        if path is None:
            n_missing += 1
        slots.append(Slot(timestamp=ts_utc, ts_label=label, file_path=path))

    logger.info(
        "Timeline: %d slots (%ds) from %s to %s; %d without a raw file",
        len(slots),
        syscfg.slot_seconds,
        slots[0].ts_label,
        slots[-1].ts_label,
        n_missing,
    )
    return slots


def build_timeline_from_store(syscfg: SysCfg, slot_metadata=None) -> List[Slot]:
    """Build a timeline of flux windows from a .fluxit store.

    Generates continuous slots at ``syscfg.slot_seconds`` intervals
    spanning the entire store date range.  Each Slot has ``store_dir``
    set and ``file_path=None``.

    Each label and the start/end-date filter use the UTC offset of the
    metadata the store holds for that slot (``slot_metadata``, read from the
    store when not given), so a record whose offset changed is labelled in
    the offset in force at each slot rather than the first one.
    """
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.store import Store

    store = Store.open(syscfg.store_dir)
    time_range = store.time_range()
    if time_range is None:
        logger.info("Store has no data files.")
        return []

    if slot_metadata is None:
        slot_metadata = SlotMetadata.from_store(store)
    offsets: Dict[int, timedelta] = {}

    def offset_at(ts: int) -> timedelta:
        if not len(slot_metadata):
            return _resolve_utc_offset({}, syscfg.cfg)
        i = slot_metadata.state_index_at(ts)
        if i not in offsets:
            offsets[i] = _resolve_utc_offset(slot_metadata.state(i), syscfg.cfg)
        return offsets[i]

    first_ts, last_ts = time_range

    # Floor to slot boundary
    ws = syscfg.slot_seconds
    start = floor_to_slot(first_ts, ws)
    end = floor_to_slot(last_ts, ws)

    # Apply date range filters (dates are in local standard time)
    def _parse_window(value):
        if not value:
            return None
        try:
            return datetime.fromisoformat(value)
        except Exception:
            pass
        try:
            return datetime.strptime(value, "%Y-%m-%d")
        except Exception:
            return None

    start_dt = _parse_window(syscfg.cfg.get("project.start_date") if syscfg.cfg else None)
    end_dt = _parse_window(syscfg.cfg.get("project.end_date") if syscfg.cfg else None)

    slots: List[Slot] = []
    ts = start
    while ts <= end:
        utc_offset = offset_at(ts)
        slot_local = utc_epoch_to_local_standard(ts, utc_offset)
        # end_date semantics: end of the LAST slot, so a slot whose
        # window end exceeds end_date is excluded.
        slot_end = slot_local + timedelta(seconds=ws)
        if start_dt and slot_local < start_dt:
            ts += ws
            continue
        if end_dt and slot_end > end_dt:
            break

        label = label_local_from_epoch(ts, utc_offset, ws)
        slots.append(Slot(
            timestamp=ts,
            ts_label=label,
            source=SlotSource.STORE,
            store_dir=syscfg.store_dir,
            window_seconds=ws,
        ))
        ts += ws

    if slots:
        logger.info(
            "Timeline from store: %d slots (%ds windows) from %s to %s",
            len(slots), ws, slots[0].ts_label, slots[-1].ts_label,
        )
    else:
        logger.info("No slots generated from store.")

    return slots

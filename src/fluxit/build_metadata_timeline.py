"""Metadata timeline builder — every source converges here.

The metadata timeline is FluxIT's canonical metadata object: a
time-indexed sequence of metadata states at slot resolution. Its
serialized form is deliberately NOT a new format — it is the existing
pair the engine already consumes (``[metadata] base_file`` INI +
``changes.path`` wide CSV), which ``build_md_index`` turns into the
in-memory per-slot timeline. This module is the builder's home, one
mode per source:

1. a single metadata INI            → constant timeline (validate only);
2. metadata INI + change-log CSV    → piecewise timeline (validate only;
   ep2fluxit converts EddyPro static + dynamic metadata into this pair);
3. LI-COR ``.ghg`` archives → the timeline is SCRAPED. The archives are
   a set of sources, each a folder (walked recursively, as onboarding
   walks ``io.raw_data_dir``) or a single archive; the result is the one a
   flat folder holding their union gives. Only the embedded EddyPro
   ``.metadata`` member of each archive is
   read (the high-frequency data payload never is), translated through
   the :mod:`fluxit.ep2fluxit` dialect layer, deduplicated
   (byte-identical consecutive states collapse BEFORE conversion, so a
   year of archives costs a handful of conversions), and emitted as the
   base INI + changes CSV pair. The meaning of the columns is the
   ``.metadata``'s alone: the converter is given no raw sample, because a
   ``.data`` member's first line is its preamble (``Model:``), which names
   no column. An archive holding several file
   periods (``fluxit.ghg_archive``) is read period by period: each
   period's ``.metadata`` is dated by its own member's name, as a
   one-period archive is by its own. Each ``.metadata``'s ``[Timing]
   file_duration`` is declared as ``[Site] file_duration``, which the
   conversion leaves out.

4. Campbell TAR archives → the timeline is read from their Metadata
   tables OVER AN AUTHORED BASE (``docs/DESIGN.md`` D44). The table names
   no instrument, so the caller gives the base INI that describes them and
   the handle of each role the table addresses (``sonic``,
   ``co2_h2o_analyser``, ``ch4_analyser``). Every archive's Metadata record
   (and a loose configuration table's) is mapped by
   :mod:`fluxit.campbell_station` with its refusals, ordered by record time,
   consecutive identical states collapsed; the first fills the base where
   the base has none, every later difference is a changes CSV row dated at
   the start of its archive's data. A record whose hemisphere codes are
   neither +1 nor -1 is refused whole (:func:`tar_record_refusal`).
   Archives not taken are listed, never fatal.

Every mode validates the assembled timeline
(:mod:`fluxit.metadata_validation`); the report is part of the result —
in a UI it becomes a review checklist, headless it is
printed. Validation gates onboarding.

Known limitation: the wide changes format cannot express the REMOVAL of
a key (an empty CSV cell reads back as missing) — a key that disappears
between states keeps its previous value, and the scrape notes it.

CLI::

    # mode 3: scrape .ghg archives: one or more folders and/or archives
    python -m fluxit.build_metadata_timeline --from-ghg <folder|archive> [...]
        --out-dir <dir> [--id SITE] [--input-timezone UTC]

    # mode 4: Campbell TAR archives over an authored base
    python -m fluxit.build_metadata_timeline --from-tar <folder|archive> [...]
        --authored-base <base.ini> --handle sonic=<h> [--handle ...]
        --out-dir <dir> [--id SITE]

    # modes 1-2: validate an existing timeline (no project.ini needed)
    python -m fluxit.build_metadata_timeline --base <metadata.ini>
        [--changes <changes.csv>] [--changes-format wide|long]
"""
from __future__ import annotations

import argparse
import configparser
import csv
import dataclasses
import hashlib
import itertools
import json
import logging
import math
import pathlib
import re
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Mapping, Sequence
from datetime import timezone

import numpy as np
import pandas as pd

from fluxit import ghg_archive, name_template
from fluxit.ep2fluxit._metadata import convert_metadata
from fluxit.io import (
    as_sources,
    check_name_collisions,
    describe_sources,
    find_source_files,
)
from fluxit.metadata import (
    build_md_index,
    load_metadata_base_ini,
    load_metadata_changes,
)
from fluxit.metadata_validation import Finding, ValidationReport, validate_md_index
from fluxit.notes import Note, drop_repeats, note_from_caveat
from fluxit.timeline import _resolve_clock_offset

logger = logging.getLogger("fluxit")


def _note(level: str, *, code: str, subject: str, message: str) -> Note:
    """One of the scrape's own notes (``fluxit.notes.NOTE_CODES``)."""
    return Note(level=level, code=code, subject=subject, message=message)


class ScrapeCancelled(Exception):
    """Raised when a ``progress`` callback returns False."""


# EP archive naming: 2016-06-01T053000_AIU-0838.ghg
_TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2})(\d{2})(\d{2})")


# ─────────────────────────────────────────────────────────────────────
# Telemetry keys — live readings EddyPro writes into per-file metadata
# ─────────────────────────────────────────────────────────────────────
# EddyPro's `.metadata` block carries some LIVE READINGS alongside genuine
# configuration. Treated as metadata they manufacture a new "state" per
# archive and bury the handful of real transitions: US-Jo3 2021 scraped to
# 1437 states from 2711 archives, 1433 of them GPS wobble, for a 232 kB
# validation report. Held fixed, the same folder has 5 states.
#
# Site position is telemetry by product decision — a station does not move,
# and location is the one metadata FluxIT does not allow to vary. Closed-path
# analyser flow rate is a live reading off the pump, not a setting.
#
# The BASE state keeps the first observed value, so the timeline still
# carries a position and a flow rate. Later variation is reported once, as a
# summary finding hinting at its shape, rather than as thousands of states.
_TELEMETRY_KEYS = frozenset({
    "Site.latitude",
    "Site.longitude",
    "Site.elevation",
})

_TELEMETRY_KEY_RE = re.compile(r"^instrument\.[^.]+\.flow_rate$")

# The header line ep2fluxit writes naming the file it converted.
_CONVERTED_FROM_RE = re.compile(r"(?m)^; CONVERTED FROM EDDYPRO  \(.*\)$")

# Degrees -> metres, for reporting GPS spread in units a reader can judge.
_M_PER_DEG_LAT = 111_320.0

# Below this many observations, "step" and "drift" are indistinguishable
# from a run of luck, so everything reads as jitter.
_MIN_OBSERVATIONS_FOR_SHAPE = 30

# The smallest change worth calling real, per key, in the key's own
# units. Statistics are scale-blind: a GPS sitting still for a week and
# then still for another week four metres away is a beautifully
# significant step and a physically meaningless one. A relocation moves
# a tower hundreds of metres; GPS scatter is metres, and its altitude
# channel is worse than its horizontal one.
_SHAPE_FLOORS = {
    "Site.latitude": 200.0 / _M_PER_DEG_LAT,     # ~200 m
    "Site.longitude": 200.0 / _M_PER_DEG_LAT,    # ~200 m at the equator
    "Site.elevation": 50.0,                      # m
}

# Closed-path flow rates sit around 10-20 L/min; a reconfiguration moves
# them by litres, while pump ripple is tenths.
_FLOW_RATE_FLOOR = 3.0


def _shape_floor(key: str) -> float:
    if key in _SHAPE_FLOORS:
        return _SHAPE_FLOORS[key]
    return _FLOW_RATE_FLOOR if _TELEMETRY_KEY_RE.match(key) else 0.0


def _is_telemetry_key(key: str) -> bool:
    """True for keys whose per-file variation is a reading, not a change."""
    return key in _TELEMETRY_KEYS or bool(_TELEMETRY_KEY_RE.match(key))


def _strip_telemetry(flat: dict) -> dict:
    return {k: v for k, v in flat.items() if not _is_telemetry_key(k)}


def classify_telemetry_variation(values: list[float], *,
                                 floor: float = 0.0) -> tuple[str, str]:
    """Hint at the shape of a varying telemetry series, ordered in time.

    Returns ``(kind, detail)`` with kind one of:

    ``jitter``  scatter about a stable level — GPS noise, pump ripple.
    ``step``    a sustained level shift at one point — a relocation, or an
                analyser reconfigured.
    ``drift``   a sustained monotonic move across the record — a settling
                tower, a clogging filter.

    ``floor`` is the smallest change worth calling real, in the series' own
    units. It exists because the statistics alone are scale-blind: a GPS
    sitting still for a week and then still for another week, four metres
    away, is a beautifully significant step and a physically meaningless
    one. Below the floor everything reads as jitter.

    This is a **hint**, not a determination: it exists so a reviewer knows
    which variations deserve a look, and it is deliberately biased towards
    calling things jitter, since that is what nearly all of them are. The
    caller reports the series either way; nothing is decided on this label.
    """
    n = len(values)
    if n < 4:
        return "jitter", "too few observations to characterise"

    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 4 or float(np.ptp(arr)) == 0.0:
        return "jitter", "no variation"

    n = arr.size

    # Physically trivial variation is jitter whatever the statistics say.
    extent = float(np.ptp(arr))
    if floor and extent < floor:
        return "jitter", (f"total spread {extent:.4g} is below the "
                          f"{floor:.4g} worth treating as a real change")

    # A handful of files cannot distinguish a step from a run of luck.
    if n < _MIN_OBSERVATIONS_FOR_SHAPE:
        return "jitter", (f"only {n} observation(s) — too few to tell a "
                          f"shape from chance")
    # Robust sample-to-sample noise scale: consecutive differences are
    # immune to a slow trend in a way the raw spread is not.
    diffs = np.abs(np.diff(arr))
    noise = float(np.median(diffs))
    if noise <= 0:
        noise = float(np.mean(diffs)) or float(np.ptp(arr)) / n

    # Net level change, measured on the ends rather than single points.
    q = max(1, n // 4)
    net = float(np.mean(arr[-q:]) - np.mean(arr[:q]))
    signal = abs(net) / noise if noise else 0.0

    if signal < 3.0:
        return "jitter", (f"scatter ~{noise:.4g} between consecutive files, "
                          f"no net level change")

    # Something moved. Step or drift? Find the split that best separates the
    # record into two levels, then ask whether each side is flat compared to
    # the jump between them.
    m = max(2, n // 20)
    if n - 2 * m < 1:
        return "drift", f"net change {net:+.4g} over the record"
    csum = np.concatenate([[0.0], np.cumsum(arr)])
    idx = np.arange(m, n - m)
    left = (csum[idx] - csum[0]) / idx
    right = (csum[n] - csum[idx]) / (n - idx)
    jumps = np.abs(right - left)
    k = int(idx[int(np.argmax(jumps))])
    jump = float(jumps[int(np.argmax(jumps))])

    spread = max(
        float(np.median(np.abs(arr[:k] - np.median(arr[:k])))),
        float(np.median(np.abs(arr[k:] - np.median(arr[k:])))),
    )
    flat_sides = jump > 4.0 * spread if spread > 0 else True
    concentrated = jump >= 0.6 * abs(net)

    if flat_sides and concentrated:
        return "step", (f"level shift of {jump:+.4g} at observation {k} of "
                        f"{n} ({jump / noise:.0f}x the file-to-file scatter)")
    return "drift", (f"net change {net:+.4g} across the record "
                     f"({signal:.0f}x the file-to-file scatter), not "
                     f"concentrated at one point")


def _telemetry_findings(observations: dict[str, list[float]],
                        raw_values: dict[str, list[str]]) -> list[Finding]:
    """One summary Finding per telemetry key that varied."""
    out: list[Finding] = []
    for key in sorted(observations):
        vals = observations[key]
        if len(set(raw_values[key])) <= 1:
            continue
        # An exact zero from a live reading is a dropout -- the pump off, a
        # GPS without a fix -- not a value the shape hint should explain. On
        # three of eight surveyed folders the flow rate read 0 for stretches,
        # and "0 to 15.25" classified as a step. Classify the readings that
        # exist; report the dropouts alongside.
        live = [v for v in vals if v != 0.0]
        n_zero = len(vals) - len(live)
        kind, detail = classify_telemetry_variation(
            live, floor=_shape_floor(key))
        arr = np.asarray(live, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            span = f"{arr.min():.6g} to {arr.max():.6g}"
            extent = float(np.ptp(arr))
            if key == "Site.latitude":
                span += f" (~{extent * _M_PER_DEG_LAT:.0f} m)"
            elif key == "Site.longitude":
                lat = float(np.mean(observations.get("Site.latitude", [0.0])))
                span += (f" (~{extent * _M_PER_DEG_LAT * abs(np.cos(np.radians(lat))):.0f} m)")
            elif key == "Site.elevation":
                span += f" (~{extent:.0f} m)"
        else:
            span = "unparseable"
        out.append(Finding(
            level="warning" if kind == "step" else "info",
            code=f"telemetry-{kind}",
            subject=key,
            message=(f"varies across {len(raw_values[key])} archive(s), "
                     f"{span}; looks like {kind} - {detail}. Held at the "
                     f"base-state value: this key is a live reading, not a "
                     f"metadata change, so it does not create timeline "
                     f"states."
                     + (" A step suggests a real reconfiguration; check it."
                        if kind == "step" else "")
                     + (f" {n_zero} archive(s) read exactly 0 - a dropout "
                        f"(pump off, no GPS fix), left out of the shape."
                        if n_zero else "")),
        ))
    return out


@dataclasses.dataclass
class GhgScrapeResult:
    base_text: str                      # FluxIT metadata INI (first state)
    changes_rows: list[dict]            # wide rows: {"timestamp_utc": iso, key: value}
    n_archives: int
    n_skipped: int
    n_states: int
    state_files: list[tuple[str, str]]  # ("base" | iso ts, archive filename)
    notes: list[str]                    # the scrape's own notes, as text
    caveats: list                       # ep2fluxit caveat items (base state),
    #                                     less those that repeat a check
    validation: ValidationReport

    #: One entry per moment the analyser's zero or span state changed --
    #: i.e. per calibration actually performed. Harvested from the dated
    #: ``(Calibrate ...)`` block of ``system_config/co2app.conf``; see
    #: ``calibration_csv_text``.
    calibration_events: list = dataclasses.field(default_factory=list)
    #: ``handle -> {"serial_number", "band_broadening", gas: [coeffs]}``,
    #: rendered into the base INI as ``[calibration.<handle>]``.
    calibration_curves: dict = dataclasses.field(default_factory=dict)
    #: Every note, coded (:class:`fluxit.notes.Note`): the scrape's own, then
    #: the converter's on the base state. A note a check of ``validation``
    #: already makes (same code, same subject) is not among them.
    coded_notes: list[Note] = dataclasses.field(default_factory=list)

    def notes_json(self) -> list[dict]:
        """``coded_notes`` as JSON-ready dicts (``fluxit.notes`` gives the
        shape)."""
        return [n.to_dict() for n in self.coded_notes]

    def calibration_csv_text(self) -> str:
        """A draft anchor file for the concentration-drift correction, named
        by the analyser's ``[calibration.<HANDLE>] drift_anchors``.

        The timestamps are real -- they are when the instrument says it was
        calibrated. The concentrations are not: only the operator knows what
        the analyser read and what the reference was, so they are left blank
        with the instrument's own zero/span values beside them as a note.
        A row whose ``measured`` is blank is not an anchor and the reader
        refuses it, which is the intended nudge.
        """
        if not self.calibration_events:
            return ""
        lines = [
            "# Draft calibration anchors for FluxIT's concentration-drift",
            "# correction, scraped from system_config/co2app.conf.",
            "#",
            "# The timestamps are the instrument's own record of when it was",
            "# calibrated. Fill in 'measured' (what the analyser read on the",
            "# reference gas, before the adjustment) and 'reference' (what the",
            "# gas actually was). Set cleaning=1 if the optics were cleaned.",
            "# 'h2o' is mmol/mol present during the check: 0 for dry span gas.",
            "#",
            "# The note column carries the instrument's zero and span values",
            "# before and after, which is what it changed to absorb the drift.",
            "timestamp,gas,measured,reference,units,cleaning,h2o,note",
        ]
        for ev in self.calibration_events:
            unit = "umol/mol" if ev["gas"] == "CO2" else "mmol/mol"
            lines.append(
                f"{ev['timestamp']},{ev['gas']},,,{unit},0,0,"
                f"\"{ev['note']}\"")
        return "\n".join(lines) + "\n"

    def changes_csv_text(self) -> str:
        if not self.changes_rows:
            return ""
        cols = ["timestamp_utc"] + sorted(
            {k for row in self.changes_rows for k in row} - {"timestamp_utc"})
        # Object dtype: a row that does not change a key leaves its cell
        # empty, and with an inferred dtype that NaN turns an int column into
        # float -- expected_cols = 15 would be written 15.0, which the
        # metadata_types.ini check refuses. Each value is written as it was
        # scraped.
        df = pd.DataFrame(self.changes_rows, columns=cols, dtype=object)
        return df.to_csv(index=False)


def _ts_utc_from_name(name: str, tz: str | timezone) -> int | None:
    m = _TS_RE.search(name)
    if not m:
        return None
    y, mo, dd, hh, mi, ss = m.groups()
    stamp = pd.Timestamp(f"{y}-{mo}-{dd} {hh}:{mi}:{ss}")
    try:
        stamp = stamp.tz_localize(tz).tz_convert("UTC")
    except Exception:
        return None
    return int(stamp.value // 10**9)


def _archive_slot_start(name: str, zone: str, flat: dict,
                        duration_minutes: int | None) -> int | None:
    """UTC start of the slot an archive covers, as its own metadata reads
    its name: local time in the declared ``zone``, or UTC when the metadata
    says the names are UTC, or the clock's own fixed offset under
    ``fixed_offset``; less one file duration when it says the names mark the
    end of the file."""
    itype = str(flat.get("Site.input_timestamp") or "").strip().lower()
    clock: str | timezone = "UTC" if itype == "utc" else zone
    if itype == "fixed_offset":
        offset = _resolve_clock_offset(flat, itype)
        if offset is None:
            return None
        clock = timezone(offset)
    ts = _ts_utc_from_name(name, clock)
    if ts is None:
        return None
    # To the minute, as the file-name template reads a name (yyyy mm dd HH
    # MM). Dated to the second, a change that begins at a restarted file --
    # US-Jo3's 2021-10-05T135131, the first archive under a new zone -- began
    # after the minute onboarding places that file at, which was then read
    # with the metadata before it.
    ts -= ts % 60
    reference = str(flat.get("Site.input_timestamp_reference") or "").strip().lower()
    if reference == "end":
        ts -= int(duration_minutes or 30) * 60
    return ts


def _member(zf: zipfile.ZipFile, suffix: str) -> str | None:
    for n in zf.namelist():
        low = n.lower()
        if low.endswith(suffix) and not low.endswith("-biomet" + suffix):
            return n
    return None


def _system_config_member(zf: zipfile.ZipFile, name: str) -> str | None:
    """The ``system_config/<name>`` member, which LI-COR loggers add to every
    archive and EddyPro never reads."""
    for n in zf.namelist():
        if n.replace("\\", "/").endswith(f"system_config/{name}"):
            return n
    return None


def _biomet_member(zf: zipfile.ZipFile, suffix: str) -> str | None:
    for n in zf.namelist():
        if n.lower().endswith("-biomet" + suffix):
            return n
    return None


def _payload_timezone(payload: bytes) -> str | None:
    """The ``Timezone:`` line of a .data member's preamble (IANA name): the
    zone the archive names are in, which the ``.metadata`` does not declare."""
    head = payload[:4096].decode("utf-8", errors="replace")
    for ln in head.splitlines()[:12]:
        if ln.lower().startswith("timezone:"):
            rest = ln.split("\t", 1)[1] if "\t" in ln else ln.split(":", 1)[1]
            return rest.strip() or None
    return None


def _read_clock(clocks: list, head: bytes, archive: str, member: str,
                metadata: str, zone: str) -> None:
    """Add a period's first data row to ``clocks`` as
    ``ghg_archive.clock_notes`` takes it: its ``Seconds`` with its Date and
    Time read in ``zone``, the zone that dates the period's name. Nothing is
    added when the row has nothing to compare or the zone cannot read it."""
    reading = ghg_archive.first_clock(head, archive, member, metadata)
    if reading is None:
        return
    try:
        local = pd.Timestamp(reading.naive).tz_localize(zone)
    except Exception:  # noqa: BLE001 -- as _ts_utc_from_name: an unknown zone, a skipped or repeated hour
        return
    clocks.append((reading, int(local.tz_convert("UTC").value // 10**9),
                   local.utcoffset()))


def _standard_utc_offset_str(tz: str) -> str | None:
    """``±HH:MM`` STANDARD offset of a timezone (DST removed).

    FluxIT's ``Site.utc_offset`` is defined as local *standard* time, so the
    DST component is subtracted — Australia/Sydney yields +10:00 even when
    sampled inside DST. LI-COR loggers usually declare fixed-offset zones
    (``Etc/GMT-1`` = UTC+1, POSIX sign inversion and all), where this is the
    identity.
    """
    try:
        t = pd.Timestamp("2000-01-01 12:00").tz_localize(tz)
    except Exception:
        return None
    off = t.utcoffset() - (t.dst() or pd.Timedelta(0))
    total = int(off.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    return f"{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}"


def _timezone_findings(runs: list[tuple[str, str]],
                       input_timezone: str | None) -> list[Finding]:
    """A finding when the zone the payloads declare changes along the record.

    Archive names are local timestamps in the zone the logger declares. Each
    archive is dated with its own declaration, and every change is a
    ``Site.utc_offset`` change in the timeline, by which onboarding places
    each archive. (The zone used to be read from the first archives only. In
    US-Jo3's 2021 folder the first archive and the 336 from 23 October to
    12 November declare Etc/GMT+6, the other 2374 Etc/GMT+7, so 88 % of the
    names were converted an hour off.) An ``--input-timezone`` overrides the
    declarations, and then the finding is a warning.
    """
    zones = list(dict.fromkeys(z for _name, z in runs))
    if len(zones) <= 1:
        return []
    shown = runs[:8]
    sequence = "; ".join(f"'{name}' {zone}" for name, zone in shown)
    if len(runs) > len(shown):
        sequence += f"; ... (+{len(runs) - len(shown)} more)"
    declared = (f"the archives declare {len(zones)} time zones "
                f"({', '.join(zones)}), first seen at: {sequence}.")
    if input_timezone:
        return [Finding(
            level="warning", code="timezone-changed", subject="Site.utc_offset",
            message=(f"{declared} Every archive name is converted with the "
                     f"given time zone {input_timezone} (utc_offset "
                     f"{_standard_utc_offset_str(input_timezone) or 'unknown'}), "
                     "so archives named under another zone are shifted by "
                     "the difference."))]
    return [Finding(
        level="info", code="timezone-changed", subject="Site.utc_offset",
        message=(f"{declared} Each archive name is converted with the zone "
                 "its own payload declares, and each change is a "
                 "Site.utc_offset change in the timeline. The offsets are "
                 "standard time: a logger that follows daylight saving "
                 "without declaring a new zone names its summer archives an "
                 "hour off standard time, which no declaration shows."))]


def _ep_file_duration(text: str) -> str | None:
    """The file duration an EddyPro ``.metadata`` declares (``[Timing]
    file_duration``, minutes), as FluxIT's ``[Site] file_duration`` takes it:
    a bare positive number. None when it declares none, or not a number."""
    cp = configparser.ConfigParser(interpolation=None,
                                   inline_comment_prefixes=(";",), strict=False)
    try:
        cp.read_string(text)
    except configparser.Error:
        return None
    timing = next((cp[s] for s in cp.sections() if s.lower() == "timing"), None)
    raw = timing.get("file_duration") if timing is not None else None
    try:
        minutes = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not np.isfinite(minutes) or minutes <= 0:
        return None
    return f"{minutes:g}"


def _template_from_name(name: str) -> str | None:
    """A ``file_name_template`` matching this site's archive names.

    The time stamp is replaced with grammar tokens and its seconds with
    ``??`` -- a file restarted mid-slot starts at another second -- so every
    archive of one instrument has one template; everything else (the
    instrument id, the extension) is fixed text the names must match, with
    ``?`` over letters of it that spell a token (``name_template.compose``).
    """
    m = _TS_RE.search(name)
    if not m:
        return None
    return name_template.compose([
        (name[:m.start()], False), ("yyyy", True), ("-", False), ("mm", True),
        ("-", False), ("dd", True), ("T", False), ("HH", True), ("MM", True),
        ("??" + name[m.end():], False)])


def _biomet_flat_from_ep_text(text: str, tmpdir: pathlib.Path, h: str) -> dict:
    """``biomet.vid.<store name>.source_units`` keys from an EP
    ``-biomet.metadata`` member.

    Column names go through ``ghg_biomet_store_name`` — the same rule the
    biomet onboarding reader applies to the same ``-biomet.metadata`` — so the
    pair's sections name exactly the columns the store will hold. Unit-less and
    ``other``-unit columns get no section (no conversion is better than a
    wrong claim).
    """
    from fluxit.ep2fluxit._common import collect_indexed_all, get_str, read_ep_ini
    from fluxit.ep2fluxit._units import map_ep_unit
    from fluxit.onboard_biomet import ghg_biomet_store_name

    mp = tmpdir / f"{h[:16]}-biomet.metadata"
    mp.write_text(text, encoding="utf-8")
    sections = read_ep_ini(mp)
    vars_section = (sections.get("BiometVariables", {})
                    or sections.get("biometvariables", {}))
    grouped = collect_indexed_all(vars_section, "biomet")
    flat: dict = {}
    for n in sorted(grouped):
        v = grouped[n]
        label = get_str(v, "id") or get_str(v, "variable")
        if not label or label.upper() in {"DATE", "TIME"}:
            continue
        unit = get_str(v, "unit_in")
        u = map_ep_unit(unit) if unit else ""
        if not u or u.lower() in {"dimensionless", "other", ""}:
            continue
        flat[f"biomet.vid.{ghg_biomet_store_name(label)}.source_units"] = u
    return flat


def _render_biomet_sections(flat: dict) -> str:
    """INI text for the ``biomet.vid.*`` keys of a flat map."""
    by_section: dict[str, list[str]] = {}
    for key, val in sorted(flat.items()):
        if not key.startswith("biomet.vid."):
            continue
        sec, leaf = key.rsplit(".", 1)
        by_section.setdefault(sec, []).append(f"{leaf} = {val}")
    return "\n".join(f"[{sec}]\n" + "\n".join(lines) + "\n"
                     for sec, lines in by_section.items())


def _flat_from_ini_text(text: str) -> dict:
    """Flat ``section.key -> value`` map, same dialect as the metadata loader."""
    cfgp = configparser.ConfigParser(interpolation=None,
                                     inline_comment_prefixes=(";", "#"))
    cfgp.optionxform = str
    cfgp.read_string(text)
    flat = {}
    for sec in cfgp.sections():
        for k, v in cfgp.items(sec):
            flat[f"{sec}.{k}"] = v
    return flat


def load_timeline_files(base_path: str | pathlib.Path,
                        changes_path: str | pathlib.Path | None = None,
                        changes_format: str = "wide",
                        overrides_path: str | pathlib.Path | None = None,
                        overrides_format: str = "wide") -> dict:
    """Build an ``md_index`` from serialized timeline files (modes 1-2).

    ``overrides_path`` is the user-correction layer (same formats as the
    change log, applied with precedence — see ``build_md_index``).
    """
    base_meta = load_metadata_base_ini(str(base_path))
    changes = []
    if changes_path:
        cp = pathlib.Path(changes_path)
        changes = load_metadata_changes(cp.name, cp.parent, changes_format)
    overrides = []
    if overrides_path:
        op = pathlib.Path(overrides_path)
        overrides = load_metadata_changes(op.name, op.parent, overrides_format)
    return build_md_index(base_meta, changes, overrides=overrides)


def collect_ghg_archives(sources: str | pathlib.Path
                         | Sequence[str | pathlib.Path]) -> list[pathlib.Path]:
    """The ``.ghg`` archives of a set of sources, in the scrape's order.

    ``sources`` is one path or several, each a folder -- walked recursively,
    as onboarding walks ``io.raw_data_dir`` -- or a single ``.ghg`` archive.
    The archives are ordered by bare name, which is the order a flat folder
    holding their union sorts in, so the scrape over the set is the scrape of
    that folder. Two distinct archives with one name are an error naming both
    (:class:`fluxit.io.SourceCollisionError`): the union has room for one.
    """
    srcs = as_sources(sources)
    if not srcs:
        raise ValueError("No source given: name a folder or a .ghg archive")
    for s in srcs:
        if not s.exists():
            raise FileNotFoundError(f"No such folder or archive: {s}")
        if s.is_file() and s.suffix.lower() != ".ghg":
            raise ValueError(f"{s} is not a .ghg archive")
    found = find_source_files(srcs, suffix=".ghg")
    check_name_collisions(found, what=".ghg archives of the sources")
    # pathlib orders names as the platform does (case-blind on Windows),
    # which is how sorting one folder's paths ordered them.
    return sorted((pathlib.Path(f) for f in found),
                  key=lambda p: pathlib.Path(p.name))


def scrape_ghg_folder(folder: str | pathlib.Path | Sequence[str | pathlib.Path], *,
                      site_id: str | None = None,
                      input_timezone: str | None = None,
                      progress: Callable[[int, int], bool | None] | None = None,
                      ) -> GhgScrapeResult:
    """Scrape ``.ghg`` archives into a metadata timeline.

    ``folder`` is one folder, or a set of sources -- folders and/or single
    archives -- as :func:`collect_ghg_archives` reads them: folders are
    walked recursively, and the timeline is the one a flat folder holding the
    union gives (base = the earliest state of the union, changes from the
    union). A one-folder call is that set with one entry.

    ``progress``, if given, is called as ``progress(done, total)`` while the
    archives are read — the long part, linear in archive count (~14 ms each,
    so a site-year runs to minutes). A GUI needs this to stay responsive and
    to offer a cancel. Returning ``False`` from it aborts the scrape with
    :class:`ScrapeCancelled`; any other return value continues.
    """
    archives = collect_ghg_archives(folder)
    folder = describe_sources(folder)
    if not archives:
        raise FileNotFoundError(f"No .ghg archives in {folder}")

    notes: list[Note] = []

    # ── Time zone ──
    # Archive names carry local timestamps in the zone the logger declares in
    # each payload's preamble (``Timezone: Etc/GMT-1`` — POSIX sign
    # inversion: that is UTC+1). Each archive is dated with its own
    # declaration, carried forward over an archive that declares none; an
    # explicit --input-timezone overrides every declaration. The zone of the
    # first archives used to date every archive name. The preamble is the one
    # part of a .data member the scrape reads, because the embedded .metadata
    # declares no zone: its [Timing] holds the acquisition frequency and the
    # file duration only, and an EddyPro .metadata can say at most whether
    # the names are local or UTC (pc_time_settings), never which local zone.
    zone = input_timezone
    if zone is None:
        for arc in archives[:3]:
            try:
                with zipfile.ZipFile(arc) as zf:
                    data_name = _member(zf, ".data")
                    if data_name:
                        with zf.open(data_name) as fh:
                            zone = _payload_timezone(fh.read(4096))
                if zone:
                    break
            except zipfile.BadZipFile:
                continue
    if zone is None:
        notes.append(_note(
            "warning", code="time-zone-assumed-utc", subject="Site.utc_offset",
            message="no Timezone declaration found in the first payloads and "
                    "no --input-timezone given; archive-name timestamps are "
                    "treated as UTC until a payload declares a zone"))
    offsets: dict[str, str | None] = {}

    def _offset_of(z: str) -> str | None:
        if z not in offsets:
            offsets[z] = _standard_utc_offset_str(z)
        return offsets[z]

    # (ts_utc, filename, ec_hash, biomet_hash, utc_offset, file_name_template,
    # co2app.conf hash), chronological. All but the time and the name enter
    # the state: the EC .metadata and the -biomet.metadata can change
    # independently, and so can the zone an archive is named in, the pattern
    # of its name and the calibration its analyser carries.
    sequence: list[tuple] = []
    texts: dict[str, str] = {}           # ec hash -> raw EP metadata text
    biomet_texts: dict[str, str] = {}    # biomet hash -> raw EP biomet metadata
    calib_texts: dict[str, str] = {}     # co2app.conf hash -> raw text
    calib_sequence: list[tuple[int, str, str]] = []   # (ts, filename, hash)
    tz_runs: list[tuple[str, str]] = []  # (first archive, zone) per declaration
    calib_hash = ""                      # the co2app.conf in force, carried forward
    n_skipped = 0
    # Each period's first data row, its Seconds against its Date and Time read
    # in the zone the period is dated in (ghg_archive.clock_notes).
    clocks: list[tuple] = []

    for i, arc in enumerate(archives):
        if progress is not None and progress(i, len(archives)) is False:
            raise ScrapeCancelled(
                f"scrape of {folder} cancelled after {i} of "
                f"{len(archives)} archive(s)")
        if ghg_archive.is_multi(arc):
            # An archive of several file periods: each period is read as a
            # one-period archive is -- dated by its own member's name, in the
            # zone its own payload declares, described by its own .metadata --
            # and its template is the one such an archive would carry, which
            # onboarding needs (it places this archive by its stamps).
            try:
                with zipfile.ZipFile(arc) as zf:
                    cal_name = _system_config_member(zf, "co2app.conf")
                    hc_arc = ""
                    if cal_name:
                        cal_text = zf.read(cal_name).decode("utf-8", errors="replace")
                        hc_arc = hashlib.sha256(cal_text.encode("utf-8")).hexdigest()
                        calib_texts.setdefault(hc_arc, cal_text)
                    for m in ghg_archive.members(zf):
                        label = f"{m.name} in {arc.name}"
                        if not _TS_RE.search(m.name) or m.metadata is None:
                            why = ("no parseable timestamp in the member name"
                                   if m.metadata is not None else "no .metadata member")
                            notes.append(_note(
                                "warning",
                                code=("archive-undated" if m.metadata is not None
                                      else "archive-no-metadata"),
                                subject=label,
                                message=f"'{label}': {why}; period skipped"))
                            n_skipped += 1
                            continue
                        text = zf.read(m.metadata).decode("utf-8", errors="replace")
                        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
                        with zf.open(m.data) as fh:
                            head = fh.read(ghg_archive.CLOCK_HEAD_BYTES)
                        arc_tz = _payload_timezone(head)
                        if arc_tz and (not tz_runs or tz_runs[-1][1] != arc_tz):
                            tz_runs.append((label, arc_tz))
                        if arc_tz and input_timezone is None:
                            zone = arc_tz
                        if _ts_utc_from_name(m.name, zone or "UTC") is None:
                            notes.append(_note(
                                "warning", code="archive-undated", subject=label,
                                message=f"'{label}': the time zone '{zone}' cannot "
                                        "date its member name; period skipped"))
                            n_skipped += 1
                            continue
                        _read_clock(clocks, head, arc.name, m.name, text,
                                    zone or "UTC")
                        texts.setdefault(h, text)
                        if hc_arc:
                            calib_sequence.append((label, hc_arc))
                            calib_hash = hc_arc
                        hb = ""
                        if m.biomet_metadata:
                            bio_text = zf.read(m.biomet_metadata).decode(
                                "utf-8", errors="replace")
                            hb = hashlib.sha256(bio_text.encode("utf-8")).hexdigest()
                            biomet_texts.setdefault(hb, bio_text)
                        tmpl = _template_from_name(
                            pathlib.PurePosixPath(m.name).stem + arc.suffix)
                        sequence.append((label, h, hb, zone or "UTC", tmpl, calib_hash))
            except zipfile.BadZipFile:
                notes.append(_note(
                    "warning", code="archive-not-zip", subject=arc.name,
                    message=f"'{arc.name}': not a valid zip archive; skipped"))
                n_skipped += 1
            continue
        if not _TS_RE.search(arc.name):
            notes.append(_note(
                "warning", code="archive-undated", subject=arc.name,
                message=f"'{arc.name}': no parseable timestamp in the "
                        "file name; archive skipped"))
            n_skipped += 1
            continue
        try:
            with zipfile.ZipFile(arc) as zf:
                meta_name = _member(zf, ".metadata")
                if not meta_name:
                    notes.append(_note(
                        "warning", code="archive-no-metadata", subject=arc.name,
                        message=f"'{arc.name}': no .metadata member; "
                                "archive skipped"))
                    n_skipped += 1
                    continue
                text = zf.read(meta_name).decode("utf-8", errors="replace")
                h = hashlib.sha256(text.encode("utf-8")).hexdigest()
                data_name = _member(zf, ".data")
                head = b""
                if data_name:
                    with zf.open(data_name) as fh:
                        head = fh.read(ghg_archive.CLOCK_HEAD_BYTES)
                    arc_tz = _payload_timezone(head)
                    if arc_tz and (not tz_runs or tz_runs[-1][1] != arc_tz):
                        tz_runs.append((arc.name, arc_tz))
                    if arc_tz and input_timezone is None:
                        zone = arc_tz
                if _ts_utc_from_name(arc.name, zone or "UTC") is None:
                    notes.append(_note(
                        "warning", code="archive-undated", subject=arc.name,
                        message=f"'{arc.name}': the time zone '{zone}' cannot "
                                "date its file name; archive skipped"))
                    n_skipped += 1
                    continue
                if data_name:
                    _read_clock(clocks, head, arc.name,
                                pathlib.PurePosixPath(data_name).name, text,
                                zone or "UTC")
                texts.setdefault(h, text)
                cal_name = _system_config_member(zf, "co2app.conf")
                if cal_name:
                    cal_text = zf.read(cal_name).decode("utf-8",
                                                        errors="replace")
                    hc = hashlib.sha256(cal_text.encode("utf-8")).hexdigest()
                    if hc not in calib_texts:
                        calib_texts[hc] = cal_text
                    calib_sequence.append((arc.name, hc))
                    calib_hash = hc
                hb = ""
                bio_name = _biomet_member(zf, ".metadata")
                if bio_name:
                    bio_text = zf.read(bio_name).decode("utf-8",
                                                        errors="replace")
                    hb = hashlib.sha256(bio_text.encode("utf-8")).hexdigest()
                    biomet_texts.setdefault(hb, bio_text)
        except zipfile.BadZipFile:
            notes.append(_note(
                "warning", code="archive-not-zip", subject=arc.name,
                message=f"'{arc.name}': not a valid zip archive; skipped"))
            n_skipped += 1
            continue
        # A file restarted mid-slot differs from the one before in its
        # seconds only, which the template writes as ??: one template, so no
        # state change that changes nothing.
        tmpl = _template_from_name(arc.name)
        # Dated once the archive's metadata is converted (below): whether its
        # name is UTC or local, and marks the start or the end of the file,
        # is that metadata's to say.
        sequence.append((arc.name, h, hb, zone or "UTC", tmpl, calib_hash))

    if progress is not None:
        progress(len(archives), len(archives))
    if input_timezone is not None:
        notes.append(_note(
            "info", code="time-zone-given", subject="Site.utc_offset",
            message=f"time zone '{input_timezone}' given; it dates every "
                    "archive name"))
    elif tz_runs:
        notes.append(_note(
            "info", code="time-zone-from-archives", subject="Site.utc_offset",
            message="time zone taken from each archive's payload preamble: "
                    + ", ".join(dict.fromkeys(z for _n, z in tz_runs))))
    notes.extend(ghg_archive.clock_notes(clocks))

    if not sequence:
        raise ValueError(f"No usable .ghg archives in {folder} "
                         f"({n_skipped} skipped)")
    # Convert each DISTINCT raw metadata text once. The EC payload rows carry
    # a leading literal DATA token the EP column description does not count,
    # hence data_row_prefix_tokens=1.
    # ec hash -> (ini text, flat, caveat log, species -> handle)
    converted: dict[str, tuple[str, dict, object, dict]] = {}
    biomet_flats: dict[str, dict] = {"": {}}             # biomet hash -> flat
    # The converted INI's header names its source. The converter read a
    # temporary copy, gone when the scrape returns, whose random folder made
    # two scrapes of the same archives differ; it names the first archive
    # that carries the text instead.
    first_archive: dict[str, str] = {}
    for name, h, *_rest in sequence:
        first_archive.setdefault(h, name)
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = pathlib.Path(tmp)
        for h, text in texts.items():
            mpath = tmpdir / f"{h[:16]}.metadata"
            mpath.write_text(text, encoding="utf-8")
            # An archive's nominal lag is the GHG software's transit estimate
            # for that file's flow, not a declaration (fluxit-242).
            r = convert_metadata(mpath, site_id_override=site_id,
                                 data_row_prefix_tokens=1, carry_nominal_lags=False)
            source = (f"{first_archive[h]}, its .metadata member"
                      if h in first_archive else mpath.name)
            ini_text = _CONVERTED_FROM_RE.sub(
                lambda _m, s=source: f"; CONVERTED FROM EDDYPRO  ({s})", r.text, count=1)
            converted[h] = (ini_text, _flat_from_ini_text(ini_text), r.log,
                            dict(r.species_to_handle or {}), r.avrg_minutes)
        for hb, bio_text in biomet_texts.items():
            try:
                biomet_flats[hb] = _biomet_flat_from_ep_text(bio_text, tmpdir, hb)
            except Exception as e:  # a bad biomet member must not sink the scrape
                notes.append(_note(
                    "warning", code="biomet-metadata-unparseable", subject="biomet",
                    message=f"biomet metadata state {hb[:8]} unparseable "
                            f"({e}); its unit declarations are omitted"))
                biomet_flats[hb] = {}

    # ── When each archive's slot starts ──
    # A state is dated at the start of the first slot it holds, which is
    # where onboarding places that archive. Dating it at the archive name
    # instead left every change one file late at a site whose names mark the
    # end of the file (EddyPro tstamp_end), so the first archive of each new
    # state was read with the metadata before it; and a site whose names are
    # UTC (pc_time_settings) had them read in the declared zone.
    dated: list[tuple] = []
    start_of: dict[str, int] = {}
    for name, h, hb, zone_used, tmpl, hc in sequence:
        ts = _archive_slot_start(name, zone_used, converted[h][1], converted[h][4])
        if ts is None:
            notes.append(_note(
                "warning", code="archive-undated", subject=name,
                message=f"'{name}': its name cannot be dated; archive skipped"))
            n_skipped += 1
            continue
        start_of[name] = ts
        dated.append((ts, name, h, hb, _offset_of(zone_used), tmpl, hc))
    dated.sort(key=lambda t: t[0])
    sequence = dated
    calib_sequence = [(start_of[name], name, hc) for name, hc in calib_sequence
                      if name in start_of]

    from fluxit.calibration import parse_licor_config
    parsed_calib: dict[str, dict] = {}
    for hc, cal_text in calib_texts.items():
        try:
            parsed_calib[hc] = parse_licor_config(cal_text)
        except Exception as e:   # a bad config must not sink the scrape
            notes.append(_note(
                "warning", code="calibration-unparseable", subject="calibration",
                message=f"co2app.conf state {hc[:8]} unparseable ({e}); its "
                        "calibration is omitted"))
    calib_flats: dict[tuple[str, str], dict] = {}

    def _calib_flat(h: str, hc: str) -> dict:
        if (h, hc) not in calib_flats:
            calib_flats[(h, hc)] = _calibration_flat(_calibration_curves(
                parsed_calib.get(hc), _species_handles(converted, h)))
        return calib_flats[(h, hc)]

    # How long each description says a file lasts ([Timing] file_duration),
    # declared as [Site] file_duration. The converter carries it since task
    # 206; this stays as the scrape's own guard, and adds nothing when the
    # converted text already has it.
    durations = {h: _ep_file_duration(text) for h, text in texts.items()}

    def _merged_flat(h: str, hb: str, off: str | None, tmpl: str | None,
                     hc: str) -> dict:
        ec = converted[h][1]
        flat = {**ec, **biomet_flats.get(hb, {})}
        # What only the archive itself says: the zone its payload declares,
        # the pattern of its own name, the calibration its analyser carries.
        # Each used to be taken from the first archive for every state.
        if off and "Site.utc_offset" not in ec:
            flat["Site.utc_offset"] = off
        if durations.get(h) and "Site.file_duration" not in ec:
            flat["Site.file_duration"] = durations[h]
        if tmpl and "project.file_name_template" not in ec:
            flat["project.file_name_template"] = tmpl
        flat.update(_calib_flat(h, hc))
        return flat

    # Collapse the sequence into distinct consecutive STATES (two different
    # raw texts can convert to the same FluxIT metadata — compare merged).
    #
    # Telemetry keys are excluded from the comparison: a GPS fix or a pump
    # flow rate differing between two archives is not a metadata transition,
    # and counting it as one yields one state per file. Their values are
    # collected here instead, and reported once, below.
    telemetry_raw: dict[str, list[str]] = {}
    telemetry_num: dict[str, list[float]] = {}

    def _note_telemetry(flat: dict) -> None:
        for k, v in flat.items():
            if not _is_telemetry_key(k):
                continue
            telemetry_raw.setdefault(k, []).append(str(v))
            try:
                telemetry_num.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                pass

    # (ts, filename, ec h, bio h, utc_offset, template, calibration h, flat)
    states: list[tuple] = []
    prev_stripped = None
    for ts, fname, h, hb, off, tmpl, hc in sequence:
        merged = _merged_flat(h, hb, off, tmpl, hc)
        _note_telemetry(merged)
        stripped = _strip_telemetry(merged)
        if stripped == prev_stripped:
            continue
        states.append((ts, fname, h, hb, off, tmpl, hc, merged))
        prev_stripped = stripped

    (base_ts, base_file, base_h, base_hb, base_off, base_tmpl, base_hc,
     base_flat) = states[0]
    base_text, _ec_flat, base_log, _base_species, _minutes = converted[base_h]

    # ── The base INI carries what the base archive says ──
    if base_off and "Site.utc_offset" not in _ec_flat:
        base_text = base_text.replace(
            "[Site]\n", f"[Site]\nutc_offset = {base_off}\n", 1)
    if durations.get(base_h) and "Site.file_duration" not in _ec_flat:
        base_text = base_text.replace(
            "[Site]\n", f"[Site]\nfile_duration = {durations[base_h]}\n", 1)
    if base_tmpl and "project.file_name_template" not in _ec_flat:
        base_text += f"\n[project]\nfile_name_template = {base_tmpl}\n"
    bio_sections = _render_biomet_sections(biomet_flats.get(base_hb, {}))
    if bio_sections:
        base_text += "\n" + bio_sections

    changes_rows: list[dict] = []
    changes_for_index: list[tuple[int, dict]] = []
    state_files: list[tuple[str, str]] = [("base", base_file)]
    # The base keeps its telemetry values (the INI needs a position and a
    # flow rate); the comparison chain does not, so no later state can emit a
    # telemetry delta.
    prev_flat = _strip_telemetry(base_flat)
    for ts, fname, _h, _hb, _off, _tmpl, _hc, merged in states[1:]:
        flat = _strip_telemetry(merged)
        iso = pd.Timestamp(ts, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
        delta = {k: v for k, v in flat.items() if prev_flat.get(k) != v}
        removed = sorted(set(prev_flat) - set(flat))
        if removed:
            notes.append(_note(
                "warning", code="key-removal-unexpressed", subject=f"state {iso}",
                message=f"state at {iso} ('{fname}') drops key(s) "
                        f"{', '.join(removed[:6])}"
                        + (f", ... (+{len(removed) - 6} more)" if len(removed) > 6 else "")
                        + " - the changes format cannot express removal, so the "
                          "previous value persists; review the generated timeline"))
        if delta:
            changes_rows.append({"timestamp_utc": iso, **delta})
            changes_for_index.append((ts, delta))
            state_files.append((iso, fname))
        prev_flat = flat

    # ── Calibration: the curves, and when the unit was calibrated ──
    # Every state carries the curves of its own archives (``_merged_flat``),
    # so a swapped or refitted analyser is a calibration.* change; the base
    # INI renders the base state's. The events -- each zero and span the
    # analyser was given -- come from the dated records of every archive.
    calibration_curves = _calibration_curves(parsed_calib.get(base_hc),
                                             _species_handles(converted, base_h))
    calibration_events = []
    if calib_texts:
        try:
            _first, calibration_events, cal_notes = \
                _scrape_calibration(calib_sequence, calib_texts,
                                    converted[base_h][2],
                                    _species_handles(converted, base_h))
            notes.extend(cal_notes)
        except Exception as e:      # never let this sink a metadata scrape
            notes.append(_note(
                "warning", code="calibration-scrape-failed", subject="calibration",
                message=f"calibration scrape from co2app.conf failed ({e}); "
                        "the timeline is unaffected"))
    if calibration_curves:
        base_text += "\n" + _render_calibration_sections(calibration_curves)

    md_index = build_md_index({"flat": base_flat}, changes_for_index)
    validation = validate_md_index(md_index)
    # One summary per telemetry key that varied, in place of the thousands of
    # transitions it would otherwise have produced.
    validation.findings.extend(_telemetry_findings(telemetry_num, telemetry_raw))
    validation.findings.extend(_timezone_findings(tz_runs, input_timezone))

    # The converter's caveats on the base state, less those a check already
    # makes on the same subject: a note that repeats a check is not emitted.
    caveats = list(getattr(base_log, "items", []))
    said = {(f.code, f.subject) for f in validation.findings}
    caveats = [c for c in caveats if (c.code, c.subject) not in said]
    coded = drop_repeats(notes + [note_from_caveat(c) for c in caveats],
                         validation.findings)

    return GhgScrapeResult(
        base_text=base_text,
        changes_rows=changes_rows,
        n_archives=len(archives),
        n_skipped=n_skipped,
        n_states=1 + len(changes_rows),
        state_files=state_files,
        notes=[n.message for n in notes],
        caveats=caveats,
        validation=validation,
        calibration_events=calibration_events,
        calibration_curves=calibration_curves,
        coded_notes=coded,
    )


# ─────────────────────────────────────────────────────────────────────
# Calibration, from system_config/co2app.conf
# ─────────────────────────────────────────────────────────────────────

def _species_handles(converted: dict, base_h: str) -> dict:
    """gas name -> FluxIT instrument handle, from the base conversion.

    EddyPro names species in lower case ('co2'); FluxIT's species registry
    is upper case, and so is every key of a [calibration.*] block.
    """
    entry = converted.get(base_h)
    mapping = entry[3] if entry and len(entry) > 3 else None
    if isinstance(mapping, dict) and mapping:
        return {str(k).upper(): v for k, v in mapping.items()}
    return {}


def _calibration_curves(parsed: dict | None, species_handles: dict) -> dict:
    """``handle -> {serial_number, band_broadening, source, GAS: [coeffs]}``
    from one parsed ``co2app.conf`` (``calibration.parse_licor_config``)."""
    curves: dict = {}
    if not parsed or not parsed.get("curves"):
        return curves
    for gas, coeffs in parsed["curves"].items():
        handle = species_handles.get(gas)
        if not handle:
            continue
        block = curves.setdefault(handle, {
            "serial_number": parsed["serial_number"],
            "band_broadening": parsed["band_broadening"],
            "source": "system_config/co2app.conf",
        })
        block.setdefault(gas, coeffs)
    return curves


def _calibration_flat(curves: dict) -> dict:
    """The ``calibration.<handle>.*`` keys ``_render_calibration_sections``
    writes, value for value, as a flat map -- so a state's curves compare,
    and change, like any other metadata."""
    from fluxit.species import species_names

    known = {g.upper() for g in species_names()}
    flat: dict = {}
    for handle, block in curves.items():
        sec = f"calibration.{handle}"
        if block.get("serial_number"):
            flat[f"{sec}.serial_number"] = str(block["serial_number"])
        if block.get("band_broadening") is not None:
            flat[f"{sec}.band_broadening"] = str(block["band_broadening"])
        flat[f"{sec}.source"] = str(block.get("source", "co2app.conf"))
        for gas in sorted(k for k in block if k.upper() in known):
            flat[f"{sec}.{gas}"] = ", ".join(f"{c:.6e}" for c in block[gas])
    return flat


def _scrape_calibration(sequence, texts, base_log, species_handles):
    """Curves per handle, plus one event per calibration performed.

    A calibration is a change in the dated ``(Calibrate ...)`` block: the
    instrument stamps every zero and span with when it was set, so a new
    date is a calibration having happened, and the accompanying ``Val`` is
    what the instrument changed to absorb the drift.
    """
    from fluxit.calibration import parse_licor_config

    notes: list[Note] = []
    parsed = {h: parse_licor_config(t) for h, t in texts.items()}

    # The curves of the first archive that has them, and a check for a swap.
    # (The scrape itself writes each state's own curves.)
    sequence = sorted(sequence, key=lambda t: t[0])
    serials = {p["serial_number"] for p in parsed.values() if p["serial_number"]}
    if len(serials) > 1:
        notes.append(_note(
            "info", code="calibration-serials", subject="calibration",
            message="the archives carry more than one analyser serial number "
                    f"({', '.join(sorted(serials))}); each metadata state carries "
                    "the curves of its own archives, so a swap is a "
                    "calibration.* change"))

    curves: dict = {}
    for _ts, _fname, h in sequence:
        curves = _calibration_curves(parsed.get(h), species_handles)
        if curves:
            break

    # The events: every change of a dated calibration entry.
    events: list[dict] = []
    seen: dict[str, str] = {}
    for ts, fname, h in sequence:
        p = parsed.get(h)
        if not p:
            continue
        for name, entry in sorted(p["calibrations"].items()):
            date = str(entry.get("date") or "")
            if not date or date == "4Cal":       # a factory 4-point record
                continue
            if seen.get(name) == date:
                continue
            was = seen.get(name)
            seen[name] = date
            if was is None:
                continue        # the state in force at the first archive
            gas = "H2O" if name.endswith("H2O") else "CO2"
            val = entry.get("val")
            events.append({
                "timestamp": pd.Timestamp(ts, unit="s", tz="UTC").strftime(
                    "%Y-%m-%d %H:%M:%S"),
                "gas": gas,
                "kind": name,
                "instrument_date": date,
                "value": val,
                "first_seen_in": fname,
                "note": f"{name} set {date}"
                        + (f", Val {val}" if val is not None else ""),
            })
    if events:
        notes.append(_note(
            "info", code="calibration-events", subject="calibration",
            message=f"{len(events)} calibration event(s) found in the archives' "
                    "co2app.conf; a draft anchor file has been written"))
    elif texts:
        notes.append(_note(
            "info", code="calibration-none", subject="calibration",
            message="co2app.conf found but no calibration was performed during "
                    "the scraped period, so there are no anchors to draft"))
    return curves, events, notes


def _render_calibration_sections(curves: dict) -> str:
    """``[calibration.<handle>]`` blocks for the base INI."""
    from fluxit.species import species_names

    known = {g.upper() for g in species_names()}
    out: list[str] = []
    for handle in sorted(curves):
        block = curves[handle]
        out.append(f"[calibration.{handle}]")
        out.append("; Scraped from the analyser's own system_config/"
                   "co2app.conf.")
        out.append("; Used only by raw.correct_concentration_drift; see "
                   "docs/design/concentration-drift.md")
        out.append("; Its anchors: drift_anchors = <the calibration-check "
                   "CSV>, with drift_model and the rest (metadata_reference.ini).")
        if block.get("serial_number"):
            out.append(f"serial_number = {block['serial_number']}")
        if block.get("band_broadening") is not None:
            out.append(f"band_broadening = {block['band_broadening']}")
        out.append(f"source = {block.get('source', 'co2app.conf')}")
        for gas in sorted(k for k in block if k.upper() in known):
            coeffs = block[gas]
            out.append(f"{gas} = " + ", ".join(f"{c:.6e}" for c in coeffs))
        out.append("")
    return "\n".join(out) + "\n"


# ─────────────────────────────────────────────────────────────────────
# Mode 4: Campbell TAR archives, over an authored base
# ─────────────────────────────────────────────────────────────────────

#: The instrument roles a Metadata record addresses its keys to
#: (:mod:`fluxit.campbell_station`); the caller gives each its handle.
TAR_ROLES: tuple[str, ...] = ("sonic", "co2_h2o_analyser", "ch4_analyser")

#: Bytes read from a loose file to tell a Campbell table's column names.
_LOOSE_HEAD_BYTES = 16384


def tar_record_refusal(values: Mapping[str, object]) -> str | None:
    """Why a Metadata record is refused whole, or None when it is taken.

    The hemisphere codes are what tells the station configuration from any
    other table (DECISIONS 11761). A record in which neither is +1 or -1
    describes no station -- csi-tar's test signal writes one number into
    every column, and a program whose site was never set writes zeros -- so
    none of its figures is taken, not only the position the codes sign. A
    record with one usable code is taken, its other figures refused key by
    key as :func:`fluxit.campbell_station.map_record` refuses them.
    """
    low = {str(k).strip().lower(): v for k, v in values.items()}
    codes = {}
    for name in ("hemisphere_NS", "hemisphere_EW"):
        try:
            codes[name] = float(low.get(name.lower()))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            codes[name] = None
    if any(c in (1.0, -1.0) for c in codes.values()):
        return None
    said = ", ".join(f"{k} {'absent' if c is None else f'{c:.10g}'}"
                     for k, c in codes.items())
    return (f"its hemisphere codes ({said}) are neither +1 nor -1: the record "
            "describes no station (a test signal, or a program whose site was "
            "never set), so none of its figures is taken")


def tar_ini_value(value: object) -> str:
    """A Metadata figure as the INI writes it. A number a TOB3 or TOB1 table
    stores as a 4-byte float is written as the shortest text that reads back
    to that float (``1356.3``, not ``1356.300048828125``); any other number
    to 10 significant digits; text as it is."""
    if isinstance(value, str):
        return value
    x = float(value)  # type: ignore[arg-type]
    if x == 0.0:
        return "0"
    if math.isfinite(x) and float(np.float32(x)) == x:
        return np.format_float_positional(np.float32(x), unique=True, trim="-")
    return f"{x:.10g}"


@dataclasses.dataclass
class TarRecord:
    """One Metadata record a TAR mode reads: where it came from, its time,
    and its figures as INI keys (``section.key -> text``)."""
    source: str
    record_time: pd.Timestamp            # naive, the logger's clock
    data_start: pd.Timestamp | None      # naive, the archive's first record
    keys: dict[str, str]

    @property
    def dated_at(self) -> pd.Timestamp:
        """When the record's state starts: the archive's first Time_Series
        record, to the minute, so the archive is read with its own record;
        a loose table's own record time."""
        t = self.data_start if self.data_start is not None else self.record_time
        return t.floor("min")


def read_tar_record(path: str | pathlib.Path, handles: Mapping[str, str], *,
                    dated: bool = True) -> TarRecord | str:
    """The Metadata record of a TAR archive (its last, as
    :func:`fluxit.campbell_station.read` takes it) or of a loose
    configuration table, with its sidecar, as INI keys under ``handles``
    (role -> handle). A string, the reason, when it is not taken: no Metadata
    member, a table that is not a configuration, a record refused whole
    (:func:`tar_record_refusal`) or without a time stamp. ``dated`` False
    leaves the archive's Time_Series unread (``data_start`` None), for a
    reader that only orders and compares the records."""
    from fluxit import campbell_station, dl_bundle
    p = pathlib.Path(path)
    try:
        rec = campbell_station.read(p)
    except (campbell_station.StationConfigError, dl_bundle.BundleError,
            OSError, tarfile.TarError) as e:
        text = str(e)
        return text[len(p.name) + 2:] if text.startswith(f"{p.name}: ") else text
    why = tar_record_refusal(rec.values)
    if why:
        return why
    if not rec.record_time:
        return "its Metadata record carries no time stamp"
    try:
        record_time = pd.Timestamp(rec.record_time)
    except ValueError:
        return f"its Metadata record's time {rec.record_time!r} is not a time"
    conf = campbell_station.with_sidecar(campbell_station.map_record(
        rec.values, rec.units, source=rec.source, table=rec.table, fmt=rec.format,
        record_time=rec.record_time, n_records=rec.n_records), p)
    keys = {k: tar_ini_value(v) for k, v in conf.ini_keys(handles).items()}
    start = None
    if dated and p.suffix.lower() == ".tar":
        try:
            start = pd.Timestamp(dl_bundle.time_range(p)[0])
        except (dl_bundle.BundleError, OSError, tarfile.TarError, ValueError):
            start = None   # dated at its record time instead
    return TarRecord(str(p), record_time, start, keys)


def _is_loose_configuration(p: pathlib.Path) -> bool:
    """A loose Campbell table (TOA5, TOB1, TOB3) whose header names the
    configuration's columns; its records are counted by the reader."""
    from fluxit import campbell_station
    try:
        with open(p, "rb") as fh:
            head = fh.read(_LOOSE_HEAD_BYTES)
    except OSError:
        return False
    if head.startswith((b'"TOA5"', b'"TOB1"')):
        at = 1
    elif head.startswith(b'"TOB3"'):
        at = 2
    else:
        return False
    lines = head.split(b"\n")
    if len(lines) <= at + 1:
        return False
    names = next(csv.reader([lines[at].decode("latin-1").strip()]), [])
    return campbell_station.has_configuration_columns(names)


def collect_tar_sources(sources: str | pathlib.Path | Sequence[str | pathlib.Path]
                        ) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """``(archives, loose tables)`` of a set of sources: each source a folder,
    walked recursively as onboarding walks ``io.raw_data_dir``, or one file.
    The archives are the ``.tar`` files; the loose tables the other files
    whose header names the station configuration's columns. Two archives
    with one name are an error, as for the GHG scrape."""
    srcs = as_sources(sources)
    if not srcs:
        raise ValueError("No source given: name a folder, a .tar archive or a "
                         "Metadata table")
    for s in srcs:
        if not s.exists():
            raise FileNotFoundError(f"No such folder or file: {s}")
    found = [pathlib.Path(f) for f in find_source_files(srcs)]
    archives = [f for f in found if f.suffix.lower() == ".tar"]
    check_name_collisions([str(a) for a in archives], what=".tar archives of the sources")
    loose = [f for f in found if f.suffix.lower() != ".tar"
             and not f.name.lower().endswith(".fluxit.ini") and _is_loose_configuration(f)]
    def by_name(p: pathlib.Path) -> pathlib.Path:   # the GHG scrape's order
        return pathlib.Path(p.name)
    return sorted(archives, key=by_name), sorted(loose, key=by_name)


def tar_states(records: Sequence[TarRecord]) -> list[TarRecord]:
    """The records in record-time order, consecutive identical figures
    collapsed: each kept record opens a state."""
    ordered = sorted(records, key=lambda r: (r.record_time, r.data_start is None,
                                             pathlib.Path(r.source).name))
    states: list[TarRecord] = []
    for r in ordered:
        if states and r.keys == states[-1].keys:
            continue
        states.append(r)
    return states


def tar_changes(states: Sequence[TarRecord]) -> list[tuple[TarRecord, dict, list[str]]]:
    """``(state, the keys it changes, the keys it drops)`` for every state
    after the first that changes a value; a state that only drops keys
    changes none (the changes format cannot remove a key)."""
    out = []
    for prev, cur in itertools.pairwise(states):
        delta = {k: v for k, v in cur.keys.items() if prev.keys.get(k) != v}
        dropped = sorted(set(prev.keys) - set(cur.keys))
        if delta or dropped:
            out.append((cur, delta, dropped))
    return out


def count_tar_changes(records: Sequence[TarRecord]) -> int:
    """The rows the TAR mode's changes CSV would have for ``records``."""
    return sum(1 for _s, delta, _d in tar_changes(tar_states(records)) if delta)


@dataclasses.dataclass
class TarTimelineResult:
    base_text: str                      # the authored base, completed
    changes_rows: list[dict]            # wide rows: {"timestamp_utc": iso, key: value}
    n_archives: int
    n_loose: int
    n_states: int
    state_files: list[tuple[str, str]]  # ("base" | iso ts, the record's source)
    #: ``{"path", "reason"}`` for every archive or table not taken: no
    #: Metadata member, not a configuration, refused whole.
    listed: list[dict]
    #: Keys the first state put into the base, which had none.
    filled: list[str]
    #: ``{"key", "base", "record"}``: the base had its own value, kept.
    kept: list[dict]
    notes: list[str]
    validation: ValidationReport

    def changes_csv_text(self) -> str:
        if not self.changes_rows:
            return ""
        cols = ["timestamp_utc"] + sorted(
            {k for row in self.changes_rows for k in row} - {"timestamp_utc"})
        # "\n": the file is written in text mode, which makes it the
        # platform's line end; os.linesep here doubled it on Windows.
        return pd.DataFrame(self.changes_rows, columns=cols, dtype=object).to_csv(
            index=False, lineterminator="\n")

    def to_dict(self) -> dict:
        v = self.validation
        return {"archives": self.n_archives, "loose_tables": self.n_loose,
                "states": self.n_states, "changes": len(self.changes_rows),
                "state_files": [list(s) for s in self.state_files],
                "listed": list(self.listed), "filled": list(self.filled),
                "kept": list(self.kept), "notes": list(self.notes),
                "validation": {"errors": len(v.errors), "warnings": len(v.warnings),
                               "findings": [{"level": f.level, "code": f.code,
                                             "subject": f.subject, "message": f.message,
                                             "states": list(f.states)}
                                            for f in v.findings]}}


def _parse_handles(handles: Mapping[str, str] | Sequence[str] | None) -> dict[str, str]:
    """``role -> handle`` from a mapping or ``ROLE=HANDLE`` texts; a role
    outside :data:`TAR_ROLES` is an error."""
    if handles is None:
        return {}
    pairs = (handles.items() if isinstance(handles, Mapping)
             else (h.split("=", 1) if "=" in h else (h, "") for h in handles))
    out: dict[str, str] = {}
    for role, handle in pairs:
        role, handle = str(role).strip().strip("<>"), str(handle).strip()
        if role not in TAR_ROLES:
            raise ValueError(f"'{role}' is not a role of the Metadata table "
                             f"({', '.join(TAR_ROLES)})")
        if not handle:
            raise ValueError(f"the role {role} is given no handle (ROLE=HANDLE)")
        out[role] = handle
    return out


def _add_keys(text: str, keys: Mapping[str, str]) -> str:
    """``text`` (an INI) with ``keys`` (``section.key -> value``) written
    under their sections, after each section's header, a section the text
    lacks appended. Comments and order of the text are kept."""
    by_section: dict[str, list[str]] = {}
    for key, val in keys.items():
        sec, leaf = key.rsplit(".", 1)
        by_section.setdefault(sec, []).append(f"{leaf} = {val}")
    if text and not text.endswith("\n"):
        text += "\n"
    for sec, lines in by_section.items():
        head = re.compile(rf"^\[{re.escape(sec)}\][ \t]*\r?\n", re.MULTILINE)
        block = "".join(f"{ln}\n" for ln in lines)
        m = head.search(text)
        if m:
            text = text[:m.end()] + block + text[m.end():]
        else:
            text += f"\n[{sec}]\n{block}"
    return text


def _same_figure(a: str, b: str) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=0)
    except ValueError:
        return a.strip() == b.strip()


def timeline_from_tar(sources: str | pathlib.Path | Sequence[str | pathlib.Path], *,
                      base: str | pathlib.Path,
                      handles: Mapping[str, str] | Sequence[str] | None = None,
                      ) -> TarTimelineResult:
    """A metadata timeline from the Metadata tables of Campbell TAR archives,
    over an authored base (``docs/DESIGN.md`` D44).

    The table names no instrument, so the caller gives the base INI that
    describes them (``base``) and the handle of each role it describes
    (``handles``: ``sonic``, ``co2_h2o_analyser``, ``ch4_analyser``; a role
    without one has its keys left out). Every archive's Metadata record, and
    each loose configuration table's, is read (:func:`read_tar_record`),
    ordered by record time, consecutive identical states collapsed. The
    first state's figures fill the base where the base has none; a figure
    the base gives is kept and noted. Every later value that differs is a
    row of the changes CSV, dated at the start of that archive's data,
    placed in UTC by the base's clock keys as onboarding places it.
    Archives not taken are listed, never fatal.
    """
    from fluxit.timeline import _file_time_keys, naive_clock_shift
    roles = _parse_handles(handles)
    base_path = pathlib.Path(base)
    if not base_path.is_file():
        raise FileNotFoundError(f"No such base INI: {base_path}")
    base_text = base_path.read_text(encoding="utf-8")
    base_flat = _flat_from_ini_text(base_text)
    sections = {k.rsplit(".", 1)[0] for k in base_flat}
    sections |= set(re.findall(r"^\[([^\]]+)\]", base_text, re.MULTILINE))
    for role, handle in roles.items():
        if f"instrument.{handle}" not in sections:
            raise ValueError(f"the base describes no instrument '{handle}' "
                             f"([instrument.{handle}]), given for the role {role}")

    archives, loose = collect_tar_sources(sources)
    if not archives and not loose:
        raise FileNotFoundError(f"No .tar archive and no Metadata table in "
                                f"{describe_sources(as_sources(sources))}")
    records: list[TarRecord] = []
    listed: list[dict] = []
    for p in archives + loose:
        got = read_tar_record(p, roles)
        if isinstance(got, str):
            listed.append({"path": str(p), "reason": got})
        else:
            records.append(got)
    notes: list[str] = []
    if not roles:
        notes.append("no handle was given: the Metadata tables' instrument "
                     "figures (heights, azimuth, separations) are left out")
    for r in records:
        if r.data_start is None and pathlib.Path(r.source).suffix.lower() == ".tar":
            notes.append(f"{pathlib.Path(r.source).name}: its Time_Series table "
                         "cannot be read; its state is dated at its record time")

    states = tar_states(records)
    filled: list[str] = []
    kept: list[dict] = []
    state_files: list[tuple[str, str]] = []
    if states:
        first = states[0]
        state_files.append(("base", first.source))
        add = {}
        for k, v in first.keys.items():
            if k not in base_flat:
                add[k] = v
            elif not _same_figure(str(base_flat[k]), v):
                kept.append({"key": k, "base": str(base_flat[k]), "record": v})
        filled = sorted(add)
        base_text = _add_keys(base_text, add)
        base_flat = _flat_from_ini_text(base_text)
    for k in kept:
        notes.append(f"the base gives {k['key']} = {k['base']}; the first Metadata "
                     f"record says {k['record']}: the base's value is kept")

    changes_rows: list[dict] = []
    changes_for_index: list[tuple[int, dict]] = []
    transitions = tar_changes(states)
    shift = None
    if transitions:
        try:
            shift = naive_clock_shift(_file_time_keys(base_flat, None))
        except ValueError as e:
            if any(delta for _s, delta, _d in transitions):
                raise ValueError(f"the Metadata records change, and their times "
                                 f"cannot be placed in UTC: {e}") from e
    for state, delta, dropped in transitions:
        naive = state.dated_at
        if shift is None:   # only dropped keys, and no clock: said in logger time
            ts, iso = 0, f"{naive:%Y-%m-%d %H:%M:%S} (logger time)"
        else:
            ts = int((naive - pd.Timestamp("1970-01-01")).total_seconds()) - shift
            iso = pd.Timestamp(ts, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M:%S")
        name = pathlib.Path(state.source).name
        if dropped:
            notes.append(f"the state at {iso} ('{name}') drops "
                         f"{', '.join(dropped)}: the changes format cannot remove "
                         "a key, so the previous value persists")
        if delta:
            changes_rows.append({"timestamp_utc": iso, **delta})
            changes_for_index.append((ts, delta))
            state_files.append((iso, state.source))

    md_index = build_md_index({"flat": base_flat}, changes_for_index)
    validation = validate_md_index(md_index)
    return TarTimelineResult(
        base_text=base_text, changes_rows=changes_rows, n_archives=len(archives),
        n_loose=len(loose), n_states=1 + len(changes_rows), state_files=state_files,
        listed=listed, filled=filled, kept=kept, notes=notes, validation=validation)


def _main_tar(args) -> int:
    try:
        r = timeline_from_tar(args.from_tar, base=args.authored_base,
                              handles=args.handle)
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    first = args.from_tar[0].resolve()
    tag = args.site_id or (first.stem if first.is_file() else first.name)
    base_path = args.out_dir / f"metadata_{tag}.ini"
    base_path.write_text(r.base_text, encoding="utf-8")
    report_path = args.out_dir / f"metadata_report_{tag}.json"
    print(f"Read {r.n_archives} archive(s) and {r.n_loose} loose table(s): "
          f"{len(r.listed)} not taken -> {r.n_states} metadata state(s)")
    print(f"Base metadata: {base_path}"
          + (f"  (filled from the first record: {', '.join(r.filled)})" if r.filled else ""))
    changes_path = None
    if r.changes_rows:
        changes_path = args.out_dir / f"metadata_changes_{tag}.csv"
        changes_path.write_text(r.changes_csv_text(), encoding="utf-8")
        print(f"Changes CSV:   {changes_path}  ({len(r.changes_rows)} change(s))")
        for label, src in r.state_files[1:]:
            print(f"  {label}: '{pathlib.Path(src).name}'")
    else:
        print("The Metadata records do not change - no changes CSV.")
    for item in r.listed:
        print(f"  NOT TAKEN {pathlib.Path(item['path']).name}: {item['reason']}")
    for n in r.notes:
        print(f"  NOTE {n}")
    out = r.to_dict()
    out["base"] = str(base_path)
    out["changes_file"] = str(changes_path) if changes_path else None
    report_path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"Report:        {report_path}")
    print()
    print(r.validation.render())
    return 0


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m fluxit.build_metadata_timeline",
        description="Build (or validate) a FluxIT metadata timeline. "
                    "--from-ghg scrapes the embedded EddyPro metadata from "
                    ".ghg archives into base INI + changes CSV; "
                    "--from-tar reads the Metadata tables of Campbell TAR "
                    "archives over an authored base into the same pair; "
                    "--base validates an existing timeline pair.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-ghg", type=pathlib.Path, nargs="+",
                     action="extend", metavar="SOURCE",
                     help="Scrape: one or more sources, each a folder of .ghg "
                          "archives (walked recursively) or a single .ghg "
                          "archive. Give several after one --from-ghg or "
                          "repeat the option; the timeline is the one a flat "
                          "folder holding all their archives gives. Two "
                          "archives with one file name are an error.")
    src.add_argument("--from-tar", type=pathlib.Path, nargs="+",
                     action="extend", metavar="SOURCE",
                     help="Campbell TAR: one or more sources, each a folder "
                          "(walked recursively) or a single .tar archive or "
                          "loose Metadata table. Every Metadata record becomes "
                          "a state over --authored-base; the changes go in a "
                          "changes CSV.")
    src.add_argument("--base", type=pathlib.Path, metavar="INI",
                     help="Validate: existing base metadata INI")
    ap.add_argument("--authored-base", type=pathlib.Path, metavar="INI",
                    help="With --from-tar (required): the base metadata INI "
                         "that describes the instruments; the first record "
                         "fills what it lacks")
    ap.add_argument("--handle", action="append", metavar="ROLE=HANDLE",
                    help="With --from-tar: the handle in --authored-base of a "
                         f"role of the Metadata table ({', '.join(TAR_ROLES)}); "
                         "repeat per role. A role without one has its figures "
                         "left out.")
    ap.add_argument("--changes", type=pathlib.Path, default=None,
                    help="With --base: metadata-changes CSV/Parquet")
    ap.add_argument("--changes-format", default="wide",
                    choices=["wide", "long"],
                    help="With --base: change-log format (default wide)")
    ap.add_argument("--overrides", type=pathlib.Path, default=None,
                    help="With --base: user-correction override CSV/Parquet "
                         "(applied with precedence over base + changes)")
    ap.add_argument("--overrides-format", default="wide",
                    choices=["wide", "long"],
                    help="With --base: override-layer format (default wide)")
    ap.add_argument("--out-dir", type=pathlib.Path,
                    help="With --from-ghg or --from-tar: output folder for "
                         "the generated timeline files (required)")
    ap.add_argument("--id", dest="site_id", default=None,
                    help="With --from-ghg: site id override (default: from "
                         "the EP metadata). With --from-tar: the files' tag "
                         "(default: the first source's name)")
    ap.add_argument("--input-timezone", default=None,
                    help="With --from-ghg: timezone of the timestamps in "
                         "the archive file names (IANA name). Default: the "
                         "Timezone declared in the payload preamble, then "
                         "UTC. Also emitted as Site.utc_offset (standard "
                         "offset, DST removed).")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.base is not None:
        from fluxit.metadata_validation import validate_md_index
        try:
            md_index = load_timeline_files(args.base, args.changes,
                                           args.changes_format,
                                           args.overrides,
                                           args.overrides_format)
        except (FileNotFoundError, ValueError) as e:
            logger.error("%s", e)
            return 1
        report = validate_md_index(md_index)
        print(report.render())
        return 0 if not report.errors else 2

    if args.from_tar is not None:
        if args.out_dir is None or args.authored_base is None:
            ap.error("--from-tar requires --authored-base and --out-dir")
        return _main_tar(args)

    if args.out_dir is None:
        ap.error("--from-ghg requires --out-dir")
    sources = args.from_ghg
    try:
        r = scrape_ghg_folder(sources[0] if len(sources) == 1 else sources,
                              site_id=args.site_id,
                              input_timezone=args.input_timezone)
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Without --id the files are named after the first source: its folder
    # name, or an archive's name without the extension.
    first = sources[0].resolve()
    tag = args.site_id or (first.stem if first.is_file() else first.name)
    base_path = args.out_dir / f"metadata_{tag}.ini"
    base_path.write_text(r.base_text, encoding="utf-8")
    print(f"Scraped {r.n_archives} archive(s) ({r.n_skipped} skipped) -> "
          f"{r.n_states} metadata state(s)")
    print(f"Base metadata: {base_path}")
    if r.changes_rows:
        changes_path = args.out_dir / f"metadata_changes_{tag}.csv"
        changes_path.write_text(r.changes_csv_text(), encoding="utf-8")
        print(f"Changes CSV:   {changes_path}  "
              f"({len(r.changes_rows)} transition(s))")
        for label, fname in r.state_files:
            print(f"  state {label}: first archive '{fname}'")
    else:
        print("Metadata constant across all archives - no changes CSV.")
    if r.calibration_curves:
        handles = ", ".join(sorted(r.calibration_curves))
        serials = sorted({b.get("serial_number") for b in
                          r.calibration_curves.values() if b.get("serial_number")})
        print(f"Calibration:   [calibration.{handles}] written into the base"
              + (f" (s/n {', '.join(serials)})" if serials else ""))
    if r.calibration_events:
        cal_path = args.out_dir / f"calibration_checks_{tag}.csv"
        cal_path.write_text(r.calibration_csv_text(), encoding="utf-8")
        print(f"Anchors draft: {cal_path}  "
              f"({len(r.calibration_events)} calibration event(s))")
        print("  The dates are the instrument's own; fill in what it read "
              "and what the reference was,")
        print("  then point the analyser's [calibration.<HANDLE>] drift_anchors "
              "at the file. Until it is filled in")
        print("  the drift correction will refuse it, which is deliberate.")
    if r.coded_notes:
        print(f"{len(r.coded_notes)} note(s); the converter's are on the base "
              "state (re-run ep2fluxit on the extracted .metadata for its full "
              "report):")
        for n in r.coded_notes:
            print(f"  NOTE {n.level:7s} [{n.code}] {n.subject}: {n.message}")
    print()
    print(r.validation.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

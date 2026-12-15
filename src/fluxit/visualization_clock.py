"""Read-only station clocks and solar-potential background for display."""
import math
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

from fluxit.output_fluxnet import derive_night_swin
from fluxit.slot_metadata import SlotMetadata
from fluxit.store import Store
from fluxit.timeline import _resolve_utc_offset_and_source


def clock_context(store_dir, periods, slot_seconds=1800):
    if not periods:
        return {}
    root = Path(store_dir)
    path = root / "ec" / "metadata_timeline.parquet"
    return dict(_context(str(root), path.stat().st_mtime_ns if path.exists() else 0,
                    tuple(sorted(periods)), slot_seconds))


@lru_cache(maxsize=12)
def _context(root, identity, periods, slot_seconds):
    metadata = SlotMetadata.from_store(Store.open_for_reading(Path(root)))
    start, end = periods[0], periods[-1] + slot_seconds
    segments, resolved = [], {}
    for t in periods:
        state = metadata.state_index_at(t) if len(metadata) else None
        if state not in resolved:
            resolved[state] = _offset(metadata.state(state) if state is not None else {})
        offset = resolved[state]
        if segments and segments[-1][2] == offset:
            segments[-1] = (segments[-1][0], t + slot_seconds, offset)
        else:
            segments.append((t, t + slot_seconds, offset))
    nights = []
    for t in range(int(start), int(end), 600):
        stop = min(t + 600, end)
        if _is_night(metadata, t, stop):
            if nights and nights[-1][1] == t:
                nights[-1] = (nights[-1][0], stop)
            else:
                nights.append((t, stop))
    # A night the range starts or ends inside is given whole, sunset to
    # sunrise, not cut at the first and last period read. The walk outward is
    # bounded by a day so a polar night ends somewhere.
    if nights and nights[0][0] == int(start):
        a = nights[0][0]
        while a > int(start) - _NIGHT_REACH and _is_night(metadata, a - 600, a):
            a -= 600
        nights[0] = (a, nights[0][1])
    if nights and nights[-1][1] == end:
        b = nights[-1][1]
        while b < end + _NIGHT_REACH and _is_night(metadata, b, b + 600):
            b += 600
        nights[-1] = (nights[-1][0], b)
    return {"offsets": tuple(segments), "nights": tuple(nights),
            "basis": "Night shading: zero potential solar radiation at 10-minute midpoints; local time is station local standard time."}


_NIGHT_REACH = 86400


def _offset(md):
    """A metadata state's local standard time offset in seconds, resolved as
    the output resolves it (``timeline._resolve_utc_offset_and_source``, as
    the daily pattern does, D12901, D12941): ``Site.utc_offset`` where the
    state declares it, else the standard-time offset of the time zone at
    ``Site.latitude`` / ``Site.longitude``; None where it has neither."""
    flat = {k: v for k, v in md.items()
            if v is not None and not (isinstance(v, float) and not math.isfinite(v))}
    try:
        return _resolve_utc_offset_and_source(flat)[0].total_seconds()
    except ValueError:
        return None


def _is_night(metadata, t, stop):
    """Whether ``[t, stop)`` has zero potential solar radiation at the station,
    read under the metadata of ``t``; False where the station's position is
    missing or invalid."""
    md = metadata.flat_at(t) if len(metadata) else {}
    try:
        lat, lon = float(md["Site.latitude"]), float(md["Site.longitude"])
        if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            return False
        return derive_night_swin(t, stop - t, timedelta(0), lat, lon)["SW_IN_POT"] == 0
    except (KeyError, ValueError, TypeError):
        return False

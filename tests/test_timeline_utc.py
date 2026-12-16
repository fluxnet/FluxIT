"""Tests for UTC-offset resolution in fluxit.timeline.

FluxIT is UTC-internal, so a fixed UTC offset is genuinely required to place
local-standard raw timestamps on the absolute axis. When a site gives
lat/lon but no explicit ``Site.utc_offset``, the offset is inferred from the
coordinates via ``timezonefinder`` + ``pytz`` (both declared dependencies).

These pin:
  * the inferred standard-time offset for two real sites (Belgium +01:00,
    Finland +02:00), and
  * the actionable error raised when inference is needed but the libraries
    are unavailable — naming ``pip install timezonefinder pytz`` rather than
    pointing back at the (already-present) lat/lon.
"""
from __future__ import annotations

import pytest

from fluxit import timeline


# The inference path needs both libs; they're declared deps, but guard so a
# stripped env skips rather than hard-fails the unrelated assertions.
_HAS_LIBS = timeline._utc_inference_available()


@pytest.mark.skipif(not _HAS_LIBS,
                    reason="timezonefinder/pytz not installed")
@pytest.mark.parametrize("lat,lon,expected_hours", [
    # BE-Bra (Brasschaat, Belgium) — CET standard time, +01:00.
    (51.3076, 4.5198, 1.0),
    # FI-Hyy (Hyytiälä, Finland) — EET standard time, +02:00.
    (61.8474, 24.2948, 2.0),
])
def test_infer_standard_offset_from_latlon(lat, lon, expected_hours):
    """local_standard + lat/lon, no explicit offset → standard-time offset."""
    md = {
        "Site.input_timestamp": "local_standard",
        "Site.latitude": str(lat),
        "Site.longitude": str(lon),
    }
    off = timeline._resolve_utc_offset(md)
    assert off.total_seconds() / 3600.0 == pytest.approx(expected_hours)


def test_explicit_offset_wins_over_inference():
    """An explicit Site.utc_offset is honoured verbatim (no inference)."""
    md = {"Site.utc_offset": "-05:30",
          "Site.latitude": "51.0", "Site.longitude": "4.0"}
    off = timeline._resolve_utc_offset(md)
    assert off.total_seconds() / 3600.0 == pytest.approx(-5.5)


def test_missing_libs_raise_actionable_error(monkeypatch):
    """When inference is required but the libraries are missing, the error
    must name the install command instead of the generic lat/lon message."""
    # Force the "libs unavailable" world: inference yields nothing and the
    # availability probe reports False.
    monkeypatch.setattr(timeline, "_infer_zone_from_latlon",
                        lambda lat, lon: None)
    monkeypatch.setattr(timeline, "_utc_inference_available", lambda: False)
    md = {"Site.latitude": "51.3076", "Site.longitude": "4.5198"}
    with pytest.raises(ValueError) as exc:
        timeline._resolve_utc_offset(md)
    msg = str(exc.value)
    assert "pip install timezonefinder pytz" in msg, msg


def test_no_latlon_no_offset_raises_generic(monkeypatch):
    """With neither an explicit offset nor coordinates, the generic
    'set Site.utc_offset' error is raised (the lat/lon branch is skipped)."""
    with pytest.raises(ValueError) as exc:
        timeline._resolve_utc_offset({})
    assert "Cannot determine UTC offset" in str(exc.value)


def test_an_assumed_time_key_is_announced_when_a_placement_first_reads_it(caplog):
    """The three assumptions a file NAME needs were announced when the
    metadata was read, so a TOB1 record, placed by its logger stamps and
    reading ``input_timestamp`` alone, was warned about the other two on
    every onboard and run (REPORT-002, finding 5). They are announced when a
    placement first uses them."""
    import logging
    from datetime import datetime

    flat = {"Site.utc_offset": "+01:00", "file_name_template": "yyyymmdd_HHMM.csv"}
    timeline._ASSUMED_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        clock = timeline.FileClock.single(flat)
        assert "not declared" not in caplog.text
        clock.place_instant(datetime(2026, 7, 18, 10, 0))
    assert "input_timestamp is not declared" in caplog.text
    assert "input_timestamp_reference" not in caplog.text
    assert "file_duration" not in caplog.text

    caplog.clear()
    timeline._ASSUMED_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        clock.place("20260718_1000.csv")
    for key in ("input_timestamp", "input_timestamp_reference", "file_duration"):
        assert f"{key} is not declared" in caplog.text, key

    # declared keys are never announced
    caplog.clear()
    timeline._ASSUMED_WARNED.clear()
    flat.update({"Site.input_timestamp": "utc", "Site.input_timestamp_reference": "end",
                 "Site.file_duration": "30"})
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        timeline.FileClock.single(flat).place("20260718_1000.csv")
    assert "not declared" not in caplog.text

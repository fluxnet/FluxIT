"""Exact zeros in a telemetry series are dropouts, not readings.

Surveying every GHG corpus on disk (docs/evidence/2026-09-09-ghg-corpus-
scrape-survey.md): on three of eight folders the LI-7200 flow rate read 0 for
stretches -- the pump off -- and "0 to 15.25" classified as a step. A zero is
the analyser not sampling, not a setting it was changed to. The shape hint
must look only at readings that exist, and say how many were dropouts.
"""
from __future__ import annotations

import numpy as np

from fluxit.build_metadata_timeline import _telemetry_findings


def _findings(key, vals):
    return _telemetry_findings({key: vals}, {key: [str(v) for v in vals]})


def test_zeros_do_not_manufacture_a_step():
    rng = np.random.default_rng(0)
    live = list(14.0 + rng.normal(0, 0.16, 400))
    # the pump was off for a stretch in the middle
    vals = live[:200] + [0.0] * 40 + live[200:]
    (f,) = _findings("instrument.B.flow_rate", vals)
    assert f.code == "telemetry-jitter", f.message
    assert f.level == "info"
    assert "40 archive(s) read exactly 0" in f.message


def test_zeros_do_not_hide_a_real_step():
    vals = [14.0] * 100 + [0.0] * 10 + [8.0] * 100     # 6 L/min: a real change
    (f,) = _findings("instrument.B.flow_rate", vals)
    assert f.code == "telemetry-step"
    assert "10 archive(s) read exactly 0" in f.message


def test_range_is_reported_over_live_readings_only():
    """'0 to 15.25' told the reviewer nothing about the pump."""
    vals = [0.0] * 5 + [14.9, 15.0, 15.1, 15.25] * 30
    (f,) = _findings("instrument.B.flow_rate", vals)
    assert "14.9 to 15.25" in f.message
    assert "0 to" not in f.message


def test_no_zeros_means_no_dropout_clause():
    vals = [14.0, 14.1, 13.9, 14.2] * 30
    (f,) = _findings("instrument.B.flow_rate", vals)
    assert "read exactly 0" not in f.message


def test_all_but_one_zero_does_not_crash():
    vals = [0.0] * 50 + [14.0]
    (f,) = _findings("instrument.B.flow_rate", vals)
    assert f.code == "telemetry-jitter"
    assert "50 archive(s) read exactly 0" in f.message


def test_position_zero_is_a_missing_fix_not_null_island():
    """A GPS without a fix writes 0,0 -- that is not a 5,600 km relocation."""
    rng = np.random.default_rng(1)
    live = list(50.2125 + rng.normal(0, 5e-6, 300))
    vals = live[:150] + [0.0] * 20 + live[150:]
    (f,) = _findings("Site.latitude", vals)
    assert f.code == "telemetry-jitter", f.message
    assert "20 archive(s) read exactly 0" in f.message

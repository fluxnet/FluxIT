"""Telemetry keys in a scraped GHG timeline.

EddyPro writes live readings (GPS position, analyser flow rate) into the
per-file ``.metadata`` block. Recorded as metadata they manufacture one
timeline state per archive; held fixed they collapse to the handful of real
transitions. These tests pin both halves: the keys are excluded from state
detection, and the variation is still reported once, with a shape hint.
"""
from __future__ import annotations

import numpy as np
import pytest

from fluxit.build_metadata_timeline import (
    _is_telemetry_key,
    _strip_telemetry,
    _telemetry_findings,
    classify_telemetry_variation,
)


# ── which keys count as telemetry ────────────────────────────────────

@pytest.mark.parametrize("key", [
    "Site.latitude",
    "Site.longitude",
    "Site.elevation",
    "instrument.A.flow_rate",
    "instrument.B.flow_rate",
    "instrument.LI7200.flow_rate",
])
def test_telemetry_keys_recognised(key):
    assert _is_telemetry_key(key)


@pytest.mark.parametrize("key", [
    "Site.canopy_height",          # a real site property that can change
    "Site.sampling_frequency",
    "instrument.A.north_offset",
    "instrument.B.offset_east",
    "instrument.A.height",         # height is configuration, not a reading
    "vid.T_SONIC@A.source_units",
    "instrument.B.flow_rate_units",  # not the reading itself
    "flow_rate",                     # unqualified: not an instrument key
])
def test_non_telemetry_keys_untouched(key):
    assert not _is_telemetry_key(key)


def test_strip_telemetry_keeps_everything_else():
    flat = {
        "Site.latitude": "32.7",
        "Site.longitude": "-106.8",
        "Site.elevation": "1330",
        "instrument.B.flow_rate": "14.1",
        "Site.canopy_height": "0.4",
        "instrument.A.height": "3.5",
    }
    out = _strip_telemetry(flat)
    assert out == {"Site.canopy_height": "0.4", "instrument.A.height": "3.5"}


# ── shape classification ─────────────────────────────────────────────

def test_gps_jitter_is_jitter():
    rng = np.random.default_rng(0)
    vals = list(32.71228 + rng.normal(0, 5e-6, 400))
    kind, _ = classify_telemetry_variation(vals)
    assert kind == "jitter"


def test_flow_rate_ripple_is_jitter():
    rng = np.random.default_rng(1)
    vals = list(14.0 + rng.normal(0, 0.16, 600))
    kind, _ = classify_telemetry_variation(vals)
    assert kind == "jitter"


def test_relocation_is_a_step():
    """The real US-Jo3 2021 shape: a fixed hand-entered position for the
    first stretch, then a live GPS feed ~1 degree away."""
    rng = np.random.default_rng(2)
    before = [31.7685585] * 335
    after = list(32.71228 + rng.normal(0, 5e-6, 2376))
    kind, detail = classify_telemetry_variation(before + after)
    assert kind == "step"
    assert "level shift" in detail


def test_monotonic_drift_is_drift():
    rng = np.random.default_rng(3)
    vals = list(np.linspace(15.0, 11.0, 500) + rng.normal(0, 0.02, 500))
    kind, _ = classify_telemetry_variation(vals)
    assert kind == "drift"


def test_constant_series_is_jitter_not_a_change():
    kind, detail = classify_telemetry_variation([1330.0] * 50)
    assert kind == "jitter"
    assert detail == "no variation"


def test_too_few_observations_does_not_raise():
    kind, _ = classify_telemetry_variation([1.0, 2.0])
    assert kind == "jitter"


def test_non_finite_values_survive():
    kind, _ = classify_telemetry_variation(
        [float("nan"), 1330.0, 1330.1, 1329.9, 1330.2, float("inf")])
    assert kind in {"jitter", "step", "drift"}


# ── the summary findings ─────────────────────────────────────────────

def test_one_finding_per_varying_key():
    rng = np.random.default_rng(4)
    lat = list(32.71228 + rng.normal(0, 5e-6, 100))
    findings = _telemetry_findings(
        {"Site.latitude": lat, "Site.elevation": [1330.0] * 100},
        {"Site.latitude": [str(v) for v in lat],
         "Site.elevation": ["1330.0"] * 100},
    )
    # elevation never varied, so it earns no finding
    assert [f.subject for f in findings] == ["Site.latitude"]
    f = findings[0]
    assert f.code == "telemetry-jitter"
    assert f.level == "info"
    assert "does not create timeline states" in f.message


def test_a_step_is_a_warning_not_an_info():
    vals = [31.7685585] * 50 + [32.71228] * 50
    findings = _telemetry_findings(
        {"Site.latitude": vals}, {"Site.latitude": [str(v) for v in vals]})
    assert len(findings) == 1
    assert findings[0].code == "telemetry-step"
    assert findings[0].level == "warning"
    assert "check it" in findings[0].message


def test_findings_are_ascii_for_the_console():
    """`render()` goes to a Windows console that is not UTF-8 by default."""
    vals = [31.7685585] * 50 + [32.71228] * 50
    findings = _telemetry_findings(
        {"Site.latitude": vals}, {"Site.latitude": [str(v) for v in vals]})
    for f in findings:
        f.message.encode("ascii")  # raises if a stray em-dash creeps back in


def test_gps_spread_reported_in_metres():
    vals = [32.71223, 32.71233] * 25
    findings = _telemetry_findings(
        {"Site.latitude": vals}, {"Site.latitude": [str(v) for v in vals]})
    # 0.0001 deg latitude is ~11 m; the reader should not have to convert
    assert " m)" in findings[0].message


# ── end-to-end through the scrape ────────────────────────────────────

def test_position_change_creates_no_state_but_is_reported(tmp_path):
    """A GPS-equipped tower yields a different position in every archive.

    Before telemetry keys were excluded, this produced one timeline state
    per archive (US-Jo3 2021: 1437 states from 2711 files). It must now
    produce one state, and one summary finding.
    """
    import pathlib
    import re
    import zipfile

    from fluxit.build_metadata_timeline import scrape_ghg_folder

    fixture = (pathlib.Path(__file__).resolve().parent / "e2e" / "configs"
               / "frfon_test1_minimal" / "FR-Fon.metadata")
    text = fixture.read_text(encoding="utf-8", errors="replace")
    folder = tmp_path / "ghg"
    folder.mkdir()

    for i in range(6):
        jittered = re.sub(r"(?m)^latitude=.*$",
                          f"latitude=48.4763{i}", text, count=1)
        jittered = re.sub(r"(?m)^altitude=.*$",
                          f"altitude=10{i}", jittered, count=1)
        name = f"2016-06-01T0{i}0000_AIU-0838.ghg"
        with zipfile.ZipFile(folder / name, "w") as zf:
            zf.writestr(name.replace(".ghg", ".metadata"), jittered)

    r = scrape_ghg_folder(folder)

    assert r.n_archives == 6
    assert r.n_states == 1, "position wobble must not create timeline states"
    assert r.changes_rows == []

    codes = {f.code for f in r.validation.findings}
    assert any(c.startswith("telemetry-") for c in codes)
    subjects = {f.subject for f in r.validation.findings
                if f.code.startswith("telemetry-")}
    assert "Site.latitude" in subjects
    assert "Site.elevation" in subjects

    # The base INI still carries a position -- excluded from CHANGE
    # detection is not the same as dropped.
    assert "latitude" in r.base_text


# ── progress + cancellation ──────────────────────────────────────────

def _tiny_ghg_folder(tmp_path, n=5):
    import pathlib
    import zipfile
    fixture = (pathlib.Path(__file__).resolve().parent / "e2e" / "configs"
               / "frfon_test1_minimal" / "FR-Fon.metadata")
    text = fixture.read_text(encoding="utf-8", errors="replace")
    folder = tmp_path / "ghg"
    folder.mkdir()
    for i in range(n):
        name = f"2016-06-01T0{i}0000_AIU-0838.ghg"
        with zipfile.ZipFile(folder / name, "w") as zf:
            zf.writestr(name.replace(".ghg", ".metadata"), text)
    return folder


def test_progress_callback_reports_every_archive(tmp_path):
    from fluxit.build_metadata_timeline import scrape_ghg_folder
    folder = _tiny_ghg_folder(tmp_path, n=5)
    seen = []
    scrape_ghg_folder(folder, progress=lambda d, t: seen.append((d, t)))
    assert seen[0] == (0, 5)
    assert seen[-1] == (5, 5), "a consumer must be able to reach 100%"
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)


def test_returning_false_cancels_the_scrape(tmp_path):
    from fluxit.build_metadata_timeline import (ScrapeCancelled,
                                                scrape_ghg_folder)
    folder = _tiny_ghg_folder(tmp_path, n=5)
    with pytest.raises(ScrapeCancelled):
        scrape_ghg_folder(folder, progress=lambda d, t: d < 2)


def test_no_progress_callback_is_still_fine(tmp_path):
    from fluxit.build_metadata_timeline import scrape_ghg_folder
    r = scrape_ghg_folder(_tiny_ghg_folder(tmp_path, n=3))
    assert r.n_archives == 3


# ── the guards against over-claiming a shape ──────────────────────────

def test_a_few_metres_of_gps_is_not_a_relocation():
    """The AGROFLUX 8-archive case: statistically a clean step, physically
    four metres. A tower does not relocate four metres."""
    from fluxit.build_metadata_timeline import _shape_floor
    vals = [50.21254] * 40 + [50.212577] * 40      # ~4 m apart
    kind, detail = classify_telemetry_variation(
        vals, floor=_shape_floor("Site.latitude"))
    assert kind == "jitter"
    assert "below the" in detail


def test_a_real_relocation_still_reads_as_a_step():
    from fluxit.build_metadata_timeline import _shape_floor
    vals = [31.7685585] * 40 + [32.71228] * 40     # ~105 km apart
    kind, _ = classify_telemetry_variation(
        vals, floor=_shape_floor("Site.latitude"))
    assert kind == "step"


def test_too_few_archives_never_claims_a_shape():
    vals = [10.0] * 6 + [20.0] * 6                 # 12 points, huge jump
    kind, detail = classify_telemetry_variation(vals)
    assert kind == "jitter"
    assert "too few to tell a shape from chance" in detail


def test_flow_rate_ripple_is_below_its_floor():
    from fluxit.build_metadata_timeline import _shape_floor
    rng = np.random.default_rng(9)
    vals = list(14.0 + rng.normal(0, 0.16, 200))   # tenths of a L/min
    kind, _ = classify_telemetry_variation(
        vals, floor=_shape_floor("instrument.B.flow_rate"))
    assert kind == "jitter"


def test_a_flow_rate_reconfiguration_clears_its_floor():
    from fluxit.build_metadata_timeline import _shape_floor
    vals = [14.0] * 60 + [8.0] * 60                # 6 L/min: a real change
    kind, _ = classify_telemetry_variation(
        vals, floor=_shape_floor("instrument.B.flow_rate"))
    assert kind == "step"


def test_non_telemetry_keys_have_no_floor():
    from fluxit.build_metadata_timeline import _shape_floor
    assert _shape_floor("Site.canopy_height") == 0.0

"""``fluxit assess changes`` end to end, and the confirmation of a proposal.

The command searches the record inside the periods already known, writes a
file that applies nothing, and a proposal becomes a period only when the
user puts its date into ``planar_fit.period_breaks``: the planar fit then
cuts there, the changes assessment no longer proposes it, and nothing in
the store is touched.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.steps.flux.changes import ChangesConfig
from fluxit.steps.flux.changes_io import (
    build_changes_config,
    describe,
    read_changes,
    tilt_changes,
    write_changes,
)
from fluxit.steps.flux.planar_fit_assessment import (
    PlanarFitConfig,
    build_periods,
    parse_break,
    planar_fit_assessment,
)
from fluxit.steps.flux.planar_fit_assessment import describe as describe_planes
from fluxit.store import Store

T0 = 1_672_617_600            # 2023-01-02 00:00 UTC
DAY = 86400


def _tilt(deg, az_deg):
    t, a = math.tan(math.radians(deg)), math.radians(az_deg)
    return t * math.cos(a), t * math.sin(a)


def _slots(days=200, seed=0, noise=0.03):
    rng = np.random.default_rng(seed)
    n = days * 48
    ts = T0 + np.arange(n) * 1800
    ang = rng.uniform(-math.pi, math.pi, n)
    speed = rng.uniform(1.0, 7.0, n)
    u, v = speed * np.cos(ang), speed * np.sin(ang)
    wd = (180.0 - np.degrees(ang)) % 360.0
    return ts, u, v, wd, noise * rng.standard_normal(n)


def _relevelled(seed=1):
    ts, u, v, wd, e = _slots(seed=seed)
    a, b = _tilt(2.0, 40.0), _tilt(2.5, 200.0)
    late = ts >= T0 + 83 * DAY
    return ts, u, v, wd, np.where(late, b[0] * u + b[1] * v, a[0] * u + a[1] * v) + 0.02 + e


# ── the functions ────────────────────────────────────────────────────

def test_a_proposal_is_written_with_its_evidence_and_applies_nothing(tmp_path):
    ts, u, v, wd, w = _relevelled()
    pf, ch = PlanarFitConfig(), ChangesConfig()
    section = tilt_changes(ts, u, v, w, pf_cfg=pf, ch_cfg=ch, cuts=[], max_abs_w=1.0)
    (span,) = section["spans"]
    (br,) = span["breaks"]
    assert br["date"] == "2023-03-26" and br["ts_utc"] == T0 + 83 * DAY
    assert br["verdict"] == "tilt" and br["survives"] and br["unit"] == "deg"
    assert {"size", "threshold", "sectorwise_size", "delta_bic_if_removed",
            "ramp_minus_step_bic", "n_left", "n_right"} <= set(br)
    assert len(span["segments"]) == 2 and span["series"]["date"][0] == "2023-01-02"

    path = tmp_path / "changes_assessment.json"
    write_changes({"tilt": section}, ch, path, sonic="A", confirmed={"tilt": []})
    doc = read_changes(path)
    assert doc["version"] == 1 and doc["quantities"]["tilt"]["spans"][0]["breaks"][0]["date"] == "2023-03-26"
    assert "proposed 2023-03-26: tilt" in describe(doc)

    # the planes are fitted as if nothing had been found
    planes = planar_fit_assessment(ts, u, v, w, wd, cfg=pf)
    assert len(planes.periods) == 1 and planes.periods[0].reason == "timeline"


def test_the_search_stays_inside_the_periods_already_known():
    ts, u, v, _wd, e = _slots(seed=2)
    known = T0 + 100 * DAY
    w = np.where(ts >= known, 0.15, 0.0) + _tilt(1.0, 0.0)[0] * u + e
    section = tilt_changes(ts, u, v, w, pf_cfg=PlanarFitConfig(), ch_cfg=ChangesConfig(),
                           cuts=[known], max_abs_w=1.0)
    assert len(section["spans"]) == 2
    assert all(sp["breaks"] == [] for sp in section["spans"])   # the known change is not found again
    assert section["spans"][1]["start_utc"] == known


def test_the_search_is_not_blinded_by_the_selection_on_mean_w():
    """A 5 degree tilt puts the strong winds above max_abs_w; the fit loses
    them, the search does not."""
    ts, u, v, wd, e = _slots(seed=3)
    a, b = _tilt(5.0, 0.0), _tilt(5.0, 180.0)
    w = np.where(ts >= T0 + 90 * DAY, b[0] * u, a[0] * u) + e
    planes = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig())
    assert planes.selection["large_w"] > 0.1 * ts.size
    section = tilt_changes(ts, u, v, w, pf_cfg=PlanarFitConfig(), ch_cfg=ChangesConfig(),
                           cuts=[], max_abs_w=1.0)
    assert [x["date"] for x in section["spans"][0]["breaks"]] == ["2023-04-02"]
    assert section["n_slots"] > planes.selection["used"]


def test_a_confirmed_break_cuts_the_periods_and_is_not_proposed_again():
    ts, u, v, wd, w = _relevelled()
    confirmed = ["2023-03-26"]
    pf = PlanarFitConfig(period_breaks=confirmed)
    planes = planar_fit_assessment(ts, u, v, w, wd, cfg=pf)
    assert [(p.start_utc, p.reason) for p in planes.periods] == [
        (T0, "timeline"), (T0 + 83 * DAY, "confirmed")]
    assert all(p.sectors[0].fit.rmse < 0.04 for p in planes.periods)
    assert "(confirmed)" in describe_planes(planes)
    # under `whole` too: a confirmed break is the user's, not the timeline's
    whole = planar_fit_assessment(ts, u, v, w, wd, cfg=PlanarFitConfig(periods="whole",
                                                                        period_breaks=confirmed))
    assert len(whole.periods) == 2
    # the search, cut there, finds nothing more
    cuts = [parse_break(b, 0) for b in confirmed]
    section = tilt_changes(ts, u, v, w, pf_cfg=pf, ch_cfg=ChangesConfig(), cuts=cuts, max_abs_w=1.0)
    assert len(section["spans"]) == 2 and all(sp["breaks"] == [] for sp in section["spans"])


def test_a_break_date_is_local_midnight_and_a_timestamp_is_utc():
    assert parse_break("2023-03-26", 0) == T0 + 83 * DAY
    assert parse_break("2023-03-26", -6 * 3600) == T0 + 83 * DAY + 6 * 3600
    assert parse_break("2023-03-26T12:00:00", -6 * 3600) == T0 + 83 * DAY + 12 * 3600
    assert parse_break("2023-03-26 12:00", 0) == T0 + 83 * DAY + 12 * 3600
    with pytest.raises(ValueError):
        parse_break("March 26", 0)
    segs = build_periods(T0, T0 + 200 * DAY, cfg=PlanarFitConfig(), splits=[T0 + 50 * DAY],
                         confirmed=[T0 + 83 * DAY, T0 + 500 * DAY])
    assert [(a - T0) // DAY for a, _, _ in segs] == [0, 50, 83]
    assert [r for _, _, r in segs] == ["timeline", "timeline", "confirmed"]


def test_a_period_reports_when_it_has_no_stable_plane():
    ts, u, v, wd, e = _slots(seed=5)
    day = (ts - T0) // DAY
    grow = np.clip((day - 40) / 120.0, 0.0, 1.0)
    b1 = math.tan(math.radians(1.0)) + grow * (math.tan(math.radians(5.0)) - math.tan(math.radians(1.0)))
    planes = planar_fit_assessment(ts, u, v, 0.01 + b1 * u + e, wd, cfg=PlanarFitConfig())
    wd_ = planes.periods[0].wander
    assert wd_["unstable"] and wd_["block_days"] == 14 and wd_["unit"] == "deg"
    assert "no stable plane" in describe_planes(planes)
    steady = planar_fit_assessment(ts, u, v, _tilt(2.0, 0.0)[0] * u + e, wd, cfg=PlanarFitConfig())
    assert not steady.periods[0].wander["unstable"]


def test_the_changes_knobs_are_read():
    pre = "assess.changes."
    ch = build_changes_config({pre + "min_days": "21", pre + "k_sigma": "4", pre + "clip": "3"},
                              utc_offset_s=3600)
    assert ch.min_days == 21 and ch.k_sigma == 4.0 and ch.clip == 3.0 and ch.utc_offset_s == 3600
    assert build_changes_config({}).min_days == 14
    with pytest.raises(ValueError, match="renamed min_slots"):
        build_changes_config({pre + "min_runs": "300"})


# ── the command ──────────────────────────────────────────────────────

_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
canopy_height = 1.0
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = LI-7200
path_type = closed

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B
expected_cols = 6

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[vid.CO2_MIXING_RATIO@B]
source_units = mol/mol

[vid.H2O_MIXING_RATIO@B]
source_units = mol/mol

[metadata.defaults]
profile_id = v1
"""


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A tiny store: six half hours, a re-levelling between the third and
    the fourth, `min_slots` and `min_days` lowered so the search can run."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"

    def write_ini(breaks=""):
        ini.write_text(
            "[project]\nid = CH\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
            f"store_dir = {store_dir}\n\n"
            "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n"
            "[units]\nenabled = true\n\n"
            "[raw]\ncorrect_anemometer_tilt = planar_fit\n\n"
            "[raw.correct_anemometer_tilt.planar_fit]\nmin_slots = 3\nmax_abs_w = 5\n"
            + (f"period_breaks = {breaks}\n" if breaks else "") + "\n"
            "[assess.changes]\nmin_days = 1\nmin_slots = 3\n\n"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
            encoding="utf-8")

    write_ini()
    rng = np.random.default_rng(0)
    stamps = [("20250101", "0000"), ("20250101", "0800"), ("20250101", "1600"),
              ("20250102", "0000"), ("20250102", "0800"), ("20250102", "1600")]
    for i, (d, t) in enumerate(stamps):
        n = 600
        ang = np.radians(60.0 * i)
        speed = 3.0 + rng.standard_normal(n) * 0.3
        u, v = speed * np.cos(ang) + 0.2 * rng.standard_normal(n), speed * np.sin(ang) + 0.2 * rng.standard_normal(n)
        pitch = math.tan(math.radians(2.0 if i < 3 else -3.0))
        w = pitch * u + 0.1 * rng.standard_normal(n)
        pd.DataFrame({"u": u, "v": v, "w": w, "t": 293.0 + 0.1 * rng.standard_normal(n),
                      "c": 4.0e-4 + 1e-6 * rng.standard_normal(n),
                      "h": 1.0e-2 + 1e-4 * rng.standard_normal(n)}).to_csv(
            raw / f"{d}_{t}_test.csv", header=False, index=False)

    def cli(*argv):
        monkeypatch.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    return {"store": store_dir, "cli": cli, "write_ini": write_ini}


def test_assess_changes_writes_the_file_and_the_planes_are_unaffected(site, capsys):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    # Onboarding left the station's default planar fit (fluxit-164).
    planes = Store(site["store"]).planar_fit_path_for(1800)
    planes_before = planes.read_bytes() if planes.exists() else None
    site["cli"]("assess", "changes")
    store = Store(site["store"])
    # The station's, at the project's period, under the default name
    # (fluxit-124): the project's slots and settings are searched.
    assert store.changes_path_for(1800).is_file()
    assert not (store.assessment_dir / "changes_assessment.json").exists()
    doc = json.loads(store.changes_path_for(1800).read_text(encoding="utf-8"))
    assert doc["version"] == 1 and "tilt" in doc["quantities"]
    assert "Changes Assessment Summary" in capsys.readouterr().out
    # The planes were not touched.
    assert (planes.read_bytes() if planes.exists() else None) == planes_before

    site["cli"]("assess", "planar-fit", "--name", "planes")
    planes = json.loads(store.planar_fit_path_for(1800, "planes").read_text(encoding="utf-8"))
    assert len(planes["periods"]) == 1 and "detection" not in planes


def test_a_confirmed_break_reaches_the_planes_through_the_settings(site):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    site["write_ini"](breaks="2025-01-02")
    site["cli"]("assess", "planar-fit", "--name", "with the break")
    planes = json.loads(Store(site["store"]).planar_fit_path_for(1800, "with the break")
                        .read_text(encoding="utf-8"))
    assert [p["reason"] for p in planes["periods"]] == ["timeline", "confirmed"]
    assert planes["periods"][1]["start_utc"] == int(pd.Timestamp("2025-01-02", tz="UTC").timestamp())
    assert planes["config"]["period_breaks"] == ["2025-01-02"]

"""Onboarding makes a default version of every assessment (fluxit-164).

``fluxit reduce`` -- onboarding's last command -- runs the reduction, then
the default time-lag assessment as its own step (fitted at the defaults,
kept as the station's ``default`` time-lag assessment through the io
``fluxit assess timelag`` writes with, its windows applied to the slots it
moves), then the default planar fit and the default spectral assessment,
each kept as the station's ``default`` of its kind. The log names each
step; nothing says the reduction ran "again".

Runs on the synthetic pitched-sonic site of ``test_planar_fit_e2e.py``.
"""
from __future__ import annotations

import json
import logging
import re
import sys

import pytest
from test_planar_fit_e2e import (  # tests/ is on sys.path, the repo root is not
    _DIRECTIONS,
    _MD,
    _slot_csv,
)

from fluxit import assess_api
from fluxit import reduce as R
from fluxit import run as fluxit_run
from fluxit.config import load_project_settings
from fluxit.store import Store, read_assessment_record, saved_assessments


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture(scope="module")
def station(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("default_assessments")
    raw, out = tmp / "raw", tmp / "out"
    raw.mkdir(); out.mkdir()
    md = tmp / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp / "store"
    ini = tmp / "project.ini"
    ini.write_text(
        "[project]\nid = DEF\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[raw.correct_anemometer_tilt.planar_fit]\nmin_slots = 3\nmin_wind_speed = 2.0\n\n"
        "[flux_computation.correct_spectral_attenuations.in_situ]\n"
        "skip_qc = true\nmin_samples_per_class = 3\ntf_source = psa\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030",
                               "20250101_0100", "20250101_0130",
                               "20250101_0200", "20250101_0230")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, speed=1.5 + 0.5 * i,
                  direction_deg=_DIRECTIONS[i])

    def cli(*argv) -> list[str]:
        lines = _Lines()
        log = logging.getLogger("fluxit")
        log.addHandler(lines)
        try:
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
                fluxit_run.main()
        finally:
            log.removeHandler(lines)
        return lines.lines

    cli("onboard", "ec")
    log = cli("reduce")
    return {"store": store_dir, "ini": ini, "log": log, "cli": cli,
            "settings": load_project_settings(str(ini))}


def test_onboarding_leaves_a_default_time_lag_assessment(station):
    store = Store.open(station["store"])
    path = store.timelag_path_for(1800)
    assert path == store.assessment_file(1800, "default", "timelag") and path.is_file()
    saved = {(s.name, k) for s in saved_assessments(store, 1800) for k in s.kinds}
    assert ("default", "timelag") in saved
    record = read_assessment_record(path.parent)["kinds"]["timelag"]
    # At the defaults: the record holds no knob, only the period.
    assert record["settings"] == {"time.slot_minutes": "30"}
    # The same fit `fluxit assess timelag` and a UI make at the defaults,
    # through the same io: saving the UI's fit elsewhere writes the same bytes.
    loaded = assess_api.load(station["store"], 1800)
    copy = assess_api.save(loaded, "app copy", assess_api.TIMELAG,
                           assess_api.timelag(loaded, None))
    assert copy.read_bytes() == path.read_bytes()
    assert json.loads(path.read_text(encoding="utf-8"))["reduction"] == loaded.reduction


def test_the_log_names_each_step_and_never_a_second_reduction(station):
    log = station["log"]
    steps = [next(i for i, line in enumerate(log) if line.startswith(word))
             for word in ("Reduction complete", "Default time-lag assessment:",
                          "Default planar fit:", "Default spectral assessment:")]
    assert steps == sorted(steps)
    assert not any(" again" in line or "second pass" in line.lower() for line in log)


def test_a_reduce_with_nothing_to_do_rewrites_no_default(station):
    store = Store.open(station["store"])
    files = [p for p in (store.root / "ec" / "assessment").rglob("*") if p.is_file()]
    before = {p: p.read_bytes() for p in files}
    log = station["cli"]("reduce")
    assert {p: p.read_bytes() for p in files} == before
    assert any(line.startswith("Default time-lag assessment: fitted") and "unchanged" in line
               for line in log)


def test_the_default_planar_fit_and_spectral_assessment_are_saved_as_default(
        station, monkeypatch):
    """At the defaults six noise slots are too few for either fit (the run
    says so and goes on); fitted at the site's settings, each is kept as the
    station's default of its kind through ``assess_api.save``. (Noise keeps
    no cospectral sign: the site's settings name power spectra over the
    default's cospectra, fluxit-189.)"""
    log = station["log"]
    for words in ("planar fit", "spectral assessment"):
        line = next(x for x in log if x.startswith(f"Default {words}:"))
        assert "saved as the station's default" in line or "not made" in line
    settings = station["settings"]
    for name in ("planar_fit", "spectral"):
        real = getattr(assess_api, name)
        monkeypatch.setattr(assess_api, name,
                            lambda loaded, s, real=real, **kw: real(
                                loaded, {**(s or {}), **settings}, **kw))
    store = Store.open(station["store"])
    R._default_assessments(store, 1800, refit=True)
    saved = {(s.name, k) for s in saved_assessments(store, 1800) for k in s.kinds}
    assert {("default", "planar_fit"), ("default", "spectral")} <= saved
    loaded = assess_api.load(station["store"], 1800)
    fit = assess_api.planar_fit(loaded, None)
    copy = assess_api.save(loaded, "pf copy", assess_api.PLANAR_FIT, fit)
    assert copy.read_bytes() == store.planar_fit_path_for(1800).read_bytes()


def test_a_run_with_its_own_knobs_keeps_its_fit_apart_and_leaves_the_default_as_it_is(
        station, monkeypatch):
    """A project's ``run`` at other knobs fits its own time-lag assessment
    and keeps it as a new ``run-...`` assessment (fluxit-170): ``default``
    stays byte for byte what onboarding made, and the next reduce, which
    changes nothing, leaves both as they are."""
    store = Store.open(station["store"])
    path = store.timelag_path_for(1800)
    before = path.read_bytes()
    ini = station["ini"].with_name("own_knobs.ini")
    ini.write_text(station["ini"].read_text(encoding="utf-8").replace("id = DEF", "id = OWN")
                   + "\n[raw]\ncompensate_timelag = optimized\n"
                   "\n[raw.compensate_timelag.optimized]\nhigh_pct = 85\n",
                   encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "process", "--project-settings", str(ini)])
    fluxit_run.main()
    assert path.read_bytes() == before
    (own,) = [s for s in saved_assessments(Store.open(station["store"]), 1800)
              if s.made_by == "run"]
    assert own.name.startswith("run-") and set(own.kinds) == {"timelag"}
    own_file = own.kinds["timelag"]["file"]
    assert json.loads(own_file.read_text(encoding="utf-8"))["config"]["high_pct"] == 85.0
    kept = own_file.read_bytes()

    station["cli"]("reduce")
    assert path.read_bytes() == before
    assert own_file.read_bytes() == kept


_FITTED = re.compile(r"^Default (planar fit|spectral assessment): fitted with the default "
                     r"settings; saved as the station's default \((.+)\) \(([\d.]+) s\)\.$")
_EMPTY = re.compile(r"^Default (planar fit|spectral assessment): saved with "
                    r"(no plane|no transfer function): (.+); saved as the station's default "
                    r"\((.+)\) \(([\d.]+) s\)\.$")


def _defaults_log(station, monkeypatch, settings) -> list[str]:
    """Remake the default planar fit and spectral assessment with
    ``settings`` laid over the defaults; the lines the step logs."""
    for name in ("planar_fit", "spectral"):
        real = getattr(assess_api, name)
        monkeypatch.setattr(assess_api, name,
                            lambda loaded, s, real=real, **kw: real(
                                loaded, {**(s or {}), **settings}, **kw))
    lines = _Lines()
    log = logging.getLogger("fluxit")
    log.addHandler(lines)
    try:
        R._default_assessments(Store.open(station["store"]), 1800, refit=True)
    finally:
        log.removeHandler(lines)
    return [x for x in lines.lines if x.startswith("Default ")]


def test_a_default_planar_fit_with_no_plane_says_so_and_why(station):
    """At the defaults (min_slots = 30) the six slots fit no plane: the
    default is kept, and its line says it holds no plane and why, never
    "fitted" (fluxit-192)."""
    line = next(x for x in station["log"] if x.startswith("Default planar fit:"))
    m = _EMPTY.match(line)
    assert m, line
    assert m.group(2) == "no plane"
    assert "fewer than min_slots = 30" in m.group(3)
    assert "fitted" not in line
    assert m.group(4) == str(Store.open(station["store"]).planar_fit_path_for(1800))


def test_a_default_spectral_assessment_with_no_transfer_function_says_so_and_why(
        station, monkeypatch):
    """Power spectra with a class floor no class reaches: the assessment is
    kept with no transfer function, and its line says so, gas by gas."""
    settings = {**station["settings"],
                "flux_computation.correct_spectral_attenuations.in_situ.min_samples_per_class":
                    "100"}
    line = next(x for x in _defaults_log(station, monkeypatch, settings)
                if x.startswith("Default spectral assessment:"))
    m = _EMPTY.match(line)
    assert m, line
    assert m.group(2) == "no transfer function"
    assert "no class holds the 100 half-hours a fit needs" in m.group(3)
    assert m.group(4) == str(Store.open(station["store"]).assessment_file(
        1800, "default", assess_api.SPECTRAL))


def test_a_default_that_holds_its_fit_keeps_the_fitted_line_word_for_word(
        station, monkeypatch):
    """Fitted at the site's settings, both defaults hold what they should
    and log the line they always did."""
    lines = _defaults_log(station, monkeypatch, station["settings"])
    for words in ("planar fit", "spectral assessment"):
        line = next(x for x in lines if x.startswith(f"Default {words}:"))
        m = _FITTED.match(line)
        assert m and m.group(1) == words, line


def test_a_fit_that_fails_leaves_the_reduction_standing(station, monkeypatch, caplog):
    def boom(loaded, settings, **_kw):
        raise ValueError("too few half-hours")

    monkeypatch.setattr(assess_api, "spectral", boom)
    monkeypatch.setattr(assess_api, "planar_fit", boom)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        R._default_assessments(Store.open(station["store"]), 1800, refit=True)
    assert "Default spectral assessment: not made: too few half-hours" in caplog.text
    assert "Default planar fit: not made: too few half-hours" in caplog.text

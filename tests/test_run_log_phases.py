"""A run's phases in its log (fluxit-208): each starts with "<phase>..."
and ends with "<phase>: done in <s> s.", and a phase the pipeline does not
run says "<phase>: off (<why>)." -- the one form a UI reads them in.
"""

import re
import shutil

from test_default_timelag_method import _STAMPS, _cli, _ini
from test_default_timelag_method import station as station  # noqa: PLC0414

from fluxit.store import Store

_DONE = r": done in \d+\.\d s\.$"


def _at(log: list[str], pattern: str) -> int:
    """The index of the one line matching ``pattern``."""
    hits = [i for i, line in enumerate(log) if re.search(pattern, line)]
    assert len(hits) == 1, (pattern, [log[i] for i in hits])
    return hits[0]


def test_a_default_run_says_each_phase_in_order(station):
    """The default pipeline (fluxit-209) reads all three of the station's
    default assessments: time lag, in-situ spectral, planar fit."""
    ini = _ini(station["tmp"], "phases", station["store"])
    log = _cli(ini, "process")
    order = [
        _at(log, r"^Processing from store: "),
        _at(log, r"^Assessing time lags\.\.\.$"),
        _at(log, r"^Using the station's default time-lag assessment"),
        _at(log, r"^Assessing time lags" + _DONE),
        _at(log, r"^Assessing spectral attenuations\.\.\.$"),
        _at(log, r"^Using the station's default spectral assessment"),
        _at(log, r"^Assessing spectral attenuations" + _DONE),
        _at(log, r"^Fitting the planar-fit planes\.\.\.$"),
        _at(log, r"^Using the station's default planar-fit assessment"),
        _at(log, r"^Fitting the planar-fit planes" + _DONE),
        _at(log, rf"^Computing fluxes for {len(_STAMPS)} half-hours\.\.\.$"),
        _at(log, r"^Computing fluxes" + _DONE),
        _at(log, r"^Writing the output\.\.\.$"),
        _at(log, r"^Writing the output" + _DONE),
        _at(log, r"^All done\. Wrote "),
    ]
    assert order == sorted(order)


def test_an_assessment_the_run_fits_is_inside_its_phase(station):
    tmp = station["tmp"]
    store_dir = tmp / "store_phases_fit"
    shutil.copytree(station["store"], store_dir)
    Store.open(store_dir).assessment_file(1800, "default", "timelag").unlink()
    ini = _ini(tmp, "phasesfit", store_dir)
    log = _cli(ini, "process")
    order = [
        _at(log, r"^Assessing time lags\.\.\.$"),
        _at(log, r"^The time-lag step fits its own assessment: "),
        _at(log, r"^Assessing time lags" + _DONE),
        _at(log, r"^Computing fluxes for "),
    ]
    assert order == sorted(order)


def test_a_phase_switched_off_says_so_once(station):
    ini = _ini(station["tmp"], "phasesoff", station["store"],
               "[raw]\ncompensate_timelag = none\ncorrect_anemometer_tilt = double\n\n"
               "[flux_computation]\ncorrect_spectral_attenuations = none\n\n")
    log = _cli(ini, "process")
    _at(log, r"^Assessing time lags: off \(the time-lag method 'none' reads no assessment\)\.$")
    _at(log, r"^Assessing spectral attenuations: off \(the spectral correction reads no "
             r"in-situ assessment\)\.$")
    _at(log, r"^Fitting the planar-fit planes: off \(the tilt correction 'double' reads no "
             r"planar fit\)\.$")
    for phase in ("Assessing time lags...", "Assessing spectral attenuations...",
                  "Fitting the planar-fit planes..."):
        assert not any(line.startswith(phase) for line in log), phase


def test_the_flux_phase_counts_the_half_hours_it_finishes(station):
    ini = _ini(station["tmp"], "phasescount", station["store"])
    log = _cli(ini, "process")
    n = len(_STAMPS)
    order = [
        _at(log, r"^Computing fluxes for "),
        _at(log, rf"^Progress: computed {n} / {n} half-hours \(100\.0%\)$"),
        _at(log, r"^Computing fluxes" + _DONE),
    ]
    assert order == sorted(order)


def test_progress_is_said_by_time_as_the_count_moves(monkeypatch, caplog):
    """A line each PROGRESS_SECONDS while the count moves, none while it
    stands, and the total at the end."""
    import logging
    import multiprocessing
    import threading
    import time

    from fluxit import run as fluxit_run

    monkeypatch.setattr(fluxit_run, "PROGRESS_SECONDS", 0.05)
    counter = multiprocessing.Value("i", 0)
    stop = threading.Event()
    with caplog.at_level(logging.INFO, logger="fluxit"):
        t = threading.Thread(target=fluxit_run._say_progress,
                             args=(counter, 10, 1800, stop))
        t.start()
        time.sleep(0.2)                   # nothing finished: nothing said
        with counter.get_lock():
            counter.value = 4
        time.sleep(0.3)                   # said once, not again while it stands
        stop.set()
        t.join()
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Progress:")]
    assert lines == ["Progress: computed 4 / 10 half-hours (40.0%)",
                     "Progress: computed 10 / 10 half-hours (100.0%)"]


def test_a_day_batch_counts_each_slot_as_it_ends(monkeypatch):
    import multiprocessing

    from fluxit import run as fluxit_run

    counter = multiprocessing.Value("i", 0)
    seen = []

    def slot_task(slot, cfg):
        seen.append(counter.value)
        return slot

    monkeypatch.setattr(fluxit_run, "slot_task", slot_task)
    monkeypatch.setitem(fluxit_run._WORKER_STATE, "slots_finished", counter)
    assert fluxit_run.process_day_task([("a", None), ("b", None), ("c", None)]) == ["a", "b", "c"]
    assert seen == [0, 1, 2] and counter.value == 3


def test_the_preloaded_spectra_are_said_without_column_names(monkeypatch, tmp_path, caplog):
    """The user's log says what was read; the store's column names go to
    DEBUG (fluxit-208)."""
    import logging

    import pandas as pd

    from fluxit import run as fluxit_run
    from fluxit.steps.flux import spectral_assessment_io as sa_io

    col = "Co_T_SONIC@A_W@A"
    monkeypatch.setattr(sa_io, "spectra_column_names", lambda d: ["timestamp", "freq_bins", col])
    monkeypatch.setattr(sa_io, "read_spectra", lambda d, columns: pd.DataFrame(
        {"timestamp": pd.to_datetime([0, 1800], unit="s"), "freq_bins": [[0.1], [0.1]],
         col: [[1.0], [2.0]]}))
    with caplog.at_level(logging.DEBUG, logger="fluxit"):
        lookup = fluxit_run._build_slot_spectra_lookup(tmp_path, {"Co_w_Ts": col}, 1800)
    assert len(lookup) == 2
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert info == [("Read the stored spectra of 2 half-hour(s) once, for the in-situ "
                     "spectral correction.")]
    assert not any("@" in line for line in info)
    assert any(col in line for line in debug)


def test_slot_count_words():
    from fluxit.run import _slot_count_words
    assert _slot_count_words(336, 1800) == "336 half-hours"
    assert _slot_count_words(1, 1800) == "1 half-hour"
    assert _slot_count_words(48, 3600) == "48 60-minute periods"
